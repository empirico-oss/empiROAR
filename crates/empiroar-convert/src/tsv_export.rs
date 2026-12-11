//! `--to tsv`: a long-format `(genomic_entity_id, sample_id, gt)` inspection view
//! of a handful of variants.
//!
//! # What this is, and what it is not
//!
//! Every other export direction writes an interchange container that something
//! else reads back: a PLINK triplet, a VCF, a BGEN. This one writes a table for
//! a person to read — the answer to "who carries these three sites" — and
//! nothing ingests it. That is why it lives here rather than in a format crate:
//! there is no framing, no sidecar, and no external tool whose spec it has to
//! match.
//!
//! It is also why it is bounded. The output is one row per (variant, sample), so
//! a cohort-scale selection is a table no one asked for and a disk no one meant
//! to fill; a selection of [`MAX_TSV_VARIANTS`] or more is refused before
//! anything is read. The bound is what makes the rest of the design affordable:
//! the selected rows are small enough to sort in memory, so the file's order is a
//! property of the *data* (genomic position) rather than of whichever partition
//! the reader happened to visit first.
//!
//! # The one thing to understand before editing
//!
//! ROAR stores genotypes in one of three orientations. `encoded_homs` holds
//! *non-ALT* homozygotes when `encoded_allele_flip` is set or
//! `encoded_allele_is_alt` is false (an unflipped minor-encoded row still stores
//! ALT/ALT; see [`empiroar_core::genotype_orientation`]). Emitting GT from the
//! stored bitmaps would write `1/1` where the truth is `0/0` for every flipped
//! or reference-swapped variant, with nothing raising an error. [`ExportCalls`]
//! is what undoes it, and it is a type rather than a convention precisely so
//! this path cannot skip it.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use log::{info, warn};
use tempfile::NamedTempFile;

use empiroar_core::cancel::check_cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_calling::HardCall;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::export_calls::ExportCalls;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::sample_selection::{
    load_optional_sample_id_set, SampleFilterProvenance, SampleSelection,
};
use empiroar_identity::variant_utils::load_id_set_from_file;

/// The size of selection this export refuses.
///
/// Exclusive: 19 variants export, 20 do not. The number itself is a judgement
/// about what a person can read, not a technical limit — what matters is that
/// there *is* one, because `variants * samples` rows is the kind of output whose
/// cost is invisible in the command that asked for it.
pub(crate) const MAX_TSV_VARIANTS: usize = 20;

/// The three columns, in order. The first line of every export.
const TSV_HEADER: &str = "genomic_entity_id\tsample_id\tgt";

/// What `--to tsv` was asked to do.
///
/// No `Default`: every field is the caller's decision, and the only
/// construction site is the convert handler.
#[derive(Debug, Clone)]
pub(crate) struct TsvExportConfig {
    /// The ROAR dataset to read. Local or object store, as for any export.
    pub input_path: String,
    /// The `.tsv` to write. Local only — see [`reject_remote_output`].
    pub output_path: String,
    /// Keep only these variant ids. The usual way to stay under the cap.
    pub variant_list_file: Option<String>,
    /// Keep only these samples; they become the exported cohort.
    pub include_samples_file: Option<String>,
    /// Drop these samples, applied after the include list.
    pub exclude_samples_file: Option<String>,
    /// Export only these chromosomes; `None` exports all of them.
    pub chromosomes: Option<Vec<String>>,
}

/// What it did.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TsvExportResult {
    pub variants_written: usize,
    /// Ids named by `--variant-list` that the dataset does not hold. Counted
    /// rather than ignored: an export of two variants when three were asked for
    /// is a typo far more often than an intent.
    pub variants_missing: usize,
    pub sample_count: usize,
    pub rows_written: usize,
    pub elapsed_seconds: f64,
}

/// One selected variant, with the locus its id decodes to.
///
/// The locus is carried so the whole selection can be ordered once, before any
/// row is written. The repository returns rows in partition-visit order, which
/// is stable enough for a container whose consumer re-sorts anyway, but this
/// file's consumer is a person reading it top to bottom.
struct SelectedVariant {
    genotype: ETXRoaringGenotype,
    /// `(chrom, position)` when the id is CPRA. `None` for an id that carries no
    /// locus, which sorts last rather than pretending to be at position zero.
    locus: Option<(String, u32)>,
}

/// Export a small variant selection to a long-format TSV.
pub(crate) fn run_export(config: &TsvExportConfig) -> Result<TsvExportResult, Box<dyn Error>> {
    let start = Instant::now();

    // Everything that can refuse the run does so before the output exists, so a
    // rejected export leaves whatever was at `--output` untouched.
    reject_remote_output(&config.output_path)?;

    let mut repo = ParquetGenotypeRepository::new(&config.input_path)?;
    repo.retain_chromosomes(config.chromosomes.as_deref())?;
    let entity_type = repo.genetic_entity_type();
    if !entity_type.requires_biological_alleles() {
        return Err(format!(
            "TSV export requires biological ref/alt alleles; dataset entity type is \
             {entity_type} (no allele semantics)."
        )
        .into());
    }

    let source_sample_ids = &repo.metadata.sample_ids;
    let include_path = config.include_samples_file.as_deref();
    let exclude_path = config.exclude_samples_file.as_deref();
    let selection = SampleSelection::resolve(
        source_sample_ids,
        load_optional_sample_id_set(include_path)?.as_ref(),
        load_optional_sample_id_set(exclude_path)?.as_ref(),
        include_path.map(|path| SampleFilterProvenance {
            flag: "--filter-samples",
            path,
        }),
        exclude_path.map(|path| SampleFilterProvenance {
            flag: "--exclude-samples",
            path,
        }),
    )?;
    let kept_sample_ids = selection.kept_sample_ids();
    for sample_id in kept_sample_ids {
        check_tsv_field("sample id", sample_id)?;
    }
    info!(
        "TSV export: {} -> {} sample(s)",
        source_sample_ids.len(),
        kept_sample_ids.len()
    );

    let requested = load_optional_ids(config.variant_list_file.as_deref())?;
    let selected = select_variants(&repo, requested.as_ref())?;
    for variant in &selected {
        check_tsv_field("variant id", &variant.genotype.variant_id)?;
    }
    let variants_missing = requested.map_or(0, |ids| report_missing(&ids, &selected));

    // The storage-tier decode contract. `encoded_homs` is non-ALT when
    // `encoded_allele_flip` is set or `encoded_allele_is_alt` is false. An
    // unflipped minor-encoded row still stores ALT/ALT.
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let source_sample_count = source_sample_ids.len() as u32;

    let mut scratch = ETXRoaringGenotype::new(String::new());
    // One row's worth of calls, refilled per variant rather than reallocated.
    let mut calls = vec![HardCall::HomRef; kept_sample_ids.len()];
    let mut rows_written = 0usize;

    let mut sink = TsvSink::create(&config.output_path)?;
    for variant in &selected {
        check_cancelled()?;
        let decoded =
            ExportCalls::decode(coding, &variant.genotype, source_sample_count, &mut scratch)
                .map_err(|e| {
                    format!(
                        "Genotype coding mismatch for variant {}: {e}",
                        variant.genotype.variant_id
                    )
                })?;
        fill_calls(&mut calls, decoded, &selection);

        for (sample_id, call) in kept_sample_ids.iter().zip(&calls) {
            writeln!(
                sink.writer(),
                "{}\t{}\t{}",
                variant.genotype.variant_id,
                sample_id,
                genotype_token(*call)
            )?;
            rows_written += 1;
        }
    }
    sink.publish()?;

    Ok(TsvExportResult {
        variants_written: selected.len(),
        variants_missing,
        sample_count: kept_sample_ids.len(),
        rows_written,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

/// Refuse an object-store destination.
///
/// The other exports either spool and upload (VCF, BGEN) or are local-only by
/// nature (PLINK's three files). This one is local-only by *choice*: it is a
/// file someone is about to open in a terminal, and a silent `gs://` failure
/// deep in the writer is a worse answer than saying so up front.
fn reject_remote_output(output_path: &str) -> Result<(), Box<dyn Error>> {
    if empiroar_storage::is_remote(output_path) {
        return Err(format!(
            "`--to tsv` writes a local file, but --output '{output_path}' names an object \
             store. Write it locally and copy it, or use `--to vcf` for an export that \
             uploads."
        )
        .into());
    }
    Ok(())
}

/// Read the selected variants, refusing a selection too large to be one.
///
/// With a `--variant-list` this is a keyed read: the repository prunes by file,
/// by row group, and by a parquet `RowFilter` over the ids, so a three-variant
/// export of a whole-genome dataset reads three row groups rather than every
/// partition. Without one the whole dataset is the selection, which is only
/// allowed at all when metadata already proves it is small.
fn select_variants(
    repo: &ParquetGenotypeRepository,
    requested: Option<&HashSet<String>>,
) -> Result<Vec<SelectedVariant>, Box<dyn Error>> {
    let selection_size = match requested {
        Some(ids) => ids.len(),
        None => repo.metadata.total_entity_count,
    };
    if selection_size >= MAX_TSV_VARIANTS {
        return Err(oversized_selection_error(
            selection_size,
            requested.is_some(),
        ));
    }

    let mut selected = Vec::with_capacity(selection_size);
    let stream = match requested {
        Some(ids) => {
            let ids: Vec<String> = ids.iter().cloned().collect();
            repo.get_by_variant_ids(&ids)?
        }
        None => repo.stream_variants(0, None)?,
    };
    for batch in stream {
        for genotype in batch? {
            let locus = empiroar_core::variant_id::parse(&genotype.variant_id)
                .map(|parsed| (parsed.chrom, parsed.position));
            selected.push(SelectedVariant { genotype, locus });
        }
    }

    // Ordered by locus rather than by read order, so two runs of the same
    // command produce byte-identical files whatever the partition layout is.
    selected.sort_by(|a, b| {
        match (&a.locus, &b.locus) {
            (Some((a_chrom, a_pos)), Some((b_chrom, b_pos))) => {
                empiroar_core::chromosome::compare(a_chrom, b_chrom).then(a_pos.cmp(b_pos))
            }
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        }
        .then_with(|| a.genotype.variant_id.cmp(&b.genotype.variant_id))
    });
    Ok(selected)
}

fn oversized_selection_error(selection_size: usize, from_list: bool) -> Box<dyn Error> {
    let remedy = if from_list {
        "Narrow the list"
    } else {
        "Name the variants with --variant-list"
    };
    format!(
        "`--to tsv` is limited to fewer than {MAX_TSV_VARIANTS} variants, but the selection \
         is {selection_size}. It writes one row per (variant, sample), so a larger selection \
         is a table rather than a look. {remedy}, or export the whole dataset with \
         `--to vcf`, `--to bgen`, or `--to plink`."
    )
    .into()
}

/// Warn about requested ids the dataset does not hold, and return how many.
fn report_missing(requested: &HashSet<String>, selected: &[SelectedVariant]) -> usize {
    let found: HashSet<&str> = selected
        .iter()
        .map(|v| v.genotype.variant_id.as_str())
        .collect();
    let missing: Vec<&str> = requested
        .iter()
        .map(String::as_str)
        .filter(|id| !found.contains(id))
        .collect();
    if !missing.is_empty() {
        // Named, not just counted: the selection is small enough to list, and the
        // usual cause is one mistyped id rather than a wholesale mismatch.
        warn!(
            "--variant-list names {} id(s) the dataset does not hold: {}",
            missing.len(),
            missing.join(", ")
        );
    }
    missing.len()
}

/// Resolve one variant's decoded bitmaps into the exported cohort's calls.
///
/// Written in the cohort's index space directly from
/// [`SampleSelection::exported_index`], which allocates nothing — the
/// alternative, cloning and re-indexing three bitmaps per variant, builds three
/// throwaway bitmaps to answer a question this loop asks once per sample anyway.
///
/// The write order is the precedence order, and missing is last on purpose: a
/// sample that somehow appears in two bitmaps renders as no-call rather than as
/// a confident genotype the storage invariants never promised.
fn fill_calls(calls: &mut [HardCall], decoded: ExportCalls<'_>, selection: &SampleSelection) {
    calls.fill(HardCall::HomRef);
    let mut mark = |bitmap: &croaring::Bitmap, call: HardCall| {
        for source_index in bitmap.iter() {
            if let Some(exported) = selection.exported_index(source_index) {
                calls[exported as usize] = call;
            }
        }
    };
    mark(decoded.hets(), HardCall::Het);
    mark(decoded.alt_homs(), HardCall::HomAlt);
    mark(decoded.missings(), HardCall::Missing);
}

/// The GT spelling of one call. Unphased and diploid, as ROAR stores it.
#[inline]
fn genotype_token(call: HardCall) -> &'static str {
    match call {
        HardCall::HomRef => "0/0",
        HardCall::Het => "0/1",
        HardCall::HomAlt => "1/1",
        HardCall::Missing => "./.",
    }
}

/// Refuse a value that would break the row it is written into.
///
/// A TSV has no quoting layer, so a tab inside a field shifts every later column
/// and a newline splits one row into two. Both produce a file that parses
/// cleanly into wrong data, which is the failure worth spending a check on.
fn check_tsv_field(kind: &str, value: &str) -> Result<(), Box<dyn Error>> {
    let Some(offending) = value.chars().find(|c| matches!(c, '\t' | '\n' | '\r')) else {
        return Ok(());
    };
    let named = match offending {
        '\t' => "a tab",
        '\n' => "a newline",
        _ => "a carriage return",
    };
    Err(format!(
        "{kind} '{}' contains {named}, which has no representation in a TSV field: the row \
         it is written into would parse as different data rather than fail. Rename it in the \
         source dataset, or exclude it from the export.",
        value.escape_debug()
    )
    .into())
}

/// A TSV that becomes visible at its destination only once it is complete.
///
/// Every row is independently parseable text, so a run that dies halfway leaves
/// a file that looks like a smaller successful export — there is no truncated
/// container to notice. Writing beside the destination and renaming on success
/// means the path either holds the whole table or holds what it held before.
struct TsvSink {
    writer: BufWriter<NamedTempFile>,
    destination: String,
}

impl TsvSink {
    fn create(destination: &str) -> Result<Self, Box<dyn Error>> {
        let path = Path::new(destination);
        // The rename is only atomic within one filesystem, so the temp file has
        // to be a sibling of the destination rather than in `/tmp`.
        let directory = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => {
                fs::create_dir_all(parent)?;
                parent
            }
            _ => Path::new("."),
        };
        // Mode `0o666` so the umask applies as it does for `File::create`: the
        // rename keeps the staging file's mode, and tempfile's default of `0o600`
        // would make the export private.
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
        let mut writer = BufWriter::new(builder.tempfile_in(directory)?);
        writeln!(writer, "{TSV_HEADER}")?;
        Ok(Self {
            writer,
            destination: destination.to_string(),
        })
    }

    fn writer(&mut self) -> &mut BufWriter<NamedTempFile> {
        &mut self.writer
    }

    fn publish(self) -> Result<(), Box<dyn Error>> {
        let file = self
            .writer
            .into_inner()
            .map_err(|e| format!("failed to flush the TSV export: {e}"))?;
        file.as_file().sync_all()?;
        file.persist(&self.destination)
            .map_err(|e| format!("failed to publish the TSV export: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod sample_file_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn an_exclude_fam_loads_iids_and_keeps_the_unnamed_dataset_id() {
        let source = vec![
            "SAMPLE_A".to_owned(),
            "SAMPLE_B".to_owned(),
            "SAMPLE_C".to_owned(),
        ];
        let mut fam = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            fam,
            "FAM001A SAMPLE_A 0 0 1 -9\nFAM001B SAMPLE_B 0 0 2 -9\n"
        )
        .expect("write fam");
        let path = fam.path().to_str().expect("utf8");
        let exclude = load_optional_sample_id_set(Some(path))
            .expect("read fam")
            .expect("path was set");
        assert!(exclude.contains("SAMPLE_A"));
        assert!(exclude.contains("SAMPLE_B"));
        let selection = SampleSelection::resolve(
            &source,
            None,
            Some(&exclude),
            None,
            Some(SampleFilterProvenance {
                flag: "--exclude-samples",
                path,
            }),
        )
        .expect("SAMPLE_C remains");
        assert_eq!(selection.kept_sample_ids(), ["SAMPLE_C".to_owned()]);
    }

    #[test]
    fn a_whitespace_free_variant_id_round_trips_as_one_id() {
        let mut file = tempfile::NamedTempFile::new().expect("temp list");
        writeln!(file, "chr1:1:A:G").expect("write variant id");
        let ids = load_optional_ids(file.path().to_str())
            .expect("read variant list")
            .expect("path was set");
        assert_eq!(ids, HashSet::from(["chr1:1:A:G".to_owned()]));
    }
}

fn load_optional_ids(path: Option<&str>) -> Result<Option<HashSet<String>>, Box<dyn Error>> {
    match path {
        None => Ok(None),
        Some(path) => Ok(Some(load_id_set_from_file(path)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;

    fn bitmap(indices: &[u32]) -> Bitmap {
        let mut b = Bitmap::new();
        b.add_many(indices);
        b
    }

    fn genotype(hets: &[u32], alt_homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        g.hets = bitmap(hets);
        g.encoded_homs = bitmap(alt_homs);
        g.missings = bitmap(missings);
        g
    }

    /// Decode is a no-op on a Tier-C dataset, which is what makes it usable here
    /// to test the fan-out alone; the tiers that actually complement are covered
    /// end-to-end in `tests/convert/tsv_export_test.rs`.
    fn alt_coded(genotype: &ETXRoaringGenotype) -> ExportCalls<'_> {
        ExportCalls::from_alt_coded(
            empiroar_core::genotype_orientation::ParquetAltCoded::from_harmonized_genotype(
                genotype,
            ),
        )
    }

    #[test]
    fn every_call_class_has_a_gt_spelling() {
        assert_eq!(genotype_token(HardCall::HomRef), "0/0");
        assert_eq!(genotype_token(HardCall::Het), "0/1");
        assert_eq!(genotype_token(HardCall::HomAlt), "1/1");
        assert_eq!(genotype_token(HardCall::Missing), "./.");
    }

    #[test]
    fn calls_are_filled_for_every_sample_including_the_implicit_hom_refs() {
        let ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
        let selection = SampleSelection::all(&ids);
        let g = genotype(&[0], &[1], &[2]);
        let mut calls = vec![HardCall::HomRef; 4];

        fill_calls(&mut calls, alt_coded(&g), &selection);

        assert_eq!(
            calls,
            vec![
                HardCall::Het,
                HardCall::HomAlt,
                HardCall::Missing,
                // Hom-ref is implicit in storage and explicit in the output.
                HardCall::HomRef,
            ]
        );
    }

    #[test]
    fn a_sample_in_two_bitmaps_renders_as_no_call() {
        let ids: Vec<String> = (0..1).map(|i| format!("S{i}")).collect();
        let selection = SampleSelection::all(&ids);
        let g = genotype(&[0], &[0], &[0]);
        let mut calls = vec![HardCall::HomRef; 1];

        fill_calls(&mut calls, alt_coded(&g), &selection);

        assert_eq!(calls, vec![HardCall::Missing]);
    }

    #[test]
    fn a_sample_subset_is_filled_in_exported_index_space() {
        // Keep S1 and S3, so stored 1 -> exported 0 and stored 3 -> exported 1,
        // and S4's call must not survive into the output at all.
        let ids: Vec<String> = (0..5).map(|i| format!("S{i}")).collect();
        let include: HashSet<String> = ["S1", "S3"].iter().map(|s| s.to_string()).collect();
        let selection =
            SampleSelection::resolve(&ids, Some(&include), None, None, None).expect("two remain");
        let g = genotype(&[1], &[3], &[4]);
        let mut calls = vec![HardCall::HomRef; 2];

        fill_calls(&mut calls, alt_coded(&g), &selection);

        assert_eq!(calls, vec![HardCall::Het, HardCall::HomAlt]);
    }

    #[test]
    fn calls_do_not_carry_over_between_variants() {
        let ids: Vec<String> = (0..3).map(|i| format!("S{i}")).collect();
        let selection = SampleSelection::all(&ids);
        let mut calls = vec![HardCall::HomRef; 3];

        fill_calls(
            &mut calls,
            alt_coded(&genotype(&[0], &[1], &[2])),
            &selection,
        );
        fill_calls(&mut calls, alt_coded(&genotype(&[], &[], &[])), &selection);

        assert_eq!(calls, vec![HardCall::HomRef; 3], "the buffer is reused");
    }

    #[test]
    fn a_tab_or_newline_in_an_id_is_refused() {
        for bad in ["S\t1", "S\n1", "S\r1"] {
            let err = check_tsv_field("sample id", bad).expect_err("must be refused");
            assert!(
                err.to_string().contains("TSV field"),
                "message should name the reason, got: {err}"
            );
        }
        check_tsv_field("sample id", "S1").expect("an ordinary id is fine");
    }

    #[test]
    fn a_remote_output_is_refused_by_scheme() {
        for remote in ["gs://bucket/out.tsv", "s3://bucket/out.tsv"] {
            let err = reject_remote_output(remote).expect_err("must be refused");
            assert!(err.to_string().contains("local file"), "{err}");
        }
        reject_remote_output("/tmp/out.tsv").expect("a local path is fine");
    }
}
