//! ROAR → PGEN export.
//!
//! # The one thing to understand before editing
//!
//! ROAR stores genotypes in one of three orientations. `encoded_homs` holds
//! *non-ALT* homozygotes when `encoded_allele_flip` is set or
//! `encoded_allele_is_alt` is false (an unflipped minor-encoded row still stores
//! ALT/ALT), so writing two-bit codes straight from the stored bitmaps would emit
//! hom-ALT where the truth is hom-REF for every flipped or reference-swapped
//! variant, with nothing raising an error. [`ExportCalls`] is what undoes it,
//! and it is a type rather than a convention precisely so this path cannot skip
//! it: the only way to obtain one is to run the decode.
//!
//! # Why the output is a prefix rather than a filename
//!
//! A PLINK 2 fileset is three files, and two of them are useless alone. A
//! caller who passed `--output cohort.pgen` would be naming one member of a set
//! and silently getting two siblings they did not ask for; worse, a caller
//! whose `--output` was a `gs://` URI would have the two extra objects appear at
//! paths they never wrote down. So the flag names the *prefix* and `.pgen` is
//! refused with the correction spelled out.
//!
//! # Publication
//!
//! All three members are written to local staging first, then handed to
//! [`empiroar_storage::fileset::FilesetPublisher`], which publishes the
//! companions and then the `.pgen` last. A reader that tests for the `.pgen`
//! therefore never finds a fileset missing its `.pvar` — see that module for
//! what is and is not being claimed. [`ExistingFileset::Replace`] deletes the
//! old `.pgen` before the first companion is published.

use std::collections::HashSet;
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{BinaryArray, StringArray, UInt32Array};
use croaring::Bitmap;
use log::{debug, info, warn};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::export_calls::ExportCalls;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_call_serialization::serializers::PortableGenotypeSerializer;
use empiroar_genotype_io::genotype_call_serialization::traits::GenotypeSerializer;
use empiroar_genotype_io::parquet_utils::genotype_source::{
    apply_parquet_orientation_columns, genetic_entity_id_array, parquet_orientation_arrays,
};
use empiroar_genotype_io::parquet_utils::ordered_file_mappings;
use empiroar_genotype_io::sample_selection::{
    load_optional_sample_id_set, SampleFilterProvenance, SampleSelection,
};
use empiroar_identity::variant_utils::load_id_set_from_file;
use empiroar_storage::fileset::FilesetPublisher;
use empiroar_storage::StorageBackend;

use crate::encode::VariantCalls;
use crate::write::{PgenWriter, VariantIdentity};

/// What `--to pgen` was asked to do.
#[derive(Debug, Clone)]
pub struct PgenExportConfig {
    /// The ROAR dataset to read.
    pub input_path: String,
    /// The fileset **prefix**: `X` produces `X.pgen`, `X.pvar` and `X.psam`.
    pub output_prefix: String,
    /// Keep only these variant ids.
    pub variant_list_file: Option<String>,
    /// Keep only these samples; they become the exported cohort.
    pub include_samples_file: Option<String>,
    /// Drop these samples, applied after the include list.
    pub exclude_samples_file: Option<String>,
    /// Export only these chromosomes; `None` exports all of them.
    pub chromosomes: Option<Vec<String>>,
    /// What to do about a fileset already at `output_prefix`.
    pub existing: ExistingFileset,
}

/// What an export does about a fileset already at its prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingFileset {
    /// Refuse when any member is present.
    Refuse,
    /// Replace it: the old `.pgen` is deleted at publication, then the
    /// companions are published, then the new `.pgen` last.
    Replace,
}

/// What it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgenExportResult {
    pub variants_written: u32,
    /// Stored rows the export read and did not write: a genotype that failed to
    /// deserialize. Under a variant list the unlisted rows are not read at all,
    /// so they are not counted here, and an undecodable listed row is dropped
    /// with a warning rather than counted.
    pub variants_skipped: usize,
    pub samples_written: usize,
    pub pgen_path: String,
    pub pvar_path: String,
    pub psam_path: String,
}

/// The three members of a fileset at `prefix`.
fn member_paths(prefix: &str) -> (String, String, String) {
    (
        format!("{prefix}.pgen"),
        format!("{prefix}.pvar"),
        format!("{prefix}.psam"),
    )
}

/// Refuse an `--output` that names a member rather than the set.
fn validate_prefix(prefix: &str) -> Result<(), Box<dyn Error>> {
    for suffix in [".pgen", ".pvar", ".psam"] {
        if let Some(stem) = prefix.strip_suffix(suffix) {
            return Err(format!(
                "`--to pgen` writes a three-file set, so --output names the prefix rather than \
                 one member: pass `--output {stem}` and it will write {stem}.pgen, {stem}.pvar \
                 and {stem}.psam"
            )
            .into());
        }
    }
    Ok(())
}

/// Export a ROAR dataset to a PLINK 2 fileset.
///
/// Remote input reads consume the process's accepted storage policy
/// (local inputs need no setup); `storage` is the caller-provided output
/// backend.
pub fn run_export(
    config: &PgenExportConfig,
    storage: Arc<dyn StorageBackend>,
) -> Result<PgenExportResult, Box<dyn Error>> {
    let start = Instant::now();
    validate_prefix(&config.output_prefix)?;

    let (pgen_uri, pvar_uri, psam_uri) = member_paths(&config.output_prefix);
    // Claimed before the input is opened, so a run that would collide with an
    // existing fileset stops before reading anything.
    let companions = [pvar_uri.as_str(), psam_uri.as_str()];
    let publisher = match config.existing {
        ExistingFileset::Refuse => {
            FilesetPublisher::begin(&companions, &pgen_uri, Arc::clone(&storage))?
        }
        ExistingFileset::Replace => {
            FilesetPublisher::begin_replacing(&companions, &pgen_uri, Arc::clone(&storage))?
        }
    };

    let mut repo = ParquetGenotypeRepository::new(&config.input_path)?;
    repo.retain_chromosomes(config.chromosomes.as_deref())?;
    let entity_type = repo.genetic_entity_type();
    if !entity_type.requires_biological_alleles() {
        return Err(format!(
            "PGEN export requires biological ref/alt alleles; dataset entity type is \
             {entity_type} (no allele semantics)."
        )
        .into());
    }

    let source_sample_ids = &repo.metadata.sample_ids;
    let include_path = config.include_samples_file.as_deref();
    let exclude_path = config.exclude_samples_file.as_deref();
    let include_set = load_optional_sample_id_set(include_path)?;
    let exclude_set = load_optional_sample_id_set(exclude_path)?;
    let selection = SampleSelection::resolve(
        source_sample_ids,
        include_set.as_ref(),
        exclude_set.as_ref(),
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
    info!(
        "PGEN export: {} -> {} sample(s)",
        source_sample_ids.len(),
        kept_sample_ids.len()
    );

    let variant_set = load_optional_ids(config.variant_list_file.as_deref())?;

    // The storage-tier decode contract. `encoded_homs` is non-ALT when
    // `encoded_allele_flip` is set or `encoded_allele_is_alt` is false. An
    // unflipped minor-encoded row still stores ALT/ALT.
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let source_sample_count = source_sample_ids.len() as u32;

    let mut writer = PgenWriter::create(
        publisher.staged(&pgen_uri)?,
        publisher.staged(&pvar_uri)?,
        publisher.staged(&psam_uri)?,
        kept_sample_ids,
        repo.metadata.reference_used,
    )?;

    let mut decode_scratch = ETXRoaringGenotype::new(String::new());
    // Refilled per variant so the row loop allocates nothing.
    let mut calls = ProjectedCalls::default();
    let mut reindex_scratch: Vec<u32> = Vec::new();
    let exported_sample_count = kept_sample_ids.len() as u32;
    let mut variants_skipped = 0usize;

    let mut write_variant = |identity: VariantIdentity<'_>,
                             genotype: &ETXRoaringGenotype|
     -> Result<(), Box<dyn Error>> {
        let decoded =
            ExportCalls::decode(coding, genotype, source_sample_count, &mut decode_scratch)
                .map_err(|e| {
                    format!("Genotype coding mismatch for variant {}: {e}", identity.id)
                })?;

        calls.project(&decoded, &selection, &mut reindex_scratch);

        writer.write_variant(identity, calls.view(exported_sample_count))?;
        Ok(())
    };

    if let Some(wanted) = variant_set.as_ref() {
        // A list plans the read: only the partitions and row groups that can
        // hold a listed id are opened, instead of every one of them.
        let mut reader = repo.read_listed_variants(wanted)?;
        for rows in reader.by_ref() {
            for row in rows? {
                let metadata = row.metadata();
                write_variant(
                    VariantIdentity {
                        chrom: &metadata.chrom,
                        pos: metadata.pos,
                        id: &metadata.id,
                        ref_allele: &metadata.ref_allele,
                        alt_allele: &metadata.alt_allele,
                    },
                    row.genotype(),
                )?;
            }
        }
        reader.warn_unmatched();
    } else {
        let serializer = PortableGenotypeSerializer;
        let file_loader = repo.file_loader();
        // The same ordering function the PLINK, VCF and BGEN exporters use: two
        // exporters each sorting "the obvious way" is how two output formats of
        // one dataset come to disagree about variant order.
        for mapping in ordered_file_mappings(&repo.metadata.file_mappings) {
            let builder = file_loader.open_builder(&mapping.file_path)?;
            let reader = builder
                .build()
                .map_err(|e| format!("Failed to build reader for {}: {}", mapping.file_path, e))?;

            for batch_result in reader {
                let batch = batch_result.map_err(|e| format!("Failed to read batch: {e}"))?;

                let chrom_array = column::<StringArray>(&batch, "chrom")?;
                let pos_array = column::<UInt32Array>(&batch, "pos")?;
                let id_array = genetic_entity_id_array(&batch)
                    .ok_or("Missing or invalid genetic_entity_id/id column")?;
                let ref_array = column::<StringArray>(&batch, "ref")?;
                let alt_array = column::<StringArray>(&batch, "alt")?;
                let genotypes_array = column::<BinaryArray>(&batch, "genotypes")?;
                let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(&batch);

                for row in 0..batch.num_rows() {
                    let variant_id = id_array.value(row);
                    let Some(mut genotype) =
                        serializer.deserialize(genotypes_array.value(row), variant_id)
                    else {
                        // Counted, not merely logged: `written + skipped` is the
                        // summary's own accounting of every row it read.
                        variants_skipped += 1;
                        warn!("Failed to deserialize genotype for variant: {variant_id}");
                        continue;
                    };

                    apply_parquet_orientation_columns(
                        &mut genotype,
                        encoded_is_alt_col,
                        encoded_flip_col,
                        row,
                    );
                    write_variant(
                        VariantIdentity {
                            chrom: chrom_array.value(row),
                            pos: pos_array.value(row),
                            id: variant_id,
                            ref_allele: ref_array.value(row),
                            alt_allele: alt_array.value(row),
                        },
                        &genotype,
                    )?;
                }
            }
        }
    }

    let variants_written = writer.finish()?;
    publisher.publish()?;

    debug!(
        "PGEN export complete: {variants_written} variant(s) written, {variants_skipped} \
         skipped, {:.2?} elapsed",
        start.elapsed()
    );

    Ok(PgenExportResult {
        variants_written,
        variants_skipped,
        samples_written: kept_sample_ids.len(),
        pgen_path: pgen_uri,
        pvar_path: pvar_uri,
        psam_path: psam_uri,
    })
}

/// One variant's calls in the *exported* cohort's index space.
///
/// The encoder consumes roaring bitmaps rather than a dense call vector,
/// because a difflist is the ascending sample indices outside one category —
/// which is what a bitmap already is. Flattening to `Vec<HardCallCategory>`
/// here and having the encoder walk all N entries to rediscover the few that
/// matter would throw that away.
#[derive(Debug, Default)]
struct ProjectedCalls {
    hets: Bitmap,
    alt_homs: Bitmap,
    missings: Bitmap,
}

impl ProjectedCalls {
    /// Re-index one variant's decoded bitmaps into the exported cohort.
    ///
    /// The decode is over *stored* indices — a Tier-A complement is taken there
    /// — which is why the re-indexing happens here and not before.
    ///
    /// The identity selection, which is the common case, copies containers
    /// rather than samples: `clone_from` is a memcpy of roaring's own
    /// structure, against a per-sample rebuild for a real subset. Either way
    /// the result is trimmed to the exported width, because
    /// [`VariantCalls`]'s invariant is that no index reaches it — the encoder
    /// counts with `cardinality`, so a stray index from a corrupt row would
    /// inflate a count rather than merely being skipped.
    fn project(
        &mut self,
        decoded: &ExportCalls<'_>,
        selection: &SampleSelection,
        scratch: &mut Vec<u32>,
    ) {
        let exported_count = selection.kept_count() as u32;
        for (source, target) in [
            (decoded.hets(), &mut self.hets),
            (decoded.alt_homs(), &mut self.alt_homs),
            (decoded.missings(), &mut self.missings),
        ] {
            if selection.is_identity() {
                target.clone_from(source);
            } else {
                scratch.clear();
                scratch.extend(source.iter().filter_map(|s| selection.exported_index(s)));
                target.clear();
                target.add_many(scratch);
            }
            target.remove_range(exported_count..);
        }
    }

    fn view(&self, sample_count: u32) -> VariantCalls<'_> {
        VariantCalls {
            hets: &self.hets,
            alt_homs: &self.alt_homs,
            missings: &self.missings,
            sample_count,
        }
    }
}

fn column<'a, T: 'static>(
    batch: &'a arrow::record_batch::RecordBatch,
    name: &str,
) -> Result<&'a T, Box<dyn Error>> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .ok_or_else(|| format!("Missing or invalid '{name}' column").into())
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

    #[test]
    fn the_three_members_are_derived_from_the_prefix() {
        let (pgen, pvar, psam) = member_paths("gs://bucket/cohort/study");
        assert_eq!(pgen, "gs://bucket/cohort/study.pgen");
        assert_eq!(pvar, "gs://bucket/cohort/study.pvar");
        assert_eq!(psam, "gs://bucket/cohort/study.psam");
    }

    /// Naming a member rather than the set is the mistake every user will make
    /// once, having just written `--to bgen --output cohort.bgen`. The refusal
    /// has to spell out the corrected command, not merely say no.
    #[test]
    fn naming_a_member_instead_of_the_prefix_is_refused_with_the_correction() {
        for suffix in [".pgen", ".pvar", ".psam"] {
            let error = validate_prefix(&format!("out/cohort{suffix}"))
                .map(|_| String::new())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("--output out/cohort`"),
                "{suffix}: the refusal must show the corrected flag: {error}"
            );
            assert!(error.contains("out/cohort.pgen"), "{suffix}: {error}");
        }
    }

    fn export_into(dir: &tempfile::TempDir, existing: ExistingFileset) -> String {
        export_through(dir, existing, Arc::new(CountingStorage::default()))
    }

    fn export_through(
        dir: &tempfile::TempDir,
        existing: ExistingFileset,
        storage: Arc<CountingStorage>,
    ) -> String {
        let config = PgenExportConfig {
            input_path: "/missing/input.roar".to_owned(),
            output_prefix: dir.path().join("x").to_string_lossy().into_owned(),
            variant_list_file: None,
            include_samples_file: None,
            exclude_samples_file: None,
            chromosomes: None,
            existing,
        };
        run_export(&config, storage)
            .expect_err("the run must fail")
            .to_string()
    }

    /// Local storage that counts existence checks.
    #[derive(Default)]
    struct CountingStorage {
        inner: empiroar_storage::LocalStorageBackend,
        checks: std::sync::atomic::AtomicUsize,
    }

    type StorageResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

    impl CountingStorage {
        fn checks(&self) -> usize {
            self.checks.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn count(&self) {
            self.checks
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl StorageBackend for CountingStorage {
        fn exists(&self, path: &str) -> StorageResult<bool> {
            self.count();
            self.inner.exists(path)
        }
        fn file_exists(&self, path: &str) -> StorageResult<bool> {
            self.count();
            self.inner.file_exists(path)
        }
        fn is_directory(&self, path: &str) -> StorageResult<bool> {
            self.count();
            self.inner.is_directory(path)
        }
        fn list_directory(&self, path: &str) -> StorageResult<Vec<String>> {
            self.inner.list_directory(path)
        }
        fn create_dir_all(&self, path: &str) -> StorageResult<()> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> StorageResult<()> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(&self, path: &str, data: Vec<u8>) -> StorageResult<()> {
            self.inner.write_file(path, data)
        }
        fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source: &str,
            destination: &std::path::Path,
        ) -> StorageResult<()> {
            self.inner.copy_file_to_local(source, destination)
        }
        fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(&self, prefix: &str) -> StorageResult<Vec<String>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
        fn write_file_conditional(
            &self,
            path: &str,
            data: Vec<u8>,
            expected: Option<&empiroar_storage::ObjectVersion>,
        ) -> Result<empiroar_storage::ObjectVersion, empiroar_storage::ConditionalWriteError>
        {
            self.inner.write_file_conditional(path, data, expected)
        }
    }

    /// `--to pgen`'s whole target check is the publisher's: three existence
    /// checks, whether the target is fresh or already there.
    #[test]
    fn the_target_costs_three_existence_checks_fresh_or_existing() {
        let fresh = tempfile::tempdir().unwrap();
        let storage = Arc::new(CountingStorage::default());
        let error = export_through(&fresh, ExistingFileset::Refuse, storage.clone());
        assert!(!error.contains("existing fileset"), "fresh: {error}");
        assert_eq!(storage.checks(), 3);

        let existing = tempfile::tempdir().unwrap();
        for member in ["x.pgen", "x.pvar", "x.psam"] {
            std::fs::write(existing.path().join(member), b"old").unwrap();
        }
        let storage = Arc::new(CountingStorage::default());
        let error = export_through(&existing, ExistingFileset::Refuse, storage.clone());
        assert!(error.contains("existing fileset"), "{error}");
        assert_eq!(storage.checks(), 3);
    }

    /// The input path does not exist, so an error naming the existing member
    /// proves the target was refused before the input was opened.
    #[test]
    fn an_existing_member_is_refused_before_the_input_is_opened() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.pvar"), b"old").unwrap();

        let error = export_into(&dir, ExistingFileset::Refuse);
        assert!(error.contains("x.pvar"), "{error}");
        assert!(!error.contains("missing"), "{error}");
    }

    #[test]
    fn a_replacing_export_that_fails_before_publishing_leaves_the_old_fileset() {
        let dir = tempfile::tempdir().unwrap();
        for member in ["x.pgen", "x.pvar", "x.psam"] {
            std::fs::write(dir.path().join(member), b"old").unwrap();
        }

        export_into(&dir, ExistingFileset::Replace);
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["x.pgen", "x.psam", "x.pvar"]);
        assert_eq!(std::fs::read(dir.path().join("x.pgen")).unwrap(), b"old");
    }

    #[test]
    fn a_prefix_that_merely_contains_a_member_suffix_is_accepted() {
        // `.pgen` in the middle of a directory name is not the same mistake.
        validate_prefix("out/pgen_exports/cohort").expect("a bare prefix must be accepted");
        validate_prefix("out/cohort.v2").expect("a dotted prefix must be accepted");
    }
}
