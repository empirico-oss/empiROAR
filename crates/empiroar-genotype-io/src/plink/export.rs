//! PLINK export module for converting Roar parquet datasets to PLINK1 format.

use std::cell::RefCell;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use arrow::array::{BinaryArray, StringArray, UInt32Array};
use log::{debug, info, warn};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

use crate::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use crate::genotype_call_serialization::serializers::PortableGenotypeSerializer;
use crate::genotype_call_serialization::traits::GenotypeSerializer;
use crate::parquet_utils::genotype_source::{
    apply_parquet_orientation_columns, parquet_orientation_arrays,
};
use crate::parquet_utils::ordered_file_mappings;
use crate::plink::utils::PLINK_MAGIC;
use crate::sample_selection::{load_sample_id_set, SampleFilterProvenance, SampleSelection};
use crate::variant_list::VariantList;
use crate::variant_row_filter::{VariantFilterStats, VariantRowFilter};

thread_local! {
    /// Tier-A export scratch genotype; one per rayon worker thread.
    static EXPORT_SCRATCH_GENOTYPE_POOL: RefCell<empiroar_core::genetic_utils::ETXRoaringGenotype> =
        RefCell::new(empiroar_core::genetic_utils::ETXRoaringGenotype::new(String::new()));

    /// Reusable PLINK BED bytes buffer; capacity is retained across variants.
    static PLINK_BYTES_POOL: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone)]
pub struct PlinkExportConfig {
    pub input_path: String,
    pub output_prefix: String,
    pub num_threads: usize,
    pub variant_list_file: Option<String>,
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    pub max_missingness: Option<f64>,
    pub min_hwe_pvalue: Option<f64>,
    pub filter_sample_set_file: Option<String>,
    /// Export only these chromosomes; `None` exports all of them.
    pub chromosomes: Option<Vec<String>>,
}

#[derive(Debug)]
pub struct PlinkExportResult {
    pub variants_written: usize,
    pub sample_count: usize,
    pub elapsed_seconds: f64,
    pub bed_path: String,
    pub bim_path: String,
    pub fam_path: String,
}

pub struct PlinkExporter {
    config: PlinkExportConfig,
    variant_filter: Option<Arc<dyn VariantRowFilter>>,
}

impl PlinkExporter {
    pub fn new(config: PlinkExportConfig) -> Self {
        Self {
            config,
            variant_filter: None,
        }
    }

    pub fn with_variant_filter(mut self, filter: Arc<dyn VariantRowFilter>) -> Self {
        self.variant_filter = Some(filter);
        self
    }

    pub fn execute(&self) -> Result<PlinkExportResult, Box<dyn Error>> {
        if empiroar_storage::is_remote(&self.config.output_prefix) {
            return Err("PLINK export currently supports local filesystem output only".into());
        }

        let start_time = Instant::now();
        let mut repo = ParquetGenotypeRepository::new(&self.config.input_path)?;
        repo.retain_chromosomes(self.config.chromosomes.as_deref())?;
        let entity_type = repo.genetic_entity_type();
        if !entity_type.requires_biological_alleles() {
            return Err(format!(
                "PLINK export requires biological ref/alt alleles; dataset entity type is \
                 {entity_type} (no allele semantics). Refusing to emit placeholder alleles."
            )
            .into());
        }
        let source_sample_ids = repo.metadata.sample_ids.clone();
        let minor_allele_encoded = repo.metadata.minor_allele_encoded;
        let filter_path = self.config.filter_sample_set_file.as_deref();
        // Load before any output path is created. An empty filter file errors
        // here, with the path, and leaves no `.bed`.
        let filter_sample_ids = filter_path.map(load_sample_id_set).transpose()?;
        let sample_selection = SampleSelection::resolve(
            &source_sample_ids,
            filter_sample_ids.as_ref(),
            None,
            filter_path.map(|path| SampleFilterProvenance {
                flag: "--filter-samples",
                path,
            }),
            None,
        )?;
        let sample_count = sample_selection.kept_count();
        if !sample_selection.is_identity() {
            info!(
                "Sample filtering: {} -> {} samples",
                source_sample_ids.len(),
                sample_count
            );
        }
        let variant_filter = self.variant_filter.clone();
        let variant_list = self
            .config
            .variant_list_file
            .as_deref()
            .map(VariantList::load)
            .transpose()?;
        let mut variant_list_matcher = variant_list.as_ref().map(VariantList::matcher);
        let (bed_path, bim_path, fam_path) = output_paths(&self.config.output_prefix);

        create_parent_dirs(&[&bed_path, &bim_path, &fam_path])?;
        write_fam_file(&fam_path, sample_selection.kept_sample_ids())?;

        let mut bed_writer = BufWriter::new(File::create(&bed_path)?);
        bed_writer.write_all(&PLINK_MAGIC)?;
        let mut bim_writer = BufWriter::new(File::create(&bim_path)?);

        let parallelism = self.config.num_threads.max(1);
        let pool = ThreadPoolBuilder::new().num_threads(parallelism).build()?;
        let mut variants_written = 0usize;
        let mut aggregated_filter_stats = VariantFilterStats::default();

        // One row of output: counts the filter's verdict, then appends the `.bim`
        // and `.bed` records when the row passed. Both read paths feed it so the
        // two cannot disagree about what a written variant looks like.
        let mut emit =
            |record: FilteredEncodedRecord, row: RowIdentity<'_>| -> Result<(), Box<dyn Error>> {
                if let Some(matcher) = variant_list_matcher.as_mut() {
                    matcher.observe(row.id);
                }
                if let Some(stats) = record.filter_stats.as_ref() {
                    aggregated_filter_stats.merge(stats);
                }

                if let Some(bed_bytes) = record.encoded {
                    let (a1, a2) = if minor_allele_encoded {
                        // Tier A: export stored label alleles as PLINK A1=alt, A2=ref.
                        (row.alt_allele, row.ref_allele)
                    } else {
                        plink_bim_alleles(
                            row.ref_allele,
                            row.alt_allele,
                            Some(record.encoded_allele_is_alt),
                        )
                    };
                    write_bim_line(&mut bim_writer, row.chrom, row.id, row.pos, a1, a2)?;
                    bed_writer.write_all(&bed_bytes)?;
                    variants_written += 1;
                }
                Ok(())
            };

        if let Some(list) = variant_list.as_ref() {
            // A list plans the read: only the partitions and row groups that can
            // hold a listed id are opened, instead of every one of them. Rows
            // arrive deserialized with their orientation applied.
            for rows in repo.read_listed_variants(list.ids())? {
                let rows = rows?;
                let records = pool.install(|| {
                    let batch_filter = variant_filter.clone();
                    rows.par_iter()
                        .map(|row| {
                            let genotype = row.genotype();
                            let (encoded, filter_stats) = filter_and_encode_variant(
                                genotype,
                                &sample_selection,
                                batch_filter.as_deref(),
                                minor_allele_encoded,
                                genotype.encoded_allele_flip(),
                            );
                            FilteredEncodedRecord {
                                encoded,
                                filter_stats,
                                encoded_allele_is_alt: genotype.encoded_allele_is_alt(),
                            }
                        })
                        .collect::<Vec<FilteredEncodedRecord>>()
                });
                for (row, record) in rows.iter().zip(records) {
                    let metadata = row.metadata();
                    emit(
                        record,
                        RowIdentity {
                            chrom: &metadata.chrom,
                            id: &metadata.id,
                            pos: metadata.pos,
                            ref_allele: &metadata.ref_allele,
                            alt_allele: &metadata.alt_allele,
                        },
                    )?;
                }
            }
        } else {
            let file_loader = repo.file_loader();
            for mapping in ordered_file_mappings(&repo.metadata.file_mappings) {
                let builder = file_loader.open_builder(&mapping.file_path)?;
                let reader = builder.build().map_err(|e| {
                    format!("Failed to build reader for {}: {}", mapping.file_path, e)
                })?;

                for batch_result in reader {
                    let batch = batch_result.map_err(|e| format!("Failed to read batch: {}", e))?;
                    let chrom_array = batch
                        .column_by_name("chrom")
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .ok_or("Missing or invalid 'chrom' column")?;
                    let pos_array = batch
                        .column_by_name("pos")
                        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
                        .ok_or("Missing or invalid 'pos' column")?;
                    let id_array =
                        crate::parquet_utils::genotype_source::genetic_entity_id_array(&batch)
                            .ok_or("Missing or invalid genetic_entity_id/id column")?;
                    let ref_array = batch
                        .column_by_name("ref")
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .ok_or("Missing or invalid 'ref' column")?;
                    let alt_array = batch
                        .column_by_name("alt")
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .ok_or("Missing or invalid 'alt' column")?;
                    let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(&batch);
                    let genotypes_array = batch
                        .column_by_name("genotypes")
                        .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
                        .ok_or("Missing or invalid 'genotypes' column")?;

                    let serializer = PortableGenotypeSerializer;
                    let records = pool.install(|| {
                        let batch_filter = variant_filter.clone();
                        (0..batch.num_rows())
                            .into_par_iter()
                            .map(|i| {
                                let variant_id = id_array.value(i);
                                let mut genotype = match serializer
                                    .deserialize(genotypes_array.value(i), variant_id)
                                {
                                    Some(g) => g,
                                    None => {
                                        warn!(
                                            "Skipping variant with undecodable genotype: {}",
                                            variant_id
                                        );
                                        return FilteredEncodedRecord::skip_undecodable();
                                    }
                                };
                                apply_parquet_orientation_columns(
                                    &mut genotype,
                                    encoded_is_alt_col,
                                    encoded_flip_col,
                                    i,
                                );

                                let (encoded, filter_stats) = filter_and_encode_variant(
                                    &genotype,
                                    &sample_selection,
                                    batch_filter.as_deref(),
                                    minor_allele_encoded,
                                    genotype.encoded_allele_flip(),
                                );
                                FilteredEncodedRecord {
                                    encoded,
                                    filter_stats,
                                    encoded_allele_is_alt: genotype.encoded_allele_is_alt(),
                                }
                            })
                            .collect::<Vec<FilteredEncodedRecord>>()
                    });

                    for (i, record) in records.into_iter().enumerate() {
                        emit(
                            record,
                            RowIdentity {
                                chrom: chrom_array.value(i),
                                id: id_array.value(i),
                                pos: pos_array.value(i),
                                ref_allele: ref_array.value(i),
                                alt_allele: alt_array.value(i),
                            },
                        )?;
                    }
                }
            }
        }

        bed_writer.flush()?;
        bim_writer.flush()?;
        drop((bed_writer, bim_writer));

        if let Some(matcher) = variant_list_matcher {
            let described = matcher.finish_planned(|| {
                let example = repo.first_variant_id().unwrap_or_else(|error| {
                    warn!("Could not read an example input variant ID: {error}");
                    None
                });
                (repo.metadata.total_entity_count, example)
            });
            if let Err(err) = described {
                for path in [&bed_path, &bim_path, &fam_path] {
                    if let Err(remove) = std::fs::remove_file(path) {
                        warn!("Could not remove the empty export file {path}: {remove}");
                    }
                }
                return Err(err);
            }
        }

        let elapsed_seconds = start_time.elapsed().as_secs_f64();
        if variant_filter.is_some() {
            info!(
                "ROAR->PLINK variant filter stats: total input {}, passed {}, filtered {} ({})",
                aggregated_filter_stats.total_input,
                aggregated_filter_stats.passed,
                aggregated_filter_stats.total_filtered(),
                aggregated_filter_stats.to_filter_tally()
            );
        }
        debug!(
            "PLINK export complete: {} variants, {} samples, {:.2}s (threads={})",
            variants_written, sample_count, elapsed_seconds, self.config.num_threads
        );
        Ok(PlinkExportResult {
            variants_written,
            sample_count,
            elapsed_seconds,
            bed_path,
            bim_path,
            fam_path,
        })
    }
}

fn output_paths(output_prefix: &str) -> (String, String, String) {
    (
        format!("{}.bed", output_prefix),
        format!("{}.bim", output_prefix),
        format!("{}.fam", output_prefix),
    )
}

fn create_parent_dirs(paths: &[&str]) -> Result<(), Box<dyn Error>> {
    for path in paths {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
    }
    Ok(())
}

#[derive(Debug)]
struct FilteredEncodedRecord {
    encoded: Option<Vec<u8>>,
    filter_stats: Option<VariantFilterStats>,
    encoded_allele_is_alt: bool,
}

/// Where one exported row sits, borrowed from whichever read produced it.
struct RowIdentity<'a> {
    chrom: &'a str,
    id: &'a str,
    pos: u32,
    ref_allele: &'a str,
    alt_allele: &'a str,
}

impl FilteredEncodedRecord {
    fn skip_undecodable() -> Self {
        Self {
            encoded: None,
            filter_stats: None,
            encoded_allele_is_alt: true,
        }
    }
}

/// Decode one stored variant into the exported cohort's `.bed` bytes, dropping
/// it if the QC filter rejects it.
///
/// The cohort's two widths both come from `sample_selection`, and deliberately:
/// Tier-A orientation is a complement over *stored* indices while the packed
/// record is *exported* width, and a caller free to pass those separately can
/// pair one dataset's selection with another's sample count — which inverts
/// hom-ref and hom-alt with nothing raising an error.
fn filter_and_encode_variant(
    genotype: &empiroar_core::genetic_utils::ETXRoaringGenotype,
    sample_selection: &SampleSelection,
    variant_filter: Option<&dyn VariantRowFilter>,
    minor_allele_encoded: bool,
    encoded_allele_flip: bool,
) -> (Option<Vec<u8>>, Option<VariantFilterStats>) {
    EXPORT_SCRATCH_GENOTYPE_POOL.with(|scratch_cell| {
        PLINK_BYTES_POOL.with(|bytes_cell| {
            let mut scratch = scratch_cell.borrow_mut();
            let export_genotype = if minor_allele_encoded {
                genotype_for_plink_export(
                    genotype,
                    minor_allele_encoded,
                    encoded_allele_flip,
                    sample_selection.source_count() as u32,
                    &mut scratch,
                )
            } else {
                genotype
            };

            let encode_passing =
                |export_genotype: &empiroar_core::genetic_utils::ETXRoaringGenotype| {
                    let mut pooled = bytes_cell.borrow_mut();
                    encode_variant_to_plink_bytes_into(
                        export_genotype,
                        sample_selection,
                        &mut pooled,
                    );
                    let mut encoded = Vec::new();
                    std::mem::swap(&mut encoded, &mut *pooled);
                    encoded
                };

            if let Some(filter) = variant_filter {
                let (passes, stats) = filter.passes_filter(export_genotype);
                if !passes {
                    return (None, Some(stats));
                }
                return (Some(encode_passing(export_genotype)), Some(stats));
            }

            (Some(encode_passing(export_genotype)), None)
        })
    })
}

/// Map Tier A minor-encoded storage bitmaps to alt-coded PLINK A1 homs for export.
fn genotype_for_plink_export<'a>(
    genotype: &'a empiroar_core::genetic_utils::ETXRoaringGenotype,
    minor_allele_encoded: bool,
    encoded_allele_flip: bool,
    master_n_samples: u32,
    scratch: &'a mut empiroar_core::genetic_utils::ETXRoaringGenotype,
) -> &'a empiroar_core::genetic_utils::ETXRoaringGenotype {
    if minor_allele_encoded {
        empiroar_core::genotype_orientation::alt_coded_view_for_tier_a(
            genotype,
            encoded_allele_flip,
            master_n_samples,
            scratch,
        );
        scratch
    } else {
        genotype
    }
}

fn write_fam_file(path: &str, sample_ids: &[String]) -> Result<(), Box<dyn Error>> {
    let mut writer = BufWriter::new(File::create(path)?);
    for sample_id in sample_ids {
        write_fam_line(&mut writer, sample_id)?;
    }
    writer.flush()?;
    Ok(())
}

fn write_fam_line(writer: &mut dyn Write, sample_id: &str) -> Result<(), Box<dyn Error>> {
    writeln!(writer, "0\t{}\t0\t0\t0\t-9", sample_id)?;
    Ok(())
}

fn plink_bim_alleles<'a>(
    ref_allele: &'a str,
    alt_allele: &'a str,
    encoded_allele_is_alt: Option<bool>,
) -> (&'a str, &'a str) {
    match encoded_allele_is_alt {
        None => (ref_allele, alt_allele),
        Some(true) => (alt_allele, ref_allele),
        Some(false) => (ref_allele, alt_allele),
    }
}

fn write_bim_line(
    writer: &mut dyn Write,
    chrom: &str,
    variant_id: &str,
    pos: u32,
    ref_allele: &str,
    alt_allele: &str,
) -> Result<(), Box<dyn Error>> {
    writeln!(
        writer,
        "{}\t{}\t0\t{}\t{}\t{}",
        chrom_for_bim(chrom),
        variant_id,
        pos,
        ref_allele,
        alt_allele
    )?;
    Ok(())
}

fn chrom_for_bim(chrom: &str) -> String {
    chrom.strip_prefix("chr").unwrap_or(chrom).to_string()
}

/// Pack one variant's calls into PLINK1 `.bed` bytes for the exported cohort.
///
/// The sample subset is applied here rather than by rewriting the genotype's
/// bitmaps, for two reasons. It allocates nothing — each bitmap is walked once
/// and translated in flight — and, more importantly, it lands strictly *after*
/// the QC filter has seen the variant. `ConvertVariantFilter` holds its
/// `SampleSet` in the dataset's original index space, so re-indexing before
/// `passes_filter` would silently compute every threshold against the wrong
/// samples.
fn encode_variant_to_plink_bytes_into(
    genotype: &empiroar_core::genetic_utils::ETXRoaringGenotype,
    sample_selection: &SampleSelection,
    bytes: &mut Vec<u8>,
) {
    let sample_count = sample_selection.kept_count();
    let bytes_per_variant = sample_count.div_ceil(4);
    bytes.resize(bytes_per_variant, 0xFF);

    // Order matters: missing overrides het/alt if bitmaps overlap unexpectedly.
    // The mapping is injective, so translation preserves that resolution.
    for sample_idx in genotype.encoded_homs.iter() {
        if let Some(exported_idx) = sample_selection.exported_index(sample_idx) {
            set_plink_code(bytes, exported_idx as usize, 0b00);
        }
    }
    for sample_idx in genotype.hets.iter() {
        if let Some(exported_idx) = sample_selection.exported_index(sample_idx) {
            set_plink_code(bytes, exported_idx as usize, 0b10);
        }
    }
    for sample_idx in genotype.missings.iter() {
        if let Some(exported_idx) = sample_selection.exported_index(sample_idx) {
            set_plink_code(bytes, exported_idx as usize, 0b01);
        }
    }

    let remainder = sample_count % 4;
    if remainder != 0 {
        let keep_mask = (1u8 << (remainder * 2)) - 1;
        if let Some(last_byte) = bytes.last_mut() {
            *last_byte &= keep_mask;
        }
    }
}

fn set_plink_code(bytes: &mut [u8], sample_idx: usize, code: u8) {
    let byte_idx = sample_idx / 4;
    let bit_offset = (sample_idx % 4) * 2;
    let clear_mask = !(0b11u8 << bit_offset);
    bytes[byte_idx] = (bytes[byte_idx] & clear_mask) | (code << bit_offset);
}

#[cfg(test)]
mod tests {
    use super::{
        chrom_for_bim, encode_variant_to_plink_bytes_into, filter_and_encode_variant,
        genotype_for_plink_export, plink_bim_alleles, write_bim_line, write_fam_line,
    };
    use crate::parquet_utils::{ordered_file_mappings, ChromosomeFileMapping};
    use crate::sample_selection::SampleSelection;
    use crate::variant_row_filter::{VariantFilterCriteria, VariantFilterStats, VariantRowFilter};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::encode_to_minor_allele_into;
    use std::collections::HashSet;

    /// An all-samples selection of `sample_count` samples, for encoder tests
    /// that care about packing rather than about who is in the cohort.
    fn identity_selection(sample_count: usize) -> SampleSelection {
        let ids: Vec<String> = (0..sample_count).map(|i| format!("s{i}")).collect();
        SampleSelection::all(&ids)
    }

    fn encode_variant_to_plink_bytes(
        genotype: &ETXRoaringGenotype,
        sample_count: usize,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        encode_variant_to_plink_bytes_into(genotype, &identity_selection(sample_count), &mut bytes);
        bytes
    }

    fn variant_with(
        id: &str,
        hets: &[u32],
        alt_homs: &[u32],
        missings: &[u32],
        encoded_allele_is_alt: bool,
    ) -> ETXRoaringGenotype {
        let mut genotype = ETXRoaringGenotype::new(id.to_string());
        genotype.hets.add_many(hets);
        genotype.encoded_homs.add_many(alt_homs);
        genotype.missings.add_many(missings);
        genotype.set_encoded_allele_is_alt(encoded_allele_is_alt);
        genotype
    }

    fn file_mapping(chrom: &str, min_pos: u32, file_path: &str) -> ChromosomeFileMapping {
        ChromosomeFileMapping {
            chrom: chrom.to_string(),
            min_pos,
            max_pos: min_pos.saturating_add(1000),
            file_path: file_path.to_string(),
            row_count: 0,
        }
    }

    struct VariantListFilter {
        variant_ids: HashSet<String>,
    }

    impl VariantRowFilter for VariantListFilter {
        fn passes_filter(&self, genotype: &ETXRoaringGenotype) -> (bool, VariantFilterStats) {
            let mut stats = VariantFilterStats::default();
            stats.total_input = 1;
            if !self.variant_ids.contains(&genotype.variant_id) {
                stats.rejected_by_variant_list = 1;
                return (false, stats);
            }
            stats.passed = 1;
            (true, stats)
        }

        fn filter_criteria(&self) -> VariantFilterCriteria {
            VariantFilterCriteria {
                min_mac: None,
                max_mac: None,
                min_maf: None,
                max_maf: None,
                max_missingness: None,
                min_hwe_pvalue: None,
                variant_list_file: None,
                variant_list_count: Some(self.variant_ids.len()),
                regions: None,
            }
        }

        fn sample_set_id(&self) -> &str {
            "test"
        }
    }

    #[test]
    fn encodes_plink_bytes_in_sample_index_order() {
        let mut genotype = ETXRoaringGenotype::new("chr1:1:A:T".to_string());
        genotype.hets.add(0);
        genotype.encoded_homs.add(1);
        genotype.missings.add(2);
        genotype.hets.add(4);

        let bytes = encode_variant_to_plink_bytes(&genotype, 5);
        assert_eq!(bytes, vec![0b1101_0010, 0b0000_0010]);
    }

    #[test]
    fn writes_expected_fam_line() {
        let mut output = Vec::<u8>::new();
        write_fam_line(&mut output, "SAMPLE_001").expect("fam write should succeed");
        let line = String::from_utf8(output).expect("utf8");
        assert_eq!(line, "0\tSAMPLE_001\t0\t0\t0\t-9\n");
    }

    #[test]
    fn writes_expected_bim_line() {
        let mut output = Vec::<u8>::new();
        write_bim_line(&mut output, "chr21", "chr21:1000:A:T", 1000, "A", "T")
            .expect("bim write should succeed");
        let line = String::from_utf8(output).expect("utf8");
        assert_eq!(line, "21\tchr21:1000:A:T\t0\t1000\tA\tT\n");
    }

    #[test]
    fn missing_overrides_other_bitmaps_when_overlapping() {
        let mut genotype = ETXRoaringGenotype::new("chr1:2:A:G".to_string());
        genotype.encoded_homs.add(0);
        genotype.hets.add(0);
        genotype.missings.add(0);

        let bytes = encode_variant_to_plink_bytes(&genotype, 1);
        assert_eq!(bytes, vec![0b0000_0001]);
    }

    #[test]
    fn filter_and_encode_variant_respects_variant_list() {
        let filter = VariantListFilter {
            variant_ids: HashSet::from(["chr1:10:A:G".to_string()]),
        };
        let sample_count = 2;

        let mut keep = ETXRoaringGenotype::new("chr1:10:A:G".to_string());
        keep.hets.add(0);
        let (keep_encoded, keep_stats) = filter_and_encode_variant(
            &keep,
            &identity_selection(sample_count),
            Some(&filter as &dyn VariantRowFilter),
            false,
            false,
        );
        assert!(keep_encoded.is_some());
        assert_eq!(keep_stats.expect("stats should exist").passed, 1);

        let mut drop = ETXRoaringGenotype::new("chr1:11:C:T".to_string());
        drop.hets.add(1);
        let (drop_encoded, drop_stats) = filter_and_encode_variant(
            &drop,
            &identity_selection(sample_count),
            Some(&filter as &dyn VariantRowFilter),
            false,
            false,
        );
        assert!(drop_encoded.is_none());
        assert_eq!(
            drop_stats
                .expect("stats should exist")
                .rejected_by_variant_list,
            1
        );
    }

    #[test]
    fn filter_and_encode_variant_respects_swapped_orientation_for_mac() {
        use croaring::Bitmap;
        use empiroar_core::genotype_orientation::orientation_aware_counts;

        struct MinMacFilter {
            min_mac: u32,
            sample_count: u32,
        }

        impl VariantRowFilter for MinMacFilter {
            fn passes_filter(&self, genotype: &ETXRoaringGenotype) -> (bool, VariantFilterStats) {
                let mut stats = VariantFilterStats::default();
                stats.total_input = 1;
                let valid = Bitmap::from_range(0..self.sample_count);
                let (n_het, n_hom_alt, _) =
                    orientation_aware_counts(genotype, &valid, genotype.encoded_allele_is_alt());
                let mac = n_het + 2 * n_hom_alt;
                if mac < self.min_mac as u64 {
                    stats.rejected_by_mac = 1;
                    return (false, stats);
                }
                stats.passed = 1;
                (true, stats)
            }

            fn filter_criteria(&self) -> VariantFilterCriteria {
                VariantFilterCriteria {
                    min_mac: Some(self.min_mac),
                    max_mac: None,
                    min_maf: None,
                    max_maf: None,
                    max_missingness: None,
                    min_hwe_pvalue: None,
                    variant_list_file: None,
                    variant_list_count: None,
                    regions: None,
                }
            }

            fn sample_set_id(&self) -> &str {
                "test"
            }
        }

        let sample_count = 4u32;
        let filter = MinMacFilter {
            min_mac: 1,
            sample_count,
        };

        // PLINK A1 homs in encoded_homs; encoded_allele_is_alt=false => A1 is REF.
        let mut swapped = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
        for sample_idx in 0..sample_count {
            swapped.encoded_homs.add(sample_idx);
        }
        swapped.set_encoded_allele_is_alt(false);

        let (encoded, stats) = filter_and_encode_variant(
            &swapped,
            &identity_selection(sample_count as usize),
            Some(&filter as &dyn VariantRowFilter),
            false,
            false,
        );
        assert!(
            encoded.is_none(),
            "swapped Tier B variant with MAC=0 should be filtered out"
        );
        assert_eq!(stats.expect("stats should exist").rejected_by_mac, 1);

        let mut misoriented = swapped.clone();
        misoriented.set_encoded_allele_is_alt(true);
        let (wrong_encoded, wrong_stats) = filter_and_encode_variant(
            &misoriented,
            &identity_selection(sample_count as usize),
            Some(&filter as &dyn VariantRowFilter),
            false,
            false,
        );
        assert!(
            wrong_encoded.is_some(),
            "wrong orientation would incorrectly pass min_mac filter"
        );
        assert_eq!(wrong_stats.expect("stats should exist").passed, 1);
    }

    #[test]
    fn plink_bim_alleles_assigns_tier_b_a1_from_orientation() {
        assert_eq!(plink_bim_alleles("A", "G", None), ("A", "G"));
        assert_eq!(plink_bim_alleles("A", "G", Some(true)), ("G", "A"));
        assert_eq!(plink_bim_alleles("A", "G", Some(false)), ("A", "G"));
    }

    #[test]
    fn chrom_for_bim_strips_chr_prefix_only() {
        assert_eq!(chrom_for_bim("chr21"), "21");
        assert_eq!(chrom_for_bim("21"), "21");
        assert_eq!(chrom_for_bim("chrX"), "X");
    }

    #[test]
    /// Replaces `ordered_file_mappings_preserves_order_when_all_entries_valid`,
    /// which asserted the defect: it pinned metadata order as export order for
    /// any input that merely *looked* valid, and after a concurrent convert that
    /// order is the partitions' arrival order.
    fn a_valid_looking_metadata_order_is_still_sorted() {
        let mappings = vec![
            file_mapping("chr2", 200, "chr2.parquet"),
            file_mapping("chr1", 100, "chr1.parquet"),
        ];
        let ordered = ordered_file_mappings(&mappings);
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0].file_path, "chr1.parquet");
        assert_eq!(ordered[1].file_path, "chr2.parquet");
    }

    /// The property that matters, stated directly: the result is a function of
    /// the *set* of partitions, not of the order they arrived in. Every
    /// permutation of one input must export identically, which is what makes two
    /// runs of the same convert byte-comparable.
    #[test]
    fn the_export_order_does_not_depend_on_the_metadata_order() {
        let mappings = vec![
            file_mapping("chr1", 100, "a.parquet"),
            file_mapping("chr1", 250, "b.parquet"),
            file_mapping("chr2", 10, "c.parquet"),
            file_mapping("chr10", 50, "d.parquet"),
            file_mapping("chrX", 1, "e.parquet"),
        ];
        let expected: Vec<String> = ordered_file_mappings(&mappings)
            .iter()
            .map(|m| m.file_path.clone())
            .collect();
        assert_eq!(
            expected,
            vec![
                "a.parquet",
                "b.parquet",
                "c.parquet",
                "d.parquet",
                "e.parquet"
            ],
            "chromosome order is canonical, not lexicographic: chr2 before chr10"
        );

        // Every rotation, plus the reversal: enough permutations that a sort key
        // depending on input position could not survive all of them.
        for shift in 1..mappings.len() {
            let mut rotated = mappings.clone();
            rotated.rotate_left(shift);
            let got: Vec<String> = ordered_file_mappings(&rotated)
                .iter()
                .map(|m| m.file_path.clone())
                .collect();
            assert_eq!(got, expected, "rotation by {shift} must export identically");
        }
        let mut reversed = mappings.clone();
        reversed.reverse();
        let got: Vec<String> = ordered_file_mappings(&reversed)
            .iter()
            .map(|m| m.file_path.clone())
            .collect();
        assert_eq!(got, expected, "reversal must export identically");
    }

    /// Two partitions of one chromosome sharing a start position is unusual but
    /// legal, and `min_pos` alone leaves their relative order to the sort's
    /// stability — i.e. to the input order this function exists to ignore.
    #[test]
    fn partitions_sharing_a_start_position_are_separated_by_path() {
        let forward = vec![
            file_mapping("chr1", 100, "shard_b.parquet"),
            file_mapping("chr1", 100, "shard_a.parquet"),
        ];
        let mut backward = forward.clone();
        backward.reverse();
        for mappings in [forward, backward] {
            let ordered = ordered_file_mappings(&mappings);
            assert_eq!(ordered[0].file_path, "shard_a.parquet");
            assert_eq!(ordered[1].file_path, "shard_b.parquet");
        }
    }

    #[test]
    fn unusable_mappings_are_dropped_and_the_rest_sorted() {
        let mappings = vec![
            file_mapping("", 1, "missing_chrom.parquet"),
            file_mapping("chr2", 200, "chr2.parquet"),
            file_mapping("chr10", 50, "chr10.parquet"),
            ChromosomeFileMapping {
                chrom: "chr1".to_string(),
                min_pos: 300,
                max_pos: 400,
                file_path: String::new(),
                row_count: 0,
            },
            file_mapping("chr1", 100, "chr1_early.parquet"),
            file_mapping("chr1", 250, "chr1_late.parquet"),
        ];
        let ordered = ordered_file_mappings(&mappings);
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered[0].file_path, "chr1_early.parquet");
        assert_eq!(ordered[1].file_path, "chr1_late.parquet");
        assert_eq!(ordered[2].file_path, "chr2.parquet");
        assert_eq!(ordered[3].file_path, "chr10.parquet");
    }

    #[test]
    fn genotype_for_plink_export_passthrough_when_not_tier_a() {
        let genotype = variant_with("chr1:1:A:G", &[0], &[1], &[], true);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let export = genotype_for_plink_export(&genotype, false, false, 2, &mut scratch);
        assert!(std::ptr::eq(export, &genotype));
    }

    #[test]
    fn tier_a_export_round_trip_recover_alt_major_plink_bytes() {
        let alt_major = variant_with("chr1:1:A:G", &[1], &[0, 2], &[], true);
        let sample_count = 3usize;
        let master_n_samples = sample_count as u32;
        let golden = encode_variant_to_plink_bytes(&alt_major, sample_count);
        assert_eq!(
            golden,
            vec![0b0000_1000],
            "sanity: hom-alt/het/hom-alt layout for three samples (partial-byte mask applied)"
        );

        let mut minor_encoded = ETXRoaringGenotype::new(String::new());
        let flip = encode_to_minor_allele_into(
            &alt_major,
            true,
            None,
            master_n_samples,
            &mut minor_encoded,
        );
        assert!(
            flip,
            "alt-major fixture should require complement on Tier A export"
        );

        let (encoded, _) = filter_and_encode_variant(
            &minor_encoded,
            &identity_selection(sample_count),
            None,
            true,
            flip,
        );
        assert_eq!(
            encoded.expect("tier A export should encode"),
            golden,
            "Tier A export must recover alt-major PLINK bytes, not minor-slot storage"
        );
    }

    #[test]
    fn tier_a_export_flip_false_matches_direct_alt_coded_storage() {
        let minor_storage = variant_with("chr1:2:C:T", &[], &[0, 1], &[], false);
        let sample_count = 3usize;
        let golden = encode_variant_to_plink_bytes(
            &variant_with("chr1:2:C:T", &[], &[0, 1], &[], true),
            sample_count,
        );

        let (encoded, _) = filter_and_encode_variant(
            &minor_storage,
            &identity_selection(sample_count),
            None,
            true,
            false,
        );
        assert_eq!(
            encoded.expect("tier A export without flip should encode"),
            golden,
            "flip=false should treat minor-slot homs as PLINK A1 homs"
        );
    }

    #[test]
    fn tier_a_export_flip_flag_changes_plink_bytes() {
        let minor_storage = variant_with("chr1:3:G:A", &[], &[0, 1], &[], false);
        let sample_count = 3usize;

        let (without_flip, _) = filter_and_encode_variant(
            &minor_storage,
            &identity_selection(sample_count),
            None,
            true,
            false,
        );
        let (with_flip, _) = filter_and_encode_variant(
            &minor_storage,
            &identity_selection(sample_count),
            None,
            true,
            true,
        );

        let no_flip_bytes = without_flip.expect("export without flip should encode");
        let flip_bytes = with_flip.expect("export with flip should encode");
        assert_ne!(
            no_flip_bytes, flip_bytes,
            "encoded_allele_flip must change exported BED when complement applies"
        );
        assert_eq!(
            flip_bytes,
            encode_variant_to_plink_bytes(
                &variant_with("chr1:3:G:A", &[], &[2], &[], true),
                sample_count,
            ),
            "flip=true should complement minor-slot homs into alt-coded PLINK bytes"
        );
    }

    #[test]
    fn tier_a_export_differs_from_tier_b_raw_encoding() {
        let alt_major = variant_with("chr1:4:T:C", &[1], &[0, 2], &[], true);
        let sample_count = 3usize;
        let master_n_samples = sample_count as u32;

        let mut minor_encoded = ETXRoaringGenotype::new(String::new());
        let flip = encode_to_minor_allele_into(
            &alt_major,
            true,
            None,
            master_n_samples,
            &mut minor_encoded,
        );

        let (tier_a, _) = filter_and_encode_variant(
            &minor_encoded,
            &identity_selection(sample_count),
            None,
            true,
            flip,
        );
        let (tier_b, _) = filter_and_encode_variant(
            &minor_encoded,
            &identity_selection(sample_count),
            None,
            false,
            flip,
        );

        let tier_a_bytes = tier_a.expect("tier A should encode");
        let tier_b_bytes = tier_b.expect("tier B should encode");
        assert_ne!(
            tier_a_bytes, tier_b_bytes,
            "minor_allele_encoded must select Tier A alt-coded export path"
        );
        assert_eq!(
            tier_a_bytes,
            encode_variant_to_plink_bytes(&alt_major, sample_count),
            "Tier A path should match alt-major semantics"
        );
        assert_eq!(
            tier_b_bytes,
            encode_variant_to_plink_bytes(&minor_encoded, sample_count),
            "Tier B path should encode minor-slot storage verbatim"
        );
    }
}
