//! ROAR → VCF/BCF export: the decode half.
//!
//! Moved here from `empiroar-convert` when the hand-rolled VCF writer was
//! retired. The decode logic is unchanged and deliberately so — it is the part
//! that was already correct, and the part where a subtle edit produces inverted
//! genotypes rather than an error. What changed is where the bytes go:
//! [`crate::write`] owns the header and the container, so the same exporter now
//! emits plain VCF, bgzipped VCF, or BCF, and both the `##contig` lines and the
//! streaming remote upload come for free.
//!
//! # The one thing to understand before editing
//!
//! ROAR stores genotypes in one of three orientations (see
//! [`empiroar_core::genotype_orientation`]): as-parquet, minor-allele-encoded
//! (Tier A), or reference-swapped (Tier B). `encoded_homs` holds *non-ALT*
//! homozygotes when `encoded_allele_flip` is set or `encoded_allele_is_alt` is
//! false. An unflipped minor-encoded row still stores ALT/ALT. Emitting GT
//! straight from the stored bitmaps would therefore write `1/1` where the truth
//! is `0/0` for every flipped or reference-swapped variant, with nothing
//! anywhere raising an error. `DatasetGenotypeCoding::alt_coded_for_analysis`
//! is what undoes it, and it must stay between the deserializer and the record
//! builder.

use std::collections::HashSet;
use std::error::Error;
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
    load_sample_id_set, SampleFilterProvenance, SampleSelection,
};
use empiroar_identity::variant_utils::load_id_set_from_file;

use crate::write::{
    build_record, contig_lengths_from_fai, create_variant_sink, header_from_dataset, SinkFormat,
    VcfWriteOptions,
};

/// A variant record carrying full metadata needed for VCF output.
/// Separate from ETXRoaringGenotype to keep the hot GWAS path lean.
pub struct VcfVariantRecord {
    pub chrom: String,
    pub pos: u32,
    pub id: String,
    pub ref_allele: String,
    pub alt_allele: String,
    pub hets: Bitmap,
    /// Post-decode parquet ALT homozygotes (GT `1/1`), not the stored
    /// encoded-allele slot. A flipped or reference-swapped storage row must be
    /// decoded before it is copied here.
    pub encoded_homs: Bitmap,
    pub missings: Bitmap,
}

/// Configuration for the VCF export operation.
#[derive(Debug, Clone)]
pub struct VcfExportConfig {
    pub input_path: String,
    pub output_path: String,
    pub variant_list_file: Option<String>,
    pub include_samples_file: Option<String>,
    pub exclude_samples_file: Option<String>,
    pub num_threads: usize,
    /// Force the output encoding instead of inferring it from the extension.
    pub format: Option<SinkFormat>,
    /// Reference FASTA the dataset was aligned against, for `##reference` and —
    /// via its `.fai` — for `##contig` lengths.
    pub reference_path: Option<String>,
    /// Export only these chromosomes; `None` exports all of them.
    pub chromosomes: Option<Vec<String>>,
}

impl Default for VcfExportConfig {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            variant_list_file: None,
            include_samples_file: None,
            exclude_samples_file: None,
            num_threads: 1,
            format: None,
            reference_path: None,
            chromosomes: None,
        }
    }
}

/// Run the full ROAR → VCF workflow from a domain config.
pub fn run_export(config: VcfExportConfig) -> Result<(), Box<dyn Error>> {
    info!("Starting VCF export...");

    let exporter = VcfExporter::new(config);
    let result = exporter.execute()?;

    info!("VCF export summary:");
    info!("  Variants written: {}", result.variants_written);
    info!("  Variants skipped: {}", result.variants_skipped);
    info!("  Samples: {}", result.sample_count);
    info!("  Time: {:.2}s", result.elapsed_seconds);

    Ok(())
}

// ---------------------------------------------------------------------------
// Sample filtering (bitmap re-indexing)
// ---------------------------------------------------------------------------

/// Rewrite one record's three bitmaps into the exported cohort's index space.
///
/// The index arithmetic lives in [`SampleSelection`] so that `--to vcf` and
/// `--to plink` cannot disagree about which samples a filter keeps or what
/// their new indices are; this is the only VCF-shaped part, and it is a
/// three-line fan-out over the record's bitmaps.
fn reindex_record(selection: &SampleSelection, record: &mut VcfVariantRecord) {
    selection.reindex_bitmap(&mut record.hets);
    selection.reindex_bitmap(&mut record.encoded_homs);
    selection.reindex_bitmap(&mut record.missings);
}

// ---------------------------------------------------------------------------
// VcfExporter
// ---------------------------------------------------------------------------

pub struct VcfExporter {
    config: VcfExportConfig,
}

impl VcfExporter {
    pub fn new(config: VcfExportConfig) -> Self {
        Self { config }
    }

    pub fn execute(&self) -> Result<VcfExportResult, Box<dyn Error>> {
        let start_time = Instant::now();

        // 1. Load input dataset. A remote input consumes the accepted
        // storage policy; a local one needs no setup.
        info!("Loading input dataset from: {}", self.config.input_path);
        let mut repo = ParquetGenotypeRepository::new(&self.config.input_path)?;
        repo.retain_chromosomes(self.config.chromosomes.as_deref())?;
        let entity_type = repo.genetic_entity_type();
        if !entity_type.requires_biological_alleles() {
            return Err(format!(
                "VCF export requires biological ref/alt alleles; dataset entity type is \
                 {entity_type} (no allele semantics)."
            )
            .into());
        }
        let source_sample_ids = &repo.metadata.sample_ids;
        info!(
            "Loaded dataset with {} samples and {} variants",
            source_sample_ids.len(),
            repo.metadata.total_entity_count
        );

        // 2. Resolve sample filtering
        let include_set = self.load_optional_sample_set(&self.config.include_samples_file)?;
        let exclude_set = self.load_optional_sample_set(&self.config.exclude_samples_file)?;

        let sample_selection = SampleSelection::resolve(
            source_sample_ids,
            include_set.as_ref(),
            exclude_set.as_ref(),
            self.config
                .include_samples_file
                .as_deref()
                .map(|path| SampleFilterProvenance {
                    flag: "--filter-samples",
                    path,
                }),
            self.config
                .exclude_samples_file
                .as_deref()
                .map(|path| SampleFilterProvenance {
                    flag: "--exclude-samples",
                    path,
                }),
        )?;
        let filtered_sample_ids = sample_selection.kept_sample_ids();

        info!(
            "Sample filtering: {} -> {} samples",
            source_sample_ids.len(),
            filtered_sample_ids.len()
        );

        // 3. Load optional variant list
        let variant_set = self.load_optional_variant_set()?;
        if let Some(ref vs) = variant_set {
            info!("Variant list filter: {} variant IDs loaded", vs.len());
        }

        // 4. Build the header, then open the sink. The sink publishes only at
        // `finish`, so an error from here on leaves the destination untouched.
        let write_options = VcfWriteOptions {
            format: self.config.format,
            reference: self.config.reference_path.clone(),
            contig_lengths: self
                .config
                .reference_path
                .as_deref()
                .and_then(contig_lengths_from_fai),
        };
        let header = header_from_dataset(&repo.metadata, filtered_sample_ids, &write_options)?;
        let mut sink = create_variant_sink(&self.config.output_path, &write_options)?;
        sink.write_header(&header)?;

        // 5. Stream parquet files and write VCF records
        let sample_count = filtered_sample_ids.len();
        let mut variants_written: usize = 0;
        let mut variants_skipped: usize = 0;

        // The same function the PLINK exporter uses, and for the same reason: two
        // exporters each sorting "the obvious way" is how two output formats of
        // one dataset come to disagree about variant order. This one already
        // sorted unconditionally; what it lacked was the tie-break on
        // `file_path`, so two partitions sharing a start position could swap
        // between runs.
        let sorted_file_mappings = ordered_file_mappings(&repo.metadata.file_mappings);

        // Storage-tier decode contract. `encoded_homs` is non-ALT when
        // `encoded_allele_flip` is set or `encoded_allele_is_alt` is false.
        // An unflipped minor-encoded row still stores ALT/ALT. Genotypes must
        // be decoded to parquet-ALT before emitting VCF GT, or a flipped or
        // reference-swapped row would invert hom-ref and hom-alt.
        let coding = DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        );
        let master_n_samples = source_sample_ids.len() as u32;

        let mut decode_scratch = ETXRoaringGenotype::new(String::new());
        let mut write_variant = |chrom: &str,
                                 pos: u32,
                                 id: &str,
                                 ref_allele: &str,
                                 alt_allele: &str,
                                 genotype: &ETXRoaringGenotype|
         -> Result<(), Box<dyn Error>> {
            // Decode storage tiers to parquet-ALT bitmaps so GT reflects true
            // hom-ref/hom-alt. The orientation flags are already on `genotype`.
            let decoded =
                ExportCalls::decode(coding, genotype, master_n_samples, &mut decode_scratch)
                    .map_err(|e| format!("Genotype coding mismatch for variant {}: {}", id, e))?;

            let mut record = VcfVariantRecord {
                chrom: chrom.to_string(),
                pos,
                id: id.to_string(),
                ref_allele: ref_allele.to_string(),
                alt_allele: alt_allele.to_string(),
                hets: decoded.hets().clone(),
                encoded_homs: decoded.alt_homs().clone(),
                missings: decoded.missings().clone(),
            };

            if !sample_selection.is_identity() {
                reindex_record(&sample_selection, &mut record);
            }

            let out = build_record(
                &record.chrom,
                record.pos,
                &record.id,
                &record.ref_allele,
                &record.alt_allele,
                &record.hets,
                &record.encoded_homs,
                &record.missings,
                sample_count,
            )?;
            sink.write_record(&header, &out)?;
            variants_written += 1;
            Ok(())
        };

        if let Some(listed) = variant_set.as_ref() {
            // A list plans the read: only the partitions and row groups that can
            // hold a listed id are opened, instead of every one of them.
            let mut reader = repo.read_listed_variants(listed)?;
            for rows in reader.by_ref() {
                for row in rows? {
                    let metadata = row.metadata();
                    write_variant(
                        &metadata.chrom,
                        metadata.pos,
                        &metadata.id,
                        &metadata.ref_allele,
                        &metadata.alt_allele,
                        row.genotype(),
                    )?;
                }
            }
            reader.warn_unmatched();
        } else {
            let serializer = PortableGenotypeSerializer;
            let file_loader = repo.file_loader();
            for mapping in &sorted_file_mappings {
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
                    let id_array = genetic_entity_id_array(&batch)
                        .ok_or("Missing or invalid genetic_entity_id/id column")?;
                    let ref_array = batch
                        .column_by_name("ref")
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .ok_or("Missing or invalid 'ref' column")?;
                    let alt_array = batch
                        .column_by_name("alt")
                        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                        .ok_or("Missing or invalid 'alt' column")?;
                    let genotypes_array = batch
                        .column_by_name("genotypes")
                        .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
                        .ok_or("Missing or invalid 'genotypes' column")?;
                    // Resolve the orientation columns once per batch; row decode
                    // then indexes the cached handles instead of re-looking-up by
                    // name.
                    let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(&batch);

                    for i in 0..batch.num_rows() {
                        let variant_id = id_array.value(i);
                        let Some(mut genotype) =
                            serializer.deserialize(genotypes_array.value(i), variant_id)
                        else {
                            // Counted, not merely logged: `written + skipped` is
                            // the summary's own accounting of every row it read,
                            // and a row dropped here is exactly the kind a caller
                            // needs to see in that total rather than in a log line.
                            variants_skipped += 1;
                            warn!("Failed to deserialize genotype for variant: {}", variant_id);
                            continue;
                        };

                        // Mirror per-row orientation flags onto the genotype.
                        apply_parquet_orientation_columns(
                            &mut genotype,
                            encoded_is_alt_col,
                            encoded_flip_col,
                            i,
                        );
                        write_variant(
                            chrom_array.value(i),
                            pos_array.value(i),
                            variant_id,
                            ref_array.value(i),
                            alt_array.value(i),
                            &genotype,
                        )?;
                    }
                }
            }
        }

        // 6. Finish (close the container; upload for a remote destination)
        sink.finish()?;

        let elapsed = start_time.elapsed();
        // `debug!`, not `info!`: every caller already reports the outcome from the
        // returned `VcfExportResult`, and both of them say more than this line can
        // (the output path, the sample count). Logging it at `info!` here made
        // `convert --to vcf` print two completion lines for one export.
        debug!(
            "VCF export complete: {} variants written, {} skipped, {:.2?} elapsed",
            variants_written, variants_skipped, elapsed
        );

        Ok(VcfExportResult {
            variants_written,
            variants_skipped,
            sample_count,
            elapsed_seconds: elapsed.as_secs_f64(),
        })
    }

    fn load_optional_sample_set(
        &self,
        path: &Option<String>,
    ) -> Result<Option<HashSet<String>>, Box<dyn Error>> {
        match path {
            Some(file_path) => {
                let ids = load_sample_id_set(file_path)?;
                info!("Loaded {} sample IDs from '{}'", ids.len(), file_path);
                Ok(Some(ids))
            }
            None => Ok(None),
        }
    }

    fn load_optional_variant_set(&self) -> Result<Option<HashSet<String>>, Box<dyn Error>> {
        match &self.config.variant_list_file {
            Some(file_path) => {
                let ids = load_id_set_from_file(file_path)?;
                Ok(Some(ids))
            }
            None => Ok(None),
        }
    }
}

/// Result of a VCF export operation.
#[derive(Debug)]
pub struct VcfExportResult {
    pub variants_written: usize,
    /// Stored rows the export read and did not write: a genotype that failed to
    /// deserialize. Under a variant list the unlisted rows are not read at all,
    /// so they are not counted here, and an undecodable listed row is dropped
    /// with a warning rather than counted.
    pub variants_skipped: usize,
    pub sample_count: usize,
    pub elapsed_seconds: f64,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_record(
        chrom: &str,
        pos: u32,
        id: &str,
        ref_allele: &str,
        alt_allele: &str,
        het_indices: &[u32],
        hom_alt_indices: &[u32],
        missing_indices: &[u32],
    ) -> VcfVariantRecord {
        let mut hets = Bitmap::new();
        for &i in het_indices {
            hets.add(i);
        }
        let mut encoded_homs = Bitmap::new();
        for &i in hom_alt_indices {
            encoded_homs.add(i);
        }
        let mut missings = Bitmap::new();
        for &i in missing_indices {
            missings.add(i);
        }
        VcfVariantRecord {
            chrom: chrom.to_string(),
            pos,
            id: id.to_string(),
            ref_allele: ref_allele.to_string(),
            alt_allele: alt_allele.to_string(),
            hets,
            encoded_homs,
            missings,
        }
    }

    #[test]
    fn a_subset_export_renumbers_the_records_it_writes() {
        // Source samples S0..S4; keep S1 and S3, so old 1 -> new 0 and
        // old 3 -> new 1, and S4's call must not survive into the output.
        let source_ids: Vec<String> = (0..5).map(|i| format!("S{}", i)).collect();
        let include: HashSet<String> = ["S1", "S3"].iter().map(|s| s.to_string()).collect();
        let selection = SampleSelection::resolve(&source_ids, Some(&include), None, None, None)
            .expect("two samples remain");

        let mut record = make_record("chr1", 100, "v1", "A", "T", &[1], &[3], &[4]);
        reindex_record(&selection, &mut record);

        assert_eq!(
            selection.kept_sample_ids(),
            ["S1".to_string(), "S3".to_string()]
        );
        assert_eq!(record.hets.to_vec(), vec![0], "S1 het becomes sample 0");
        assert_eq!(
            record.encoded_homs.to_vec(),
            vec![1],
            "S3 hom-alt becomes sample 1"
        );
        assert_eq!(
            record.missings.cardinality(),
            0,
            "S4 was not exported, so its missing call must be dropped"
        );
    }
}
