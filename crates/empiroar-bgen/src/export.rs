//! ROAR → BGEN export.
//!
//! # The one thing to understand before editing
//!
//! ROAR stores genotypes in one of three orientations. `encoded_homs` holds
//! *non-ALT* homozygotes when `encoded_allele_flip` is set or
//! `encoded_allele_is_alt` is false (an unflipped minor-encoded row still stores
//! ALT/ALT), so writing probabilities straight from the stored bitmaps would put
//! 1.0 on hom-alt where the truth is hom-ref for every flipped or
//! reference-swapped variant, with nothing raising an error. [`ExportCalls`] is
//! what undoes it, and it is a type rather than a convention precisely so this
//! path cannot skip it: the writer takes bitmaps that only its constructors can
//! produce.
//!
//! # What a caller gets
//!
//! A layout-2 BGEN with embedded sample identifiers, one biallelic record per
//! ROAR row, probabilities of 1.0 on the called genotype. See [`crate::write`]
//! for why that is hard calls in dosage clothing.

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
use empiroar_storage::StorageBackend;

use crate::write::{BgenWriteOptions, BgenWriter};

/// What `--to bgen` was asked to do.
#[derive(Debug, Clone)]
pub struct BgenExportConfig {
    /// The ROAR dataset to read.
    pub input_path: String,
    /// The `.bgen` to write.
    pub output_path: String,
    pub write: BgenWriteOptions,
    /// Keep only these variant ids.
    pub variant_list_file: Option<String>,
    /// Keep only these samples; they become the exported cohort.
    pub include_samples_file: Option<String>,
    /// Drop these samples, applied after the include list.
    pub exclude_samples_file: Option<String>,
    /// Export only these chromosomes; `None` exports all of them.
    pub chromosomes: Option<Vec<String>>,
}

/// What it did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BgenExportResult {
    pub variants_written: u32,
    /// Stored rows the export read and did not write: a genotype that failed to
    /// deserialize. Under a variant list the unlisted rows are not read at all,
    /// so they are not counted here, and an undecodable listed row is dropped
    /// with a warning rather than counted.
    pub variants_skipped: usize,
    pub samples_written: usize,
    /// Where the output actually landed.
    pub output_path: String,
}

/// Export a ROAR dataset to a layout-2 BGEN.
///
/// Remote input reads consume the process's accepted storage policy
/// (local inputs need no setup); `storage` is the caller-provided output
/// backend.
pub fn run_export(
    config: &BgenExportConfig,
    storage: Arc<dyn StorageBackend>,
) -> Result<BgenExportResult, Box<dyn Error>> {
    let start = Instant::now();

    let mut repo = ParquetGenotypeRepository::new(&config.input_path)?;
    repo.retain_chromosomes(config.chromosomes.as_deref())?;
    let entity_type = repo.genetic_entity_type();
    if !entity_type.requires_biological_alleles() {
        return Err(format!(
            "BGEN export requires biological ref/alt alleles; dataset entity type is \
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
        "BGEN export: {} -> {} sample(s)",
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

    // Opened after every unrepresentable-input check above, so a rejected sample
    // name does not leave a zero-byte file where the caller's previous export was.
    let mut writer = BgenWriter::create(
        &config.output_path,
        kept_sample_ids,
        config.write,
        Arc::clone(&storage),
    )?;

    let mut decode_scratch = ETXRoaringGenotype::new(String::new());
    // Reused across rows when a sample subset needs re-indexing.
    let mut hets = Bitmap::new();
    let mut alt_homs = Bitmap::new();
    let mut missings = Bitmap::new();

    let mut variants_skipped = 0usize;

    let mut write_variant = |chrom: &str,
                             pos: u32,
                             variant_id: &str,
                             ref_allele: &str,
                             alt_allele: &str,
                             genotype: &ETXRoaringGenotype|
     -> Result<(), Box<dyn Error>> {
        let decoded =
            ExportCalls::decode(coding, genotype, source_sample_count, &mut decode_scratch)
                .map_err(|e| format!("Genotype coding mismatch for variant {variant_id}: {e}"))?;

        // Re-index into the exported cohort's own index space. Done after
        // the decode because a Tier-A complement is taken over *stored*
        // indices.
        let (hets_ref, homs_ref, miss_ref) = if selection.is_identity() {
            (decoded.hets(), decoded.alt_homs(), decoded.missings())
        } else {
            hets.clone_from(decoded.hets());
            alt_homs.clone_from(decoded.alt_homs());
            missings.clone_from(decoded.missings());
            selection.reindex_bitmap(&mut hets);
            selection.reindex_bitmap(&mut alt_homs);
            selection.reindex_bitmap(&mut missings);
            (&hets, &alt_homs, &missings)
        };

        writer.write_variant(
            chrom, pos, variant_id, ref_allele, alt_allele, hets_ref, homs_ref, miss_ref,
        )?;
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
        // The same ordering function the PLINK and VCF exporters use: two
        // exporters each sorting "the obvious way" is how two output formats of
        // one dataset come to disagree about variant order.
        for mapping in ordered_file_mappings(&repo.metadata.file_mappings) {
            let builder = file_loader.open_builder(&mapping.file_path)?;
            let reader = builder
                .build()
                .map_err(|e| format!("Failed to build reader for {}: {}", mapping.file_path, e))?;

            for batch_result in reader {
                let batch = batch_result.map_err(|e| format!("Failed to read batch: {e}"))?;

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
                let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(&batch);

                for i in 0..batch.num_rows() {
                    let variant_id = id_array.value(i);
                    let Some(mut genotype) =
                        serializer.deserialize(genotypes_array.value(i), variant_id)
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

    let (output_path, variants_written) = writer.finish()?;
    debug!(
        "BGEN export complete: {variants_written} variant(s) written, {variants_skipped} \
         skipped, {:.2?} elapsed",
        start.elapsed()
    );

    Ok(BgenExportResult {
        variants_written,
        variants_skipped,
        samples_written: kept_sample_ids.len(),
        output_path,
    })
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
