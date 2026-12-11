use arrow::array::BooleanArray;
use croaring::Bitmap;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::HashSet;
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::SystemTime;
use tempfile::TempDir;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::convert_filters::{qc_thresholds, ConvertVariantFilter};
use empiroar_variant_ops::variant_filter::{
    write_filtered_metadata_run_metrics, FilteredDatasetMetadata, VariantFilterConfig,
    VariantFilterRunner,
};

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// Create a test genotype with specific properties
fn create_test_genotype(
    variant_id: &str,
    n_het: u32,
    n_hom_alt: u32,
    n_missing: u32,
    _total_samples: u32,
) -> ETXRoaringGenotype {
    let mut hets = Bitmap::new();
    let mut encoded_homs = Bitmap::new();
    let mut missings = Bitmap::new();

    // Add heterozygous samples
    for i in 0..n_het {
        hets.add(i);
    }

    // Add homozygous alternate samples
    for i in n_het..(n_het + n_hom_alt) {
        encoded_homs.add(i);
    }

    // Add missing samples
    for i in (n_het + n_hom_alt)..(n_het + n_hom_alt + n_missing) {
        missings.add(i);
    }

    // Remaining samples (up to total_samples) are homozygous reference

    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets,
        encoded_homs,
        missings,
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    )
}

/// Create sample IDs with a given prefix
fn create_sample_ids(count: usize, prefix: &str) -> Vec<String> {
    (0..count).map(|i| format!("{}_{}", prefix, i)).collect()
}

/// Create a test roar dataset and return the temp directory and path
fn create_test_roar_dataset(
    sample_ids: &[String],
    genotypes: &[ETXRoaringGenotype],
    description: &str,
) -> Result<(TempDir, String), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let dataset_path = temp_dir.path().join("test_dataset");

    let _rows_written = ParquetGenotypeRepository::build_dataset(genotypes, sample_ids.to_vec())
        .output_path(dataset_path.to_str().unwrap())
        .description(description)
        .rows_per_batch(10)
        .batches_per_file(5)
        .threads(1)
        .build()?;

    Ok((temp_dir, dataset_path.to_string_lossy().to_string()))
}

/// Write sample IDs to a file
fn write_sample_file(dir: &TempDir, filename: &str, sample_ids: &[&str]) -> String {
    let file_path = dir.path().join(filename);
    let mut file = File::create(&file_path).unwrap();
    for id in sample_ids {
        writeln!(file, "{}", id).unwrap();
    }
    file_path.to_string_lossy().to_string()
}

/// Write variant IDs to a file
fn write_variant_file(dir: &TempDir, filename: &str, variant_ids: &[&str]) -> String {
    let file_path = dir.path().join(filename);
    let mut file = File::create(&file_path).unwrap();
    for id in variant_ids {
        writeln!(file, "{}", id).unwrap();
    }
    file_path.to_string_lossy().to_string()
}

fn patch_metadata_reference_used(
    dataset_path: &Path,
    reference_used: bool,
) -> Result<(), Box<dyn Error>> {
    let metadata_path = dataset_path.join("metadata.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&metadata_path)?)?;
    value.as_object_mut().expect("metadata root object").insert(
        "reference_used".to_string(),
        serde_json::Value::Bool(reference_used),
    );
    fs::write(metadata_path, serde_json::to_vec_pretty(&value)?)?;
    Ok(())
}

fn strip_reference_used_from_metadata(dataset_path: &Path) -> Result<(), Box<dyn Error>> {
    let metadata_path = dataset_path.join("metadata.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&metadata_path)?)?;
    value
        .as_object_mut()
        .expect("metadata root object")
        .remove("reference_used");
    fs::write(metadata_path, serde_json::to_vec_pretty(&value)?)?;
    Ok(())
}

fn write_minimal_conversion_report(dataset_path: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(
        dataset_path.join("conversion_report.json"),
        r#"{
  "reference_path": "ref.fa",
  "package_version": "0.1.0",
  "created_at_utc": "2024-01-01T00:00:00Z",
  "report": {
    "kept_by_status": {},
    "skip_counts": {},
    "skipped_variants": [],
    "total_input": 0,
    "total_kept": 0,
    "total_skipped": 0
  }
}"#,
    )?;
    Ok(())
}

fn collect_parquet_file_snapshots(
    dir: &Path,
) -> Result<Vec<(String, u64, SystemTime)>, Box<dyn Error>> {
    let mut snapshots = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.extension().is_some_and(|x| x == "parquet") {
            continue;
        }
        let metadata = fs::metadata(&path)?;
        snapshots.push((
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            metadata.len(),
            metadata.modified()?,
        ));
    }
    snapshots.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(snapshots)
}

/// Read the `encoded_allele_flip` column from a subset's single output shard.
fn read_output_flip_flags(output_path: &Path) -> Vec<bool> {
    let repo = ParquetGenotypeRepository::new(output_path).expect("open output dataset");
    let mapping = &repo.metadata.file_mappings[0];
    let parquet_path = repo.resolve_file_path(&mapping.file_path);
    let file = File::open(parquet_path).expect("open output parquet");
    let mut flags = Vec::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("builder")
        .build()
        .expect("reader")
    {
        let batch = batch.expect("batch");
        let flip = batch
            .column_by_name("encoded_allele_flip")
            .expect("encoded_allele_flip column")
            .as_any()
            .downcast_ref::<BooleanArray>()
            .expect("boolean flip column");
        for i in 0..batch.num_rows() {
            flags.push(flip.value(i));
        }
    }
    flags
}

/// Read every output variant id in per-chromosome, per-file, per-row-group
/// order by walking the metadata `file_mappings` sorted by (chrom, min_pos,
/// file_path) and reading each part's batches in sequence. This is the physical
/// order a downstream position-range reader relies on.
fn read_output_ids_in_order(output_path: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    use arrow::array::StringArray;

    let repo = ParquetGenotypeRepository::new(output_path)?;
    let mut mappings = repo.metadata.file_mappings.clone();
    mappings.sort_by(|a, b| {
        empiroar_core::chromosome::compare(&a.chrom, &b.chrom)
            .then(a.min_pos.cmp(&b.min_pos))
            .then(a.file_path.cmp(&b.file_path))
    });

    let mut ids = Vec::new();
    for mapping in mappings {
        let part_path = repo.resolve_file_path(&mapping.file_path);
        let file = File::open(part_path)?;
        for batch in ParquetRecordBatchReaderBuilder::try_new(file)?.build()? {
            let batch = batch?;
            let id_col = batch
                .column_by_name("genetic_entity_id")
                .or_else(|| batch.column_by_name("id"))
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or("missing genetic_entity_id/id column")?;
            for i in 0..batch.num_rows() {
                ids.push(id_col.value(i).to_string());
            }
        }
    }
    Ok(ids)
}

fn genotype_with_bits(
    variant_id: &str,
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
) -> ETXRoaringGenotype {
    let mut het_bitmap = Bitmap::new();
    let mut hom_bitmap = Bitmap::new();
    let mut missing_bitmap = Bitmap::new();
    for &index in hets {
        het_bitmap.add(index);
    }
    for &index in encoded_homs {
        hom_bitmap.add(index);
    }
    for &index in missings {
        missing_bitmap.add(index);
    }
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        het_bitmap,
        hom_bitmap,
        missing_bitmap,
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    )
}

fn create_row_grouped_dataset(
    sample_ids: &[String],
    genotypes: &[ETXRoaringGenotype],
    rows_per_group: usize,
) -> Result<(TempDir, String), Box<dyn Error>> {
    let temp_dir = TempDir::new()?;
    let dataset_path = temp_dir.path().join("grouped_dataset");
    ParquetGenotypeRepository::build_dataset(genotypes, sample_ids.to_vec())
        .output_path(dataset_path.to_str().unwrap())
        .description("row-grouped fixture")
        .rows_per_batch(rows_per_group)
        .batches_per_file(1)
        .threads(1)
        .build()?;
    Ok((temp_dir, dataset_path.to_string_lossy().to_string()))
}

fn output_part_row_counts(output_path: &Path, chrom: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    let chrom_dir = output_path.join(format!("chrom={chrom}"));
    let mut parts: Vec<_> = fs::read_dir(&chrom_dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "parquet"))
        .collect();
    parts.sort();
    let mut counts = Vec::new();
    for path in parts {
        let file = File::open(&path)?;
        let metadata =
            parquet::file::metadata::ParquetMetaDataReader::new().parse_and_finish(&file)?;
        let rows: i64 = (0..metadata.num_row_groups())
            .map(|index| metadata.row_group(index).num_rows())
            .sum();
        counts.push(rows as usize);
    }
    Ok(counts)
}

fn output_het_positions(output_path: &Path, variant_id: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let repo = ParquetGenotypeRepository::new(output_path)?;
    let mut found = None;
    for chunk in repo.stream_variants(16, None)? {
        for genotype in chunk? {
            if genotype.variant_id == variant_id {
                found = Some(genotype.hets.iter().collect());
            }
        }
    }
    found.ok_or_else(|| format!("variant {variant_id} missing from output").into())
}

include!("filter_test/sample_filtering.rs");
include!("filter_test/output_and_integration.rs");
include!("filter_test/metadata_and_edges.rs");
include!("filter_test/sharding_and_append.rs");
include!("filter_test/sample_subset.rs");
include!("filter_test/writer_lifecycle.rs");

// --region TESTS
// ============================================================================

/// `chr1:1000..=1015` in four row groups of four, then one `chr2` row group.
/// Every row has distinct calls so a misplaced bitmap changes the output.
fn region_fixture() -> Result<(TempDir, String, Vec<String>), Box<dyn Error>> {
    let sample_ids = create_sample_ids(6, "s");
    let mut genotypes = Vec::new();
    for (chrom, count) in [("chr1", 16u32), ("chr2", 4)] {
        for index in 0..count {
            genotypes.push(genotype_with_bits(
                &format!("{chrom}:{}:A:T", 1000 + index),
                &[index % 6],
                &[(index + 1) % 6],
                &[(index + 2) % 6],
            ));
        }
    }
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 4)?;
    Ok((temp_dir, input_path, sample_ids))
}

fn chr1_interval(start_pos: u32, end_pos: u32) -> RegionalInterval {
    RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos,
        end_pos,
    }
}

/// Every output row in dataset order: id, encoded flags, and the three bitmaps.
type OutputCall = (String, bool, bool, Vec<u32>, Vec<u32>, Vec<u32>);

fn output_calls(output_path: &Path) -> Result<Vec<OutputCall>, Box<dyn Error>> {
    let repo = ParquetGenotypeRepository::new(output_path)?;
    let mut calls = Vec::new();
    for chunk in repo.stream_variants(1024, None)? {
        for genotype in chunk? {
            calls.push((
                genotype.variant_id.clone(),
                genotype.encoded_allele_is_alt(),
                genotype.encoded_allele_flip(),
                genotype.hets.iter().collect(),
                genotype.encoded_homs.iter().collect(),
                genotype.missings.iter().collect(),
            ));
        }
    }
    Ok(calls)
}

fn output_sample_ids(output_path: &Path) -> Result<serde_json::Value, Box<dyn Error>> {
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    Ok(metadata["sample_ids"].clone())
}

#[test]
fn region_and_equivalent_variant_list_write_identical_datasets() -> Result<(), Box<dyn Error>> {
    let (temp_dir, input_path, _) = region_fixture()?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s_5", "s_1", "s_2", "s_4"]);
    let ids: Vec<String> = (1005..=1010).map(|pos| format!("chr1:{pos}:A:T")).collect();
    let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let variant_file = write_variant_file(&temp_dir, "variants.txt", &id_refs);
    let by_region = temp_dir.path().join("by_region");
    let by_list = temp_dir.path().join("by_list");

    let region_result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: by_region.to_string_lossy().to_string(),
        include_samples_file: Some(include.clone()),
        regions: vec![chr1_interval(1005, 1010)],
        description: "by region".to_string(),
        ..Default::default()
    })
    .execute()?;
    VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: by_list.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        variant_list_file: Some(variant_file),
        description: "by list".to_string(),
        ..Default::default()
    })
    .execute()?;

    assert_eq!(read_output_ids_in_order(&by_region)?, ids);
    assert_eq!(
        read_output_ids_in_order(&by_region)?,
        read_output_ids_in_order(&by_list)?
    );
    assert_eq!(output_sample_ids(&by_region)?, output_sample_ids(&by_list)?);
    assert_eq!(output_calls(&by_region)?, output_calls(&by_list)?);

    let repo = ParquetGenotypeRepository::new(&input_path)?;
    let all_groups: usize = repo
        .plan_blocks(&BlockPlanRequest::new(1).row_group_aligned(true))?
        .iter()
        .map(|block| block.row_groups.len())
        .sum();
    let plan = VariantSelectionPlan::new(None, vec![chr1_interval(1005, 1010)], None);
    let planned_groups: usize = repo
        .plan_blocks(
            &BlockPlanRequest::new(1)
                .with_selection_plan(&plan)
                .row_group_aligned(true),
        )?
        .iter()
        .map(|block| block.row_groups.len())
        .sum();
    assert_eq!(all_groups, 5);
    assert_eq!(planned_groups, 2, "only the two overlapping row groups");
    // Rows of pruned row groups are never opened, so only the two overlapping
    // row groups of four reach the filter. `region_decode_counters` checks the
    // same pruning with the decode counters.
    let stats = region_result.filter_stats.expect("filter stats");
    assert_eq!(stats.total_input, 8);
    assert_eq!(stats.passed, ids.len());
    assert_eq!(stats.rejected_by_region, 2);
    Ok(())
}

#[test]
fn region_keeps_both_endpoints_and_counts_rows_outside_it() -> Result<(), Box<dyn Error>> {
    let (temp_dir, input_path, _) = region_fixture()?;
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        regions: vec![chr1_interval(1005, 1010)],
        description: "region boundary".to_string(),
        ..Default::default()
    })
    .execute()?;

    let ids = read_output_ids_in_order(&output_path)?;
    assert_eq!(ids.first().map(String::as_str), Some("chr1:1005:A:T"));
    assert_eq!(ids.last().map(String::as_str), Some("chr1:1010:A:T"));
    assert_eq!(ids.len(), 6);
    let stats = result
        .filter_stats
        .expect("regions alone still report stats");
    // Row groups 1004..=1007 and 1008..=1011 are decoded; 1004 and 1011 fall
    // outside. The other three row groups are pruned and never counted.
    assert_eq!(stats.rejected_by_region, 2);
    assert_eq!(stats.rejected_by_variant_list, 0);
    assert_eq!(stats.total_input, 8);
    assert_eq!(stats.passed, 6);

    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    let provenance = &metadata["filter_provenance"];
    assert_eq!(
        provenance["variant_qc_criteria"]["regions"],
        serde_json::json!(["chr1:1005-1010"])
    );
    assert_eq!(provenance["variant_filter_stats"]["rejected_by_region"], 2);
    Ok(())
}

#[test]
fn region_and_variant_list_select_their_intersection() -> Result<(), Box<dyn Error>> {
    let (temp_dir, input_path, _) = region_fixture()?;
    let variant_file = write_variant_file(
        &temp_dir,
        "variants.txt",
        &[
            "chr1:1004:A:T",
            "chr1:1006:A:T",
            "chr1:1009:A:T",
            "chr1:1012:A:T",
            "chr2:1001:A:T",
        ],
    );
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        regions: vec![chr1_interval(1005, 1010)],
        description: "region and list".to_string(),
        ..Default::default()
    })
    .execute()?;

    assert_eq!(
        read_output_ids_in_order(&output_path)?,
        vec!["chr1:1006:A:T".to_string(), "chr1:1009:A:T".to_string()]
    );
    let stats = result.filter_stats.unwrap();
    // The id RowFilter returns 1004 and 1006 from the first decoded row group
    // and 1009 from the second; the region then drops 1004. 1012 and chr2 sit
    // in row groups the interval pruned.
    assert_eq!(stats.rejected_by_region, 1);
    assert_eq!(stats.rejected_by_variant_list, 5);
    assert_eq!(stats.passed, 2);
    assert_eq!(stats.total_input, 8);
    Ok(())
}
