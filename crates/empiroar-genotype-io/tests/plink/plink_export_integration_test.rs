use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
use empiroar_genotype_io::plink_utils::{
    convert_plink_data_into_etx_roaring_genotypes, parse_bim_file, process_plink_variant_batches,
    read_fam_file, BimRecord,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn make_genotype(
    variant_id: &str,
    het_indices: &[u32],
    hom_alt_indices: &[u32],
    missing_indices: &[u32],
) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for &i in het_indices {
        g.hets.add(i);
    }
    for &i in hom_alt_indices {
        g.encoded_homs.add(i);
    }
    for &i in missing_indices {
        g.missings.add(i);
    }
    g
}

fn metadata_order_variant_ids(dataset_path: &str) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(dataset_path).expect("repo should open");
    let mut ids = Vec::new();

    for mapping in &repo.metadata.file_mappings {
        let resolved = repo.resolve_file_path(&mapping.file_path);
        let file = std::fs::File::open(&resolved).expect("open parquet file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("open parquet builder");
        let reader = builder.build().expect("build parquet reader");
        for batch in reader {
            let batch = batch.expect("read parquet batch");
            let id_array =
                empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(
                    &batch,
                )
                .expect("genetic_entity_id column");
            for i in 0..batch.num_rows() {
                ids.push(id_array.value(i).to_string());
            }
        }
    }
    ids
}

fn fam_iids(fam_path: &str) -> Vec<String> {
    std::fs::read_to_string(fam_path)
        .expect("read fam")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .nth(1)
                .expect("FAM column 2")
                .to_string()
        })
        .collect()
}

fn export_config(
    input_path: &str,
    output_prefix: &str,
    filter_sample_set_file: Option<String>,
) -> PlinkExportConfig {
    PlinkExportConfig {
        input_path: input_path.to_string(),
        output_prefix: output_prefix.to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file,
        chromosomes: None,
    }
}

#[test]
fn plink_export_filter_samples_keeps_fam_column_two() {
    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("dataset.roar");
    let out_prefix = tmp.path().join("exported");
    let filter = tmp.path().join("keep.fam");
    std::fs::write(
        &filter,
        "FAM_S1 S1 0 0 1 -9\nFAM_S3 S3 0 0 2 -9\nS4  # missing here\n",
    )
    .expect("write filter");

    let sample_ids = vec!["S1".to_string(), "S2".to_string(), "S3".to_string()];
    let genotypes = vec![make_genotype("chr1:100:A:T", &[0], &[2], &[])];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("fam filter export")
        .build()
        .expect("dataset should be built");

    let result = PlinkExporter::new(export_config(
        roar_dir.to_str().expect("utf8 roar path"),
        out_prefix.to_str().expect("utf8 output prefix"),
        Some(filter.to_string_lossy().into_owned()),
    ))
    .execute()
    .expect("export should succeed");

    assert_eq!(
        fam_iids(&result.fam_path),
        ["S1".to_string(), "S3".to_string()]
    );
    assert!(Path::new(&result.bed_path).exists());
    let bed = std::fs::read(&result.bed_path).expect("read bed");
    assert!(
        bed.len() > 3,
        "a non-empty cohort writes genotype bytes after the magic"
    );
}

#[test]
fn plink_export_filter_samples_trailing_comment_does_not_select_the_fid() {
    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("dataset.roar");
    let out_prefix = tmp.path().join("exported");
    let filter = tmp.path().join("keep.fam");
    std::fs::write(&filter, "S4  # missing here\nS2\n").expect("write filter");

    let sample_ids = vec!["S2".to_string(), "S4".to_string()];
    let genotypes = vec![make_genotype("chr1:100:A:T", &[0], &[1], &[])];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("trailing comment filter export")
        .build()
        .expect("dataset should be built");

    let result = PlinkExporter::new(export_config(
        roar_dir.to_str().expect("utf8 roar path"),
        out_prefix.to_str().expect("utf8 output prefix"),
        Some(filter.to_string_lossy().into_owned()),
    ))
    .execute()
    .expect("export should succeed");

    let written = fam_iids(&result.fam_path);
    assert_eq!(written, ["S2".to_string()]);
    assert!(!written.iter().any(|id| id == "S4"));
}

#[test]
fn plink_export_rejects_gene_burden_dataset() {
    use empiroar_core::genetic_entity_type::GeneticEntityType;
    use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;

    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("burden.roar");
    let out_prefix = tmp.path().join("exported");

    let sample_ids = vec!["S1".to_string(), "S2".to_string(), "S3".to_string()];
    let genotypes = vec![make_genotype("gene:GENE1:MASK:TX:0.01", &[0], &[1], &[])];

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("burden dataset")
        .coding(DatasetCodingMetadata {
            genetic_entity_type: GeneticEntityType::GeneBurden,
            ..DatasetCodingMetadata::TIER_C
        })
        .build()
        .expect("dataset should be built");

    let config = PlinkExportConfig {
        input_path: roar_dir.to_str().unwrap().to_string(),
        output_prefix: out_prefix.to_str().unwrap().to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    };

    let err = PlinkExporter::new(config)
        .execute()
        .expect_err("PLINK export must reject a gene-burden dataset");
    assert!(
        err.to_string().contains("biological"),
        "error should explain the missing allele semantics: {err}"
    );
}

#[test]
fn test_export_plink_round_trip_preserves_order_and_genotypes() {
    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("dataset.roar");
    let out_prefix = tmp.path().join("exported");

    let sample_ids = vec![
        "SAMPLE_003".to_string(),
        "SAMPLE_001".to_string(),
        "SAMPLE_004".to_string(),
        "SAMPLE_002".to_string(),
        "SAMPLE_005".to_string(),
    ];
    let genotypes = vec![
        make_genotype("chr2:200:G:A", &[0, 3], &[2], &[4]),
        make_genotype("chr1:100:A:T", &[1], &[0], &[]),
        make_genotype("chr1:250:C:G", &[4], &[], &[2]),
        make_genotype("chr3:10:T:C", &[], &[1, 3], &[0]),
    ];

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("plink export integration")
        .rows_per_batch(2)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("dataset should be built");

    let config = PlinkExportConfig {
        input_path: roar_dir.to_str().expect("utf8 roar path").to_string(),
        output_prefix: out_prefix.to_str().expect("utf8 output prefix").to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    };
    let result = PlinkExporter::new(config)
        .execute()
        .expect("export should succeed");

    assert_eq!(result.sample_count, sample_ids.len());
    assert_eq!(result.variants_written, genotypes.len());
    assert!(result.elapsed_seconds >= 0.0);
    assert!(Path::new(&result.bed_path).exists());
    assert!(Path::new(&result.bim_path).exists());
    assert!(Path::new(&result.fam_path).exists());

    // Assert sample order is exactly metadata.sample_ids order.
    let fam = std::fs::read_to_string(&result.fam_path).expect("read fam");
    let fam_sample_ids: Vec<String> = fam
        .lines()
        .map(|line| {
            let parts: Vec<&str> = line.split_whitespace().collect();
            parts[1].to_string()
        })
        .collect();
    assert_eq!(fam_sample_ids, sample_ids);

    // Assert variant order follows metadata file mapping traversal order.
    let expected_variant_ids =
        metadata_order_variant_ids(roar_dir.to_str().expect("utf8 roar path"));
    let bim = std::fs::read_to_string(&result.bim_path).expect("read bim");
    let bim_variant_ids: Vec<String> = bim
        .lines()
        .map(|line| {
            let parts: Vec<&str> = line.split_whitespace().collect();
            parts[1].to_string()
        })
        .collect();
    assert_eq!(bim_variant_ids, expected_variant_ids);

    // Round-trip decode exported PLINK and verify genotype bitmaps.
    let bim_records: Vec<BimRecord> =
        parse_bim_file(Path::new(&result.bim_path)).expect("parse exported bim");
    let bim_variant_ids_vec: Vec<String> =
        bim_records.iter().map(|r| r.variant_id.clone()).collect();
    let fam_individual_ids = read_fam_file(Path::new(&result.fam_path)).expect("read exported fam");
    let decoded_genotypes: Arc<Mutex<Vec<ETXRoaringGenotype>>> = Arc::new(Mutex::new(Vec::new()));
    let expected_sample_ids = Arc::new(sample_ids.clone());
    let decoded_for_callback = decoded_genotypes.clone();
    let sample_ids_for_callback = expected_sample_ids.clone();
    process_plink_variant_batches(
        Path::new(&result.bed_path),
        &fam_individual_ids,
        &bim_variant_ids_vec,
        genotypes.len(),
        &mut move |batch_bytes, individual_ids, variant_ids| {
            assert_eq!(individual_ids, sample_ids_for_callback.as_ref());
            let decoded = convert_plink_data_into_etx_roaring_genotypes(
                batch_bytes,
                individual_ids,
                variant_ids,
            );
            *decoded_for_callback.lock().expect("decoded mutex lock") = decoded;
        },
    )
    .expect("decode exported plink");
    let decoded_genotypes = decoded_genotypes
        .lock()
        .expect("decoded mutex lock")
        .clone();

    let expected_by_id: HashMap<String, ETXRoaringGenotype> = genotypes
        .into_iter()
        .map(|g| (g.variant_id.clone(), g))
        .collect();
    assert_eq!(decoded_genotypes.len(), expected_by_id.len());
    for decoded in decoded_genotypes {
        let expected = expected_by_id
            .get(&decoded.variant_id)
            .expect("variant should exist in expected map");
        assert_eq!(decoded.hets, expected.hets);
        assert_eq!(decoded.encoded_homs, expected.encoded_homs);
        assert_eq!(decoded.missings, expected.missings);
    }
}

#[test]
fn export_swapped_tier_b_variant_respects_min_mac_filter() {
    use empiroar_variant_ops::convert_filters::{qc_thresholds, ConvertVariantFilter};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("swapped.roar");
    let out_prefix = tmp.path().join("filtered_export");

    let sample_ids: Vec<String> = (0..5).map(|i| format!("S{i}")).collect();
    let mut swapped = ETXRoaringGenotype::new("chr1:5:A:G".to_string());
    for sample_idx in 0..sample_ids.len() as u32 {
        swapped.encoded_homs.add(sample_idx);
    }
    swapped.set_encoded_allele_is_alt(false);

    ParquetGenotypeRepository::build_dataset(&[swapped], sample_ids.clone())
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("swapped tier b plink export filter")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("dataset should be built");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("utf8 roar path"))
        .expect("repo should open");
    assert!(
        !repo.metadata.minor_allele_encoded,
        "fixture must exercise Tier B orientation-aware QC"
    );

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(1), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .expect("filter should build")
    .expect("min_mac should enable filter");

    let result = PlinkExporter::new(PlinkExportConfig {
        input_path: roar_dir.to_str().expect("utf8 roar path").to_string(),
        output_prefix: out_prefix.to_str().expect("utf8 output prefix").to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: Some(1),
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .with_variant_filter(Arc::new(filter))
    .execute()
    .expect("export should succeed");

    assert_eq!(
        result.variants_written, 0,
        "swapped Tier B variant with MAC=0 must be filtered out"
    );
}
