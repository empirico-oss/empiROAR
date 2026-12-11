//! WGR rejects non-positional (gene-burden) datasets.
//!
//! WGR ridge regression is defined only for single-variant (positional)
//! genotypes. A dataset stamped as `GeneBurden` carries no single genomic
//! position, so WGR must refuse it at the entry point rather than treat burden
//! pseudo-variants as SNPs. Legacy datasets without an entity type default to
//! `Variant` and are accepted. A burden dataset also records no `hard_calls`:
//! a burden is an aggregate, not a hard call.

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_storage::WriteMode;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;

fn burden_genotype(variant_id: &str) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    g.hets.add(0);
    g.encoded_homs.add(1);
    g
}

fn wgr_config(genetic_data_path: &str, output_path: &str) -> SimpleWgrConfig {
    SimpleWgrConfig {
        genetic_data_path: genetic_data_path.to_string(),
        phenotype_data_path: "unused-phenotype-path".to_string(),
        covariate_data_path: String::new(),
        output_path: output_path.to_string(),
        num_threads: 1,
        target_phenotypes: Vec::new(),
        chromosomes: Vec::new(),
        block_size: 100,
        prefetch_depth: 0,
        phenotype_batch_size: None,
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: None,
        sample_set_id: "test".to_string(),
        sample_set_config: None,
        sample_sets: Vec::new(),
        variants: None,
        variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
        covariate_list: None,
        allow_missing_covariates: false,
        write_mode: WriteMode::Overwrite,
        annotations: Default::default(),
        gram_strategy: empiroar_wgr::GramStrategy::default(),
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 1.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "IID".to_string(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    }
}

#[test]
fn wgr_rejects_gene_burden_dataset() {
    let tmp = tempfile::tempdir().expect("tmp dir");
    let roar_dir = tmp.path().join("burden.roar");
    let output = tmp.path().join("wgr_out");

    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let genotypes = vec![burden_genotype("gene:GENE1:MASK:TX:0.01")];

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("utf8 roar path"))
        .description("burden dataset")
        .coding(DatasetCodingMetadata {
            genetic_entity_type: GeneticEntityType::GeneBurden,
            ..DatasetCodingMetadata::TIER_C
        })
        .build()
        .expect("burden dataset should build");

    let config = wgr_config(roar_dir.to_str().unwrap(), output.to_str().unwrap());

    // The guard fires immediately after the genotype repository opens, before
    // any phenotype/covariate loading, so the bogus phenotype path is never
    // reached.
    let err =
        run_simple_wgr_loco_generation(config).expect_err("WGR must reject a gene-burden dataset");
    assert!(
        err.to_string().contains("positional"),
        "error should explain the non-positional entity type: {err}"
    );
    // Preflight rejection still writes a status=failed sidecar so agents can
    // discover the run, but no WGR result partitions should exist.
    if output.exists() {
        for entry in std::fs::read_dir(&output).expect("list WGR output") {
            let name = entry.expect("dir entry").file_name();
            assert_eq!(
                name.to_str().expect("utf8 output name"),
                "metadata",
                "rejected WGR must not write result partitions"
            );
        }
        let sidecar_dir = output.join("metadata");
        let sidecar = std::fs::read_dir(&sidecar_dir)
            .expect("list failed sidecar dir")
            .next()
            .expect("failed sidecar should exist")
            .expect("sidecar entry")
            .path();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read sidecar"))
                .expect("sidecar json");
        assert_eq!(json["status"], "failed");
    }
}

/// A burden is a per-gene aggregate rather than a hard call, so its dataset
/// records no `hard_calls` even when the input variant dataset does.
#[test]
fn a_burden_dataset_records_no_hard_calls() {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, ListArray, StringArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use empiroar_core::hard_call_rule::{HardCallRule, SourceField};

    let tmp = tempfile::tempdir().expect("tmp dir");
    let variants = tmp.path().join("variants.roar");
    let burdens = tmp.path().join("burdens.parquet");
    let output = tmp.path().join("burden.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    ParquetGenotypeRepository::build_dataset(&[burden_genotype("chr1:1000:A:T")], sample_ids)
        .output_path(variants.to_str().unwrap())
        .coding(
            DatasetCodingMetadata::TIER_C
                .with_hard_calls(Some(HardCallRule::file(SourceField::Genotypes))),
        )
        .build()
        .expect("variant dataset");

    let item = Arc::new(Field::new("item", DataType::Utf8, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("gene", DataType::Utf8, false),
        Field::new("burden_id", DataType::Utf8, false),
        Field::new("transcript_id", DataType::Utf8, false),
        Field::new("freq", DataType::Float64, false),
        Field::new("burden_positions_list", DataType::List(item.clone()), false),
    ]));
    let members = ListArray::try_new(
        item,
        OffsetBuffer::new(vec![0i32, 1].into()),
        Arc::new(StringArray::from(vec!["chr1:1000:A:T"])),
        None,
    )
    .expect("members");
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["GENE1"])),
        Arc::new(StringArray::from(vec!["MASK"])),
        Arc::new(StringArray::from(vec!["TX"])),
        Arc::new(Float64Array::from(vec![0.01])),
        Arc::new(members),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("definitions");
    let file = std::fs::File::create(&burdens).expect("definitions file");
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("write definitions");
    writer.close().expect("close definitions");

    empiroar_genotype_io::agg_burdens::process_gene_burdens(
        variants.to_str().unwrap(),
        burdens.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .expect("burden aggregation");

    let burden = ParquetGenotypeRepository::new(output.to_str().unwrap()).expect("burden dataset");
    assert_eq!(
        burden.metadata.genetic_entity_type,
        GeneticEntityType::GeneBurden
    );
    assert_eq!(burden.metadata.hard_calls, None);
}
