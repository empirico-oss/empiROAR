use std::collections::HashSet;
use std::fs::File;
use std::io::Write;

use empiroar::cli::args::ConvertArgs;
use empiroar::cli::commands::{convert_config_from_args, execute_plink_conversion};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_utils::VariantFilter;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::variant_qc::{
    SampleIdOptions, StorageCodingContext, VariantQCConfig, VariantQCRunner,
};

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn storage_coding(repo: &ParquetGenotypeRepository) -> StorageCodingContext {
    StorageCodingContext {
        dataset_coding: DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        ),
        master_n_samples: repo.metadata.sample_ids.len() as u32,
    }
}

struct StreamingRepository {
    variants: Vec<ETXRoaringGenotype>,
}

impl GenotypeRepository for StreamingRepository {
    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        Ok(self
            .variants
            .iter()
            .find(|variant| variant.variant_id == variant_id)
            .cloned())
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let variants = self
            .variants
            .iter()
            .filter(|variant| variant_ids.contains(&variant.variant_id))
            .cloned()
            .collect();
        Ok(Box::new(std::iter::once(Ok(variants))))
    }

    fn stream_by_position(
        &self,
        _chromosome: &str,
        _start_pos: u64,
        _end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        Ok(Box::new(std::iter::once(Ok(self.variants.clone()))))
    }

    fn stream_variants(
        &self,
        _chunk_size: usize,
        _sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        Ok(Box::new(std::iter::once(Ok(self.variants.clone()))))
    }

    fn plan_blocks(&self, _request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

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

fn build_test_dataset() -> (tempfile::TempDir, Vec<String>) {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("dataset.roar");

    let sample_ids: Vec<String> = (0..6).map(|i| format!("SAMPLE_{:03}", i)).collect();

    let genotypes = vec![
        // chr1:100:A:G -- S0,S1=het, S2=hom_alt, S3=missing, S4,S5=hom_ref
        make_genotype("chr1:100:A:G", &[0, 1], &[2], &[3]),
        // chr1:200:C:T -- S0=hom_alt, rest hom_ref
        make_genotype("chr1:200:C:T", &[], &[0], &[]),
        // chr2:50:G:A  -- S4=het, S5=missing, rest hom_ref
        make_genotype("chr2:50:G:A", &[4], &[], &[5]),
    ];

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(roar_dir.to_str().unwrap())
        .description("variant-qc integration test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .unwrap();

    (tmp, sample_ids)
}

fn set_plink_genotype(variant_bytes: &mut [u8], sample_idx: usize, code: u8) {
    let byte_idx = sample_idx / 4;
    let bit_offset = (sample_idx % 4) * 2;
    variant_bytes[byte_idx] =
        (variant_bytes[byte_idx] & !(0b11 << bit_offset)) | (code << bit_offset);
}

fn build_ref_minor_converted_dataset() -> (tempfile::TempDir, String) {
    const SAMPLE_COUNT: usize = 10;

    let tmp = tempfile::tempdir().unwrap();
    let bed = tmp.path().join("ref_minor.bed");
    let bim = tmp.path().join("ref_minor.bim");
    let fam = tmp.path().join("ref_minor.fam");
    let output_path = tmp.path().join("ref_minor.roar");

    writeln!(File::create(&bim).unwrap(), "1\tv:10:G:A\t0\t10\tG\tA").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    for sample_idx in 0..SAMPLE_COUNT {
        writeln!(fam_file, "0\tS{sample_idx}\t0\t0\t0\t-9").unwrap();
    }

    let mut variant_bytes = vec![0xFF; SAMPLE_COUNT.div_ceil(4)];
    for sample_idx in [0, 1] {
        set_plink_genotype(&mut variant_bytes, sample_idx, 0b10);
    }
    for sample_idx in 2..=6 {
        set_plink_genotype(&mut variant_bytes, sample_idx, 0b00);
    }
    set_plink_genotype(&mut variant_bytes, 9, 0b01);

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&variant_bytes).unwrap();

    let output_path = output_path.to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).unwrap();
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).unwrap();

    (tmp, output_path)
}

#[test]
fn variant_qc_runner_decodes_ref_minor_storage_as_canonical_alt() {
    let (_tmp, roar_path) = build_ref_minor_converted_dataset();
    let repo = ParquetGenotypeRepository::new(&roar_path).unwrap();

    assert!(repo.metadata.minor_allele_encoded);
    let blocks = repo.plan_blocks(&BlockPlanRequest::new(100)).unwrap();
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].orientation().encoded_allele_is_alt);
    assert!(rows[0].orientation().encoded_allele_flip);

    let sample_ids = repo.metadata.sample_ids.clone();
    let sample_set = SampleSet::all_samples(sample_ids.len() as u32, "all".to_string());
    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: Some(SampleIdOptions {
            all_sample_ids: sample_ids,
            include_missing: true,
            include_ref: true,
        }),
    };

    let metrics = VariantQCRunner::new(&repo, config, storage_coding(&repo))
        .run_qc_analysis(&[sample_set], None)
        .unwrap()
        .metrics
        .into_iter()
        .next()
        .unwrap();

    assert_eq!(metrics.n_het, 2);
    assert_eq!(metrics.n_hom_alt, 5);
    assert_eq!(metrics.n_hom_ref, 2);
    assert_eq!(metrics.n_missing, 1);
    assert_eq!(metrics.n_not_missing, 9);
    assert_eq!(metrics.ac, 12);
    assert!((metrics.aaf - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(metrics.mac, 6);
    assert!((metrics.maf - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(metrics.het_sample_ids.unwrap(), ["S0", "S1"]);
    assert_eq!(
        metrics.hom_alt_sample_ids.unwrap(),
        ["S2", "S3", "S4", "S5", "S6"]
    );
    assert_eq!(metrics.hom_ref_sample_ids.unwrap(), ["S7", "S8"]);
    assert_eq!(metrics.missing_sample_ids.unwrap(), ["S9"]);
}

#[test]
fn streaming_fallback_with_chromosomes_does_not_emit_unpartitioned_rows() {
    let repo = StreamingRepository {
        variants: vec![
            make_genotype("chr1:100:A:G", &[0], &[], &[]),
            make_genotype("rs1", &[], &[1], &[]),
        ],
    };
    let sample_set = SampleSet::all_samples(4, "all".to_string());
    let runner = VariantQCRunner::new(
        &repo,
        VariantQCConfig::default(),
        StorageCodingContext {
            dataset_coding: DatasetGenotypeCoding::STANDARD,
            master_n_samples: 4,
        },
    );

    let chromosomes = vec!["chr1".to_string()];
    let results = runner
        .run_qc_analysis_with_timer(
            &[sample_set],
            None,
            Some(chromosomes.as_slice()),
            &[],
            &empiroar_variant_ops::variant_qc_timing::PhaseTimer::new(),
        )
        .expect("mock fallback must not error");

    assert_eq!(
        results.total_variants_processed, 0,
        "a named chromosome set with an empty plan is an empty result and must not stream"
    );
    assert!(results.metrics.is_empty());
}

#[test]
fn streaming_runner_filters_raw_variant_ids_before_decode() {
    let mut rejected = make_genotype("chr1:100:A:G", &[], &[0], &[]);
    rejected.set_encoded_allele_flip(true);
    let kept = make_genotype("chr1:200:C:T", &[0], &[1], &[]);
    let repo = StreamingRepository {
        variants: vec![rejected, kept],
    };
    let filter = VariantFilter::from_variant_ids(vec!["chr1:200:C:T".to_string()]);
    let sample_set = SampleSet::all_samples(4, "all".to_string());
    let runner = VariantQCRunner::new(
        &repo,
        VariantQCConfig::default(),
        StorageCodingContext {
            dataset_coding: DatasetGenotypeCoding::STANDARD,
            master_n_samples: 4,
        },
    );

    let results = runner
        .run_qc_analysis(&[sample_set], Some(&filter))
        .expect("rejected invalid row must not be decoded");

    assert_eq!(results.total_variants_processed, 1);
    assert_eq!(results.metrics[0].variant_id, "chr1:200:C:T");
}

#[test]
fn planned_runner_filters_raw_variant_ids_before_decode() {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("dataset.roar");
    let mut rejected = make_genotype("chr1:100:A:G", &[], &[0], &[]);
    rejected.set_encoded_allele_flip(true);
    let kept = make_genotype("chr1:200:C:T", &[0], &[1], &[]);

    ParquetGenotypeRepository::build_dataset(
        &[rejected, kept],
        (0..4).map(|idx| format!("s{idx}")).collect(),
    )
    .output_path(roar_dir.to_str().unwrap())
    .description("filter before decode regression")
    .rows_per_batch(10)
    .batches_per_file(1)
    .build()
    .unwrap();

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();
    let filter = VariantFilter::from_position_range("chr1".to_string(), 200, 200);
    let sample_set = SampleSet::all_samples(4, "all".to_string());
    let runner = VariantQCRunner::new(&repo, VariantQCConfig::default(), storage_coding(&repo));

    let results = runner
        .run_qc_analysis(&[sample_set], Some(&filter))
        .expect("rejected invalid row must not be decoded");

    assert_eq!(results.total_variants_processed, 1);
    assert_eq!(results.metrics[0].variant_id, "chr1:200:C:T");
}

#[test]
fn test_variant_qc_runner_with_sample_ids() {
    let (tmp, sample_ids) = build_test_dataset();
    let roar_dir = tmp.path().join("dataset.roar");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();
    let sample_set = SampleSet::all_samples(sample_ids.len() as u32, "all".to_string());

    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: Some(SampleIdOptions {
            all_sample_ids: sample_ids.clone(),
            include_missing: true,
            include_ref: true,
        }),
    };

    let runner = VariantQCRunner::new(&repo, config, storage_coding(&repo));
    let results = runner.run_qc_analysis(&[sample_set], None).unwrap();

    assert_eq!(results.total_variants_processed, 3);
    assert_eq!(results.metrics.len(), 3);

    let m1 = results
        .metrics
        .iter()
        .find(|m| m.variant_id == "chr1:100:A:G")
        .unwrap();
    assert_eq!(m1.n_het, 2);
    assert_eq!(m1.n_hom_alt, 1);
    assert_eq!(m1.n_missing, 1);
    assert_eq!(m1.n_hom_ref, 2);

    let het_ids = m1.het_sample_ids.as_ref().unwrap();
    assert_eq!(het_ids, &["SAMPLE_000", "SAMPLE_001"]);

    let hom_alt_ids = m1.hom_alt_sample_ids.as_ref().unwrap();
    assert_eq!(hom_alt_ids, &["SAMPLE_002"]);

    let missing_ids = m1.missing_sample_ids.as_ref().unwrap();
    assert_eq!(missing_ids, &["SAMPLE_003"]);

    let ref_ids = m1.hom_ref_sample_ids.as_ref().unwrap();
    assert_eq!(ref_ids, &["SAMPLE_004", "SAMPLE_005"]);
}

#[test]
fn test_variant_qc_runner_with_variant_filter() {
    let (tmp, sample_ids) = build_test_dataset();
    let roar_dir = tmp.path().join("dataset.roar");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();
    let sample_set = SampleSet::all_samples(sample_ids.len() as u32, "all".to_string());

    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: Some(SampleIdOptions {
            all_sample_ids: sample_ids.clone(),
            include_missing: false,
            include_ref: false,
        }),
    };

    let filter_ids: HashSet<String> = ["chr1:100:A:G", "chr2:50:G:A"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let filter = VariantFilter::VariantIds(filter_ids);

    let runner = VariantQCRunner::new(&repo, config, storage_coding(&repo));
    let results = runner
        .run_qc_analysis(&[sample_set], Some(&filter))
        .unwrap();

    assert_eq!(results.total_variants_processed, 2);
    let variant_ids: Vec<&str> = results
        .metrics
        .iter()
        .map(|m| m.variant_id.as_str())
        .collect();
    assert!(variant_ids.contains(&"chr1:100:A:G"));
    assert!(variant_ids.contains(&"chr2:50:G:A"));
    assert!(!variant_ids.contains(&"chr1:200:C:T"));

    for m in &results.metrics {
        assert!(m.het_sample_ids.is_some());
        assert!(m.hom_alt_sample_ids.is_some());
        assert!(m.missing_sample_ids.is_none());
        assert!(m.hom_ref_sample_ids.is_none());
    }
}

#[test]
fn test_variant_qc_runner_parquet_export_with_sample_ids() {
    let (tmp, sample_ids) = build_test_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let output_parquet = tmp.path().join("qc_results.parquet");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();
    let sample_set = SampleSet::all_samples(sample_ids.len() as u32, "all".to_string());

    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: Some(SampleIdOptions {
            all_sample_ids: sample_ids.clone(),
            include_missing: true,
            include_ref: false,
        }),
    };

    let runner = VariantQCRunner::new(&repo, config, storage_coding(&repo));
    let results = runner.run_qc_analysis(&[sample_set], None).unwrap();

    results.export_to_parquet(&output_parquet).unwrap();

    let pl_path = polars::polars_utils::pl_path::PlRefPath::try_from_path(&output_parquet).unwrap();
    let df = polars::prelude::LazyFrame::scan_parquet(pl_path, Default::default())
        .unwrap()
        .collect()
        .unwrap();

    assert_eq!(df.height(), 3);

    let col_names: Vec<&str> = df
        .get_column_names()
        .into_iter()
        .map(|s| s.as_str())
        .collect();
    assert!(col_names.contains(&"het_sample_ids"));
    assert!(col_names.contains(&"hom_alt_sample_ids"));
    assert!(col_names.contains(&"missing_sample_ids"));
    assert!(!col_names.contains(&"hom_ref_sample_ids"));
}

#[test]
fn test_variant_qc_runner_parquet_export_without_sample_ids() {
    let (tmp, sample_ids) = build_test_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let output_parquet = tmp.path().join("qc_no_ids.parquet");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();
    let sample_set = SampleSet::all_samples(sample_ids.len() as u32, "all".to_string());

    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: None,
    };

    let runner = VariantQCRunner::new(&repo, config, storage_coding(&repo));
    let results = runner.run_qc_analysis(&[sample_set], None).unwrap();

    results.export_to_parquet(&output_parquet).unwrap();

    let pl_path = polars::polars_utils::pl_path::PlRefPath::try_from_path(&output_parquet).unwrap();
    let df = polars::prelude::LazyFrame::scan_parquet(pl_path, Default::default())
        .unwrap()
        .collect()
        .unwrap();

    assert_eq!(df.height(), 3);

    let col_names: Vec<&str> = df
        .get_column_names()
        .into_iter()
        .map(|s| s.as_str())
        .collect();
    assert!(!col_names.contains(&"het_sample_ids"));
    assert!(!col_names.contains(&"hom_alt_sample_ids"));
    assert!(!col_names.contains(&"missing_sample_ids"));
    assert!(!col_names.contains(&"hom_ref_sample_ids"));
}
