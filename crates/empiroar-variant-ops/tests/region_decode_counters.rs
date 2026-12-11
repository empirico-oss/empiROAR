//! `--region` decodes only the row groups that overlap the interval.
//!
//! `DecodeIoSnapshot` counters are process-global, so a delta taken while any
//! other test in the same binary decodes is inflated. This binary holds one
//! serial test, and cargo runs test binaries one at a time, so the deltas
//! below count only the run they bracket.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::run_metadata::{RunAnnotations, RunId};
use empiroar_variant_ops::run::{execute_variant_qc_analysis, SampleSetConfig, VariantQcConfig};
use empiroar_variant_ops::variant_filter::{VariantFilterConfig, VariantFilterRunner};

/// `chr1:1000..=1015` in four single-row-group files of four rows, then one
/// `chr2` file.
fn build_dataset(root: &std::path::Path) -> String {
    let roar = root.join("dataset.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let mut genotypes = Vec::new();
    for (chrom, count) in [("chr1", 16u32), ("chr2", 4)] {
        for index in 0..count {
            let mut genotype = ETXRoaringGenotype::new(format!("{chrom}:{}:A:G", 1000 + index));
            genotype.hets.add(index % 6);
            genotype.encoded_homs.add((index + 1) % 6);
            genotype.missings.add((index + 2) % 6);
            genotypes.push(genotype);
        }
    }
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("region fixture")
        .rows_per_batch(4)
        .batches_per_file(1)
        .threads(1)
        .build()
        .unwrap();
    roar.to_str().unwrap().to_string()
}

fn interval() -> RegionalInterval {
    RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1005,
        end_pos: 1010,
    }
}

fn row_groups_read_by(run: impl FnOnce()) -> u64 {
    let before = DecodeIoSnapshot::capture();
    run();
    DecodeIoSnapshot::capture().delta(&before).row_groups_read
}

#[test]
fn region_runs_decode_only_overlapping_row_groups() {
    let tmp = tempfile::tempdir().unwrap();
    let roar = build_dataset(tmp.path());
    let total_row_groups: usize = ParquetGenotypeRepository::new(&roar)
        .unwrap()
        .plan_blocks(&BlockPlanRequest::new(1).row_group_aligned(true))
        .unwrap()
        .iter()
        .map(|block| block.row_groups.len())
        .sum();
    assert_eq!(total_row_groups, 5);

    let full_filter = row_groups_read_by(|| {
        VariantFilterRunner::new(VariantFilterConfig {
            input_path: roar.clone(),
            output_path: tmp.path().join("filter_all").to_string_lossy().to_string(),
            description: "all".to_string(),
            ..Default::default()
        })
        .execute()
        .expect("unfiltered variant-filter run");
    });
    assert_eq!(
        full_filter, 5,
        "an unfiltered variant-filter run decodes every row group"
    );

    let region_filter = row_groups_read_by(|| {
        VariantFilterRunner::new(VariantFilterConfig {
            input_path: roar.clone(),
            output_path: tmp
                .path()
                .join("filter_region")
                .to_string_lossy()
                .to_string(),
            regions: vec![interval()],
            description: "region".to_string(),
            ..Default::default()
        })
        .execute()
        .expect("region variant-filter run");
    });
    assert_eq!(
        region_filter, 2,
        "variant-filter --region decodes only the two overlapping row groups"
    );

    let region_qc = row_groups_read_by(|| {
        execute_variant_qc_analysis(VariantQcConfig {
            genetic_data_path: roar.clone(),
            output_path: tmp.path().join("qc_region").to_string_lossy().to_string(),
            num_threads: 1,
            hwe_enabled: false,
            batch_size: 100,
            sample_sets: vec![SampleSetConfig {
                name: "all".to_string(),
                sample_file: None,
                sample_indices: None,
                all_samples: true,
            }],
            include_sample_ids: false,
            include_missing_sample_ids: false,
            include_ref_sample_ids: false,
            variant_list_file: None,
            regions: vec![interval()],
            chromosomes: Vec::new(),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: RunAnnotations {
                run_id: Some(RunId::parse("qc-region").unwrap()),
                ..RunAnnotations::default()
            },
        })
        .expect("region variant-qc run");
    });
    assert_eq!(
        region_qc, 2,
        "variant-qc --region decodes only the two overlapping row groups"
    );
}
