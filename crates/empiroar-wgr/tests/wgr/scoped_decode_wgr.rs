//! Scoped Level-0 decode equals a full decode on the kept master ids.

use std::sync::{Arc, Mutex, Once};
use std::thread::ThreadId;

use log::{LevelFilter, Log, Metadata, Record};

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::container_scope::CONTAINER_WIDTH;
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::sample_utils::SampleSet as IdentitySampleSet;
use empiroar_wgr::cohort::CohortVariantFilter;
use empiroar_wgr::runner::DefaultWgrRunner;
use ndarray::Array2;

/// Process counters are cumulative. One test at a time keeps a delta honest.
static DECODE_COUNTERS: Mutex<()> = Mutex::new(());
static DECODE_LOG: Mutex<Vec<(ThreadId, String)>> = Mutex::new(Vec::new());

struct DecodeLog;

impl Log for DecodeLog {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= LevelFilter::Info
    }

    fn log(&self, record: &Record) {
        if record.target().contains("empiroar_wgr") {
            DECODE_LOG
                .lock()
                .unwrap()
                .push((std::thread::current().id(), format!("{}", record.args())));
        }
    }

    fn flush(&self) {}
}

fn install_decode_log() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = log::set_logger(&DecodeLog);
        log::set_max_level(LevelFilter::Info);
    });
}

fn take_decode_lines() -> Vec<String> {
    let mine = std::thread::current().id();
    DECODE_LOG
        .lock()
        .unwrap()
        .drain(..)
        .filter_map(|(thread, line)| {
            (thread == mine && line.starts_with("decode stats:")).then_some(line)
        })
        .collect()
}

#[test]
fn decode_stats_log_keeps_only_the_calling_thread() {
    let _guard = DECODE_COUNTERS.lock().unwrap();
    install_decode_log();
    DECODE_LOG.lock().unwrap().clear();
    let other = std::thread::spawn(|| {
        log::info!(target: "empiroar_wgr", "decode stats: other-thread");
    });
    other.join().unwrap();
    log::info!(target: "empiroar_wgr", "decode stats: this-thread");
    log::info!(target: "empiroar_wgr", "not a decode line");
    assert_eq!(
        take_decode_lines(),
        vec!["decode stats: this-thread".to_string()]
    );
}

const MASTER_CONTAINERS: u32 = 3;

fn sample_in(container: u32, offset: u32) -> u32 {
    container * CONTAINER_WIDTH + offset
}

fn orientation(encoded_allele_is_alt: bool, encoded_allele_flip: bool) -> VariantOrientation {
    VariantOrientation::from_parquet_columns(encoded_allele_is_alt, encoded_allele_flip)
}

fn genotype(
    variant_id: &str,
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
) -> ETXRoaringGenotype {
    let mut hets_bitmap = Bitmap::new();
    let mut alternate_homs_bitmap = Bitmap::new();
    let mut missings_bitmap = Bitmap::new();
    for &index in hets {
        hets_bitmap.add(index);
    }
    for &index in encoded_homs {
        alternate_homs_bitmap.add(index);
    }
    for &index in missings {
        missings_bitmap.add(index);
    }
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets_bitmap,
        alternate_homs_bitmap,
        missings_bitmap,
        orientation(encoded_allele_is_alt, encoded_allele_flip),
    )
}

struct CodingCase {
    name: &'static str,
    minor_allele_encoded: bool,
    reference_used: bool,
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
}

fn coding_cases() -> Vec<CodingCase> {
    vec![
        CodingCase {
            name: "direct-storage",
            minor_allele_encoded: false,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "flipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: true,
        },
        CodingCase {
            name: "unflipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "reference-swapped",
            minor_allele_encoded: false,
            reference_used: true,
            encoded_allele_is_alt: false,
            encoded_allele_flip: false,
        },
    ]
}

fn kept_indices() -> [u32; 2] {
    [sample_in(0, 7), sample_in(1, 11)]
}

fn outside_index() -> u32 {
    sample_in(2, 3)
}

fn build_dataset(coding: &CodingCase) -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let n_samples = CONTAINER_WIDTH * MASTER_CONTAINERS;
    let sample_ids: Vec<String> = (0..n_samples).map(|index| format!("S{index}")).collect();
    let [kept_a, kept_b] = kept_indices();
    let outside = outside_index();
    // The only stored call on the second row is outside the kept containers.
    // A flipped or reference-swapped complement makes `kept_a` hom-alt. A
    // `0..n_kept` flip after remap never sees that stored call.
    let genotypes = vec![
        genotype(
            "chr1:1000:A:T",
            &[kept_b],
            &[],
            &[],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
        genotype(
            "chr1:2000:C:G",
            &[],
            &[outside],
            &[],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
    ];
    let _ = kept_a;
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("scoped wgr level-0")
        .rows_per_batch(2)
        .batches_per_file(1)
        .coding(DatasetCodingMetadata::new(
            coding.reference_used,
            coding.minor_allele_encoded,
            None,
        ))
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn full_master_matrix(path: &str) -> (Array2<f64>, Vec<String>) {
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let master_ids = repo.metadata.sample_ids.clone();
    let master_n = master_ids.len() as u32;
    let universe = Bitmap::from_range(0..master_n);
    let blocks = repo.plan_blocks(&BlockPlanRequest::new(64)).unwrap();
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let coding = empiroar_core::genotype_orientation::DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let mut scratch = ETXRoaringGenotype::new("scratch".to_string());
    let mut decoded = Vec::with_capacity(rows.len());
    for row in &rows {
        let view = coding
            .alt_coded_for_analysis_within(&row.genotype, &universe, &mut scratch)
            .unwrap();
        decoded.push(view.genotype().clone());
    }
    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &decoded,
        &master_ids,
        empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        master_n,
    )
    .unwrap();
    (matrix, master_ids)
}

fn kept_rows_of(full: &Array2<f64>, master_ids: &[String], kept: &[String]) -> Array2<f64> {
    Array2::from_shape_fn((kept.len(), full.ncols()), |(row, col)| {
        let master_row = master_ids.iter().position(|id| id == &kept[row]).unwrap();
        full[[master_row, col]]
    })
}

fn kept_ids(repo: &ParquetGenotypeRepository) -> Vec<String> {
    kept_indices()
        .into_iter()
        .map(|index| repo.metadata.sample_ids[index as usize].clone())
        .collect()
}

fn level0_matrix(path: &str, sample_ids: &[String]) -> (Array2<f64>, String) {
    install_decode_log();
    DECODE_LOG.lock().unwrap().clear();
    let repo = Arc::new(ParquetGenotypeRepository::new(path).unwrap());
    let matrix = DefaultWgrRunner::level0_genotype_matrix_for_ids(repo, sample_ids, 64).unwrap();
    let lines = take_decode_lines();
    assert_eq!(
        lines.len(),
        1,
        "Level-0 must log one decode stats line, got {lines:?}"
    );
    (matrix, lines.into_iter().next().unwrap())
}

fn assert_matrices_equal(coding: &str, scoped: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(scoped.dim(), expected.dim(), "{coding}: shape");
    for (lhs, rhs) in scoped.iter().zip(expected.iter()) {
        assert!(
            (lhs - rhs).abs() < 1e-12,
            "{coding}: matrix mismatch lhs={lhs} rhs={rhs}"
        );
    }
}

#[test]
fn scoped_level0_matches_full_decode_on_the_kept_ids() {
    let _guard = DECODE_COUNTERS.lock().unwrap();
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        assert_eq!(
            repo.metadata.minor_allele_encoded, coding.minor_allele_encoded,
            "{}",
            coding.name
        );
        assert_eq!(
            repo.metadata.reference_used, coding.reference_used,
            "{}",
            coding.name
        );

        let kept = kept_ids(&repo);
        let full_ids = repo.metadata.sample_ids.clone();
        let (full, master_ids) = full_master_matrix(&path);
        let expected = kept_rows_of(&full, &master_ids, &kept);

        let before = DecodeIoSnapshot::capture();
        let (scoped, scoped_line) = level0_matrix(&path, &kept);
        let delta = DecodeIoSnapshot::capture().delta(&before);
        assert!(
            scoped_line.contains("containers_skipped="),
            "{} missing decode stats line: {scoped_line}",
            coding.name
        );
        assert!(
            delta.containers_skipped > 0,
            "{} subset must skip the untouched container, got {}",
            coding.name,
            delta.containers_skipped
        );
        assert!(delta.containers_decoded > 0, "{}", coding.name);
        assert_matrices_equal(&coding.name, &scoped, &expected);

        // A full-cohort Level-0 run of the same fixture touches every container.
        let before_full = DecodeIoSnapshot::capture();
        let (_full, full_line) = level0_matrix(&path, &full_ids);
        let full_delta = DecodeIoSnapshot::capture().delta(&before_full);
        assert!(
            full_line.contains("containers_skipped=0"),
            "{} full-cohort line: {full_line}",
            coding.name
        );
        assert_eq!(
            full_delta.containers_skipped, 0,
            "{} full-cohort run skipped containers",
            coding.name
        );
    }
}

#[test]
fn scoped_level0_does_not_paint_an_outside_index_hom_alt() {
    let _guard = DECODE_COUNTERS.lock().unwrap();
    let coding = coding_cases()
        .into_iter()
        .find(|coding| coding.name == "flipped-minor-encoded")
        .unwrap();
    let (_tmp, path) = build_dataset(&coding);
    let repo = ParquetGenotypeRepository::new(&path).unwrap();
    let kept = kept_ids(&repo);
    let (scoped, _) = level0_matrix(&path, &kept);
    let mut scope = Bitmap::new();
    for index in kept_indices() {
        scope.add(index);
    }
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(64).with_decode_scope(&scope))
        .unwrap();
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let mut scratch = ETXRoaringGenotype::new("scratch".to_string());
    let coding_meta =
        empiroar_core::genotype_orientation::DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        );
    for row in &rows {
        let decoded = coding_meta
            .alt_coded_for_analysis_within(&row.genotype, &scope, &mut scratch)
            .unwrap();
        assert!(
            !decoded.genotype().encoded_homs.contains(outside_index()),
            "scoped complement paints the outside index as hom-alt"
        );
    }
    let (full, master_ids) = full_master_matrix(&path);
    let expected = kept_rows_of(&full, &master_ids, &kept);
    assert_matrices_equal("flipped-minor-encoded", &scoped, &expected);
    let kept_row = master_ids.iter().position(|id| id == &kept[0]).unwrap();
    assert!(
        full[[kept_row, 1]] > 1.5,
        "full-master complement must place hom-alt on the kept id, got {}",
        full[[kept_row, 1]]
    );
}

#[test]
fn plan_filtered_variant_ids_does_not_reindex_or_drop_the_fill_variant() {
    let _guard = DECODE_COUNTERS.lock().unwrap();
    let coding = coding_cases()
        .into_iter()
        .find(|coding| coding.name == "flipped-minor-encoded")
        .unwrap();
    let (_tmp, path) = build_dataset(&coding);
    let repo = Arc::new(ParquetGenotypeRepository::new(&path).unwrap());
    let master_n = repo.metadata.sample_ids.len() as u32;
    let kept = kept_ids(repo.as_ref());
    let repo_dyn: Arc<dyn GenotypeRepository> = repo.clone();
    let mut runner = DefaultWgrRunner::new().with_genotype_ids(repo_dyn, kept.clone());

    let cohort = empiroar_wgr::cohort::WgrCohort {
        sample_set: IdentitySampleSet::from_indices(&kept_indices(), "kept".to_string()),
        source_path: None,
        variant_qc: {
            let mut thresholds = SampleSetVariantQcConfig::default();
            thresholds.min_mac = Some(1);
            thresholds
        },
        variant_allowlist: None,
        variant_list_filter_source: None,
        variant_list_source: None,
    };
    runner = runner.with_variant_filter(CohortVariantFilter::from_cohort(&cohort));

    let kept_ids = runner.plan_filtered_variant_ids_for_test(64, 0, 1).unwrap();
    assert_eq!(
        kept_ids.len(),
        1,
        "planning must keep the variant whose complement the kept set still counts"
    );
    assert!(
        kept_ids.iter().any(|id| id == "chr1:1000:A:T"),
        "scoped planning dropped the variant the fill still needs: {kept_ids:?}"
    );
    assert!(
        !kept_ids.iter().any(|id| id == "chr1:2000:C:G"),
        "min_mac kept a variant whose only alt call is outside the sample set"
    );

    let planned = repo
        .plan_blocks(&BlockPlanRequest::new(64).with_sample_filter(&kept))
        .unwrap();
    let remapped = ParquetGenotypeRepository::process_block_from_metadata(&planned[0]).unwrap();
    assert!(
        remapped.iter().any(|row| row.hets.minimum() == Some(1)
            || row.encoded_homs.minimum() == Some(1)
            || row.missings.minimum() == Some(1)),
        "with_sample_filter reindexes master ids into 0..n_kept"
    );

    let planned_by_runner = repo.plan_blocks(&BlockPlanRequest::new(64)).unwrap();
    let master_rows =
        ParquetGenotypeRepository::process_block_from_metadata(&planned_by_runner[0]).unwrap();
    assert!(
        master_rows
            .iter()
            .any(|row| row.hets.contains(sample_in(1, 11))
                || row.encoded_homs.contains(outside_index())),
        "planning without a sample filter keeps the master index"
    );
    assert!(
        master_rows.iter().all(|row| {
            row.hets.maximum().is_none_or(|index| index < master_n)
                && row
                    .encoded_homs
                    .maximum()
                    .is_none_or(|index| index < master_n)
                && row.missings.maximum().is_none_or(|index| index < master_n)
        }),
        "planning decode must stay in master space"
    );
}
