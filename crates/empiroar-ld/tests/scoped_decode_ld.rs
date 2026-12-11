//! Scoped LD decode equals an unscoped full decode on the include-list ids.
//!
//! The expected r², signed r, and prune/clump kept sets come from a run whose
//! include list is the same ids and whose plan has no decode scope. An id
//! absent from the master stays in that list and still counts as missing.

use std::sync::{Mutex, Once};

use log::{LevelFilter, Log, Metadata, Record};

use arrow::array::{Array, Float64Array, StringArray};
use arrow::record_batch::RecordBatch;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_core::roaring_bit_counts::calculate_ld_metrics_signed;
use empiroar_genotype_io::container_scope::CONTAINER_WIDTH;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ClumpSampleSet,
    DelimitedTextPValueSource, TextColumns,
};
use empiroar_ld::ld_prune::{run_ld_prune, LdPruneConfig, LdPruneSampleSet, PruneMode};
use empiroar_ld::parquet_ld::{calculate_ld, LDConfig, LdMetrics};
use empiroar_storage::LocalStorageBackend;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

static DECODE_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct DecodeLog;

impl Log for DecodeLog {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= LevelFilter::Debug
    }

    fn log(&self, record: &Record) {
        if record.target().contains("empiroar_ld") {
            DECODE_LOG
                .lock()
                .unwrap()
                .push(format!("{}", record.args()));
        }
    }

    fn flush(&self) {}
}

fn install_decode_log() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = log::set_logger(&DecodeLog);
        // The decode stats summary is logged at DEBUG.
        log::set_max_level(LevelFilter::Debug);
    });
}

static LOG_LOCK: Mutex<()> = Mutex::new(());

fn take_decode_lines() -> Vec<String> {
    DECODE_LOG
        .lock()
        .unwrap()
        .drain(..)
        .filter(|line| line.starts_with("decode stats:"))
        .collect()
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

fn present_indices() -> [u32; 2] {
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
    let [kept_a, kept_b] = present_indices();
    let outside = outside_index();
    // The second row stores its only call outside the include-list containers.
    // A flipped or reference-swapped complement makes `kept_a` hom-alt. Dropping
    // that container and then counting the stored slot changes the sign and the
    // original-ALT frequency.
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
        genotype(
            "chr1:3000:G:A",
            &[kept_a],
            &[kept_b],
            &[],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("scoped ld")
        .rows_per_batch(3)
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

fn include_ids(repo: &ParquetGenotypeRepository, absent: bool) -> Vec<String> {
    let mut ids: Vec<String> = present_indices()
        .into_iter()
        .map(|index| repo.metadata.sample_ids[index as usize].clone())
        .collect();
    if absent {
        ids.push("NOT_IN_MASTER".to_string());
    }
    ids
}

fn unscoped_pairs(path: &str, include: &[String]) -> Vec<PairRow> {
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let coding = dataset_coding(&repo);
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(64).with_sample_filter(include))
        .unwrap();
    assert!(
        blocks.iter().all(|block| {
            block
                .row_groups
                .iter()
                .all(|row| row.metadata.decode_scope.is_none())
        }),
        "the expected value is an unscoped full decode"
    );
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let total = include.len() as u32;
    let rows: Vec<_> = rows
        .into_iter()
        .filter(|row| variant_has_variance(&row.genotype, total))
        .collect();
    let mut pairs = Vec::new();
    for left in 0..rows.len() {
        for right in (left + 1)..rows.len() {
            let (r2, _, sign) =
                calculate_ld_metrics_signed(&rows[left].genotype, &rows[right].genotype, total);
            let flip_left = coding.requires_alt_complement(&rows[left].genotype);
            let flip_right = coding.requires_alt_complement(&rows[right].genotype);
            let alt = sign.alt_referenced(flip_left, flip_right);
            let r_signed = alt.multiplier() * r2.sqrt();
            pairs.push(PairRow {
                variant1: rows[left].genotype.variant_id.clone(),
                variant2: rows[right].genotype.variant_id.clone(),
                r2,
                r_signed,
                aaf1: orig_alt_freq(&rows[left].genotype, total, flip_left),
                aaf2: orig_alt_freq(&rows[right].genotype, total, flip_right),
            });
        }
    }
    pairs.sort_by(|left, right| {
        (&left.variant1, &left.variant2).cmp(&(&right.variant1, &right.variant2))
    });
    pairs
}

fn variant_has_variance(genotype: &ETXRoaringGenotype, total_samples: u32) -> bool {
    let missing = genotype.missings.cardinality() as u32;
    let observed = total_samples.saturating_sub(missing);
    if observed == 0 {
        return false;
    }
    let het = genotype.hets.cardinality() as u64;
    let alt = genotype.encoded_homs.cardinality() as u64;
    let sum = het + 2 * alt;
    let ssq = het + 4 * alt;
    ssq * u64::from(observed) != sum * sum
}

fn orig_alt_freq(genotype: &ETXRoaringGenotype, total_samples: u32, flip: bool) -> f64 {
    let missing = genotype.missings.cardinality() as u32;
    let observed = total_samples.saturating_sub(missing);
    if observed == 0 {
        return 0.0;
    }
    let stored = (genotype.hets.cardinality() as f64
        + 2.0 * genotype.encoded_homs.cardinality() as f64)
        / (2.0 * observed as f64);
    if flip {
        1.0 - stored
    } else {
        stored
    }
}

fn ld_config(sample_ids: Option<Vec<String>>, coding: DatasetGenotypeCoding) -> LDConfig {
    LDConfig {
        window_kb: 1_000,
        ld_window: 10,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        sample_ids,
        genotype_coding: coding,
        ..LDConfig::default()
    }
}

struct PairRow {
    variant1: String,
    variant2: String,
    r2: f64,
    r_signed: f64,
    aaf1: f64,
    aaf2: f64,
}

fn read_pairs(path: &std::path::Path) -> Vec<PairRow> {
    let file = std::fs::File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut rows = Vec::new();
    for batch in reader {
        let batch: RecordBatch = batch.unwrap();
        let variant1 = batch
            .column_by_name("variant1")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let variant2 = batch
            .column_by_name("variant2")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let r2 = batch
            .column_by_name("r2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let r_signed = batch
            .column_by_name("r_signed")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let aaf1 = batch
            .column_by_name("aaf1")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let aaf2 = batch
            .column_by_name("aaf2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            rows.push(PairRow {
                variant1: variant1.value(row).to_string(),
                variant2: variant2.value(row).to_string(),
                r2: r2.value(row),
                r_signed: r_signed.value(row),
                aaf1: aaf1.value(row),
                aaf2: aaf2.value(row),
            });
        }
    }
    rows.sort_by(|left, right| {
        (&left.variant1, &left.variant2).cmp(&(&right.variant1, &right.variant2))
    });
    rows
}

fn run_report(
    path: &str,
    sample_ids: Option<Vec<String>>,
    coding: DatasetGenotypeCoding,
    out: &std::path::Path,
) -> (u32, String) {
    let _log = LOG_LOCK.lock().unwrap();
    install_decode_log();
    DECODE_LOG.lock().unwrap().clear();
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let storage = std::sync::Arc::new(LocalStorageBackend);
    let summary = calculate_ld(
        &repo,
        total,
        ld_config(sample_ids, coding),
        out.to_str().unwrap(),
        storage,
    )
    .unwrap();
    let lines = take_decode_lines();
    assert_eq!(
        lines.len(),
        1,
        "r² must log one decode stats line, got {lines:?}"
    );
    (
        summary.sample_count_for_ld,
        lines.into_iter().next().unwrap(),
    )
}

fn skipped_of(line: &str) -> u64 {
    line.split("containers_skipped=")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn assert_pairs_equal(coding: &str, scoped: &[PairRow], expected: &[PairRow]) {
    assert_eq!(scoped.len(), expected.len(), "{coding}: pair count");
    assert!(!scoped.is_empty(), "{coding}: expected at least one pair");
    for (left, right) in scoped.iter().zip(expected.iter()) {
        assert_eq!(left.variant1, right.variant1, "{coding}");
        assert_eq!(left.variant2, right.variant2, "{coding}");
        assert!(
            (left.r2 - right.r2).abs() < 1e-12,
            "{coding}: r² {} vs {}",
            left.r2,
            right.r2
        );
        assert!(
            (left.r_signed - right.r_signed).abs() < 1e-12,
            "{coding}: signed r {} vs {}",
            left.r_signed,
            right.r_signed
        );
        assert!(
            (left.aaf1 - right.aaf1).abs() < 1e-12 && (left.aaf2 - right.aaf2).abs() < 1e-12,
            "{coding}: aaf moved"
        );
    }
}

fn dataset_coding(repo: &ParquetGenotypeRepository) -> DatasetGenotypeCoding {
    DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    )
}

#[test]
fn scoped_ld_matches_unscoped_full_decode() {
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        assert_eq!(
            repo.metadata.minor_allele_encoded, coding.minor_allele_encoded,
            "{}",
            coding.name
        );
        let ids = include_ids(&repo, true);
        let coding_meta = dataset_coding(&repo);
        let expected = unscoped_pairs(&path, &ids);
        let out = tempfile::tempdir().unwrap();
        let scoped_path = out.path().join("scoped.parquet");

        let (scoped_n, scoped_line) =
            run_report(&path, Some(ids.clone()), coding_meta, &scoped_path);
        assert_eq!(
            scoped_n,
            ids.len() as u32,
            "{} total_samples must stay the include-list length",
            coding.name
        );
        assert!(
            scoped_line.contains("containers_skipped="),
            "{} missing decode stats line: {scoped_line}",
            coding.name
        );
        assert!(
            skipped_of(&scoped_line) > 0,
            "{} subset must skip the untouched container, line {scoped_line}",
            coding.name
        );
        assert_pairs_equal(&coding.name, &read_pairs(&scoped_path), &expected);

        let full_path = out.path().join("full.parquet");
        let (full_n, full_line) = run_report(&path, None, coding_meta, &full_path);
        assert_eq!(
            full_n, repo.metadata.total_sample_count as u32,
            "{}",
            coding.name
        );
        assert!(
            full_line.contains("containers_skipped=0"),
            "{} full-cohort line: {full_line}",
            coding.name
        );
        assert_eq!(
            skipped_of(&full_line),
            0,
            "{} full-cohort line: {full_line}",
            coding.name
        );
    }
}

fn unscoped_qc_pass(path: &str, include: &[String]) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(64).with_sample_filter(include))
        .unwrap();
    assert!(blocks.iter().all(|block| {
        block
            .row_groups
            .iter()
            .all(|row| row.metadata.decode_scope.is_none())
    }));
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let total = include.len() as u32;
    rows.into_iter()
        .filter(|row| variant_has_variance(&row.genotype, total))
        .map(|row| row.genotype.variant_id)
        .collect()
}

fn prune_config(
    path: &str,
    out: &std::path::Path,
    sample_ids: Option<Vec<String>>,
) -> LdPruneConfig {
    LdPruneConfig {
        genetic_data_path: path.to_string(),
        output_dir: out.to_path_buf(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        r2_threshold: 0.99,
        window_kb: 1_000,
        window_variants: 10,
        prune_mode: PruneMode::Greedy,
        prune_batch_size: 0,
        prune_prefetch_depth: 1,
        prune_decode_width: 1,
        prune_tile_blocks: 0,
        prune_tile_halo_blocks: 0,
        prune_wave_blocks: 0,
        debug_decisions_path: None,
        target_chromosomes: Vec::new(),
        variant_list_allowlist: None,
        sample_sets: vec![LdPruneSampleSet {
            sample_set_id: "subset".to_string(),
            sample_ids,
            variant_qc: SampleSetVariantQcConfig::default(),
        }],
        dense_fast_path: empiroar_ld::ld_prune::DenseFastPath::Off,
        pack_mode: empiroar_ld::ld_prune::PackMode::All,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Off,
    }
}

fn kept_ids(out: &std::path::Path) -> Vec<String> {
    let path = out
        .join("sample_set_id=subset")
        .join("chrom=chr1")
        .join("prune.in");
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

fn run_prune(path: &str, sample_ids: Option<Vec<String>>, out: &std::path::Path) -> (u32, String) {
    let _log = LOG_LOCK.lock().unwrap();
    install_decode_log();
    DECODE_LOG.lock().unwrap().clear();
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let run = run_ld_prune(&repo, total, &prune_config(path, out, sample_ids)).unwrap();
    let lines = take_decode_lines();
    assert_eq!(
        lines.len(),
        1,
        "prune must log one decode stats line, got {lines:?}"
    );
    (
        run.summaries[0].sample_count_for_ld,
        lines.into_iter().next().unwrap(),
    )
}

#[test]
fn scoped_prune_kept_set_matches_unscoped_full_decode() {
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        let ids = include_ids(&repo, true);
        let expected = unscoped_qc_pass(&path, &ids);
        let out = tempfile::tempdir().unwrap();
        let scoped_dir = out.path().join("scoped");
        let (scoped_n, scoped_line) = run_prune(&path, Some(ids.clone()), &scoped_dir);
        assert_eq!(scoped_n, ids.len() as u32, "{}", coding.name);
        let mut kept = kept_ids(&scoped_dir);
        kept.sort();
        let mut expected = expected;
        expected.sort();
        assert_eq!(kept, expected, "{}", coding.name);
        assert!(
            skipped_of(&scoped_line) > 0,
            "{} prune must skip the untouched container, line {scoped_line}",
            coding.name
        );

        let full_dir = out.path().join("full");
        let (full_n, full_line) = run_prune(&path, None, &full_dir);
        assert_eq!(full_n, repo.metadata.total_sample_count as u32);
        assert!(
            full_line.contains("containers_skipped=0"),
            "{} full-cohort prune line: {full_line}",
            coding.name
        );
        assert_eq!(skipped_of(&full_line), 0, "{full_line}");
    }
}

fn write_assoc(path: &std::path::Path) {
    std::fs::write(
        path,
        "SNP\tP\nchr1:1000:A:T\t1e-8\nchr1:2000:C:G\t1e-6\nchr1:3000:G:A\t1e-4\n",
    )
    .unwrap();
}

fn clump_config(path: &str, out: &std::path::Path, sample_ids: Option<Vec<String>>) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: path.to_string(),
        output_dir: out.to_path_buf(),
        p1: 1e-5,
        p2: 1.0,
        r2_threshold: 0.99,
        clump_kb: 1_000,
        clump_mode: ClumpMode::Greedy,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Off,
        target_chromosomes: Vec::new(),
        output_layout: ClumpOutputLayout::Flat,
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        sample_sets: vec![ClumpSampleSet {
            sample_set_id: "subset".to_string(),
            sample_ids,
        }],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
    }
}

fn unscoped_clump_leads(path: &str, include: &[String]) -> Vec<String> {
    let passing = unscoped_qc_pass(path, include);
    let mut leads: Vec<(&str, f64)> = [
        ("chr1:1000:A:T", 1e-8),
        ("chr1:2000:C:G", 1e-6),
        ("chr1:3000:G:A", 1e-4),
    ]
    .into_iter()
    .filter(|(id, p)| *p <= 1e-5 && passing.iter().any(|kept| kept == id))
    .collect();
    leads.sort_by(|left, right| {
        left.1
            .partial_cmp(&right.1)
            .unwrap()
            .then_with(|| left.0.cmp(right.0))
    });
    // Window is 1 kb and the r² floor is 0.99, above this fixture's pair, so
    // each passing p1 variant is its own lead.
    leads.into_iter().map(|(id, _)| id.to_string()).collect()
}

fn clump_leads(out: &std::path::Path) -> Vec<String> {
    let path = out.join("subset__pheno.clumps.tsv");
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .skip(1)
        .filter(|line| !line.is_empty())
        .map(|line| line.split('\t').nth(1).unwrap().to_string())
        .collect()
}

fn run_clump(path: &str, sample_ids: Option<Vec<String>>, out: &std::path::Path) -> (u32, String) {
    let _log = LOG_LOCK.lock().unwrap();
    install_decode_log();
    DECODE_LOG.lock().unwrap().clear();
    let assoc = out.join("assoc.tsv");
    write_assoc(&assoc);
    let source = DelimitedTextPValueSource::new(
        &assoc,
        1.0,
        "subset".to_string(),
        "pheno".to_string(),
        TextColumns::default(),
    );
    let repo = ParquetGenotypeRepository::new(path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let run = run_ld_clump(&repo, total, &source, &clump_config(path, out, sample_ids)).unwrap();
    let lines = take_decode_lines();
    assert_eq!(
        lines.len(),
        1,
        "clump must log one decode stats line, got {lines:?}"
    );
    (
        run.summaries[0].sample_count_for_ld,
        lines.into_iter().next().unwrap(),
    )
}

#[test]
fn scoped_clump_kept_set_matches_unscoped_full_decode() {
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        let ids = include_ids(&repo, true);
        let expected = unscoped_clump_leads(&path, &ids);
        let out = tempfile::tempdir().unwrap();
        let scoped_dir = out.path().join("scoped");
        std::fs::create_dir(&scoped_dir).unwrap();
        let (scoped_n, scoped_line) = run_clump(&path, Some(ids.clone()), &scoped_dir);
        assert_eq!(scoped_n, ids.len() as u32, "{}", coding.name);
        assert_eq!(clump_leads(&scoped_dir), expected, "{}", coding.name);
        assert!(
            skipped_of(&scoped_line) > 0,
            "{} clump must skip the untouched container, line {scoped_line}",
            coding.name
        );

        let full_dir = out.path().join("full");
        std::fs::create_dir(&full_dir).unwrap();
        let (full_n, full_line) = run_clump(&path, None, &full_dir);
        assert_eq!(full_n, repo.metadata.total_sample_count as u32);
        assert!(
            full_line.contains("containers_skipped=0"),
            "{} full-cohort clump line: {full_line}",
            coding.name
        );
        assert_eq!(skipped_of(&full_line), 0, "{full_line}");
    }
}

#[test]
fn scoped_plan_skips_a_container_the_present_ids_miss() {
    let coding = coding_cases()
        .into_iter()
        .find(|coding| coding.name == "flipped-minor-encoded")
        .unwrap();
    let (_tmp, path) = build_dataset(&coding);
    let repo = ParquetGenotypeRepository::new(&path).unwrap();
    let mut scope = Bitmap::new();
    for index in present_indices() {
        scope.add(index);
    }
    let scoped = repo
        .plan_blocks(&BlockPlanRequest::new(64).with_decode_scope(&scope))
        .unwrap();
    let full = repo.plan_blocks(&BlockPlanRequest::new(64)).unwrap();
    assert!(
        scoped.iter().any(|block| {
            block
                .row_groups
                .iter()
                .any(|row| row.metadata.decode_scope.is_some())
        }),
        "present-id scope must survive onto the block"
    );
    assert!(
        full.iter().all(|block| {
            block
                .row_groups
                .iter()
                .all(|row| row.metadata.decode_scope.is_none())
        }),
        "a plan without a scope is a full decode"
    );
    let _ = outside_index();
}
