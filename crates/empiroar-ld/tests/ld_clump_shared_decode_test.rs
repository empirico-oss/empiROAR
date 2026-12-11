//! Shared cross-phenotype decode must not change a single clump.
//!
//! `run_ld_clump` groups units that share an LD sample subset into a
//! [decode group]: the group plans against the *union* of its members'
//! significant variant ids and decodes each chromosome's union working set once,
//! then hands every member a compacted borrow view of just its own variants.
//! That turns N phenotypes' N independent reads of the same parquet pages into
//! one read — the dominant cost of a phenome-wide clump run, because the panel's
//! `genotypes` column carries one multi-MiB data page per row group and a page
//! is the atomic read unit, so a row group holding a single wanted variant still
//! costs its whole page.
//!
//! The risk the shared path introduces is an *indexing* one, not an I/O one. The
//! clump algorithms address variants by dense `seq` over a position-sorted slice,
//! and several reported statistics are derived from that slice rather than from
//! the unit's records — `in_window_candidates` is literally `hi - lo` over it.
//! Decoding a union and letting each unit index into it directly would silently
//! inflate every window, every comparison count, and potentially the member
//! assignment. The compacted view is what prevents that, and this test is what
//! proves it: the same run is executed twice, once pinned to one decode per unit
//! (`EMPIROAR_LD_CLUMP_DECODE_GROUP=1`, the historical path) and once with every
//! unit in a single shared group, and every output must match — the clump/member
//! files byte-for-byte and every summary counter exactly.
//!
//! This lives in its own test binary on purpose: it sets a process-wide
//! environment variable, so it must not run alongside tests that read it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ClumpUnitSummary, ParquetColumns,
    ParquetPValueSource,
};

const TOTAL_SAMPLES: u32 = 300;
const DECODE_GROUP_ENV: &str = "EMPIROAR_LD_CLUMP_DECODE_GROUP";

fn genotype(id: &str, alt_homs: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for &a in alt_homs {
        g.encoded_homs.add(a);
    }
    g
}

/// A two-chromosome panel with three LD blocks per chromosome plus isolated
/// variants, dense enough that a unit's working set is interleaved with variants
/// only its neighbours care about.
fn build_panel() -> (tempfile::TempDir, PathBuf) {
    // Carrier sets: variants sharing a set are in perfect LD (r2 = 1), variants
    // in disjoint sets are uncorrelated.
    let block_a: Vec<u32> = (0..80).collect();
    let block_b: Vec<u32> = (100..180).collect();
    let block_c: Vec<u32> = (60..140).collect();
    let lone: Vec<u32> = (200..260).collect();

    let ids: Vec<(&str, &[u32])> = vec![
        ("chr21:100000:A:T", &block_a),
        ("chr21:100100:A:T", &block_a),
        ("chr21:100200:A:T", &block_a),
        ("chr21:100300:A:T", &block_c),
        ("chr21:100400:A:T", &block_c),
        ("chr21:5000000:A:T", &block_b),
        ("chr21:5000100:A:T", &block_b),
        ("chr21:5000200:A:T", &block_c),
        ("chr21:8000000:A:T", &lone),
        ("chr22:200000:A:T", &block_a),
        ("chr22:200100:A:T", &block_a),
        ("chr22:200200:A:T", &block_b),
        ("chr22:900000:A:T", &lone),
    ];

    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_shared_decode")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> =
        ids.iter().map(|(id, homs)| genotype(id, homs)).collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump shared-decode fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("dataset should build");

    (temp_dir, dataset_path)
}

/// Write one phenotype's association rows as `phenotype_id=…/chrom=…` parquet.
fn write_assoc(root: &Path, phenotype: &str, rows: &[(&str, &str, u32, f64, f64)]) {
    let mut by_chrom: BTreeMap<&str, Vec<&(&str, &str, u32, f64, f64)>> = BTreeMap::new();
    for row in rows {
        by_chrom.entry(row.1).or_default().push(row);
    }
    for (chrom, chrom_rows) in by_chrom {
        let dir = root
            .join(format!("phenotype_id={phenotype}"))
            .join(format!("chrom={chrom}"));
        std::fs::create_dir_all(&dir).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("snp", DataType::Utf8, false),
            Field::new("contig", DataType::Utf8, false),
            Field::new("bp", DataType::UInt32, false),
            Field::new("pval", DataType::Float64, false),
            Field::new("beta", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    chrom_rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    chrom_rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(UInt32Array::from(
                    chrom_rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chrom_rows.iter().map(|r| r.3).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    chrom_rows.iter().map(|r| Some(r.4)).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let file = std::fs::File::create(dir.join("data.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }
}

/// Four phenotypes over the same panel with deliberately *interleaved* working
/// sets: no unit's variants are contiguous in the union, so any unit that
/// indexed into the shared slice instead of its own compacted view would see
/// wrong window bounds.
fn write_all_assoc(root: &Path) {
    // Whole panel significant somewhere.
    write_assoc(
        root,
        "phenoAll",
        &[
            ("chr21:100000:A:T", "chr21", 100_000, 1e-9, 0.7),
            ("chr21:100100:A:T", "chr21", 100_100, 1e-5, 0.3),
            ("chr21:100200:A:T", "chr21", 100_200, 2e-3, 0.1),
            ("chr21:100300:A:T", "chr21", 100_300, 1e-6, -0.4),
            ("chr21:100400:A:T", "chr21", 100_400, 3e-3, 0.2),
            ("chr21:5000000:A:T", "chr21", 5_000_000, 1e-8, -0.5),
            ("chr21:5000100:A:T", "chr21", 5_000_100, 5e-4, -0.2),
            ("chr21:5000200:A:T", "chr21", 5_000_200, 1e-7, 0.6),
            ("chr21:8000000:A:T", "chr21", 8_000_000, 1e-7, 0.9),
            ("chr22:200000:A:T", "chr22", 200_000, 1e-8, 0.5),
            ("chr22:200100:A:T", "chr22", 200_100, 4e-3, 0.1),
            ("chr22:200200:A:T", "chr22", 200_200, 1e-5, -0.3),
            ("chr22:900000:A:T", "chr22", 900_000, 1e-6, 0.8),
        ],
    );
    // Every *other* variant of block A's neighbourhood: its view has holes the
    // union fills in.
    write_assoc(
        root,
        "phenoAlternating",
        &[
            ("chr21:100000:A:T", "chr21", 100_000, 1e-7, 0.4),
            ("chr21:100200:A:T", "chr21", 100_200, 1e-6, 0.3),
            ("chr21:100400:A:T", "chr21", 100_400, 1e-5, 0.2),
            ("chr21:5000100:A:T", "chr21", 5_000_100, 1e-8, -0.6),
            ("chr22:200100:A:T", "chr22", 200_100, 1e-6, 0.2),
        ],
    );
    // One chromosome only: the other chromosome's shared decode must not leak in.
    write_assoc(
        root,
        "phenoChr22Only",
        &[
            ("chr22:200000:A:T", "chr22", 200_000, 1e-9, 0.9),
            ("chr22:200200:A:T", "chr22", 200_200, 2e-3, -0.1),
            ("chr22:900000:A:T", "chr22", 900_000, 1e-5, 0.3),
        ],
    );
    // A single significant variant sitting in the middle of a block others clump.
    write_assoc(
        root,
        "phenoSingleton",
        &[("chr21:100200:A:T", "chr21", 100_200, 1e-8, 0.5)],
    );
}

fn columns() -> ParquetColumns {
    ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    }
}

fn config(dataset_path: &Path, out: PathBuf, mode: ClumpMode) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: dataset_path.to_str().unwrap().to_string(),
        output_dir: out,
        p1: 1e-4,
        p2: 1e-2,
        r2_threshold: 0.5,
        clump_kb: 250,
        clump_mode: mode,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        target_chromosomes: vec![],
        output_layout: ClumpOutputLayout::Flat,
        sample_sets: vec![],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
    }
}

/// Every summary field except the two that are wall-clock metadata.
fn comparable_summaries(summaries: &[ClumpUnitSummary]) -> Vec<serde_json::Value> {
    summaries
        .iter()
        .map(|s| {
            let mut value = serde_json::to_value(s).expect("summary serializes");
            let object = value.as_object_mut().expect("summary is an object");
            object.remove("elapsed_seconds");
            object.remove("clumped_at_utc");
            value
        })
        .collect()
}

/// Every clump/member output file the run wrote, keyed by relative path.
fn output_files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(dir).expect("output dir exists") {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if name == "metadata" {
            continue;
        }
        files.insert(name, std::fs::read(&path).unwrap());
    }
    assert!(!files.is_empty(), "run wrote no outputs to {dir:?}");
    files
}

fn run_with_group_size(
    dataset_path: &Path,
    assoc_root: &Path,
    out: PathBuf,
    mode: ClumpMode,
    group_size: usize,
) -> (Vec<ClumpUnitSummary>, BTreeMap<String, Vec<u8>>) {
    // `0` leaves the pin unset so the engine's own budget packing decides the
    // partition — the actual production path, and the one whose group
    // composition is not under the test's control.
    if group_size == 0 {
        std::env::remove_var(DECODE_GROUP_ENV);
    } else {
        std::env::set_var(DECODE_GROUP_ENV, group_size.to_string());
    }
    let source = ParquetPValueSource::new(
        assoc_root.to_str().unwrap(),
        1e-2,
        columns(),
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .expect("p-value source");
    let repo = ParquetGenotypeRepository::new(dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let summaries = run_ld_clump(
        &repo,
        total,
        &source,
        &config(dataset_path, out.clone(), mode),
    )
    .expect("clump run")
    .summaries;
    std::env::remove_var(DECODE_GROUP_ENV);
    (summaries, output_files(&out))
}

/// A shared union decode must produce byte-identical clumps and identical
/// summary counters to one decode per unit, in both lead-selection modes.
#[test]
fn shared_decode_matches_one_decode_per_unit() {
    let (temp_dir, dataset_path) = build_panel();
    let assoc_root = temp_dir.path().join("assoc");
    write_all_assoc(&assoc_root);

    for mode in [ClumpMode::Greedy, ClumpMode::Parallel] {
        let tag = format!("{mode:?}").to_lowercase();
        // One decode per unit: the historical path, four separate panel reads.
        let (per_unit_summaries, per_unit_files) = run_with_group_size(
            &dataset_path,
            &assoc_root,
            temp_dir.path().join(format!("out_per_unit_{tag}")),
            mode,
            1,
        );
        // One shared decode for all four units: the union is read once.
        let (shared_summaries, shared_files) = run_with_group_size(
            &dataset_path,
            &assoc_root,
            temp_dir.path().join(format!("out_shared_{tag}")),
            mode,
            64,
        );

        assert_eq!(
            per_unit_summaries.len(),
            4,
            "{tag}: four phenotypes should clump"
        );
        assert_eq!(
            comparable_summaries(&per_unit_summaries),
            comparable_summaries(&shared_summaries),
            "{tag}: shared decode changed a summary counter (working set, in-window \
             candidates, comparisons, r2 bound skips, members or unassigned)"
        );
        assert_eq!(
            per_unit_files.keys().collect::<Vec<_>>(),
            shared_files.keys().collect::<Vec<_>>(),
            "{tag}: shared decode wrote a different set of files"
        );
        for (name, per_unit_bytes) in &per_unit_files {
            assert_eq!(
                per_unit_bytes, &shared_files[name],
                "{tag}: shared decode changed the contents of {name}"
            );
        }
        // Guard against a vacuous pass: the run must actually have clumped.
        let clumps: usize = shared_summaries.iter().map(|s| s.num_clumps).sum();
        let members: usize = shared_summaries.iter().map(|s| s.num_members).sum();
        assert!(
            clumps >= 6 && members >= 4,
            "{tag}: fixture produced too little work to be meaningful \
             ({clumps} clumps, {members} members)"
        );
    }
}

/// Splitting one sample set across several decode groups must also be
/// output-identical: the group boundary is an I/O batching decision, nothing
/// more. Group size 2 puts each unit next to a *different* neighbour than group
/// size 64 does, so a leak between members would show up here.
#[test]
fn intermediate_group_sizes_are_also_identical() {
    let (temp_dir, dataset_path) = build_panel();
    let assoc_root = temp_dir.path().join("assoc");
    write_all_assoc(&assoc_root);

    let (baseline_summaries, baseline_files) = run_with_group_size(
        &dataset_path,
        &assoc_root,
        temp_dir.path().join("out_group_1"),
        ClumpMode::Greedy,
        1,
    );
    for group_size in [2usize, 3] {
        let (summaries, files) = run_with_group_size(
            &dataset_path,
            &assoc_root,
            temp_dir.path().join(format!("out_group_{group_size}")),
            ClumpMode::Greedy,
            group_size,
        );
        assert_eq!(
            comparable_summaries(&baseline_summaries),
            comparable_summaries(&summaries),
            "group size {group_size} changed a summary counter"
        );
        for (name, baseline_bytes) in &baseline_files {
            assert_eq!(
                baseline_bytes, &files[name],
                "group size {group_size} changed the contents of {name}"
            );
        }
    }
}

/// The unpinned path is what production runs, and it is the one whose group
/// composition the test cannot dictate: `plan_decode_groups` sorts units by
/// worst-chromosome record count and packs them against a memory budget, so
/// which phenotypes share a decode — and in which order — depends on their data
/// rather than on discovery order. Here `phenoAll` (9 chr21 records) sorts ahead
/// of `phenoAlternating`, `phenoChr22Only` and `phenoSingleton` (1 chr21
/// record), so the group is assembled in a different order than the pinned tests
/// produce. That reordering must not reach the output.
///
/// This fixture is deliberately tiny, so the auto-derived budget is far larger
/// than the whole panel and packs all four units into one group; the *boundary*
/// between packed groups is what [`intermediate_group_sizes_are_also_identical`]
/// covers. What is unique here is that no `EMPIROAR_LD_CLUMP_DECODE_GROUP` pin
/// is set at all, so a regression in the sizing/ordering code itself — not just
/// in the shared-decode indexing — fails this test.
#[test]
fn budget_packed_groups_match_one_decode_per_unit() {
    let (temp_dir, dataset_path) = build_panel();
    let assoc_root = temp_dir.path().join("assoc");
    write_all_assoc(&assoc_root);

    for mode in [ClumpMode::Greedy, ClumpMode::Parallel] {
        let tag = format!("{mode:?}").to_lowercase();
        let (baseline_summaries, baseline_files) = run_with_group_size(
            &dataset_path,
            &assoc_root,
            temp_dir.path().join(format!("out_baseline_{tag}")),
            mode,
            1,
        );
        // `0` means "no pin": `plan_decode_groups` sizes and orders the groups.
        let (packed_summaries, packed_files) = run_with_group_size(
            &dataset_path,
            &assoc_root,
            temp_dir.path().join(format!("out_packed_{tag}")),
            mode,
            0,
        );

        assert_eq!(
            comparable_summaries(&packed_summaries),
            comparable_summaries(&baseline_summaries),
            "{tag}: budget-packed groups must report identical summaries to a \
             per-unit decode"
        );
        assert_eq!(
            packed_files.keys().collect::<Vec<_>>(),
            baseline_files.keys().collect::<Vec<_>>(),
            "{tag}: budget-packed groups must write the same output files"
        );
        for (name, baseline_bytes) in &baseline_files {
            assert_eq!(
                packed_files.get(name),
                Some(baseline_bytes),
                "{tag}: output file '{name}' differs under budget-packed grouping"
            );
        }

        // Guard against a vacuous pass: the fixture must actually clump.
        let clumps: usize = packed_summaries.iter().map(|s| s.num_clumps).sum();
        let members: usize = packed_summaries.iter().map(|s| s.num_members).sum();
        assert!(
            clumps >= 6 && members >= 4,
            "{tag}: fixture must exercise real clumping; got {clumps} clump(s), \
             {members} member(s)"
        );
    }
}
