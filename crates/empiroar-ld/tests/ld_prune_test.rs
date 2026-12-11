//! Integration tests for the `empiroar::ld_prune` streaming engine.
//!
//! These exercise the **full** pipeline (parquet decode + streaming greedy
//! scan + cluster file write) against synthetic fixtures. The pure
//! algorithm-level unit tests live inside `src/ld_prune.rs`; the tests in
//! this file additionally validate:
//!
//! 1. End-to-end output files (`<ss>.prune.in`, `<ss>.prune.out`,
//!    `<ss>.clusters.tsv`) appear with the expected contents. Counters
//!    come back on the in-memory summary; the run sidecar is written by
//!    the CLI, not this engine.
//! 2. Block-boundary continuity: variants split across multiple parquet
//!    files / row groups still participate in the same sliding window.
//! 3. Multi-sample-set divergence: two sample sets with different sample
//!    subsets produce different retained sets.
//! 4. Whole-Roar (no sample filter) and `Some(sample_ids)` (CachedSampleFilter
//!    reindexing) modes both work and produce sensible results.

use croaring::Bitmap;
use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::TempDir;

use arrow::array::{BinaryBuilder, StringBuilder, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    ParquetGenotypeRepository,
};
use empiroar_genotype_io::genotype_call_serialization::{
    GenotypeSerializer, PortableGenotypeSerializer,
};
use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_prune::{
    run_ld_prune, DenseFastPath, LdPruneConfig, LdPruneSampleSet, PruneMode,
};
use empiroar_ld::packed_dense::DENSE_PACK_THRESHOLD;

struct VariantSpec {
    id: String,
    pos: u32,
    hets: Vec<u32>,
    alt_homs: Vec<u32>,
    missings: Vec<u32>,
}

impl VariantSpec {
    fn new(
        id: &str,
        pos: u32,
        hets: impl IntoIterator<Item = u32>,
        alt_homs: impl IntoIterator<Item = u32>,
        missings: impl IntoIterator<Item = u32>,
    ) -> Self {
        Self {
            id: id.to_string(),
            pos,
            hets: hets.into_iter().collect(),
            alt_homs: alt_homs.into_iter().collect(),
            missings: missings.into_iter().collect(),
        }
    }
}

fn bitmap_from(samples: &[u32]) -> Bitmap {
    let mut bm = Bitmap::new();
    for &s in samples {
        bm.add(s);
    }
    bm
}

/// Write a parquet file containing the given variants with the canonical
/// genotype schema (`id`, `pos`, `genotypes`).
fn write_variants_parquet(temp_dir: &TempDir, filename: &str, variants: &[VariantSpec]) -> PathBuf {
    let file_path = temp_dir.path().join(filename);
    let file = File::create(&file_path).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("genotypes", DataType::Binary, false),
    ]));

    let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
    let serializer = PortableGenotypeSerializer;

    let mut id_builder = StringBuilder::new();
    let mut pos_builder = UInt32Array::builder(variants.len());
    let mut genotypes_builder = BinaryBuilder::new();

    for v in variants {
        id_builder.append_value(&v.id);
        pos_builder.append_value(v.pos);
        let mut genotype = ETXRoaringGenotype::new(v.id.clone());
        genotype.hets = bitmap_from(&v.hets);
        genotype.encoded_homs = bitmap_from(&v.alt_homs);
        genotype.missings = bitmap_from(&v.missings);
        let serialized = serializer.serialize(&genotype).unwrap();
        genotypes_builder.append_value(&serialized);
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_builder.finish()),
            Arc::new(pos_builder.finish()),
            Arc::new(genotypes_builder.finish()),
        ],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    file_path
}

struct FileMappingSpec {
    chrom: &'static str,
    file_path: &'static str,
    min_pos: u32,
    max_pos: u32,
}

fn write_metadata(
    temp_dir: &TempDir,
    total_samples: u32,
    sample_ids: &[String],
    mappings: &[FileMappingSpec],
) {
    let mappings_json: Vec<String> = mappings
        .iter()
        .map(|m| {
            format!(
                r#"{{"chrom":"{}","file_path":"{}","min_pos":{},"max_pos":{}}}"#,
                m.chrom, m.file_path, m.min_pos, m.max_pos
            )
        })
        .collect();
    let sample_ids_json: Vec<String> = sample_ids.iter().map(|s| format!("\"{}\"", s)).collect();
    let metadata = format!(
        r#"{{
    "total_sample_count": {total_samples},
    "total_entity_count": {n_variants},
    "sample_ids": [{sample_ids}],
    "description": "Test dataset",
    "file_mappings": [{mappings}]
}}"#,
        total_samples = total_samples,
        n_variants = mappings.len().max(1),
        sample_ids = sample_ids_json.join(","),
        mappings = mappings_json.join(","),
    );

    let metadata_path = temp_dir.path().join("metadata.json");
    let mut file = File::create(&metadata_path).unwrap();
    file.write_all(metadata.as_bytes()).unwrap();
}

fn partition_file(output_dir: &Path, sample_set_id: &str, chrom: &str, name: &str) -> PathBuf {
    output_dir
        .join(format!("sample_set_id={sample_set_id}"))
        .join(format!("chrom={chrom}"))
        .join(name)
}

fn read_partition(output_dir: &Path, name: &str) -> String {
    std::fs::read_to_string(partition_file(output_dir, "all_samples", "chr1", name)).unwrap()
}

fn read_written_partition(output_dir: &Path, name: &str) -> String {
    let root = output_dir.join("sample_set_id=all_samples");
    let mut matches: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap_or_else(|_| panic!("missing sample-set dir {root:?}"))
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path().join(name))
        .filter(|path| path.is_file())
        .collect();
    matches.sort();
    assert_eq!(
        matches.len(),
        1,
        "expected one {name} under {root:?}, found {matches:?}"
    );
    std::fs::read_to_string(&matches[0]).unwrap()
}

fn read_id_file(path: &PathBuf) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect()
}

fn count_cluster_rows(path: &PathBuf) -> usize {
    // First line is header; count remaining.
    let contents = std::fs::read_to_string(path).unwrap();
    let mut iter = contents.lines();
    iter.next(); // header
    iter.count()
}

/// Build a config with default knobs. `output_dir` is created by the engine.
fn make_config(
    genetic_data_path: &str,
    output_dir: PathBuf,
    sample_sets: Vec<LdPruneSampleSet>,
) -> LdPruneConfig {
    make_config_with_mode(
        genetic_data_path,
        output_dir,
        sample_sets,
        PruneMode::default(),
    )
}

/// Same as [`make_config`] but lets tests pin a specific strategy so the
/// greedy-vs-parallel equality test can run both modes against identical
/// fixtures.
fn make_config_with_mode(
    genetic_data_path: &str,
    output_dir: PathBuf,
    sample_sets: Vec<LdPruneSampleSet>,
    prune_mode: PruneMode,
) -> LdPruneConfig {
    make_config_full(
        genetic_data_path,
        output_dir,
        sample_sets,
        prune_mode,
        0,
        0,
        DenseFastPath::default(),
    )
}

/// Same as [`make_config_with_mode`] but also lets tests pin the
/// dense-fast-path policy so the byte-equality matrix can sweep
/// `On` / `Off`.
fn make_config_with_mode_and_dense(
    genetic_data_path: &str,
    output_dir: PathBuf,
    sample_sets: Vec<LdPruneSampleSet>,
    prune_mode: PruneMode,
    dense_fast_path: DenseFastPath,
) -> LdPruneConfig {
    make_config_full(
        genetic_data_path,
        output_dir,
        sample_sets,
        prune_mode,
        0,
        0,
        dense_fast_path,
    )
}

/// Full-control config builder used by the equality tests that need to
/// pin `prune_prefetch_depth`. The narrower helpers above wrap this with
/// the engine-default depth of 0 ("strategy default").
fn make_config_full(
    genetic_data_path: &str,
    output_dir: PathBuf,
    sample_sets: Vec<LdPruneSampleSet>,
    prune_mode: PruneMode,
    prune_prefetch_depth: usize,
    prune_decode_width: usize,
    dense_fast_path: DenseFastPath,
) -> LdPruneConfig {
    LdPruneConfig {
        genetic_data_path: genetic_data_path.to_string(),
        output_dir,
        r2_threshold: 0.1,
        window_kb: 100,
        window_variants: 1024,
        prune_mode,
        prune_batch_size: 0,
        prune_prefetch_depth,
        prune_decode_width,
        prune_tile_blocks: 0,
        prune_tile_halo_blocks: 0,
        prune_wave_blocks: 0,
        debug_decisions_path: None,
        target_chromosomes: Vec::new(),
        variant_list_allowlist: None,
        sample_sets,
        dense_fast_path,
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        // Production default: pack every variant. Output-identical to
        // PackMode::Gated, which the dedicated equality test exercises.
        pack_mode: Default::default(),
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
    }
}

/// Build a fixture: one chromosome, two LD pairs separated far enough
/// (10 Mb) that they cannot interact even at the default 100 kb window,
/// plus one isolated singleton even further away.
#[test]
fn end_to_end_writes_expected_files_and_counts() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_e2e")
        .tempdir()
        .unwrap();

    // 50 samples. Within each pair the higher-MAF variant should survive.
    // Across pairs, the 10 Mb separation puts them outside the 100 kb
    // physical window so no cross-pair pruning occurs.
    let support_a: Vec<u32> = (0..15).collect(); // chr1:1000 / chr1:50500 — won't both be present
    let support_b: Vec<u32> = (0..10).collect(); // smaller MAF
    let support_c: Vec<u32> = (5..20).collect(); // shifted MAF=0.30 — pair B winner
    let support_d: Vec<u32> = (5..15).collect(); // shifted MAF=0.20 — pair B loser
    let variants = vec![
        // Pair A: 1000 / 1500 bp (within 100 kb), correlated.
        VariantSpec::new("chr1:1000:A:T", 1000, [], support_a, []),
        VariantSpec::new("chr1:1500:G:C", 1500, [], support_b, []),
        // Pair B: 10_000_000 / 10_000_500 bp, correlated, far from pair A.
        VariantSpec::new("chr1:10000000:A:T", 10_000_000, [], support_c, []),
        VariantSpec::new("chr1:10000500:A:T", 10_000_500, [], support_d, []),
        // Isolated singleton at 30 Mb.
        VariantSpec::new("chr1:30000000:A:T", 30_000_000, [], 0..15, []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 30_000_000,
        }],
    );

    let output_dir = temp_dir.path().join("out");
    let config = make_config(
        temp_dir.path().to_str().unwrap(),
        output_dir.clone(),
        vec![LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        }],
    );

    let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
    let summaries = run_ld_prune(&repo, 50, &config).expect("ld-prune");
    assert_eq!(summaries.len(), 1);

    let prefix = "all_samples";
    let prune_in = partition_file(&output_dir, prefix, "chr1", "prune.in");
    let prune_out = partition_file(&output_dir, prefix, "chr1", "prune.out");
    let clusters = partition_file(&output_dir, prefix, "chr1", "clusters.tsv");

    assert!(prune_in.exists() && prune_out.exists() && clusters.exists());

    let kept_ids: Vec<String> = read_id_file(&prune_in);
    let pruned_ids: Vec<String> = read_id_file(&prune_out);
    // 3 kept: pair A higher-MAF (chr1:1000), pair B higher-MAF (chr1:10000000),
    // plus the isolated singleton.
    assert_eq!(kept_ids.len(), 3, "kept={:?}", kept_ids);
    assert!(kept_ids.contains(&"chr1:1000:A:T".to_string()));
    assert!(kept_ids.contains(&"chr1:10000000:A:T".to_string()));
    assert!(kept_ids.contains(&"chr1:30000000:A:T".to_string()));

    assert_eq!(pruned_ids.len(), 2);
    let kept_set: HashSet<&String> = kept_ids.iter().collect();
    let pruned_set: HashSet<&String> = pruned_ids.iter().collect();
    assert!(
        kept_set.is_disjoint(&pruned_set),
        "kept and pruned sets must be disjoint"
    );

    let cluster_count = count_cluster_rows(&clusters);
    assert_eq!(cluster_count, 2, "two prune events expected");

    let summary = &summaries[0];
    assert_eq!(summary.sample_set_id, "all_samples");
    assert_eq!(summary.tie_break, "keep_higher_maf");
    assert_eq!(summary.sample_count_for_ld, 50);
    assert_eq!(summary.total_kept, 3);
    assert_eq!(summary.total_pruned, 2);
    assert_eq!(summary.total_qc_pass, 5);
    assert_eq!(summary.total_input, 5);
}

#[test]
fn block_boundary_continuity_pair_split_across_files() {
    // Two perfect-LD variants very close in position, written into separate
    // parquet files. The streaming engine must still compare them and prune
    // the lower-MAF one.
    //
    // Note separate files are NOT separate blocks: `form_blocks_from_row_groups` packs row groups up to 4096 rows
    // across file boundaries, so these two variants share one block. What
    // this pins is continuity across a *file* boundary — real coverage, just
    // not of the block boundary it was named for.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_blocks")
        .tempdir()
        .unwrap();

    let support_hi: Vec<u32> = (0..20).collect();
    let support_lo: Vec<u32> = (0..10).collect();
    let file_a = vec![VariantSpec::new(
        "chr1:1000:A:T",
        1000,
        [],
        support_lo.clone(),
        [],
    )];
    let file_b = vec![VariantSpec::new(
        "chr1:2000:A:T",
        2000,
        [],
        support_hi.clone(),
        [],
    )];
    write_variants_parquet(&temp_dir, "chr1_part0.parquet", &file_a);
    write_variants_parquet(&temp_dir, "chr1_part1.parquet", &file_b);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_part0.parquet",
                min_pos: 1000,
                max_pos: 1000,
            },
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_part1.parquet",
                min_pos: 2000,
                max_pos: 2000,
            },
        ],
    );

    let output_dir = temp_dir.path().join("out");
    let config = make_config(
        temp_dir.path().to_str().unwrap(),
        output_dir.clone(),
        vec![LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        }],
    );

    let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
    let _ = run_ld_prune(&repo, 50, &config).expect("ld-prune");

    let kept = read_id_file(&partition_file(
        &output_dir,
        "all_samples",
        "chr1",
        "prune.in",
    ));
    let pruned = read_id_file(&partition_file(
        &output_dir,
        "all_samples",
        "chr1",
        "prune.out",
    ));
    assert_eq!(kept, vec!["chr1:2000:A:T".to_string()]);
    assert_eq!(pruned, vec!["chr1:1000:A:T".to_string()]);
}

#[test]
fn multi_sample_set_yields_different_kept_sets() {
    // Two correlated variants whose MAF ordering FLIPS between two
    // disjoint sample sets, so the keep-higher-MAF tie-break chooses
    // different survivors:
    //
    // chr1:1000 alt-hom support: {0..8} ∪ {20..24}  (heavy in set_a)
    // chr1:2000 alt-hom support: {0..4} ∪ {20..28}  (heavy in set_b)
    //
    // set_a = samples 0..20 -> chr1:1000 MAC=16, chr1:2000 MAC=8 ->
    //   chr1:1000 has higher MAF, survives. r² ~ 0.375 > 0.1.
    // set_b = samples 20..40 -> chr1:1000 MAC=8, chr1:2000 MAC=16 ->
    //   chr1:2000 has higher MAF, survives. r² ~ 0.5 > 0.1.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_mss")
        .tempdir()
        .unwrap();

    let mut s1: Vec<u32> = (0..8).collect();
    s1.extend(20..24);
    let mut s2: Vec<u32> = (0..4).collect();
    s2.extend(20..28);
    let v1 = VariantSpec::new("chr1:1000:A:T", 1000, [], s1, []);
    let v2 = VariantSpec::new("chr1:2000:A:T", 2000, [], s2, []);
    write_variants_parquet(&temp_dir, "chr1.parquet", &[v1, v2]);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 2000,
        }],
    );

    let set_a_ids: Vec<String> = (0..20).map(|i| format!("s{}", i)).collect();
    let set_b_ids: Vec<String> = (20..40).map(|i| format!("s{}", i)).collect();

    let output_dir = temp_dir.path().join("out");
    let config = make_config(
        temp_dir.path().to_str().unwrap(),
        output_dir.clone(),
        vec![
            LdPruneSampleSet {
                sample_set_id: "set_a".to_string(),
                sample_ids: Some(set_a_ids),
                variant_qc: SampleSetVariantQcConfig::default(),
            },
            LdPruneSampleSet {
                sample_set_id: "set_b".to_string(),
                sample_ids: Some(set_b_ids),
                variant_qc: SampleSetVariantQcConfig::default(),
            },
        ],
    );

    let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
    let summaries = run_ld_prune(&repo, 50, &config).expect("ld-prune");
    assert_eq!(summaries.len(), 2);

    let kept_a = read_id_file(&partition_file(&output_dir, "set_a", "chr1", "prune.in"));
    let kept_b = read_id_file(&partition_file(&output_dir, "set_b", "chr1", "prune.in"));

    // Set A: chr1:1000 survives. Set B: chr1:2000 survives.
    assert_eq!(kept_a, vec!["chr1:1000:A:T".to_string()]);
    assert_eq!(kept_b, vec!["chr1:2000:A:T".to_string()]);
}

#[test]
fn parallel_mode_produces_identical_files_to_greedy() {
    // End-to-end equality on a parquet fixture: write the same fixture
    // twice, once with `PruneMode::Greedy` and once with
    // `PruneMode::Parallel`, then byte-compare the four output files. This
    // is the integration-level gate that complements the in-crate unit
    // sweep in `crates/empiroar/src/ld_prune/tests.rs`.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_mode_equality")
        .tempdir()
        .unwrap();

    // Reuse the multi-pair fixture: enough variants and clustering events
    // that a difference in strategy would surface in the kept and cluster
    // files.
    let support_a: Vec<u32> = (0..15).collect();
    let support_b: Vec<u32> = (0..10).collect();
    let support_c: Vec<u32> = (5..20).collect();
    let support_d: Vec<u32> = (5..15).collect();
    let variants = vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], support_a, []),
        VariantSpec::new("chr1:1500:G:C", 1500, [], support_b, []),
        VariantSpec::new("chr1:10000000:A:T", 10_000_000, [], support_c, []),
        VariantSpec::new("chr1:10000500:A:T", 10_000_500, [], support_d, []),
        VariantSpec::new("chr1:30000000:A:T", 30_000_000, [], 0..15, []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 30_000_000,
        }],
    );

    let run_mode = |mode: PruneMode, dense: DenseFastPath, out_subdir: &str| {
        let out = temp_dir.path().join(out_subdir);
        let config = make_config_with_mode_and_dense(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
            dense,
        );
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, 50, &config).expect("ld-prune");
        out
    };

    // Three-way byte-identity matrix:
    //   - greedy (canonical croaring kernel, dense-fast-path forced off
    //     since greedy is the regression spec)
    //   - parallel without the dense fast path (`Off`)
    //   - parallel with the dense fast path (`On`)
    // All three must produce byte-identical .prune.in / .prune.out /
    // .clusters.tsv files.
    let greedy_dir = run_mode(PruneMode::Greedy, DenseFastPath::Off, "out_greedy");
    let parallel_off_dir = run_mode(
        PruneMode::Parallel,
        DenseFastPath::Off,
        "out_parallel_no_dense",
    );
    let parallel_on_dir = run_mode(
        PruneMode::Parallel,
        DenseFastPath::On,
        "out_parallel_with_dense",
    );

    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        let g = read_partition(&greedy_dir, filename);
        let p_off = read_partition(&parallel_off_dir, filename);
        let p_on = read_partition(&parallel_on_dir, filename);
        assert_eq!(
            g, p_off,
            "greedy vs parallel-no-dense mismatch in {filename}"
        );
        assert_eq!(
            p_off, p_on,
            "parallel-no-dense vs parallel-with-dense mismatch in {filename}",
        );
    }
}

#[test]
fn approx_mis_end_to_end_matches_greedy_on_cascade_free_fixture() {
    // End-to-end validation of the `approx-mis` engine through the full
    // parquet pipeline (decode + in-core priority-MIS + cluster/file
    // write). On a CASCADE-FREE fixture (isolated 2-cliques + a singleton)
    // the priority maximal-independent-set provably coincides with PLINK's
    // greedy sweep — each pair keeps its higher-MAF variant — so the MIS
    // engine must produce byte-identical output to greedy here. The cases
    // where the two genuinely diverge (cascades) are covered by the
    // in-crate `approx_mis_engine` tests against the `priority_mis` oracle
    // (which is crate-internal and not reachable from this integration
    // test).
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_approx_mis_e2e")
        .tempdir()
        .unwrap();

    let support_a: Vec<u32> = (0..15).collect();
    let support_b: Vec<u32> = (0..10).collect();
    let support_c: Vec<u32> = (5..20).collect();
    let support_d: Vec<u32> = (5..15).collect();
    let variants = vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], support_a, []),
        VariantSpec::new("chr1:1500:G:C", 1500, [], support_b, []),
        VariantSpec::new("chr1:10000000:A:T", 10_000_000, [], support_c, []),
        VariantSpec::new("chr1:10000500:A:T", 10_000_500, [], support_d, []),
        VariantSpec::new("chr1:30000000:A:T", 30_000_000, [], 0..15, []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 30_000_000,
        }],
    );

    let run_mode = |mode: PruneMode, out_subdir: &str| {
        let out = temp_dir.path().join(out_subdir);
        let config = make_config_with_mode(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
        );
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, 50, &config).expect("ld-prune");
        out
    };

    let greedy_dir = run_mode(PruneMode::Greedy, "out_greedy");
    let mis_dir = run_mode(PruneMode::ApproxMis, "out_approx_mis");

    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        let g =
            std::fs::read_to_string(partition_file(&greedy_dir, "all_samples", "chr1", filename))
                .unwrap();
        let m = std::fs::read_to_string(partition_file(&mis_dir, "all_samples", "chr1", filename))
            .unwrap();
        assert_eq!(
            g, m,
            "greedy vs approx-mis mismatch in {filename} (cascade-free fixture)"
        );
    }

    // Sanity on the absolute result: 3 kept (each pair's higher-MAF
    // variant + the isolated singleton), 2 pruned.
    let kept: Vec<String> =
        read_id_file(&mis_dir.join("sample_set_id=all_samples/chrom=chr1/prune.in"));
    assert_eq!(kept.len(), 3, "kept={kept:?}");
    assert!(kept.contains(&"chr1:1000:A:T".to_string()));
    assert!(kept.contains(&"chr1:10000000:A:T".to_string()));
    assert!(kept.contains(&"chr1:30000000:A:T".to_string()));
}

#[test]
fn prefetching_source_matches_block_source_on_fixture() {
    // End-to-end equality for the decode-prefetch optimisation: same
    // fixture, same strategy (parallel two-phase), only the
    // `prune_prefetch_depth` differs (1 = synchronous BlockDecodingSource;
    // 4 = PrefetchingBlockSource with a 4-deep channel). Output files
    // must be byte-identical because QC + monotonic seq + ChromosomeStats
    // are evaluated on the consumer thread in both cases.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_prefetch_equality")
        .tempdir()
        .unwrap();

    // Use the same multi-pair fixture as `parallel_mode_produces_identical_files_to_greedy`
    // so we exercise multiple blocks (the prefetch matters most across
    // block boundaries) and at least one clustering event.
    let support_a: Vec<u32> = (0..15).collect();
    let support_b: Vec<u32> = (0..10).collect();
    let support_c: Vec<u32> = (5..20).collect();
    let support_d: Vec<u32> = (5..15).collect();
    let variants = vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], support_a, []),
        VariantSpec::new("chr1:1500:G:C", 1500, [], support_b, []),
        VariantSpec::new("chr1:10000000:A:T", 10_000_000, [], support_c, []),
        VariantSpec::new("chr1:10000500:A:T", 10_000_500, [], support_d, []),
        VariantSpec::new("chr1:30000000:A:T", 30_000_000, [], 0..15, []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 30_000_000,
        }],
    );

    let run_depth = |depth: usize, out_subdir: &str| {
        let out = temp_dir.path().join(out_subdir);
        let config = make_config_full(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            PruneMode::Parallel,
            depth,
            0,
            DenseFastPath::default(),
        );
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, 50, &config).expect("ld-prune");
        out
    };

    let sync_dir = run_depth(1, "out_sync");
    let prefetch_dir = run_depth(4, "out_prefetch");

    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        let sync =
            std::fs::read_to_string(partition_file(&sync_dir, "all_samples", "chr1", filename))
                .unwrap();
        let prefetch = std::fs::read_to_string(partition_file(
            &prefetch_dir,
            "all_samples",
            "chr1",
            filename,
        ))
        .unwrap();
        assert_eq!(
            sync, prefetch,
            "prefetch-depth mismatch in {filename}: sync vs prefetch source must produce identical output",
        );
    }
}

#[test]
fn parallel_decode_width_byte_identical_to_serial() {
    // Parallel block decode equality: every decode width must produce output
    // byte-identical to the synchronous `BlockDecodingSource` baseline
    // (prefetch_depth=1), proving the in-order chunk delivery preserves
    // monotonic seq and therefore every downstream byte.
    //
    // Note this fixture is a SINGLE block, not four. `form_blocks_from_row_groups` packs row groups up to 4096 rows
    // regardless of file boundaries, so a chromosome under that many variants
    // is one block however many files it spans. The equality assertion below
    // is still meaningful, but a fixture that genuinely exercised concurrent
    // multi-block decode would need >4096 variants on the chromosome.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_decode_width")
        .tempdir()
        .unwrap();

    // Four files, a few variants each; positions increase across files so
    // they form one chromosome in block order. Carrier supports overlap so
    // adjacent/nearby variants are LD-correlated => real pruning + cluster
    // edges (a difference in block ordering would surface in the output).
    write_variants_parquet(
        &temp_dir,
        "chr1_p0.parquet",
        &[
            VariantSpec::new("chr1:1000:A:T", 1000, [], (0..20).collect::<Vec<u32>>(), []),
            VariantSpec::new("chr1:1500:A:T", 1500, [], (0..12).collect::<Vec<u32>>(), []),
        ],
    );
    write_variants_parquet(
        &temp_dir,
        "chr1_p1.parquet",
        &[
            VariantSpec::new("chr1:2000:A:T", 2000, [], (0..18).collect::<Vec<u32>>(), []),
            VariantSpec::new("chr1:2500:A:T", 2500, [], (3..15).collect::<Vec<u32>>(), []),
        ],
    );
    write_variants_parquet(
        &temp_dir,
        "chr1_p2.parquet",
        &[
            VariantSpec::new("chr1:3000:A:T", 3000, [], (0..25).collect::<Vec<u32>>(), []),
            VariantSpec::new("chr1:3500:A:T", 3500, [], (5..20).collect::<Vec<u32>>(), []),
        ],
    );
    write_variants_parquet(
        &temp_dir,
        "chr1_p3.parquet",
        &[
            VariantSpec::new("chr1:4000:A:T", 4000, [], (0..16).collect::<Vec<u32>>(), []),
            VariantSpec::new("chr1:4500:A:T", 4500, [], (2..14).collect::<Vec<u32>>(), []),
        ],
    );
    let sample_ids: Vec<String> = (0..50).map(|i| format!("s{}", i)).collect();
    write_metadata(
        &temp_dir,
        50,
        &sample_ids,
        &[
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_p0.parquet",
                min_pos: 1000,
                max_pos: 1500,
            },
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_p1.parquet",
                min_pos: 2000,
                max_pos: 2500,
            },
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_p2.parquet",
                min_pos: 3000,
                max_pos: 3500,
            },
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1_p3.parquet",
                min_pos: 4000,
                max_pos: 4500,
            },
        ],
    );

    // (prefetch_depth, decode_width) -> output dir. Baseline = synchronous
    // BlockDecodingSource (prefetch_depth=1, no parallel decode). Then the
    // prefetching source (depth 4) at decode widths 1, 2, 4, 8 — all must
    // match the baseline byte-for-byte.
    let run = |prefetch_depth: usize, decode_width: usize, subdir: &str| -> std::path::PathBuf {
        let out = temp_dir.path().join(subdir);
        let config = make_config_full(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            PruneMode::Parallel,
            prefetch_depth,
            decode_width,
            DenseFastPath::default(),
        );
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, 50, &config).expect("ld-prune");
        out
    };

    let baseline = run(1, 1, "out_sync_baseline");
    let cases = [
        (4usize, 1usize, "w1"),
        (4, 2, "w2"),
        (4, 4, "w4"),
        (4, 8, "w8"),
    ];
    for (depth, width, tag) in cases {
        let dir = run(depth, width, tag);
        for filename in [
            "sample_set_id=all_samples/chrom=chr1/prune.in",
            "sample_set_id=all_samples/chrom=chr1/prune.out",
            "sample_set_id=all_samples/chrom=chr1/clusters.tsv",
        ] {
            let base = std::fs::read_to_string(baseline.join(filename)).unwrap();
            let got = std::fs::read_to_string(dir.join(filename)).unwrap();
            assert_eq!(
                base, got,
                "decode_width={width} (depth={depth}) diverged from serial baseline in {filename}"
            );
        }
    }
}

#[test]
fn parallel_tiling_matches_greedy_on_multiblock_fixture() {
    // Exercise the REAL tiling path (not the small-chrom fallback): a
    // 6-block fixture (one parquet file = one ~20-variant block) of nearby
    // LD-correlated variants with a MAF gradient, so cross-block pruning
    // and cascades occur. With a small count window (W=8) and 1-block
    // halos (block=20 >> W), parallel-tiling tiles into multiple tiles, its
    // boundary verification succeeds, and the stitched output must be
    // byte-identical to the exact greedy across tile sizes/halos.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_tiling")
        .tempdir()
        .unwrap();

    let n_files = 6usize;
    let per_file = 20usize;
    let total_samples: u32 = 60;
    let mut mappings: Vec<FileMappingSpec> = Vec::new();
    // Leak file names so FileMappingSpec can hold &'static str (test-only).
    let file_names: Vec<&'static str> = (0..n_files)
        .map(|f| &*Box::leak(format!("chr1_b{f}.parquet").into_boxed_str()))
        .collect();
    for f in 0..n_files {
        let mut specs: Vec<VariantSpec> = Vec::new();
        for k in 0..per_file {
            let gi = f * per_file + k;
            // Sliding carrier window: adjacent variants overlap heavily
            // (high r2); the count gives a MAF gradient so tie-breaks are
            // deterministic and cascades form.
            let base = (gi % 40) as u32;
            let count = 12 + (gi * 7 % 6) as u32;
            let end = (base + count).min(total_samples);
            let alts: Vec<u32> = (base..end).collect();
            let pos = 1000 + (gi as u32) * 10;
            specs.push(VariantSpec::new(
                &format!("chr1:{pos}:A:T"),
                pos,
                [],
                alts,
                [],
            ));
        }
        write_variants_parquet(&temp_dir, file_names[f], &specs);
        let lo = 1000 + (f * per_file) as u32 * 10;
        let hi = 1000 + ((f + 1) * per_file - 1) as u32 * 10;
        mappings.push(FileMappingSpec {
            chrom: "chr1",
            file_path: file_names[f],
            min_pos: lo,
            max_pos: hi,
        });
    }
    let sample_ids: Vec<String> = (0..total_samples).map(|i| format!("s{}", i)).collect();
    write_metadata(&temp_dir, total_samples, &sample_ids, &mappings);

    let run = |mode: PruneMode,
               wave: usize,
               sub: usize,
               halo: usize,
               subdir: &str|
     -> std::path::PathBuf {
        let out = temp_dir.path().join(subdir);
        let mut cfg = make_config_with_mode(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
        );
        // Count-binding small window so 1-block halos (20 variants) exceed
        // W and the tiling boundary verification succeeds.
        cfg.window_variants = 8;
        cfg.window_kb = 1_000_000;
        cfg.prune_wave_blocks = wave;
        cfg.prune_tile_blocks = sub;
        cfg.prune_tile_halo_blocks = halo;
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, total_samples, &cfg).expect("ld-prune");
        out
    };

    let greedy_dir = run(PruneMode::Greedy, 0, 0, 0, "out_greedy");
    // Sweep (wave_blocks, sub_tile_blocks, halo). n_blocks=6, so these force
    // both single-wave (wave=6: max within-wave sub-tiles) and MULTI-wave
    // (wave=2,3: cross-wave boundaries through the shared resident cache),
    // each with sub+2*halo < 6 so the engine actually tiles.
    for (wave, sub, halo) in [
        (6usize, 1usize, 1usize),
        (2, 1, 1),
        (3, 1, 1),
        (2, 2, 1),
        (2, 1, 2),
    ] {
        let tiling_dir = run(
            PruneMode::ParallelTiling,
            wave,
            sub,
            halo,
            &format!("out_tiling_{wave}_{sub}_{halo}"),
        );
        for filename in [
            "sample_set_id=all_samples/chrom=chr1/prune.in",
            "sample_set_id=all_samples/chrom=chr1/prune.out",
            "sample_set_id=all_samples/chrom=chr1/clusters.tsv",
        ] {
            let g = std::fs::read_to_string(greedy_dir.join(filename)).unwrap();
            let t = std::fs::read_to_string(tiling_dir.join(filename)).unwrap();
            assert_eq!(
                g, t,
                "parallel-tiling (wave={wave}, sub={sub}, halo={halo}) diverged from greedy in {filename}"
            );
        }
    }
    // Sanity: pruning actually happened (otherwise the test is vacuous).
    let pruned = read_id_file(&greedy_dir.join("sample_set_id=all_samples/chrom=chr1/prune.out"));
    assert!(!pruned.is_empty(), "fixture should produce prunes");
}

/// The fixture above produces a single ~120-variant block, which is far
/// below `LD_PRUNE_BLOCK_VARIANTS` (4096): `scan_tiled` immediately falls
/// through to `whole_chromosome_greedy` and never runs the sub-tile solve /
/// stitch path. This test writes > 4 blocks' worth of variants (> 4*4096)
/// so `plan_blocks` splits the single row group into multiple blocks, the
/// wave loop iterates, sub-tiles run the exact greedy over borrowed resident
/// slices, and `stitch` reconstructs and boundary-verifies the result. The
/// output must be byte-identical to the whole-chromosome greedy (tiling is
/// exact by construction).
#[test]
fn parallel_tiling_multiwave_matches_greedy_on_many_blocks() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_tiling_multiwave")
        .tempdir()
        .unwrap();

    // 5 blocks * 4096 + slack -> forces >= 5 blocks from one row group.
    let n_variants = 4096 * 5 + 500;
    let total_samples: u32 = 200;

    // Sparse variants with a sliding carrier window so adjacent variants are
    // in LD (genuine prunes) and the MAF gradient makes tie-breaks
    // deterministic. Kept sparse (few carriers) so 20k+ variants stay cheap.
    let mut specs: Vec<VariantSpec> = Vec::with_capacity(n_variants);
    for gi in 0..n_variants {
        let base = (gi % 150) as u32;
        let count = 20 + (gi * 7 % 11) as u32;
        let end = (base + count).min(total_samples);
        let alts: Vec<u32> = (base..end).collect();
        let pos = 1000 + (gi as u32) * 5;
        specs.push(VariantSpec::new(
            &format!("chr1:{pos}:A:T"),
            pos,
            [],
            alts,
            [],
        ));
    }
    let min_pos = 1000u32;
    let max_pos = 1000 + (n_variants as u32 - 1) * 5;
    write_variants_parquet(&temp_dir, "chr1_big.parquet", &specs);
    let sample_ids: Vec<String> = (0..total_samples).map(|i| format!("s{i}")).collect();
    write_metadata(
        &temp_dir,
        total_samples,
        &sample_ids,
        &[FileMappingSpec {
            chrom: "chr1",
            file_path: "chr1_big.parquet",
            min_pos,
            max_pos,
        }],
    );

    let run = |mode: PruneMode, wave: usize, sub: usize, halo: usize, subdir: &str| -> PathBuf {
        let out = temp_dir.path().join(subdir);
        let mut cfg = make_config_with_mode(
            temp_dir.path().to_str().unwrap(),
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
        );
        // Count-binding window so intra-block cascades form; kb window huge.
        cfg.window_variants = 50;
        cfg.window_kb = 1_000_000;
        cfg.prune_wave_blocks = wave;
        cfg.prune_tile_blocks = sub;
        cfg.prune_tile_halo_blocks = halo;
        let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();
        run_ld_prune(&repo, total_samples, &cfg).expect("ld-prune");
        out
    };

    let greedy_dir = run(PruneMode::Greedy, 0, 0, 0, "out_greedy");
    // wave=2, sub=1, halo=1: sub + 2*halo = 3 < n_blocks (>=5), so scan_tiled
    // genuinely tiles across multiple waves, exercising solve_subtile + stitch.
    let tiling_dir = run(PruneMode::ParallelTiling, 2, 1, 1, "out_tiling");

    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        let g =
            std::fs::read_to_string(partition_file(&greedy_dir, "all_samples", "chr1", filename))
                .unwrap();
        let t =
            std::fs::read_to_string(partition_file(&tiling_dir, "all_samples", "chr1", filename))
                .unwrap();
        assert_eq!(
            g, t,
            "multi-wave parallel-tiling diverged from greedy in {filename}"
        );
    }
    let pruned = read_id_file(&greedy_dir.join("sample_set_id=all_samples/chrom=chr1/prune.out"));
    assert!(!pruned.is_empty(), "fixture should produce prunes");
}

// ---------------------------------------------------------------------
// Hybrid (has-missing) dense fast path: end-to-end regression
// ---------------------------------------------------------------------

/// Build a synthetic fixture with two-tiered dense variants and a small
/// disjoint missing slab of `miss_slab_size` samples per variant. Returns
/// the (TempDir, dataset_path, sample_ids, variant_ids). Used by
/// [`hybrid_dense_fast_path_on_off_byte_equal_and_matches_plink`] and
/// [`low_missing_dense_pairs_take_fused_kernel_on_off_byte_equal`] below.
fn build_missing_aware_dense_fixture(
    miss_slab_size: u32,
) -> (
    tempfile::TempDir,
    std::path::PathBuf,
    Vec<String>,
    Vec<String>,
) {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_prune_hybrid_missing")
        .tempdir()
        .unwrap();

    // Sample count large enough that variants with realistic carrier
    // rates comfortably cross DENSE_PACK_THRESHOLD on both sides.
    let total_samples: u32 = (DENSE_PACK_THRESHOLD as u32) * 3;

    // Carrier blocks at the LOW end of the sample axis; missing slabs
    // up at the HIGH end (so carriers and missings are disjoint per
    // variant, which matches realistic post-QC ROAR data). Variant
    // pairs share carrier ranges so they form genuine LD pairs that
    // PLINK would prune. Adjacent variants' missing slabs OVERLAP
    // partially so the inclusion-exclusion `m12 > 0` branch of the
    // hybrid kernel is exercised, not just the trivial `m12 == 0` case.
    let carrier_base = DENSE_PACK_THRESHOLD as u32 + 200;

    // Five LD-prone pairs, spaced 10 kb apart on chr21 so they sit
    // inside the default 100-kb window AND the default 1024-variant
    // count window. Each pair has a clear MAF gradient so the
    // tie-break (keep higher MAF) is deterministic.
    let mut variants: Vec<VariantSpec> = Vec::new();
    let mut variant_idx: u32 = 0;
    let mut variant_ids: Vec<String> = Vec::new();
    for pair in 0..5u32 {
        let pos_base = 100_000 + pair * 10_000;
        // Pair "winner": MAF ≈ 0.50 on the carrier block.
        let win_start = pair * 25;
        let win_end = win_start + carrier_base + 50;
        // Pair "loser": MAF slightly lower (count - 100) so MAF order
        // is deterministic across both variants of the pair.
        let lose_start = pair * 25;
        let lose_end = lose_start + carrier_base - 100;
        let win_id = format!("chr21:{pos_base}:A:T");
        let lose_id = format!("chr21:{}:G:C", pos_base + 500);
        variant_ids.push(win_id.clone());
        variant_ids.push(lose_id.clone());

        // Missing slabs slide by half a slab per variant so neighbours
        // share half their missings (m12 > 0).
        let miss_top = total_samples - 16; // leave a small gap at the very top.
        let miss_start_win = miss_top - 6 * miss_slab_size + variant_idx * (miss_slab_size / 2);
        let miss_start_lose =
            miss_top - 6 * miss_slab_size + (variant_idx + 1) * (miss_slab_size / 2);
        let miss_win: Vec<u32> = (miss_start_win..(miss_start_win + miss_slab_size)).collect();
        let miss_lose: Vec<u32> = (miss_start_lose..(miss_start_lose + miss_slab_size)).collect();

        variants.push(VariantSpec::new(
            &win_id,
            pos_base,
            [],
            (win_start..win_end).collect::<Vec<u32>>(),
            miss_win,
        ));
        variants.push(VariantSpec::new(
            &lose_id,
            pos_base + 500,
            [],
            (lose_start..lose_end).collect::<Vec<u32>>(),
            miss_lose,
        ));
        variant_idx += 2;
    }

    // Write a single parquet file (PLINK exporter requires the `chrom`
    // column too, so we use the in-process build_dataset path which
    // produces a full Roar metadata.json + parquet with the canonical
    // chrom/pos/id/genotypes schema).
    let sample_ids: Vec<String> = (0..total_samples).map(|i| format!("s{}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = variants
        .iter()
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(v.id.clone());
            for &h in &v.hets {
                g.hets.add(h);
            }
            for &a in &v.alt_homs {
                g.encoded_homs.add(a);
            }
            for &m in &v.missings {
                g.missings.add(m);
            }
            g
        })
        .collect();

    let dataset_path = temp_dir.path().join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(dataset_path.to_str().expect("utf8 dataset path"))
        .description("hybrid missing-aware dense fixture")
        .rows_per_batch(8)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("dataset should be built");

    (temp_dir, dataset_path, sample_ids, variant_ids)
}

/// Bit-equality regression for the hybrid (has-missing) packed dense
/// kernel: every QC-passing variant in this fixture is dense AND
/// carries missings, so every in-window pair goes through
/// `calculate_r2_dense_missing`. Three engine × dense-policy modes
/// must produce byte-identical `.prune.in` / `.prune.out` /
/// `.clusters.tsv` files:
///
///   - **greedy + dense off** (canonical regression spec — runs the
///     croaring slow path with missingness, see
///     `roaring_bit_counts::calculate_r2_cached`).
///   - **parallel + dense off** (canonical with parallel scheduler).
///   - **parallel + dense on** (hybrid: packed cross-counts + 5
///     croaring missing terms).
///
/// When `plink` is on `PATH`, the test additionally exports the same
/// dataset to PLINK BED via [`PlinkExporter`], runs
/// `plink --indep-pairwise` with the same window/r² params, and
/// asserts Jaccard==1.0 on the kept set against both dense-on and
/// dense-off output (count mode == PLINK-byte-equivalent).
///
/// The returned-summary check (`dense_packed_missing_pairs > 0`) makes
/// sure the hybrid kernel actually ran — guards against future
/// refactors that accidentally route has-missing pairs back to the
/// croaring path while leaving this test passing trivially.
#[test]
fn hybrid_dense_fast_path_on_off_byte_equal_and_matches_plink() {
    // Combined per-pair missing (2 * 320 = 640) clears MISS_FUSED_THRESHOLD.
    let (temp_dir, dataset_path, _sample_ids, _variant_ids) =
        build_missing_aware_dense_fixture(320);
    let dataset_path_str = dataset_path.to_str().unwrap().to_string();
    let total_samples: u32 = {
        let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
        repo.metadata.total_sample_count as u32
    };

    let run = |mode: PruneMode,
               dense: DenseFastPath,
               subdir: &str|
     -> (
        std::path::PathBuf,
        Vec<empiroar_ld::ld_prune::SampleSetSummary>,
    ) {
        let out = temp_dir.path().join(subdir);
        let config = make_config_with_mode_and_dense(
            &dataset_path_str,
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
            dense,
        );
        let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
        let summaries = run_ld_prune(&repo, total_samples, &config)
            .expect("ld-prune")
            .summaries;
        (out, summaries)
    };

    let (greedy_off, _) = run(PruneMode::Greedy, DenseFastPath::Off, "out_greedy_off");
    let (parallel_off, _) = run(PruneMode::Parallel, DenseFastPath::Off, "out_parallel_off");
    let (parallel_on, parallel_on_summaries) =
        run(PruneMode::Parallel, DenseFastPath::On, "out_parallel_on");

    // (1) Byte-identical output across all three runs. The hybrid
    //     packed kernel must preserve every decision (and downstream
    //     union-find / cluster-edge ordering / file write) bit-for-bit
    //     against the canonical croaring path.
    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        let g = read_written_partition(&greedy_off, filename);
        let p_off = read_written_partition(&parallel_off, filename);
        let p_on = read_written_partition(&parallel_on, filename);
        assert_eq!(
            g, p_off,
            "greedy_off vs parallel_off mismatch in {filename}"
        );
        assert_eq!(
            p_off, p_on,
            "parallel_off vs parallel_on (hybrid) mismatch in {filename}",
        );
    }

    // (2) Diagnostic: the hybrid path actually ran. Without this, a
    //     regression that silently bypasses the hybrid kernel (e.g. a
    //     gating bug that left every has-missing pair on the croaring
    //     path) would still pass the equality assertions above.
    let chrom_stats = &parallel_on_summaries[0].per_chromosome[0].1;
    let dense_packed = chrom_stats.dense_packed_pairs;
    let dense_packed_missing = chrom_stats.dense_packed_missing_pairs;
    assert!(
        dense_packed > 0,
        "expected hybrid run to evaluate packed pairs, got 0",
    );
    assert!(
        dense_packed_missing > 0,
        "expected hybrid kernel to be exercised, got dense_packed_missing_pairs=0",
    );
    assert_eq!(
        dense_packed, dense_packed_missing,
        "every packed pair in this fixture carries missings on at least one side; \
         counters indicate something other than the hybrid path ran"
    );

    // (3) PLINK comparison (optional — skipped if `plink` isn't on
    //     PATH). Exports the same Roar to BED via `PlinkExporter`, runs
    //     `plink --indep-pairwise`, and asserts Jaccard==1.0 on the
    //     kept set against both dense-on and dense-off output.
    if which_plink().is_none() {
        eprintln!(
            "hybrid_dense_fast_path_on_off_byte_equal_and_matches_plink: \
             `plink` not on PATH — skipping PLINK comparison arm. \
             dense on/off byte-equality already verified."
        );
        return;
    }

    let plink_prefix = temp_dir.path().join("exported");
    let plink_config = PlinkExportConfig {
        input_path: dataset_path_str.clone(),
        output_prefix: plink_prefix.to_str().unwrap().to_string(),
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
    let export_result = PlinkExporter::new(plink_config)
        .execute()
        .expect("PLINK export should succeed");

    // Run PLINK --indep-pairwise on the exported dataset with the same
    // window/r² params our `make_config` defaults use:
    //   r2_threshold = 0.1, window_kb = 100, window_variants = 1024.
    //
    // PLINK's window-variant arg is `window_variants + 1` (its window
    // spans N raw slots → max pairwise distance N-1); empiroar's
    // `--window-variants W` allows max distance W. PLINK step is fixed
    // to 1 because empiroar slides per-variant.
    let plink_out_prefix = temp_dir.path().join("plink_prune");
    let bed_prefix = export_result.bed_path.trim_end_matches(".bed").to_string();
    let plink_status = std::process::Command::new("plink")
        .arg("--bfile")
        .arg(&bed_prefix)
        .arg("--indep-pairwise")
        .arg("1025")
        .arg("1")
        .arg("0.1")
        .arg("--threads")
        .arg("1")
        .arg("--out")
        .arg(&plink_out_prefix)
        .status()
        .expect("spawn plink");
    assert!(plink_status.success(), "PLINK --indep-pairwise failed");

    let plink_kept =
        std::fs::read_to_string(format!("{}.prune.in", plink_out_prefix.to_str().unwrap()))
            .expect("plink prune.in");
    let plink_kept_set: HashSet<String> = plink_kept
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    for (run_dir, label) in [
        (&parallel_off, "parallel_off"),
        (&parallel_on, "parallel_on"),
    ] {
        let kept: HashSet<String> = read_written_partition(run_dir, "prune.in")
            .lines()
            .map(|line| line.to_string())
            .filter(|line| !line.is_empty())
            .collect();
        let intersect = kept.intersection(&plink_kept_set).count();
        let union = kept.union(&plink_kept_set).count();
        let jaccard = if union == 0 {
            1.0
        } else {
            intersect as f64 / union as f64
        };
        assert!(
            (jaccard - 1.0).abs() < 1e-9,
            "Jaccard(empiroar {label}, plink) = {jaccard} (intersect={intersect}, \
             only_emp={}, only_plink={})",
            kept.difference(&plink_kept_set).count(),
            plink_kept_set.difference(&kept).count(),
        );
    }
}

/// Dense x dense pairs whose combined missing count is far below
/// `MISS_FUSED_THRESHOLD` (2 * 20 = 40) still take the fused 9-term kernel:
/// croaring's genotype cross-counts on two dense carrier sets cost several
/// times a plane pass whatever the missing count. Output must stay
/// byte-identical to the croaring path (dense off), and every packed pair
/// must be counted as fused.
#[test]
fn low_missing_dense_pairs_take_fused_kernel_on_off_byte_equal() {
    let (temp_dir, dataset_path, _sample_ids, _variant_ids) = build_missing_aware_dense_fixture(20);
    let dataset_path_str = dataset_path.to_str().unwrap().to_string();
    let total_samples: u32 = {
        let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
        repo.metadata.total_sample_count as u32
    };

    let run = |mode: PruneMode, dense: DenseFastPath, subdir: &str| {
        let out = temp_dir.path().join(subdir);
        let config = make_config_with_mode_and_dense(
            &dataset_path_str,
            out.clone(),
            vec![LdPruneSampleSet {
                sample_set_id: "all_samples".to_string(),
                sample_ids: None,
                variant_qc: SampleSetVariantQcConfig::default(),
            }],
            mode,
            dense,
        );
        let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
        let summaries = run_ld_prune(&repo, total_samples, &config)
            .expect("ld-prune")
            .summaries;
        (out, summaries)
    };

    let (greedy_off, _) = run(PruneMode::Greedy, DenseFastPath::Off, "out_greedy_off");
    let (parallel_on, parallel_on_summaries) =
        run(PruneMode::Parallel, DenseFastPath::On, "out_parallel_on");

    for filename in ["prune.in", "prune.out", "clusters.tsv"] {
        assert_eq!(
            read_written_partition(&greedy_off, filename),
            read_written_partition(&parallel_on, filename),
            "greedy_off vs parallel_on (low-missing fused) mismatch in {filename}",
        );
    }

    let chrom_stats = &parallel_on_summaries[0].per_chromosome[0].1;
    assert!(
        chrom_stats.dense_packed_missing_pairs > 0,
        "low-missing dense pairs should take the fused kernel, got dense_packed_missing_pairs=0 \
         (sparse_pairs={})",
        chrom_stats.sparse_pairs,
    );
    assert_eq!(
        chrom_stats.dense_packed_pairs, chrom_stats.dense_packed_missing_pairs,
        "every packed pair in this fixture carries missings",
    );
    assert_eq!(
        chrom_stats.sparse_pairs, 0,
        "no dense x dense pair should fall back to croaring"
    );
}

fn which_plink() -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for p in std::env::split_paths(&path_var) {
        let candidate = p.join("plink");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Minimal `GenotypeRepository` that only reports its entity type. The
/// positional guard in `run_ld_prune` runs before any decode/plan work, so a
/// `GeneBurden` repo must be rejected up front and every other method is
/// unreachable.
struct EntityTypeOnlyRepo(GeneticEntityType);

impl GenotypeRepository for EntityTypeOnlyRepo {
    fn get_by_variant_id(&self, _variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        unreachable!("guard rejects before any read")
    }

    fn get_by_variant_ids(
        &self,
        _variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn stream_by_position(
        &self,
        _chromosome: &str,
        _start_pos: u64,
        _end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn stream_variants(
        &self,
        _chunk_size: usize,
        _sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn plan_blocks(&self, _request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        unreachable!("guard rejects before plan_blocks")
    }

    fn genetic_entity_type(&self) -> GeneticEntityType {
        self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn run_ld_prune_rejects_gene_burden_repo() {
    // ld-prune is positional; a GeneBurden dataset must be refused before any
    // block planning or output directory creation.
    let temp_dir = TempDir::new().unwrap();
    let output_dir = temp_dir.path().join("prune_out");
    let config = make_config(
        "unused/path",
        output_dir.clone(),
        vec![LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        }],
    );

    let repo = EntityTypeOnlyRepo(GeneticEntityType::GeneBurden);
    let err = run_ld_prune(&repo, 100, &config)
        .expect_err("ld-prune must reject a non-positional (gene-burden) repo");
    assert!(
        err.to_string().contains("positional"),
        "error should explain the non-positional entity type: {err}"
    );
    assert!(
        !output_dir.exists(),
        "no output directory should be created before the guard"
    );
}
