//! `EMPIROAR_LD_CLUMP_PROFILE` emits the Phase-2 attribution summary.
//!
//! The profiling module in `ld_clump::profile` is a runtime diagnostic gated by
//! an env var: when set it logs a decode/select/assign wall-time split, the
//! distinct worker count per phase, and a per-`(group, chrom)` job table. This
//! test proves the hooks actually fire from a real `run_ld_clump` and that the
//! summary is emitted, so the diagnostic can be trusted on a cluster run.
//!
//! It lives in its own test binary because it sets a process-wide environment
//! variable and installs a process-global logger; both must not collide with
//! other tests. The env var is set before any `ld_clump` code runs so the
//! module's `OnceLock` gate reads it as enabled.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use arrow::array::{Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ParquetColumns, ParquetPValueSource,
};

const TOTAL_SAMPLES: u32 = 300;

/// Process-global capture of every log line at `info` and above.
static CAPTURED: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

struct CapturingLogger;

impl log::Log for CapturingLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            if let Ok(mut lines) = CAPTURED.get_or_init(|| Mutex::new(Vec::new())).lock() {
                lines.push(format!("{}", record.args()));
            }
        }
    }

    fn flush(&self) {}
}

fn captured_lines() -> Vec<String> {
    CAPTURED
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map(|l| l.clone())
        .unwrap_or_default()
}

fn genotype(id: &str, alt_homs: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for &a in alt_homs {
        g.encoded_homs.add(a);
    }
    g
}

fn build_panel() -> (tempfile::TempDir, PathBuf) {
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
        .prefix("ld_clump_profile")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> =
        ids.iter().map(|(id, homs)| genotype(id, homs)).collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump profile fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("dataset should build");

    (temp_dir, dataset_path)
}

fn write_assoc(root: &Path, phenotype: &str, rows: &[(&str, &str, u32, f64, f64)]) {
    let mut by_chrom: std::collections::BTreeMap<&str, Vec<&(&str, &str, u32, f64, f64)>> =
        std::collections::BTreeMap::new();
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

fn write_all_assoc(root: &Path) {
    write_assoc(
        root,
        "phenoAll",
        &[
            ("chr21:100000:A:T", "chr21", 100_000, 1e-9, 0.7),
            ("chr21:100200:A:T", "chr21", 100_200, 2e-3, 0.1),
            ("chr21:5000000:A:T", "chr21", 5_000_000, 1e-8, -0.5),
            ("chr21:8000000:A:T", "chr21", 8_000_000, 1e-7, 0.9),
            ("chr22:200000:A:T", "chr22", 200_000, 1e-8, 0.5),
            ("chr22:900000:A:T", "chr22", 900_000, 1e-6, 0.8),
        ],
    );
    write_assoc(
        root,
        "phenoChr22Only",
        &[
            ("chr22:200000:A:T", "chr22", 200_000, 1e-9, 0.9),
            ("chr22:200200:A:T", "chr22", 200_200, 2e-3, -0.1),
            ("chr22:900000:A:T", "chr22", 900_000, 1e-5, 0.3),
        ],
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

fn config(dataset_path: &Path, out: PathBuf) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: dataset_path.to_str().unwrap().to_string(),
        output_dir: out,
        p1: 1e-4,
        p2: 1e-2,
        r2_threshold: 0.5,
        clump_kb: 250,
        clump_mode: ClumpMode::Greedy,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        target_chromosomes: vec![],
        output_layout: ClumpOutputLayout::Flat,

        sample_sets: vec![],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
    }
}

#[test]
fn profile_env_emits_phase2_attribution() {
    // Enable profiling and install the capturing logger BEFORE any ld_clump code
    // runs so the module's `OnceLock` gate reads it as enabled.
    std::env::set_var("EMPIROAR_LD_CLUMP_PROFILE", "1");
    // A pinned decode group is fine here: profiling is orthogonal to grouping,
    // and pinning keeps the job set deterministic for the assertions.
    std::env::remove_var("EMPIROAR_LD_CLUMP_DECODE_GROUP");
    let _ = log::set_boxed_logger(Box::new(CapturingLogger));
    log::set_max_level(log::LevelFilter::Info);

    let (temp_dir, dataset_path) = build_panel();
    let assoc_root = temp_dir.path().join("assoc");
    write_all_assoc(&assoc_root);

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
    .expect("source builds");
    let repo = ParquetGenotypeRepository::new(dataset_path.to_str().unwrap()).unwrap();
    let out = temp_dir.path().join("out");

    let summaries = run_ld_clump(&repo, TOTAL_SAMPLES, &source, &config(&dataset_path, out))
        .expect("clump run");
    assert!(!summaries.is_empty(), "run produced summaries");

    let lines = captured_lines();
    let profile_lines: Vec<&String> = lines
        .iter()
        .filter(|l| l.contains("ld-clump PROFILE"))
        .collect();
    assert!(
        !profile_lines.is_empty(),
        "expected ld-clump PROFILE lines; captured lines were: {lines:#?}"
    );

    let joined = profile_lines
        .iter()
        .map(|l| l.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        joined.contains("Phase 2:"),
        "expected the Phase 2 header; got:\n{joined}"
    );
    assert!(
        joined.contains("decode:") && joined.contains("kernel:"),
        "expected decode and kernel split lines; got:\n{joined}"
    );
    assert!(
        joined.contains("select=") && joined.contains("assign="),
        "expected the select/assign kernel sub-split; got:\n{joined}"
    );
    assert!(
        joined.contains("(group,chrom) job(s)"),
        "expected the per-job table header; got:\n{joined}"
    );
    assert!(
        joined.contains("decode I/O:")
            && joined.contains("rows_materialized=")
            && joined.contains("working_set=")
            && joined.contains("storage_requests="),
        "expected the decode I/O summary line; got:\n{joined}"
    );
    // Per-job decode-I/O columns are deliberately absent: the counters are
    // process-global, so a bracket around one job also captures every
    // concurrently-running job's increments. Printing them invited exactly the
    // misreading this test now guards against.
    assert!(
        !joined.contains("rows_mat=") && !joined.contains("storage="),
        "per-job decode-I/O columns must not be printed: they are contaminated by \
         concurrent jobs. Got:\n{joined}"
    );

    // The decode-I/O total must be the single Phase-2 bracket, not the sum of the
    // per-job brackets. The distinguishing symptom of the summed version is a
    // `materialized/working_set` ratio that scales with job concurrency instead of
    // sitting at 1.0x, and a `row_groups` count inflated the same way. With the
    // `RowFilter` admitting only allowlisted ids, materialised rows are the
    // working set, so the ratio pins the fix.
    let io_line = profile_lines
        .iter()
        .find(|l| l.contains("decode I/O:"))
        .expect("decode I/O summary line");
    let field = |name: &str| -> f64 {
        io_line
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix(name))
            .unwrap_or_else(|| panic!("missing {name} in: {io_line}"))
            .trim_end_matches(&[')', 'x'][..])
            .parse()
            .unwrap_or_else(|e| panic!("unparseable {name} in {io_line}: {e}"))
    };
    let materialized = field("rows_materialized=");
    let working_set = field("working_set=");
    assert!(
        working_set > 0.0,
        "fixture must materialise something; got:\n{joined}"
    );
    assert_eq!(
        materialized, working_set,
        "the RowFilter materialises exactly the working set, so a Phase-2-wide \
         bracket must report them equal. A larger `rows_materialized` means the \
         totals are being summed from overlapping per-job brackets again. Got:\n{joined}"
    );

    // Row groups read must not exceed the blocks the jobs actually planned; the
    // summed version reported ~job-concurrency times this.
    let row_groups = field("row_groups=");
    let planned_blocks: f64 = profile_lines
        .iter()
        .filter_map(|l| {
            l.split_whitespace()
                .find_map(|t| t.strip_prefix("blocks="))?
                .parse::<f64>()
                .ok()
        })
        .sum();
    assert!(
        row_groups > 0.0 && row_groups >= planned_blocks,
        "row_groups={row_groups} should cover the {planned_blocks} planned block(s); got:\n{joined}"
    );
}
