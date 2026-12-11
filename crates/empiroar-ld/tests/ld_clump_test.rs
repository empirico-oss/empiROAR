//! Integration tests for the `empiroar::ld_clump` engine.
//!
//! These exercise the full clumping pipeline (parquet decode of the
//! `p <= p2` working set + lead selection + member assignment + output
//! writing) against synthetic fixtures. The pure algorithm-level parity /
//! fuzz tests live in `src/ld_clump/tests.rs`; this file validates:
//!
//! 1. `--clump-mode greedy` and `parallel` produce byte-identical
//!    `.clumped` / `.clumps.tsv` output on a realistic decoded fixture
//!    (clumping is an exact MIS, so the two strategies must agree).
//! 2. The decoded working set, lead set, and member assignment match a
//!    hand-constructed expectation.
//! 3. When `plink2` is on PATH, the exact lead set matches
//!    `plink2 --clump --clump-unphased` for the same association file.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    ParquetGenotypeRepository,
};
use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpInput, ClumpMode, ClumpOutputLayout, DelimitedTextPValueSource,
    PValueSource, ParquetColumns, ParquetPValueSource, TextColumns,
};

/// Drive the two-phase [`PValueSource`] API (discover then load) into the flat
/// list of units the former `load()` returned, so behavioural assertions read
/// the same way.
fn load_all_units(
    source: &dyn PValueSource,
) -> Result<Vec<ClumpInput>, Box<dyn std::error::Error>> {
    let mut units = Vec::new();
    for key in source.discover_units()? {
        units.push(source.load_unit(&key)?);
    }
    Ok(units)
}

const TOTAL_SAMPLES: u32 = 300;

struct VariantFixture {
    id: String,
    alt_homs: Vec<u32>,
    p_value: f64,
}

fn genotype(id: &str, alt_homs: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for &a in alt_homs {
        g.encoded_homs.add(a);
    }
    g
}

/// Build the clump fixture: two LD blocks plus an isolated significant
/// variant and one ignored (`p > p2`) variant.
///
/// Expected clumps (p1=1e-4, p2=1e-2, r2=0.5, kb=250):
///   - lead `v1` (p=1e-9), members `v2`, `v3` (share carriers -> r2=1)
///   - lead `v4` (p=1e-8), member `v5`
///   - lead `v7` (p=1e-7), no members (isolated, 8 Mb away)
///   - `v6` (p=0.5 > p2) is never loaded into the working set
fn build_clump_fixture() -> (tempfile::TempDir, PathBuf, Vec<VariantFixture>) {
    let block1: Vec<u32> = (0..80).collect();
    let block2: Vec<u32> = (100..180).collect();
    let isolated: Vec<u32> = (200..260).collect();

    let variants = vec![
        VariantFixture {
            id: "chr21:100000:A:T".into(),
            alt_homs: block1.clone(),
            p_value: 1e-9,
        },
        VariantFixture {
            id: "chr21:100100:A:T".into(),
            alt_homs: block1.clone(),
            p_value: 1e-5,
        },
        VariantFixture {
            id: "chr21:100200:A:T".into(),
            alt_homs: block1.clone(),
            p_value: 2e-3,
        },
        VariantFixture {
            id: "chr21:5000000:A:T".into(),
            alt_homs: block2.clone(),
            p_value: 1e-8,
        },
        VariantFixture {
            id: "chr21:5000100:A:T".into(),
            alt_homs: block2.clone(),
            p_value: 5e-4,
        },
        VariantFixture {
            id: "chr21:100300:A:T".into(),
            alt_homs: block1.clone(),
            p_value: 0.5,
        },
        VariantFixture {
            id: "chr21:8000000:A:T".into(),
            alt_homs: isolated.clone(),
            p_value: 1e-7,
        },
    ];

    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_fixture")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = variants
        .iter()
        .map(|v| genotype(&v.id, &v.alt_homs))
        .collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("dataset should build");

    (temp_dir, dataset_path, variants)
}

/// Write a PLINK-style `SNP P` association table for the fixture.
fn write_assoc(path: &Path, variants: &[VariantFixture]) {
    let mut f = std::fs::File::create(path).unwrap();
    writeln!(f, "SNP\tP").unwrap();
    for v in variants {
        writeln!(f, "{}\t{}", v.id, v.p_value).unwrap();
    }
}

fn base_config(dataset_path: &Path, output_dir: PathBuf, mode: ClumpMode) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: dataset_path.to_str().unwrap().to_string(),
        output_dir,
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

fn run_mode(
    dataset_path: &Path,
    assoc: &Path,
    out: PathBuf,
    mode: ClumpMode,
) -> (PathBuf, Vec<empiroar_ld::ld_clump::ClumpUnitSummary>) {
    let source = DelimitedTextPValueSource::new(
        assoc,
        1e-2,
        "all_samples".to_string(),
        "pheno".to_string(),
        TextColumns::default(),
    );
    let repo = ParquetGenotypeRepository::new(dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let config = base_config(dataset_path, out.clone(), mode);
    let summaries = run_ld_clump(&repo, total, &source, &config)
        .expect("ld-clump run")
        .summaries;
    (out, summaries)
}

fn lead_ids_from_tsv(tsv: &Path) -> Vec<String> {
    let content = std::fs::read_to_string(tsv).unwrap();
    content
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split('\t').nth(1).unwrap().to_string())
        .collect()
}

/// Build a two-chromosome panel: the chr21 fixture variants plus a single chr22
/// variant in its own `chrom=chr22` file. Returns the temp dir and dataset path.
/// The chr22 file is the poison target: a clump whose association is confined to
/// chr21 must never plan or decode it, so corrupting it afterwards is invisible
/// to the run.
fn build_two_chrom_fixture() -> (tempfile::TempDir, PathBuf) {
    let block1: Vec<u32> = (0..80).collect();
    let block2: Vec<u32> = (100..180).collect();
    let isolated: Vec<u32> = (200..260).collect();
    let chr22_carriers: Vec<u32> = (0..80).collect();

    let ids: Vec<(&str, &[u32])> = vec![
        ("chr21:100000:A:T", &block1),
        ("chr21:100100:A:T", &block1),
        ("chr21:100200:A:T", &block1),
        ("chr21:5000000:A:T", &block2),
        ("chr21:5000100:A:T", &block2),
        ("chr21:8000000:A:T", &isolated),
        ("chr22:100000:A:T", &chr22_carriers),
    ];

    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_two_chrom")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> =
        ids.iter().map(|(id, homs)| genotype(id, homs)).collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump two-chrom fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("dataset should build");

    (temp_dir, dataset_path)
}

/// Overwrite every parquet under `chrom=<chrom>/` with bytes that are not valid
/// parquet. Any attempt to footer or decode one of these files fails, so a run
/// that completes cleanly proves the files were pruned before I/O.
fn poison_chromosome_files(dataset_path: &Path, chrom: &str) {
    let chrom_dir = dataset_path.join(format!("chrom={chrom}"));
    let mut poisoned = 0usize;
    for entry in std::fs::read_dir(&chrom_dir).expect("chrom dir exists") {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "parquet") {
            std::fs::write(&path, b"not a parquet file").unwrap();
            poisoned += 1;
        }
    }
    assert!(
        poisoned > 0,
        "no parquet files found to poison under {chrom}"
    );
}

/// Count blocks a `plan_blocks` request selects, so a position-scoped plan can
/// be compared against the unfiltered full-panel plan.
fn planned_block_count(
    repo: &ParquetGenotypeRepository,
    plan: Option<&VariantSelectionPlan>,
) -> usize {
    let mut request = BlockPlanRequest::new(4096);
    if let Some(plan) = plan {
        request = request.with_selection_plan(plan);
    }
    repo.plan_blocks(&request).expect("plan_blocks").len()
}

/// Write a Hive-partitioned association parquet under
/// `root/phenotype_id=<p>/chrom=<c>/data.parquet`. Columns are the fully custom
/// (non-empiroar) names: `snp`, `contig`, `bp`, `pval`, `beta`.
fn write_partitioned_assoc(
    root: &Path,
    phenotype: &str,
    chrom: &str,
    rows: &[(&str, u32, f64, f64)], // (id, pos, p, beta)
) {
    write_partitioned_assoc_file(root, phenotype, chrom, "data.parquet", rows);
}

/// Like [`write_partitioned_assoc`] but writes the rows into a named file under
/// the partition, so a single partition can be split across multiple files.
fn write_partitioned_assoc_file(
    root: &Path,
    phenotype: &str,
    chrom: &str,
    file_name: &str,
    rows: &[(&str, u32, f64, f64)], // (id, pos, p, beta)
) {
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
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|_| chrom).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| Some(r.3)).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(dir.join(file_name)).unwrap();
    let mut w = ArrowWriter::try_new(file, schema, None).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
}

fn hive_partition_bytes_unchanged(hive_out: &Path) -> bool {
    let path = hive_out
        .join("sample_set_id=all_samples")
        .join("phenotype_id=phenoA")
        .join("clumps.parquet");
    path.is_file()
}

fn phenome_config(dataset_path: &Path, out: PathBuf, layout: ClumpOutputLayout) -> ClumpConfig {
    let mut config = base_config(dataset_path, out, ClumpMode::Parallel);
    config.output_layout = layout;
    config
}

fn phenoa_partition(hive_out: &Path) -> PathBuf {
    hive_out
        .join("sample_set_id=all_samples")
        .join("phenotype_id=phenoA")
}

// Stage files are included, not submodules, so this binary's test paths stay
// `ld_clump_test::<test>`. Included files share this module in both
// directions. They live under ld_clump_test/ because Cargo auto-discovers
// every tests/*.rs as its own integration binary, and that binary cannot see
// the helpers defined here.
include!("ld_clump_test/pipeline.rs");
include!("ld_clump_test/gwas_parquet.rs");
include!("ld_clump_test/mapped_parquet.rs");
include!("ld_clump_test/streaming.rs");
