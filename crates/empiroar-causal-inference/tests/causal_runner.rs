//! End-to-end tests for [`run_pairwise_mr`], against fake sources and real parquet.
//!
//! # Why these are Rust tests alongside the CLI
//!
//! `empiroar experimental mr` drives this runner, so the repository's convention —
//! end-to-end cases in `python/empiroar-e2e` launching the CLI through `subprocess` —
//! applies as well. These tests are not superseded by it, because they assert things a
//! process-level case structurally cannot:
//!
//! - **Read counts.** [`CountingSource`] makes "the screen is consulted *before* the
//!   outcome load" an exact, executable fact. From outside a process, a load that did
//!   not happen is indistinguishable from one that was fast.
//! - **Injected collaborators.** [`IdMatchHarmonizer`] and a declining
//!   [`PairScreen`](empiroar_causal_inference::screen::PairScreen) isolate the runner
//!   from allele logic, so a harmonization change cannot make a runner test fail for
//!   an unrelated reason.
//! - **Staged file counts.** The O(K)-not-O(K²) headline is measured *before*
//!   compaction erases the evidence, which only an in-process caller can observe.
//!
//! What the layers above add: `crates/empiroar/tests/experimental_mr_cli.rs` covers
//! everything between parsed args and this runner — panel discovery, the concrete
//! harmonizer, the trait-correlation read — and the Python case covers the process
//! boundary and the real binary.
//!
//! Either way these run against the production write path: the real
//! [`StagingResultsRepository`](empiroar_results::StagingResultsRepository), real
//! parquet on a real filesystem, real compaction.
//!
//! # Fakes versus the real thing
//!
//! Most tests here use [`CountingSource`] and [`IdMatchHarmonizer`], and that is
//! deliberate: they are about the *runner*, and a fake whose reads are countable is
//! what makes "the screen is consulted before the outcome load" an executable fact
//! rather than a comment. One test uses neither, and it is the one that asserts the
//! composition — see
//! `a_run_over_real_gwas_parquet_harmonizes_and_writes_all_three_tables`.
//!
//! # What each test pins
//!
//! - `an_all_pairs_run_writes_o_k_files_not_o_k_squared` — the regression test for the
//!   write-amplification class of bug pheno-assoc measured at 580 MB to produce 8.6 MB.
//! - `a_declining_screen_prevents_every_outcome_load` — that the screen sits *above*
//!   the load, which is the only reason it is worth having. A counting source makes it
//!   exact.
//! - `an_outcome_id_the_writer_would_refuse_fails_before_anything_is_read` — the choke
//!   point.
//! - the decline-recording pair — that `Counts` emits no rows and `PerPair` does, and
//!   that neither emits an instrument row.
//! - `a_run_over_real_gwas_parquet_harmonizes_and_writes_all_three_tables` — the whole
//!   arc against the real reader and the real harmonizer, with an exact expected
//!   estimate so an allele misalignment cannot pass.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use empiroar_causal_inference::data::{
    ExclusionReason, ExposureAssociations, HarmonizedInstruments, OutcomeAssociations,
};
use empiroar_causal_inference::fanout::{
    ExposureWorkUnit, HarmonizedPair, InstrumentAlignment, InstrumentHarmonizer,
};
use empiroar_causal_inference::instruments::SelectorChain;
use empiroar_causal_inference::ld_source::IdentityLdSource;
use empiroar_causal_inference::network::TraitCorrelation;
use empiroar_causal_inference::runner::sink::tables;
use empiroar_causal_inference::runner::{
    run_pairwise_mr, CausalRunConfig, DeclineRecording, PairPolicy, PairwiseMrConfig,
    PairwiseMrInputs,
};
use empiroar_causal_inference::{
    AlleleHarmonizer, CausalError, InstrumentAllowlist, PairwiseMrSummary,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunId};
use empiroar_storage::{LocalStorageBackend, WriteMode};
use empiroar_sumstats::{
    Allele, AllelePair, EffectOrientation, GwasParquetSumstatSource, SumstatError, SumstatRow,
    SumstatSource, TestType, VariantFilter, VariantPValue,
};
use ndarray::{Array1, Array2};
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

/// A source over an in-memory row list that counts how often each read path was used.
///
/// The counters are the point. "The screen is consulted before the outcome load" is a
/// statement about call *order*, and the only way to make it executable rather than
/// aspirational is to observe that the load did not happen.
struct CountingSource {
    trait_id: String,
    rows: Vec<SumstatRow>,
    loads: AtomicUsize,
    scans: AtomicUsize,
}

impl CountingSource {
    fn new(trait_id: &str, rows: Vec<SumstatRow>) -> Self {
        CountingSource {
            trait_id: trait_id.to_string(),
            rows,
            loads: AtomicUsize::new(0),
            scans: AtomicUsize::new(0),
        }
    }

    fn loads(&self) -> usize {
        self.loads.load(Ordering::Relaxed)
    }

    fn scans(&self) -> usize {
        self.scans.load(Ordering::Relaxed)
    }
}

impl SumstatSource for CountingSource {
    fn trait_id(&self) -> &str {
        &self.trait_id
    }

    fn load(&self, filter: &VariantFilter) -> Result<Vec<SumstatRow>, SumstatError> {
        self.loads.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .rows
            .iter()
            .filter(|row| filter.admits(&row.variant_id, &row.chrom, row.position, row.p_value))
            .cloned()
            .collect())
    }

    fn scan(&self, filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError> {
        self.scans.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .rows
            .iter()
            .filter(|row| filter.admits(&row.variant_id, &row.chrom, row.position, row.p_value))
            .map(|row| VariantPValue {
                variant_id: row.variant_id.clone(),
                chrom: row.chrom.clone(),
                position: row.position,
                p_value: row.p_value,
                effect_size: None,
            })
            .collect())
    }
}

/// Aligns by variant id onto the exposure's effect allele.
///
/// Enough of a harmonizer to exercise every branch the runner cares about — kept,
/// flipped, missing, unalignable — without being the production
/// [`AlleleHarmonizer`]. Deliberately not clever: no palindrome resolution, no strand
/// inference, because the runner does not care how alignment was decided, only that
/// what it returns is positionally consistent.
///
/// Kept alongside the real harmonizer rather than replaced by it, because these
/// tests need to *choose* what alignment does: setting an `allele_flipped` flag or an
/// unalignable pair by hand is how the runner's handling of each is asserted, and
/// arranging for `AlleleHarmonizer` to produce one would make each test a test of the
/// harmonizer's decision rules instead.
struct IdMatchHarmonizer;

impl InstrumentHarmonizer for IdMatchHarmonizer {
    fn harmonize(
        &self,
        unit: &ExposureWorkUnit,
        outcome_id: Arc<str>,
        outcome: Vec<SumstatRow>,
    ) -> Result<HarmonizedPair, CausalError> {
        let by_id: HashMap<Arc<str>, SumstatRow> = outcome
            .into_iter()
            .map(|row| (row.variant_id.clone(), row))
            .collect();

        let mut variants = Vec::new();
        let mut alignments = Vec::new();
        let mut dropped = Vec::new();
        let mut beta_exposure = Vec::new();
        let mut se_exposure = Vec::new();
        let mut n_exposure = Vec::new();
        let mut beta_outcome = Vec::new();
        let mut se_outcome = Vec::new();
        let mut n_outcome = Vec::new();

        for candidate in unit.candidates() {
            let Some(row) = by_id.get(&candidate.variant_id) else {
                dropped.push((
                    candidate.variant_id.clone(),
                    ExclusionReason::MissingInOutcome,
                ));
                continue;
            };
            let same = row.alleles.effect() == candidate.alleles.effect()
                && row.alleles.other() == candidate.alleles.other();
            let swapped = row.alleles.effect() == candidate.alleles.other()
                && row.alleles.other() == candidate.alleles.effect();
            let aligned = if same {
                row.clone()
            } else if swapped {
                row.swapped_effect_allele()
            } else {
                dropped.push((
                    candidate.variant_id.clone(),
                    ExclusionReason::HarmonizationFailed {
                        cause: format!(
                            "effect allele {} matches neither {} nor {}",
                            candidate.alleles.effect().as_str(),
                            row.alleles.effect().as_str(),
                            row.alleles.other().as_str()
                        ),
                    },
                ));
                continue;
            };

            variants.push(candidate.variant_id.clone());
            beta_exposure.push(candidate.beta);
            se_exposure.push(candidate.se);
            n_exposure.push(candidate.n_samples as f64);
            beta_outcome.push(aligned.beta);
            se_outcome.push(aligned.se);
            n_outcome.push(aligned.n_samples as f64);
            alignments.push(InstrumentAlignment {
                effect_allele: Arc::from(candidate.alleles.effect().as_str()),
                other_allele: Arc::from(candidate.alleles.other().as_str()),
                allele_flipped: swapped,
                chrom: candidate.chrom.clone(),
                position: candidate.position,
                eaf_exposure: candidate.eaf,
                p_value_exposure: candidate.p_value,
                eaf_outcome: aligned.eaf,
                p_value_outcome: aligned.p_value,
            });
        }

        let j = variants.len();
        let instruments = HarmonizedInstruments::new(
            variants,
            vec![unit.exposure_id().clone()],
            outcome_id,
            ExposureAssociations::new(
                Array2::from_shape_vec((j, 1), beta_exposure).expect("shape"),
                Array2::from_shape_vec((j, 1), se_exposure).expect("shape"),
                Array2::from_shape_vec((j, 1), n_exposure).expect("shape"),
            )?,
            OutcomeAssociations::new(
                Array1::from_vec(beta_outcome),
                Array1::from_vec(se_outcome),
                Array1::from_vec(n_outcome),
            )?,
        )?;
        HarmonizedPair::new(instruments, alignments, dropped)
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn row(variant_id: &str, position: u32, beta: f64, effect: &str, other: &str) -> SumstatRow {
    SumstatRow {
        variant_id: Arc::from(variant_id),
        chrom: Arc::from("1"),
        position,
        alleles: AllelePair::new(Allele::new(effect), Allele::new(other)),
        effect_orientation: Some(EffectOrientation::Alt),
        beta,
        se: 0.02,
        p_value: 1e-12,
        eaf: Some(0.3),
        n_samples: 10_000,
        n_cases: None,
        n_controls: None,
        test_type: TestType::LinearRegression,
    }
}

/// `n_traits` sources over a shared three-variant panel, with a per-trait effect size
/// so no two traits produce an identical estimate.
fn panel(n_traits: usize) -> Vec<Arc<CountingSource>> {
    (0..n_traits)
        .map(|index| {
            let scale = 1.0 + index as f64;
            Arc::new(CountingSource::new(
                &format!("trait{index}"),
                vec![
                    row("1:100:A:G", 100, 0.10 * scale, "A", "G"),
                    row("1:200:A:G", 200, 0.20 * scale, "A", "G"),
                    row("1:300:C:T", 300, 0.15 * scale, "C", "T"),
                ],
            ))
        })
        .collect()
}

fn as_sources(sources: &[Arc<CountingSource>]) -> Vec<Arc<dyn SumstatSource>> {
    sources
        .iter()
        .map(|source| source.clone() as Arc<dyn SumstatSource>)
        .collect()
}

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        Fixture {
            dir: TempDir::new().expect("tempdir"),
        }
    }

    fn output(&self) -> String {
        self.dir.path().join("out").to_string_lossy().to_string()
    }

    fn staging(&self) -> String {
        self.dir
            .path()
            .join("staging")
            .to_string_lossy()
            .to_string()
    }

    /// The plumbing half: where output lands, how it stages, which run id.
    fn run_config(&self) -> CausalRunConfig {
        CausalRunConfig {
            output_path: self.output(),
            staging_dir: Some(self.staging()),
            annotations: RunAnnotations {
                run_id: Some(RunId::parse("test-run").unwrap()),
                ..RunAnnotations::default()
            },
            write_mode: WriteMode::Overwrite,
            num_threads: 2,
            ..CausalRunConfig::default()
        }
    }

    /// The stage half: methods, policy, thresholds.
    fn config(&self) -> PairwiseMrConfig {
        PairwiseMrConfig {
            methods: vec!["ivw_fe".to_string()],
            // The panel's p-values are 1e-12, so the conventional line admits every
            // variant and the discovery step is not what any of these tests is about.
            instrument_p_threshold: 5e-8,
            ..PairwiseMrConfig::default()
        }
    }

    /// Final parquet files under one table root, which is what a reader would see.
    fn final_files(&self, table: &str) -> Vec<PathBuf> {
        let mut found = Vec::new();
        collect_parquet(&PathBuf::from(self.output()).join(table), &mut found);
        found.sort();
        found
    }

    /// The `outcome_id` Hive partition values a table actually holds, sorted.
    ///
    /// Read off the directory names rather than the file contents, because the
    /// partition value is what a reader prunes on and it is the thing a policy
    /// changes: an outcome with no pairs must have no directory at all, not an
    /// empty one.
    fn outcome_partitions(&self, table: &str) -> Vec<String> {
        let mut values: Vec<String> = self
            .final_files(table)
            .iter()
            .filter_map(|path| {
                path.parent()?
                    .file_name()?
                    .to_string_lossy()
                    .strip_prefix("outcome_id=")
                    .map(str::to_string)
            })
            .collect();
        values.sort();
        values.dedup();
        values
    }

    fn metadata(&self) -> serde_json::Value {
        self.metadata_for("test-run")
    }

    /// [`Fixture::metadata`] for a run id other than the fixture's pinned one,
    /// which is what a second run's sidecar is read back through.
    fn metadata_for(&self, run_id: &str) -> serde_json::Value {
        let path = PathBuf::from(self.output())
            .join("metadata")
            .join(format!("causal_pairwise_mr__{run_id}.jsonl"));
        let content = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("sidecar for {run_id}: {err}"));
        assert_eq!(content.lines().count(), 1, "one line per sidecar");
        serde_json::from_str(content.trim()).expect("parseable sidecar")
    }

    /// The parquet leaves of one outcome partition of one table, sorted, which is
    /// what a reader pointed at that partition would union.
    fn partition_leaves(&self, table: &str, outcome: &str) -> Vec<PathBuf> {
        let dir = PathBuf::from(self.output())
            .join(table)
            .join(format!("outcome_id={outcome}"));
        let mut found = Vec::new();
        collect_parquet(&dir, &mut found);
        found.sort();
        found
    }
}

fn collect_parquet(root: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_parquet(&path, found);
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            found.push(path);
        }
    }
}

/// One correlation matrix over the panel, off-diagonal `value`, so the screen has a
/// statistic to read and a test can put it on either side of a floor.
fn correlation_over(sources: &[Arc<CountingSource>], value: f64) -> TraitCorrelation {
    let n = sources.len();
    let mut p = Array2::from_elem((n, n), value);
    for i in 0..n {
        p[[i, i]] = 1.0;
    }
    TraitCorrelation::new(
        sources
            .iter()
            .map(|source| Arc::from(source.trait_id()))
            .collect(),
        p,
    )
    .expect("a valid correlation matrix")
}

fn run(
    fixture: &Fixture,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
    correlation: Option<&TraitCorrelation>,
) -> Result<PairwiseMrSummary, CausalError> {
    run_with(&fixture.run_config(), config, sources, correlation)
}

/// [`run`] with an explicit run config, for the tests that vary the plumbing half.
fn run_with(
    run_config: &CausalRunConfig,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
    correlation: Option<&TraitCorrelation>,
) -> Result<PairwiseMrSummary, CausalError> {
    run_with_harmonizer(run_config, config, sources, correlation, &IdMatchHarmonizer)
}

/// [`run_with`] against a chosen harmonizer.
///
/// Most tests here want [`IdMatchHarmonizer`], whose whole point is to make the
/// *runner's* behaviour observable without alignment in the way. The end-to-end test
/// wants the real [`AlleleHarmonizer`], because there the alignment is the subject.
fn run_with_harmonizer(
    run_config: &CausalRunConfig,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
    correlation: Option<&TraitCorrelation>,
    harmonizer: &dyn InstrumentHarmonizer,
) -> Result<PairwiseMrSummary, CausalError> {
    run_full(run_config, config, sources, correlation, harmonizer, None)
}

/// [`run_with`] with an instrument allowlist, for the tests whose subject is which
/// candidates survive the scan.
fn run_with_allowlist(
    fixture: &Fixture,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
    allowlist: &InstrumentAllowlist,
) -> Result<PairwiseMrSummary, CausalError> {
    run_full(
        &fixture.run_config(),
        config,
        sources,
        None,
        &IdMatchHarmonizer,
        Some(allowlist),
    )
}

/// The one construction site for [`PairwiseMrInputs`] in this file, so a new field on
/// it is one edit here rather than one per helper.
fn run_full(
    run_config: &CausalRunConfig,
    config: &PairwiseMrConfig,
    sources: &[Arc<dyn SumstatSource>],
    correlation: Option<&TraitCorrelation>,
    harmonizer: &dyn InstrumentHarmonizer,
    instrument_allowlist: Option<&InstrumentAllowlist>,
) -> Result<PairwiseMrSummary, CausalError> {
    let selectors = SelectorChain::keep_all();
    let ld = IdentityLdSource;
    let inputs = PairwiseMrInputs {
        sources,
        ld: &ld,
        harmonizer,
        selectors: &selectors,
        pair_selector: None,
        trait_correlation: correlation,
        instrument_allowlist,
    };
    run_pairwise_mr(run_config, config, || Ok::<_, CausalError>(inputs))
}

// ---------------------------------------------------------------------------
// Reading the written parquet back
// ---------------------------------------------------------------------------

/// The estimate columns these tests assert on.
///
/// A narrow view rather than a full `MrResult` reconstruction: the schema alignment
/// between the record type and its Arrow batch is already pinned by
/// `verify_schema_alignment` in the results module's own tests, so re-deriving it here
/// would test that twice and the run's behaviour once.
struct EstimateRowView {
    analysis_type: String,
    beta: Option<f64>,
    error_kind: Option<String>,
    error_details: Option<String>,
}

struct InstrumentRowView {
    exposure_id: String,
    variant_id: String,
    allele_flipped: bool,
    beta_outcome: Option<f64>,
    f_statistic: Option<f64>,
    selected: bool,
    exclusion_reason: Option<String>,
}

fn read_estimate_rows(fixture: &Fixture) -> Vec<EstimateRowView> {
    let mut rows = Vec::new();
    for path in fixture.final_files(tables::MR_RESULTS) {
        for batch in read_batches(&path) {
            let analysis_type = string_column(&batch, "analysis_type");
            let beta = f64_column(&batch, "beta");
            let error_kind = string_column(&batch, "error_kind");
            let error_details = string_column(&batch, "error_details");
            for index in 0..batch.num_rows() {
                rows.push(EstimateRowView {
                    analysis_type: analysis_type[index].clone().unwrap_or_default(),
                    beta: beta[index],
                    error_kind: error_kind[index].clone(),
                    error_details: error_details[index].clone(),
                });
            }
        }
    }
    rows
}

fn read_instrument_rows(fixture: &Fixture) -> Vec<InstrumentRowView> {
    let mut rows = Vec::new();
    for path in fixture.final_files(tables::MR_INSTRUMENTS) {
        for batch in read_batches(&path) {
            let exposure_id = string_column(&batch, "exposure_id");
            let variant_id = string_column(&batch, "variant_id");
            let allele_flipped = bool_column(&batch, "allele_flipped");
            let beta_outcome = f64_column(&batch, "beta_outcome");
            let f_statistic = f64_column(&batch, "f_statistic");
            let selected = bool_column(&batch, "selected");
            let exclusion_reason = string_column(&batch, "exclusion_reason");
            for index in 0..batch.num_rows() {
                rows.push(InstrumentRowView {
                    exposure_id: exposure_id[index].clone().unwrap_or_default(),
                    variant_id: variant_id[index].clone().unwrap_or_default(),
                    allele_flipped: allele_flipped[index].unwrap_or(false),
                    beta_outcome: beta_outcome[index],
                    f_statistic: f_statistic[index],
                    selected: selected[index].unwrap_or(false),
                    exclusion_reason: exclusion_reason[index].clone(),
                });
            }
        }
    }
    rows
}

fn read_batches(path: &Path) -> Vec<arrow::record_batch::RecordBatch> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = std::fs::File::open(path).expect("readable parquet");
    ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet metadata")
        .build()
        .expect("record batch reader")
        .map(|batch| batch.expect("readable batch"))
        .collect()
}

fn string_column(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
    use arrow::array::{Array, AsArray};
    let column = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name} is present"));
    let values = column.as_string::<i32>();
    (0..column.len())
        .map(|index| {
            if values.is_null(index) {
                None
            } else {
                Some(values.value(index).to_string())
            }
        })
        .collect()
}

fn f64_column(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<f64>> {
    use arrow::array::{Array, AsArray};
    let column = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name} is present"));
    let values = column.as_primitive::<arrow::datatypes::Float64Type>();
    (0..column.len())
        .map(|index| {
            if values.is_null(index) {
                None
            } else {
                Some(values.value(index))
            }
        })
        .collect()
}

fn bool_column(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<bool>> {
    use arrow::array::{Array, AsArray};
    let column = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name} is present"));
    let values = column.as_boolean();
    (0..column.len())
        .map(|index| {
            if values.is_null(index) {
                None
            } else {
                Some(values.value(index))
            }
        })
        .collect()
}

// Stage files are included, not submodules, so this binary's test paths stay
// `causal_runner::<test>`. Included files share this module in both
// directions. They live under causal_runner/ because Cargo auto-discovers
// every tests/*.rs as its own integration binary, and that binary cannot see
// the helpers defined here.
include!("causal_runner/pair_policy.rs");
include!("causal_runner/write_mode.rs");
include!("causal_runner/gwas_parquet.rs");
