//! Meta-analysis-specific metadata payload.
//!
//! The `analysis_specific` block of a meta run sidecar. Captures inputs
//! (cohorts), pipeline configuration (aggregator, min_cohorts), and aggregate
//! counters of what was emitted. [`MetaRunContext`] turns a run outcome into
//! the report a [`empiroar_runtime::run_metadata::RunSession`] writes.

use empiroar_runtime::run_metadata::RunReport;
use serde::{Deserialize, Serialize};

use crate::meta::aggregator::MetaMethodDescriptor;
use crate::meta::sink::MetaRunOutcome;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaAnalysisMetadata {
    /// Cohorts (sample_set_id values) that contributed to the meta run.
    pub cohorts: Vec<String>,
    /// Aggregator strategy id (see [`crate::meta::result_record::META_METHOD_IVW_FE`]).
    pub aggregator: String,
    /// Minimum number of contributing cohorts required to emit a variant.
    /// The minimum is 1. The default remains 2, so a run that omits the flag
    /// still skips a variant present in only one cohort.
    pub min_cohorts: usize,
    /// Whether the run required all cohorts to contribute to every emitted variant.
    pub require_all_cohorts: bool,
    /// Total meta result rows written.
    pub n_meta_records: u64,
    /// Variants for which fewer than `min_cohorts` cohorts contributed; these
    /// were filtered out and not written to the meta output.
    pub n_variants_skipped_min_cohorts: u64,
    /// Variants for which the aggregator returned no usable estimate (all
    /// contributions had non-finite beta/SE after upstream filtering).
    pub n_variants_dropped_bad_se: u64,
    /// Duplicate per-cohort contributions dropped before pooling (a variant
    /// that repeated a `cohort_idx`, e.g. replay against a non-compacted GWAS
    /// tree). Zero for a normal single-run / compacted replay.
    #[serde(default)]
    pub n_dropped_duplicate_cohort: u64,
    /// Subset of `n_dropped_duplicate_cohort` where the dropped row's `beta`/`se`
    /// differed from the retained row for the same cohort. Nonzero indicates
    /// output-directory reuse across differing GWAS runs (legacy `append-naive`
    /// output). The duplicate with the smallest standard error, then the
    /// smallest beta, survives.
    #[serde(default)]
    pub n_duplicate_cohort_divergent: u64,
    /// Per-cohort rows that carried a finite effect estimate but no usable
    /// standard error (dominant case: all-zero-cell Fisher-exact 2x2), so they
    /// could not enter the pool. Counted at the pivot before aggregation.
    #[serde(default)]
    pub n_dropped_no_usable_se: u64,
    /// Fisher-exact rows with a non-degenerate 2x2 whose odds ratio saturated
    /// to 0 or infinity (`beta = ln(OR)` non-finite), so they carried real
    /// rare-variant signal but could not enter a log-OR pool. Counted at the
    /// pivot so the saturated-OR class is observable rather than conflated with
    /// effect-less rows.
    #[serde(default)]
    pub n_dropped_saturated_fisher_exact: u64,
    /// Per-cohort rows whose emitted headline is null (the kind describes the
    /// terminal test, or the in-memory p is non-finite). Not instruments.
    /// Counted at the pivot so a finite score beta on a failed row is not
    /// reported as a missing effect.
    #[serde(default)]
    pub n_dropped_null_headline: u64,
    /// Rows where heterogeneity metrics were fully computed (`n_studies >= 2`
    /// and all intermediate values were finite).
    pub n_heterogeneity_computed: u64,
    /// Rows where heterogeneity is undefined because fewer than two cohorts
    /// contributed a usable estimate.
    pub n_heterogeneity_undefined_low_k: u64,
    /// Rows where heterogeneity was undefined due to invalid numeric
    /// intermediates during computation.
    pub n_heterogeneity_undefined_invalid_numeric: u64,
    /// Wall-clock seconds the meta worker spent doing actual work between
    /// successive `recv` calls. Strictly less than `duration_seconds`; the
    /// gap is `recv_idle` (worker waiting for the next GWAS block).
    /// Reported when the worker captured a final summary at thread join.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub worker_active_seconds: Option<f64>,
    /// Wall-clock seconds between the final GWAS block being handed off and
    /// the meta worker exiting. Captures any remaining flush/aggregate/store
    /// work that ran after the GWAS run completed.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub post_gwas_drain_seconds: Option<f64>,
    /// Wall-clock seconds the worker spent blocked in `recv()` waiting for
    /// the next GWAS/meta lifecycle message.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub worker_recv_idle_seconds: Option<f64>,
    /// Wall-clock seconds the GWAS-side observer spent blocked in `send()` due
    /// to bounded-channel backpressure. Sustained non-zero values mean the
    /// meta worker could not keep up with GWAS emission and throttled it.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub worker_send_blocked_seconds: Option<f64>,
    /// Wall-clock seconds from worker-thread start to first non-empty results
    /// batch. Captures queue/startup delay before useful meta work begins.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub startup_to_first_results_seconds: Option<f64>,
    /// Wall-clock seconds from worker-thread start to worker exit. This is the
    /// full meta lifecycle residency, including startup delay, recv idle,
    /// active work, and post-GWAS drain.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub lifecycle_total_seconds: Option<f64>,
    /// Human-readable detail when the run failed (envelope
    /// `status = failed`). A discover failure that returns before a worker
    /// outcome writes the same field.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub error_message: Option<String>,
    /// Which Firth standard error the run pooled. Absent on a document
    /// written before the field existed. Readers fill `lrt_recomputed` so the
    /// document opens. That fill is not a record of the width a historical
    /// pool used. Replay always writes `lrt_recomputed` and does not read
    /// the GWAS sidecar token.
    #[serde(default)]
    pub firth_se_policy: FirthSeRunPolicy,
    /// Per cohort, which source supplied the Firth SE: `chi_square` when
    /// every recoverable file has that column, `p_value` when every
    /// recoverable file has `p_value` and at least one lacks `chi_square`,
    /// `mixed` when recoverable files split the two columns. Replay does not
    /// write `certified_lrt` or `stored_wald`: it does not read the GWAS
    /// sidecar, and every cohort recomputes. A cohort with no recoverable
    /// column is omitted. Empty for an inline run and for a document written
    /// before the field existed.
    #[serde(default)]
    pub firth_se_sources: Vec<CohortFirthSeSource>,
    /// Firth rows whose pooling SE was `|beta| / sqrt(chi_square)`.
    #[serde(default)]
    pub n_firth_se_recomputed: u64,
    /// Firth rows kept on a finite positive stored SE because chi-square was
    /// at or below the floor, or because the LRT inversion was not a positive
    /// finite width.
    #[serde(default)]
    pub n_firth_se_wald_fallback: u64,
    /// Firth rows pooled on a stored curvature width. Always 0 for a new run;
    /// kept so older documents that carry a count still parse.
    #[serde(default)]
    pub n_firth_se_stored_wald: u64,
    /// Firth rows dropped because no usable SE remained under their policy.
    #[serde(default)]
    pub n_firth_se_dropped: u64,
    /// Per-cohort minimum cell count required to enter the pool. `0` admits
    /// every row. Absent means the current default, `5`.
    #[serde(default = "default_min_cohort_mcc")]
    pub min_cohort_mcc: u32,
    /// Rows whose `min_cell_count` was below [`Self::min_cohort_mcc`].
    #[serde(default)]
    pub n_excluded_low_mcc: u64,
    /// Fisher's exact rows dropped because the p-arm had no usable SE.
    /// Also counted in [`Self::n_dropped_no_usable_se`].
    #[serde(default)]
    pub n_dropped_fisher_se_from_p: u64,
    /// Minimum `min_cell_count` for an otherwise poolable row. `0` admits
    /// every non-negative count. Absent means this gate was off.
    #[serde(default)]
    pub min_mcc: u32,
    /// Minimum minor allele count for an otherwise poolable row. `0` admits
    /// every count. Absent means the gate was off.
    #[serde(default)]
    pub min_mac: u32,
    /// Otherwise-poolable rows dropped because `min_cell_count` was below
    /// [`Self::min_mcc`]. The first failed predicate wins.
    #[serde(default)]
    pub n_dropped_min_mcc: u64,
    /// Otherwise-poolable rows dropped because minor allele count was below
    /// [`Self::min_mac`]. Counted only when MCC admitted the row.
    #[serde(default)]
    pub n_dropped_min_mac: u64,
    /// Regression types that may enter the pool, comma-joined in enum order.
    /// Absent means every type, including Fisher's exact and `None`: that is
    /// the pool a document written before this field existed actually ran.
    #[serde(default = "default_regression_types")]
    pub regression_types: String,
    /// Rows excluded because `regression_type` was outside
    /// [`Self::regression_types`]. A Fisher's exact standard-error arm is not
    /// also counted.
    #[serde(default)]
    pub n_dropped_regression_type: u64,
    /// Rows with a null or empty `effect_allele` that every other per-row
    /// gate admitted: headline, cell counts, MAC, regression type, beta,
    /// saturated Fisher's exact, and standard error. Not a contribution. A
    /// row an earlier gate drops is counted there instead.
    #[serde(default)]
    pub n_dropped_no_allele: u64,
    /// Admitted contributions whose `effect_allele` differed from the
    /// variant's reference, the allele of its lowest-`cohort_idx`
    /// contributor. Dropped from that variant's pool, which lowers
    /// `n_studies`; beta is not flipped. Counted before the duplicate-cohort
    /// collapse.
    #[serde(default)]
    pub n_allele_mismatch: u64,
    /// Operator warnings for this run. A replay that kept `--cohorts` ids
    /// with no GWAS partition writes up to two entries: ids absent from the
    /// output, then ids with no parquet, worded by the listing (a selection
    /// miss on the Hive walk, Hive directories without a leaf parquet on the
    /// unfiltered list). Absent on a document written before the field
    /// existed, and omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Per phenotype the run pooled, how many of [`Self::cohorts`]
    /// contributed and which did not. Empty for a run that pooled nothing,
    /// and absent on a document written before the field existed.
    #[serde(default)]
    pub per_phenotype: Vec<PhenotypeCohorts>,
}

impl MetaAnalysisMetadata {
    /// End-of-run block: what was written, then each non-zero reason a
    /// variant or a cohort row did not pool. `n_dropped_fisher_se_from_p` and
    /// `n_firth_se_dropped` are subsets of `n_dropped_no_usable_se`, which is
    /// listed, so they are not.
    pub(crate) fn summary_lines(&self) -> Vec<String> {
        use crate::log_format::join_nonzero;
        let mut written = format!("  {} variants written", self.n_meta_records);
        if let Some(variants) = join_nonzero([
            ("skipped min_cohorts", self.n_variants_skipped_min_cohorts),
            ("dropped bad_se", self.n_variants_dropped_bad_se),
        ]) {
            written.push_str(&format!("; {variants}"));
        }
        let mut lines = vec!["Meta-analysis run summary:".to_string(), written];
        if let Some(rows) = join_nonzero([
            ("min_cohort_mcc", self.n_excluded_low_mcc),
            ("min_mcc", self.n_dropped_min_mcc),
            ("min_mac", self.n_dropped_min_mac),
            ("regression_type", self.n_dropped_regression_type),
            ("null_headline", self.n_dropped_null_headline),
            ("no_usable_se", self.n_dropped_no_usable_se),
            (
                "saturated_fisher_exact",
                self.n_dropped_saturated_fisher_exact,
            ),
            ("no_allele", self.n_dropped_no_allele),
            ("allele_mismatch", self.n_allele_mismatch),
            ("duplicate_cohort", self.n_dropped_duplicate_cohort),
        ]) {
            lines.push(format!("  cohort rows not pooled: {rows}"));
        }
        lines
    }
}

/// One phenotype's cohort coverage. A cohort contributed when at least one
/// of its rows passed the per-row gates for a variant of this phenotype,
/// before the minimum-cohort gate, so a phenotype whose variants were all
/// below `min_cohorts` is still listed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhenotypeCohorts {
    pub phenotype_id: String,
    pub n_cohorts_contributing: u32,
    /// Entries of `cohorts` that contributed no row, in `cohorts` order.
    pub cohorts_missing: Vec<String>,
}

fn default_regression_types() -> String {
    crate::meta::RegressionAllowlist::ALL.as_csv()
}

fn default_min_cohort_mcc() -> u32 {
    5
}

/// Which Firth standard error a meta run pooled, as the sidecar
/// `firth_se_policy`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirthSeRunPolicy {
    /// `|beta| / sqrt(chi_square)` when recoverable: a new inline run, and
    /// every replay. An empty source list is this value. A row that cannot
    /// recover chi-square keeps a finite positive stored SE
    /// (`n_firth_se_wald_fallback`) and is `n_firth_se_dropped` only when
    /// that stored width is also missing.
    #[default]
    LrtRecomputed,
    /// A historical replay that pooled the stored curvature SE. Never
    /// written by a new run; still read so an older document opens.
    StoredWald,
    /// A historical replay that mixed stored-curvature cohorts with LRT
    /// cohorts. Never written by a new run; still read so an older document
    /// opens.
    PerCohort,
}

/// Which recoverable source one cohort used for its Firth standard errors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CohortFirthSeSource {
    pub cohort: String,
    /// `chi_square`, `p_value`, or `mixed` on a new replay. `p_value` means
    /// every recoverable file has that column and at least one lacks
    /// `chi_square`. `mixed` means recoverable files split the two columns.
    /// Historical documents may still carry `certified_lrt` or `stored_wald`;
    /// replay does not write those labels.
    pub source: String,
}

/// The run's Firth SE policy and, on replay, each cohort's source. One value
/// so the recorded policy cannot disagree with the recorded sources.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FirthSeProvenance {
    pub policy: FirthSeRunPolicy,
    pub sources: Vec<CohortFirthSeSource>,
}

impl FirthSeProvenance {
    /// A new inline run recomputes the LRT width and records no sources.
    pub(crate) fn inline() -> Self {
        Self {
            policy: FirthSeRunPolicy::LrtRecomputed,
            sources: Vec::new(),
        }
    }

    /// Replay recomputes the LRT width for every cohort. `sources` names
    /// each cohort's recovery column.
    pub(crate) fn lrt_recomputed(sources: Vec<CohortFirthSeSource>) -> Self {
        Self {
            policy: FirthSeRunPolicy::LrtRecomputed,
            sources,
        }
    }
}

/// Meta configuration echoed in every meta sidecar, ok or failed.
#[derive(Debug, Clone)]
pub struct MetaRunContext {
    pub method: MetaMethodDescriptor,
    /// Resolved cohorts once the input is open; the requested ones before.
    pub cohorts: Vec<String>,
    pub min_cohorts: usize,
    pub require_all_cohorts: bool,
    /// Firth SE policy and per-cohort sources. A new inline run recomputes
    /// the LRT width and records no sources; replay records both at discover.
    pub firth_se: FirthSeProvenance,
    /// Per-cohort minimum cell count. `0` admits every row.
    pub min_cohort_mcc: u32,
    /// Minimum `min_cell_count` for an otherwise poolable row. `0` admits
    /// every non-negative count.
    pub min_mcc: u32,
    /// Minimum minor allele count for an otherwise poolable row. `0` disables
    /// the gate.
    pub min_mac: u32,
    /// Regression types that may enter the pool, comma-joined in enum order.
    pub regression_types: String,
    /// Warnings recorded on the sidecar. Empty omits the field.
    pub warnings: Vec<String>,
}

impl MetaRunContext {
    /// Terminal report for a run that reached an outcome. A worker that
    /// failed yields `status = failed` with its counters and error message.
    pub fn report(self, outcome: MetaRunOutcome) -> RunReport<MetaAnalysisMetadata> {
        let failed = outcome.error_message.is_some();
        let payload = self.payload(outcome);
        let lines = payload.summary_lines();
        let report = if failed {
            RunReport::failed(payload)
        } else {
            RunReport::ok(payload)
        };
        report.with_summary_lines(lines)
    }

    /// Payload with zero counters: a run that failed before it reached an
    /// outcome, or one that had no GWAS work to pool.
    pub fn without_results(self) -> MetaAnalysisMetadata {
        self.payload(MetaRunOutcome::default())
    }

    pub(crate) fn payload(self, outcome: MetaRunOutcome) -> MetaAnalysisMetadata {
        let MetaRunOutcome {
            counters,
            durations,
            error_message,
        } = outcome;
        let durations = durations.as_ref();
        let per_phenotype = counters.cohort_coverage.per_phenotype(&self.cohorts);
        MetaAnalysisMetadata {
            cohorts: self.cohorts,
            aggregator: self.method.method_id.to_string(),
            min_cohorts: self.min_cohorts,
            require_all_cohorts: self.require_all_cohorts,
            n_meta_records: counters.n_meta_records,
            n_variants_skipped_min_cohorts: counters.n_skipped_min_cohorts,
            n_variants_dropped_bad_se: counters.n_dropped_bad_se,
            n_dropped_duplicate_cohort: counters.n_dropped_duplicate_cohort,
            n_duplicate_cohort_divergent: counters.n_duplicate_cohort_divergent,
            n_dropped_no_usable_se: counters.n_dropped_no_usable_se,
            n_dropped_saturated_fisher_exact: counters.n_dropped_saturated_fisher_exact,
            n_dropped_null_headline: counters.n_dropped_null_headline,
            n_heterogeneity_computed: counters.n_heterogeneity_computed,
            n_heterogeneity_undefined_low_k: counters.n_heterogeneity_undefined_low_k,
            n_heterogeneity_undefined_invalid_numeric: counters
                .n_heterogeneity_undefined_invalid_numeric,
            worker_active_seconds: durations.map(|d| d.worker_active_seconds()),
            post_gwas_drain_seconds: durations.and_then(|d| d.post_gwas_drain_seconds()),
            worker_recv_idle_seconds: durations.map(|d| d.recv_idle_seconds()),
            worker_send_blocked_seconds: durations.map(|d| d.send_blocked_seconds()),
            startup_to_first_results_seconds: durations
                .and_then(|d| d.startup_to_first_results_seconds()),
            lifecycle_total_seconds: durations.and_then(|d| d.lifecycle_total_seconds()),
            error_message,
            firth_se_policy: self.firth_se.policy,
            firth_se_sources: self.firth_se.sources,
            n_firth_se_recomputed: counters.n_firth_se_recomputed,
            n_firth_se_wald_fallback: counters.n_firth_se_wald_fallback,
            n_firth_se_stored_wald: 0,
            n_firth_se_dropped: counters.n_firth_se_dropped,
            min_cohort_mcc: self.min_cohort_mcc,
            n_excluded_low_mcc: counters.n_excluded_low_mcc,
            n_dropped_fisher_se_from_p: counters.n_dropped_fisher_se_from_p,
            min_mcc: self.min_mcc,
            min_mac: self.min_mac,
            n_dropped_min_mcc: counters.n_dropped_min_mcc,
            n_dropped_min_mac: counters.n_dropped_min_mac,
            regression_types: self.regression_types,
            n_dropped_regression_type: counters.n_dropped_regression_type,
            n_dropped_no_allele: counters.n_dropped_no_allele,
            n_allele_mismatch: counters.n_allele_mismatch,
            warnings: self.warnings,
            per_phenotype,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use empiroar_runtime::run_metadata::{read_run_metadata, RunAnnotations, RunId, RunSession};
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};

    use super::*;
    use crate::meta::aggregator::IVW_FE_METHOD_DESCRIPTOR;
    use crate::meta::inline_observer::MetaWorkerDurations;
    use crate::meta::sink::MetaCounters;

    const ROOT: &str = "memory://meta";

    fn context() -> MetaRunContext {
        MetaRunContext {
            method: IVW_FE_METHOD_DESCRIPTOR,
            cohorts: vec!["EUR".to_string(), "AFR".to_string()],
            min_cohorts: 2,
            require_all_cohorts: false,
            firth_se: FirthSeProvenance::default(),
            min_cohort_mcc: 5,
            min_mcc: 0,
            min_mac: 0,
            regression_types: crate::meta::RegressionAllowlist::DEFAULT.as_csv(),
            warnings: Vec::new(),
        }
    }

    fn counters() -> MetaCounters {
        MetaCounters {
            n_meta_records: 1234,
            n_skipped_min_cohorts: 5,
            n_dropped_bad_se: 1,
            n_dropped_duplicate_cohort: 2,
            n_duplicate_cohort_divergent: 1,
            n_dropped_no_usable_se: 7,
            n_dropped_saturated_fisher_exact: 3,
            n_dropped_null_headline: 4,
            n_heterogeneity_computed: 1200,
            n_heterogeneity_undefined_low_k: 30,
            n_heterogeneity_undefined_invalid_numeric: 4,
            n_firth_se_recomputed: 9,
            n_firth_se_wald_fallback: 2,
            n_firth_se_dropped: 1,
            n_excluded_low_mcc: 8,
            n_dropped_fisher_se_from_p: 2,
            n_dropped_min_mcc: 0,
            n_dropped_min_mac: 0,
            n_dropped_regression_type: 0,
            n_unrecognized_regression_type: 0,
            regression_list_admits_none: false,
            n_allele_mismatch: 6,
            n_dropped_no_allele: 11,
            cohort_coverage: Default::default(),
        }
    }

    fn replay_report() -> empiroar_runtime::parameter_report::ParameterReport {
        crate::meta::MetaInvocation::from_config(crate::meta::MetaReportConfig {
            gwas_output: "/gwas".to_string(),
            output: ROOT.to_string(),
            cohorts: Some(vec!["EUR".to_string(), "AFR".to_string()]),
            meta_method: "IVW_FE".to_string(),
            min_cohorts: 2,
            min_cohort_mcc: 5,
            min_mcc: 0,
            min_mac: 0,
            regression_types: crate::meta::RegressionAllowlist::DEFAULT.as_csv(),
            require_all_cohorts: false,
            allow_missing_headline_columns: false,
            compaction_workers: 2,
            target_chromosomes: Vec::new(),
            phenotypes: Vec::new(),
            working_dir: "/tmp/empiroar/meta".to_string(),
            write_mode: "error-if-exists".to_string(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
            num_threads: 1,
            replay_groups_in_flight: 1,
            replay_unresolved_cap: 250_000,
            replay_inflight_gets: 16,
            replay_writer_pool: 1,
        })
        .parameter_report()
        .expect("meta report")
    }

    /// The sidecar a session writes for `report`.
    fn written(report: RunReport<MetaAnalysisMetadata>) -> serde_json::Value {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let annotations = RunAnnotations {
            run_id: Some(RunId::parse("meta-1").unwrap()),
            ..RunAnnotations::default()
        };
        let kind = IVW_FE_METHOD_DESCRIPTOR.run_kind();
        RunSession::start(
            storage.clone(),
            kind,
            annotations,
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(replay_report())
        .run(
            |_| Ok::<_, Box<dyn Error>>(((), report)),
            || context().without_results(),
        )
        .unwrap();
        read_run_metadata(storage.as_ref(), ROOT, kind, "meta-1").unwrap()
    }

    /// Zero reasons are left out, and the two subsets of
    /// `n_dropped_no_usable_se` are not listed beside it.
    #[test]
    fn summary_lines_list_nonzero_reasons_without_the_no_usable_se_subsets() {
        let payload = context().payload(MetaRunOutcome::ok(MetaCounters {
            n_dropped_min_mcc: 12,
            n_dropped_min_mac: 13,
            n_dropped_regression_type: 14,
            ..counters()
        }));
        assert_eq!(
            payload.summary_lines(),
            [
                "Meta-analysis run summary:",
                "  1234 variants written; skipped min_cohorts 5, dropped bad_se 1",
                "  cohort rows not pooled: min_cohort_mcc 8, min_mcc 12, min_mac 13, \
                 regression_type 14, null_headline 4, no_usable_se 7, saturated_fisher_exact 3, \
                 no_allele 11, allele_mismatch 6, duplicate_cohort 2",
            ]
        );
        let empty = context().without_results().summary_lines();
        assert_eq!(
            empty,
            ["Meta-analysis run summary:", "  0 variants written"]
        );
    }

    /// A worker failure is a failed report that still names what it wrote.
    #[test]
    fn a_failed_report_keeps_its_counters_and_status() {
        let json = written(context().report(MetaRunOutcome::failed(
            counters(),
            "worker panicked".to_string(),
        )));
        assert_eq!(json["status"], "failed");
        assert_eq!(
            json["analysis_specific"]["error_message"],
            "worker panicked"
        );
        assert_eq!(json["analysis_specific"]["n_meta_records"], 1234);
    }

    #[test]
    fn report_maps_counters_and_context_into_the_payload() {
        let json = written(context().report(MetaRunOutcome::ok(counters())));
        assert_eq!(json["metadata_schema_version"], 3);
        assert!(json.get("parameter_resolution").is_some());
        assert_ne!(json["parameter_resolution"][0]["name"], "placeholder");
        assert_eq!(json["analysis_type"], "meta_ivw_fe");
        assert_eq!(json["status"], "ok");
        let analysis = &json["analysis_specific"];
        assert_eq!(analysis["cohorts"], serde_json::json!(["EUR", "AFR"]));
        assert_eq!(analysis["aggregator"], IVW_FE_METHOD_DESCRIPTOR.method_id);
        assert_eq!(analysis["min_cohorts"], 2);
        assert_eq!(analysis["require_all_cohorts"], false);
        assert_eq!(analysis["n_meta_records"], 1234);
        assert_eq!(analysis["n_variants_skipped_min_cohorts"], 5);
        assert_eq!(analysis["n_variants_dropped_bad_se"], 1);
        assert_eq!(analysis["n_dropped_duplicate_cohort"], 2);
        assert_eq!(analysis["n_duplicate_cohort_divergent"], 1);
        assert_eq!(analysis["n_dropped_no_usable_se"], 7);
        assert_eq!(analysis["n_dropped_saturated_fisher_exact"], 3);
        assert_eq!(analysis["n_dropped_null_headline"], 4);
        assert_eq!(analysis["firth_se_policy"], "lrt_recomputed");
        assert_eq!(analysis["firth_se_sources"], serde_json::json!([]));
        assert_eq!(analysis["n_firth_se_recomputed"], 9);
        assert_eq!(analysis["n_firth_se_wald_fallback"], 2);
        assert_eq!(analysis["n_firth_se_stored_wald"], 0);
        assert_eq!(analysis["n_firth_se_dropped"], 1);
        assert!(analysis.get("fisher_se_policy").is_none());
        assert_eq!(analysis["min_cohort_mcc"], 5);
        assert_eq!(analysis["n_excluded_low_mcc"], 8);
        assert_eq!(analysis["n_dropped_fisher_se_from_p"], 2);
        assert_eq!(analysis["min_mcc"], 0);
        assert_eq!(analysis["min_mac"], 0);
        assert_eq!(analysis["n_dropped_min_mcc"], 0);
        assert_eq!(analysis["n_dropped_min_mac"], 0);
        assert_eq!(
            analysis["regression_types"],
            "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression"
        );
        assert_eq!(analysis["n_dropped_regression_type"], 0);
        assert_eq!(analysis["n_dropped_no_allele"], 11);
        assert_eq!(analysis["n_allele_mismatch"], 6);
        assert_eq!(analysis["n_heterogeneity_computed"], 1200);
        assert_eq!(analysis["n_heterogeneity_undefined_low_k"], 30);
        assert_eq!(analysis["n_heterogeneity_undefined_invalid_numeric"], 4);
        assert!(analysis.get("status").is_none());
        assert!(analysis.get("error_message").is_none());
    }

    /// `cohorts` is `["EUR", "AFR"]`: bit 0 is EUR, bit 1 is AFR.
    #[test]
    fn per_phenotype_names_the_missing_cohorts_in_cohort_order() {
        let mut counters = counters();
        counters.cohort_coverage.observe(&Arc::from("t2d"), 0b11);
        counters.cohort_coverage.observe(&Arc::from("bmi"), 0b10);
        let json = written(context().report(MetaRunOutcome::ok(counters)));
        assert_eq!(
            json["analysis_specific"]["per_phenotype"],
            serde_json::json!([
                {"phenotype_id": "bmi", "n_cohorts_contributing": 1, "cohorts_missing": ["EUR"]},
                {"phenotype_id": "t2d", "n_cohorts_contributing": 2, "cohorts_missing": []},
            ])
        );
    }

    #[test]
    fn a_sidecar_without_per_phenotype_deserializes_as_empty() {
        let mut json = serde_json::to_value(context().without_results()).unwrap();
        json.as_object_mut().unwrap().remove("per_phenotype");
        let parsed: MetaAnalysisMetadata = serde_json::from_value(json).unwrap();
        assert!(parsed.per_phenotype.is_empty());
    }

    #[test]
    fn a_failed_worker_outcome_is_a_failed_report_that_keeps_its_counters() {
        let outcome = MetaRunOutcome::failed(counters(), "simulated store failure".to_string());
        let json = written(context().report(outcome));
        assert_eq!(json["status"], "failed");
        assert_eq!(
            json["analysis_specific"]["error_message"],
            "simulated store failure"
        );
        assert_eq!(json["analysis_specific"]["n_meta_records"], 1234);
        assert!(json["analysis_specific"].get("warnings").is_none());
    }

    #[test]
    fn a_missing_cohort_warning_is_written_and_an_empty_list_is_omitted() {
        let warned = MetaRunContext {
            warnings: vec![
                "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"
                    .to_string(),
            ],
            ..context()
        };
        let json = written(warned.report(MetaRunOutcome::ok(counters())));
        assert_eq!(json["status"], "ok");
        assert_eq!(
            json["analysis_specific"]["warnings"],
            serde_json::json!([
                "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"
            ])
        );
        assert!(
            written(context().report(MetaRunOutcome::ok(counters())))["analysis_specific"]
                .get("warnings")
                .is_none()
        );
    }

    fn source(cohort: &str, source: &str) -> CohortFirthSeSource {
        CohortFirthSeSource {
            cohort: cohort.to_string(),
            source: source.to_string(),
        }
    }

    #[test]
    fn inline_policy_recomputes_and_records_no_sources() {
        let context = MetaRunContext {
            firth_se: FirthSeProvenance::inline(),
            ..context()
        };
        let payload = serde_json::to_value(context.without_results()).unwrap();
        assert_eq!(payload["firth_se_policy"], "lrt_recomputed");
        assert_eq!(payload["firth_se_sources"], serde_json::json!([]));
    }

    #[test]
    fn replay_records_lrt_recomputed_with_its_sources() {
        let payload = serde_json::to_value(
            MetaRunContext {
                firth_se: FirthSeProvenance::lrt_recomputed(vec![
                    source("EUR", "chi_square"),
                    source("AFR", "p_value"),
                ]),
                ..context()
            }
            .without_results(),
        )
        .unwrap();
        assert_eq!(payload["firth_se_policy"], "lrt_recomputed");
        assert_eq!(
            payload["firth_se_sources"],
            serde_json::json!([
                {"cohort": "EUR", "source": "chi_square"},
                {"cohort": "AFR", "source": "p_value"},
            ])
        );
    }

    /// A document an older replay wrote with a stored-curvature policy and
    /// historical source labels still opens.
    #[test]
    fn historical_firth_se_policies_still_deserialize() {
        for (label, policy) in [
            ("stored_wald", FirthSeRunPolicy::StoredWald),
            ("per_cohort", FirthSeRunPolicy::PerCohort),
        ] {
            let mut payload = serde_json::to_value(context().without_results()).unwrap();
            payload["firth_se_policy"] = label.into();
            payload["firth_se_sources"] =
                serde_json::json!([{"cohort": "EUR", "source": "stored_wald"}]);
            let parsed: MetaAnalysisMetadata = serde_json::from_value(payload).unwrap();
            assert_eq!(parsed.firth_se_policy, policy);
            assert_eq!(parsed.firth_se_sources, [source("EUR", "stored_wald")]);
        }
    }

    /// A sidecar written before the Firth policy fields existed still parses,
    /// as the LRT policy with zero Firth counters.
    #[test]
    fn a_sidecar_without_the_firth_fields_deserializes_with_defaults() {
        let mut payload = serde_json::to_value(context().without_results()).unwrap();
        let object = payload.as_object_mut().unwrap();
        for key in [
            "firth_se_policy",
            "firth_se_sources",
            "n_firth_se_recomputed",
            "n_firth_se_wald_fallback",
            "n_firth_se_stored_wald",
            "n_firth_se_dropped",
        ] {
            assert!(object.remove(key).is_some(), "{key} must be written");
        }
        let parsed: MetaAnalysisMetadata = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.firth_se_policy, FirthSeRunPolicy::LrtRecomputed);
        assert!(parsed.firth_se_sources.is_empty());
        assert_eq!(parsed.n_firth_se_stored_wald, 0);
        assert_eq!(parsed.n_firth_se_recomputed, 0);
    }

    /// A document that omits the cell-count fields reads the current gate
    /// default of 5 and zero counters. An extra historical key is ignored.
    #[test]
    fn a_sidecar_without_the_cell_count_fields_deserializes_as_the_current_defaults() {
        let mut payload = serde_json::to_value(context().without_results()).unwrap();
        payload["fisher_se_policy"] = "p".into();
        let object = payload.as_object_mut().unwrap();
        for key in [
            "min_cohort_mcc",
            "n_excluded_low_mcc",
            "n_dropped_fisher_se_from_p",
            "min_mcc",
            "min_mac",
            "n_dropped_min_mcc",
            "n_dropped_min_mac",
            "regression_types",
            "n_dropped_regression_type",
        ] {
            assert!(object.remove(key).is_some(), "{key} must be written");
        }
        let parsed: MetaAnalysisMetadata = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.min_cohort_mcc, 5);
        assert_eq!(parsed.n_excluded_low_mcc, 0);
        assert_eq!(parsed.n_dropped_fisher_se_from_p, 0);
        assert_eq!(parsed.min_mcc, 0);
        assert_eq!(parsed.min_mac, 0);
        assert_eq!(parsed.n_dropped_min_mcc, 0);
        assert_eq!(parsed.n_dropped_min_mac, 0);
        assert_eq!(
            parsed.regression_types,
            crate::meta::RegressionAllowlist::ALL.as_csv()
        );
        assert_eq!(parsed.n_dropped_regression_type, 0);
    }

    /// A document written before the allele counters existed reads both as 0.
    #[test]
    fn a_sidecar_without_the_allele_counters_deserializes_as_zero() {
        let mut payload =
            serde_json::to_value(context().payload(MetaRunOutcome::ok(counters()))).unwrap();
        let object = payload.as_object_mut().unwrap();
        for key in ["n_dropped_no_allele", "n_allele_mismatch"] {
            assert!(object.remove(key).is_some(), "{key} must be written");
        }
        let parsed: MetaAnalysisMetadata = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.n_dropped_no_allele, 0);
        assert_eq!(parsed.n_allele_mismatch, 0);
    }

    #[test]
    fn an_unknown_firth_se_policy_is_rejected() {
        let mut payload = serde_json::to_value(context().without_results()).unwrap();
        payload["firth_se_policy"] = "approx".into();
        assert!(serde_json::from_value::<MetaAnalysisMetadata>(payload).is_err());
    }

    #[test]
    fn without_results_echoes_the_context_with_zero_counters() {
        let payload = serde_json::to_value(context().without_results()).unwrap();
        assert_eq!(payload["cohorts"], serde_json::json!(["EUR", "AFR"]));
        assert_eq!(payload["min_cohorts"], 2);
        assert_eq!(payload["n_meta_records"], 0);
        assert!(payload.get("error_message").is_none());
    }

    #[test]
    fn durations_are_omitted_without_a_worker_summary() {
        let payload = serde_json::to_value(context().without_results()).unwrap();
        for key in [
            "worker_active_seconds",
            "post_gwas_drain_seconds",
            "worker_recv_idle_seconds",
            "worker_send_blocked_seconds",
            "startup_to_first_results_seconds",
            "lifecycle_total_seconds",
        ] {
            assert!(payload.get(key).is_none(), "{key} must be absent");
        }
    }

    #[test]
    fn durations_are_reported_in_seconds_when_the_worker_summarized() {
        let now = Instant::now();
        let outcome = MetaRunOutcome {
            durations: Some(MetaWorkerDurations {
                worker_started_at: Some(now - Duration::from_millis(15)),
                worker_active: Duration::from_millis(20),
                recv_idle: Duration::from_millis(30),
                first_results_at: Some(now),
                worker_exit_at: Some(now + Duration::from_millis(50)),
                gwas_handoff_at: Some(now + Duration::from_millis(40)),
                send_blocked: Duration::from_millis(12),
            }),
            ..MetaRunOutcome::ok(MetaCounters::default())
        };
        let payload = serde_json::to_value(context().payload(outcome)).unwrap();
        let seconds = |key: &str| payload[key].as_f64().unwrap();
        assert!((seconds("worker_active_seconds") - 0.02).abs() < 1e-9);
        assert!((seconds("post_gwas_drain_seconds") - 0.01).abs() < 1e-9);
        assert!((seconds("worker_recv_idle_seconds") - 0.03).abs() < 1e-9);
        assert!((seconds("worker_send_blocked_seconds") - 0.012).abs() < 1e-9);
        assert!((seconds("startup_to_first_results_seconds") - 0.015).abs() < 1e-9);
        assert!((seconds("lifecycle_total_seconds") - 0.065).abs() < 1e-9);
    }
}
