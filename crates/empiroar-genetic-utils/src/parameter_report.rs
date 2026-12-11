//! Resolved-parameter reports for `pca`, `pca-project`, and `grm`.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed config,
//! records every PCA, project, and GRM entry as default, including
//! `power_iterations`.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys, plus operator flags that do not land in
//! those objects. Annotation fields are absent. `num_threads` is included;
//! its occurrence name is `threads`, which the occurrence extractor excludes,
//! so the boundary sets `threads_explicit` beside the set.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::config::PcaConfig;
use crate::grm::config::GrmConfig;
use crate::projection::ProjectionConfig;
use crate::run_metadata::{
    grm_payload, pca_payload, project_payload, GrmAnalysisMetadata, PcaAnalysisMetadata,
    PcaProjectAnalysisMetadata,
};

/// Clap field ids that are not independent report entries.
///
/// Process flags and annotations are excluded. `threads` is recorded as
/// `num_threads` through `threads_explicit`.
pub const PCA_REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
];

/// [`PCA_REPORT_ALLOWLIST`] for `pca-project`.
pub const PCA_PROJECT_REPORT_ALLOWLIST: &[&str] = PCA_REPORT_ALLOWLIST;

/// [`PCA_REPORT_ALLOWLIST`] for `grm`.
pub const GRM_REPORT_ALLOWLIST: &[&str] = PCA_REPORT_ALLOWLIST;

/// Resolved PCA config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct PcaInvocation {
    pub config: PcaConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
}

impl PcaInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: PcaConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        self.parameter_report_with_threads(resolved_threads(self.config.num_threads))
    }

    pub fn parameter_report_with_threads(
        &self,
        num_threads: usize,
    ) -> Result<ParameterReport, ParameterReportError> {
        pca_parameter_report(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
            num_threads,
        )
    }
}

/// Resolved projection config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct PcaProjectInvocation {
    pub config: ProjectionConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    pub threads_explicit: bool,
}

impl PcaProjectInvocation {
    pub fn from_config(config: ProjectionConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        self.parameter_report_with_threads(resolved_threads(self.config.num_threads))
    }

    pub fn parameter_report_with_threads(
        &self,
        num_threads: usize,
    ) -> Result<ParameterReport, ParameterReportError> {
        pca_project_parameter_report(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
            num_threads,
        )
    }
}

/// Resolved GRM config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct GrmInvocation {
    pub config: GrmConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    pub threads_explicit: bool,
}

impl GrmInvocation {
    pub fn from_config(config: GrmConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        self.parameter_report_with_threads(resolved_threads(self.config.num_threads))
    }

    pub fn parameter_report_with_threads(
        &self,
        num_threads: usize,
    ) -> Result<ParameterReport, ParameterReportError> {
        grm_parameter_report(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
            num_threads,
        )
    }
}

/// Sidecar payload for a report built before any result exists.
///
/// `num_threads` is the count the caller already resolved. The execute path
/// resolves it once and passes that value here and to the sidecar payload.
pub(crate) fn pca_metadata(config: &PcaConfig, num_threads: usize) -> PcaAnalysisMetadata {
    pca_payload(config, num_threads, None)
}

pub(crate) fn project_metadata(
    config: &ProjectionConfig,
    num_threads: usize,
) -> PcaProjectAnalysisMetadata {
    project_payload(config, num_threads, None)
}

pub(crate) fn grm_metadata(config: &GrmConfig, num_threads: usize) -> GrmAnalysisMetadata {
    grm_payload(config, num_threads, None)
}

/// Sidecar `analysis_specific` for the same config the report was built from.
///
/// `num_threads` is the caller-supplied count, matching a CLI run that passed
/// `threads` into the config builder. Pass the report's resolved count when
/// the config left threads unset.
pub fn pca_sidecar_json(config: &PcaConfig, num_threads: usize) -> Value {
    serde_json::to_value(pca_payload(config, num_threads, None)).expect("pca sidecar")
}

pub fn project_sidecar_json(config: &ProjectionConfig, num_threads: usize) -> Value {
    serde_json::to_value(project_payload(config, num_threads, None)).expect("project sidecar")
}

pub fn grm_sidecar_json(config: &GrmConfig, num_threads: usize) -> Value {
    serde_json::to_value(grm_payload(config, num_threads, None)).expect("grm sidecar")
}

fn resolved_threads(configured: Option<usize>) -> usize {
    configured.unwrap_or_else(num_cpus::get)
}

pub fn pca_parameter_report(
    config: &PcaConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_pca_inputs(builder, config, explicit, source)?;
    builder = push_pca_parameters(
        builder,
        config,
        explicit,
        source,
        threads_explicit,
        num_threads,
    )?;
    let report = builder.build()?;
    // With `gram_free` unset the engine is chosen later from n_samples and
    // max_gram_gb, so the streaming (always randomized) path stays possible.
    let solver = match config.solver {
        crate::PcaSolverKind::Exact => "exact",
        crate::PcaSolverKind::Randomized => "randomized",
    };
    let mode = match config.gram_free {
        Some(true) => "pca (gram-free streaming randomized)".to_string(),
        Some(false) => format!("pca (dense Gram, {solver} solver)"),
        None => {
            format!("pca ({solver} solver; gram-free streaming if the Gram exceeds max_gram_gb)")
        }
    };
    let mut active = vec![
        "genetic_data_path",
        "output_path",
        "sample_list_path",
        "sample_list_count",
        "chromosomes",
        "variant_list_path",
        "variant_list_count",
        "k",
        "sample_set_id",
        "block_size",
        "solver",
        "missingness",
        "score_scaling",
        "loadings",
        "gram_free",
        "max_gram_gb",
        "num_threads",
        "write_mode",
    ];
    let dense_exact =
        config.solver == crate::PcaSolverKind::Exact && config.gram_free == Some(false);
    if !dense_exact {
        active.extend_from_slice(&["oversampling", "power_iterations", "seed"]);
    }
    report.with_active_mode(mode, active)
}

pub fn pca_project_parameter_report(
    config: &ProjectionConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_project_inputs(builder, config, explicit, source)?;
    builder = push_project_parameters(
        builder,
        config,
        explicit,
        source,
        threads_explicit,
        num_threads,
    )?;
    let report = builder.build()?;
    report.with_active_mode(
        "pca-project",
        [
            "genetic_data_path",
            "loadings_path",
            "output_path",
            "reference_genetic_data_path",
            "sample_list_path",
            "sample_list_count",
            "reference_sample_list_path",
            "reference_sample_list_count",
            "sample_set_id",
            "block_size",
            "num_threads",
            "write_mode",
        ],
    )
}

pub fn grm_parameter_report(
    config: &GrmConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_grm_inputs(builder, config, explicit, source)?;
    builder = push_grm_parameters(
        builder,
        config,
        explicit,
        source,
        threads_explicit,
        num_threads,
    )?;
    let report = builder.build()?;
    let mode = format!("grm ({})", config.compute_mode);
    let mut active = vec![
        "genetic_data_path",
        "output_path",
        "sample_list_path",
        "sample_list_count",
        "chromosomes",
        "variant_list_path",
        "variant_list_count",
        "sample_set_id",
        "block_size",
        "compute_mode",
        "min_maf",
        "max_missing",
        "set_diagonal_one",
        "output_formats",
        "num_threads",
        "write_mode",
    ];
    match config.compute_mode {
        crate::GrmComputeMode::ScreenRefine => {
            active.extend_from_slice(&[
                "relatedness_cutoff",
                "num_screen_markers",
                "screen_seed",
                "band_size",
                "grm_part",
                "grm_num_parts",
            ]);
        }
        crate::GrmComputeMode::Dense => {
            active.extend_from_slice(&[
                "relatedness_cutoff",
                "grm_band_rows",
                "grm_part",
                "grm_num_parts",
            ]);
        }
    }
    report.with_active_mode(mode, active)
}

fn push_pca_inputs(
    mut builder: ParameterReportBuilder,
    config: &PcaConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let inputs = &pca_metadata(config, resolved_threads(config.num_threads)).inputs;
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genetic_data_path",
        input,
        json!(inputs.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    // Absent optional inputs are null. The sidecar omits them; the report
    // keeps the key so an omitted flag and an empty occurrence stay visible.
    builder = push(
        builder,
        "sample_list_path",
        input,
        json!(inputs.sample_list_path),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "sample_list_count",
        input,
        json!(config.sample_list.as_ref().map(|list| list.count)),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        input,
        optional_list(&config.chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_path",
        input,
        json!(inputs.variant_list.variant_list_path),
        explicit.contains("variants"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_count",
        input,
        json!(config.variant_list.as_ref().map(|list| list.len())),
        explicit.contains("variants"),
        source,
    )?;
    Ok(builder)
}

fn push_pca_parameters(
    mut builder: ParameterReportBuilder,
    config: &PcaConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let parameters = pca_metadata(config, num_threads).parameters;
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "k",
        p,
        json!(parameters.k),
        explicit.contains("k"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_id",
        p,
        json!(parameters.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "block_size",
        p,
        json!(parameters.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    builder = push(
        builder,
        "solver",
        p,
        json!(parameters.solver),
        explicit.contains("solver"),
        source,
    )?;
    builder = push(
        builder,
        "oversampling",
        p,
        json!(parameters.oversampling),
        explicit.contains("oversampling"),
        source,
    )?;
    // The sidecar stores the configured option. An omitted flag is null until
    // the solver chooses a count from streaming-versus-dense, which is not
    // `gram_free` alone, so the omitted option is default.
    builder = push(
        builder,
        "power_iterations",
        p,
        json!(parameters.power_iterations),
        explicit.contains("power_iterations"),
        source,
    )?;
    builder = push(
        builder,
        "missingness",
        p,
        json!(parameters.missingness),
        explicit.contains("missingness"),
        source,
    )?;
    builder = push(
        builder,
        "score_scaling",
        p,
        json!(parameters.score_scaling),
        explicit.contains("score_scaling"),
        source,
    )?;
    builder = push(
        builder,
        "loadings",
        p,
        json!(parameters.loadings),
        explicit.contains("loadings"),
        source,
    )?;
    // `gram_free` and `no_gram_free` fold into one sidecar field.
    builder = push(
        builder,
        "gram_free",
        p,
        json!(parameters.gram_free),
        explicit.contains("gram_free") || explicit.contains("no_gram_free"),
        source,
    )?;
    builder = push(
        builder,
        "max_gram_gb",
        p,
        json!(parameters.max_gram_gb),
        explicit.contains("max_gram_gb"),
        source,
    )?;
    builder = push(
        builder,
        "seed",
        p,
        json!(parameters.seed),
        explicit.contains("seed"),
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    Ok(builder)
}

fn push_project_inputs(
    mut builder: ParameterReportBuilder,
    config: &ProjectionConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let inputs = &project_metadata(config, resolved_threads(config.num_threads)).inputs;
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genetic_data_path",
        input,
        json!(inputs.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "loadings_path",
        input,
        json!(inputs.loadings_path),
        explicit.contains("loadings"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    // Always present on the sidecar, including when the fallback is unused.
    builder = push(
        builder,
        "reference_genetic_data_path",
        input,
        json!(inputs.reference_genetic_data_path),
        explicit.contains("reference_genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "sample_list_path",
        input,
        json!(inputs.sample_list_path),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "sample_list_count",
        input,
        json!(config.sample_list.as_ref().map(|list| list.count)),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "reference_sample_list_path",
        input,
        json!(inputs.reference_sample_list_path),
        explicit.contains("reference_sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "reference_sample_list_count",
        input,
        json!(config.reference_sample_list.as_ref().map(|list| list.count)),
        explicit.contains("reference_sample_list"),
        source,
    )?;
    Ok(builder)
}

fn push_project_parameters(
    mut builder: ParameterReportBuilder,
    config: &ProjectionConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let parameters = project_metadata(config, num_threads).parameters;
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "sample_set_id",
        p,
        json!(parameters.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "block_size",
        p,
        json!(parameters.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    Ok(builder)
}

fn push_grm_inputs(
    mut builder: ParameterReportBuilder,
    config: &GrmConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let inputs = &grm_metadata(config, resolved_threads(config.num_threads)).inputs;
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genetic_data_path",
        input,
        json!(inputs.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "sample_list_path",
        input,
        json!(inputs.sample_list_path),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "sample_list_count",
        input,
        json!(config.sample_list.as_ref().map(|list| list.count)),
        explicit.contains("sample_list"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        input,
        optional_list(&config.chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_path",
        input,
        json!(inputs.variant_list.variant_list_path),
        explicit.contains("variants"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_count",
        input,
        json!(config.variant_list.as_ref().map(|list| list.len())),
        explicit.contains("variants"),
        source,
    )?;
    Ok(builder)
}

fn push_grm_parameters(
    mut builder: ParameterReportBuilder,
    config: &GrmConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    num_threads: usize,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let parameters = grm_metadata(config, num_threads).parameters;
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "sample_set_id",
        p,
        json!(parameters.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "block_size",
        p,
        json!(parameters.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    builder = push(
        builder,
        "compute_mode",
        p,
        json!(parameters.compute_mode),
        explicit.contains("compute_mode"),
        source,
    )?;
    // `--no-cutoff` clears the cutoff. Passing only the numeric flag is explicit
    // even when the number equals the documented default.
    let cutoff_explicit = explicit.contains("no_cutoff") || explicit.contains("relatedness_cutoff");
    builder = push(
        builder,
        "relatedness_cutoff",
        p,
        json!(parameters.relatedness_cutoff),
        cutoff_explicit,
        source,
    )?;
    builder = push(
        builder,
        "min_maf",
        p,
        json!(parameters.min_maf),
        explicit.contains("min_maf"),
        source,
    )?;
    builder = push(
        builder,
        "max_missing",
        p,
        json!(parameters.max_missing_rate),
        explicit.contains("max_missing") || explicit.contains("max_missing_rate"),
        source,
    )?;
    builder = push(
        builder,
        "num_screen_markers",
        p,
        json!(parameters.num_screen_markers),
        explicit.contains("screen_markers"),
        source,
    )?;
    builder = push(
        builder,
        "screen_seed",
        p,
        json!(parameters.screen_seed),
        explicit.contains("screen_seed"),
        source,
    )?;
    builder = push(
        builder,
        "band_size",
        p,
        json!(parameters.band_size),
        explicit.contains("band_size"),
        source,
    )?;
    builder = push(
        builder,
        "grm_band_rows",
        p,
        json!(parameters.grm_band_rows),
        explicit.contains("grm_band_rows"),
        source,
    )?;
    // One clap flag, two sidecar keys. Both are explicit when the flag occurs.
    let part_explicit = explicit.contains("grm_part");
    builder = push(
        builder,
        "grm_part",
        p,
        json!(parameters.grm_part),
        part_explicit,
        source,
    )?;
    builder = push(
        builder,
        "grm_num_parts",
        p,
        json!(parameters.grm_num_parts),
        part_explicit,
        source,
    )?;
    builder = push(
        builder,
        "set_diagonal_one",
        p,
        json!(parameters.set_diagonal_one),
        explicit.contains("diagonal_one"),
        source,
    )?;
    builder = push(
        builder,
        "output_formats",
        p,
        json!(parameters.output_formats),
        explicit.contains("output_formats"),
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    Ok(builder)
}

/// Empty lists are omitted from the sidecar. The report stores null so the
/// two documents agree on the absent value.
fn optional_list(values: &[String]) -> Value {
    if values.is_empty() {
        Value::Null
    } else {
        json!(values)
    }
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};

    fn entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    fn assert_default(report: &ParameterReport) {
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                entry.name()
            );
        }
    }

    fn assert_parameters_match(report: &ParameterReport, parameters: &Value) {
        for (name, value) in parameters.as_object().expect("parameters") {
            let found = entry(report, name);
            assert_eq!(found.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(found.value(), value, "{name}");
        }
    }

    fn assert_inputs_match(report: &ParameterReport, inputs: &Value, always: &[&str]) {
        let object = inputs.as_object().expect("inputs");
        for name in always {
            let expected = object.get(*name).cloned().unwrap_or(Value::Null);
            assert_eq!(entry(report, name).value(), &expected, "{name}");
            assert_eq!(entry(report, name).kind(), ParameterKind::Input, "{name}");
        }
    }

    #[test]
    fn empty_pca_occurrence_set_is_default_or_derived() {
        let config = PcaConfig::with_required_paths("g.roar", "/out");
        let threads = resolved_threads(config.num_threads);
        let report = PcaInvocation::from_config(config.clone())
            .parameter_report_with_threads(threads)
            .expect("report");
        assert_default(&report);
        let power = entry(&report, "power_iterations");
        assert_eq!(power.origin(), ParameterOrigin::Default);
        assert!(power.derived_from().is_empty());
        assert_eq!(power.value(), &Value::Null);
        let payload = pca_payload(&config, threads, None);
        assert_eq!(
            entry(&report, "num_threads").value(),
            &json!(payload.parameters.num_threads)
        );
        let parameters = serde_json::to_value(payload.parameters).unwrap();
        assert_parameters_match(&report, &parameters);
        let inputs = serde_json::to_value(pca_metadata(&config, threads).inputs).unwrap();
        assert_inputs_match(
            &report,
            &inputs,
            &[
                "genetic_data_path",
                "output_path",
                "sample_list_path",
                "chromosomes",
                "variant_list_path",
            ],
        );
        assert_eq!(entry(&report, "sample_list_count").value(), &Value::Null);
        assert_eq!(entry(&report, "chromosomes").value(), &Value::Null);
        assert!(report
            .to_json()
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| { entry.get("source").is_none() }));
    }

    #[test]
    fn pca_flag_at_its_default_value_is_explicit() {
        let config = PcaConfig::with_required_paths("g.roar", "/out");
        let mut explicit = BTreeSet::new();
        explicit.insert("k".to_string());
        let report = pca_parameter_report(
            &config,
            &explicit,
            ParameterSource::Cli,
            false,
            resolved_threads(config.num_threads),
        )
        .expect("report");
        let k = entry(&report, "k");
        assert_eq!(k.origin(), ParameterOrigin::Explicit);
        assert_eq!(k.source(), Some(ParameterSource::Cli));
        assert_eq!(k.value(), &json!(10));
        assert_eq!(
            entry(&report, "block_size").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn pca_threads_explicit_is_independent_of_the_occurrence_set() {
        let mut config = PcaConfig::with_required_paths("g.roar", "/out");
        config.num_threads = Some(4);
        let report =
            pca_parameter_report(&config, &BTreeSet::new(), ParameterSource::Python, true, 4)
                .expect("report");
        let threads = entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.source(), Some(ParameterSource::Python));
        assert_eq!(threads.value(), &json!(4));
    }

    fn pca_report_with(
        solver: crate::PcaSolverKind,
        gram_free: Option<bool>,
        explicit: &[&str],
    ) -> ParameterReport {
        let mut config = PcaConfig::with_required_paths("g.roar", "/out");
        config.solver = solver;
        config.gram_free = gram_free;
        let explicit: BTreeSet<String> = explicit.iter().map(|name| name.to_string()).collect();
        pca_parameter_report(&config, &explicit, ParameterSource::Cli, false, 1).expect("report")
    }

    #[test]
    fn pca_exact_solver_with_auto_engine_keeps_streaming_knobs_active() {
        let report = pca_report_with(crate::PcaSolverKind::Exact, None, &["solver", "seed"]);
        let mode = report.mode().expect("mode");
        assert!(mode.contains("exact solver"), "{mode}");
        assert!(mode.contains("gram-free streaming if"), "{mode}");
        for name in ["oversampling", "power_iterations", "seed"] {
            assert!(report.is_active(name), "{name} must stay active");
        }
        assert!(report.inactive_explicit_entries().is_empty());
    }

    #[test]
    fn pca_forced_streaming_keeps_streaming_knobs_active() {
        let report = pca_report_with(crate::PcaSolverKind::Exact, Some(true), &["seed"]);
        assert_eq!(report.mode(), Some("pca (gram-free streaming randomized)"));
        assert!(report.is_active("seed"));
        assert!(report.inactive_explicit_entries().is_empty());
    }

    #[test]
    fn pca_dense_exact_flags_explicit_seed_as_inactive() {
        let report = pca_report_with(
            crate::PcaSolverKind::Exact,
            Some(false),
            &["gram_free", "seed"],
        );
        assert_eq!(report.mode(), Some("pca (dense Gram, exact solver)"));
        for name in ["oversampling", "power_iterations", "seed"] {
            assert!(!report.is_active(name), "{name} is inert on dense exact");
        }
        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|entry| entry.name())
            .collect();
        assert_eq!(inactive, vec!["seed"]);
    }

    #[test]
    fn pca_dense_randomized_keeps_sampling_knobs_active() {
        let report = pca_report_with(crate::PcaSolverKind::Randomized, Some(false), &["seed"]);
        assert_eq!(report.mode(), Some("pca (dense Gram, randomized solver)"));
        assert!(report.is_active("seed"));
        assert!(report.inactive_explicit_entries().is_empty());
    }

    /// Entries hidden from the active banner, i.e. the flags that warn as inert when set.
    fn inert(report: &ParameterReport) -> Vec<&str> {
        let mut names: Vec<&str> = report
            .entries()
            .iter()
            .map(|entry| entry.name())
            .filter(|name| !report.is_active(name))
            .collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn pca_mode_matrix_pins_the_inert_entries() {
        use crate::PcaSolverKind::{Exact, Randomized};
        let sampling = vec!["oversampling", "power_iterations", "seed"];
        for (solver, gram_free, expected) in [
            (Randomized, None, vec![]),
            (Exact, None, vec![]),
            (Randomized, Some(true), vec![]),
            (Exact, Some(true), vec![]),
            (Randomized, Some(false), vec![]),
            (Exact, Some(false), sampling),
        ] {
            let report = pca_report_with(solver, gram_free, &[]);
            assert_eq!(
                inert(&report),
                expected,
                "solver={solver:?} gram_free={gram_free:?}"
            );
        }
    }

    #[test]
    fn pca_project_has_one_mode_with_every_entry_active() {
        let config = ProjectionConfig::with_required_paths("q.roar", "loadings", "/out");
        let report =
            pca_project_parameter_report(&config, &BTreeSet::new(), ParameterSource::Cli, false, 1)
                .expect("report");
        assert_eq!(report.mode(), Some("pca-project"));
        assert_eq!(inert(&report), Vec::<&str>::new());
    }

    #[test]
    fn grm_mode_matrix_pins_the_inert_entries() {
        for (mode, label, expected) in [
            (
                crate::GrmComputeMode::ScreenRefine,
                "grm (screen-refine)",
                vec!["grm_band_rows"],
            ),
            (
                crate::GrmComputeMode::Dense,
                "grm (dense)",
                vec!["band_size", "num_screen_markers", "screen_seed"],
            ),
        ] {
            let mut config = GrmConfig::with_required_paths("g.roar", "/out");
            config.compute_mode = mode;
            let report =
                grm_parameter_report(&config, &BTreeSet::new(), ParameterSource::Cli, false, 1)
                    .expect("report");
            assert_eq!(report.mode(), Some(label));
            assert_eq!(inert(&report), expected, "{label}");
        }
    }

    #[test]
    fn grm_dense_flags_explicit_screen_knobs_as_inactive() {
        let mut config = GrmConfig::with_required_paths("g.roar", "/out");
        config.compute_mode = crate::GrmComputeMode::Dense;
        let explicit: BTreeSet<String> = ["screen_markers", "relatedness_cutoff"]
            .iter()
            .map(|name| name.to_string())
            .collect();
        let report = grm_parameter_report(&config, &explicit, ParameterSource::Cli, false, 1)
            .expect("report");
        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|entry| entry.name())
            .collect();
        assert_eq!(inactive, vec!["num_screen_markers"]);
    }

    #[test]
    fn empty_project_occurrence_set_is_default_or_derived() {
        let config = ProjectionConfig::with_required_paths("q.roar", "loadings", "/out");
        let report = PcaProjectInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        assert_default(&report);
        let threads = resolved_threads(config.num_threads);
        let parameters =
            serde_json::to_value(project_metadata(&config, threads).parameters).unwrap();
        assert_parameters_match(&report, &parameters);
        let inputs = serde_json::to_value(project_metadata(&config, threads).inputs).unwrap();
        assert_inputs_match(
            &report,
            &inputs,
            &[
                "genetic_data_path",
                "loadings_path",
                "output_path",
                "reference_genetic_data_path",
                "sample_list_path",
                "reference_sample_list_path",
            ],
        );
        assert_eq!(
            entry(&report, "reference_genetic_data_path").value(),
            &Value::Null
        );
    }

    #[test]
    fn project_flag_at_its_default_value_is_explicit() {
        let config = ProjectionConfig::with_required_paths("q.roar", "loadings", "/out");
        let mut explicit = BTreeSet::new();
        explicit.insert("block_size".to_string());
        let report = pca_project_parameter_report(
            &config,
            &explicit,
            ParameterSource::Cli,
            false,
            resolved_threads(config.num_threads),
        )
        .expect("report");
        let block = entry(&report, "block_size");
        assert_eq!(block.origin(), ParameterOrigin::Explicit);
        assert_eq!(block.source(), Some(ParameterSource::Cli));
        assert_eq!(block.value(), &json!(10_000));
        assert_eq!(
            entry(&report, "sample_set_id").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn empty_grm_occurrence_set_is_default_or_derived() {
        let config = GrmConfig::with_required_paths("g.roar", "/out");
        let report = GrmInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        assert_default(&report);
        let threads = resolved_threads(config.num_threads);
        let parameters = serde_json::to_value(grm_metadata(&config, threads).parameters).unwrap();
        assert_parameters_match(&report, &parameters);
        let inputs = serde_json::to_value(grm_metadata(&config, threads).inputs).unwrap();
        assert_inputs_match(
            &report,
            &inputs,
            &[
                "genetic_data_path",
                "output_path",
                "sample_list_path",
                "chromosomes",
                "variant_list_path",
            ],
        );
        assert_eq!(entry(&report, "relatedness_cutoff").value(), &json!(0.05));
        assert_eq!(entry(&report, "grm_part").value(), &Value::Null);
        assert_eq!(entry(&report, "grm_num_parts").value(), &Value::Null);
    }

    #[test]
    fn grm_cutoff_at_its_default_value_is_explicit() {
        let config = GrmConfig::with_required_paths("g.roar", "/out");
        let mut explicit = BTreeSet::new();
        explicit.insert("relatedness_cutoff".to_string());
        let report = grm_parameter_report(
            &config,
            &explicit,
            ParameterSource::Cli,
            false,
            resolved_threads(config.num_threads),
        )
        .expect("report");
        let cutoff = entry(&report, "relatedness_cutoff");
        assert_eq!(cutoff.origin(), ParameterOrigin::Explicit);
        assert_eq!(cutoff.source(), Some(ParameterSource::Cli));
        assert_eq!(cutoff.value(), &json!(0.05));
        assert_eq!(entry(&report, "min_maf").origin(), ParameterOrigin::Default);
    }

    #[test]
    fn grm_no_cutoff_records_null_as_explicit() {
        let mut config = GrmConfig::with_required_paths("g.roar", "/out");
        config.relatedness_cutoff = None;
        let mut explicit = BTreeSet::new();
        explicit.insert("no_cutoff".to_string());
        let report = grm_parameter_report(
            &config,
            &explicit,
            ParameterSource::Cli,
            false,
            resolved_threads(config.num_threads),
        )
        .expect("report");
        let cutoff = entry(&report, "relatedness_cutoff");
        assert_eq!(cutoff.origin(), ParameterOrigin::Explicit);
        assert_eq!(cutoff.value(), &Value::Null);
    }
}
