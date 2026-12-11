//! Resolved GWAS test strategy and the parameters that do not affect it.
//!
//! The log banner, the inert-parameter warnings, and
//! `analysis_specific.resolved_strategy` are three renderings of this value.
//! Dependency rules live here so a call site cannot restate them.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::binary_correction::{is_quantitative, BinaryCorrection};
use crate::parameter_report::GwasInvocation;
use crate::run::GwasConfig;
use crate::vectorized_batch_processor::{CorrectionKind, FisherFallback, FEW_SAMPLES_FISHER_FLOOR};
use crate::FeScoreRowMode;

/// One parameter the operator set that the resolved configuration ignores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InertParameter {
    /// Clap id, without the leading `--`. The warning and the sidecar use
    /// [`Self::cli_flag`].
    pub name: &'static str,
    /// Resolved value, for the warning line.
    pub value: String,
    /// Condition that would make this parameter take effect.
    pub requires: &'static str,
}

impl InertParameter {
    /// CLI spelling: `--firth-threshold`, not the clap id `--firth_threshold`.
    pub fn cli_flag(&self) -> String {
        clap_id_to_flag(self.name)
    }
}

/// Facts a finished run can audit without reading the log.
///
/// Stored on the GWAS sidecar. Absent on a document written before this field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedGwasStrategy {
    pub trait_type: Option<String>,
    pub routing: String,
    pub correction: String,
    pub spa: String,
    pub fisher_companion: String,
    pub null_model_offsets: String,
    pub inline_meta: String,
    pub consistent_test_type: String,
    pub firth_fallback_enabled: bool,
    pub meta_enabled: bool,
    pub loco_configured: bool,
    pub inert_parameters: Vec<String>,
    /// The steps a binary row goes through, in the order the engine applies
    /// them, with the engine's comparison operators. Empty for a
    /// quantitative run and on a document written before this field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub binary_test_plan: Vec<String>,
}

/// First line of the startup block; the end-of-run line points back to it.
const STRATEGY_HEADER: &str = "GWAS resolved test strategy:";

impl ResolvedGwasStrategy {
    /// One line for the end of the log: the trait type and correction, and
    /// inline meta when it ran. The startup block prints the same trait type,
    /// first test, and correction, plus a feature line only when that feature
    /// is on or was requested and could not run.
    pub(crate) fn brief_line(&self) -> String {
        let meta = if self.meta_enabled {
            format!("; inline meta-analysis {}", self.inline_meta)
        } else {
            String::new()
        };
        format!(
            "trait type {}; correction {}{meta} (details: \"{STRATEGY_HEADER}\" at the start of the log)",
            display_option(self.trait_type.as_deref()),
            self.correction,
        )
    }
}

/// The strategy plus the explicit inert parameters that should warn.
#[derive(Debug, Clone, PartialEq)]
pub struct GwasStrategyReport {
    pub strategy: ResolvedGwasStrategy,
    pub inert: Vec<InertParameter>,
    /// The cross-ancestry trigger is live but not the value the operator
    /// may expect: raised to `--fet-min-cell-count`, or not following it.
    trigger_note: Option<String>,
}

impl GwasStrategyReport {
    pub fn from_invocation(invocation: &GwasInvocation) -> Self {
        from_config(&invocation.config, &invocation.explicit)
    }

    /// Startup block. One fact per line, then the inert list when it is non-empty.
    pub fn format_block(&self) -> String {
        let strategy = &self.strategy;
        let mut lines = vec![
            STRATEGY_HEADER.to_string(),
            format!(
                "  trait type: {}",
                display_option(strategy.trait_type.as_deref())
            ),
            format!("  first test: {}", strategy.routing),
            format!("  correction: {}", strategy.correction),
        ];
        // A default off or none line is omitted. A line is printed when the
        // feature is on, or when the named flag is in the inert list.
        for (label, value) in [
            (
                "saddle point approximation",
                show_feature(
                    strategy.spa.as_str(),
                    self.inert
                        .iter()
                        .any(|item| item.name == "binary_correction"),
                ),
            ),
            (
                "extra Fisher's exact p-value",
                show_feature(
                    strategy.fisher_companion.as_str(),
                    self.inert
                        .iter()
                        .any(|item| item.name == "always_fisher_exact"),
                ),
            ),
            (
                "null model offsets",
                show_feature(strategy.null_model_offsets.as_str(), false),
            ),
            (
                "inline meta-analysis",
                show_feature(strategy.inline_meta.as_str(), false),
            ),
            (
                "one test type across sample sets (--consistent-test-type-across-sample-sets)",
                show_feature(
                    strategy.consistent_test_type.as_str(),
                    self.inert
                        .iter()
                        .any(|item| item.name == "consistent_test_type_across_sample_sets"),
                ),
            ),
        ] {
            if let Some(value) = value {
                lines.push(format!("  {label}: {value}"));
            }
        }
        if !strategy.binary_test_plan.is_empty() {
            lines.push("Binary test plan:".to_string());
            for (step, text) in strategy.binary_test_plan.iter().enumerate() {
                lines.push(format!("  {}. {text}", step + 1));
            }
        }
        if !self.inert.is_empty() {
            lines.push("Inert parameters (explicit, no effect in this configuration):".to_string());
            for item in &self.inert {
                lines.push(format!(
                    "  {} {} (requires {})",
                    item.cli_flag(),
                    item.value,
                    item.requires
                ));
            }
        }
        lines.join("\n")
    }

    /// One warning line per explicit inert parameter, then the trigger note.
    pub fn warning_lines(&self) -> Vec<String> {
        self.inert
            .iter()
            .map(|item| {
                format!(
                    "{} {} is set but has no effect (requires {})",
                    item.cli_flag(),
                    item.value,
                    item.requires
                )
            })
            .chain(self.trigger_note.clone())
            .collect()
    }

    pub fn log(&self) {
        log::info!("{}", self.format_block());
        for line in self.warning_lines() {
            log::warn!("{line}");
        }
    }
}

/// The sparse-correction Fisher route as it applies to `kind`.
fn format_fisher_fallback(kind: CorrectionKind, config: &GwasConfig) -> String {
    FisherFallback::new(config.fet_max_mac, config.fet_max_emcc).format_phrase(kind)
}

/// Resolve the strategy from the config the engine will run.
///
/// `explicit` is the occurrence set from the CLI or Python boundary. A
/// defaulted flag is not warned about: the rendered command may still show
/// it, and the parameter report already marks it `default`.
pub fn from_config(config: &GwasConfig, explicit: &BTreeSet<String>) -> GwasStrategyReport {
    let quantitative = is_quantitative(config.trait_type.as_deref());
    let requested = config.binary_correction;
    let runs_firth = config.runs_firth();
    let runs_spa = config.runs_spa();
    let meta_on = config.meta_output_dir.is_some();
    let loco_on = config.loco_root_config.is_configured();
    // The cross-ancestry pass forces Firth, so it runs only when Firth does.
    let consistent_requested = config.consistent_test_type_across_sample_sets;
    let consistent_on = consistent_requested && runs_firth;

    let routing = if quantitative {
        "score test (quantitative trait; Fisher's exact does not apply)".to_string()
    } else if config.min_cell_count_threshold == 0 {
        format!(
            "Fisher's exact when fewer than {FEW_SAMPLES_FISHER_FLOOR} {}; \
             otherwise the score test (a small cell count does not switch the test)",
            tested_set_phrase(config)
        )
    } else {
        format!(
            "Fisher's exact when a cell count is below {} or fewer than {FEW_SAMPLES_FISHER_FLOOR} {}; otherwise the score test",
            config.min_cell_count_threshold,
            tested_set_phrase(config)
        )
    };

    let spa_phrase = format!(
        "saddle point approximation when the score |z| is at least {:.4} (p < {}); {}",
        config.spa_z_threshold,
        format_p(config.spa_pthresh),
        format_fisher_fallback(CorrectionKind::Spa, config)
    );
    let firth_phrase = format!(
        "Firth when the score p-value is below {}, then {}; fewer than {} minor alleles uses the sparse Firth solver",
        format_p(config.firth_threshold),
        format_fisher_fallback(CorrectionKind::Firth, config),
        config.firth_sparse_mac_threshold
    );
    let correction = if quantitative {
        "none (quantitative trait; Firth and SPA apply to binary traits)".to_string()
    } else {
        match requested {
            BinaryCorrection::Spa => {
                format!("{spa_phrase}; no Firth (--binary-correction {requested})")
            }
            BinaryCorrection::Firth => firth_phrase,
            BinaryCorrection::None => format!("none (--binary-correction {requested})"),
        }
    };

    let spa = if quantitative {
        "off (quantitative trait)".to_string()
    } else if runs_spa {
        format!(
            "on (p < {}, {})",
            format_p(config.spa_pthresh),
            format_fisher_fallback(CorrectionKind::Spa, config)
        )
    } else {
        format!("off (--binary-correction {requested})")
    };

    let fisher_companion = if quantitative {
        "off (quantitative trait; Fisher's exact does not apply)".to_string()
    } else {
        match config.fe_score_row_mode {
            FeScoreRowMode::Off => "off".to_string(),
            FeScoreRowMode::Always => "on (--always-fisher-exact)".to_string(),
        }
    };

    let null_model_offsets = if loco_on {
        "LOCO offsets configured".to_string()
    } else {
        "none (no --loco-root; covariate-only null model)".to_string()
    };

    let inline_meta = if meta_on {
        format!(
            "on ({}, min cohorts {})",
            config.meta_method, config.meta_min_cohorts
        )
    } else {
        "off (--meta-output-dir not set)".to_string()
    };

    let consistent_test_type = if consistent_on {
        format!(
            "on (a sample set switches to Firth when p < {} and every cell count is at least {}; the other sample sets follow when every cell count is at least {} and the minor allele count is at least {})",
            format_p(config.consistent_test_type_p_threshold),
            config
                .consistent_test_type_trigger_mcc
                .max(config.min_cell_count_threshold),
            config.consistent_test_type_mcc_threshold,
            config.consistent_test_type_mac_threshold,
        )
    } else if consistent_requested {
        format!("off (--binary-correction {requested} runs no Firth)")
    } else {
        "off".to_string()
    };

    let mut inert = Vec::new();
    let binary_trait = "a binary trait";
    let firth_requires = if quantitative {
        binary_trait
    } else {
        "--binary-correction firth"
    };
    if quantitative {
        push_inert(
            &mut inert,
            explicit,
            "binary_correction",
            requested.as_str(),
            binary_trait,
        );
        push_inert(
            &mut inert,
            explicit,
            "spa_pthresh",
            &format_p(config.spa_pthresh),
            binary_trait,
        );
        push_inert(
            &mut inert,
            explicit,
            "firth_threshold",
            &format_p(config.firth_threshold),
            binary_trait,
        );
        push_inert(
            &mut inert,
            explicit,
            "firth_sparse_mac_threshold",
            &config.firth_sparse_mac_threshold.to_string(),
            binary_trait,
        );
        push_fet_ceilings_inert(&mut inert, explicit, config, binary_trait);
    } else {
        if !runs_spa {
            let spa_requires = "--binary-correction spa";
            push_inert(
                &mut inert,
                explicit,
                "spa_pthresh",
                &format_p(config.spa_pthresh),
                spa_requires,
            );
        }
        if !runs_firth {
            push_inert(
                &mut inert,
                explicit,
                "firth_threshold",
                &format_p(config.firth_threshold),
                firth_requires,
            );
            push_inert(
                &mut inert,
                explicit,
                "firth_sparse_mac_threshold",
                &config.firth_sparse_mac_threshold.to_string(),
                firth_requires,
            );
        }
        if !runs_spa && !runs_firth {
            push_fet_ceilings_inert(
                &mut inert,
                explicit,
                config,
                "--binary-correction firth or spa",
            );
        }
    }
    if quantitative {
        push_inert(
            &mut inert,
            explicit,
            "always_fisher_exact",
            "true",
            binary_trait,
        );
        push_inert(
            &mut inert,
            explicit,
            "fet_min_cell_count",
            &config.min_cell_count_threshold.to_string(),
            binary_trait,
        );
    }
    if !meta_on {
        push_inert(
            &mut inert,
            explicit,
            "meta_method",
            &config.meta_method,
            "--meta-output-dir",
        );
        push_inert(
            &mut inert,
            explicit,
            "meta_min_cohorts",
            &config.meta_min_cohorts.to_string(),
            "--meta-output-dir",
        );
        push_inert(
            &mut inert,
            explicit,
            "meta_require_all_cohorts",
            &config.meta_require_all_cohorts.to_string(),
            "--meta-output-dir",
        );
        push_inert(
            &mut inert,
            explicit,
            "meta_compaction_workers",
            &config.meta_compaction_workers.to_string(),
            "--meta-output-dir",
        );
    }
    if consistent_requested && !runs_firth {
        push_inert(
            &mut inert,
            explicit,
            "consistent_test_type_across_sample_sets",
            "true",
            firth_requires,
        );
    }
    let trigger_note = consistent_on
        .then(|| cross_ancestry_trigger_note(config, explicit))
        .flatten();
    if !consistent_on {
        let consistent_requires = if consistent_requested {
            firth_requires
        } else {
            "--consistent-test-type-across-sample-sets"
        };
        push_inert(
            &mut inert,
            explicit,
            "consistent_test_type_mcc",
            &config.consistent_test_type_mcc_threshold.to_string(),
            consistent_requires,
        );
        push_inert(
            &mut inert,
            explicit,
            "consistent_test_type_mac",
            &config.consistent_test_type_mac_threshold.to_string(),
            consistent_requires,
        );
        push_inert(
            &mut inert,
            explicit,
            "consistent_test_type_p_threshold",
            &format_p(config.consistent_test_type_p_threshold),
            consistent_requires,
        );
        push_inert(
            &mut inert,
            explicit,
            "consistent_test_type_trigger_mcc",
            &config.consistent_test_type_trigger_mcc.to_string(),
            consistent_requires,
        );
    }

    let inert_parameters = inert.iter().map(InertParameter::cli_flag).collect();

    GwasStrategyReport {
        strategy: ResolvedGwasStrategy {
            trait_type: config.trait_type.clone(),
            routing,
            correction,
            spa,
            fisher_companion,
            null_model_offsets,
            inline_meta,
            consistent_test_type,
            firth_fallback_enabled: runs_firth,
            meta_enabled: meta_on,
            loco_configured: loco_on,
            inert_parameters,
            binary_test_plan: if quantitative {
                Vec::new()
            } else {
                binary_test_plan(config)
            },
        },
        inert,
        trigger_note,
    }
}

/// Fisher takes a called cell only when it is strictly below
/// `--fet-min-cell-count` and writes no score or Firth p-value, so every row that
/// can trigger has already cleared that threshold. A lower explicit trigger is
/// raised to it; an equal one is live. When the Fisher threshold is explicitly
/// set below the default trigger, report the independent trigger value.
fn cross_ancestry_trigger_note(config: &GwasConfig, explicit: &BTreeSet<String>) -> Option<String> {
    let threshold = config.min_cell_count_threshold;
    let trigger = config.consistent_test_type_trigger_mcc;
    if explicit.contains("consistent_test_type_trigger_mcc") {
        (trigger < threshold).then(|| {
            format!(
                "--consistent-test-type-trigger-mcc {trigger} is below --fet-min-cell-count {threshold} and is raised to {threshold}"
            )
        })
    } else {
        let lowered = explicit.contains("fet_min_cell_count")
            && threshold < crate::run::defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC;
        lowered.then(|| {
            format!(
                "--fet-min-cell-count {threshold} sets Fisher routing; the default --consistent-test-type-trigger-mcc is {trigger}"
            )
        })
    }
}

/// Numbered steps of the binary route, in the order the engine decides them.
/// The null model is decided before a row is scored. Each later line names
/// the flag that sets its threshold.
fn binary_test_plan(config: &GwasConfig) -> Vec<String> {
    let companion = config.fe_score_row_mode == FeScoreRowMode::Always;
    let mut steps = vec![if companion {
        "no usable null model -> Fisher-only rows (--always-fisher-exact)".to_string()
    } else {
        "no usable null model -> no rows for that pair".to_string()
    }];
    steps.push(format!(
        "fewer than {FEW_SAMPLES_FISHER_FLOOR} {} -> Fisher's exact",
        tested_set_phrase(config)
    ));
    steps.push(if config.min_cell_count_threshold == 0 {
        "small cell counts still run the score test (--fet-min-cell-count 0)".to_string()
    } else {
        format!(
            "a cell count below {} runs Fisher's exact (--fet-min-cell-count)",
            config.min_cell_count_threshold
        )
    });
    let correction = if config.runs_firth() {
        steps.push(format!(
            "score test; Firth when the score p-value is below {} (--firth-threshold)",
            format_p(config.firth_threshold)
        ));
        Some(CorrectionKind::Firth)
    } else if config.runs_spa() {
        steps.push(format!(
            "score test; saddle point approximation when the score |z| is at least {:.4} (--spa-pthresh {})",
            config.spa_z_threshold,
            format_p(config.spa_pthresh)
        ));
        Some(CorrectionKind::Spa)
    } else {
        steps.push("score test; no correction (--binary-correction none)".to_string());
        None
    };
    if let Some(kind) = correction {
        steps.push(format!(
            "{} was requested: {}",
            kind.display_name(),
            format_fisher_fallback(kind, config)
        ));
    }
    // A failed Firth fit is relabelled only when Firth runs. A failed score
    // fit is relabelled when --always-fisher-exact already stored Fisher's
    // exact, for every correction including none and SPA. A failed saddle
    // point approximation stays a score test only when that correction runs.
    if config.runs_firth() {
        steps.push(if companion {
            "a failed Firth fit inside --fet-max-mac and --fet-max-emcc is reported as Fisher's exact; the headline p-value stays blank, and fe_p_value keeps Fisher's exact (--always-fisher-exact). Either ceiling at 0 keeps the failed Firth test".to_string()
        } else {
            "a failed Firth fit inside --fet-max-mac and --fet-max-emcc is reported as Fisher's exact; the headline p-value stays blank, and fe_p_value holds Fisher's exact for that row. Either ceiling at 0 keeps the failed Firth test".to_string()
        });
        steps.push(
            "a failed Firth fit outside those ceilings keeps Firth, and the headline p-value stays blank".to_string(),
        );
    }
    if config.runs_spa() {
        steps.push(format!(
            "a failed saddle point approximation stays a score test. Below {} (--spa-pthresh) the headline p-value stays blank and score_p_value is kept; at or above it the headline p-value is the score p-value and score_p_value stays filled",
            format_p(config.spa_pthresh)
        ));
    }
    if companion {
        steps.push(
            "a failed score fit inside --fet-max-mac and --fet-max-emcc is reported as Fisher's exact; the headline p-value is Fisher's exact, and fe_p_value keeps it (--always-fisher-exact). Either ceiling at 0 keeps the failed test".to_string(),
        );
    }
    steps.push(
        "a score computation error (score_computation) is reported as Fisher's exact even when a ceiling is 0; the headline p-value stays blank, and fe_p_value holds Fisher's exact".to_string(),
    );
    steps
}

fn tested_set_phrase(config: &GwasConfig) -> &'static str {
    if config.covariate_data_path.is_some() {
        "samples in the tested set (phenotype, a genotype call, and covariates)"
    } else {
        "samples in the tested set (phenotype and a genotype call)"
    }
}

fn clap_id_to_flag(name: &str) -> String {
    format!("--{}", name.replace('_', "-"))
}

fn push_fet_ceilings_inert(
    inert: &mut Vec<InertParameter>,
    explicit: &BTreeSet<String>,
    config: &GwasConfig,
    requires: &'static str,
) {
    push_inert(
        inert,
        explicit,
        "fet_max_mac",
        &config.fet_max_mac.to_string(),
        requires,
    );
    push_inert(
        inert,
        explicit,
        "fet_max_emcc",
        &config.fet_max_emcc.to_string(),
        requires,
    );
}

fn push_inert(
    inert: &mut Vec<InertParameter>,
    explicit: &BTreeSet<String>,
    name: &'static str,
    value: &str,
    requires: &'static str,
) {
    if !explicit.contains(name) {
        return;
    }
    inert.push(InertParameter {
        name,
        value: value.to_string(),
        requires,
    });
}

/// A feature line is shown when it is on, or when the operator requested it
/// and the resolved configuration ignored it. A default off or none is omitted.
fn show_feature<'a>(value: &'a str, requested_but_inert: bool) -> Option<&'a str> {
    if requested_but_inert || !(value.starts_with("off") || value.starts_with("none")) {
        Some(value)
    } else {
        None
    }
}

fn display_option(value: Option<&str>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "auto-detect".to_string(),
    }
}

fn format_p(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let text = format!("{value}");
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        format!("{value:.1}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_correction::BinaryCorrection;
    use crate::test_support::minimal_gwas_config;
    use empiroar_runtime::parameter_report::ParameterSource;

    fn invocation(config: GwasConfig, explicit: &[&str]) -> GwasInvocation {
        GwasInvocation {
            config,
            explicit: explicit.iter().map(|name| (*name).to_string()).collect(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            output_schema_allow_partial: false,
            variant_list_source: None,
            variant_list_id_count: None,
        }
    }

    fn strategy(config: GwasConfig, explicit: &[&str]) -> GwasStrategyReport {
        GwasStrategyReport::from_invocation(&invocation(config, explicit))
    }

    #[test]
    fn default_binary_strategy_names_firth_and_leaves_spa_off() {
        let mut config = minimal_gwas_config("/out");
        config.trait_type = Some("binary".to_string());
        config.firth_threshold = 0.05;
        config.firth_sparse_mac_threshold = 50;
        config.min_cell_count_threshold = 25;
        config.spa_pthresh = 0.05;
        config.spa_z_threshold = 1.959_963_984_540_054;
        config.meta_method = "IVW_FE".to_string();
        config.meta_min_cohorts = 2;

        let armed = strategy(config.clone(), &[]);
        let text = armed.format_block();
        assert!(text.contains("Firth when the score p-value is below 0.05"));
        assert!(text.contains(
            "Fisher's exact replaces Firth when the minor allele count is at most 100 and the expected smallest cell is at most 3"
        ));
        assert!(text.contains("fewer than 50 minor alleles uses the sparse Firth solver"));
        assert!(text.contains("Fisher's exact when a cell count is below 25"));
        assert!(!text.contains("saddle point approximation:"));
        assert!(!text.contains("inline meta-analysis:"));
        assert!(!text.contains("one test type across sample sets"));
        assert!(!text.contains("null model offsets:"));
        assert!(armed.strategy.firth_fallback_enabled);
        assert!(!armed.strategy.meta_enabled);
        assert!(!armed.strategy.loco_configured);
        assert!(armed.inert.is_empty());
        assert!(armed.warning_lines().is_empty());

        config.fet_max_mac = 0;
        let disarmed = strategy(config, &[]);
        assert!(disarmed
            .strategy
            .correction
            .contains("a sparse row still runs Firth"));
        assert!(!disarmed.strategy.correction.contains("effective MAC <= 0"));
    }

    fn spa_config() -> GwasConfig {
        let mut config = minimal_gwas_config("/out");
        config.spa_pthresh = 0.05;
        config.spa_z_threshold = 1.96;
        config.firth_threshold = 0.05;
        config.firth_sparse_mac_threshold = 50;
        config.covariate_data_path = Some("/cov".to_string());
        config
    }

    #[test]
    fn spa_runs_without_firth_and_warns_on_explicit_firth_flags() {
        let mut config = spa_config();
        config.binary_correction = BinaryCorrection::Spa;

        let report = strategy(config.clone(), &["binary_correction", "firth_threshold"]);
        assert!(report
            .strategy
            .correction
            .contains("saddle point approximation when the score |z|"));
        assert!(report.strategy.correction.contains(
            "Fisher's exact replaces saddle point approximation when the minor allele count is at most 100 and the expected smallest cell is at most 3"
        ));
        assert!(report.strategy.spa.contains(
            "Fisher's exact replaces saddle point approximation when the minor allele count is at most 100 and the expected smallest cell is at most 3"
        ));
        assert!(report
            .format_block()
            .contains("saddle point approximation: on"));
        assert!(report
            .strategy
            .correction
            .contains("no Firth (--binary-correction spa)"));
        assert!(!report.strategy.firth_fallback_enabled);
        assert_eq!(report.strategy.inert_parameters, vec!["--firth-threshold"]);
        assert!(report
            .warning_lines()
            .iter()
            .all(|line| line.contains("requires --binary-correction firth")));

        config.fet_max_mac = 0;
        let disabled = strategy(config, &["binary_correction", "fet_max_mac"]);
        assert!(disabled
            .strategy
            .correction
            .contains("a sparse row still runs saddle point approximation"));
        assert!(!disabled.strategy.correction.contains("effective MAC <= 0"));
        assert!(disabled.inert.is_empty());
    }

    #[test]
    fn explicit_spa_pthresh_without_spa_warns() {
        let mut config = minimal_gwas_config("/out");
        config.spa_pthresh = 0.01;
        let report = strategy(config, &["spa_pthresh"]);
        assert_eq!(report.inert.len(), 1);
        assert_eq!(report.inert[0].name, "spa_pthresh");
        assert_eq!(report.inert[0].requires, "--binary-correction spa");
        assert_eq!(report.strategy.inert_parameters, vec!["--spa-pthresh"]);
    }

    #[test]
    fn meta_output_dir_marks_meta_on_and_suppresses_meta_warnings() {
        let mut config = minimal_gwas_config("/out");
        config.meta_output_dir = Some("/meta".to_string());
        config.meta_method = "IVW_FE".to_string();
        config.meta_min_cohorts = 2;
        let report = strategy(
            config,
            &["meta_output_dir", "meta_method", "meta_min_cohorts"],
        );
        assert!(report.strategy.meta_enabled);
        assert!(report.strategy.inline_meta.contains("IVW_FE"));
        assert!(report.inert.is_empty());
    }

    #[test]
    fn explicit_meta_flags_without_output_dir_warn() {
        let mut config = minimal_gwas_config("/out");
        config.meta_method = "IVW_FE".to_string();
        config.meta_min_cohorts = 2;
        config.meta_compaction_workers = 2;
        let report = strategy(
            config,
            &["meta_method", "meta_min_cohorts", "meta_compaction_workers"],
        );
        let names: Vec<_> = report.inert.iter().map(|item| item.name).collect();
        assert_eq!(
            names,
            vec!["meta_method", "meta_min_cohorts", "meta_compaction_workers"]
        );
        assert!(report
            .warning_lines()
            .iter()
            .all(|line| line.contains("--meta-output-dir")));
    }

    #[test]
    fn the_binary_test_plan_lists_each_route_in_engine_order() {
        let mut config = minimal_gwas_config("/out");
        config.trait_type = Some("binary".to_string());
        config.min_cell_count_threshold = 25;
        config.firth_threshold = 0.05;
        let report = strategy(config.clone(), &[]);
        assert_eq!(
            report.strategy.binary_test_plan,
            vec![
                "no usable null model -> no rows for that pair",
                "fewer than 10 samples in the tested set (phenotype and a genotype call) -> Fisher's exact",
                "a cell count below 25 runs Fisher's exact (--fet-min-cell-count)",
                "score test; Firth when the score p-value is below 0.05 (--firth-threshold)",
                "Firth was requested: Fisher's exact replaces Firth when the minor allele count is at most 100 and the expected smallest cell is at most 3",
                "a failed Firth fit inside --fet-max-mac and --fet-max-emcc is reported as Fisher's exact; the headline p-value stays blank, and fe_p_value holds Fisher's exact for that row. Either ceiling at 0 keeps the failed Firth test",
                "a failed Firth fit outside those ceilings keeps Firth, and the headline p-value stays blank",
                "a score computation error (score_computation) is reported as Fisher's exact even when a ceiling is 0; the headline p-value stays blank, and fe_p_value holds Fisher's exact",
            ]
        );
        let block = report.format_block();
        assert!(
            block.contains("Binary test plan:\n  1. no usable null model"),
            "{block}"
        );

        config.min_cell_count_threshold = 0;
        config.fe_score_row_mode = crate::FeScoreRowMode::Always;
        config.binary_correction = BinaryCorrection::Spa;
        config.spa_pthresh = 0.05;
        config.spa_z_threshold = 1.96;
        config.covariate_data_path = Some("/cov".to_string());
        assert_eq!(
            strategy(config.clone(), &[]).strategy.binary_test_plan,
            vec![
                "no usable null model -> Fisher-only rows (--always-fisher-exact)",
                "fewer than 10 samples in the tested set (phenotype, a genotype call, and covariates) -> Fisher's exact",
                "small cell counts still run the score test (--fet-min-cell-count 0)",
                "score test; saddle point approximation when the score |z| is at least 1.9600 (--spa-pthresh 0.05)",
                "saddle point approximation was requested: Fisher's exact replaces saddle point approximation when the minor allele count is at most 100 and the expected smallest cell is at most 3",
                "a failed saddle point approximation stays a score test. Below 0.05 (--spa-pthresh) the headline p-value stays blank and score_p_value is kept; at or above it the headline p-value is the score p-value and score_p_value stays filled",
                "a failed score fit inside --fet-max-mac and --fet-max-emcc is reported as Fisher's exact; the headline p-value is Fisher's exact, and fe_p_value keeps it (--always-fisher-exact). Either ceiling at 0 keeps the failed test",
                "a score computation error (score_computation) is reported as Fisher's exact even when a ceiling is 0; the headline p-value stays blank, and fe_p_value holds Fisher's exact",
            ]
        );

        config.binary_correction = BinaryCorrection::None;
        config.fe_score_row_mode = crate::FeScoreRowMode::Off;
        assert_eq!(
            strategy(config.clone(), &[]).strategy.binary_test_plan,
            vec![
                "no usable null model -> no rows for that pair",
                "fewer than 10 samples in the tested set (phenotype, a genotype call, and covariates) -> Fisher's exact",
                "small cell counts still run the score test (--fet-min-cell-count 0)",
                "score test; no correction (--binary-correction none)",
                "a score computation error (score_computation) is reported as Fisher's exact even when a ceiling is 0; the headline p-value stays blank, and fe_p_value holds Fisher's exact",
            ]
        );

        config.fe_score_row_mode = crate::FeScoreRowMode::Always;
        let none_companion = strategy(config.clone(), &[]).strategy.binary_test_plan;
        assert!(
            none_companion.iter().any(|step| step
                .starts_with("a failed score fit inside --fet-max-mac and --fet-max-emcc")),
            "{none_companion:?}"
        );
        assert!(
            none_companion
                .iter()
                .all(|step| !step.contains("failed Firth fit")),
            "{none_companion:?}"
        );

        config.trait_type = Some("quantitative".to_string());
        assert!(strategy(config, &[]).strategy.binary_test_plan.is_empty());
    }

    #[test]
    fn consistent_test_type_thresholds_warn_only_when_the_switch_is_off() {
        let mut config = minimal_gwas_config("/out");
        config.consistent_test_type_mcc_threshold = 5;
        config.consistent_test_type_mac_threshold = 100;
        config.consistent_test_type_trigger_mcc = 30;
        config.consistent_test_type_p_threshold = 0.05;
        let off = strategy(
            config.clone(),
            &[
                "consistent_test_type_mcc",
                "consistent_test_type_mac",
                "consistent_test_type_trigger_mcc",
            ],
        );
        assert!(!off.strategy.consistent_test_type.starts_with("on"));
        assert_eq!(off.inert.len(), 3);

        config.consistent_test_type_across_sample_sets = true;
        let on = strategy(
            config.clone(),
            &[
                "consistent_test_type_across_sample_sets",
                "consistent_test_type_mcc",
            ],
        );
        assert_eq!(
            on.strategy.consistent_test_type,
            "on (a sample set switches to Firth when p < 0.05 and every cell count is at least 30; the other sample sets follow when every cell count is at least 5 and the minor allele count is at least 100)"
        );
        assert!(on.inert.is_empty());
        assert!(on.format_block().contains(
            "one test type across sample sets (--consistent-test-type-across-sample-sets): on"
        ));

        // Requested, but Firth does not run, so the line stays and names why.
        let mut requested_config = config.clone();
        requested_config.binary_correction = BinaryCorrection::None;
        let requested = strategy(
            requested_config,
            &[
                "consistent_test_type_across_sample_sets",
                "binary_correction",
            ],
        );
        let requested_block = requested.format_block();
        assert!(
            requested_block.contains(
                "one test type across sample sets (--consistent-test-type-across-sample-sets): off (--binary-correction"
            ),
            "{requested_block}"
        );

        // Fisher takes a cell only when it is strictly below the route
        // threshold, so a lower trigger is raised and an equal one is live.
        config.consistent_test_type_trigger_mcc = 10;
        config.min_cell_count_threshold = 25;
        let raised = strategy(
            config.clone(),
            &[
                "consistent_test_type_across_sample_sets",
                "consistent_test_type_trigger_mcc",
            ],
        );
        assert!(raised
            .strategy
            .consistent_test_type
            .contains("every cell count is at least 25;"));
        assert_eq!(
            raised.warning_lines(),
            vec!["--consistent-test-type-trigger-mcc 10 is below --fet-min-cell-count 25 and is raised to 25"]
        );
        assert!(
            raised.inert.is_empty(),
            "a raised trigger is live, not inert"
        );
        config.consistent_test_type_trigger_mcc = 25;
        let equal = strategy(
            config.clone(),
            &[
                "consistent_test_type_across_sample_sets",
                "consistent_test_type_trigger_mcc",
            ],
        );
        assert!(equal
            .strategy
            .consistent_test_type
            .contains("every cell count is at least 25;"));
        assert!(equal.warning_lines().is_empty());
        // Equal thresholds do not need an explanation.
        assert!(
            strategy(config.clone(), &["consistent_test_type_across_sample_sets"])
                .warning_lines()
                .is_empty()
        );
        // The Fisher threshold and the cross-ancestry trigger are independent.
        let lowered = [
            "consistent_test_type_across_sample_sets",
            "fet_min_cell_count",
        ];
        for threshold in [3, 0] {
            config.min_cell_count_threshold = threshold;
            let defaulted = strategy(config.clone(), &lowered);
            assert!(defaulted
                .strategy
                .consistent_test_type
                .contains("every cell count is at least 25;"));
            assert_eq!(
                defaulted.warning_lines(),
                vec![format!("--fet-min-cell-count {threshold} sets Fisher routing; the default --consistent-test-type-trigger-mcc is 25")]
            );
        }
        // A threshold the operator did not pass is not a lowered one.
        assert!(
            strategy(config, &["consistent_test_type_across_sample_sets"])
                .warning_lines()
                .is_empty()
        );
    }

    #[test]
    fn none_runs_the_score_test_only_and_warns_on_every_explicit_correction_flag() {
        let mut config = minimal_gwas_config("/out");
        config.firth_sparse_mac_threshold = 50;
        config.binary_correction = BinaryCorrection::None;
        let report = strategy(
            config,
            &[
                "binary_correction",
                "firth_threshold",
                "firth_sparse_mac_threshold",
                "spa_pthresh",
            ],
        );
        assert!(!report.strategy.firth_fallback_enabled);
        assert_eq!(
            report.strategy.correction,
            "none (--binary-correction none)"
        );
        assert_eq!(report.strategy.spa, "off (--binary-correction none)");
        assert_eq!(
            report.strategy.inert_parameters,
            vec![
                "--spa-pthresh",
                "--firth-threshold",
                "--firth-sparse-mac-threshold"
            ]
        );
        assert!(!report
            .strategy
            .inert_parameters
            .contains(&"--binary-correction".to_string()));
    }

    #[test]
    fn quantitative_explicit_correction_flags_are_inert() {
        let mut config = minimal_gwas_config("/out");
        config.trait_type = Some("quantitative".to_string());
        config.spa_pthresh = 0.05;
        config.binary_correction = BinaryCorrection::Spa;
        let report = strategy(
            config.clone(),
            &["binary_correction", "spa_pthresh", "trait_type"],
        );
        assert!(report.strategy.spa.contains("quantitative"));
        assert!(!report.strategy.firth_fallback_enabled);
        let names: Vec<_> = report.inert.iter().map(|item| item.cli_flag()).collect();
        assert_eq!(names, vec!["--binary-correction", "--spa-pthresh"]);
        assert!(report
            .warning_lines()
            .iter()
            .all(|line| line.contains("a binary trait")));
        config.fe_score_row_mode = crate::FeScoreRowMode::Always;
        config.min_cell_count_threshold = 10;
        let with_fisher = strategy(
            config,
            &["always_fisher_exact", "fet_min_cell_count", "trait_type"],
        );
        assert!(with_fisher.strategy.fisher_companion.contains("off"));
        let fisher_flags: Vec<_> = with_fisher
            .inert
            .iter()
            .map(InertParameter::cli_flag)
            .collect();
        assert!(fisher_flags.contains(&"--always-fisher-exact".to_string()));
        assert!(fisher_flags.contains(&"--fet-min-cell-count".to_string()));
    }

    #[test]
    fn consistent_test_type_is_off_and_inert_when_firth_does_not_run() {
        for (correction, token) in [
            (BinaryCorrection::Spa, "spa"),
            (BinaryCorrection::None, "none"),
        ] {
            let mut config = minimal_gwas_config("/out");
            config.consistent_test_type_across_sample_sets = true;
            config.binary_correction = correction;
            let report = strategy(
                config,
                &[
                    "consistent_test_type_across_sample_sets",
                    "consistent_test_type_mcc",
                ],
            );
            assert_eq!(
                report.strategy.consistent_test_type,
                format!("off (--binary-correction {token} runs no Firth)")
            );
            assert_eq!(
                report.strategy.inert_parameters,
                vec![
                    "--consistent-test-type-across-sample-sets",
                    "--consistent-test-type-mcc"
                ]
            );
            assert!(report
                .warning_lines()
                .iter()
                .all(|line| line.contains("requires --binary-correction firth")));
        }
    }

    #[test]
    fn zero_min_cell_count_does_not_claim_a_cell_threshold() {
        let mut config = minimal_gwas_config("/out");
        config.min_cell_count_threshold = 0;
        let report = strategy(config, &[]);
        assert!(report
            .strategy
            .routing
            .contains("a small cell count does not switch the test"));
        assert!(!report.strategy.routing.contains("min cell count < 0"));
    }

    #[test]
    fn quantitative_strategy_does_not_claim_firth() {
        let mut config = minimal_gwas_config("/out");
        config.trait_type = Some("quantitative".to_string());
        let report = strategy(config, &[]);
        assert!(report.strategy.correction.contains("quantitative"));
        assert!(!report.strategy.firth_fallback_enabled);
        assert!(report.strategy.routing.contains("quantitative"));
    }

    #[test]
    fn brief_line_names_trait_and_correction_and_inline_meta_only_when_on() {
        let mut config = minimal_gwas_config("/out");
        config.trait_type = Some("quantitative".to_string());
        assert_eq!(
            strategy(config.clone(), &[]).strategy.brief_line(),
            "trait type quantitative; correction none (quantitative trait; Firth and SPA apply \
             to binary traits) (details: \"GWAS resolved test strategy:\" at the start of the log)"
        );
        config.meta_output_dir = Some("/meta".to_string());
        config.meta_method = "IVW_FE".to_string();
        config.meta_min_cohorts = 2;
        assert!(strategy(config, &[])
            .strategy
            .brief_line()
            .contains("; inline meta-analysis on (IVW_FE, min cohorts 2) (details"));

        let mut binary = minimal_gwas_config("/out");
        binary.trait_type = Some("binary".to_string());
        assert!(strategy(binary, &[])
            .strategy
            .brief_line()
            .contains("trait type binary; correction Firth when the score p-value is below"));
    }

    #[test]
    fn loco_root_marks_offsets_configured() {
        let mut config = minimal_gwas_config("/out");
        config.loco_root_config.global_default = Some("/loco".to_string());
        let report = strategy(config, &["loco_root"]);
        assert!(report.strategy.loco_configured);
        assert!(report.strategy.null_model_offsets.contains("LOCO"));
        assert!(report
            .format_block()
            .contains("null model offsets: LOCO offsets configured"));
        assert!(report.inert.is_empty());
    }

    #[test]
    fn an_enabled_feature_is_printed_and_a_default_off_feature_is_not() {
        let mut config = minimal_gwas_config("/out");
        config.fe_score_row_mode = crate::FeScoreRowMode::Always;
        config.meta_output_dir = Some("/meta".to_string());
        let on = strategy(config, &["always_fisher_exact", "meta_output_dir"]);
        let text = on.format_block();
        assert!(
            text.contains("extra Fisher's exact p-value: on (--always-fisher-exact)"),
            "{text}"
        );
        assert!(text.contains("inline meta-analysis: on ("), "{text}");
        assert!(!text.contains("saddle point approximation:"), "{text}");

        let mut spa = spa_config();
        spa.binary_correction = BinaryCorrection::Spa;
        let spa_text = strategy(spa, &["binary_correction"]).format_block();
        assert!(
            spa_text.contains("saddle point approximation: on"),
            "{spa_text}"
        );

        let mut loco = minimal_gwas_config("/out");
        loco.loco_root_config.global_default = Some("/loco".to_string());
        let loco_text = strategy(loco, &[]).format_block();
        assert!(
            loco_text.contains("null model offsets: LOCO offsets configured"),
            "{loco_text}"
        );

        let mut quantitative = minimal_gwas_config("/out");
        quantitative.trait_type = Some("quantitative".to_string());
        quantitative.fe_score_row_mode = crate::FeScoreRowMode::Always;
        let requested = strategy(quantitative, &["always_fisher_exact", "trait_type"]);
        let requested_text = requested.format_block();
        assert!(
            requested_text.contains(
                "extra Fisher's exact p-value: off (quantitative trait; Fisher's exact does not apply)"
            ),
            "{requested_text}"
        );

        let mut qt_spa = minimal_gwas_config("/out");
        qt_spa.trait_type = Some("quantitative".to_string());
        qt_spa.binary_correction = BinaryCorrection::Spa;
        let qt_spa_text = strategy(qt_spa, &["binary_correction", "trait_type"]).format_block();
        assert!(
            qt_spa_text.contains("saddle point approximation: off (quantitative trait)"),
            "{qt_spa_text}"
        );
    }
}
