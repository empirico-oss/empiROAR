use pyo3::prelude::*;

use crate::config::{GwasConditionalConfig, GwasConditionalLociConfig};

#[cfg(test)]
pub use crate::config::test_conversions::*;

fn join_csv(values: &[String]) -> String {
    values.join(",")
}

pub fn gwas_conditional_args_from_config(
    py: Python<'_>,
    config: &GwasConditionalConfig,
) -> PyResult<empiroar::cli::GwasConditionalArgs> {
    let base = config.base.borrow(py);
    let mut gwas = base.into_args()?;
    // `into_args` projects values only. The nested set is what `gwas::run`
    // would see; the conditional runner unions it with the outer set.
    gwas.occurrences = base.explicit_parameters();
    gwas.threads_explicit = base.threads.is_some();
    gwas.from_python = true;
    let mut occurrences = config.explicit_parameters();
    // Python names are `regions` / `anchor_variants`. The clap ids, and the
    // report, use the singular flag names.
    if occurrences.remove("regions") {
        occurrences.insert("region".to_string());
    }
    if occurrences.remove("anchor_variants") {
        occurrences.insert("anchor_variant".to_string());
    }
    occurrences.remove("base");
    occurrences.remove("threads");
    occurrences.remove("log");
    occurrences.remove("no_log");
    occurrences.remove("quiet");
    Ok(empiroar::cli::GwasConditionalArgs {
        gwas,
        region: config.regions.as_ref().map(|values| join_csv(values)),
        anchor_variant: config
            .anchor_variants
            .as_ref()
            .map(|values| join_csv(values)),
        flank_bp: config.flank_bp,
        p_stop_threshold: config.p_stop_threshold,
        max_rounds: config.max_rounds,
        emit_per_round: config.emit_per_round,
        emit_per_round_parquet: config.emit_per_round_parquet,
        label_ld: config.label_ld,
        region_label: config.region_label.clone(),
        variants_of_interest: config
            .variants_of_interest
            .as_ref()
            .map(|values| join_csv(values)),
        occurrences,
        threads_explicit: config.threads.is_some(),
        from_python: true,
    })
}

pub fn gwas_conditional_loci_args_from_config(
    py: Python<'_>,
    config: &GwasConditionalLociConfig,
) -> PyResult<empiroar::cli::GwasConditionalLociArgs> {
    let base = config.base.borrow(py);
    let mut gwas = base.into_args()?;
    gwas.occurrences = base.explicit_parameters();
    gwas.threads_explicit = base.threads.is_some();
    gwas.from_python = true;
    let mut occurrences = config.explicit_parameters();
    occurrences.remove("base");
    occurrences.remove("threads");
    occurrences.remove("log");
    occurrences.remove("no_log");
    occurrences.remove("quiet");
    Ok(empiroar::cli::GwasConditionalLociArgs {
        gwas,
        gwas_output: config.gwas_output.clone(),
        locus_strategy: config.locus_strategy.clone(),
        buffer_bp: config.buffer_bp,
        extend_gap_bp: config.extend_gap_bp,
        max_locus_span_bp: config.max_locus_span_bp,
        locus_p_threshold: config.locus_p_threshold,
        p_stop_threshold: config.p_stop_threshold,
        max_rounds: config.max_rounds,
        label_ld: config.label_ld,
        region_label: config.region_label.clone(),
        occurrences,
        threads_explicit: config.threads.is_some(),
        from_python: true,
    })
}
