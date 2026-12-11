//! Shared construction of a sample-set variant-QC policy from the flattened
//! clap structs in `args.rs`.
//!
//! The structs themselves live in `args.rs` because `xtask` parses that file
//! alone. This module owns the one builder GWAS and WGR both call.

use std::collections::HashMap;
use std::error::Error;
use std::str::FromStr;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_variant_ops::VariantQcCliPolicy;

use super::args::{SampleSetQcOverrideArgs, VariantQcThresholdArgs};

pub(crate) fn parse_threshold_overrides<T: FromStr>(
    flag: &str,
    raw: &[String],
) -> Result<Vec<(String, T)>, Box<dyn Error>>
where
    T::Err: std::fmt::Display,
{
    let mut out = Vec::with_capacity(raw.len());
    for value in raw {
        let (sample_set, parsed) = value.split_once('=').ok_or_else(|| {
            format!("Invalid {flag} format: '{value}'. Expected: SAMPLE_SET=VALUE")
        })?;
        let parsed_value = parsed
            .parse::<T>()
            .map_err(|e| format!("Invalid {flag} value '{parsed}' for '{sample_set}': {e}"))?;
        out.push((sample_set.to_string(), parsed_value));
    }
    Ok(out)
}

/// Global bounds plus per-sample-set overrides.
///
/// `variant_list` is the command's `--variant-list`. An override replaces
/// that list for one sample set and does not change the global default.
pub fn variant_qc_cli_policy(
    thresholds: &VariantQcThresholdArgs,
    variant_list: Option<&str>,
    overrides: &SampleSetQcOverrideArgs,
) -> Result<VariantQcCliPolicy, Box<dyn Error>> {
    let bounds = thresholds.thresholds();
    let global_defaults = SampleSetVariantQcConfig {
        min_mac: bounds.min_mac,
        max_mac: bounds.max_mac,
        min_maf: bounds.min_maf,
        max_maf: bounds.max_maf,
        max_missingness: bounds.max_missingness,
        variant_list_filter: variant_list.map(str::to_string),
    };
    global_defaults.validate("<global>")?;

    let mut sample_set_overrides: HashMap<String, SampleSetVariantQcConfig> = HashMap::new();
    for (id, value) in
        parse_threshold_overrides::<u32>("--min-mac-override", &overrides.min_mac_override)?
    {
        sample_set_overrides.entry(id).or_default().min_mac = Some(value);
    }
    for (id, value) in
        parse_threshold_overrides::<u32>("--max-mac-override", &overrides.max_mac_override)?
    {
        sample_set_overrides.entry(id).or_default().max_mac = Some(value);
    }
    for (id, value) in
        parse_threshold_overrides::<f64>("--min-maf-override", &overrides.min_maf_override)?
    {
        sample_set_overrides.entry(id).or_default().min_maf = Some(value);
    }
    for (id, value) in
        parse_threshold_overrides::<f64>("--max-maf-override", &overrides.max_maf_override)?
    {
        sample_set_overrides.entry(id).or_default().max_maf = Some(value);
    }
    for (id, value) in
        parse_threshold_overrides::<f64>("--max-missing-override", &overrides.max_missing_override)?
    {
        sample_set_overrides.entry(id).or_default().max_missingness = Some(value);
    }
    for (id, value) in parse_threshold_overrides::<String>(
        "--variant-list-override",
        &overrides.variant_list_override,
    )? {
        sample_set_overrides
            .entry(id)
            .or_default()
            .variant_list_filter = Some(value);
    }

    for (sample_set_id, qc) in &sample_set_overrides {
        qc.validate(sample_set_id)?;
    }

    Ok(VariantQcCliPolicy {
        global_defaults,
        sample_set_overrides,
    })
}
