//! Shared validation used by clap parsers and typed configuration construction.

#[cfg(feature = "pca")]
use empiroar_genetic_utils::GrmOutputFormat;
#[cfg(feature = "pca")]
use GrmOutputFormat::{GctaBin, GctaSp, Parquet, SaigeMtx};

#[cfg(feature = "pca")]
pub(crate) const GRM_OUTPUT_FORMATS: &[GrmOutputFormat] = &[Parquet, SaigeMtx, GctaSp, GctaBin];
#[cfg(feature = "pca")]
pub(crate) const GRM_GATHER_OUTPUT_FORMATS: &[GrmOutputFormat] = &[GctaSp, SaigeMtx];

#[cfg(feature = "pca")]
pub(crate) fn grm_output_formats(
    raw: &str,
    choices: &[GrmOutputFormat],
) -> Result<Vec<GrmOutputFormat>, String> {
    let mut formats = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let format = token
            .parse()
            .ok()
            .filter(|format| choices.contains(format))
            .ok_or_else(|| {
                let choices = choices.iter().map(ToString::to_string).collect::<Vec<_>>();
                format!(
                    "invalid --output-formats value '{token}'; expected one of {}",
                    choices.join(", ")
                )
            })?;
        formats.push(format);
    }
    if formats.is_empty() {
        return Err("--output-formats must list at least one format".into());
    }
    Ok(formats)
}

#[cfg(feature = "pca")]
pub fn parse_grm_output_formats(raw: &str) -> Result<String, String> {
    grm_output_formats(raw, GRM_OUTPUT_FORMATS)?;
    Ok(raw.to_owned())
}

#[cfg(feature = "pca")]
pub(crate) fn parse_grm_gather_output_formats(raw: &str) -> Result<String, String> {
    grm_output_formats(raw, GRM_GATHER_OUTPUT_FORMATS)?;
    Ok(raw.to_owned())
}

fn parse_f64(raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .map_err(|_| format!("invalid float value '{raw}'"))
}

pub fn parse_probability_open_0_1(raw: &str) -> Result<f64, String> {
    let value = parse_f64(raw)?;
    if !(0.0 < value && value < 1.0) {
        return Err(format!(
            "value must be strictly between 0 and 1, got {value}"
        ));
    }
    Ok(value)
}

pub fn parse_probability_open_0_1_inclusive_upper(raw: &str) -> Result<f64, String> {
    let value = parse_f64(raw)?;
    if !(0.0 < value && value <= 1.0) {
        return Err(format!(
            "value must be greater than 0 and at most 1, got {value}"
        ));
    }
    Ok(value)
}

/// `--firth-threshold`: `(0, 1]`. `0` does not turn Firth off. Use
/// `--binary-correction none` or `spa`, so the message names them.
pub fn parse_firth_threshold(raw: &str) -> Result<f64, String> {
    parse_probability_open_0_1_inclusive_upper(raw).map_err(|error| {
        format!("{error}; use --binary-correction none or spa to run without Firth")
    })
}

/// A finite value at least 0, such as an inclusive ceiling where `0` is off.
pub fn parse_non_negative_f64(raw: &str) -> Result<f64, String> {
    parse_named_non_negative_f64(raw, "value")
}

/// [`parse_non_negative_f64`] with `name` in the error.
pub fn parse_named_non_negative_f64(raw: &str, name: &str) -> Result<f64, String> {
    let value = parse_f64(raw)?;
    if !(value.is_finite() && value >= 0.0) {
        return Err(format!("{name} must be finite and at least 0, got {value}"));
    }
    Ok(value)
}

pub fn parse_closed_unit(raw: &str) -> Result<f64, String> {
    let value = parse_f64(raw)?;
    validate_closed_unit(value, "value")?;
    Ok(value)
}

pub fn parse_signed_unit(raw: &str) -> Result<f64, String> {
    let value = parse_f64(raw)?;
    if !(-1.0..=1.0).contains(&value) {
        return Err(format!("value must be in [-1, 1], got {value}"));
    }
    Ok(value)
}

pub fn parse_positive_u32(raw: &str) -> Result<u32, String> {
    let value = raw
        .parse::<u32>()
        .map_err(|_| format!("invalid integer value '{raw}'"))?;
    if value == 0 {
        return Err("value must be > 0".to_string());
    }
    Ok(value)
}

pub fn parse_window_variants(raw: &str) -> Result<usize, String> {
    let value = raw
        .parse::<usize>()
        .map_err(|_| format!("invalid integer value '{raw}'"))?;
    if value < 2 {
        return Err("value must be >= 2".to_string());
    }
    Ok(value)
}

pub fn parse_pca_k(raw: &str) -> Result<usize, String> {
    let value = raw
        .parse::<usize>()
        .map_err(|_| format!("invalid integer value '{raw}'"))?;
    validate_pca_k(value)?;
    Ok(value)
}

pub fn validate_closed_unit(value: f64, field: &str) -> Result<(), String> {
    if !(0.0..=1.0).contains(&value) {
        return Err(format!("{field} must be in [0, 1], got {value}"));
    }
    Ok(())
}

pub fn validate_signed_unit(value: f64, field: &str) -> Result<(), String> {
    if !(-1.0..=1.0).contains(&value) {
        return Err(format!("{field} must be in [-1, 1], got {value}"));
    }
    Ok(())
}

pub fn validate_window(window_kb: u32, window_variants: usize) -> Result<(), String> {
    if window_kb == 0 {
        return Err("window_kb must be > 0".to_string());
    }
    if window_variants < 2 {
        return Err("window_variants must be >= 2".to_string());
    }
    Ok(())
}

pub fn validate_pca_k(k: usize) -> Result<(), String> {
    if k == 0 {
        return Err("k must be >= 1".to_string());
    }
    Ok(())
}

pub fn validate_wgr_phenotypes(
    phenotypes: &[String],
    phenotype_list: Option<&str>,
) -> Result<(), String> {
    if phenotypes.is_empty() && phenotype_list.is_none() {
        return Err("Provide phenotypes or phenotype_list_file".to_string());
    }
    Ok(())
}

pub fn validate_ld_dprime_metrics(
    has_dprime_gate: bool,
    metrics_are_r2_dprime: bool,
    field: &str,
) -> Result<(), String> {
    if has_dprime_gate && !metrics_are_r2_dprime {
        return Err(format!("{field} requires metrics = \"r2,dprime\""));
    }
    Ok(())
}

pub fn validate_include_samples_exclusive(
    include_samples: bool,
    sample_set_config: bool,
    has_sample_sets: bool,
) -> Result<(), String> {
    if include_samples && (sample_set_config || has_sample_sets) {
        return Err(
            "include_samples is mutually exclusive with sample_set_config / sample_set".to_string(),
        );
    }
    Ok(())
}
