use std::collections::{BTreeSet, HashMap};
use clap::ValueEnum;
use pyo3::exceptions::{PyDeprecationWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use pyo3::IntoPyObjectExt;
use crate::genotype_compression::PyGenotypeColumnCompression;
use empiroar::cli::embed_defaults;
#[allow(dead_code)]
pub const DIRECT_PROJECTION_PAIRS: &[(&str, &str)] = &[
    ("GwasConfig", "GwasArgs"),
    ("WgrConfig", "WgrArgs"),
    ("MetaConfig", "MetaArgs"),
    ("PcaConfig", "PcaArgs"),
    ("ProjectionConfig", "ProjectArgs"),
    ("GrmConfig", "GrmArgs"),
    ("KingConfig", "KingArgs"),
    ("ConvertConfig", "ConvertArgs"),
    ("VariantQcConfig", "VariantQcArgs"),
    ("VariantFilterConfig", "VariantFilterArgs"),
    #[cfg(feature = "experimental")]
    ("SampleConfig", "SampleArgs"),
    #[cfg(feature = "experimental")]
    ("BurdenConfig", "BurdenArgs"),
    ("SampleQcConfig", "SampleQcArgs"),
    ("LdConfig", "LdArgs"),
    ("LdPruneConfig", "LdPruneArgs"),
    ("LdClumpConfig", "LdClumpArgs"),
    ("PhenoAssocConfig", "PhenoAssocArgs"),
    #[cfg(feature = "experimental")]
    ("MrConfig", "MrArgs"),
    #[cfg(feature = "experimental")]
    ("GwasFilterConfig", "GwasFilterArgs"),
    #[cfg(feature = "experimental")]
    ("HailFilterConfig", "HailFilterArgs"),
    #[cfg(feature = "experimental")]
    ("FinemapSusiexConfig", "FinemapSusiexArgs"),
    #[cfg(feature = "experimental")]
    ("MulticomboConfig", "MulticomboArgs"),
];
pub const DEPRECATED_CONFIG_ALIASES: &[(&str, &str, &str, &str)] = &[
    ("GwasConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("GwasConfig", "phenotype_data_path", "phenotype_data", "0.3.0"),
    ("GwasConfig", "output_path", "output", "0.3.0"),
    ("GwasConfig", "covariate_data_path", "covariate_data", "0.3.0"),
    ("GwasConfig", "phenotype_list_file", "phenotype_list", "0.3.0"),
    ("GwasConfig", "loco_root_overrides", "loco_root_override", "0.3.0"),
    ("GwasConfig", "sample_sets", "sample_set", "0.3.0"),
    ("GwasConfig", "variant_list_file", "variant_list", "0.3.0"),
    (
        "GwasConfig",
        "consistent_test_type_mcc_threshold",
        "consistent_test_type_mcc",
        "0.3.0",
    ),
    (
        "GwasConfig",
        "consistent_test_type_mac_threshold",
        "consistent_test_type_mac",
        "0.3.0",
    ),
    (
        "GwasConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
    ("WgrConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("WgrConfig", "phenotype_data_path", "phenotype_data", "0.3.0"),
    ("WgrConfig", "covariate_data_path", "covariate_data", "0.3.0"),
    ("WgrConfig", "output_path", "output", "0.3.0"),
    ("WgrConfig", "phenotype_list_file", "phenotype_list", "0.3.0"),
    ("WgrConfig", "load_fold_assignments_path", "load_fold_assignments", "0.3.0"),
    (
        "WgrConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
    ("MetaConfig", "output_path", "output", "0.3.0"),
    ("MetaConfig", "phenotype_list_file", "phenotype_list", "0.3.0"),
    (
        "MetaConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
    ("PcaConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("PcaConfig", "output_path", "output", "0.3.0"),
    ("PcaConfig", "sample_list_file", "sample_list", "0.3.0"),
    ("PcaConfig", "variants_file", "variants", "0.3.0"),
    ("ProjectionConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("ProjectionConfig", "loadings_path", "loadings", "0.3.0"),
    ("ProjectionConfig", "output_path", "output", "0.3.0"),
    ("ProjectionConfig", "sample_list_file", "sample_list", "0.3.0"),
    (
        "ProjectionConfig",
        "reference_genetic_data_path",
        "reference_genetic_data",
        "0.3.0",
    ),
    ("ProjectionConfig", "reference_sample_list_file", "reference_sample_list", "0.3.0"),
    ("GrmConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("GrmConfig", "output_path", "output", "0.3.0"),
    ("GrmConfig", "sample_list_file", "sample_list", "0.3.0"),
    ("GrmConfig", "variants_file", "variants", "0.3.0"),
    ("GrmConfig", "max_missing_rate", "max_missing", "0.3.0"),
    ("GrmConfig", "num_screen_markers", "screen_markers", "0.3.0"),
    ("GrmConfig", "set_diagonal_one", "diagonal_one", "0.3.0"),
    ("KingConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("KingConfig", "output_path", "output", "0.3.0"),
    ("KingConfig", "sample_list_file", "sample_list", "0.3.0"),
    ("KingConfig", "variants_file", "variants", "0.3.0"),
    ("ConvertConfig", "output_path", "output", "0.3.0"),
    ("ConvertConfig", "input_format", "from", "0.3.0"),
    ("ConvertConfig", "input_path", "input", "0.3.0"),
    ("ConvertConfig", "bed_path", "bed", "0.3.0"),
    ("ConvertConfig", "bim_path", "bim", "0.3.0"),
    ("ConvertConfig", "fam_path", "fam", "0.3.0"),
    ("ConvertConfig", "variant_list_file", "variant_list", "0.3.0"),
    ("ConvertConfig", "max_missingness", "max_missing", "0.3.0"),
    ("ConvertConfig", "min_hwe_pvalue", "min_hwe", "0.3.0"),
    ("ConvertConfig", "filter_sample_set_file", "filter_samples", "0.3.0"),
    (
        "ConvertConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
    ("ConvertConfig", "sample_sets", "sample_set", "0.3.0"),
    ("ConvertConfig", "covariate_data_path", "covariate_data", "0.3.0"),
    ("ConvertConfig", "reference_path", "reference", "0.3.0"),
    ("VariantFilterConfig", "input_path", "input", "0.3.0"),
    ("VariantFilterConfig", "output_path", "output", "0.3.0"),
    ("VariantFilterConfig", "include_samples_file", "include_samples", "0.3.0"),
    ("VariantFilterConfig", "exclude_samples_file", "exclude_samples", "0.3.0"),
    ("VariantFilterConfig", "variant_list_file", "variant_list", "0.3.0"),
    ("VariantFilterConfig", "max_missingness", "max_missing", "0.3.0"),
    ("VariantFilterConfig", "min_hwe_pvalue", "min_hwe", "0.3.0"),
    ("VariantFilterConfig", "qc_samples_file", "qc_samples", "0.3.0"),
    (
        "VariantFilterConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
    ("BurdenConfig", "dataset_path", "input", "0.3.0"),
    ("BurdenConfig", "burden_path", "burdens", "0.3.0"),
    ("BurdenConfig", "output_path", "output", "0.3.0"),
    ("LdConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("LdConfig", "output_path", "output", "0.3.0"),
    ("LdConfig", "pack_mode", "ld_pack_mode", "0.3.0"),
    ("LdConfig", "index_variants", "index_variant", "0.3.0"),
    ("LdPruneConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("LdPruneConfig", "output_path", "output", "0.3.0"),
    ("LdPruneConfig", "pack_mode", "ld_pack_mode", "0.3.0"),
    ("LdClumpConfig", "genetic_data_path", "genetic_data", "0.3.0"),
    ("LdClumpConfig", "output_path", "output", "0.3.0"),
    ("PhenoAssocConfig", "predictor_data_path", "predictor_data", "0.3.0"),
    ("PhenoAssocConfig", "response_data_path", "response_data", "0.3.0"),
    ("PhenoAssocConfig", "output_path", "output", "0.3.0"),
    ("PhenoAssocConfig", "covariate_data_path", "covariate_data", "0.3.0"),
    (
        "PhenoAssocConfig",
        "resource_profile_interval_seconds",
        "resource_profile_interval",
        "0.3.0",
    ),
];
fn warn_deprecated(
    py: Python<'_>,
    old: &str,
    canonical: &str,
    remove_in: &str,
) -> PyResult<()> {
    py.import("warnings")?
        .call_method1(
            "warn",
            (
                format!("{old} is deprecated; use {canonical} (removal in {remove_in})"),
                py.get_type::<PyDeprecationWarning>(),
            ),
        )?;
    Ok(())
}
/// Canonical names present in one constructor call. `supplied` is parallel
/// to `names`: a positional or keyword (including a deprecated alias that
/// resolved to the canonical name) is present even when the value equals
/// the default. Globals and annotation fields are dropped by name.
pub fn record_explicit(names: &[&str], supplied: &[bool]) -> BTreeSet<String> {
    names
        .iter()
        .zip(supplied)
        .filter(|(_, present)| **present)
        .map(|(name, _)| (*name).to_string())
        .filter(|name| {
            !matches!(
                name.as_str(), "threads" | "log" | "no_log" | "quiet" | "run_id" |
                "description" | "tags"
            )
        })
        .collect()
}
fn take_argument<'py>(
    py: Python<'py>,
    args: &Bound<'py, PyTuple>,
    kwargs: &Bound<'py, PyDict>,
    position: Option<usize>,
    canonical: &str,
    aliases: &[(&str, &str)],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let positional = position
        .filter(|position| *position < args.len())
        .map(|position| args.get_item(position))
        .transpose()?;
    let canonical_value = kwargs.get_item(canonical)?;
    let mut deprecated = None;
    for (alias, remove_in) in aliases {
        if let Some(value) = kwargs.get_item(*alias)? {
            if deprecated.is_some() {
                return Err(
                    PyTypeError::new_err(
                        format!("multiple deprecated aliases supplied for '{canonical}'"),
                    ),
                );
            }
            deprecated = Some((value, *alias, *remove_in));
        }
    }
    if positional.is_some() && canonical_value.is_some() {
        return Err(
            PyTypeError::new_err(format!("{canonical} supplied by position and keyword")),
        );
    }
    if (positional.is_some() || canonical_value.is_some()) && deprecated.is_some() {
        return Err(
            PyTypeError::new_err(
                format!(
                    "canonical '{canonical}' and deprecated alias cannot be supplied together"
                ),
            ),
        );
    }
    if canonical_value.is_some() {
        kwargs.del_item(canonical)?;
    }
    for (alias, _) in aliases {
        if kwargs.contains(*alias)? {
            kwargs.del_item(*alias)?;
        }
    }
    if let Some((value, alias, remove_in)) = deprecated {
        warn_deprecated(py, alias, canonical, remove_in)?;
        return Ok((!value.is_none()).then_some(value));
    }
    Ok(positional.or(canonical_value))
}
fn sorted_kv_display_strings<V: std::fmt::Display>(
    values: &HashMap<String, V>,
) -> Vec<String> {
    let mut values = values.iter().collect::<Vec<_>>();
    values.sort_by(|left, right| left.0.cmp(right.0));
    values.into_iter().map(|(key, value)| format!("{key}={value}")).collect()
}
fn parse_value_enum<T: ValueEnum>(value: &str, field: &str) -> PyResult<T> {
    T::from_str(value, false)
        .map_err(|_| {
            let accepted = T::value_variants()
                .iter()
                .filter_map(|variant| variant.to_possible_value())
                .map(|value| value.get_name().to_string())
                .collect::<Vec<_>>();
            PyValueError::new_err(
                format!("{field} must be one of {accepted:?}, got '{value}'"),
            )
        })
}
fn validate_string_choice(field: &str, value: &str, choices: &[&str]) -> PyResult<()> {
    if choices.contains(&value) {
        Ok(())
    } else {
        Err(
            PyValueError::new_err(
                format!("{field} must be one of {choices:?}, got '{value}'"),
            ),
        )
    }
}
/// A `str`, `int` or `float` parsed through `T`'s `FromStr`, stored as
/// `T`'s `Display` spelling.
#[allow(dead_code)]
fn canonical_from_str<T>(value: &Bound<'_, PyAny>, field: &str) -> PyResult<String>
where
    T: std::str::FromStr + std::fmt::Display,
    T::Err: std::fmt::Display,
{
    let text = if let Ok(text) = value.extract::<String>() {
        text
    } else if value.is_instance_of::<pyo3::types::PyBool>() {
        return Err(
            PyTypeError::new_err(
                format!("{field} must be a number or a string, got a bool"),
            ),
        );
    } else if let Ok(number) = value.extract::<f64>() {
        number.to_string()
    } else {
        return Err(
            PyTypeError::new_err(format!("{field} must be a number or a string")),
        );
    };
    text.parse::<T>()
        .map(|parsed| parsed.to_string())
        .map_err(|error| PyValueError::new_err(format!("{field}: {error}")))
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct GwasConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub phenotype_data: String,
    #[pyo3(get)]
    pub covariate_data: Option<String>,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub phenotype_list: Option<String>,
    #[pyo3(get)]
    pub phenotypes: Option<Vec<String>>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub prefetch_depth: usize,
    #[pyo3(get)]
    pub prefetch_read_concurrency: usize,
    #[pyo3(get)]
    pub phenotype_batch_size: Option<usize>,
    #[pyo3(get)]
    pub memory_budget: Option<String>,
    #[pyo3(get)]
    pub loco_root: Option<String>,
    #[pyo3(get)]
    pub loco_root_override: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub allow_missing_loco_offsets: bool,
    #[pyo3(get)]
    pub binary_correction: String,
    #[pyo3(get)]
    pub firth_threshold: f64,
    #[pyo3(get)]
    pub spa_pthresh: f64,
    #[pyo3(get)]
    pub fet_max_mac: u32,
    #[pyo3(get)]
    pub fet_max_emcc: f64,
    #[pyo3(get)]
    pub common_carrier_threshold: u64,
    #[pyo3(get)]
    pub firth_sparse_mac_threshold: u64,
    #[pyo3(get)]
    pub min_qt_samples: u32,
    #[pyo3(get)]
    pub fet_min_cell_count: u32,
    #[pyo3(get)]
    pub always_fisher_exact: bool,
    #[pyo3(get)]
    pub covariate_preflight_auto_remediate: bool,
    #[pyo3(get)]
    pub allow_missing_covariates: bool,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub covariates: Option<Vec<String>>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub trait_type: Option<String>,
    #[pyo3(get)]
    pub working_dir: String,
    #[pyo3(get)]
    pub consistent_test_type_across_sample_sets: bool,
    #[pyo3(get)]
    pub consistent_test_type_mcc: u32,
    #[pyo3(get)]
    pub consistent_test_type_mac: u32,
    #[pyo3(get)]
    pub consistent_test_type_p_threshold: Option<f64>,
    #[pyo3(get)]
    pub consistent_test_type_trigger_mcc: u32,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub sample_id_column: String,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub min_effective_mac_filter: Option<u32>,
    #[pyo3(get)]
    pub max_effective_mac_filter: Option<u32>,
    #[pyo3(get)]
    pub min_case_count: Option<u32>,
    #[pyo3(get)]
    pub min_case_count_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub min_control_count: Option<u32>,
    #[pyo3(get)]
    pub min_control_count_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub min_mac_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub max_mac_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub min_maf_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub max_maf_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub max_missing_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub variant_list_override: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub meta_output_dir: Option<String>,
    #[pyo3(get)]
    pub meta_method: String,
    #[pyo3(get)]
    pub meta_min_cohorts: usize,
    #[pyo3(get)]
    pub meta_require_all_cohorts: bool,
    #[pyo3(get)]
    pub meta_min_cohort_mcc: u32,
    #[pyo3(get)]
    pub meta_min_mcc: u32,
    #[pyo3(get)]
    pub meta_min_mac: u32,
    #[pyo3(get)]
    pub meta_regression_types: String,
    #[pyo3(get)]
    pub meta_compaction_workers: usize,
    #[pyo3(get)]
    pub variant_covariates: Vec<String>,
    #[pyo3(get)]
    pub output_schema: Option<Vec<String>>,
    #[pyo3(get)]
    pub output_schema_allow_partial: bool,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl GwasConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, phenotype_data, output, /, *, covariate_data=None, phenotype_list=None, phenotypes=None, block_size=20000, prefetch_depth=0, prefetch_read_concurrency=0, phenotype_batch_size=None, memory_budget=None, loco_root=None, loco_root_override=None, allow_missing_loco_offsets=False, binary_correction=\"firth\", firth_threshold=0.05, spa_pthresh=0.05, fet_max_mac=100, fet_max_emcc=3.0, common_carrier_threshold=1000, firth_sparse_mac_threshold=50, min_qt_samples=3, fet_min_cell_count=0, always_fisher_exact=False, covariate_preflight_auto_remediate=False, allow_missing_covariates=False, sample_set_config=None, sample_set=None, covariates=None, write_mode=\"error-if-exists\", variant_list=None, target_chromosomes=None, trait_type=None, working_dir=\"/tmp/empiroar/gwas\", consistent_test_type_across_sample_sets=False, consistent_test_type_mcc=5, consistent_test_type_mac=100, consistent_test_type_p_threshold=None, consistent_test_type_trigger_mcc=25, run_id=None, description=None, tags=None, resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, sample_id_column=\"person_id\", min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, min_effective_mac_filter=None, max_effective_mac_filter=None, min_case_count=None, min_case_count_override=None, min_control_count=None, min_control_count_override=None, min_mac_override=None, max_mac_override=None, min_maf_override=None, max_maf_override=None, max_missing_override=None, variant_list_override=None, meta_output_dir=None, meta_method=\"IVW_FE\", meta_min_cohorts=2, meta_require_all_cohorts=False, meta_min_cohort_mcc=5, meta_min_mcc=0, meta_min_mac=100, meta_regression_types=\"LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression\", meta_compaction_workers=2, variant_covariates=[], output_schema=None, output_schema_allow_partial=False, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "GwasConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (phenotype_data_explicit, phenotype_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "phenotype_data",
                &[("phenotype_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'phenotype_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (covariate_data_explicit, covariate_data): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "covariate_data",
                &[("covariate_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (phenotype_list_explicit, phenotype_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_list",
                &[("phenotype_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (phenotypes_explicit, phenotypes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotypes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::GWAS_BLOCK_SIZE,
                },
            )
        };
        let (prefetch_depth_explicit, prefetch_depth): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prefetch_depth",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (
            prefetch_read_concurrency_explicit,
            prefetch_read_concurrency,
        ): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prefetch_read_concurrency",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (
            phenotype_batch_size_explicit,
            phenotype_batch_size,
        ): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_batch_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (memory_budget_explicit, memory_budget): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "memory_budget", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(
                            canonical_from_str::<
                                empiroar::gwas::run::MemoryBudget,
                            >(&value, "memory_budget")?,
                        )
                    }
                    _ => None,
                },
            )
        };
        let (loco_root_explicit, loco_root): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "loco_root", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(
                            crate::input_ref::extract_input_path(
                                &value,
                                "GwasConfig",
                                "loco_root",
                                &["WgrResults"],
                                &mut input_refs,
                            )?,
                        )
                    }
                    _ => None,
                },
            )
        };
        let (
            loco_root_override_explicit,
            loco_root_override,
        ): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "loco_root_override",
                &[("loco_root_overrides", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            allow_missing_loco_offsets_explicit,
            allow_missing_loco_offsets,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "allow_missing_loco_offsets",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (binary_correction_explicit, binary_correction): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "binary_correction",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "firth".to_string(),
                },
            )
        };
        let (firth_threshold_explicit, firth_threshold): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "firth_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GWAS_FIRTH_THRESHOLD,
                },
            )
        };
        let (spa_pthresh_explicit, spa_pthresh): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "spa_pthresh", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.05,
                },
            )
        };
        let (fet_max_mac_explicit, fet_max_mac): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "fet_max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::GWAS_FET_MAX_MAC,
                },
            )
        };
        let (fet_max_emcc_explicit, fet_max_emcc): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "fet_max_emcc", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GWAS_FET_MAX_EMCC,
                },
            )
        };
        let (common_carrier_threshold_explicit, common_carrier_threshold): (bool, u64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "common_carrier_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => 1000,
                },
            )
        };
        let (
            firth_sparse_mac_threshold_explicit,
            firth_sparse_mac_threshold,
        ): (bool, u64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "firth_sparse_mac_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => embed_defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
                },
            )
        };
        let (min_qt_samples_explicit, min_qt_samples): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_qt_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::MIN_QT_SAMPLES,
                },
            )
        };
        let (fet_min_cell_count_explicit, fet_min_cell_count): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "fet_min_cell_count",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::GWAS_MIN_CELL_COUNT,
                },
            )
        };
        let (always_fisher_exact_explicit, always_fisher_exact): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "always_fisher_exact",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            covariate_preflight_auto_remediate_explicit,
            covariate_preflight_auto_remediate,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "covariate_preflight_auto_remediate",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            allow_missing_covariates_explicit,
            allow_missing_covariates,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "allow_missing_covariates",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set",
                &[("sample_sets", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (covariates_explicit, covariates): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "covariates", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_list",
                &[("variant_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (trait_type_explicit, trait_type): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "trait_type", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (working_dir_explicit, working_dir): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "working_dir", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::GWAS_WORKING_DIR).to_string(),
                },
            )
        };
        let (
            consistent_test_type_across_sample_sets_explicit,
            consistent_test_type_across_sample_sets,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "consistent_test_type_across_sample_sets",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (consistent_test_type_mcc_explicit, consistent_test_type_mcc): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "consistent_test_type_mcc",
                &[("consistent_test_type_mcc_threshold", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MCC,
                },
            )
        };
        let (consistent_test_type_mac_explicit, consistent_test_type_mac): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "consistent_test_type_mac",
                &[("consistent_test_type_mac_threshold", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MAC,
                },
            )
        };
        let (
            consistent_test_type_p_threshold_explicit,
            consistent_test_type_p_threshold,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "consistent_test_type_p_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            consistent_test_type_trigger_mcc_explicit,
            consistent_test_type_trigger_mcc,
        ): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "consistent_test_type_trigger_mcc",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GWAS_RESOURCE_PROFILE_INTERVAL,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_id_column_explicit, sample_id_column): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_id_column",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::GWAS_SAMPLE_ID_COLUMN).to_string(),
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_missing", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            min_effective_mac_filter_explicit,
            min_effective_mac_filter,
        ): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_effective_mac_filter",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (
            max_effective_mac_filter_explicit,
            max_effective_mac_filter,
        ): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_effective_mac_filter",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_case_count_explicit, min_case_count): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_case_count",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (
            min_case_count_override_explicit,
            min_case_count_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_case_count_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (min_control_count_explicit, min_control_count): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_control_count",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (
            min_control_count_override_explicit,
            min_control_count_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_control_count_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            min_mac_override_explicit,
            min_mac_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_mac_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_mac_override_explicit,
            max_mac_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_mac_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            min_maf_override_explicit,
            min_maf_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_maf_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_maf_override_explicit,
            max_maf_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_maf_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_missing_override_explicit,
            max_missing_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_missing_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            variant_list_override_explicit,
            variant_list_override,
        ): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_list_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (meta_output_dir_explicit, meta_output_dir): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_output_dir",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (meta_method_explicit, meta_method): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "meta_method", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("IVW_FE").to_string(),
                },
            )
        };
        let (meta_min_cohorts_explicit, meta_min_cohorts): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_min_cohorts",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 2,
                },
            )
        };
        let (
            meta_require_all_cohorts_explicit,
            meta_require_all_cohorts,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_require_all_cohorts",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (meta_min_cohort_mcc_explicit, meta_min_cohort_mcc): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_min_cohort_mcc",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 5,
                },
            )
        };
        let (meta_min_mcc_explicit, meta_min_mcc): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "meta_min_mcc", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 0,
                },
            )
        };
        let (meta_min_mac_explicit, meta_min_mac): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "meta_min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 100,
                },
            )
        };
        let (meta_regression_types_explicit, meta_regression_types): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_regression_types",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::META_REGRESSION_TYPES).to_string(),
                },
            )
        };
        let (meta_compaction_workers_explicit, meta_compaction_workers): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "meta_compaction_workers",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 2,
                },
            )
        };
        let (variant_covariates_explicit, variant_covariates): (bool, Vec<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_covariates",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => Vec::new(),
                },
            )
        };
        let (output_schema_explicit, output_schema): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "output_schema", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<Vec<String>>>()?,
                    None => None,
                },
            )
        };
        let (
            output_schema_allow_partial_explicit,
            output_schema_allow_partial,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "output_schema_allow_partial",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<
            empiroar::cli::args::BinaryCorrection,
        >(&binary_correction, "binary_correction")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if let Some(value) = trait_type.as_deref() {
            validate_string_choice("trait_type", value, &["binary", "quantitative"])?;
        }
        empiroar::cli::validate::parse_probability_open_0_1(&spa_pthresh.to_string())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        empiroar::cli::validate::parse_firth_threshold(&firth_threshold.to_string())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        empiroar::cli::validate::parse_named_non_negative_f64(
                &fet_max_emcc.to_string(),
                "fet_max_emcc",
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if meta_min_cohorts < 1 {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "meta min-cohorts must be at least 1",
                ),
            );
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "GwasConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[
                ("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"]),
                ("loco_root", loco_root.as_deref(), &["WgrResults"]),
            ],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "phenotype_data",
                "covariate_data",
                "output",
                "phenotype_list",
                "phenotypes",
                "block_size",
                "prefetch_depth",
                "prefetch_read_concurrency",
                "phenotype_batch_size",
                "memory_budget",
                "loco_root",
                "loco_root_override",
                "allow_missing_loco_offsets",
                "binary_correction",
                "firth_threshold",
                "spa_pthresh",
                "fet_max_mac",
                "fet_max_emcc",
                "common_carrier_threshold",
                "firth_sparse_mac_threshold",
                "min_qt_samples",
                "fet_min_cell_count",
                "always_fisher_exact",
                "covariate_preflight_auto_remediate",
                "allow_missing_covariates",
                "sample_set_config",
                "sample_set",
                "covariates",
                "write_mode",
                "variant_list",
                "target_chromosomes",
                "trait_type",
                "working_dir",
                "consistent_test_type_across_sample_sets",
                "consistent_test_type_mcc",
                "consistent_test_type_mac",
                "consistent_test_type_p_threshold",
                "consistent_test_type_trigger_mcc",
                "run_id",
                "description",
                "tags",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "sample_id_column",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "min_effective_mac_filter",
                "max_effective_mac_filter",
                "min_case_count",
                "min_case_count_override",
                "min_control_count",
                "min_control_count_override",
                "min_mac_override",
                "max_mac_override",
                "min_maf_override",
                "max_maf_override",
                "max_missing_override",
                "variant_list_override",
                "meta_output_dir",
                "meta_method",
                "meta_min_cohorts",
                "meta_require_all_cohorts",
                "meta_min_cohort_mcc",
                "meta_min_mcc",
                "meta_min_mac",
                "meta_regression_types",
                "meta_compaction_workers",
                "variant_covariates",
                "output_schema",
                "output_schema_allow_partial",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                phenotype_data_explicit,
                covariate_data_explicit,
                output_explicit,
                phenotype_list_explicit,
                phenotypes_explicit,
                block_size_explicit,
                prefetch_depth_explicit,
                prefetch_read_concurrency_explicit,
                phenotype_batch_size_explicit,
                memory_budget_explicit,
                loco_root_explicit,
                loco_root_override_explicit,
                allow_missing_loco_offsets_explicit,
                binary_correction_explicit,
                firth_threshold_explicit,
                spa_pthresh_explicit,
                fet_max_mac_explicit,
                fet_max_emcc_explicit,
                common_carrier_threshold_explicit,
                firth_sparse_mac_threshold_explicit,
                min_qt_samples_explicit,
                fet_min_cell_count_explicit,
                always_fisher_exact_explicit,
                covariate_preflight_auto_remediate_explicit,
                allow_missing_covariates_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                covariates_explicit,
                write_mode_explicit,
                variant_list_explicit,
                target_chromosomes_explicit,
                trait_type_explicit,
                working_dir_explicit,
                consistent_test_type_across_sample_sets_explicit,
                consistent_test_type_mcc_explicit,
                consistent_test_type_mac_explicit,
                consistent_test_type_p_threshold_explicit,
                consistent_test_type_trigger_mcc_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                sample_id_column_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                min_effective_mac_filter_explicit,
                max_effective_mac_filter_explicit,
                min_case_count_explicit,
                min_case_count_override_explicit,
                min_control_count_explicit,
                min_control_count_override_explicit,
                min_mac_override_explicit,
                max_mac_override_explicit,
                min_maf_override_explicit,
                max_maf_override_explicit,
                max_missing_override_explicit,
                variant_list_override_explicit,
                meta_output_dir_explicit,
                meta_method_explicit,
                meta_min_cohorts_explicit,
                meta_require_all_cohorts_explicit,
                meta_min_cohort_mcc_explicit,
                meta_min_mcc_explicit,
                meta_min_mac_explicit,
                meta_regression_types_explicit,
                meta_compaction_workers_explicit,
                variant_covariates_explicit,
                output_schema_explicit,
                output_schema_allow_partial_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            phenotype_data,
            covariate_data,
            output,
            phenotype_list,
            phenotypes,
            block_size,
            prefetch_depth,
            prefetch_read_concurrency,
            phenotype_batch_size,
            memory_budget,
            loco_root,
            loco_root_override,
            allow_missing_loco_offsets,
            binary_correction,
            firth_threshold,
            spa_pthresh,
            fet_max_mac,
            fet_max_emcc,
            common_carrier_threshold,
            firth_sparse_mac_threshold,
            min_qt_samples,
            fet_min_cell_count,
            always_fisher_exact,
            covariate_preflight_auto_remediate,
            allow_missing_covariates,
            sample_set_config,
            sample_set,
            covariates,
            write_mode,
            variant_list,
            target_chromosomes,
            trait_type,
            working_dir,
            consistent_test_type_across_sample_sets,
            consistent_test_type_mcc,
            consistent_test_type_mac,
            consistent_test_type_p_threshold,
            consistent_test_type_trigger_mcc,
            run_id,
            description,
            tags,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            sample_id_column,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            min_effective_mac_filter,
            max_effective_mac_filter,
            min_case_count,
            min_case_count_override,
            min_control_count,
            min_control_count_override,
            min_mac_override,
            max_mac_override,
            min_maf_override,
            max_maf_override,
            max_missing_override,
            variant_list_override,
            meta_output_dir,
            meta_method,
            meta_min_cohorts,
            meta_require_all_cohorts,
            meta_min_cohort_mcc,
            meta_min_mcc,
            meta_min_mac,
            meta_regression_types,
            meta_compaction_workers,
            variant_covariates,
            output_schema,
            output_schema_allow_partial,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("phenotype_data", self.phenotype_data.clone())?;
        dict.set_item("covariate_data", self.covariate_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("phenotype_list", self.phenotype_list.clone())?;
        dict.set_item("phenotypes", self.phenotypes.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("prefetch_depth", self.prefetch_depth)?;
        dict.set_item("prefetch_read_concurrency", self.prefetch_read_concurrency)?;
        dict.set_item("phenotype_batch_size", self.phenotype_batch_size)?;
        dict.set_item("memory_budget", self.memory_budget.clone())?;
        dict.set_item("loco_root", self.loco_root.clone())?;
        dict.set_item("loco_root_override", self.loco_root_override.clone())?;
        dict.set_item("allow_missing_loco_offsets", self.allow_missing_loco_offsets)?;
        dict.set_item("binary_correction", self.binary_correction.clone())?;
        dict.set_item("firth_threshold", self.firth_threshold)?;
        dict.set_item("spa_pthresh", self.spa_pthresh)?;
        dict.set_item("fet_max_mac", self.fet_max_mac)?;
        dict.set_item("fet_max_emcc", self.fet_max_emcc)?;
        dict.set_item("common_carrier_threshold", self.common_carrier_threshold)?;
        dict.set_item("firth_sparse_mac_threshold", self.firth_sparse_mac_threshold)?;
        dict.set_item("min_qt_samples", self.min_qt_samples)?;
        dict.set_item("fet_min_cell_count", self.fet_min_cell_count)?;
        dict.set_item("always_fisher_exact", self.always_fisher_exact)?;
        dict.set_item(
            "covariate_preflight_auto_remediate",
            self.covariate_preflight_auto_remediate,
        )?;
        dict.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("covariates", self.covariates.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("trait_type", self.trait_type.clone())?;
        dict.set_item("working_dir", self.working_dir.clone())?;
        dict.set_item(
            "consistent_test_type_across_sample_sets",
            self.consistent_test_type_across_sample_sets,
        )?;
        dict.set_item("consistent_test_type_mcc", self.consistent_test_type_mcc)?;
        dict.set_item("consistent_test_type_mac", self.consistent_test_type_mac)?;
        dict.set_item(
            "consistent_test_type_p_threshold",
            self.consistent_test_type_p_threshold,
        )?;
        dict.set_item(
            "consistent_test_type_trigger_mcc",
            self.consistent_test_type_trigger_mcc,
        )?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("sample_id_column", self.sample_id_column.clone())?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("min_effective_mac_filter", self.min_effective_mac_filter)?;
        dict.set_item("max_effective_mac_filter", self.max_effective_mac_filter)?;
        dict.set_item("min_case_count", self.min_case_count)?;
        dict.set_item("min_case_count_override", self.min_case_count_override.clone())?;
        dict.set_item("min_control_count", self.min_control_count)?;
        dict.set_item(
            "min_control_count_override",
            self.min_control_count_override.clone(),
        )?;
        dict.set_item("min_mac_override", self.min_mac_override.clone())?;
        dict.set_item("max_mac_override", self.max_mac_override.clone())?;
        dict.set_item("min_maf_override", self.min_maf_override.clone())?;
        dict.set_item("max_maf_override", self.max_maf_override.clone())?;
        dict.set_item("max_missing_override", self.max_missing_override.clone())?;
        dict.set_item("variant_list_override", self.variant_list_override.clone())?;
        dict.set_item("meta_output_dir", self.meta_output_dir.clone())?;
        dict.set_item("meta_method", self.meta_method.clone())?;
        dict.set_item("meta_min_cohorts", self.meta_min_cohorts)?;
        dict.set_item("meta_require_all_cohorts", self.meta_require_all_cohorts)?;
        dict.set_item("meta_min_cohort_mcc", self.meta_min_cohort_mcc)?;
        dict.set_item("meta_min_mcc", self.meta_min_mcc)?;
        dict.set_item("meta_min_mac", self.meta_min_mac)?;
        dict.set_item("meta_regression_types", self.meta_regression_types.clone())?;
        dict.set_item("meta_compaction_workers", self.meta_compaction_workers)?;
        dict.set_item("variant_covariates", self.variant_covariates.clone())?;
        dict.set_item("output_schema", self.output_schema.clone())?;
        dict.set_item("output_schema_allow_partial", self.output_schema_allow_partial)?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.phenotype_data.clone()
            .into_py_any(py) ?, self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("covariate_data", self.covariate_data.clone())?;
        kwargs.set_item("phenotype_list", self.phenotype_list.clone())?;
        kwargs.set_item("phenotypes", self.phenotypes.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("prefetch_depth", self.prefetch_depth)?;
        kwargs.set_item("prefetch_read_concurrency", self.prefetch_read_concurrency)?;
        kwargs.set_item("phenotype_batch_size", self.phenotype_batch_size)?;
        kwargs.set_item("memory_budget", self.memory_budget.clone())?;
        kwargs.set_item("loco_root", self.loco_root.clone())?;
        kwargs.set_item("loco_root_override", self.loco_root_override.clone())?;
        kwargs.set_item("allow_missing_loco_offsets", self.allow_missing_loco_offsets)?;
        kwargs.set_item("binary_correction", self.binary_correction.clone())?;
        kwargs.set_item("firth_threshold", self.firth_threshold)?;
        kwargs.set_item("spa_pthresh", self.spa_pthresh)?;
        kwargs.set_item("fet_max_mac", self.fet_max_mac)?;
        kwargs.set_item("fet_max_emcc", self.fet_max_emcc)?;
        kwargs.set_item("common_carrier_threshold", self.common_carrier_threshold)?;
        kwargs.set_item("firth_sparse_mac_threshold", self.firth_sparse_mac_threshold)?;
        kwargs.set_item("min_qt_samples", self.min_qt_samples)?;
        kwargs.set_item("fet_min_cell_count", self.fet_min_cell_count)?;
        kwargs.set_item("always_fisher_exact", self.always_fisher_exact)?;
        kwargs
            .set_item(
                "covariate_preflight_auto_remediate",
                self.covariate_preflight_auto_remediate,
            )?;
        kwargs.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("covariates", self.covariates.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("trait_type", self.trait_type.clone())?;
        kwargs.set_item("working_dir", self.working_dir.clone())?;
        kwargs
            .set_item(
                "consistent_test_type_across_sample_sets",
                self.consistent_test_type_across_sample_sets,
            )?;
        kwargs.set_item("consistent_test_type_mcc", self.consistent_test_type_mcc)?;
        kwargs.set_item("consistent_test_type_mac", self.consistent_test_type_mac)?;
        kwargs
            .set_item(
                "consistent_test_type_p_threshold",
                self.consistent_test_type_p_threshold,
            )?;
        kwargs
            .set_item(
                "consistent_test_type_trigger_mcc",
                self.consistent_test_type_trigger_mcc,
            )?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("sample_id_column", self.sample_id_column.clone())?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("min_effective_mac_filter", self.min_effective_mac_filter)?;
        kwargs.set_item("max_effective_mac_filter", self.max_effective_mac_filter)?;
        kwargs.set_item("min_case_count", self.min_case_count)?;
        kwargs
            .set_item("min_case_count_override", self.min_case_count_override.clone())?;
        kwargs.set_item("min_control_count", self.min_control_count)?;
        kwargs
            .set_item(
                "min_control_count_override",
                self.min_control_count_override.clone(),
            )?;
        kwargs.set_item("min_mac_override", self.min_mac_override.clone())?;
        kwargs.set_item("max_mac_override", self.max_mac_override.clone())?;
        kwargs.set_item("min_maf_override", self.min_maf_override.clone())?;
        kwargs.set_item("max_maf_override", self.max_maf_override.clone())?;
        kwargs.set_item("max_missing_override", self.max_missing_override.clone())?;
        kwargs.set_item("variant_list_override", self.variant_list_override.clone())?;
        kwargs.set_item("meta_output_dir", self.meta_output_dir.clone())?;
        kwargs.set_item("meta_method", self.meta_method.clone())?;
        kwargs.set_item("meta_min_cohorts", self.meta_min_cohorts)?;
        kwargs.set_item("meta_require_all_cohorts", self.meta_require_all_cohorts)?;
        kwargs.set_item("meta_min_cohort_mcc", self.meta_min_cohort_mcc)?;
        kwargs.set_item("meta_min_mcc", self.meta_min_mcc)?;
        kwargs.set_item("meta_min_mac", self.meta_min_mac)?;
        kwargs.set_item("meta_regression_types", self.meta_regression_types.clone())?;
        kwargs.set_item("meta_compaction_workers", self.meta_compaction_workers)?;
        kwargs.set_item("variant_covariates", self.variant_covariates.clone())?;
        kwargs.set_item("output_schema", self.output_schema.clone())?;
        kwargs
            .set_item("output_schema_allow_partial", self.output_schema_allow_partial)?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::gwas_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Gwas)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Gwas).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "GwasConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(phenotype_data_path)]
    fn deprecated_phenotype_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(
            py,
            "GwasConfig.phenotype_data_path",
            "phenotype_data",
            "0.3.0",
        )?;
        Ok(self.phenotype_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "GwasConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(covariate_data_path)]
    fn deprecated_covariate_data_path(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "GwasConfig.covariate_data_path",
            "covariate_data",
            "0.3.0",
        )?;
        Ok(self.covariate_data.clone())
    }
    #[getter(phenotype_list_file)]
    fn deprecated_phenotype_list_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "GwasConfig.phenotype_list_file",
            "phenotype_list",
            "0.3.0",
        )?;
        Ok(self.phenotype_list.clone())
    }
    #[getter(loco_root_overrides)]
    fn deprecated_loco_root_overrides(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<HashMap<String, String>>> {
        warn_deprecated(
            py,
            "GwasConfig.loco_root_overrides",
            "loco_root_override",
            "0.3.0",
        )?;
        Ok(self.loco_root_override.clone())
    }
    #[getter(sample_sets)]
    fn deprecated_sample_sets(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<HashMap<String, String>>> {
        warn_deprecated(py, "GwasConfig.sample_sets", "sample_set", "0.3.0")?;
        Ok(self.sample_set.clone())
    }
    #[getter(variant_list_file)]
    fn deprecated_variant_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "GwasConfig.variant_list_file", "variant_list", "0.3.0")?;
        Ok(self.variant_list.clone())
    }
    #[getter(consistent_test_type_mcc_threshold)]
    fn deprecated_consistent_test_type_mcc_threshold(
        &self,
        py: Python<'_>,
    ) -> PyResult<u32> {
        warn_deprecated(
            py,
            "GwasConfig.consistent_test_type_mcc_threshold",
            "consistent_test_type_mcc",
            "0.3.0",
        )?;
        Ok(self.consistent_test_type_mcc.clone())
    }
    #[getter(consistent_test_type_mac_threshold)]
    fn deprecated_consistent_test_type_mac_threshold(
        &self,
        py: Python<'_>,
    ) -> PyResult<u32> {
        warn_deprecated(
            py,
            "GwasConfig.consistent_test_type_mac_threshold",
            "consistent_test_type_mac",
            "0.3.0",
        )?;
        Ok(self.consistent_test_type_mac.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "GwasConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
}
impl GwasConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::GwasArgs> {
        let mut args = empiroar::cli::GwasArgs::with_required_paths(
            self.genetic_data.clone(),
            self.phenotype_data.clone(),
            self.output.clone(),
        );
        args.covariate_data = self.covariate_data.clone();
        args.phenotype_list = self.phenotype_list.clone();
        args.phenotypes = self.phenotypes.as_ref().map(|values| values.join(","));
        args.block_size = self.block_size.clone();
        args.prefetch_depth = self.prefetch_depth.clone();
        args.prefetch_read_concurrency = self.prefetch_read_concurrency.clone();
        args.phenotype_batch_size = self.phenotype_batch_size.clone();
        args.memory_budget = self
            .memory_budget
            .as_deref()
            .map(str::parse::<empiroar::gwas::run::MemoryBudget>)
            .transpose()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.loco_root = self.loco_root.clone();
        args.loco_root_override = self
            .loco_root_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.allow_missing_loco_offsets = self.allow_missing_loco_offsets.clone();
        args.binary_correction = parse_value_enum::<
            empiroar::cli::args::BinaryCorrection,
        >(&self.binary_correction, "binary_correction")?;
        args.firth_threshold = self.firth_threshold.clone();
        args.spa_pthresh = self.spa_pthresh.clone();
        args.fet_max_mac = self.fet_max_mac.clone();
        args.fet_max_emcc = self.fet_max_emcc.clone();
        args.common_carrier_threshold = self.common_carrier_threshold.clone();
        args.firth_sparse_mac_threshold = self.firth_sparse_mac_threshold.clone();
        args.min_qt_samples = self.min_qt_samples.clone();
        args.fet_min_cell_count = self.fet_min_cell_count.clone();
        args.always_fisher_exact = self.always_fisher_exact.clone();
        args.covariate_preflight_auto_remediate = self
            .covariate_preflight_auto_remediate
            .clone();
        args.allow_missing_covariates = self.allow_missing_covariates.clone();
        args.sample_set_config = self.sample_set_config.clone();
        args.sample_set = self
            .sample_set
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.covariates = self.covariates.as_ref().map(|values| values.join(","));
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.variant_list = self.variant_list.clone();
        args.target_chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|values| values.join(","));
        args.trait_type = self.trait_type.clone();
        args.working_dir = self.working_dir.clone();
        args.consistent_test_type_across_sample_sets = self
            .consistent_test_type_across_sample_sets
            .clone();
        args.consistent_test_type_mcc = self.consistent_test_type_mcc.clone();
        args.consistent_test_type_mac = self.consistent_test_type_mac.clone();
        args.consistent_test_type_p_threshold = self
            .consistent_test_type_p_threshold
            .clone();
        args.consistent_test_type_trigger_mcc = self
            .consistent_test_type_trigger_mcc
            .clone();
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.resource_profile = self.resource_profile.clone();
        args.resource_profile_interval = self.resource_profile_interval.clone();
        args.resource_profile_output_timeseries = self
            .resource_profile_output_timeseries
            .clone();
        args.sample_id_column = self.sample_id_column.clone();
        args.variant_qc.min_mac = self.min_mac.clone();
        args.variant_qc.max_mac = self.max_mac.clone();
        args.variant_qc.min_maf = self.min_maf.clone();
        args.variant_qc.max_maf = self.max_maf.clone();
        args.variant_qc.max_missing = self.max_missing.clone();
        args.min_effective_mac_filter = self.min_effective_mac_filter.clone();
        args.max_effective_mac_filter = self.max_effective_mac_filter.clone();
        args.min_case_count = self.min_case_count.clone();
        args.min_case_count_override = self
            .min_case_count_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.min_control_count = self.min_control_count.clone();
        args.min_control_count_override = self
            .min_control_count_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.min_mac_override = self
            .min_mac_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_mac_override = self
            .max_mac_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.min_maf_override = self
            .min_maf_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_maf_override = self
            .max_maf_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_missing_override = self
            .max_missing_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.variant_list_override = self
            .variant_list_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.meta_output_dir = self.meta_output_dir.clone();
        args.meta_method = self.meta_method.clone();
        args.meta_min_cohorts = self.meta_min_cohorts.clone();
        args.meta_require_all_cohorts = self.meta_require_all_cohorts.clone();
        args.meta_min_cohort_mcc = self.meta_min_cohort_mcc.clone();
        args.meta_min_mcc = self.meta_min_mcc.clone();
        args.meta_min_mac = self.meta_min_mac.clone();
        args.meta_regression_types = self.meta_regression_types.clone();
        args.meta_compaction_workers = self.meta_compaction_workers.clone();
        args.variant_covariates = self.variant_covariates.clone();
        args.output_schema = self.output_schema.clone();
        args.output_schema_allow_partial = self.output_schema_allow_partial.clone();
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct WgrConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub phenotype_data: String,
    #[pyo3(get)]
    pub covariate_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub variants: Option<String>,
    #[pyo3(get)]
    pub phenotype_list: Option<String>,
    #[pyo3(get)]
    pub phenotypes: Option<Vec<String>>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub prefetch_depth: usize,
    #[pyo3(get)]
    pub phenotype_batch_size: Option<usize>,
    #[pyo3(get)]
    pub low_mem: bool,
    #[pyo3(get)]
    pub enable_level0_caching: bool,
    #[pyo3(get)]
    pub level0_cache_dir: Option<String>,
    #[pyo3(get)]
    pub force_recompute_level0: bool,
    #[pyo3(get)]
    pub trait_type: Option<String>,
    #[pyo3(get)]
    pub covariates: Option<Vec<String>>,
    #[pyo3(get)]
    pub allow_missing_covariates: bool,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub min_qt_samples: u32,
    #[pyo3(get)]
    pub min_case_count: Option<u32>,
    #[pyo3(get)]
    pub min_case_count_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub min_control_count: Option<u32>,
    #[pyo3(get)]
    pub min_control_count_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub min_mac_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub max_mac_override: Option<HashMap<String, u32>>,
    #[pyo3(get)]
    pub min_maf_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub max_maf_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub max_missing_override: Option<HashMap<String, f64>>,
    #[pyo3(get)]
    pub variant_list_override: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub gram_strategy: Option<String>,
    #[pyo3(get)]
    pub emit_fold_assignments: bool,
    #[pyo3(get)]
    pub load_fold_assignments: Option<String>,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub sample_id_column: String,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl WgrConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, phenotype_data, covariate_data, output, /, *, target_chromosomes=None, variants=None, phenotype_list=None, phenotypes=None, block_size=1000, prefetch_depth=0, phenotype_batch_size=None, low_mem=False, enable_level0_caching=False, level0_cache_dir=None, force_recompute_level0=False, trait_type=None, covariates=None, allow_missing_covariates=False, sample_set_id=\"all_samples\", sample_set_config=None, sample_set=None, min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, min_qt_samples=3, min_case_count=None, min_case_count_override=None, min_control_count=None, min_control_count_override=None, variant_list=None, min_mac_override=None, max_mac_override=None, min_maf_override=None, max_maf_override=None, max_missing_override=None, variant_list_override=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, gram_strategy=None, emit_fold_assignments=False, load_fold_assignments=None, resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, sample_id_column=\"person_id\", threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 4 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 4 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "WgrConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (phenotype_data_explicit, phenotype_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "phenotype_data",
                &[("phenotype_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'phenotype_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (covariate_data_explicit, covariate_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "covariate_data",
                &[("covariate_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'covariate_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(3),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variants_explicit, variants): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variants", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (phenotype_list_explicit, phenotype_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_list",
                &[("phenotype_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (phenotypes_explicit, phenotypes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotypes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::WGR_BLOCK_SIZE,
                },
            )
        };
        let (prefetch_depth_explicit, prefetch_depth): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prefetch_depth",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (
            phenotype_batch_size_explicit,
            phenotype_batch_size,
        ): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_batch_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (low_mem_explicit, low_mem): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "low_mem", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (enable_level0_caching_explicit, enable_level0_caching): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "enable_level0_caching",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (level0_cache_dir_explicit, level0_cache_dir): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "level0_cache_dir",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (force_recompute_level0_explicit, force_recompute_level0): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "force_recompute_level0",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (trait_type_explicit, trait_type): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "trait_type", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (covariates_explicit, covariates): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "covariates", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            allow_missing_covariates_explicit,
            allow_missing_covariates,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "allow_missing_covariates",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::WGR_SAMPLE_SET_ID).to_string(),
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_missing", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (min_qt_samples_explicit, min_qt_samples): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_qt_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => embed_defaults::MIN_QT_SAMPLES,
                },
            )
        };
        let (min_case_count_explicit, min_case_count): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_case_count",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (
            min_case_count_override_explicit,
            min_case_count_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_case_count_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (min_control_count_explicit, min_control_count): (bool, Option<u32>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_control_count",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (
            min_control_count_override_explicit,
            min_control_count_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_control_count_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variant_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            min_mac_override_explicit,
            min_mac_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_mac_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_mac_override_explicit,
            max_mac_override,
        ): (bool, Option<HashMap<String, u32>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_mac_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, u32>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            min_maf_override_explicit,
            min_maf_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_maf_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_maf_override_explicit,
            max_maf_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_maf_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            max_missing_override_explicit,
            max_missing_override,
        ): (bool, Option<HashMap<String, f64>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_missing_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, f64>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (
            variant_list_override_explicit,
            variant_list_override,
        ): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_list_override",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (gram_strategy_explicit, gram_strategy): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "gram_strategy", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (emit_fold_assignments_explicit, emit_fold_assignments): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "emit_fold_assignments",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            load_fold_assignments_explicit,
            load_fold_assignments,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "load_fold_assignments",
                &[("load_fold_assignments_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::WGR_RESOURCE_PROFILE_INTERVAL,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_id_column_explicit, sample_id_column): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_id_column",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::WGR_SAMPLE_ID_COLUMN).to_string(),
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        if let Some(value) = trait_type.as_deref() {
            validate_string_choice("trait_type", value, &["binary", "quantitative"])?;
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if let Some(value) = gram_strategy.as_deref() {
            validate_string_choice(
                "gram_strategy",
                value,
                &["independent", "shared-corrected"],
            )?;
        }
        empiroar::cli::validate::validate_wgr_phenotypes(
                phenotypes.as_deref().unwrap_or(&[]),
                phenotype_list.as_deref(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        if low_mem && empiroar::storage::is_remote(&output) {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "--low-mem spill requires a local output directory",
                ),
            );
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "WgrConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "phenotype_data",
                "covariate_data",
                "output",
                "target_chromosomes",
                "variants",
                "phenotype_list",
                "phenotypes",
                "block_size",
                "prefetch_depth",
                "phenotype_batch_size",
                "low_mem",
                "enable_level0_caching",
                "level0_cache_dir",
                "force_recompute_level0",
                "trait_type",
                "covariates",
                "allow_missing_covariates",
                "sample_set_id",
                "sample_set_config",
                "sample_set",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "min_qt_samples",
                "min_case_count",
                "min_case_count_override",
                "min_control_count",
                "min_control_count_override",
                "variant_list",
                "min_mac_override",
                "max_mac_override",
                "min_maf_override",
                "max_maf_override",
                "max_missing_override",
                "variant_list_override",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "gram_strategy",
                "emit_fold_assignments",
                "load_fold_assignments",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "sample_id_column",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                phenotype_data_explicit,
                covariate_data_explicit,
                output_explicit,
                target_chromosomes_explicit,
                variants_explicit,
                phenotype_list_explicit,
                phenotypes_explicit,
                block_size_explicit,
                prefetch_depth_explicit,
                phenotype_batch_size_explicit,
                low_mem_explicit,
                enable_level0_caching_explicit,
                level0_cache_dir_explicit,
                force_recompute_level0_explicit,
                trait_type_explicit,
                covariates_explicit,
                allow_missing_covariates_explicit,
                sample_set_id_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                min_qt_samples_explicit,
                min_case_count_explicit,
                min_case_count_override_explicit,
                min_control_count_explicit,
                min_control_count_override_explicit,
                variant_list_explicit,
                min_mac_override_explicit,
                max_mac_override_explicit,
                min_maf_override_explicit,
                max_maf_override_explicit,
                max_missing_override_explicit,
                variant_list_override_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                gram_strategy_explicit,
                emit_fold_assignments_explicit,
                load_fold_assignments_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                sample_id_column_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            phenotype_data,
            covariate_data,
            output,
            target_chromosomes,
            variants,
            phenotype_list,
            phenotypes,
            block_size,
            prefetch_depth,
            phenotype_batch_size,
            low_mem,
            enable_level0_caching,
            level0_cache_dir,
            force_recompute_level0,
            trait_type,
            covariates,
            allow_missing_covariates,
            sample_set_id,
            sample_set_config,
            sample_set,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            min_qt_samples,
            min_case_count,
            min_case_count_override,
            min_control_count,
            min_control_count_override,
            variant_list,
            min_mac_override,
            max_mac_override,
            min_maf_override,
            max_maf_override,
            max_missing_override,
            variant_list_override,
            write_mode,
            run_id,
            description,
            tags,
            gram_strategy,
            emit_fold_assignments,
            load_fold_assignments,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            sample_id_column,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("phenotype_data", self.phenotype_data.clone())?;
        dict.set_item("covariate_data", self.covariate_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("variants", self.variants.clone())?;
        dict.set_item("phenotype_list", self.phenotype_list.clone())?;
        dict.set_item("phenotypes", self.phenotypes.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("prefetch_depth", self.prefetch_depth)?;
        dict.set_item("phenotype_batch_size", self.phenotype_batch_size)?;
        dict.set_item("low_mem", self.low_mem)?;
        dict.set_item("enable_level0_caching", self.enable_level0_caching)?;
        dict.set_item("level0_cache_dir", self.level0_cache_dir.clone())?;
        dict.set_item("force_recompute_level0", self.force_recompute_level0)?;
        dict.set_item("trait_type", self.trait_type.clone())?;
        dict.set_item("covariates", self.covariates.clone())?;
        dict.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("min_qt_samples", self.min_qt_samples)?;
        dict.set_item("min_case_count", self.min_case_count)?;
        dict.set_item("min_case_count_override", self.min_case_count_override.clone())?;
        dict.set_item("min_control_count", self.min_control_count)?;
        dict.set_item(
            "min_control_count_override",
            self.min_control_count_override.clone(),
        )?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("min_mac_override", self.min_mac_override.clone())?;
        dict.set_item("max_mac_override", self.max_mac_override.clone())?;
        dict.set_item("min_maf_override", self.min_maf_override.clone())?;
        dict.set_item("max_maf_override", self.max_maf_override.clone())?;
        dict.set_item("max_missing_override", self.max_missing_override.clone())?;
        dict.set_item("variant_list_override", self.variant_list_override.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("gram_strategy", self.gram_strategy.clone())?;
        dict.set_item("emit_fold_assignments", self.emit_fold_assignments)?;
        dict.set_item("load_fold_assignments", self.load_fold_assignments.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("sample_id_column", self.sample_id_column.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.phenotype_data.clone()
            .into_py_any(py) ?, self.covariate_data.clone().into_py_any(py) ?, self
            .output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("variants", self.variants.clone())?;
        kwargs.set_item("phenotype_list", self.phenotype_list.clone())?;
        kwargs.set_item("phenotypes", self.phenotypes.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("prefetch_depth", self.prefetch_depth)?;
        kwargs.set_item("phenotype_batch_size", self.phenotype_batch_size)?;
        kwargs.set_item("low_mem", self.low_mem)?;
        kwargs.set_item("enable_level0_caching", self.enable_level0_caching)?;
        kwargs.set_item("level0_cache_dir", self.level0_cache_dir.clone())?;
        kwargs.set_item("force_recompute_level0", self.force_recompute_level0)?;
        kwargs.set_item("trait_type", self.trait_type.clone())?;
        kwargs.set_item("covariates", self.covariates.clone())?;
        kwargs.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("min_qt_samples", self.min_qt_samples)?;
        kwargs.set_item("min_case_count", self.min_case_count)?;
        kwargs
            .set_item("min_case_count_override", self.min_case_count_override.clone())?;
        kwargs.set_item("min_control_count", self.min_control_count)?;
        kwargs
            .set_item(
                "min_control_count_override",
                self.min_control_count_override.clone(),
            )?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("min_mac_override", self.min_mac_override.clone())?;
        kwargs.set_item("max_mac_override", self.max_mac_override.clone())?;
        kwargs.set_item("min_maf_override", self.min_maf_override.clone())?;
        kwargs.set_item("max_maf_override", self.max_maf_override.clone())?;
        kwargs.set_item("max_missing_override", self.max_missing_override.clone())?;
        kwargs.set_item("variant_list_override", self.variant_list_override.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("gram_strategy", self.gram_strategy.clone())?;
        kwargs.set_item("emit_fold_assignments", self.emit_fold_assignments)?;
        kwargs.set_item("load_fold_assignments", self.load_fold_assignments.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("sample_id_column", self.sample_id_column.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::wgr_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Wgr)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Wgr).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "WgrConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(phenotype_data_path)]
    fn deprecated_phenotype_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "WgrConfig.phenotype_data_path", "phenotype_data", "0.3.0")?;
        Ok(self.phenotype_data.clone())
    }
    #[getter(covariate_data_path)]
    fn deprecated_covariate_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "WgrConfig.covariate_data_path", "covariate_data", "0.3.0")?;
        Ok(self.covariate_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "WgrConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(phenotype_list_file)]
    fn deprecated_phenotype_list_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(py, "WgrConfig.phenotype_list_file", "phenotype_list", "0.3.0")?;
        Ok(self.phenotype_list.clone())
    }
    #[getter(load_fold_assignments_path)]
    fn deprecated_load_fold_assignments_path(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "WgrConfig.load_fold_assignments_path",
            "load_fold_assignments",
            "0.3.0",
        )?;
        Ok(self.load_fold_assignments.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "WgrConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
}
impl WgrConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::WgrArgs> {
        let mut args = empiroar::cli::WgrArgs::with_required_paths(
            self.genetic_data.clone(),
            self.phenotype_data.clone(),
            self.covariate_data.clone(),
            self.output.clone(),
        );
        args.target_chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|values| values.join(","));
        args.variants = self.variants.clone();
        args.phenotype_list = self.phenotype_list.clone();
        args.phenotypes = self.phenotypes.as_ref().map(|values| values.join(","));
        args.block_size = self.block_size.clone();
        args.prefetch_depth = self.prefetch_depth.clone();
        args.phenotype_batch_size = self.phenotype_batch_size.clone();
        args.low_mem = self.low_mem.clone();
        args.enable_level0_caching = self.enable_level0_caching.clone();
        args.level0_cache_dir = self.level0_cache_dir.clone();
        args.force_recompute_level0 = self.force_recompute_level0.clone();
        args.trait_type = self.trait_type.clone();
        args.covariates = self.covariates.as_ref().map(|values| values.join(","));
        args.allow_missing_covariates = self.allow_missing_covariates.clone();
        args.sample_set_id = self.sample_set_id.clone();
        args.sample_set_config = self.sample_set_config.clone();
        args.sample_set = self
            .sample_set
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc.min_mac = self.min_mac.clone();
        args.variant_qc.max_mac = self.max_mac.clone();
        args.variant_qc.min_maf = self.min_maf.clone();
        args.variant_qc.max_maf = self.max_maf.clone();
        args.variant_qc.max_missing = self.max_missing.clone();
        args.min_qt_samples = self.min_qt_samples.clone();
        args.min_case_count = self.min_case_count.clone();
        args.min_case_count_override = self
            .min_case_count_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.min_control_count = self.min_control_count.clone();
        args.min_control_count_override = self
            .min_control_count_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_list = self.variant_list.clone();
        args.variant_qc_overrides.min_mac_override = self
            .min_mac_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_mac_override = self
            .max_mac_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.min_maf_override = self
            .min_maf_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_maf_override = self
            .max_maf_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.max_missing_override = self
            .max_missing_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.variant_qc_overrides.variant_list_override = self
            .variant_list_override
            .as_ref()
            .map(sorted_kv_display_strings)
            .unwrap_or_default();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.gram_strategy = self.gram_strategy.clone();
        args.emit_fold_assignments = self.emit_fold_assignments.clone();
        args.load_fold_assignments = self.load_fold_assignments.clone();
        args.resource_profile = self.resource_profile.clone();
        args.resource_profile_interval = self.resource_profile_interval.clone();
        args.resource_profile_output_timeseries = self
            .resource_profile_output_timeseries
            .clone();
        args.sample_id_column = self.sample_id_column.clone();
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct MetaConfig {
    #[pyo3(get)]
    pub gwas_output: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub cohorts: Option<Vec<String>>,
    #[pyo3(get)]
    pub meta_method: String,
    #[pyo3(get)]
    pub min_cohorts: usize,
    #[pyo3(get)]
    pub require_all_cohorts: bool,
    #[pyo3(get)]
    pub min_cohort_mcc: u32,
    #[pyo3(get)]
    pub min_mcc: u32,
    #[pyo3(get)]
    pub min_mac: u32,
    #[pyo3(get)]
    pub regression_types: String,
    #[pyo3(get)]
    pub allow_missing_headline_columns: bool,
    #[pyo3(get)]
    pub compaction_workers: usize,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub phenotypes: Option<Vec<String>>,
    #[pyo3(get)]
    pub phenotype_list: Option<String>,
    #[pyo3(get)]
    pub working_dir: String,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl MetaConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(gwas_output, output, /, *, cohorts=None, meta_method=\"IVW_FE\", min_cohorts=2, require_all_cohorts=False, min_cohort_mcc=5, min_mcc=0, min_mac=100, regression_types=\"LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression\", allow_missing_headline_columns=False, compaction_workers=2, target_chromosomes=None, phenotypes=None, phenotype_list=None, working_dir=\"/tmp/empiroar/meta\", write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (gwas_output_explicit, gwas_output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "gwas_output",
                &[],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'gwas_output'",
                        ))?,
                    "MetaConfig",
                    "gwas_output",
                    &["GwasResults"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (cohorts_explicit, cohorts): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "cohorts", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<Vec<String>>>()?,
                    None => None,
                },
            )
        };
        let (meta_method_explicit, meta_method): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "meta_method", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("IVW_FE").to_string(),
                },
            )
        };
        let (min_cohorts_explicit, min_cohorts): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_cohorts", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 2,
                },
            )
        };
        let (require_all_cohorts_explicit, require_all_cohorts): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "require_all_cohorts",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (min_cohort_mcc_explicit, min_cohort_mcc): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_cohort_mcc",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 5,
                },
            )
        };
        let (min_mcc_explicit, min_mcc): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mcc", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 0,
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 100,
                },
            )
        };
        let (regression_types_explicit, regression_types): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "regression_types",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::META_REGRESSION_TYPES).to_string(),
                },
            )
        };
        let (
            allow_missing_headline_columns_explicit,
            allow_missing_headline_columns,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "allow_missing_headline_columns",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (compaction_workers_explicit, compaction_workers): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "compaction_workers",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 2,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (phenotypes_explicit, phenotypes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotypes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (phenotype_list_explicit, phenotype_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_list",
                &[("phenotype_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (working_dir_explicit, working_dir): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "working_dir", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("/tmp/empiroar/meta").to_string(),
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if min_cohorts < 1 {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "meta min-cohorts must be at least 1",
                ),
            );
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "MetaConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("gwas_output", Some(gwas_output.as_str()), &["GwasResults"])],
        )?;
        let explicit = record_explicit(
            &[
                "gwas_output",
                "output",
                "cohorts",
                "meta_method",
                "min_cohorts",
                "require_all_cohorts",
                "min_cohort_mcc",
                "min_mcc",
                "min_mac",
                "regression_types",
                "allow_missing_headline_columns",
                "compaction_workers",
                "target_chromosomes",
                "phenotypes",
                "phenotype_list",
                "working_dir",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                gwas_output_explicit,
                output_explicit,
                cohorts_explicit,
                meta_method_explicit,
                min_cohorts_explicit,
                require_all_cohorts_explicit,
                min_cohort_mcc_explicit,
                min_mcc_explicit,
                min_mac_explicit,
                regression_types_explicit,
                allow_missing_headline_columns_explicit,
                compaction_workers_explicit,
                target_chromosomes_explicit,
                phenotypes_explicit,
                phenotype_list_explicit,
                working_dir_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            gwas_output,
            output,
            cohorts,
            meta_method,
            min_cohorts,
            require_all_cohorts,
            min_cohort_mcc,
            min_mcc,
            min_mac,
            regression_types,
            allow_missing_headline_columns,
            compaction_workers,
            target_chromosomes,
            phenotypes,
            phenotype_list,
            working_dir,
            write_mode,
            run_id,
            description,
            tags,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("gwas_output", self.gwas_output.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("cohorts", self.cohorts.clone())?;
        dict.set_item("meta_method", self.meta_method.clone())?;
        dict.set_item("min_cohorts", self.min_cohorts)?;
        dict.set_item("require_all_cohorts", self.require_all_cohorts)?;
        dict.set_item("min_cohort_mcc", self.min_cohort_mcc)?;
        dict.set_item("min_mcc", self.min_mcc)?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("regression_types", self.regression_types.clone())?;
        dict.set_item(
            "allow_missing_headline_columns",
            self.allow_missing_headline_columns,
        )?;
        dict.set_item("compaction_workers", self.compaction_workers)?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("phenotypes", self.phenotypes.clone())?;
        dict.set_item("phenotype_list", self.phenotype_list.clone())?;
        dict.set_item("working_dir", self.working_dir.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.gwas_output.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("cohorts", self.cohorts.clone())?;
        kwargs.set_item("meta_method", self.meta_method.clone())?;
        kwargs.set_item("min_cohorts", self.min_cohorts)?;
        kwargs.set_item("require_all_cohorts", self.require_all_cohorts)?;
        kwargs.set_item("min_cohort_mcc", self.min_cohort_mcc)?;
        kwargs.set_item("min_mcc", self.min_mcc)?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("regression_types", self.regression_types.clone())?;
        kwargs
            .set_item(
                "allow_missing_headline_columns",
                self.allow_missing_headline_columns,
            )?;
        kwargs.set_item("compaction_workers", self.compaction_workers)?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("phenotypes", self.phenotypes.clone())?;
        kwargs.set_item("phenotype_list", self.phenotype_list.clone())?;
        kwargs.set_item("working_dir", self.working_dir.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::meta_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Meta)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Meta).run(py, slf.as_any())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "MetaConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(phenotype_list_file)]
    fn deprecated_phenotype_list_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "MetaConfig.phenotype_list_file",
            "phenotype_list",
            "0.3.0",
        )?;
        Ok(self.phenotype_list.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "MetaConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
}
impl MetaConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::MetaArgs> {
        Ok(empiroar::cli::MetaArgs {
            gwas_output: self.gwas_output.clone(),
            output: self.output.clone(),
            cohorts: self.cohorts.clone(),
            meta_method: self.meta_method.clone(),
            min_cohorts: self.min_cohorts.clone(),
            require_all_cohorts: self.require_all_cohorts.clone(),
            min_cohort_mcc: self.min_cohort_mcc.clone(),
            min_mcc: self.min_mcc.clone(),
            min_mac: self.min_mac.clone(),
            regression_types: self.regression_types.clone(),
            allow_missing_headline_columns: self.allow_missing_headline_columns.clone(),
            compaction_workers: self.compaction_workers.clone(),
            target_chromosomes: self
                .target_chromosomes
                .as_ref()
                .map(|values| values.join(",")),
            phenotypes: self.phenotypes.as_ref().map(|values| values.join(",")),
            phenotype_list: self.phenotype_list.clone(),
            working_dir: self.working_dir.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct PcaConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub k: usize,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub sample_list: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub variants: Option<String>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub solver: String,
    #[pyo3(get)]
    pub oversampling: usize,
    #[pyo3(get)]
    pub power_iterations: Option<usize>,
    #[pyo3(get)]
    pub missingness: String,
    #[pyo3(get)]
    pub score_scaling: String,
    #[pyo3(get)]
    pub loadings: bool,
    #[pyo3(get)]
    pub gram_free: bool,
    #[pyo3(get)]
    pub max_gram_gb: f64,
    #[pyo3(get)]
    pub seed: u64,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl PcaConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, k=10, sample_set_id=\"all_samples\", sample_list=None, target_chromosomes=None, variants=None, block_size=10000, solver=\"exact\", oversampling=20, power_iterations=None, missingness=\"mean-impute\", score_scaling=\"scaled\", loadings=False, gram_free=False, max_gram_gb=8.0, seed=0, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "PcaConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (k_explicit, k): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "k", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::PCA_K,
                },
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::PCA_SAMPLE_SET_ID).to_string(),
                },
            )
        };
        let (sample_list_explicit, sample_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_list",
                &[("sample_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variants_explicit, variants): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variants",
                &[("variants_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::PCA_BLOCK_SIZE,
                },
            )
        };
        let (solver_explicit, solver): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "solver", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("exact").to_string(),
                },
            )
        };
        let (oversampling_explicit, oversampling): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "oversampling", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::PCA_OVERSAMPLING,
                },
            )
        };
        let (power_iterations_explicit, power_iterations): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "power_iterations",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (missingness_explicit, missingness): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "missingness", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("mean-impute").to_string(),
                },
            )
        };
        let (score_scaling_explicit, score_scaling): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "score_scaling", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("scaled").to_string(),
                },
            )
        };
        let (loadings_explicit, loadings): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "loadings", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (gram_free_explicit, gram_free): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "gram_free", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (max_gram_gb_explicit, max_gram_gb): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_gram_gb", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 8.0,
                },
            )
        };
        let (seed_explicit, seed): (bool, u64) = {
            let supplied = take_argument(py, args, &kwargs, None, "seed", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => 0,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        let value = &solver;
        validate_string_choice("solver", value, &["exact", "randomized"])?;
        let value = &missingness;
        validate_string_choice("missingness", value, &["mean-impute", "per-pair"])?;
        let value = &score_scaling;
        validate_string_choice("score_scaling", value, &["scaled", "raw"])?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        empiroar::cli::validate::validate_pca_k(k)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "PcaConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "k",
                "sample_set_id",
                "sample_list",
                "target_chromosomes",
                "variants",
                "block_size",
                "solver",
                "oversampling",
                "power_iterations",
                "missingness",
                "score_scaling",
                "loadings",
                "gram_free",
                "max_gram_gb",
                "seed",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                k_explicit,
                sample_set_id_explicit,
                sample_list_explicit,
                target_chromosomes_explicit,
                variants_explicit,
                block_size_explicit,
                solver_explicit,
                oversampling_explicit,
                power_iterations_explicit,
                missingness_explicit,
                score_scaling_explicit,
                loadings_explicit,
                gram_free_explicit,
                max_gram_gb_explicit,
                seed_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            k,
            sample_set_id,
            sample_list,
            target_chromosomes,
            variants,
            block_size,
            solver,
            oversampling,
            power_iterations,
            missingness,
            score_scaling,
            loadings,
            gram_free,
            max_gram_gb,
            seed,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("k", self.k)?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("sample_list", self.sample_list.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("variants", self.variants.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("solver", self.solver.clone())?;
        dict.set_item("oversampling", self.oversampling)?;
        dict.set_item("power_iterations", self.power_iterations)?;
        dict.set_item("missingness", self.missingness.clone())?;
        dict.set_item("score_scaling", self.score_scaling.clone())?;
        dict.set_item("loadings", self.loadings)?;
        dict.set_item("gram_free", self.gram_free)?;
        dict.set_item("max_gram_gb", self.max_gram_gb)?;
        dict.set_item("seed", self.seed)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("k", self.k)?;
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("sample_list", self.sample_list.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("variants", self.variants.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("solver", self.solver.clone())?;
        kwargs.set_item("oversampling", self.oversampling)?;
        kwargs.set_item("power_iterations", self.power_iterations)?;
        kwargs.set_item("missingness", self.missingness.clone())?;
        kwargs.set_item("score_scaling", self.score_scaling.clone())?;
        kwargs.set_item("loadings", self.loadings)?;
        kwargs.set_item("gram_free", self.gram_free)?;
        kwargs.set_item("max_gram_gb", self.max_gram_gb)?;
        kwargs.set_item("seed", self.seed)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::pca_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Pca)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Pca).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "PcaConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "PcaConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(sample_list_file)]
    fn deprecated_sample_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "PcaConfig.sample_list_file", "sample_list", "0.3.0")?;
        Ok(self.sample_list.clone())
    }
    #[getter(variants_file)]
    fn deprecated_variants_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "PcaConfig.variants_file", "variants", "0.3.0")?;
        Ok(self.variants.clone())
    }
}
impl PcaConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::PcaArgs> {
        let mut args = empiroar::cli::PcaArgs::with_required_paths(
            self.genetic_data.clone(),
            self.output.clone(),
        );
        args.k = self.k.clone();
        args.sample_set_id = self.sample_set_id.clone();
        args.sample_list = self.sample_list.clone();
        args.target_chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|values| values.join(","));
        args.variants = self.variants.clone();
        args.block_size = self.block_size.clone();
        args.solver = self.solver.clone();
        args.oversampling = self.oversampling.clone();
        args.power_iterations = self.power_iterations.clone();
        args.missingness = self.missingness.clone();
        args.score_scaling = self.score_scaling.clone();
        args.loadings = self.loadings.clone();
        args.gram_free = self.gram_free.clone();
        args.max_gram_gb = self.max_gram_gb.clone();
        args.seed = self.seed.clone();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct ProjectionConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub loadings: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub sample_list: Option<String>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub reference_genetic_data: Option<String>,
    #[pyo3(get)]
    pub reference_sample_list: Option<String>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl ProjectionConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, loadings, output, /, *, sample_set_id=\"all_samples\", sample_list=None, block_size=10000, reference_genetic_data=None, reference_sample_list=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "ProjectionConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (loadings_explicit, loadings): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "loadings",
                &[("loadings_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'loadings'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::PCA_SAMPLE_SET_ID).to_string(),
                },
            )
        };
        let (sample_list_explicit, sample_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_list",
                &[("sample_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::PCA_BLOCK_SIZE,
                },
            )
        };
        let (
            reference_genetic_data_explicit,
            reference_genetic_data,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "reference_genetic_data",
                &[("reference_genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(
                            crate::input_ref::extract_input_path(
                                &value,
                                "ProjectionConfig",
                                "reference_genetic_data",
                                &["RoarDataset"],
                                &mut input_refs,
                            )?,
                        )
                    }
                    _ => None,
                },
            )
        };
        let (
            reference_sample_list_explicit,
            reference_sample_list,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "reference_sample_list",
                &[("reference_sample_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "ProjectionConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[
                ("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"]),
                (
                    "reference_genetic_data",
                    reference_genetic_data.as_deref(),
                    &["RoarDataset"],
                ),
            ],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "loadings",
                "output",
                "sample_set_id",
                "sample_list",
                "block_size",
                "reference_genetic_data",
                "reference_sample_list",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                loadings_explicit,
                output_explicit,
                sample_set_id_explicit,
                sample_list_explicit,
                block_size_explicit,
                reference_genetic_data_explicit,
                reference_sample_list_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            loadings,
            output,
            sample_set_id,
            sample_list,
            block_size,
            reference_genetic_data,
            reference_sample_list,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("loadings", self.loadings.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("sample_list", self.sample_list.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("reference_genetic_data", self.reference_genetic_data.clone())?;
        dict.set_item("reference_sample_list", self.reference_sample_list.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.loadings.clone()
            .into_py_any(py) ?, self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("sample_list", self.sample_list.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("reference_genetic_data", self.reference_genetic_data.clone())?;
        kwargs.set_item("reference_sample_list", self.reference_sample_list.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::pca_project_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::PcaProject)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::PcaProject).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(
            py,
            "ProjectionConfig.genetic_data_path",
            "genetic_data",
            "0.3.0",
        )?;
        Ok(self.genetic_data.clone())
    }
    #[getter(loadings_path)]
    fn deprecated_loadings_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "ProjectionConfig.loadings_path", "loadings", "0.3.0")?;
        Ok(self.loadings.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "ProjectionConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(sample_list_file)]
    fn deprecated_sample_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "ProjectionConfig.sample_list_file",
            "sample_list",
            "0.3.0",
        )?;
        Ok(self.sample_list.clone())
    }
    #[getter(reference_genetic_data_path)]
    fn deprecated_reference_genetic_data_path(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "ProjectionConfig.reference_genetic_data_path",
            "reference_genetic_data",
            "0.3.0",
        )?;
        Ok(self.reference_genetic_data.clone())
    }
    #[getter(reference_sample_list_file)]
    fn deprecated_reference_sample_list_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "ProjectionConfig.reference_sample_list_file",
            "reference_sample_list",
            "0.3.0",
        )?;
        Ok(self.reference_sample_list.clone())
    }
}
impl ProjectionConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::ProjectArgs> {
        let mut args = empiroar::cli::ProjectArgs::with_required_paths(
            self.genetic_data.clone(),
            self.loadings.clone(),
            self.output.clone(),
        );
        args.sample_set_id = self.sample_set_id.clone();
        args.sample_list = self.sample_list.clone();
        args.block_size = self.block_size.clone();
        args.reference_genetic_data = self.reference_genetic_data.clone();
        args.reference_sample_list = self.reference_sample_list.clone();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct GrmConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub sample_list: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub variants: Option<String>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub compute_mode: String,
    #[pyo3(get)]
    pub relatedness_cutoff: f64,
    #[pyo3(get)]
    pub no_cutoff: bool,
    #[pyo3(get)]
    pub min_maf: f64,
    #[pyo3(get)]
    pub max_missing: f64,
    #[pyo3(get)]
    pub screen_markers: usize,
    #[pyo3(get)]
    pub screen_seed: u64,
    #[pyo3(get)]
    pub band_size: usize,
    #[pyo3(get)]
    pub grm_band_rows: usize,
    #[pyo3(get)]
    pub grm_part: Option<String>,
    #[pyo3(get)]
    pub diagonal_one: bool,
    #[pyo3(get)]
    pub output_formats: String,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl GrmConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, sample_set_id=\"all_samples\", sample_list=None, target_chromosomes=None, variants=None, block_size=10000, compute_mode=\"screen-refine\", relatedness_cutoff=0.05, no_cutoff=False, min_maf=0.01, max_missing=0.15, screen_markers=2000, screen_seed=1, band_size=2048, grm_band_rows=8192, grm_part=None, diagonal_one=False, output_formats=\"parquet\", write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "GrmConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::GRM_SAMPLE_SET_ID).to_string(),
                },
            )
        };
        let (sample_list_explicit, sample_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_list",
                &[("sample_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variants_explicit, variants): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variants",
                &[("variants_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::GRM_BLOCK_SIZE,
                },
            )
        };
        let (compute_mode_explicit, compute_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "compute_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::GRM_COMPUTE_MODE).to_string(),
                },
            )
        };
        let (relatedness_cutoff_explicit, relatedness_cutoff): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "relatedness_cutoff",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GRM_RELATEDNESS_CUTOFF,
                },
            )
        };
        let (no_cutoff_explicit, no_cutoff): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_cutoff", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GRM_MIN_MAF,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_missing",
                &[("max_missing_rate", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => embed_defaults::GRM_MAX_MISSING_RATE,
                },
            )
        };
        let (screen_markers_explicit, screen_markers): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "screen_markers",
                &[("num_screen_markers", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::GRM_NUM_SCREEN_MARKERS,
                },
            )
        };
        let (screen_seed_explicit, screen_seed): (bool, u64) = {
            let supplied = take_argument(py, args, &kwargs, None, "screen_seed", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => embed_defaults::GRM_SCREEN_SEED,
                },
            )
        };
        let (band_size_explicit, band_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "band_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::GRM_BAND_SIZE,
                },
            )
        };
        let (grm_band_rows_explicit, grm_band_rows): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "grm_band_rows", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::GRM_BAND_ROWS,
                },
            )
        };
        let (grm_part_explicit, grm_part): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "grm_part", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (diagonal_one_explicit, diagonal_one): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "diagonal_one",
                &[("set_diagonal_one", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (output_formats_explicit, output_formats): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "output_formats",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::GRM_OUTPUT_FORMATS).to_string(),
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        let value = &compute_mode;
        validate_string_choice("compute_mode", value, &["screen-refine", "dense"])?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        empiroar::cli::validate::parse_grm_output_formats(&output_formats)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "GrmConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "sample_set_id",
                "sample_list",
                "target_chromosomes",
                "variants",
                "block_size",
                "compute_mode",
                "relatedness_cutoff",
                "no_cutoff",
                "min_maf",
                "max_missing",
                "screen_markers",
                "screen_seed",
                "band_size",
                "grm_band_rows",
                "grm_part",
                "diagonal_one",
                "output_formats",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                sample_set_id_explicit,
                sample_list_explicit,
                target_chromosomes_explicit,
                variants_explicit,
                block_size_explicit,
                compute_mode_explicit,
                relatedness_cutoff_explicit,
                no_cutoff_explicit,
                min_maf_explicit,
                max_missing_explicit,
                screen_markers_explicit,
                screen_seed_explicit,
                band_size_explicit,
                grm_band_rows_explicit,
                grm_part_explicit,
                diagonal_one_explicit,
                output_formats_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            sample_set_id,
            sample_list,
            target_chromosomes,
            variants,
            block_size,
            compute_mode,
            relatedness_cutoff,
            no_cutoff,
            min_maf,
            max_missing,
            screen_markers,
            screen_seed,
            band_size,
            grm_band_rows,
            grm_part,
            diagonal_one,
            output_formats,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("sample_list", self.sample_list.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("variants", self.variants.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("compute_mode", self.compute_mode.clone())?;
        dict.set_item("relatedness_cutoff", self.relatedness_cutoff)?;
        dict.set_item("no_cutoff", self.no_cutoff)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("screen_markers", self.screen_markers)?;
        dict.set_item("screen_seed", self.screen_seed)?;
        dict.set_item("band_size", self.band_size)?;
        dict.set_item("grm_band_rows", self.grm_band_rows)?;
        dict.set_item("grm_part", self.grm_part.clone())?;
        dict.set_item("diagonal_one", self.diagonal_one)?;
        dict.set_item("output_formats", self.output_formats.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("sample_list", self.sample_list.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("variants", self.variants.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("compute_mode", self.compute_mode.clone())?;
        kwargs.set_item("relatedness_cutoff", self.relatedness_cutoff)?;
        kwargs.set_item("no_cutoff", self.no_cutoff)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("screen_markers", self.screen_markers)?;
        kwargs.set_item("screen_seed", self.screen_seed)?;
        kwargs.set_item("band_size", self.band_size)?;
        kwargs.set_item("grm_band_rows", self.grm_band_rows)?;
        kwargs.set_item("grm_part", self.grm_part.clone())?;
        kwargs.set_item("diagonal_one", self.diagonal_one)?;
        kwargs.set_item("output_formats", self.output_formats.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::grm_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Grm)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Grm).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "GrmConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "GrmConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(sample_list_file)]
    fn deprecated_sample_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "GrmConfig.sample_list_file", "sample_list", "0.3.0")?;
        Ok(self.sample_list.clone())
    }
    #[getter(variants_file)]
    fn deprecated_variants_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "GrmConfig.variants_file", "variants", "0.3.0")?;
        Ok(self.variants.clone())
    }
    #[getter(max_missing_rate)]
    fn deprecated_max_missing_rate(&self, py: Python<'_>) -> PyResult<f64> {
        warn_deprecated(py, "GrmConfig.max_missing_rate", "max_missing", "0.3.0")?;
        Ok(self.max_missing.clone())
    }
    #[getter(num_screen_markers)]
    fn deprecated_num_screen_markers(&self, py: Python<'_>) -> PyResult<usize> {
        warn_deprecated(py, "GrmConfig.num_screen_markers", "screen_markers", "0.3.0")?;
        Ok(self.screen_markers.clone())
    }
    #[getter(set_diagonal_one)]
    fn deprecated_set_diagonal_one(&self, py: Python<'_>) -> PyResult<bool> {
        warn_deprecated(py, "GrmConfig.set_diagonal_one", "diagonal_one", "0.3.0")?;
        Ok(self.diagonal_one.clone())
    }
}
impl GrmConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::GrmArgs> {
        let mut args = empiroar::cli::GrmArgs::with_required_paths(
            self.genetic_data.clone(),
            self.output.clone(),
        );
        args.sample_set_id = self.sample_set_id.clone();
        args.sample_list = self.sample_list.clone();
        args.target_chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|values| values.join(","));
        args.variants = self.variants.clone();
        args.block_size = self.block_size.clone();
        args.compute_mode = self.compute_mode.clone();
        args.relatedness_cutoff = self.relatedness_cutoff.clone();
        args.no_cutoff = self.no_cutoff.clone();
        args.min_maf = self.min_maf.clone();
        args.max_missing = self.max_missing.clone();
        args.screen_markers = self.screen_markers.clone();
        args.screen_seed = self.screen_seed.clone();
        args.band_size = self.band_size.clone();
        args.grm_band_rows = self.grm_band_rows.clone();
        args.grm_part = self.grm_part.clone();
        args.diagonal_one = self.diagonal_one.clone();
        args.output_formats = self.output_formats.clone();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct KingConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub sample_list: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub variants: Option<String>,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub make_king_table: bool,
    #[pyo3(get)]
    pub make_king: bool,
    #[pyo3(get)]
    pub king_cutoff: Option<f64>,
    #[pyo3(get)]
    pub king_table_filter: Option<f64>,
    #[pyo3(get)]
    pub king_memory_mib: Option<usize>,
    #[pyo3(get)]
    pub counts: bool,
    #[pyo3(get)]
    pub rel_check: bool,
    #[pyo3(get)]
    pub concordance_check: bool,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl KingConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, sample_set_id=\"all_samples\", sample_list=None, target_chromosomes=None, variants=None, block_size=10000, make_king_table=True, make_king=False, king_cutoff=None, king_table_filter=None, king_memory_mib=None, counts=False, rel_check=False, concordance_check=False, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "KingConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::KING_SAMPLE_SET_ID).to_string(),
                },
            )
        };
        let (sample_list_explicit, sample_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_list",
                &[("sample_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variants_explicit, variants): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variants",
                &[("variants_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::KING_BLOCK_SIZE,
                },
            )
        };
        let (make_king_table_explicit, make_king_table): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "make_king_table",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => true,
                },
            )
        };
        let (make_king_explicit, make_king): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "make_king", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (king_cutoff_explicit, king_cutoff): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "king_cutoff", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (king_table_filter_explicit, king_table_filter): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "king_table_filter",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (king_memory_mib_explicit, king_memory_mib): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "king_memory_mib",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (counts_explicit, counts): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "counts", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (rel_check_explicit, rel_check): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "rel_check", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (concordance_check_explicit, concordance_check): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "concordance_check",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "KingConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "sample_set_id",
                "sample_list",
                "target_chromosomes",
                "variants",
                "block_size",
                "make_king_table",
                "make_king",
                "king_cutoff",
                "king_table_filter",
                "king_memory_mib",
                "counts",
                "rel_check",
                "concordance_check",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                sample_set_id_explicit,
                sample_list_explicit,
                target_chromosomes_explicit,
                variants_explicit,
                block_size_explicit,
                make_king_table_explicit,
                make_king_explicit,
                king_cutoff_explicit,
                king_table_filter_explicit,
                king_memory_mib_explicit,
                counts_explicit,
                rel_check_explicit,
                concordance_check_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            sample_set_id,
            sample_list,
            target_chromosomes,
            variants,
            block_size,
            make_king_table,
            make_king,
            king_cutoff,
            king_table_filter,
            king_memory_mib,
            counts,
            rel_check,
            concordance_check,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("sample_list", self.sample_list.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("variants", self.variants.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("make_king_table", self.make_king_table)?;
        dict.set_item("make_king", self.make_king)?;
        dict.set_item("king_cutoff", self.king_cutoff)?;
        dict.set_item("king_table_filter", self.king_table_filter)?;
        dict.set_item("king_memory_mib", self.king_memory_mib)?;
        dict.set_item("counts", self.counts)?;
        dict.set_item("rel_check", self.rel_check)?;
        dict.set_item("concordance_check", self.concordance_check)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("sample_list", self.sample_list.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("variants", self.variants.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("make_king_table", self.make_king_table)?;
        kwargs.set_item("make_king", self.make_king)?;
        kwargs.set_item("king_cutoff", self.king_cutoff)?;
        kwargs.set_item("king_table_filter", self.king_table_filter)?;
        kwargs.set_item("king_memory_mib", self.king_memory_mib)?;
        kwargs.set_item("counts", self.counts)?;
        kwargs.set_item("rel_check", self.rel_check)?;
        kwargs.set_item("concordance_check", self.concordance_check)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::king_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::King)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::King).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "KingConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "KingConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(sample_list_file)]
    fn deprecated_sample_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "KingConfig.sample_list_file", "sample_list", "0.3.0")?;
        Ok(self.sample_list.clone())
    }
    #[getter(variants_file)]
    fn deprecated_variants_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "KingConfig.variants_file", "variants", "0.3.0")?;
        Ok(self.variants.clone())
    }
}
impl KingConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::KingArgs> {
        let mut args = empiroar::cli::KingArgs::with_required_paths(
            self.genetic_data.clone(),
            self.output.clone(),
        );
        args.sample_set_id = self.sample_set_id.clone();
        args.sample_list = self.sample_list.clone();
        args.target_chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|values| values.join(","));
        args.variants = self.variants.clone();
        args.block_size = self.block_size.clone();
        args.make_king_table = self.make_king_table.clone();
        args.make_king = self.make_king.clone();
        args.king_cutoff = self.king_cutoff.clone();
        args.king_table_filter = self.king_table_filter.clone();
        args.king_memory_mib = self.king_memory_mib.clone();
        args.counts = self.counts.clone();
        args.rel_check = self.rel_check.clone();
        args.concordance_check = self.concordance_check.clone();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct ConvertConfig {
    #[pyo3(get)]
    pub to: String,
    #[pyo3(get)]
    pub from: String,
    #[pyo3(get)]
    pub input: Option<String>,
    #[pyo3(get)]
    pub concat_samples: Vec<String>,
    #[pyo3(get)]
    pub concat_outer: bool,
    #[pyo3(get)]
    pub bed_glob: Option<String>,
    #[pyo3(get)]
    pub bed: Option<String>,
    #[pyo3(get)]
    pub bim: Option<String>,
    #[pyo3(get)]
    pub fam: Option<String>,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub rows_per_batch: usize,
    #[pyo3(get)]
    pub batches_per_file: usize,
    #[pyo3(get)]
    pub genotype_compression: PyGenotypeColumnCompression,
    #[pyo3(get)]
    pub backup_metadata: bool,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub min_hwe: Option<f64>,
    #[pyo3(get)]
    pub filter_samples: Option<String>,
    #[pyo3(get)]
    pub exclude_samples: Option<String>,
    #[pyo3(get)]
    pub working_dir: String,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub optimize_layout: bool,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub covariate_data: Option<String>,
    #[pyo3(get)]
    pub similarity_covariates: Vec<String>,
    #[pyo3(get)]
    pub sample_id_column: String,
    #[pyo3(get)]
    pub ordering_strategy: String,
    #[pyo3(get)]
    pub reference: Option<String>,
    #[pyo3(get)]
    pub reference_unaligned_variants: String,
    #[pyo3(get)]
    pub bim_ref_allele: String,
    #[pyo3(get)]
    pub ref_from_id: bool,
    #[pyo3(get)]
    pub embed_variant_qc: bool,
    #[pyo3(get)]
    pub embed_variant_qc_hwe: bool,
    #[pyo3(get)]
    pub hard_calls: Option<String>,
    #[pyo3(get)]
    pub hard_call_min_probability: Option<f64>,
    #[pyo3(get)]
    pub hard_call_max_dosage_distance: Option<f64>,
    #[pyo3(get)]
    pub vcf: Option<String>,
    #[pyo3(get)]
    pub vcf_glob: Option<String>,
    #[pyo3(get)]
    pub vcf_multiallelic: String,
    #[pyo3(get)]
    pub vcf_symbolic_alt: String,
    #[pyo3(get)]
    pub vcf_unknown_contig: String,
    #[pyo3(get)]
    pub vcf_ploidy: String,
    #[pyo3(get)]
    pub vcf_half_call: String,
    #[pyo3(get)]
    pub vcf_index_cache: String,
    #[pyo3(get)]
    pub vcf_remote_access: String,
    #[pyo3(get)]
    pub vcf_read_block_size: usize,
    #[pyo3(get)]
    pub vcf_reference_check: bool,
    #[pyo3(get)]
    pub bgen: Option<String>,
    #[pyo3(get)]
    pub bgen_glob: Option<String>,
    #[pyo3(get)]
    pub bgen_sample: Option<String>,
    #[pyo3(get)]
    pub bgen_symbolic_allele: String,
    #[pyo3(get)]
    pub bgen_index_cache: String,
    #[pyo3(get)]
    pub bgen_remote_access: String,
    #[pyo3(get)]
    pub bgen_read_block_size: usize,
    #[pyo3(get)]
    pub bgen_bits: u8,
    #[pyo3(get)]
    pub bgen_compression: String,
    #[pyo3(get)]
    pub pgen: Option<String>,
    #[pyo3(get)]
    pub pgen_glob: Option<String>,
    #[pyo3(get)]
    pub pgen_pvar: Option<String>,
    #[pyo3(get)]
    pub pgen_psam: Option<String>,
    #[pyo3(get)]
    pub pgen_remote_access: String,
    #[pyo3(get)]
    pub pgen_read_block_size: usize,
    #[pyo3(get)]
    pub trees: Option<String>,
    #[pyo3(get)]
    pub trees_chroms: Option<String>,
    #[pyo3(get)]
    pub trees_allele_labelling: Option<String>,
    #[pyo3(get)]
    pub trees_alt_major_fraction: Option<f64>,
    #[pyo3(get)]
    pub trees_alt_major_seed: Option<u64>,
    #[pyo3(get)]
    pub trees_memory_ceiling_bytes: Option<usize>,
    #[pyo3(get)]
    pub trees_reference_report: Option<String>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl ConvertConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(output, /, *, to=\"roar\", from=\"plink\", input=None, concat_samples=[], concat_outer=False, bed_glob=None, bed=None, bim=None, fam=None, chromosomes=None, write_mode=\"error-if-exists\", rows_per_batch=1000, batches_per_file=10, genotype_compression=\"zstd\", backup_metadata=False, variant_list=None, min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, min_hwe=None, filter_samples=None, exclude_samples=None, working_dir=\"/tmp/empiroar/convert\", resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, optimize_layout=True, sample_set_config=None, sample_set=None, covariate_data=None, similarity_covariates=..., sample_id_column=\"person_id\", ordering_strategy=\"hilbert\", reference=None, reference_unaligned_variants=\"keep\", bim_ref_allele=\"unknown\", ref_from_id=False, embed_variant_qc=False, embed_variant_qc_hwe=False, hard_calls=None, hard_call_min_probability=None, hard_call_max_dosage_distance=None, vcf=None, vcf_glob=None, vcf_multiallelic=\"split\", vcf_symbolic_alt=\"error\", vcf_unknown_contig=\"error\", vcf_ploidy=\"collapse\", vcf_half_call=\"missing\", vcf_index_cache=\"auto\", vcf_remote_access=\"range\", vcf_read_block_size=4194304, vcf_reference_check=False, bgen=None, bgen_glob=None, bgen_sample=None, bgen_symbolic_allele=\"error\", bgen_index_cache=\"auto\", bgen_remote_access=\"range\", bgen_read_block_size=4194304, bgen_bits=8, bgen_compression=\"zlib\", pgen=None, pgen_glob=None, pgen_pvar=None, pgen_psam=None, pgen_remote_access=\"range\", pgen_read_block_size=4194304, trees=None, trees_chroms=None, trees_allele_labelling=None, trees_alt_major_fraction=None, trees_alt_major_seed=None, trees_memory_ceiling_bytes=None, trees_reference_report=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 1 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 1 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (to_explicit, to): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "to", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "roar".to_string(),
                },
            )
        };
        let (from_explicit, from): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "from",
                &[("input_format", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "plink".to_string(),
                },
            )
        };
        let (input_explicit, input): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "input",
                &[("input_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(
                            crate::input_ref::extract_input_path(
                                &value,
                                "ConvertConfig",
                                "input",
                                &["RoarDataset"],
                                &mut input_refs,
                            )?,
                        )
                    }
                    _ => None,
                },
            )
        };
        let (concat_samples_explicit, concat_samples): (bool, Vec<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "concat_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => Vec::new(),
                },
            )
        };
        let (concat_outer_explicit, concat_outer): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "concat_outer", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (bed_glob_explicit, bed_glob): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "bed_glob", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (bed_explicit, bed): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bed",
                &[("bed_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (bim_explicit, bim): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bim",
                &[("bim_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (fam_explicit, fam): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "fam",
                &[("fam_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (rows_per_batch_explicit, rows_per_batch): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "rows_per_batch",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::CONVERT_ROWS_PER_BATCH,
                },
            )
        };
        let (batches_per_file_explicit, batches_per_file): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "batches_per_file",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::CONVERT_BATCHES_PER_FILE,
                },
            )
        };
        let (
            genotype_compression_explicit,
            genotype_compression,
        ): (bool, PyGenotypeColumnCompression) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "genotype_compression",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => {
                        crate::genotype_compression::parse_genotype_compression(&value)?
                    }
                    None => PyGenotypeColumnCompression::Zstd,
                },
            )
        };
        let (backup_metadata_explicit, backup_metadata): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "backup_metadata",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_list",
                &[("variant_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_missing",
                &[("max_missingness", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (min_hwe_explicit, min_hwe): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_hwe",
                &[("min_hwe_pvalue", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (filter_samples_explicit, filter_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "filter_samples",
                &[("filter_sample_set_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (exclude_samples_explicit, exclude_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "exclude_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (working_dir_explicit, working_dir): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "working_dir", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => (embed_defaults::CONVERT_WORKING_DIR).to_string(),
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (optimize_layout_explicit, optimize_layout): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "optimize_layout",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => true,
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set",
                &[("sample_sets", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (covariate_data_explicit, covariate_data): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "covariate_data",
                &[("covariate_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            similarity_covariates_explicit,
            similarity_covariates,
        ): (bool, Vec<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "similarity_covariates",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => ("PC1,PC2,PC3,PC4").split(',').map(str::to_string).collect(),
                },
            )
        };
        let (sample_id_column_explicit, sample_id_column): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_id_column",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("person_id").to_string(),
                },
            )
        };
        let (ordering_strategy_explicit, ordering_strategy): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "ordering_strategy",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("hilbert").to_string(),
                },
            )
        };
        let (reference_explicit, reference): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "reference",
                &[("reference_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            reference_unaligned_variants_explicit,
            reference_unaligned_variants,
        ): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "reference_unaligned_variants",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "keep".to_string(),
                },
            )
        };
        let (bim_ref_allele_explicit, bim_ref_allele): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bim_ref_allele",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "unknown".to_string(),
                },
            )
        };
        let (ref_from_id_explicit, ref_from_id): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "ref_from_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (embed_variant_qc_explicit, embed_variant_qc): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "embed_variant_qc",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (embed_variant_qc_hwe_explicit, embed_variant_qc_hwe): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "embed_variant_qc_hwe",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (hard_calls_explicit, hard_calls): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "hard_calls", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => Some(value.extract::<String>()?),
                    _ => None,
                },
            )
        };
        let (
            hard_call_min_probability_explicit,
            hard_call_min_probability,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "hard_call_min_probability",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            hard_call_max_dosage_distance_explicit,
            hard_call_max_dosage_distance,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "hard_call_max_dosage_distance",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (vcf_explicit, vcf): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "vcf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (vcf_glob_explicit, vcf_glob): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "vcf_glob", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (vcf_multiallelic_explicit, vcf_multiallelic): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_multiallelic",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "split".to_string(),
                },
            )
        };
        let (vcf_symbolic_alt_explicit, vcf_symbolic_alt): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_symbolic_alt",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error".to_string(),
                },
            )
        };
        let (vcf_unknown_contig_explicit, vcf_unknown_contig): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_unknown_contig",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error".to_string(),
                },
            )
        };
        let (vcf_ploidy_explicit, vcf_ploidy): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "vcf_ploidy", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "collapse".to_string(),
                },
            )
        };
        let (vcf_half_call_explicit, vcf_half_call): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "vcf_half_call", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "missing".to_string(),
                },
            )
        };
        let (vcf_index_cache_explicit, vcf_index_cache): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_index_cache",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "auto".to_string(),
                },
            )
        };
        let (vcf_remote_access_explicit, vcf_remote_access): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_remote_access",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "range".to_string(),
                },
            )
        };
        let (vcf_read_block_size_explicit, vcf_read_block_size): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_read_block_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::CONVERT_VCF_READ_BLOCK_SIZE,
                },
            )
        };
        let (vcf_reference_check_explicit, vcf_reference_check): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "vcf_reference_check",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (bgen_explicit, bgen): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "bgen", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (bgen_glob_explicit, bgen_glob): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "bgen_glob", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (bgen_sample_explicit, bgen_sample): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "bgen_sample", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (bgen_symbolic_allele_explicit, bgen_symbolic_allele): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bgen_symbolic_allele",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error".to_string(),
                },
            )
        };
        let (bgen_index_cache_explicit, bgen_index_cache): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bgen_index_cache",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "auto".to_string(),
                },
            )
        };
        let (bgen_remote_access_explicit, bgen_remote_access): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bgen_remote_access",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "range".to_string(),
                },
            )
        };
        let (bgen_read_block_size_explicit, bgen_read_block_size): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bgen_read_block_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::CONVERT_BGEN_READ_BLOCK_SIZE,
                },
            )
        };
        let (bgen_bits_explicit, bgen_bits): (bool, u8) = {
            let supplied = take_argument(py, args, &kwargs, None, "bgen_bits", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u8>()?,
                    None => embed_defaults::CONVERT_BGEN_BITS,
                },
            )
        };
        let (bgen_compression_explicit, bgen_compression): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "bgen_compression",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "zlib".to_string(),
                },
            )
        };
        let (pgen_explicit, pgen): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "pgen", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (pgen_glob_explicit, pgen_glob): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "pgen_glob", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (pgen_pvar_explicit, pgen_pvar): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "pgen_pvar", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (pgen_psam_explicit, pgen_psam): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "pgen_psam", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (pgen_remote_access_explicit, pgen_remote_access): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "pgen_remote_access",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "range".to_string(),
                },
            )
        };
        let (pgen_read_block_size_explicit, pgen_read_block_size): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "pgen_read_block_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::CONVERT_PGEN_READ_BLOCK_SIZE,
                },
            )
        };
        let (trees_explicit, trees): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "trees", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (trees_chroms_explicit, trees_chroms): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "trees_chroms", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            trees_allele_labelling_explicit,
            trees_allele_labelling,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trees_allele_labelling",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            trees_alt_major_fraction_explicit,
            trees_alt_major_fraction,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trees_alt_major_fraction",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (trees_alt_major_seed_explicit, trees_alt_major_seed): (bool, Option<u64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trees_alt_major_seed",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u64>>()?,
                    None => None,
                },
            )
        };
        let (
            trees_memory_ceiling_bytes_explicit,
            trees_memory_ceiling_bytes,
        ): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trees_memory_ceiling_bytes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (
            trees_reference_report_explicit,
            trees_reference_report,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trees_reference_report",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<empiroar::cli::args::OutputFormat>(&to, "to")?;
        parse_value_enum::<empiroar::cli::args::InputFormat>(&from, "from")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        parse_value_enum::<
            empiroar::ReferenceUnalignedVariants,
        >(&reference_unaligned_variants, "reference_unaligned_variants")?;
        parse_value_enum::<empiroar::BimRefAllele>(&bim_ref_allele, "bim_ref_allele")?;
        if let Some(value) = &hard_calls {
            parse_value_enum::<
                empiroar::cli::args::HardCallRuleName,
            >(value, "hard_calls")?;
        }
        parse_value_enum::<
            empiroar::vcf::MultiallelicPolicy,
        >(&vcf_multiallelic, "vcf_multiallelic")?;
        parse_value_enum::<
            empiroar::vcf::SymbolicAltPolicy,
        >(&vcf_symbolic_alt, "vcf_symbolic_alt")?;
        parse_value_enum::<
            empiroar::vcf::UnknownContigPolicy,
        >(&vcf_unknown_contig, "vcf_unknown_contig")?;
        parse_value_enum::<empiroar::vcf::PloidyPolicy>(&vcf_ploidy, "vcf_ploidy")?;
        parse_value_enum::<
            empiroar::vcf::HalfCallPolicy,
        >(&vcf_half_call, "vcf_half_call")?;
        parse_value_enum::<
            empiroar::vcf::SidecarPolicy,
        >(&vcf_index_cache, "vcf_index_cache")?;
        parse_value_enum::<
            empiroar::vcf::RemoteAccess,
        >(&vcf_remote_access, "vcf_remote_access")?;
        parse_value_enum::<
            empiroar::bgen::SymbolicAllelePolicy,
        >(&bgen_symbolic_allele, "bgen_symbolic_allele")?;
        parse_value_enum::<
            empiroar::bgen::SidecarPolicy,
        >(&bgen_index_cache, "bgen_index_cache")?;
        parse_value_enum::<
            empiroar::bgen::RemoteAccess,
        >(&bgen_remote_access, "bgen_remote_access")?;
        parse_value_enum::<
            empiroar::bgen::Compression,
        >(&bgen_compression, "bgen_compression")?;
        parse_value_enum::<
            empiroar::pgen::RemoteAccess,
        >(&pgen_remote_access, "pgen_remote_access")?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "ConvertConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("input", input.as_deref(), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "to",
                "from",
                "input",
                "concat_samples",
                "concat_outer",
                "bed_glob",
                "bed",
                "bim",
                "fam",
                "output",
                "chromosomes",
                "write_mode",
                "rows_per_batch",
                "batches_per_file",
                "genotype_compression",
                "backup_metadata",
                "variant_list",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "min_hwe",
                "filter_samples",
                "exclude_samples",
                "working_dir",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "optimize_layout",
                "sample_set_config",
                "sample_set",
                "covariate_data",
                "similarity_covariates",
                "sample_id_column",
                "ordering_strategy",
                "reference",
                "reference_unaligned_variants",
                "bim_ref_allele",
                "ref_from_id",
                "embed_variant_qc",
                "embed_variant_qc_hwe",
                "hard_calls",
                "hard_call_min_probability",
                "hard_call_max_dosage_distance",
                "vcf",
                "vcf_glob",
                "vcf_multiallelic",
                "vcf_symbolic_alt",
                "vcf_unknown_contig",
                "vcf_ploidy",
                "vcf_half_call",
                "vcf_index_cache",
                "vcf_remote_access",
                "vcf_read_block_size",
                "vcf_reference_check",
                "bgen",
                "bgen_glob",
                "bgen_sample",
                "bgen_symbolic_allele",
                "bgen_index_cache",
                "bgen_remote_access",
                "bgen_read_block_size",
                "bgen_bits",
                "bgen_compression",
                "pgen",
                "pgen_glob",
                "pgen_pvar",
                "pgen_psam",
                "pgen_remote_access",
                "pgen_read_block_size",
                "trees",
                "trees_chroms",
                "trees_allele_labelling",
                "trees_alt_major_fraction",
                "trees_alt_major_seed",
                "trees_memory_ceiling_bytes",
                "trees_reference_report",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                to_explicit,
                from_explicit,
                input_explicit,
                concat_samples_explicit,
                concat_outer_explicit,
                bed_glob_explicit,
                bed_explicit,
                bim_explicit,
                fam_explicit,
                output_explicit,
                chromosomes_explicit,
                write_mode_explicit,
                rows_per_batch_explicit,
                batches_per_file_explicit,
                genotype_compression_explicit,
                backup_metadata_explicit,
                variant_list_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                min_hwe_explicit,
                filter_samples_explicit,
                exclude_samples_explicit,
                working_dir_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                optimize_layout_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                covariate_data_explicit,
                similarity_covariates_explicit,
                sample_id_column_explicit,
                ordering_strategy_explicit,
                reference_explicit,
                reference_unaligned_variants_explicit,
                bim_ref_allele_explicit,
                ref_from_id_explicit,
                embed_variant_qc_explicit,
                embed_variant_qc_hwe_explicit,
                hard_calls_explicit,
                hard_call_min_probability_explicit,
                hard_call_max_dosage_distance_explicit,
                vcf_explicit,
                vcf_glob_explicit,
                vcf_multiallelic_explicit,
                vcf_symbolic_alt_explicit,
                vcf_unknown_contig_explicit,
                vcf_ploidy_explicit,
                vcf_half_call_explicit,
                vcf_index_cache_explicit,
                vcf_remote_access_explicit,
                vcf_read_block_size_explicit,
                vcf_reference_check_explicit,
                bgen_explicit,
                bgen_glob_explicit,
                bgen_sample_explicit,
                bgen_symbolic_allele_explicit,
                bgen_index_cache_explicit,
                bgen_remote_access_explicit,
                bgen_read_block_size_explicit,
                bgen_bits_explicit,
                bgen_compression_explicit,
                pgen_explicit,
                pgen_glob_explicit,
                pgen_pvar_explicit,
                pgen_psam_explicit,
                pgen_remote_access_explicit,
                pgen_read_block_size_explicit,
                trees_explicit,
                trees_chroms_explicit,
                trees_allele_labelling_explicit,
                trees_alt_major_fraction_explicit,
                trees_alt_major_seed_explicit,
                trees_memory_ceiling_bytes_explicit,
                trees_reference_report_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            to,
            from,
            input,
            concat_samples,
            concat_outer,
            bed_glob,
            bed,
            bim,
            fam,
            output,
            chromosomes,
            write_mode,
            rows_per_batch,
            batches_per_file,
            genotype_compression,
            backup_metadata,
            variant_list,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            min_hwe,
            filter_samples,
            exclude_samples,
            working_dir,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            optimize_layout,
            sample_set_config,
            sample_set,
            covariate_data,
            similarity_covariates,
            sample_id_column,
            ordering_strategy,
            reference,
            reference_unaligned_variants,
            bim_ref_allele,
            ref_from_id,
            embed_variant_qc,
            embed_variant_qc_hwe,
            hard_calls,
            hard_call_min_probability,
            hard_call_max_dosage_distance,
            vcf,
            vcf_glob,
            vcf_multiallelic,
            vcf_symbolic_alt,
            vcf_unknown_contig,
            vcf_ploidy,
            vcf_half_call,
            vcf_index_cache,
            vcf_remote_access,
            vcf_read_block_size,
            vcf_reference_check,
            bgen,
            bgen_glob,
            bgen_sample,
            bgen_symbolic_allele,
            bgen_index_cache,
            bgen_remote_access,
            bgen_read_block_size,
            bgen_bits,
            bgen_compression,
            pgen,
            pgen_glob,
            pgen_pvar,
            pgen_psam,
            pgen_remote_access,
            pgen_read_block_size,
            trees,
            trees_chroms,
            trees_allele_labelling,
            trees_alt_major_fraction,
            trees_alt_major_seed,
            trees_memory_ceiling_bytes,
            trees_reference_report,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("to", self.to.clone())?;
        dict.set_item("from", self.from.clone())?;
        dict.set_item("input", self.input.clone())?;
        dict.set_item("concat_samples", self.concat_samples.clone())?;
        dict.set_item("concat_outer", self.concat_outer)?;
        dict.set_item("bed_glob", self.bed_glob.clone())?;
        dict.set_item("bed", self.bed.clone())?;
        dict.set_item("bim", self.bim.clone())?;
        dict.set_item("fam", self.fam.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("rows_per_batch", self.rows_per_batch)?;
        dict.set_item("batches_per_file", self.batches_per_file)?;
        dict.set_item("genotype_compression", self.genotype_compression.as_str())?;
        dict.set_item("backup_metadata", self.backup_metadata)?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("min_hwe", self.min_hwe)?;
        dict.set_item("filter_samples", self.filter_samples.clone())?;
        dict.set_item("exclude_samples", self.exclude_samples.clone())?;
        dict.set_item("working_dir", self.working_dir.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("optimize_layout", self.optimize_layout)?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("covariate_data", self.covariate_data.clone())?;
        dict.set_item("similarity_covariates", self.similarity_covariates.clone())?;
        dict.set_item("sample_id_column", self.sample_id_column.clone())?;
        dict.set_item("ordering_strategy", self.ordering_strategy.clone())?;
        dict.set_item("reference", self.reference.clone())?;
        dict.set_item(
            "reference_unaligned_variants",
            self.reference_unaligned_variants.clone(),
        )?;
        dict.set_item("bim_ref_allele", self.bim_ref_allele.clone())?;
        dict.set_item("ref_from_id", self.ref_from_id)?;
        dict.set_item("embed_variant_qc", self.embed_variant_qc)?;
        dict.set_item("embed_variant_qc_hwe", self.embed_variant_qc_hwe)?;
        dict.set_item("hard_calls", self.hard_calls.clone())?;
        dict.set_item("hard_call_min_probability", self.hard_call_min_probability)?;
        dict.set_item(
            "hard_call_max_dosage_distance",
            self.hard_call_max_dosage_distance,
        )?;
        dict.set_item("vcf", self.vcf.clone())?;
        dict.set_item("vcf_glob", self.vcf_glob.clone())?;
        dict.set_item("vcf_multiallelic", self.vcf_multiallelic.clone())?;
        dict.set_item("vcf_symbolic_alt", self.vcf_symbolic_alt.clone())?;
        dict.set_item("vcf_unknown_contig", self.vcf_unknown_contig.clone())?;
        dict.set_item("vcf_ploidy", self.vcf_ploidy.clone())?;
        dict.set_item("vcf_half_call", self.vcf_half_call.clone())?;
        dict.set_item("vcf_index_cache", self.vcf_index_cache.clone())?;
        dict.set_item("vcf_remote_access", self.vcf_remote_access.clone())?;
        dict.set_item("vcf_read_block_size", self.vcf_read_block_size)?;
        dict.set_item("vcf_reference_check", self.vcf_reference_check)?;
        dict.set_item("bgen", self.bgen.clone())?;
        dict.set_item("bgen_glob", self.bgen_glob.clone())?;
        dict.set_item("bgen_sample", self.bgen_sample.clone())?;
        dict.set_item("bgen_symbolic_allele", self.bgen_symbolic_allele.clone())?;
        dict.set_item("bgen_index_cache", self.bgen_index_cache.clone())?;
        dict.set_item("bgen_remote_access", self.bgen_remote_access.clone())?;
        dict.set_item("bgen_read_block_size", self.bgen_read_block_size)?;
        dict.set_item("bgen_bits", self.bgen_bits.clone())?;
        dict.set_item("bgen_compression", self.bgen_compression.clone())?;
        dict.set_item("pgen", self.pgen.clone())?;
        dict.set_item("pgen_glob", self.pgen_glob.clone())?;
        dict.set_item("pgen_pvar", self.pgen_pvar.clone())?;
        dict.set_item("pgen_psam", self.pgen_psam.clone())?;
        dict.set_item("pgen_remote_access", self.pgen_remote_access.clone())?;
        dict.set_item("pgen_read_block_size", self.pgen_read_block_size)?;
        dict.set_item("trees", self.trees.clone())?;
        dict.set_item("trees_chroms", self.trees_chroms.clone())?;
        dict.set_item("trees_allele_labelling", self.trees_allele_labelling.clone())?;
        dict.set_item("trees_alt_major_fraction", self.trees_alt_major_fraction)?;
        dict.set_item("trees_alt_major_seed", self.trees_alt_major_seed)?;
        dict.set_item("trees_memory_ceiling_bytes", self.trees_memory_ceiling_bytes)?;
        dict.set_item("trees_reference_report", self.trees_reference_report.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![self.output.clone().into_py_any(py) ?,];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("to", self.to.clone())?;
        kwargs.set_item("from", self.from.clone())?;
        kwargs.set_item("input", self.input.clone())?;
        kwargs.set_item("concat_samples", self.concat_samples.clone())?;
        kwargs.set_item("concat_outer", self.concat_outer)?;
        kwargs.set_item("bed_glob", self.bed_glob.clone())?;
        kwargs.set_item("bed", self.bed.clone())?;
        kwargs.set_item("bim", self.bim.clone())?;
        kwargs.set_item("fam", self.fam.clone())?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("rows_per_batch", self.rows_per_batch)?;
        kwargs.set_item("batches_per_file", self.batches_per_file)?;
        kwargs.set_item("genotype_compression", self.genotype_compression.as_str())?;
        kwargs.set_item("backup_metadata", self.backup_metadata)?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("min_hwe", self.min_hwe)?;
        kwargs.set_item("filter_samples", self.filter_samples.clone())?;
        kwargs.set_item("exclude_samples", self.exclude_samples.clone())?;
        kwargs.set_item("working_dir", self.working_dir.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("optimize_layout", self.optimize_layout)?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("covariate_data", self.covariate_data.clone())?;
        kwargs.set_item("similarity_covariates", self.similarity_covariates.clone())?;
        kwargs.set_item("sample_id_column", self.sample_id_column.clone())?;
        kwargs.set_item("ordering_strategy", self.ordering_strategy.clone())?;
        kwargs.set_item("reference", self.reference.clone())?;
        kwargs
            .set_item(
                "reference_unaligned_variants",
                self.reference_unaligned_variants.clone(),
            )?;
        kwargs.set_item("bim_ref_allele", self.bim_ref_allele.clone())?;
        kwargs.set_item("ref_from_id", self.ref_from_id)?;
        kwargs.set_item("embed_variant_qc", self.embed_variant_qc)?;
        kwargs.set_item("embed_variant_qc_hwe", self.embed_variant_qc_hwe)?;
        kwargs.set_item("hard_calls", self.hard_calls.clone())?;
        kwargs.set_item("hard_call_min_probability", self.hard_call_min_probability)?;
        kwargs
            .set_item(
                "hard_call_max_dosage_distance",
                self.hard_call_max_dosage_distance,
            )?;
        kwargs.set_item("vcf", self.vcf.clone())?;
        kwargs.set_item("vcf_glob", self.vcf_glob.clone())?;
        kwargs.set_item("vcf_multiallelic", self.vcf_multiallelic.clone())?;
        kwargs.set_item("vcf_symbolic_alt", self.vcf_symbolic_alt.clone())?;
        kwargs.set_item("vcf_unknown_contig", self.vcf_unknown_contig.clone())?;
        kwargs.set_item("vcf_ploidy", self.vcf_ploidy.clone())?;
        kwargs.set_item("vcf_half_call", self.vcf_half_call.clone())?;
        kwargs.set_item("vcf_index_cache", self.vcf_index_cache.clone())?;
        kwargs.set_item("vcf_remote_access", self.vcf_remote_access.clone())?;
        kwargs.set_item("vcf_read_block_size", self.vcf_read_block_size)?;
        kwargs.set_item("vcf_reference_check", self.vcf_reference_check)?;
        kwargs.set_item("bgen", self.bgen.clone())?;
        kwargs.set_item("bgen_glob", self.bgen_glob.clone())?;
        kwargs.set_item("bgen_sample", self.bgen_sample.clone())?;
        kwargs.set_item("bgen_symbolic_allele", self.bgen_symbolic_allele.clone())?;
        kwargs.set_item("bgen_index_cache", self.bgen_index_cache.clone())?;
        kwargs.set_item("bgen_remote_access", self.bgen_remote_access.clone())?;
        kwargs.set_item("bgen_read_block_size", self.bgen_read_block_size)?;
        kwargs.set_item("bgen_bits", self.bgen_bits.clone())?;
        kwargs.set_item("bgen_compression", self.bgen_compression.clone())?;
        kwargs.set_item("pgen", self.pgen.clone())?;
        kwargs.set_item("pgen_glob", self.pgen_glob.clone())?;
        kwargs.set_item("pgen_pvar", self.pgen_pvar.clone())?;
        kwargs.set_item("pgen_psam", self.pgen_psam.clone())?;
        kwargs.set_item("pgen_remote_access", self.pgen_remote_access.clone())?;
        kwargs.set_item("pgen_read_block_size", self.pgen_read_block_size)?;
        kwargs.set_item("trees", self.trees.clone())?;
        kwargs.set_item("trees_chroms", self.trees_chroms.clone())?;
        kwargs.set_item("trees_allele_labelling", self.trees_allele_labelling.clone())?;
        kwargs.set_item("trees_alt_major_fraction", self.trees_alt_major_fraction)?;
        kwargs.set_item("trees_alt_major_seed", self.trees_alt_major_seed)?;
        kwargs.set_item("trees_memory_ceiling_bytes", self.trees_memory_ceiling_bytes)?;
        kwargs.set_item("trees_reference_report", self.trees_reference_report.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::convert_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Convert)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Convert).run(py, slf.as_any())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "ConvertConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(input_format)]
    fn deprecated_input_format(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "ConvertConfig.input_format", "from", "0.3.0")?;
        Ok(self.from.clone())
    }
    #[getter(input_path)]
    fn deprecated_input_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.input_path", "input", "0.3.0")?;
        Ok(self.input.clone())
    }
    #[getter(bed_path)]
    fn deprecated_bed_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.bed_path", "bed", "0.3.0")?;
        Ok(self.bed.clone())
    }
    #[getter(bim_path)]
    fn deprecated_bim_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.bim_path", "bim", "0.3.0")?;
        Ok(self.bim.clone())
    }
    #[getter(fam_path)]
    fn deprecated_fam_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.fam_path", "fam", "0.3.0")?;
        Ok(self.fam.clone())
    }
    #[getter(variant_list_file)]
    fn deprecated_variant_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.variant_list_file", "variant_list", "0.3.0")?;
        Ok(self.variant_list.clone())
    }
    #[getter(max_missingness)]
    fn deprecated_max_missingness(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        warn_deprecated(py, "ConvertConfig.max_missingness", "max_missing", "0.3.0")?;
        Ok(self.max_missing.clone())
    }
    #[getter(min_hwe_pvalue)]
    fn deprecated_min_hwe_pvalue(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        warn_deprecated(py, "ConvertConfig.min_hwe_pvalue", "min_hwe", "0.3.0")?;
        Ok(self.min_hwe.clone())
    }
    #[getter(filter_sample_set_file)]
    fn deprecated_filter_sample_set_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "ConvertConfig.filter_sample_set_file",
            "filter_samples",
            "0.3.0",
        )?;
        Ok(self.filter_samples.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "ConvertConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
    #[getter(sample_sets)]
    fn deprecated_sample_sets(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<HashMap<String, String>>> {
        warn_deprecated(py, "ConvertConfig.sample_sets", "sample_set", "0.3.0")?;
        Ok(self.sample_set.clone())
    }
    #[getter(covariate_data_path)]
    fn deprecated_covariate_data_path(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "ConvertConfig.covariate_data_path",
            "covariate_data",
            "0.3.0",
        )?;
        Ok(self.covariate_data.clone())
    }
    #[getter(reference_path)]
    fn deprecated_reference_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(py, "ConvertConfig.reference_path", "reference", "0.3.0")?;
        Ok(self.reference.clone())
    }
}
impl ConvertConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::ConvertArgs> {
        Ok(empiroar::cli::ConvertArgs {
            to: parse_value_enum::<empiroar::cli::args::OutputFormat>(&self.to, "to")?,
            from: parse_value_enum::<
                empiroar::cli::args::InputFormat,
            >(&self.from, "from")?,
            input: self.input.clone(),
            concat_samples: self.concat_samples.clone(),
            concat_outer: self.concat_outer.clone(),
            bed_glob: self.bed_glob.clone(),
            bed: self.bed.clone(),
            bim: self.bim.clone(),
            fam: self.fam.clone(),
            output: self.output.clone(),
            chromosomes: self.chromosomes.as_ref().map(|values| values.join(",")),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            rows_per_batch: self.rows_per_batch.clone(),
            batches_per_file: self.batches_per_file.clone(),
            genotype_compression: self.genotype_compression.into(),
            backup_metadata: self.backup_metadata.clone(),
            variant_list: self.variant_list.clone(),
            variant_qc: empiroar::cli::args::VariantQcThresholdArgs {
                min_mac: self.min_mac.clone(),
                max_mac: self.max_mac.clone(),
                min_maf: self.min_maf.clone(),
                max_maf: self.max_maf.clone(),
                max_missing: self.max_missing.clone(),
            },
            min_hwe: self.min_hwe.clone(),
            filter_samples: self.filter_samples.clone(),
            exclude_samples: self.exclude_samples.clone(),
            working_dir: self.working_dir.clone(),
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            optimize_layout: self.optimize_layout.clone(),
            sample_set_config: self.sample_set_config.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            covariate_data: self.covariate_data.clone(),
            similarity_covariates: self.similarity_covariates.join(","),
            sample_id_column: self.sample_id_column.clone(),
            ordering_strategy: self.ordering_strategy.clone(),
            reference: self.reference.clone(),
            reference_unaligned_variants: parse_value_enum::<
                empiroar::ReferenceUnalignedVariants,
            >(&self.reference_unaligned_variants, "reference_unaligned_variants")?,
            bim_ref_allele: parse_value_enum::<
                empiroar::BimRefAllele,
            >(&self.bim_ref_allele, "bim_ref_allele")?,
            ref_from_id: self.ref_from_id.clone(),
            embed_variant_qc: self.embed_variant_qc.clone(),
            embed_variant_qc_hwe: self.embed_variant_qc_hwe.clone(),
            hard_calls: self
                .hard_calls
                .as_deref()
                .map(|value| parse_value_enum::<
                    empiroar::cli::args::HardCallRuleName,
                >(value, "hard_calls"))
                .transpose()?,
            hard_call_min_probability: self.hard_call_min_probability.clone(),
            hard_call_max_dosage_distance: self.hard_call_max_dosage_distance.clone(),
            vcf: self.vcf.clone(),
            vcf_glob: self.vcf_glob.clone(),
            vcf_multiallelic: parse_value_enum::<
                empiroar::vcf::MultiallelicPolicy,
            >(&self.vcf_multiallelic, "vcf_multiallelic")?,
            vcf_symbolic_alt: parse_value_enum::<
                empiroar::vcf::SymbolicAltPolicy,
            >(&self.vcf_symbolic_alt, "vcf_symbolic_alt")?,
            vcf_unknown_contig: parse_value_enum::<
                empiroar::vcf::UnknownContigPolicy,
            >(&self.vcf_unknown_contig, "vcf_unknown_contig")?,
            vcf_ploidy: parse_value_enum::<
                empiroar::vcf::PloidyPolicy,
            >(&self.vcf_ploidy, "vcf_ploidy")?,
            vcf_half_call: parse_value_enum::<
                empiroar::vcf::HalfCallPolicy,
            >(&self.vcf_half_call, "vcf_half_call")?,
            vcf_index_cache: parse_value_enum::<
                empiroar::vcf::SidecarPolicy,
            >(&self.vcf_index_cache, "vcf_index_cache")?,
            vcf_remote_access: parse_value_enum::<
                empiroar::vcf::RemoteAccess,
            >(&self.vcf_remote_access, "vcf_remote_access")?,
            vcf_read_block_size: self.vcf_read_block_size.clone(),
            vcf_reference_check: self.vcf_reference_check.clone(),
            bgen: self.bgen.clone(),
            bgen_glob: self.bgen_glob.clone(),
            bgen_sample: self.bgen_sample.clone(),
            bgen_symbolic_allele: parse_value_enum::<
                empiroar::bgen::SymbolicAllelePolicy,
            >(&self.bgen_symbolic_allele, "bgen_symbolic_allele")?,
            bgen_index_cache: parse_value_enum::<
                empiroar::bgen::SidecarPolicy,
            >(&self.bgen_index_cache, "bgen_index_cache")?,
            bgen_remote_access: parse_value_enum::<
                empiroar::bgen::RemoteAccess,
            >(&self.bgen_remote_access, "bgen_remote_access")?,
            bgen_read_block_size: self.bgen_read_block_size.clone(),
            bgen_bits: self.bgen_bits.clone(),
            bgen_compression: parse_value_enum::<
                empiroar::bgen::Compression,
            >(&self.bgen_compression, "bgen_compression")?,
            pgen: self.pgen.clone(),
            pgen_glob: self.pgen_glob.clone(),
            pgen_pvar: self.pgen_pvar.clone(),
            pgen_psam: self.pgen_psam.clone(),
            pgen_remote_access: parse_value_enum::<
                empiroar::pgen::RemoteAccess,
            >(&self.pgen_remote_access, "pgen_remote_access")?,
            pgen_read_block_size: self.pgen_read_block_size.clone(),
            trees: self.trees.clone(),
            trees_chroms: self.trees_chroms.clone(),
            trees_allele_labelling: self.trees_allele_labelling.clone(),
            trees_alt_major_fraction: self.trees_alt_major_fraction.clone(),
            trees_alt_major_seed: self.trees_alt_major_seed.clone(),
            trees_memory_ceiling_bytes: self.trees_memory_ceiling_bytes.clone(),
            trees_reference_report: self.trees_reference_report.clone(),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct VariantQcConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub all_samples: bool,
    #[pyo3(get)]
    pub hwe: bool,
    #[pyo3(get)]
    pub batch_size: usize,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub missing_sample_ids: bool,
    #[pyo3(get)]
    pub ref_sample_ids: bool,
    #[pyo3(get)]
    pub sample_ids: bool,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub region: Option<String>,
    #[pyo3(get)]
    pub chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl VariantQcConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, all_samples=False, hwe=False, batch_size=10000, sample_set_config=None, sample_set=None, missing_sample_ids=False, ref_sample_ids=False, sample_ids=False, variant_list=None, region=None, chromosomes=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "VariantQcConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (all_samples_explicit, all_samples): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "all_samples", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (hwe_explicit, hwe): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "hwe", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (batch_size_explicit, batch_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "batch_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 10_000,
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (missing_sample_ids_explicit, missing_sample_ids): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "missing_sample_ids",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (ref_sample_ids_explicit, ref_sample_ids): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "ref_sample_ids",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (sample_ids_explicit, sample_ids): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_ids", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variant_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (region_explicit, region): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "region", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "VariantQcConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "all_samples",
                "hwe",
                "batch_size",
                "sample_set_config",
                "sample_set",
                "missing_sample_ids",
                "ref_sample_ids",
                "sample_ids",
                "variant_list",
                "region",
                "chromosomes",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                all_samples_explicit,
                hwe_explicit,
                batch_size_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                missing_sample_ids_explicit,
                ref_sample_ids_explicit,
                sample_ids_explicit,
                variant_list_explicit,
                region_explicit,
                chromosomes_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            all_samples,
            hwe,
            batch_size,
            sample_set_config,
            sample_set,
            missing_sample_ids,
            ref_sample_ids,
            sample_ids,
            variant_list,
            region,
            chromosomes,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("all_samples", self.all_samples)?;
        dict.set_item("hwe", self.hwe)?;
        dict.set_item("batch_size", self.batch_size)?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("missing_sample_ids", self.missing_sample_ids)?;
        dict.set_item("ref_sample_ids", self.ref_sample_ids)?;
        dict.set_item("sample_ids", self.sample_ids)?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("region", self.region.clone())?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("all_samples", self.all_samples)?;
        kwargs.set_item("hwe", self.hwe)?;
        kwargs.set_item("batch_size", self.batch_size)?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("missing_sample_ids", self.missing_sample_ids)?;
        kwargs.set_item("ref_sample_ids", self.ref_sample_ids)?;
        kwargs.set_item("sample_ids", self.sample_ids)?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("region", self.region.clone())?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::variant_qc_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::VariantQc)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::VariantQc).run(py, slf.as_any())
    }
}
impl VariantQcConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::VariantQcArgs> {
        Ok(empiroar::cli::VariantQcArgs {
            genetic_data: self.genetic_data.clone(),
            output: self.output.clone(),
            all_samples: self.all_samples.clone(),
            hwe: self.hwe.clone(),
            batch_size: self.batch_size.clone(),
            sample_set_config: self.sample_set_config.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            missing_sample_ids: self.missing_sample_ids.clone(),
            ref_sample_ids: self.ref_sample_ids.clone(),
            sample_ids: self.sample_ids.clone(),
            variant_list: self.variant_list.clone(),
            region: self.region.clone(),
            chromosomes: self.chromosomes.as_ref().map(|values| values.join(",")),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct VariantFilterConfig {
    #[pyo3(get)]
    pub input: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub include_samples: Option<String>,
    #[pyo3(get)]
    pub exclude_samples: Option<String>,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub region: Option<String>,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub min_hwe: Option<f64>,
    #[pyo3(get)]
    pub qc_samples: Option<String>,
    #[pyo3(get)]
    pub rows_per_batch: usize,
    #[pyo3(get)]
    pub batches_per_file: usize,
    #[pyo3(get)]
    pub genotype_compression: PyGenotypeColumnCompression,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl VariantFilterConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(input, output, /, *, include_samples=None, exclude_samples=None, variant_list=None, region=None, min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, min_hwe=None, qc_samples=None, rows_per_batch=1000, batches_per_file=10, genotype_compression=\"zstd\", write_mode=\"error-if-exists\", resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (input_explicit, input): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "input",
                &[("input_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'input'",
                        ))?,
                    "VariantFilterConfig",
                    "input",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (include_samples_explicit, include_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "include_samples",
                &[("include_samples_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (exclude_samples_explicit, exclude_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "exclude_samples",
                &[("exclude_samples_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_list",
                &[("variant_list_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (region_explicit, region): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "region", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_missing",
                &[("max_missingness", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (min_hwe_explicit, min_hwe): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "min_hwe",
                &[("min_hwe_pvalue", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (qc_samples_explicit, qc_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "qc_samples",
                &[("qc_samples_file", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (rows_per_batch_explicit, rows_per_batch): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "rows_per_batch",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 1000,
                },
            )
        };
        let (batches_per_file_explicit, batches_per_file): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "batches_per_file",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 10,
                },
            )
        };
        let (
            genotype_compression_explicit,
            genotype_compression,
        ): (bool, PyGenotypeColumnCompression) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "genotype_compression",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => {
                        crate::genotype_compression::parse_genotype_compression(&value)?
                    }
                    None => PyGenotypeColumnCompression::Zstd,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "VariantFilterConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("input", Some(input.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "input",
                "output",
                "include_samples",
                "exclude_samples",
                "variant_list",
                "region",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "min_hwe",
                "qc_samples",
                "rows_per_batch",
                "batches_per_file",
                "genotype_compression",
                "write_mode",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                input_explicit,
                output_explicit,
                include_samples_explicit,
                exclude_samples_explicit,
                variant_list_explicit,
                region_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                min_hwe_explicit,
                qc_samples_explicit,
                rows_per_batch_explicit,
                batches_per_file_explicit,
                genotype_compression_explicit,
                write_mode_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            input,
            output,
            include_samples,
            exclude_samples,
            variant_list,
            region,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            min_hwe,
            qc_samples,
            rows_per_batch,
            batches_per_file,
            genotype_compression,
            write_mode,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("input", self.input.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("include_samples", self.include_samples.clone())?;
        dict.set_item("exclude_samples", self.exclude_samples.clone())?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("region", self.region.clone())?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("min_hwe", self.min_hwe)?;
        dict.set_item("qc_samples", self.qc_samples.clone())?;
        dict.set_item("rows_per_batch", self.rows_per_batch)?;
        dict.set_item("batches_per_file", self.batches_per_file)?;
        dict.set_item("genotype_compression", self.genotype_compression.as_str())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.input.clone().into_py_any(py) ?, self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("include_samples", self.include_samples.clone())?;
        kwargs.set_item("exclude_samples", self.exclude_samples.clone())?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("region", self.region.clone())?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("min_hwe", self.min_hwe)?;
        kwargs.set_item("qc_samples", self.qc_samples.clone())?;
        kwargs.set_item("rows_per_batch", self.rows_per_batch)?;
        kwargs.set_item("batches_per_file", self.batches_per_file)?;
        kwargs.set_item("genotype_compression", self.genotype_compression.as_str())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::variant_filter_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::VariantFilter)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::VariantFilter).run(py, slf.as_any())
    }
    #[getter(input_path)]
    fn deprecated_input_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "VariantFilterConfig.input_path", "input", "0.3.0")?;
        Ok(self.input.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "VariantFilterConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(include_samples_file)]
    fn deprecated_include_samples_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "VariantFilterConfig.include_samples_file",
            "include_samples",
            "0.3.0",
        )?;
        Ok(self.include_samples.clone())
    }
    #[getter(exclude_samples_file)]
    fn deprecated_exclude_samples_file(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "VariantFilterConfig.exclude_samples_file",
            "exclude_samples",
            "0.3.0",
        )?;
        Ok(self.exclude_samples.clone())
    }
    #[getter(variant_list_file)]
    fn deprecated_variant_list_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "VariantFilterConfig.variant_list_file",
            "variant_list",
            "0.3.0",
        )?;
        Ok(self.variant_list.clone())
    }
    #[getter(max_missingness)]
    fn deprecated_max_missingness(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        warn_deprecated(
            py,
            "VariantFilterConfig.max_missingness",
            "max_missing",
            "0.3.0",
        )?;
        Ok(self.max_missing.clone())
    }
    #[getter(min_hwe_pvalue)]
    fn deprecated_min_hwe_pvalue(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        warn_deprecated(py, "VariantFilterConfig.min_hwe_pvalue", "min_hwe", "0.3.0")?;
        Ok(self.min_hwe.clone())
    }
    #[getter(qc_samples_file)]
    fn deprecated_qc_samples_file(&self, py: Python<'_>) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "VariantFilterConfig.qc_samples_file",
            "qc_samples",
            "0.3.0",
        )?;
        Ok(self.qc_samples.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "VariantFilterConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
}
impl VariantFilterConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::VariantFilterArgs> {
        Ok(empiroar::cli::VariantFilterArgs {
            input: self.input.clone(),
            output: self.output.clone(),
            include_samples: self.include_samples.clone(),
            exclude_samples: self.exclude_samples.clone(),
            variant_list: self.variant_list.clone(),
            region: self.region.clone(),
            variant_qc: empiroar::cli::args::VariantQcThresholdArgs {
                min_mac: self.min_mac.clone(),
                max_mac: self.max_mac.clone(),
                min_maf: self.min_maf.clone(),
                max_maf: self.max_maf.clone(),
                max_missing: self.max_missing.clone(),
            },
            min_hwe: self.min_hwe.clone(),
            qc_samples: self.qc_samples.clone(),
            rows_per_batch: self.rows_per_batch.clone(),
            batches_per_file: self.batches_per_file.clone(),
            genotype_compression: self.genotype_compression.into(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct SampleConfig {
    #[pyo3(get)]
    pub input: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub count: Option<usize>,
    #[pyo3(get)]
    pub fraction: Option<f64>,
    #[pyo3(get)]
    pub seed: u64,
    #[pyo3(get)]
    pub rows_per_batch: usize,
    #[pyo3(get)]
    pub batches_per_file: usize,
    #[pyo3(get)]
    pub genotype_compression: PyGenotypeColumnCompression,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl SampleConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(input, output, /, *, count=None, fraction=None, seed=0, rows_per_batch=1000, batches_per_file=10, genotype_compression=\"zstd\", write_mode=\"error-if-exists\", resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (input_explicit, input): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(0), "input", &[])?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'input'",
                        ))?,
                    "SampleConfig",
                    "input",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (count_explicit, count): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "count", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (fraction_explicit, fraction): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "fraction", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (seed_explicit, seed): (bool, u64) = {
            let supplied = take_argument(py, args, &kwargs, None, "seed", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => 0,
                },
            )
        };
        let (rows_per_batch_explicit, rows_per_batch): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "rows_per_batch",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 1000,
                },
            )
        };
        let (batches_per_file_explicit, batches_per_file): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "batches_per_file",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 10,
                },
            )
        };
        let (
            genotype_compression_explicit,
            genotype_compression,
        ): (bool, PyGenotypeColumnCompression) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "genotype_compression",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => {
                        crate::genotype_compression::parse_genotype_compression(&value)?
                    }
                    None => PyGenotypeColumnCompression::Zstd,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "SampleConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("input", Some(input.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "input",
                "output",
                "count",
                "fraction",
                "seed",
                "rows_per_batch",
                "batches_per_file",
                "genotype_compression",
                "write_mode",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                input_explicit,
                output_explicit,
                count_explicit,
                fraction_explicit,
                seed_explicit,
                rows_per_batch_explicit,
                batches_per_file_explicit,
                genotype_compression_explicit,
                write_mode_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            input,
            output,
            count,
            fraction,
            seed,
            rows_per_batch,
            batches_per_file,
            genotype_compression,
            write_mode,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("input", self.input.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("count", self.count)?;
        dict.set_item("fraction", self.fraction)?;
        dict.set_item("seed", self.seed)?;
        dict.set_item("rows_per_batch", self.rows_per_batch)?;
        dict.set_item("batches_per_file", self.batches_per_file)?;
        dict.set_item("genotype_compression", self.genotype_compression.as_str())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.input.clone().into_py_any(py) ?, self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("count", self.count)?;
        kwargs.set_item("fraction", self.fraction)?;
        kwargs.set_item("seed", self.seed)?;
        kwargs.set_item("rows_per_batch", self.rows_per_batch)?;
        kwargs.set_item("batches_per_file", self.batches_per_file)?;
        kwargs.set_item("genotype_compression", self.genotype_compression.as_str())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::sample_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Sample)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Sample).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl SampleConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::SampleArgs> {
        Ok(empiroar::cli::SampleArgs {
            input: self.input.clone(),
            output: self.output.clone(),
            count: self.count.clone(),
            fraction: self.fraction.clone(),
            seed: self.seed.clone(),
            rows_per_batch: self.rows_per_batch.clone(),
            batches_per_file: self.batches_per_file.clone(),
            genotype_compression: self.genotype_compression.into(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct BurdenConfig {
    #[pyo3(get)]
    pub input: String,
    #[pyo3(get)]
    pub burdens: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl BurdenConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(input, burdens, output, /, *, block_size=5000, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (input_explicit, input): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "input",
                &[("dataset_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'input'",
                        ))?,
                    "BurdenConfig",
                    "input",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (burdens_explicit, burdens): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "burdens",
                &[("burden_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'burdens'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::BURDEN_BLOCK_SIZE,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "BurdenConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("input", Some(input.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "input",
                "burdens",
                "output",
                "block_size",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                input_explicit,
                burdens_explicit,
                output_explicit,
                block_size_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            input,
            burdens,
            output,
            block_size,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("input", self.input.clone())?;
        dict.set_item("burdens", self.burdens.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.input.clone().into_py_any(py) ?, self.burdens.clone().into_py_any(py) ?,
            self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::burden_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Burden)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Burden).run(py, slf.as_any())
    }
    #[getter(dataset_path)]
    fn deprecated_dataset_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "BurdenConfig.dataset_path", "input", "0.3.0")?;
        Ok(self.input.clone())
    }
    #[getter(burden_path)]
    fn deprecated_burden_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "BurdenConfig.burden_path", "burdens", "0.3.0")?;
        Ok(self.burdens.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "BurdenConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
}
#[cfg(feature = "experimental")]
impl BurdenConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::BurdenArgs> {
        let mut args = empiroar::cli::BurdenArgs::for_dataset(
            self.input.clone(),
            self.burdens.clone(),
            self.output.clone(),
        );
        args.block_size = self.block_size.clone();
        args.write_mode = self
            .write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        args.annotations.run_id = self.run_id.clone();
        args.annotations.description = self.description.clone();
        args.annotations.tags = self.tags.as_ref().map(|values| values.join(","));
        args.occurrences = std::collections::BTreeSet::new();
        args.threads_explicit = false;
        args.from_python = false;
        Ok(args)
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct SampleQcConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub all_samples: bool,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub chromosomes: Option<String>,
    #[pyo3(get)]
    pub batch_size: usize,
    #[pyo3(get)]
    pub sample_qc_memory_mib: Option<usize>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl SampleQcConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, all_samples=False, sample_set=None, variant_list=None, chromosomes=None, batch_size=10000, sample_qc_memory_mib=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "SampleQcConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (all_samples_explicit, all_samples): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "all_samples", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variant_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (batch_size_explicit, batch_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "batch_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 10_000,
                },
            )
        };
        let (
            sample_qc_memory_mib_explicit,
            sample_qc_memory_mib,
        ): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_qc_memory_mib",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if let Some(id) = sample_set
            .as_ref()
            .and_then(|sets| sets.keys().find(|id| id.contains('=')))
        {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    format!("sample_set ID {id:?} cannot contain '='"),
                ),
            );
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "SampleQcConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "all_samples",
                "sample_set",
                "variant_list",
                "chromosomes",
                "batch_size",
                "sample_qc_memory_mib",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                all_samples_explicit,
                sample_set_explicit,
                variant_list_explicit,
                chromosomes_explicit,
                batch_size_explicit,
                sample_qc_memory_mib_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            all_samples,
            sample_set,
            variant_list,
            chromosomes,
            batch_size,
            sample_qc_memory_mib,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("all_samples", self.all_samples)?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("batch_size", self.batch_size)?;
        dict.set_item("sample_qc_memory_mib", self.sample_qc_memory_mib)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("all_samples", self.all_samples)?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("batch_size", self.batch_size)?;
        kwargs.set_item("sample_qc_memory_mib", self.sample_qc_memory_mib)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::sample_qc_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::SampleQc)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::SampleQc).run(py, slf.as_any())
    }
}
impl SampleQcConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::SampleQcArgs> {
        Ok(empiroar::cli::SampleQcArgs {
            genetic_data: self.genetic_data.clone(),
            output: self.output.clone(),
            all_samples: self.all_samples.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            variant_list: self.variant_list.clone(),
            chromosomes: self.chromosomes.clone(),
            batch_size: self.batch_size.clone(),
            sample_qc_memory_mib: self.sample_qc_memory_mib.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct LdConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub window_kb: u32,
    #[pyo3(get)]
    pub window_variants: usize,
    #[pyo3(get)]
    pub r2: Option<f64>,
    #[pyo3(get)]
    pub all_by_all: bool,
    #[pyo3(get)]
    pub metrics: String,
    #[pyo3(get)]
    pub window_dprime: Option<f64>,
    #[pyo3(get)]
    pub window_dprime_minor: Option<f64>,
    #[pyo3(get)]
    pub window_dprime_signed: Option<f64>,
    #[pyo3(get)]
    pub r2_bound_skip: String,
    #[pyo3(get)]
    pub dense_fast_path: String,
    #[pyo3(get)]
    pub ld_pack_mode: String,
    #[pyo3(get)]
    pub decode_width: usize,
    #[pyo3(get)]
    pub prefetch_depth: usize,
    #[pyo3(get)]
    pub wave_blocks: usize,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub include_samples: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub index_variant: Vec<String>,
    #[pyo3(get)]
    pub index_variant_list: Option<String>,
    #[pyo3(get)]
    pub index_region: Option<(u32, u32)>,
    #[pyo3(get)]
    pub variant_set: Vec<String>,
    #[pyo3(get)]
    pub variant_set_list: Option<String>,
    #[pyo3(get)]
    pub extended_metrics: bool,
    #[pyo3(get)]
    pub partition_shard_rows: u64,
    #[pyo3(get)]
    pub inter_chrom: bool,
    #[pyo3(get)]
    pub icld_mem_budget_mib: Option<usize>,
    #[pyo3(get)]
    pub report_progress: bool,
    #[pyo3(get)]
    pub progress_interval_secs: u64,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl LdConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, window_kb=1000, window_variants=1000, r2=None, all_by_all=False, metrics=\"r2\", window_dprime=None, window_dprime_minor=None, window_dprime_signed=None, r2_bound_skip=\"exact\", dense_fast_path=\"auto\", ld_pack_mode=\"all\", decode_width=0, prefetch_depth=0, wave_blocks=0, min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, include_samples=None, target_chromosomes=None, index_variant=[], index_variant_list=None, index_region=None, variant_set=[], variant_set_list=None, extended_metrics=False, partition_shard_rows=0, inter_chrom=False, icld_mem_budget_mib=None, report_progress=False, progress_interval_secs=10, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "LdConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (window_kb_explicit, window_kb): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "window_kb", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 1_000,
                },
            )
        };
        let (window_variants_explicit, window_variants): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "window_variants",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 1000,
                },
            )
        };
        let (r2_explicit, r2): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (all_by_all_explicit, all_by_all): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "all_by_all", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (metrics_explicit, metrics): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "metrics", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "r2".to_string(),
                },
            )
        };
        let (window_dprime_explicit, window_dprime): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "window_dprime", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (window_dprime_minor_explicit, window_dprime_minor): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "window_dprime_minor",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (window_dprime_signed_explicit, window_dprime_signed): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "window_dprime_signed",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (r2_bound_skip_explicit, r2_bound_skip): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2_bound_skip", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "exact".to_string(),
                },
            )
        };
        let (dense_fast_path_explicit, dense_fast_path): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "dense_fast_path",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "auto".to_string(),
                },
            )
        };
        let (ld_pack_mode_explicit, ld_pack_mode): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "ld_pack_mode",
                &[("pack_mode", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "all".to_string(),
                },
            )
        };
        let (decode_width_explicit, decode_width): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "decode_width", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prefetch_depth_explicit, prefetch_depth): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prefetch_depth",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (wave_blocks_explicit, wave_blocks): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "wave_blocks", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_missing", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (include_samples_explicit, include_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "include_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (index_variant_explicit, index_variant): (bool, Vec<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "index_variant",
                &[("index_variants", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => Vec::new(),
                },
            )
        };
        let (index_variant_list_explicit, index_variant_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "index_variant_list",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (index_region_explicit, index_region): (bool, Option<(u32, u32)>) = {
            let supplied = take_argument(py, args, &kwargs, None, "index_region", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<(u32, u32)>()?)
                    }
                    _ => None,
                },
            )
        };
        let (variant_set_explicit, variant_set): (bool, Vec<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variant_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => Vec::new(),
                },
            )
        };
        let (variant_set_list_explicit, variant_set_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "variant_set_list",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (extended_metrics_explicit, extended_metrics): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "extended_metrics",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (partition_shard_rows_explicit, partition_shard_rows): (bool, u64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "partition_shard_rows",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => 0,
                },
            )
        };
        let (inter_chrom_explicit, inter_chrom): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "inter_chrom", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (icld_mem_budget_mib_explicit, icld_mem_budget_mib): (bool, Option<usize>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "icld_mem_budget_mib",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (report_progress_explicit, report_progress): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "report_progress",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (progress_interval_secs_explicit, progress_interval_secs): (bool, u64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "progress_interval_secs",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u64>()?,
                    None => 10,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<empiroar::ld::parquet_ld::LdMetrics>(&metrics, "metrics")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::DenseFastPath,
        >(&dense_fast_path, "dense_fast_path")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::PackMode,
        >(&ld_pack_mode, "ld_pack_mode")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let ld_metrics = parse_value_enum::<
            empiroar::ld::parquet_ld::LdMetrics,
        >(&metrics, "metrics")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::DenseFastPath,
        >(&dense_fast_path, "dense_fast_path")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::PackMode,
        >(&ld_pack_mode, "ld_pack_mode")?;
        if let Some(value) = r2 {
            empiroar::cli::validate::validate_closed_unit(value, "r2")
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        empiroar::cli::validate::validate_window(window_kb, window_variants)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        for (value, name) in [
            (window_dprime, "window_dprime"),
            (window_dprime_minor, "window_dprime_minor"),
            (window_dprime_signed, "window_dprime_signed"),
        ] {
            empiroar::cli::validate::validate_ld_dprime_metrics(
                    value.is_some(),
                    ld_metrics.emits_dprime(),
                    name,
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        if let Some(value) = window_dprime {
            empiroar::cli::validate::validate_closed_unit(value, "window_dprime")
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        for (value, name) in [
            (window_dprime_minor, "window_dprime_minor"),
            (window_dprime_signed, "window_dprime_signed"),
        ] {
            if let Some(value) = value {
                empiroar::cli::validate::validate_signed_unit(value, name)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
            }
        }
        let has_dprime_gate = window_dprime.is_some() || window_dprime_minor.is_some()
            || window_dprime_signed.is_some();
        if all_by_all && (r2.is_some() || has_dprime_gate) {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "all_by_all is mutually exclusive with r2 / window_dprime* (it already emits every in-window pair)",
                ),
            );
        }
        if !all_by_all && r2.is_none() && !has_dprime_gate {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "no LD emit gate set: pass r2 or a window_dprime* gate, or all_by_all=True to emit every in-window pair",
                ),
            );
        }
        let has_index = !index_variant.is_empty() || index_variant_list.is_some();
        if index_region.is_some() && !has_index {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "index_region requires at least one index_variant / index_variant_list entry",
                ),
            );
        }
        if let Some(region) = index_region {
            empiroar::ld::parquet_ld::validate_index_region(&index_variant, Some(region))
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "LdConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "window_kb",
                "window_variants",
                "r2",
                "all_by_all",
                "metrics",
                "window_dprime",
                "window_dprime_minor",
                "window_dprime_signed",
                "r2_bound_skip",
                "dense_fast_path",
                "ld_pack_mode",
                "decode_width",
                "prefetch_depth",
                "wave_blocks",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "include_samples",
                "target_chromosomes",
                "index_variant",
                "index_variant_list",
                "index_region",
                "variant_set",
                "variant_set_list",
                "extended_metrics",
                "partition_shard_rows",
                "inter_chrom",
                "icld_mem_budget_mib",
                "report_progress",
                "progress_interval_secs",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                window_kb_explicit,
                window_variants_explicit,
                r2_explicit,
                all_by_all_explicit,
                metrics_explicit,
                window_dprime_explicit,
                window_dprime_minor_explicit,
                window_dprime_signed_explicit,
                r2_bound_skip_explicit,
                dense_fast_path_explicit,
                ld_pack_mode_explicit,
                decode_width_explicit,
                prefetch_depth_explicit,
                wave_blocks_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                include_samples_explicit,
                target_chromosomes_explicit,
                index_variant_explicit,
                index_variant_list_explicit,
                index_region_explicit,
                variant_set_explicit,
                variant_set_list_explicit,
                extended_metrics_explicit,
                partition_shard_rows_explicit,
                inter_chrom_explicit,
                icld_mem_budget_mib_explicit,
                report_progress_explicit,
                progress_interval_secs_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            window_kb,
            window_variants,
            r2,
            all_by_all,
            metrics,
            window_dprime,
            window_dprime_minor,
            window_dprime_signed,
            r2_bound_skip,
            dense_fast_path,
            ld_pack_mode,
            decode_width,
            prefetch_depth,
            wave_blocks,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            include_samples,
            target_chromosomes,
            index_variant,
            index_variant_list,
            index_region,
            variant_set,
            variant_set_list,
            extended_metrics,
            partition_shard_rows,
            inter_chrom,
            icld_mem_budget_mib,
            report_progress,
            progress_interval_secs,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("window_kb", self.window_kb)?;
        dict.set_item("window_variants", self.window_variants)?;
        dict.set_item("r2", self.r2)?;
        dict.set_item("all_by_all", self.all_by_all)?;
        dict.set_item("metrics", self.metrics.clone())?;
        dict.set_item("window_dprime", self.window_dprime)?;
        dict.set_item("window_dprime_minor", self.window_dprime_minor)?;
        dict.set_item("window_dprime_signed", self.window_dprime_signed)?;
        dict.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        dict.set_item("dense_fast_path", self.dense_fast_path.clone())?;
        dict.set_item("ld_pack_mode", self.ld_pack_mode.clone())?;
        dict.set_item("decode_width", self.decode_width)?;
        dict.set_item("prefetch_depth", self.prefetch_depth)?;
        dict.set_item("wave_blocks", self.wave_blocks)?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("include_samples", self.include_samples.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("index_variant", self.index_variant.clone())?;
        dict.set_item("index_variant_list", self.index_variant_list.clone())?;
        dict.set_item("index_region", self.index_region)?;
        dict.set_item("variant_set", self.variant_set.clone())?;
        dict.set_item("variant_set_list", self.variant_set_list.clone())?;
        dict.set_item("extended_metrics", self.extended_metrics)?;
        dict.set_item("partition_shard_rows", self.partition_shard_rows)?;
        dict.set_item("inter_chrom", self.inter_chrom)?;
        dict.set_item("icld_mem_budget_mib", self.icld_mem_budget_mib)?;
        dict.set_item("report_progress", self.report_progress)?;
        dict.set_item("progress_interval_secs", self.progress_interval_secs)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("window_kb", self.window_kb)?;
        kwargs.set_item("window_variants", self.window_variants)?;
        kwargs.set_item("r2", self.r2)?;
        kwargs.set_item("all_by_all", self.all_by_all)?;
        kwargs.set_item("metrics", self.metrics.clone())?;
        kwargs.set_item("window_dprime", self.window_dprime)?;
        kwargs.set_item("window_dprime_minor", self.window_dprime_minor)?;
        kwargs.set_item("window_dprime_signed", self.window_dprime_signed)?;
        kwargs.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        kwargs.set_item("dense_fast_path", self.dense_fast_path.clone())?;
        kwargs.set_item("ld_pack_mode", self.ld_pack_mode.clone())?;
        kwargs.set_item("decode_width", self.decode_width)?;
        kwargs.set_item("prefetch_depth", self.prefetch_depth)?;
        kwargs.set_item("wave_blocks", self.wave_blocks)?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("include_samples", self.include_samples.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("index_variant", self.index_variant.clone())?;
        kwargs.set_item("index_variant_list", self.index_variant_list.clone())?;
        kwargs.set_item("index_region", self.index_region)?;
        kwargs.set_item("variant_set", self.variant_set.clone())?;
        kwargs.set_item("variant_set_list", self.variant_set_list.clone())?;
        kwargs.set_item("extended_metrics", self.extended_metrics)?;
        kwargs.set_item("partition_shard_rows", self.partition_shard_rows)?;
        kwargs.set_item("inter_chrom", self.inter_chrom)?;
        kwargs.set_item("icld_mem_budget_mib", self.icld_mem_budget_mib)?;
        kwargs.set_item("report_progress", self.report_progress)?;
        kwargs.set_item("progress_interval_secs", self.progress_interval_secs)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::ld_parameter_report(&args, &snapshot.runtime.threads)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Ld)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Ld).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(pack_mode)]
    fn deprecated_pack_mode(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdConfig.pack_mode", "ld_pack_mode", "0.3.0")?;
        Ok(self.ld_pack_mode.clone())
    }
    #[getter(index_variants)]
    fn deprecated_index_variants(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        warn_deprecated(py, "LdConfig.index_variants", "index_variant", "0.3.0")?;
        Ok(self.index_variant.clone())
    }
}
impl LdConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::LdArgs> {
        Ok(empiroar::cli::LdArgs {
            genetic_data: self.genetic_data.clone(),
            output: self.output.clone(),
            window_kb: self.window_kb.clone(),
            window_variants: self.window_variants.clone(),
            r2: self.r2.clone(),
            all_by_all: self.all_by_all.clone(),
            metrics: parse_value_enum::<
                empiroar::ld::parquet_ld::LdMetrics,
            >(&self.metrics, "metrics")?,
            window_dprime: self.window_dprime.clone(),
            window_dprime_minor: self.window_dprime_minor.clone(),
            window_dprime_signed: self.window_dprime_signed.clone(),
            r2_bound_skip: parse_value_enum::<
                empiroar::ld::ld_prune::R2BoundSkip,
            >(&self.r2_bound_skip, "r2_bound_skip")?,
            dense_fast_path: parse_value_enum::<
                empiroar::ld::ld_prune::DenseFastPath,
            >(&self.dense_fast_path, "dense_fast_path")?,
            ld_pack_mode: parse_value_enum::<
                empiroar::ld::ld_prune::PackMode,
            >(&self.ld_pack_mode, "ld_pack_mode")?,
            decode_width: self.decode_width.clone(),
            prefetch_depth: self.prefetch_depth.clone(),
            wave_blocks: self.wave_blocks.clone(),
            variant_qc: empiroar::cli::args::VariantQcThresholdArgs {
                min_mac: self.min_mac.clone(),
                max_mac: self.max_mac.clone(),
                min_maf: self.min_maf.clone(),
                max_maf: self.max_maf.clone(),
                max_missing: self.max_missing.clone(),
            },
            include_samples: self.include_samples.clone(),
            target_chromosomes: self
                .target_chromosomes
                .as_ref()
                .map(|values| values.join(",")),
            index_variant: self.index_variant.clone(),
            index_variant_list: self.index_variant_list.clone(),
            index_region: self.index_region.map(|(start, end)| format!("{start}-{end}")),
            variant_set: self.variant_set.clone(),
            variant_set_list: self.variant_set_list.clone(),
            extended_metrics: self.extended_metrics.clone(),
            partition_shard_rows: self.partition_shard_rows.clone(),
            inter_chrom: self.inter_chrom.clone(),
            icld_mem_budget_mib: self.icld_mem_budget_mib.clone(),
            report_progress: self.report_progress.clone(),
            progress_interval_secs: self.progress_interval_secs.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct LdPruneConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub r2: f64,
    #[pyo3(get)]
    pub window_kb: u32,
    #[pyo3(get)]
    pub window_variants: usize,
    #[pyo3(get)]
    pub prune_mode: String,
    #[pyo3(get)]
    pub prune_batch_size: usize,
    #[pyo3(get)]
    pub prune_prefetch_depth: usize,
    #[pyo3(get)]
    pub prune_decode_width: usize,
    #[pyo3(get)]
    pub prune_tile_blocks: usize,
    #[pyo3(get)]
    pub prune_tile_halo_blocks: usize,
    #[pyo3(get)]
    pub prune_wave_blocks: usize,
    #[pyo3(get)]
    pub dense_fast_path: String,
    #[pyo3(get)]
    pub ld_pack_mode: String,
    #[pyo3(get)]
    pub r2_bound_skip: String,
    #[pyo3(get)]
    pub min_mac: Option<u32>,
    #[pyo3(get)]
    pub max_mac: Option<u32>,
    #[pyo3(get)]
    pub min_maf: Option<f64>,
    #[pyo3(get)]
    pub max_maf: Option<f64>,
    #[pyo3(get)]
    pub max_missing: Option<f64>,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub include_samples: Option<String>,
    #[pyo3(get)]
    pub variant_list: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl LdPruneConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, r2=0.1, window_kb=10000, window_variants=1024, prune_mode=\"greedy\", prune_batch_size=0, prune_prefetch_depth=0, prune_decode_width=0, prune_tile_blocks=0, prune_tile_halo_blocks=0, prune_wave_blocks=0, dense_fast_path=\"auto\", ld_pack_mode=\"all\", r2_bound_skip=\"exact\", min_mac=None, max_mac=None, min_maf=None, max_maf=None, max_missing=None, sample_set_config=None, sample_set=None, include_samples=None, variant_list=None, target_chromosomes=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "LdPruneConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (r2_explicit, r2): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.1,
                },
            )
        };
        let (window_kb_explicit, window_kb): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "window_kb", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 10_000,
                },
            )
        };
        let (window_variants_explicit, window_variants): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "window_variants",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 1024,
                },
            )
        };
        let (prune_mode_explicit, prune_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "prune_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "greedy".to_string(),
                },
            )
        };
        let (prune_batch_size_explicit, prune_batch_size): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_batch_size",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prune_prefetch_depth_explicit, prune_prefetch_depth): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_prefetch_depth",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prune_decode_width_explicit, prune_decode_width): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_decode_width",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prune_tile_blocks_explicit, prune_tile_blocks): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_tile_blocks",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prune_tile_halo_blocks_explicit, prune_tile_halo_blocks): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_tile_halo_blocks",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (prune_wave_blocks_explicit, prune_wave_blocks): (bool, usize) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "prune_wave_blocks",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 0,
                },
            )
        };
        let (dense_fast_path_explicit, dense_fast_path): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "dense_fast_path",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "auto".to_string(),
                },
            )
        };
        let (ld_pack_mode_explicit, ld_pack_mode): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "ld_pack_mode",
                &[("pack_mode", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "all".to_string(),
                },
            )
        };
        let (r2_bound_skip_explicit, r2_bound_skip): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2_bound_skip", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "exact".to_string(),
                },
            )
        };
        let (min_mac_explicit, min_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (max_mac_explicit, max_mac): (bool, Option<u32>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_mac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<u32>>()?,
                    None => None,
                },
            )
        };
        let (min_maf_explicit, min_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_maf_explicit, max_maf): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (max_missing_explicit, max_missing): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_missing", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (include_samples_explicit, include_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "include_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (variant_list_explicit, variant_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "variant_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<
            empiroar::ld::ld_prune::PruneMode,
        >(&prune_mode, "prune_mode")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::DenseFastPath,
        >(&dense_fast_path, "dense_fast_path")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::PackMode,
        >(&ld_pack_mode, "ld_pack_mode")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        parse_value_enum::<
            empiroar::ld::ld_prune::PruneMode,
        >(&prune_mode, "prune_mode")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::DenseFastPath,
        >(&dense_fast_path, "dense_fast_path")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::PackMode,
        >(&ld_pack_mode, "ld_pack_mode")?;
        empiroar::cli::validate::validate_closed_unit(r2, "r2")
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        empiroar::cli::validate::validate_window(window_kb, window_variants)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        empiroar::cli::validate::validate_include_samples_exclusive(
                include_samples.is_some(),
                sample_set_config.is_some(),
                sample_set.as_ref().is_some_and(|sets| !sets.is_empty()),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "LdPruneConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "output",
                "r2",
                "window_kb",
                "window_variants",
                "prune_mode",
                "prune_batch_size",
                "prune_prefetch_depth",
                "prune_decode_width",
                "prune_tile_blocks",
                "prune_tile_halo_blocks",
                "prune_wave_blocks",
                "dense_fast_path",
                "ld_pack_mode",
                "r2_bound_skip",
                "min_mac",
                "max_mac",
                "min_maf",
                "max_maf",
                "max_missing",
                "sample_set_config",
                "sample_set",
                "include_samples",
                "variant_list",
                "target_chromosomes",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                output_explicit,
                r2_explicit,
                window_kb_explicit,
                window_variants_explicit,
                prune_mode_explicit,
                prune_batch_size_explicit,
                prune_prefetch_depth_explicit,
                prune_decode_width_explicit,
                prune_tile_blocks_explicit,
                prune_tile_halo_blocks_explicit,
                prune_wave_blocks_explicit,
                dense_fast_path_explicit,
                ld_pack_mode_explicit,
                r2_bound_skip_explicit,
                min_mac_explicit,
                max_mac_explicit,
                min_maf_explicit,
                max_maf_explicit,
                max_missing_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                include_samples_explicit,
                variant_list_explicit,
                target_chromosomes_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            output,
            r2,
            window_kb,
            window_variants,
            prune_mode,
            prune_batch_size,
            prune_prefetch_depth,
            prune_decode_width,
            prune_tile_blocks,
            prune_tile_halo_blocks,
            prune_wave_blocks,
            dense_fast_path,
            ld_pack_mode,
            r2_bound_skip,
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missing,
            sample_set_config,
            sample_set,
            include_samples,
            variant_list,
            target_chromosomes,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("r2", self.r2)?;
        dict.set_item("window_kb", self.window_kb)?;
        dict.set_item("window_variants", self.window_variants)?;
        dict.set_item("prune_mode", self.prune_mode.clone())?;
        dict.set_item("prune_batch_size", self.prune_batch_size)?;
        dict.set_item("prune_prefetch_depth", self.prune_prefetch_depth)?;
        dict.set_item("prune_decode_width", self.prune_decode_width)?;
        dict.set_item("prune_tile_blocks", self.prune_tile_blocks)?;
        dict.set_item("prune_tile_halo_blocks", self.prune_tile_halo_blocks)?;
        dict.set_item("prune_wave_blocks", self.prune_wave_blocks)?;
        dict.set_item("dense_fast_path", self.dense_fast_path.clone())?;
        dict.set_item("ld_pack_mode", self.ld_pack_mode.clone())?;
        dict.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        dict.set_item("min_mac", self.min_mac)?;
        dict.set_item("max_mac", self.max_mac)?;
        dict.set_item("min_maf", self.min_maf)?;
        dict.set_item("max_maf", self.max_maf)?;
        dict.set_item("max_missing", self.max_missing)?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("include_samples", self.include_samples.clone())?;
        dict.set_item("variant_list", self.variant_list.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("r2", self.r2)?;
        kwargs.set_item("window_kb", self.window_kb)?;
        kwargs.set_item("window_variants", self.window_variants)?;
        kwargs.set_item("prune_mode", self.prune_mode.clone())?;
        kwargs.set_item("prune_batch_size", self.prune_batch_size)?;
        kwargs.set_item("prune_prefetch_depth", self.prune_prefetch_depth)?;
        kwargs.set_item("prune_decode_width", self.prune_decode_width)?;
        kwargs.set_item("prune_tile_blocks", self.prune_tile_blocks)?;
        kwargs.set_item("prune_tile_halo_blocks", self.prune_tile_halo_blocks)?;
        kwargs.set_item("prune_wave_blocks", self.prune_wave_blocks)?;
        kwargs.set_item("dense_fast_path", self.dense_fast_path.clone())?;
        kwargs.set_item("ld_pack_mode", self.ld_pack_mode.clone())?;
        kwargs.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        kwargs.set_item("min_mac", self.min_mac)?;
        kwargs.set_item("max_mac", self.max_mac)?;
        kwargs.set_item("min_maf", self.min_maf)?;
        kwargs.set_item("max_maf", self.max_maf)?;
        kwargs.set_item("max_missing", self.max_missing)?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("include_samples", self.include_samples.clone())?;
        kwargs.set_item("variant_list", self.variant_list.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::ld_prune_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::LdPrune)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::LdPrune).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdPruneConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdPruneConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(pack_mode)]
    fn deprecated_pack_mode(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdPruneConfig.pack_mode", "ld_pack_mode", "0.3.0")?;
        Ok(self.ld_pack_mode.clone())
    }
}
impl LdPruneConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::LdPruneArgs> {
        Ok(empiroar::cli::LdPruneArgs {
            genetic_data: self.genetic_data.clone(),
            output: self.output.clone(),
            r2: self.r2.clone(),
            window_kb: self.window_kb.clone(),
            window_variants: self.window_variants.clone(),
            prune_mode: parse_value_enum::<
                empiroar::ld::ld_prune::PruneMode,
            >(&self.prune_mode, "prune_mode")?,
            prune_batch_size: self.prune_batch_size.clone(),
            prune_prefetch_depth: self.prune_prefetch_depth.clone(),
            prune_decode_width: self.prune_decode_width.clone(),
            prune_tile_blocks: self.prune_tile_blocks.clone(),
            prune_tile_halo_blocks: self.prune_tile_halo_blocks.clone(),
            prune_wave_blocks: self.prune_wave_blocks.clone(),
            dense_fast_path: parse_value_enum::<
                empiroar::ld::ld_prune::DenseFastPath,
            >(&self.dense_fast_path, "dense_fast_path")?,
            ld_pack_mode: parse_value_enum::<
                empiroar::ld::ld_prune::PackMode,
            >(&self.ld_pack_mode, "ld_pack_mode")?,
            r2_bound_skip: parse_value_enum::<
                empiroar::ld::ld_prune::R2BoundSkip,
            >(&self.r2_bound_skip, "r2_bound_skip")?,
            variant_qc: empiroar::cli::args::VariantQcThresholdArgs {
                min_mac: self.min_mac.clone(),
                max_mac: self.max_mac.clone(),
                min_maf: self.min_maf.clone(),
                max_maf: self.max_maf.clone(),
                max_missing: self.max_missing.clone(),
            },
            sample_set_config: self.sample_set_config.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            include_samples: self.include_samples.clone(),
            variant_list: self.variant_list.clone(),
            target_chromosomes: self
                .target_chromosomes
                .as_ref()
                .map(|values| values.join(",")),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
            debug_decisions: None,
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct LdClumpConfig {
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub gwas_results: Option<String>,
    #[pyo3(get)]
    pub assoc: Option<String>,
    #[pyo3(get)]
    pub parquet_results: Option<String>,
    #[pyo3(get)]
    pub parquet_variant_id_field: Option<String>,
    #[pyo3(get)]
    pub parquet_ref_field: Option<String>,
    #[pyo3(get)]
    pub parquet_alt_field: Option<String>,
    #[pyo3(get)]
    pub parquet_p_field: Option<String>,
    #[pyo3(get)]
    pub parquet_chrom_field: Option<String>,
    #[pyo3(get)]
    pub parquet_pos_field: Option<String>,
    #[pyo3(get)]
    pub parquet_effect_size_field: Option<String>,
    #[pyo3(get)]
    pub parquet_phenotype_field: Option<String>,
    #[pyo3(get)]
    pub parquet_sample_set_field: Option<String>,
    #[pyo3(get)]
    pub clump_id_field: String,
    #[pyo3(get)]
    pub clump_p_field: String,
    #[pyo3(get)]
    pub clump_chrom_field: Option<String>,
    #[pyo3(get)]
    pub clump_pos_field: Option<String>,
    #[pyo3(get)]
    pub assoc_sample_set: String,
    #[pyo3(get)]
    pub assoc_phenotype: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub clump_p1: f64,
    #[pyo3(get)]
    pub clump_p2: f64,
    #[pyo3(get)]
    pub r2: f64,
    #[pyo3(get)]
    pub clump_kb: u32,
    #[pyo3(get)]
    pub clump_mode: String,
    #[pyo3(get)]
    pub r2_bound_skip: String,
    #[pyo3(get)]
    pub phenotype: Option<Vec<String>>,
    #[pyo3(get)]
    pub phenotype_list: Option<String>,
    #[pyo3(get)]
    pub output_layout: String,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub include_samples: Option<String>,
    #[pyo3(get)]
    pub target_chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl LdClumpConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(genetic_data, output, /, *, gwas_results=None, assoc=None, parquet_results=None, parquet_variant_id_field=None, parquet_ref_field=None, parquet_alt_field=None, parquet_p_field=None, parquet_chrom_field=None, parquet_pos_field=None, parquet_effect_size_field=None, parquet_phenotype_field=None, parquet_sample_set_field=None, clump_id_field=\"SNP\", clump_p_field=\"P\", clump_chrom_field=None, clump_pos_field=None, assoc_sample_set=\"all_samples\", assoc_phenotype=\"phenotype\", clump_p1=1e-4, clump_p2=1e-2, r2=0.5, clump_kb=250, clump_mode=\"greedy\", r2_bound_skip=\"exact\", phenotype=None, phenotype_list=None, output_layout=\"flat\", write_mode=\"error-if-exists\", sample_set_config=None, sample_set=None, include_samples=None, target_chromosomes=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "genetic_data",
                &[("genetic_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'genetic_data'",
                        ))?,
                    "LdClumpConfig",
                    "genetic_data",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (gwas_results_explicit, gwas_results): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "gwas_results", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(
                            crate::input_ref::extract_input_path(
                                &value,
                                "LdClumpConfig",
                                "gwas_results",
                                &["GwasResults"],
                                &mut input_refs,
                            )?,
                        )
                    }
                    _ => None,
                },
            )
        };
        let (assoc_explicit, assoc): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "assoc", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (parquet_results_explicit, parquet_results): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_results",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            parquet_variant_id_field_explicit,
            parquet_variant_id_field,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_variant_id_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (parquet_ref_field_explicit, parquet_ref_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_ref_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (parquet_alt_field_explicit, parquet_alt_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_alt_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (parquet_p_field_explicit, parquet_p_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_p_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            parquet_chrom_field_explicit,
            parquet_chrom_field,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_chrom_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (parquet_pos_field_explicit, parquet_pos_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_pos_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            parquet_effect_size_field_explicit,
            parquet_effect_size_field,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_effect_size_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            parquet_phenotype_field_explicit,
            parquet_phenotype_field,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_phenotype_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            parquet_sample_set_field_explicit,
            parquet_sample_set_field,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "parquet_sample_set_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (clump_id_field_explicit, clump_id_field): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "clump_id_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("SNP").to_string(),
                },
            )
        };
        let (clump_p_field_explicit, clump_p_field): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "clump_p_field", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("P").to_string(),
                },
            )
        };
        let (clump_chrom_field_explicit, clump_chrom_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "clump_chrom_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (clump_pos_field_explicit, clump_pos_field): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "clump_pos_field",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (assoc_sample_set_explicit, assoc_sample_set): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "assoc_sample_set",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("all_samples").to_string(),
                },
            )
        };
        let (assoc_phenotype_explicit, assoc_phenotype): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "assoc_phenotype",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("phenotype").to_string(),
                },
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (clump_p1_explicit, clump_p1): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "clump_p1", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 1e-4,
                },
            )
        };
        let (clump_p2_explicit, clump_p2): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "clump_p2", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 1e-2,
                },
            )
        };
        let (r2_explicit, r2): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.5,
                },
            )
        };
        let (clump_kb_explicit, clump_kb): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "clump_kb", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 250,
                },
            )
        };
        let (clump_mode_explicit, clump_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "clump_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "greedy".to_string(),
                },
            )
        };
        let (r2_bound_skip_explicit, r2_bound_skip): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "r2_bound_skip", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "exact".to_string(),
                },
            )
        };
        let (phenotype_explicit, phenotype): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotype", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (phenotype_list_explicit, phenotype_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_list",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (output_layout_explicit, output_layout): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "output_layout", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "flat".to_string(),
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (include_samples_explicit, include_samples): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "include_samples",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            target_chromosomes_explicit,
            target_chromosomes,
        ): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "target_chromosomes",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<
            empiroar::ld::ld_clump::ClumpMode,
        >(&clump_mode, "clump_mode")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        parse_value_enum::<
            empiroar::ld::ld_clump::ClumpOutputLayout,
        >(&output_layout, "output_layout")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        parse_value_enum::<
            empiroar::ld::ld_clump::ClumpMode,
        >(&clump_mode, "clump_mode")?;
        parse_value_enum::<
            empiroar::ld::ld_prune::R2BoundSkip,
        >(&r2_bound_skip, "r2_bound_skip")?;
        empiroar::ld::ld_clump::validate_clump_parameters(
                clump_p1,
                clump_p2,
                r2,
                clump_kb,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        {
            let present = |v: &Option<String>| {
                v.as_deref().is_some_and(|s| !s.is_empty())
            };
            empiroar::ld::ld_clump::validate_clump_pvalue_source(
                    gwas_results.is_some(),
                    assoc.is_some(),
                    parquet_results.is_some(),
                    present(&parquet_variant_id_field),
                    present(&parquet_ref_field),
                    present(&parquet_alt_field),
                    present(&parquet_p_field),
                    present(&parquet_chrom_field),
                    present(&parquet_pos_field),
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        empiroar::cli::validate::validate_include_samples_exclusive(
                include_samples.is_some(),
                sample_set_config.is_some(),
                sample_set.as_ref().is_some_and(|sets| !sets.is_empty()),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "LdClumpConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[
                ("genetic_data", Some(genetic_data.as_str()), &["RoarDataset"]),
                ("gwas_results", gwas_results.as_deref(), &["GwasResults"]),
            ],
        )?;
        let explicit = record_explicit(
            &[
                "genetic_data",
                "gwas_results",
                "assoc",
                "parquet_results",
                "parquet_variant_id_field",
                "parquet_ref_field",
                "parquet_alt_field",
                "parquet_p_field",
                "parquet_chrom_field",
                "parquet_pos_field",
                "parquet_effect_size_field",
                "parquet_phenotype_field",
                "parquet_sample_set_field",
                "clump_id_field",
                "clump_p_field",
                "clump_chrom_field",
                "clump_pos_field",
                "assoc_sample_set",
                "assoc_phenotype",
                "output",
                "clump_p1",
                "clump_p2",
                "r2",
                "clump_kb",
                "clump_mode",
                "r2_bound_skip",
                "phenotype",
                "phenotype_list",
                "output_layout",
                "write_mode",
                "sample_set_config",
                "sample_set",
                "include_samples",
                "target_chromosomes",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                genetic_data_explicit,
                gwas_results_explicit,
                assoc_explicit,
                parquet_results_explicit,
                parquet_variant_id_field_explicit,
                parquet_ref_field_explicit,
                parquet_alt_field_explicit,
                parquet_p_field_explicit,
                parquet_chrom_field_explicit,
                parquet_pos_field_explicit,
                parquet_effect_size_field_explicit,
                parquet_phenotype_field_explicit,
                parquet_sample_set_field_explicit,
                clump_id_field_explicit,
                clump_p_field_explicit,
                clump_chrom_field_explicit,
                clump_pos_field_explicit,
                assoc_sample_set_explicit,
                assoc_phenotype_explicit,
                output_explicit,
                clump_p1_explicit,
                clump_p2_explicit,
                r2_explicit,
                clump_kb_explicit,
                clump_mode_explicit,
                r2_bound_skip_explicit,
                phenotype_explicit,
                phenotype_list_explicit,
                output_layout_explicit,
                write_mode_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                include_samples_explicit,
                target_chromosomes_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            genetic_data,
            gwas_results,
            assoc,
            parquet_results,
            parquet_variant_id_field,
            parquet_ref_field,
            parquet_alt_field,
            parquet_p_field,
            parquet_chrom_field,
            parquet_pos_field,
            parquet_effect_size_field,
            parquet_phenotype_field,
            parquet_sample_set_field,
            clump_id_field,
            clump_p_field,
            clump_chrom_field,
            clump_pos_field,
            assoc_sample_set,
            assoc_phenotype,
            output,
            clump_p1,
            clump_p2,
            r2,
            clump_kb,
            clump_mode,
            r2_bound_skip,
            phenotype,
            phenotype_list,
            output_layout,
            write_mode,
            sample_set_config,
            sample_set,
            include_samples,
            target_chromosomes,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("gwas_results", self.gwas_results.clone())?;
        dict.set_item("assoc", self.assoc.clone())?;
        dict.set_item("parquet_results", self.parquet_results.clone())?;
        dict.set_item(
            "parquet_variant_id_field",
            self.parquet_variant_id_field.clone(),
        )?;
        dict.set_item("parquet_ref_field", self.parquet_ref_field.clone())?;
        dict.set_item("parquet_alt_field", self.parquet_alt_field.clone())?;
        dict.set_item("parquet_p_field", self.parquet_p_field.clone())?;
        dict.set_item("parquet_chrom_field", self.parquet_chrom_field.clone())?;
        dict.set_item("parquet_pos_field", self.parquet_pos_field.clone())?;
        dict.set_item(
            "parquet_effect_size_field",
            self.parquet_effect_size_field.clone(),
        )?;
        dict.set_item("parquet_phenotype_field", self.parquet_phenotype_field.clone())?;
        dict.set_item(
            "parquet_sample_set_field",
            self.parquet_sample_set_field.clone(),
        )?;
        dict.set_item("clump_id_field", self.clump_id_field.clone())?;
        dict.set_item("clump_p_field", self.clump_p_field.clone())?;
        dict.set_item("clump_chrom_field", self.clump_chrom_field.clone())?;
        dict.set_item("clump_pos_field", self.clump_pos_field.clone())?;
        dict.set_item("assoc_sample_set", self.assoc_sample_set.clone())?;
        dict.set_item("assoc_phenotype", self.assoc_phenotype.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("clump_p1", self.clump_p1)?;
        dict.set_item("clump_p2", self.clump_p2)?;
        dict.set_item("r2", self.r2)?;
        dict.set_item("clump_kb", self.clump_kb)?;
        dict.set_item("clump_mode", self.clump_mode.clone())?;
        dict.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        dict.set_item("phenotype", self.phenotype.clone())?;
        dict.set_item("phenotype_list", self.phenotype_list.clone())?;
        dict.set_item("output_layout", self.output_layout.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("include_samples", self.include_samples.clone())?;
        dict.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.genetic_data.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("gwas_results", self.gwas_results.clone())?;
        kwargs.set_item("assoc", self.assoc.clone())?;
        kwargs.set_item("parquet_results", self.parquet_results.clone())?;
        kwargs
            .set_item(
                "parquet_variant_id_field",
                self.parquet_variant_id_field.clone(),
            )?;
        kwargs.set_item("parquet_ref_field", self.parquet_ref_field.clone())?;
        kwargs.set_item("parquet_alt_field", self.parquet_alt_field.clone())?;
        kwargs.set_item("parquet_p_field", self.parquet_p_field.clone())?;
        kwargs.set_item("parquet_chrom_field", self.parquet_chrom_field.clone())?;
        kwargs.set_item("parquet_pos_field", self.parquet_pos_field.clone())?;
        kwargs
            .set_item(
                "parquet_effect_size_field",
                self.parquet_effect_size_field.clone(),
            )?;
        kwargs
            .set_item("parquet_phenotype_field", self.parquet_phenotype_field.clone())?;
        kwargs
            .set_item(
                "parquet_sample_set_field",
                self.parquet_sample_set_field.clone(),
            )?;
        kwargs.set_item("clump_id_field", self.clump_id_field.clone())?;
        kwargs.set_item("clump_p_field", self.clump_p_field.clone())?;
        kwargs.set_item("clump_chrom_field", self.clump_chrom_field.clone())?;
        kwargs.set_item("clump_pos_field", self.clump_pos_field.clone())?;
        kwargs.set_item("assoc_sample_set", self.assoc_sample_set.clone())?;
        kwargs.set_item("assoc_phenotype", self.assoc_phenotype.clone())?;
        kwargs.set_item("clump_p1", self.clump_p1)?;
        kwargs.set_item("clump_p2", self.clump_p2)?;
        kwargs.set_item("r2", self.r2)?;
        kwargs.set_item("clump_kb", self.clump_kb)?;
        kwargs.set_item("clump_mode", self.clump_mode.clone())?;
        kwargs.set_item("r2_bound_skip", self.r2_bound_skip.clone())?;
        kwargs.set_item("phenotype", self.phenotype.clone())?;
        kwargs.set_item("phenotype_list", self.phenotype_list.clone())?;
        kwargs.set_item("output_layout", self.output_layout.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("include_samples", self.include_samples.clone())?;
        kwargs.set_item("target_chromosomes", self.target_chromosomes.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::ld_clump_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::LdClump)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::LdClump).run(py, slf.as_any())
    }
    #[getter(genetic_data_path)]
    fn deprecated_genetic_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdClumpConfig.genetic_data_path", "genetic_data", "0.3.0")?;
        Ok(self.genetic_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "LdClumpConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
}
impl LdClumpConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::LdClumpArgs> {
        Ok(empiroar::cli::LdClumpArgs {
            genetic_data: self.genetic_data.clone(),
            gwas_results: self.gwas_results.clone(),
            assoc: self.assoc.clone(),
            parquet_results: self.parquet_results.clone(),
            parquet_variant_id_field: self.parquet_variant_id_field.clone(),
            parquet_ref_field: self.parquet_ref_field.clone(),
            parquet_alt_field: self.parquet_alt_field.clone(),
            parquet_p_field: self.parquet_p_field.clone(),
            parquet_chrom_field: self.parquet_chrom_field.clone(),
            parquet_pos_field: self.parquet_pos_field.clone(),
            parquet_effect_size_field: self.parquet_effect_size_field.clone(),
            parquet_phenotype_field: self.parquet_phenotype_field.clone(),
            parquet_sample_set_field: self.parquet_sample_set_field.clone(),
            clump_id_field: self.clump_id_field.clone(),
            clump_p_field: self.clump_p_field.clone(),
            clump_chrom_field: self.clump_chrom_field.clone(),
            clump_pos_field: self.clump_pos_field.clone(),
            assoc_sample_set: self.assoc_sample_set.clone(),
            assoc_phenotype: self.assoc_phenotype.clone(),
            output: self.output.clone(),
            clump_p1: self.clump_p1.clone(),
            clump_p2: self.clump_p2.clone(),
            r2: self.r2.clone(),
            clump_kb: self.clump_kb.clone(),
            clump_mode: parse_value_enum::<
                empiroar::ld::ld_clump::ClumpMode,
            >(&self.clump_mode, "clump_mode")?,
            r2_bound_skip: parse_value_enum::<
                empiroar::ld::ld_prune::R2BoundSkip,
            >(&self.r2_bound_skip, "r2_bound_skip")?,
            phenotype: self.phenotype.as_ref().map(|values| values.join(",")),
            phenotype_list: self.phenotype_list.clone(),
            output_layout: parse_value_enum::<
                empiroar::ld::ld_clump::ClumpOutputLayout,
            >(&self.output_layout, "output_layout")?,
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            sample_set_config: self.sample_set_config.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            include_samples: self.include_samples.clone(),
            target_chromosomes: self
                .target_chromosomes
                .as_ref()
                .map(|values| values.join(",")),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[pyclass(module = "empiroar.core._empiroar")]
pub struct PhenoAssocConfig {
    #[pyo3(get)]
    pub predictor_data: String,
    #[pyo3(get)]
    pub response_data: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub covariate_data: Option<String>,
    #[pyo3(get)]
    pub predictors: Option<Vec<String>>,
    #[pyo3(get)]
    pub responses: Option<Vec<String>>,
    #[pyo3(get)]
    pub covariates: Option<Vec<String>>,
    #[pyo3(get)]
    pub sample_id_column: String,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub min_samples: Option<usize>,
    #[pyo3(get)]
    pub normalize_predictors: bool,
    #[pyo3(get)]
    pub normalize_responses: bool,
    #[pyo3(get)]
    pub logistic_ols_fallback: bool,
    #[pyo3(get)]
    pub covariate_preflight_auto_remediate: bool,
    #[pyo3(get)]
    pub allow_missing_covariates: bool,
    #[pyo3(get)]
    pub output_min_p: Option<f64>,
    #[pyo3(get)]
    pub correlation_gate_adjusted_p: Option<f64>,
    #[pyo3(get)]
    pub correlation_gate_unadjusted_p: Option<f64>,
    #[pyo3(get)]
    pub correlation_gate_fisher_p: Option<f64>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[pymethods]
impl PhenoAssocConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(predictor_data, response_data, output, /, *, covariate_data=None, predictors=None, responses=None, covariates=None, sample_id_column=\"person_id\", sample_set_id=\"all_samples\", block_size=512, min_samples=None, normalize_predictors=True, normalize_responses=True, logistic_ols_fallback=True, covariate_preflight_auto_remediate=False, allow_missing_covariates=False, output_min_p=None, correlation_gate_adjusted_p=None, correlation_gate_unadjusted_p=None, correlation_gate_fisher_p=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let input_refs = crate::input_ref::InputProvenance::new();
        let (predictor_data_explicit, predictor_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "predictor_data",
                &[("predictor_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'predictor_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (response_data_explicit, response_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(1),
                "response_data",
                &[("response_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'response_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "output",
                &[("output_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (covariate_data_explicit, covariate_data): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "covariate_data",
                &[("covariate_data_path", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (predictors_explicit, predictors): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "predictors", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (responses_explicit, responses): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "responses", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (covariates_explicit, covariates): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "covariates", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (sample_id_column_explicit, sample_id_column): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_id_column",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("person_id").to_string(),
                },
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("all_samples").to_string(),
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => 512,
                },
            )
        };
        let (min_samples_explicit, min_samples): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_samples", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (normalize_predictors_explicit, normalize_predictors): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "normalize_predictors",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => true,
                },
            )
        };
        let (normalize_responses_explicit, normalize_responses): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "normalize_responses",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => true,
                },
            )
        };
        let (logistic_ols_fallback_explicit, logistic_ols_fallback): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "logistic_ols_fallback",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => true,
                },
            )
        };
        let (
            covariate_preflight_auto_remediate_explicit,
            covariate_preflight_auto_remediate,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "covariate_preflight_auto_remediate",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            allow_missing_covariates_explicit,
            allow_missing_covariates,
        ): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "allow_missing_covariates",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (output_min_p_explicit, output_min_p): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "output_min_p", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            correlation_gate_adjusted_p_explicit,
            correlation_gate_adjusted_p,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "correlation_gate_adjusted_p",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            correlation_gate_unadjusted_p_explicit,
            correlation_gate_unadjusted_p,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "correlation_gate_unadjusted_p",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            correlation_gate_fisher_p_explicit,
            correlation_gate_fisher_p,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "correlation_gate_fisher_p",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[("resource_profile_interval_seconds", "0.3.0")],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if let Some(value) = output_min_p {
            empiroar::cli::validate::parse_probability_open_0_1(&value.to_string())
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                    error.replace("value", "output_min_p"),
                ))?;
        }
        for (name, value) in [
            ("correlation_gate_adjusted_p", correlation_gate_adjusted_p),
            ("correlation_gate_unadjusted_p", correlation_gate_unadjusted_p),
            ("correlation_gate_fisher_p", correlation_gate_fisher_p),
        ] {
            if let Some(value) = value {
                empiroar::cli::validate::parse_probability_open_0_1_inclusive_upper(
                        &value.to_string(),
                    )
                    .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                        error.replace("value", name),
                    ))?;
            }
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "PhenoAssocConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[],
        )?;
        let explicit = record_explicit(
            &[
                "predictor_data",
                "response_data",
                "output",
                "covariate_data",
                "predictors",
                "responses",
                "covariates",
                "sample_id_column",
                "sample_set_id",
                "block_size",
                "min_samples",
                "normalize_predictors",
                "normalize_responses",
                "logistic_ols_fallback",
                "covariate_preflight_auto_remediate",
                "allow_missing_covariates",
                "output_min_p",
                "correlation_gate_adjusted_p",
                "correlation_gate_unadjusted_p",
                "correlation_gate_fisher_p",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                predictor_data_explicit,
                response_data_explicit,
                output_explicit,
                covariate_data_explicit,
                predictors_explicit,
                responses_explicit,
                covariates_explicit,
                sample_id_column_explicit,
                sample_set_id_explicit,
                block_size_explicit,
                min_samples_explicit,
                normalize_predictors_explicit,
                normalize_responses_explicit,
                logistic_ols_fallback_explicit,
                covariate_preflight_auto_remediate_explicit,
                allow_missing_covariates_explicit,
                output_min_p_explicit,
                correlation_gate_adjusted_p_explicit,
                correlation_gate_unadjusted_p_explicit,
                correlation_gate_fisher_p_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            predictor_data,
            response_data,
            output,
            covariate_data,
            predictors,
            responses,
            covariates,
            sample_id_column,
            sample_set_id,
            block_size,
            min_samples,
            normalize_predictors,
            normalize_responses,
            logistic_ols_fallback,
            covariate_preflight_auto_remediate,
            allow_missing_covariates,
            output_min_p,
            correlation_gate_adjusted_p,
            correlation_gate_unadjusted_p,
            correlation_gate_fisher_p,
            write_mode,
            run_id,
            description,
            tags,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("predictor_data", self.predictor_data.clone())?;
        dict.set_item("response_data", self.response_data.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("covariate_data", self.covariate_data.clone())?;
        dict.set_item("predictors", self.predictors.clone())?;
        dict.set_item("responses", self.responses.clone())?;
        dict.set_item("covariates", self.covariates.clone())?;
        dict.set_item("sample_id_column", self.sample_id_column.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("min_samples", self.min_samples)?;
        dict.set_item("normalize_predictors", self.normalize_predictors)?;
        dict.set_item("normalize_responses", self.normalize_responses)?;
        dict.set_item("logistic_ols_fallback", self.logistic_ols_fallback)?;
        dict.set_item(
            "covariate_preflight_auto_remediate",
            self.covariate_preflight_auto_remediate,
        )?;
        dict.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        dict.set_item("output_min_p", self.output_min_p)?;
        dict.set_item("correlation_gate_adjusted_p", self.correlation_gate_adjusted_p)?;
        dict.set_item(
            "correlation_gate_unadjusted_p",
            self.correlation_gate_unadjusted_p,
        )?;
        dict.set_item("correlation_gate_fisher_p", self.correlation_gate_fisher_p)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.predictor_data.clone().into_py_any(py) ?, self.response_data.clone()
            .into_py_any(py) ?, self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("covariate_data", self.covariate_data.clone())?;
        kwargs.set_item("predictors", self.predictors.clone())?;
        kwargs.set_item("responses", self.responses.clone())?;
        kwargs.set_item("covariates", self.covariates.clone())?;
        kwargs.set_item("sample_id_column", self.sample_id_column.clone())?;
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("min_samples", self.min_samples)?;
        kwargs.set_item("normalize_predictors", self.normalize_predictors)?;
        kwargs.set_item("normalize_responses", self.normalize_responses)?;
        kwargs.set_item("logistic_ols_fallback", self.logistic_ols_fallback)?;
        kwargs
            .set_item(
                "covariate_preflight_auto_remediate",
                self.covariate_preflight_auto_remediate,
            )?;
        kwargs.set_item("allow_missing_covariates", self.allow_missing_covariates)?;
        kwargs.set_item("output_min_p", self.output_min_p)?;
        kwargs
            .set_item("correlation_gate_adjusted_p", self.correlation_gate_adjusted_p)?;
        kwargs
            .set_item(
                "correlation_gate_unadjusted_p",
                self.correlation_gate_unadjusted_p,
            )?;
        kwargs.set_item("correlation_gate_fisher_p", self.correlation_gate_fisher_p)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::pheno_assoc_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::PhenoAssoc)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::PhenoAssoc).run(py, slf.as_any())
    }
    #[getter(predictor_data_path)]
    fn deprecated_predictor_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(
            py,
            "PhenoAssocConfig.predictor_data_path",
            "predictor_data",
            "0.3.0",
        )?;
        Ok(self.predictor_data.clone())
    }
    #[getter(response_data_path)]
    fn deprecated_response_data_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(
            py,
            "PhenoAssocConfig.response_data_path",
            "response_data",
            "0.3.0",
        )?;
        Ok(self.response_data.clone())
    }
    #[getter(output_path)]
    fn deprecated_output_path(&self, py: Python<'_>) -> PyResult<String> {
        warn_deprecated(py, "PhenoAssocConfig.output_path", "output", "0.3.0")?;
        Ok(self.output.clone())
    }
    #[getter(covariate_data_path)]
    fn deprecated_covariate_data_path(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<String>> {
        warn_deprecated(
            py,
            "PhenoAssocConfig.covariate_data_path",
            "covariate_data",
            "0.3.0",
        )?;
        Ok(self.covariate_data.clone())
    }
    #[getter(resource_profile_interval_seconds)]
    fn deprecated_resource_profile_interval_seconds(
        &self,
        py: Python<'_>,
    ) -> PyResult<f64> {
        warn_deprecated(
            py,
            "PhenoAssocConfig.resource_profile_interval_seconds",
            "resource_profile_interval",
            "0.3.0",
        )?;
        Ok(self.resource_profile_interval.clone())
    }
}
impl PhenoAssocConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::PhenoAssocArgs> {
        Ok(empiroar::cli::PhenoAssocArgs {
            predictor_data: self.predictor_data.clone(),
            response_data: self.response_data.clone(),
            output: self.output.clone(),
            covariate_data: self.covariate_data.clone(),
            predictors: self.predictors.as_ref().map(|values| values.join(",")),
            responses: self.responses.as_ref().map(|values| values.join(",")),
            covariates: self.covariates.as_ref().map(|values| values.join(",")),
            sample_id_column: self.sample_id_column.clone(),
            sample_set_id: self.sample_set_id.clone(),
            block_size: self.block_size.clone(),
            min_samples: self.min_samples.clone(),
            normalize_predictors: self.normalize_predictors.clone(),
            normalize_responses: self.normalize_responses.clone(),
            logistic_ols_fallback: self.logistic_ols_fallback.clone(),
            covariate_preflight_auto_remediate: self
                .covariate_preflight_auto_remediate
                .clone(),
            allow_missing_covariates: self.allow_missing_covariates.clone(),
            output_min_p: self.output_min_p.clone(),
            correlation_gate_adjusted_p: self.correlation_gate_adjusted_p.clone(),
            correlation_gate_unadjusted_p: self.correlation_gate_unadjusted_p.clone(),
            correlation_gate_fisher_p: self.correlation_gate_fisher_p.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
            predictor_list: None,
            response_list: None,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct MrConfig {
    #[pyo3(get)]
    pub gwas_results: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub sample_set_id: String,
    #[pyo3(get)]
    pub traits: Option<Vec<String>>,
    #[pyo3(get)]
    pub trait_list: Option<String>,
    #[pyo3(get)]
    pub methods: Vec<String>,
    #[pyo3(get)]
    pub instrument_p_threshold: Option<f64>,
    #[pyo3(get)]
    pub chromosomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub exposures: Option<Vec<String>>,
    #[pyo3(get)]
    pub outcomes: Option<Vec<String>>,
    #[pyo3(get)]
    pub pair_list: Option<String>,
    #[pyo3(get)]
    pub trait_correlation: Option<String>,
    #[pyo3(get)]
    pub instrument_allowlist: Option<String>,
    #[pyo3(get)]
    pub trait_correlation_floor: Option<f64>,
    #[pyo3(get)]
    pub decline_recording: String,
    #[pyo3(get)]
    pub output_min_p: Option<f64>,
    #[pyo3(get)]
    pub weak_instrument_f_threshold: Option<f64>,
    #[pyo3(get)]
    pub staging_dir: Option<String>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub resource_profile: bool,
    #[pyo3(get)]
    pub resource_profile_interval: f64,
    #[pyo3(get)]
    pub resource_profile_output_timeseries: Option<String>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl MrConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(gwas_results, output, /, *, sample_set_id=\"all_samples\", traits=None, trait_list=None, methods=..., instrument_p_threshold=None, chromosomes=None, exposures=None, outcomes=None, pair_list=None, trait_correlation=None, instrument_allowlist=None, trait_correlation_floor=None, decline_recording=\"counts\", output_min_p=None, weak_instrument_f_threshold=None, staging_dir=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, resource_profile=False, resource_profile_interval=10.0, resource_profile_output_timeseries=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 2 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 2 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let input_refs = crate::input_ref::InputProvenance::new();
        let (gwas_results_explicit, gwas_results): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "gwas_results",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'gwas_results'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("all_samples").to_string(),
                },
            )
        };
        let (traits_explicit, traits): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "traits", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (trait_list_explicit, trait_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "trait_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (methods_explicit, methods): (bool, Vec<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "methods", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => ("ivw_fe").split(',').map(str::to_string).collect(),
                },
            )
        };
        let (
            instrument_p_threshold_explicit,
            instrument_p_threshold,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "instrument_p_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (exposures_explicit, exposures): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "exposures", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (outcomes_explicit, outcomes): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "outcomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (pair_list_explicit, pair_list): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "pair_list", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (trait_correlation_explicit, trait_correlation): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trait_correlation",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            instrument_allowlist_explicit,
            instrument_allowlist,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "instrument_allowlist",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (
            trait_correlation_floor_explicit,
            trait_correlation_floor,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "trait_correlation_floor",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (decline_recording_explicit, decline_recording): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "decline_recording",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "counts".to_string(),
                },
            )
        };
        let (output_min_p_explicit, output_min_p): (bool, Option<f64>) = {
            let supplied = take_argument(py, args, &kwargs, None, "output_min_p", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (
            weak_instrument_f_threshold_explicit,
            weak_instrument_f_threshold,
        ): (bool, Option<f64>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "weak_instrument_f_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<f64>>()?,
                    None => None,
                },
            )
        };
        let (staging_dir_explicit, staging_dir): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "staging_dir", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (resource_profile_explicit, resource_profile): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (
            resource_profile_interval_explicit,
            resource_profile_interval,
        ): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_interval",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (
            resource_profile_output_timeseries_explicit,
            resource_profile_output_timeseries,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "resource_profile_output_timeseries",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        decline_recording
            .parse::<empiroar::experimental::causal_inference::DeclineRecording>()
            .map_err(|error| PyValueError::new_err(
                format!("decline_recording: {error}"),
            ))?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        if let Some(value) = instrument_p_threshold {
            empiroar_core::parse_probability_exclusive(
                    "instrument_p_threshold",
                    &value.to_string(),
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        if instrument_allowlist.is_some() && instrument_p_threshold.is_none() {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "instrument_p_threshold is required when instrument_allowlist is set: the 5e-8 default would drop allowlisted variants selected under a looser threshold",
                ),
            );
        }
        if let Some(value) = trait_correlation_floor {
            empiroar_core::parse_probability_inclusive_upper(
                    "trait_correlation_floor",
                    &value.to_string(),
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            if trait_correlation.is_none() {
                return Err(
                    pyo3::exceptions::PyValueError::new_err(
                        "trait_correlation is required when trait_correlation_floor is set",
                    ),
                );
            }
        }
        if let Some(value) = output_min_p {
            empiroar_core::parse_probability_exclusive(
                    "output_min_p",
                    &value.to_string(),
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
        if methods.is_empty() || methods.iter().any(|method| method.trim().is_empty()) {
            return Err(
                pyo3::exceptions::PyValueError::new_err(
                    "methods must contain at least one non-blank method id",
                ),
            );
        }
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "MrConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[],
        )?;
        let explicit = record_explicit(
            &[
                "gwas_results",
                "output",
                "sample_set_id",
                "traits",
                "trait_list",
                "methods",
                "instrument_p_threshold",
                "chromosomes",
                "exposures",
                "outcomes",
                "pair_list",
                "trait_correlation",
                "instrument_allowlist",
                "trait_correlation_floor",
                "decline_recording",
                "output_min_p",
                "weak_instrument_f_threshold",
                "staging_dir",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "resource_profile",
                "resource_profile_interval",
                "resource_profile_output_timeseries",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                gwas_results_explicit,
                output_explicit,
                sample_set_id_explicit,
                traits_explicit,
                trait_list_explicit,
                methods_explicit,
                instrument_p_threshold_explicit,
                chromosomes_explicit,
                exposures_explicit,
                outcomes_explicit,
                pair_list_explicit,
                trait_correlation_explicit,
                instrument_allowlist_explicit,
                trait_correlation_floor_explicit,
                decline_recording_explicit,
                output_min_p_explicit,
                weak_instrument_f_threshold_explicit,
                staging_dir_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                resource_profile_explicit,
                resource_profile_interval_explicit,
                resource_profile_output_timeseries_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            gwas_results,
            output,
            sample_set_id,
            traits,
            trait_list,
            methods,
            instrument_p_threshold,
            chromosomes,
            exposures,
            outcomes,
            pair_list,
            trait_correlation,
            instrument_allowlist,
            trait_correlation_floor,
            decline_recording,
            output_min_p,
            weak_instrument_f_threshold,
            staging_dir,
            write_mode,
            run_id,
            description,
            tags,
            resource_profile,
            resource_profile_interval,
            resource_profile_output_timeseries,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("gwas_results", self.gwas_results.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("traits", self.traits.clone())?;
        dict.set_item("trait_list", self.trait_list.clone())?;
        dict.set_item("methods", self.methods.clone())?;
        dict.set_item("instrument_p_threshold", self.instrument_p_threshold)?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("exposures", self.exposures.clone())?;
        dict.set_item("outcomes", self.outcomes.clone())?;
        dict.set_item("pair_list", self.pair_list.clone())?;
        dict.set_item("trait_correlation", self.trait_correlation.clone())?;
        dict.set_item("instrument_allowlist", self.instrument_allowlist.clone())?;
        dict.set_item("trait_correlation_floor", self.trait_correlation_floor)?;
        dict.set_item("decline_recording", self.decline_recording.clone())?;
        dict.set_item("output_min_p", self.output_min_p)?;
        dict.set_item("weak_instrument_f_threshold", self.weak_instrument_f_threshold)?;
        dict.set_item("staging_dir", self.staging_dir.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("resource_profile", self.resource_profile)?;
        dict.set_item("resource_profile_interval", self.resource_profile_interval)?;
        dict.set_item(
            "resource_profile_output_timeseries",
            self.resource_profile_output_timeseries.clone(),
        )?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.gwas_results.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("traits", self.traits.clone())?;
        kwargs.set_item("trait_list", self.trait_list.clone())?;
        kwargs.set_item("methods", self.methods.clone())?;
        kwargs.set_item("instrument_p_threshold", self.instrument_p_threshold)?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("exposures", self.exposures.clone())?;
        kwargs.set_item("outcomes", self.outcomes.clone())?;
        kwargs.set_item("pair_list", self.pair_list.clone())?;
        kwargs.set_item("trait_correlation", self.trait_correlation.clone())?;
        kwargs.set_item("instrument_allowlist", self.instrument_allowlist.clone())?;
        kwargs.set_item("trait_correlation_floor", self.trait_correlation_floor)?;
        kwargs.set_item("decline_recording", self.decline_recording.clone())?;
        kwargs.set_item("output_min_p", self.output_min_p)?;
        kwargs
            .set_item("weak_instrument_f_threshold", self.weak_instrument_f_threshold)?;
        kwargs.set_item("staging_dir", self.staging_dir.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("resource_profile", self.resource_profile)?;
        kwargs.set_item("resource_profile_interval", self.resource_profile_interval)?;
        kwargs
            .set_item(
                "resource_profile_output_timeseries",
                self.resource_profile_output_timeseries.clone(),
            )?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::mr_parameter_report(&args, &snapshot.runtime.threads)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Mr)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Mr).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl MrConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::MrArgs> {
        Ok(empiroar::cli::MrArgs {
            gwas_results: self.gwas_results.clone(),
            output: self.output.clone(),
            sample_set_id: self.sample_set_id.clone(),
            traits: self.traits.as_ref().map(|values| values.join(",")),
            trait_list: self.trait_list.clone(),
            methods: self.methods.join(","),
            instrument_p_threshold: self.instrument_p_threshold.clone(),
            chromosomes: self.chromosomes.as_ref().map(|values| values.join(",")),
            exposures: self.exposures.as_ref().map(|values| values.join(",")),
            outcomes: self.outcomes.as_ref().map(|values| values.join(",")),
            pair_list: self.pair_list.clone(),
            trait_correlation: self.trait_correlation.clone(),
            instrument_allowlist: self.instrument_allowlist.clone(),
            trait_correlation_floor: self.trait_correlation_floor.clone(),
            decline_recording: self
                .decline_recording
                .parse::<empiroar::experimental::causal_inference::DeclineRecording>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            output_min_p: self.output_min_p.clone(),
            weak_instrument_f_threshold: self.weak_instrument_f_threshold.clone(),
            staging_dir: self.staging_dir.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            resource_profile: self.resource_profile.clone(),
            resource_profile_interval: self.resource_profile_interval.clone(),
            resource_profile_output_timeseries: self
                .resource_profile_output_timeseries
                .clone(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct GwasFilterConfig {
    #[pyo3(get)]
    pub gwas_results: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub p_threshold: f64,
    #[pyo3(get)]
    pub phenotypes: Option<String>,
    #[pyo3(get)]
    pub phenotype_list: Option<String>,
    #[pyo3(get)]
    pub sample_set_id: Option<String>,
    #[pyo3(get)]
    pub chromosomes: Option<String>,
    #[pyo3(get)]
    pub where_expr: Option<String>,
    #[pyo3(get)]
    pub partition_by: String,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub mac_min: u32,
    #[pyo3(get)]
    pub mcc_min: u32,
    #[pyo3(get)]
    pub hit_thresholds: Option<String>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl GwasFilterConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(gwas_results, output, p_threshold, /, *, phenotypes=None, phenotype_list=None, sample_set_id=None, chromosomes=None, where_expr=None, partition_by=\"phenotype_id\", write_mode=\"error-if-exists\", mac_min=20, mcc_min=10, hit_thresholds=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let input_refs = crate::input_ref::InputProvenance::new();
        let (gwas_results_explicit, gwas_results): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "gwas_results",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'gwas_results'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (p_threshold_explicit, p_threshold): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "p_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'p_threshold'",
                    ))?
                    .extract::<f64>()?,
            )
        };
        let (phenotypes_explicit, phenotypes): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotypes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (phenotype_list_explicit, phenotype_list): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "phenotype_list",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (where_expr_explicit, where_expr): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "where_expr", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (partition_by_explicit, partition_by): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "partition_by", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("phenotype_id").to_string(),
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (mac_min_explicit, mac_min): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "mac_min", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 20,
                },
            )
        };
        let (mcc_min_explicit, mcc_min): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "mcc_min", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 10,
                },
            )
        };
        let (hit_thresholds_explicit, hit_thresholds): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "hit_thresholds",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        empiroar_core::parse_probability_inclusive_upper(
                "p_threshold",
                &p_threshold.to_string(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "GwasFilterConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[],
        )?;
        let explicit = record_explicit(
            &[
                "gwas_results",
                "output",
                "p_threshold",
                "phenotypes",
                "phenotype_list",
                "sample_set_id",
                "chromosomes",
                "where_expr",
                "partition_by",
                "write_mode",
                "mac_min",
                "mcc_min",
                "hit_thresholds",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                gwas_results_explicit,
                output_explicit,
                p_threshold_explicit,
                phenotypes_explicit,
                phenotype_list_explicit,
                sample_set_id_explicit,
                chromosomes_explicit,
                where_expr_explicit,
                partition_by_explicit,
                write_mode_explicit,
                mac_min_explicit,
                mcc_min_explicit,
                hit_thresholds_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            gwas_results,
            output,
            p_threshold,
            phenotypes,
            phenotype_list,
            sample_set_id,
            chromosomes,
            where_expr,
            partition_by,
            write_mode,
            mac_min,
            mcc_min,
            hit_thresholds,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("gwas_results", self.gwas_results.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("p_threshold", self.p_threshold)?;
        dict.set_item("phenotypes", self.phenotypes.clone())?;
        dict.set_item("phenotype_list", self.phenotype_list.clone())?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("where_expr", self.where_expr.clone())?;
        dict.set_item("partition_by", self.partition_by.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("mac_min", self.mac_min)?;
        dict.set_item("mcc_min", self.mcc_min)?;
        dict.set_item("hit_thresholds", self.hit_thresholds.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.gwas_results.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?, self.p_threshold.into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("phenotypes", self.phenotypes.clone())?;
        kwargs.set_item("phenotype_list", self.phenotype_list.clone())?;
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("where_expr", self.where_expr.clone())?;
        kwargs.set_item("partition_by", self.partition_by.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("mac_min", self.mac_min)?;
        kwargs.set_item("mcc_min", self.mcc_min)?;
        kwargs.set_item("hit_thresholds", self.hit_thresholds.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::gwas_filter_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::GwasFilter)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::GwasFilter).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl GwasFilterConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::GwasFilterArgs> {
        Ok(empiroar::cli::GwasFilterArgs {
            gwas_results: self.gwas_results.clone(),
            output: self.output.clone(),
            p_threshold: self.p_threshold.clone(),
            phenotypes: self.phenotypes.clone(),
            phenotype_list: self.phenotype_list.clone(),
            sample_set_id: self.sample_set_id.clone(),
            chromosomes: self.chromosomes.clone(),
            where_expr: self.where_expr.clone(),
            partition_by: self.partition_by.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            mac_min: self.mac_min.clone(),
            mcc_min: self.mcc_min.clone(),
            hit_thresholds: self.hit_thresholds.clone(),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct HailFilterConfig {
    #[pyo3(get)]
    pub hail_tables: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub p_threshold: f64,
    #[pyo3(get)]
    pub sample_set_id: Option<Vec<String>>,
    #[pyo3(get)]
    pub callset: Option<String>,
    #[pyo3(get)]
    pub phenotype_id: Option<Vec<String>>,
    #[pyo3(get)]
    pub chromosomes: Option<String>,
    #[pyo3(get)]
    pub where_expr: Option<String>,
    #[pyo3(get)]
    pub gwas_results: Option<String>,
    #[pyo3(get)]
    pub gwas_sample_set: Option<String>,
    #[pyo3(get)]
    pub partition_by: String,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub mac_min: u32,
    #[pyo3(get)]
    pub hit_thresholds: Option<String>,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl HailFilterConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(hail_tables, output, p_threshold, /, *, sample_set_id=None, callset=None, phenotype_id=None, chromosomes=None, where_expr=None, gwas_results=None, gwas_sample_set=None, partition_by=\"phenotype_id\", write_mode=\"error-if-exists\", mac_min=20, hit_thresholds=None, run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let input_refs = crate::input_ref::InputProvenance::new();
        let (hail_tables_explicit, hail_tables): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "hail_tables",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'hail_tables'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (p_threshold_explicit, p_threshold): (bool, f64) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "p_threshold",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'p_threshold'",
                    ))?
                    .extract::<f64>()?,
            )
        };
        let (sample_set_id_explicit, sample_set_id): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (callset_explicit, callset): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "callset", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (phenotype_id_explicit, phenotype_id): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "phenotype_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (chromosomes_explicit, chromosomes): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "chromosomes", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (where_expr_explicit, where_expr): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "where_expr", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (gwas_results_explicit, gwas_results): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "gwas_results", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (gwas_sample_set_explicit, gwas_sample_set): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "gwas_sample_set",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (partition_by_explicit, partition_by): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "partition_by", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => ("phenotype_id").to_string(),
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (mac_min_explicit, mac_min): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "mac_min", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 20,
                },
            )
        };
        let (hit_thresholds_explicit, hit_thresholds): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "hit_thresholds",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        empiroar_core::parse_probability_inclusive_upper(
                "p_threshold",
                &p_threshold.to_string(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "HailFilterConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[],
        )?;
        let explicit = record_explicit(
            &[
                "hail_tables",
                "output",
                "p_threshold",
                "sample_set_id",
                "callset",
                "phenotype_id",
                "chromosomes",
                "where_expr",
                "gwas_results",
                "gwas_sample_set",
                "partition_by",
                "write_mode",
                "mac_min",
                "hit_thresholds",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                hail_tables_explicit,
                output_explicit,
                p_threshold_explicit,
                sample_set_id_explicit,
                callset_explicit,
                phenotype_id_explicit,
                chromosomes_explicit,
                where_expr_explicit,
                gwas_results_explicit,
                gwas_sample_set_explicit,
                partition_by_explicit,
                write_mode_explicit,
                mac_min_explicit,
                hit_thresholds_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            hail_tables,
            output,
            p_threshold,
            sample_set_id,
            callset,
            phenotype_id,
            chromosomes,
            where_expr,
            gwas_results,
            gwas_sample_set,
            partition_by,
            write_mode,
            mac_min,
            hit_thresholds,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("hail_tables", self.hail_tables.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("p_threshold", self.p_threshold)?;
        dict.set_item("sample_set_id", self.sample_set_id.clone())?;
        dict.set_item("callset", self.callset.clone())?;
        dict.set_item("phenotype_id", self.phenotype_id.clone())?;
        dict.set_item("chromosomes", self.chromosomes.clone())?;
        dict.set_item("where_expr", self.where_expr.clone())?;
        dict.set_item("gwas_results", self.gwas_results.clone())?;
        dict.set_item("gwas_sample_set", self.gwas_sample_set.clone())?;
        dict.set_item("partition_by", self.partition_by.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("mac_min", self.mac_min)?;
        dict.set_item("hit_thresholds", self.hit_thresholds.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.hail_tables.clone().into_py_any(py) ?, self.output.clone()
            .into_py_any(py) ?, self.p_threshold.into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_id", self.sample_set_id.clone())?;
        kwargs.set_item("callset", self.callset.clone())?;
        kwargs.set_item("phenotype_id", self.phenotype_id.clone())?;
        kwargs.set_item("chromosomes", self.chromosomes.clone())?;
        kwargs.set_item("where_expr", self.where_expr.clone())?;
        kwargs.set_item("gwas_results", self.gwas_results.clone())?;
        kwargs.set_item("gwas_sample_set", self.gwas_sample_set.clone())?;
        kwargs.set_item("partition_by", self.partition_by.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("mac_min", self.mac_min)?;
        kwargs.set_item("hit_thresholds", self.hit_thresholds.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::hail_filter_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::HailFilter)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::HailFilter).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl HailFilterConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::HailFilterArgs> {
        Ok(empiroar::cli::HailFilterArgs {
            hail_tables: self.hail_tables.clone(),
            output: self.output.clone(),
            p_threshold: self.p_threshold.clone(),
            sample_set_id: self.sample_set_id.clone(),
            callset: self.callset.clone(),
            phenotype_id: self.phenotype_id.clone(),
            chromosomes: self.chromosomes.clone(),
            where_expr: self.where_expr.clone(),
            gwas_results: self.gwas_results.clone(),
            gwas_sample_set: self.gwas_sample_set.clone(),
            partition_by: self.partition_by.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            mac_min: self.mac_min.clone(),
            hit_thresholds: self.hit_thresholds.clone(),
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct FinemapSusiexConfig {
    #[pyo3(get)]
    pub gwas_output: String,
    #[pyo3(get)]
    pub phenotype: String,
    #[pyo3(get)]
    pub genetic_data: String,
    #[pyo3(get)]
    pub sample_set_config: Option<String>,
    #[pyo3(get)]
    pub sample_set: Option<HashMap<String, String>>,
    #[pyo3(get)]
    pub region: Vec<String>,
    #[pyo3(get)]
    pub region_file: Option<String>,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub n_sig: u32,
    #[pyo3(get)]
    pub level: f64,
    #[pyo3(get)]
    pub min_purity: f64,
    #[pyo3(get)]
    pub pval_thresh: f64,
    #[pyo3(get)]
    pub max_iter: u32,
    #[pyo3(get)]
    pub tol: f64,
    #[pyo3(get)]
    pub mult_step: bool,
    #[pyo3(get)]
    pub maf: f64,
    #[pyo3(get)]
    pub zscore_source: String,
    #[pyo3(get)]
    pub sample_size: String,
    #[pyo3(get)]
    pub low_case_emac: f64,
    #[pyo3(get)]
    pub max_region_variants: u32,
    #[pyo3(get)]
    pub region_concurrency: u32,
    #[pyo3(get)]
    pub export_susiex_inputs: Option<String>,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl FinemapSusiexConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(gwas_output, phenotype, genetic_data, output, /, *, sample_set_config=None, sample_set=None, region=[], region_file=None, n_sig=5, level=0.95, min_purity=0.5, pval_thresh=1e-5, max_iter=100, tol=1e-4, mult_step=False, maf=0.005, zscore_source=\"beta-se\", sample_size=\"max\", low_case_emac=10.0, max_region_variants=20000, region_concurrency=4, export_susiex_inputs=None, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 4 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 4 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let input_refs = crate::input_ref::InputProvenance::new();
        let (gwas_output_explicit, gwas_output): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(0),
                "gwas_output",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'gwas_output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (phenotype_explicit, phenotype): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "phenotype", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'phenotype'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (genetic_data_explicit, genetic_data): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                Some(2),
                "genetic_data",
                &[],
            )?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'genetic_data'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (sample_set_config_explicit, sample_set_config): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "sample_set_config",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (sample_set_explicit, sample_set): (bool, Option<HashMap<String, String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_set", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<HashMap<String, String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (region_explicit, region): (bool, Vec<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "region", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Vec<String>>()?,
                    None => Vec::new(),
                },
            )
        };
        let (region_file_explicit, region_file): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "region_file", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(3), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (n_sig_explicit, n_sig): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "n_sig", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 5,
                },
            )
        };
        let (level_explicit, level): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "level", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.95,
                },
            )
        };
        let (min_purity_explicit, min_purity): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "min_purity", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.5,
                },
            )
        };
        let (pval_thresh_explicit, pval_thresh): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "pval_thresh", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 1e-5,
                },
            )
        };
        let (max_iter_explicit, max_iter): (bool, u32) = {
            let supplied = take_argument(py, args, &kwargs, None, "max_iter", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 100,
                },
            )
        };
        let (tol_explicit, tol): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "tol", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 1e-4,
                },
            )
        };
        let (mult_step_explicit, mult_step): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "mult_step", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (maf_explicit, maf): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "maf", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 0.005,
                },
            )
        };
        let (zscore_source_explicit, zscore_source): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "zscore_source", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "beta-se".to_string(),
                },
            )
        };
        let (sample_size_explicit, sample_size): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "sample_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "max".to_string(),
                },
            )
        };
        let (low_case_emac_explicit, low_case_emac): (bool, f64) = {
            let supplied = take_argument(py, args, &kwargs, None, "low_case_emac", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<f64>()?,
                    None => 10.0,
                },
            )
        };
        let (max_region_variants_explicit, max_region_variants): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "max_region_variants",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 20_000,
                },
            )
        };
        let (region_concurrency_explicit, region_concurrency): (bool, u32) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "region_concurrency",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<u32>()?,
                    None => 4,
                },
            )
        };
        let (
            export_susiex_inputs_explicit,
            export_susiex_inputs,
        ): (bool, Option<String>) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "export_susiex_inputs",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        parse_value_enum::<
            empiroar::cli::args::SusiexZScoreSource,
        >(&zscore_source, "zscore_source")?;
        parse_value_enum::<
            empiroar::cli::args::SusiexSampleSize,
        >(&sample_size, "sample_size")?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "FinemapSusiexConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[],
        )?;
        let explicit = record_explicit(
            &[
                "gwas_output",
                "phenotype",
                "genetic_data",
                "sample_set_config",
                "sample_set",
                "region",
                "region_file",
                "output",
                "n_sig",
                "level",
                "min_purity",
                "pval_thresh",
                "max_iter",
                "tol",
                "mult_step",
                "maf",
                "zscore_source",
                "sample_size",
                "low_case_emac",
                "max_region_variants",
                "region_concurrency",
                "export_susiex_inputs",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                gwas_output_explicit,
                phenotype_explicit,
                genetic_data_explicit,
                sample_set_config_explicit,
                sample_set_explicit,
                region_explicit,
                region_file_explicit,
                output_explicit,
                n_sig_explicit,
                level_explicit,
                min_purity_explicit,
                pval_thresh_explicit,
                max_iter_explicit,
                tol_explicit,
                mult_step_explicit,
                maf_explicit,
                zscore_source_explicit,
                sample_size_explicit,
                low_case_emac_explicit,
                max_region_variants_explicit,
                region_concurrency_explicit,
                export_susiex_inputs_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            gwas_output,
            phenotype,
            genetic_data,
            sample_set_config,
            sample_set,
            region,
            region_file,
            output,
            n_sig,
            level,
            min_purity,
            pval_thresh,
            max_iter,
            tol,
            mult_step,
            maf,
            zscore_source,
            sample_size,
            low_case_emac,
            max_region_variants,
            region_concurrency,
            export_susiex_inputs,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("gwas_output", self.gwas_output.clone())?;
        dict.set_item("phenotype", self.phenotype.clone())?;
        dict.set_item("genetic_data", self.genetic_data.clone())?;
        dict.set_item("sample_set_config", self.sample_set_config.clone())?;
        dict.set_item("sample_set", self.sample_set.clone())?;
        dict.set_item("region", self.region.clone())?;
        dict.set_item("region_file", self.region_file.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("n_sig", self.n_sig)?;
        dict.set_item("level", self.level)?;
        dict.set_item("min_purity", self.min_purity)?;
        dict.set_item("pval_thresh", self.pval_thresh)?;
        dict.set_item("max_iter", self.max_iter)?;
        dict.set_item("tol", self.tol)?;
        dict.set_item("mult_step", self.mult_step)?;
        dict.set_item("maf", self.maf)?;
        dict.set_item("zscore_source", self.zscore_source.clone())?;
        dict.set_item("sample_size", self.sample_size.clone())?;
        dict.set_item("low_case_emac", self.low_case_emac)?;
        dict.set_item("max_region_variants", self.max_region_variants)?;
        dict.set_item("region_concurrency", self.region_concurrency)?;
        dict.set_item("export_susiex_inputs", self.export_susiex_inputs.clone())?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.gwas_output.clone().into_py_any(py) ?, self.phenotype.clone()
            .into_py_any(py) ?, self.genetic_data.clone().into_py_any(py) ?, self.output
            .clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_set_config", self.sample_set_config.clone())?;
        kwargs.set_item("sample_set", self.sample_set.clone())?;
        kwargs.set_item("region", self.region.clone())?;
        kwargs.set_item("region_file", self.region_file.clone())?;
        kwargs.set_item("n_sig", self.n_sig)?;
        kwargs.set_item("level", self.level)?;
        kwargs.set_item("min_purity", self.min_purity)?;
        kwargs.set_item("pval_thresh", self.pval_thresh)?;
        kwargs.set_item("max_iter", self.max_iter)?;
        kwargs.set_item("tol", self.tol)?;
        kwargs.set_item("mult_step", self.mult_step)?;
        kwargs.set_item("maf", self.maf)?;
        kwargs.set_item("zscore_source", self.zscore_source.clone())?;
        kwargs.set_item("sample_size", self.sample_size.clone())?;
        kwargs.set_item("low_case_emac", self.low_case_emac)?;
        kwargs.set_item("max_region_variants", self.max_region_variants)?;
        kwargs.set_item("region_concurrency", self.region_concurrency)?;
        kwargs.set_item("export_susiex_inputs", self.export_susiex_inputs.clone())?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::finemap_susiex_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::FinemapSusiex)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::FinemapSusiex).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl FinemapSusiexConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::FinemapSusiexArgs> {
        Ok(empiroar::cli::FinemapSusiexArgs {
            gwas_output: self.gwas_output.clone(),
            phenotype: self.phenotype.clone(),
            genetic_data: self.genetic_data.clone(),
            sample_set_config: self.sample_set_config.clone(),
            sample_set: self
                .sample_set
                .as_ref()
                .map(sorted_kv_display_strings)
                .unwrap_or_default(),
            region: self.region.clone(),
            region_file: self.region_file.clone(),
            output: self.output.clone(),
            n_sig: self.n_sig.clone(),
            level: self.level.clone(),
            min_purity: self.min_purity.clone(),
            pval_thresh: self.pval_thresh.clone(),
            max_iter: self.max_iter.clone(),
            tol: self.tol.clone(),
            mult_step: self.mult_step.clone(),
            maf: self.maf.clone(),
            zscore_source: parse_value_enum::<
                empiroar::cli::args::SusiexZScoreSource,
            >(&self.zscore_source, "zscore_source")?,
            sample_size: parse_value_enum::<
                empiroar::cli::args::SusiexSampleSize,
            >(&self.sample_size, "sample_size")?,
            low_case_emac: self.low_case_emac.clone(),
            max_region_variants: self.max_region_variants.clone(),
            region_concurrency: self.region_concurrency.clone(),
            export_susiex_inputs: self.export_susiex_inputs.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
#[cfg(feature = "experimental")]
#[pyclass(module = "empiroar.core._empiroar")]
pub struct MulticomboConfig {
    #[pyo3(get)]
    pub input: String,
    #[pyo3(get)]
    pub combos: String,
    #[pyo3(get)]
    pub output: String,
    #[pyo3(get)]
    pub missing_policy: String,
    #[pyo3(get)]
    pub no_allele_swap_remap: bool,
    #[pyo3(get)]
    pub block_size: usize,
    #[pyo3(get)]
    pub write_mode: String,
    #[pyo3(get)]
    pub run_id: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub tags: Option<Vec<String>>,
    #[pyo3(get)]
    pub threads: Option<usize>,
    #[pyo3(get)]
    pub log: Option<String>,
    #[pyo3(get)]
    pub no_log: bool,
    #[pyo3(get)]
    pub quiet: bool,
    explicit: std::collections::BTreeSet<String>,
    input_provenance: crate::input_ref::InputProvenance,
}
#[cfg(feature = "experimental")]
#[pymethods]
impl MulticomboConfig {
    #[new]
    #[pyo3(
        signature = (*args, **kwargs),
        text_signature = "(input, combos, output, /, *, missing_policy=\"null-if-ambiguous\", no_allele_swap_remap=False, block_size=5000, write_mode=\"error-if-exists\", run_id=None, description=None, tags=None, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() > 3 {
            return Err(
                pyo3::exceptions::PyTypeError::new_err(
                    format!(
                        "expected at most 3 positional arguments, got {}", args.len()
                    ),
                ),
            );
        }
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        let mut input_refs = crate::input_ref::InputProvenance::new();
        let (input_explicit, input): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(0), "input", &[])?;
            (
                supplied.is_some(),
                crate::input_ref::extract_input_path(
                    &supplied
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                            "missing required argument 'input'",
                        ))?,
                    "MulticomboConfig",
                    "input",
                    &["RoarDataset"],
                    &mut input_refs,
                )?,
            )
        };
        let (combos_explicit, combos): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(1), "combos", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'combos'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (output_explicit, output): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, Some(2), "output", &[])?;
            (
                supplied.is_some(),
                supplied
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
                        "missing required argument 'output'",
                    ))?
                    .extract::<String>()?,
            )
        };
        let (missing_policy_explicit, missing_policy): (bool, String) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "missing_policy",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "null-if-ambiguous".to_string(),
                },
            )
        };
        let (no_allele_swap_remap_explicit, no_allele_swap_remap): (bool, bool) = {
            let supplied = take_argument(
                py,
                args,
                &kwargs,
                None,
                "no_allele_swap_remap",
                &[],
            )?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (block_size_explicit, block_size): (bool, usize) = {
            let supplied = take_argument(py, args, &kwargs, None, "block_size", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<usize>()?,
                    None => embed_defaults::MULTICOMBO_BLOCK_SIZE,
                },
            )
        };
        let (write_mode_explicit, write_mode): (bool, String) = {
            let supplied = take_argument(py, args, &kwargs, None, "write_mode", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<String>()?,
                    None => "error-if-exists".to_string(),
                },
            )
        };
        let (run_id_explicit, run_id): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "run_id", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (description_explicit, description): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "description", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (tags_explicit, tags): (bool, Option<Vec<String>>) = {
            let supplied = take_argument(py, args, &kwargs, None, "tags", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) if !value.is_none() => {
                        Some(value.extract::<Vec<String>>()?)
                    }
                    _ => None,
                },
            )
        };
        let (threads_explicit, threads): (bool, Option<usize>) = {
            let supplied = take_argument(py, args, &kwargs, None, "threads", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<usize>>()?,
                    None => None,
                },
            )
        };
        let (log_explicit, log): (bool, Option<String>) = {
            let supplied = take_argument(py, args, &kwargs, None, "log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<Option<String>>()?,
                    None => None,
                },
            )
        };
        let (no_log_explicit, no_log): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "no_log", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let (quiet_explicit, quiet): (bool, bool) = {
            let supplied = take_argument(py, args, &kwargs, None, "quiet", &[])?;
            (
                supplied.is_some(),
                match supplied {
                    Some(value) => value.extract::<bool>()?,
                    None => false,
                },
            )
        };
        let supplied_provenance = take_argument(
            py,
            args,
            &kwargs,
            None,
            "input_provenance",
            &[],
        )?;
        if !kwargs.is_empty() {
            return Err(unexpected_keywords(&kwargs));
        }
        missing_policy
            .parse::<empiroar::experimental::multicombo::MissingPolicy>()
            .map_err(|error| PyValueError::new_err(format!("missing_policy: {error}")))?;
        write_mode
            .parse::<empiroar::storage::WriteMode>()
            .map_err(|error| PyValueError::new_err(format!("write_mode: {error}")))?;
        let input_provenance = crate::input_ref::merge_supplied_provenance(
            "MulticomboConfig",
            input_refs,
            supplied_provenance.as_ref(),
            &[("input", Some(input.as_str()), &["RoarDataset"])],
        )?;
        let explicit = record_explicit(
            &[
                "input",
                "combos",
                "output",
                "missing_policy",
                "no_allele_swap_remap",
                "block_size",
                "write_mode",
                "run_id",
                "description",
                "tags",
                "threads",
                "log",
                "no_log",
                "quiet",
            ],
            &[
                input_explicit,
                combos_explicit,
                output_explicit,
                missing_policy_explicit,
                no_allele_swap_remap_explicit,
                block_size_explicit,
                write_mode_explicit,
                run_id_explicit,
                description_explicit,
                tags_explicit,
                threads_explicit,
                log_explicit,
                no_log_explicit,
                quiet_explicit,
            ],
        );
        Ok(Self {
            input,
            combos,
            output,
            missing_policy,
            no_allele_swap_remap,
            block_size,
            write_mode,
            run_id,
            description,
            tags,
            threads,
            log,
            no_log,
            quiet,
            explicit,
            input_provenance,
        })
    }
    fn to_cli_tokens(&self) -> PyResult<Vec<String>> {
        self.into_args()?
            .to_argv_tokens(self.threads, self.log_flags())
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
    fn to_cli_str(&self) -> PyResult<String> {
        Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?))
    }
    /// Upstream references are copied so callers cannot mutate config lineage.
    ///
    /// Args:
    ///     py: interpreter context used to allocate the fresh nested dict.
    #[getter]
    fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::input_ref::provenance_to_py(py, &self.input_provenance)
    }
    /// Every field keyed by its constructor parameter name, defaults included.
    /// Values are what the getters return, except genotype-compression
    /// fields, which project as their canonical lowercase string spelling
    /// so the dict stays JSON-compatible. No further conversion happens,
    /// and the dict feeds straight back in:
    /// `type(config)(**config.to_dict())`.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("input", self.input.clone())?;
        dict.set_item("combos", self.combos.clone())?;
        dict.set_item("output", self.output.clone())?;
        dict.set_item("missing_policy", self.missing_policy.clone())?;
        dict.set_item("no_allele_swap_remap", self.no_allele_swap_remap)?;
        dict.set_item("block_size", self.block_size)?;
        dict.set_item("write_mode", self.write_mode.clone())?;
        dict.set_item("run_id", self.run_id.clone())?;
        dict.set_item("description", self.description.clone())?;
        dict.set_item("tags", self.tags.clone())?;
        dict.set_item("threads", self.threads)?;
        dict.set_item("log", self.log.clone())?;
        dict.set_item("no_log", self.no_log)?;
        dict.set_item("quiet", self.quiet)?;
        dict.set_item(
            "input_provenance",
            crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
        )?;
        Ok(dict)
    }
    /// Pickle support. The class is immutable with a getter per field, so the
    /// constructor arguments are the whole state; `__getstate__` returning `None`
    /// keeps CPython from attempting (and refusing) a default state extraction.
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args: Vec<Py<PyAny>> = vec![
            self.input.clone().into_py_any(py) ?, self.combos.clone().into_py_any(py) ?,
            self.output.clone().into_py_any(py) ?,
        ];
        let args = PyTuple::new(py, args)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("missing_policy", self.missing_policy.clone())?;
        kwargs.set_item("no_allele_swap_remap", self.no_allele_swap_remap)?;
        kwargs.set_item("block_size", self.block_size)?;
        kwargs.set_item("write_mode", self.write_mode.clone())?;
        kwargs.set_item("run_id", self.run_id.clone())?;
        kwargs.set_item("description", self.description.clone())?;
        kwargs.set_item("tags", self.tags.clone())?;
        kwargs.set_item("threads", self.threads)?;
        kwargs.set_item("log", self.log.clone())?;
        kwargs.set_item("no_log", self.no_log)?;
        kwargs.set_item("quiet", self.quiet)?;
        kwargs
            .set_item(
                "input_provenance",
                crate::input_ref::provenance_to_py(py, &self.input_provenance)?,
            )?;
        Ok((args, kwargs))
    }
    /// `None` keeps CPython from extracting field state itself. The
    /// occurrence set cannot travel in `__getnewargs_ex__`: that path
    /// re-supplies every field and would mark omitted keywords explicit.
    /// It travels as the third element of `__reduce_ex__` instead.
    fn __getstate__(&self) {}
    /// Canonical names the caller passed. A keyword equal to the default
    /// counts; an omitted keyword does not. Globals and annotation fields
    /// are not parameters.
    pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {
        self.explicit.clone()
    }
    /// The resolved parameter report. Logging flags do not change it.
    /// The list matches the sidecar ``parameter_resolution`` array.
    pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut args = self.into_args()?;
        args.occurrences = self.explicit.clone();
        args.threads_explicit = self.threads.is_some();
        args.from_python = true;
        let snapshot = crate::settings::resolve_run_process_settings(
            self.threads,
            &self.embed_log_flags(),
        )?;
        let report = empiroar::cli::multicombo_parameter_report(
                &args,
                &snapshot.runtime.threads,
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(
                error.to_string(),
            ))?;
        Ok(
            crate::metadata_records::json_array_to_py(py, &report.to_json())?
                .into_bound(py),
        )
    }
    fn __reduce_ex__<'py>(
        slf: &Bound<'py, Self>,
        protocol: i32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = protocol;
        let py = slf.py();
        let copyreg = py.import("copyreg")?;
        let reconstructor = copyreg.getattr("__newobj_ex__")?;
        let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
        let newargs = PyTuple::new(
            py,
            [slf.get_type().into_any(), args.into_any(), kwargs.into_any()],
        )?;
        let state = slf.borrow().explicit.clone().into_py_any(py)?;
        PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
    }
    fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {
        self.explicit = state;
    }
    /// The tool descriptor for this config class: its unique name,
    /// this class, and the output path it validates. The one sanctioned
    /// way to reach the tool surface — `Config.tool()` — so users
    /// interact with config classes, never descriptors.
    ///
    /// Args:
    ///     _cls: the class (or subclass) the classmethod was called on;
    ///         the descriptor is bound to the generated config class
    ///         either way.
    #[classmethod]
    fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {
        crate::tool::Tool::from_kind(ToolKind::Multicombo)
    }
    /// Runs this config in process through its tool.
    ///
    /// Returns:
    ///     The frozen `RunHandle` for the run.
    fn run<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<crate::tool::RunHandle> {
        crate::tool::Tool::from_kind(ToolKind::Multicombo).run(py, slf.as_any())
    }
}
#[cfg(feature = "experimental")]
impl MulticomboConfig {
    fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {
        empiroar::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {
        empiroar::cli::EmbedLogFlags {
            log: self.log.clone(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
    pub fn into_args(&self) -> PyResult<empiroar::cli::MulticomboArgs> {
        Ok(empiroar::cli::MulticomboArgs {
            input: self.input.clone(),
            combos: self.combos.clone(),
            output: self.output.clone(),
            missing_policy: self
                .missing_policy
                .parse::<empiroar::experimental::multicombo::MissingPolicy>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            no_allele_swap_remap: self.no_allele_swap_remap.clone(),
            block_size: self.block_size.clone(),
            write_mode: self
                .write_mode
                .parse::<empiroar::storage::WriteMode>()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
            annotations: empiroar::cli::args::RunAnnotationArgs {
                run_id: self.run_id.clone(),
                description: self.description.clone(),
                tags: self.tags.as_ref().map(|values| values.join(",")),
            },
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        })
    }
}
/// One tool identity per generated config class: the closed set of
/// empiroar CLI tools, generated from the same table as the configs.
/// The `Tool` descriptor wraps a `ToolKind` as its whole state, and
/// exhaustive `match`es over it (the descriptor's typed extraction, and
/// the run dispatch to come) make a missing tool a compile error rather
/// than a runtime surprise.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ToolKind {
    Gwas,
    Wgr,
    Meta,
    Pca,
    PcaProject,
    Grm,
    King,
    Convert,
    VariantQc,
    VariantFilter,
    #[cfg(feature = "experimental")]
    Sample,
    #[cfg(feature = "experimental")]
    Burden,
    SampleQc,
    Ld,
    LdPrune,
    LdClump,
    PhenoAssoc,
    #[cfg(feature = "experimental")]
    Mr,
    #[cfg(feature = "experimental")]
    GwasFilter,
    #[cfg(feature = "experimental")]
    HailFilter,
    #[cfg(feature = "experimental")]
    FinemapSusiex,
    #[cfg(feature = "experimental")]
    Multicombo,
}
impl ToolKind {
    /// The tool's unique name: the clap token of its subcommand. The
    /// nested experimental MR group is named by its leaf token
    /// (`"mr"`), matching the persisted tool name.
    pub fn name(&self) -> &'static str {
        match self {
            ToolKind::Gwas => "gwas",
            ToolKind::Wgr => "wgr",
            ToolKind::Meta => "meta",
            ToolKind::Pca => "pca",
            ToolKind::PcaProject => "pca-project",
            ToolKind::Grm => "grm",
            ToolKind::King => "king",
            ToolKind::Convert => "convert",
            ToolKind::VariantQc => "variant-qc",
            ToolKind::VariantFilter => "variant-filter",
            #[cfg(feature = "experimental")]
            ToolKind::Sample => "sample",
            #[cfg(feature = "experimental")]
            ToolKind::Burden => "burden",
            ToolKind::SampleQc => "sample-qc",
            ToolKind::Ld => "ld",
            ToolKind::LdPrune => "ld-prune",
            ToolKind::LdClump => "ld-clump",
            ToolKind::PhenoAssoc => "pheno-assoc",
            #[cfg(feature = "experimental")]
            ToolKind::Mr => "mr",
            #[cfg(feature = "experimental")]
            ToolKind::GwasFilter => "gwas-filter",
            #[cfg(feature = "experimental")]
            ToolKind::HailFilter => "hail-filter",
            #[cfg(feature = "experimental")]
            ToolKind::FinemapSusiex => "finemap-susiex",
            #[cfg(feature = "experimental")]
            ToolKind::Multicombo => "multicombo",
        }
    }
    /// The generated config class that drives this tool. Returned as
    /// the live Python type object, so descriptor identity checks
    /// compare by `is` against `type(config)`.
    pub fn config_type<'py>(&self, py: Python<'py>) -> Bound<'py, PyType> {
        match self {
            ToolKind::Gwas => py.get_type::<GwasConfig>(),
            ToolKind::Wgr => py.get_type::<WgrConfig>(),
            ToolKind::Meta => py.get_type::<MetaConfig>(),
            ToolKind::Pca => py.get_type::<PcaConfig>(),
            ToolKind::PcaProject => py.get_type::<ProjectionConfig>(),
            ToolKind::Grm => py.get_type::<GrmConfig>(),
            ToolKind::King => py.get_type::<KingConfig>(),
            ToolKind::Convert => py.get_type::<ConvertConfig>(),
            ToolKind::VariantQc => py.get_type::<VariantQcConfig>(),
            ToolKind::VariantFilter => py.get_type::<VariantFilterConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::Sample => py.get_type::<SampleConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::Burden => py.get_type::<BurdenConfig>(),
            ToolKind::SampleQc => py.get_type::<SampleQcConfig>(),
            ToolKind::Ld => py.get_type::<LdConfig>(),
            ToolKind::LdPrune => py.get_type::<LdPruneConfig>(),
            ToolKind::LdClump => py.get_type::<LdClumpConfig>(),
            ToolKind::PhenoAssoc => py.get_type::<PhenoAssocConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::Mr => py.get_type::<MrConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::GwasFilter => py.get_type::<GwasFilterConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::HailFilter => py.get_type::<HailFilterConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::FinemapSusiex => py.get_type::<FinemapSusiexConfig>(),
            #[cfg(feature = "experimental")]
            ToolKind::Multicombo => py.get_type::<MulticomboConfig>(),
        }
    }
}
/// Every tool name a persisted run may record, for `tool_by_name`'s
/// unknown-name error: a reopened run names a tool this build has
/// never heard of, and the message must say what was expected.
fn known_tool_names() -> &'static [&'static str] {
    &[
        "gwas",
        "wgr",
        "meta",
        "pca",
        "pca-project",
        "grm",
        "king",
        "convert",
        "variant-qc",
        "variant-filter",
        #[cfg(feature = "experimental")]
        "sample",
        #[cfg(feature = "experimental")]
        "burden",
        "sample-qc",
        "ld",
        "ld-prune",
        "ld-clump",
        "pheno-assoc",
        #[cfg(feature = "experimental")]
        "mr",
        #[cfg(feature = "experimental")]
        "gwas-filter",
        #[cfg(feature = "experimental")]
        "hail-filter",
        #[cfg(feature = "experimental")]
        "finemap-susiex",
        #[cfg(feature = "experimental")]
        "multicombo",
    ]
}
/// Looks up a tool by its unique name — the path persisted run state
/// takes to reopen its tool. Unknown names fail closed with a
/// `ValueError` that lists the known names; there is no dynamic
/// dispatch.
///
/// Args:
///     name: a tool name as recorded by a run (the clap token of the
///         tool's subcommand, e.g. `"gwas"` or `"pca-project"`).
///
/// Returns:
///     The `Tool` descriptor for that name.
///
/// Raises:
///     ValueError: If `name` is not a known tool name.
#[pyfunction]
pub fn tool_by_name(name: &str) -> PyResult<crate::tool::Tool> {
    match name {
        "gwas" => Ok(crate::tool::Tool::from_kind(ToolKind::Gwas)),
        "wgr" => Ok(crate::tool::Tool::from_kind(ToolKind::Wgr)),
        "meta" => Ok(crate::tool::Tool::from_kind(ToolKind::Meta)),
        "pca" => Ok(crate::tool::Tool::from_kind(ToolKind::Pca)),
        "pca-project" => Ok(crate::tool::Tool::from_kind(ToolKind::PcaProject)),
        "grm" => Ok(crate::tool::Tool::from_kind(ToolKind::Grm)),
        "king" => Ok(crate::tool::Tool::from_kind(ToolKind::King)),
        "convert" => Ok(crate::tool::Tool::from_kind(ToolKind::Convert)),
        "variant-qc" => Ok(crate::tool::Tool::from_kind(ToolKind::VariantQc)),
        "variant-filter" => Ok(crate::tool::Tool::from_kind(ToolKind::VariantFilter)),
        #[cfg(feature = "experimental")]
        "sample" => Ok(crate::tool::Tool::from_kind(ToolKind::Sample)),
        #[cfg(feature = "experimental")]
        "burden" => Ok(crate::tool::Tool::from_kind(ToolKind::Burden)),
        "sample-qc" => Ok(crate::tool::Tool::from_kind(ToolKind::SampleQc)),
        "ld" => Ok(crate::tool::Tool::from_kind(ToolKind::Ld)),
        "ld-prune" => Ok(crate::tool::Tool::from_kind(ToolKind::LdPrune)),
        "ld-clump" => Ok(crate::tool::Tool::from_kind(ToolKind::LdClump)),
        "pheno-assoc" => Ok(crate::tool::Tool::from_kind(ToolKind::PhenoAssoc)),
        #[cfg(feature = "experimental")]
        "mr" => Ok(crate::tool::Tool::from_kind(ToolKind::Mr)),
        #[cfg(feature = "experimental")]
        "gwas-filter" => Ok(crate::tool::Tool::from_kind(ToolKind::GwasFilter)),
        #[cfg(feature = "experimental")]
        "hail-filter" => Ok(crate::tool::Tool::from_kind(ToolKind::HailFilter)),
        #[cfg(feature = "experimental")]
        "finemap-susiex" => Ok(crate::tool::Tool::from_kind(ToolKind::FinemapSusiex)),
        #[cfg(feature = "experimental")]
        "multicombo" => Ok(crate::tool::Tool::from_kind(ToolKind::Multicombo)),
        _ => {
            Err(
                PyValueError::new_err(
                    format!(
                        "unknown empiroar tool name {name:?}; expected one of {}",
                        known_tool_names().join(", ")
                    ),
                ),
            )
        }
    }
}
#[cfg(test)]
pub mod test_conversions {
    use super::*;
    pub fn gwas_args_from_config(
        config: &GwasConfig,
    ) -> PyResult<empiroar::cli::GwasArgs> {
        config.into_args()
    }
    pub fn wgr_args_from_config(config: &WgrConfig) -> PyResult<empiroar::cli::WgrArgs> {
        config.into_args()
    }
    pub fn meta_args_from_config(
        config: &MetaConfig,
    ) -> PyResult<empiroar::cli::MetaArgs> {
        config.into_args()
    }
    pub fn pca_args_from_config(config: &PcaConfig) -> PyResult<empiroar::cli::PcaArgs> {
        config.into_args()
    }
    pub fn project_args_from_config(
        config: &ProjectionConfig,
    ) -> PyResult<empiroar::cli::ProjectArgs> {
        config.into_args()
    }
    pub fn grm_args_from_config(config: &GrmConfig) -> PyResult<empiroar::cli::GrmArgs> {
        config.into_args()
    }
    pub fn king_args_from_config(
        config: &KingConfig,
    ) -> PyResult<empiroar::cli::KingArgs> {
        config.into_args()
    }
    pub fn convert_args_from_config(
        config: &ConvertConfig,
    ) -> PyResult<empiroar::cli::ConvertArgs> {
        config.into_args()
    }
    pub fn variant_qc_args_from_config(
        config: &VariantQcConfig,
    ) -> PyResult<empiroar::cli::VariantQcArgs> {
        config.into_args()
    }
    pub fn variant_filter_args_from_config(
        config: &VariantFilterConfig,
    ) -> PyResult<empiroar::cli::VariantFilterArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn sample_args_from_config(
        config: &SampleConfig,
    ) -> PyResult<empiroar::cli::SampleArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn burden_args_from_config(
        config: &BurdenConfig,
    ) -> PyResult<empiroar::cli::BurdenArgs> {
        config.into_args()
    }
    pub fn sample_qc_args_from_config(
        config: &SampleQcConfig,
    ) -> PyResult<empiroar::cli::SampleQcArgs> {
        config.into_args()
    }
    pub fn ld_args_from_config(config: &LdConfig) -> PyResult<empiroar::cli::LdArgs> {
        config.into_args()
    }
    pub fn ld_prune_args_from_config(
        config: &LdPruneConfig,
    ) -> PyResult<empiroar::cli::LdPruneArgs> {
        config.into_args()
    }
    pub fn ld_clump_args_from_config(
        config: &LdClumpConfig,
    ) -> PyResult<empiroar::cli::LdClumpArgs> {
        config.into_args()
    }
    pub fn pheno_assoc_args_from_config(
        config: &PhenoAssocConfig,
    ) -> PyResult<empiroar::cli::PhenoAssocArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn mr_args_from_config(config: &MrConfig) -> PyResult<empiroar::cli::MrArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn gwas_filter_args_from_config(
        config: &GwasFilterConfig,
    ) -> PyResult<empiroar::cli::GwasFilterArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn hail_filter_args_from_config(
        config: &HailFilterConfig,
    ) -> PyResult<empiroar::cli::HailFilterArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn finemap_susiex_args_from_config(
        config: &FinemapSusiexConfig,
    ) -> PyResult<empiroar::cli::FinemapSusiexArgs> {
        config.into_args()
    }
    #[cfg(feature = "experimental")]
    pub fn multicombo_args_from_config(
        config: &MulticomboConfig,
    ) -> PyResult<empiroar::cli::MulticomboArgs> {
        config.into_args()
    }
}
#[cfg(test)]
mod enum_spellings {
    use super::ValueEnum;
    fn assert_value_enum_spellings<T: ValueEnum>(listed: &[&str]) {
        let canonical = T::value_variants()
            .iter()
            .filter_map(|variant| variant.to_possible_value())
            .map(|value| value.get_name().to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            listed, canonical.as_slice(), "codegen spellings drifted from ValueEnum"
        );
    }
    #[allow(dead_code)]
    fn assert_spellings_are_all<T>(listed: &[&str], all: &[T])
    where
        T: std::str::FromStr + std::fmt::Display,
        T::Err: std::fmt::Debug,
    {
        let canonical = all.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(listed, canonical.as_slice(), "codegen spellings drifted from ALL");
        for spelling in listed {
            let parsed = spelling.parse::<T>().expect("a listed spelling parses");
            assert_eq!(parsed.to_string(), * spelling);
        }
    }
    #[test]
    fn gwas_binary_correction_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::cli::args::BinaryCorrection,
        >(&["firth", "spa", "none"]);
    }
    #[test]
    fn gwas_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn wgr_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn meta_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn pca_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn project_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn grm_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn king_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn convert_to_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::cli::args::OutputFormat,
        >(&["roar", "plink", "vcf", "bgen", "pgen", "tsv"]);
    }
    #[test]
    fn convert_from_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::cli::args::InputFormat,
        >(&["plink", "roar", "vcf", "bgen", "pgen", "trees"]);
    }
    #[test]
    fn convert_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn convert_vcf_multiallelic_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::vcf::MultiallelicPolicy,
        >(&["split", "first-alt-only", "error"]);
    }
    #[test]
    fn variant_qc_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn variant_filter_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn sample_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn burden_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn sample_qc_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn ld_metrics_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::ld::parquet_ld::LdMetrics,
        >(&["r2", "r2,dprime"]);
    }
    #[test]
    fn ld_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn ld_prune_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn ld_clump_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[test]
    fn pheno_assoc_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn mr_decline_recording_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::experimental::causal_inference::DeclineRecording,
        >(
            &["counts", "per-pair"],
            &empiroar::experimental::causal_inference::DeclineRecording::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn mr_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn gwas_filter_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn hail_filter_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn finemap_susiex_zscore_source_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::cli::args::SusiexZScoreSource,
        >(&["beta-se", "signed-p"]);
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn finemap_susiex_sample_size_spellings_match_clap() {
        assert_value_enum_spellings::<
            empiroar::cli::args::SusiexSampleSize,
        >(&["max", "effective"]);
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn finemap_susiex_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn multicombo_missing_policy_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::experimental::multicombo::MissingPolicy,
        >(
            &["null-if-ambiguous", "default-if-any-missing"],
            &empiroar::experimental::multicombo::MissingPolicy::ALL,
        );
    }
    #[cfg(feature = "experimental")]
    #[test]
    fn multicombo_write_mode_spellings_are_all() {
        assert_spellings_are_all::<
            empiroar::storage::WriteMode,
        >(
            &["error-if-exists", "overwrite", "append-skip-existing"],
            &empiroar::storage::WriteMode::ALL,
        );
    }
}
