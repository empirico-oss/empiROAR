use clap::{Args, Command, Parser};
#[cfg(feature = "experimental")]
use empiroar::cli::{
    BurdenArgs, FinemapSusiexArgs, GwasFilterArgs, HailFilterArgs, MrArgs, MulticomboArgs,
    SampleArgs,
};
use empiroar::cli::{
    ConvertArgs, GrmArgs, GwasArgs, KingArgs, LdArgs, LdClumpArgs, LdPruneArgs, MetaArgs, PcaArgs,
    PhenoAssocArgs, ProjectArgs, SampleQcArgs, VariantFilterArgs, VariantQcArgs, WgrArgs,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "experimental")]
use crate::bridge::{
    burden_args_from_config, finemap_susiex_args_from_config, gwas_filter_args_from_config,
    hail_filter_args_from_config, mr_args_from_config, multicombo_args_from_config,
    sample_args_from_config,
};
use crate::bridge::{
    convert_args_from_config, grm_args_from_config, gwas_args_from_config, king_args_from_config,
    ld_args_from_config, ld_clump_args_from_config, ld_prune_args_from_config,
    meta_args_from_config, pca_args_from_config, pheno_assoc_args_from_config,
    project_args_from_config, sample_qc_args_from_config, variant_filter_args_from_config,
    variant_qc_args_from_config, wgr_args_from_config,
};
#[cfg(feature = "experimental")]
use crate::config::{
    BurdenConfig, FinemapSusiexConfig, GwasFilterConfig, HailFilterConfig, MrConfig,
    MulticomboConfig, SampleConfig,
};
use crate::config::{
    ConvertConfig, GrmConfig, GwasConditionalConfig, GwasConditionalLociConfig, GwasConfig,
    KingConfig, LdClumpConfig, LdConfig, LdPruneConfig, MetaConfig, PcaConfig, PhenoAssocConfig,
    ProjectionConfig, SampleQcConfig, VariantFilterConfig, VariantQcConfig, WgrConfig,
};
use crate::resolve_run_id_on_config;

macro_rules! parser {
    ($name:ident, $args:ty) => {
        #[derive(Parser)]
        struct $name {
            #[command(flatten)]
            args: $args,
        }
    };
}

#[cfg(feature = "experimental")]
parser!(BurdenParser, BurdenArgs);
parser!(ConvertParser, ConvertArgs);
parser!(GrmParser, GrmArgs);
parser!(KingParser, KingArgs);
parser!(GwasParser, GwasArgs);
parser!(LdParser, LdArgs);
parser!(LdClumpParser, LdClumpArgs);
parser!(LdPruneParser, LdPruneArgs);
parser!(MetaParser, MetaArgs);
parser!(PcaParser, PcaArgs);
parser!(PhenoAssocParser, PhenoAssocArgs);
#[cfg(feature = "experimental")]
parser!(MrParser, MrArgs);
#[cfg(feature = "experimental")]
parser!(GwasFilterParser, GwasFilterArgs);
#[cfg(feature = "experimental")]
parser!(HailFilterParser, HailFilterArgs);
#[cfg(feature = "experimental")]
parser!(FinemapSusiexParser, FinemapSusiexArgs);
#[cfg(feature = "experimental")]
parser!(MulticomboParser, MulticomboArgs);
parser!(ProjectParser, ProjectArgs);
#[cfg(feature = "experimental")]
parser!(SampleParser, SampleArgs);
parser!(SampleQcParser, SampleQcArgs);
parser!(VariantFilterParser, VariantFilterArgs);
parser!(VariantQcParser, VariantQcArgs);
parser!(WgrParser, WgrArgs);

const REQUIRED_FIELDS: &[(&str, &str, &str)] = &[
    (
        "gwas",
        "genetic_data",
        "GwasConfig.genetic_data_path is required",
    ),
    (
        "gwas",
        "phenotype_data",
        "GwasConfig.phenotype_data_path is required",
    ),
    ("gwas", "output", "GwasConfig.output_path is required"),
    (
        "wgr",
        "genetic_data",
        "WgrConfig.genetic_data_path is required",
    ),
    (
        "wgr",
        "phenotype_data",
        "WgrConfig.phenotype_data_path is required",
    ),
    (
        "wgr",
        "covariate_data",
        "WgrConfig.covariate_data_path is required",
    ),
    ("wgr", "output", "WgrConfig.output_path is required"),
    (
        "wgr",
        "phenotypes",
        "WgrConfig requires phenotypes or phenotype_list_file",
    ),
    ("meta", "gwas_output", "MetaConfig.gwas_output is required"),
    ("meta", "output", "MetaConfig.output_path is required"),
    (
        "pca",
        "genetic_data",
        "PcaConfig.genetic_data_path is required",
    ),
    ("pca", "output", "PcaConfig.output_path is required"),
    (
        "project",
        "genetic_data",
        "ProjectionConfig.genetic_data_path is required",
    ),
    (
        "project",
        "loadings",
        "ProjectionConfig.loadings_path is required",
    ),
    (
        "project",
        "output",
        "ProjectionConfig.output_path is required",
    ),
    (
        "grm",
        "genetic_data",
        "GrmConfig.genetic_data_path is required",
    ),
    ("grm", "output", "GrmConfig.output_path is required"),
    (
        "king",
        "genetic_data",
        "KingConfig.genetic_data_path is required",
    ),
    ("king", "output", "KingConfig.output_path is required"),
    ("convert", "output", "ConvertConfig.output_path is required"),
    (
        "variant-filter",
        "input",
        "VariantFilterConfig.input_path is required",
    ),
    (
        "variant-filter",
        "output",
        "VariantFilterConfig.output_path is required",
    ),
    (
        "variant-qc",
        "genetic_data",
        "VariantQcConfig.genetic_data is required",
    ),
    ("variant-qc", "output", "VariantQcConfig.output is required"),
    ("sample", "input", "SampleConfig.input is required"),
    ("sample", "output", "SampleConfig.output is required"),
    ("burden", "input", "BurdenConfig.dataset_path is required"),
    ("burden", "burdens", "BurdenConfig.burden_path is required"),
    ("burden", "output", "BurdenConfig.output_path is required"),
    (
        "sample-qc",
        "genetic_data",
        "SampleQcConfig.genetic_data_path is required",
    ),
    (
        "sample-qc",
        "output",
        "SampleQcConfig.output_path is required",
    ),
    (
        "ld",
        "genetic_data",
        "LdConfig.genetic_data_path is required",
    ),
    ("ld", "output", "LdConfig.output_path is required"),
    ("ld", "r2", "LdConfig requires an explicit LD emit gate"),
    (
        "ld-prune",
        "genetic_data",
        "LdPruneConfig.genetic_data_path is required",
    ),
    (
        "ld-prune",
        "output",
        "LdPruneConfig.output_path is required",
    ),
    (
        "ld-clump",
        "genetic_data",
        "LdClumpConfig.genetic_data_path is required",
    ),
    (
        "ld-clump",
        "output",
        "LdClumpConfig.output_path is required",
    ),
    (
        "ld-clump",
        "gwas_results",
        "LdClumpConfig requires exactly one p-value source",
    ),
    (
        "pheno-assoc",
        "predictor_data",
        "PhenoAssocConfig.predictor_data_path is required",
    ),
    (
        "pheno-assoc",
        "response_data",
        "PhenoAssocConfig.response_data_path is required",
    ),
    (
        "pheno-assoc",
        "output",
        "PhenoAssocConfig.output_path is required",
    ),
    ("mr", "gwas_results", "MrConfig.gwas_results is required"),
    ("mr", "output", "MrConfig.output is required"),
    (
        "gwas-filter",
        "gwas_results",
        "GwasFilterConfig.gwas_results is required",
    ),
    (
        "gwas-filter",
        "output",
        "GwasFilterConfig.output is required",
    ),
    (
        "gwas-filter",
        "p_threshold",
        "GwasFilterConfig.p_threshold is required",
    ),
    (
        "hail-filter",
        "hail_tables",
        "HailFilterConfig.hail_tables is required",
    ),
    (
        "hail-filter",
        "output",
        "HailFilterConfig.output is required",
    ),
    (
        "hail-filter",
        "p_threshold",
        "HailFilterConfig.p_threshold is required",
    ),
    (
        "finemap-susiex",
        "gwas_output",
        "FinemapSusiexConfig.gwas_output is required",
    ),
    (
        "finemap-susiex",
        "phenotype",
        "FinemapSusiexConfig.phenotype is required",
    ),
    (
        "finemap-susiex",
        "genetic_data",
        "FinemapSusiexConfig.genetic_data is required",
    ),
    (
        "finemap-susiex",
        "output",
        "FinemapSusiexConfig.output is required",
    ),
    ("multicombo", "input", "MulticomboConfig.input is required"),
    (
        "multicombo",
        "combos",
        "MulticomboConfig.combos is required",
    ),
    (
        "multicombo",
        "output",
        "MulticomboConfig.output is required",
    ),
];

const INTENTIONALLY_UNEXPOSED: &[(&str, &str)] = &[
    (
        "--num-compaction-workers",
        "GwasConfig exposes meta_compaction_workers instead",
    ),
    ("--no-gram-free", "the inverse alias of PcaConfig.gram_free"),
    (
        "--predictor-list",
        "PhenoAssocConfig exposes predictors, not a list-file alternative",
    ),
    (
        "--response-list",
        "PhenoAssocConfig exposes responses, not a list-file alternative",
    ),
    (
        "--resource-profile",
        "LdPruneConfig has no profiling controls",
    ),
    (
        "--resource-profile-interval",
        "LdPruneConfig has no profiling controls",
    ),
    (
        "--resource-profile-output-timeseries",
        "LdPruneConfig has no profiling controls",
    ),
];

const DEFAULT_COMPARISON_EXCLUSIONS: &[(&str, &str, &str)] = &[ (
    "wgr",
    "gram_strategy",
    "WgrConfig materializes the engine's independent default while bare clap leaves the optional flag unset",
) ];

fn config_module(py: Python<'_>) -> Bound<'_, PyModule> {
    let module = PyModule::new(py, "config_alignment").expect("module creation must succeed");
    crate::_empiroar(&module).expect("config classes must register");
    module
}

fn debug_fields(value: &impl std::fmt::Debug) -> BTreeMap<String, String> {
    let debug = format!("{value:?}");
    let fields = debug
        .strip_prefix(debug.split_once(" {").expect("struct debug output").0)
        .and_then(|fields| fields.strip_prefix(" {"))
        .and_then(|fields| fields.strip_suffix(" }"))
        .expect("struct debug fields");
    let mut values = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    let mut quoted = false;
    let mut escaped = false;
    for (index, character) in fields.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                quoted = false;
            }
        } else {
            match character {
                '"' => quoted = true,
                '[' | '(' | '{' => depth += 1,
                ']' | ')' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    values.push(&fields[start..index]);
                    start = index + 1;
                }
                _ => {}
            }
        }
    }
    values.push(&fields[start..]);
    values
        .into_iter()
        .map(str::trim)
        .filter_map(|field| field.split_once(": "))
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect()
}

fn assert_default_parity(
    command: &str,
    bridge: &impl std::fmt::Debug,
    clap: &impl std::fmt::Debug,
) {
    let bridge = debug_fields(bridge);
    let clap = debug_fields(clap);
    let excluded = REQUIRED_FIELDS
        .iter()
        .filter(|(pair, _, _)| *pair == command)
        .map(|(_, field, _)| (*field).to_string())
        .chain(
            DEFAULT_COMPARISON_EXCLUSIONS
                .iter()
                .filter(|(pair, _, _)| *pair == command)
                .map(|(_, field, _)| (*field).to_string()),
        )
        .collect::<BTreeSet<_>>();

    assert_eq!(
        bridge.keys().collect::<BTreeSet<_>>(),
        clap.keys().collect::<BTreeSet<_>>(),
        "{command} bridge and clap field sets differ: bridge={bridge:?}, clap={clap:?}"
    );
    for field in bridge.keys().filter(|field| !excluded.contains(*field)) {
        assert_eq!(
            bridge[field], clap[field],
            "{command} default drift for {field}: config/bridge={:?}, clap={:?}",
            bridge[field], clap[field],
        );
    }
}

fn visible_long_flags(command: Command) -> BTreeSet<String> {
    command
        .get_arguments()
        .filter(|arg| !arg.is_hide_set())
        .filter_map(|arg| arg.get_long().map(|long| format!("--{long}")))
        .collect()
}

fn flags(flags: &[&str]) -> BTreeSet<String> {
    flags.iter().map(|flag| (*flag).to_string()).collect()
}

fn report_entry<'py>(report: &Bound<'py, PyAny>, name: &str) -> Bound<'py, PyDict> {
    let entries: Vec<Bound<'_, PyDict>> = report.extract().expect("parameter_report list");
    entries
        .into_iter()
        .find(|entry| {
            entry
                .get_item("name")
                .unwrap()
                .expect("name")
                .extract::<String>()
                .unwrap()
                == name
        })
        .unwrap_or_else(|| panic!("report missing {name}"))
}

fn entry_string(entry: &Bound<'_, PyDict>, key: &str) -> String {
    entry
        .get_item(key)
        .unwrap()
        .unwrap_or_else(|| panic!("missing {key}"))
        .extract()
        .unwrap()
}

include!("config_alignment_tests/provenance.rs");
include!("config_alignment_tests/constructor_defaults.rs");
include!("config_alignment_tests/flag_coverage.rs");
include!("config_alignment_tests/non_default_values.rs");
include!("config_alignment_tests/report_and_pickle.rs");
