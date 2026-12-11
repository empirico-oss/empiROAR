//! PyO3 config projection: field kinds, Python types, and constructor rendering.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result};

use super::render_model::{
    ALIASES, ArgField, FlattenStep, Kind, aliases_for, parse_args_structs, parse_embed_defaults,
};
use super::{ReaderInput, TOOLS, ToolDescriptor, snake_case, tool_kind_variant};

fn is_option(ty: &str) -> bool {
    ty.starts_with("Option <")
}
fn is_vec(ty: &str) -> bool {
    ty.starts_with("Vec <")
}

pub(crate) fn config_type(field: &ArgField) -> String {
    match field.kind() {
        Kind::Direct => field.ty.clone(),
        Kind::Csv if is_option(&field.ty) => "Option<Vec<String>>".into(),
        Kind::Csv => "Vec<String>".into(),
        Kind::Map(value) => format!("Option<HashMap<String, {value}>>"),
        Kind::Enum(_, _) | Kind::FromStrEnum(..) => "String".into(),
        Kind::OptionalEnum(_) | Kind::OptionalFromStr(..) => "Option<String>".into(),
        Kind::Compression => "PyGenotypeColumnCompression".into(),
        Kind::IndexRegion => "Option<(u32, u32)>".into(),
    }
}

/// Whether a config field's type is `Copy`, so generated code can move it instead of
/// cloning. A conservative whitelist: an unlisted type just gets a clone, which is
/// always correct.
fn is_copy_config_type(ty: &str) -> bool {
    // Parsed clap types keep syn's spacing ("Option < u32 >"), generated ones do not.
    let ty = ty.replace(' ', "");
    let inner = ty
        .strip_prefix("Option<")
        .and_then(|rest| rest.strip_suffix('>'))
        .unwrap_or(&ty);
    matches!(
        inner,
        "bool"
            | "f64"
            | "i32"
            | "i64"
            | "u32"
            | "u64"
            | "usize"
            | "(u32,u32)"
            | "PyGenotypeColumnCompression"
    )
}

pub(crate) fn required(field: &ArgField) -> bool {
    field.default.is_none() && !is_option(&field.ty) && !is_vec(&field.ty) && field.ty != "bool"
}

pub(crate) fn rust_default(field: &ArgField) -> Option<String> {
    // `MrArgs::instrument_p_threshold` is `Option<f64>` and falls through to the generic
    // `None`: the flag has to be able to say "unset", because `--instrument-allowlist`
    // refuses an implicit threshold, and the engine applies its own default when the CLI
    // passes nothing. The binding does not keep a copy of that default.
    match field.kind() {
        Kind::Map(_) | Kind::IndexRegion | Kind::OptionalEnum(_) | Kind::OptionalFromStr(..) => {
            return Some("None".into());
        }
        Kind::Compression => return Some("PyGenotypeColumnCompression::Zstd".into()),
        Kind::Enum(_, spelling) | Kind::FromStrEnum(_, spelling, _) => {
            return Some(format!("\"{spelling}\".to_string()"));
        }
        Kind::Csv if field.default.is_none() => {
            return Some(
                if is_option(&field.ty) {
                    "None"
                } else {
                    "Vec::new()"
                }
                .into(),
            );
        }
        _ => {}
    }
    if let Some(default) = &field.default {
        if matches!(field.kind(), Kind::Csv) {
            return Some(format!(
                "({default}).split(',').map(str::to_string).collect()"
            ));
        }
        if field.ty == "String" {
            return Some(format!("({default}).to_string()"));
        }
        return Some(default.clone());
    }
    if is_option(&field.ty) {
        Some("None".into())
    } else if is_vec(&field.ty) {
        Some("Vec::new()".into())
    } else if field.ty == "bool" {
        Some("false".into())
    } else {
        None
    }
}

pub(crate) fn python_type(field: &ArgField) -> String {
    if !field.literals.is_empty() {
        let values = field
            .literals
            .iter()
            .map(|value| format!("{value:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let optional = if is_option(&field.ty) { " | None" } else { "" };
        return format!("Literal[{values}]{optional}");
    }
    match field.kind() {
        Kind::Csv if is_option(&field.ty) => "list[str] | None".into(),
        Kind::Csv => "list[str]".into(),
        Kind::Map(value) => format!(
            "dict[str, {}] | None",
            if value == "String" {
                "str"
            } else if value == "f64" {
                "float"
            } else {
                "int"
            }
        ),
        Kind::Enum(_, _) | Kind::FromStrEnum(..) => "str".into(),
        Kind::OptionalEnum(_) | Kind::OptionalFromStr(..) => "str | None".into(),
        Kind::Compression => {
            "GenotypeColumnCompression | Literal[\"zstd\", \"uncompressed\", \"snappy\"]".into()
        }
        Kind::IndexRegion => "tuple[int, int] | None".into(),
        Kind::Direct => rust_type_to_python(&field.ty),
    }
}

/// The type a generated constructor accepts for `field`. It differs from
/// [`python_type`], the stored attribute's type, in two cases: a field that
/// accepts reader inputs takes `str` or one of those readers and stores the
/// resolved path, and a [`Kind::OptionalFromStr`] field takes the inputs its
/// kind names and stores the type's canonical spelling.
pub(crate) fn constructor_parameter_type(tool: &ToolDescriptor, field: &ArgField) -> String {
    if let Kind::OptionalFromStr(_, accepted) = field.kind() {
        return format!("{accepted} | None");
    }
    let Some(input) = tool.inputs.iter().find(|input| input.field == field.name) else {
        return python_type(field);
    };
    let mut members = vec!["str"];
    members.extend(input.readers.iter().copied());
    if is_option(&field.ty) {
        members.push("None");
    }
    members.join(" | ")
}

fn rust_type_to_python(ty: &str) -> String {
    if ty == "String" {
        return "str".into();
    }
    if ty == "bool" {
        return "bool".into();
    }
    if matches!(ty, "f64" | "f32") {
        return "float".into();
    }
    // Every integer width, not just the ones a flag happens to use: an
    // unlisted one falls through to the `str` catch-all below and renders a stub
    // that contradicts its own default (`bits: str = 8`), which fails pyright
    // rather than the codegen that produced it.
    if matches!(
        ty,
        "usize" | "u64" | "u32" | "u16" | "u8" | "i64" | "i32" | "i16" | "i8"
    ) {
        return "int".into();
    }
    if let Some(inner) = ty
        .strip_prefix("Option < ")
        .and_then(|v| v.strip_suffix(" >"))
    {
        return format!("{} | None", rust_type_to_python(inner));
    }
    if let Some(inner) = ty.strip_prefix("Vec < ").and_then(|v| v.strip_suffix(" >")) {
        return format!("list[{}]", rust_type_to_python(inner));
    }
    "str".into()
}

fn extraction(
    config: &str,
    field: &ArgField,
    position: Option<usize>,
    reader_input: Option<&ReaderInput>,
) -> String {
    let name = &field.name;
    let aliases = aliases_for(config, name);
    let aliases = aliases
        .iter()
        .map(|a| format!("(\"{}\", \"{}\")", a.old, a.remove_in))
        .collect::<Vec<_>>()
        .join(", ");
    let call = format!(
        "take_argument(py, args, &kwargs, {}, \"{name}\", &[{aliases}])?",
        position.map_or("None".into(), |p| format!("Some({p})"))
    );
    let default = rust_default(field);
    let ty = config_type(field);
    // Presence is recorded beside the value. A positional, canonical keyword,
    // or deprecated alias is present even when the extracted value equals the
    // default or is explicit `None`.
    let bind = |body: String| {
        format!(
            "let ({name}_explicit, {name}): (bool, {ty}) = {{ let supplied = {call}; {body} }};"
        )
    };
    if let Some(input) = reader_input {
        let readers = input
            .readers
            .iter()
            .map(|reader| format!("{reader:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let resolve = |value: &str| {
            format!(
                "crate::input_ref::extract_input_path(&{value}, {config:?}, {name:?}, &[{readers}], &mut input_refs)?"
            )
        };
        return if is_option(&field.ty) {
            bind(format!(
                "(supplied.is_some(), match supplied {{ Some(value) if !value.is_none() => Some({}), _ => None }})",
                resolve("value")
            ))
        } else {
            let value = format!(
                "supplied.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(\"missing required argument '{name}'\"))?"
            );
            bind(format!("(supplied.is_some(), {})", resolve(&value)))
        };
    }
    match field.kind() {
        Kind::Compression => bind(format!(
            "(supplied.is_some(), match supplied {{ Some(value) => crate::genotype_compression::parse_genotype_compression(&value)?, None => {} }})",
            default.unwrap()
        )),
        Kind::OptionalFromStr(ty, _) => bind(format!(
            "(supplied.is_some(), match supplied {{ Some(value) if !value.is_none() => Some(canonical_from_str::<{ty}>(&value, \"{name}\")?), _ => None }})"
        )),
        _ if is_option(&ty.replace(' ', "")) || ty.starts_with("Option<") => {
            let inner = ty
                .strip_prefix("Option<")
                .and_then(|v| v.strip_suffix('>'))
                .unwrap_or("String");
            bind(format!(
                "(supplied.is_some(), match supplied {{ Some(value) if !value.is_none() => Some(value.extract::<{inner}>()?), _ => None }})"
            ))
        }
        _ => match default {
            Some(default) => bind(format!(
                "(supplied.is_some(), match supplied {{ Some(value) => value.extract::<{ty}>()?, None => {default} }})"
            )),
            None => bind(format!(
                "(supplied.is_some(), supplied.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(\"missing required argument '{name}'\"))?.extract::<{ty}>()?)"
            )),
        },
    }
}

fn validation(config: &str) -> &'static str {
    match config {
        "GwasConfig" => {
            "empiroar::cli::validate::parse_probability_open_0_1(&spa_pthresh.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?; empiroar::cli::validate::parse_firth_threshold(&firth_threshold.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?; empiroar::cli::validate::parse_named_non_negative_f64(&fet_max_emcc.to_string(), \"fet_max_emcc\").map_err(pyo3::exceptions::PyValueError::new_err)?; if meta_min_cohorts < 1 { return Err(pyo3::exceptions::PyValueError::new_err(\"meta min-cohorts must be at least 1\")); }"
        }
        "MetaConfig" => {
            "if min_cohorts < 1 { return Err(pyo3::exceptions::PyValueError::new_err(\"meta min-cohorts must be at least 1\")); }"
        }
        "WgrConfig" => {
            "empiroar::cli::validate::validate_wgr_phenotypes(phenotypes.as_deref().unwrap_or(&[]), phenotype_list.as_deref()).map_err(pyo3::exceptions::PyValueError::new_err)?; if low_mem && empiroar::storage::is_remote(&output) { return Err(pyo3::exceptions::PyValueError::new_err(\"--low-mem spill requires a local output directory\")); }"
        }
        "PcaConfig" => {
            "empiroar::cli::validate::validate_pca_k(k).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        "GrmConfig" => {
            "empiroar::cli::validate::parse_grm_output_formats(&output_formats).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        "SampleQcConfig" => {
            // Reject the separator in keys before rendering; otherwise the CLI
            // parser splits the key and interprets the rest as part of the path.
            r#"
            if let Some(id) = sample_set.as_ref().and_then(|sets| sets.keys().find(|id| id.contains('='))) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("sample_set ID {id:?} cannot contain '='")));
            }
            "#
        }
        "LdPruneConfig" => {
            "parse_value_enum::<empiroar::ld::ld_prune::PruneMode>(&prune_mode, \"prune_mode\")?; parse_value_enum::<empiroar::ld::ld_prune::DenseFastPath>(&dense_fast_path, \"dense_fast_path\")?; parse_value_enum::<empiroar::ld::ld_prune::R2BoundSkip>(&r2_bound_skip, \"r2_bound_skip\")?; parse_value_enum::<empiroar::ld::ld_prune::PackMode>(&ld_pack_mode, \"ld_pack_mode\")?; empiroar::cli::validate::validate_closed_unit(r2, \"r2\").map_err(pyo3::exceptions::PyValueError::new_err)?; empiroar::cli::validate::validate_window(window_kb, window_variants).map_err(pyo3::exceptions::PyValueError::new_err)?; empiroar::cli::validate::validate_include_samples_exclusive(include_samples.is_some(), sample_set_config.is_some(), sample_set.as_ref().is_some_and(|sets| !sets.is_empty())).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        "LdClumpConfig" => {
            "parse_value_enum::<empiroar::ld::ld_clump::ClumpMode>(&clump_mode, \"clump_mode\")?; parse_value_enum::<empiroar::ld::ld_prune::R2BoundSkip>(&r2_bound_skip, \"r2_bound_skip\")?; empiroar::ld::ld_clump::validate_clump_parameters(clump_p1, clump_p2, r2, clump_kb).map_err(pyo3::exceptions::PyValueError::new_err)?; { let present = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.is_empty()); empiroar::ld::ld_clump::validate_clump_pvalue_source(gwas_results.is_some(), assoc.is_some(), parquet_results.is_some(), present(&parquet_variant_id_field), present(&parquet_ref_field), present(&parquet_alt_field), present(&parquet_p_field), present(&parquet_chrom_field), present(&parquet_pos_field)).map_err(pyo3::exceptions::PyValueError::new_err)?; } empiroar::cli::validate::validate_include_samples_exclusive(include_samples.is_some(), sample_set_config.is_some(), sample_set.as_ref().is_some_and(|sets| !sets.is_empty())).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        "PhenoAssocConfig" => {
            "if let Some(value) = output_min_p { empiroar::cli::validate::parse_probability_open_0_1(&value.to_string()).map_err(|error| pyo3::exceptions::PyValueError::new_err(error.replace(\"value\", \"output_min_p\")))?; } for (name, value) in [(\"correlation_gate_adjusted_p\", correlation_gate_adjusted_p), (\"correlation_gate_unadjusted_p\", correlation_gate_unadjusted_p), (\"correlation_gate_fisher_p\", correlation_gate_fisher_p)] { if let Some(value) = value { empiroar::cli::validate::parse_probability_open_0_1_inclusive_upper(&value.to_string()).map_err(|error| pyo3::exceptions::PyValueError::new_err(error.replace(\"value\", name)))?; } }"
        }
        "MrConfig" => {
            "if let Some(value) = instrument_p_threshold { empiroar_core::parse_probability_exclusive(\"instrument_p_threshold\", &value.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?; } if instrument_allowlist.is_some() && instrument_p_threshold.is_none() { return Err(pyo3::exceptions::PyValueError::new_err(\"instrument_p_threshold is required when instrument_allowlist is set: the 5e-8 default would drop allowlisted variants selected under a looser threshold\")); } if let Some(value) = trait_correlation_floor { empiroar_core::parse_probability_inclusive_upper(\"trait_correlation_floor\", &value.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?; if trait_correlation.is_none() { return Err(pyo3::exceptions::PyValueError::new_err(\"trait_correlation is required when trait_correlation_floor is set\")); } } if let Some(value) = output_min_p { empiroar_core::parse_probability_exclusive(\"output_min_p\", &value.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?; } if methods.is_empty() || methods.iter().any(|method| method.trim().is_empty()) { return Err(pyo3::exceptions::PyValueError::new_err(\"methods must contain at least one non-blank method id\")); }"
        }
        "GwasFilterConfig" => {
            "empiroar_core::parse_probability_inclusive_upper(\"p_threshold\", &p_threshold.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        "HailFilterConfig" => {
            "empiroar_core::parse_probability_inclusive_upper(\"p_threshold\", &p_threshold.to_string()).map_err(pyo3::exceptions::PyValueError::new_err)?;"
        }
        _ => "",
    }
}

fn enum_validations(fields: &[ArgField]) -> String {
    fields
        .iter()
        .filter_map(|field| match field.kind() {
            Kind::Enum(ty, _) => Some(format!(
                "parse_value_enum::<{ty}>(&{}, \"{}\")?;",
                field.name, field.name
            )),
            Kind::OptionalEnum(ty) => Some(format!(
                "if let Some(value) = &{} {{ parse_value_enum::<{ty}>(value, \"{}\")?; }}",
                field.name, field.name
            )),
            Kind::FromStrEnum(ty, _, _) => Some(format!(
                "{name}.parse::<{ty}>().map_err(|error| PyValueError::new_err(format!(\"{name}: {{error}}\")))?;",
                name = field.name
            )),
            Kind::Direct if !field.literals.is_empty() => {
                let name = &field.name;
                let choices = field.literals.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(", ");
                let validate = format!("validate_string_choice({name:?}, value, &[{choices}])?;");
                Some(if is_option(&field.ty) {
                    format!("if let Some(value) = {name}.as_deref() {{ {validate} }}")
                } else {
                    format!("let value = &{name}; {validate}")
                })
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn ld_validation() -> &'static str {
    r#"
    let ld_metrics = parse_value_enum::<empiroar::ld::parquet_ld::LdMetrics>(&metrics, "metrics")?;
    parse_value_enum::<empiroar::ld::ld_prune::DenseFastPath>(&dense_fast_path, "dense_fast_path")?;
    parse_value_enum::<empiroar::ld::ld_prune::R2BoundSkip>(&r2_bound_skip, "r2_bound_skip")?;
    parse_value_enum::<empiroar::ld::ld_prune::PackMode>(&ld_pack_mode, "ld_pack_mode")?;
    if let Some(value) = r2 {
        empiroar::cli::validate::validate_closed_unit(value, "r2").map_err(pyo3::exceptions::PyValueError::new_err)?;
    }
    empiroar::cli::validate::validate_window(window_kb, window_variants).map_err(pyo3::exceptions::PyValueError::new_err)?;
    for (value, name) in [(window_dprime, "window_dprime"), (window_dprime_minor, "window_dprime_minor"), (window_dprime_signed, "window_dprime_signed")] {
        empiroar::cli::validate::validate_ld_dprime_metrics(value.is_some(), ld_metrics.emits_dprime(), name)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
    }
    if let Some(value) = window_dprime {
        empiroar::cli::validate::validate_closed_unit(value, "window_dprime").map_err(pyo3::exceptions::PyValueError::new_err)?;
    }
    for (value, name) in [(window_dprime_minor, "window_dprime_minor"), (window_dprime_signed, "window_dprime_signed")] {
        if let Some(value) = value {
            empiroar::cli::validate::validate_signed_unit(value, name).map_err(pyo3::exceptions::PyValueError::new_err)?;
        }
    }
    let has_dprime_gate = window_dprime.is_some() || window_dprime_minor.is_some() || window_dprime_signed.is_some();
    if all_by_all && (r2.is_some() || has_dprime_gate) {
        return Err(pyo3::exceptions::PyValueError::new_err("all_by_all is mutually exclusive with r2 / window_dprime* (it already emits every in-window pair)"));
    }
    if !all_by_all && r2.is_none() && !has_dprime_gate {
        return Err(pyo3::exceptions::PyValueError::new_err("no LD emit gate set: pass r2 or a window_dprime* gate, or all_by_all=True to emit every in-window pair"));
    }
    let has_index = !index_variant.is_empty() || index_variant_list.is_some();
    if index_region.is_some() && !has_index {
        return Err(pyo3::exceptions::PyValueError::new_err("index_region requires at least one index_variant / index_variant_list entry"));
    }
    if let Some(region) = index_region {
        empiroar::ld::parquet_ld::validate_index_region(&index_variant, Some(region)).map_err(pyo3::exceptions::PyValueError::new_err)?;
    }
    "#
}

fn into_value(field: &ArgField) -> String {
    let name = &field.name;
    match field.kind() {
        Kind::Direct => format!("self.{name}.clone()"),
        Kind::Csv if is_option(&field.ty) => {
            if field.owner == "HailFilterArgs" {
                // The clap field is already `Option<Vec<String>>`. Joining it
                // would not type-check. The engine splits the list itself.
                format!("self.{name}.clone()")
            } else {
                format!("self.{name}.as_ref().map(|values| values.join(\",\"))")
            }
        }
        Kind::Csv => {
            if field.owner == "WgrArgs" && name == "phenotypes" {
                format!(
                    "self.{name}.as_ref().filter(|values| !values.is_empty()).map(|values| values.join(\",\"))"
                )
            } else {
                format!("self.{name}.join(\",\")")
            }
        }
        Kind::Map(_) => {
            format!("self.{name}.as_ref().map(sorted_kv_display_strings).unwrap_or_default()")
        }
        Kind::Enum(ty, _) => format!("parse_value_enum::<{ty}>(&self.{name}, \"{name}\")?"),
        Kind::OptionalEnum(ty) => format!(
            "self.{name}.as_deref().map(|value| parse_value_enum::<{ty}>(value, \"{name}\")).transpose()?"
        ),
        Kind::FromStrEnum(ty, _, _) => {
            format!("self.{name}.parse::<{ty}>().map_err(pyo3::exceptions::PyValueError::new_err)?")
        }
        Kind::OptionalFromStr(ty, _) => format!(
            "self.{name}.as_deref().map(str::parse::<{ty}>).transpose().map_err(pyo3::exceptions::PyValueError::new_err)?"
        ),
        Kind::Compression => format!("self.{name}.into()"),
        Kind::IndexRegion => {
            format!("self.{name}.map(|(start, end)| format!(\"{{start}}-{{end}}\"))")
        }
    }
}

/// Skip fields every analysis args struct carries for occurrence capture.
///
/// They are not clap parameters, so `parse_args_structs` never sees them.
/// Generated `into_args` struct literals must still name them or the build
/// fails with E0063. Dispatch overwrites the empty defaults.
const OCCURRENCE_SKIP_INITIALIZERS: &[(&str, &str)] = &[
    ("occurrences", "std::collections::BTreeSet::new()"),
    ("threads_explicit", "false"),
    ("from_python", "false"),
];

fn occurrence_skip_initializers(args: &str) -> Vec<(&'static str, &'static str)> {
    // GrmGatherArgs is outside TOOLS. The generated configs are the TOOLS rows.
    let _ = args;
    OCCURRENCE_SKIP_INITIALIZERS.to_vec()
}

fn suppressed_initializers(args: &str) -> Vec<(&'static str, &'static str)> {
    let mut initializers = occurrence_skip_initializers(args);
    match args {
        "MetaArgs" => {}
        "LdPruneArgs" => {
            initializers.extend([
                ("debug_decisions", "None"),
                ("resource_profile", "false"),
                ("resource_profile_interval", "10.0"),
                ("resource_profile_output_timeseries", "None"),
            ]);
        }
        "PhenoAssocArgs" => {
            initializers.extend([("predictor_list", "None"), ("response_list", "None")]);
        }
        _ => {}
    }
    initializers
}

fn helper_constructor_parameter(field: &ArgField) -> bool {
    required(field) && field.flatten_path.is_empty()
}

fn helper_constructor(args: &str, fields: &[ArgField]) -> Option<String> {
    let required = fields
        .iter()
        .filter(|field| helper_constructor_parameter(field))
        .map(|field| format!("self.{}.clone()", field.name))
        .collect::<Vec<_>>()
        .join(", ");
    match args {
        "GwasArgs" => Some(format!(
            "let mut args = empiroar::cli::GwasArgs::with_required_paths({required});"
        )),
        "WgrArgs" => Some(format!(
            "let mut args = empiroar::cli::WgrArgs::with_required_paths({required});"
        )),
        "PcaArgs" => Some(format!(
            "let mut args = empiroar::cli::PcaArgs::with_required_paths({required});"
        )),
        "ProjectArgs" => Some(format!(
            "let mut args = empiroar::cli::ProjectArgs::with_required_paths({required});"
        )),
        "GrmArgs" => Some(format!(
            "let mut args = empiroar::cli::GrmArgs::with_required_paths({required});"
        )),
        "KingArgs" => Some(format!(
            "let mut args = empiroar::cli::KingArgs::with_required_paths({required});"
        )),
        "BurdenArgs" => Some(format!(
            "let mut args = empiroar::cli::BurdenArgs::for_dataset({required});"
        )),
        _ => None,
    }
}

fn python_literal(value: &str) -> String {
    let compact = value.replace(' ', "");
    if compact == "true" {
        "True".into()
    } else if compact == "false" {
        "False".into()
    } else if value.trim_start().starts_with('"') {
        value.into()
    } else {
        compact
            .replace('_', "")
            .trim_end_matches("usize")
            .trim_end_matches("u32")
            .trim_end_matches("u64")
            .trim_end_matches("f64")
            .to_string()
    }
}

pub(crate) fn py_default(
    field: &ArgField,
    embed_defaults: &BTreeMap<String, String>,
) -> Result<String> {
    match field.kind() {
        Kind::Map(_) | Kind::IndexRegion | Kind::OptionalEnum(_) | Kind::OptionalFromStr(..) => {
            Ok("None".into())
        }
        Kind::Compression => Ok("\"zstd\"".into()),
        Kind::Enum(_, spelling) | Kind::FromStrEnum(_, spelling, _) => {
            Ok(format!("\"{spelling}\""))
        }
        Kind::Csv if field.default.is_none() => {
            Ok(if is_option(&field.ty) { "None" } else { "[]" }.into())
        }
        Kind::Csv => Ok(field
            .default
            .as_ref()
            .map(|value| {
                let value = value.trim_matches('"');
                format!(
                    "[{}]",
                    value
                        .split(',')
                        .map(|item| format!("\"{item}\""))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .unwrap_or_else(|| "[]".into())),
        _ => {
            let Some(value) = &field.default else {
                return Ok(if is_option(&field.ty) {
                    "None"
                } else if is_vec(&field.ty) {
                    "[]"
                } else if field.ty == "bool" {
                    "False"
                } else {
                    "..."
                }
                .into());
            };
            if field.default_is_string {
                return Ok(value.clone());
            }
            let compact = value.replace(' ', "");
            if let Some(name) = compact.strip_prefix("embed_defaults::") {
                let resolved = embed_defaults.get(name).with_context(|| {
                    format!("embed_defaults.rs is missing consumed constant {name}")
                })?;
                Ok(python_literal(resolved))
            } else {
                Ok(python_literal(&compact))
            }
        }
    }
}

fn text_signature(
    fields: &[ArgField],
    embed_defaults: &BTreeMap<String, String>,
) -> Result<String> {
    let required_names = fields
        .iter()
        .filter(|field| required(field))
        .map(|field| field.name.clone())
        .collect::<Vec<_>>();
    let optional = fields
        .iter()
        .filter(|field| !required(field))
        .map(|field| -> Result<String> {
            let default = if matches!(field.kind(), Kind::Csv) && field.default.is_some() {
                "...".into()
            } else {
                py_default(field, embed_defaults)?
            };
            Ok(format!("{}={default}", field.name))
        })
        .collect::<Result<Vec<_>>>()?;
    let optional = optional
        .into_iter()
        .chain([
            "threads=None".into(),
            "log=None".into(),
            "no_log=False".into(),
            "quiet=False".into(),
            "input_provenance=None".into(),
        ])
        .collect::<Vec<_>>();
    Ok(format!(
        "({}{})",
        required_names.join(", "),
        if optional.is_empty() {
            String::new()
        } else {
            format!(", /, *, {}", optional.join(", "))
        }
    ))
}

/// Struct literal for `path`, nesting each run of fields that share a flattened parent
/// at `depth` into that parent's own literal.
fn args_literal(path: &str, fields: &[ArgField], depth: usize, trailing: Vec<String>) -> String {
    let step_at =
        |field: &ArgField| -> Option<FlattenStep> { field.flatten_path.get(depth).cloned() };
    let mut members = Vec::new();
    for group in
        fields.chunk_by(|left, right| step_at(left).is_some() && step_at(left) == step_at(right))
    {
        match step_at(&group[0]) {
            None => members.push(format!("{}: {},", group[0].name, into_value(&group[0]))),
            Some(step) => members.push(format!(
                "{}: {},",
                step.field,
                args_literal(
                    &format!("empiroar::cli::args::{}", step.ty),
                    group,
                    depth + 1,
                    Vec::new()
                )
            )),
        }
    }
    members.extend(trailing);
    format!("{path} {{ {} }}", members.join("\n"))
}

pub(crate) fn render_config(
    tool: &ToolDescriptor,
    fields: &[ArgField],
    embed_defaults: &BTreeMap<String, String>,
) -> Result<String> {
    let config = tool.config;
    let args = tool.args;
    let cfg = tool.cfg_gate();
    let mut all_fields = fields.to_vec();
    all_fields.extend(ArgField::global_cli_fields());
    let definitions = all_fields
        .iter()
        .map(|field| format!("#[pyo3(get)] pub {}: {},", field.name, config_type(field)))
        .chain([
            "explicit: std::collections::BTreeSet<String>,".to_string(),
            "input_provenance: crate::input_ref::InputProvenance,".to_string(),
        ])
        .collect::<Vec<_>>()
        .join("\n");
    let required_fields = fields
        .iter()
        .filter(|field| required(field))
        .collect::<Vec<_>>();
    let extractions = all_fields
        .iter()
        .map(|field| {
            let position = required_fields
                .iter()
                .position(|required| required.name == field.name);
            extraction(
                config,
                field,
                position,
                tool.inputs.iter().find(|input| input.field == field.name),
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let names = all_fields
        .iter()
        .map(|field| field.name.as_str())
        .chain(["explicit", "input_provenance"])
        .collect::<Vec<_>>()
        .join(", ");
    let explicit_names = all_fields
        .iter()
        .map(|field| format!("\"{}\"", field.name))
        .collect::<Vec<_>>()
        .join(", ");
    let explicit_flags = all_fields
        .iter()
        .map(|field| format!("{}_explicit", field.name))
        .collect::<Vec<_>>()
        .join(", ");
    let record_explicit =
        format!("let explicit = record_explicit(&[{explicit_names}], &[{explicit_flags}]);");
    let config_validation = if config == "LdConfig" {
        ld_validation()
    } else {
        validation(config)
    };
    let validation = format!("{}\n{config_validation}", enum_validations(fields));
    // Resolve references against the stored path, never a CLI projection: lineage
    // travels through config reconstruction but does not become a clap argument.
    let provenance_fields = fields
        .iter()
        .filter_map(|field| {
            let input = tool.inputs.iter().find(|input| input.field == field.name)?;
            let name = &field.name;
            let value = if is_option(&field.ty) {
                format!("{name}.as_deref()")
            } else {
                format!("Some({name}.as_str())")
            };
            let readers = input
                .readers
                .iter()
                .map(|reader| format!("{reader:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            Some(format!("({name:?}, {value}, &[{readers}])"))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let input_refs_binding = if tool.inputs.is_empty() {
        "let"
    } else {
        "let mut"
    };
    let signature_literal = format!("{:?}", text_signature(fields, embed_defaults)?);
    // Pickling reconstructs through `__new__`, so `__getnewargs_ex__` has to mirror
    // the declared signature exactly: required fields positionally, the rest by keyword.
    let positional_names = required_fields
        .iter()
        .map(|field| field.name.as_str())
        .collect::<BTreeSet<_>>();
    let owned_value = |field: &ArgField| {
        if matches!(field.kind(), Kind::Compression) {
            // Compression values project as their canonical lowercase spelling
            // so every dict-valued surface (`to_dict` and the pickle keyword
            // state) stays JSON-compatible; the string feeds straight back
            // into the constructor, which accepts exactly these spellings.
            format!("self.{}.as_str()", field.name)
        } else if is_copy_config_type(&config_type(field)) {
            format!("self.{}", field.name)
        } else {
            format!("self.{}.clone()", field.name)
        }
    };
    // One generator for both dict-valued surfaces, so `to_dict` and the pickle keywords
    // cannot disagree about how a field's value is produced.
    let set_items = |target: &str, fields: &[&ArgField]| {
        fields
            .iter()
            .map(|field| {
                format!(
                    "{target}.set_item(\"{}\", {})?;",
                    field.name,
                    owned_value(field)
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let newargs_positional = required_fields
        .iter()
        .map(|field| format!("{}.into_py_any(py)?,", owned_value(field)))
        .collect::<Vec<_>>()
        .join("\n");
    let keyword_fields = all_fields
        .iter()
        .filter(|field| !positional_names.contains(field.name.as_str()))
        .collect::<Vec<_>>();
    let newargs_keywords = set_items("kwargs", &keyword_fields);
    let dict_items = set_items("dict", &all_fields.iter().collect::<Vec<_>>());
    let alias_getters = ALIASES.iter().filter(|alias| alias.config == config && all_fields.iter().any(|field| field.name == alias.canonical)).map(|alias| {
        let ty = config_type(all_fields.iter().find(|field| field.name == alias.canonical).unwrap());
        format!("#[getter({old})] fn deprecated_{old}(&self, py: Python<'_>) -> PyResult<{ty}> {{ warn_deprecated(py, \"{config}.{old}\", \"{canonical}\", \"{remove}\")?; Ok(self.{canonical}.clone()) }}", old=alias.old, canonical=alias.canonical, remove=alias.remove_in)
    }).collect::<Vec<_>>().join("\n");
    let into_body = if let Some(start) = helper_constructor(args, fields) {
        let assignments = fields
            .iter()
            .filter(|field| !helper_constructor_parameter(field))
            .map(|field| format!("args.{} = {};", field.args_path(), into_value(field)))
            .chain(
                occurrence_skip_initializers(args)
                    .into_iter()
                    .map(|(name, value)| format!("args.{name} = {value};")),
            )
            .collect::<Vec<_>>()
            .join("\n");
        format!("{start}\n{assignments}\nOk(args)")
    } else {
        let suppressed = suppressed_initializers(args)
            .into_iter()
            .map(|(name, value)| format!("{name}: {value},"))
            .collect();
        format!(
            "Ok({})",
            args_literal(&format!("empiroar::cli::{args}"), fields, 0, suppressed)
        )
    };
    Ok(format!(
        r#"
        {cfg}
        #[pyclass(module = "empiroar.core._empiroar")]
        pub struct {config} {{ {definitions} }}
        {cfg}
        #[pymethods]
        impl {config} {{
            #[new]
            #[pyo3(signature = (*args, **kwargs), text_signature = {signature_literal})]
            #[allow(clippy::too_many_arguments)]
            fn new(py: Python<'_>, args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {{
                if args.len() > {required_count} {{ return Err(pyo3::exceptions::PyTypeError::new_err(format!("expected at most {required_count} positional arguments, got {{}}", args.len()))); }}
                let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
                {input_refs_binding} input_refs = crate::input_ref::InputProvenance::new();
                {extractions}
                let supplied_provenance = take_argument(py, args, &kwargs, None, "input_provenance", &[])?;
                if !kwargs.is_empty() {{ return Err(unexpected_keywords(&kwargs)); }}
                {validation}
                let input_provenance = crate::input_ref::merge_supplied_provenance("{config}", input_refs, supplied_provenance.as_ref(), &[{provenance_fields}])?;
                {record_explicit}
                Ok(Self {{ {names} }})
            }}
            fn to_cli_tokens(&self) -> PyResult<Vec<String>> {{ self.into_args()?.to_argv_tokens(self.threads, self.log_flags()).map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string())) }}
            fn to_cli_str(&self) -> PyResult<String> {{ Ok(empiroar::cli::argv::shell_join(&self.to_cli_tokens()?)) }}
            /// Upstream references are copied so callers cannot mutate config lineage.
            ///
            /// Args:
            ///     py: interpreter context used to allocate the fresh nested dict.
            #[getter]
            fn input_provenance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {{
                crate::input_ref::provenance_to_py(py, &self.input_provenance)
            }}
            /// Every field keyed by its constructor parameter name, defaults included.
            /// Values are what the getters return, except genotype-compression
            /// fields, which project as their canonical lowercase string spelling
            /// so the dict stays JSON-compatible. No further conversion happens,
            /// and the dict feeds straight back in:
            /// `type(config)(**config.to_dict())`.
            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {{
                let dict = PyDict::new(py);
                {dict_items}
                dict.set_item("input_provenance", crate::input_ref::provenance_to_py(py, &self.input_provenance)?)?;
                Ok(dict)
            }}
            /// Pickle support. The class is immutable with a getter per field, so the
            /// constructor arguments are the whole state; `__getstate__` returning `None`
            /// keeps CPython from attempting (and refusing) a default state extraction.
            fn __getnewargs_ex__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {{
                let args: Vec<Py<PyAny>> = vec![{newargs_positional}];
                let args = PyTuple::new(py, args)?;
                let kwargs = PyDict::new(py);
                {newargs_keywords}
                kwargs.set_item("input_provenance", crate::input_ref::provenance_to_py(py, &self.input_provenance)?)?;
                Ok((args, kwargs))
            }}
            /// `None` keeps CPython from extracting field state itself. The
            /// occurrence set cannot travel in `__getnewargs_ex__`: that path
            /// re-supplies every field and would mark omitted keywords explicit.
            /// It travels as the third element of `__reduce_ex__` instead.
            fn __getstate__(&self) {{}}
            /// Canonical names the caller passed. A keyword equal to the default
            /// counts; an omitted keyword does not. Globals and annotation fields
            /// are not parameters.
            pub fn explicit_parameters(&self) -> std::collections::BTreeSet<String> {{
                self.explicit.clone()
            }}
            /// The resolved parameter report. Logging flags do not change it.
            /// The list matches the sidecar ``parameter_resolution`` array.
            pub fn parameter_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {{
                let mut args = self.into_args()?;
                args.occurrences = self.explicit.clone();
                args.threads_explicit = self.threads.is_some();
                args.from_python = true;
                let snapshot = crate::settings::resolve_run_process_settings(self.threads, &self.embed_log_flags())?;
                let report = empiroar::cli::{report_fn}(&args, &snapshot.runtime.threads).map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
                Ok(crate::metadata_records::json_array_to_py(py, &report.to_json())?.into_bound(py))
            }}
            fn __reduce_ex__<'py>(slf: &Bound<'py, Self>, protocol: i32) -> PyResult<Bound<'py, PyTuple>> {{
                let _ = protocol;
                let py = slf.py();
                let copyreg = py.import("copyreg")?;
                let reconstructor = copyreg.getattr("__newobj_ex__")?;
                let (args, kwargs) = slf.borrow().__getnewargs_ex__(py)?;
                let newargs = PyTuple::new(py, [slf.get_type().into_any(), args.into_any(), kwargs.into_any()])?;
                let state = slf.borrow().explicit.clone().into_py_any(py)?;
                PyTuple::new(py, [reconstructor, newargs.into_any(), state.bind(py).clone()])
            }}
            fn __setstate__(&mut self, state: std::collections::BTreeSet<String>) {{
                self.explicit = state;
            }}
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
            fn tool(_cls: &Bound<'_, PyType>) -> crate::tool::Tool {{
                crate::tool::Tool::from_kind(ToolKind::{tool_variant})
            }}
            /// Runs this config in process through its tool.
            ///
            /// Returns:
            ///     The frozen `RunHandle` for the run.
            fn run<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<crate::tool::RunHandle> {{
                // A Bound receiver avoids holding a config borrow during engine execution.
                crate::tool::Tool::from_kind(ToolKind::{tool_variant}).run(py, slf.as_any())
            }}
            {alias_getters}
        }}
        {cfg}
        impl {config} {{
            fn log_flags(&self) -> empiroar::cli::argv::GlobalLogFlags<'_> {{
                empiroar::cli::argv::GlobalLogFlags {{ log: self.log.as_deref(), no_log: self.no_log, quiet: self.quiet }}
            }}
            pub(crate) fn embed_log_flags(&self) -> empiroar::cli::EmbedLogFlags {{
                empiroar::cli::EmbedLogFlags {{ log: self.log.clone(), no_log: self.no_log, quiet: self.quiet }}
            }}
            pub fn into_args(&self) -> PyResult<empiroar::cli::{args}> {{ {into_body} }}
        }}
    "#,
        required_count = required_fields.len(),
        tool_variant = tool_kind_variant(tool.name()),
        report_fn = report_function(tool.args)
    ))
}

fn report_function(args: &str) -> &'static str {
    match args {
        "GwasArgs" => "gwas_parameter_report",
        "WgrArgs" => "wgr_parameter_report",
        "MetaArgs" => "meta_parameter_report",
        "PcaArgs" => "pca_parameter_report",
        "ProjectArgs" => "pca_project_parameter_report",
        "GrmArgs" => "grm_parameter_report",
        "KingArgs" => "king_parameter_report",
        "ConvertArgs" => "convert_parameter_report",
        "VariantQcArgs" => "variant_qc_parameter_report",
        "VariantFilterArgs" => "variant_filter_parameter_report",
        "SampleArgs" => "sample_parameter_report",
        "BurdenArgs" => "burden_parameter_report",
        "LdArgs" => "ld_parameter_report",
        "LdPruneArgs" => "ld_prune_parameter_report",
        "LdClumpArgs" => "ld_clump_parameter_report",
        "PhenoAssocArgs" => "pheno_assoc_parameter_report",
        "MrArgs" => "mr_parameter_report",
        "GwasFilterArgs" => "gwas_filter_parameter_report",
        "HailFilterArgs" => "hail_filter_parameter_report",
        "FinemapSusiexArgs" => "finemap_susiex_parameter_report",
        "MulticomboArgs" => "multicombo_parameter_report",
        "SampleQcArgs" => "sample_qc_parameter_report",
        other => panic!("no parameter_report function for {other}"),
    }
}

/// Renders the generated tool identity: the `ToolKind` enum (one variant per
/// table row), its `name`/`config_type` accessors, the known-names helper,
/// and the `tool_by_name` lookup. The `Tool` descriptor wraps this enum as
/// its whole internal state, and later exhaustive dispatch (`Tool.run`) and
/// persisted-run reopening both key off it, so the table is the single
/// source of every emitted fragment.
fn tool_identity_block() -> String {
    let variants = TOOLS
        .iter()
        .map(|tool| format!("{}{},\n", tool.cfg_gate(), tool_kind_variant(tool.name())))
        .collect::<Vec<_>>()
        .join("");
    let name_arms = TOOLS
        .iter()
        .map(|tool| {
            format!(
                "{}ToolKind::{} => \"{}\",\n",
                tool.cfg_gate(),
                tool_kind_variant(tool.name()),
                tool.name()
            )
        })
        .collect::<Vec<_>>()
        .join("");
    let config_arms = TOOLS
        .iter()
        .map(|tool| {
            format!(
                "{}ToolKind::{} => py.get_type::<{}>(),\n",
                tool.cfg_gate(),
                tool_kind_variant(tool.name()),
                tool.config
            )
        })
        .collect::<Vec<_>>()
        .join("");
    let lookup_arms = TOOLS
        .iter()
        .map(|tool| {
            format!(
                "{}\"{}\" => Ok(crate::tool::Tool::from_kind(ToolKind::{})),\n",
                tool.cfg_gate(),
                tool.name(),
                tool_kind_variant(tool.name())
            )
        })
        .collect::<Vec<_>>()
        .join("");
    let known_names = TOOLS
        .iter()
        .map(|tool| format!("{}\"{}\",", tool.cfg_gate(), tool.name()))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#"
        /// One tool identity per generated config class: the closed set of
        /// empiroar CLI tools, generated from the same table as the configs.
        /// The `Tool` descriptor wraps a `ToolKind` as its whole state, and
        /// exhaustive `match`es over it (the descriptor's typed extraction, and
        /// the run dispatch to come) make a missing tool a compile error rather
        /// than a runtime surprise.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum ToolKind {{
            {variants}
        }}

        impl ToolKind {{
            /// The tool's unique name: the clap token of its subcommand. The
            /// nested experimental MR group is named by its leaf token
            /// (`"mr"`), matching the persisted tool name.
            pub fn name(&self) -> &'static str {{
                match self {{
                    {name_arms}
                }}
            }}

            /// The generated config class that drives this tool. Returned as
            /// the live Python type object, so descriptor identity checks
            /// compare by `is` against `type(config)`.
            pub fn config_type<'py>(&self, py: Python<'py>) -> Bound<'py, PyType> {{
                match self {{
                    {config_arms}
                }}
            }}
        }}

        /// Every tool name a persisted run may record, for `tool_by_name`'s
        /// unknown-name error: a reopened run names a tool this build has
        /// never heard of, and the message must say what was expected.
        fn known_tool_names() -> &'static [&'static str] {{
            &[
                {known_names}
            ]
        }}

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
        pub fn tool_by_name(name: &str) -> PyResult<crate::tool::Tool> {{
            match name {{
                {lookup_arms}
                _ => Err(PyValueError::new_err(format!(
                    "unknown empiroar tool name {{name:?}}; expected one of {{}}",
                    known_tool_names().join(", ")
                ))),
            }}
        }}
    "#
    )
}

/// Check each stub's enum `Literal` list against the runtime enum's canonical spellings.
fn enum_spelling_tests(structs: &BTreeMap<String, Vec<ArgField>>) -> String {
    TOOLS
        .iter()
        .flat_map(|tool| {
            let stem = snake_case(tool.args.strip_suffix("Args").unwrap());
            structs[tool.args]
                .iter()
                .filter(|field| !field.literals.is_empty())
                .filter_map(move |field| {
                    let listed = field
                        .literals
                        .iter()
                        .map(|spelling| format!("{spelling:?}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let (suffix, assertion) = match field.kind() {
                        Kind::Enum(ty, _) => (
                            "match_clap",
                            format!("assert_value_enum_spellings::<{ty}>(&[{listed}]);"),
                        ),
                        Kind::FromStrEnum(ty, _, _) => (
                            "are_all",
                            format!("assert_spellings_are_all::<{ty}>(&[{listed}], &{ty}::ALL);"),
                        ),
                        _ => return None,
                    };
                    Some(format!(
                        "{} #[test] fn {stem}_{}_spellings_{suffix}() {{ {assertion} }}",
                        tool.cfg_gate(),
                        field.name
                    ))
                })
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn projection_manifest(args_source: &str, defaults_source: &str) -> Result<String> {
    let structs = parse_args_structs(args_source)?;
    let embed_defaults = parse_embed_defaults(defaults_source)?;
    let pairs = TOOLS
        .iter()
        .map(|tool| {
            let cfg = if tool.is_experimental() {
                "#[cfg(feature = \"experimental\")]"
            } else {
                ""
            };
            format!("{cfg}(\"{}\", \"{}\"),", tool.config, tool.args)
        })
        .collect::<Vec<_>>()
        .join("\n");
    let configs = TOOLS
        .iter()
        .map(|tool| render_config(tool, &structs[tool.args], &embed_defaults))
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    let aliases = ALIASES
        .iter()
        .map(|alias| {
            format!(
                "(\"{}\", \"{}\", \"{}\", \"{}\"),",
                alias.config, alias.old, alias.canonical, alias.remove_in
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let test_conversions = TOOLS.iter().map(|tool| {
        let stem = snake_case(tool.args.strip_suffix("Args").unwrap());
        let cfg = if tool.is_experimental() { "#[cfg(feature = \"experimental\")]" } else { "" };
        format!("{cfg} pub fn {stem}_args_from_config(config: &{}) -> PyResult<empiroar::cli::{}> {{ config.into_args() }}", tool.config, tool.args)
    }).collect::<Vec<_>>().join("\n");
    let spelling_tests = enum_spelling_tests(&structs);
    let source = format!(
        r#"
        // @generated by cargo xtask codegen; do not edit.
        use std::collections::{{BTreeSet, HashMap}};
        use clap::ValueEnum;
        use pyo3::exceptions::{{PyDeprecationWarning, PyTypeError, PyValueError}};
        use pyo3::prelude::*;
        use pyo3::types::{{PyDict, PyTuple, PyType}};
        use pyo3::IntoPyObjectExt;
        use crate::genotype_compression::PyGenotypeColumnCompression;
        use empiroar::cli::embed_defaults;
         #[allow(dead_code)]
         pub const DIRECT_PROJECTION_PAIRS: &[(&str, &str)] = &[{pairs}];
        pub const DEPRECATED_CONFIG_ALIASES: &[(&str, &str, &str, &str)] = &[{aliases}];
        fn warn_deprecated(py: Python<'_>, old: &str, canonical: &str, remove_in: &str) -> PyResult<()> {{
            py.import("warnings")?.call_method1("warn", (format!("{{old}} is deprecated; use {{canonical}} (removal in {{remove_in}})"), py.get_type::<PyDeprecationWarning>()))?;
            Ok(())
        }}
        /// Canonical names present in one constructor call. `supplied` is parallel
        /// to `names`: a positional or keyword (including a deprecated alias that
        /// resolved to the canonical name) is present even when the value equals
        /// the default. Globals and annotation fields are dropped by name.
        pub fn record_explicit(names: &[&str], supplied: &[bool]) -> BTreeSet<String> {{
            names.iter().zip(supplied).filter(|(_, present)| **present).map(|(name, _)| (*name).to_string()).filter(|name| !matches!(name.as_str(), "threads" | "log" | "no_log" | "quiet" | "run_id" | "description" | "tags")).collect()
        }}
        fn take_argument<'py>(py: Python<'py>, args: &Bound<'py, PyTuple>, kwargs: &Bound<'py, PyDict>, position: Option<usize>, canonical: &str, aliases: &[(&str, &str)]) -> PyResult<Option<Bound<'py, PyAny>>> {{
            let positional = position.filter(|position| *position < args.len()).map(|position| args.get_item(position)).transpose()?;
            let canonical_value = kwargs.get_item(canonical)?;
            let mut deprecated = None;
            for (alias, remove_in) in aliases {{
                if let Some(value) = kwargs.get_item(*alias)? {{
                    if deprecated.is_some() {{ return Err(PyTypeError::new_err(format!("multiple deprecated aliases supplied for '{{canonical}}'"))); }}
                    deprecated = Some((value, *alias, *remove_in));
                }}
            }}
            if positional.is_some() && canonical_value.is_some() {{ return Err(PyTypeError::new_err(format!("{{canonical}} supplied by position and keyword"))); }}
            if (positional.is_some() || canonical_value.is_some()) && deprecated.is_some() {{ return Err(PyTypeError::new_err(format!("canonical '{{canonical}}' and deprecated alias cannot be supplied together"))); }}
            if canonical_value.is_some() {{ kwargs.del_item(canonical)?; }}
            for (alias, _) in aliases {{ if kwargs.contains(*alias)? {{ kwargs.del_item(*alias)?; }} }}
            if let Some((value, alias, remove_in)) = deprecated {{ warn_deprecated(py, alias, canonical, remove_in)?; return Ok((!value.is_none()).then_some(value)); }}
            Ok(positional.or(canonical_value))
        }}
        fn sorted_kv_display_strings<V: std::fmt::Display>(values: &HashMap<String, V>) -> Vec<String> {{
            let mut values = values.iter().collect::<Vec<_>>(); values.sort_by(|left, right| left.0.cmp(right.0)); values.into_iter().map(|(key, value)| format!("{{key}}={{value}}")).collect()
        }}
        fn parse_value_enum<T: ValueEnum>(value: &str, field: &str) -> PyResult<T> {{
            // Match Clap's default: ValueEnum names and aliases are case-sensitive.
            T::from_str(value, false).map_err(|_| {{ let accepted = T::value_variants().iter().filter_map(|variant| variant.to_possible_value()).map(|value| value.get_name().to_string()).collect::<Vec<_>>(); PyValueError::new_err(format!("{{field}} must be one of {{accepted:?}}, got '{{value}}'")) }})
        }}
        fn validate_string_choice(field: &str, value: &str, choices: &[&str]) -> PyResult<()> {{
            if choices.contains(&value) {{
                Ok(())
            }} else {{
                Err(PyValueError::new_err(format!("{{field}} must be one of {{choices:?}}, got '{{value}}'")))
            }}
        }}
        /// A `str`, `int` or `float` parsed through `T`'s `FromStr`, stored as
        /// `T`'s `Display` spelling.
        #[allow(dead_code)]
        fn canonical_from_str<T>(value: &Bound<'_, PyAny>, field: &str) -> PyResult<String>
        where
            T: std::str::FromStr + std::fmt::Display,
            T::Err: std::fmt::Display,
        {{
            let text = if let Ok(text) = value.extract::<String>() {{ text }} else if value.is_instance_of::<pyo3::types::PyBool>() {{ return Err(PyTypeError::new_err(format!("{{field}} must be a number or a string, got a bool"))); }} else if let Ok(number) = value.extract::<f64>() {{ number.to_string() }} else {{ return Err(PyTypeError::new_err(format!("{{field}} must be a number or a string"))); }};
            text.parse::<T>().map(|parsed| parsed.to_string()).map_err(|error| PyValueError::new_err(format!("{{field}}: {{error}}")))
        }}
        {configs}
        {tool_identity}
        #[cfg(test)]
        pub mod test_conversions {{
            use super::*;
            {test_conversions}
        }}
        #[cfg(test)]
        mod enum_spellings {{
            use super::ValueEnum;

            fn assert_value_enum_spellings<T: ValueEnum>(listed: &[&str]) {{
                let canonical = T::value_variants()
                    .iter()
                    .filter_map(|variant| variant.to_possible_value())
                    .map(|value| value.get_name().to_string())
                    .collect::<Vec<_>>();
                assert_eq!(listed, canonical.as_slice(), "codegen spellings drifted from ValueEnum");
            }}

            // Unused when every listing tool is gated out.
            #[allow(dead_code)]
            fn assert_spellings_are_all<T>(listed: &[&str], all: &[T])
            where
                T: std::str::FromStr + std::fmt::Display,
                T::Err: std::fmt::Debug,
            {{
                let canonical = all.iter().map(ToString::to_string).collect::<Vec<_>>();
                assert_eq!(listed, canonical.as_slice(), "codegen spellings drifted from ALL");
                for spelling in listed {{
                    let parsed = spelling.parse::<T>().expect("a listed spelling parses");
                    assert_eq!(parsed.to_string(), *spelling);
                }}
            }}
            {spelling_tests}
        }}
    "#,
        tool_identity = tool_identity_block()
    );
    let parsed = syn::parse_file(&source).context("parse generated config Rust")?;
    Ok(prettyplease::unparse(&parsed))
}
