//! Clap model parsed from `crates/empiroar/src/cli/args.rs`.
//!
//! Alias resolution, field projection, and the argv renderer model live here.
//! The generator still parses that source as one file.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};
use quote::ToTokens;
use syn::punctuated::Punctuated;
use syn::{Expr, Fields, Item, Lit, Meta, Token, Visibility};

use super::{INPUT_READERS, TOOLS, ToolDescriptor};

pub(crate) struct Alias {
    pub(crate) config: &'static str,
    pub(crate) old: &'static str,
    pub(crate) canonical: &'static str,
    pub(crate) remove_in: &'static str,
}

macro_rules! aliases {
    ($($config:literal => { $($old:literal => $new:literal),+ $(,)? }),+ $(,)?) => {
        &[$($(Alias { config: $config, old: $old, canonical: $new, remove_in: "0.3.0" },)+)+]
    };
}

pub(crate) const ALIASES: &[Alias] = aliases![
    "GwasConfig" => {
        "genetic_data_path" => "genetic_data", "phenotype_data_path" => "phenotype_data",
        "output_path" => "output", "covariate_data_path" => "covariate_data",
        "phenotype_list_file" => "phenotype_list", "loco_root_overrides" => "loco_root_override",
        "sample_sets" => "sample_set", "variant_list_file" => "variant_list",
        "consistent_test_type_mcc_threshold" => "consistent_test_type_mcc",
        "consistent_test_type_mac_threshold" => "consistent_test_type_mac",
        "resource_profile_interval_seconds" => "resource_profile_interval"
    },
    "WgrConfig" => {
        "genetic_data_path" => "genetic_data", "phenotype_data_path" => "phenotype_data",
        "covariate_data_path" => "covariate_data", "output_path" => "output",
        "phenotype_list_file" => "phenotype_list",
        "load_fold_assignments_path" => "load_fold_assignments",
        "resource_profile_interval_seconds" => "resource_profile_interval"
    },
    "MetaConfig" => { "output_path" => "output", "phenotype_list_file" => "phenotype_list",
        "resource_profile_interval_seconds" => "resource_profile_interval" },
    "PcaConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output",
        "sample_list_file" => "sample_list",
        "variants_file" => "variants" },
    "ProjectionConfig" => { "genetic_data_path" => "genetic_data", "loadings_path" => "loadings",
        "output_path" => "output", "sample_list_file" => "sample_list",
        "reference_genetic_data_path" => "reference_genetic_data",
        "reference_sample_list_file" => "reference_sample_list" },
    "GrmConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output",
        "sample_list_file" => "sample_list",
        "variants_file" => "variants", "max_missing_rate" => "max_missing",
        "num_screen_markers" => "screen_markers", "set_diagonal_one" => "diagonal_one" },
    "KingConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output",
        "sample_list_file" => "sample_list",
        "variants_file" => "variants" },
    "ConvertConfig" => { "output_path" => "output", "input_format" => "from",
        "input_path" => "input", "bed_path" => "bed", "bim_path" => "bim", "fam_path" => "fam",
        "variant_list_file" => "variant_list", "max_missingness" => "max_missing",
        "min_hwe_pvalue" => "min_hwe", "filter_sample_set_file" => "filter_samples",
        "resource_profile_interval_seconds" => "resource_profile_interval",
        "sample_sets" => "sample_set", "covariate_data_path" => "covariate_data",
        "reference_path" => "reference" },
    "VariantFilterConfig" => { "input_path" => "input", "output_path" => "output",
        "include_samples_file" => "include_samples", "exclude_samples_file" => "exclude_samples",
        "variant_list_file" => "variant_list", "max_missingness" => "max_missing",
        "min_hwe_pvalue" => "min_hwe", "qc_samples_file" => "qc_samples",
        "resource_profile_interval_seconds" => "resource_profile_interval" },
    "BurdenConfig" => { "dataset_path" => "input", "burden_path" => "burdens", "output_path" => "output" },
    "LdConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output",
        "pack_mode" => "ld_pack_mode", "index_variants" => "index_variant" },
    "LdPruneConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output",
        "pack_mode" => "ld_pack_mode" },
    "LdClumpConfig" => { "genetic_data_path" => "genetic_data", "output_path" => "output" },
    "PhenoAssocConfig" => { "predictor_data_path" => "predictor_data",
        "response_data_path" => "response_data", "output_path" => "output",
        "covariate_data_path" => "covariate_data",
        "resource_profile_interval_seconds" => "resource_profile_interval" },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FlattenStep {
    pub(crate) field: String,
    pub(crate) ty: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct ArgField {
    pub(crate) name: String,
    pub(crate) ty: String,
    pub(crate) default: Option<String>,
    pub(crate) default_is_string: bool,
    /// Args struct that declares the field; the `kind` table is keyed by it.
    pub(crate) owner: String,
    /// `#[command(flatten)]` fields leading from the projected args struct to `owner`.
    pub(crate) flatten_path: Vec<FlattenStep>,
    /// First paragraph of the field's doc comment, the attribute docstring in
    /// the stub. `None` for an undocumented field.
    pub(crate) summary: Option<String>,
    /// The stub's `Literal`: spellings from a clap value list, a `ValueEnum`,
    /// or a `FromStrEnum`'s listed spellings.
    pub(crate) literals: Vec<String>,
}

impl ArgField {
    pub(crate) fn threads() -> Self {
        Self {
            name: "threads".into(),
            ty: "Option < usize >".into(),
            default: None,
            default_is_string: false,
            owner: "Cli".into(),
            flatten_path: Vec::new(),
            ..Self::default()
        }
    }

    pub(crate) fn log() -> Self {
        Self {
            name: "log".into(),
            ty: "Option < String >".into(),
            default: None,
            default_is_string: false,
            owner: "Cli".into(),
            flatten_path: Vec::new(),
            ..Self::default()
        }
    }

    pub(crate) fn no_log() -> Self {
        Self {
            name: "no_log".into(),
            ty: "bool".into(),
            default: None,
            default_is_string: false,
            owner: "Cli".into(),
            flatten_path: Vec::new(),
            ..Self::default()
        }
    }

    pub(crate) fn quiet() -> Self {
        Self {
            name: "quiet".into(),
            ty: "bool".into(),
            default: None,
            default_is_string: false,
            owner: "Cli".into(),
            flatten_path: Vec::new(),
            ..Self::default()
        }
    }

    /// Global `Cli` flags projected onto every config, in argv order after `threads`.
    pub(crate) fn global_cli_fields() -> Vec<Self> {
        vec![Self::threads(), Self::log(), Self::no_log(), Self::quiet()]
    }

    pub(crate) fn kind(&self) -> Kind {
        kind(&self.owner, &self.name)
    }

    pub(crate) fn args_path(&self) -> String {
        self.flatten_path
            .iter()
            .map(|step| format!("{}.", step.field))
            .chain(std::iter::once(self.name.clone()))
            .collect()
    }
}

enum DeclaredField {
    Arg(ArgField),
    Flatten(FlattenStep),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RenderAction {
    Set,
    SetTrue,
    Append,
}

#[derive(Debug, Clone)]
pub(crate) struct RenderField {
    pub(crate) name: String,
    pub(crate) ty: String,
    pub(crate) long: String,
    pub(crate) action: RenderAction,
    pub(crate) flatten: bool,
    subcommand: bool,
    value_enum: bool,
    conflicts: Vec<String>,
    hidden: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RenderStruct {
    cfg_attrs: Vec<String>,
    pub(crate) fields: Vec<RenderField>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RenderCommand {
    cfg_attrs: Vec<String>,
    variant: String,
    pub(crate) command: String,
    pub(crate) args: Option<String>,
}

#[derive(Debug)]
pub(crate) struct RendererModel {
    pub(crate) structs: BTreeMap<String, RenderStruct>,
    pub(crate) commands: Vec<RenderCommand>,
    pub(crate) nested_commands: BTreeMap<String, Vec<RenderCommand>>,
}

/// Names that are not analysis parameters. Global process flags live on `Cli`;
/// annotation fields live on a flattened struct or directly on the args. Both
/// the CLI extractor and the Python constructor skip them by this allowlist.
const OCCURRENCE_EXCLUSIONS: &[&str] = &[
    "threads",
    "log",
    "no_log",
    "quiet",
    "run_id",
    "description",
    "tags",
];

fn occurrence_excluded(name: &str) -> bool {
    OCCURRENCE_EXCLUSIONS.contains(&name) || occurrence_skip_field(name)
}

fn occurrence_skip_field(name: &str) -> bool {
    matches!(name, "occurrences" | "threads_explicit" | "from_python")
}

/// Canonical names present in one constructor call.
///
/// `supplied` is parallel to `names`. A positional or keyword counts even when
/// the value equals the default; an omitted name does not. Globals and
/// annotation fields are dropped. The generated constructor calls the copy of
/// this function emitted into `config_generated.rs`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn record_explicit(names: &[&str], supplied: &[bool]) -> BTreeSet<String> {
    names
        .iter()
        .zip(supplied)
        .filter(|(_, present)| **present)
        .map(|(name, _)| (*name).to_string())
        .filter(|name| !occurrence_excluded(name))
        .collect()
}

fn metas(attrs: &[syn::Attribute], attribute: &str) -> Vec<Meta> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident(attribute))
        .flat_map(|attr| {
            attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
                .unwrap_or_default()
        })
        .collect()
}

fn meta_string(items: &[Meta], name: &str) -> Option<String> {
    items.iter().find_map(|meta| {
        let Meta::NameValue(value) = meta else {
            return None;
        };
        if !value.path.is_ident(name) {
            return None;
        }
        let Expr::Lit(value) = &value.value else {
            return None;
        };
        let Lit::Str(value) = &value.lit else {
            return None;
        };
        Some(value.value())
    })
}

fn has_meta(items: &[Meta], name: &str) -> bool {
    items.iter().any(|meta| match meta {
        Meta::Path(path) => path.is_ident(name),
        Meta::NameValue(value) => value.path.is_ident(name),
        Meta::List(value) => value.path.is_ident(name),
    })
}

fn cfg_attrs(attrs: &[syn::Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .map(|attr| attr.to_token_stream().to_string())
        .collect()
}

fn kebab(name: &str) -> String {
    name.replace('_', "-")
}

pub(crate) fn parse_renderer_model(source: &str) -> Result<RendererModel> {
    let file = syn::parse_file(source).context("parse args.rs for argv renderer")?;
    let mut structs = BTreeMap::new();
    let mut commands = Vec::new();
    let mut nested_commands = BTreeMap::new();
    for item in file.items {
        match item {
            Item::Struct(item) => {
                let name = item.ident.to_string();
                let Fields::Named(fields) = item.fields else {
                    continue;
                };
                let mut rendered = Vec::new();
                for field in fields.named {
                    let field_name = field.ident.as_ref().unwrap().to_string();
                    let command = metas(&field.attrs, "command");
                    let flatten = has_meta(&command, "flatten");
                    let subcommand = has_meta(&command, "subcommand");
                    let args = metas(&field.attrs, "arg");
                    if occurrence_skip_field(&field_name) {
                        continue;
                    }
                    if !flatten && !subcommand && args.is_empty() {
                        continue;
                    }
                    let hidden = has_meta(&args, "hide");
                    let ty = field.ty.to_token_stream().to_string();
                    let action_tokens = args
                        .iter()
                        .filter_map(|meta| match meta {
                            Meta::NameValue(value) if value.path.is_ident("action") => {
                                Some(value.value.to_token_stream().to_string().replace(' ', ""))
                            }
                            _ => None,
                        })
                        .next();
                    let value_enum = has_meta(&args, "value_enum")
                        || matches!(
                            ty.as_str(),
                            "ReferenceUnalignedVariants"
                                | "LdMetrics"
                                | "DenseFastPath"
                                | "R2BoundSkip"
                                | "PackMode"
                                | "PruneMode"
                                | "ClumpMode"
                                | "ClumpOutputLayout"
                        );
                    let mut conflicts = meta_string(&args, "conflicts_with")
                        .into_iter()
                        .collect::<Vec<_>>();
                    for meta in &args {
                        let Meta::NameValue(value) = meta else {
                            continue;
                        };
                        if !value.path.is_ident("conflicts_with_all") {
                            continue;
                        }
                        let Expr::Array(values) = &value.value else {
                            continue;
                        };
                        conflicts.extend(values.elems.iter().filter_map(|value| {
                            let Expr::Lit(value) = value else { return None };
                            let Lit::Str(value) = &value.lit else {
                                return None;
                            };
                            Some(value.value())
                        }));
                    }
                    let action = if flatten
                        || action_tokens
                            .as_deref()
                            .is_some_and(|v| v.ends_with("::Set"))
                    {
                        RenderAction::Set
                    } else if action_tokens
                        .as_deref()
                        .is_some_and(|v| v.ends_with("::Append"))
                        || ty.starts_with("Vec <")
                        || ty.starts_with("Option < Vec <")
                    {
                        RenderAction::Append
                    } else if ty == "bool" {
                        RenderAction::SetTrue
                    } else {
                        RenderAction::Set
                    };
                    if action == RenderAction::Append
                        && let Some(value_name) =
                            meta_string(&args, "value_name").filter(|value| value.contains('='))
                        && !matches!(kind(&name, &field_name), Kind::Map(_))
                    {
                        bail!(
                            "{name}.{field_name}: repeatable {value_name} argument requires \
                             Kind::Map in the Python config projection"
                        );
                    }
                    rendered.push(RenderField {
                        name: field_name.clone(),
                        ty,
                        long: meta_string(&args, "long").unwrap_or_else(|| kebab(&field_name)),
                        action,
                        flatten,
                        subcommand,
                        value_enum,
                        conflicts,
                        hidden,
                    });
                }
                structs.insert(
                    name,
                    RenderStruct {
                        cfg_attrs: cfg_attrs(&item.attrs),
                        fields: rendered,
                    },
                );
            }
            Item::Enum(item) => {
                let enum_name = item.ident.to_string();
                let mut parsed_commands = Vec::new();
                for variant in item.variants {
                    let variant_name = variant.ident.to_string();
                    let command_meta = metas(&variant.attrs, "command");
                    let args = match variant.fields {
                        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => {
                            Some(fields.unnamed[0].ty.to_token_stream().to_string())
                        }
                        Fields::Unit => None,
                        _ => bail!("{enum_name}::{variant_name} must have zero or one field"),
                    };
                    parsed_commands.push(RenderCommand {
                        cfg_attrs: cfg_attrs(&variant.attrs),
                        command: meta_string(&command_meta, "name")
                            .unwrap_or_else(|| kebab(&variant_name.to_ascii_lowercase())),
                        variant: variant_name,
                        args,
                    });
                }
                if enum_name == "Commands" {
                    commands = parsed_commands;
                } else {
                    nested_commands.insert(enum_name, parsed_commands);
                }
            }
            _ => {}
        }
    }
    if commands.is_empty() {
        bail!("args.rs is missing Commands");
    }
    Ok(RendererModel {
        structs,
        commands,
        nested_commands,
    })
}

/// Resolves the clap command identity for an args struct: the subcommand token
/// path a config's argv renderer emits.
///
/// A top-level `Commands` variant resolves to its own token (`GwasArgs` →
/// `["gwas"]`); args owned by a nested subcommand enum resolve through the
/// parent group (`ExperimentalCommands::Mr` → `["experimental", "mr"]`), one
/// nesting level deep, which is all the CLI has. The walk mirrors the parent
/// lookup `renderer_manifest` performs when emitting nested argv renderers, so
/// resolution and rendering cannot disagree about a command's tokens.
///
/// - `model`: the parsed `args.rs` renderer model.
/// - `args`: the args struct name (e.g. `"MrArgs"`).
///
/// Returns the command token path, or an error if the struct belongs to no
/// command or to more than one.
pub(crate) fn resolve_command(model: &RendererModel, args: &str) -> Result<Vec<String>> {
    let top_level: Vec<&RenderCommand> = model
        .commands
        .iter()
        .filter(|command| command.args.as_deref() == Some(args))
        .collect();
    let nested: Vec<(&str, &RenderCommand)> = model
        .nested_commands
        .iter()
        .flat_map(|(enum_name, commands)| {
            commands
                .iter()
                .filter(|command| command.args.as_deref() == Some(args))
                .map(|command| (enum_name.as_str(), command))
        })
        .collect();
    match (top_level.as_slice(), nested.as_slice()) {
        ([command], []) => Ok(vec![command.command.clone()]),
        ([], [(enum_name, command)]) => {
            let parent = nested_parent_command(model, enum_name)?;
            Ok(vec![parent.command.clone(), command.command.clone()])
        }
        _ => bail!(
            "{args} must be the args of exactly one clap command; found {} top-level and {} nested matches",
            top_level.len(),
            nested.len()
        ),
    }
}

/// The top-level clap command whose args struct carries `enum_name` as a
/// `#[command(subcommand)]` field: the parent step of a nested command's token
/// path (`ExperimentalCommands` lives in `ExperimentalArgs`, so its children
/// resolve under the `experimental` command).
///
/// - `model`: the parsed `args.rs` renderer model.
/// - `enum_name`: the nested subcommand enum (e.g. `"ExperimentalCommands"`).
pub(crate) fn nested_parent_command<'a>(
    model: &'a RendererModel,
    enum_name: &str,
) -> Result<&'a RenderCommand> {
    let parent_args = model
        .structs
        .iter()
        .find(|(_, parent)| {
            parent
                .fields
                .iter()
                .any(|field| field.subcommand && field.ty.replace(' ', "") == enum_name)
        })
        .map(|(name, _)| name.as_str())
        .with_context(|| format!("nested subcommand enum {enum_name} has no parent args struct"))?;
    model
        .commands
        .iter()
        .find(|command| command.args.as_deref() == Some(parent_args))
        .with_context(|| format!("nested subcommand enum {enum_name} has no root command"))
}

/// Cross-checks the tool table's declared command identities against the parsed
/// clap model and the uniqueness of tool names. Called on every codegen run so
/// a renamed or moved subcommand fails the build loudly instead of leaving the
/// table — and, in later tasks, the surfaces generated from it — silently
/// stale. Generated bytes are unaffected: they come from the parsed model.
///
/// - `model`: the parsed `crates/empiroar/src/cli/args.rs` renderer model.
pub(crate) fn validate_tool_commands(model: &RendererModel) -> Result<()> {
    let mut names = BTreeSet::new();
    for tool in TOOLS {
        // Bind the owned resolution before borrowing it: the `&str` view must
        // outlive the comparison below.
        let resolved_tokens = resolve_command(model, tool.args)?;
        let resolved: Vec<&str> = resolved_tokens.iter().map(String::as_str).collect();
        let expected: Vec<&str> = tool.command.to_vec();
        if resolved != expected {
            bail!(
                "{} claims command {:?} but args.rs resolves {} to {:?}",
                tool.config,
                expected,
                tool.args,
                resolved
            );
        }
        if !names.insert(tool.name()) {
            bail!("duplicate tool name {}", tool.name());
        }
    }
    Ok(())
}

/// Cross-checks the tool table's reader-input column against the parsed clap
/// model and the stub's importable reader types. Called on every codegen run
/// beside [`validate_tool_commands`]: the column is hand-maintained data about
/// the Python side, so a renamed field, a list-valued or enum field the
/// extraction cannot handle, or a reader the stub cannot name must fail the
/// build loudly instead of rendering a wrong stub union or constructor
/// `extract_input_path` / `merge_supplied_provenance` call.
///
/// Arguments:
/// - `tools`: the table rows to validate (the real `TOOLS`, or a synthetic
///   slice in tests);
/// - `structs`: projected args fields keyed by args struct name, as
///   [`parse_args_structs`] returns.
///
/// Bails, naming config, field, and reader, when a row's field is not a
/// projected `Kind::Direct` `String` / `Option < String >` field, is `output`,
/// names a reader outside [`INPUT_READERS`] or outside the table's `results`
/// column (the stub imports reader types only from there), has an empty or
/// duplicated reader list, or duplicates a field within a row.
pub(crate) fn validate_reader_inputs(
    tools: &[ToolDescriptor],
    structs: &BTreeMap<String, Vec<ArgField>>,
) -> Result<()> {
    // The stub imports reader types from TOOLS.results only, so a union
    // naming anything else would render an unresolvable import.
    let stub_readers: BTreeSet<&str> = tools.iter().filter_map(|tool| tool.results).collect();
    for tool in tools {
        let fields = structs.get(tool.args).with_context(|| {
            format!(
                "{} reader-input rows project from {}, which the parsed model does not declare",
                tool.config, tool.args
            )
        })?;
        let mut annotated = BTreeSet::new();
        for input in tool.inputs {
            if input.readers.is_empty() {
                bail!(
                    "{} declares reader input '{}' with no readers",
                    tool.config,
                    input.field
                );
            }
            if !annotated.insert(input.field) {
                bail!(
                    "{} annotates '{}' as a reader input more than once",
                    tool.config,
                    input.field
                );
            }
            let field = fields
                .iter()
                .find(|field| field.name == input.field)
                .with_context(|| {
                    format!(
                        "{} annotates '{}' as a reader input, but {} has no such projected \
                         field",
                        tool.config, input.field, tool.args
                    )
                })?;
            // The planned extraction resolves one value to one path string.
            // A Csv/Map/enum field would need element-wise or enum-aware
            // handling, so extending the column to one must be a deliberate
            // design change, not a table edit that quietly renders a wrong
            // stub union.
            if !matches!(field.kind(), Kind::Direct) {
                bail!(
                    "{} annotates '{}' as a reader input, but its args.rs kind is {:?}, not \
                     Direct",
                    tool.config,
                    input.field,
                    field.kind()
                );
            }
            if !matches!(field.ty.as_str(), "String" | "Option < String >") {
                bail!(
                    "{} annotates '{}' as a reader input, but its type is {} (only String and \
                     Option < String > fields can accept a reader)",
                    tool.config,
                    input.field,
                    field.ty
                );
            }
            if input.field == "output" {
                bail!(
                    "{} annotates 'output' as a reader input; output is never an upstream \
                     artifact",
                    tool.config
                );
            }
            let mut readers = BTreeSet::new();
            for reader in input.readers {
                if !readers.insert(*reader) {
                    bail!(
                        "{} reader input '{}' names '{}' more than once",
                        tool.config,
                        input.field,
                        reader
                    );
                }
                if !INPUT_READERS.contains(reader) {
                    bail!(
                        "{} reader input '{}' names '{}', which is not in INPUT_READERS; add \
                         the reader implementing __empiroar_input__ to that closed set first",
                        tool.config,
                        input.field,
                        reader
                    );
                }
                if !stub_readers.contains(reader) {
                    bail!(
                        "{} reader input '{}' names '{}', which no tool row carries as its \
                         results reader; the generated stub imports reader types from the \
                         results column only",
                        tool.config,
                        input.field,
                        reader
                    );
                }
            }
        }
    }
    Ok(())
}

fn render_field(field: &RenderField) -> String {
    let name = &field.name;
    let flag = format!("--{}", field.long);
    if field.flatten {
        return format!("self.{name}.append_argv_tokens(tokens)?;");
    }
    if field.subcommand {
        return format!("self.{name}.append_argv_tokens(tokens)?;");
    }
    if field.value_enum && field.ty.replace(' ', "").starts_with("Option<") {
        return format!(
            "if let Some(value) = &self.{name} {{ push_value_enum(tokens, \"{flag}\", value); }}"
        );
    }
    if field.value_enum {
        return format!("push_value_enum(tokens, \"{flag}\", &self.{name});");
    }
    let compact_ty = field.ty.replace(' ', "");
    match field.action {
        RenderAction::SetTrue => {
            format!("if self.{name} {{ tokens.push(\"{flag}\".to_string()); }}")
        }
        RenderAction::Append if compact_ty.starts_with("Option<Vec<") => format!(
            "if let Some(values) = &self.{name} {{ let mut values = values.clone(); values.sort(); for value in values {{ push_value(tokens, \"{flag}\", value); }} }}"
        ),
        // `--concat-samples` order is the cohort order. Sorting it would
        // concatenate a different sample axis than the caller named.
        RenderAction::Append if name == "concat_samples" => {
            format!("for value in &self.{name} {{ push_value(tokens, \"{flag}\", value); }}")
        }
        RenderAction::Append => format!(
            "{{ let mut values = self.{name}.clone(); values.sort(); for value in values {{ push_value(tokens, \"{flag}\", value); }} }}"
        ),
        RenderAction::Set if compact_ty.starts_with("Option<") => format!(
            "if let Some(value) = &self.{name} {{ push_value(tokens, \"{flag}\", value); }}"
        ),
        RenderAction::Set => format!("push_value(tokens, \"{flag}\", &self.{name});"),
    }
}

fn populated(field: &RenderField) -> String {
    let ty = field.ty.replace(' ', "");
    if ty.starts_with("Option<") {
        format!("self.{}.is_some()", field.name)
    } else if ty.starts_with("Vec<") {
        format!("!self.{}.is_empty()", field.name)
    } else if ty == "bool" {
        format!("self.{}", field.name)
    } else {
        "true".into()
    }
}

fn fixture_value(field: &RenderField) -> &'static str {
    match field.name.as_str() {
        "clump_mode" | "prune_mode" => return "parallel",
        "output_layout" => return "flat",
        "decline_recording" => return "per-pair",
        "metrics" => return "r2,dprime",
        "trait_type" => return "quantitative",
        "locus_strategy" => return "adaptive",
        "gram_strategy" => return "shared-corrected",
        "solver" => return "randomized",
        "missingness" => return "per-pair",
        "score_scaling" => return "raw",
        "compute_mode" => return "dense",
        "output_formats" => return "gcta-sp,saige-mtx",
        "dense_fast_path" => return "auto",
        "r2_bound_skip" => return "fast",
        "ld_pack_mode" => return "all",
        // The VCF policy vocabularies, keyed by field rather than type: each fixture
        // is deliberately a NON-default member, so a round-trip that quietly fell
        // back to the default would fail the alignment test instead of passing it.
        "vcf_multiallelic" => return "first-alt-only",
        "vcf_symbolic_alt" => return "skip",
        "vcf_unknown_contig" => return "skip",
        "vcf_ploidy" => return "haploid-as-missing",
        "vcf_half_call" => return "reference",
        "vcf_index_cache" => return "read-only",
        "vcf_remote_access" => return "stage",
        // `--hard-calls` has no default; `dosage` is the member that takes the
        // threshold most likely to be mis-rendered.
        "hard_calls" => return "dosage",
        "memory_budget" => return "2",
        // The BGEN vocabularies, same discipline: every fixture is a NON-default
        // member so a round-trip that fell back to the default would fail.
        "bgen_symbolic_allele" => return "skip",
        "bgen_index_cache" => return "read-only",
        "bgen_remote_access" => return "stage",
        "bgen_compression" => return "zstd",
        // The PGEN vocabulary, same discipline: a NON-default member, so a
        // round-trip that fell back to the default would fail rather than pass.
        "pgen_remote_access" => return "stage",
        // Non-default on purpose: `firth` is the clap default.
        "binary_correction" => return "spa",
        // Non-default on purpose: `beta-se` and `max` are the clap defaults.
        "zscore_source" => return "signed-p",
        "sample_size" => return "effective",
        // Non-default on purpose: `null-if-ambiguous` is the clap default.
        "missing_policy" => return "default-if-any-missing",
        // Non-default on purpose: the clap default omits FisherExact, so a
        // round-trip that silently fell back to it would pass rather than fail.
        "meta_regression_types" | "regression_types" => return "ScoreTest,FisherExact",
        _ => {}
    }
    match field
        .ty
        .replace(' ', "")
        .trim_start_matches("Option<")
        .trim_start_matches("Vec<")
        .trim_end_matches('>')
    {
        "usize" | "u64" | "u32" | "u16" | "u8" | "i64" | "i32" => "2",
        "f64" | "f32" => "0.5",
        "bool" => "false",
        "InputFormat" => "roar",
        // A non-default member on purpose: `roar` is the default, so a round-trip
        // that silently fell back to it would pass the alignment test rather than
        // fail it.
        "OutputFormat" => "plink",
        "ReferenceUnalignedVariants" => "keep",
        "BimRefAllele" => "unknown",
        "GenotypeColumnCompression" => "zstd",
        "WriteMode" => "error-if-exists",
        "LdMetrics" => "r2",
        "DenseFastPath" => "auto",
        "R2BoundSkip" => "fast",
        "PackMode" => "all",
        "PruneMode" | "ClumpMode" => "parallel",
        _ => "fixture",
    }
}

#[derive(Clone, Default)]
struct FixtureFields {
    tokens: Vec<String>,
    cfg_attrs: Vec<String>,
}

fn fixture_field_sets(name: &str, model: &RendererModel) -> Result<Vec<FixtureFields>> {
    let item = model
        .structs
        .get(name)
        .with_context(|| format!("missing renderer struct {name}"))?;
    let conflict_targets = item
        .fields
        .iter()
        .flat_map(|field| field.conflicts.iter())
        .collect::<BTreeSet<_>>();
    let mut field_sets = vec![FixtureFields::default()];
    for field in &item.fields {
        let additions = if field.flatten {
            fixture_field_sets(&field.ty.replace(' ', ""), model)?
        } else if field.subcommand {
            let commands = model
                .nested_commands
                .get(&field.ty.replace(' ', ""))
                .with_context(|| format!("missing nested subcommand enum {}", field.ty))?;
            let mut variants = Vec::new();
            for command in commands {
                let field_sets = match &command.args {
                    Some(args) => fixture_field_sets(args, model)?,
                    None => vec![FixtureFields::default()],
                };
                for fields in field_sets {
                    let mut tokens = vec![format!("\"{}\".into()", command.command)];
                    tokens.extend(fields.tokens);
                    let mut cfg_attrs = command.cfg_attrs.clone();
                    cfg_attrs.extend(fields.cfg_attrs);
                    variants.push(FixtureFields { tokens, cfg_attrs });
                }
            }
            variants
        } else if conflict_targets.contains(&field.name) {
            vec![FixtureFields::default()]
        } else if field.action == RenderAction::SetTrue {
            vec![FixtureFields {
                tokens: vec![format!("\"--{}\".into()", field.long)],
                ..FixtureFields::default()
            }]
        } else {
            vec![FixtureFields {
                tokens: vec![
                    format!("\"--{}\".into()", field.long),
                    format!("\"{}\".into()", fixture_value(field)),
                ],
                ..FixtureFields::default()
            }]
        };
        field_sets = field_sets
            .into_iter()
            .flat_map(|prefix| {
                additions.iter().map(move |addition| {
                    let mut fields = prefix.clone();
                    fields.tokens.extend(addition.tokens.iter().cloned());
                    fields.cfg_attrs.extend(addition.cfg_attrs.iter().cloned());
                    fields
                })
            })
            .collect();
    }
    Ok(field_sets)
}

fn manifest_fields(
    name: &str,
    model: &RendererModel,
    flattened: bool,
    owner: &str,
) -> Result<Vec<(String, RenderField, bool)>> {
    let item = model
        .structs
        .get(name)
        .with_context(|| format!("missing renderer struct {name}"))?;
    let mut fields = Vec::new();
    for field in &item.fields {
        if field.flatten {
            fields.extend(manifest_fields(
                &field.ty.replace(' ', ""),
                model,
                true,
                owner,
            )?);
        } else if field.subcommand {
            let commands = model
                .nested_commands
                .get(&field.ty.replace(' ', ""))
                .with_context(|| format!("missing nested subcommand enum {}", field.ty))?;
            for command in commands {
                if let Some(args) = &command.args {
                    fields.extend(manifest_fields(args, model, false, args)?);
                }
            }
        } else {
            fields.push((owner.to_string(), field.clone(), flattened));
        }
    }
    Ok(fields)
}

pub(crate) fn renderer_manifest(source: &str) -> Result<String> {
    let model = parse_renderer_model(source)?;
    let mut output = String::from("// @generated by cargo xtask codegen; do not edit.\n");
    for (name, item) in &model.structs {
        if !model
            .commands
            .iter()
            .any(|command| command.args.as_deref() == Some(name))
            && !model
                .nested_commands
                .values()
                .flatten()
                .any(|command| command.args.as_deref() == Some(name))
            && !model.structs.values().any(|parent| {
                parent.fields.iter().any(|field| {
                    (field.flatten || field.subcommand) && field.ty.replace(' ', "") == *name
                })
            })
        {
            continue;
        }
        for cfg in &item.cfg_attrs {
            output.push_str(cfg);
            output.push('\n');
        }
        output.push_str(&format!("impl CliArgv for {name} {{ fn append_argv_tokens(&self, tokens: &mut Vec<String>) -> Result<(), ArgvRenderError> {{"));
        for field in &item.fields {
            for conflict in &field.conflicts {
                let other = item
                    .fields
                    .iter()
                    .find(|candidate| candidate.name == *conflict)
                    .with_context(|| {
                        format!(
                            "{name}.{} conflicts with unknown field {conflict}",
                            field.name
                        )
                    })?;
                output.push_str(&format!(
                    "if {} && {} {{ return Err(ArgvRenderError::ConflictingArguments {{ left: \"--{}\", right: \"--{}\" }}); }}",
                    populated(field), populated(other), field.long, other.long
                ));
            }
        }
        for field in &item.fields {
            output.push_str(&render_field(field));
        }
        output.push_str("Ok(()) } }\n");
        if let Some(command) = model
            .commands
            .iter()
            .find(|command| command.args.as_deref() == Some(name))
        {
            for cfg in &command.cfg_attrs {
                output.push_str(cfg);
                output.push('\n');
            }
            output.push_str(&format!("impl {name} {{ pub fn to_argv_tokens(&self, threads: Option<usize>, log_flags: GlobalLogFlags<'_>) -> Result<Vec<String>, ArgvRenderError> {{ command_tokens(threads, log_flags, \"{}\", self) }} }}\n", command.command));
        }
        for (enum_name, nested) in &model.nested_commands {
            let Some(command) = nested
                .iter()
                .find(|command| command.args.as_deref() == Some(name))
            else {
                continue;
            };
            let parent = model
                .structs
                .iter()
                .find(|(_, parent)| {
                    parent
                        .fields
                        .iter()
                        .any(|field| field.subcommand && field.ty.replace(' ', "") == *enum_name)
                })
                .and_then(|(parent_name, _)| {
                    model
                        .commands
                        .iter()
                        .find(|top| top.args.as_deref() == Some(parent_name))
                })
                .with_context(|| format!("nested command {enum_name} has no root command"))?;
            for cfg in &item.cfg_attrs {
                output.push_str(cfg);
                output.push('\n');
            }
            output.push_str(&format!("impl {name} {{ pub fn to_argv_tokens(&self, threads: Option<usize>, log_flags: GlobalLogFlags<'_>) -> Result<Vec<String>, ArgvRenderError> {{ let mut tokens = command_only_tokens(threads, log_flags, \"{}\"); tokens.push(\"{}\".to_string()); self.append_argv_tokens(&mut tokens)?; Ok(tokens) }} }}\n", parent.command, command.command));
        }
    }
    for (enum_name, commands) in &model.nested_commands {
        let referenced = model.structs.values().any(|item| {
            item.fields
                .iter()
                .any(|field| field.subcommand && field.ty.replace(' ', "") == *enum_name)
        });
        if !referenced {
            continue;
        }
        if let Some(parent) = model.structs.values().find(|item| {
            item.fields
                .iter()
                .any(|field| field.subcommand && field.ty.replace(' ', "") == *enum_name)
        }) {
            for cfg in &parent.cfg_attrs {
                output.push_str(cfg);
                output.push('\n');
            }
        }
        output.push_str(&format!("impl {enum_name} {{ fn append_argv_tokens(&self, tokens: &mut Vec<String>) -> Result<(), ArgvRenderError> {{ match self {{"));
        for command in commands {
            for cfg in &command.cfg_attrs {
                output.push_str(cfg);
            }
            match &command.args {
                Some(_) => output.push_str(&format!("{enum_name}::{}(args) => {{ tokens.push(\"{}\".to_string()); args.append_argv_tokens(tokens) }},", command.variant, command.command)),
                None => output.push_str(&format!("{enum_name}::{} => {{ tokens.push(\"{}\".to_string()); Ok(()) }},", command.variant, command.command)),
            }
        }
        output.push_str("} } }\n");
    }
    output.push_str("impl Commands { pub fn to_argv_tokens(&self, threads: Option<usize>, log_flags: GlobalLogFlags<'_>) -> Result<Vec<String>, ArgvRenderError> { match self {");
    for command in &model.commands {
        for cfg in &command.cfg_attrs {
            output.push_str(cfg);
        }
        match &command.args {
            Some(_) => output.push_str(&format!(
                "Commands::{}(args) => args.to_argv_tokens(threads, log_flags),",
                command.variant
            )),
            None => output.push_str(&format!(
                "Commands::{} => Ok(command_only_tokens(threads, log_flags, \"{}\")),",
                command.variant, command.command
            )),
        }
    }
    output.push_str("} } }\n");
    output.push_str(
        "#[cfg(test)] pub(crate) fn generated_roundtrip_fixtures() -> Vec<Vec<String>> { vec![",
    );
    for command in &model.commands {
        let Some(args) = &command.args else { continue };
        for fields in fixture_field_sets(args, &model)? {
            // Every fixture needs its own gate, including the gates of the
            // nested commands it selects.
            for cfg in command.cfg_attrs.iter().chain(&fields.cfg_attrs) {
                output.push_str(cfg);
            }
            let mut tokens = vec![
                "\"empiroar\".into()".to_string(),
                "\"--threads\".into()".to_string(),
                "\"2\".into()".to_string(),
                format!("\"{}\".into()", command.command),
            ];
            tokens.extend(fields.tokens);
            output.push_str(&format!("vec![{}],", tokens.join(",")));
        }
    }
    output.push_str("] }\n");
    output.push_str("#[cfg(test)] pub(crate) fn generated_supported_commands() -> Vec<&'static str> { let mut commands = Vec::new();");
    for command in &model.commands {
        for cfg in &command.cfg_attrs {
            output.push_str(cfg);
        }
        output.push_str(&format!("commands.push(\"{}\");", command.command));
    }
    output.push_str("commands }\n");
    output.push_str(
        "#[cfg(test)] pub(crate) const GENERATED_ARGV_MANIFEST: &[RendererArgManifest] = &[",
    );
    for command in &model.commands {
        let Some(args) = &command.args else { continue };
        for (owner, field, flattened) in manifest_fields(args, &model, false, args)? {
            // The field's own struct, not the parent command. A nested
            // experimental arm compiles under its own feature; the parent
            // group's `any(...)` gate would name that arm's fields in a
            // build that did not compile them.
            let cfg_source = model
                .structs
                .get(owner.as_str())
                .map(|item| &item.cfg_attrs);
            let cfgs = cfg_source.unwrap_or(&command.cfg_attrs);
            for cfg in cfgs {
                output.push_str(cfg);
            }
            let action = match field.action {
                RenderAction::Set => "Set",
                RenderAction::SetTrue => "SetTrue",
                RenderAction::Append => "Append",
            };
            output.push_str(&format!(
                "RendererArgManifest {{ args_type: \"{owner}\", id: \"{}\", long: \"{}\", action: \"{action}\", hidden: {}, flattened: {flattened} }},",
                field.name, field.long, field.hidden
            ));
        }
    }
    output.push_str("];\n");
    let parsed = syn::parse_file(&output).context("parse generated argv Rust")?;
    let extractors =
        syn::parse_file(&occurrence_extractors(&model)?).context("parse occurrence extractors")?;
    // Append the occurrence extractors after the renderer manifest.
    Ok(format!(
        "{}{}",
        prettyplease::unparse(&parsed),
        prettyplease::unparse(&extractors)
    ))
}

/// Field names a command's occurrence set can contain: every clap id the
/// renderer walks, minus the global/annotation allowlist. Flattened structs
/// contribute their own fields; a nested subcommand is not itself a parameter.
fn occurrence_ids(name: &str, model: &RendererModel) -> Result<Vec<String>> {
    let item = model
        .structs
        .get(name)
        .with_context(|| format!("missing occurrence struct {name}"))?;
    let mut ids = Vec::new();
    for field in &item.fields {
        if field.flatten {
            ids.extend(occurrence_ids(&field.ty.replace(' ', ""), model)?);
        } else if !field.subcommand && !occurrence_excluded(&field.name) {
            ids.push(field.name.clone());
        }
    }
    Ok(ids)
}

/// `occurrences` on each `TOOLS` args struct, plus the free functions a later
/// agent calls when it has `ArgMatches` and not the args value. Ids come from
/// the same clap model as the argv renderer, so a new flag cannot omit itself.
fn occurrence_extractors(model: &RendererModel) -> Result<String> {
    let mut output = String::from(
        "pub const OCCURRENCE_EXCLUSIONS: &[&str] = &[\"threads\", \"log\", \"no_log\", \"quiet\", \"run_id\", \"description\", \"tags\"];\n",
    );
    output.push_str(
        "pub fn command_line_occurrence(matches: &clap::ArgMatches, id: &str) -> bool { \
         matches.contains_id(id) && matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine) }\n",
    );
    output.push_str(
        "fn insert_occurrence(set: &mut std::collections::BTreeSet<&'static str>, matches: &clap::ArgMatches, id: &'static str) { \
         if command_line_occurrence(matches, id) { set.insert(id); } }\n",
    );
    for tool in TOOLS {
        let Some(item) = model.structs.get(tool.args) else {
            continue;
        };
        // Gate on the args struct, not the Python config: `MrArgs` compiles
        // under `causal-inference`, while `MrConfig` uses `experimental`.
        let cfg = item
            .cfg_attrs
            .iter()
            .map(|attr| format!("{attr}\n"))
            .collect::<String>();
        let ids = occurrence_ids(tool.args, model)?;
        let inserts = ids
            .iter()
            .map(|id| format!("insert_occurrence(&mut set, matches, \"{id}\");"))
            .collect::<Vec<_>>()
            .join(" ");
        let function = format!("{}_occurrences", tool.name().replace('-', "_"));
        // The method takes `&self` so a later agent writes `args.occurrences(&matches)`.
        // The value is unused: presence lives only on `ArgMatches`, which `Cli::parse`
        // drops. The free function is the call that does not need a dummy args value.
        output.push_str(&format!(
            "{cfg}impl {} {{ pub fn occurrences(&self, matches: &clap::ArgMatches) -> std::collections::BTreeSet<&'static str> {{ \
             let _ = self; {function}(matches) }} }}\n",
            tool.args
        ));
        output.push_str(&format!(
            "{cfg}pub fn {function}(matches: &clap::ArgMatches) -> std::collections::BTreeSet<&'static str> {{ \
             let mut set = std::collections::BTreeSet::new(); {inserts} set }}\n"
        ));
    }
    Ok(output)
}

/// Re-exports the occurrence extractors out of the private generated module.
/// Cfg attributes are prettyprinted so token-stream spaces do not survive.
pub(crate) fn occurrence_reexports(model: &RendererModel) -> String {
    let mut output = String::from(
        "pub use generated::command_line_occurrence;\npub use generated::OCCURRENCE_EXCLUSIONS;\n",
    );
    for tool in TOOLS {
        let function = format!("{}_occurrences", tool.name().replace('-', "_"));
        // The args struct's own feature, not the experimental config gate:
        // `MrConfig` is `experimental`, while `MrArgs` is `causal-inference`.
        if let Some(item) = model.structs.get(tool.args) {
            for cfg in &item.cfg_attrs {
                output.push_str(cfg);
                output.push('\n');
            }
        }
        output.push_str(&format!("pub use generated::{function};\n"));
    }
    let parsed = syn::parse_file(&output).expect("occurrence re-exports must parse");
    format!(
        "// @generated by cargo xtask codegen; do not edit.\n// Re-exports the occurrence extractors out of the private generated module.\n{}",
        prettyplease::unparse(&parsed)
    )
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AliasSource {
    Default,
    Canonical,
    Deprecated,
}

#[cfg(test)]
pub(crate) fn resolve_alias_presence(
    canonical: bool,
    deprecated: bool,
) -> std::result::Result<AliasSource, &'static str> {
    match (canonical, deprecated) {
        (true, true) => Err("canonical and deprecated names cannot be supplied together"),
        (true, false) => Ok(AliasSource::Canonical),
        (false, true) => Ok(AliasSource::Deprecated),
        (false, false) => Ok(AliasSource::Default),
    }
}

fn attr_flag(attr: &syn::Attribute, name: &str) -> bool {
    if !attr.path().is_ident("arg") {
        return false;
    }
    attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
        .map(|items| items.iter().any(|meta| match meta {
            Meta::Path(path) => path.is_ident(name),
            Meta::NameValue(value) if value.path.is_ident(name) => {
                !matches!(value.value, Expr::Lit(ref value) if matches!(value.lit, Lit::Bool(ref value) if !value.value))
            }
            _ => false,
        }))
        .unwrap_or(false)
}

fn field_default(attrs: &[syn::Attribute]) -> (Option<String>, bool) {
    for attr in attrs {
        if !attr.path().is_ident("arg") {
            continue;
        }
        if let Ok(items) = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated) {
            for item in items {
                let Meta::NameValue(value) = item else {
                    continue;
                };
                if value.path.is_ident("default_value_t") || value.path.is_ident("default_value") {
                    let default_is_string = matches!(
                        &value.value,
                        Expr::Lit(value) if matches!(&value.lit, Lit::Str(_))
                    );
                    return (
                        Some(value.value.to_token_stream().to_string()),
                        default_is_string,
                    );
                }
            }
        }
    }
    (None, false)
}

fn suppressed(args: &str, field: &str) -> bool {
    if occurrence_skip_field(field) {
        return true;
    }
    matches!(
        (args, field),
        ("GwasArgs", "num_compaction_workers")
            | ("PcaArgs", "no_gram_free")
            | ("PhenoAssocArgs", "predictor_list" | "response_list")
            | (
                "LdPruneArgs",
                "resource_profile"
                    | "resource_profile_interval"
                    | "resource_profile_output_timeseries"
            )
    )
}

fn declared_field(owner: &str, field: syn::Field) -> Option<DeclaredField> {
    let name = field.ident.as_ref()?.to_string();
    let is_public = matches!(field.vis, Visibility::Public(_));
    // Run IDs are hidden from CLI help but remain part of the Python API.
    let hidden_from_python = field.attrs.iter().any(|attr| attr_flag(attr, "hide"))
        && (owner, name.as_str()) != ("RunAnnotationArgs", "run_id");
    if !is_public || hidden_from_python || suppressed(owner, &name) {
        return None;
    }
    let ty = field.ty.to_token_stream().to_string();
    if has_meta(&metas(&field.attrs, "command"), "flatten") {
        return Some(DeclaredField::Flatten(FlattenStep {
            field: name,
            ty: ty.replace(' ', ""),
        }));
    }
    let (default, default_is_string) = field_default(&field.attrs);
    let literals = metas(&field.attrs, "arg")
        .into_iter()
        .find_map(|meta| match meta {
            Meta::NameValue(value) if value.path.is_ident("value_parser") => match value.value {
                Expr::Array(array) => array
                    .elems
                    .into_iter()
                    .map(|expr| match expr {
                        Expr::Lit(syn::ExprLit {
                            lit: Lit::Str(s), ..
                        }) => Some(s.value()),
                        _ => None,
                    })
                    .collect(),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or_default();
    Some(DeclaredField::Arg(ArgField {
        name,
        ty,
        default,
        default_is_string,
        owner: owner.into(),
        flatten_path: Vec::new(),
        summary: doc_summary(&field.attrs),
        literals,
    }))
}

/// First paragraph of a `///` comment, joined into one line.
fn doc_summary(attrs: &[syn::Attribute]) -> Option<String> {
    let lines = attrs.iter().filter_map(|attr| {
        let Meta::NameValue(value) = &attr.meta else {
            return None;
        };
        if !value.path.is_ident("doc") {
            return None;
        }
        let Expr::Lit(value) = &value.value else {
            return None;
        };
        let Lit::Str(value) = &value.lit else {
            return None;
        };
        Some(value.value().trim().to_string())
    });
    let paragraph = lines
        .skip_while(|line| line.is_empty())
        .take_while(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    (!paragraph.is_empty()).then_some(paragraph)
}

/// `ValueEnum` spellings for every enum args.rs declares, keyed by its name.
///
/// Clap's default is kebab-case of the variant; `#[clap(rename_all = "lower")]`
/// or `"lowercase"` lowercases it, and `#[value(name = "..")]` overrides one
/// variant. `#[value(skip)]` variants are not accepted on the command line.
pub(crate) fn parse_value_enums(file: &syn::File) -> BTreeMap<String, Vec<String>> {
    file.items
        .iter()
        .filter_map(|item| {
            let Item::Enum(item) = item else { return None };
            let derives_value_enum = item
                .attrs
                .iter()
                .filter(|attr| attr.path().is_ident("derive"))
                .filter_map(|attr| {
                    attr.parse_args_with(Punctuated::<syn::Path, Token![,]>::parse_terminated)
                        .ok()
                })
                .flatten()
                .any(|path| {
                    path.segments
                        .last()
                        .is_some_and(|last| last.ident == "ValueEnum")
                });
            if !derives_value_enum {
                return None;
            }
            let lowercase = [metas(&item.attrs, "clap"), metas(&item.attrs, "value")]
                .concat()
                .iter()
                .any(|meta| {
                    meta_string(std::slice::from_ref(meta), "rename_all")
                        .is_some_and(|rule| matches!(rule.as_str(), "lower" | "lowercase"))
                });
            let values = item
                .variants
                .iter()
                .filter(|variant| !has_meta(&metas(&variant.attrs, "value"), "skip"))
                .map(|variant| {
                    meta_string(&metas(&variant.attrs, "value"), "name").unwrap_or_else(|| {
                        let ident = variant.ident.to_string();
                        if lowercase {
                            ident.to_ascii_lowercase()
                        } else {
                            kebab_case_ident(&ident)
                        }
                    })
                })
                .collect();
            Some((item.ident.to_string(), values))
        })
        .collect()
}

pub(crate) fn kebab_case_ident(ident: &str) -> String {
    let mut out = String::new();
    for (index, ch) in ident.chars().enumerate() {
        if ch.is_ascii_uppercase() && index > 0 {
            out.push('-');
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

/// Inlines every `#[command(flatten)]` struct at its declaration position, recursively.
fn project_fields(
    name: &str,
    declared: &BTreeMap<String, Vec<DeclaredField>>,
    path: &[FlattenStep],
) -> Result<Vec<ArgField>> {
    let fields = declared
        .get(name)
        .with_context(|| format!("flattened struct {name} is not declared in args.rs"))?;
    let mut projected = Vec::new();
    for field in fields {
        match field {
            DeclaredField::Arg(field) => projected.push(ArgField {
                flatten_path: path.to_vec(),
                ..field.clone()
            }),
            DeclaredField::Flatten(step) => {
                let nested = [path, std::slice::from_ref(step)].concat();
                projected.extend(project_fields(&step.ty, declared, &nested)?);
            }
        }
    }
    Ok(projected)
}

pub(crate) fn parse_args_structs(source: &str) -> Result<BTreeMap<String, Vec<ArgField>>> {
    let file = syn::parse_file(source).context("parse args.rs")?;
    let value_enums = parse_value_enums(&file);
    let wanted = TOOLS.iter().map(|tool| tool.args).collect::<BTreeSet<_>>();
    let mut declared = BTreeMap::new();
    for item in file.items {
        let Item::Struct(item) = item else { continue };
        let name = item.ident.to_string();
        let Fields::Named(fields) = item.fields else {
            if wanted.contains(name.as_str()) {
                bail!("{name} must have named fields");
            }
            continue;
        };
        let parsed = fields
            .named
            .into_iter()
            .filter_map(|field| declared_field(&name, field))
            .collect::<Vec<_>>();
        declared.insert(name, parsed);
    }
    let missing = wanted
        .iter()
        .filter(|args| !declared.contains_key(**args))
        .copied()
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        bail!(
            "args.rs is missing direct projection structs: {}",
            missing.join(", ")
        );
    }
    let mut structs = BTreeMap::new();
    // Conditional loci is hand-written in PyO3, but its string choices still
    // come from clap for the stub.
    let wanted = wanted.into_iter().chain(
        declared
            .contains_key("GwasConditionalLociArgs")
            .then_some("GwasConditionalLociArgs"),
    );
    for args in wanted {
        let mut fields = project_fields(args, &declared, &[])?;
        for field in &mut fields {
            match field.kind() {
                Kind::Enum(path, _) => {
                    // The generated Rust tests check these lists against ValueEnum.
                    let local = path.strip_prefix("empiroar::cli::args::").unwrap_or("");
                    field.literals = match path {
                        "empiroar::ld::parquet_ld::LdMetrics" => {
                            vec!["r2".into(), "r2,dprime".into()]
                        }
                        "empiroar::vcf::MultiallelicPolicy" => {
                            vec!["split".into(), "first-alt-only".into(), "error".into()]
                        }
                        _ => value_enums.get(local).cloned().unwrap_or_default(),
                    };
                }
                Kind::FromStrEnum(_, _, spellings) => {
                    field.literals = spellings.iter().map(|s| s.to_string()).collect();
                }
                _ => {}
            }
        }
        let mut names = BTreeSet::new();
        if let Some(duplicate) = fields.iter().find(|field| !names.insert(&field.name)) {
            bail!(
                "{args} projects `{}` more than once through #[command(flatten)]",
                duplicate.name
            );
        }
        structs.insert(args.to_string(), fields);
    }
    Ok(structs)
}

pub(crate) fn parse_embed_defaults(source: &str) -> Result<BTreeMap<String, String>> {
    let file = syn::parse_file(source).context("parse embed_defaults.rs")?;
    Ok(file
        .items
        .into_iter()
        .filter_map(|item| {
            let Item::Const(item) = item else {
                return None;
            };
            matches!(item.vis, Visibility::Public(_)).then(|| {
                (
                    item.ident.to_string(),
                    item.expr.to_token_stream().to_string(),
                )
            })
        })
        .collect())
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Direct,
    Csv,
    Map(&'static str),
    Enum(&'static str, &'static str),
    /// An `Option<T: ValueEnum>` with no clap default: `str | None` in Python.
    OptionalEnum(&'static str),
    /// A type parsed through its own `FromStr`: path, default spelling, and the
    /// canonical spellings the stub types as a `Literal`. A non-empty list needs
    /// the type's `ALL` constant, which a generated test checks it against; an
    /// empty list stubs as plain `str`.
    FromStrEnum(&'static str, &'static str, &'static [&'static str]),
    /// An `Option<T>` parsed through `T`'s own `FromStr`: path, and the Python
    /// types the constructor accepts. The config stores `T`'s `Display`
    /// spelling, so a bad value fails at construction and the stored value
    /// parses back to the same `T`.
    OptionalFromStr(&'static str, &'static str),
    Compression,
    IndexRegion,
}

pub(crate) fn kind(args: &str, field: &str) -> Kind {
    if matches!(
        (args, field),
        ("RunAnnotationArgs", "tags")
            | (
                "GwasArgs",
                "phenotypes" | "covariates" | "target_chromosomes"
            )
            | (
                "WgrArgs",
                "target_chromosomes" | "phenotypes" | "covariates"
            )
            | ("MetaArgs", "target_chromosomes" | "phenotypes")
            | (
                "PcaArgs" | "GrmArgs" | "LdArgs" | "LdPruneArgs",
                "target_chromosomes"
            )
            | ("KingArgs", "target_chromosomes")
            | ("ConvertArgs", "chromosomes" | "similarity_covariates")
            | ("LdClumpArgs", "phenotype" | "target_chromosomes")
            | ("PhenoAssocArgs", "predictors" | "responses" | "covariates")
            | ("VariantQcArgs", "chromosomes")
            | (
                "MrArgs",
                "traits" | "methods" | "chromosomes" | "exposures" | "outcomes"
            )
            | ("HailFilterArgs", "sample_set_id" | "phenotype_id")
    ) {
        return Kind::Csv;
    }
    match (args, field) {
        ("GwasArgs", "loco_root_override" | "sample_set")
        | ("WgrArgs", "sample_set")
        | ("SampleSetQcOverrideArgs", "variant_list_override")
        | (
            "ConvertArgs" | "LdPruneArgs" | "LdClumpArgs" | "VariantQcArgs" | "SampleQcArgs"
            | "FinemapSusiexArgs",
            "sample_set",
        ) => Kind::Map("String"),
        ("GwasArgs" | "WgrArgs", "min_case_count_override" | "min_control_count_override")
        | ("SampleSetQcOverrideArgs", "min_mac_override" | "max_mac_override") => Kind::Map("u32"),
        (
            "SampleSetQcOverrideArgs",
            "min_maf_override" | "max_maf_override" | "max_missing_override",
        ) => Kind::Map("f64"),
        (_, "write_mode") => Kind::FromStrEnum(
            "empiroar::storage::WriteMode",
            "error-if-exists",
            &["error-if-exists", "overwrite", "append-skip-existing"],
        ),
        ("GwasArgs", "binary_correction") => {
            Kind::Enum("empiroar::cli::args::BinaryCorrection", "firth")
        }
        ("FinemapSusiexArgs", "zscore_source") => {
            Kind::Enum("empiroar::cli::args::SusiexZScoreSource", "beta-se")
        }
        ("FinemapSusiexArgs", "sample_size") => {
            Kind::Enum("empiroar::cli::args::SusiexSampleSize", "max")
        }
        ("ConvertArgs", "from") => Kind::Enum("empiroar::cli::args::InputFormat", "plink"),
        ("ConvertArgs", "to") => Kind::Enum("empiroar::cli::args::OutputFormat", "roar"),
        ("ConvertArgs", "reference_unaligned_variants") => {
            Kind::Enum("empiroar::ReferenceUnalignedVariants", "keep")
        }
        ("ConvertArgs", "bim_ref_allele") => Kind::Enum("empiroar::BimRefAllele", "unknown"),
        ("ConvertArgs", "vcf_multiallelic") => {
            Kind::Enum("empiroar::vcf::MultiallelicPolicy", "split")
        }
        ("ConvertArgs", "vcf_symbolic_alt") => {
            Kind::Enum("empiroar::vcf::SymbolicAltPolicy", "error")
        }
        ("ConvertArgs", "vcf_unknown_contig") => {
            Kind::Enum("empiroar::vcf::UnknownContigPolicy", "error")
        }
        ("ConvertArgs", "vcf_ploidy") => Kind::Enum("empiroar::vcf::PloidyPolicy", "collapse"),
        ("ConvertArgs", "vcf_half_call") => Kind::Enum("empiroar::vcf::HalfCallPolicy", "missing"),
        ("ConvertArgs", "vcf_index_cache") => Kind::Enum("empiroar::vcf::SidecarPolicy", "auto"),
        ("ConvertArgs", "vcf_remote_access") => Kind::Enum("empiroar::vcf::RemoteAccess", "range"),
        ("ConvertArgs", "hard_calls") => {
            Kind::OptionalEnum("empiroar::cli::args::HardCallRuleName")
        }
        ("ConvertArgs", "bgen_symbolic_allele") => {
            Kind::Enum("empiroar::bgen::SymbolicAllelePolicy", "error")
        }
        ("ConvertArgs", "bgen_index_cache") => Kind::Enum("empiroar::bgen::SidecarPolicy", "auto"),
        ("ConvertArgs", "bgen_remote_access") => {
            Kind::Enum("empiroar::bgen::RemoteAccess", "range")
        }
        ("ConvertArgs", "bgen_compression") => Kind::Enum("empiroar::bgen::Compression", "zlib"),
        ("ConvertArgs", "pgen_remote_access") => {
            Kind::Enum("empiroar::pgen::RemoteAccess", "range")
        }
        ("LdArgs", "metrics") => Kind::Enum("empiroar::ld::parquet_ld::LdMetrics", "r2"),
        ("LdArgs" | "LdPruneArgs", "dense_fast_path") => {
            Kind::Enum("empiroar::ld::ld_prune::DenseFastPath", "auto")
        }
        ("LdArgs" | "LdPruneArgs" | "LdClumpArgs", "r2_bound_skip") => {
            Kind::Enum("empiroar::ld::ld_prune::R2BoundSkip", "exact")
        }
        ("LdArgs" | "LdPruneArgs", "ld_pack_mode") => {
            Kind::Enum("empiroar::ld::ld_prune::PackMode", "all")
        }
        ("LdPruneArgs", "prune_mode") => Kind::Enum("empiroar::ld::ld_prune::PruneMode", "greedy"),
        ("LdClumpArgs", "clump_mode") => Kind::Enum("empiroar::ld::ld_clump::ClumpMode", "greedy"),
        ("LdClumpArgs", "output_layout") => {
            Kind::Enum("empiroar::ld::ld_clump::ClumpOutputLayout", "flat")
        }
        ("MulticomboArgs", "missing_policy") => Kind::FromStrEnum(
            "empiroar::experimental::multicombo::MissingPolicy",
            "null-if-ambiguous",
            &["null-if-ambiguous", "default-if-any-missing"],
        ),
        ("MrArgs", "decline_recording") => Kind::FromStrEnum(
            "empiroar::experimental::causal_inference::DeclineRecording",
            "counts",
            &["counts", "per-pair"],
        ),
        ("GwasArgs", "memory_budget") => {
            Kind::OptionalFromStr("empiroar::gwas::run::MemoryBudget", "float | str")
        }
        ("ConvertArgs" | "VariantFilterArgs" | "SampleArgs", "genotype_compression") => {
            Kind::Compression
        }
        ("LdArgs", "index_region") => Kind::IndexRegion,
        _ => Kind::Direct,
    }
}

pub(crate) fn aliases_for(config: &str, canonical: &str) -> Vec<&'static Alias> {
    ALIASES
        .iter()
        .filter(|alias| alias.config == config && alias.canonical == canonical)
        .collect()
}
