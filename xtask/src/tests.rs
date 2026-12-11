//! Generator tests. Kept on the original `xtask` binary path via `main`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use super::pyi_stubs::{
    GENERATED_STUB_METHODS, SETTINGS_STUBS_BEGIN, SETTINGS_STUBS_END, SUMMARY_VALUE_TYPE_STUBS,
    SUPERSEDED_RUN_ENTRY_POINT_STUBS, drop_retired_class_sections, ensure_config_class_headers,
    ensure_mapping_import, ensure_results_reader_imports, ensure_supports_index_import,
    generated_pyi, migrate_tool_surface_arity, optional_parameter, render_stub_class,
};
use super::pyo3_config::{
    config_type, projection_manifest, py_default, python_type, render_config, rust_default,
};
use super::render_model::{
    ALIASES, AliasSource, ArgField, RenderAction, parse_args_structs, parse_embed_defaults,
    parse_renderer_model, parse_value_enums, renderer_manifest, resolve_alias_presence,
    resolve_command, validate_reader_inputs, validate_tool_commands,
};
use super::{
    GWAS_INPUT, ROAR_INPUT, ReaderInput, TOOLS, ToolDescriptor, WGR_INPUT, parse_codegen_options,
    tool_kind_variant, write_or_check,
};

fn minimal_defaults() -> &'static str {
    "pub const GWAS_BLOCK_SIZE: usize = 20_000;"
}

/// The table row for a config class, for tests that render one config's
/// generated surface in isolation.
fn tool_for(config: &str) -> &'static ToolDescriptor {
    TOOLS
        .iter()
        .find(|tool| tool.config == config)
        .unwrap_or_else(|| panic!("{config} missing from TOOLS"))
}

fn minimal_args() -> String {
    TOOLS
        .iter()
        .map(|tool| {
            format!(
                "pub struct {} {{ #[arg(long = \"input\")] pub input: String }}",
                tool.args
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Reads the real clap definitions the generator consumes, so table-driven
/// tests can resolve command identities against the live CLI surface rather
/// than a fixture that would drift with it.
fn workspace_args_source() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("crates/empiroar/src/cli/args.rs");
    fs::read_to_string(&path).expect("read crates/empiroar/src/cli/args.rs")
}

fn render_workspace_config(config: &str) -> String {
    let structs = parse_args_structs(&workspace_args_source()).unwrap();
    let defaults = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("crates/empiroar/src/cli/embed_defaults.rs"),
    )
    .unwrap();
    let tool = tool_for(config);
    render_config(
        tool,
        &structs[tool.args],
        &parse_embed_defaults(&defaults).unwrap(),
    )
    .unwrap()
}

include!("tests/reader_inputs.rs");
include!("tests/reader_inputs_clap.rs");
include!("tests/manifest_and_pyi.rs");
include!("tests/stubs.rs");
include!("tests/renderer.rs");
