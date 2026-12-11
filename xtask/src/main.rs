use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

mod pyi_stubs;
mod pyo3_config;
mod render_model;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

use pyi_stubs::generated_pyi;
use pyo3_config::projection_manifest;
use render_model::{
    occurrence_reexports, parse_args_structs, parse_renderer_model, renderer_manifest,
    validate_reader_inputs, validate_tool_commands,
};

pub use render_model::record_explicit;
pub(crate) use render_model::{
    RendererModel, kebab_case_ident, nested_parent_command, parse_value_enums,
};

mod write_mode_matrix;

/// One row of the codegen tool table: everything the generator knows about the
/// empiroar CLI tool behind one generated config class.
///
/// `config`/`args` drive the projection and stub rendering, while `command` and
/// `results` describe the tool identity and the stub-only reader type that the
/// typed `Tool` surface (`ToolKind`, `Config.tool()`, generated stubs) emits.
///
/// `command` is hand-maintained, so every codegen run cross-checks it against
/// the parsed clap model via [`validate_tool_commands`]; the stub-only types
/// are pinned by `tools_table_carries_the_stub_type_table`; and the
/// reader-input column is hand-maintained data about the Python side, so
/// [`validate_reader_inputs`] cross-checks it against the parsed clap model on
/// every run (field existence, `Kind::Direct` on a plain `String` /
/// `Option < String >`, readers the stub can import).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ToolDescriptor {
    /// Generated PyO3 config class name (e.g. `GwasConfig`).
    pub(crate) config: &'static str,
    /// Clap args struct the config projects onto (e.g. `GwasArgs`).
    pub(crate) args: &'static str,
    /// Resolved clap command identity as the subcommand token path a config's
    /// argv renderer emits: `["gwas"]` for a top-level command, or
    /// `["experimental", "mr"]` for a nested one. These are the CLI tokens, not
    /// the unique tool name — see [`ToolDescriptor::name`].
    pub(crate) command: &'static [&'static str],
    /// Stub-only results type: the `R` of `Tool[C, R]`, or `None`
    /// for a tool with no results reader. Python-facing class name.
    pub(crate) results: Option<&'static str>,
    /// Config fields that accept a results reader in place of their path
    /// string (result chaining). Empty for a tool whose inputs never carry
    /// upstream run identity. Validated against the parsed clap model on every
    /// run by [`validate_reader_inputs`] and pinned by
    /// `tools_table_carries_the_stub_type_table`. Drives stub unions
    /// and generated constructor `extract_input_path` /
    /// `merge_supplied_provenance` calls; edits require running codegen.
    pub(crate) inputs: &'static [ReaderInput],
}

impl ToolDescriptor {
    /// The tool's unique name: the command's own clap token, i.e. the last
    /// segment of `command`.
    ///
    /// The nested experimental MR subcommand is therefore named `"mr"`, not
    /// `"experimental"` (its CLI tokens still keep the group), and
    /// `ProjectionConfig` is `"pca-project"` — clap's spelling, not the old
    /// Python run handle's `"project"`.
    pub(crate) fn name(&self) -> &'static str {
        self.command
            .last()
            .expect("tool table rows declare at least one command token")
    }

    /// Whether this row is a nested experimental subcommand. Its config class
    /// and every generated fragment naming it compile only under the
    /// `experimental` feature. Matching one config name would emit the next
    /// experimental tool ungated.
    pub(crate) fn is_experimental(&self) -> bool {
        self.command.first() == Some(&"experimental")
    }

    /// The `#[cfg(feature = "experimental")]` gate emitted before every
    /// generated fragment that names this tool, or an empty string.
    pub(crate) fn cfg_gate(&self) -> &'static str {
        if self.is_experimental() {
            "#[cfg(feature = \"experimental\")]\n"
        } else {
            ""
        }
    }
}

/// The generated `ToolKind` variant identifier for a tool name: the name's
/// dash-separated segments title-cased and concatenated (`"gwas"` → `Gwas`,
/// `"pca-project"` → `PcaProject`). Derived from the name — not the config
/// class — because the enum is the *tool's* identity, and the name is what
/// persists and what `tool_by_name` matches on.
pub(crate) fn tool_kind_variant(name: &str) -> String {
    let mut variant = String::new();
    for segment in name.split('-') {
        let mut characters = segment.chars();
        if let Some(head) = characters.next() {
            variant.extend(head.to_uppercase());
            variant.push_str(characters.as_str());
        }
    }
    variant
}

/// `VariantFilter` → `variant_filter`.
pub(crate) fn snake_case(camel: &str) -> String {
    let mut snake = String::with_capacity(camel.len() + 4);
    for (i, character) in camel.chars().enumerate() {
        if character.is_ascii_uppercase() {
            if i > 0 {
                snake.push('_');
            }
            snake.push(character.to_ascii_lowercase());
        } else {
            snake.push(character);
        }
    }
    snake
}

/// One config field that accepts a results reader in place of its path
/// string. `readers` are stub-only Python class names; the generated
/// constructor checks the `kind` an object's `__empiroar_input__()` reports
/// against them, and the stub types the parameter `str | <readers...>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReaderInput {
    pub(crate) field: &'static str,
    pub(crate) readers: &'static [&'static str],
}

pub(crate) const ROAR_INPUT: &[&str] = &["RoarDataset"];
pub(crate) const WGR_INPUT: &[&str] = &["WgrResults"];
pub(crate) const GWAS_INPUT: &[&str] = &["GwasResults"];

/// Readers that implement `__empiroar_input__`
/// (python/empiroar/empiroar/results/results.py). The closed set a
/// [`ReaderInput`] may name; a reader outside it fails
/// [`validate_reader_inputs`] until both the Python side implements the
/// protocol and this set grows.
pub(crate) const INPUT_READERS: &[&str] = &["GwasResults", "RoarDataset", "WgrResults"];

pub(crate) const TOOLS: [ToolDescriptor; 22] = [
    ToolDescriptor {
        config: "GwasConfig",
        args: "GwasArgs",
        command: &["gwas"],
        results: Some("GwasResults"),
        inputs: &[
            ReaderInput {
                field: "genetic_data",
                readers: ROAR_INPUT,
            },
            ReaderInput {
                field: "loco_root",
                readers: WGR_INPUT,
            },
        ],
    },
    ToolDescriptor {
        config: "WgrConfig",
        args: "WgrArgs",
        command: &["wgr"],
        results: Some("WgrResults"),
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "MetaConfig",
        args: "MetaArgs",
        command: &["meta"],
        results: Some("MetaResults"),
        inputs: &[ReaderInput {
            field: "gwas_output",
            readers: GWAS_INPUT,
        }],
    },
    ToolDescriptor {
        config: "PcaConfig",
        args: "PcaArgs",
        command: &["pca"],
        results: None,
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "ProjectionConfig",
        args: "ProjectArgs",
        command: &["pca-project"],
        results: None,
        inputs: &[
            ReaderInput {
                field: "genetic_data",
                readers: ROAR_INPUT,
            },
            ReaderInput {
                field: "reference_genetic_data",
                readers: ROAR_INPUT,
            },
        ],
    },
    ToolDescriptor {
        config: "GrmConfig",
        args: "GrmArgs",
        command: &["grm"],
        results: None,
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "KingConfig",
        args: "KingArgs",
        command: &["king"],
        results: None,
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "ConvertConfig",
        args: "ConvertArgs",
        command: &["convert"],
        results: Some("RoarDataset"),
        inputs: &[ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "VariantQcConfig",
        args: "VariantQcArgs",
        command: &["variant-qc"],
        results: Some("VariantQcResults"),
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "VariantFilterConfig",
        args: "VariantFilterArgs",
        command: &["variant-filter"],
        results: Some("RoarDataset"),
        inputs: &[ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "SampleConfig",
        args: "SampleArgs",
        command: &["experimental", "sample"],
        results: Some("RoarDataset"),
        inputs: &[ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "BurdenConfig",
        args: "BurdenArgs",
        command: &["experimental", "burden"],
        results: Some("RoarDataset"),
        inputs: &[ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "SampleQcConfig",
        args: "SampleQcArgs",
        command: &["sample-qc"],
        results: Some("SampleQcResults"),
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "LdConfig",
        args: "LdArgs",
        command: &["ld"],
        results: Some("LdPairsResults"),
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "LdPruneConfig",
        args: "LdPruneArgs",
        command: &["ld-prune"],
        results: Some("LdPruneResults"),
        inputs: &[ReaderInput {
            field: "genetic_data",
            readers: ROAR_INPUT,
        }],
    },
    ToolDescriptor {
        config: "LdClumpConfig",
        args: "LdClumpArgs",
        command: &["ld-clump"],
        results: Some("LdClumpResults"),
        inputs: &[
            ReaderInput {
                field: "genetic_data",
                readers: ROAR_INPUT,
            },
            ReaderInput {
                field: "gwas_results",
                readers: GWAS_INPUT,
            },
        ],
    },
    // Pheno-assoc and MR report identity only: their run information is the
    // v2 metadata envelope their engines write. Neither takes a roar dataset
    // or another run's reader output as an input (their args are phenotype
    // tables and summary statistics), so their reader-input column is empty.
    ToolDescriptor {
        config: "PhenoAssocConfig",
        args: "PhenoAssocArgs",
        command: &["pheno-assoc"],
        results: Some("PhenoAssocResults"),
        inputs: &[],
    },
    ToolDescriptor {
        config: "MrConfig",
        args: "MrArgs",
        command: &["experimental", "mr"],
        results: Some("MrResults"),
        inputs: &[],
    },
    // Reader-less: v1 writes a tree and a sidecar, and has no Python results
    // type. `results: None` is the binding pca/grm/king already use.
    ToolDescriptor {
        config: "GwasFilterConfig",
        args: "GwasFilterArgs",
        command: &["experimental", "gwas-filter"],
        results: None,
        inputs: &[],
    },
    // Reader-less because v1 has no Python results type. The engine is wired
    // through `experimental_hail_filter::run`.
    ToolDescriptor {
        config: "HailFilterConfig",
        args: "HailFilterArgs",
        command: &["experimental", "hail-filter"],
        results: None,
        inputs: &[],
    },
    ToolDescriptor {
        config: "FinemapSusiexConfig",
        args: "FinemapSusiexArgs",
        command: &["experimental", "finemap-susiex"],
        results: Some("SusiexResults"),
        inputs: &[],
    },
    ToolDescriptor {
        config: "MulticomboConfig",
        args: "MulticomboArgs",
        command: &["experimental", "multicombo"],
        results: Some("RoarDataset"),
        inputs: &[ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        }],
    },
];

pub(crate) fn write_or_check(path: &Path, expected: &str, check: bool) -> Result<()> {
    let actual = fs::read_to_string(path).unwrap_or_default();
    if actual == expected {
        return Ok(());
    }
    if check {
        bail!(
            "generated output is stale: {} (run cargo xtask codegen)",
            path.display()
        );
    }
    fs::write(path, expected).with_context(|| format!("write {}", path.display()))
}

fn run(workspace: &Path, check: bool) -> Result<()> {
    let args_path = workspace.join("crates/empiroar/src/cli/args.rs");
    let args_source =
        fs::read_to_string(&args_path).with_context(|| format!("read {}", args_path.display()))?;
    // The tool table's command identities are hand-maintained data, so validate
    // them against the clap model before generating: a renamed or moved
    // subcommand must fail the run instead of leaving the table silently stale
    // for the later tool surfaces generated from it. Generated bytes are
    // unaffected — they render from the parsed model, not the table.
    let renderer_model = parse_renderer_model(&args_source)?;
    validate_tool_commands(&renderer_model)?;
    // The reader-input column is the same kind of hand-maintained data as the
    // command identities: validate it against the parsed clap model before
    // generating, so an unknown field, a type the extraction cannot
    // resolve, or a reader the stub cannot import fails the run instead of
    // leaving the table silently stale. It is NOT called inside
    // projection_manifest/generated_pyi: tests render those entry points
    // against the synthetic minimal_args() fixture, whose structs carry only
    // `input`. The validated column drives stub unions and generated
    // extract_input_path / merge_supplied_provenance calls.
    validate_reader_inputs(&TOOLS, &parse_args_structs(&args_source)?)?;
    let grm_entities_path = workspace.join("crates/empiroar-genetic-utils/src/grm/entities.rs");
    let grm_entities = fs::read_to_string(&grm_entities_path)
        .with_context(|| format!("read {}", grm_entities_path.display()))?;
    write_mode_matrix::validate(
        &renderer_model,
        &write_mode_matrix::CaseValues::parse(&args_source, &grm_entities)?,
    )?;
    let defaults_path = workspace.join("crates/empiroar/src/cli/embed_defaults.rs");
    let defaults_source = fs::read_to_string(&defaults_path)
        .with_context(|| format!("read {}", defaults_path.display()))?;
    write_or_check(
        &workspace.join("crates/pyo3-empiroar/src/config_generated.rs"),
        &projection_manifest(&args_source, &defaults_source)?,
        check,
    )?;
    write_or_check(
        &workspace.join("crates/empiroar/src/cli/argv_generated.rs"),
        &renderer_manifest(&args_source)?,
        check,
    )?;
    write_or_check(
        &workspace.join("crates/empiroar/src/cli/occurrences_generated.rs"),
        &occurrence_reexports(&renderer_model),
        check,
    )?;
    let configuration_path = workspace.join("docs/user-guide/configuration.md");
    let configuration = fs::read_to_string(&configuration_path)
        .with_context(|| format!("read {}", configuration_path.display()))?;
    write_or_check(
        &configuration_path,
        &write_mode_matrix::render_doc_section(&configuration)?,
        check,
    )?;
    write_or_check(
        &workspace.join("python/empiroar/tests/fixtures/write_mode_matrix.json"),
        &write_mode_matrix::render_fixture(),
        check,
    )?;
    let pyi_path = workspace.join("python/empiroar/empiroar/core/_empiroar.pyi");
    let existing =
        fs::read_to_string(&pyi_path).with_context(|| format!("read {}", pyi_path.display()))?;
    write_or_check(
        &pyi_path,
        &generated_pyi(&existing, &args_source, &defaults_source)?,
        check,
    )
}

pub(crate) fn parse_codegen_options<I, S>(args: I) -> Result<bool>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args = args.into_iter().map(Into::into).collect::<Vec<_>>();
    match args.as_slice() {
        [command] if command == "codegen" => Ok(false),
        [command, option] if command == "codegen" && option == "--check" => Ok(true),
        _ => bail!("usage: cargo xtask codegen [--check]"),
    }
}

fn main() -> Result<()> {
    let check = parse_codegen_options(env::args().skip(1))?;
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf();
    run(&workspace, check)
}
