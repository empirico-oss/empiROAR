/// The stub's `TYPE_CHECKING` reader imports are regenerated from the
/// tool table: binding a tool to a reader (`LdPruneResults`) must also
/// import it, or the pyright-checked stub references an undefined name
/// — the hand-written prologue block predates the table, so the
/// generator owns it from the first binding onward.
#[test]
fn results_reader_imports_track_the_tool_table() {
    // The prologue block as it shipped before ld-prune was bound.
    const CURRENT_PROLOGUE: &str = concat!(
        "if TYPE_CHECKING:\n",
        "    from empiroar.results.results import (\n",
        "        GwasResults,\n",
        "        LdClumpResults,\n",
        "        LdPairsResults,\n",
        "        MetaResults,\n",
        "        MrResults,\n",
        "        PhenoAssocResults,\n",
        "        RoarDataset,\n",
        "        WgrResults,\n",
        "    )\n",
    );
    let migrated = ensure_results_reader_imports(CURRENT_PROLOGUE.to_string());
    // The whole body is the table's reader set — sorted, de-duplicated
    // (RoarDataset binds four tools but imports once) — with exactly one
    // LdPruneResults line in its sorted position.
    let expected = concat!(
        "if TYPE_CHECKING:\n",
        "    from empiroar.results.results import (\n",
        "        GwasResults,\n",
        "        LdClumpResults,\n",
        "        LdPairsResults,\n",
        "        LdPruneResults,\n",
        "        MetaResults,\n",
        "        MrResults,\n",
        "        PhenoAssocResults,\n",
        "        RoarDataset,\n",
        "        SampleQcResults,\n",
        "        SusiexResults,\n",
        "        VariantQcResults,\n",
        "        WgrResults,\n",
        "    )\n",
    );
    assert_eq!(migrated, expected);
    // Idempotent: the first run's output is a fixed point.
    assert_eq!(ensure_results_reader_imports(migrated.clone()), migrated);

    // A stub without the block (the minimal test fixtures carry no
    // hand-written prologue) is left byte-identical.
    let bare = "from typing import Any\n\nclass Tool: ...\n";
    assert_eq!(ensure_results_reader_imports(bare.to_string()), bare);
}

/// The run surface: the descriptor's `run` method and the `RunHandle` class
/// it returns are generated — a hand-written `Tool` block without `run` is
/// replaced in place — so the stub cannot drift from the extension, and the
/// handle lands between `Tool` and the `ToolConfig` protocol.
#[test]
fn pyi_declares_the_generated_run_surface_once_each() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    // A hand-written prologue: a `Tool` without `run`, the protocol, and no
    // `RunHandle`. The arity migration (below) owns
    // the old three-arity spellings this carries.
    let prologue = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding lives in\n",
        "# `empiroar.results`), and `S` the run summary a handle would carry. `R` and\n",
        "# `S` exist only in this stub — the runtime class is generic so `Tool[...]`\n",
        "# subscripts at runtime, but it carries no reader state. `C` is invariant\n",
        "# (it appears in both `config_type`'s return and `output_path`'s parameter);\n",
        "# `R` and `S` are covariant, and `S` carries a PEP 696 default of `None`, so\n",
        "# the two-parameter subscripts the summary-less tools use describe the same\n",
        "# type as the explicit three-parameter form.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
        "S_co = TypeVar(\"S_co\", covariant=True, default=None)\n",
        "\n",
        "class Tool(Generic[C, R_co, S_co]):\n",
        "    def output_path(self, config: C) -> str: ...\n",
        "\n",
        "class ToolConfig(Protocol[R_co]):\n",
        "    @classmethod\n",
        "    def tool(cls) -> Tool[Any, R_co, Any]: ...\n",
        "\n",
    );
    let input = format!("{prologue}{classes}");

    let stub = generated_pyi(&input, &args, minimal_defaults()).unwrap();
    // `run` is on the descriptor, after `output_path`, returning the
    // handle parameterized by the descriptor's own bindings. Both
    // classes carry their `Generic` bases, which is what the header
    // replace keys on.
    let tool_header = "class Tool(Generic[C, R_co]):";
    let handle_header = "class RunHandle(Generic[C, R_co]):";
    assert_eq!(stub.matches(tool_header).count(), 1);
    assert!(
        stub.contains("def run(self, config: C) -> RunHandle[C, R_co]:"),
        "the generated Tool must declare run\n{stub}"
    );
    assert!(
        stub.find("def output_path").unwrap() < stub.find("def run(self").unwrap(),
        "run follows output_path, matching the pyclass's method order"
    );

    // `RunHandle` is declared exactly once, between `Tool` and the
    // `ToolConfig` protocol, with the four identity handle properties.
    // No summary accessor remains: a handle carries identity only, and
    // the run's tool-specific information is the persisted metadata.
    assert_eq!(stub.matches(handle_header).count(), 1);
    for member in [
        "def tool(self) -> Tool[C, R_co]:",
        "def config(self) -> C:",
        "def run_id(self) -> str:",
        "def output_path(self) -> str:",
    ] {
        assert!(stub.contains(member), "RunHandle must declare {member}");
    }
    assert!(
        !stub.contains("def summary(self)"),
        "the generated RunHandle must not declare a summary accessor\n{stub}"
    );
    let tool = stub.find(tool_header).unwrap();
    let handle = stub.find(handle_header).unwrap();
    let protocol = stub.find("class ToolConfig(Protocol[R_co]):").unwrap();
    assert!(tool < handle && handle < protocol);

    // Idempotent: a second run replaces both classes in place (the
    // replace path, not the insertion path) and must reproduce the
    // same bytes.
    let again = generated_pyi(&stub, &args, minimal_defaults()).unwrap();
    assert_eq!(stub, again);
}

/// The old three-arity stub text converges to the two-arity surface
/// through [`migrate_tool_surface_arity`] alone: exact replacements of
/// the comment+TypeVar block, both `Generic` headers, and the preserved
/// protocol/lookup annotations, with unrelated text byte-intact and the
/// first pass's output a fixed point.
#[test]
fn tool_surface_arity_migration_rewrites_the_old_spellings() {
    let old = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding lives in\n",
        "# `empiroar.results`), and `S` the run summary a handle would carry. `R` and\n",
        "# `S` exist only in this stub — the runtime class is generic so `Tool[...]`\n",
        "# subscripts at runtime, but it carries no reader state. `C` is invariant\n",
        "# (it appears in both `config_type`'s return and `output_path`'s parameter);\n",
        "# `R` and `S` are covariant, and `S` carries a PEP 696 default of `None`, so\n",
        "# the two-parameter subscripts the summary-less tools use describe the same\n",
        "# type as the explicit three-parameter form.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
        "S_co = TypeVar(\"S_co\", covariant=True, default=None)\n",
        "\n",
        "class Tool(Generic[C, R_co, S_co]):\n",
        "    def run(self, config: C) -> RunHandle[C, R_co, S_co]: ...\n",
        "\n",
        "class RunHandle(Generic[C, R_co, S_co]):\n",
        "    def tool(self) -> Tool[C, R_co, S_co]: ...\n",
        "\n",
        "class ToolConfig(Protocol[R_co]):\n",
        "    @classmethod\n",
        "    def tool(cls) -> Tool[Any, R_co, Any]: ...\n",
        "\n",
        "def tool_by_name(name: str) -> Tool[Any, Any, Any]: ...\n",
        "\n",
        "class EmpiroarError(RuntimeError):\n",
        "    ...\n",
    );
    let migrated = migrate_tool_surface_arity(old.to_string());
    let expected = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding\n",
        "# lives in `empiroar.results`). `R` exists only in this stub — the runtime\n",
        "# class is generic so `Tool[...]` subscripts at runtime, but it carries\n",
        "# no reader state. `C` is invariant (it appears in both `config_type`'s\n",
        "# return and `output_path`'s parameter); `R` is covariant.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
        "\n",
        "class Tool(Generic[C, R_co]):\n",
        "    def run(self, config: C) -> RunHandle[C, R_co, S_co]: ...\n",
        "\n",
        "class RunHandle(Generic[C, R_co]):\n",
        "    def tool(self) -> Tool[C, R_co, S_co]: ...\n",
        "\n",
        "class ToolConfig(Protocol[R_co]):\n",
        "    @classmethod\n",
        "    def tool(cls) -> Tool[Any, R_co]: ...\n",
        "\n",
        "def tool_by_name(name: str) -> Tool[Any, Any]: ...\n",
        "\n",
        "class EmpiroarError(RuntimeError):\n",
        "    ...\n",
    );
    assert_eq!(migrated, expected);
    // Idempotent: the first pass's output is a fixed point.
    assert_eq!(migrate_tool_surface_arity(migrated.clone()), migrated);
}

/// The full pipeline converges an old three-arity stub: the migration
/// runs before the surface replacement (whose header-keyed
/// replace-or-insert would otherwise duplicate `Tool` beside the old
/// three-arity class), no removed surface survives (`S_co`, the summary
/// accessor, the pheno/MR classes), unrelated declarations stay
/// byte-intact, and a second generation is byte-identical.
#[test]
fn generated_pyi_converges_an_old_three_arity_stub_without_duplicates() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let old_text = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding lives in\n",
        "# `empiroar.results`), and `S` the run summary a handle would carry. `R` and\n",
        "# `S` exist only in this stub — the runtime class is generic so `Tool[...]`\n",
        "# subscripts at runtime, but it carries no reader state. `C` is invariant\n",
        "# (it appears in both `config_type`'s return and `output_path`'s parameter);\n",
        "# `R` and `S` are covariant, and `S` carries a PEP 696 default of `None`, so\n",
        "# the two-parameter subscripts the summary-less tools use describe the same\n",
        "# type as the explicit three-parameter form.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
        "S_co = TypeVar(\"S_co\", covariant=True, default=None)\n",
        "\n",
        "class Tool(Generic[C, R_co, S_co]):\n",
        "    def output_path(self, config: C) -> str: ...\n",
        "\n",
        "class RunHandle(Generic[C, R_co, S_co]):\n",
        "    @property\n",
        "    def summary(self) -> S_co: ...\n",
        "\n",
        "class ToolConfig(Protocol[R_co]):\n",
        "    @classmethod\n",
        "    def tool(cls) -> Tool[Any, R_co, Any]: ...\n",
        "\n",
        "def tool_by_name(name: str) -> Tool[Any, Any, Any]: ...\n",
        "\n",
        "class PhenoAssocSummary:\n",
        "    \"\"\"Summary of a pheno-assoc run.\"\"\"\n",
        "\n",
        "class MrSummary:\n",
        "    \"\"\"Summary of a pairwise-MR run.\"\"\"\n",
        "\n",
        "class PairwiseMrCounts:\n",
        "    \"\"\"Pair accounting from a pairwise-MR run.\"\"\"\n",
        "\n",
        "class EmpiroarError(RuntimeError):\n",
        "    ...\n",
        "\n",
        "def run_cli() -> int: ...\n",
        "\n",
    );
    let input = format!("{old_text}{classes}");

    let stub = generated_pyi(&input, &args, minimal_defaults()).unwrap();
    // One two-arity copy of each surface class — no duplicate beside a
    // stale three-arity header, and no `S_co` anywhere.
    assert_eq!(stub.matches("class Tool(Generic[C, R_co]):").count(), 1);
    assert_eq!(
        stub.matches("class RunHandle(Generic[C, R_co]):").count(),
        1
    );
    assert!(
        !stub.contains("S_co"),
        "the migrated stub must not declare S_co\n{stub}"
    );
    assert!(
        !stub.contains("def summary(self)"),
        "the converged stub must not carry the summary accessor\n{stub}"
    );
    assert!(
        !stub.contains("class PhenoAssocSummary:") && !stub.contains("class MrSummary:"),
        "the pheno/MR class sections must be gone\n{stub}"
    );
    // Unrelated declarations survive the convergence byte-intact.
    assert_eq!(
        stub.matches("class EmpiroarError(RuntimeError):").count(),
        1
    );
    assert_eq!(stub.matches("class PairwiseMrCounts:").count(), 1);
    assert!(
        stub.contains("def run_cli() -> int: ..."),
        "the retained module-level entry point must survive\n{stub}"
    );
    // Idempotent: a second generation reproduces the same bytes.
    let again = generated_pyi(&stub, &args, minimal_defaults()).unwrap();
    assert_eq!(stub, again);
}

/// The stub binds the extension's own summary classes, so the
/// `TYPE_CHECKING` imports of the Python dataclasses must be gone after
/// generation.
#[test]
fn pyi_drops_the_summary_dataclass_imports() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let with_imports = format!(
        "if TYPE_CHECKING:\n    from empiroar.core.ld.summaries import (\n        LdClumpUnitSummary,\n        LdPruneSampleSetSummary,\n        LdReportSummary,\n    )\n    from empiroar.core.runs import MrSummary, PhenoAssocSummary\n{classes}"
    );

    let stub = generated_pyi(&with_imports, &args, minimal_defaults()).unwrap();
    assert!(!stub.contains("empiroar.core.ld.summaries"));
    assert!(!stub.contains("empiroar.core.runs"));
    assert_eq!(stub.matches("class LdReportSummary:").count(), 1);
}

/// The generator drops the hand-authored stub sections of the module-level
/// run entry points the extension does not register. The fixture
/// interleaves every superseded name with the three survivors in the
/// order the real stub carried them, so the cuts have to splice
/// consecutive removed sections down to the one blank line that
/// separates the surviving defs.
#[test]
fn pyi_drops_superseded_run_entry_point_sections() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    // (name, retained): the retained pair and `run_cli` stay registered
    // in the extension, so their sections must survive the drop.
    let order = [
        ("run_gwas", false),
        ("run_gwas_conditional", true),
        ("run_gwas_conditional_loci", true),
        ("run_meta", false),
        ("run_wgr", false),
        ("run_pca", false),
        ("run_grm", false),
        ("run_king", false),
        ("pc_project", false),
        ("run_cli", true),
        ("run_convert", false),
        ("run_burden", false),
        ("run_variant_filter", false),
        ("run_sample", false),
        ("run_ld", false),
        ("run_ld_prune", false),
        ("run_ld_clump", false),
        ("run_mr", false),
        ("run_pheno_assoc", false),
    ];
    // The fixture's superseded set is exactly the generator's table, so
    // an entry typo'd into the table cannot pass vacuously here.
    assert_eq!(
        SUPERSEDED_RUN_ENTRY_POINT_STUBS,
        order
            .iter()
            .filter(|(_, retained)| !retained)
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .as_slice()
    );
    let mut defs = String::new();
    for (name, retained) in order {
        let doc = if retained {
            "Retained."
        } else {
            "Superseded by ``config.run()``."
        };
        defs.push_str(&format!(
            "def {name}(config: object) -> object:\n    \"\"\"{doc}\"\"\"\n    ...\n\n"
        ));
    }
    let input = format!(
        "{classes}def extract_filesystem_spec(path: str) -> _FilesystemSpec: ...\n\n{defs}def gwas_results_schema_ipc() -> bytes: ...\n"
    );

    let stub = generated_pyi(&input, &args, minimal_defaults()).unwrap();
    for removed in SUPERSEDED_RUN_ENTRY_POINT_STUBS {
        assert!(
            !stub.contains(&format!("def {removed}(")),
            "the stub must drop {removed}'s section:\n{stub}"
        );
    }
    // The survivors keep their sections, docstrings included, and the
    // cuts leave exactly the one blank line the stub uses between defs:
    // here between the framing filesystem def and the first survivor
    // (run_gwas was cut from between them) ...
    assert!(stub.contains(
        "def extract_filesystem_spec(path: str) -> _FilesystemSpec: ...\n\n\
         def run_gwas_conditional(config: object) -> object:"
    ));
    // ... between the two conditional survivors and `run_cli` (the
    // seven removed defs between them collapse to the same one blank
    // line) ...
    assert!(stub.contains(
        "def run_gwas_conditional_loci(config: object) -> object:\n    \"\"\"Retained.\"\"\"\n    ...\n\n\
         def run_cli(config: object) -> object:"
    ));
    // ... and between `run_cli` and the generated metadata helpers (the
    // removed defs after it collapse likewise).
    assert!(stub.contains(
        "def run_cli(config: object) -> object:\n    \"\"\"Retained.\"\"\"\n    ...\n\n\
         def variant_qc_results_schema_ipc() -> bytes:"
    ));

    // Idempotent: a re-run over its own output reproduces the same
    // bytes, because the sections it drops are gone.
    let again = generated_pyi(&stub, &args, minimal_defaults()).unwrap();
    assert_eq!(stub, again);
}

/// A stub that never carried a superseded section keeps every def it
/// does carry — the drop step must key on the removed names alone, not
/// on the `run_` prefix (the retained conditional pair shares it).
#[test]
fn pyi_keeps_retained_run_entry_points_without_superseded_sections() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let defs = concat!(
        "def run_gwas_conditional(config: GwasConditionalConfig) -> str:\n",
        "    \"\"\"Survives: no generated Tool covers it yet.\"\"\"\n",
        "    ...\n",
        "\n",
        "def run_cli() -> int: ...\n",
    );
    let input = format!("{classes}{defs}");

    let stub = generated_pyi(&input, &args, minimal_defaults()).unwrap();
    assert!(
        stub.contains(defs),
        "retained sections must survive:\n{stub}"
    );
}

#[test]
fn manifest_rejects_missing_direct_arg_struct() {
    let error = projection_manifest(
        "pub struct GwasArgs { pub value: String }",
        minimal_defaults(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("WgrArgs"));
}

#[test]
fn parsed_projection_preserves_clap_order_defaults_and_suppression() {
    let mut args = minimal_args();
    args = args.replace("pub struct GwasArgs { #[arg(long = \"input\")] pub input: String }", r#"pub struct GwasArgs { #[arg(long = "genetic-data")] pub genetic_data: String, #[arg(long = "block-size", default_value_t = embed_defaults::GWAS_BLOCK_SIZE)] pub block_size: usize, #[arg(long = "hidden", hide = true)] pub hidden: bool }"#);
    let projection = parse_args_structs(&args).unwrap();
    let fields = &projection["GwasArgs"];
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].name, "genetic_data");
    assert_eq!(fields[1].name, "block_size");
    assert_eq!(
        fields[1].default.as_deref(),
        Some("embed_defaults :: GWAS_BLOCK_SIZE")
    );
}

fn with_flattened_annotations(args: &str) -> String {
    let flattened = r#"
        pub struct GwasArgs {
            #[arg(long = "genetic-data")] pub genetic_data: String,
            #[command(flatten)] pub annotations: RunAnnotationArgs,
            #[arg(long = "block-size", default_value_t = 7)] pub block_size: usize,
        }
        pub struct MetaArgs {
            #[arg(long = "input")] pub input: String,
            #[command(flatten)] pub annotations: RunAnnotationArgs,
        }
        pub struct RunAnnotationArgs {
            #[arg(long = "run-id", hide = true)] pub run_id: Option<String>,
            #[command(flatten)] pub labels: LabelArgs,
        }
        pub struct LabelArgs {
            #[arg(long = "tags")] pub tags: Option<String>,
        }
    "#;
    args.lines()
        .filter(|line| {
            !line.starts_with("pub struct GwasArgs ") && !line.starts_with("pub struct MetaArgs ")
        })
        .chain(std::iter::once(flattened))
        .collect::<Vec<_>>()
        .join("\n")
}

fn compact(source: &str) -> String {
    source.split_whitespace().collect()
}

#[test]
fn flattened_structs_project_inline_in_declaration_order_including_hidden_run_id() {
    let projection = parse_args_structs(&with_flattened_annotations(&minimal_args())).unwrap();
    let fields = &projection["GwasArgs"];
    let names = fields
        .iter()
        .map(|field| field.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, ["genetic_data", "run_id", "tags", "block_size"]);
    let paths = fields
        .iter()
        .map(|field| (field.owner.as_str(), field.args_path()))
        .collect::<Vec<_>>();
    assert_eq!(
        paths,
        [
            ("GwasArgs", "genetic_data".to_string()),
            ("RunAnnotationArgs", "annotations.run_id".to_string()),
            ("LabelArgs", "annotations.labels.tags".to_string()),
            ("GwasArgs", "block_size".to_string()),
        ]
    );
}

#[test]
fn flattened_fields_are_keyword_arguments_that_rebuild_the_nested_struct() {
    let args = with_flattened_annotations(&minimal_args());
    let manifest = compact(&projection_manifest(&args, minimal_defaults()).unwrap());
    assert!(manifest.contains(&compact(
        r#"text_signature = "(genetic_data, /, *, run_id=None, tags=None, block_size=7, threads=None, log=None, no_log=False, quiet=False, input_provenance=None)""#
    )));
    assert!(manifest.contains("args.annotations.run_id=self.run_id.clone();"));
    assert!(manifest.contains("args.annotations.labels.tags=self.tags.clone();"));
    assert!(manifest.contains(&compact(
        "Ok(empiroar::cli::MetaArgs { input: self.input.clone(), annotations: \
         empiroar::cli::args::RunAnnotationArgs { run_id: self.run_id.clone(), labels: \
         empiroar::cli::args::LabelArgs { tags: self.tags.clone(), }, }, \
         occurrences: std::collections::BTreeSet::new(), threads_explicit: false, \
         from_python: false, })"
    )));
}

#[test]
fn csv_kind_follows_the_declaring_struct_through_flatten() {
    let args = minimal_args()
        .lines()
        .filter(|line| !line.starts_with("pub struct PcaArgs "))
        .chain(std::iter::once(
            r#"pub struct PcaArgs { #[arg(long = "input")] pub input: String, #[command(flatten)] pub annotations: RunAnnotationArgs }
            pub struct RunAnnotationArgs { #[arg(long = "tags")] pub tags: Option<String> }"#,
        ))
        .collect::<Vec<_>>()
        .join("\n");
    let manifest = compact(&projection_manifest(&args, minimal_defaults()).unwrap());
    assert!(
        manifest
            .contains("args.annotations.tags=self.tags.as_ref().map(|values|values.join(\",\"));")
    );
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let stub = generated_pyi(&classes, &args, minimal_defaults()).unwrap();
    assert!(stub.contains("        tags: list[str] | None = None,"));
}

#[test]
fn flatten_rejects_a_field_name_projected_twice() {
    let args = with_flattened_annotations(&minimal_args()).replace(
        "#[arg(long = \"block-size\", default_value_t = 7)] pub block_size: usize,",
        "#[arg(long = \"other-run-id\")] pub run_id: Option<String>,",
    );
    let error = parse_args_structs(&args).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("GwasArgs projects `run_id` more than once"),
        "{error}"
    );
}

#[test]
fn aliases_require_removal_versions_and_resolve_ambiguity() {
    assert!(ALIASES.iter().all(|alias| !alias.remove_in.is_empty()));
    assert_eq!(
        resolve_alias_presence(false, false),
        Ok(AliasSource::Default)
    );
    assert_eq!(
        resolve_alias_presence(true, false),
        Ok(AliasSource::Canonical)
    );
    assert_eq!(
        resolve_alias_presence(false, true),
        Ok(AliasSource::Deprecated)
    );
    assert_eq!(
        resolve_alias_presence(true, true),
        Err("canonical and deprecated names cannot be supplied together")
    );
}

#[test]
fn pyi_generation_is_idempotent() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let once = generated_pyi(&classes, &args, minimal_defaults()).unwrap();
    let twice = generated_pyi(&once, &args, minimal_defaults()).unwrap();
    assert_eq!(once, twice);
}

#[test]
fn config_projections_ignore_source_comments() {
    let args = minimal_args();
    let commented_args = format!("// An unrelated comment.\n{args}");
    let defaults = minimal_defaults();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();

    assert!(
        projection_manifest(&args, defaults).unwrap()
            == projection_manifest(&commented_args, defaults).unwrap(),
        "a comment-only edit changed the Rust config projection"
    );
    assert!(
        generated_pyi(&classes, &args, defaults).unwrap()
            == generated_pyi(&classes, &commented_args, defaults).unwrap(),
        "a comment-only edit changed the Python stub projection"
    );
}

#[test]
fn settings_stubs_section_is_regenerated_after_deletion_staleness_and_truncation() {
    // The settings stubs are generator-owned like the clap projections
    // (repository rule: never hand-edit generated files), so regenerating
    // must repair every form of drift rather than trust existing text.
    let args = minimal_args();
    // The fixture mirrors the real stub's shape: generated config classes,
    // the two hand-written conditional classes, and the settings section
    // appended after the last one — the adjacency that makes the section
    // a boundary for the class-replacement scans.
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .chain(
            ["GwasConditionalConfig", "GwasConditionalLociConfig"]
                .into_iter()
                .map(|config| {
                    format!(
                        "class {config}:\n    threads: int | None\n    def to_cli_tokens(self) -> list[str]: ...\n    def to_cli_str(self) -> str: ...\n\n"
                    )
                }),
        )
        .collect::<String>();
    let base = generated_pyi(&classes, &args, minimal_defaults()).unwrap();

    // Present exactly once, carrying every settings symbol.
    for needle in [
        SETTINGS_STUBS_BEGIN,
        "class ProcessSettingsError(EmpiroarError):",
        "class SourcedValue:",
        "class RuntimeSettings:",
        "class BlasSettings:",
        "class LoggingSettings:",
        "class ProcessSettings:",
        "def inspect_process_settings(",
        "def configure_process_settings(",
    ] {
        assert_eq!(
            base.matches(needle).count(),
            1,
            "{needle} must appear exactly once in the generated stub"
        );
    }

    // Idempotent: regenerating the generated output changes nothing.
    assert_eq!(
        generated_pyi(&base, &args, minimal_defaults()).unwrap(),
        base
    );

    // Deletion: dropping the whole section is repaired byte-identically.
    let begin = base.find(SETTINGS_STUBS_BEGIN).unwrap();
    let end = base.find(SETTINGS_STUBS_END).unwrap() + SETTINGS_STUBS_END.len();
    assert!(
        base[end..].trim().is_empty(),
        "the section is the file's tail in this fixture"
    );
    let deleted = base[..begin].trim_end_matches('\n').to_owned();
    assert!(!deleted.contains(SETTINGS_STUBS_BEGIN));
    assert_eq!(
        generated_pyi(&deleted, &args, minimal_defaults()).unwrap(),
        base,
        "a deleted settings-stub section must be regenerated"
    );

    // Staleness: a hand edit inside the section is overwritten.
    let stale = base.replacen("class SourcedValue:", "class HandEditedSourcedValue:", 1);
    assert_ne!(stale, base);
    assert_eq!(
        generated_pyi(&stale, &args, minimal_defaults()).unwrap(),
        base,
        "a hand-edited settings-stub section must be repaired"
    );

    // Truncation: a missing end marker re-emits the whole block to EOF.
    let truncated = base[..base.find(SETTINGS_STUBS_END).unwrap()].to_owned();
    assert_eq!(
        generated_pyi(&truncated, &args, minimal_defaults()).unwrap(),
        base,
        "a truncated settings-stub section must be repaired"
    );
}
