#[test]
fn every_tool_resolves_its_unique_clap_command() {
    // Resolve every table row against the real clap definitions: the
    // command identities are hand-maintained data, so only args.rs can
    // prove they still name the subcommand each config's argv renderer
    // actually emits.
    let model = parse_renderer_model(&workspace_args_source()).unwrap();
    validate_tool_commands(&model).unwrap();

    // The nested experimental group and clap's renamed projection command
    // are the two identities a top-level-only resolver would get wrong.
    assert_eq!(
        resolve_command(&model, "MrArgs").unwrap(),
        vec!["experimental".to_string(), "mr".to_string()]
    );
    assert_eq!(
        resolve_command(&model, "ProjectArgs").unwrap(),
        vec!["pca-project".to_string()]
    );
}

#[test]
fn resolve_command_walks_top_level_and_nested_commands_and_reports_ambiguity() {
    let source = r#"
        pub enum Commands { Top(TopArgs), Group(GroupArgs), Help }
        pub struct TopArgs { #[arg(long = "value")] pub value: String }
        pub struct GroupArgs { #[command(subcommand)] pub command: NestedCommands }
        pub enum NestedCommands { Leaf(LeafArgs) }
        pub struct LeafArgs { #[arg(long = "value")] pub value: String }
    "#;
    let model = parse_renderer_model(source).unwrap();
    assert_eq!(
        resolve_command(&model, "TopArgs").unwrap(),
        vec!["top".to_string()]
    );
    // A nested subcommand resolves through its parent group's token, the
    // same prefix the generated argv renderer emits.
    assert_eq!(
        resolve_command(&model, "LeafArgs").unwrap(),
        vec!["group".to_string(), "leaf".to_string()]
    );
    let missing = resolve_command(&model, "MissingArgs").unwrap_err();
    assert!(missing.to_string().contains("exactly one clap command"));

    let ambiguous_source = r#"
        pub enum Commands { First(SharedArgs), Second(SharedArgs) }
        pub struct SharedArgs { #[arg(long = "value")] pub value: String }
    "#;
    let model = parse_renderer_model(ambiguous_source).unwrap();
    let ambiguous = resolve_command(&model, "SharedArgs").unwrap_err();
    assert!(ambiguous.to_string().contains("exactly one clap command"));
}

/// The real tool table must validate against the real clap definitions:
/// the reader-input column names hand-checked fields of live args structs,
/// so only args.rs can prove each row still names a projected
/// `String`/`Option < String >` field with stub-importable readers.
#[test]
fn reader_inputs_validate_against_the_workspace_args() {
    validate_reader_inputs(
        &TOOLS,
        &parse_args_structs(&workspace_args_source()).unwrap(),
    )
    .unwrap();
}

/// A synthetic tool row over the minimal fixture: every struct carries
/// only `input: String`, which the default `inputs: &[]` rows never name.
/// Reuses the `VariantFilterArgs` name so `parse_args_structs` (which
/// derives its wanted set from TOOLS) resolves the row's args struct.
fn synthetic_variant_filter_tool(inputs: &'static [ReaderInput]) -> [ToolDescriptor; 1] {
    [ToolDescriptor {
        config: "VariantFilterConfig",
        args: "VariantFilterArgs",
        command: &["variant-filter"],
        results: Some("RoarDataset"),
        inputs,
    }]
}

#[test]
fn reader_inputs_reject_an_unknown_field() {
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "genetic_data",
        readers: ROAR_INPUT,
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("VariantFilterConfig")
            && error.contains("genetic_data")
            && error.contains("no such projected field"),
        "unexpected error: {error}"
    );
}

#[test]
fn reader_inputs_reject_an_unknown_reader() {
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "input",
        readers: &["MetaResults"],
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("VariantFilterConfig")
            && error.contains("MetaResults")
            && error.contains("INPUT_READERS"),
        "unexpected error: {error}"
    );
}

#[test]
fn reader_inputs_reject_a_reader_outside_the_results_column() {
    // The reader is legal protocol-wise but no row in this synthetic
    // table carries it as its results type, so the generated stub could
    // not import the union member the annotation names.
    let tool = [ToolDescriptor {
        config: "GwasConfig",
        args: "GwasArgs",
        command: &["gwas"],
        results: Some("GwasResults"),
        inputs: &[ReaderInput {
            field: "input",
            readers: &["RoarDataset"],
        }],
    }];
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("GwasConfig")
            && error.contains("RoarDataset")
            && error.contains("results reader"),
        "unexpected error: {error}"
    );
}

#[test]
fn reader_inputs_reject_a_vec_field() {
    // A list-valued field would need element-wise extraction; the
    // planned helpers resolve one value to one path string, so the type
    // check must refuse it before any codegen renders a wrong union.
    let source = minimal_args().replace(
        "pub struct VariantFilterArgs { #[arg(long = \"input\")] pub input: String }",
        "pub struct VariantFilterArgs { #[arg(long = \"input\")] pub input: String, \
         #[arg(long = \"sample-set\")] pub sample_set: Vec<String> }",
    );
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "sample_set",
        readers: ROAR_INPUT,
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&source).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("VariantFilterConfig")
            && error.contains("sample_set")
            && error.contains("only String and Option < String >"),
        "unexpected error: {error}"
    );
}

#[test]
fn reader_inputs_reject_the_output_field() {
    // Output paths are downstream artifacts, never upstream inputs;
    // annotating one would let a config chain off its own result.
    let source = minimal_args().replace(
        "pub struct VariantFilterArgs { #[arg(long = \"input\")] pub input: String }",
        "pub struct VariantFilterArgs { #[arg(long = \"input\")] pub input: String, \
         #[arg(short, long)] pub output: String }",
    );
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "output",
        readers: ROAR_INPUT,
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&source).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("VariantFilterConfig")
            && error.contains("output")
            && error.contains("never an upstream artifact"),
        "unexpected error: {error}"
    );
}

#[test]
fn reader_inputs_reject_duplicates() {
    // A field annotated twice within one row...
    let tool = synthetic_variant_filter_tool(&[
        ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        },
        ReaderInput {
            field: "input",
            readers: ROAR_INPUT,
        },
    ]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("more than once"),
        "a duplicated field must fail: {error}"
    );
    // ...and a reader named twice within one annotation.
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "input",
        readers: &["RoarDataset", "RoarDataset"],
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("'RoarDataset' more than once"),
        "a duplicated reader must fail: {error}"
    );
}

#[test]
fn reader_inputs_reject_an_empty_reader_list() {
    let tool = synthetic_variant_filter_tool(&[ReaderInput {
        field: "input",
        readers: &[],
    }]);
    let error = validate_reader_inputs(&tool, &parse_args_structs(&minimal_args()).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("with no readers"),
        "an empty reader list must fail: {error}"
    );
}

#[test]
fn manifest_contains_each_direct_projection_pair_from_parsed_args() {
    let manifest = projection_manifest(&minimal_args(), minimal_defaults()).unwrap();
    assert!(manifest.contains("DIRECT_PROJECTION_PAIRS"));
    for tool in TOOLS {
        assert!(manifest.contains(&format!("(\"{}\", \"{}\")", tool.config, tool.args)));
    }
    assert!(!manifest.contains("config_legacy.rs"));
    assert!(manifest.contains("pub struct GwasConfig"));
    assert!(manifest.contains("pub fn into_args"));
}

/// The generated Rust identity: one `ToolKind` variant per tool, one
/// `#[classmethod] fn tool` per config, and a `tool_by_name` lookup whose
/// unknown-name error lists every known tool. Each variant is referenced
/// exactly five times (the classmethod body, the `run` shorthand body,
/// the `name()` arm, the `config_type()` arm, and the lookup arm), so a
/// dropped or duplicated emission fails this count.
#[test]
fn manifest_emits_tool_kind_identity_and_lookup() {
    let manifest = projection_manifest(&minimal_args(), minimal_defaults()).unwrap();
    assert!(manifest.contains("pub enum ToolKind"));
    assert_eq!(manifest.matches("#[classmethod]").count(), TOOLS.len());
    // Count whole identifiers after the `ToolKind::` path prefix, so
    // `Pca` does not also count `PcaProject`.
    let kind_refs = |variant: &str| {
        manifest
            .match_indices("ToolKind::")
            .filter(|(index, _)| {
                let rest = &manifest[index + "ToolKind::".len()..];
                rest.starts_with(variant)
                    && !rest[variant.len()..]
                        .starts_with(|character: char| character.is_alphanumeric())
            })
            .count()
    };
    for tool in TOOLS {
        let variant = tool_kind_variant(tool.name());
        assert_eq!(
            kind_refs(&variant),
            5,
            "{variant} must appear in the classmethod, run shorthand, name(), config_type(), and lookup arms"
        );
        // name() arm: the variant resolves to the tool's unique name.
        assert!(manifest.contains(&format!("ToolKind::{variant} => \"{}\"", tool.name())));
        // config_type() arm: the variant resolves to its config class.
        assert!(manifest.contains(&format!(
            "ToolKind::{variant} => py.get_type::<{}>()",
            tool.config
        )));
        // tool_by_name arm: the name constructs the descriptor.
        assert!(manifest.contains(&format!(
            "\"{}\" => Ok(crate::tool::Tool::from_kind(ToolKind::{variant}))",
            tool.name()
        )));
        // Each config classmethod constructs the descriptor from the kind.
        assert!(manifest.contains(&format!(
            "crate::tool::Tool::from_kind(ToolKind::{variant})"
        )));
    }
    assert!(manifest.contains("pub fn tool_by_name(name: &str)"));
    assert!(manifest.contains("known_tool_names().join(\", \")"));
    // Each experimental tool emits ten gated fragments: the projection
    // pair, three `render_config` blocks, the test conversion, the enum
    // variant, the name/config_type/lookup arms, and the known-names push.
    // A third experimental tool fails this count until it emits that same
    // set; one that does passes.
    let experimental = TOOLS.iter().filter(|tool| tool.is_experimental()).count();
    let fragments_per_experimental_tool = 10;
    assert_eq!(
        manifest
            .matches("#[cfg(feature = \"experimental\")]")
            .count(),
        experimental * fragments_per_experimental_tool,
        "every generated experimental fragment must stay behind the experimental feature"
    );
}

/// `tool_by_name` is the only construction path besides `Config.tool()`, so
/// an unknown name must fail closed with a `ValueError` that names what it
/// expected (persisted run state reopens through this lookup).
#[test]
fn tool_by_name_fails_closed_with_a_value_error() {
    let manifest = projection_manifest(&minimal_args(), minimal_defaults()).unwrap();
    let lookup = manifest.split("pub fn tool_by_name").nth(1).unwrap();
    assert!(lookup.contains("PyValueError::new_err"));
    assert!(lookup.contains("unknown empiroar tool name"));
    // The catch-all arm sits after every named arm; the generated match is
    // string-based, so a duplicated name would shadow silently. Uniqueness
    // is already pinned on the table, so assert the arms match it exactly.
    for tool in TOOLS {
        assert!(lookup.contains(&format!("\"{}\" =>", tool.name())));
    }
}

#[test]
fn tool_kind_variants_derive_from_tool_names() {
    // Variant identifiers read as the tool name's own tokens title-cased,
    // so `pca-project` (clap's spelling) and the nested `mr` group read
    // naturally in the exhaustive matches that dispatch on the enum.
    assert_eq!(tool_kind_variant("gwas"), "Gwas");
    assert_eq!(tool_kind_variant("pca-project"), "PcaProject");
    assert_eq!(tool_kind_variant("variant-filter"), "VariantFilter");
    assert_eq!(tool_kind_variant("ld-clump"), "LdClump");
    assert_eq!(tool_kind_variant("pheno-assoc"), "PhenoAssoc");
    assert_eq!(tool_kind_variant("variant-qc"), "VariantQc");
    assert_eq!(tool_kind_variant("mr"), "Mr");
}

/// Every generated config stub declares exactly one typed `tool()`
/// classmethod, with `R` from the table and `S` only when the tool has a
/// summary (a summary-less `S` is left to the PEP 696 stub default).
#[test]
fn stub_configs_declare_typed_tool_classmethods() {
    let fields = vec![ArgField {
        name: "input".into(),
        ty: "String".into(),
        default: None,
        default_is_string: false,
        owner: "GwasArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];
    let render =
        |config: &str| render_stub_class(tool_for(config), &fields, &BTreeMap::new()).unwrap();

    // Reader without summary: two parameters, `S` defaults to `None`.
    assert!(
        render("GwasConfig")
            .contains("    @classmethod\n    def tool(cls) -> Tool[GwasConfig, GwasResults]: ...")
    );
    // Neither reader nor summary: both fall to their `None` defaults.
    assert!(render("PcaConfig").contains("    def tool(cls) -> Tool[PcaConfig, None]: ..."));
    // The LD family lost its summary binding with the metadata cutover:
    // every tool renders the two-parameter form (the run's information
    // is the persisted metadata envelope, and ld-prune's return no
    // longer crosses ruff's line length once the summary type drops).
    assert!(
        render("LdConfig").contains("    def tool(cls) -> Tool[LdConfig, LdPairsResults]: ...")
    );
    assert!(
        render("LdPruneConfig")
            .contains("    def tool(cls) -> Tool[LdPruneConfig, LdPruneResults]: ...")
    );
    assert!(
        render("LdClumpConfig")
            .contains("    def tool(cls) -> Tool[LdClumpConfig, LdClumpResults]: ...")
    );
    // Reader, no summary after the pheno/MR identity cutover: two
    // parameters — their run information is the metadata envelope.
    assert!(
        render("PhenoAssocConfig")
            .contains("    def tool(cls) -> Tool[PhenoAssocConfig, PhenoAssocResults]: ...")
    );
    assert!(render("MrConfig").contains("    def tool(cls) -> Tool[MrConfig, MrResults]: ..."));
}

/// Exactly one `tool()` per generated config, and none on the hand-written
/// conditional configs (conditional GWAS is out of scope).
#[test]
fn pyi_declares_one_tool_classmethod_per_generated_config_only() {
    let args = minimal_args();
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
    let stub = generated_pyi(&classes, &args, minimal_defaults()).unwrap();
    // One `tool()` per config, in either emission shape: the single
    // line, or the wrapped form a too-long return annotation takes
    // (ld-prune's is the first to cross ruff's line length).
    let single_line = stub.matches("def tool(cls) -> Tool[").count();
    let wrapped = stub
        .matches("def tool(\n        cls,\n    ) -> Tool[")
        .count();
    assert_eq!(
        single_line + wrapped,
        TOOLS.len(),
        "every config must declare exactly one tool(), in one of the two shapes"
    );
    for tool in TOOLS {
        assert!(
            stub.contains(&format!("Tool[{}, ", tool.config)),
            "{} missing its tool() stub",
            tool.config
        );
    }
}

/// Every summary value type is declared exactly once in the stub,
/// and lands before the hand-written `EmpiroarError` anchor when the
/// stub carries one — the region the tool surface occupies.
#[test]
fn pyi_declares_the_summary_value_types_once_each_before_the_anchor() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let with_anchor = format!("{classes}class EmpiroarError(RuntimeError):\n    ...\n");

    let stub = generated_pyi(&with_anchor, &args, minimal_defaults()).unwrap();
    for (class, stub_body) in SUMMARY_VALUE_TYPE_STUBS {
        assert_eq!(
            stub.matches(&format!("class {class}:")).count(),
            1,
            "{class} must be declared exactly once"
        );
        assert!(
            stub.contains(stub_body),
            "{class} must carry its generated body verbatim"
        );
    }
    let first_summary = stub.find("class LdChromosomeStats:").unwrap();
    // The last record: the pheno/MR classes are not declared, so
    // `PairwiseMrCounts` closes the block the anchor pins.
    let last_summary = stub.find("class PairwiseMrCounts:").unwrap();
    // Matched without the colon: the hand-written class carries bases.
    let anchor = stub.find("class EmpiroarError").unwrap();
    assert!(first_summary < anchor && last_summary < anchor);

    // Idempotent through the anchor-insertion path too: a second run
    // replaces each class in place and must reproduce the same bytes.
    let again = generated_pyi(&stub, &args, minimal_defaults()).unwrap();
    assert_eq!(stub, again);
}

/// The records' `from_dict` declarations name `Mapping`, so the
/// generator owns that import: it appends `Mapping` to the existing
/// `collections.abc` line (isort-clean: `Callable` sorts first),
/// inserts a standalone one for stubs that carry no `collections.abc`
/// import at all, and never touches an import that already names it.
#[test]
fn mapping_import_migrates_once_and_stays_sorted() {
    const CURRENT_PROLOGUE: &str = concat!(
        "from collections.abc import Callable\n",
        "from typing import Any\n",
    );
    let migrated = ensure_mapping_import(CURRENT_PROLOGUE.to_string());
    assert_eq!(
        migrated,
        concat!(
            "from collections.abc import Callable, Mapping\n",
            "from typing import Any\n",
        )
    );
    // Idempotent: the first run's output is a fixed point.
    assert_eq!(ensure_mapping_import(migrated.clone()), migrated);

    // A stub with no `collections.abc` import gains one ahead of the
    // `typing` import (sorted position).
    let bare = "from typing import Any\n\nclass Tool: ...\n";
    let migrated_bare = ensure_mapping_import(bare.to_string());
    assert_eq!(
        migrated_bare,
        "from collections.abc import Mapping\nfrom typing import Any\n\nclass Tool: ...\n"
    );
    assert_eq!(ensure_mapping_import(migrated_bare.clone()), migrated_bare);

    // An unknown `collections.abc` shape is left alone rather than
    // guessed at — the assertion documents the honest limitation.
    let unknown = "from collections.abc import Sequence\n";
    assert_eq!(ensure_mapping_import(unknown.to_string()), unknown);
}

#[test]
fn supports_index_import_lands_in_the_typing_line_once() {
    let source = "from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar\n";
    let migrated = ensure_supports_index_import(source.to_string());
    assert_eq!(
        migrated,
        "from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, SupportsIndex, TypeVar\n"
    );
    assert_eq!(ensure_supports_index_import(migrated.clone()), migrated);

    // A stub that already declares the method still gains the import.
    let declared = concat!(
        "from typing import Protocol, TypeVar\n",
        "    def __reduce_ex__(self, protocol: SupportsIndex) -> tuple[Any, ...]: ...\n",
    );
    let with_method = ensure_supports_index_import(declared.to_string());
    assert!(with_method.contains("Protocol, SupportsIndex, TypeVar"));
    assert_eq!(
        ensure_supports_index_import(with_method.clone()),
        with_method
    );
}

/// The pheno/MR summary classes are dropped from the stub by the generator
/// (they have no runtime class, registration or export), while unrelated
/// declarations survive byte-intact — the record class and the hand-written
/// anchor — and a second pass over the first pass's output is a
/// byte-identical no-op.
#[test]
fn stale_summary_class_sections_drop_once_and_leave_neighbors_intact() {
    // The stub's own one-blank-line section spacing, with both stale classes
    // in their earlier position between a record class and the hand-written
    // anchor.
    let fixture = concat!(
        "class LdReportSummary:\n",
        "    window_kb: int\n",
        "\n",
        "class PhenoAssocSummary:\n",
        "    \"\"\"Summary of a pheno-assoc run.\"\"\"\n",
        "\n",
        "    run_id: str\n",
        "\n",
        "    @classmethod\n",
        "    def from_json(cls, raw: str) -> PhenoAssocSummary: ...\n",
        "\n",
        "class PairwiseMrCounts:\n",
        "    \"\"\"Pair accounting from a pairwise-MR run.\"\"\"\n",
        "\n",
        "    estimates: int\n",
        "\n",
        "class MrSummary:\n",
        "    \"\"\"Summary of a pairwise-MR run.\"\"\"\n",
        "\n",
        "    run_id: str\n",
        "\n",
        "    counts: PairwiseMrCounts\n",
        "\n",
        "class EmpiroarError(RuntimeError):\n",
        "    ...\n",
    );
    let expected = concat!(
        "class LdReportSummary:\n",
        "    window_kb: int\n",
        "\n",
        "class PairwiseMrCounts:\n",
        "    \"\"\"Pair accounting from a pairwise-MR run.\"\"\"\n",
        "\n",
        "    estimates: int\n",
        "\n",
        "class EmpiroarError(RuntimeError):\n",
        "    ...\n",
    );
    let dropped = drop_retired_class_sections(fixture.to_string());
    assert_eq!(dropped, expected);
    // Idempotent: the first pass's output is a fixed point.
    assert_eq!(drop_retired_class_sections(dropped.clone()), dropped);
}

