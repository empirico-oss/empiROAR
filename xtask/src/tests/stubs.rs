#[test]
fn every_stub_config_class_declares_the_shared_generated_methods() {
    // Hand-written classes that carry `to_cli_tokens` must still receive every
    // method in `GENERATED_STUB_METHODS`, or the stub drifts from the pyclass.
    // Asserting over the block itself keeps this covering methods added later.
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .chain(
            ["GwasConditionalConfig", "GwasConditionalLociConfig"]
                .into_iter()
                .map(|config| {
                    format!(
                        "class {config}:\n    threads: int | None\n    log: str | None\n    no_log: bool\n    quiet: bool\n    def to_cli_tokens(self) -> list[str]: ...\n    def to_cli_str(self) -> str: ...\n\n"
                    )
                }),
        )
        .collect::<String>();
    let stub = generated_pyi(&classes, &args, minimal_defaults()).unwrap();
    for tool in TOOLS {
        assert!(
            stub.contains(&format!("class {}:", tool.config)),
            "{} missing",
            tool.config
        );
    }
    let methods = GENERATED_STUB_METHODS
        .lines()
        .filter_map(|line| line.trim().strip_prefix("def "))
        .filter_map(|line| line.split('(').next())
        .collect::<Vec<_>>();
    assert!(
        methods.contains(&"to_dict") && methods.contains(&"__getnewargs_ex__"),
        "expected the shared block to declare to_dict and the pickle protocol: {methods:?}"
    );
    // Count within the config-class region only: the generated settings
    // section legitimately declares its own `ProcessSettings.to_dict`,
    // which is a different surface, not a config class.
    let config_region = &stub[..stub.find(SETTINGS_STUBS_BEGIN).expect("settings section")];
    for method in methods {
        // The metadata records declare their own `to_dict` (the serde
        // mapping surface) beside the config classes' shared block, so
        // that count carries them; the other shared methods (CLI
        // rendering, pickle protocol) stay config-only and count 0.
        let record_declarations = SUMMARY_VALUE_TYPE_STUBS
            .iter()
            .filter(|(_, body)| body.contains(&format!("def {method}(")))
            .count();
        assert_eq!(
            config_region.matches(&format!("def {method}(")).count(),
            // Every generated config class (one per TOOLS descriptor) plus
            // the two hand-written conditional classes and metadata records,
            // excluding the separate process-settings section below.
            TOOLS.len() + 2 + record_declarations,
            "every config class, generated or hand-written, must declare {method}:\n{stub}"
        );
    }
}

#[test]
fn generated_stub_replaces_every_direct_config_with_canonical_fields() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();
    let stub = generated_pyi(
        &(classes + "class Unrelated: ...\n"),
        &args,
        minimal_defaults(),
    )
    .unwrap();
    assert!(stub.contains("class GwasConfig:"));
    assert!(stub.contains("input: str"));
    assert!(stub.contains("class Unrelated: ..."));
    assert!(!stub.contains("genetic_data_path"));
}

#[test]
fn generated_stub_is_ruff_stable_for_long_compression_types_and_class_spacing() {
    let fields = vec![ArgField {
        name: "genotype_compression".into(),
        ty: "String".into(),
        default: None,
        default_is_string: false,
        owner: "VariantFilterArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];

    let rendered =
        render_stub_class(tool_for("VariantFilterConfig"), &fields, &BTreeMap::new()).unwrap();
    assert!(rendered.contains(
        "    genotype_compression: (\n        GenotypeColumnCompression | Literal[\"zstd\", \"uncompressed\", \"snappy\"]\n    )"
    ));
    assert!(rendered.ends_with("\n\n"));
}

/// Keep the shorthand a Bound-receiver delegation to each config's own tool.
#[test]
fn rendered_configs_delegate_run_to_the_tool_surface() {
    let fields = vec![ArgField {
        name: "input".into(),
        ty: "String".into(),
        default: None,
        default_is_string: false,
        owner: "SampleArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];

    let rendered = render_config(tool_for("SampleConfig"), &fields, &BTreeMap::new()).unwrap();
    assert!(
        rendered.contains(
            "fn run<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<crate::tool::RunHandle>"
        ),
        "the shorthand must take the receiver as a Bound ref and return the typed handle:\n{rendered}"
    );
    assert!(
        rendered.contains("crate::tool::Tool::from_kind(ToolKind::Sample).run(py, slf.as_any())"),
        "the shorthand must re-enter the tool surface with this class's own generated kind:\n{rendered}"
    );
    let tool = rendered
        .find("fn tool(_cls: &Bound<'_, PyType>)")
        .expect("the tool classmethod");
    let run = rendered.find("fn run<'py>").expect("the run shorthand");
    assert!(tool < run, "run must follow tool() in the pymethods impl");
}

/// Preserve precise two-arity handles beside tool(), including reader-less tools.
#[test]
fn rendered_stub_classes_declare_the_run_shorthand_beside_tool() {
    let fields = vec![ArgField {
        name: "input".into(),
        ty: "String".into(),
        default: None,
        default_is_string: false,
        owner: "GwasArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];

    let rendered = render_stub_class(tool_for("GwasConfig"), &fields, &BTreeMap::new()).unwrap();
    assert!(
        rendered.contains("    def run(self) -> RunHandle[GwasConfig, GwasResults]: ..."),
        "the shorthand stub must specialize the two-arity handle:\n{rendered}"
    );
    let tool = rendered.find("    def tool(cls)").expect("the tool() stub");
    let run = rendered
        .find("    def run(self)")
        .expect("the run() shorthand stub");
    let init = rendered
        .find("    def __init__(")
        .expect("the constructor stub");
    assert!(
        tool < run && run < init,
        "the shorthand sits between tool() and the constructor:\n{rendered}"
    );

    let readerless = vec![ArgField {
        name: "input".into(),
        ty: "String".into(),
        default: None,
        default_is_string: false,
        owner: "PcaArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];
    let rendered = render_stub_class(tool_for("PcaConfig"), &readerless, &BTreeMap::new()).unwrap();
    assert!(rendered.contains("    def run(self) -> RunHandle[PcaConfig, None]: ..."));
}

/// Only tool-backed configs gain run(); regeneration stays idempotent.
#[test]
fn every_generated_config_class_declares_run_and_the_conditional_classes_do_not() {
    let args = minimal_args();
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .chain(
            ["GwasConditionalConfig", "GwasConditionalLociConfig"]
                .into_iter()
                .map(|config| {
                    format!("class {config}:\n    def to_cli_tokens(self) -> list[str]: ...\n\n")
                }),
        )
        .collect::<String>();
    let stub = generated_pyi(&classes, &args, minimal_defaults()).unwrap();
    for tool in TOOLS {
        let expected = format!(
            "    def run(self) -> RunHandle[{}, {}]: ...",
            tool.config,
            tool.results.unwrap_or("None")
        );
        assert!(
            stub.contains(&expected),
            "{} must declare its typed run shorthand:\n{stub}",
            tool.config
        );
    }
    // Exclude the descriptor's argument-taking run and the settings section.
    let config_region = &stub[..stub.find(SETTINGS_STUBS_BEGIN).expect("settings section")];
    assert_eq!(
        config_region.matches("def run(self) ->").count(),
        TOOLS.len(),
        "only the generated config classes declare the shorthand:\n{stub}"
    );
    let again = generated_pyi(&stub, &args, minimal_defaults()).unwrap();
    assert_eq!(stub, again);
}

#[test]
fn rendered_compression_fields_project_canonical_strings_on_both_dict_surfaces() {
    // The `kind` match is keyed off (declaring struct, field name), so the
    // declared `ty` here is irrelevant: any compression field renders as
    // `PyGenotypeColumnCompression` with the canonical-spelling projection.
    // A default keeps the field out of the required (positional) set so
    // the pickle keyword surface is exercised alongside `to_dict`.
    let fields = vec![ArgField {
        name: "genotype_compression".into(),
        ty: "String".into(),
        default: Some("GenotypeColumnCompression::default()".into()),
        default_is_string: false,
        owner: "ConvertArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];

    let rendered = render_config(tool_for("ConvertConfig"), &fields, &BTreeMap::new()).unwrap();
    // `to_dict` and the pickle keyword state share the `set_items` generator,
    // so both surfaces must carry the canonical string, not the enum object.
    assert!(
        rendered.contains(
            "dict.set_item(\"genotype_compression\", self.genotype_compression.as_str())?;"
        )
    );
    assert!(rendered.contains(
        "kwargs.set_item(\"genotype_compression\", self.genotype_compression.as_str())?;"
    ));
    // The getter/field type stays the PyO3 enum; only the dict projection changes.
    assert!(
        rendered.contains("#[pyo3(get)] pub genotype_compression: PyGenotypeColumnCompression,")
    );
    // The constructor still parses through the enum-accepting seam.
    assert!(rendered.contains("parse_genotype_compression(&value)?"));
}

#[test]
fn sample_qc_sample_set_projects_as_an_optional_string_map() {
    let structs = parse_args_structs(&workspace_args_source()).unwrap();
    let sample_set = structs["SampleQcArgs"]
        .iter()
        .find(|field| field.name == "sample_set")
        .unwrap();
    assert_eq!(python_type(sample_set), "dict[str, str] | None");
    assert_eq!(py_default(sample_set, &BTreeMap::new()).unwrap(), "None");
}

#[test]
fn python_stub_preserves_spaces_in_string_defaults() {
    let field = ArgField {
        name: "description".into(),
        ty: "String".into(),
        default: Some("\"Filtered dataset\"".into()),
        default_is_string: true,
        owner: "VariantFilterArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    };

    assert_eq!(
        py_default(&field, &BTreeMap::new()).unwrap(),
        "\"Filtered dataset\""
    );
}

#[test]
fn generated_constructor_validates_each_value_enum_field() {
    let fields = vec![ArgField {
        name: "bim_ref_allele".into(),
        ty: "BimRefAllele".into(),
        default: Some("BimRefAllele::Unknown".into()),
        default_is_string: false,
        owner: "ConvertArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    }];

    let rendered = render_config(tool_for("ConvertConfig"), &fields, &BTreeMap::new()).unwrap();
    let constructor = rendered.split("Ok(Self").next().unwrap();
    assert!(constructor.contains(
        "parse_value_enum::<empiroar::BimRefAllele>(&bim_ref_allele, \"bim_ref_allele\")?;"
    ));
}

#[test]
fn value_enum_spellings_follow_clap_renaming() {
    let file = syn::parse_file(
        r#"
        #[derive(clap::ValueEnum, Clone)]
        pub enum Kebab { First, TwoPart, #[value(name = "custom")] Renamed, #[value(skip)] Hidden }
        #[derive(clap::ValueEnum, Clone)]
        #[clap(rename_all = "lower")]
        pub enum Lower { Wald, LrtTwo }
        pub enum NotClap { A }
        #[derive(NotValueEnum)]
        pub enum LookAlike { A }
        "#,
    )
    .unwrap();
    let enums = parse_value_enums(&file);
    assert_eq!(enums["Kebab"], ["first", "two-part", "custom"]);
    assert_eq!(enums["Lower"], ["wald", "lrttwo"]);
    assert!(!enums.contains_key("NotClap"));
    assert!(!enums.contains_key("LookAlike"));
}

#[test]
fn workspace_enum_fields_are_typed_as_their_clap_literals() {
    let structs = parse_args_structs(&workspace_args_source()).unwrap();
    let field = |name: &str| {
        structs["GwasArgs"]
            .iter()
            .find(|field| field.name == name)
            .unwrap()
            .clone()
    };
    assert_eq!(
        python_type(&field("binary_correction")),
        r#"Literal["firth", "spa", "none"]"#
    );
    assert_eq!(
        python_type(&field("write_mode")),
        r#"Literal["error-if-exists", "overwrite", "append-skip-existing"]"#
    );
    assert!(
        field("binary_correction")
            .summary
            .is_some_and(|summary| summary.starts_with("Corrections applied"))
    );
}

#[test]
fn external_value_enum_literals_have_runtime_spelling_checks() {
    let args = workspace_args_source();
    let structs = parse_args_structs(&args).unwrap();
    let defaults = include_str!("../../../crates/empiroar/src/cli/embed_defaults.rs");
    let projection = projection_manifest(&args, defaults).unwrap();
    for (args, field, literals, test_name) in [
        (
            "LdArgs",
            "metrics",
            r#"Literal["r2", "r2,dprime"]"#,
            "ld_metrics_spellings_match_clap",
        ),
        (
            "ConvertArgs",
            "vcf_multiallelic",
            r#"Literal["split", "first-alt-only", "error"]"#,
            "convert_vcf_multiallelic_spellings_match_clap",
        ),
    ] {
        let field = structs[args].iter().find(|arg| arg.name == field).unwrap();
        assert_eq!(python_type(field), literals);
        assert!(projection.contains(&format!("fn {test_name}()")));
    }
}

#[test]
fn from_str_enum_fields_are_typed_as_their_listed_spellings() {
    let structs = parse_args_structs(&workspace_args_source()).unwrap();
    let python_type_of = |args: &str, name: &str| {
        python_type(
            structs[args]
                .iter()
                .find(|field| field.name == name)
                .unwrap(),
        )
    };
    assert_eq!(
        python_type_of("MulticomboArgs", "missing_policy"),
        r#"Literal["null-if-ambiguous", "default-if-any-missing"]"#
    );
    assert_eq!(
        python_type_of("MrArgs", "decline_recording"),
        r#"Literal["counts", "per-pair"]"#
    );
    assert_eq!(
        python_type_of("GwasArgs", "trait_type"),
        r#"Literal["binary", "quantitative"] | None"#
    );
}

#[test]
fn optional_value_enum_is_an_optional_string_parsed_only_when_set() {
    let field = ArgField {
        name: "hard_calls".into(),
        ty: "Option < HardCallRuleName >".into(),
        default: None,
        default_is_string: false,
        owner: "ConvertArgs".into(),
        flatten_path: Vec::new(),
        ..ArgField::default()
    };
    assert_eq!(config_type(&field), "Option<String>");
    assert_eq!(python_type(&field), "str | None");
    assert_eq!(py_default(&field, &BTreeMap::new()).unwrap(), "None");
    assert_eq!(rust_default(&field).as_deref(), Some("None"));

    let rendered = render_config(tool_for("ConvertConfig"), &[field], &BTreeMap::new()).unwrap();
    let constructor = rendered.split("Ok(Self").next().unwrap();
    assert!(constructor.contains(
        "if let Some(value) = &hard_calls { parse_value_enum::<empiroar::cli::args::HardCallRuleName>(value, \"hard_calls\")?; }"
    ));
    assert!(rendered.contains(
        "hard_calls: self.hard_calls.as_deref().map(|value| parse_value_enum::<empiroar::cli::args::HardCallRuleName>(value, \"hard_calls\")).transpose()?"
    ));
}

#[test]
fn generated_surface_owns_all_direct_pyclasses_without_legacy_delegation() {
    let manifest = projection_manifest(&minimal_args(), minimal_defaults()).unwrap();
    assert_eq!(manifest.matches("pub struct ").count(), TOOLS.len());
    assert_eq!(manifest.matches("pub fn into_args").count(), TOOLS.len());
    assert!(!manifest.contains("include!("));
    assert!(!manifest.contains("crate::bridge"));
}

#[test]
fn stale_check_rejects_different_checked_in_content() {
    let path = std::env::temp_dir().join(format!("empiroar-codegen-stale-{}", std::process::id()));
    fs::write(&path, "stale").unwrap();
    let error = write_or_check(&path, "fresh", true).unwrap_err();
    fs::remove_file(&path).unwrap();
    assert!(error.to_string().contains("generated output is stale"));
}

#[test]
fn defaults_fixture_change_updates_python_default() {
    let args = minimal_args().replace(
        "pub struct GwasArgs { #[arg(long = \"input\")] pub input: String }",
        r#"pub struct GwasArgs { #[arg(long = "input")] pub input: String, #[arg(long = "block-size", default_value_t = embed_defaults::GWAS_BLOCK_SIZE)] pub block_size: usize }"#,
    );
    let classes = TOOLS
        .iter()
        .map(|tool| format!("class {}: ...\n", tool.config))
        .collect::<String>();

    let before = generated_pyi(
        &classes,
        &args,
        "pub const GWAS_BLOCK_SIZE: usize = 20_000;",
    )
    .unwrap();
    let after = generated_pyi(
        &classes,
        &args,
        "pub const GWAS_BLOCK_SIZE: usize = 32_000;",
    )
    .unwrap();

    assert!(before.contains("block_size: int = 20000"));
    assert!(after.contains("block_size: int = 32000"));
}

#[test]
fn codegen_rejects_unknown_option() {
    let error = parse_codegen_options(["codegen", "--chek"]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("usage: cargo xtask codegen [--check]")
    );
}

#[test]
fn long_literal_parameters_take_the_shape_ruff_formats_them_to() {
    let short = optional_parameter("mode", "Literal[\"a\", \"b\"]", "\"a\"");
    assert_eq!(short, "        mode: Literal[\"a\", \"b\"] = \"a\",");

    let wrapped = optional_parameter(
        "missing_policy",
        "Literal[\"null-if-ambiguous\", \"default-if-any-missing\"]",
        "\"null-if-ambiguous\"",
    );
    assert_eq!(
        wrapped,
        concat!(
            "        missing_policy: Literal[\n",
            "            \"null-if-ambiguous\", \"default-if-any-missing\"\n",
            "        ] = \"null-if-ambiguous\","
        )
    );

    let members = (0..8)
        .map(|i| format!("\"member-number-{i}\""))
        .collect::<Vec<_>>();
    let exploded = optional_parameter(
        "policy",
        &format!("Literal[{}]", members.join(", ")),
        "\"member-number-0\"",
    );
    assert!(exploded.starts_with("        policy: Literal[\n            \"member-number-0\",\n"));
    assert!(
        exploded.ends_with("            \"member-number-7\",\n        ] = \"member-number-0\",")
    );
}
