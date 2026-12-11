#[test]
fn reader_input_fields_extract_through_the_input_ref_helper() {
    let rendered = render_workspace_config("VariantFilterConfig");
    assert!(rendered.contains("extract_input_path(&"));
    assert!(rendered.contains(r#""VariantFilterConfig", "input", &["RoarDataset"]"#));
    let include = rendered
        .lines()
        .find(|line| line.contains("let (include_samples_explicit"))
        .unwrap();
    let include = include.replace(' ', "");
    assert!(
        include.contains("value.extract::<Option<String>>()?")
            || include.contains("value.extract::<String>()?")
    );
    assert!(!include.contains("extract_input_path"));
}

#[test]
fn optional_reader_input_keeps_none_semantics() {
    let rendered = render_workspace_config("GwasConfig");
    let loco = rendered
        .lines()
        .find(|line| line.contains("let (loco_root_explicit"))
        .unwrap();
    assert!(loco.contains(
        "Some(value) if !value.is_none() => Some(crate::input_ref::extract_input_path(&value"
    ));
    assert!(loco.contains(r#""GwasConfig", "loco_root", &["WgrResults"]"#));
    assert!(loco.contains("_ => None"));
}

#[test]
fn input_provenance_round_trips_on_every_dict_surface() {
    for tool in TOOLS {
        let rendered = render_workspace_config(tool.config);
        assert!(
            rendered.contains("input_provenance=None"),
            "{}",
            tool.config
        );
        assert!(
            rendered.contains(
                r#"dict.set_item("input_provenance", crate::input_ref::provenance_to_py"#
            )
        );
        assert!(
            rendered.contains(
                r#"kwargs.set_item("input_provenance", crate::input_ref::provenance_to_py"#
            )
        );
        assert!(rendered.contains("#[getter]\n            fn input_provenance"));
        let record = rendered
            .lines()
            .find(|line| line.contains("let explicit = record_explicit"))
            .unwrap();
        assert!(!record.contains("input_provenance"));
        let into_args = rendered.split("pub fn into_args").nth(1).unwrap();
        assert!(!into_args.contains("provenance"));
    }
}

#[test]
fn configs_without_reader_inputs_still_accept_input_provenance() {
    let rendered = render_workspace_config("PhenoAssocConfig");
    assert!(rendered.contains("let input_refs = crate::input_ref::InputProvenance::new();"));
    assert!(!rendered.contains("let mut input_refs"));
    assert!(rendered.contains(r#"merge_supplied_provenance("PhenoAssocConfig", input_refs, supplied_provenance.as_ref(), &[])"#));
}

#[test]
fn stub_types_reader_inputs_as_unions_but_keeps_str_properties() {
    let structs = parse_args_structs(&minimal_args()).unwrap();
    let tool = tool_for("VariantFilterConfig");
    let stub = render_stub_class(tool, &structs[tool.args], &BTreeMap::new()).unwrap();
    assert!(stub.contains("    input: str\n"));
    assert!(stub.contains("        input: str | RoarDataset,"));
    let fields = parse_args_structs(&minimal_args().replace(
        "pub struct GwasArgs { #[arg(long = \"input\")] pub input: String }",
        "pub struct GwasArgs { #[arg(long)] pub loco_root: Option<String> }",
    ))
    .unwrap();
    let stub = render_stub_class(
        tool_for("GwasConfig"),
        &fields["GwasArgs"],
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(stub.contains("    loco_root: str | None\n"));
    assert!(stub.contains("        loco_root: str | WgrResults | None = None,"));
}

#[test]
fn stub_declares_input_provenance_on_every_generated_config() {
    let structs = parse_args_structs(&minimal_args()).unwrap();
    for tool in TOOLS {
        let stub = render_stub_class(&tool, &structs[tool.args], &BTreeMap::new()).unwrap();
        assert!(stub.contains("    input_provenance: dict[str, InputRef]\n"));
        assert!(stub.contains("        quiet: bool = False,\n        input_provenance: Mapping[str, InputRef] | None = None,"));
        if tool.config == "ConvertConfig" {
            assert!(stub.contains(
                "input_provenance: Mapping[str, InputRef] | None = None,\n        **kwargs: object,"
            ));
        }
    }
}

#[test]
fn input_ref_import_is_inserted_once() {
    let source = "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    import pyarrow\n\n    from empiroar.results.results import (\n        RoarDataset,\n    )\n";
    let generated = generated_pyi(source, &minimal_args(), "").unwrap();
    let second = generated_pyi(&generated, &minimal_args(), "").unwrap();
    assert_eq!(generated, second);
    assert_eq!(
        generated
            .matches("    from empiroar.core.inputs import InputRef\n")
            .count(),
        1
    );
    assert!(
        generated.contains("    import pyarrow\n\n    from empiroar.core.inputs import InputRef\n")
    );
}

#[test]
fn missing_config_classes_are_seeded_before_the_next_table_tool() {
    let all_but_variant_qc = TOOLS
        .iter()
        .filter(|tool| tool.config != "VariantQcConfig")
        .map(|tool| format!("class {}:\n    ...\n", tool.config))
        .collect::<String>();
    let seeded = ensure_config_class_headers(all_but_variant_qc.clone());
    let qc = seeded.find("class VariantQcConfig:\n").expect("seeded");
    let filter = seeded.find("class VariantFilterConfig:").unwrap();
    assert!(qc < filter, "seeded header keeps table order");
    assert_eq!(
        seeded.len(),
        all_but_variant_qc.len() + "class VariantQcConfig:\n".len()
    );
    assert_eq!(ensure_config_class_headers(seeded.clone()), seeded);
}

#[test]
fn tools_table_carries_the_stub_type_table() {
    // The stub type table, including variant-qc and sample-qc: config/args
    // pair, resolved clap identity, the stub-only results reader `R`, and the
    // reader-input column. Pinning it here means a drifted row fails before
    // the generator renders a typed surface from this table. Run information
    // for every row lives in the v2 metadata envelope, so the table has no
    // summary column.
    type ToolRow = (
        &'static str,
        &'static str,
        &'static [&'static str],
        Option<&'static str>,
        &'static [(&'static str, &'static [&'static str])],
    );
    let expected: &[ToolRow] = &[
        (
            "GwasConfig",
            "GwasArgs",
            &["gwas"],
            Some("GwasResults"),
            &[("genetic_data", ROAR_INPUT), ("loco_root", WGR_INPUT)],
        ),
        (
            "WgrConfig",
            "WgrArgs",
            &["wgr"],
            Some("WgrResults"),
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "MetaConfig",
            "MetaArgs",
            &["meta"],
            Some("MetaResults"),
            &[("gwas_output", GWAS_INPUT)],
        ),
        (
            "PcaConfig",
            "PcaArgs",
            &["pca"],
            None,
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "ProjectionConfig",
            "ProjectArgs",
            &["pca-project"],
            None,
            &[
                ("genetic_data", ROAR_INPUT),
                ("reference_genetic_data", ROAR_INPUT),
            ],
        ),
        (
            "GrmConfig",
            "GrmArgs",
            &["grm"],
            None,
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "KingConfig",
            "KingArgs",
            &["king"],
            None,
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "ConvertConfig",
            "ConvertArgs",
            &["convert"],
            Some("RoarDataset"),
            &[("input", ROAR_INPUT)],
        ),
        (
            "VariantQcConfig",
            "VariantQcArgs",
            &["variant-qc"],
            Some("VariantQcResults"),
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "VariantFilterConfig",
            "VariantFilterArgs",
            &["variant-filter"],
            Some("RoarDataset"),
            &[("input", ROAR_INPUT)],
        ),
        (
            "SampleConfig",
            "SampleArgs",
            &["experimental", "sample"],
            Some("RoarDataset"),
            &[("input", ROAR_INPUT)],
        ),
        (
            "BurdenConfig",
            "BurdenArgs",
            &["experimental", "burden"],
            Some("RoarDataset"),
            &[("input", ROAR_INPUT)],
        ),
        (
            "SampleQcConfig",
            "SampleQcArgs",
            &["sample-qc"],
            Some("SampleQcResults"),
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "LdConfig",
            "LdArgs",
            &["ld"],
            Some("LdPairsResults"),
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "LdPruneConfig",
            "LdPruneArgs",
            &["ld-prune"],
            Some("LdPruneResults"),
            &[("genetic_data", ROAR_INPUT)],
        ),
        (
            "LdClumpConfig",
            "LdClumpArgs",
            &["ld-clump"],
            Some("LdClumpResults"),
            &[("genetic_data", ROAR_INPUT), ("gwas_results", GWAS_INPUT)],
        ),
        // Pheno-assoc and MR report identity only: their run information lives
        // in the v2 metadata envelope. Neither takes a dataset or reader output as
        // an input, so the reader-input column is empty.
        (
            "PhenoAssocConfig",
            "PhenoAssocArgs",
            &["pheno-assoc"],
            Some("PhenoAssocResults"),
            &[],
        ),
        (
            "MrConfig",
            "MrArgs",
            &["experimental", "mr"],
            Some("MrResults"),
            &[],
        ),
        (
            "GwasFilterConfig",
            "GwasFilterArgs",
            &["experimental", "gwas-filter"],
            None,
            &[],
        ),
        (
            "HailFilterConfig",
            "HailFilterArgs",
            &["experimental", "hail-filter"],
            None,
            &[],
        ),
        (
            "FinemapSusiexConfig",
            "FinemapSusiexArgs",
            &["experimental", "finemap-susiex"],
            Some("SusiexResults"),
            &[],
        ),
        (
            "MulticomboConfig",
            "MulticomboArgs",
            &["experimental", "multicombo"],
            Some("RoarDataset"),
            &[("input", ROAR_INPUT)],
        ),
    ];
    assert_eq!(TOOLS.len(), expected.len());
    for (tool, expected_row) in TOOLS.iter().zip(expected.iter()) {
        let (config, args, command, results, inputs) = expected_row;
        assert_eq!(tool.config, *config);
        assert_eq!(tool.args, *args);
        assert_eq!(tool.command, *command);
        assert_eq!(tool.results, *results);
        assert_eq!(
            tool.inputs
                .iter()
                .map(|input| (input.field, input.readers))
                .collect::<Vec<_>>(),
            *inputs,
            "reader-input column drifted for {config}"
        );
    }

    // One row per config class, args struct, and tool name: the later
    // name-keyed lookups cannot collide.
    let unique = |values: Vec<&str>| values.iter().collect::<BTreeSet<_>>().len() == values.len();
    assert!(unique(TOOLS.iter().map(|tool| tool.config).collect()));
    assert!(unique(TOOLS.iter().map(|tool| tool.args).collect()));
    assert!(unique(TOOLS.iter().map(|tool| tool.name()).collect()));

    // The nested experimental MR subcommand keeps its
    // group tokens in the CLI identity but is named by its leaf token, and
    // its results type is MrResults (MrInstrumentsResults stays reachable
    // through its own from_run reader).
    let mr = TOOLS.iter().find(|tool| tool.config == "MrConfig").unwrap();
    assert_eq!(mr.command, ["experimental", "mr"].as_slice());
    assert_eq!(mr.name(), "mr");
    assert_eq!(mr.results, Some("MrResults"));
    // ProjectionConfig follows clap's "pca-project", not the old Python
    // handle's "project".
    let projection = TOOLS
        .iter()
        .find(|tool| tool.config == "ProjectionConfig")
        .unwrap();
    assert_eq!(projection.name(), "pca-project");
    // Reader-less tools carry R=None rather than a fabricated reader type.
    let readerless: Vec<&str> = TOOLS
        .iter()
        .filter(|tool| tool.results.is_none())
        .map(|tool| tool.config)
        .collect();
    assert_eq!(
        readerless,
        [
            "PcaConfig",
            "ProjectionConfig",
            "GrmConfig",
            "KingConfig",
            "GwasFilterConfig",
            "HailFilterConfig",
        ]
        .as_slice()
    );
}
