#[test]
fn occurrence_extractor_includes_a_new_field_and_skips_the_allowlist() {
    let source = r#"
        pub enum Commands {
            #[command(name = "sample-command")]
            Sample(GwasArgs),
        }
        pub struct GwasArgs {
            #[arg(long = "explicit-name")]
            pub values: Vec<String>,
            #[arg(long = "block-size", default_value_t = 20_000)]
            pub block_size: usize,
            #[arg(long = "run-id")]
            pub run_id: Option<String>,
            #[command(flatten)]
            pub annotations: RunAnnotationArgs,
        }
        pub struct RunAnnotationArgs {
            #[arg(long = "description")]
            pub description: Option<String>,
            #[arg(long = "tags")]
            pub tags: Option<String>,
            #[arg(long = "kept")]
            pub kept: Option<String>,
        }
    "#;
    // The fixture struct is named GwasArgs so it is one of TOOLS. A field
    // added here must appear in the extractor; allowlisted names must not.
    let generated = renderer_manifest(source).unwrap();
    assert!(generated.contains("insert_occurrence(&mut set, matches, \"values\")"));
    assert!(generated.contains("insert_occurrence(&mut set, matches, \"block_size\")"));
    assert!(generated.contains("insert_occurrence(&mut set, matches, \"kept\")"));
    assert!(generated.contains("pub fn gwas_occurrences"));
    assert!(generated.contains("pub fn occurrences("));
    assert!(!generated.contains("insert_occurrence(&mut set, matches, \"run_id\")"));
    assert!(!generated.contains("insert_occurrence(&mut set, matches, \"description\")"));
    assert!(!generated.contains("insert_occurrence(&mut set, matches, \"tags\")"));
    assert!(!generated.contains("insert_occurrence(&mut set, matches, \"threads\")"));
}

#[test]
fn record_explicit_keeps_a_default_keyword_and_drops_an_omission() {
    // Stand-in for the generated constructor: a keyword equal to the default
    // is present; an omitted keyword is not. The Python wheel is not required.
    let names = ["genetic_data", "block_size", "threads", "run_id", "spa"];
    let supplied = [true, true, true, false, false];
    let explicit = super::record_explicit(&names, &supplied);
    assert!(explicit.contains("genetic_data"));
    assert!(explicit.contains("block_size"));
    assert!(!explicit.contains("spa"));
    assert!(!explicit.contains("threads"));
    assert!(!explicit.contains("run_id"));
}

#[test]
fn generated_constructor_records_presence_through_the_shared_helper() {
    let manifest = projection_manifest(&minimal_args(), minimal_defaults()).unwrap();
    assert!(manifest.contains("record_explicit("));
    assert!(manifest.contains("fn __setstate__"));
    assert!(manifest.contains("fn __reduce_ex__"));
    assert!(manifest.contains("pub fn explicit_parameters"));
    assert!(manifest.contains("fn parameter_report"));
    assert!(manifest.contains("gwas_parameter_report"));
    assert!(manifest.contains("input_explicit"));
}

#[test]
fn renderer_rejects_unclassified_keyed_repeatable_flags() {
    let source = r#"
        pub enum Commands { SampleQc(SampleQcArgs) }
        pub struct SampleQcArgs {
            #[arg(long, value_name = "PATH")]
            pub fixture: Vec<String>,
            #[arg(long, value_name = "NAME=VALUE")]
            pub single: Option<String>,
        }
    "#;
    parse_renderer_model(source).unwrap();

    let keyed = source.replace(r#"value_name = "PATH""#, r#"value_name = "NAME=PATH""#);
    let error = parse_renderer_model(&keyed).unwrap_err().to_string();
    assert!(error.contains("SampleQcArgs.fixture"), "{error}");
    assert!(error.contains("Kind::Map"), "{error}");
}

#[test]
fn renderer_parser_keeps_functional_hidden_fields() {
    let source = r#"
        pub enum Commands {
            #[command(name = "sample-command")]
            Sample(GwasArgs),
            Status,
            Help,
        }
        pub struct GwasArgs {
            #[arg(long = "explicit-name", action = clap::ArgAction::Append)]
            pub values: Vec<String>,
            #[arg(long = "python-suppressed")]
            pub python_suppressed: bool,
            #[arg(long = "debug", hide = true)]
            pub debug: Option<String>,
        }
    "#;

    let model = parse_renderer_model(source).unwrap();
    assert_eq!(model.commands[0].command, "sample-command");
    assert_eq!(model.commands[0].args.as_deref(), Some("GwasArgs"));
    assert_eq!(model.commands[1].args, None);
    assert_eq!(model.structs["GwasArgs"].fields.len(), 3);
    assert_eq!(model.structs["GwasArgs"].fields[0].long, "explicit-name");
    assert_eq!(
        model.structs["GwasArgs"].fields[0].action,
        RenderAction::Append
    );
    assert_eq!(
        model.structs["GwasArgs"].fields[1].name,
        "python_suppressed"
    );
    assert_eq!(model.structs["GwasArgs"].fields[2].name, "debug");
}

#[test]
fn renderer_manifest_records_hidden_and_flattened_metadata() {
    let source = r#"
        pub enum Commands { Parent(ParentArgs) }
        pub struct ParentArgs {
            #[command(flatten)] pub child: ChildArgs,
            #[arg(long = "visible")] pub visible: String,
        }
        pub struct ChildArgs {
            #[arg(long = "debug", hide = true)] pub debug: Option<String>,
        }
    "#;

    let generated = renderer_manifest(source).unwrap();
    assert!(generated.contains("id: \"debug\""));
    assert!(generated.contains("long: \"debug\""));
    assert!(generated.contains("hidden: true"));
    assert!(generated.contains("flattened: true"));
}

#[test]
fn renderer_manifest_gates_every_field() {
    let source = r#"
        pub enum Commands {
            #[cfg(feature = "gwas")]
            Gwas(GwasArgs),
        }
        #[cfg(feature = "gwas")]
        pub struct GwasArgs {
            #[arg(long = "first")] pub first: String,
            #[arg(long = "second")] pub second: String,
            #[arg(long = "min-effective-mac-filter")]
            pub min_effective_mac_filter: Option<u32>,
            #[arg(long = "max-effective-mac-filter")]
            pub max_effective_mac_filter: Option<u32>,
        }
    "#;

    let generated = renderer_manifest(source).unwrap();
    let manifest = generated
        .split("GENERATED_ARGV_MANIFEST")
        .nth(1)
        .unwrap()
        .split("OCCURRENCE_EXCLUSIONS")
        .next()
        .unwrap();
    assert_eq!(manifest.matches("#[cfg(feature = \"gwas\")]").count(), 4);
}

#[test]
fn renderer_parser_marks_set_booleans_and_flattened_structs() {
    let source = r#"
        pub enum Commands { Parent(ParentArgs) }
        pub struct ParentArgs {
            #[command(flatten)]
            pub child: ChildArgs,
            #[arg(long = "enabled", action = clap::ArgAction::Set)]
            pub enabled: bool,
        }
        pub struct ChildArgs { #[arg(long = "value")] pub value: String }
    "#;

    let model = parse_renderer_model(source).unwrap();
    let fields = &model.structs["ParentArgs"].fields;
    assert!(fields[0].flatten);
    assert_eq!(fields[1].action, RenderAction::Set);
}

#[test]
fn generated_renderer_uses_tokens_not_shell_splitting() {
    let source = r#"
        pub enum Commands { Sample(SampleArgs), Help }
        pub struct SampleArgs {
            #[arg(long = "value")] pub value: String,
            #[arg(long = "switch")] pub switch: bool,
        }
    "#;
    let generated = renderer_manifest(source).unwrap();
    assert!(generated.contains("impl CliArgv for SampleArgs"));
    assert!(generated.contains("push_value(tokens, \"--value\""));
    assert!(generated.contains("if self.switch"));
    assert!(generated.contains("Commands::Help =>"));
}

#[test]
fn generated_renderer_rejects_conflicting_populated_fields() {
    let source = r#"
        pub enum Commands { Sample(SampleArgs) }
        pub struct SampleArgs {
            #[arg(long = "left", conflicts_with = "right")] pub left: Option<String>,
            #[arg(long = "right")] pub right: Vec<String>,
        }
    "#;
    let generated = renderer_manifest(source).unwrap();
    assert!(generated.contains("self.left.is_some() && !self.right.is_empty()"));
    assert!(generated.contains("ArgvRenderError::ConflictingArguments"));
}
