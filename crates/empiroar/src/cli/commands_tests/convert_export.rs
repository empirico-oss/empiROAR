#[test]
fn hard_calls_reach_the_config_with_the_default_threshold() {
    use empiroar_core::hard_call_rule::HardCallChoice;
    assert_eq!(
        convert_config(&bgen_with(&["--hard-calls", "probability"])).hard_calls,
        Some(HardCallChoice::Probability {
            min_probability: 0.9
        })
    );
    assert_eq!(
        convert_config(&bgen_with(&[
            "--hard-calls",
            "dosage",
            "--hard-call-max-dosage-distance",
            "0.5"
        ]))
        .hard_calls,
        Some(HardCallChoice::Dosage {
            max_dosage_distance: 0.5
        })
    );
    assert_eq!(convert_config(BGEN_INGEST).hard_calls, None);
}

/// The domain is core's: `[0, 0.5]` for the distance and `[0, 1]` for the
/// probability, refused by the flag's name.
#[test]
fn hard_call_thresholds_outside_their_range_are_refused_by_name() {
    for (flags, expected) in [
        (
            &[
                "--hard-calls",
                "dosage",
                "--hard-call-max-dosage-distance",
                "0.6",
            ][..],
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got 0.6",
        ),
        (
            &[
                "--hard-calls",
                "dosage",
                "--hard-call-max-dosage-distance=-0.1",
            ][..],
            "--hard-call-max-dosage-distance must be between 0 and 0.5, got -0.1",
        ),
        (
            &[
                "--hard-calls",
                "probability",
                "--hard-call-min-probability",
                "1.5",
            ][..],
            "--hard-call-min-probability must be between 0 and 1, got 1.5",
        ),
    ] {
        assert_eq!(
            convert_config_error(&bgen_with(flags)),
            expected,
            "{flags:?}"
        );
    }
}

/// An explicit threshold equal to the default is still refused under the
/// wrong rule, which is why the thresholds carry no clap default.
#[test]
fn a_threshold_under_the_wrong_rule_or_no_rule_is_refused_by_name() {
    for (flags, expected) in [
        (
            &[
                "--hard-calls",
                "dosage",
                "--hard-call-min-probability",
                "0.9",
            ][..],
            "--hard-call-min-probability applies only to --hard-calls probability, not \
             --hard-calls dosage",
        ),
        (
            &[
                "--hard-calls",
                "file",
                "--hard-call-max-dosage-distance",
                "0.1",
            ][..],
            "--hard-call-max-dosage-distance applies only to --hard-calls dosage, not \
             --hard-calls file",
        ),
        (
            &["--hard-call-min-probability", "0.9"][..],
            "--hard-call-min-probability applies only to --hard-calls probability, and \
             --hard-calls was not given",
        ),
        (
            &["--hard-call-max-dosage-distance", "0.1"][..],
            "--hard-call-max-dosage-distance applies only to --hard-calls dosage, and \
             --hard-calls was not given",
        ),
    ] {
        assert_eq!(
            convert_config_error(&bgen_with(flags)),
            expected,
            "{flags:?}"
        );
    }
}

/// The hard-call flags `--hard-calls` replaced, named by their old field ids,
/// are not flags at all any more: the full command tree refuses each before
/// any convert code runs.
#[test]
fn the_removed_hard_call_flags_are_unknown_arguments() {
    use clap::Parser;
    for (from, field, value) in [
        ("vcf", "vcf_format_field", "gt"),
        ("vcf", "vcf_hard_call_lower", "0.5"),
        ("vcf", "vcf_hard_call_upper", "1.5"),
        ("vcf", "vcf_gp_min_probability", "0.9"),
        ("bgen", "bgen_call_rule", "argmax-floor"),
        ("bgen", "bgen_min_probability", "0.9"),
        ("bgen", "bgen_dosage_lower", "0.5"),
        ("bgen", "bgen_dosage_upper", "1.5"),
    ] {
        let flag = format!("--{}", field.replace('_', "-"));
        let input = format!("--{from}");
        let err = crate::cli::args::Cli::try_parse_from([
            "empiroar", "convert", "--from", from, &input, "x", "-o", "out.roar", &flag, value,
        ])
        .expect_err(&flag);
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::UnknownArgument,
            "{flag}"
        );
        assert!(err.to_string().contains(&flag), "{err}");
    }
}

#[test]
fn hard_calls_file_reaches_the_pgen_ingest() {
    assert_eq!(
        convert_config(&[
            "--from",
            "pgen",
            "--pgen",
            "x.pgen",
            "-o",
            "out.roar",
            "--hard-calls",
            "file"
        ])
        .hard_calls,
        Some(empiroar_core::hard_call_rule::HardCallChoice::File)
    );
}

/// Each of the three flags is refused by its own name in every mode whose
/// input already holds only hard calls.
#[test]
fn hard_call_flags_are_refused_where_the_input_holds_only_hard_calls() {
    let modes: [(&[&str], &str); 8] = [
        (&["--bed-glob", "*.bed", "-o", "out.roar"], "`--from plink`"),
        (
            &["--from", "roar", "-i", "in.roar", "-o", "out.roar"],
            "`--from roar`",
        ),
        (
            &["--from", "trees", "--trees", "x.trees", "-o", "out.roar"],
            "`--from trees`",
        ),
        (
            &["--to", "plink", "-i", "in.roar", "-o", "out"],
            "`--to plink`",
        ),
        (
            &["--to", "vcf", "-i", "in.roar", "-o", "out.vcf.gz"],
            "`--to vcf`",
        ),
        (
            &["--to", "bgen", "-i", "in.roar", "-o", "out.bgen"],
            "`--to bgen`",
        ),
        (
            &["--to", "pgen", "-i", "in.roar", "-o", "out"],
            "`--to pgen`",
        ),
        (
            &["--to", "tsv", "-i", "in.roar", "-o", "out.tsv"],
            "`--to tsv`",
        ),
    ];
    for (mode, label) in modes {
        for flag in [
            &["--hard-calls", "file"][..],
            &["--hard-call-min-probability", "0.9"][..],
            &["--hard-call-max-dosage-distance", "0.1"][..],
        ] {
            let argv: Vec<&str> = mode.iter().chain(flag).copied().collect();
            assert_eq!(
                convert_config_error(&argv),
                format!(
                    "{} cannot be used with {label}: its input already holds only hard \
                     calls. --hard-calls applies only to --from vcf, --from bgen and --from \
                     pgen.",
                    flag[0]
                )
            );
        }
    }
}

#[test]
fn parse_convert_config_accepts_variant_filters_in_to_plink_mode() {
    let parsed = convert_config(&[
        "--to",
        "plink",
        "--input",
        "dataset.roar",
        "--output",
        "out_prefix",
        "--variant-list",
        "variants.txt",
        "--min-mac",
        "3",
        "--max-maf",
        "0.4",
        "--filter-samples",
        "samples.txt",
    ]);
    assert_eq!(parsed.to, ConvertOutputFormat::Plink);
    assert_eq!(parsed.variant_list_file.as_deref(), Some("variants.txt"));
    assert_eq!(parsed.min_mac, Some(3));
    assert_eq!(parsed.max_maf, Some(0.4));
    assert_eq!(
        parsed.filter_sample_set_file.as_deref(),
        Some("samples.txt")
    );
}

#[test]
fn parse_convert_config_defaults_working_dir() {
    let config = convert_config(&[
        "--bed", "in.bed", "--bim", "in.bim", "--fam", "in.fam", "-o", "out",
    ]);
    assert_eq!(config.working_dir, "/tmp/empiroar/convert");
}

#[test]
fn parse_convert_config_reads_working_dir() {
    let config = convert_config(&[
        "--bed",
        "in.bed",
        "--bim",
        "in.bim",
        "--fam",
        "in.fam",
        "-o",
        "out",
        "--working-dir",
        "/tmp/custom-convert",
    ]);
    assert_eq!(config.working_dir, "/tmp/custom-convert");
}
