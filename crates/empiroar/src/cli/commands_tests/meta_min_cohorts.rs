use crate::cli::args::MetaArgs;

#[derive(Debug, Parser)]
struct MetaMinCohortsCli {
    #[command(flatten)]
    a: MetaArgs,
}

#[derive(Debug, Parser)]
struct GwasMinCohortsCli {
    #[command(flatten)]
    g: GwasArgs,
}

const META_BASE: [&str; 5] = ["meta", "--gwas-output", "gwas_out", "--output", "out"];

fn meta_argv<'a>(extra: &[&'a str]) -> Vec<&'a str> {
    META_BASE.iter().copied().chain(extra.iter().copied()).collect()
}

#[test]
fn min_cohorts_zero_is_a_clap_error_and_one_parses() {
    let err = MetaMinCohortsCli::try_parse_from(meta_argv(&["--min-cohorts", "0"]))
        .expect_err("--min-cohorts 0");
    let message = err.to_string();
    assert!(
        message.contains("min-cohorts") && message.contains("1"),
        "{message}"
    );

    let parsed = MetaMinCohortsCli::try_parse_from(meta_argv(&["--min-cohorts", "1"]))
        .expect("--min-cohorts 1");
    assert_eq!(parsed.a.min_cohorts, 1);

    let defaulted = MetaMinCohortsCli::try_parse_from(meta_argv(&[])).expect("default");
    assert_eq!(defaulted.a.min_cohorts, 2);
}

#[test]
fn meta_min_cohorts_zero_is_a_clap_error_and_one_parses() {
    let argv = [
        "gwas",
        "--genetic-data",
        "genetic.roar",
        "--phenotype-data",
        "phenotypes.parquet",
        "-o",
        "out",
    ];
    let err = GwasMinCohortsCli::try_parse_from(
        argv.iter()
            .copied()
            .chain(["--meta-min-cohorts", "0"])
            .collect::<Vec<_>>(),
    )
    .expect_err("--meta-min-cohorts 0");
    let message = err.to_string();
    assert!(
        message.contains("meta-min-cohorts") && message.contains("1"),
        "{message}"
    );

    let parsed = GwasMinCohortsCli::try_parse_from(
        argv.iter()
            .copied()
            .chain(["--meta-min-cohorts", "1"])
            .collect::<Vec<_>>(),
    )
    .expect("--meta-min-cohorts 1");
    assert_eq!(parsed.g.meta_min_cohorts, 1);

    let defaulted = GwasMinCohortsCli::try_parse_from(argv).expect("default");
    assert_eq!(defaulted.g.meta_min_cohorts, 2);
}
