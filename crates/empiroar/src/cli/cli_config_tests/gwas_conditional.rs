// --- stepwise-conditional `--output` -----------------------------------------

/// Both conditional builders are the single choke point for the CLI and the
/// pyo3 bindings, so `--output` handling is asserted here rather than at
/// either caller.
#[cfg(feature = "gwas")]
#[derive(Parser)]
struct GwasConditionalTestCli {
    #[command(flatten)]
    a: crate::cli::args::GwasConditionalArgs,
}
#[cfg(feature = "gwas")]
#[derive(Parser)]
struct GwasConditionalLociTestCli {
    #[command(flatten)]
    a: crate::cli::args::GwasConditionalLociArgs,
}

/// A sample-set list file the builders can resolve. `resolve_sample_set_configs`
/// requires the path to exist, so the fixture is written rather than faked.
#[cfg(feature = "gwas")]
fn sample_set_fixture(dir: &std::path::Path) -> String {
    let path = dir.join("samples.txt");
    std::fs::write(&path, "sample_1\nsample_2\n").expect("write sample-set fixture");
    path.to_string_lossy().into_owned()
}

/// Conditional args that satisfy every other constraint the builder enforces
/// (one phenotype, one sample set, one region) so the only variable under test
/// is `--output`.
#[cfg(feature = "gwas")]
fn parse_gwas_conditional(
    output: &str,
    sample_set_file: &str,
) -> crate::cli::args::GwasConditionalArgs {
    GwasConditionalTestCli::try_parse_from(
        [
            "gwas-conditional",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--phenotypes",
            "pheno_1",
            "--sample-set",
            &format!("eur={sample_set_file}"),
            "--region",
            "chr1:1000-2000",
            "-o",
            output,
        ]
        .iter()
        .copied(),
    )
    .expect("gwas-conditional clap parse")
    .a
}

/// Conditional-loci equivalent of [`parse_gwas_conditional`]; this mode also
/// requires a discovery source via `--gwas-output`.
#[cfg(feature = "gwas")]
fn parse_gwas_conditional_loci(
    output: &str,
    sample_set_file: &str,
) -> crate::cli::args::GwasConditionalLociArgs {
    GwasConditionalLociTestCli::try_parse_from(
        [
            "gwas-conditional-loci",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--phenotypes",
            "pheno_1",
            "--sample-set",
            &format!("eur={sample_set_file}"),
            "--gwas-output",
            "gwas_out",
            "-o",
            output,
        ]
        .iter()
        .copied(),
    )
    .expect("gwas-conditional-loci clap parse")
    .a
}

/// A remote `--output` is rejected here, because the per-round and
/// summary writers were `std::fs`-only and would have written to
/// `./s3:/bucket/...` under the CWD while the write-mode preflight and
/// metadata envelope targeted the real object store. Both writer families
/// now resolve and transport through `ConditionalOutputLayout`, so the
/// scheme must survive config construction untouched.
#[cfg(feature = "gwas")]
#[test]
fn gwas_conditional_accepts_remote_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = sample_set_fixture(dir.path());
    for output in ["s3://bucket/prefix", "gs://bucket/prefix"] {
        let cfg = crate::cli::commands::gwas_conditional_config_from_args(
            parse_gwas_conditional(output, &samples),
            &resolved(1),
        )
        .expect("a remote --output must be accepted");
        assert_eq!(cfg.output_dir, output);
    }
}

#[cfg(feature = "gwas")]
#[test]
fn gwas_conditional_loci_accepts_remote_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = sample_set_fixture(dir.path());
    for output in ["s3://bucket/prefix", "gs://bucket/prefix"] {
        let cfg = crate::cli::commands::gwas_conditional_loci_config_from_args(
            parse_gwas_conditional_loci(output, &samples),
            &resolved(1),
        )
        .expect("a remote --output must be accepted");
        assert_eq!(cfg.output_dir, output);
    }
}

#[cfg(feature = "gwas")]
#[test]
fn gwas_conditional_accepts_local_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = sample_set_fixture(dir.path());
    let cfg = crate::cli::commands::gwas_conditional_config_from_args(
        parse_gwas_conditional("conditional_out", &samples),
        &resolved(1),
    )
    .expect("a local --output must be accepted");
    assert_eq!(cfg.output_dir, "conditional_out");
}

#[cfg(feature = "gwas")]
#[test]
fn gwas_conditional_loci_accepts_local_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = sample_set_fixture(dir.path());
    let cfg = crate::cli::commands::gwas_conditional_loci_config_from_args(
        parse_gwas_conditional_loci("conditional_loci_out", &samples),
        &resolved(1),
    )
    .expect("a local --output must be accepted");
    assert_eq!(cfg.output_dir, "conditional_loci_out");
}
