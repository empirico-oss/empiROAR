/// `--to-plink` was the deprecated spelling of `--to plink`; it is removed,
/// not shimmed, so it is an ordinary unknown argument.
#[test]
fn convert_rejects_the_retired_to_plink_flag_at_parse_time() {
    assert_retired_convert_flag_is_an_unknown_argument("--to-plink");
}

/// `--append-mode` was a tombstone that parsed and then failed in the
/// config mapper; the flag does not exist, so clap refuses it first.
/// `--write-mode append-skip-existing` is the supported append.
#[test]
fn convert_rejects_the_retired_append_mode_flag_at_parse_time() {
    assert_retired_convert_flag_is_an_unknown_argument("--append-mode");
}

#[test]
fn parse_convert_config_reads_write_mode() {
    let config = convert_config(&[
        "--bed",
        "in.bed",
        "--bim",
        "in.bim",
        "--fam",
        "in.fam",
        "-o",
        "out",
        "--write-mode",
        "append-skip-existing",
    ]);
    assert_eq!(config.write_mode, WriteMode::AppendSkipExisting);
}

#[test]
fn parse_convert_config_reads_chromosomes_subset() {
    let config = convert_config(&[
        "--bed",
        "in.bed",
        "--bim",
        "in.bim",
        "--fam",
        "in.fam",
        "-o",
        "out",
        "--chromosomes",
        "chr1, chr2 ,chr3",
    ]);
    // CSV is trimmed and split; the subset owns exactly these chromosomes.
    assert_eq!(
        config.chromosomes,
        Some(vec![
            "chr1".to_string(),
            "chr2".to_string(),
            "chr3".to_string()
        ])
    );
}

#[test]
fn parse_convert_config_absent_chromosomes_is_none() {
    // No --chromosomes flag → None (convert processes all chromosomes),
    // never Some(empty), so the run.rs subset filter is a clean no-op.
    let config = convert_config(&[
        "--bed", "in.bed", "--bim", "in.bim", "--fam", "in.fam", "-o", "out",
    ]);
    assert_eq!(config.chromosomes, None);
}

/// `--exclude-samples` belongs to the row exports, which renumber the cohort
/// they write. Every other mode would ignore it, so it is refused.
#[test]
fn parse_convert_config_rejects_exclude_samples_outside_the_row_exports() {
    let err = convert_config_error(&[
        "--to",
        "plink",
        "-i",
        "dataset.roar",
        "-o",
        "out_prefix",
        "--exclude-samples",
        "drop.txt",
    ]);
    assert_eq!(
        err,
        "--exclude-samples is not supported by `--to plink`; name the samples to keep with \
         --filter-samples."
    );
}

/// PLINK ingest drops rows freely, so its refusal of `--exclude-samples` is
/// the export one, not the row-anchor reason the binary ingests give.
#[test]
fn parse_convert_config_points_plink_ingest_exclude_samples_to_filter_samples() {
    let err = convert_config_error(&[
        "--bed-glob",
        "*.bed",
        "-o",
        "out.roar",
        "--exclude-samples",
        "drop.txt",
    ]);
    assert_eq!(
        err,
        "--exclude-samples is not supported by `--from plink`; name the samples to keep \
         with --filter-samples."
    );
}

/// BGEN ingest refuses sample filters for the ordinal-contract reason, not
/// because the flag is export-only.
#[test]
fn parse_convert_config_rejects_exclude_samples_for_bgen_ingest() {
    let err = convert_config_error(&[
        "--from",
        "bgen",
        "--to",
        "roar",
        "--bgen",
        "cohort.bgen",
        "-o",
        "out.roar",
        "--exclude-samples",
        "drop.txt",
    ]);
    assert!(err.contains("--exclude-samples"), "{err}");
    assert!(err.contains("row anchors"), "{err}");
    assert!(
        !err.contains("only valid with `--to vcf`"),
        "ingest refusal must not name export-only modes: {err}"
    );
}

/// The variant cap is the exporter's, not the CLI's: it depends on the
/// dataset when no list is given, so parsing must not pre-empt it and end up
/// enforcing a second, differently-sized limit.
#[test]
fn parse_convert_config_leaves_the_tsv_variant_cap_to_the_exporter() {
    let list = write_temp_variant_list_file("tsv_cap_is_not_a_parse_error");
    let parsed = convert_config(&[
        "--to",
        "tsv",
        "-i",
        "dataset.roar",
        "-o",
        "out.tsv",
        "--variant-list",
        &list,
    ]);
    assert_eq!(parsed.to, ConvertOutputFormat::Tsv);
    assert_eq!(parsed.variant_list_file.as_deref(), Some(list.as_str()));
    std::fs::remove_file(&list).ok();
}

#[test]
fn parse_convert_config_resolves_vcf_ingest_settings() {
    use crate::vcf::{MultiallelicPolicy, RemoteAccess, SidecarPolicy};

    let parsed = convert_config(&[
        "--from",
        "vcf",
        "--vcf-glob",
        "s3://bucket/cohort/chr*.vcf.gz",
        "--output",
        "out.roar",
        "--vcf-multiallelic",
        "first-alt-only",
        "--vcf-index-cache",
        "off",
        "--vcf-remote-access",
        "stage",
    ]);

    assert_eq!(parsed.from, ConvertInputFormat::Vcf);
    assert_eq!(
        parsed.vcf.pattern().unwrap(),
        "s3://bucket/cohort/chr*.vcf.gz"
    );
    assert_eq!(
        parsed.vcf.decode.multiallelic,
        MultiallelicPolicy::FirstAltOnly
    );
    assert_eq!(parsed.vcf.sidecar, SidecarPolicy::Off);
    assert_eq!(parsed.vcf.remote_access, RemoteAccess::Stage);
}

/// `--vcf` and `--vcf-glob` are the same thing to the planner, so a literal
/// single shard has to arrive as a pattern the planner can expand.
#[test]
fn parse_convert_config_accepts_a_single_vcf_shard() {
    let parsed = convert_config(&["--from", "vcf", "--vcf", "cohort.vcf.gz", "-o", "out.roar"]);
    assert_eq!(parsed.vcf.pattern().unwrap(), "cohort.vcf.gz");
}

/// The ingest plan's row anchors count unfiltered rows, so a row filter is
/// refused at parse time rather than after every shard has been indexed. The
/// export direction already refused its own unsupported filters here; this is
/// the same failure surfacing at the same point for the ingest direction.
#[test]
fn parse_convert_config_rejects_row_filters_for_from_vcf() {
    for (flag, value) in [
        ("--variant-list", "variants.txt"),
        ("--min-mac", "5"),
        ("--max-mac", "500"),
        ("--min-maf", "0.01"),
        ("--max-maf", "0.5"),
        ("--max-missing", "0.1"),
        ("--min-hwe", "1e-6"),
        ("--filter-samples", "keep.txt"),
    ] {
        let err = convert_config_error(&[
            "--from",
            "vcf",
            "--vcf",
            "cohort.vcf.gz",
            "-o",
            "out.roar",
            flag,
            value,
        ]);
        assert!(err.contains(flag), "{flag}: {err}");
        assert!(err.contains("--from vcf"), "{flag}: {err}");
    }
}

/// The refusal above must not swallow the modes that do work: no filter flag
/// means no error, and the same flags remain valid on the PLINK ingest path.
#[test]
fn parse_convert_config_keeps_row_filters_for_from_plink() {
    let parsed = convert_config(&[
        "--from",
        "plink",
        "--bed-glob",
        "*.bed",
        "-o",
        "out.roar",
        "--min-maf",
        "0.01",
    ]);
    assert_eq!(parsed.min_maf, Some(0.01));
}

/// `--from roar` rewrites a dataset's layout and filters nothing, so every
/// filter flag is refused, and the refusal names the command that filters.
#[test]
fn parse_convert_config_refuses_row_filters_for_from_roar() {
    for (flag, value) in [
        ("--variant-list", "variants.txt"),
        ("--min-mac", "5"),
        ("--max-mac", "500"),
        ("--min-maf", "0.01"),
        ("--max-maf", "0.5"),
        ("--max-missing", "0.1"),
        ("--min-hwe", "1e-6"),
        ("--filter-samples", "keep.txt"),
        ("--exclude-samples", "drop.txt"),
    ] {
        let err = convert_config_error(&[
            "--from", "roar", "-i", "in.roar", "-o", "out.roar", flag, value,
        ]);
        assert!(err.contains(flag), "{flag}: {err}");
        assert!(err.contains("`--from roar`"), "{flag}: {err}");
        assert!(err.contains("`variant-filter`"), "{flag}: {err}");
    }
}

/// Every refused filter is named in one message, with the `variant-filter`
/// command that would apply them, so a run is not fixed one flag at a time.
#[test]
fn parse_convert_config_refuses_every_roar_filter_at_once_with_a_command() {
    let err = convert_config_error(&[
        "--from",
        "roar",
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--min-maf",
        "0.01",
        "--variant-list",
        "v.txt",
        "--filter-samples",
        "s.txt",
    ]);
    assert_eq!(
        err,
        "--variant-list, --min-maf, --filter-samples cannot be used with `--from roar`: it \
         rewrites a roar dataset's layout and does not filter it. Filter with \
         `variant-filter` instead:\n    empiroar variant-filter -i in.roar -o out.roar \
         --variant-list v.txt --min-maf 0.01 --include-samples s.txt"
    );
}

/// Each filter flag reaches the refusal with its own value. The library
/// pins the same text in `every_filter_field_reaches_the_roar_refusal_with_its_value`,
/// so the CLI and library projections of the filter fields cannot drift.
#[test]
fn parse_convert_config_names_every_roar_filter_with_its_value() {
    let err = convert_config_error(&[
        "--from",
        "roar",
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--exclude-samples",
        "drop.txt",
        "--filter-samples",
        "keep.txt",
        "--min-hwe",
        "1e-6",
        "--max-missing",
        "0.2",
        "--max-maf",
        "0.4",
        "--min-maf",
        "0.1",
        "--max-mac",
        "2",
        "--min-mac",
        "1",
        "--variant-list",
        "v.txt",
    ]);
    assert_eq!(
        err,
        "--variant-list, --min-mac, --max-mac, --min-maf, --max-maf, --max-missing, --min-hwe, \
         --filter-samples, --exclude-samples cannot be used with `--from roar`: it rewrites a \
         roar dataset's layout and does not filter it. Filter with `variant-filter` \
         instead:\n    empiroar variant-filter -i in.roar -o out.roar --variant-list v.txt \
         --min-mac 1 --max-mac 2 --min-maf 0.1 --max-maf 0.4 --max-missing 0.2 --min-hwe 1e-6 \
         --include-samples keep.txt --exclude-samples drop.txt"
    );
}

/// A run that also asked for a layout is told `variant-filter` does not
/// apply one.
#[test]
fn parse_convert_config_roar_filter_refusal_names_the_second_pass_for_a_layout() {
    let err = convert_config_error(&[
        "--from",
        "roar",
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--sample-set-config",
        "sets.jsonl",
        "--min-mac",
        "2",
    ]);
    assert!(
        err.ends_with("run `convert --from roar` on its output to apply --optimize-layout."),
        "{err}"
    );
}

#[test]
fn parse_convert_config_requires_a_vcf_input_under_from_vcf() {
    let err = convert_config_error(&["--from", "vcf", "-o", "out.roar"]);
    assert!(err.contains("--vcf or --vcf-glob"), "{err}");
}

#[test]
fn parse_convert_config_rejects_both_vcf_and_vcf_glob() {
    let err = convert_config_error(&[
        "--from",
        "vcf",
        "--vcf",
        "one.vcf.gz",
        "--vcf-glob",
        "*.vcf.gz",
        "-o",
        "out.roar",
    ]);
    assert!(err.contains("mutually exclusive"), "{err}");
}

#[test]
fn parse_convert_config_rejects_plink_inputs_under_from_vcf() {
    let err = convert_config_error(&[
        "--from",
        "vcf",
        "--vcf-glob",
        "*.vcf.gz",
        "--bed",
        "x.bed",
        "-o",
        "out.roar",
    ]);
    assert!(err.contains("mutually exclusive"), "{err}");
}

/// The whole point of refusing here: a `--vcf-*` flag on a non-VCF ingest is
/// silently inert, and a flag whose job is to make the run stricter must not be
/// silently inert.
#[test]
fn parse_convert_config_rejects_vcf_flags_outside_from_vcf() {
    let err = convert_config_error(&[
        "--bed",
        "x.bed",
        "--bim",
        "x.bim",
        "--fam",
        "x.fam",
        "-o",
        "out.roar",
        "--vcf-multiallelic",
        "error",
    ]);
    assert!(err.contains("--vcf-multiallelic"), "{err}");
    assert!(err.contains("--from vcf"), "{err}");

    let err = convert_config_error(&[
        "--to",
        "plink",
        "--input",
        "in.roar",
        "-o",
        "out_prefix",
        "--vcf-glob",
        "*.vcf.gz",
    ]);
    assert!(err.contains("--vcf-glob"), "{err}");
}

/// Passing a `--vcf-*` flag at its default value is not an error: with no access
/// to clap's match source there is no way to tell it from an unset flag, and
/// refusing it would make `--vcf-multiallelic split` a hard error on a PLINK run
/// for no benefit.
#[test]
fn parse_convert_config_tolerates_default_valued_vcf_flags_outside_from_vcf() {
    let parsed = convert_config(&[
        "--bed",
        "x.bed",
        "--bim",
        "x.bim",
        "--fam",
        "x.fam",
        "-o",
        "out.roar",
        "--vcf-multiallelic",
        "split",
    ]);
    assert_eq!(parsed.from, ConvertInputFormat::Plink);
}
