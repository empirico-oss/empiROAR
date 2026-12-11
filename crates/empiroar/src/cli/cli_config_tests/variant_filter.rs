// --- variant_filter_config_from_args ---------------------------------------

#[test]
fn variant_filter_maps_paths_qc_thresholds_and_defaults() {
    let argv = vec![
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--min-mac",
        "3",
        "--max-maf",
        "0.4",
        "--min-hwe",
        "1e-6",
    ];
    let cfg = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(6))
        .expect("config");
    assert_eq!(cfg.input_path, "in.roar");
    assert_eq!(cfg.output_path, "out.roar");
    assert_eq!(cfg.min_mac, Some(3));
    assert_eq!(cfg.max_maf, Some(0.4));
    assert_eq!(cfg.min_hwe_pvalue, Some(1e-6));
    assert_eq!(cfg.num_threads, 6);
    assert_eq!(cfg.description, "Filtered dataset");
    assert_eq!(cfg.rows_per_batch, 1000);
    assert_eq!(cfg.write_mode, WriteMode::ErrorIfExists);
}

fn region_strings(
    regions: &[empiroar_identity::variant_utils::RegionalInterval],
) -> Vec<String> {
    regions.iter().map(ToString::to_string).collect()
}

#[test]
fn variant_filter_region_absent_keeps_every_position() {
    let argv = vec!["-i", "in.roar", "-o", "out.roar"];
    let cfg = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(1))
        .expect("config");
    assert!(cfg.regions.is_empty());
}

#[test]
fn variant_filter_region_parses_one_inline_interval() {
    let argv = vec!["-i", "in.roar", "-o", "out.roar", "--region", "21:100-200"];
    let cfg = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(1))
        .expect("config");
    assert_eq!(region_strings(&cfg.regions), vec!["chr21:100-200"]);
}

#[test]
fn variant_filter_region_parses_several_inline_intervals() {
    let argv = vec![
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--region",
        "chr1:1-10,chrX:5-6",
    ];
    let cfg = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(1))
        .expect("config");
    assert_eq!(region_strings(&cfg.regions), vec!["chr1:1-10", "chrX:5-6"]);
}

#[test]
fn variant_filter_region_reads_an_interval_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("regions.txt");
    std::fs::write(&path, "# panel\nchr2:30-40\nchr3:1-2,chr3:9-9\n").unwrap();
    let path = path.to_str().unwrap().to_string();
    let argv = vec!["-i", "in.roar", "-o", "out.roar", "--region", path.as_str()];
    let cfg = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(1))
        .expect("config");
    assert_eq!(
        region_strings(&cfg.regions),
        vec!["chr2:30-40", "chr3:1-2", "chr3:9-9"]
    );
}

#[test]
fn variant_filter_region_invalid_interval_is_an_error() {
    let argv = vec![
        "-i",
        "in.roar",
        "-o",
        "out.roar",
        "--region",
        "chr1:200-100",
    ];
    let err = variant_filter_config_from_args(parse_variant_filter(&argv), &resolved(1))
        .expect_err("reversed interval");
    assert!(err.to_string().contains("--region"), "{err}");
    assert!(err.to_string().contains("exceeds end"), "{err}");
}
