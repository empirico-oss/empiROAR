//! Sample-axis roar concatenation (`--concat-samples`).

use std::collections::HashMap;
use std::path::Path;

use std::str::FromStr;

use arrow::array::Array;

use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_convert::run::ConvertConfig;
use empiroar_convert::run_convert;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;

fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn bitmap(indices: &[u32]) -> croaring::Bitmap {
    croaring::Bitmap::of(indices)
}

fn make_genotype(
    variant_id: &str,
    het: &[u32],
    hom_alt: &[u32],
    missing: &[u32],
) -> ETXRoaringGenotype {
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        bitmap(het),
        bitmap(hom_alt),
        bitmap(missing),
        VariantOrientation::ALT_ENCODED,
    )
}

struct CohortSpec {
    name: &'static str,
    sample_ids: Vec<String>,
    genotypes: Vec<ETXRoaringGenotype>,
    coding: DatasetCodingMetadata,
}

fn write_cohort(dir: &Path, spec: CohortSpec) -> String {
    let roar_dir = dir.join(spec.name);
    let n = ParquetGenotypeRepository::build_dataset(&spec.genotypes, spec.sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description(spec.name)
        .rows_per_batch(10)
        .batches_per_file(1)
        .coding(spec.coding)
        .build()
        .expect("build roar cohort");
    assert_eq!(n, spec.genotypes.len());
    roar_dir.to_str().unwrap().to_string()
}

fn tier_c() -> DatasetCodingMetadata {
    DatasetCodingMetadata::new(false, false, None)
}

fn tier_a() -> DatasetCodingMetadata {
    DatasetCodingMetadata::new(false, true, None)
}

fn two_variant_cohort(
    name: &'static str,
    prefix: &str,
    coding: DatasetCodingMetadata,
) -> CohortSpec {
    let sample_ids = vec![format!("{prefix}0"), format!("{prefix}1")];
    // Local calls differ so a swapped offset is visible in the merged bitmaps.
    let genotypes = vec![
        make_genotype("chr1:100:A:G", &[0], &[1], &[]),
        make_genotype("chr1:200:C:T", &[], &[], &[1]),
    ];
    CohortSpec {
        name,
        sample_ids,
        genotypes,
        coding,
    }
}

fn concat_config(
    inputs: &[String],
    output: &Path,
    chromosomes: Option<Vec<String>>,
) -> ConvertConfig {
    concat_config_join(inputs, output, chromosomes, false)
}

fn concat_config_join(
    inputs: &[String],
    output: &Path,
    chromosomes: Option<Vec<String>>,
    outer: bool,
) -> ConvertConfig {
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output.to_str().unwrap(),
        "unused.bed",
        "unused.bim",
        "unused.fam",
    );
    args.from = InputFormat::Roar;
    args.to = OutputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(inputs[0].clone());
    args.concat_samples = inputs[1..].to_vec();
    args.concat_outer = outer;
    args.chromosomes = chromosomes.map(|names| names.join(","));
    args.annotations.description = Some("concat samples".to_string());
    args.optimize_layout = true;
    convert_config_from_args(args, &budget(2)).expect("concat config")
}

fn run_concat(
    inputs: &[String],
    output: &Path,
    chromosomes: Option<Vec<String>>,
) -> Result<(), String> {
    let config = concat_config(inputs, output, chromosomes);
    run_convert(config).map_err(|err| err.to_string())
}

fn read_metadata(path: &Path) -> empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata {
    let bytes = std::fs::read(path.join("metadata.json")).expect("metadata.json");
    serde_json::from_slice(&bytes).expect("parse metadata")
}

fn decoded_calls(path: &str) -> HashMap<String, (Vec<u32>, Vec<u32>, Vec<u32>)> {
    let repo = ParquetGenotypeRepository::new(path).expect("open output");
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let n_samples = repo.metadata.total_sample_count as u32;
    let mut out = HashMap::new();
    for chunk in repo.stream_variants(64, None).expect("stream") {
        for genotype in chunk.expect("chunk") {
            let decoded = coding
                .into_alt_coded_for_analysis(genotype, n_samples)
                .expect("decode output")
                .genotype()
                .clone();
            out.insert(
                decoded.variant_id.clone(),
                (
                    decoded.hets.to_vec(),
                    decoded.encoded_homs.to_vec(),
                    decoded.missings.to_vec(),
                ),
            );
        }
    }
    out
}

#[test]
fn two_cohorts_shift_local_indices_into_the_merged_order() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let output = tmp.path().join("merged.roar");

    run_concat(&[a, b], &output, None).expect("concat");

    let metadata = read_metadata(&output);
    assert_eq!(
        metadata.sample_ids,
        vec![
            "a0".to_string(),
            "a1".to_string(),
            "b0".to_string(),
            "b1".to_string()
        ]
    );
    assert_eq!(metadata.total_sample_count, 4);
    assert_eq!(metadata.total_entity_count, 2);
    assert!(metadata.minor_allele_encoded);

    let calls = decoded_calls(output.to_str().unwrap());
    // A local het 0 / hom-alt 1 stay at global 0 / 1. B local het 0 shifts to 2.
    assert_eq!(calls["chr1:100:A:G"].0, vec![0, 2]);
    assert_eq!(calls["chr1:100:A:G"].1, vec![1, 3]);
    assert!(calls["chr1:100:A:G"].2.is_empty());
    // B local missing 1 shifts to global 3; A has no missing on this row.
    assert_eq!(calls["chr1:200:C:T"].2, vec![1, 3]);
}

fn recorded(field: SourceField) -> DatasetCodingMetadata {
    tier_c().with_hard_calls(Some(HardCallRule::file(field)))
}

#[test]
fn concat_records_the_hard_call_rule_its_inputs_share() {
    let tmp = tempfile::tempdir().unwrap();
    let rule = recorded(SourceField::Genotypes);
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", rule));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", rule));
    let output = tmp.path().join("merged.roar");

    run_concat(&[a, b], &output, None).expect("concat");

    assert_eq!(
        read_metadata(&output).hard_calls,
        Some(HardCallRule::file(SourceField::Genotypes))
    );
}

fn with_rule(json: &str) -> DatasetCodingMetadata {
    tier_c().with_hard_calls(Some(serde_json::from_str(json).unwrap()))
}

const DOSAGE_DS: &str = r#"{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}"#;

#[test]
fn concat_of_inputs_under_different_hard_call_rules_is_refused_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        two_variant_cohort("a", "a", recorded(SourceField::Genotypes)),
    );
    let b = write_cohort(
        tmp.path(),
        two_variant_cohort("b", "b", with_rule(DOSAGE_DS)),
    );
    let output = tmp.path().join("merged.roar");

    let err = run_concat(&[a.clone(), b.clone()], &output, None).expect_err("mixed rules");
    assert!(err.contains("hard_calls disagrees"), "{err}");
    assert!(err.contains(&format!("'{a}' (file (genotypes))")), "{err}");
    assert!(
        err.contains(&format!("'{b}' (dosage (DS, max dosage distance 0.1))")),
        "{err}"
    );
    assert!(
        !err.contains("--hard-calls"),
        "no wave-1 flag to name: {err}"
    );
    assert!(
        !output.join("metadata.json").exists(),
        "a refused concat must write no metadata"
    );
}

#[test]
fn concat_under_the_same_rule_with_a_different_threshold_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dosage_02 = r#"{"rule":"dosage","max_dosage_distance":0.2,"field":"DS"}"#;
    let a = write_cohort(
        tmp.path(),
        two_variant_cohort("a", "a", with_rule(DOSAGE_DS)),
    );
    let b = write_cohort(
        tmp.path(),
        two_variant_cohort("b", "b", with_rule(dosage_02)),
    );

    let err = run_concat(&[a, b], &tmp.path().join("merged.roar"), None).expect_err("threshold");
    assert!(err.contains("hard_calls disagrees"), "{err}");
}

/// A PLINK-derived and a PGEN-derived cohort both use their stored hard calls,
/// so the concat records `file` over `mixed` fields. That keeps the rule guard:
/// concatenating the result with a dosage-called cohort is refused, as a single
/// three-input concat is.
#[test]
fn concat_of_inputs_differing_only_in_the_field_records_mixed_and_keeps_the_guard() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        two_variant_cohort("a", "a", recorded(SourceField::Genotypes)),
    );
    let b = write_cohort(
        tmp.path(),
        two_variant_cohort("b", "b", recorded(SourceField::HardCallTrack)),
    );
    let c = write_cohort(
        tmp.path(),
        two_variant_cohort("c", "c", with_rule(DOSAGE_DS)),
    );
    let ab = tmp.path().join("ab.roar");

    run_concat(&[a.clone(), b.clone()], &ab, None).expect("concat");
    assert_eq!(
        read_metadata(&ab).hard_calls,
        HardCallRule::file(SourceField::Genotypes)
            .merged_with(HardCallRule::file(SourceField::HardCallTrack))
    );

    let nested = run_concat(
        &[ab.to_str().unwrap().to_string(), c.clone()],
        &tmp.path().join("nested.roar"),
        None,
    );
    let three = run_concat(&[a, b, c], &tmp.path().join("three.roar"), None);
    for err in [nested, three] {
        let err = err.expect_err("dosage input");
        assert!(
            err.contains("(dosage (DS, max dosage distance 0.1))"),
            "{err}"
        );
    }
}

#[test]
fn concat_with_an_input_of_unknown_hard_calls_records_none() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        two_variant_cohort("a", "a", recorded(SourceField::Genotypes)),
    );
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let output = tmp.path().join("merged.roar");

    run_concat(&[a, b], &output, None).expect("concat");

    assert_eq!(read_metadata(&output).hard_calls, None);
}

/// An unstated input makes the output record none, but only after the stated
/// inputs are checked: a dosage-called input is still refused beside it.
#[test]
fn concat_refuses_a_different_rule_even_beside_an_input_of_unknown_hard_calls() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        two_variant_cohort("a", "a", recorded(SourceField::Genotypes)),
    );
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let c = write_cohort(
        tmp.path(),
        two_variant_cohort("c", "c", with_rule(DOSAGE_DS)),
    );

    let err = run_concat(
        &[a.clone(), b, c.clone()],
        &tmp.path().join("merged.roar"),
        None,
    )
    .expect_err("dosage input");
    assert!(err.contains(&format!("'{a}' (file (genotypes))")), "{err}");
    assert!(
        err.contains(&format!("'{c}' (dosage (DS, max dosage distance 0.1))")),
        "{err}"
    );
}

#[test]
fn three_inputs_use_the_prefix_sum_not_the_second_file_width() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let c = write_cohort(tmp.path(), two_variant_cohort("c", "c", tier_c()));
    let output = tmp.path().join("merged.roar");

    run_concat(&[a, b, c], &output, None).expect("concat three");

    let metadata = read_metadata(&output);
    assert_eq!(metadata.total_sample_count, 6);
    assert_eq!(
        metadata.sample_ids,
        ["a0", "a1", "b0", "b1", "c0", "c1"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
    let calls = decoded_calls(output.to_str().unwrap());
    // C's local het 0 is global 4, not 2 (which would be "second file starts at n").
    assert_eq!(calls["chr1:100:A:G"].0, vec![0, 2, 4]);
    assert_eq!(calls["chr1:100:A:G"].1, vec![1, 3, 5]);
}

#[test]
fn two_chromosomes_do_not_cross_sample_indices() {
    let tmp = tempfile::tempdir().unwrap();
    let a_genotypes = vec![
        make_genotype("chr1:100:A:G", &[0], &[], &[]),
        make_genotype("chr2:50:G:T", &[], &[1], &[]),
    ];
    let b_genotypes = vec![
        make_genotype("chr1:100:A:G", &[], &[0], &[]),
        make_genotype("chr2:50:G:T", &[1], &[], &[]),
    ];
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into(), "a1".into()],
            genotypes: a_genotypes,
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into(), "b1".into()],
            genotypes: b_genotypes,
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    run_concat(&[a, b], &output, None).expect("two chrom concat");

    let calls = decoded_calls(output.to_str().unwrap());
    assert_eq!(calls["chr1:100:A:G"].0, vec![0]);
    assert_eq!(calls["chr1:100:A:G"].1, vec![2]);
    assert_eq!(calls["chr2:50:G:T"].0, vec![3]);
    assert_eq!(calls["chr2:50:G:T"].1, vec![1]);
}

#[test]
fn a_shared_sample_id_names_the_id_and_both_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let mut colliding = two_variant_cohort("b", "b", tier_c());
    colliding.sample_ids[0] = "a0".to_string();
    let b = write_cohort(tmp.path(), colliding);
    let output = tmp.path().join("merged.roar");

    let err = run_concat(&[a.clone(), b.clone()], &output, None).expect_err("shared id");
    assert!(err.contains("a0"), "{err}");
    assert!(err.contains(&a) && err.contains(&b), "{err}");
}

#[test]
fn a_different_alt_at_the_same_ordinal_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let mut other = two_variant_cohort("b", "b", tier_c());
    other.genotypes[0] = make_genotype("chr1:100:A:C", &[0], &[1], &[]);
    let b = write_cohort(tmp.path(), other);
    let output = tmp.path().join("merged.roar");

    let err = run_concat(&[a, b], &output, None).expect_err("allele mismatch");
    assert!(
        err.contains("chr1:100:A:G") && err.contains("chr1:100:A:C"),
        "{err}"
    );
}

#[test]
fn a_longer_second_cohort_is_not_truncated_to_the_first() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let mut longer = two_variant_cohort("b", "b", tier_c());
    longer
        .genotypes
        .push(make_genotype("chr1:300:G:A", &[0], &[], &[]));
    let b = write_cohort(tmp.path(), longer);
    let output = tmp.path().join("merged.roar");
    let err = run_concat(&[a, b], &output, None).expect_err("count mismatch");
    assert!(err.contains("variant count"), "{err}");
    assert!(err.contains("chr1"), "{err}");
    assert!(
        !output.join("metadata.json").exists(),
        "a count mismatch must write no metadata"
    );
}

#[test]
fn a_chromosome_present_in_only_one_input_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into()],
            genotypes: vec![
                make_genotype("chr1:100:A:G", &[], &[], &[]),
                make_genotype("chr2:50:G:T", &[], &[], &[]),
            ],
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into()],
            genotypes: vec![make_genotype("chr1:100:A:G", &[], &[], &[])],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    let err = run_concat(&[a, b], &output, None).expect_err("missing chrom");
    assert!(err.contains("chr2"), "{err}");
}

#[test]
fn tier_a_flip_calls_are_preserved_not_inverted() {
    let tmp = tempfile::tempdir().unwrap();
    // Source truth: local 0 is hom-ALT. Tier-A flip stores the complement
    // (local 1, the hom-REF) in encoded_homs. Concat must decode before shift.
    let mut flipped = make_genotype("chr1:100:A:G", &[], &[1], &[]);
    flipped.set_encoded_allele_is_alt(true);
    flipped.set_encoded_allele_flip(true);
    let tier_a_path = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "tier_a",
            sample_ids: vec!["ta0".into(), "ta1".into()],
            genotypes: vec![flipped],
            coding: tier_a(),
        },
    );
    let tier_c_path = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "tier_c",
            sample_ids: vec!["tc0".into(), "tc1".into()],
            genotypes: vec![make_genotype("chr1:100:A:G", &[0], &[], &[])],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    run_concat(&[tier_a_path, tier_c_path], &output, None).expect("tier mix");

    let calls = decoded_calls(output.to_str().unwrap());
    assert_eq!(
        calls["chr1:100:A:G"].1,
        vec![0],
        "Tier-A sample must stay hom-ALT at global 0, not invert to hom-REF"
    );
    assert_eq!(calls["chr1:100:A:G"].0, vec![2]);
}

#[test]
fn concat_samples_is_refused_for_vcf_export_and_plink_ingest() {
    let to_vcf = convert_config_from_args(
        {
            let mut args = ConvertArgs::for_plink_bed_triplet("out.vcf", "a.bed", "a.bim", "a.fam");
            args.to = OutputFormat::Vcf;
            args.input = Some("cohort.roar".into());
            args.bed = None;
            args.bim = None;
            args.fam = None;
            args.concat_samples = vec!["other.roar".into()];
            args
        },
        &budget(1),
    )
    .expect_err("to vcf");
    let to_vcf = to_vcf.to_string();
    assert!(to_vcf.contains("--concat-samples"), "{to_vcf}");
    assert!(
        to_vcf.contains("--to vcf") || to_vcf.contains("not"),
        "{to_vcf}"
    );

    let from_plink = convert_config_from_args(
        {
            let mut args =
                ConvertArgs::for_plink_bed_triplet("out.roar", "a.bed", "a.bim", "a.fam");
            args.concat_samples = vec!["other.roar".into()];
            args
        },
        &budget(1),
    )
    .expect_err("from plink");
    let from_plink = from_plink.to_string();
    assert!(from_plink.contains("--concat-samples"), "{from_plink}");
    assert!(
        from_plink.contains("--from plink") || from_plink.contains("roar"),
        "{from_plink}"
    );
}

#[test]
fn one_cohort_is_not_enough() {
    let tmp = tempfile::tempdir().unwrap();
    let only = write_cohort(tmp.path(), two_variant_cohort("only", "a", tier_c()));
    let mut args = ConvertArgs::for_plink_bed_triplet(
        tmp.path().join("out.roar").to_str().unwrap(),
        "unused.bed",
        "unused.bim",
        "unused.fam",
    );
    args.from = InputFormat::Roar;
    args.to = OutputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = None;
    args.concat_samples = vec![only];
    let config = convert_config_from_args(args, &budget(1)).expect("one flag parses");
    let err = run_convert(config).expect_err("one cohort").to_string();
    assert!(err.contains("--concat-samples"), "{err}");
    assert!(err.contains("at least two"), "{err}");
}

#[test]
fn chromosomes_subset_writes_only_the_requested_chromosome() {
    let tmp = tempfile::tempdir().unwrap();
    let genotypes = vec![
        make_genotype("chr1:100:A:G", &[0], &[], &[]),
        make_genotype("chr2:50:G:T", &[], &[1], &[]),
    ];
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into(), "a1".into()],
            genotypes: genotypes.clone(),
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into(), "b1".into()],
            genotypes,
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("chr1_only.roar");
    run_concat(&[a, b], &output, Some(vec!["chr1".into()])).expect("subset");

    let metadata = read_metadata(&output);
    assert_eq!(metadata.total_entity_count, 1);
    assert_eq!(metadata.sample_ids, vec!["a0", "a1", "b0", "b1"]);
    let calls = decoded_calls(output.to_str().unwrap());
    assert!(calls.contains_key("chr1:100:A:G"));
    assert!(!calls.keys().any(|id| id.starts_with("chr2")));
    assert_eq!(calls["chr1:100:A:G"].0, vec![0, 2]);
}

fn two_chromosome_cohorts(dir: &Path) -> Vec<String> {
    let genotypes = vec![
        make_genotype("chr1:100:A:G", &[0], &[], &[]),
        make_genotype("chr2:50:G:T", &[], &[1], &[]),
    ];
    ["a", "b"]
        .into_iter()
        .map(|name| {
            write_cohort(
                dir,
                CohortSpec {
                    name,
                    sample_ids: vec![format!("{name}0"), format!("{name}1")],
                    genotypes: genotypes.clone(),
                    coding: tier_c(),
                },
            )
        })
        .collect()
}

#[test]
fn an_absent_requested_chromosome_is_an_error_for_either_join() {
    for outer in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let inputs = two_chromosome_cohorts(tmp.path());
        let output = tmp.path().join("merged.roar");
        let names = Some(vec!["chr1".to_string(), "chrY".to_string()]);

        let err = run_convert(concat_config_join(&inputs, &output, names, outer))
            .expect_err("chrY is in no cohort")
            .to_string();

        assert_eq!(
            err,
            "--chromosomes: 'chrY' is not in the dataset. \
             Dataset chromosomes: chr1, chr2.",
            "outer={outer}"
        );
        assert!(!output.exists(), "outer={outer} wrote an output");
    }
}

#[test]
fn a_bare_chromosome_request_selects_the_prefixed_partition_for_either_join() {
    for outer in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let inputs = two_chromosome_cohorts(tmp.path());
        let output = tmp.path().join("merged.roar");

        run_convert(concat_config_join(
            &inputs,
            &output,
            Some(vec!["2".to_string()]),
            outer,
        ))
        .expect("bare 2 names chr2");

        let calls = decoded_calls(output.to_str().unwrap());
        assert_eq!(calls.keys().collect::<Vec<_>>(), vec!["chr2:50:G:T"]);
    }
}

#[test]
fn error_if_exists_refuses_an_output_that_already_has_part_files() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let output = tmp.path().join("merged.roar");
    run_concat(&[a.clone(), b.clone()], &output, None).expect("first concat");
    let before = std::fs::read(output.join("metadata.json")).expect("metadata");

    let err = run_concat(&[a, b], &output, None).expect_err("second concat");
    assert!(
        err.contains("error-if-exists") || err.contains("already contains"),
        "{err}"
    );
    let after = std::fs::read(output.join("metadata.json")).expect("metadata unchanged");
    assert_eq!(before, after);
}

#[test]
fn overwrite_replaces_a_chromosome_and_drops_stale_part_files() {
    let tmp = tempfile::tempdir().unwrap();
    let wide = CohortSpec {
        name: "wide",
        sample_ids: vec!["w0".into()],
        genotypes: vec![
            make_genotype("chr1:100:A:G", &[], &[], &[]),
            make_genotype("chr1:200:C:T", &[], &[], &[]),
            make_genotype("chr1:300:G:A", &[], &[], &[]),
        ],
        coding: tier_c(),
    };
    let left = write_cohort(tmp.path(), wide);
    let right = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "right",
            sample_ids: vec!["r0".into()],
            genotypes: vec![
                make_genotype("chr1:100:A:G", &[], &[], &[]),
                make_genotype("chr1:200:C:T", &[], &[], &[]),
                make_genotype("chr1:300:G:A", &[], &[], &[]),
            ],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    let mut config = concat_config(&[left, right], &output, None);
    config.rows_per_batch = 1;
    config.batches_per_file = 1;
    run_convert(config).expect("wide concat");
    let chrom_dir = output.join("chrom=chr1");
    let before: Vec<_> = std::fs::read_dir(&chrom_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(
        before.len() >= 2,
        "fixture must leave more than one part file, got {before:?}"
    );

    let a = write_cohort(tmp.path(), two_variant_cohort("again_a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("again_b", "b", tier_c()));
    let mut again = concat_config(&[a, b], &output, None);
    again.write_mode = empiroar_storage::WriteMode::Overwrite;
    again.rows_per_batch = 10;
    again.batches_per_file = 1;
    run_convert(again).expect("overwrite concat");

    let metadata = read_metadata(&output);
    assert_eq!(metadata.total_entity_count, 2);
    assert_eq!(metadata.sample_ids, vec!["a0", "a1", "b0", "b1"]);
    let parts: Vec<_> = std::fs::read_dir(&chrom_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".parquet"))
        .collect();
    // The overwrite writes after the old parts and removes them once committed,
    // so the one part left is the one the metadata names, not `part-0`.
    let referenced: Vec<String> = metadata
        .file_mappings
        .iter()
        .map(|m| m.file_path.trim_start_matches("chrom=chr1/").to_owned())
        .collect();
    assert_eq!(parts, referenced, "{parts:?}");
    assert_eq!(parts.len(), 1, "{parts:?}");
}

/// An overwrite that fails while decoding an input's genotypes commits nothing
/// and removes nothing, so the previous dataset still reads as it did.
#[test]
fn an_overwrite_that_fails_mid_run_leaves_the_previous_dataset() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    let output = tmp.path().join("merged.roar");
    run_concat(&[a.clone(), b.clone()], &output, None).expect("first concat");
    let metadata = std::fs::read(output.join("metadata.json")).expect("metadata");
    let calls = decoded_calls(output.to_str().unwrap());

    corrupt_genotypes_column(&Path::new(&b).join("chrom=chr1").join("part-0.parquet"));
    let mut again = concat_config(&[a, b], &output, None);
    again.write_mode = empiroar_storage::WriteMode::Overwrite;
    run_convert(again).expect_err("an undecodable genotypes column must fail the run");

    assert_eq!(
        std::fs::read(output.join("metadata.json")).expect("metadata"),
        metadata
    );
    assert_eq!(decoded_calls(output.to_str().unwrap()), calls);
}

/// Overwrite the `genotypes` column chunk of `part` and leave the identity
/// columns readable, so concat opens and indexes the cohort and fails only once
/// it decodes genotypes, after the output chromosomes are planned.
fn corrupt_genotypes_column(part: &Path) {
    use parquet::file::reader::{FileReader, SerializedFileReader};

    let reader = SerializedFileReader::new(std::fs::File::open(part).expect("part")).unwrap();
    let row_group = reader.metadata().row_group(0);
    let column = (0..row_group.num_columns())
        .map(|i| row_group.column(i))
        .find(|column| column.column_path().string() == "genotypes")
        .expect("genotypes column");
    let (start, length) = column.byte_range();
    let mut bytes = std::fs::read(part).unwrap();
    bytes[start as usize..(start + length) as usize].fill(0xFF);
    std::fs::write(part, bytes).unwrap();
}

#[test]
fn append_write_modes_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    // `append-naive` was removed: it does not parse at all, so the
    // only append mode a concat config can carry is the one still refused
    // below.
    for spelling in ["append-naive", "appendnaive"] {
        let err = empiroar_storage::WriteMode::from_str(spelling)
            .expect_err("append-naive must not parse");
        assert!(err.contains("Invalid write mode"), "{spelling}: {err}");
    }
    let mut config = concat_config(&[a.clone(), b.clone()], &tmp.path().join("out.roar"), None);
    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let err = run_convert(config).expect_err("append").to_string();
    assert!(err.contains("append"), "{err}");
    assert!(err.contains("--concat-samples"), "{err}");
}

#[test]
fn a_different_genetic_entity_id_at_the_same_site_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(tmp.path(), two_variant_cohort("a", "a", tier_c()));
    let b = write_cohort(tmp.path(), two_variant_cohort("b", "b", tier_c()));
    // `build_dataset` derives the identity column from the CPRA variant id, so
    // a non-CPRA id never lands in the fixture. Rewrite the stored column to
    // the disagreement concat must see.
    rewrite_first_identity(&b, "rs1");
    let output = tmp.path().join("merged.roar");
    let err = run_concat(&[a, b], &output, None).expect_err("id mismatch");
    assert!(err.contains("genetic_entity_id"), "{err}");
    assert!(err.contains("rs1"), "{err}");
    assert!(err.contains("chr1:100:A:G"), "{err}");
}

fn rewrite_first_identity(roar: &str, identity: &str) {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;

    let part = Path::new(roar).join("chrom=chr1").join("part-0.parquet");
    let file = File::open(&part).expect("part");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("builder")
        .build()
        .expect("reader");
    let batches: Vec<_> = reader.map(|batch| batch.expect("batch")).collect();
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    let ids = batch
        .column_by_name("genetic_entity_id")
        .expect("id column")
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .expect("string ids");
    let mut builder = arrow::array::StringBuilder::new();
    builder.append_value(identity);
    for row in 1..ids.len() {
        builder.append_value(ids.value(row));
    }
    let mut columns = batch.columns().to_vec();
    let id_index = batch.schema().index_of("genetic_entity_id").unwrap();
    columns[id_index] = std::sync::Arc::new(builder.finish());
    let rewritten = arrow::record_batch::RecordBatch::try_new(batch.schema(), columns).unwrap();
    let out = File::create(&part).expect("rewrite part");
    let mut writer = parquet::arrow::ArrowWriter::try_new(out, rewritten.schema(), None).unwrap();
    writer.write(&rewritten).unwrap();
    writer.close().unwrap();
}

#[test]
fn variant_list_and_sample_filter_are_refused_at_startup() {
    let sites = tempfile::NamedTempFile::new().unwrap();
    let samples = tempfile::NamedTempFile::new().unwrap();
    let mut args = ConvertArgs::for_plink_bed_triplet("out.roar", "a.bed", "a.bim", "a.fam");
    args.from = InputFormat::Roar;
    args.to = OutputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some("cohort_a.roar".into());
    args.concat_samples = vec!["cohort_b.roar".into()];
    args.variant_list = Some(sites.path().to_str().unwrap().to_string());
    args.filter_samples = Some(samples.path().to_str().unwrap().to_string());
    let err = convert_config_from_args(args, &budget(1))
        .expect_err("filters")
        .to_string();
    assert_eq!(
        err,
        "--variant-list, --filter-samples cannot be used with --concat-samples: concat writes \
         every shared site and every sample. Concatenate first, then filter the merged roar \
         dataset with `variant-filter`."
    );
}

/// The library entry refuses the same filters for a hand-built config, naming
/// every one of them at once.
#[test]
fn concat_refuses_every_row_filter_from_the_library_entry_too() {
    let mut config = concat_config_join(
        &["cohort_a.roar".to_owned(), "cohort_b.roar".to_owned()],
        Path::new("out.roar"),
        None,
        false,
    );
    config.variant_list_file = Some("sites.txt".into());
    config.filter_sample_set_file = Some("samples.txt".into());
    let err = run_convert(config).expect_err("filters").to_string();
    assert!(err.contains("--variant-list, --filter-samples"), "{err}");
    assert!(err.contains("--concat-samples"), "{err}");
}

#[test]
fn outer_join_fills_a_private_site_as_missing_for_the_absent_cohort() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into(), "a1".into()],
            genotypes: vec![
                make_genotype("chr1:100:A:G", &[0], &[], &[]),
                make_genotype("chr1:300:G:T", &[], &[1], &[]),
            ],
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into(), "b1".into()],
            genotypes: vec![
                make_genotype("chr1:100:A:G", &[1], &[], &[]),
                make_genotype("chr1:200:C:T", &[0], &[], &[]),
            ],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    let config = concat_config_join(&[a, b], &output, None, true);
    run_convert(config).expect("outer concat");

    let metadata = read_metadata(&output);
    assert_eq!(metadata.total_entity_count, 3);
    assert_eq!(metadata.sample_ids, vec!["a0", "a1", "b0", "b1"]);
    let calls = decoded_calls(output.to_str().unwrap());
    // Shared site: A's het 0 stays, B's het 1 shifts to 3.
    assert_eq!(calls["chr1:100:A:G"].0, vec![0, 3]);
    assert!(calls["chr1:100:A:G"].2.is_empty());
    // Private to B. A's two samples are the missing span [0, 2).
    assert_eq!(calls["chr1:200:C:T"].0, vec![2]);
    assert_eq!(calls["chr1:200:C:T"].2, vec![0, 1]);
    // Private to A. B's two samples are the missing span [2, 4).
    assert_eq!(calls["chr1:300:G:T"].1, vec![1]);
    assert_eq!(calls["chr1:300:G:T"].2, vec![2, 3]);
}

#[test]
fn outer_join_fills_a_chromosome_present_in_only_one_cohort() {
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into()],
            genotypes: vec![make_genotype("chr1:100:A:G", &[0], &[], &[])],
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into(), "b1".into()],
            genotypes: vec![make_genotype("chr2:50:C:T", &[], &[0], &[])],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    let config = concat_config_join(&[a, b], &output, None, true);
    run_convert(config).expect("outer chromosome");

    let calls = decoded_calls(output.to_str().unwrap());
    // chr1 exists only in A. B's samples, global 1 and 2, are missing.
    assert_eq!(calls["chr1:100:A:G"].0, vec![0]);
    assert_eq!(calls["chr1:100:A:G"].2, vec![1, 2]);
    // chr2 exists only in B. A's single sample, global 0, is missing.
    assert_eq!(calls["chr2:50:C:T"].1, vec![1]);
    assert_eq!(calls["chr2:50:C:T"].2, vec![0]);
}

#[test]
fn inner_join_matches_same_position_alts_stored_in_reverse_order() {
    // File order differs. The site set is the same, so the inner join matches
    // by (pos, ref, alt) and shifts the matching calls.
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into()],
            genotypes: vec![
                make_genotype("chr1:100:G:T", &[0], &[], &[]),
                make_genotype("chr1:100:G:A", &[], &[0], &[]),
            ],
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into()],
            genotypes: vec![
                make_genotype("chr1:100:G:A", &[0], &[], &[]),
                make_genotype("chr1:100:G:T", &[], &[0], &[]),
            ],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    run_concat(&[a, b], &output, None).expect("inner join with reversed allele order");

    let calls = decoded_calls(output.to_str().unwrap());
    assert_eq!(calls.len(), 2);
    assert_eq!(calls["chr1:100:G:A"].1, vec![0]);
    assert_eq!(calls["chr1:100:G:A"].0, vec![1]);
    assert!(calls["chr1:100:G:A"].2.is_empty());
    assert_eq!(calls["chr1:100:G:T"].0, vec![0]);
    assert_eq!(calls["chr1:100:G:T"].1, vec![1]);
    assert!(calls["chr1:100:G:T"].2.is_empty());
}

#[test]
fn outer_join_keeps_a_same_position_alt_stored_ahead_of_allele_order() {
    // File order is G:T then G:A. (pos, ref, alt) order is the reverse.
    // A merge that walks file order drops G:T once it consumes G:A.
    let tmp = tempfile::tempdir().unwrap();
    let a = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "a",
            sample_ids: vec!["a0".into()],
            genotypes: vec![
                make_genotype("chr1:100:G:T", &[0], &[], &[]),
                make_genotype("chr1:100:G:A", &[], &[0], &[]),
            ],
            coding: tier_c(),
        },
    );
    let b = write_cohort(
        tmp.path(),
        CohortSpec {
            name: "b",
            sample_ids: vec!["b0".into()],
            genotypes: vec![make_genotype("chr1:100:G:A", &[0], &[], &[])],
            coding: tier_c(),
        },
    );
    let output = tmp.path().join("merged.roar");
    let config = concat_config_join(&[a, b], &output, None, true);
    run_convert(config).expect("outer join with reversed allele order");

    let calls = decoded_calls(output.to_str().unwrap());
    assert_eq!(calls.len(), 2);
    assert_eq!(calls["chr1:100:G:A"].1, vec![0]);
    assert_eq!(calls["chr1:100:G:A"].0, vec![1]);
    assert!(calls["chr1:100:G:A"].2.is_empty());
    assert_eq!(calls["chr1:100:G:T"].0, vec![0]);
    assert_eq!(calls["chr1:100:G:T"].2, vec![1]);
}

#[test]
fn concat_outer_without_concat_samples_is_refused() {
    let mut args = ConvertArgs::for_plink_bed_triplet("out.roar", "a.bed", "a.bim", "a.fam");
    args.from = InputFormat::Roar;
    args.to = OutputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some("cohort.roar".into());
    args.concat_outer = true;
    let err = convert_config_from_args(args, &budget(1))
        .expect_err("outer alone")
        .to_string();
    assert!(err.contains("--concat-outer"), "{err}");
    assert!(err.contains("--concat-samples"), "{err}");
}
