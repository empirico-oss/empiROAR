use super::validate_resolved_partition_values;
use empiroar_core::PhenotypePlan;
use empiroar_storage::partition_encoding::HIVE_DEFAULT_PARTITION;

/// The dangerous path: `--phenotypes` omitted, so the CLI filter check
/// validates nothing and `resolve` selects every schema column verbatim.
/// A column name with a disallowed char must yield a clean `Err` up front,
/// rather than a mid-write rejection from `PartitionConfig::build_segment`
/// after the run has already done its work.
#[test]
fn auto_discovered_phenotype_with_disallowed_char_is_rejected() {
    let schema_columns = vec![
        "age".to_string(),
        "Body mass index (BMI)".to_string(),
        "HbA1c".to_string(),
    ];
    let plan = PhenotypePlan::from_requested(None).resolve(schema_columns);
    let resolved = plan.resolved_ids().to_vec();

    let err = validate_resolved_partition_values("phenotype_id", &resolved)
        .expect_err("auto-discovered phenotype with a space/parens must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("Body mass index (BMI)"),
        "error should name the offending value, got: {msg}"
    );
}

#[test]
fn clean_auto_discovered_phenotypes_are_accepted() {
    let schema_columns = vec!["age".to_string(), "HbA1c".to_string()];
    let plan = PhenotypePlan::from_requested(None).resolve(schema_columns);
    let resolved = plan.resolved_ids().to_vec();

    validate_resolved_partition_values("phenotype_id", &resolved)
        .expect("clean auto-discovered phenotype ids must be accepted");
}

/// The boundary must enforce the *writer's* rule, which rejects the reserved
/// null sentinel — `validate_partition_value` alone would accept it and defer
/// the failure to write time.
#[test]
fn reserved_sentinel_value_is_rejected() {
    let values = vec![HIVE_DEFAULT_PARTITION.to_string()];
    let err = validate_resolved_partition_values("sample_set_id", &values)
        .expect_err("the reserved null sentinel must be rejected at the boundary");
    let msg = err.to_string();
    assert!(
        msg.contains(HIVE_DEFAULT_PARTITION),
        "error should name the reserved sentinel value, got: {msg}"
    );
}

use super::resolve_chromosome_request;

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

/// Only canonical chrom values (`chrN`/`chrX/Y/M`) may reach the
/// partition-write boundary, whichever way the chromosome list is derived:
/// a request is canonicalized and checked against the dataset, and an empty
/// request accepts the dataset only when every partition is canonical.
#[test]
fn request_is_canonicalized_and_resolved_against_the_dataset() {
    let dataset = strings(&["chr1", "chr21", "chrX"]);
    let resolved = resolve_chromosome_request(&strings(&["21", "chrX", "1"]), &dataset).unwrap();
    assert_eq!(resolved.as_slice(), strings(&["chr21", "chrX", "chr1"]));
}

#[test]
fn empty_request_accepts_a_canonical_dataset_as_all_chromosomes() {
    let dataset = strings(&["chr1", "chrM"]);
    assert!(resolve_chromosome_request(&[], &dataset).unwrap().is_all());
}

#[test]
fn empty_request_rejects_non_canonical_dataset_partitions() {
    for value in ["1", "X", "chr23"] {
        let dataset = strings(&["chr1", value]);
        let err = resolve_chromosome_request(&[], &dataset)
            .expect_err(&format!("partition {value:?} must be rejected"))
            .to_string();
        assert!(
            err.starts_with("--target-chromosomes: ") && err.contains(value),
            "error should name the flag and the offending value {value:?}, got: {err}"
        );
    }
}

#[test]
fn unknown_request_token_is_rejected() {
    let err = resolve_chromosome_request(&strings(&["foo"]), &strings(&["chr1"]))
        .expect_err("an unknown chrom value must be rejected");
    assert!(
        err.to_string().contains("foo"),
        "error should name the offending value"
    );
}

#[test]
fn absent_named_chromosome_is_rejected_with_the_dataset_listing() {
    let err = resolve_chromosome_request(&strings(&["chr1", "chr2"]), &strings(&["chr21", "chr1"]))
        .expect_err("chr2 is not in the dataset")
        .to_string();
    assert_eq!(
        err,
        "--target-chromosomes: 'chr2' is not in the dataset. Dataset chromosomes: chr1, chr21."
    );
}

#[test]
fn alias_of_a_named_chromosome_in_the_dataset_is_rejected() {
    let err = resolve_chromosome_request(&strings(&["1"]), &strings(&["chr1", "1"]))
        .expect_err("alias partition must be rejected")
        .to_string();
    assert!(err.contains("not canonical: 1."), "{err}");
}

#[test]
fn unrelated_non_canonical_partitions_do_not_block_a_named_request() {
    let resolved =
        resolve_chromosome_request(&strings(&["chr1"]), &strings(&["chr1", "2"])).unwrap();
    assert_eq!(resolved.as_slice(), strings(&["chr1"]));
}
