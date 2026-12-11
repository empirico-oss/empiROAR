use std::path::Path;

use super::is_result_leaf;

/// A root whose absolute ancestors include `metadata` and `logs` must
/// still yield its result leaves: only root-relative components decide.
#[test]
fn accepts_a_root_nested_under_metadata_or_logs_ancestors() {
    let root = Path::new("/fixtures/runner/metadata/logs/out");
    assert!(is_result_leaf(
        root,
        &root.join("sample_set_id=pop1/phenotype_id=qt/gwas-run__r-part-001.parquet"),
    ));
}

/// A root itself named `metadata` or `logs` is equally outside the
/// relative path once the root has been stripped.
#[test]
fn accepts_a_root_itself_named_metadata_or_logs() {
    for name in ["metadata", "logs"] {
        let root = Path::new("/fixtures/runner").join(name);
        assert!(
            is_result_leaf(&root, &root.join("chrom=chr1/data.parquet")),
            "a root named {name} must still yield its leaves"
        );
    }
}

/// Root-relative `metadata/` and `logs/` subtrees are never result rows,
/// while sibling partition leaves — both the run-named leaf and the
/// legacy `data.parquet` name — stay accepted.
#[test]
fn excludes_root_relative_metadata_and_logs_but_keeps_partition_leaves() {
    let root = Path::new("/fixtures/out");
    assert!(!is_result_leaf(root, &root.join("metadata/stray.parquet")));
    assert!(!is_result_leaf(
        root,
        &root.join("logs/gwas_run__r.log.d/part-000001.parquet"),
    ));
    assert!(!is_result_leaf(
        root,
        &root.join("metadata/gwas_run__r.jsonl")
    ));
    assert!(!is_result_leaf(root, &root.join("chrom=chr1/notes.txt")));
    assert!(is_result_leaf(
        root,
        &root.join("chrom=chr1/gwas-run__r-part-001.parquet"),
    ));
    assert!(is_result_leaf(
        root,
        &root.join("sample_set_id=pop1/data.parquet"),
    ));
}

/// A leaf under a different root is not this root's result row.
#[test]
fn rejects_a_leaf_outside_the_root() {
    let root = Path::new("/fixtures/out");
    assert!(!is_result_leaf(
        root,
        &Path::new("/fixtures/other-out").join("chrom=chr1/gwas-run__r-part-001.parquet"),
    ));
}
