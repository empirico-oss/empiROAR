use std::sync::Arc;

use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};

use super::super::test_fixtures::{skipped, written, CountingBackend, PruneTree, Row, RUN_SECONDS};
use super::super::{InlineIds, ResolvedVariantList, VariantListSourceKind, VariantSourceResolver};
use super::*;
use crate::variant_source::resolved::CoverageSeverity;

const FLAG: &str = "--variants";
const ROOT: &str = "gs://bucket/prune";
const DAY1: &str = "2026-01-01T00:00:00Z";
const DAY2: &str = "2026-01-02T00:00:00Z";

fn memory_tree() -> PruneTree {
    PruneTree::new(Arc::new(InMemoryStorageBackend::new()), ROOT)
}

fn set(id: &str) -> SampleSetBinding {
    SampleSetBinding::SampleSet(id.to_string())
}

fn resolve(
    tree: &PruneTree,
    value: &str,
    binding: &SampleSetBinding,
) -> Result<Arc<ResolvedVariantList>, VariantSourceError> {
    VariantSourceResolver::new(Arc::clone(&tree.storage)).resolve(
        value,
        binding,
        InlineIds::Rejected,
        FLAG,
    )
}

fn owners(list: &ResolvedVariantList) -> Vec<&str> {
    list.provenance()
        .owner_run_ids
        .iter()
        .map(String::as_str)
        .collect()
}

fn unowned_cause(err: VariantSourceError) -> UnownedCause {
    match err {
        VariantSourceError::UnownedPartition { cause, .. } => cause,
        other => panic!("expected UnownedPartition, got {other:?}"),
    }
}

#[test]
fn single_set_root_serves_a_cohort_in_chromosome_order() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr10", "c\n");
    tree.prune_in("eur", "chr2", "a\nb\n");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr10"), written("chr2")])],
    );
    let list = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["a", "b", "c"]);
    let provenance = list.provenance();
    assert_eq!(provenance.kind, VariantListSourceKind::PruneRoot);
    assert_eq!(provenance.path, ROOT);
    assert_eq!(provenance.partition_sample_set_id.as_deref(), Some("eur"));
    assert_eq!(owners(&list), ["A"]);
    assert_eq!(provenance.resolved_file_count, 2);
    assert_eq!(provenance.analysis_sample_set_id, None);
}

#[test]
fn resume_after_a_pre_sweep_skip_unions_both_runs() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\nshared\n");
    tree.prune_in("eur", "chr2", "shared\nb\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("B", DAY2, "ok", &[], &[("eur", &[written("chr2")])]);
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["a", "shared", "b"]);
    assert_eq!(owners(&list), ["A", "B"]);
    assert_eq!(list.provenance().resolved_file_count, 2);
}

#[test]
fn resume_after_a_write_time_skip_unions_both_runs() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.prune_in("eur", "chr2", "b\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope(
        "B",
        DAY2,
        "completed_with_failures",
        &[],
        &[("eur", &[skipped("chr1"), written("chr2")])],
    );
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(owners(&list), ["A", "B"]);
}

#[test]
fn overwrite_rerun_owns_and_the_stale_envelope_is_ignored() {
    let tree = memory_tree();
    let stale = PruneTree::partition_file("eur", "chr1", "prune.in.part-0");
    tree.write(&stale, "old\n");
    tree.prune_in("eur", "chr1", "new\n");
    let stale_row = Row {
        chrom: "chr1",
        receipt: Some(&stale),
    };
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[stale_row])]);
    tree.envelope("B", DAY2, "ok", &[], &[("eur", &[written("chr1")])]);
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["new"]);
    assert_eq!(owners(&list), ["B"]);
}

#[test]
fn newest_is_decided_by_instant_not_by_string() {
    let tree = memory_tree();
    let early = PruneTree::partition_file("eur", "chr1", "prune.in.part-1");
    tree.write(&early, "early\n");
    tree.prune_in("eur", "chr1", "late\n");
    let early_row = Row {
        chrom: "chr1",
        receipt: Some(&early),
    };
    // Sorts after B as a string, but is an hour earlier.
    tree.envelope(
        "A",
        "2026-01-01T02:00:00+03:00",
        "ok",
        &[],
        &[("eur", &[early_row])],
    );
    tree.envelope(
        "B",
        "2026-01-01T00:00:00.5Z",
        "ok",
        &[],
        &[("eur", &[written("chr1")])],
    );
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["late"]
    );
}

#[test]
fn created_at_tie_goes_to_the_higher_run_id() {
    let tree = memory_tree();
    let other = PruneTree::partition_file("eur", "chr1", "prune.in.part-2");
    tree.write(&other, "from-a\n");
    tree.prune_in("eur", "chr1", "from-b\n");
    let a_row = Row {
        chrom: "chr1",
        receipt: Some(&other),
    };
    tree.envelope("B", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[a_row])]);
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["from-b"]);
    assert_eq!(owners(&list), ["B"]);
}

fn receipt_error(tree: &PruneTree, receipt: &str) -> VariantSourceError {
    let row = Row {
        chrom: "chr1",
        receipt: Some(receipt),
    };
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[row])]);
    resolve(tree, &tree.root, &set("eur")).unwrap_err()
}

#[test]
fn receipt_outside_its_own_partition_is_malformed_on_object_storage() {
    for receipt in [
        "gs://elsewhere/sample_set_id=eur/chrom=chr1/prune.in",
        "/sample_set_id=eur/chrom=chr1/prune.in",
        "../outside/prune.in",
        "sample_set_id=eur/chrom=chr1/../../../outside/prune.in",
        "./sample_set_id=eur/chrom=chr1/prune.in",
        "sample_set_id=eur//chrom=chr1/prune.in",
        "sample_set_id=eur\\chrom=chr1\\prune.in",
        "sample_set_id=afr/chrom=chr1/prune.in",
        "sample_set_id=eur/chrom=chr2/prune.in",
        "sample_set_id=eur/chrom=chr1/prune.out",
        "sample_set_id=eur/chrom=chr1/prune.in.part-",
        "sample_set_id=eur/chrom=chr1/prune.in.part-1/x",
        " sample_set_id=eur/chrom=chr1/prune.in",
    ] {
        let tree = memory_tree();
        tree.prune_in("eur", "chr1", "a\n");
        tree.prune_in("afr", "chr1", "afr-only\n");
        tree.prune_in("eur", "chr2", "chr2-only\n");
        match receipt_error(&tree, receipt) {
            VariantSourceError::MalformedManifest { flag, path, detail } => {
                assert_eq!(flag, FLAG);
                assert_eq!(path, "gs://bucket/prune/metadata/ld_prune_run__A.jsonl");
                assert!(detail.contains("chromosome chr1"), "{detail}");
                assert!(detail.contains(&format!("{receipt:?}")), "{detail}");
                assert!(
                    detail.contains("sample_set_id=eur/chrom=chr1/prune.in"),
                    "{detail}"
                );
            }
            other => panic!("{receipt:?}: expected MalformedManifest, got {other:?}"),
        }
    }
}

fn raw_envelope(tree: &PruneTree, status: &str, sample_set_id: &str, chromosome: &str) {
    let envelope = serde_json::json!({
        "run_id": "A",
        "created_at": DAY1,
        "duration_seconds": RUN_SECONDS,
        "status": status,
        "analysis_specific": {
            "parameters": { "target_chromosomes": [] },
            "sample_sets": [{
                "sample_set_id": sample_set_id,
                "per_chromosome": [[chromosome, { "prune_in_path": "" }]],
            }],
        },
    });
    tree.write("metadata/ld_prune_run__A.jsonl", &format!("{envelope}\n"));
}

#[test]
fn invalid_envelope_partition_values_are_malformed() {
    let cases = [
        ("ok", "../x", "chr1", "sample_set_id \"../x\""),
        ("failed", "../x", "chr1", "sample_set_id \"../x\""),
        ("ok", "a/b", "chr1", "sample_set_id \"a/b\""),
        (
            "completed_with_failures",
            "eur",
            "../chr1",
            "chromosome \"../chr1\"",
        ),
        ("failed", "eur", "chr1/x", "chromosome \"chr1/x\""),
    ];
    for (status, sample_set_id, chromosome, named) in cases {
        let tree = memory_tree();
        raw_envelope(&tree, status, sample_set_id, chromosome);
        let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
        match &err {
            VariantSourceError::MalformedManifest { path, detail, .. } => {
                assert_eq!(path, "gs://bucket/prune/metadata/ld_prune_run__A.jsonl");
                assert!(detail.contains(named), "{status}: {detail}");
            }
            other => {
                panic!("{sample_set_id}/{chromosome}: expected MalformedManifest, got {other:?}")
            }
        }
    }
}

#[test]
fn escaping_sample_set_id_never_lists_outside_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("prune").to_string_lossy().into_owned();
    let inner = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
    // `<root>/sample_set_id=a/../../x` is `<dir>/x`, which holds a claim.
    inner.write("sample_set_id=a/chrom=chr1/prune.in", "a\n");
    let outside = dir.path().join("x/chrom=chr1");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join(".claim"), claim("host:o/pid:1")).unwrap();
    let escaping = format!("{root}/sample_set_id=a/../../x/chrom=chr1/.claim");
    assert!(std::path::Path::new(&escaping).exists());
    raw_envelope(&inner, "failed", "a/../../x", "chr1");
    let counting = Arc::new(CountingBackend::new(Arc::clone(&inner.storage)));
    let tree = PruneTree::new(counting.clone(), &root);
    let err = resolve(&tree, &root, &SampleSetBinding::Cohort).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::MalformedManifest { .. }),
        "{err:?}"
    );
    for listed in counting.listings().keys() {
        assert!(
            listed.starts_with(&root) && !listed.contains(".."),
            "{listed}"
        );
    }
}

#[test]
fn absolute_local_receipt_is_malformed() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("prune").to_string_lossy().into_owned();
    let tree = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
    tree.prune_in("eur", "chr1", "a\n");
    let outside = dir.path().join("outside.in");
    std::fs::write(&outside, "secret\n").unwrap();
    for receipt in [
        outside.to_string_lossy().into_owned(),
        "../outside.in".to_string(),
    ] {
        let err = receipt_error(&tree, &receipt);
        assert!(
            matches!(err, VariantSourceError::MalformedManifest { .. }),
            "{receipt}: {err:?}"
        );
        assert!(err.to_string().contains(&format!("{receipt:?}")), "{err}");
    }
}

#[test]
fn legacy_numbered_receipt_in_its_own_partition_is_read() {
    let tree = memory_tree();
    let legacy = PruneTree::partition_file("eur", "chr1", "prune.in.part-12");
    tree.write(&legacy, "legacy\n");
    let row = Row {
        chrom: "chr1",
        receipt: Some(&legacy),
    };
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[row])]);
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["legacy"]
    );
}

#[test]
fn failed_run_leaves_its_chromosome_unowned() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.prune_in("eur", "chr7", "partial\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("B", DAY2, "failed", &[], &[("eur", &[written("chr7")])]);
    let err = resolve(&tree, "gs://bucket/prune/", &set("eur")).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune/' chromosome chr7 for sample set eur has no completed \
         run (run B failed). Re-run ld-prune with --target-chromosomes chr7 \
         --write-mode overwrite to finish it"
    );
    assert_eq!(
        unowned_cause(err),
        UnownedCause::FailedRun {
            run_id: "B".to_string()
        }
    );
}

#[test]
fn failed_run_does_not_displace_an_owner() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("B", DAY2, "failed", &[], &[("eur", &[written("chr1")])]);
    assert_eq!(owners(&resolve(&tree, ROOT, &set("eur")).unwrap()), ["A"]);
}

#[test]
fn failed_envelope_without_analysis_fields_still_parses() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.write(
        "metadata/ld_prune_run__F.jsonl",
        "\n{\"run_id\":\"F\",\"created_at\":\"not a time\",\"status\":\"failed\",\"analysis_specific\":null}\n",
    );
    tree.write(
        "metadata/ld_prune_run__G.jsonl",
        "{\"run_id\":\"G\",\"status\":\"failed\",\"analysis_specific\":{\"parameters\":{}}}\n",
    );
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["a"]
    );
}

#[test]
fn claim_marker_without_an_envelope_row_names_its_owner() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.claim(
        "eur",
        "chr1",
        r#"{"chrom":"chr1","owner":"host-1:pid-1","claimed_at_utc":"x"}"#,
    );
    tree.claim(
        "eur",
        "chr7",
        r#"{"chrom":"chr7","owner":"host-7:pid-12","claimed_at_utc":"2026-01-02T00:00:00Z"}"#,
    );
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune' chromosome chr7 for sample set eur is claimed by \
         host-7:pid-12 but not finished. Wait for that run, or once it has exited, re-run \
         ld-prune with --target-chromosomes chr7 --write-mode overwrite"
    );
    tree.claim("eur", "chr7", "not json");
    assert_eq!(
        unowned_cause(resolve(&tree, ROOT, &set("eur")).unwrap_err()),
        UnownedCause::Claimed {
            owner: "an unidentified owner".to_string(),
        }
    );
}

fn claim(owner: &str) -> String {
    format!(r#"{{"chrom":"x","owner":"{owner}","claimed_at_utc":"2026-01-03T00:00:00Z"}}"#)
}

fn claimed_chromosome(err: VariantSourceError) -> (String, String, UnownedCause) {
    match err {
        VariantSourceError::UnownedPartition {
            sample_set_id,
            chromosome,
            cause,
            ..
        } => (sample_set_id, chromosome, cause),
        other => panic!("expected UnownedPartition, got {other:?}"),
    }
}

#[test]
fn envelope_free_root_with_claims_reports_the_claim() {
    let tree = memory_tree();
    tree.claim("eur", "chr3", &claim("host:a/pid:1"));
    tree.claim("eur", "chr1", &claim("host:a/pid:1"));
    tree.claim("afr", "chr2", &claim("host:b/pid:2"));
    tree.prune_in("sas", "chr1", "leftover\n");
    let claimed = |owner: &str| UnownedCause::Claimed {
        owner: owner.to_string(),
    };
    for binding in [SampleSetBinding::Cohort, set("sas")] {
        let err = resolve(&tree, ROOT, &binding).unwrap_err();
        assert_eq!(
            err.to_string(),
            "--variants 'gs://bucket/prune' has sample sets afr, eur. Pass one of: \
             gs://bucket/prune/sample_set_id=afr, gs://bucket/prune/sample_set_id=eur",
            "{binding:?}: a set with no claim and no envelope is not a sample set"
        );
    }
    assert_eq!(
        claimed_chromosome(resolve(&tree, ROOT, &set("eur")).unwrap_err()),
        (
            "eur".to_string(),
            "chr1".to_string(),
            claimed("host:a/pid:1")
        )
    );
    assert_eq!(
        claimed_chromosome(resolve(&tree, ROOT, &set("afr")).unwrap_err()),
        (
            "afr".to_string(),
            "chr2".to_string(),
            claimed("host:b/pid:2")
        )
    );
    assert_eq!(
        claimed_chromosome(
            resolve(&tree, "gs://bucket/prune/sample_set_id=eur", &set("afr")).unwrap_err()
        )
        .1,
        "chr1"
    );
}

#[test]
fn lone_claim_only_set_serves_a_cohort_through_the_fallback() {
    let tree = memory_tree();
    tree.claim("eur", "chr2", &claim("host:a/pid:1"));
    for binding in [SampleSetBinding::Cohort, set("afr"), set("eur")] {
        assert_eq!(
            claimed_chromosome(resolve(&tree, ROOT, &binding).unwrap_err()),
            (
                "eur".to_string(),
                "chr2".to_string(),
                UnownedCause::Claimed {
                    owner: "host:a/pid:1".to_string()
                }
            ),
            "{binding:?}"
        );
    }
}

#[test]
fn first_run_still_writing_on_local_disk_reports_its_claims() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("prune").to_string_lossy().into_owned();
    let tree = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
    tree.claim("eur", "chr2", &claim("host:a/pid:1"));
    tree.claim("eur", "chr1", &claim("host:a/pid:1"));
    assert!(!std::path::Path::new(&root).join("metadata").exists());
    let err = resolve(&tree, &format!("{root}/"), &SampleSetBinding::Cohort).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!(
            "--variants '{root}/' chromosome chr1 for sample set eur is claimed by \
             host:a/pid:1 but not finished. Wait for that run, or once it has exited, \
             re-run ld-prune with --target-chromosomes chr1 --write-mode overwrite"
        )
    );
    let partition = format!("{root}/sample_set_id=eur");
    assert_eq!(
        claimed_chromosome(resolve(&tree, &partition, &set("eur")).unwrap_err()).1,
        "chr1"
    );
}

#[test]
fn envelope_free_root_without_claims_has_no_prune_runs() {
    let tree = memory_tree();
    tree.write("metadata/.keep", "");
    tree.prune_in("eur", "chr1", "leftover\n");
    let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::NoPruneRuns { .. }),
        "{err:?}"
    );
}

#[test]
fn claimed_sample_set_beside_a_completed_one_is_a_sample_set() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "eur-1\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.claim("afr", "chr1", &claim("run:B"));

    let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune' has sample sets afr, eur. Pass one of: \
         gs://bucket/prune/sample_set_id=afr, gs://bucket/prune/sample_set_id=eur"
    );
    let err = resolve(&tree, ROOT, &set("sas")).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::AmbiguousSampleSet { .. }),
        "no lone-set fallback while another set is in progress: {err:?}"
    );
    assert_eq!(
        claimed_chromosome(resolve(&tree, ROOT, &set("afr")).unwrap_err()),
        (
            "afr".to_string(),
            "chr1".to_string(),
            UnownedCause::Claimed {
                owner: "run:B".to_string(),
            }
        )
    );
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["eur-1"]
    );
}

#[test]
fn storage_and_malformed_errors_name_the_calling_flag() {
    let tree = memory_tree();
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    let receipt = tree.path(&PruneTree::partition_file("eur", "chr1", "prune.in"));
    let resolver = VariantSourceResolver::new(Arc::clone(&tree.storage));
    let resolve = |flag| {
        resolver
            .resolve(ROOT, &set("eur"), InlineIds::Rejected, flag)
            .unwrap_err()
    };
    for flag in ["--variants", "--condition-list"] {
        let err = resolve(flag);
        assert!(
            matches!(&err, VariantSourceError::Storage { flag: named, path, .. }
                if named == flag && path == &receipt),
            "{err:?}"
        );
        assert!(
            err.to_string().starts_with(&format!(
                "{flag}: could not read variant list source '{receipt}': "
            )),
            "{err}"
        );
    }
    tree.write("metadata/ld_prune_run__bad.jsonl", "{");
    let envelope = tree.path("metadata/ld_prune_run__bad.jsonl");
    let fresh = VariantSourceResolver::new(Arc::clone(&tree.storage));
    for flag in ["--variants", "--condition-list"] {
        let err = fresh
            .resolve(ROOT, &set("eur"), InlineIds::Rejected, flag)
            .unwrap_err();
        assert!(
            matches!(&err, VariantSourceError::MalformedManifest { flag: named, path, .. }
                if named == flag && path == &envelope),
            "{err:?}"
        );
        assert!(
            err.to_string().starts_with(&format!(
                "{flag}: ld-prune run metadata '{envelope}' is malformed: "
            )),
            "{err}"
        );
    }
}

#[test]
fn envelopes_without_sample_sets_say_so() {
    let tree = memory_tree();
    tree.envelope("A", DAY1, "failed", &[], &[]);
    assert_eq!(
        resolve(&tree, ROOT, &SampleSetBinding::Cohort)
            .unwrap_err()
            .to_string(),
        "--variants 'gs://bucket/prune' records no ld-prune sample set. Re-run ld-prune into \
         it, or pass a variant list file"
    );
}

/// eur chr1 done by run A; run B failed on chr7 at DAY2 (envelope
/// written a minute later); chr7 carries `marker`.
fn failed_and_claimed(created_at: &str, marker: &str) -> PruneTree {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope(
        "B",
        created_at,
        "failed",
        &[],
        &[("eur", &[written("chr7")])],
    );
    tree.claim("eur", "chr7", marker);
    tree
}

fn marker(owner: &str, claimed_at: &str) -> String {
    format!(r#"{{"chrom":"chr7","owner":"{owner}","claimed_at_utc":"{claimed_at}"}}"#)
}

fn cause_of(tree: &PruneTree) -> (UnownedCause, String) {
    let err = resolve(tree, ROOT, &set("eur")).unwrap_err();
    let message = err.to_string();
    (unowned_cause(err), message)
}

#[test]
fn claim_newer_than_the_failed_run_says_wait() {
    let tree = failed_and_claimed(DAY2, &marker("host:c/pid:3", "2026-01-02T00:05:00Z"));
    let (cause, message) = cause_of(&tree);
    assert_eq!(
        cause,
        UnownedCause::Claimed {
            owner: "host:c/pid:3".to_string(),
        }
    );
    assert!(message.contains("Wait for that run"), "{message}");
}

#[test]
fn failed_run_newer_than_the_claim_says_rerun() {
    let tree = failed_and_claimed(DAY2, &marker("host:old/pid:1", "2026-01-01T12:00:00Z"));
    assert_eq!(
        cause_of(&tree).0,
        UnownedCause::FailedRun {
            run_id: "B".to_string()
        }
    );
}

#[test]
fn failed_runs_own_claim_is_older_than_its_envelope() {
    let during_the_run = marker("host:b/pid:2", "2026-01-02T00:00:30+00:00");
    assert_eq!(
        cause_of(&failed_and_claimed(DAY2, &during_the_run)).0,
        UnownedCause::FailedRun {
            run_id: "B".to_string()
        },
        "the claim predates the failed envelope's write time, not its created_at"
    );
    let own_token = marker("run:B", "not a time");
    assert_eq!(
        cause_of(&failed_and_claimed(DAY2, &own_token)).0,
        UnownedCause::FailedRun {
            run_id: "B".to_string()
        }
    );
}

#[test]
fn unordered_claim_and_failure_report_the_failure() {
    let failed = UnownedCause::FailedRun {
        run_id: "B".to_string(),
    };
    let unknown_claim_time = failed_and_claimed(DAY2, &marker("host:c/pid:3", "soon"));
    let (cause, message) = cause_of(&unknown_claim_time);
    assert_eq!(cause, failed);
    assert!(message.contains("(run B failed)"), "{message}");
    let unknown_failure_time =
        failed_and_claimed("", &marker("host:c/pid:3", "2026-01-03T00:00:00Z"));
    assert_eq!(cause_of(&unknown_failure_time).0, failed);
}

#[test]
fn envelope_with_content_after_its_record_is_malformed() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    let path = "metadata/ld_prune_run__A.jsonl";
    let record = tree.storage.read_file(&tree.path(path)).unwrap();
    let record = String::from_utf8(record).unwrap().trim_end().to_string();
    tree.write(path, &format!("\n{record}\n  \n"));
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["a"]
    );
    for trailing in [record.as_str(), "garbage"] {
        tree.write(path, &format!("{record}\n{trailing}\n"));
        let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
        match &err {
            VariantSourceError::MalformedManifest { path, detail, .. } => {
                assert_eq!(path, "gs://bucket/prune/metadata/ld_prune_run__A.jsonl");
                assert_eq!(
                    detail,
                    "line 2 holds a second record; a run writes exactly one"
                );
            }
            other => panic!("{trailing:?}: expected MalformedManifest, got {other:?}"),
        }
    }
}

#[test]
fn invalid_duration_is_malformed_whatever_the_status() {
    for (status, seconds) in [
        ("ok", -1.0),
        ("failed", -0.5),
        ("ok", 1e300),
        ("completed_with_failures", 9.3e18),
        // Below 2^63, but created_at plus it is not.
        ("ok", 9.223372036e18),
    ] {
        let tree = memory_tree();
        tree.prune_in("eur", "chr1", "a\n");
        tree.envelope_lasting(
            "A",
            DAY1,
            Some(seconds),
            status,
            &[],
            &[("eur", &[written("chr1")])],
        );
        let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
        match &err {
            VariantSourceError::MalformedManifest { flag, path, detail } => {
                assert_eq!(flag, FLAG);
                assert_eq!(path, "gs://bucket/prune/metadata/ld_prune_run__A.jsonl");
                assert!(detail.contains("duration_seconds"), "{detail}");
            }
            other => panic!("{status} {seconds}: expected MalformedManifest, got {other:?}"),
        }
    }
}

#[test]
fn missing_duration_leaves_the_finish_time_unknown() {
    let tree = memory_tree();
    tree.envelope_lasting(
        "A",
        DAY1,
        None,
        "failed",
        &[],
        &[("eur", &[written("chr7")])],
    );
    let envelope = RunEnvelope::read(
        tree.storage.as_ref(),
        &tree.path("metadata/ld_prune_run__A.jsonl"),
        "ld_prune_run__A.jsonl",
        FLAG,
    )
    .unwrap();
    assert_eq!(envelope.created_at, rfc3339::parse(DAY1));
    assert_eq!(envelope.finished_at, None);
    // A start-time guess would put the failure before this claim and
    // report the claim as newer; an unknown finish cannot be ordered.
    tree.claim(
        "eur",
        "chr7",
        &marker("host:c/pid:3", "2026-01-01T00:00:30Z"),
    );
    assert_eq!(
        cause_of(&tree).0,
        UnownedCause::FailedRun {
            run_id: "A".to_string()
        }
    );
}

#[test]
fn row_without_a_receipt_and_no_owner_is_no_receipt() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr1"), skipped("chr2")])],
    );
    tree.envelope("B", DAY2, "ok", &[], &[("eur", &[skipped("chr2")])]);
    let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
    assert!(
        err.to_string().contains("recorded by run A, B without one"),
        "{err}"
    );
    assert_eq!(
        unowned_cause(err),
        UnownedCause::NoReceipt {
            run_ids: vec!["A".to_string(), "B".to_string()]
        }
    );
}

/// The writer's layout after a completed append-skip-existing run whose
/// chr2 partition turned out occupied at write time: run A owns chr1 and
/// its claim persists; run B claimed chr2 under a host:pid token right
/// after its pre-sweep, recorded the row with an empty receipt, and
/// finished a minute after it started. No run owns chr2.
#[test]
fn completed_write_time_skip_outlives_its_own_host_pid_claim() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.claim(
        "eur",
        "chr1",
        &marker("host:a/pid:11", "2026-01-01T00:00:01Z"),
    );
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.write(
        &PruneTree::partition_file("eur", "chr2", "prune.out"),
        "x\n",
    );
    tree.claim(
        "eur",
        "chr2",
        &marker("host:b/pid:22", "2026-01-02T00:00:02Z"),
    );
    tree.envelope("B", DAY2, "ok", &[], &[("eur", &[skipped("chr2")])]);
    let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune' chromosome chr2 for sample set eur has no prune.in \
         receipt (recorded by run B without one). Re-run ld-prune with \
         --target-chromosomes chr2 --write-mode overwrite to record it"
    );
    assert_eq!(
        unowned_cause(err),
        UnownedCause::NoReceipt {
            run_ids: vec!["B".to_string()]
        }
    );
}

/// eur chr1 done by run A; run B completed at DAY2 (envelope written a
/// minute later, or with no duration) with an empty receipt for chr7,
/// which carries `marker`.
fn skipped_and_claimed(duration: Option<f64>, marker: &str) -> PruneTree {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope_lasting(
        "B",
        DAY2,
        duration,
        "ok",
        &[],
        &[("eur", &[skipped("chr7")])],
    );
    tree.claim("eur", "chr7", marker);
    tree
}

#[test]
fn claim_and_completed_skip_are_ordered_by_time() {
    let no_receipt = UnownedCause::NoReceipt {
        run_ids: vec!["B".to_string()],
    };
    let claimed = UnownedCause::Claimed {
        owner: "host:c/pid:3".to_string(),
    };
    let minute = Some(RUN_SECONDS);
    let cases = [
        (
            minute,
            "host:c/pid:3",
            "2026-01-02T00:05:00Z",
            &claimed,
            "claim after B finished",
        ),
        (
            minute,
            "host:c/pid:3",
            "2026-01-02T00:00:30Z",
            &no_receipt,
            "claim while B ran",
        ),
        (
            minute,
            "host:c/pid:3",
            "2026-01-02T00:01:00Z",
            &no_receipt,
            "tie at B's finish",
        ),
        (
            minute,
            "run:B",
            "2026-01-03T00:00:00Z",
            &no_receipt,
            "B's own claim, skewed clock",
        ),
        (
            minute,
            "host:c/pid:3",
            "soon",
            &no_receipt,
            "undatable claim",
        ),
        (
            None,
            "host:c/pid:3",
            "2026-01-02T00:00:30Z",
            &no_receipt,
            "B's finish unknown",
        ),
        (
            None,
            "host:c/pid:3",
            "2026-01-05T00:00:00Z",
            &no_receipt,
            "B's finish unknown",
        ),
    ];
    for (duration, owner, claimed_at, expected, case) in cases {
        let tree = skipped_and_claimed(duration, &marker(owner, claimed_at));
        assert_eq!(&cause_of(&tree).0, expected, "{case}");
    }
}

#[test]
fn newest_of_a_failed_and_a_completed_row_decides() {
    let tree = |failed_created_at: &str, failed_duration: Option<f64>| {
        let tree = memory_tree();
        tree.prune_in("eur", "chr1", "a\n");
        tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
        tree.envelope("B", DAY2, "ok", &[], &[("eur", &[skipped("chr7")])]);
        tree.envelope_lasting(
            "C",
            failed_created_at,
            failed_duration,
            "failed",
            &[],
            &[("eur", &[written("chr7")])],
        );
        tree
    };
    let failed = UnownedCause::FailedRun {
        run_id: "C".to_string(),
    };
    let no_receipt = UnownedCause::NoReceipt {
        run_ids: vec!["B".to_string()],
    };
    assert_eq!(
        cause_of(&tree("2026-01-02T00:00:30Z", Some(RUN_SECONDS))).0,
        failed,
        "C started after B and finished after it"
    );
    assert_eq!(
        cause_of(&tree("2026-01-01T23:59:00Z", Some(30.0))).0,
        no_receipt,
        "C finished before B"
    );
    assert_eq!(
        cause_of(&tree("2026-01-03T00:00:00Z", None)).0,
        no_receipt,
        "a row with an unknown finish ranks below one with a finish"
    );
    let both_claimed = tree("2026-01-02T00:00:30Z", Some(RUN_SECONDS));
    both_claimed.claim("eur", "chr7", &marker("run:B", "2026-01-02T00:00:01Z"));
    assert_eq!(
        cause_of(&both_claimed).0,
        failed,
        "B's own claim is ignored"
    );
}

#[test]
fn unowned_chromosome_of_another_sample_set_does_not_block() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("B", DAY2, "failed", &[], &[("afr", &[written("chr1")])]);
    assert_eq!(
        resolve(&tree, ROOT, &set("eur"))
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["a"]
    );
}

fn two_set_tree() -> PruneTree {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "eur-1\n");
    tree.prune_in("afr", "chr1", "afr-1\n");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr1")]), ("afr", &[written("chr1")])],
    );
    tree
}

#[test]
fn cohort_on_a_multi_set_root_lists_copyable_partitions() {
    let tree = two_set_tree();
    let expected = "--variants 'gs://bucket/prune/' has sample sets afr, eur. Pass one of: \
                    gs://bucket/prune/sample_set_id=afr, gs://bucket/prune/sample_set_id=eur";
    for binding in [SampleSetBinding::Cohort, set("sas")] {
        let err = resolve(&tree, "gs://bucket/prune/", &binding).unwrap_err();
        assert!(
            matches!(err, VariantSourceError::AmbiguousSampleSet { .. }),
            "{err:?}"
        );
        assert_eq!(err.to_string(), expected);
    }
}

#[test]
fn sample_set_binding_picks_its_partition_of_a_root() {
    let tree = two_set_tree();
    let list = resolve(&tree, ROOT, &set("afr")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["afr-1"]);
    assert_eq!(
        list.provenance().partition_sample_set_id.as_deref(),
        Some("afr")
    );
}

#[test]
fn lone_sample_set_serves_every_binding() {
    for lone in ["all_samples", "eur"] {
        let tree = memory_tree();
        tree.prune_in(lone, "chr1", "a\n");
        tree.envelope("A", DAY1, "ok", &[], &[(lone, &[written("chr1")])]);
        let resolver = VariantSourceResolver::new(Arc::clone(&tree.storage));
        let cohort = resolver
            .resolve(ROOT, &SampleSetBinding::Cohort, InlineIds::Rejected, FLAG)
            .unwrap();
        let other = resolver
            .resolve(ROOT, &set("afr"), InlineIds::Rejected, FLAG)
            .unwrap();
        assert_eq!(
            cohort.provenance().partition_sample_set_id.as_deref(),
            Some(lone)
        );
        assert!(
            Arc::ptr_eq(&cohort, &other),
            "both bindings select one partition"
        );
    }
}

fn selection(tree: &PruneTree, binding: &SampleSetBinding) -> String {
    let manifest = PruneManifest::load(ROOT, ROOT, tree.storage.as_ref(), FLAG).unwrap();
    manifest
        .select_for_root(binding, ROOT, FLAG)
        .unwrap()
        .sample_set_id
        .clone()
}

#[test]
fn lone_sample_set_is_selected_for_every_binding() {
    let lone = |id: &str| {
        let tree = memory_tree();
        tree.prune_in(id, "chr1", "a\n");
        tree.envelope("A", DAY1, "ok", &[], &[(id, &[written("chr1")])]);
        tree
    };
    let all = lone("all_samples");
    let eur = lone("eur");
    let cases = [
        (&all, SampleSetBinding::Cohort, "all_samples"),
        (&all, set("afr"), "all_samples"),
        (&all, set("all_samples"), "all_samples"),
        (&eur, SampleSetBinding::Cohort, "eur"),
        (&eur, set("afr"), "eur"),
        (&eur, set("eur"), "eur"),
    ];
    for (tree, binding, id) in cases {
        assert_eq!(selection(tree, &binding), id, "{binding:?}");
    }

    let claims_only = memory_tree();
    claims_only.claim("eur", "chr1", &claim("host:a/pid:1"));
    assert_eq!(
        selection(&claims_only, &SampleSetBinding::Cohort),
        "eur",
        "a lone claim-only set is selected like a recorded one"
    );
}

#[test]
fn failed_run_without_sample_sets_is_named_by_its_claim() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.write(
        "metadata/ld_prune_run__B.jsonl",
        &format!(
            "{}\n",
            serde_json::json!({
                "run_id": "B",
                "created_at": DAY2,
                "duration_seconds": RUN_SECONDS,
                "status": "failed",
                "analysis_specific": { "parameters": {}, "sample_sets": [] },
            })
        ),
    );
    tree.claim("eur", "chr7", &marker("run:B", "2026-01-02T00:00:01Z"));
    let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune' chromosome chr7 for sample set eur has no completed \
         run (run B failed). Re-run ld-prune with --target-chromosomes chr7 \
         --write-mode overwrite to finish it"
    );
    assert_eq!(
        unowned_cause(err),
        UnownedCause::FailedRun {
            run_id: "B".to_string()
        }
    );
}

#[test]
fn retry_under_a_failed_run_id_is_claimed_not_failed() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.envelope("B", DAY2, "failed", &[], &[]);
    tree.claim("eur", "chr7", &marker("run:B", "2026-01-02T00:05:00Z"));
    assert_eq!(
        cause_of_claim(&tree),
        UnownedCause::Claimed {
            owner: "run:B".to_string()
        },
        "a claim written after the failed envelope is a retry in progress"
    );
}

#[test]
fn claim_of_a_run_that_has_not_failed_is_still_claimed() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    tree.claim("eur", "chr7", &marker("run:C", "2026-01-02T00:00:01Z"));
    assert_eq!(
        cause_of_claim(&tree),
        UnownedCause::Claimed {
            owner: "run:C".to_string()
        }
    );
}

fn cause_of_claim(tree: &PruneTree) -> UnownedCause {
    unowned_cause(resolve(tree, ROOT, &set("eur")).unwrap_err())
}

#[test]
fn partition_source_serves_its_own_sample_set_for_any_binding() {
    let tree = two_set_tree();
    let value = "gs://bucket/prune/sample_set_id=eur/";
    let list = resolve(&tree, value, &set("afr")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["eur-1"]);
    let provenance = list.provenance();
    assert_eq!(provenance.kind, VariantListSourceKind::PrunePartition);
    assert_eq!(provenance.path, value);
    assert_eq!(provenance.partition_sample_set_id.as_deref(), Some("eur"));
    assert_eq!(
        resolve(&tree, value, &SampleSetBinding::Cohort)
            .unwrap()
            .id_strs()
            .collect::<Vec<_>>(),
        ["eur-1"]
    );
}

#[test]
fn partition_no_envelope_recorded_is_an_unknown_sample_set() {
    let tree = two_set_tree();
    tree.prune_in("sas", "chr1", "x\n");
    let err = resolve(&tree, "gs://bucket/prune/sample_set_id=sas", &set("sas")).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::UnknownSampleSet { .. }),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune/sample_set_id=sas' names sample set sas, which no \
         ld-prune run under 'gs://bucket/prune' recorded (have: afr, eur). Pass one of: \
         gs://bucket/prune/sample_set_id=afr, gs://bucket/prune/sample_set_id=eur"
    );
}

#[test]
fn partition_of_a_root_without_sample_sets_says_so() {
    let tree = memory_tree();
    tree.envelope("A", DAY1, "failed", &[], &[]);
    tree.prune_in("eur", "chr1", "leftover\n");
    let err = resolve(&tree, "gs://bucket/prune/sample_set_id=eur", &set("eur")).unwrap_err();
    assert!(
        matches!(&err, VariantSourceError::UnknownSampleSet { sample_sets, .. }
            if sample_sets.is_empty()),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "--variants 'gs://bucket/prune/sample_set_id=eur' names sample set eur, but no \
         ld-prune run under 'gs://bucket/prune' recorded any sample set. Re-run ld-prune \
         into it, or pass a variant list file"
    );
}

#[test]
fn local_root_with_trailing_slash_resolves_like_the_bare_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("prune").to_string_lossy().into_owned();
    let tree = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
    tree.prune_in("eur", "chr1", "a\nb\n");
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    let bare = resolve(&tree, &root, &set("eur")).unwrap();
    let slashed = resolve(&tree, &format!("{root}/"), &set("eur")).unwrap();
    assert_eq!(
        bare.id_strs().collect::<Vec<_>>(),
        slashed.id_strs().collect::<Vec<_>>()
    );
    assert_eq!(bare.provenance().id_digest, slashed.provenance().id_digest);
    assert_eq!(slashed.provenance().path, format!("{root}/"));
}

#[test]
fn one_empty_prune_in_is_covered_but_all_empty_is_an_empty_list() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "a\n");
    tree.prune_in("eur", "chr2", "");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr1"), written("chr2")])],
    );
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["a"]);
    let dataset = vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()];
    let gap = list.coverage_gap(&dataset, false).unwrap();
    assert_eq!(gap.missing, ["chr3"]);
    assert_eq!(gap.severity, CoverageSeverity::Warn);

    tree.prune_in("eur", "chr1", "# nothing kept\n");
    let err = resolve(&tree, ROOT, &set("eur")).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::EmptyList { .. }),
        "{err:?}"
    );
}

#[test]
fn duplicates_across_receipts_dedup_and_digest_ignores_chromosome_order() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "x\ny\n");
    tree.prune_in("eur", "chr2", "y\nz\nx\n");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr2"), written("chr1")])],
    );
    let list = resolve(&tree, ROOT, &set("eur")).unwrap();
    assert_eq!(list.id_strs().collect::<Vec<_>>(), ["x", "y", "z"]);

    let swapped = memory_tree();
    swapped.prune_in("eur", "chr1", "z\ny\n");
    swapped.prune_in("eur", "chr2", "x\nx\n");
    swapped.envelope(
        "A",
        DAY1,
        "ok",
        &[],
        &[("eur", &[written("chr1"), written("chr2")])],
    );
    let other = resolve(&swapped, ROOT, &set("eur")).unwrap();
    assert_eq!(other.id_strs().collect::<Vec<_>>(), ["z", "y", "x"]);
    assert_eq!(list.provenance().id_digest, other.provenance().id_digest);
    assert_eq!(other.provenance().id_count, 3);
}

#[test]
fn resolver_reads_each_envelope_and_receipt_once() {
    let inner = two_set_tree();
    inner.envelope("B", DAY2, "ok", &[], &[("eur", &[skipped("chr1")])]);
    let counting = Arc::new(CountingBackend::new(Arc::clone(&inner.storage)));
    let resolver = VariantSourceResolver::new(counting.clone());
    let first = resolver
        .resolve(ROOT, &set("eur"), InlineIds::Rejected, FLAG)
        .unwrap();
    let again = resolver
        .resolve("gs://bucket/prune/", &set("eur"), InlineIds::Rejected, FLAG)
        .unwrap();
    let repeat = resolver
        .resolve(ROOT, &set("eur"), InlineIds::Rejected, FLAG)
        .unwrap();
    resolver
        .resolve(ROOT, &set("afr"), InlineIds::Rejected, FLAG)
        .unwrap();
    resolver
        .resolve(
            "gs://bucket/prune/sample_set_id=afr",
            &set("afr"),
            InlineIds::Rejected,
            FLAG,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&first, &repeat));
    assert_eq!(
        first.id_strs().collect::<Vec<_>>(),
        again.id_strs().collect::<Vec<_>>()
    );
    for run in ["A", "B"] {
        let envelope = inner.path(&format!("metadata/ld_prune_run__{run}.jsonl"));
        assert_eq!(counting.reads_of(&envelope), 1, "{envelope}");
    }
    let eur = inner.path(&PruneTree::partition_file("eur", "chr1", "prune.in"));
    assert_eq!(
        counting.reads_of(&eur),
        1,
        "'prune' and 'prune/' share one read"
    );
}

fn assert_each_read_once(counting: &CountingBackend) {
    let reads = counting.reads.lock().unwrap();
    assert_eq!(reads.len(), 4, "{reads:?}");
    assert!(reads.values().all(|count| *count == 1), "{reads:?}");
}

#[test]
fn concurrent_resolutions_read_each_envelope_and_receipt_once() {
    let inner = two_set_tree();
    inner.envelope("B", DAY2, "ok", &[], &[("eur", &[skipped("chr1")])]);
    let counting = Arc::new(CountingBackend::slow(
        Arc::clone(&inner.storage),
        std::time::Duration::from_millis(20),
    ));
    let resolver = VariantSourceResolver::new(counting.clone());
    let barrier = std::sync::Barrier::new(12);
    let lists: Vec<Arc<ResolvedVariantList>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..12)
            .map(|at| {
                let (resolver, barrier) = (&resolver, &barrier);
                scope.spawn(move || {
                    let (binding, flag) = match at % 3 {
                        0 => (set("eur"), "--variants"),
                        1 => (set("eur"), "--condition-list"),
                        _ => (set("afr"), "--variants"),
                    };
                    barrier.wait();
                    resolver
                        .resolve(ROOT, &binding, InlineIds::Rejected, flag)
                        .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_each_read_once(&counting);
    for (at, list) in lists.iter().enumerate() {
        let expected = if at % 3 == 2 { "afr-1" } else { "eur-1" };
        assert_eq!(list.id_strs().collect::<Vec<_>>(), [expected]);
    }
    assert!(Arc::ptr_eq(&lists[0], &lists[3]));
}

#[test]
fn resolutions_inside_the_rayon_pool_finish_and_agree() {
    use rayon::prelude::*;
    let inner = two_set_tree();
    let counting = Arc::new(CountingBackend::slow(
        Arc::clone(&inner.storage),
        std::time::Duration::from_millis(5),
    ));
    let resolver = VariantSourceResolver::new(counting.clone());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let ids: Vec<Vec<String>> = pool.install(|| {
        (0..32)
            .into_par_iter()
            .map(|at| {
                let id = if at % 2 == 0 { "eur" } else { "afr" };
                resolver
                    .resolve(ROOT, &set(id), InlineIds::Rejected, FLAG)
                    .unwrap()
                    .id_strs()
                    .map(str::to_string)
                    .collect()
            })
            .collect()
    });
    for (at, ids) in ids.iter().enumerate() {
        assert_eq!(
            ids,
            &[if at % 2 == 0 {
                "eur-1".to_string()
            } else {
                "afr-1".to_string()
            }]
        );
    }
    let again = resolver
        .resolve(ROOT, &set("eur"), InlineIds::Rejected, FLAG)
        .unwrap();
    assert_eq!(again.id_strs().collect::<Vec<_>>(), ["eur-1"]);
}

#[test]
fn a_failed_resolution_is_retried_not_remembered() {
    let tree = memory_tree();
    tree.envelope("A", DAY1, "ok", &[], &[("eur", &[written("chr1")])]);
    let resolver = VariantSourceResolver::new(Arc::clone(&tree.storage));
    let resolve = || resolver.resolve(ROOT, &set("eur"), InlineIds::Rejected, FLAG);
    assert!(
        matches!(resolve(), Err(VariantSourceError::Storage { .. })),
        "the receipt is not written yet"
    );
    tree.prune_in("eur", "chr1", "late\n");
    assert_eq!(resolve().unwrap().id_strs().collect::<Vec<_>>(), ["late"]);
}

#[test]
fn two_flags_on_one_root_share_the_receipt_read() {
    let inner = two_set_tree();
    let counting = Arc::new(CountingBackend::new(Arc::clone(&inner.storage)));
    let resolver = VariantSourceResolver::new(counting.clone());
    let resolve = |flag| {
        resolver
            .resolve(ROOT, &set("eur"), InlineIds::Rejected, flag)
            .unwrap()
    };
    let variants = resolve("--variants");
    let conditions = resolve("--condition-list");
    let eur = inner.path(&PruneTree::partition_file("eur", "chr1", "prune.in"));
    assert_eq!(counting.reads_of(&eur), 1);
    assert_eq!(variants.provenance(), conditions.provenance());
    for (list, flag) in [(&variants, "--variants"), (&conditions, "--condition-list")] {
        assert!(
            list.summary()
                .starts_with(&format!("variant list {flag} '{ROOT}' for sample set eur")),
            "{}",
            list.summary()
        );
    }
    let err = resolver
        .resolve(ROOT, &set("sas"), InlineIds::Rejected, "--condition-list")
        .unwrap_err();
    assert!(err.to_string().starts_with("--condition-list "), "{err}");
}

#[test]
fn root_without_runs_and_malformed_envelopes_are_named() {
    let tree = memory_tree();
    tree.write("metadata/gwas_run__X.jsonl", "{}\n");
    let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
    assert!(
        matches!(err, VariantSourceError::NoPruneRuns { .. }),
        "{err:?}"
    );
    assert!(err.to_string().starts_with(
        "--variants 'gs://bucket/prune' has a metadata/ directory but no \
         ld_prune_run__*.jsonl run metadata"
    ));

    tree.write("metadata/ld_prune_run__bad.jsonl", "{\"status\": \"ok\",");
    let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
    match &err {
        VariantSourceError::MalformedManifest { path, .. } => {
            assert_eq!(path, "gs://bucket/prune/metadata/ld_prune_run__bad.jsonl")
        }
        other => panic!("expected MalformedManifest, got {other:?}"),
    }

    tree.write(
        "metadata/ld_prune_run__bad.jsonl",
        "{\"run_id\":\"bad\",\"status\":\"ok\",\"created_at\":\"yesterday\"}\n",
    );
    let err = resolve(&tree, ROOT, &SampleSetBinding::Cohort).unwrap_err();
    assert!(
        err.to_string().contains("not an RFC 3339 timestamp"),
        "{err}"
    );
}

#[test]
fn requested_scope_is_tracked_per_sample_set() {
    let tree = memory_tree();
    tree.prune_in("eur", "chr1", "eur-1\n");
    tree.prune_in("afr", "chr1", "afr-1\n");
    tree.prune_in("sas", "chr1", "sas-1\n");
    tree.envelope(
        "A",
        DAY1,
        "ok",
        &["chr1"],
        &[("eur", &[written("chr1")]), ("sas", &[written("chr1")])],
    );
    tree.envelope("B", DAY2, "ok", &[], &[("afr", &[written("chr1")])]);
    tree.envelope("C", DAY2, "ok", &[], &[("sas", &[skipped("chr1")])]);
    tree.envelope("D", DAY2, "failed", &[], &[("eur", &[skipped("chr2")])]);
    tree.prune_in("eur", "chr2", "");
    tree.envelope("E", DAY2, "ok", &["chr2"], &[("eur", &[written("chr2")])]);
    let dataset = vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()];
    let severity = |id: &str| {
        resolve(&tree, ROOT, &set(id))
            .unwrap()
            .coverage_gap(&dataset, false)
            .unwrap()
            .severity
    };
    assert_eq!(
        severity("eur"),
        CoverageSeverity::Info,
        "targeted runs only"
    );
    assert_eq!(
        severity("afr"),
        CoverageSeverity::Warn,
        "a whole-dataset run"
    );
    assert_eq!(
        severity("sas"),
        CoverageSeverity::Warn,
        "any whole-dataset run makes the set whole-dataset"
    );
}

#[test]
fn golden_ld_prune_envelopes_resolve() {
    let tree = PruneTree::new(Arc::new(InMemoryStorageBackend::new()), "gs://b/ld-prune");
    tree.write(
        "metadata/ld_prune_run__fixture-completed.jsonl",
        include_str!(
            "../../../../../python/empiroar/tests/fixtures/run_metadata/ld-prune/metadata/ld_prune_run__fixture-completed.jsonl"
        ),
    );
    tree.write(
        "metadata/ld_prune_run__fixture-failed.jsonl",
        include_str!(
            "../../../../../python/empiroar/tests/fixtures/run_metadata/ld-prune/metadata/ld_prune_run__fixture-failed.jsonl"
        ),
    );
    tree.prune_in("EUR", "21", "21:100:A:G\n21:200:C:T\n");
    tree.prune_in("AFR", "21", "21:300:G:A\n");
    let list = resolve(&tree, "gs://b/ld-prune", &set("EUR")).unwrap();
    assert_eq!(
        list.id_strs().collect::<Vec<_>>(),
        ["21:100:A:G", "21:200:C:T"]
    );
    assert_eq!(owners(&list), ["fixture-completed"]);
    let dataset = vec!["chr21".to_string(), "chr22".to_string()];
    let gap = list.coverage_gap(&dataset, false).unwrap();
    assert_eq!(gap.missing, ["chr22"]);
    assert_eq!(gap.severity, CoverageSeverity::Info);
}
