//! Sidecar naming, caching policy, and the reuse fingerprint.

use std::path::Path;

use empiroar_genotype_io::sidecar::{
    fnv1a64, load_sidecar, sidecar_uri_for, store_sidecar, working_dir_sidecar_for, Fnv1a64,
    SidecarPolicy, SourceFingerprint, SIDECAR_EXTENSION,
};
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend, StorageBackend};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Payload {
    fingerprint: SourceFingerprint,
    anchors: Vec<u64>,
}

fn fingerprint(policy: &str) -> SourceFingerprint {
    SourceFingerprint {
        size_bytes: 42,
        version_tag: Some("mtime:1".to_string()),
        format_version: 1,
        policy: policy.to_string(),
        format_tag: "bgen".to_string(),
    }
}

#[test]
fn a_sidecar_sits_beside_the_shard_it_describes() {
    assert_eq!(
        sidecar_uri_for("s3://bucket/cohort/chr1.bgen"),
        format!("s3://bucket/cohort/chr1.bgen.{SIDECAR_EXTENSION}")
    );
}

/// Two cohorts' `chr1.bgen` must not collide in a shared working directory: under
/// a glob like `s3://bucket/*/chr1.bgen` that collision is two threads writing
/// one path in a single run.
#[test]
fn two_shards_sharing_a_basename_get_distinct_working_directory_sidecars() {
    let dir = Path::new("/tmp/work");
    let a = working_dir_sidecar_for(dir, "s3://bucket/release-a/chr1.bgen");
    let b = working_dir_sidecar_for(dir, "s3://bucket/release-b/chr1.bgen");
    assert_ne!(a, b);
    assert!(a.ends_with(&format!("chr1.bgen.{SIDECAR_EXTENSION}")));
}

/// The name has to be the same on the next run, or the cache is written once and
/// never read.
#[test]
fn a_working_directory_sidecar_name_is_stable_across_calls() {
    let dir = Path::new("/tmp/work");
    assert_eq!(
        working_dir_sidecar_for(dir, "s3://bucket/a/chr1.bgen"),
        working_dir_sidecar_for(dir, "s3://bucket/a/chr1.bgen")
    );
}

/// Pinned to a literal because the digest names a cache file: if it changes,
/// every existing working-directory sidecar becomes unreachable rather than
/// stale, and the only symptom is a silent re-scan on every run.
#[test]
fn the_fnv1a_digest_is_pinned_to_a_literal() {
    // Both literals are canonical FNV-1a/64 (offset basis 0xcbf29ce484222325,
    // prime 0x100000001b3), computed independently of this implementation.
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(
        format!("{:016x}", fnv1a64(b"chr1.bgen")),
        "49c9154e44cd814f"
    );
}

/// The incremental hasher is the one-shot digest, however the input is split.
#[test]
fn the_incremental_fnv1a_digest_matches_the_one_shot_digest() {
    let mut hasher = Fnv1a64::new();
    hasher.write(b"chr1");
    hasher.write(b"");
    hasher.write(b".bgen");
    assert_eq!(hasher.finish(), fnv1a64(b"chr1.bgen"));
}

#[test]
fn the_caching_policies_say_which_directions_they_allow() {
    assert!(SidecarPolicy::Auto.reads() && SidecarPolicy::Auto.writes());
    assert!(SidecarPolicy::Write.reads() && SidecarPolicy::Write.writes());
    assert!(SidecarPolicy::ReadOnly.reads() && !SidecarPolicy::ReadOnly.writes());
    assert!(!SidecarPolicy::Off.reads() && !SidecarPolicy::Off.writes());
    assert_eq!(SidecarPolicy::default(), SidecarPolicy::Auto);
}

#[test]
fn a_sidecar_round_trips_through_storage() {
    let storage = InMemoryStorageBackend::new();
    let payload = Payload {
        fingerprint: fingerprint("abc"),
        anchors: vec![10, 20, 30],
    };
    store_sidecar(&payload, &storage, "mem://x.roaridx").expect("must store");

    let loaded: Option<Payload> =
        load_sidecar(&storage, "mem://x.roaridx").expect("a fresh sidecar must load");
    assert_eq!(loaded, Some(payload));
}

/// A sidecar is a cache. Every reason not to trust one resolves to "rebuild it",
/// never to a failed run.
#[test]
fn an_absent_sidecar_is_a_cache_miss_not_an_error() {
    let storage = InMemoryStorageBackend::new();
    let loaded: Option<Payload> =
        load_sidecar(&storage, "mem://absent.roaridx").expect("absence must not fail the run");
    assert!(loaded.is_none());
}

#[test]
fn a_corrupt_sidecar_is_ignored_rather_than_fatal() {
    let storage = InMemoryStorageBackend::new();
    storage
        .write_file("mem://bad.roaridx", b"{ not json".to_vec())
        .unwrap();
    let loaded: Option<Payload> =
        load_sidecar(&storage, "mem://bad.roaridx").expect("corruption must not fail the run");
    assert!(loaded.is_none());
}

/// The case a filename cannot catch: a sidecar moved or renamed onto a path
/// another format would look at. The anchor fields have compatible JSON types,
/// so without the tag serde accepts it and the run seeks to arithmetically valid
/// offsets in the wrong places.
#[test]
fn a_fingerprint_from_another_format_does_not_compare_equal() {
    let mut other = fingerprint("abc");
    other.format_tag = "vcf".to_string();
    assert_ne!(fingerprint("abc"), other);
}

#[test]
fn a_fingerprint_from_another_decode_policy_does_not_compare_equal() {
    assert_ne!(fingerprint("abc"), fingerprint("def"));
}

#[test]
fn capturing_a_fingerprint_records_the_shard_size_and_the_callers_policy() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("shard.bgen");
    std::fs::write(&path, b"0123456789").unwrap();

    let handle = ShardHandle::local(&path).unwrap();
    let captured = SourceFingerprint::capture(&handle, "bgen", 3, "policy-digest".to_string())
        .expect("a local shard must fingerprint");

    assert_eq!(captured.size_bytes, 10);
    assert_eq!(captured.format_tag, "bgen");
    assert_eq!(captured.format_version, 3);
    assert_eq!(captured.policy, "policy-digest");
    assert!(
        captured
            .version_tag
            .as_deref()
            .is_some_and(|t| t.starts_with("mtime:")),
        "a local version tag is an mtime"
    );
}

/// A rewritten shard must invalidate its cache even when the new bytes happen to
/// be the same length.
#[test]
fn a_rewritten_shard_of_the_same_length_still_invalidates_its_sidecar() {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("shard.bgen");
    std::fs::write(&path, b"0123456789").unwrap();
    let handle = ShardHandle::local(&path).unwrap();
    let before = SourceFingerprint::capture(&handle, "bgen", 1, "p".to_string()).unwrap();

    std::thread::sleep(std::time::Duration::from_millis(10));
    std::fs::write(&path, b"9876543210").unwrap();
    let after = SourceFingerprint::capture(&handle, "bgen", 1, "p".to_string()).unwrap();

    assert_eq!(before.size_bytes, after.size_bytes);
    assert_ne!(
        before, after,
        "the mtime must distinguish a same-length rewrite"
    );
}

/// Written to a real filesystem rather than the in-memory backend because the
/// working-directory fallback exists for a read-only mount, and the path joining
/// is what that case gets wrong.
#[test]
fn a_working_directory_sidecar_round_trips_on_a_local_backend() {
    let dir = tempfile::TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let uri = working_dir_sidecar_for(dir.path(), "s3://bucket/a/chr1.bgen");

    let payload = Payload {
        fingerprint: fingerprint("abc"),
        anchors: vec![1],
    };
    store_sidecar(&payload, &storage, &uri).expect("must store");
    let loaded: Option<Payload> = load_sidecar(&storage, &uri).unwrap();
    assert_eq!(loaded, Some(payload));
}
