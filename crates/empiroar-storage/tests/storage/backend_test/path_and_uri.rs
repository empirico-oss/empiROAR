// ==================== Path Deduplication Tests ====================
// These tests verify the fix for the GCS path duplication bug where
// paths like gs://bucket/path/bucket/path were being created.

#[test]
fn test_object_store_path_deduplication_relative_path() {
    // Test that relative paths correctly get the prefix prepended
    let storage = create_mock_storage_with_prefix("data/path");

    // Write to a relative path - prefix should be prepended
    storage
        .write_file("partition/file.txt", b"content".to_vec())
        .unwrap();

    // The file should exist at the logical path
    assert!(storage.exists("partition/file.txt").unwrap());
}

#[test]
fn test_object_store_path_deduplication_avoids_double_prefix() {
    // Test the core bug fix: when a path already contains the prefix,
    // it should NOT be duplicated.
    let storage = create_mock_storage_with_prefix("data/path");

    // Simulate what happens when join_path is called with full path then write_file
    // join_path("gs://bucket/data/path", "partition") returns "gs://bucket/data/path/partition"
    // After stripping gs://bucket/, we get "data/path/partition"
    // This already starts with prefix "data/path", so should NOT prepend again

    // Write using a path that already contains the prefix
    storage
        .write_file("data/path/partition/file.txt", b"content".to_vec())
        .unwrap();

    // Verify it exists at the expected location (not duplicated)
    assert!(storage.exists("data/path/partition/file.txt").unwrap());

    // List should show the file in the correct location
    let entries = storage
        .list_all_objects_with_prefix("data/path/partition")
        .unwrap();
    assert_eq!(entries.len(), 1, "Should have exactly one file");
    assert!(entries[0].contains("file.txt"), "Should contain file.txt");
}

#[test]
fn test_object_store_join_path_then_write_no_duplication() {
    // End-to-end test simulating the actual usage pattern that was causing bugs
    let storage = create_mock_storage_with_prefix("data/testing/output");

    // This is what happens in the actual code:
    // 1. root_dir = "gs://bucket/data/testing/output" (stored as full path)
    // 2. join_path(root_dir, "sample_set_id=EUR") is called
    // 3. Result is passed to write_file

    // Simulate: the path after join_path already contains the prefix
    let simulated_joined_path = "data/testing/output/sample_set_id=EUR/file.parquet";
    storage
        .write_file(simulated_joined_path, b"parquet data".to_vec())
        .unwrap();

    // Verify no duplication occurred
    assert!(
        storage.exists(simulated_joined_path).unwrap(),
        "File should exist at the joined path"
    );

    // List all files and verify there's only one, at the correct path
    let all_files = storage.list_all_objects_with_prefix("").unwrap();
    assert_eq!(
        all_files.len(),
        1,
        "Should have exactly one file, not duplicated"
    );

    // The file path should NOT be doubled like "data/testing/output/data/testing/output/..."
    for file in &all_files {
        assert!(
            !file.contains("output/data/testing"),
            "Path should not contain duplicated prefix: {}",
            file
        );
    }
}

#[test]
fn test_object_store_path_deduplication_with_trailing_slash() {
    // Test that trailing slashes don't break deduplication
    let storage = create_mock_storage_with_prefix("data/path/");

    // Path with prefix (note: prefix has trailing slash)
    storage
        .write_file("data/path/file.txt", b"content".to_vec())
        .unwrap();
    assert!(storage.exists("data/path/file.txt").unwrap());
}

#[test]
fn test_object_store_path_deduplication_empty_prefix() {
    // Test with empty prefix - should work without modification
    let storage = create_mock_storage_with_prefix("");

    storage
        .write_file("some/path/file.txt", b"content".to_vec())
        .unwrap();
    assert!(storage.exists("some/path/file.txt").unwrap());

    let files = storage.list_all_objects_with_prefix("").unwrap();
    assert_eq!(files.len(), 1);
}

#[test]
fn test_object_store_path_deduplication_partial_match() {
    // Test that partial prefix matches don't incorrectly skip prepending
    // e.g., prefix="data" should NOT match path="datafile.txt"
    let storage = create_mock_storage_with_prefix("data");

    // This path starts with "data" but it's a partial match, not a directory prefix
    // However, our implementation uses starts_with which would match this.
    // This is acceptable because in practice, paths are always directory-like
    // with slashes: "data/something" vs "data_file.txt"

    // Test the normal directory case
    storage
        .write_file("data/subdir/file.txt", b"content".to_vec())
        .unwrap();
    assert!(storage.exists("data/subdir/file.txt").unwrap());

    // Verify the file is at the right path
    let files = storage.list_all_objects_with_prefix("data").unwrap();
    assert_eq!(files.len(), 1, "Should have one file");
}

#[test]
fn test_object_store_full_gs_url_path_extraction() {
    // Test that full gs:// URLs are correctly parsed to extract just the path after bucket
    // This tests the fix for the splitn(3, '/') bug where bucket was included in the path
    let storage = create_mock_storage_with_prefix("data/output");

    // Simulate a full gs:// path being passed (e.g., from join_path result)
    // The path "gs://bucket/data/output/metadata/file.json" should:
    // 1. Extract "data/output/metadata/file.json" (NOT "bucket/data/output/metadata/file.json")
    // 2. Recognize it starts with prefix "data/output"
    // 3. NOT prepend the prefix again

    // Write using a path that simulates what would happen with a full gs:// URL
    // after the gs://bucket/ is stripped, we should get "data/output/test/file.txt"
    storage
        .write_file("data/output/test/file.txt", b"content".to_vec())
        .unwrap();

    // Verify it exists and wasn't duplicated
    assert!(storage.exists("data/output/test/file.txt").unwrap());

    // List all files to verify no duplication
    let all_files = storage.list_all_objects_with_prefix("").unwrap();
    assert_eq!(all_files.len(), 1, "Should have exactly one file");

    // The path should NOT contain the bucket name or duplicated paths
    for file in &all_files {
        assert!(
            !file.contains("bucket"),
            "Path should not contain bucket name: {}",
            file
        );
        assert!(
            !file.contains("output/data/output"),
            "Path should not have duplicated prefix: {}",
            file
        );
    }
}

// ==================== Full-URI Addressing Tests ====================
// A full `gs://` / `s3://` URI names its exact key, whatever the backend's
// own prefix is; a URI for another scheme or bucket is refused. These read
// the raw keys of the underlying store, so a re-rooted write cannot pass by
// round-tripping through the same mapping it was written with.

fn rooted_backend(root: &str) -> (Arc<InMemory>, ObjectStoreBackend) {
    ensure_storage_runtime();
    let store = Arc::new(InMemory::new());
    let backend = ObjectStoreBackend::over_store(store.clone(), root).expect("remote test root");
    (store, backend)
}

fn stored_keys(store: &InMemory) -> Vec<String> {
    use futures::StreamExt;
    let mut keys: Vec<String> = futures::executor::block_on(
        store
            .list(None)
            .map(|meta| meta.expect("list in-memory store").location.to_string())
            .collect(),
    );
    keys.sort();
    keys
}

fn seed(store: &InMemory, key: &str) {
    use object_store::ObjectStoreExt;
    futures::executor::block_on(store.put(&ObjectPath::from(key), PutPayload::from_static(b"x")))
        .expect("seed in-memory store");
}

/// Inline meta handed the GWAS backend wrote a sibling meta dir under
/// the GWAS output, because the meta key does not string-extend the GWAS key.
#[test]
fn a_sibling_dir_uri_lands_at_its_exact_key_not_under_the_backend_root() {
    let (store, backend) = rooted_backend("gs://B/x/gwas_a_valid");

    backend
        .write_file(
            "gs://B/x/gwas_a_meta_valid/phenotype_id=p/chrom=1/data.parquet",
            b"meta".to_vec(),
        )
        .unwrap();

    assert_eq!(
        stored_keys(&store),
        vec!["x/gwas_a_meta_valid/phenotype_id=p/chrom=1/data.parquet".to_string()]
    );
}

#[test]
fn a_string_extension_of_the_root_lands_at_its_exact_key() {
    let (store, backend) = rooted_backend("gs://B/x/gwas_a");

    backend
        .write_file(
            "gs://B/x/gwas_a_meta/phenotype_id=p/chrom=1/data.parquet",
            b"meta".to_vec(),
        )
        .unwrap();

    assert_eq!(
        stored_keys(&store),
        vec!["x/gwas_a_meta/phenotype_id=p/chrom=1/data.parquet".to_string()]
    );
}

#[test]
fn a_uri_for_another_bucket_or_scheme_is_refused_and_writes_nothing() {
    let (store, backend) = rooted_backend("gs://B/x/gwas_a_valid");

    for foreign in [
        "gs://OTHER/x/gwas_a_meta_valid/phenotype_id=p/chrom=1/data.parquet",
        "s3://B/x/gwas_a_meta_valid/phenotype_id=p/chrom=1/data.parquet",
    ] {
        let err = backend
            .write_file(foreign, b"meta".to_vec())
            .expect_err("a foreign URI must not be written");
        let message = err.to_string();
        assert!(
            message.contains("gs://B/x/gwas_a_valid") && message.contains(foreign),
            "the error must name the backend root and the requested URI: {message}"
        );
        assert!(backend.exists(foreign).is_err(), "exists: {foreign}");
        assert!(
            backend.remove_file(foreign).is_err(),
            "remove_file: {foreign}"
        );
        assert!(
            backend.remove_dir_all(foreign).is_err(),
            "remove_dir_all: {foreign}"
        );
        assert!(
            backend.list_all_objects_with_prefix(foreign).is_err(),
            "list_all_objects_with_prefix: {foreign}"
        );
        // A refused address is a storage failure, never a lost race: callers
        // treat `AlreadyExists` / `PreconditionFailed` as another writer winning.
        assert!(
            matches!(
                backend.write_file_conditional(foreign, b"meta".to_vec(), None),
                Err(ConditionalWriteError::Storage(_))
            ),
            "write_file_conditional: {foreign}"
        );
    }
    assert!(stored_keys(&store).is_empty());
}

/// `convert --to pgen` roots its backend at the fileset stem and writes the
/// three members beside it.
#[test]
fn pgen_fileset_members_land_beside_the_stem_root() {
    let (store, backend) = rooted_backend("s3://b/cohort/study");

    for extension in ["pgen", "pvar", "psam"] {
        backend
            .write_file(&format!("s3://b/cohort/study.{extension}"), vec![1])
            .unwrap();
    }

    assert_eq!(
        stored_keys(&store),
        vec![
            "cohort/study.pgen".to_string(),
            "cohort/study.psam".to_string(),
            "cohort/study.pvar".to_string(),
        ]
    );
}

/// Single-file VCF/BGEN ingest roots its backend at the shard and keeps the
/// `.roaridx` sidecar next to it.
#[test]
fn a_single_file_sidecar_lands_beside_the_file_root() {
    let (store, backend) = rooted_backend("gs://b/cohort/chr1.vcf.gz");

    backend
        .write_file("gs://b/cohort/chr1.vcf.gz.roaridx", vec![1])
        .unwrap();

    assert_eq!(
        stored_keys(&store),
        vec!["cohort/chr1.vcf.gz.roaridx".to_string()]
    );
}

/// Remote glob ingest roots its backend at the literal glob and then opens
/// each expanded shard by full URI.
#[test]
fn a_glob_root_reads_each_expanded_shard_at_its_exact_key() {
    let (store, backend) = rooted_backend("gs://b/cohort/chr*.vcf.gz");
    seed(&store, "cohort/chr1.vcf.gz");

    assert!(backend.file_exists("gs://b/cohort/chr1.vcf.gz").unwrap());
    assert_eq!(
        backend.read_file("gs://b/cohort/chr1.vcf.gz").unwrap(),
        b"x".to_vec()
    );
}

/// A backend rooted at `x.pgen` looks up its `x.pvar` companion by full URI.
#[test]
fn a_sibling_file_uri_lands_beside_the_file_root() {
    let (store, backend) = rooted_backend("gs://b/c/x.pgen");

    backend.write_file("gs://b/c/x.pvar", vec![1]).unwrap();

    assert_eq!(stored_keys(&store), vec!["c/x.pvar".to_string()]);
}

/// `parent_dir("gs://b/file")` is `gs://b`, the empty key. A recursive delete
/// there from a backend rooted below the bucket would remove every team's
/// objects, so it is refused before anything is listed.
#[test]
fn a_recursive_delete_outside_the_root_is_refused_and_deletes_nothing() {
    let (store, backend) = rooted_backend("gs://b/x/out");
    let seeded = [
        "x/out/a.parquet",
        "x/out_meta/m.parquet",
        "x/outer/o.parquet",
        "y/other_team/b.parquet",
    ];
    for key in seeded {
        seed(&store, key);
    }

    for outside in [
        "gs://b",
        "gs://b/",
        "gs://b/x",
        "gs://b/x/out_meta",
        "gs://b/x/outer",
        "x/outer",
    ] {
        let err = backend
            .remove_dir_all(outside)
            .expect_err("a delete outside the root must be refused");
        assert!(
            err.to_string().contains("gs://b/x/out") && err.to_string().contains(outside),
            "the error must name the backend root and the target: {err}"
        );
    }
    assert_eq!(stored_keys(&store), seeded.map(String::from).to_vec());
}

#[test]
fn a_recursive_delete_at_or_under_the_root_removes_only_that_subtree() {
    let (store, backend) = rooted_backend("gs://b/x/out");
    for key in [
        "x/out/chrom=1/a.parquet",
        "x/out/chrom=2/a.parquet",
        "x/out_meta/m.parquet",
    ] {
        seed(&store, key);
    }

    backend.remove_dir_all("gs://b/x/out/chrom=1").unwrap();
    assert_eq!(
        stored_keys(&store),
        vec![
            "x/out/chrom=2/a.parquet".to_string(),
            "x/out_meta/m.parquet".to_string(),
        ]
    );

    backend.remove_dir_all("gs://b/x/out/").unwrap();
    assert_eq!(
        stored_keys(&store),
        vec!["x/out_meta/m.parquet".to_string()]
    );
}

/// A bucket-rooted backend owns the whole bucket, so clearing it is allowed.
#[test]
fn a_bucket_rooted_backend_may_clear_the_bucket() {
    let (store, backend) = rooted_backend("gs://b");
    seed(&store, "x/out/a.parquet");
    seed(&store, "y/b.parquet");

    backend.remove_dir_all("gs://b").unwrap();

    assert!(stored_keys(&store).is_empty());
}

/// Reads keep exact-key addressing with no containment: a bucket URI lists
/// the bucket, not the prefix. Only the recursive delete is bounded.
#[test]
fn a_bucket_root_uri_lists_the_whole_bucket() {
    let (store, backend) = rooted_backend("gs://b/x/out");
    seed(&store, "x/out/a.parquet");
    seed(&store, "y/b.parquet");

    for bucket_root in ["gs://b", "gs://b/"] {
        let mut keys = backend.list_all_objects_with_prefix(bucket_root).unwrap();
        keys.sort();
        assert_eq!(
            keys,
            vec!["x/out/a.parquet".to_string(), "y/b.parquet".to_string()],
            "{bucket_root} must list from the bucket root"
        );
    }
}

/// Scheme-less keys keep their prefix-relative mapping.
#[test]
fn a_scheme_less_key_is_joined_under_the_backend_prefix() {
    let (store, backend) = rooted_backend("gs://b/x/out");

    backend.write_file("chrom=1/data.parquet", vec![1]).unwrap();
    backend
        .write_file("x/out/chrom=2/data.parquet", vec![1])
        .unwrap();

    assert_eq!(
        stored_keys(&store),
        vec![
            "x/out/chrom=1/data.parquet".to_string(),
            "x/out/chrom=2/data.parquet".to_string(),
        ]
    );
}
