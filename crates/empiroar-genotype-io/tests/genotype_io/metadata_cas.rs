// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ---------------------------------------------------------------------------
// commit_metadata_incremental_cas
// ---------------------------------------------------------------------------

/// Build a mapping with an explicit row_count so entity-count derivation is
/// observable in the commit tests in this file.
fn cas_mapping(chrom: &str, part: u32, row_count: usize) -> parquet_utils::ChromosomeFileMapping {
    parquet_utils::ChromosomeFileMapping {
        chrom: chrom.to_string(),
        min_pos: 1,
        max_pos: 100,
        file_path: format!("chrom={chrom}/part-{part}.parquet"),
        row_count,
    }
}

fn cas_contribution(
    sample_ids: &[&str],
    mappings: Vec<parquet_utils::ChromosomeFileMapping>,
) -> parquet_utils::MetadataContribution {
    parquet_utils::MetadataContribution {
        sample_ids: sample_ids.iter().map(|s| s.to_string()).collect(),
        description: "cas".to_string(),
        new_file_mappings: mappings,
        duration_seconds: None,
        resource_profile: None,
        coding: parquet_utils::DatasetCodingMetadata::TIER_C,
    }
}

#[test]
fn cas_commit_first_writer_creates_metadata() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();

    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings.len(), 1);
    assert_eq!(md.total_entity_count, 10, "count derived from row_count");
    assert_eq!(md.total_sample_count, 2);
}

#[test]
fn cas_commit_two_writers_converge_to_union_with_summed_count() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();
    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr2", 0, 25)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();

    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    let chroms: Vec<_> = md.file_mappings.iter().map(|m| m.chrom.as_str()).collect();
    assert_eq!(chroms, vec!["chr1", "chr2"], "union, sorted");
    assert_eq!(md.total_entity_count, 35, "10 + 25 summed from mappings");
}

#[test]
fn cas_commit_is_idempotent_on_recommit_of_same_paths() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    let commit = || {
        parquet_utils::commit_metadata_incremental_cas(
            base,
            cas_contribution(&["s1"], vec![cas_mapping("chr1", 0, 42)]),
            WriteMode::AppendSkipExisting,
            &storage,
        )
        .unwrap();
    };
    commit();
    commit(); // crashed-then-rerun: same path must not double-count.

    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings.len(), 1, "dedup by file_path");
    assert_eq!(md.total_entity_count, 42, "no double count");
}

/// A re-committed path whose chromosome or range differs from the recorded
/// entry refuses the commit, naming which entry is stored and which is
/// new, and leaves the metadata as it was.
#[test]
fn cas_commit_rejects_a_recommitted_path_with_a_different_range() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";
    let commit = |mapping| {
        parquet_utils::commit_metadata_incremental_cas(
            base,
            cas_contribution(&["s1"], vec![mapping]),
            WriteMode::AppendSkipExisting,
            &storage,
        )
    };
    commit(cas_mapping("chr1", 0, 42)).unwrap();
    let mut moved = cas_mapping("chr1", 0, 42);
    moved.max_pos = 200;
    let err = commit(moved).expect_err("a conflicting repeat must fail the commit");
    let message = err.to_string();
    assert!(
        message.contains(
            "Refused to write metadata.json, which is unchanged: this write's entry for file \
             'chrom=chr1/part-0.parquet' (chr1 1-200) disagrees with the dataset's stored \
             entry (chr1 1-100)"
        ),
        "{message}"
    );
    assert!(!message.contains("remove the other"), "{message}");
    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings, vec![cas_mapping("chr1", 0, 42)]);
}

/// Re-committing a recorded path that has no row count fills it in, so the
/// derived total counts the file.
#[test]
fn cas_commit_fills_the_row_count_a_recorded_path_lacks() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";
    for row_count in [0, 42] {
        parquet_utils::commit_metadata_incremental_cas(
            base,
            cas_contribution(&["s1"], vec![cas_mapping("chr1", 0, row_count)]),
            WriteMode::AppendSkipExisting,
            &storage,
        )
        .unwrap();
    }
    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings, vec![cas_mapping("chr1", 0, 42)]);
    assert_eq!(md.total_entity_count, 42);
}

/// The incremental metadata write merges through the same policy: a
/// conflicting repeat of a recorded path refuses the write, naming the
/// stored and the new entry, and leaves the metadata as it was.
#[test]
fn incremental_write_rejects_a_recommitted_path_with_a_different_range() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";
    let write = |mapping| {
        parquet_utils::write_metadata_file_incremental_with_storage(
            base,
            vec!["s1".to_string()],
            42,
            "incremental",
            vec![mapping],
            WriteMode::AppendSkipExisting,
            None,
            None,
            parquet_utils::DatasetCodingMetadata::TIER_C,
            &storage,
        )
    };
    write(cas_mapping("chr1", 0, 42)).unwrap();
    let mut moved = cas_mapping("chr1", 0, 42);
    moved.chrom = "chr2".to_string();
    let message = write(moved).expect_err("a conflicting repeat").to_string();
    assert!(
        message.contains(
            "this write's entry for file 'chrom=chr1/part-0.parquet' (chr2 1-100) disagrees \
             with the dataset's stored entry (chr1 1-100)"
        ),
        "{message}"
    );
    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings, vec![cas_mapping("chr1", 0, 42)]);
}

#[test]
fn cas_commit_rejects_mismatched_sample_ids_on_append() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();

    // Different cohort -> loud failure, no mutation.
    let err = parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s3"], vec![cas_mapping("chr2", 0, 5)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(err.to_string().contains("sample_ids must be identical"));

    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings.len(), 1, "rejected commit left no trace");
}

#[test]
fn cas_commit_rejects_reordered_sample_ids_on_append() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();

    // Same members, different order: genotype columns are positional, so this
    // is a real inconsistency and must fail.
    let err = parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s2", "s1"], vec![cas_mapping("chr2", 0, 5)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
}

/// A current-format Tier-C base for exercising `merge_metadata_state` without storage.
fn base_metadata_with_sample_ids(sample_ids: &[&str]) -> parquet_utils::ParquetDatasetMetadata {
    parquet_utils::ParquetDatasetMetadata {
        total_sample_count: sample_ids.len(),
        total_entity_count: 0,
        sample_ids: sample_ids.iter().map(|s| s.to_string()).collect(),
        description: "base".to_string(),
        file_mappings: vec![cas_mapping("chr1", 0, 0)],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "test".to_string(),
        last_updated_utc: "test".to_string(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: Default::default(),
        hard_calls: None,
    }
}

/// The convert append paths deleted their early sample-order guard and now
/// rely solely on this pure-function comparison. Lock it directly: a
/// non-empty base with the same members in a *different* order (exactly what a
/// mis-permuted `--optimize-layout` append would produce) must fail loudly,
/// independent of the CAS storage plumbing exercised by the `cas_commit_*`
/// tests.
#[test]
fn merge_metadata_state_rejects_reordered_sample_ids_on_nonempty_base() {
    let base = base_metadata_with_sample_ids(&["s1", "s2"]);
    let contribution = cas_contribution(&["s2", "s1"], vec![cas_mapping("chr2", 0, 5)]);

    // `ParquetDatasetMetadata` is not `Debug`, so match rather than
    // `unwrap_err()` on the `Ok` variant.
    let err = match parquet_utils::merge_metadata_state(
        Some(&base),
        &contribution,
        WriteMode::AppendSkipExisting,
    ) {
        Ok(_) => panic!("reordered sample_ids on a non-empty base must be rejected"),
        Err(err) => err,
    };

    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("sample_ids must be identical"),
        "error must name the sample_ids invariant, got: {err}"
    );
}

/// Documents (and pins) the `is_empty()` escape hatch the guard depends on: a
/// base with no `sample_ids` carries no established cohort order, so the merge
/// adopts the contribution's order instead of rejecting it. If this bypass ever
/// widened to skip a *non-empty* base, the append guard removed from the
/// convert paths would silently accept mismatched-order appends — this test is
/// the tripwire for that regression.
#[test]
fn merge_metadata_state_adopts_contribution_order_when_base_has_no_sample_ids() {
    let base = base_metadata_with_sample_ids(&[]);
    let contribution = cas_contribution(&["s2", "s1"], vec![cas_mapping("chr2", 0, 5)]);

    let merged = parquet_utils::merge_metadata_state(
        Some(&base),
        &contribution,
        WriteMode::AppendSkipExisting,
    )
    .expect("empty base carries no order to conflict with");

    assert_eq!(
        merged.sample_ids,
        vec!["s2".to_string(), "s1".to_string()],
        "empty base must adopt the contribution's sample order"
    );
}

#[test]
fn merge_metadata_state_rejects_nonuniform_coding_on_append() {
    use empiroar_core::genetic_entity_type::GeneticEntityType;
    use parquet_utils::DatasetCodingMetadata;

    let base = base_metadata_with_sample_ids(&["s1"]);
    let cases = [
        (
            "minor_allele_encoded",
            DatasetCodingMetadata::new(false, true, None),
        ),
        (
            "genetic_entity_type",
            DatasetCodingMetadata {
                genetic_entity_type: GeneticEntityType::GeneBurden,
                ..DatasetCodingMetadata::TIER_C
            },
        ),
        (
            "reference_used",
            DatasetCodingMetadata::new(true, false, None),
        ),
    ];

    for (field, coding) in cases {
        let contribution = parquet_utils::MetadataContribution {
            coding,
            ..cas_contribution(&["s1"], vec![cas_mapping("chr2", 0, 5)])
        };
        let err = match parquet_utils::merge_metadata_state(
            Some(&base),
            &contribution,
            WriteMode::AppendSkipExisting,
        ) {
            Ok(_) => panic!("append must reject a mismatch in {field}"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{field}: {err}");
        assert!(err.to_string().contains(field), "{field}: {err}");
    }
}

#[test]
fn merge_metadata_state_allows_matching_minor_allele_encoding() {
    let mut base = base_metadata_with_sample_ids(&["s1"]);
    base.minor_allele_encoded = true;
    let contribution = parquet_utils::MetadataContribution {
        coding: parquet_utils::DatasetCodingMetadata::new(false, true, None),
        ..cas_contribution(&["s1"], vec![cas_mapping("chr2", 0, 5)])
    };

    let merged = parquet_utils::merge_metadata_state(
        Some(&base),
        &contribution,
        WriteMode::AppendSkipExisting,
    )
    .expect("append with the same minor-allele encoding should succeed");
    assert!(merged.minor_allele_encoded);
}

#[test]
fn cas_commit_leaves_metadata_unchanged_on_rejected_coding_append() {
    use empiroar_core::genetic_entity_type::GeneticEntityType;
    use empiroar_storage::StorageBackend;

    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";
    let metadata_path = storage.join_path(base, "metadata.json");

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();
    let before = storage.read_file(&metadata_path).unwrap();

    let mut contribution = cas_contribution(&["s1"], vec![cas_mapping("chr2", 0, 5)]);
    contribution.coding = parquet_utils::DatasetCodingMetadata {
        genetic_entity_type: GeneticEntityType::GeneBurden,
        ..parquet_utils::DatasetCodingMetadata::TIER_C
    };
    let err = parquet_utils::commit_metadata_incremental_cas(
        base,
        contribution,
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    assert!(
        err.to_string().contains("genetic_entity_type"),
        "error should mention entity type: {err}"
    );

    assert_eq!(
        storage.read_file(&metadata_path).unwrap(),
        before,
        "rejected commit must leave metadata.json byte-for-byte unchanged"
    );
}

#[test]
fn cas_commit_overwrite_replaces_prior_state() {
    let storage = InMemoryStorageBackend::new();
    let base = "gs://bucket/dataset";

    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["s1", "s2"], vec![cas_mapping("chr1", 0, 10)]),
        WriteMode::AppendSkipExisting,
        &storage,
    )
    .unwrap();

    // Overwrite with a fresh cohort and mappings clears the old state entirely.
    parquet_utils::commit_metadata_incremental_cas(
        base,
        cas_contribution(&["x1"], vec![cas_mapping("chr9", 0, 3)]),
        WriteMode::Overwrite,
        &storage,
    )
    .unwrap();

    let md = parquet_utils::read_existing_metadata_with_storage(base, &storage)
        .unwrap()
        .unwrap();
    assert_eq!(md.file_mappings.len(), 1);
    assert_eq!(md.file_mappings[0].chrom, "chr9");
    assert_eq!(md.total_entity_count, 3);
    assert_eq!(md.sample_ids, vec!["x1".to_string()]);
}

#[test]
fn cas_commit_many_concurrent_disjoint_writers_all_land() {
    use std::sync::Arc;

    let storage = Arc::new(InMemoryStorageBackend::new());
    let base = "gs://bucket/dataset";
    let writer_count = 12;

    let handles: Vec<_> = (0..writer_count)
        .map(|i| {
            let storage = Arc::clone(&storage);
            std::thread::spawn(move || {
                let chrom = format!("chr{i}");
                parquet_utils::commit_metadata_incremental_cas(
                    base,
                    cas_contribution(&["s1", "s2"], vec![cas_mapping(&chrom, 0, i + 1)]),
                    WriteMode::AppendSkipExisting,
                    storage.as_ref(),
                )
                .unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let md = parquet_utils::read_existing_metadata_with_storage(base, storage.as_ref())
        .unwrap()
        .unwrap();
    assert_eq!(
        md.file_mappings.len(),
        writer_count,
        "every disjoint writer must land exactly one mapping"
    );
    // Sum of row_counts 1..=writer_count.
    let expected: usize = (1..=writer_count).sum();
    assert_eq!(md.total_entity_count, expected);
}

// ---------------------------------------------------------------------------
// claim_chromosome (shared claim marker)
// ---------------------------------------------------------------------------

#[test]
fn claim_marker_rejects_second_writer_with_clear_error() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let first = ClaimOwner::new("run:writer-a");
    let second = ClaimOwner::new("run:writer-b");

    // First writer claims chr7 successfully.
    parquet_utils::claim_chromosome(base, "chr7", &first, &storage)
        .expect("first claim on chr7 must succeed");

    // A *different* writer on the same chromosome must be rejected with the
    // operator-facing message the mode table promises, and the message must
    // name the holder so the operator knows who to look at.
    let err = parquet_utils::claim_chromosome(base, "chr7", &second, &storage)
        .expect_err("second claim on chr7 by another owner must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("chr7") && msg.contains("already being written by another process"),
        "error must name the chromosome and the concurrent-writer cause, got: {msg}"
    );
    assert!(
        msg.contains("run:writer-a"),
        "error must name the claim holder, got: {msg}"
    );

    // A disjoint chromosome is unaffected by chr7's claim.
    parquet_utils::claim_chromosome(base, "chr8", &second, &storage)
        .expect("claiming a different chromosome must succeed");
}

/// The claim marker is persistent and never deleted on success, so before
/// owners were recorded a bulk run that died partway through could not be
/// re-run at all without hand-deleting markers. The same owner must be able to
/// re-enter its own claim; only a *different* owner is a collision (asserted by
/// `claim_marker_rejects_second_writer_with_clear_error`, which builds its
/// own chr7 marker).
#[test]
fn claim_marker_lets_the_same_owner_resume() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();
    let owner = ClaimOwner::new("run:resumable");

    parquet_utils::claim_chromosome(base, "chr9", &owner, &storage)
        .expect("first claim on chr9 must succeed");
    parquet_utils::claim_chromosome(base, "chr9", &owner, &storage)
        .expect("the same owner must be able to re-enter its own claim");

    // A fresh `ClaimOwner` built from the same token is the same owner: the
    // identity is the token, not the object.
    parquet_utils::claim_chromosome(base, "chr9", &ClaimOwner::new("run:resumable"), &storage)
        .expect("owner identity must be the token, not object identity");
}

/// A marker written by an older version is prose, not JSON, so no owner can be
/// read out of it. That must fail closed — treated as foreign — rather than
/// being mistaken for the current run's own claim.
#[test]
fn claim_marker_treats_an_unparseable_marker_as_foreign() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let base = tmp.path().to_str().expect("utf8 path");
    let storage = LocalStorageBackend::new();

    let chrom_dir = tmp.path().join("chrom=chr10");
    std::fs::create_dir_all(&chrom_dir).expect("create chrom dir");
    std::fs::write(
        chrom_dir.join(".claim"),
        b"claimed chr10 at 2024-01-01T00:00:00Z",
    )
    .expect("write legacy marker");

    let err =
        parquet_utils::claim_chromosome(base, "chr10", &ClaimOwner::new("run:current"), &storage)
            .expect_err("a legacy prose marker must not be claimable");
    assert!(
        err.to_string().contains("already being written"),
        "unparseable marker must fail closed, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Part-index accounting and encoder streaming (Phase 1 regressions)
// ---------------------------------------------------------------------------

/// A `VariantSource` that reports `total_variants` on one chromosome but yields
/// **no rows** for the windows whose start offset is in `empty_starts`.
///
/// This is not a contrived shape: any row-dropping source (a filtered PLINK
/// triplet, or a format whose row count is only an upper bound) can empty an
/// interior window while the windows on either side of it still produce files.
struct HolePunchedSource {
    chrom: String,
    total_variants: usize,
    empty_starts: Vec<usize>,
}

impl VariantSource for HolePunchedSource {
    fn generate_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
        schema: Arc<Schema>,
    ) -> std::io::Result<RecordBatch> {
        let rows = if self.empty_starts.contains(&start) {
            0
        } else {
            count.min(self.total_variants.saturating_sub(start))
        };
        Ok(build_minimal_batch(schema, chrom, start, rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec![self.chrom.clone()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == self.chrom {
            self.total_variants
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        vec!["s1".to_string()]
    }
}

/// A batch matching the canonical genotypes schema with `rows` rows, positions
/// offset by `start` so every window occupies a distinct position range.
fn build_minimal_batch(schema: Arc<Schema>, chrom: &str, start: usize, rows: usize) -> RecordBatch {
    use arrow::array::{BinaryBuilder, StringBuilder, UInt32Builder};

    let mut chrom_b = StringBuilder::new();
    let mut pos_b = UInt32Builder::new();
    let mut id_b = StringBuilder::new();
    let mut ref_b = StringBuilder::new();
    let mut alt_b = StringBuilder::new();
    let mut geno_b = BinaryBuilder::new();

    let serializer = PortableGenotypeSerializer;
    for i in 0..rows {
        let pos = 1_000 + (start + i) as u32;
        chrom_b.append_value(chrom);
        pos_b.append_value(pos);
        id_b.append_value(format!("{}:{}:A:T", chrom, pos));
        ref_b.append_value("A");
        alt_b.append_value("T");
        let genotype = genetic_utils::ETXRoaringGenotype::from_bitmaps(
            format!("{}:{}:A:T", chrom, pos),
            Bitmap::new(),
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        geno_b.append_value(serializer.serialize(&genotype).unwrap());
    }

    // The `info` struct column is nullable end to end, so an all-null column of
    // the right type is a valid batch — this test is about part-index
    // accounting, not about info contents.
    let mut flag_b = arrow::array::BooleanBuilder::new();
    let mut flip_b = arrow::array::BooleanBuilder::new();
    for _ in 0..rows {
        flag_b.append_value(false);
        flip_b.append_value(false);
    }

    let infos =
        vec![empiroar_genotype_io::parquet_utils::variant_info::RoarVariantInfo::empty(); rows];
    let info_array = empiroar_genotype_io::parquet_utils::variant_info::build_info_array(&infos);

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(chrom_b.finish()),
            Arc::new(pos_b.finish()),
            Arc::new(id_b.finish()),
            Arc::new(ref_b.finish()),
            Arc::new(alt_b.finish()),
            Arc::new(flag_b.finish()),
            Arc::new(flip_b.finish()),
            info_array,
            Arc::new(geno_b.finish()),
        ],
    )
    .expect("build minimal batch")
}
