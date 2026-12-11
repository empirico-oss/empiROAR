// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
/// Build a single-chromosome dataset whose row-group size is fixed at
/// `rows_per_batch`, with a distinct carrier per variant so decoded
/// genotype content is verifiable. Returns (tempdir, repo, ordered ids).
fn build_fixed_rowgroup_dataset(
    n_variants: usize,
    rows_per_batch: usize,
) -> (TempDir, ParquetGenotypeRepository, Vec<String>) {
    let variants = carrier_variants("chr1", n_variants);
    let (tmp, repo) = build_carrier_dataset(&variants, rows_per_batch);
    (tmp, repo, variants.into_iter().map(|(id, _)| id).collect())
}

/// `n` `(id, het carrier)` variants on `chrom`. Carriers are distinct per
/// variant (S[i % 8]) so a decoded genotype's content is checkable against
/// its id, not just its presence.
fn carrier_variants(chrom: &str, n: usize) -> Vec<(String, u32)> {
    (0..n)
        .map(|i| {
            (
                format!("{chrom}:{}:A:G", 1000 + i as u32 * 10),
                (i % 8) as u32,
            )
        })
        .collect()
}

/// Dataset holding exactly `variants`, in row groups of `rows_per_batch`.
fn build_carrier_dataset(
    variants: &[(String, u32)],
    rows_per_batch: usize,
) -> (TempDir, ParquetGenotypeRepository) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..8).map(|i| format!("S{:02}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = variants
        .iter()
        .map(|(id, carrier)| {
            let mut g = ETXRoaringGenotype::new(id.clone());
            g.hets.add(*carrier);
            g
        })
        .collect();
    let batches_per_file = variants.len().div_ceil(rows_per_batch).max(1);
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("row-filter boundary regression")
        .rows_per_batch(rows_per_batch)
        .batches_per_file(batches_per_file)
        .threads(1)
        .build()
        .expect("build fixed-rowgroup dataset");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    (tmp, repo)
}

/// The RowFilter + partial-segment interaction is the risky path: a row
/// group split across a block boundary has the filter suppressed and falls
/// back to a `start_offset`/`variant_count` post-decode slice.
///
/// The correctness contract the decode must honor is:
///   1. The decoded set is EXACTLY the allowlist — an allowlist variant is
///      never dropped, and no unlisted variant ever leaks, whatever the
///      block / row-group sizes.
///   2. Full segments enforce the allowlist via the RowFilter pushdown;
///      partial segments enforce it after slicing (`select_rows`). Either way
///      only allowlist rows survive.
///   3. Re-applying the allowlist downstream (as decode_qc_pack_block does)
///      is therefore idempotent, and the result carries the right count and
///      the right per-variant genotype content.
///   4. That result is identical to the full-decode (`pruning_hint`) baseline
///      filtered to the allowlist, for every block/row-group size combo —
///      including sizes that force a partial segment at every boundary.
///
/// If the slice math or the guard were wrong, a boundary case here would
/// drop or duplicate rows, or leak content from the wrong variant.
#[test]
fn row_filter_and_partial_segments_return_exact_variants_across_block_sizes() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    // 25 variants in 5-variant row groups (5 groups). Carriers are unique
    // per variant so we can verify content, not just id membership.
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(25, 5);
    let carrier_of = |id: &str| -> u32 {
        let idx = ids.iter().position(|x| x == id).expect("known id");
        (idx % 8) as u32
    };

    // Sparse allowlist spanning multiple row groups, including the first
    // and last variant of a group (offset 0 and the group's tail) and
    // variants that straddle where block cuts will fall.
    let allow: Vec<String> = [0usize, 4, 5, 12, 13, 19, 24]
        .iter()
        .map(|&i| ids[i].clone())
        .collect();
    let allow_set: HashSet<String> = allow.iter().cloned().collect();
    let strict = VariantSelectionPlan::new(None, Vec::new(), Some(allow.clone()));
    let audit = strict.pruning_hint();

    // Block sizes: 5 and 25 are multiples of the 5-row group (all segments
    // full -> pushdown ON everywhere); 3, 4, 7 are non-multiples that cut
    // groups mid-way (partial segments -> pushdown suppressed, post-slice
    // filter enforces the allowlist instead).
    for &block_size in &[3usize, 4, 5, 7, 10, 25, 100] {
        let strict_blocks = repo
            .plan_blocks(&BlockPlanRequest::new(block_size).with_selection_plan(&strict))
            .expect("strict plan");
        let audit_blocks = repo
            .plan_blocks(&BlockPlanRequest::new(block_size).with_selection_plan(&audit))
            .expect("audit plan");

        // Full block variant count must equal the sum of segment slices
        // regardless of how groups were cut (guards the slice math).
        for block in &strict_blocks {
            let seg_sum: usize = block.row_groups.iter().map(|s| s.variant_count).sum();
            assert_eq!(
                block.total_variants, seg_sum,
                "block {block_size}: total_variants must equal summed segment counts"
            );
        }

        let decode = |blocks: &[BlockMetadata]| -> Vec<ETXRoaringGenotype> {
            let mut all = Vec::new();
            for b in blocks {
                all.extend(
                    ParquetGenotypeRepository::process_block_from_metadata(b)
                        .expect("decode block"),
                );
            }
            all
        };

        // Strict decode: EXACTLY the allowlist (full segments filtered by
        // pushdown, partial segments filtered after slicing). Never drops an
        // allowlist member; never leaks a non-allowlist row.
        let strict_decoded = decode(&strict_blocks);
        let strict_raw: HashSet<String> = strict_decoded
            .iter()
            .map(|g| g.variant_id.clone())
            .collect();
        assert_eq!(
            strict_raw, allow_set,
            "block {block_size}: strict decode must be exactly the allowlist"
        );
        for want in &allow_set {
            assert!(
                strict_raw.contains(want),
                "block {block_size}: strict decode dropped allowlist variant {want}"
            );
        }
        // No duplicated rows: each decoded id appears once.
        assert_eq!(
            strict_raw.len(),
            strict_decoded.len(),
            "block {block_size}: strict decode duplicated a row"
        );
        // Every decoded row carries its own correct genotype content.
        for g in &strict_decoded {
            assert!(
                g.hets.contains(carrier_of(&g.variant_id)),
                "block {block_size}: variant {} decoded with wrong genotype content",
                g.variant_id
            );
        }

        // After the caller's allowlist filter, strict is EXACTLY the
        // allowlist with the right count.
        let strict_filtered: HashSet<String> = strict_raw
            .iter()
            .filter(|id| allow_set.contains(*id))
            .cloned()
            .collect();
        assert_eq!(
            strict_filtered, allow_set,
            "block {block_size}: strict + allowlist filter must be exactly the allowlist"
        );
        let strict_filtered_count = strict_decoded
            .iter()
            .filter(|g| allow_set.contains(&g.variant_id))
            .count();
        assert_eq!(
            strict_filtered_count,
            allow.len(),
            "block {block_size}: strict + filter count must equal the allowlist size"
        );

        // Audit (full-decode) then the same filter must agree exactly.
        let audit_filtered: HashSet<String> = decode(&audit_blocks)
            .iter()
            .map(|g| g.variant_id.clone())
            .filter(|id| allow_set.contains(id))
            .collect();
        assert_eq!(
            strict_filtered, audit_filtered,
            "block {block_size}: strict and full-decode paths must match after filtering"
        );

        // Identity path applies the same guard; after filtering it must
        // return exactly the allowlist with correct chrom/pos.
        let mut ident_filtered = HashSet::new();
        for b in &strict_blocks {
            let idents = ParquetGenotypeRepository::process_block_identities_from_metadata(
                b,
                IdentityColumns::Locus,
            )
            .expect("decode identities");
            for (id, identity) in idents {
                assert_eq!(identity.chrom, "chr1", "block {block_size}: identity chrom");
                let idx = ids.iter().position(|x| *x == id).expect("known id");
                assert_eq!(
                    identity.position as usize,
                    1000 + idx * 10,
                    "block {block_size}: identity pos for {id}"
                );
                if allow_set.contains(&id) {
                    ident_filtered.insert(id);
                }
            }
        }
        assert_eq!(
            ident_filtered, allow_set,
            "block {block_size}: identity path + filter must be exactly the allowlist"
        );
    }
}

/// A row group larger than the block size is *always* read as partial
/// slices, so the RowFilter pushdown is suppressed there — the low-benefit
/// case. The decoder must still enforce the allowlist after slicing:
/// concatenating the partial slices yields exactly the allowlist, once
/// each, with no drops, no dupes, and no unlisted variant from the group.
#[test]
fn row_group_larger_than_block_decodes_allowlist_exactly() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    // One 30-variant row group, decoded with a 4-variant block size: the
    // single group is sliced into partial segments.
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(30, 30);
    let allow: Vec<String> = [0usize, 3, 4, 7, 15, 28, 29]
        .iter()
        .map(|&i| ids[i].clone())
        .collect();
    let allow_set: HashSet<String> = allow.iter().cloned().collect();
    let strict = VariantSelectionPlan::new(None, Vec::new(), Some(allow.clone()));

    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(4).with_selection_plan(&strict))
        .expect("plan");
    // Every segment is partial (a slice of the one 30-var group).
    let has_partial = blocks.iter().any(|b| {
        b.row_groups
            .iter()
            .any(|s| s.start_offset != 0 || s.variant_count != s.metadata.estimated_variant_count)
    });
    assert!(
        has_partial,
        "expected partial segments for an oversized group"
    );

    let mut decoded = Vec::new();
    for b in &blocks {
        decoded.extend(ParquetGenotypeRepository::process_block_from_metadata(b).expect("decode"));
    }
    // The partial slices, filtered by the allowlist during decode, must
    // reconstruct exactly the allowlist once each — no unlisted rows leak
    // from the cut group, and no allowlist member is dropped or duplicated.
    let all_ids: Vec<String> = decoded.iter().map(|g| g.variant_id.clone()).collect();
    let all_set: HashSet<String> = all_ids.iter().cloned().collect();
    assert_eq!(
        all_ids.len(),
        allow.len(),
        "partial-segment decode must yield exactly the allowlist, once each"
    );
    assert_eq!(
        all_set, allow_set,
        "oversized-group partial decode must be exactly the allowlist"
    );
}

/// A block that mixes a full row group (pushdown ON) with a partial segment
/// of another group (pushdown OFF, post-slice filter ON) must not let the two
/// paths interfere: each contributes exactly its allowlist members and nothing
/// else, verified via the exact decoded variant set.
#[test]
fn mixed_full_and_partial_segments_in_one_block_are_correct() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    // 10 variants in 5-var groups (2 groups). Block size 7 -> block 0 =
    // [full group 0 (5)] + [partial group 1 (2)], block 1 = [group 1 tail (3)].
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(10, 5);
    // One allowlist hit in the full group, one in the partial head, one in
    // the partial tail.
    let allow: Vec<String> = [1usize, 6, 9].iter().map(|&i| ids[i].clone()).collect();
    let allow_set: HashSet<String> = allow.iter().cloned().collect();
    let strict = VariantSelectionPlan::new(None, Vec::new(), Some(allow.clone()));

    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(7).with_selection_plan(&strict))
        .expect("plan");
    // Confirm the intended shape: at least one full and one partial segment.
    let mut saw_full = false;
    let mut saw_partial = false;
    for b in &blocks {
        for s in &b.row_groups {
            if s.start_offset == 0 && s.variant_count == s.metadata.estimated_variant_count {
                saw_full = true;
            } else {
                saw_partial = true;
            }
        }
    }
    assert!(
        saw_full && saw_partial,
        "block size 7 should mix full+partial segments"
    );

    let mut decoded = Vec::new();
    for b in &blocks {
        decoded.extend(ParquetGenotypeRepository::process_block_from_metadata(b).expect("decode"));
    }

    let decoded_set: HashSet<String> = decoded.iter().map(|g| g.variant_id.clone()).collect();
    // Group 0 is filtered by pushdown to its 1 allowlist match; group 1's two
    // partial segments are filtered after slicing to their 2 allowlist
    // matches. The decoded set is therefore exactly the allowlist — no
    // unlisted row from either the full or the partial segments.
    for want in &allow_set {
        assert!(
            decoded_set.contains(want),
            "mixed block dropped allowlist variant {want}"
        );
    }
    assert_eq!(
        decoded_set.len(),
        decoded.len(),
        "mixed block must not duplicate rows"
    );
    assert_eq!(
        decoded_set, allow_set,
        "mixed block must decode exactly the allowlist"
    );
    // Neither the full nor the partial segments may leak a non-allowlist
    // variant: group 0's four non-allowlist rows are dropped by the pushdown,
    // and group 1's three non-allowlist rows are dropped after slicing.
    let group0_nonallow = [&ids[0], &ids[2], &ids[3], &ids[4]];
    for id in group0_nonallow {
        assert!(
            !decoded_set.contains(id),
            "full-segment pushdown should have dropped group-0 non-allowlist variant {id}"
        );
    }
    let group1_nonallow = [&ids[5], &ids[7], &ids[8]];
    for id in group1_nonallow {
        assert!(
            !decoded_set.contains(id),
            "partial-segment post-slice filter should have dropped non-allowlist variant {id}"
        );
    }
}

/// Every decode path must enforce the variant-id set on partial,
/// uncounted segments, so a block size that cuts a row group cannot leak an
/// unlisted variant. The three paths — genotype (`process_block_from_metadata`),
/// identity (`process_block_identities_from_metadata`), and metadata-preserving
/// batch (`process_block_genotype_batch`) — are checked together so none can
/// diverge.
#[test]
fn all_decode_paths_enforce_selection_on_cut_row_groups() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    // Eight variants in two row groups of four; select only the first (v0),
    // which lives at offset 0 of row group 0.
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(8, 4);
    let selected = ids[0].clone();
    let plan = VariantSelectionPlan::new(None, Vec::new(), Some(vec![selected.clone()]));

    // Block sizes 1, 2, 3 all cut row group 0 (its size is 4), forcing the
    // selected variant into a partial, uncounted segment.
    for block_size in [1usize, 2, 3] {
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(block_size).with_selection_plan(&plan))
            .expect("plan");

        // At least one segment holding the selection must be partial, or the
        // test would not exercise the post-slice filter.
        let saw_partial = blocks.iter().any(|b| {
            b.row_groups.iter().any(|s| {
                s.start_offset != 0 || s.variant_count != s.metadata.estimated_variant_count
            })
        });
        assert!(
            saw_partial,
            "block_size={block_size}: expected a partial segment"
        );

        let mut geno_ids = Vec::new();
        let mut ident_ids = Vec::new();
        let mut batch_ids = Vec::new();
        for b in &blocks {
            for g in ParquetGenotypeRepository::process_block_from_metadata(b).expect("geno") {
                geno_ids.push(g.variant_id);
            }
            for (id, _) in ParquetGenotypeRepository::process_block_identities_from_metadata(
                b,
                IdentityColumns::Locus,
            )
            .expect("ident")
            {
                ident_ids.push(id);
            }
            for row in ParquetGenotypeRepository::process_block_genotype_batch(b)
                .expect("batch")
                .rows
            {
                batch_ids.push(row.metadata().id.clone());
            }
        }
        assert_eq!(
            geno_ids,
            vec![selected.clone()],
            "block_size={block_size}: genotype path leaked variants"
        );
        assert_eq!(
            ident_ids,
            vec![selected.clone()],
            "block_size={block_size}: identity path leaked variants"
        );
        assert_eq!(
            batch_ids,
            vec![selected.clone()],
            "block_size={block_size}: genotype-batch path leaked variants"
        );
    }
}

/// A selected variant in each half of one cut row group must both
/// survive, and nothing between them. v0 and v3 both live in row group 0 (rows
/// 0..4); block size 2 splits that group into [0,2) and [2,4), so the fix must
/// enforce the id set on each partial segment independently.
#[test]
fn selection_in_both_halves_of_a_cut_group_survives() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(8, 4);
    let allow = vec![ids[0].clone(), ids[3].clone()];
    let allow_set: HashSet<String> = allow.iter().cloned().collect();
    let plan = VariantSelectionPlan::new(None, Vec::new(), Some(allow.clone()));

    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(2).with_selection_plan(&plan))
        .expect("plan");
    let mut decoded = Vec::new();
    for b in &blocks {
        decoded.extend(ParquetGenotypeRepository::process_block_from_metadata(b).expect("decode"));
    }
    let decoded_set: HashSet<String> = decoded.iter().map(|g| g.variant_id.clone()).collect();
    assert_eq!(
        decoded.len(),
        2,
        "both halves' selections must survive, once each"
    );
    assert_eq!(decoded_set, allow_set, "must decode exactly the selection");
}

/// The block variant-count warning must not fire on the expected outcome of
/// an active allowlist RowFilter (decoded < planned), or it floods the log
/// with one line per block on every clumping run. It must still catch real
/// anomalies: a mismatch with no filter, or an impossible over-count.
#[test]
fn block_variant_count_anomaly_accounts_for_row_filter() {
    // No filter: exact match is fine, any difference is anomalous.
    assert!(!ParquetGenotypeRepository::block_variant_count_is_anomalous(4096, 4096, false));
    assert!(ParquetGenotypeRepository::block_variant_count_is_anomalous(
        1099, 4096, false
    ));
    assert!(ParquetGenotypeRepository::block_variant_count_is_anomalous(
        4097, 4096, false
    ));
    // Filter active: decoding fewer than planned is the whole point, so it
    // is NOT anomalous; only decoding MORE than planned is.
    assert!(!ParquetGenotypeRepository::block_variant_count_is_anomalous(1099, 4096, true));
    assert!(!ParquetGenotypeRepository::block_variant_count_is_anomalous(0, 4096, true));
    assert!(!ParquetGenotypeRepository::block_variant_count_is_anomalous(4096, 4096, true));
    assert!(ParquetGenotypeRepository::block_variant_count_is_anomalous(
        4097, 4096, true
    ));
}

#[test]
fn process_block_async_decode_is_safe_under_latency_and_outer_rayon() {
    use object_store::throttle::{ThrottleConfig, ThrottledStore};
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_large_dataset(8192);
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    let request = BlockPlanRequest::new(256);
    let mut blocks = repo.plan_blocks(&request).expect("plan blocks");
    assert!(
        blocks.len() > 4,
        "test needs many queued outer tasks to exercise work-stealing"
    );

    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut seen_files = std::collections::HashSet::<String>::new();
    for block in &blocks {
        for segment in &block.row_groups {
            let file_path = segment.metadata.file_path.clone();
            if seen_files.insert(file_path.clone()) {
                let bytes = std::fs::read(roar_dir.join(&file_path))
                    .expect("read local parquet fixture bytes");
                let object_path = ObjectPath::from(file_path);
                ensure_object_store_runtime()
                    .block_on(inner.put(&object_path, Bytes::from(bytes).into()))
                    .expect("populate in-memory object store");
            }
        }
    }

    // Throttle each read so the async I/O stays "in flight" long enough to
    // mimic GCS network latency. Instant stores (e.g. bare `InMemory`) close
    // the rayon work-stealing race window before it can open, which is why
    // the bare in-memory test cannot reproduce the nested-runtime panic.
    let throttle = ThrottleConfig {
        wait_get_per_call: std::time::Duration::from_millis(20),
        ..Default::default()
    };
    let slow: Arc<dyn ObjectStore> = Arc::new(ThrottledStore::new(inner, throttle));
    for block in &mut blocks {
        for segment in &mut block.row_groups {
            segment.metadata.store = Some(Arc::clone(&slow));
            segment.metadata.base_path = PathBuf::new();
        }
    }

    let decoded: Vec<Vec<ETXRoaringGenotype>> = blocks
        .par_iter()
        .map(|block| {
            ParquetGenotypeRepository::process_block_from_metadata(block)
                .expect("decode block from async object-store path")
        })
        .collect();

    let total: usize = decoded.iter().map(|block| block.len()).sum();
    assert_eq!(total, 8192, "all variants should decode successfully");
}

/// The concurrent remote footer planning must yield byte-identical block
/// layout to the sequential local path: same file order, chromosome, row
/// groups, and variant counts. This guards the `plan_blocks` refactor that
/// replaced the sequential per-file `block_on` footer reads with a
/// `buffer_unordered` batch reassembled into deterministic order.
#[test]
fn remote_concurrent_planning_matches_local_block_order() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    // Enough files/row groups that ordering is observable and the
    // concurrent completion order differs from submission order.
    let tmp = build_large_dataset(4096);
    let roar_dir = tmp.path().join("dataset.roar");

    let local = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("local repo open");
    let request = BlockPlanRequest::new(256);
    let local_blocks = local.plan_blocks(&request).expect("local plan blocks");
    assert!(
        local_blocks.len() > 4,
        "fixture must produce several blocks to make ordering meaningful"
    );

    // Populate an in-memory object store with the same parquet files, then
    // open a repo that reads footers through it (the remote branch).
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut seen = HashSet::<String>::new();
    for block in &local_blocks {
        for segment in &block.row_groups {
            let file_path = segment.metadata.file_path.clone();
            if seen.insert(file_path.clone()) {
                let bytes = std::fs::read(roar_dir.join(&file_path))
                    .expect("read local parquet fixture bytes");
                ensure_object_store_runtime()
                    .block_on(store.put(&ObjectPath::from(file_path), Bytes::from(bytes).into()))
                    .expect("populate in-memory object store");
            }
        }
    }

    let remote = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("remote repo open")
        .with_object_store_for_test(Arc::clone(&store));
    let remote_blocks = remote.plan_blocks(&request).expect("remote plan blocks");

    // Reduce each block to its order-defining shape and compare.
    let shape = |blocks: &[BlockMetadata]| -> Vec<(String, usize, Vec<(String, usize, usize)>)> {
        blocks
            .iter()
            .map(|b| {
                (
                    b.chromosome.clone(),
                    b.total_variants,
                    b.row_groups
                        .iter()
                        .map(|s| {
                            (
                                s.metadata.file_path.clone(),
                                s.metadata.row_group_index,
                                s.variant_count,
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect()
    };
    assert_eq!(
        shape(&remote_blocks),
        shape(&local_blocks),
        "concurrent remote planning must preserve the sequential local block order"
    );
}

