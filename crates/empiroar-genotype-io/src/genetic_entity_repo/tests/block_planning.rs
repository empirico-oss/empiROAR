// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
/// Synthetic row-group metadata for block-formation tests. Only the fields
/// block formation reads are meaningful; the rest are inert placeholders.
fn planning_row_group(
    chromosome: &str,
    row_group_index: usize,
    variant_count: usize,
) -> RowGroupMetadataWithPosition {
    let base = 1_000_000 * (row_group_index as u32 + 1);
    RowGroupMetadataWithPosition {
        file_path: format!("chrom={chromosome}/part-0.parquet"),
        row_group_index,
        cached_sample_filter: None,
        decode_scope: None,
        estimated_variant_count: variant_count,
        stored_row_count: variant_count,
        chromosome: chromosome.to_string(),
        min_position: base,
        max_position: base + variant_count as u32,
        store: None,
        base_path: PathBuf::new(),
        row_filter_ids: None,
        parquet_metadata: None,
    }
}

/// A scoped decode equals a full decode with the out-of-scope containers
/// removed. The GWAS kernels intersect their own mask after this decode.
#[test]
fn scoped_block_decode_matches_full_decode_on_the_kept_samples() {
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    let temp = tempfile::tempdir().unwrap();
    let base_path = temp.path().to_path_buf();
    let serializer = PortableGenotypeSerializer;
    let n_samples = crate::container_scope::CONTAINER_WIDTH * 3;
    let mut genotypes = Vec::new();
    for variant in 0..4u32 {
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        for sample in (0..n_samples).step_by(17) {
            if (sample + variant) % 2 == 0 {
                hets.add(sample);
            } else {
                encoded_homs.add(sample);
            }
        }
        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 1000 + variant),
            hets,
            encoded_homs,
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        ));
    }
    let schema = arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("chrom", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("pos", arrow::datatypes::DataType::UInt32, false),
        arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("ref", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("alt", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("genotypes", arrow::datatypes::DataType::Binary, false),
    ]);
    let rel_file = "chrom=chr1/part-0.parquet";
    std::fs::create_dir_all(base_path.join("chrom=chr1")).unwrap();
    let file = std::fs::File::create(base_path.join(rel_file)).unwrap();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(file, std::sync::Arc::new(schema.clone()), None)
            .unwrap();
    for g in &genotypes {
        let parts: Vec<&str> = g.variant_id.split(':').collect();
        let mut chrom_b = arrow::array::StringBuilder::new();
        chrom_b.append_value(parts[0]);
        let mut pos_b = arrow::array::UInt32Builder::new();
        pos_b.append_value(parts[1].parse::<u32>().unwrap());
        let mut id_b = arrow::array::StringBuilder::new();
        id_b.append_value(&g.variant_id);
        let mut ref_b = arrow::array::StringBuilder::new();
        ref_b.append_value(parts[2]);
        let mut alt_b = arrow::array::StringBuilder::new();
        alt_b.append_value(parts[3]);
        let mut geno_b = arrow::array::BinaryBuilder::new();
        geno_b.append_value(serializer.serialize(g).unwrap());
        writer
            .write(
                &arrow::record_batch::RecordBatch::try_new(
                    std::sync::Arc::new(schema.clone()),
                    vec![
                        std::sync::Arc::new(chrom_b.finish()),
                        std::sync::Arc::new(pos_b.finish()),
                        std::sync::Arc::new(id_b.finish()),
                        std::sync::Arc::new(ref_b.finish()),
                        std::sync::Arc::new(alt_b.finish()),
                        std::sync::Arc::new(geno_b.finish()),
                    ],
                )
                .unwrap(),
            )
            .unwrap();
    }
    writer.close().unwrap();

    let keep = Bitmap::from_range(0..crate::container_scope::CONTAINER_WIDTH);
    let scope = crate::container_scope::ContainerScope::from_samples(&keep, n_samples);
    assert!(!scope.is_full());
    let block_for = |scope: Option<crate::container_scope::ContainerScope>| BlockMetadata {
        row_groups: vec![RowGroupWithOffset {
            metadata: RowGroupMetadataWithPosition {
                file_path: rel_file.to_string(),
                row_group_index: 0,
                cached_sample_filter: None,
                decode_scope: scope,
                estimated_variant_count: genotypes.len(),
                stored_row_count: genotypes.len(),
                chromosome: "chr1".to_string(),
                min_position: 1000,
                max_position: 1003,
                store: None,
                base_path: base_path.clone(),
                row_filter_ids: None,
                parquet_metadata: None,
            },
            start_offset: 0,
            variant_count: genotypes.len(),
        }],
        block_index: 0,
        total_variants: genotypes.len(),
        global_start_snp: 0,
        global_end_snp: genotypes.len(),
        chromosome: "chr1".to_string(),
    };
    let full = ParquetGenotypeRepository::process_block_from_metadata(&block_for(None)).unwrap();
    let scoped =
        ParquetGenotypeRepository::process_block_from_metadata(&block_for(Some(scope))).unwrap();
    assert_eq!(full.len(), scoped.len());
    for (full_row, scoped_row) in full.iter().zip(&scoped) {
        let mut expected = full_row.hets.clone();
        expected &= &keep;
        assert_eq!(scoped_row.hets, expected);
        let mut expected_homs = full_row.encoded_homs.clone();
        expected_homs &= &keep;
        assert_eq!(scoped_row.encoded_homs, expected_homs);
        // An index outside the scope is absent, not painted as a call.
        // A universe complement of this row would paint it; the GWAS
        // runner does not scope a dataset that takes that complement.
        let outside = crate::container_scope::CONTAINER_WIDTH + 1;
        assert!(!scoped_row.hets.contains(outside));
        assert!(!scoped_row.encoded_homs.contains(outside));
        assert!(!scoped_row.missings.contains(outside));
    }
}

/// Production-faithful planning shape: 1000-variant row groups (the ROAR
/// panel's writer setting) against a 4096-variant target block.
fn production_shape_row_groups() -> Vec<RowGroupMetadataWithPosition> {
    let mut row_groups: Vec<_> = (0..6)
        .map(|i| planning_row_group("chr1", i, 1000))
        .collect();
    row_groups.extend((0..5).map(|i| planning_row_group("chr2", i, 1000)));
    row_groups
}

/// One file-map entry per file of `row_groups`, spanning its row groups.
fn planning_files(row_groups: &[RowGroupMetadataWithPosition]) -> Vec<ChromosomeFileMapping> {
    let mut files: Vec<ChromosomeFileMapping> = Vec::new();
    for row_group in row_groups {
        match files
            .iter_mut()
            .find(|file| file.file_path == row_group.file_path)
        {
            Some(file) => {
                file.min_pos = file.min_pos.min(row_group.min_position);
                file.max_pos = file.max_pos.max(row_group.max_position);
            }
            None => files.push(ChromosomeFileMapping {
                chrom: row_group.chromosome.clone(),
                min_pos: row_group.min_position,
                max_pos: row_group.max_position,
                file_path: row_group.file_path.clone(),
                row_count: 0,
            }),
        }
    }
    files
}

const PLANNING_BLOCK_SIZE: usize = 4096;
const PLANNING_TOTAL_VARIANTS: usize = 11 * 1000;

/// `true` iff this segment covers its row group whole. This is the exact
/// predicate `process_block_oriented_from_metadata` gates the id `RowFilter`
/// on: a partial segment is served by post-decode `start_offset` /
/// `variant_count` slicing, and a filter that removes rows would invalidate
/// that arithmetic, so pushdown is dropped for partial segments.
fn segment_keeps_row_filter(segment: &RowGroupWithOffset) -> bool {
    segment.start_offset == 0 && segment.variant_count == segment.metadata.estimated_variant_count
}

/// An aligned plan must never emit a partial row-group segment, because a
/// partial segment silently loses the id `RowFilter` and decodes every
/// genotype payload the row group holds. On the production shape (1000-row
/// row groups, 4096-variant blocks) the unaligned planner split ~40% of
/// touched row groups, which measured as 42x more genotype bytes
/// deserialised than the working set actually needed.
#[test]
fn row_group_aligned_plan_emits_only_full_row_group_segments() {
    let blocks = ParquetGenotypeRepository::form_blocks_from_row_groups(
        production_shape_row_groups(),
        &planning_files(&production_shape_row_groups()),
        NonZeroUsize::new(PLANNING_BLOCK_SIZE).unwrap(),
        true,
    )
    .expect("aligned block formation succeeds");

    let segments: Vec<&RowGroupWithOffset> =
        blocks.iter().flat_map(|b| b.row_groups.iter()).collect();

    let partial: Vec<_> = segments
        .iter()
        .filter(|s| !segment_keeps_row_filter(s))
        .map(|s| {
            (
                s.metadata.row_group_index,
                s.start_offset,
                s.variant_count,
                s.metadata.estimated_variant_count,
            )
        })
        .collect();
    assert!(
        partial.is_empty(),
        "aligned planning must emit only whole-row-group segments so the id RowFilter is \
             pushed down; these (rg, offset, take, of) segments would drop it: {partial:?}"
    );

    // Exactly one segment per row group: whole, and read only once.
    let mut occurrences: HashMap<(String, usize), usize> = HashMap::new();
    for segment in &segments {
        *occurrences
            .entry((
                segment.metadata.file_path.clone(),
                segment.metadata.row_group_index,
            ))
            .or_default() += 1;
    }
    assert_eq!(
        occurrences.len(),
        11,
        "every planned row group must appear in the aligned plan"
    );
    assert!(
        occurrences.values().all(|&count| count == 1),
        "aligned planning must not read any row group twice: {occurrences:?}"
    );

    // Alignment changes block boundaries, never coverage.
    let total: usize = blocks.iter().map(|b| b.total_variants).sum();
    assert_eq!(
        total, PLANNING_TOTAL_VARIANTS,
        "aligned planning must cover every variant exactly once"
    );
    for block in &blocks {
        assert!(
            block
                .row_groups
                .iter()
                .all(|s| s.metadata.chromosome == block.chromosome),
            "a block must not mix chromosomes"
        );
        assert_eq!(
            block.total_variants,
            block
                .row_groups
                .iter()
                .map(|s| s.variant_count)
                .sum::<usize>(),
            "block total must equal the sum of its segments"
        );
    }
}

/// The unaligned planner is the shared path for wgr / gwas / variant-ops /
/// agg-burdens, which need exact fixed-size blocks and slice partial row
/// groups to get them. Alignment is opt-in precisely so those callers keep
/// this behaviour; this test fails if the default ever flips.
#[test]
fn unaligned_plan_still_splits_row_groups_at_block_boundaries() {
    let blocks = ParquetGenotypeRepository::form_blocks_from_row_groups(
        production_shape_row_groups(),
        &planning_files(&production_shape_row_groups()),
        NonZeroUsize::new(PLANNING_BLOCK_SIZE).unwrap(),
        false,
    )
    .expect("unaligned block formation succeeds");

    let segments: Vec<&RowGroupWithOffset> =
        blocks.iter().flat_map(|b| b.row_groups.iter()).collect();

    assert!(
        segments.iter().any(|s| !segment_keeps_row_filter(s)),
        "unaligned planning must still split row groups at block boundaries"
    );

    // A split row group is visited by two blocks — the wasted-decode source.
    let mut occurrences: HashMap<(String, usize), usize> = HashMap::new();
    for segment in &segments {
        *occurrences
            .entry((
                segment.metadata.file_path.clone(),
                segment.metadata.row_group_index,
            ))
            .or_default() += 1;
    }
    assert!(
        occurrences.values().any(|&count| count > 1),
        "a row group straddling a block boundary must appear in both blocks"
    );

    // Every block except each chromosome's last is exactly the target size.
    for (index, block) in blocks.iter().enumerate() {
        let is_chromosome_tail = blocks
            .get(index + 1)
            .is_none_or(|next| next.chromosome != block.chromosome);
        if !is_chromosome_tail {
            assert_eq!(
                block.total_variants, PLANNING_BLOCK_SIZE,
                "unaligned interior blocks must hit the target block size exactly"
            );
        }
    }

    let total: usize = blocks.iter().map(|b| b.total_variants).sum();
    assert_eq!(
        total, PLANNING_TOTAL_VARIANTS,
        "unaligned planning must also cover every variant exactly once"
    );
}

/// Both modes must plan the same set of variants; they differ only in where
/// block boundaries land, and therefore in how much the reader can skip.
#[test]
fn alignment_changes_boundaries_not_coverage() {
    let coverage = |aligned: bool| -> Vec<(String, usize, usize)> {
        let blocks = ParquetGenotypeRepository::form_blocks_from_row_groups(
            production_shape_row_groups(),
            &planning_files(&production_shape_row_groups()),
            NonZeroUsize::new(PLANNING_BLOCK_SIZE).unwrap(),
            aligned,
        )
        .expect("block formation succeeds");
        let mut rows: Vec<(String, usize, usize)> = blocks
            .iter()
            .flat_map(|b| b.row_groups.iter())
            .map(|s| {
                (
                    s.metadata.file_path.clone(),
                    s.metadata.row_group_index,
                    s.variant_count,
                )
            })
            .fold(HashMap::new(), |mut acc, (file, rg, count)| {
                *acc.entry((file, rg)).or_insert(0usize) += count;
                acc
            })
            .into_iter()
            .map(|((file, rg), count)| (file, rg, count))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(
        coverage(true),
        coverage(false),
        "aligned and unaligned plans must read the same variants from the same row groups"
    );
}

fn every_third(variants: &[(String, u32)]) -> Vec<(String, u32)> {
    variants.iter().step_by(3).cloned().collect()
}

fn id_plan(variants: &[(String, u32)]) -> VariantSelectionPlan {
    let ids = variants.iter().map(|(id, _)| id.clone()).collect();
    VariantSelectionPlan::new(None, Vec::new(), Some(ids))
}

fn selected_request(block_size: usize, plan: &VariantSelectionPlan) -> BlockPlanRequest<'_> {
    BlockPlanRequest::new(block_size)
        .with_selection_plan(plan)
        .count_selected_variants(true)
}

fn block_sizes(blocks: &[BlockMetadata]) -> Vec<usize> {
    blocks.iter().map(|b| b.total_variants).collect()
}

/// Decoded `(id, het carriers)` per block, in block order.
fn decoded_blocks(blocks: &[BlockMetadata]) -> Vec<Vec<(String, Vec<u32>)>> {
    blocks
        .iter()
        .map(|b| {
            ParquetGenotypeRepository::process_block_from_metadata(b)
                .expect("decode block")
                .into_iter()
                .map(|g| (g.variant_id.clone(), g.hets.to_vec()))
                .collect()
        })
        .collect()
}

/// With `count_selected_variants`, a scattered allowlist must plan the
/// blocks a dataset physically reduced to the kept variants plans, and every
/// decode path must return exactly those variants per block. Counting stored
/// rows instead yields 12 blocks of 1-2 survivors here, which changes the
/// number of per-block Level 0 models WGR fits.
#[test]
fn counting_selected_variants_matches_physically_reduced_dataset() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 48);
    let kept = every_third(&variants);
    let (_full_tmp, full) = build_carrier_dataset(&variants, 8);
    let (_reduced_tmp, reduced) = build_carrier_dataset(&kept, 8);
    let plan = id_plan(&kept);

    let reduced_blocks = reduced
        .plan_blocks(&BlockPlanRequest::new(4))
        .expect("reduced plan");
    let stored_row_blocks = full
        .plan_blocks(&BlockPlanRequest::new(4).with_selection_plan(&plan))
        .expect("stored-row plan");
    let blocks = full
        .plan_blocks(&selected_request(4, &plan))
        .expect("selected-variant plan");

    assert_eq!(block_sizes(&reduced_blocks), vec![4, 4, 4, 4]);
    assert_eq!(stored_row_blocks.len(), 12);
    assert_eq!(block_sizes(&blocks), block_sizes(&reduced_blocks));
    let snp_ranges = |blocks: &[BlockMetadata]| -> Vec<(usize, usize)> {
        blocks
            .iter()
            .map(|b| (b.global_start_snp, b.global_end_snp))
            .collect()
    };
    assert_eq!(snp_ranges(&blocks), snp_ranges(&reduced_blocks));

    let segments: Vec<&RowGroupWithOffset> =
        blocks.iter().flat_map(|b| b.row_groups.iter()).collect();
    assert!(
        segments.iter().any(|s| !s.covers_whole_row_group()),
        "fixture must produce partial segments to exercise selected-row slicing"
    );
    assert!(segments
        .iter()
        .all(|s| s.decode_id_filter().is_some() && !s.decode_may_drop_rows()));

    let expected = decoded_blocks(&reduced_blocks);
    assert_eq!(decoded_blocks(&blocks), expected, "oriented decode");
    for (block, want) in blocks.iter().zip(&expected) {
        let want_ids: Vec<String> = want.iter().map(|(id, _)| id.clone()).collect();
        let batch_ids: Vec<String> = ParquetGenotypeRepository::process_block_genotype_batch(block)
            .expect("genotype batch decode")
            .rows
            .into_iter()
            .map(|row| row.into_parts().2.variant_id)
            .collect();
        assert_eq!(
            batch_ids, want_ids,
            "genotype-batch decode, block {}",
            block.block_index
        );

        let mut identity_ids: Vec<String> =
            ParquetGenotypeRepository::process_block_identities_from_metadata(
                block,
                IdentityColumns::Locus,
            )
            .expect("identity decode")
            .into_keys()
            .collect();
        identity_ids.sort();
        let mut sorted_want = want_ids;
        sorted_want.sort();
        assert_eq!(
            identity_ids, sorted_want,
            "identity decode, block {}",
            block.block_index
        );
    }
}

#[test]
fn counting_selected_variants_remote_matches_local() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 48);
    let plan = id_plan(&every_third(&variants));
    let (tmp, local) = build_carrier_dataset(&variants, 8);
    let roar_dir = tmp.path().join("dataset.roar");
    let local_blocks = local
        .plan_blocks(&selected_request(4, &plan))
        .expect("local plan");

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file_paths: HashSet<String> = local_blocks
        .iter()
        .flat_map(|b| b.row_groups.iter())
        .map(|s| s.metadata.file_path.clone())
        .collect();
    for file_path in file_paths {
        let bytes = std::fs::read(roar_dir.join(&file_path)).expect("read fixture parquet");
        ensure_object_store_runtime()
            .block_on(store.put(&ObjectPath::from(file_path), Bytes::from(bytes).into()))
            .expect("populate in-memory object store");
    }
    let remote = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("remote repo open")
        .with_object_store_for_test(store);
    let remote_blocks = remote
        .plan_blocks(&selected_request(4, &plan))
        .expect("remote plan");

    assert_eq!(block_sizes(&remote_blocks), vec![4, 4, 4, 4]);
    assert_eq!(
        decoded_blocks(&remote_blocks),
        decoded_blocks(&local_blocks)
    );
}

/// Row-group statistics cannot prune a row group whose positions match the
/// allowlist while its alleles do not; the selected-variant count must.
#[test]
fn counting_selected_variants_skips_row_groups_without_survivors() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 24);
    let mut kept: Vec<(String, u32)> = [0usize, 3, 6, 17, 20, 23]
        .iter()
        .map(|&i| variants[i].clone())
        .collect();
    // Row group 1 holds `chr1:1100:A:G`; only its position matches.
    kept.push(("chr1:1100:A:T".to_string(), 0));
    let (_tmp, repo) = build_carrier_dataset(&variants, 8);
    let plan = id_plan(&kept);
    let planned_row_groups = |blocks: &[BlockMetadata]| -> HashSet<usize> {
        blocks
            .iter()
            .flat_map(|b| b.row_groups.iter())
            .map(|s| s.metadata.row_group_index)
            .collect()
    };

    let stored_row_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(4).with_selection_plan(&plan))
        .expect("stored-row plan");
    assert!(planned_row_groups(&stored_row_blocks).contains(&1));

    let blocks = repo
        .plan_blocks(&selected_request(4, &plan))
        .expect("selected-variant plan");
    assert_eq!(planned_row_groups(&blocks), HashSet::from([0, 2]));
    assert_eq!(block_sizes(&blocks), vec![4, 2]);
    let decoded: Vec<String> = decoded_blocks(&blocks)
        .into_iter()
        .flatten()
        .map(|(id, _)| id)
        .collect();
    let want: Vec<String> = kept[..6].iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(decoded, want);
}

#[test]
fn counting_selected_variants_flushes_at_chromosome_boundaries() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let mut variants = carrier_variants("chr1", 30);
    variants.extend(carrier_variants("chr2", 30));
    let kept = every_third(&variants);
    let (_full_tmp, full) = build_carrier_dataset(&variants, 8);
    let (_reduced_tmp, reduced) = build_carrier_dataset(&kept, 8);
    let plan = id_plan(&kept);

    let reduced_blocks = reduced
        .plan_blocks(&BlockPlanRequest::new(4))
        .expect("reduced plan");
    let blocks = full
        .plan_blocks(&selected_request(4, &plan))
        .expect("selected-variant plan");

    assert_eq!(block_sizes(&blocks), vec![4, 4, 2, 4, 4, 2]);
    assert_eq!(block_sizes(&blocks), block_sizes(&reduced_blocks));
    let chromosomes: Vec<&str> = blocks.iter().map(|b| b.chromosome.as_str()).collect();
    assert_eq!(
        chromosomes,
        ["chr1", "chr1", "chr1", "chr2", "chr2", "chr2"]
    );
    assert_eq!(decoded_blocks(&blocks), decoded_blocks(&reduced_blocks));
}

#[test]
fn counting_selected_variants_without_id_set_plans_like_stored_rows() {
    type Shape = Vec<(String, usize, usize, Vec<(usize, usize, usize, bool)>)>;
    let (_tmp, repo, _ids) = build_fixed_rowgroup_dataset(48, 8);
    let interval_plan = VariantSelectionPlan::new(
        None,
        vec![RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 1100,
            end_pos: 1300,
        }],
        None,
    );
    for plan in [None, Some(&interval_plan)] {
        let shape = |count_selected: bool| -> Shape {
            let request = BlockPlanRequest::new(5)
                .with_selection_plan_opt(plan)
                .count_selected_variants(count_selected);
            repo.plan_blocks(&request)
                .expect("plan")
                .iter()
                .map(|b| {
                    let segments = b
                        .row_groups
                        .iter()
                        .map(|s| {
                            (
                                s.metadata.row_group_index,
                                s.start_offset,
                                s.variant_count,
                                s.metadata.row_filter_ids.is_some(),
                            )
                        })
                        .collect();
                    (
                        b.chromosome.clone(),
                        b.total_variants,
                        b.global_start_snp,
                        segments,
                    )
                })
                .collect()
        };
        assert_eq!(shape(true), shape(false));
    }
}

/// Alignment composes with selected-variant counting: whole row groups,
/// sized in selected variants, with `block_size` as a lower bound.
#[test]
fn counting_selected_variants_with_alignment_takes_whole_row_groups() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 48);
    let kept = every_third(&variants);
    let (_tmp, repo) = build_carrier_dataset(&variants, 8);
    let plan = id_plan(&kept);

    let blocks = repo
        .plan_blocks(&selected_request(4, &plan).row_group_aligned(true))
        .expect("aligned selected-variant plan");

    // Selected variants per row group are [3, 3, 2, 3, 3, 2].
    assert_eq!(block_sizes(&blocks), vec![6, 5, 5]);
    assert!(blocks
        .iter()
        .flat_map(|b| b.row_groups.iter())
        .all(RowGroupWithOffset::covers_whole_row_group));
    // Selected counting rewrites the planned count. The stored footer count
    // stays the opened-row denominator, so a later rejection tally cannot
    // treat the selected count as the rows the row group held.
    let stored: Vec<usize> = blocks
        .iter()
        .flat_map(|block| block.row_groups.iter())
        .map(|segment| segment.metadata.stored_row_count)
        .collect();
    assert!(
        stored.iter().all(|count| *count == 8),
        "footer count stays 8 after selected counting, got {stored:?}"
    );
    assert!(blocks
        .iter()
        .flat_map(|block| block.row_groups.iter())
        .all(
            |segment| segment.opened_stored_rows() == segment.metadata.stored_row_count
                && segment.metadata.estimated_variant_count < segment.metadata.stored_row_count
        ));
    let decoded: Vec<String> = decoded_blocks(&blocks)
        .into_iter()
        .flatten()
        .map(|(id, _)| id)
        .collect();
    let want: Vec<String> = kept.into_iter().map(|(id, _)| id).collect();
    assert_eq!(decoded, want);
}

/// `plan_blocks` stores the plan's allowlist set by `Arc` clone. A later
/// chromosome-scoped plan must not allocate another id set.
#[test]
fn plan_blocks_shares_allowlist_arc_with_the_row_filter() {
    use empiroar_identity::variant_source::SampleSetBinding;
    use empiroar_identity::variant_utils::{Allowlist, SampleSetAllowlists};
    use std::io::Write;

    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 8);
    let (_tmp, repo) = build_carrier_dataset(&variants, 8);
    let mut file = tempfile::NamedTempFile::new().expect("temp allowlist");
    writeln!(file, "{}", variants[0].0).expect("write id");
    writeln!(file, "{}", variants[1].0).expect("write id");
    let path = file.path().to_str().expect("utf8 path");
    let allowlist: Allowlist = SampleSetAllowlists::new(&[], &[], None)
        .load(path, &SampleSetBinding::Cohort, "--variant-list")
        .expect("load allowlist")
        .ids;
    let plan = VariantSelectionPlan::with_allowlist(None, Vec::new(), allowlist.clone());
    assert!(plan.variant_id_set().is_none());
    assert!(allowlist.ptr_eq(plan.allowlist().expect("plan stores allowlist")));

    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(8).with_selection_plan(&plan))
        .expect("plan blocks");
    let filter = blocks
        .iter()
        .flat_map(|block| block.row_groups.iter())
        .find_map(|segment| segment.metadata.row_filter_ids.as_ref())
        .expect("planned row group carries the id filter");
    assert!(
        std::sync::Arc::ptr_eq(allowlist.set(), &filter.ids),
        "row filter must hold the plan allowlist Arc, not a copied set"
    );
    assert!(std::sync::Arc::ptr_eq(
        plan.allowlist().expect("allowlist").set(),
        &filter.ids
    ));
}

#[test]
fn cancelled_local_planning_does_not_poll_between_footers() {
    run_isolated_child("cancelled_local_planning_child");
}

#[test]
#[ignore = "runs through an isolated parent test"]
fn cancelled_local_planning_child() {
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");

    let _reset = CheckpointTestGuard::configured(TestCheckpoint::LocalFooterCompleted, 1);
    assert_cancelled(repo.plan_blocks(&BlockPlanRequest::new(2)));
    assert_eq!(
        checkpoint_testing::count(TestCheckpoint::LocalFooterStarted),
        2
    );
    assert_eq!(
        checkpoint_testing::count(TestCheckpoint::LocalFooterCompleted),
        1
    );
}

#[test]
fn cancelled_remote_planning_stops_at_footer_metadata_loop_boundary() {
    run_isolated_child("cancelled_remote_planning_child");
}

#[test]
#[ignore = "runs through an isolated parent test"]
fn cancelled_remote_planning_child() {
    let total_files = REMOTE_FOOTER_CONCURRENCY + 4;
    let tmp = build_many_file_dataset(total_files);
    let roar_dir = tmp.path().join("dataset.roar");
    let local = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    for mapping in &local.metadata.file_mappings {
        let bytes = std::fs::read(roar_dir.join(&mapping.file_path)).expect("fixture parquet");
        ensure_object_store_runtime()
            .block_on(store.put(
                &ObjectPath::from(mapping.file_path.as_str()),
                Bytes::from(bytes).into(),
            ))
            .expect("populate remote store");
    }
    let repo = local.with_object_store_for_test(HeldUntilConcurrentStore::wrap(store));

    let _reset = CheckpointTestGuard::configured(TestCheckpoint::RemoteFooterCompleted, 1);
    assert_cancelled(repo.plan_blocks(&BlockPlanRequest::new(2)));
    let started = checkpoint_testing::count(TestCheckpoint::RemoteFooterStarted);
    assert!(started > 1, "fixture must launch concurrent footer futures");
    assert!(
        started <= REMOTE_FOOTER_CONCURRENCY,
        "no work beyond the initial concurrency window should launch"
    );
}

#[test]
fn cancelled_variant_stream_returns_cancellation_instead_of_an_empty_batch() {
    run_isolated_child("cancelled_variant_stream_child");
}

#[test]
#[ignore = "runs through an isolated parent test"]
fn cancelled_variant_stream_child() {
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    let mut stream = repo.stream_variants(0, None).expect("variant stream");
    assert_eq!(
        stream.next().expect("first batch").expect("decode").len(),
        2
    );

    empiroar_core::cancel::request_cancel();
    let _reset = CheckpointTestGuard;
    assert_cancelled(stream.next().expect("cancellation result"));
}

/// Rows a decode of `blocks` keeps after the post-decode selection filter.
fn decoded_selected_rows(blocks: &[BlockMetadata], plan: &VariantSelectionPlan) -> usize {
    decoded_blocks(blocks)
        .iter()
        .flatten()
        .filter(|(id, _)| plan.matches_variant_id(id, plan.regional_interval_map()))
        .count()
}

fn region_plan(
    chromosome: &str,
    end_pos: u32,
    ids: Option<&[(String, u32)]>,
) -> VariantSelectionPlan {
    VariantSelectionPlan::new(
        None,
        vec![empiroar_identity::variant_utils::RegionalInterval {
            chromosome: chromosome.to_string(),
            start_pos: 1000,
            end_pos,
        }],
        ids.map(|ids| ids.iter().map(|(id, _)| id.clone()).collect()),
    )
}

/// `count_selected_block_rows` counts the rows a decode of the planned
/// blocks keeps after the post-decode selection filter. It reads no id
/// without a filter, and every planned row group's ids with one, also for a
/// region that holds whole row groups. Blocks that cover part of a row group
/// are refused.
#[test]
fn counting_selected_rows_matches_the_post_decode_filter() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 48);
    let (_tmp, repo) = build_carrier_dataset(&variants, 8);
    let kept = every_third(&variants);
    for (name, plan, rows, row_groups_read) in [
        (
            "none",
            VariantSelectionPlan::new(None, Vec::new(), None),
            48,
            0,
        ),
        ("whole row groups", region_plan("chr1", 1235, None), 24, 3),
        ("split row group", region_plan("chr1", 1195, None), 20, 3),
        ("id list", id_plan(&kept), 16, 6),
        (
            "region and id list",
            region_plan("chr1", 1195, Some(&kept)),
            7,
            3,
        ),
    ] {
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(5).with_selection_plan(&plan))
            .expect("plan");
        assert_eq!(
            decoded_selected_rows(&blocks, &plan),
            rows,
            "{name}: fixture"
        );
        let listed: Vec<&BlockMetadata> = blocks.iter().collect();
        assert_eq!(
            repo.count_selected_block_rows(&listed, &plan)
                .expect("count"),
            block_plan::SelectedRows {
                rows,
                row_groups_read
            },
            "{name}"
        );
    }
    let blocks = repo.plan_blocks(&BlockPlanRequest::new(5)).expect("plan");
    let error = repo
        .count_selected_rows(&[&blocks[0]], &region_plan("chr1", 1195, None))
        .expect_err("a block covering part of a row group");
    assert!(
        error
            .to_string()
            .contains("the blocks cover 5 of the 8 rows"),
        "{error}"
    );
}

/// The count follows the ids, not the mapping: a dataset whose mapping
/// spells chromosome 1 as `1` while its ids say `chr1` counts what
/// decode-then-filter keeps, under an interval keyed by either spelling.
#[test]
fn counting_selected_rows_reads_ids_spelled_off_their_mapping() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants = carrier_variants("chr1", 24);
    let (_tmp, mut repo) = build_carrier_dataset(&variants, 8);
    for mapping in &mut repo.metadata.file_mappings {
        mapping.chrom = "1".to_string();
    }
    for chromosome in ["1", "chr1"] {
        let plan = region_plan(chromosome, 1235, None);
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(5).with_selection_plan(&plan))
            .expect("plan");
        let listed: Vec<&BlockMetadata> = blocks.iter().collect();
        let counted = repo
            .count_selected_block_rows(&listed, &plan)
            .expect("count");
        assert_eq!(
            counted.rows,
            decoded_selected_rows(&blocks, &plan),
            "interval on {chromosome}: {counted:?}"
        );
    }
}

/// An id the post-decode filter cannot parse never counts under an
/// interval, also when it sorts strictly inside its row group's valid ids:
/// `chr1:1abc:A:G` lies between `chr1:1000:A:G` and `chr1:1070:A:G`.
#[test]
fn counting_selected_rows_reads_unparseable_ids() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variants: Vec<(String, u32)> = (0..16)
        .map(|i| match i {
            5 => ("chr1:1abc:A:G".to_string(), 5),
            _ => (format!("chr1:{}:A:G", 1000 + i * 10), (i % 8) as u32),
        })
        .collect();
    let (_tmp, repo) = build_carrier_dataset(&variants, 8);
    let plan = region_plan("chr1", 2000, None);
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(5).with_selection_plan(&plan))
        .expect("plan");
    let listed: Vec<&BlockMetadata> = blocks.iter().collect();
    let counted = repo
        .count_selected_block_rows(&listed, &plan)
        .expect("count");
    assert_eq!(decoded_selected_rows(&blocks, &plan), 15);
    assert_eq!(
        counted,
        block_plan::SelectedRows {
            rows: 15,
            row_groups_read: 2
        }
    );
}

/// A block holds at least one row: a request for none is a programming
/// error, refused where it is built.
#[test]
#[should_panic(expected = "a block holds at least one row")]
fn a_block_plan_request_refuses_a_block_of_no_rows() {
    let _ = BlockPlanRequest::new(0);
}

/// Row groups handed to the planner out of index order are a caller bug
/// the planner names.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "row groups of 'a' are planned in index order")]
fn plan_block_segments_refuses_row_groups_out_of_index_order() {
    let file = ChromosomeFileMapping {
        chrom: "chr1".to_string(),
        min_pos: 1,
        max_pos: 10,
        file_path: "a".to_string(),
        row_count: 4,
    };
    let group = |index| RowGroupRows {
        index,
        rows: 2,
        position_range: None,
    };
    let groups = HashMap::from([("a", vec![group(1), group(0)])]);
    plan_block_segments(
        std::slice::from_ref(&file),
        &groups,
        NonZeroUsize::new(2).unwrap(),
        false,
    );
}
