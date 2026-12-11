// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
/// The whole point of the phase, for the singular getter: one variant must
/// cost bounded range reads of exactly the row group that holds it, never a
/// download of the file it lives in.
#[test]
fn get_by_variant_id_range_reads_only_the_row_group_holding_the_variant() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    const ROWS_PER_GROUP: usize = 50;
    let fixture = stage_dense_dataset(ROWS_PER_GROUP, 20, 1);
    // A row group in the middle of the file, so a read that overshoots in
    // either direction is caught.
    let target_index = 10 * ROWS_PER_GROUP + 7;
    let target = fixture.ids[target_index].clone();

    let found = fixture
        .repo
        .get_by_variant_id(&target)
        .expect("id read")
        .expect("target variant is present in the fixture");
    assert_eq!(found.variant_id, target);
    assert_eq!(
        found.hets.cardinality(),
        200,
        "the decoded genotype must carry the fixture's full carrier set"
    );

    let gets = fixture.store.observed_gets();
    assert!(
        !gets.is_empty(),
        "the read must have gone through the object store"
    );
    assert_eq!(
        fixture.store.whole_object_gets(),
        0,
        "every read must be a bounded or suffix range: {gets:?}"
    );
    assert_eq!(
        fixture.touched_row_groups(),
        vec![(fixture.single_file_path(), 10)],
        "exactly the row group whose position statistics contain the variant"
    );
    // Bytes are asserted as two separate claims, because a single
    // fetched-vs-object ratio conflates them. Column-chunk bytes measure the
    // pruning this phase exists to deliver; footer bytes are fixed per-file
    // overhead that a small fixture exaggerates (here a footer carrying
    // statistics for 20 row groups is half the object, where a real genotype
    // file's rows dwarf it).
    let (data, object_bytes) = (fixture.column_chunk_bytes(), fixture.object_bytes());
    assert!(
            data * 20 < object_bytes,
            "one variant's column chunks must be a small fraction of the object: {data} of {object_bytes} bytes"
        );
    let (footer, footer_region) = (fixture.footer_bytes(), fixture.footer_region_bytes());
    assert!(
        footer <= footer_region,
        "the footer must be fetched at most once: {footer} bytes read of a {footer_region}-byte \
             metadata region. Exceeding it means the row-group read re-fetched the footer \
             `plan_blocks` already had, which is how this path once transferred more than the \
             whole object it was avoiding."
    );
    let fetched = fixture.store.bytes_fetched();
    assert!(
            fetched < object_bytes,
            "a range read must never cost more than downloading the object: {fetched} of {object_bytes} bytes"
        );
}

/// The interval read must prune to the row groups whose position statistics
/// overlap the interval, and pay for nothing else.
#[test]
fn stream_by_position_range_reads_only_statistics_overlapping_row_groups() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    const ROWS_PER_GROUP: usize = 50;
    let fixture = stage_dense_dataset(ROWS_PER_GROUP, 20, 1);
    // A locus wholly inside row group 3, straddling neither neighbour.
    let first = 3 * ROWS_PER_GROUP + 4;
    let last = 3 * ROWS_PER_GROUP + 8;

    let chunks: Vec<Vec<ETXRoaringGenotype>> = fixture
        .repo
        .stream_by_position("chr1", dense_position(first), dense_position(last))
        .expect("interval stream")
        .map(|chunk| chunk.expect("interval chunk"))
        .collect();

    let returned: Vec<String> = chunks
        .iter()
        .flatten()
        .map(|genotype| genotype.variant_id.clone())
        .collect();
    assert_eq!(
        returned,
        fixture.ids[first..=last].to_vec(),
        "the interval must return exactly its variants, in file order"
    );
    assert_eq!(
        chunks.len(),
        1,
        "a locus inside a single row group must yield a single chunk"
    );
    assert_eq!(
        fixture.store.whole_object_gets(),
        0,
        "every read must be a bounded or suffix range"
    );
    assert_eq!(
        fixture.touched_row_groups(),
        vec![(fixture.single_file_path(), 3)],
        "only the statistics-overlapping row group may be read"
    );
    // Split for the same reason as the id read: see
    // `get_by_variant_id_range_reads_only_the_row_group_holding_the_variant`.
    let (data, object_bytes) = (fixture.column_chunk_bytes(), fixture.object_bytes());
    assert!(
            data * 20 < object_bytes,
            "a narrow locus's column chunks must be a small fraction of the object: {data} of {object_bytes} bytes"
        );
    let (footer, footer_region) = (fixture.footer_bytes(), fixture.footer_region_bytes());
    assert!(
            footer <= footer_region,
            "the footer must be fetched at most once: {footer} bytes read of a {footer_region}-byte metadata region"
        );
    let fetched = fixture.store.bytes_fetched();
    assert!(
            fetched < object_bytes,
            "a range read must never cost more than downloading the object: {fetched} of {object_bytes} bytes"
        );
}

/// Chunking is what bounds peak memory: an interval spanning several row
/// groups is delivered one row group at a time, not accumulated.
#[test]
fn stream_by_position_yields_one_chunk_per_row_group_it_reads() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    const ROWS_PER_GROUP: usize = 50;
    let fixture = stage_dense_dataset(ROWS_PER_GROUP, 20, 1);
    // Exactly row groups 2, 3 and 4, boundary to boundary.
    let first = 2 * ROWS_PER_GROUP;
    let last = 5 * ROWS_PER_GROUP - 1;

    let chunk_sizes: Vec<usize> = fixture
        .repo
        .stream_by_position("chr1", dense_position(first), dense_position(last))
        .expect("interval stream")
        .map(|chunk| chunk.expect("interval chunk").len())
        .collect();

    assert_eq!(
        chunk_sizes,
        vec![ROWS_PER_GROUP; 3],
        "one chunk per row group, each bounded by the row group's size"
    );
    let file = fixture.single_file_path();
    assert_eq!(
        fixture.touched_row_groups(),
        vec![(file.clone(), 2), (file.clone(), 3), (file, 4)],
        "the three overlapping row groups and no others"
    );
    assert_eq!(fixture.store.whole_object_gets(), 0);
    let (data, object_bytes) = (fixture.column_chunk_bytes(), fixture.object_bytes());
    assert!(
            data * 6 < object_bytes,
            "three of twenty row groups must stay well under the object size: {data} column-chunk bytes of {object_bytes}"
        );
    // The sharpest guard against footer re-fetching in the file: a builder
    // constructed per row group would pay the footer three more times on top
    // of planning's, which alone exceeds this fixture's whole object.
    let (footer, footer_region) = (fixture.footer_bytes(), fixture.footer_region_bytes());
    assert!(
        footer <= footer_region,
        "reading three row groups must still fetch the footer once: {footer} bytes read of a \
             {footer_region}-byte metadata region"
    );
    let fetched = fixture.store.bytes_fetched();
    assert!(
            fetched < object_bytes,
            "a range read must never cost more than downloading the object: {fetched} of {object_bytes} bytes"
        );
}

/// The id `RowFilter` pushdown only applies to a segment that covers a whole
/// row group, so the plan behind the id and interval reads must never split
/// one. It must also re-chunk to one row group per block, and keep the
/// global SNP coordinates contiguous while doing so.
#[test]
fn planned_row_group_blocks_keep_every_row_group_whole() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let (_tmp, repo, ids) = build_fixed_rowgroup_dataset(25, 5);
    let plan = VariantSelectionPlan::new(
        None,
        Vec::new(),
        Some(vec![ids[7].clone(), ids[23].clone()]),
    );

    let blocks = repo
        .plan_row_group_blocks(&plan)
        .expect("plan row group blocks");

    assert_eq!(
        blocks.len(),
        2,
        "one block per surviving row group (groups 1 and 4)"
    );
    for (index, block) in blocks.iter().enumerate() {
        assert_eq!(block.row_groups.len(), 1, "one row group per block");
        let segment = &block.row_groups[0];
        assert_eq!(
            segment.start_offset, 0,
            "a split segment would silently disable the RowFilter pushdown"
        );
        assert_eq!(
            segment.variant_count, segment.metadata.estimated_variant_count,
            "the segment must cover the entire row group"
        );
        assert_eq!(block.block_index, index);
        assert_eq!(block.total_variants, segment.variant_count);
    }
    assert_eq!(blocks[0].global_start_snp, 0);
    assert_eq!(
        blocks[1].global_start_snp, blocks[0].global_end_snp,
        "re-chunking must keep global SNP coordinates contiguous"
    );
}

/// Full-scan oracle: every variant in the dataset, decoded with no selection
/// plan at all. The removed whole-file helpers were this scan plus a per-row
/// filter, so the pruning reads must agree with it exactly.
fn decode_every_variant(repo: &ParquetGenotypeRepository) -> Vec<ETXRoaringGenotype> {
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(256))
        .expect("plan blocks for oracle");
    decode_all_blocks(&blocks)
}

fn variant_ids_of(genotypes: &[ETXRoaringGenotype]) -> Vec<String> {
    genotypes
        .iter()
        .map(|genotype| genotype.variant_id.clone())
        .collect()
}

fn drain_chunks(iterator: GeneticEntityIterator<'_>) -> Vec<ETXRoaringGenotype> {
    iterator
        .flat_map(|chunk| chunk.expect("chunk decode"))
        .collect()
}

/// Position parsed out of a `chrom:pos:ref:alt` fixture id.
fn position_of(variant_id: &str) -> u64 {
    variant_id
        .split(':')
        .nth(1)
        .expect("fixture id carries a position")
        .parse()
        .expect("fixture position parses")
}

/// Equivalence over a multi-file dataset: the pruning id reads must return
/// exactly what the full scan holds, with the same genotype content, for
/// every variant and for a subset spanning all three files.
#[test]
fn id_reads_match_the_full_scan_oracle_across_files() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    let oracle = decode_every_variant(&repo);
    assert_eq!(oracle.len(), 6, "fixture holds six variants across 3 files");

    for expected in &oracle {
        let found = repo
            .get_by_variant_id(&expected.variant_id)
            .expect("id read")
            .expect("variant present in the fixture");
        assert_eq!(found.variant_id, expected.variant_id);
        assert_eq!(
            found.hets.to_vec(),
            expected.hets.to_vec(),
            "genotype content must survive the row-group read"
        );
    }

    // A subset with one variant from each file, in reverse order: the reads
    // are planned in file order, so the result must not depend on the order
    // the caller asked in.
    let requested: Vec<String> = vec![
        oracle[5].variant_id.clone(),
        oracle[2].variant_id.clone(),
        oracle[0].variant_id.clone(),
    ];
    let batched = drain_chunks(repo.get_by_variant_ids(&requested).expect("multi-id read"));
    let mut returned = variant_ids_of(&batched);
    returned.sort();
    let mut expected = requested.clone();
    expected.sort();
    assert_eq!(returned, expected, "exactly the requested ids");
}

/// Absent variants must still be `Ok(None)` / an empty stream rather than an
/// error, whether the id is simply not in the dataset, sits on a chromosome
/// the dataset does not carry, or does not parse as a position at all (an
/// RSID-keyed request cannot be pruned to a row group and must not be
/// answered from the wrong one).
#[test]
fn absent_ids_return_none_without_reading_anything() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");

    for absent in ["chr1:1500:A:G", "chr2:1000:A:G", "rs12345", ""] {
        assert!(
            repo.get_by_variant_id(absent)
                .expect("absent id must not error")
                .is_none(),
            "absent id {absent} must read as None"
        );
        assert!(
            drain_chunks(
                repo.get_by_variant_ids(&[absent.to_string()])
                    .expect("absent ids")
            )
            .is_empty(),
            "absent id {absent} must yield no chunks"
        );
    }
    assert!(
        drain_chunks(repo.get_by_variant_ids(&[]).expect("empty id set")).is_empty(),
        "an empty request must not read anything"
    );
}

/// Interval equivalence against the full-scan oracle, including the cases
/// where the interval selects nothing, spans a file boundary, or is the
/// whole-chromosome `(0, u64::MAX)` form callers use for "everything on this
/// chromosome".
#[test]
fn interval_reads_match_the_full_scan_oracle() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");
    let oracle = decode_every_variant(&repo);
    let oracle_in = |start: u64, end: u64| -> Vec<String> {
        oracle
            .iter()
            .filter(|genotype| {
                let position = position_of(&genotype.variant_id);
                position >= start && position <= end
            })
            .map(|genotype| genotype.variant_id.clone())
            .collect()
    };

    // Files hold two variants each: 1000/2000, 3000/4000, 5000/6000, so
    // this interval starts mid-file and ends mid-file two files later.
    for (start, end) in [
        (1500u64, 4500u64),
        (2000, 5000),
        (1000, 6000),
        (0, u64::MAX),
        (3000, 3000),
    ] {
        let returned = variant_ids_of(&drain_chunks(
            repo.stream_by_position("chr1", start, end)
                .expect("interval stream"),
        ));
        assert_eq!(
            returned,
            oracle_in(start, end),
            "interval [{start}, {end}] must match the full-scan oracle"
        );
    }

    // Intervals that can select nothing: a gap between variants, a reversed
    // range, a range entirely past the u32 position domain, and another
    // chromosome.
    for (start, end) in [
        (1001u64, 1999u64),
        (5000, 4000),
        (u64::MAX - 1, u64::MAX),
        (7000, u64::MAX),
    ] {
        assert!(
            drain_chunks(
                repo.stream_by_position("chr1", start, end)
                    .expect("empty interval stream")
            )
            .is_empty(),
            "interval [{start}, {end}] must select nothing"
        );
    }
    assert!(
        drain_chunks(
            repo.stream_by_position("chr2", 0, u64::MAX)
                .expect("absent chromosome stream")
        )
        .is_empty(),
        "a chromosome the dataset does not carry must select nothing"
    );
}

/// Callers spell "to the end of the chromosome" as `u64::MAX`, which must
/// saturate into the u32 position domain rather than truncate: a cast would
/// map `1 << 32` to 0 and silently return an empty interval.
#[test]
fn clamped_regional_interval_saturates_the_u32_position_domain() {
    let whole = clamped_regional_interval("chr1", 0, u64::MAX).expect("whole chromosome");
    assert_eq!((whole.start_pos, whole.end_pos), (0, u32::MAX));
    assert_eq!(whole.chromosome, "chr1");

    let clamped = clamped_regional_interval("chr1", 100, 1 << 32).expect("clamped end");
    assert_eq!((clamped.start_pos, clamped.end_pos), (100, u32::MAX));

    let point = clamped_regional_interval("chr1", 500, 500).expect("single position");
    assert_eq!((point.start_pos, point.end_pos), (500, 500));

    assert!(
        clamped_regional_interval("chr1", 1 << 32, u64::MAX).is_none(),
        "a start past the u32 domain can select nothing"
    );
    assert!(
        clamped_regional_interval("chr1", 200, 100).is_none(),
        "a reversed interval can select nothing"
    );
}

/// Orientation is per-row parquet state, and both interval decode paths must
/// preserve it: the narrow projection used when a row group is proved
/// interior to the interval, and the metadata projection used when it
/// straddles an edge. A dropped flag silently reverses an effect allele.
#[test]
fn row_group_reads_preserve_flipped_orientation() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{:02}", i)).collect();
    let flipped =
        empiroar_core::genotype_orientation::VariantOrientation::from_parquet_columns(false, true);
    let ids: Vec<String> = (0..6)
        .map(|i| format!("chr1:{}:A:G", 1000 + i * 1000))
        .collect();
    let genotypes: Vec<ETXRoaringGenotype> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let mut hets = Bitmap::new();
            hets.add((i % 4) as u32);
            ETXRoaringGenotype::from_bitmaps(
                id.clone(),
                hets,
                Bitmap::new(),
                Bitmap::new(),
                flipped,
            )
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("orientation round-trip")
        .rows_per_batch(2)
        .batches_per_file(1)
        .build()
        .expect("build flipped dataset");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");

    let assert_flipped = |genotype: &ETXRoaringGenotype, path: &str| {
        assert!(
            !genotype.encoded_allele_is_alt(),
            "{path} must preserve encoded_allele_is_alt = false"
        );
        assert!(
            genotype.encoded_allele_flip(),
            "{path} must preserve encoded_allele_flip = true"
        );
    };

    let by_id = repo
        .get_by_variant_id(&ids[3])
        .expect("id read")
        .expect("variant present");
    assert_flipped(&by_id, "the id read");

    // A row group whose statistics prove it interior to the interval takes
    // the narrow genotype-only projection.
    let interior = drain_chunks(
        repo.stream_by_position("chr1", 0, u64::MAX)
            .expect("whole chromosome stream"),
    );
    assert_eq!(interior.len(), ids.len());
    for genotype in &interior {
        assert_flipped(genotype, "the interior-row-group interval read");
    }

    // A row group straddling an interval edge takes the metadata projection
    // so it can filter on the real position column.
    let straddling = drain_chunks(
        repo.stream_by_position("chr1", 3000, 3500)
            .expect("straddling interval stream"),
    );
    assert_eq!(variant_ids_of(&straddling), vec![ids[2].clone()]);
    assert_flipped(&straddling[0], "the straddling-row-group interval read");
}
