// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
/// One identity-pass fixture: optional locus and allele columns, written as
/// Utf8 to match the canonical roar schema. `with_alleles` false is a legacy
/// shard (no `ref`/`alt`, and no `chrom`/`pos` either — the CPRA fallback).
fn write_identity_fixture(
    rows: &[(&str, &str, u32, &str, &str)],
    row_group_size: usize,
    with_locus: bool,
    with_alleles: bool,
) -> (TempDir, BlockMetadata) {
    use crate::genotype_call_serialization::{GenotypeSerializer, PortableGenotypeSerializer};
    use arrow::array::{ArrayRef, BinaryBuilder, StringBuilder, UInt32Builder};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;

    let temp_dir = TempDir::new().unwrap();
    let base_path = temp_dir.path().to_path_buf();
    let chrom = rows.first().map(|row| row.1).unwrap_or("chr1");
    let chrom_dir = base_path.join(format!("chrom={chrom}"));
    std::fs::create_dir_all(&chrom_dir).unwrap();
    let rel_file = format!("chrom={chrom}/part-0.parquet");
    let parquet_path = base_path.join(&rel_file);

    let mut fields = Vec::new();
    if with_locus {
        fields.push(Field::new("chrom", DataType::Utf8, false));
        fields.push(Field::new("pos", DataType::UInt32, false));
    }
    fields.push(Field::new("id", DataType::Utf8, false));
    if with_alleles {
        fields.push(Field::new("ref", DataType::Utf8, false));
        fields.push(Field::new("alt", DataType::Utf8, false));
    }
    fields.push(Field::new("genotypes", DataType::Binary, false));
    let schema = Arc::new(Schema::new(fields));

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(row_group_size))
        .build();
    let file = std::fs::File::create(&parquet_path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();

    let serializer = PortableGenotypeSerializer;
    let mut chrom_b = StringBuilder::new();
    let mut pos_b = UInt32Builder::new();
    let mut id_b = StringBuilder::new();
    let mut ref_b = StringBuilder::new();
    let mut alt_b = StringBuilder::new();
    let mut geno_b = BinaryBuilder::new();
    let mut min_position = u32::MAX;
    let mut max_position = 0u32;
    for (id, row_chrom, pos, ref_allele, alt_allele) in rows {
        let g = ETXRoaringGenotype::from_bitmaps(
            (*id).to_string(),
            Bitmap::new(),
            Bitmap::new(),
            Bitmap::new(),
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        chrom_b.append_value(*row_chrom);
        pos_b.append_value(*pos);
        id_b.append_value(*id);
        ref_b.append_value(*ref_allele);
        alt_b.append_value(*alt_allele);
        geno_b.append_value(serializer.serialize(&g).unwrap());
        min_position = min_position.min(*pos);
        max_position = max_position.max(*pos);
    }
    let mut columns: Vec<ArrayRef> = Vec::new();
    if with_locus {
        columns.push(Arc::new(chrom_b.finish()));
        columns.push(Arc::new(pos_b.finish()));
    }
    columns.push(Arc::new(id_b.finish()));
    if with_alleles {
        columns.push(Arc::new(ref_b.finish()));
        columns.push(Arc::new(alt_b.finish()));
    }
    columns.push(Arc::new(geno_b.finish()));
    let batch = RecordBatch::try_new(schema, columns).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let n = rows.len();
    let n_groups = n.div_ceil(row_group_size).max(1);
    let row_groups = (0..n_groups)
        .map(|group| {
            let start = group * row_group_size;
            let count = row_group_size.min(n - start);
            RowGroupWithOffset {
                metadata: RowGroupMetadataWithPosition {
                    file_path: rel_file.clone(),
                    row_group_index: group,
                    cached_sample_filter: None,
                    decode_scope: None,
                    estimated_variant_count: count,
                    stored_row_count: count,
                    chromosome: chrom.to_string(),
                    min_position,
                    max_position,
                    store: None,
                    base_path: base_path.clone(),
                    row_filter_ids: None,
                    parquet_metadata: None,
                },
                start_offset: 0,
                variant_count: count,
            }
        })
        .collect();
    let block = BlockMetadata {
        row_groups,
        block_index: 0,
        total_variants: n,
        global_start_snp: 0,
        global_end_snp: n,
        chromosome: chrom.to_string(),
    };
    (temp_dir, block)
}

/// One chr1 file of row groups, each `(rows, per_mille)`: its variants carry
/// about `per_mille` / 1000 of `samples` as hets and a tenth of that as alt
/// homs, drawn from a fixed hash. One block covers every row group.
fn write_genotype_fixture(groups: &[(usize, u32)], samples: u32) -> (TempDir, BlockMetadata) {
    use crate::genotype_call_serialization::{GenotypeSerializer, PortableGenotypeSerializer};
    use arrow::array::{ArrayRef, BinaryBuilder, StringBuilder, UInt32Builder};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;

    let temp_dir = TempDir::new().unwrap();
    let base_path = temp_dir.path().to_path_buf();
    std::fs::create_dir_all(base_path.join("chrom=chr1")).unwrap();
    let rel_file = "chrom=chr1/part-0.parquet".to_string();
    let schema = Arc::new(Schema::new(vec![
        Field::new("chrom", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("genotypes", DataType::Binary, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(usize::MAX))
        .build();
    let file = std::fs::File::create(base_path.join(&rel_file)).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
    let carries = |variant: u32, sample: u32, threshold: u32| {
        let mixed = (u64::from(variant) << 32 | u64::from(sample)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((mixed >> 33) % 1000) < u64::from(threshold)
    };
    let mut position = 0u32;
    for &(rows, per_mille) in groups {
        let (mut chrom_b, mut pos_b) = (StringBuilder::new(), UInt32Builder::new());
        let (mut id_b, mut geno_b) = (StringBuilder::new(), BinaryBuilder::new());
        for _ in 0..rows {
            position += 1;
            let id = format!("chr1:{position}:A:G");
            let hets: Bitmap = (0..samples)
                .filter(|&s| carries(position, s, per_mille))
                .collect();
            let homs: Bitmap = (0..samples)
                .filter(|&s| !hets.contains(s) && carries(position ^ 0xABCD, s, per_mille / 10))
                .collect();
            let genotype = ETXRoaringGenotype::from_bitmaps(
                id.clone(),
                hets,
                homs,
                Bitmap::new(),
                empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
            );
            chrom_b.append_value("chr1");
            pos_b.append_value(position);
            id_b.append_value(&id);
            geno_b.append_value(PortableGenotypeSerializer.serialize(&genotype).unwrap());
        }
        let columns: Vec<ArrayRef> = vec![
            Arc::new(chrom_b.finish()),
            Arc::new(pos_b.finish()),
            Arc::new(id_b.finish()),
            Arc::new(geno_b.finish()),
        ];
        writer
            .write(&RecordBatch::try_new(schema.clone(), columns).unwrap())
            .unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();

    let row_groups = groups
        .iter()
        .enumerate()
        .map(|(group, &(count, _))| RowGroupWithOffset {
            metadata: RowGroupMetadataWithPosition {
                file_path: rel_file.clone(),
                row_group_index: group,
                cached_sample_filter: None,
                decode_scope: None,
                estimated_variant_count: count,
                stored_row_count: count,
                chromosome: "chr1".to_string(),
                min_position: 1,
                max_position: position,
                store: None,
                base_path: base_path.clone(),
                row_filter_ids: None,
                parquet_metadata: None,
            },
            start_offset: 0,
            variant_count: count,
        })
        .collect();
    let total: usize = groups.iter().map(|&(rows, _)| rows).sum();
    let block = BlockMetadata {
        row_groups,
        block_index: 0,
        total_variants: total,
        global_start_snp: 0,
        global_end_snp: total,
        chromosome: "chr1".to_string(),
    };
    (temp_dir, block)
}

/// A block of real row groups fanned out over a dedicated pool, as the
/// GWAS prefetch decodes it, decodes every variant in plan order, its rows
/// decoded in parallel inside each segment (1,024 rows per group).
/// `map_in_order`'s own tests bound how many decode at once.
#[test]
fn a_fanned_out_block_decodes_every_variant_in_plan_order() {
    for (threads, groups) in [(4, 16), (8, 3)] {
        let (_dir, block) = write_genotype_fixture(&vec![(1_024, 50); groups], 2_000);
        let ids: Vec<String> = decode_on_pool(&block, threads)
            .into_iter()
            .map(|variant| variant.variant_id)
            .collect();
        let planned: Vec<String> = (1..=groups * 1_024)
            .map(|position| format!("chr1:{position}:A:G"))
            .collect();
        assert_eq!(ids, planned, "{groups} segments on {threads} threads");
    }
}

/// Fans `block` out over a fresh pool of `threads`, as the GWAS prefetch
/// decodes a block.
fn decode_on_pool(block: &BlockMetadata, threads: usize) -> Vec<ETXRoaringGenotype> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        ParquetGenotypeRepository::process_block_with_identities_from_metadata(
            block,
            IdentityColumns::Locus,
            true,
        )
        .map_err(|error| error.to_string())
    })
    .unwrap()
    .0
}

/// A fanned-out segment that fails to decode fails the block, naming its
/// file, whichever thread decoded it.
#[test]
fn a_fanned_out_segment_that_fails_fails_the_block() {
    let (_dir, mut block) = write_genotype_fixture(&[(512, 50); 6], 500);
    block.row_groups[3].metadata.file_path = "chrom=chr1/missing.parquet".to_string();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let error = pool
        .install(|| {
            ParquetGenotypeRepository::process_block_with_identities_from_metadata(
                &block,
                IdentityColumns::Locus,
                true,
            )
            .map_err(|error| error.to_string())
        })
        .unwrap_err();
    assert!(error.contains("missing.parquet"), "{error}");
}

/// Wall time of fanned-out block decodes on 8 threads, median of 9, for a
/// skewed block (23 row groups of uneven density, as a dense imputed panel's
/// row groups are), 24 even row groups, and 3 large ones.
/// Run under `--profile ci` with `--include-ignored --nocapture`.
#[test]
#[ignore]
fn fanned_out_decode_timing() {
    const SKEWED_MIB: [u32; 23] = [
        300, 400, 300, 300, 150, 200, 150, 100, 200, 150, 150, 100, 200, 300, 150, 150, 200, 100,
        100, 200, 150, 100, 100,
    ];
    let layouts: [(&str, Vec<(usize, u32)>); 3] = [
        (
            "skewed",
            SKEWED_MIB.iter().map(|&mib| (2_048, mib / 4)).collect(),
        ),
        ("even", vec![(2_048, 50); 24]),
        ("three large", vec![(8_192, 50); 3]),
    ];
    for (name, groups) in layouts {
        let (_dir, block) = write_genotype_fixture(&groups, 20_000);
        decode_on_pool(&block, 8);
        let mut times: Vec<f64> = (0..9)
            .map(|_| {
                let start = std::time::Instant::now();
                decode_on_pool(&block, 8);
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "timing {name}: median {:.1} ms (min {:.1}, max {:.1})",
            times[4], times[0], times[8]
        );
    }
}

/// Identity decode must source chrom/pos from the parquet columns, so RSID
/// `id` values (which are not `chrom:pos:ref:alt`) still resolve to the
/// correct chromosome and position, keyed by the `id`. The indel pair is
/// the stored labels, not a CPRA parse of the id.
#[test]
fn process_block_identities_resolves_rsid_from_columns() {
    let rows = [
        ("rs101", "chr7", 5000_u32, "A", "G"),
        ("rs202", "chr7", 5001, "AC", "A"),
    ];
    let (_tmp, block) = write_identity_fixture(&rows, 8, true, true);

    let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
    )
    .unwrap();
    assert_eq!(identities.len(), 2);
    let rs101 = identities.get("rs101").unwrap();
    assert_eq!(rs101.chrom, "chr7");
    assert_eq!(rs101.position, 5000);
    assert_eq!(rs101.alleles.as_ref().unwrap().reference(), "A");
    assert_eq!(rs101.alleles.as_ref().unwrap().alternate(), "G");
    let rs202 = identities.get("rs202").unwrap();
    assert_eq!(rs202.chrom, "chr7");
    assert_eq!(rs202.position, 5001);
    assert_eq!(rs202.alleles.as_ref().unwrap().reference(), "AC");
    assert_eq!(rs202.alleles.as_ref().unwrap().alternate(), "A");
}

/// The same allele label, decoded from two row groups of one block, is one
/// allocation. The interner is per call, not per row group.
#[test]
fn process_block_identities_carries_interned_alleles_across_row_groups() {
    let rows = [
        ("rs1", "chr7", 1_u32, "A", "C"),
        ("rs2", "chr7", 2, "G", "T"),
        ("rs3", "chr7", 3, "A", "C"),
        ("rs4", "chr7", 4, "C", "A"),
    ];
    let (_tmp, block) = write_identity_fixture(&rows, 2, true, true);
    assert_eq!(block.row_groups.len(), 2);

    let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
    )
    .unwrap();
    let first = identities.get("rs1").unwrap().alleles.as_ref().unwrap();
    let third = identities.get("rs3").unwrap().alleles.as_ref().unwrap();
    assert!(Arc::ptr_eq(first, third));
    let fourth = identities.get("rs4").unwrap().alleles.as_ref().unwrap();
    assert!(Arc::ptr_eq(first.reference_arc(), fourth.alternate_arc()));
}

/// The combined read must match the two-pass read, including a partial
/// segment, an allowlist, and a legacy shard with no locus columns.
/// Equal allele labels share one `Arc` after the merge-thread re-intern.
#[test]
fn process_block_with_identities_matches_the_two_pass_read() {
    let rows = [
        ("rs1", "chr7", 1_u32, "A", "C"),
        ("rs2", "chr7", 2, "G", "T"),
        ("rs3", "chr7", 3, "A", "C"),
        ("rs4", "chr7", 4, "C", "A"),
        ("rs5", "chr7", 5, "A", "C"),
        ("rs6", "chr7", 6, "T", "G"),
    ];
    let (_tmp, mut block) = write_identity_fixture(&rows, 2, true, true);
    assert!(block.row_groups.len() >= 2);
    // A partial tail segment: start past the first stored row.
    let last = block.row_groups.len() - 1;
    block.row_groups[last].start_offset = 1;
    block.row_groups[last].variant_count -= 1;
    block.total_variants -= 1;
    let allow = Arc::new({
        let mut ids = AHashSet::new();
        ids.insert(Arc::<str>::from("rs1"));
        ids.insert(Arc::<str>::from("rs3"));
        ids.insert(Arc::<str>::from("rs5"));
        ids
    });
    for segment in &mut block.row_groups {
        segment.metadata.row_filter_ids = Some(RowGroupIdFilter {
            ids: Arc::clone(&allow),
            offsets_count_selected: false,
        });
    }

    let expected = two_pass(&block, IdentityColumns::LocusAndAlleles);
    let combined = ParquetGenotypeRepository::process_block_with_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
        true,
    )
    .expect("combined read");
    assert_genotypes_match(&expected.0, &combined.0);
    assert_identities_match(&expected.1, &combined.1);
    let first = combined.1.get("rs1").unwrap().alleles.as_ref().unwrap();
    let third = combined.1.get("rs3").unwrap().alleles.as_ref().unwrap();
    assert!(
        Arc::ptr_eq(first, third),
        "merge-thread re-intern must share one Arc across segments"
    );
}

#[test]
fn process_block_with_identities_matches_a_legacy_shard() {
    let rows = [
        ("chr9:10:A:T", "chr9", 0_u32, "", ""),
        ("rs777", "chr9", 0, "", ""),
        ("chr9:30:C:G", "chr9", 0, "", ""),
        ("rs778", "chr9", 0, "", ""),
    ];
    let (_tmp, block) = write_identity_fixture(&rows, 2, false, false);
    let expected = two_pass(&block, IdentityColumns::LocusAndAlleles);
    let combined = ParquetGenotypeRepository::process_block_with_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
        false,
    )
    .expect("legacy combined read");
    assert_genotypes_match(&expected.0, &combined.0);
    assert_identities_match(&expected.1, &combined.1);
    assert!(combined.1.values().all(|row| row.alleles.is_none()));
}

fn two_pass(
    block: &BlockMetadata,
    columns: IdentityColumns,
) -> (Vec<ETXRoaringGenotype>, VariantIdentityMap) {
    let genotypes =
        ParquetGenotypeRepository::process_block_from_metadata(block).expect("genotypes");
    let identities =
        ParquetGenotypeRepository::process_block_identities_from_metadata(block, columns)
            .expect("identities");
    (genotypes, identities)
}

fn assert_genotypes_match(expected: &[ETXRoaringGenotype], got: &[ETXRoaringGenotype]) {
    assert_eq!(expected.len(), got.len());
    for (left, right) in expected.iter().zip(got) {
        assert_eq!(left.variant_id, right.variant_id);
        assert_eq!(left.hets, right.hets);
        assert_eq!(left.encoded_homs, right.encoded_homs);
        assert_eq!(left.missings, right.missings);
    }
}

fn assert_identities_match(expected: &VariantIdentityMap, got: &VariantIdentityMap) {
    assert_eq!(expected.len(), got.len());
    for (id, left) in expected {
        let right = got.get(id).unwrap_or_else(|| panic!("missing {id}"));
        assert_eq!(left.chrom, right.chrom);
        assert_eq!(left.position, right.position);
        match (&left.alleles, &right.alleles) {
            (None, None) => {}
            (Some(left), Some(right)) => {
                assert_eq!(left.reference(), right.reference());
                assert_eq!(left.alternate(), right.alternate());
            }
            _ => panic!("{id} allele presence disagrees"),
        }
    }
}

/// A `Locus` request omits alleles even when the shard stores them.
#[test]
fn process_block_identities_omits_alleles_unless_requested() {
    let rows = [("rs1", "chr7", 1_u32, "A", "C")];
    let (_tmp, block) = write_identity_fixture(&rows, 8, true, true);
    let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &block,
        IdentityColumns::Locus,
    )
    .unwrap();
    let row = identities.get("rs1").unwrap();
    assert_eq!(row.chrom, "chr7");
    assert_eq!(row.position, 1);
    assert!(row.alleles.is_none());
}

/// Legacy shards without `chrom`/`pos` columns must recover identity from a
/// CPRA `id`; a non-CPRA id (RSID) with no columns falls back to the
/// row-group chromosome and position 0. Requesting alleles does not invent
/// them from the CPRA id.
#[test]
fn process_block_identities_falls_back_to_cpra_id_when_columns_absent() {
    let rows = [
        ("chr9:1234:A:T", "chr9", 0_u32, "", ""),
        ("rs777", "chr9", 0, "", ""),
    ];
    let (_tmp, block) = write_identity_fixture(&rows, 8, false, false);

    let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
    )
    .unwrap();
    // CPRA id recovers chrom+pos from the id itself, and does not invent alleles.
    let cpra = identities.get("chr9:1234:A:T").unwrap();
    assert_eq!(cpra.chrom, "chr9");
    assert_eq!(cpra.position, 1234);
    assert!(cpra.alleles.is_none());
    // RSID with no columns falls back to the row-group chromosome, pos 0.
    let rsid = identities.get("rs777").unwrap();
    assert_eq!(rsid.chrom, "chr9");
    assert_eq!(rsid.position, 0);
    assert!(rsid.alleles.is_none());
}

#[test]
fn range_overlaps_positions_uses_sorted_position_index() {
    let mut positions_by_chrom = HashMap::new();
    positions_by_chrom.insert("chr1".to_string(), vec![10, 20, 35, 90]);
    assert!(range_overlaps_positions(
        "chr1",
        19,
        21,
        Some(&positions_by_chrom)
    ));
    assert!(range_overlaps_positions(
        "chr1",
        35,
        35,
        Some(&positions_by_chrom)
    ));
    assert!(!range_overlaps_positions(
        "chr1",
        36,
        89,
        Some(&positions_by_chrom)
    ));
    assert!(!range_overlaps_positions(
        "chr2",
        1,
        100,
        Some(&positions_by_chrom)
    ));
}

#[test]
fn range_overlaps_positions_no_index_means_no_pruning() {
    assert!(range_overlaps_positions("chr1", 1, 100, None));
}

/// Setting the batch size after open must land in exactly the same state as
/// passing it to the constructor. This is what lets a caller that derives
/// the value from the dataset's own metadata open the repository once
/// instead of twice, so the equivalence is the contract worth pinning.
#[test]
fn with_row_groups_per_batch_matches_the_constructor() {
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let path = roar_dir.to_str().expect("dataset path");

    let via_setter = ParquetGenotypeRepository::new(path)
        .expect("repo open")
        .with_row_groups_per_batch(7);
    let via_constructor = ParquetGenotypeRepository::new_with_config(path, 7).expect("repo open");

    assert_eq!(via_setter.row_groups_per_batch, 7);
    assert_eq!(
        via_setter.row_groups_per_batch,
        via_constructor.row_groups_per_batch
    );
}

/// `0` means "unset" to the constructor, which then consults
/// `GWAS_ROW_GROUPS_PER_BATCH`. The setter deliberately does *not* inherit
/// that fallback: it keeps the value the repository was opened with, so a
/// caller passing a computed `0` cannot silently reconfigure a repository
/// out from under the choice its opener already made.
#[test]
fn with_row_groups_per_batch_ignores_zero() {
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let path = roar_dir.to_str().expect("dataset path");

    let repo = ParquetGenotypeRepository::new_with_config(path, 4)
        .expect("repo open")
        .with_row_groups_per_batch(0);

    assert_eq!(repo.row_groups_per_batch, 4);
}

#[test]
fn row_filter_pushdown_skips_non_matching_row_decodes() {
    use crate::genotype_call_serialization::testing::{deserialize_count, reset_deserialize_count};

    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open");

    let target_variant = "chr1:3000:A:G";
    let mut ids = HashSet::new();
    ids.insert(target_variant.to_string());
    let filter = VariantFilter::VariantIds(ids);
    let plan = VariantSelectionPlan::from_variant_filter(&filter);
    let audit_plan = plan.pruning_hint();

    reset_deserialize_count();
    let audit_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(100).with_selection_plan(&audit_plan))
        .expect("audit plan blocks");
    let _ = decode_all_blocks(&audit_blocks);
    let audit = deserialize_count();
    reset_deserialize_count();
    let strict_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(100).with_selection_plan(&plan))
        .expect("strict plan blocks");
    let strict_variants = decode_all_blocks(&strict_blocks);
    let strict = deserialize_count();
    assert_eq!(
            strict, 1,
            "strict row filter should decode exactly one allowlist match (audit decoded {audit} rows across {} audit blocks)",
            audit_blocks.len()
        );
    assert!(
        strict < audit,
        "strict path should decode fewer rows than audit (audit={audit}, strict={strict})"
    );
    assert_eq!(strict_variants.len(), 1);
    assert_eq!(strict_variants[0].variant_id, target_variant);
    assert!(
        audit <= 6,
        "audit path should not decode more than total variants in fixture (got {audit})"
    );
}

