// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.

fn genotype_with(
    variant_id: &str,
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
) -> ETXRoaringGenotype {
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        Bitmap::of(hets),
        Bitmap::of(encoded_homs),
        Bitmap::of(missings),
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    )
}

fn build_three_sample_dataset(dir: &Path, genotypes: &[ETXRoaringGenotype]) -> GenericResult<usize> {
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    ParquetGenotypeRepository::build_dataset(genotypes, sample_ids)
        .output_path(dir.to_str().unwrap())
        .description("class overlap")
        .build()
}

fn decode_dataset(dir: &Path) -> GenericResult<Vec<ETXRoaringGenotype>> {
    let repo = ParquetGenotypeRepository::new(dir.to_str().unwrap())?;
    let mut decoded = Vec::new();
    for block in repo.plan_blocks(&BlockPlanRequest::new(16))? {
        decoded.extend(ParquetGenotypeRepository::process_block_from_metadata(&block)?);
    }
    Ok(decoded)
}

#[test]
fn build_dataset_refuses_a_row_with_overlapping_classes_naming_it() {
    let cases: [(&[u32], &[u32], &[u32], &str); 2] = [
        (&[1], &[], &[1], "hets and missings share 1"),
        (&[0, 2], &[2], &[], "hets and encoded_homs share 1"),
    ];
    for (hets, homs, missings, pair) in cases {
        let tmp = TempDir::new().unwrap();
        let genotypes = [
            genotype_with("chr1:100:A:T", &[0], &[], &[]),
            genotype_with("chr1:200:A:T", hets, homs, missings),
        ];
        let error = build_three_sample_dataset(tmp.path(), &genotypes)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("corrupt genotype row `chr1:200:A:T`") && error.contains(pair),
            "{error}"
        );
    }
}

#[test]
fn disjoint_classes_round_trip_through_the_dataset() {
    let tmp = TempDir::new().unwrap();
    build_three_sample_dataset(tmp.path(), &[genotype_with("chr1:100:A:T", &[0], &[1], &[2])])
        .unwrap();
    let [decoded] = decode_dataset(tmp.path()).unwrap().try_into().unwrap();
    assert_eq!(decoded.hets, Bitmap::of(&[0]));
    assert_eq!(decoded.encoded_homs, Bitmap::of(&[1]));
    assert_eq!(decoded.missings, Bitmap::of(&[2]));
}
