use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use croaring::Bitmap;
use tempfile::TempDir;

use empiroar_core::cancel::Cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{VariantCodingMismatch, VariantOrientation};

use super::fold_alt_coded;
use crate::cancel_isolation::CancelChild;
use crate::genetic_entity_repo::ParquetGenotypeRepository;
use crate::parquet_utils::DatasetCodingMetadata;

const SAMPLES: u32 = 8;
const ONE: NonZeroUsize = NonZeroUsize::MIN;

fn variant(
    id: &str,
    hets: &[u32],
    homs: &[u32],
    orientation: VariantOrientation,
) -> ETXRoaringGenotype {
    ETXRoaringGenotype::from_bitmaps(
        id.to_owned(),
        Bitmap::of(hets),
        Bitmap::of(homs),
        Bitmap::of(&[7]),
        orientation,
    )
}

/// One variant per row group, so `block_size` 1 puts each in its own block.
fn dataset(
    variants: &[ETXRoaringGenotype],
    reference_used: bool,
) -> (TempDir, ParquetGenotypeRepository) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(
        variants,
        (0..SAMPLES).map(|i| format!("s{i}")).collect(),
    )
    .output_path(path.to_str().unwrap())
    .description("fold_alt_coded fixture")
    .rows_per_batch(1)
    .batches_per_file(1)
    .coding(DatasetCodingMetadata::new(reference_used, false, None))
    .build()
    .unwrap();
    let repo = ParquetGenotypeRepository::new(path.to_str().unwrap()).unwrap();
    (dir, repo)
}

type Calls = (String, Vec<u32>, Vec<u32>, Vec<u32>);

fn collect_calls(repo: &ParquetGenotypeRepository, ids: &[&str]) -> Vec<Calls> {
    let mut calls = fold_alt_coded(
        repo,
        ids.iter().map(|id| (*id).to_owned()).collect(),
        ONE,
        Vec::new,
        |calls: &mut Vec<Calls>, id, alt_coded| {
            let genotype = alt_coded.genotype();
            calls.push((
                id.to_owned(),
                genotype.hets.to_vec(),
                genotype.encoded_homs.to_vec(),
                genotype.missings.to_vec(),
            ));
        },
        |mut left, right| {
            left.extend(right);
            left
        },
    )
    .unwrap();
    calls.sort();
    calls
}

#[test]
fn each_listed_variant_is_absorbed_once_in_alt_coding_across_blocks() {
    let swapped = VariantOrientation::from_parquet_columns(false, false);
    let (_dir, repo) = dataset(
        &[
            variant(
                "chr1:100:A:T",
                &[1],
                &[2],
                VariantOrientation::PROVISIONAL_PLINK,
            ),
            variant(
                "chr1:200:A:T",
                &[3],
                &[],
                VariantOrientation::PROVISIONAL_PLINK,
            ),
            variant("chr1:300:A:T", &[4], &[0, 1], swapped),
        ],
        true,
    );

    let calls = collect_calls(&repo, &["chr1:100:A:T", "chr1:300:A:T", "chr1:999:A:T"]);

    assert_eq!(
        calls,
        [
            ("chr1:100:A:T".to_owned(), vec![1], vec![2], vec![7]),
            // Stored homs {0, 1} are REF homs; ALT homs are the called rest.
            (
                "chr1:300:A:T".to_owned(),
                vec![4],
                vec![2, 3, 5, 6],
                vec![7]
            ),
        ]
    );
}

#[test]
fn an_empty_list_returns_the_initial_state_without_reading() {
    let (_dir, repo) = dataset(
        &[variant(
            "chr1:100:A:T",
            &[1],
            &[],
            VariantOrientation::PROVISIONAL_PLINK,
        )],
        false,
    );

    let folded = fold_alt_coded(
        &repo,
        Vec::new(),
        ONE,
        || 7usize,
        |_, id, _| panic!("absorbed {id} from an empty list"),
        |_, _| panic!("merged an empty list"),
    )
    .unwrap();

    assert_eq!(folded, 7);
}

#[test]
fn a_block_whose_flags_contradict_the_dataset_coding_is_refused() {
    let flipped = VariantOrientation::from_parquet_columns(true, true);
    let (_dir, repo) = dataset(&[variant("chr1:100:A:T", &[1], &[0], flipped)], false);

    let error = fold_alt_coded(
        &repo,
        vec!["chr1:100:A:T".to_owned()],
        ONE,
        || (),
        |_, _, _| {},
        |_, _| {},
    )
    .expect_err("a flipped row in a dataset that is not minor-allele encoded");

    assert!(
        error.to_string().contains("block 0 coding audit failed"),
        "{error}"
    );
    assert!(
        error
            .source()
            .is_some_and(|source| source.is::<VariantCodingMismatch>()),
        "the audit error is kept as the source: {error:?}"
    );
}

#[test]
fn a_cancelled_read_fails_with_cancelled_itself() {
    let Some(cancel) =
        CancelChild::enter("alt_coded_fold::tests::a_cancelled_read_fails_with_cancelled_itself")
    else {
        return;
    };
    let (_dir, repo) = dataset(
        &[variant(
            "chr1:100:A:T",
            &[1],
            &[],
            VariantOrientation::PROVISIONAL_PLINK,
        )],
        false,
    );
    cancel.request();

    let error = fold_alt_coded(
        &repo,
        vec!["chr1:100:A:T".to_owned()],
        ONE,
        || (),
        |_, _, _| {},
        |_, _| {},
    )
    .expect_err("a cancelled read");

    assert!(error.is::<Cancelled>(), "{error:?}");
}

/// One worker reads the two single-variant blocks in turn, so a cancel raised
/// while absorbing the first is seen by the check before the second.
#[test]
fn a_cancel_raised_mid_read_stops_before_the_next_block() {
    let Some(cancel) = CancelChild::enter(
        "alt_coded_fold::tests::a_cancel_raised_mid_read_stops_before_the_next_block",
    ) else {
        return;
    };
    let aligned = VariantOrientation::PROVISIONAL_PLINK;
    let (_dir, repo) = dataset(
        &[
            variant("chr1:100:A:T", &[1], &[], aligned),
            variant("chr1:200:A:T", &[2], &[], aligned),
        ],
        false,
    );
    let absorbed = AtomicUsize::new(0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    let error = pool
        .install(|| {
            fold_alt_coded(
                &repo,
                vec!["chr1:100:A:T".to_owned(), "chr1:200:A:T".to_owned()],
                ONE,
                || (),
                |_, _, _| {
                    absorbed.fetch_add(1, Ordering::Relaxed);
                    cancel.request();
                },
                |_, _| {},
            )
        })
        .expect_err("a read cancelled after its first block");

    assert!(error.is::<Cancelled>(), "{error:?}");
    assert_eq!(absorbed.load(Ordering::Relaxed), 1);
}
