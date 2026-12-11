use std::error::Error;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use croaring::Bitmap;
use tempfile::tempdir;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};

use super::{
    OutputLabel, SyntheticDatasetOutput, SyntheticDatasetWriter, SyntheticHeader, SyntheticRow,
    SyntheticWriteError, SyntheticWriteErrorKind,
};
use crate::cancel_isolation::CancelChild;
use crate::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use crate::parquet_utils::chromosome_write_plan::test_storage::{FaultyStorage, StorageOp};

const LABEL: OutputLabel = OutputLabel {
    command: "synth",
    scope: "a synthetic dataset",
};
const SAMPLES: usize = 6;

fn try_row(
    id: &str,
    chrom: &str,
    pos: u32,
    hets: &[u32],
    homs: &[u32],
    missings: &[u32],
) -> Result<SyntheticRow, SyntheticWriteError> {
    SyntheticRow::new(
        id.to_owned(),
        chrom.to_owned(),
        pos,
        Bitmap::of(hets),
        Bitmap::of(homs),
        Bitmap::of(missings),
    )
}

fn row(
    id: &str,
    chrom: &str,
    pos: u32,
    hets: &[u32],
    homs: &[u32],
    missings: &[u32],
) -> SyntheticRow {
    try_row(id, chrom, pos, hets, homs, missings).unwrap()
}

fn header(entity_type: GeneticEntityType) -> SyntheticHeader {
    SyntheticHeader {
        entity_type,
        description: "synthetic fixture".to_owned(),
        sample_ids: (0..SAMPLES).map(|i| format!("s{i}")).collect(),
        ref_allele: "N",
        alt_allele: "C",
    }
}

fn writer(output: &Path, mode: WriteMode) -> Result<SyntheticDatasetWriter, SyntheticWriteError> {
    let admitted = SyntheticDatasetOutput::admit(output.to_str().unwrap(), mode, LABEL).unwrap();
    SyntheticDatasetWriter::survey(&admitted, Arc::new(LocalStorageBackend::new()))
}

fn write(
    output: &Path,
    mode: WriteMode,
    rows: Vec<SyntheticRow>,
) -> Result<usize, SyntheticWriteError> {
    writer(output, mode)?.write(header(GeneticEntityType::GeneBurden), rows)
}

/// The refusal of `rows` on a fresh output, and whether the output exists.
fn refusal(rows: Vec<SyntheticRow>) -> (SyntheticWriteError, bool) {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    let error =
        write(&output, WriteMode::ErrorIfExists, rows).expect_err("the rows must be refused");
    (error, output.exists())
}

fn valid(id: &str) -> SyntheticRow {
    row(id, "chr1", 10, &[0], &[1], &[2])
}

fn stored_ids(output: &Path) -> Vec<String> {
    ParquetGenotypeRepository::new(output.to_str().unwrap())
        .unwrap()
        .stream_variants(0, None)
        .unwrap()
        .flat_map(Result::unwrap)
        .map(|g| g.variant_id)
        .collect()
}

#[test]
fn rows_are_stored_per_chromosome_in_position_order_under_the_callers_entity_type() {
    for entity_type in [
        GeneticEntityType::GeneBurden,
        GeneticEntityType::Composite,
        GeneticEntityType::Variant,
    ] {
        let dir = tempdir().unwrap();
        let output = dir.path().join("out.roar");
        let rows = vec![
            row("b", "chr2", 50, &[1], &[], &[]),
            row("z", "chr1", 30, &[2], &[3], &[]),
            row("a", "chr1", 30, &[], &[4], &[5]),
            row("y", "chr1", 10, &[0], &[], &[1]),
        ];

        let written = writer(&output, WriteMode::ErrorIfExists)
            .unwrap()
            .write(header(entity_type), rows)
            .unwrap();

        assert_eq!(written, 4);
        let repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).unwrap();
        assert_eq!(repo.genetic_entity_type(), entity_type);
        assert_eq!(repo.metadata.description, "synthetic fixture");
        assert_eq!(repo.metadata.sample_ids.len(), SAMPLES);
        let spans: Vec<(&str, u32, u32, usize)> = repo
            .metadata
            .file_mappings
            .iter()
            .map(|m| (m.chrom.as_str(), m.min_pos, m.max_pos, m.row_count))
            .collect();
        assert_eq!(spans, [("chr1", 10, 30, 3), ("chr2", 50, 50, 1)]);
        let stored: Vec<(String, Vec<u32>, Vec<u32>, Vec<u32>)> = repo
            .stream_variants(0, None)
            .unwrap()
            .flat_map(Result::unwrap)
            .map(|g| {
                (
                    g.variant_id,
                    g.hets.to_vec(),
                    g.encoded_homs.to_vec(),
                    g.missings.to_vec(),
                )
            })
            .collect();
        assert_eq!(
            stored,
            [
                ("y".to_owned(), vec![0], vec![], vec![1]),
                ("a".to_owned(), vec![], vec![4], vec![5]),
                ("z".to_owned(), vec![2], vec![3], vec![]),
                ("b".to_owned(), vec![1], vec![], vec![]),
            ]
        );
    }
}

#[test]
fn a_chromosome_that_cannot_name_a_partition_cannot_be_built() {
    for chrom in ["", "a/b", "chr 1", "__HIVE_DEFAULT_PARTITION__"] {
        let error = try_row("bad", chrom, 20, &[3], &[], &[]).unwrap_err();

        assert!(
            matches!(
                error.kind(),
                SyntheticWriteErrorKind::InvalidChromosome { id, .. } if id == "bad"
            ),
            "{chrom:?}: {error}"
        );
        assert!(
            error.source().is_some(),
            "{chrom:?}: the reason is the source"
        );
    }
}

#[test]
fn a_sample_in_two_slots_cannot_be_built() {
    let cases: [(&[u32], &[u32], &[u32], &str); 3] = [
        (&[3], &[3], &[], "hets and encoded_homs share 1"),
        (&[3], &[], &[3], "hets and missings share 1"),
        (&[], &[3], &[3], "encoded_homs and missings share 1"),
    ];
    for (hets, homs, missings, pair) in cases {
        let error = try_row("bad", "chr1", 20, hets, homs, missings).unwrap_err();

        assert!(
            matches!(error.kind(), SyntheticWriteErrorKind::OverlappingSlots(_)),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("`bad`") && message.contains(pair),
            "{message}"
        );
    }
}

#[test]
fn zero_rows_are_refused_and_create_no_dataset() {
    let (error, created) = refusal(Vec::new());

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::NoRows { .. }),
        "{error}"
    );
    assert!(!created);
}

#[test]
fn a_sample_index_outside_the_header_is_refused_and_creates_no_dataset() {
    let outside = SAMPLES as u32;
    for (hets, homs, missings) in [
        (&[outside][..], &[][..], &[][..]),
        (&[][..], &[outside][..], &[][..]),
        (&[][..], &[][..], &[outside][..]),
    ] {
        let (error, created) = refusal(vec![
            valid("ok"),
            row("bad", "chr1", 20, hets, homs, missings),
        ]);

        assert!(
            matches!(
                error.kind(),
                SyntheticWriteErrorKind::OutsideSamples { id, index, samples: SAMPLES, .. }
                    if id == "bad" && *index == outside
            ),
            "{error}"
        );
        assert!(!created);
    }
}

/// Two definitions that resolve to one id would be stored as two rows a
/// reader cannot tell apart.
#[test]
fn a_repeated_id_is_refused_and_creates_no_dataset() {
    let (error, created) = refusal(vec![
        valid("same"),
        row("other", "chr2", 5, &[4], &[], &[]),
        row("same", "chr3", 7, &[5], &[], &[]),
    ]);

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::DuplicateId { id, .. } if id == "same"),
        "{error}"
    );
    assert!(!created);
}

#[test]
fn of_two_refused_rows_the_first_in_input_order_is_reported() {
    let outside = SAMPLES as u32;
    let (error, _) = refusal(vec![
        valid("a"),
        row("b", "chr1", 20, &[outside], &[], &[]),
        valid("a"),
    ]);
    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::OutsideSamples { id, .. } if id == "b"),
        "{error}"
    );

    let (error, _) = refusal(vec![
        valid("a"),
        valid("a"),
        row("b", "chr1", 20, &[outside], &[], &[]),
    ]);
    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::DuplicateId { id, .. } if id == "a"),
        "{error}"
    );
}

/// Listing `chrom=chr2` fails, so chr2's plan fails after chr1's succeeds.
#[test]
fn a_planning_failure_on_a_later_chromosome_writes_nothing() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    let storage = Arc::new(FaultyStorage::failing(
        StorageOp::ListDirectory,
        "chrom=chr2",
    ));
    let admitted =
        SyntheticDatasetOutput::admit(output.to_str().unwrap(), WriteMode::ErrorIfExists, LABEL)
            .unwrap();

    let error = SyntheticDatasetWriter::survey(&admitted, storage)
        .unwrap()
        .write(
            header(GeneticEntityType::GeneBurden),
            vec![valid("ok"), row("late", "chr2", 20, &[3], &[], &[])],
        )
        .expect_err("chr2's plan must fail");

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::Storage(_)),
        "{error}"
    );
    assert!(!output.exists(), "no part of chr1 may be written");
}

#[test]
fn an_overwrite_retires_the_chromosomes_its_rows_lack() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    write(
        &output,
        WriteMode::ErrorIfExists,
        vec![valid("old1"), row("old2", "chr2", 5, &[4], &[], &[])],
    )
    .unwrap();

    let written = write(&output, WriteMode::Overwrite, vec![valid("new1")]).unwrap();

    assert_eq!(written, 1);
    assert_eq!(stored_ids(&output), ["new1"]);
    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).unwrap();
    let parts: Vec<&str> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.file_path.as_str())
        .collect();
    assert_eq!(parts, ["chrom=chr1/part-1.parquet"]);
    assert!(!output.join("chrom=chr1/part-0.parquet").exists());
    assert!(!output.join("chrom=chr2").exists());
}

#[test]
fn an_existing_dataset_is_refused_under_error_if_exists_at_survey() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    write(&output, WriteMode::ErrorIfExists, vec![valid("ok")]).unwrap();

    let error = writer(&output, WriteMode::ErrorIfExists)
        .err()
        .expect("an existing dataset must be refused");

    assert!(
        matches!(
            error.kind(),
            SyntheticWriteErrorKind::ExistingOutput {
                found: "a synthetic dataset",
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn a_cancelled_write_is_refused_as_cancelled_and_writes_nothing() {
    let Some(cancel) = CancelChild::enter(
        "synthetic_dataset::tests::a_cancelled_write_is_refused_as_cancelled_and_writes_nothing",
    ) else {
        return;
    };
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    let writer = writer(&output, WriteMode::ErrorIfExists).unwrap();
    cancel.request();

    let error = writer
        .write(header(GeneticEntityType::GeneBurden), vec![valid("ok")])
        .expect_err("a cancelled write");

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::Cancelled(_)),
        "{error}"
    );
    assert!(error
        .source()
        .is_some_and(|source| source.is::<empiroar_core::cancel::Cancelled>()));
    assert!(!output.exists());
}

fn surveyed(
    output: &Path,
    mode: WriteMode,
    storage: Arc<dyn StorageBackend>,
) -> SyntheticDatasetWriter {
    let admitted = SyntheticDatasetOutput::admit(output.to_str().unwrap(), mode, LABEL).unwrap();
    SyntheticDatasetWriter::survey(&admitted, storage).unwrap()
}

/// A two-chromosome dataset at `output`.
fn dataset_at(output: &Path) {
    write(
        output,
        WriteMode::ErrorIfExists,
        vec![valid("a"), row("b", "chr2", 5, &[4], &[], &[])],
    )
    .unwrap();
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// A `.claim`-only and an empty chromosome directory hold no part, so no
/// write plan would replace them; retire removes them too.
#[test]
fn retire_removes_the_catalog_and_every_chromosome_directory_and_nothing_else() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    dataset_at(&output);
    std::fs::create_dir_all(output.join("chrom=chrY")).unwrap();
    std::fs::write(output.join("chrom=chrY/.claim"), b"").unwrap();
    std::fs::create_dir_all(output.join("chrom=chrZ")).unwrap();
    std::fs::create_dir_all(output.join("_reserved")).unwrap();
    std::fs::write(output.join("_reserved/keep.txt"), b"kept").unwrap();
    let storage = Arc::new(FaultyStorage::counting());

    surveyed(&output, WriteMode::Overwrite, storage.clone())
        .retire()
        .unwrap();

    assert_eq!(entries(&output), ["_reserved"]);
    assert!(output.join("_reserved/keep.txt").is_file());
    // The survey's root listing, then one per chromosome.
    assert_eq!(storage.listings.load(Ordering::Relaxed), 1 + 4);
    writer(&output, WriteMode::ErrorIfExists).expect("no dataset is left to refuse");
}

/// A dataset another run commits after the survey is not this retire's to
/// remove, whichever mode admitted it.
#[test]
fn retire_leaves_a_dataset_committed_after_the_survey() {
    for mode in [WriteMode::ErrorIfExists, WriteMode::Overwrite] {
        let dir = tempdir().unwrap();
        let output = dir.path().join("out.roar");
        let retiring = surveyed(&output, mode, Arc::new(LocalStorageBackend::new()));
        dataset_at(&output);
        let before = entries(&output);

        retiring.retire().unwrap();

        assert_eq!(entries(&output), before, "{mode:?}");
        assert_eq!(stored_ids(&output), ["a", "b"], "{mode:?}");
    }
}

/// The survey sees only an interrupted run's chr1 parts. Another run then
/// commits a dataset whose chr1 parts sit in that directory; removing it would
/// leave that catalog pointing at missing parts.
#[test]
fn a_dataset_committed_over_surveyed_leftovers_refuses_the_retire() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    std::fs::create_dir_all(output.join("chrom=chr1")).unwrap();
    std::fs::write(output.join("chrom=chr1/part-0.parquet"), b"partial").unwrap();
    let retiring = writer(&output, WriteMode::Overwrite).unwrap();
    write(
        &output,
        WriteMode::Overwrite,
        vec![valid("a"), row("b", "chr1", 20, &[4], &[], &[])],
    )
    .unwrap();

    let error = retiring
        .retire()
        .expect_err("the new dataset must be refused");

    assert!(
        matches!(
            error.kind(),
            SyntheticWriteErrorKind::CommittedDuringRun { .. }
        ),
        "{error}"
    );
    assert_eq!(stored_ids(&output), ["a", "b"]);
}

#[test]
fn a_catalog_that_cannot_be_removed_fails_the_retire_and_keeps_every_part() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    dataset_at(&output);
    let failing = Arc::new(FaultyStorage::failing(
        StorageOp::RemoveFile,
        "metadata.json",
    ));

    let error = surveyed(&output, WriteMode::Overwrite, failing)
        .retire()
        .expect_err("the catalog removal fails");

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::Storage(_)),
        "{error}"
    );
    assert!(error.to_string().starts_with("synth: "), "{error}");
    assert_eq!(stored_ids(&output), ["a", "b"]);
}

#[test]
fn retire_removes_the_uncommitted_parts_of_an_interrupted_run() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    std::fs::create_dir_all(output.join("chrom=chr1")).unwrap();
    std::fs::write(output.join("chrom=chr1/part-0.parquet"), b"partial").unwrap();

    writer(&output, WriteMode::Overwrite)
        .unwrap()
        .retire()
        .unwrap();

    assert!(entries(&output).is_empty());
}

#[test]
fn retire_of_an_output_that_does_not_exist_creates_nothing() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");

    writer(&output, WriteMode::Overwrite)
        .unwrap()
        .retire()
        .unwrap();

    assert!(!output.exists());
}

#[test]
fn a_cancelled_retire_removes_nothing() {
    let Some(cancel) =
        CancelChild::enter("synthetic_dataset::tests::a_cancelled_retire_removes_nothing")
    else {
        return;
    };
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    dataset_at(&output);
    let retiring = writer(&output, WriteMode::Overwrite).unwrap();
    cancel.request();

    let error = retiring.retire().expect_err("a cancelled retire");

    assert!(
        matches!(error.kind(), SyntheticWriteErrorKind::Cancelled(_)),
        "{error}"
    );
    // Reading the dataset back polls the flag too.
    empiroar_core::cancel::reset_cancel();
    assert_eq!(stored_ids(&output), ["a", "b"]);
}

/// Once the catalog is gone the retire has succeeded; a part it cannot remove
/// is left for the next survey to report.
#[test]
fn a_part_that_cannot_be_removed_after_the_catalog_is_reported_by_the_next_survey() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("out.roar");
    dataset_at(&output);
    let failing = Arc::new(FaultyStorage::failing(StorageOp::RemoveFile, ".parquet"));

    surveyed(&output, WriteMode::Overwrite, failing)
        .retire()
        .unwrap();

    assert!(!output.join("metadata.json").exists());
    let error = writer(&output, WriteMode::ErrorIfExists)
        .err()
        .expect("the leftover parts must be refused");
    assert!(
        matches!(
            error.kind(),
            SyntheticWriteErrorKind::ExistingOutput {
                found: "the uncommitted parts of an earlier run that did not finish",
                ..
            }
        ),
        "{error}"
    );
}
