//! The writer, checked by reading its output back through the reader and by
//! inspecting the bytes it produced.

use std::sync::Arc;

use croaring::Bitmap;
use empiroar_bgen::plan::{BgenIngestPlan, BgenPlanOptions};
use empiroar_bgen::sample_file::{parse_sample_file, render_sample_file};
use empiroar_bgen::source::BgenGenotypeSource;
use empiroar_bgen::spec::Compression;
use empiroar_bgen::write::{BgenWriteOptions, BgenWriter};
use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;
use empiroar_genotype_io::sidecar::SidecarPolicy;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use tempfile::TempDir;

fn storage() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

fn probability_decode() -> empiroar_bgen::BgenDecodeOptions {
    use empiroar_core::hard_call_rule::HardCallChoice;
    empiroar_bgen::BgenDecodeOptions {
        hard_calls: Some(
            empiroar_bgen::semantics::resolve_hard_calls(
                "out.bgen",
                Some(HardCallChoice::Probability {
                    min_probability: 0.9,
                }),
            )
            .unwrap(),
        ),
        ..Default::default()
    }
}

fn bitmap(values: &[u32]) -> Bitmap {
    let mut b = Bitmap::new();
    b.add_many(values);
    b
}

/// One read-back row: `(id, hets, hom-alts, missings)`.
type RoundTripRow = (String, Vec<u32>, Vec<u32>, Vec<u32>);

/// Write a two-variant BGEN whose four samples cover all four call classes, then
/// read it back through the production source.
fn round_trip(compression: Compression, bits: u8) -> Vec<RoundTripRow> {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.bgen");
    let samples: Vec<String> = ["s0", "s1", "s2", "s3"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    let mut writer = BgenWriter::create(
        &path.to_string_lossy(),
        &samples,
        BgenWriteOptions { compression, bits },
        storage(),
    )
    .unwrap();
    // sample 0 hom-ref, 1 het, 2 hom-alt, 3 missing.
    writer
        .write_variant(
            "chr1",
            100,
            "chr1:100:A:G",
            "A",
            "G",
            &bitmap(&[1]),
            &bitmap(&[2]),
            &bitmap(&[3]),
        )
        .unwrap();
    writer
        .write_variant(
            "chr1",
            200,
            "chr1:200:C:T",
            "C",
            "T",
            &bitmap(&[2]),
            &bitmap(&[0]),
            &bitmap(&[1]),
        )
        .unwrap();
    let (_, written) = writer.finish().unwrap();
    assert_eq!(written, 2);

    let options = BgenPlanOptions {
        decode: probability_decode(),
        stride: 1000,
        sidecar: SidecarPolicy::Off,
        ..BgenPlanOptions::default()
    };
    let plan = Arc::new(
        BgenIngestPlan::build(&path.to_string_lossy(), &options, &storage())
            .expect("the written file must plan"),
    );
    assert_eq!(plan.sample_ids(), &["s0", "s1", "s2", "s3"]);

    let source = BgenGenotypeSource::open(plan);
    let batch = source.next_batch("chr1", 0, 10).unwrap();
    batch
        .rows
        .iter()
        .map(|row| {
            (
                row.metadata().id.clone(),
                row.genotype().hets.to_vec(),
                row.genotype().encoded_homs.to_vec(),
                row.genotype().missings.to_vec(),
            )
        })
        .collect()
}

/// The load-bearing property: hard calls survive a write and a read unchanged,
/// with all four classes distinct so an inversion cannot hide.
#[test]
fn written_hard_calls_read_back_identically() {
    for compression in [Compression::None, Compression::Zlib, Compression::Zstd] {
        let rows = round_trip(compression, 8);
        assert_eq!(rows.len(), 2, "{compression:?}");
        assert_eq!(
            rows[0],
            ("chr1:100:A:G".to_string(), vec![1], vec![2], vec![3]),
            "{compression:?}"
        );
        assert_eq!(
            rows[1],
            ("chr1:200:C:T".to_string(), vec![2], vec![0], vec![1]),
            "{compression:?}"
        );
    }
}

#[test]
fn every_supported_bit_depth_round_trips() {
    for bits in [1u8, 2, 5, 8, 16, 31, 32] {
        let rows = round_trip(Compression::Zlib, bits);
        assert_eq!(
            rows[0],
            ("chr1:100:A:G".to_string(), vec![1], vec![2], vec![3]),
            "bits {bits}"
        );
    }
}

/// The header's variant count is not known until the last variant is written, so
/// it is patched by seeking back to byte 8. A writer that forgot would leave a
/// file every reader treats as empty.
#[test]
fn the_variant_count_is_patched_into_the_header_on_finish() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("patched.bgen");
    let samples = vec!["a".to_string(), "b".to_string()];

    let mut writer = BgenWriter::create(
        &path.to_string_lossy(),
        &samples,
        BgenWriteOptions::default(),
        storage(),
    )
    .unwrap();
    for i in 0..7u32 {
        writer
            .write_variant(
                "chr1",
                100 + i,
                &format!("chr1:{}:A:G", 100 + i),
                "A",
                "G",
                &bitmap(&[0]),
                &bitmap(&[]),
                &bitmap(&[1]),
            )
            .unwrap();
    }
    writer.finish().unwrap();

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        7,
        "byte 8 carries M, and it must be the count actually written"
    );
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 2);
    assert_eq!(&bytes[16..20], b"bgen");
}

#[test]
fn the_writer_embeds_sample_identifiers_so_no_sibling_file_is_needed() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("embedded.bgen");
    let samples = vec!["alpha".to_string(), "beta".to_string()];
    let mut writer = BgenWriter::create(
        &path.to_string_lossy(),
        &samples,
        BgenWriteOptions::default(),
        storage(),
    )
    .unwrap();
    writer
        .write_variant(
            "chr1",
            1,
            "chr1:1:A:G",
            "A",
            "G",
            &bitmap(&[0]),
            &bitmap(&[]),
            &bitmap(&[]),
        )
        .unwrap();
    writer.finish().unwrap();

    let options = BgenPlanOptions {
        decode: probability_decode(),
        stride: 1000,
        sidecar: SidecarPolicy::Off,
        ..BgenPlanOptions::default()
    };
    let plan = BgenIngestPlan::build(&path.to_string_lossy(), &options, &storage()).unwrap();
    assert_eq!(plan.sample_ids(), &["alpha", "beta"]);
    assert_eq!(
        plan.sample_identity(),
        empiroar_bgen::report::SampleIdentitySource::Embedded,
        "no .sample file should be needed to name this cohort"
    );
}

#[test]
fn a_bit_depth_outside_one_to_thirty_two_is_refused_before_the_file_is_created() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("never.bgen");
    let result = BgenWriter::create(
        &path.to_string_lossy(),
        &["a".to_string()],
        BgenWriteOptions {
            compression: Compression::Zlib,
            bits: 33,
        },
        storage(),
    );
    let err = match result {
        Ok(_) => panic!("33 bits is not a legal depth"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("--bgen-bits"), "{err}");
    assert!(
        !path.exists(),
        "a rejected configuration must not leave a zero-byte file where the caller's \
         previous export was"
    );
}

// ---------------------------------------------------------------------------
// The Oxford .sample companion
// ---------------------------------------------------------------------------

#[test]
fn a_rendered_sample_file_parses_back_to_the_same_identifiers() {
    let ids = vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
    let rendered = render_sample_file(&ids);
    let parsed = parse_sample_file(rendered.as_bytes()).unwrap();
    assert_eq!(parsed, ids);
}

#[test]
fn a_sample_file_prefers_the_id_two_column() {
    let text = "ID_1 ID_2 missing\n0 0 0\nfam1 person1 0\nfam2 person2 0\n";
    assert_eq!(
        parse_sample_file(text.as_bytes()).unwrap(),
        vec!["person1", "person2"]
    );
}

#[test]
fn a_sample_file_falls_back_to_id_one() {
    let text = "ID_1 missing\n0 0\nperson1 0\nperson2 0\n";
    assert_eq!(
        parse_sample_file(text.as_bytes()).unwrap(),
        vec!["person1", "person2"]
    );
}

/// The type line is what distinguishes a real `.sample` from a plain ID list, so
/// a missing one has to be an error rather than a row silently read as data.
#[test]
fn a_sample_file_without_a_type_line_is_refused() {
    let err = parse_sample_file("ID_1 ID_2 missing\n".as_bytes())
        .expect_err("one header line is not an Oxford .sample");
    assert!(err.to_string().contains("type line"), "{err}");
}

#[test]
fn a_sample_file_with_no_identifier_column_is_refused() {
    let err = parse_sample_file("foo bar\n0 0\nx y\n".as_bytes())
        .expect_err("neither ID_1 nor ID_2 is present");
    assert!(err.to_string().contains("ID_1"), "{err}");
}

#[test]
fn a_sample_file_with_no_samples_is_refused() {
    let err = parse_sample_file("ID_1 ID_2 missing\n0 0 0\n".as_bytes())
        .expect_err("header lines alone are not a cohort");
    assert!(err.to_string().contains("no samples"), "{err}");
}
