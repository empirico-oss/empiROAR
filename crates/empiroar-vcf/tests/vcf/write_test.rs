//! The write half: header policy, encoder selection, and GT rendering.
//!
//! These replace four tests that were deleted with the hand-rolled formatter
//! they covered (`test_vcf_header_format` and friends asserted the exact text
//! `write_vcf_header` produced). The assertions here are deliberately about what
//! a *reader* sees rather than about byte layout, because that is the property
//! the change was for: the retired writer emitted no `##contig` and no
//! `##reference`, so its output could not be indexed or read as BCF, and no test
//! of its own text could have noticed.
//!
//! Every round trip below reads the file back through noodles instead of
//! grepping it. For BCF that is not a stylistic choice — there is no text to
//! grep, and a wrong contig index or string map is invisible until something
//! decodes it.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Write};

use croaring::Bitmap;
use empiroar_genotype_io::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};
use empiroar_vcf::write::{
    build_record, contig_lengths_from_fai, create_variant_sink, header_from_dataset, SinkFormat,
    VcfWriteError, VcfWriteOptions,
};
use noodles::vcf::variant::record::AlternateBases as _;
use noodles::vcf::variant::RecordBuf;
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn mapping(chrom: &str, min_pos: u32, max_pos: u32, file_path: &str) -> ChromosomeFileMapping {
    ChromosomeFileMapping {
        chrom: chrom.to_string(),
        min_pos,
        max_pos,
        file_path: file_path.to_string(),
        row_count: 1,
    }
}

/// A dataset whose `file_mappings` deliberately arrive out of chromosome order
/// and with a duplicated chromosome, since deduplication and ordering are two of
/// the three things `header_from_dataset` does with them.
fn metadata(chroms: &[&str]) -> ParquetDatasetMetadata {
    let file_mappings = chroms
        .iter()
        .enumerate()
        .map(|(i, chrom)| mapping(chrom, 100, 200, &format!("chrom={chrom}/part-{i}.parquet")))
        .collect();
    ParquetDatasetMetadata {
        total_sample_count: 2,
        total_entity_count: chroms.len(),
        sample_ids: vec!["s0".to_string(), "s1".to_string()],
        description: "test".to_string(),
        file_mappings,
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "test".to_string(),
        last_updated_utc: String::new(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::Variant,
        hard_calls: None,
    }
}

fn samples(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

fn bitmap(indices: &[u32]) -> Bitmap {
    let mut b = Bitmap::new();
    for i in indices {
        b.add(*i);
    }
    b
}

// ---------------------------------------------------------------------------
// SinkFormat::from_uri
// ---------------------------------------------------------------------------

#[test]
fn from_uri_recognises_every_supported_extension() {
    for (uri, expected) in [
        ("out.vcf", SinkFormat::Vcf),
        ("out.vcf.gz", SinkFormat::VcfBgzf),
        ("out.vcf.bgz", SinkFormat::VcfBgzf),
        ("out.bcf", SinkFormat::Bcf),
        ("out.bcf.gz", SinkFormat::Bcf),
        // Case, directories, and object-store schemes must not change the answer.
        ("OUT.VCF.GZ", SinkFormat::VcfBgzf),
        ("/a/b/cohort.chr1.vcf.gz", SinkFormat::VcfBgzf),
        ("s3://bucket/cohort/out.bcf", SinkFormat::Bcf),
        ("gs://bucket/out.vcf", SinkFormat::Vcf),
    ] {
        assert_eq!(SinkFormat::from_uri(uri), Some(expected), "{uri}");
    }
}

/// The absence of a default is the point: silently writing uncompressed text to
/// a name that promised compression is the failure this refuses.
#[test]
fn from_uri_refuses_to_guess_an_unrecognised_extension() {
    for uri in [
        "out.vcf.zst",
        "out.vcf.bz2",
        "out",
        "out.txt",
        "out.gz",
        // A directory whose *name* ends in .vcf is not an extension on the object.
        "/data/cohort.vcf/part-0",
    ] {
        assert_eq!(SinkFormat::from_uri(uri), None, "{uri}");
    }
}

/// A query string or fragment on an object-store URI sits after the object name
/// and must not hide the extension.
#[test]
fn from_uri_ignores_a_query_string_or_fragment() {
    assert_eq!(
        SinkFormat::from_uri("s3://bucket/out.vcf.gz?versionId=abc"),
        Some(SinkFormat::VcfBgzf)
    );
    assert_eq!(
        SinkFormat::from_uri("https://host/out.bcf#frag"),
        Some(SinkFormat::Bcf)
    );
}

// ---------------------------------------------------------------------------
// header_from_dataset
// ---------------------------------------------------------------------------

#[test]
fn the_header_declares_one_contig_per_chromosome_in_canonical_order() {
    // Duplicated chr1 (two part files) and a deliberately unsorted input, so the
    // test exercises both the dedup and the ordering.
    let md = metadata(&["chr10", "chr1", "chrX", "chr1", "chr2"]);
    let header = header_from_dataset(&md, &samples(2), &VcfWriteOptions::default()).unwrap();

    let contigs: Vec<&str> = header.contigs().keys().map(|k| k.as_ref()).collect();
    assert_eq!(contigs, vec!["chr1", "chr2", "chr10", "chrX"]);
}

#[test]
fn the_header_declares_gt_and_the_sample_columns() {
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(3), &VcfWriteOptions::default()).unwrap();

    assert!(header.formats().get("GT").is_some(), "GT must be declared");
    let names: Vec<&str> = header.sample_names().iter().map(String::as_str).collect();
    assert_eq!(names, vec!["s0", "s1", "s2"]);
}

/// The `#CHROM` line must follow the **post-filter** sample order the records
/// are written in, not `metadata.sample_ids`. If it followed the metadata, a
/// sample subset would file every genotype under the wrong person.
#[test]
fn the_sample_columns_follow_the_filtered_order_not_the_metadata() {
    let mut md = metadata(&["chr1"]);
    md.sample_ids = vec!["a".into(), "b".into(), "c".into()];
    let filtered = vec!["c".to_string(), "a".to_string()];

    let header = header_from_dataset(&md, &filtered, &VcfWriteOptions::default()).unwrap();
    let names: Vec<&str> = header.sample_names().iter().map(String::as_str).collect();
    assert_eq!(names, vec!["c", "a"]);
}

#[test]
fn contig_lengths_are_stamped_only_when_supplied() {
    let md = metadata(&["chr1", "chr2"]);

    let without = header_from_dataset(&md, &samples(2), &VcfWriteOptions::default()).unwrap();
    assert_eq!(without.contigs().get("chr1").unwrap().length(), None);

    let options = VcfWriteOptions {
        contig_lengths: Some(HashMap::from([("chr1".to_string(), 248_956_422usize)])),
        ..Default::default()
    };
    let with = header_from_dataset(&md, &samples(2), &options).unwrap();
    assert_eq!(
        with.contigs().get("chr1").unwrap().length(),
        Some(248_956_422)
    );
    // chr2 had no entry, so it is still declared but carries no length: a wrong
    // length is worse than a missing one.
    assert_eq!(with.contigs().get("chr2").unwrap().length(), None);
}

#[test]
fn reference_is_stamped_only_when_supplied() {
    let md = metadata(&["chr1"]);

    let without =
        render_header(&header_from_dataset(&md, &samples(2), &VcfWriteOptions::default()).unwrap());
    assert!(
        !without.contains("##reference"),
        "no --reference means no ##reference line: {without}"
    );

    let options = VcfWriteOptions {
        reference: Some("/ref/GRCh38.fa".to_string()),
        ..Default::default()
    };
    let with = render_header(&header_from_dataset(&md, &samples(2), &options).unwrap());
    assert!(with.contains("##reference=/ref/GRCh38.fa"), "{with}");
}

/// A `##reference` line must not cost the rest of the header.
///
/// The insert that adds it returns a `Result`, and its error arm has to hand back
/// *some* builder. An arm that rebuilt an empty one would drop every `##contig`
/// and the `##FORMAT=<ID=GT>` — and for a BCF destination a contig-less header
/// cannot even encode `CHROM`, so the whole file would be unwritable. The arm is
/// unreachable through noodles' current key model, which is exactly why nothing
/// else would catch it regressing.
#[test]
fn stamping_a_reference_keeps_the_contigs_and_the_format_declaration() {
    let md = metadata(&["chr1", "chr2"]);
    let options = VcfWriteOptions {
        reference: Some("/ref/GRCh38.fa".to_string()),
        contig_lengths: Some(HashMap::from([("chr1".to_string(), 248_956_422usize)])),
        ..Default::default()
    };

    let header = header_from_dataset(&md, &samples(2), &options).unwrap();

    let contigs: Vec<&str> = header.contigs().keys().map(|k| k.as_ref()).collect();
    assert_eq!(contigs, vec!["chr1", "chr2"]);
    assert_eq!(
        header.contigs().get("chr1").unwrap().length(),
        Some(248_956_422)
    );
    assert!(header.formats().get("GT").is_some(), "GT must survive");
    let rendered = render_header(&header);
    assert!(
        rendered.contains("##reference=/ref/GRCh38.fa"),
        "{rendered}"
    );
}

/// A duplicate sample ID is refused rather than written.
///
/// The header holds sample names in an index *set*, so the duplicate collapses to
/// one column while `build_record` keeps emitting one genotype per entry of the
/// write order — a file whose columns are shifted against their names from the
/// duplicate onward, with a header and a record count that both look fine.
#[test]
fn a_duplicate_sample_id_is_refused() {
    let md = metadata(&["chr1"]);
    let duplicated = vec!["s0".to_string(), "s1".to_string(), "s0".to_string()];

    let err = header_from_dataset(&md, &duplicated, &VcfWriteOptions::default())
        .expect_err("a duplicated sample ID must be refused");
    assert!(
        matches!(&err, VcfWriteError::DuplicateSampleId { sample_id } if sample_id == "s0"),
        "{err}"
    );
}

#[test]
fn a_dataset_with_no_samples_is_refused() {
    let md = metadata(&["chr1"]);
    let err = header_from_dataset(&md, &[], &VcfWriteOptions::default())
        .expect_err("a sample-less export must be refused");
    assert!(matches!(err, VcfWriteError::NoSamples), "{err}");
}

/// A tab or newline in a name ends the field it sits in, shifting every column
/// after it against its sample. That is silent corruption, not a parse error, so
/// it is caught here rather than left to the reader.
#[test]
fn a_name_that_would_shift_the_columns_is_refused() {
    let md = metadata(&["chr1"]);

    for bad in ["chr1\tX", "chr 1", "chr1\n", "", "chr,1", "chr<1>"] {
        let mut md = md.clone();
        md.file_mappings = vec![mapping(bad, 100, 200, "part-0.parquet")];
        let err = header_from_dataset(&md, &samples(2), &VcfWriteOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("contig ID"), "for {bad:?}: {err}");
    }

    for bad in ["s0\ts1", "s 0", "s0\n", ""] {
        let err = header_from_dataset(&md, &[bad.to_string()], &VcfWriteOptions::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("column name"), "for {bad:?}: {err}");
    }
}

// ---------------------------------------------------------------------------
// build_record
// ---------------------------------------------------------------------------

/// The full genotype vocabulary in one record, rendered through noodles.
///
/// The `0/0` case is the one worth stating: hom-ref is *implicit* in ROAR (a
/// sample in none of the three bitmaps), so it is produced by absence rather
/// than by a stored value.
#[test]
fn every_genotype_renders_unphased() {
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(4), &VcfWriteOptions::default()).unwrap();

    let record = build_record(
        "chr1",
        100,
        "chr1:100:A:G",
        "A",
        "G",
        &bitmap(&[1]), // s1 het
        &bitmap(&[2]), // s2 hom-alt
        &bitmap(&[3]), // s3 missing
        4,             // s0 falls through to hom-ref
    )
    .unwrap();

    let line = render_one(&header, &record);
    let fields: Vec<&str> = line.split('\t').collect();
    assert_eq!(&fields[9..], &["0/0", "0/1", "1/1", "./."], "{line}");
    // Unphased, so no `|` anywhere -- and no leading separator either, which is
    // what a naive "join alleles with the phasing char" writer would emit.
    assert!(!line.contains('|'), "{line}");
    assert!(!fields[9].starts_with('/'), "{line}");
}

#[test]
fn the_fixed_columns_carry_the_dataset_values() {
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    let record = build_record(
        "chr1",
        12_345,
        "chr1:12345:A:GT",
        "A",
        "GT",
        &Bitmap::new(),
        &Bitmap::new(),
        &Bitmap::new(),
        1,
    )
    .unwrap();

    let fields: Vec<String> = render_one(&header, &record)
        .split('\t')
        .map(str::to_string)
        .collect();
    assert_eq!(fields[0], "chr1");
    assert_eq!(fields[1], "12345");
    assert_eq!(fields[2], "chr1:12345:A:GT");
    assert_eq!(fields[3], "A");
    assert_eq!(fields[4], "GT");
    assert_eq!(fields[8], "GT", "the FORMAT column");
}

/// A placeholder ID or ALT becomes an *omitted* field, which noodles renders as
/// `.`. Writing the literal string `"."` as an ID would make it a real ID.
#[test]
fn a_placeholder_id_or_alt_is_omitted_rather_than_written() {
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    for (id, alt) in [(".", "."), ("", "")] {
        let record = build_record(
            "chr1",
            100,
            id,
            "A",
            alt,
            &Bitmap::new(),
            &Bitmap::new(),
            &Bitmap::new(),
            1,
        )
        .unwrap();
        assert!(record.ids().as_ref().is_empty(), "id {id:?} must be empty");
        assert!(
            record.alternate_bases().is_empty(),
            "alt {alt:?} must be empty"
        );

        let fields: Vec<String> = render_one(&header, &record)
            .split('\t')
            .map(str::to_string)
            .collect();
        assert_eq!(fields[2], ".");
        assert_eq!(fields[4], ".");
    }
}

/// POS 0 is reserved for a telomere and this writer never emits one, so a zero
/// position is a bug upstream and must not become a silently shifted coordinate.
#[test]
fn position_zero_is_refused() {
    let err = build_record(
        "chr1",
        0,
        "chr1:0:A:G",
        "A",
        "G",
        &Bitmap::new(),
        &Bitmap::new(),
        &Bitmap::new(),
        1,
    )
    .expect_err("POS 0 must be refused")
    .to_string();
    assert!(err.contains("POS 0"), "{err}");
    assert!(err.contains("telomere"), "{err}");
}

// ---------------------------------------------------------------------------
// The sinks
// ---------------------------------------------------------------------------

/// One record written and read back through every encoding.
///
/// The BCF arm is the one that could not exist before: the retired writer had no
/// binary path, and BCF is unwritable without the `##contig` lines whose absence
/// this change fixed — its records address contigs by header index.
#[test]
fn every_encoding_round_trips_through_a_noodles_reader() {
    let dir = TempDir::new().unwrap();
    let md = metadata(&["chr1", "chr2"]);
    let header = header_from_dataset(&md, &samples(3), &VcfWriteOptions::default()).unwrap();
    let records = [
        build_record(
            "chr1",
            100,
            "chr1:100:A:G",
            "A",
            "G",
            &bitmap(&[0]),
            &bitmap(&[1]),
            &bitmap(&[2]),
            3,
        )
        .unwrap(),
        // chr2 exercises the contig index rather than always resolving to 0.
        build_record(
            "chr2",
            250,
            "chr2:250:C:T",
            "C",
            "T",
            &Bitmap::new(),
            &bitmap(&[0, 1, 2]),
            &Bitmap::new(),
            3,
        )
        .unwrap(),
    ];

    for name in ["out.vcf", "out.vcf.gz", "out.bcf"] {
        let path = dir.path().join(name).to_str().unwrap().to_string();
        let mut sink = create_variant_sink(&path, &VcfWriteOptions::default()).unwrap();
        sink.write_header(&header).unwrap();
        for record in &records {
            sink.write_record(&header, record).unwrap();
        }
        sink.finish().unwrap();

        let (read_header, read_records) = read_back(&path);
        assert_eq!(
            read_header.sample_names().len(),
            3,
            "{name}: sample columns"
        );
        assert_eq!(read_header.contigs().len(), 2, "{name}: contigs");
        assert_eq!(read_records.len(), 2, "{name}: records");
        assert_eq!(
            read_records[0].reference_sequence_name(),
            "chr1",
            "{name}: first record's contig"
        );
        assert_eq!(
            read_records[1].reference_sequence_name(),
            "chr2",
            "{name}: second record's contig"
        );
        let fields = render_one(&read_header, &read_records[0]);
        let fields: Vec<&str> = fields.split('\t').collect();
        assert_eq!(&fields[9..], &["0/1", "1/1", "./."], "{name}: genotypes");
    }
}

/// A `.vcf.gz` must really be BGZF-framed, terminator block included: a plain
/// gzip stream, or one missing the EOF block, is what every reader reports as
/// "file may be truncated". The old writer could not report a failure to write
/// it at all, since `bgzf::io::Writer::Drop` swallows the error.
#[test]
fn a_bgzipped_sink_writes_a_real_bgzf_container() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.vcf.gz").to_str().unwrap().to_string();
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    let mut sink = create_variant_sink(&path, &VcfWriteOptions::default()).unwrap();
    sink.write_header(&header).unwrap();
    sink.finish().unwrap();

    let bytes = std::fs::read(&path).unwrap();
    // The BGZF extra-field marker in the first member's gzip header.
    assert_eq!(&bytes[..4], &[0x1f, 0x8b, 0x08, 0x04], "not BGZF-framed");
    // The 28-byte empty-BGZF-block EOF marker.
    const EOF: [u8; 28] = [
        0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x06, 0x00, 0x42, 0x43, 0x02,
        0x00, 0x1b, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    assert_eq!(
        &bytes[bytes.len() - EOF.len()..],
        &EOF,
        "missing the BGZF EOF block"
    );
}

/// The output appears only at `finish`, and with the mode `File::create` gives a
/// new file rather than the staging file's private `0o600`.
#[test]
fn a_local_sink_publishes_at_finish_with_the_default_file_mode() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.vcf");
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    let mut sink =
        create_variant_sink(path.to_str().unwrap(), &VcfWriteOptions::default()).unwrap();
    sink.write_header(&header).unwrap();
    assert!(!path.exists(), "the output must not appear before finish");
    sink.finish().unwrap();

    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let reference = dir.path().join("reference");
        File::create(&reference).unwrap();
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode();
        assert_eq!(mode(&path), mode(&reference));
    }
}

/// A sink dropped without `finish` is an export that failed after its header:
/// neither the output nor the staging file may remain, in any encoding.
#[test]
fn a_sink_dropped_before_finish_leaves_nothing() {
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();
    for name in ["out.vcf", "out.vcf.gz", "out.bcf"] {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join(name);
        let mut sink =
            create_variant_sink(path.to_str().unwrap(), &VcfWriteOptions::default()).unwrap();
        sink.write_header(&header).unwrap();
        drop(sink);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "{name}");
    }
}

/// `options.format` overrides the extension, which is what lets a caller write
/// BGZF to a name the inference would have read as plain text.
#[test]
fn a_forced_format_overrides_the_extension() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.vcf").to_str().unwrap().to_string();
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    let options = VcfWriteOptions {
        format: Some(SinkFormat::VcfBgzf),
        ..Default::default()
    };
    let mut sink = create_variant_sink(&path, &options).unwrap();
    sink.write_header(&header).unwrap();
    sink.finish().unwrap();

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], &[0x1f, 0x8b, 0x08, 0x04]);
}

#[test]
fn an_unrecognised_extension_is_refused_before_the_file_is_created() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.vcf.zst").to_str().unwrap().to_string();

    // `Box<dyn VariantSink>` is not `Debug`, so `expect_err` is unavailable.
    let err = match create_variant_sink(&path, &VcfWriteOptions::default()) {
        Ok(_) => panic!("an unknown extension must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains(".vcf.gz"),
        "the error must list what it takes: {err}"
    );
    assert!(
        !std::path::Path::new(&path).exists(),
        "refusing must not leave a file behind"
    );
}

/// The sink creates missing parent directories, because the export's output path
/// is a user-supplied URI and failing on a missing directory after decoding the
/// whole dataset would be a needlessly late error.
#[test]
fn a_missing_parent_directory_is_created() {
    let dir = TempDir::new().unwrap();
    let path = dir
        .path()
        .join("nested/deeper/out.vcf")
        .to_str()
        .unwrap()
        .to_string();
    let md = metadata(&["chr1"]);
    let header = header_from_dataset(&md, &samples(1), &VcfWriteOptions::default()).unwrap();

    let mut sink = create_variant_sink(&path, &VcfWriteOptions::default()).unwrap();
    sink.write_header(&header).unwrap();
    sink.finish().unwrap();

    assert!(std::path::Path::new(&path).exists());
}

// ---------------------------------------------------------------------------
// contig_lengths_from_fai
// ---------------------------------------------------------------------------

#[test]
fn fai_lengths_are_read_from_the_first_two_columns() {
    let dir = TempDir::new().unwrap();
    let fasta = dir.path().join("ref.fa");
    std::fs::write(&fasta, ">chr1\nACGT\n").unwrap();
    let mut fai = File::create(dir.path().join("ref.fa.fai")).unwrap();
    // Real `.fai` columns: name, length, offset, line bases, line width.
    write!(
        fai,
        "chr1\t248956422\t112\t60\t61\nchr2\t242193529\t253404903\t60\t61\n"
    )
    .unwrap();
    fai.flush().unwrap();

    let lengths = contig_lengths_from_fai(fasta.to_str().unwrap()).expect("lengths");
    assert_eq!(lengths.get("chr1"), Some(&248_956_422));
    assert_eq!(lengths.get("chr2"), Some(&242_193_529));
    assert_eq!(lengths.len(), 2);
}

/// No `.fai` means no lengths, not an error: `##contig` lines without a length
/// are legal, and indexing a multi-gigabyte FASTA as a side effect of an export
/// is not something a user asked for.
#[test]
fn a_missing_fai_yields_no_lengths_rather_than_an_error() {
    let dir = TempDir::new().unwrap();
    let fasta = dir.path().join("ref.fa");
    std::fs::write(&fasta, ">chr1\nACGT\n").unwrap();

    assert!(contig_lengths_from_fai(fasta.to_str().unwrap()).is_none());
}

#[test]
fn a_malformed_fai_line_is_skipped_rather_than_poisoning_the_rest() {
    let dir = TempDir::new().unwrap();
    let fasta = dir.path().join("ref.fa");
    std::fs::write(&fasta, ">chr1\nACGT\n").unwrap();
    std::fs::write(
        dir.path().join("ref.fa.fai"),
        "chr1\tnot-a-number\t0\t60\t61\nchr2\t100\t0\t60\t61\nchr3\n",
    )
    .unwrap();

    let lengths = contig_lengths_from_fai(fasta.to_str().unwrap()).expect("lengths");
    assert_eq!(lengths.get("chr2"), Some(&100));
    assert_eq!(lengths.len(), 1, "{lengths:?}");
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Render a header as the text noodles would write for it. `Header` implements no
/// `Display`, so the writer is the only way to see what a reader will.
fn render_header(header: &noodles::vcf::Header) -> String {
    use noodles::vcf::variant::io::Write as _;

    let mut writer = noodles::vcf::io::Writer::new(Vec::new());
    writer.write_variant_header(header).unwrap();
    String::from_utf8(writer.get_ref().clone()).unwrap()
}

/// Render one record as the VCF text line noodles would write for it.
fn render_one(header: &noodles::vcf::Header, record: &RecordBuf) -> String {
    use noodles::vcf::variant::io::Write as _;

    let mut writer = noodles::vcf::io::Writer::new(Vec::new());
    writer.write_variant_record(header, record).unwrap();
    let text = String::from_utf8(writer.get_ref().clone()).unwrap();
    text.trim_end_matches('\n').to_string()
}

/// Read a written file back, dispatching on the extension the way a reader would.
fn read_back(path: &str) -> (noodles::vcf::Header, Vec<RecordBuf>) {
    if path.ends_with(".bcf") {
        let mut reader = noodles::bcf::io::Reader::new(BufReader::new(File::open(path).unwrap()));
        let header = reader.read_header().unwrap();
        let mut records = Vec::new();
        for result in reader.record_bufs(&header) {
            records.push(result.unwrap());
        }
        (header, records)
    } else if path.ends_with(".gz") || path.ends_with(".bgz") {
        let mut reader = noodles::vcf::io::Reader::new(noodles::bgzf::io::Reader::new(
            File::open(path).unwrap(),
        ));
        let header = reader.read_header().unwrap();
        let mut records = Vec::new();
        for result in reader.record_bufs(&header) {
            records.push(result.unwrap());
        }
        (header, records)
    } else {
        let mut reader = noodles::vcf::io::Reader::new(BufReader::new(File::open(path).unwrap()));
        let header = reader.read_header().unwrap();
        let mut records = Vec::new();
        for result in reader.record_bufs(&header) {
            records.push(result.unwrap());
        }
        (header, records)
    }
}
