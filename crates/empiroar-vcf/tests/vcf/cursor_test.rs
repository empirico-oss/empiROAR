//! Structural checks the cursor makes that no later stage can make for it.
//!
//! There is one of those, and it is here because of where the evidence lives.
//! noodles resizes a text record's sample values to the header's sample count and
//! then consumes exactly that many fields without checking that the line ended,
//! so a record with **extra** sample columns parses cleanly and the surplus is
//! discarded. By the time a `RecordBuf` exists, the parsed sample count always
//! equals the header's and the disagreement is gone. The raw line is the only
//! witness, and the cursor is the last place that sees it.
//!
//! The failure this prevents is the quiet, whole-shard kind: a `#CHROM` line that
//! lost one sample name shifts every column against every name, so each genotype
//! is filed under the wrong person for every variant in the file and the final
//! sample's calls disappear. htslib rejects the input; so does this.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use empiroar_storage::shard_reader::ShardHandle;
use empiroar_vcf::cursor::{detect_format, RecordCursor, ShardFormat};
use noodles::vcf::variant::RecordBuf;
use tempfile::TempDir;

const META: &str = "\
##fileformat=VCFv4.3
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
";

/// A `#CHROM` line declaring `sample_count` generically-named samples, or a
/// sites-only line when that count is zero.
fn chrom_line(sample_count: usize) -> String {
    let mut line = String::from("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO");
    if sample_count > 0 {
        line.push_str("\tFORMAT");
        for i in 0..sample_count {
            line.push_str(&format!("\ts{i}"));
        }
    }
    line.push('\n');
    line
}

fn write_text(dir: &Path, name: &str, sample_count: usize, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = File::create(&path).unwrap();
    file.write_all(META.as_bytes()).unwrap();
    file.write_all(chrom_line(sample_count).as_bytes()).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.flush().unwrap();
    path
}

fn write_bgzf(dir: &Path, name: &str, sample_count: usize, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut writer = noodles::bgzf::io::Writer::new(File::create(&path).unwrap());
    writer.write_all(META.as_bytes()).unwrap();
    writer
        .write_all(chrom_line(sample_count).as_bytes())
        .unwrap();
    // Flushed per record so the fixture spans several bgzf blocks: the tab count
    // has to survive a line that straddles a block boundary, which is the one
    // way a decorator counting consumed bytes could go wrong.
    writer.flush().unwrap();
    for line in body.lines() {
        writer.write_all(line.as_bytes()).unwrap();
        writer.write_all(b"\n").unwrap();
        writer.flush().unwrap();
    }
    writer.finish().unwrap();
    path
}

/// Read every record, returning the first error as a string.
fn read_all(path: &Path, format: ShardFormat) -> Result<usize, String> {
    let handle = ShardHandle::local(path).unwrap();
    let mut cursor = RecordCursor::open_as(&handle, format).map_err(|e| e.to_string())?;
    let mut record = RecordBuf::default();
    let mut count = 0;
    loop {
        match cursor.read(&mut record) {
            Ok(false) => return Ok(count),
            Ok(true) => count += 1,
            Err(e) => return Err(e.to_string()),
        }
    }
}

#[test]
fn a_record_with_extra_sample_columns_aborts_on_the_text_path() {
    let dir = TempDir::new().unwrap();
    let path = write_text(
        dir.path(),
        "extra.vcf",
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\t1/1\n",
    );

    let err = read_all(&path, ShardFormat::Vcf).expect_err("a third sample column must abort");
    // 8 fixed columns + FORMAT + 3 sample columns.
    assert!(err.contains("12 tab-separated column(s)"), "{err}");
    assert!(err.contains("declares 2 sample(s)"), "{err}");
    assert!(err.contains("requires 11"), "{err}");
    assert!(err.contains("#CHROM"), "{err}");
    assert!(err.contains("extra.vcf"), "{err}");
}

#[test]
fn a_record_with_extra_sample_columns_aborts_on_the_bgzip_path() {
    let dir = TempDir::new().unwrap();
    // The offending record is third, so the check has to survive two clean
    // records and two block boundaries before it fires.
    let path = write_bgzf(
        dir.path(),
        "extra.vcf.gz",
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n\
         chr1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\n\
         chr1\t300\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\t1/1\n",
    );

    let err = read_all(&path, ShardFormat::VcfBgzf).expect_err("a third sample column must abort");
    assert!(err.contains("12 tab-separated column(s)"), "{err}");
    assert!(err.contains("record 3"), "{err}");
}

#[test]
fn a_well_formed_shard_reads_clean_in_both_encodings() {
    let dir = TempDir::new().unwrap();
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n\
                chr1\t200\t.\tA\tG,T\t.\t.\t.\tGT\t0/2\t1/1\n";

    let text = write_text(dir.path(), "ok.vcf", 2, body);
    assert_eq!(read_all(&text, ShardFormat::Vcf), Ok(2));

    let bgzf = write_bgzf(dir.path(), "ok.vcf.gz", 2, body);
    assert_eq!(read_all(&bgzf, ShardFormat::VcfBgzf), Ok(2));
}

/// A sites-only VCF has eight columns and no `FORMAT`, so the expected count is
/// not simply "fixed columns plus samples plus one".
#[test]
fn a_sites_only_shard_reads_clean() {
    let dir = TempDir::new().unwrap();
    let path = write_text(
        dir.path(),
        "sites.vcf",
        0,
        "chr1\t100\t.\tA\tG\t.\t.\t.\nchr1\t200\t.\tA\tT\t.\t.\t.\n",
    );

    assert_eq!(read_all(&path, ShardFormat::Vcf), Ok(2));
}

/// A `FORMAT` column on a shard whose header declares no samples is a column too
/// many. noodles rejects this one itself, before the column check is reached —
/// asserted so that stays true rather than being assumed, since a sites-only
/// header is the one case where the expected column count is not
/// `fixed + 1 + samples`.
#[test]
fn a_format_column_on_a_sites_only_shard_aborts() {
    let dir = TempDir::new().unwrap();
    let path = write_text(
        dir.path(),
        "stray-format.vcf",
        0,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n",
    );

    read_all(&path, ShardFormat::Vcf).expect_err("a stray FORMAT column must abort");
}

/// Trailing `\r` from a CRLF shard is not a column, and a tab-counting decorator
/// is exactly the kind of code that would treat it as one.
#[test]
fn crlf_line_endings_do_not_shift_the_column_count() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("crlf.vcf");
    let mut file = File::create(&path).unwrap();
    for line in META.lines() {
        write!(file, "{line}\r\n").unwrap();
    }
    write!(file, "{}", chrom_line(2).trim_end()).unwrap();
    write!(file, "\r\n").unwrap();
    write!(file, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\r\n").unwrap();
    file.flush().unwrap();

    assert_eq!(read_all(&path, ShardFormat::Vcf), Ok(1));
}

/// The count must be per record, not cumulative: two clean records in a row
/// would otherwise look like one record with twice the columns.
#[test]
fn the_column_count_resets_between_records() {
    let dir = TempDir::new().unwrap();
    let body: String = (1..=20)
        .map(|i| format!("chr1\t{}\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n", i * 100))
        .collect();
    let path = write_text(dir.path(), "many.vcf", 2, &body);

    assert_eq!(read_all(&path, ShardFormat::Vcf), Ok(20));
}

/// A seek resets the cursor's record numbering, and the check must keep working
/// after one — the source path seeks before every batch.
#[test]
fn the_check_still_fires_after_a_seek() {
    let dir = TempDir::new().unwrap();
    let path = write_bgzf(
        dir.path(),
        "seeked.vcf.gz",
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n\
         chr1\t200\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t0/1\n",
    );

    let handle = ShardHandle::local(&path).unwrap();
    let mut cursor = RecordCursor::open_as(&handle, ShardFormat::VcfBgzf).unwrap();
    let position = cursor.position();
    let mut record = RecordBuf::default();
    assert!(cursor.read(&mut record).unwrap());

    cursor.seek(position).unwrap();
    assert!(cursor.read(&mut record).unwrap(), "record 1 re-reads clean");
    let err = cursor
        .read(&mut record)
        .expect_err("record 2 must still be refused after a seek")
        .to_string();
    assert!(err.contains("12 tab-separated column(s)"), "{err}");
    assert!(err.contains("record 2"), "{err}");
}

// ---------------------------------------------------------------------------
// detect_format
// ---------------------------------------------------------------------------

/// A gzip member that is *not* bgzip: no `BC` extra subfield, so no block sizes
/// and no virtual positions.
fn write_plain_gzip(dir: &Path, name: &str, body: &str) -> PathBuf {
    use flate2::write::GzEncoder;
    use flate2::Compression;

    let path = dir.join(name);
    let mut encoder = GzEncoder::new(File::create(&path).unwrap(), Compression::default());
    encoder.write_all(META.as_bytes()).unwrap();
    encoder.write_all(chrom_line(2).as_bytes()).unwrap();
    encoder.write_all(body.as_bytes()).unwrap();
    encoder.finish().unwrap();
    path
}

/// Detection is by content, both ways round.
#[test]
fn detection_reads_the_bytes_and_not_the_extension() {
    let dir = TempDir::new().unwrap();
    let record = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n";

    // bgzipped, named `.vcf`.
    let bgzipped = write_bgzf(dir.path(), "misnamed.vcf", 2, record);
    let handle = ShardHandle::local(&bgzipped).unwrap();
    assert_eq!(detect_format(&handle).unwrap(), ShardFormat::VcfBgzf);

    // Uncompressed text, named `.vcf.gz`.
    let text = write_text(dir.path(), "misnamed.vcf.gz", 2, record);
    let handle = ShardHandle::local(&text).unwrap();
    assert_eq!(detect_format(&handle).unwrap(), ShardFormat::Vcf);
}

/// A plain-gzip `.vcf.gz` is refused at detection, not read.
///
/// This is the fixture the design cannot serve: every anchor in the crate is a
/// bgzf virtual position, and plain gzip is one continuous deflate stream with no
/// block boundaries to address. Read as if it were bgzip it fails somewhere deep
/// in a worker's first ordinal seek, blaming a byte offset; refused here it names
/// the file and the command that fixes it.
#[test]
fn a_plain_gzip_shard_is_refused_with_the_command_that_fixes_it() {
    let dir = TempDir::new().unwrap();
    let path = write_plain_gzip(
        dir.path(),
        "plain.vcf.gz",
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t1/1\n",
    );
    let handle = ShardHandle::local(&path).unwrap();

    let err = detect_format(&handle)
        .expect_err("plain gzip must be refused")
        .to_string();
    assert!(err.contains("not bgzip-compressed"), "{err}");
    assert!(err.contains("bgzip"), "{err}");
    assert!(err.contains("plain.vcf.gz"), "{err}");
}

/// The check is for bgzip's `BC` subfield specifically, not merely for the
/// presence of an extra field — gzip's `FEXTRA` is a general-purpose slot and
/// other tools put their own subfields in it.
#[test]
fn a_gzip_carrying_some_other_extra_subfield_is_still_refused() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("other-extra.vcf.gz");
    let mut file = File::create(&path).unwrap();
    // RFC 1952 §2.3: magic, CM=deflate, FLG=FEXTRA, MTIME, XFL, OS, XLEN=6, then
    // one `XY` subfield of two bytes. Nothing after it needs to be valid deflate:
    // detection refuses the file before decompressing anything.
    file.write_all(&[0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0x00, 0xff, 0x06, 0x00])
        .unwrap();
    file.write_all(&[b'X', b'Y', 0x02, 0x00, 0xaa, 0xbb])
        .unwrap();
    file.flush().unwrap();
    let handle = ShardHandle::local(&path).unwrap();

    let err = detect_format(&handle)
        .expect_err("a non-bgzf extra field must not pass for bgzip")
        .to_string();
    assert!(err.contains("not bgzip-compressed"), "{err}");
}
