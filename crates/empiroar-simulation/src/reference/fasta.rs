//! Writing the synthetic reference FASTA and its `.fai`.
//!
//! # Why the FASTA is not a genome
//!
//! A reference covering a simulated chr1 at real coordinates is hundreds of
//! megabases, and a whole cohort's coordinate space is hundreds of gigabases. None
//! of it is ever read except at the plan's own positions: an aligner asks for one
//! base per row. So the contig here stops at the last planned position rather than
//! at the chromosome's declared length, and every base between planned positions is
//! `N`, generated a line at a time as the file is written. Nothing the size of a
//! contig is ever held in memory.
//!
//! # Why the contig still starts at base 1
//!
//! It would be tempting to start the sequence at the first planned position and
//! save that prefix too. [`FastaReferenceGenome`] has no per-contig coordinate
//! origin: it maps a 1-based `pos` to `seq_index = pos - 1` and reads that byte,
//! full stop. A contig starting anywhere but base 1 would therefore answer every
//! query off by the offset, and a `.fai` doctored to compensate would have to carry
//! a negative `offset` for a plan whose first position is small. Being wrong on
//! every row is a far worse outcome than a leading run of `N`, which costs one byte
//! per uncovered base in a file that compresses to nothing and is read by mmap.
//!
//! [`FastaReferenceGenome`]: empiroar_convert::convert::FastaReferenceGenome
//!
//! # Where the bytes go
//!
//! The FASTA is streamed: to a local file when the destination is local, and to a
//! local spool file that is uploaded once when it is remote, which is the pattern
//! `empiroar-vcf`'s exporter already uses. [`StorageBackend`] has no streaming or
//! appending write — `write_file` takes the whole object as one `Vec<u8>` — so
//! routing a contig-sized FASTA through it would mean building in memory the exact
//! thing this module exists not to build. The `.fai` and the JSON report are a few
//! hundred bytes each and do go through the backend, which is what lets a remote
//! destination be tested offline against an [`InMemoryStorageBackend`].
//!
//! [`InMemoryStorageBackend`]: empiroar_storage::InMemoryStorageBackend

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use tempfile::TempPath;

use empiroar_storage::{is_remote, StorageBackend};

use empiroar_trees::plan::chrom_plan::ChromPlan;
use empiroar_trees::plan::PlanPolicy;
use empiroar_trees::reference_report::{
    ReferenceContig, ReferenceReport, REFERENCE_REPORT_VERSION,
};

use crate::error::{Result, SimulationError};

use super::policy::PlannedBases;
use super::{put_small_file, replace_extension};

/// Bases per sequence line.
///
/// 60 is the FASTA convention and, more to the point, is what makes the `.fai`
/// arithmetic in [`FastaReferenceGenome`] land on the right byte: `line_bases` and
/// `line_width` are written from this constant, so the reader's
/// `offset + line * line_width + column` walk cannot disagree with the layout the
/// writer produced.
///
/// [`FastaReferenceGenome`]: empiroar_convert::convert::FastaReferenceGenome
pub const FASTA_LINE_BASES: u32 = 60;

/// Byte written at every position the plan does not cover.
pub const PAD_BASE: u8 = b'N';

/// The `.fai` path for a FASTA, by the rule the reader uses to find it.
///
/// [`FastaReferenceGenome::open`] tries `with_extension("fai")` first, so for
/// `ref.fasta` the index must be `ref.fai` and *not* the samtools-conventional
/// `ref.fasta.fai`. Sharing the derivation with the reader is the point: a
/// hard-coded suffix here would be a file the aligner reports as missing.
///
/// [`FastaReferenceGenome::open`]: empiroar_convert::convert::FastaReferenceGenome::open
pub fn fai_uri_for(fasta_uri: &str) -> String {
    replace_extension(fasta_uri, "fai")
}

/// Write the synthetic reference for `plans`, and its index and report beside it.
///
/// Returns the report, already written to [`super::report_uri_for`]. An empty plan
/// contributes no contig: a FASTA header with a zero-length sequence is not
/// something `.fai` can describe, and a chromosome with no rows has nothing for an
/// aligner to look up.
///
/// Taking an iterator of plans rather than a slice so a caller holding
/// `Vec<Arc<ChromPlan>>` — which the ingest pass does, since one plan serves every
/// concurrent `next_batch` — does not have to clone them to write a reference.
pub fn write_reference<'a>(
    plans: impl IntoIterator<Item = &'a ChromPlan>,
    fasta_uri: &str,
    storage: &dyn StorageBackend,
) -> Result<ReferenceReport> {
    let plans: Vec<&ChromPlan> = plans.into_iter().collect();
    let policy = shared_policy(&plans)?;
    policy.validate()?;
    reject_duplicate_chroms(&plans)?;

    let fai_uri = fai_uri_for(fasta_uri);
    let mut sink = FastaSink::create(fasta_uri)?;
    let mut contigs = Vec::with_capacity(plans.len());
    for plan in &plans {
        if plan.is_empty() {
            continue;
        }
        contigs.push(write_contig(&mut sink, plan)?);
    }
    sink.finish(fasta_uri, storage)?;

    put_small_file(&fai_uri, fai_bytes(&contigs), storage)?;
    let report = ReferenceReport {
        version: REFERENCE_REPORT_VERSION,
        fasta_uri: fasta_uri.to_owned(),
        fai_uri,
        policy,
        contigs,
    };
    report.write(&super::report_uri_for(fasta_uri), storage)?;
    Ok(report)
}

/// The one policy every plan of a run shares.
///
/// Rejected rather than reconciled. The report carries a single policy because a
/// single `--alt-major-seed` produced the run, and two plans built under different
/// policies in one pass is a caller bug that would otherwise be recorded as
/// whichever policy happened to come first.
fn shared_policy(plans: &[&ChromPlan]) -> Result<PlanPolicy> {
    let mut policy: Option<&PlanPolicy> = None;
    for plan in plans {
        match policy {
            None => policy = Some(plan.policy()),
            Some(first) if first == plan.policy() => {}
            Some(first) => {
                return Err(SimulationError::Config {
                    detail: format!(
                        "plans for one reference must share a policy, but {} was planned \
                         under {:?} and an earlier chromosome under {first:?}",
                        plan.chrom(),
                        plan.policy()
                    ),
                })
            }
        }
    }
    Ok(policy.copied().unwrap_or_default())
}

/// Two contigs of one name would make a `.fai` the reader rejects outright as an
/// alias collision, and it would do so at ingest time — long after the pass that
/// caused it.
fn reject_duplicate_chroms(plans: &[&ChromPlan]) -> Result<()> {
    for (index, plan) in plans.iter().enumerate() {
        if plans[..index]
            .iter()
            .any(|earlier| earlier.chrom() == plan.chrom())
        {
            return Err(SimulationError::Config {
                detail: format!(
                    "two plans name chromosome {}; one reference cannot hold two contigs \
                     of the same name",
                    plan.chrom()
                ),
            });
        }
    }
    Ok(())
}

/// Write one contig, streaming it a line at a time.
fn write_contig(sink: &mut FastaSink, plan: &ChromPlan) -> Result<ReferenceContig> {
    let chrom = plan.chrom();
    let length = u64::from(last_position(plan)?);

    sink.write_all(b">")?;
    sink.write_all(chrom.as_bytes())?;
    sink.write_all(b"\n")?;
    // Taken from the sink's own byte count rather than predicted from the header's
    // length: an offset computed in parallel with the writing is an offset that can
    // disagree with it, and a `.fai` that is wrong by one byte reads every base of
    // the contig one position out.
    let offset = sink.written();

    let line_bases = u64::from(FASTA_LINE_BASES);
    let mut bases = PlannedBases::new(plan);
    let mut pending = bases.next().transpose()?;
    let mut line = Vec::with_capacity(FASTA_LINE_BASES as usize + 1);
    let mut cursor: u64 = 1;
    while cursor <= length {
        let line_end = (cursor + line_bases - 1).min(length);
        line.clear();
        while let Some(base) = pending {
            let pos = u64::from(base.pos);
            if pos > line_end {
                break;
            }
            // `PlannedBases` has already refused a non-ascending position, so
            // `pos >= cursor`; saturating rather than asserting keeps a corrupt plan
            // from panicking inside a writer that has a file half open.
            pad(&mut line, pos.saturating_sub(cursor));
            line.push(base.base);
            cursor = pos + 1;
            pending = bases.next().transpose()?;
        }
        if cursor <= line_end {
            pad(&mut line, line_end - cursor + 1);
            cursor = line_end + 1;
        }
        line.push(b'\n');
        sink.write_all(&line)?;
    }

    Ok(ReferenceContig {
        chrom: chrom.to_owned(),
        length,
        offset,
        line_bases: FASTA_LINE_BASES,
        line_width: FASTA_LINE_BASES + 1,
        rows: plan.row_count() as u64,
        sites: plan.site_count() as u64,
        fingerprint: plan.fingerprint(),
        irregularities: *plan.irregularities(),
        tally: bases.tally(),
    })
}

fn pad(line: &mut Vec<u8>, count: u64) {
    line.extend(std::iter::repeat_n(PAD_BASE, count as usize));
}

/// The contig length: the last position the plan covers.
fn last_position(plan: &ChromPlan) -> Result<u32> {
    plan.positions()
        .last()
        .copied()
        .ok_or_else(|| SimulationError::Config {
            detail: format!(
                "plan for {} has no positions, so it has no contig",
                plan.chrom()
            ),
        })
}

fn fai_bytes(contigs: &[ReferenceContig]) -> Vec<u8> {
    let mut out = Vec::with_capacity(contigs.len() * 32);
    for contig in contigs {
        // Unwrap-free: writing to a `Vec` is infallible, and `write!` is used only
        // for the formatting.
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}",
            contig.chrom, contig.length, contig.offset, contig.line_bases, contig.line_width
        );
    }
    out
}

/// Where a streamed FASTA ends up.
enum Destination {
    Local,
    /// The spool is held as a [`TempPath`], so the temp file is removed on every
    /// exit path — including a panic between the last line and the upload, and
    /// including the error paths in [`FastaSink::finish`] — without this module
    /// owning a `Drop` that has to get all of them right.
    Remote(TempPath),
}

/// A streaming FASTA destination that counts what it has written.
struct FastaSink {
    writer: BufWriter<File>,
    written: u64,
    destination: Destination,
}

impl FastaSink {
    fn create(uri: &str) -> Result<Self> {
        let (file, destination) = if is_remote(uri) {
            let spool = tempfile::Builder::new()
                .prefix("empiroar-simulation-reference-")
                .suffix(".fasta")
                .tempfile()
                .map_err(|e| {
                    io::Error::other(format!("failed to create a local spool for {uri}: {e}"))
                })?;
            let (file, path) = spool.into_parts();
            (file, Destination::Remote(path))
        } else {
            if let Some(parent) = Path::new(uri).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let file = File::create(uri)
                .map_err(|e| io::Error::other(format!("failed to create {uri}: {e}")))?;
            (file, Destination::Local)
        };
        Ok(Self {
            writer: BufWriter::new(file),
            written: 0,
            destination,
        })
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    /// Bytes written so far, which is what a `.fai` offset is.
    fn written(&self) -> u64 {
        self.written
    }

    /// Close the file and, for a remote destination, upload it.
    fn finish(self, uri: &str, storage: &dyn StorageBackend) -> Result<u64> {
        let Self {
            mut writer,
            written,
            destination,
        } = self;
        // Flushed and synced before the destination is touched. An unflushed
        // `BufWriter` uploaded as a truncated object is far harder to notice than a
        // failed write, because every base after the truncation reads as absent
        // rather than wrong.
        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(|e| io::Error::other(format!("failed to flush {uri}: {e}")))?;
        file.sync_all()?;
        drop(file);

        match destination {
            Destination::Local => Ok(written),
            Destination::Remote(spool) => {
                // One buffer at the instant of upload, because `StorageBackend` has
                // no streaming write. The gain over building the FASTA in memory is
                // that the bytes lived on disk while they were being *produced*, so
                // peak memory is one copy rather than one copy per concurrent
                // contig.
                let bytes = fs::read(&spool).map_err(|e| {
                    io::Error::other(format!(
                        "failed to read back the spooled FASTA at {}: {e}",
                        spool.display()
                    ))
                })?;
                storage.write_file(uri, bytes).map_err(|e| {
                    SimulationError::Io(io::Error::other(format!(
                        "failed to upload the synthetic reference to {uri}: {e}"
                    )))
                })?;
                Ok(written)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use empiroar_convert::convert::{FastaReferenceGenome, ReferenceGenome};
    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};
    use tempfile::TempDir;

    use crate::fixtures;
    use crate::reference::policy::AltMajorDraw;
    use crate::reference::test_support::{
        parse_fasta, plans_of, policy, three_tree_plans, write_local, THREE_TREE_ROWS,
    };
    use empiroar_trees::reference_report::report_uri_for;

    use super::*;

    #[test]
    fn the_index_path_is_the_one_the_reader_looks_for() {
        // `FastaReferenceGenome::open` tries `with_extension("fai")` first, so a
        // samtools-style `synthetic.fasta.fai` would be a file it reports missing.
        assert_eq!(
            fai_uri_for("/tmp/run/synthetic.fasta"),
            "/tmp/run/synthetic.fai"
        );
        // A remote URI keeps its scheme: `with_extension` rewrites the extension in
        // place and does not normalise `s3://`.
        assert_eq!(
            fai_uri_for("s3://bucket/run/synthetic.fasta"),
            "s3://bucket/run/synthetic.fai"
        );
    }

    #[test]
    fn the_fai_fields_agree_with_the_fasta_the_writer_produced() {
        let plans = three_tree_plans(&policy(0.5, 7));
        let (_dir, fasta_uri, report, bytes) = write_local(&plans);
        let parsed = parse_fasta(&bytes);
        assert_eq!(parsed.len(), report.contigs.len());

        let fai = fs::read_to_string(fai_uri_for(&fasta_uri)).expect("fai");
        let mut fai_lines = fai.lines();
        for (contig, parsed) in report.contigs.iter().zip(&parsed) {
            assert_eq!(contig.chrom, parsed.name);
            assert_eq!(contig.length, parsed.sequence.len() as u64);
            assert_eq!(contig.offset, parsed.offset);
            assert_eq!(contig.line_bases, FASTA_LINE_BASES);
            assert_eq!(contig.line_width, FASTA_LINE_BASES + 1);
            // Every line but the last is exactly `line_bases` wide, which is the
            // assumption the reader's `offset + line * line_width + column` walk is
            // built on.
            let (last, full) = parsed
                .line_bases
                .split_last()
                .expect("a contig has at least one line");
            assert!(full.iter().all(|n| *n == FASTA_LINE_BASES as usize));
            assert!(*last <= FASTA_LINE_BASES as usize && *last > 0);
            assert_eq!(
                fai_lines.next(),
                Some(
                    format!(
                        "{}\t{}\t{}\t{}\t{}",
                        contig.chrom,
                        contig.length,
                        contig.offset,
                        contig.line_bases,
                        contig.line_width
                    )
                    .as_str()
                )
            );
        }
        assert_eq!(fai_lines.next(), None);
    }

    #[test]
    fn the_contig_stops_at_the_last_planned_position_not_the_chromosome_length() {
        // The fixture's coordinate space is 300 long and its last site is at bp 250.
        // Materialising the other fifty bases would be fifty bytes here and hundreds
        // of gigabases at real scale, and nothing ever reads them.
        let plans = three_tree_plans(&policy(0.0, 1));
        let (_dir, _uri, report, bytes) = write_local(&plans);
        assert_eq!(report.contigs[0].length, 250);
        assert_eq!(parse_fasta(&bytes)[0].sequence.len(), 250);
    }

    #[test]
    fn every_position_the_plan_does_not_cover_is_padded_with_n() {
        let plans = three_tree_plans(&policy(1.0, 1));
        let (_dir, _uri, _report, bytes) = write_local(&plans);
        let sequence = parse_fasta(&bytes).remove(0).sequence;
        let planned: BTreeSet<u32> = THREE_TREE_ROWS.iter().map(|(pos, _, _)| *pos).collect();
        for (index, base) in sequence.iter().enumerate() {
            let pos = index as u32 + 1;
            if planned.contains(&pos) {
                assert_ne!(*base, PAD_BASE, "bp {pos} is planned");
            } else {
                assert_eq!(*base, PAD_BASE, "bp {pos} is not planned");
            }
        }
    }

    /// The property the whole file exists for: the base at a planned position is the
    /// row's REF unless the draw selected it, in which case it is the row's ALT.
    ///
    /// Checked against the draw rather than against a hardcoded list of alt-major
    /// positions, so the test still asserts the right thing if the seed's selection
    /// changes; the two `assert!`s at the end are what stop it from passing
    /// vacuously.
    #[test]
    fn a_planned_position_carries_ref_unless_the_draw_selected_the_row() {
        let policy = policy(0.5, 20_260_831);
        let plans = three_tree_plans(&policy);
        let (_dir, _uri, report, bytes) = write_local(&plans);
        let sequence = parse_fasta(&bytes).remove(0).sequence;
        let draw = AltMajorDraw::new(&policy, "chr1");

        let mut alt_major = 0;
        let mut ref_major = 0;
        for (index, (pos, ref_base, alt_base)) in THREE_TREE_ROWS.iter().enumerate() {
            let written = sequence[*pos as usize - 1];
            if draw.selects(index) {
                assert_eq!(written, *alt_base, "bp {pos} was drawn alt-major");
                alt_major += 1;
            } else {
                assert_eq!(written, *ref_base, "bp {pos} was not drawn");
                ref_major += 1;
            }
        }
        assert!(alt_major > 0, "the fixture must exercise the swapped case");
        assert!(
            ref_major > 0,
            "the fixture must exercise the ref-major case"
        );
        assert_eq!(report.contigs[0].tally.alt_major_positions, alt_major);
        assert_eq!(report.contigs[0].tally.positions, 6);
    }

    /// The test that matters: `empiroar-convert`'s own reader, opening what this
    /// module wrote, returns the base the plan implies. It is the only check that
    /// the `.fai` arithmetic, the line width, the 1-based indexing and the index
    /// filename all agree between the two crates.
    #[test]
    fn empiroar_converts_own_fasta_reader_reads_back_what_was_written() {
        let policy = policy(0.5, 20_260_831);
        let plans = three_tree_plans(&policy);
        let (_dir, fasta_uri, _report, _bytes) = write_local(&plans);
        let reference = FastaReferenceGenome::open(&fasta_uri).expect("open");
        let draw = AltMajorDraw::new(&policy, "chr1");

        for (index, (pos, ref_base, alt_base)) in THREE_TREE_ROWS.iter().enumerate() {
            let expected = if draw.selects(index) {
                *alt_base
            } else {
                *ref_base
            };
            assert_eq!(
                reference.reference_base_at("chr1", *pos),
                Some(expected),
                "bp {pos}"
            );
            assert_eq!(
                reference.reference_span_at("chr1", *pos, 1),
                Some((expected as char).to_string()),
                "bp {pos}"
            );
        }
        // Padding is readable as `N`, and the contig ends at the last planned base.
        assert_eq!(reference.reference_base_at("chr1", 11), Some(PAD_BASE));
        assert_eq!(reference.reference_base_at("chr1", 250 + 1), None);
        assert_eq!(reference.reference_base_at("chr1", 0), None);
    }

    /// A multiallelic site is several rows at one base pair, and one base can be the
    /// ALT of only one of them. Every draw is still accounted for.
    #[test]
    fn a_multiallelic_position_writes_one_alt_and_counts_the_rest_as_declined() {
        let policy = policy(1.0, 3);
        let plans = plans_of(
            &fixtures::multiallelic_diploid_cohort(),
            "chr1:0-100",
            &policy,
        );
        let (_dir, _uri, report, bytes) = write_local(&plans);
        let sequence = parse_fasta(&bytes).remove(0).sequence;

        // Rows at bp 20 are A>C, A>G, A>T in that order, so the first one wins.
        assert_eq!(sequence[19], b'C');
        assert_eq!(sequence[59], b'T');
        let tally = report.contigs[0].tally;
        assert_eq!(tally.positions, 2);
        assert_eq!(tally.selected, 4);
        assert_eq!(tally.alt_major_positions, 2);
        assert_eq!(tally.declined_shared_position, 2);
        assert_eq!(tally.declined_wide_alt, 0);
        assert!(tally.is_balanced(), "{tally:?}");
        assert_eq!(report.contigs[0].rows, 4);
        assert_eq!(report.contigs[0].sites, 2);
    }

    #[test]
    fn a_fraction_of_zero_writes_every_position_ref_major() {
        let policy = policy(0.0, 20_260_831);
        let plans = three_tree_plans(&policy);
        let (_dir, _uri, report, bytes) = write_local(&plans);
        let sequence = parse_fasta(&bytes).remove(0).sequence;
        for (pos, ref_base, _) in THREE_TREE_ROWS {
            assert_eq!(sequence[pos as usize - 1], ref_base);
        }
        assert_eq!(report.contigs[0].tally.alt_major_positions, 0);
        assert_eq!(report.contigs[0].tally.selected, 0);
    }

    #[test]
    fn a_chromosome_with_no_rows_contributes_no_contig() {
        // The fixture's last site is at coordinate 250, so `chr2` covers nothing.
        let handle = fixtures::three_tree_diploid_cohort();
        let plans = plans_of(&handle, "chr1:0-260,chr2:260-300", &policy(0.5, 1));
        assert_eq!(plans.len(), 2);
        assert!(plans[1].is_empty());
        let (_dir, fasta_uri, report, bytes) = write_local(&plans);
        assert_eq!(report.contigs.len(), 1);
        assert_eq!(report.contigs[0].chrom, "chr1");
        assert!(report.contig("chr2").is_none());
        assert_eq!(parse_fasta(&bytes).len(), 1);
        // A zero-length contig in the `.fai` would be a contig the reader accepts and
        // then answers `None` for at every position, which is indistinguishable from
        // a naming mismatch.
        let fai = fs::read_to_string(fai_uri_for(&fasta_uri)).expect("fai");
        assert_eq!(fai.lines().count(), 1);
    }

    /// Two passes over the same plan must write the same FASTA, byte for byte.
    /// A shared RNG would satisfy this and still fail the moment a run planned one
    /// chromosome on its own, which is why the draw keys on the row index.
    #[test]
    fn two_passes_over_the_same_plan_write_identical_bytes() {
        let policy = policy(0.5, 20_260_831);
        let (_first_dir, _first_uri, first_report, first_bytes) =
            write_local(&three_tree_plans(&policy));
        let (_second_dir, _second_uri, second_report, second_bytes) =
            write_local(&three_tree_plans(&policy));
        assert_eq!(first_bytes, second_bytes);
        assert_eq!(
            first_report.contigs[0].tally,
            second_report.contigs[0].tally
        );
        assert_eq!(
            first_report.contigs[0].fingerprint,
            second_report.contigs[0].fingerprint
        );
    }

    #[test]
    fn plans_that_do_not_share_a_policy_are_refused_before_anything_is_written() {
        let handle = fixtures::three_tree_diploid_cohort();
        let one = plans_of(&handle, "chr1:0-160", &policy(0.5, 1));
        let other = plans_of(&handle, "chr2:160-300", &policy(0.5, 2));
        let plans: Vec<&ChromPlan> = vec![&one[0], &other[0]];
        let dir = TempDir::new().expect("tempdir");
        let uri = dir.path().join("r.fasta").to_string_lossy().into_owned();
        let err =
            write_reference(plans, &uri, &LocalStorageBackend::new()).expect_err("two policies");
        assert!(err.to_string().contains("share a policy"), "{err}");
        assert!(!Path::new(&uri).exists(), "nothing may be written");
    }

    #[test]
    fn two_plans_of_one_chromosome_are_refused() {
        let plans = three_tree_plans(&policy(0.5, 1));
        let doubled: Vec<&ChromPlan> = vec![&plans[0], &plans[0]];
        let dir = TempDir::new().expect("tempdir");
        let uri = dir.path().join("r.fasta").to_string_lossy().into_owned();
        let err = write_reference(doubled, &uri, &LocalStorageBackend::new())
            .expect_err("duplicate contig");
        assert!(err.to_string().contains("two contigs"), "{err}");
    }

    /// The remote arm spools to disk and uploads once, and must produce exactly the
    /// bytes the local arm does. `InMemoryStorageBackend` stands in for the object
    /// store so this needs no credentials.
    #[test]
    fn a_remote_destination_uploads_the_same_bytes_the_local_arm_writes() {
        let policy = policy(0.5, 20_260_831);
        let (_dir, local_uri, local_report, local_bytes) = write_local(&three_tree_plans(&policy));

        let remote = InMemoryStorageBackend::new();
        let remote_uri = "s3://bucket/run/synthetic.fasta";
        assert!(is_remote(remote_uri));
        let remote_report =
            write_reference(&three_tree_plans(&policy), remote_uri, &remote).expect("upload");

        assert_eq!(remote.read_file(remote_uri).expect("fasta"), local_bytes);
        assert_eq!(
            remote.read_file(&fai_uri_for(remote_uri)).expect("fai"),
            fs::read(fai_uri_for(&local_uri)).expect("local fai")
        );
        assert_eq!(remote_report.contigs, local_report.contigs);
        assert_eq!(
            ReferenceReport::read(&report_uri_for(remote_uri), &remote).expect("report"),
            remote_report
        );
        // The report names the object store URI, not the spool it passed through.
        assert_eq!(remote_report.fasta_uri, remote_uri);
    }

    /// A local FASTA URI may name a directory that does not exist yet -- a run
    /// writing into a fresh output prefix is the normal case, not an edge one -- so
    /// the sink creates the parent before opening the file. Every other local test
    /// hands it a path inside an already-created `TempDir`, which is exactly the
    /// shape that cannot tell whether the sink created the directory or merely
    /// found it: dropping the guard entirely passed all of them.
    ///
    /// The guard is `!is_empty()` rather than a bare `create_dir_all` because a bare
    /// relative filename has `Some("")` for a parent, which is not a directory
    /// anyone can create.
    #[test]
    fn a_local_sink_creates_the_directories_its_uri_names() {
        let dir = TempDir::new().expect("tempdir");
        let nested = dir.path().join("run").join("reference");
        assert!(!nested.exists(), "the point is that it does not exist yet");
        let uri = nested.join("synthetic.fasta");

        let sink = FastaSink::create(uri.to_str().expect("utf-8 temp path")).expect("sink");
        assert!(
            matches!(sink.destination, Destination::Local),
            "a filesystem path is not a spooled remote destination"
        );
        assert!(nested.is_dir(), "the sink must create the parent directory");
        assert!(uri.is_file(), "and then open the file inside it");
    }

    /// The exit path no cleanup call covers: a contig walk fails, `finish` is never
    /// reached, and the sink is dropped where it stands. The spool has to go with it,
    /// or a failed remote run leaves a contig-sized file in `/tmp`.
    #[test]
    fn an_abandoned_remote_spool_removes_itself() {
        let sink = FastaSink::create("s3://bucket/run/synthetic.fasta").expect("sink");
        let spool = match &sink.destination {
            Destination::Remote(path) => path.to_path_buf(),
            Destination::Local => panic!("a remote URI must spool locally"),
        };
        assert!(spool.exists(), "the spool exists while it is being written");
        drop(sink);
        assert!(!spool.exists(), "the spool must not outlive the sink");
    }
}
