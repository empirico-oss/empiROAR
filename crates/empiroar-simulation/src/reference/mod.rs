//! The synthetic reference, and the hand-off between the two passes that use it.
//!
//! Pass one walks a [`ChromPlan`] and writes a FASTA that declares, for every
//! position the plan contains, which allele the "reference" carries there, plus the
//! `.fai` an aligner needs to seek in it and a JSON report of what it drew.
//! `empiroar-convert`'s [`ReferenceAligningSource`] then reads that FASTA in pass
//! two and resolves each row's orientation from it, so alt-major sites become
//! [`VariantOrientation::Swapped`](empiroar_core::genotype_orientation::VariantOrientation)
//! by going through the real aligner rather than by
//! flipping alleles here.
//!
//! Pass two plans the same rows again rather than being handed pass one's plan, and
//! the report is what makes that safe: a second pass that planned different rows
//! would align every row after the divergence against a base chosen for another
//! row, and nothing downstream could detect it. So a divergence found through the
//! report is an error, never a warning.
//!
//! [`ChromPlan`]: empiroar_trees::plan::chrom_plan::ChromPlan
//! [`ReferenceAligningSource`]: empiroar_convert::convert::ReferenceAligningSource
//! [`VariantOrientation`]: empiroar_core::genotype_orientation::VariantOrientation
//!
//! # The three jobs
//!
//! They fail independently and are worth reading independently, so they are a
//! submodule each — except the report, which is a submodule of [`empiroar_trees`]
//! for the reason given below:
//!
//! * [`policy`] decides which sites are alt-major — the ~1% draw, keyed on the row
//!   index so it is reproducible from the seed alone and in any order — and the base
//!   each position carries as a result. No I/O and no FASTA.
//! * [`empiroar_trees::reference_report`] is the fingerprinted hand-off: what pass
//!   one wrote, in the form pass two re-checks it. It sits in `empiroar-trees`
//!   because what it fingerprints is a [`ChromPlan`], and the pass that verifies it
//!   has to do so before it decodes anything. Drawing the bases is generated data
//!   and stays here.
//! * [`fasta`] writes the `.fasta`/`.fai` pair, streaming a contig a line at a time
//!   so nothing the size of a chromosome is ever held in memory.
//!
//! Everything a caller outside this module names is re-exported here; the split is
//! a reading order, not three separate APIs.

pub mod fasta;
pub mod policy;

pub use empiroar_trees::reference_report::{
    report_uri_for, ReferenceContig, ReferenceReport, ReferenceTally, REFERENCE_REPORT_VERSION,
};
pub use fasta::{fai_uri_for, write_reference, FASTA_LINE_BASES, PAD_BASE};
pub use policy::{AltMajorDraw, BaseOrigin, PlannedBase, PlannedBases};

use std::fs;
use std::io;
use std::path::Path;

use empiroar_storage::{is_remote, StorageBackend};

use crate::error::{Result, SimulationError};

/// The path of one of a pass's three artefacts, derived from the FASTA's.
///
/// All three share a stem and differ only in extension, which is what lets pass two
/// find the index and the report from the single path a user gave. The two rules
/// live with the artefacts they name — [`fasta::fai_uri_for`] and
/// [`empiroar_trees::reference_report::report_uri_for`] — over this one derivation,
/// so that neither owns the other's filename.
fn replace_extension(uri: &str, extension: &str) -> String {
    Path::new(uri)
        .with_extension(extension)
        .to_string_lossy()
        .into_owned()
}

/// Write a file small enough to hold in memory through the storage abstraction.
///
/// The `.fai` is one line per contig; it goes through [`StorageBackend`] so a remote
/// destination needs no special case and an [`InMemoryStorageBackend`] can stand in
/// for one in a test. The FASTA itself cannot: see [`fasta`] for why it is streamed
/// instead. The report has its own copy of this, in the crate it moved to.
///
/// [`InMemoryStorageBackend`]: empiroar_storage::InMemoryStorageBackend
fn put_small_file(uri: &str, bytes: Vec<u8>, storage: &dyn StorageBackend) -> Result<()> {
    if !is_remote(uri) {
        if let Some(parent) = Path::new(uri).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
    }
    storage
        .write_file(uri, bytes)
        .map_err(|e| SimulationError::Io(io::Error::other(format!("failed to write {uri}: {e}"))))
}

/// Fixtures every submodule's tests build on: one plan, and one written reference.
///
/// Shared rather than repeated so that the policy tests and the FASTA tests are both
/// asserting about the same six rows, which is what makes a count in one of them
/// comparable to a count in another.
#[cfg(test)]
mod test_support {
    use empiroar_storage::LocalStorageBackend;
    use tempfile::TempDir;

    use empiroar_trees::plan::chrom_plan::ChromPlan;
    use empiroar_trees::plan::chroms::ChromSpec;
    use empiroar_trees::plan::policy::AlleleLabelling;
    use empiroar_trees::plan::PlanPolicy;
    use empiroar_trees::trees::handle::TreeSeqHandle;

    use crate::fixtures;

    use super::*;

    /// `three_tree_diploid_cohort`'s six sites, as `(bp, REF, ALT)`.
    pub const THREE_TREE_ROWS: [(u32, u8, u8); 6] = [
        (10, b'A', b'T'),
        (50, b'C', b'G'),
        (110, b'G', b'A'),
        (150, b'T', b'C'),
        (210, b'A', b'G'),
        (250, b'C', b'T'),
    ];

    pub fn policy(fraction: f64, seed: u64) -> PlanPolicy {
        PlanPolicy {
            allele_labelling: AlleleLabelling::RelabelNonNucleotide,
            alt_major_fraction: fraction,
            alt_major_seed: seed,
        }
    }

    pub fn plans_of(handle: &TreeSeqHandle, spec: &str, policy: &PlanPolicy) -> Vec<ChromPlan> {
        let spec = ChromSpec::parse(spec).expect("spec");
        ChromPlan::build_all(handle, &spec, policy).expect("plans")
    }

    pub fn three_tree_plans(policy: &PlanPolicy) -> Vec<ChromPlan> {
        plans_of(&fixtures::three_tree_diploid_cohort(), "chr1:0-300", policy)
    }

    /// One contig, parsed the naive way: name, concatenated sequence, byte offset of
    /// the first base, and every sequence line's length in bases.
    ///
    /// Deliberately independent of the `.fai` this module wrote, so a test can check
    /// the index against the file rather than against itself.
    pub struct ParsedContig {
        pub name: String,
        pub sequence: Vec<u8>,
        pub offset: u64,
        pub line_bases: Vec<usize>,
    }

    pub fn parse_fasta(bytes: &[u8]) -> Vec<ParsedContig> {
        let mut contigs: Vec<ParsedContig> = Vec::new();
        let mut cursor: u64 = 0;
        for line in bytes.split_inclusive(|b| *b == b'\n') {
            let content = line.strip_suffix(b"\n").unwrap_or(line);
            if let Some(name) = content.strip_prefix(b">") {
                contigs.push(ParsedContig {
                    name: String::from_utf8(name.to_vec()).expect("contig name"),
                    sequence: Vec::new(),
                    offset: cursor + line.len() as u64,
                    line_bases: Vec::new(),
                });
            } else {
                let contig = contigs
                    .last_mut()
                    .expect("a sequence line before any header");
                contig.sequence.extend_from_slice(content);
                contig.line_bases.push(content.len());
            }
            cursor += line.len() as u64;
        }
        contigs
    }

    /// Write a reference to a fresh local directory and read the FASTA back.
    pub fn write_local(plans: &[ChromPlan]) -> (TempDir, String, ReferenceReport, Vec<u8>) {
        let dir = TempDir::new().expect("tempdir");
        let fasta_uri = dir
            .path()
            .join("synthetic.fasta")
            .to_string_lossy()
            .into_owned();
        let storage = LocalStorageBackend::new();
        let report = write_reference(plans, &fasta_uri, &storage).expect("reference");
        let bytes = fs::read(&fasta_uri).expect("fasta");
        (dir, fasta_uri, report, bytes)
    }
}
