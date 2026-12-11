//! The fingerprinted hand-off between the two reference passes.
//!
//! Pass one writes this JSON beside the FASTA; pass two reads it back and checks it
//! against the plan it has just built, before it decodes a single genotype. The
//! report is not a log — it is the contract, and every check here is an error rather
//! than a warning, because the failure it guards against is a dataset whose rows are
//! aligned against bases chosen for other rows.
//!
//! Only the report lives here, not the reference. Drawing the alt-major sites and
//! writing the `.fasta`/`.fai` pair is `empiroar-simulation`'s job, because a
//! *synthetic* reference is generated data. What the report fingerprints is a
//! [`ChromPlan`], which is this crate's, and pass two has to verify it before it
//! decodes anything — so the contract belongs on the reading side of the split.

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use empiroar_storage::{is_remote, StorageBackend};

use crate::error::{Result, TreesError};
use crate::plan::chrom_plan::{ChromPlan, PlanIrregularities};
use crate::plan::{PlanFingerprint, PlanPolicy};

/// Schema version of the JSON report.
///
/// Checked on read rather than trusted: the report is the only thing tying pass two
/// to pass one, and a field this module renames later must fail loudly instead of
/// deserialising into a default that reads as "nothing irregular happened".
pub const REFERENCE_REPORT_VERSION: u32 = 1;

/// The JSON report path for a FASTA.
pub fn report_uri_for(fasta_uri: &str) -> String {
    replace_extension(fasta_uri, "reference.json")
}

/// What the reference pass drew and what it could not honour.
///
/// Every field is a count of *rows* except [`ReferenceTally::positions`], because
/// the draw is per row while the FASTA holds one base per position. The two differ
/// exactly at multiallelic sites, and the identity
/// `selected == alt_major_positions + declined_wide_alt + declined_shared_position`
/// is what makes the numbers auditable rather than merely informative.
///
/// Plain data, and here rather than beside the draw that fills it in
/// `empiroar-simulation`, because it is a serde payload field on
/// [`ReferenceContig`] and this crate is the one that reads the report back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReferenceTally {
    /// Distinct planned positions, each of which got exactly one base.
    pub positions: u64,
    /// Rows the draw selected, before any were declined.
    pub selected: u64,
    /// Positions actually written alt-major.
    pub alt_major_positions: u64,
    /// Selected rows whose ALT is two characters wide, which one base cannot hold.
    ///
    /// Non-zero only for a site with more than four distinct states, where
    /// [`crate::plan::policy::nucleotide_label`] starts issuing two-nucleotide
    /// words.
    pub declined_wide_alt: u64,
    /// Selected rows that lost to another selected row at the same position.
    ///
    /// A multiallelic site is several rows at one base pair, and one base can be the
    /// ALT of only one of them. The first selected row with a single-base ALT wins;
    /// the rest are counted here.
    pub declined_shared_position: u64,
}

impl ReferenceTally {
    /// The fraction of positions written alt-major.
    ///
    /// The figure to compare against `alt_major_fraction`, and the reason the
    /// comparison is worth making: it is a per-position rate against a per-row
    /// fraction, so a plan full of multiallelic sites realises slightly less than
    /// was asked for.
    pub fn realised_alt_major_rate(&self) -> f64 {
        if self.positions == 0 {
            return 0.0;
        }
        self.alt_major_positions as f64 / self.positions as f64
    }

    /// Whether every selected row is accounted for.
    pub fn is_balanced(&self) -> bool {
        self.selected
            == self.alt_major_positions + self.declined_wide_alt + self.declined_shared_position
    }
}

/// One contig of the synthetic reference, in exactly the terms its `.fai` line
/// carries.
///
/// The five index fields are stored rather than recomputed so that a reader of the
/// report can check the `.fai` against it without re-deriving the layout, and so
/// that [`ReferenceReport::verify_plan`] can compare a contig's length against the
/// plan it claims to describe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceContig {
    /// Canonical chromosome label, as the plan spells it.
    pub chrom: String,
    /// Bases in the contig, which is the last planned position and not the
    /// chromosome's declared length.
    pub length: u64,
    /// Byte offset of the contig's first base in the FASTA.
    pub offset: u64,
    pub line_bases: u32,
    pub line_width: u32,
    /// Rows the plan holds for this chromosome.
    pub rows: u64,
    /// Sites the plan holds, which is fewer than `rows` when any site is
    /// multiallelic.
    pub sites: u64,
    /// The plan's fingerprint, which pass two re-checks before it decodes anything.
    pub fingerprint: PlanFingerprint,
    /// What the plan had to move or drop.
    pub irregularities: PlanIrregularities,
    /// What the reference pass drew.
    pub tally: ReferenceTally,
}

/// What pass one wrote, in the form pass two re-checks it.
///
/// The report is not a log. It is the contract between the two passes: the policy
/// they must share, the fingerprint of each plan the FASTA describes, and the counts
/// that say what the FASTA could not represent. A divergence found through it is an
/// error, never a warning — a run whose second pass planned different rows than its
/// first would align every row after the divergence against the wrong base, and the
/// dataset would be wrong in a way no later check could find.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceReport {
    pub version: u32,
    /// Where the FASTA was written.
    pub fasta_uri: String,
    /// Where its index was written. Derived from `fasta_uri` by the same rule
    /// `empiroar-convert`'s `FastaReferenceGenome::open` uses to find it — named in
    /// prose rather than linked because this crate deliberately has no edge to
    /// convert.
    pub fai_uri: String,
    /// The policy both passes must share.
    pub policy: PlanPolicy,
    /// One entry per non-empty plan, in write order.
    pub contigs: Vec<ReferenceContig>,
}

impl ReferenceReport {
    /// The contig for `chrom`, if the FASTA covers it.
    pub fn contig(&self, chrom: &str) -> Option<&ReferenceContig> {
        self.contigs.iter().find(|contig| contig.chrom == chrom)
    }

    /// Totals across every contig.
    pub fn tally(&self) -> ReferenceTally {
        self.contigs
            .iter()
            .fold(ReferenceTally::default(), |mut total, contig| {
                total.positions += contig.tally.positions;
                total.selected += contig.tally.selected;
                total.alt_major_positions += contig.tally.alt_major_positions;
                total.declined_wide_alt += contig.tally.declined_wide_alt;
                total.declined_shared_position += contig.tally.declined_shared_position;
                total
            })
    }

    /// Check that `plan` is the plan this reference was written from.
    ///
    /// Three things must agree, in the order a mismatch is most likely: the policy,
    /// because a differing `alt_major_seed` selects a different set of sites and a
    /// differing `allele_labelling` renames alleles; the presence of the contig,
    /// because a chromosome the FASTA never covered has no bases to align against;
    /// and the fingerprint, which is the only check that catches two plans agreeing
    /// on shape while disagreeing on a position or a label.
    pub fn verify_plan(&self, plan: &ChromPlan) -> Result<()> {
        if &self.policy != plan.policy() {
            return Err(TreesError::Config {
                detail: format!(
                    "the reference at {} was written under policy {:?}, but this pass plans \
                     under {:?}; the two passes must share one policy",
                    self.fasta_uri,
                    self.policy,
                    plan.policy()
                ),
            });
        }
        let chrom = plan.chrom();
        let contig = self.contig(chrom).ok_or_else(|| TreesError::Config {
            detail: format!(
                "the reference at {} has no contig for {chrom}; it covers {}",
                self.fasta_uri,
                self.contig_names()
            ),
        })?;
        plan.verify_fingerprint(contig.fingerprint)?;
        if contig.rows != plan.row_count() as u64 {
            return Err(TreesError::Config {
                detail: format!(
                    "the reference at {} describes {} row(s) of {chrom} but this pass planned \
                     {}; the fingerprints agreed, so one of the two was written by a build \
                     whose fingerprint no longer covers row count",
                    self.fasta_uri,
                    contig.rows,
                    plan.row_count()
                ),
            });
        }
        Ok(())
    }

    /// Check every plan of a run. Fails on the first divergence.
    pub fn verify_plans<'a>(&self, plans: impl IntoIterator<Item = &'a ChromPlan>) -> Result<()> {
        for plan in plans {
            if plan.is_empty() {
                continue;
            }
            self.verify_plan(plan)?;
        }
        Ok(())
    }

    /// Serialise to the bytes [`ReferenceReport::read`] expects.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        serde_json::to_vec_pretty(self).map_err(|e| {
            TreesError::Io(io::Error::other(format!(
                "failed to serialise the reference report: {e}"
            )))
        })
    }

    /// Write the report to `uri`.
    pub fn write(&self, uri: &str, storage: &dyn StorageBackend) -> Result<()> {
        put_small_file(uri, self.to_json()?, storage)
    }

    /// Read a report back, rejecting one this build cannot interpret.
    pub fn read(uri: &str, storage: &dyn StorageBackend) -> Result<Self> {
        let bytes = storage.read_file(uri).map_err(|e| {
            TreesError::Io(io::Error::other(format!(
                "failed to read the reference report at {uri}: {e}"
            )))
        })?;
        let report: Self = serde_json::from_slice(&bytes).map_err(|e| TreesError::Config {
            detail: format!("the reference report at {uri} is not one this build can read: {e}"),
        })?;
        if report.version != REFERENCE_REPORT_VERSION {
            return Err(TreesError::Config {
                detail: format!(
                    "the reference report at {uri} is version {}, but this build writes and \
                     reads version {REFERENCE_REPORT_VERSION}",
                    report.version
                ),
            });
        }
        Ok(report)
    }

    fn contig_names(&self) -> String {
        if self.contigs.is_empty() {
            return "nothing".to_owned();
        }
        self.contigs
            .iter()
            .map(|contig| contig.chrom.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

impl fmt::Display for ReferenceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tally = self.tally();
        write!(
            f,
            "{} contig(s) at {}, {} planned position(s), {} written alt-major ({:.4} of \
             a requested {:.4})",
            self.contigs.len(),
            self.fasta_uri,
            tally.positions,
            tally.alt_major_positions,
            tally.realised_alt_major_rate(),
            self.policy.alt_major_fraction,
        )?;
        if tally.declined_wide_alt > 0 || tally.declined_shared_position > 0 {
            write!(
                f,
                "; {} draw(s) declined ({} ALT too wide for one base, {} sharing a position \
                 with an already alt-major row)",
                tally.declined_wide_alt + tally.declined_shared_position,
                tally.declined_wide_alt,
                tally.declined_shared_position,
            )?;
        }
        Ok(())
    }
}

/// The path of one of a pass's three artefacts, derived from the FASTA's.
///
/// All three share a stem and differ only in extension, which is what lets pass two
/// find the index and the report from the single path a user gave. A private copy of
/// the same two lines `empiroar-simulation`'s reference writer keeps for the `.fai`:
/// the alternative is for one of the two crates to export a filename helper the
/// other calls, and a `.fai` rule reaching across a crate boundary is a worse
/// coupling than two derivations that are each three lines long and each pinned by
/// their own test.
fn replace_extension(uri: &str, extension: &str) -> String {
    Path::new(uri)
        .with_extension(extension)
        .to_string_lossy()
        .into_owned()
}

/// Write a file small enough to hold in memory through the storage abstraction.
///
/// The report is one JSON object, so it goes through [`StorageBackend`] and a remote
/// destination needs no special case — an [`InMemoryStorageBackend`] can stand in for
/// one in a test. The FASTA itself cannot, which is why the copy of this helper in
/// `empiroar-simulation` sits beside a streaming writer.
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
        .map_err(|e| TreesError::Io(io::Error::other(format!("failed to write {uri}: {e}"))))
}

static_assert_send_sync!(ReferenceReport);

#[cfg(test)]
mod tests {
    use empiroar_storage::InMemoryStorageBackend;

    use crate::fixtures;
    use crate::plan::chroms::ChromSpec;
    use crate::plan::policy::AlleleLabelling;

    use super::*;

    /// Remote-looking on purpose: [`put_small_file`] creates parent directories for a
    /// local URI, and a report test has no business touching the filesystem to check
    /// a JSON round trip. [`InMemoryStorageBackend`] stands in for the object store.
    const FASTA_URI: &str = "s3://bucket/run/synthetic.fasta";

    fn policy(fraction: f64, seed: u64) -> PlanPolicy {
        PlanPolicy {
            allele_labelling: AlleleLabelling::RelabelNonNucleotide,
            alt_major_fraction: fraction,
            alt_major_seed: seed,
        }
    }

    fn plans_of(
        handle: &crate::trees::handle::TreeSeqHandle,
        spec: &str,
        policy: &PlanPolicy,
    ) -> Vec<ChromPlan> {
        let spec = ChromSpec::parse(spec).expect("spec");
        ChromPlan::build_all(handle, &spec, policy).expect("plans")
    }

    fn three_tree_plans(policy: &PlanPolicy) -> Vec<ChromPlan> {
        plans_of(&fixtures::three_tree_diploid_cohort(), "chr1:0-300", policy)
    }

    /// A report for `plans`, assembled as `empiroar-simulation`'s `write_reference`
    /// assembles one but without a FASTA behind it.
    ///
    /// The tally is the one part this crate cannot derive, because the alt-major draw
    /// belongs to the writer that consumes it. Every planned position is recorded as
    /// drawn, which is what an `alt_major_fraction` of 1.0 produces; what a real draw
    /// yields is asserted by the FASTA tests on the other side of the split. Nothing
    /// here reads the tally except [`ReferenceReport::tally`], whose whole job is to
    /// add the contigs up, and [`ReferenceReport::verify_plan`] reads none of it.
    fn report_of(plans: &[ChromPlan]) -> ReferenceReport {
        let contigs = plans
            .iter()
            .filter(|plan| !plan.is_empty())
            .map(|plan| {
                let mut distinct = plan.positions().to_vec();
                distinct.dedup();
                let positions = distinct.len() as u64;
                ReferenceContig {
                    chrom: plan.chrom().to_owned(),
                    length: u64::from(*plan.positions().last().expect("a non-empty plan")),
                    // The three `.fai` layout fields are what pass two hands to the
                    // aligner, and nothing in this crate reads them; the writer that
                    // produces them pins them against the bytes it wrote.
                    offset: 0,
                    line_bases: 60,
                    line_width: 61,
                    rows: plan.row_count() as u64,
                    sites: plan.site_count() as u64,
                    fingerprint: plan.fingerprint(),
                    irregularities: *plan.irregularities(),
                    tally: ReferenceTally {
                        positions,
                        selected: positions,
                        alt_major_positions: positions,
                        declined_wide_alt: 0,
                        declined_shared_position: 0,
                    },
                }
            })
            .collect();
        ReferenceReport {
            version: REFERENCE_REPORT_VERSION,
            fasta_uri: FASTA_URI.to_owned(),
            fai_uri: replace_extension(FASTA_URI, "fai"),
            policy: plans.first().map(|plan| *plan.policy()).unwrap_or_default(),
            contigs,
        }
    }

    #[test]
    fn the_report_path_sits_beside_the_fasta_it_describes() {
        assert_eq!(
            report_uri_for("/tmp/run/synthetic.fasta"),
            "/tmp/run/synthetic.reference.json"
        );
        // A remote URI keeps its scheme: the derivation rewrites the extension in
        // place and does not normalise `s3://`.
        assert_eq!(
            report_uri_for("s3://bucket/run/synthetic.fasta"),
            "s3://bucket/run/synthetic.reference.json"
        );
    }

    #[test]
    fn the_report_round_trips_through_storage() {
        let plans = three_tree_plans(&policy(0.5, 11));
        let report = report_of(&plans);
        let storage = InMemoryStorageBackend::new();
        let uri = report_uri_for(FASTA_URI);
        report.write(&uri, &storage).expect("write");
        let read_back = ReferenceReport::read(&uri, &storage).expect("read");
        assert_eq!(read_back, report);
        assert_eq!(read_back.policy, *plans[0].policy());
        assert_eq!(read_back.contigs[0].fingerprint, plans[0].fingerprint());
        assert_eq!(
            read_back.contigs[0].irregularities,
            *plans[0].irregularities()
        );
        read_back
            .verify_plans(&plans)
            .expect("the plans it was written from");
    }

    #[test]
    fn a_report_from_an_unreadable_version_is_rejected() {
        let mut report = report_of(&three_tree_plans(&policy(0.5, 11)));
        report.version = REFERENCE_REPORT_VERSION + 1;
        let uri = report_uri_for(FASTA_URI);
        let storage = InMemoryStorageBackend::new();
        report.write(&uri, &storage).expect("write");
        let err = ReferenceReport::read(&uri, &storage).expect_err("version");
        assert!(err.to_string().contains("version"), "unexpected: {err}");
    }

    /// Divergence between the two passes is an error, never a warning: a second pass
    /// planning under a different seed would align rows against bases chosen for
    /// other rows, and nothing downstream could detect it.
    #[test]
    fn verify_plan_rejects_a_plan_built_under_a_different_policy() {
        let report = report_of(&three_tree_plans(&policy(0.5, 11)));
        let divergent = three_tree_plans(&policy(0.5, 12));
        let err = report.verify_plan(&divergent[0]).expect_err("seed change");
        assert!(
            matches!(err, TreesError::Config { .. }),
            "unexpected error: {err}"
        );
        assert!(err.to_string().contains("share one policy"));
    }

    #[test]
    fn verify_plan_rejects_a_plan_whose_rows_the_reference_never_covered() {
        let report = report_of(&three_tree_plans(&policy(0.5, 11)));
        // Same policy, different chromosome boundaries, so the same seed produces a
        // plan the FASTA cannot describe.
        let handle = fixtures::three_tree_diploid_cohort();
        let elsewhere = plans_of(&handle, "chr2:0-300", &policy(0.5, 11));
        let err = report.verify_plan(&elsewhere[0]).expect_err("wrong contig");
        assert!(err.to_string().contains("no contig for chr2"), "{err}");

        // A plan of the right chromosome whose contents differ fails on the
        // fingerprint rather than on the contig lookup.
        let shortened = plans_of(&handle, "chr1:0-160", &policy(0.5, 11));
        let err = report.verify_plan(&shortened[0]).expect_err("fingerprint");
        assert!(
            matches!(err, TreesError::PlanFingerprintMismatch { .. }),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn the_report_totals_every_contig() {
        let handle = fixtures::three_tree_diploid_cohort();
        let plans = plans_of(&handle, "chr1:0-160,chr2:160-300", &policy(1.0, 1));
        let report = report_of(&plans);
        assert_eq!(report.contigs.len(), 2);
        let total = report.tally();
        assert_eq!(total.positions, 6);
        assert_eq!(total.alt_major_positions, 6);
        assert_eq!(total.realised_alt_major_rate(), 1.0);
        assert!(total.is_balanced(), "{total:?}");
        assert_eq!(ReferenceTally::default().realised_alt_major_rate(), 0.0);
    }
}
