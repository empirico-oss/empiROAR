//! The per-chromosome plan, built from the tables alone.
//!
//! # The claim
//!
//! Every row a chromosome will produce — how many there are, what base pair each
//! sits at, and what its REF and ALT labels are — is a pure function of the site,
//! mutation, node and individual tables. No tree is traversed here and no genotype
//! is decoded. [`ChromPlan::build`] therefore reads the tables once, in one forward
//! pass, and hands out random access to any row afterwards.
//!
//! That is not an optimisation, it is what makes the crate's read path possible at
//! all. `write_chrom_partitions_with_mappings_with_storage` asks a source
//! `get_variants_per_chrom` *before* it reads any window, and then reads windows
//! concurrently and out of order. A `.trees` file is a forward cursor, so a row
//! count that required a decode pass would have to be materialised into a spill
//! file — hundreds of gigabytes at the target scale. It does not: the count is
//!
//! ```text
//! sites in the chromosome's interval + sum over those sites of (distinct ALTs - 1)
//! ```
//!
//! and `plan::chrom_plan` is the only place that arithmetic is done. The test
//! `the_planned_row_count_equals_a_full_forward_pass_over_the_trees` re-derives it
//! independently from the trees, because the claim is load-bearing enough that a
//! self-consistent plan proves nothing.
//!
//! # What this module decides
//!
//! Nothing. Positions come from [`crate::plan::positions`], allele labels and the
//! multiallelic split from [`crate::plan::alleles`], the chromosome interval and
//! the local coordinate from [`crate::plan::chroms`], ploidy and the sample-column
//! map from [`crate::plan::ploidy`], and the fingerprint from
//! [`crate::plan::policy`]. This module composes them in the one order both passes
//! of the reference workflow must share, and it is *only* worth having as a module
//! because that order is itself a decision: one [`PositionMapper`] per chromosome,
//! advanced once per **site**, and one `observe_row` per emitted **row**.
//!
//! # Memory
//!
//! This is the one place in the crate where per-site storage is unavoidable, so the
//! layout is column-wise with compact types rather than a `Vec<Row>` of `String`s:
//!
//! | column | type | bytes/row |
//! |---|---|---|
//! | base pair | `u32` | 4 |
//! | site table row | `u32` | 4 |
//! | REF label | [`AlleleCode`] | 2 |
//! | ALT label | [`AlleleCode`] | 2 |
//! | mutation CSR offset | `u32` | 4 |
//!
//! [`BYTES_PER_ROW`] is 16, plus 4 bytes per mutation in the flat CSR array —
//! about 20 bytes for the overwhelmingly common one-mutation row, so 20 million
//! rows cost roughly 400 MB. The equivalent `Vec<PlannedRow>` with two `String`s
//! would be over 100 bytes a row before counting the allocator's per-`String`
//! overhead, and `size_of_the_row_columns_stays_compact` fails if a column ever
//! grows back into one.
//!
//! Site positions are deliberately *not* stored: the decoder needs the
//! tree-sequence coordinate only once per window, to seek its cursor, and can read
//! it from the site table via [`PlannedRow::site_row`]. Storing it would add 8
//! bytes to every row to save one table lookup per batch.

use std::fmt;
use std::mem;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{Result, TreesError};
use crate::plan::alleles::{split_site_into, SiteMutation, SplitScratch};
use crate::plan::chroms::{ChromSpec, Gaps};
use crate::plan::ploidy::SampleColumns;
use crate::plan::policy::{PlanFingerprint, PlanFingerprintBuilder, PlanPolicy};
use crate::plan::positions::{PositionIrregularity, PositionMapper};
use crate::trees::handle::TreeSeqHandle;

/// Plan storage per row, excluding the flat mutation index array.
///
/// A constant rather than a comment so the figure in the module docs and the
/// figure a report prints cannot drift apart. See [`ChromPlan::heap_bytes`] for the
/// total including mutations.
pub const BYTES_PER_ROW: usize =
    2 * mem::size_of::<u32>() + 2 * mem::size_of::<AlleleCode>() + mem::size_of::<u32>();

// A ceiling, enforced at compile time. At tens of millions of rows every byte is
// tens of megabytes, so a column growing — a `String` label, an `f64` position —
// must be a deliberate change to this constant rather than a quiet regression.
const _: () = assert!(BYTES_PER_ROW <= 20);

/// An allele label, stored in two bytes.
///
/// [`crate::plan::alleles`] emits labels from a closed vocabulary: a single
/// nucleotide passed through, or one of the twenty relabelling words, of which the
/// longest are two characters (`AA` .. `TT`). Both fit in `[u8; 2]` with the length
/// recovered from whether the second byte is zero, which is why a plan can carry
/// tens of millions of REF/ALT pairs without a `String` per row.
///
/// Construction is fallible rather than truncating: if the labelling vocabulary
/// ever grows a three-character word, that must fail loudly at plan build instead
/// of writing a dataset whose ALTs are quietly cut short.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlleleCode([u8; 2]);

impl AlleleCode {
    /// Encode a label, or `None` when it does not fit the vocabulary this type
    /// covers: one or two bytes, ASCII, no interior NUL.
    ///
    /// `None` rather than an error so the caller can attach the site position that
    /// makes the message actionable; this type has no idea which site it is for.
    pub fn from_label(label: &str) -> Option<Self> {
        let bytes = label.as_bytes();
        if bytes.is_empty() || bytes.len() > 2 || !label.is_ascii() || bytes.contains(&0) {
            return None;
        }
        let mut packed = [0u8; 2];
        packed[..bytes.len()].copy_from_slice(bytes);
        Some(Self(packed))
    }

    /// Label length in bytes, one or two.
    #[inline]
    pub fn len(&self) -> usize {
        if self.0[1] == 0 {
            1
        } else {
            2
        }
    }

    /// Always false; present because clippy asks for it next to `len`, and because
    /// [`AlleleCode::from_label`] rejects the empty label outright.
    #[inline]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The label, borrowed out of the code itself so reading a row allocates
    /// nothing.
    #[inline]
    pub fn as_str(&self) -> &str {
        // `from_label` accepted only ASCII, so this is always valid UTF-8. The
        // fallback exists to keep a corrupted code from panicking inside the
        // writer rather than to describe a reachable state.
        std::str::from_utf8(&self.0[..self.len()]).unwrap_or("")
    }
}

impl fmt::Display for AlleleCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What the plan had to move or drop, for the JSON report.
///
/// Reported rather than logged and forgotten. Each of these is a legitimate
/// outcome that is also exactly what a misconfigured run looks like: a chromosome
/// spec off by one megabase drops sites into a gap, and a coordinate space too
/// small for its mutation rate bumps every position after the first collision. The
/// caller decides whether the numbers are expected; the fingerprint folds the
/// position counters in either way, so the two passes cannot disagree about them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PlanIrregularities {
    /// Collision bumps applied while mapping site coordinates to base pairs.
    pub positions: PositionIrregularity,
    /// Coordinate space the chromosome spec leaves uncovered. A property of the
    /// spec and the tree sequence, so every chromosome's plan reports the same
    /// value.
    pub gaps: Gaps,
    /// Sites in this chromosome that produced more than one row.
    pub multiallelic_sites: u64,
    /// Sites in this chromosome that produce no rows at all: those with no
    /// mutations, and those whose every mutation reverts to the ancestral state.
    /// Both segregate nothing, and are dropped rather than written as an all-REF
    /// variant — there is no ALT for a carrier bitmap to be about. Counted
    /// together because nothing downstream can tell them apart: each is a site the
    /// dataset does not contain.
    pub monomorphic_sites: u64,
    /// Sites the chromosome spec does not cover at all, and which therefore appear
    /// in no chromosome's output. Counted over the whole site table, so — like
    /// [`PlanIrregularities::gaps`] — it is the same in every plan built from one
    /// spec.
    pub sites_in_no_chromosome: u64,
}

impl PlanIrregularities {
    /// True when no site was moved and none was dropped.
    ///
    /// Multiallelic splitting is deliberately not counted against cleanliness: it
    /// is the specified behaviour for a multiallelic site, not a loss of
    /// information. Everything else here means a site is not where, or not in the
    /// dataset that, a naive reading of the tree sequence would suggest.
    pub fn is_clean(&self) -> bool {
        self.positions.is_clean()
            && self.gaps.is_empty()
            && self.monomorphic_sites == 0
            && self.sites_in_no_chromosome == 0
    }
}

/// The serialisable summary of a plan.
///
/// The reference pass writes this into its report and the ingest pass reads it
/// back, so the two are driven by one record instead of by two call sites that
/// pass the same arguments. The plan itself is far too large to serialise
/// and does not need to be: `policy` plus the same `.trees` file reproduces it
/// exactly, and `fingerprint` is the proof that it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanSummary {
    pub chrom: String,
    /// Rows the chromosome will write, which is `get_variants_per_chrom`.
    pub rows: u64,
    /// Sites those rows came from. Differs from `rows` exactly when some site was
    /// multiallelic.
    pub sites: u64,
    /// Genotype columns, i.e. diploid individuals.
    pub individuals: usize,
    pub fingerprint: PlanFingerprint,
    pub policy: PlanPolicy,
    pub irregularities: PlanIrregularities,
}

/// One planned row, borrowed out of the plan.
///
/// A view rather than a stored struct: the plan keeps its columns separately (see
/// the module docs), and materialising a row is three indexed loads and a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedRow<'a> {
    /// The row's index within its chromosome, which is the ordinal the writer and
    /// the missingness mask both key on.
    pub index: usize,
    /// Base pair, strictly increasing across the chromosome's rows.
    pub pos: u32,
    /// The site table row this came from. Rows split out of one multiallelic site
    /// share it, and its `position` is the tree-sequence coordinate a decoder seeks
    /// its cursor to.
    pub site_row: usize,
    /// The mutation table rows whose derived state is this row's ALT. Never empty,
    /// and passed straight through from [`crate::plan::alleles::split_site`] so
    /// that "which mutations carry this ALT" is decided in exactly one place.
    pub mutation_rows: &'a [u32],
    /// Compact form of the labels; read them through [`PlannedRow::ref_allele`] and
    /// [`PlannedRow::alt_allele`].
    ref_code: &'a AlleleCode,
    alt_code: &'a AlleleCode,
}

impl<'a> PlannedRow<'a> {
    /// The REF label, borrowed from the plan.
    #[inline]
    pub fn ref_allele(&self) -> &'a str {
        self.ref_code.as_str()
    }

    /// The ALT label, borrowed from the plan.
    #[inline]
    pub fn alt_allele(&self) -> &'a str {
        self.alt_code.as_str()
    }

    /// Whether the ALT is a single base, and so can be written into the synthetic
    /// reference as an alt-major site. The FASTA holds one base per position, and
    /// the fifth and later ALTs of a relabelled site are two characters wide.
    #[inline]
    pub fn alt_is_single_base(&self) -> bool {
        self.alt_code.len() == 1
    }
}

/// The complete row list for one chromosome.
///
/// Immutable once built and `Send + Sync`, so one `Arc<ChromPlan>` serves every
/// concurrent `next_batch` as well as the reference pass that ran before them.
pub struct ChromPlan {
    chrom: String,
    policy: PlanPolicy,
    /// Column-wise storage; all five have length `row_count`, except
    /// `mutation_offsets`, which has `row_count + 1`.
    positions: Vec<u32>,
    site_rows: Vec<u32>,
    ref_codes: Vec<AlleleCode>,
    alt_codes: Vec<AlleleCode>,
    /// CSR: row `i`'s mutations are `mutation_rows[offsets[i]..offsets[i + 1]]`.
    /// `u32` because tskit table ids are `i32`, so neither a mutation row nor the
    /// total number of mutations can exceed `i32::MAX`.
    mutation_offsets: Vec<u32>,
    mutation_rows: Vec<u32>,
    /// Shared, because ploidy validation and the column map are properties of the
    /// cohort rather than of a chromosome, and [`SampleColumns`] is deliberately
    /// not `Clone`.
    sample_columns: Arc<SampleColumns>,
    site_count: u64,
    fingerprint: PlanFingerprint,
    irregularities: PlanIrregularities,
}

// One `Arc<ChromPlan>` is shared by every window the writer reads concurrently.
// Asserted rather than assumed because the property is what lets `source` implement
// `GenotypeBatchSource` at all.
static_assert_send_sync!(ChromPlan);

impl ChromPlan {
    /// Plan one chromosome.
    ///
    /// `chrom` must name a chromosome in `spec`; canonicalising a user's `--chrom`
    /// is the CLI's job, since `spec` already holds canonical labels and this is
    /// not the place to start rewriting them.
    ///
    /// Building every chromosome of a multi-chromosome run this way costs one site
    /// table scan per chromosome. [`ChromPlan::build_all`] does the same work in a
    /// single scan and produces identical plans.
    ///
    /// Only `chrom`'s own sites are labelled, so a site elsewhere in the coordinate
    /// space that no policy can label fails `build_all` but not this. That is the
    /// right asymmetry: one chromosome's plan, and therefore its fingerprint, must
    /// not depend on another chromosome's contents.
    pub fn build(
        handle: &TreeSeqHandle,
        spec: &ChromSpec,
        chrom: &str,
        policy: &PlanPolicy,
    ) -> Result<Self> {
        let index =
            spec.names()
                .position(|name| name == chrom)
                .ok_or_else(|| TreesError::ChromSpec {
                    detail: format!(
                        "chromosome {chrom} is not in the specification, which covers {}",
                        spec.names().collect::<Vec<_>>().join(", ")
                    ),
                })?;
        let mut wanted = vec![false; spec.len()];
        wanted[index] = true;
        plan_chromosomes(handle, spec, policy, &wanted)?
            .into_iter()
            .next()
            .ok_or_else(|| TreesError::ChromSpec {
                detail: format!("no plan was produced for {chrom}"),
            })
    }

    /// Plan every chromosome in `spec`, in its write order, from one scan of the
    /// site table.
    ///
    /// The scan visits sites in ascending position order and the spec's intervals
    /// ascend and do not overlap, so each chromosome's [`PositionMapper`] still
    /// sees its own sites in order — which it must, since the mapper bumps an
    /// out-of-order site far forward rather than rejecting it.
    pub fn build_all(
        handle: &TreeSeqHandle,
        spec: &ChromSpec,
        policy: &PlanPolicy,
    ) -> Result<Vec<Self>> {
        plan_chromosomes(handle, spec, policy, &vec![true; spec.len()])
    }

    /// The chromosome this plan is for.
    pub fn chrom(&self) -> &str {
        &self.chrom
    }

    /// Number of rows, which is what `get_variants_per_chrom` returns.
    #[inline]
    pub fn row_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Number of sites those rows came from.
    #[inline]
    pub fn site_count(&self) -> usize {
        // Stored as a counter rather than derived by scanning `site_rows` for
        // changes, so a report can be produced without touching the columns.
        self.site_count as usize
    }

    /// The cohort's node-to-column map, shared with every other chromosome's plan.
    pub fn sample_columns(&self) -> &SampleColumns {
        &self.sample_columns
    }

    /// The same map as an `Arc`, for a decoder that outlives a borrow of the plan.
    pub fn shared_sample_columns(&self) -> Arc<SampleColumns> {
        Arc::clone(&self.sample_columns)
    }

    /// The policy this plan was built under.
    pub fn policy(&self) -> &PlanPolicy {
        &self.policy
    }

    pub fn fingerprint(&self) -> PlanFingerprint {
        self.fingerprint
    }

    pub fn irregularities(&self) -> &PlanIrregularities {
        &self.irregularities
    }

    /// Base pairs in row order. Strictly increasing.
    ///
    /// Exposed as a slice because the reference pass walks all of them to size its
    /// FASTA contig, and doing that through [`ChromPlan::rows`] would build a row
    /// view per position for nothing.
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    /// Row `index`, or `None` past the end.
    ///
    /// Random access, not iteration: `next_batch(chrom, start, count)` addresses an
    /// arbitrary window and the writer calls it out of order.
    #[inline]
    pub fn row(&self, index: usize) -> Option<PlannedRow<'_>> {
        let pos = *self.positions.get(index)?;
        let lo = self.mutation_offsets[index] as usize;
        let hi = self.mutation_offsets[index + 1] as usize;
        Some(PlannedRow {
            index,
            pos,
            site_row: self.site_rows[index] as usize,
            mutation_rows: &self.mutation_rows[lo..hi],
            ref_code: &self.ref_codes[index],
            alt_code: &self.alt_codes[index],
        })
    }

    /// `count` rows starting at `start`, clamped to the end of the chromosome.
    ///
    /// Clamped rather than rejected: the writer derives its last window from a row
    /// count it got from this same plan, but a short final window is ordinary and
    /// an error there would fail a correct run.
    pub fn window(&self, start: usize, count: usize) -> PlannedRows<'_> {
        let start = start.min(self.row_count());
        let end = start.saturating_add(count).min(self.row_count());
        PlannedRows {
            plan: self,
            next: start,
            end,
        }
    }

    /// Every row, in order.
    pub fn rows(&self) -> PlannedRows<'_> {
        self.window(0, self.row_count())
    }

    /// Check a fingerprint recorded by an earlier pass against this plan.
    ///
    /// `expected` is what the reference pass wrote into its report. A mismatch
    /// means the FASTA base at a base pair is not the REF of the row that would be
    /// written there, which is silent data corruption, so it is an error and never
    /// a warning.
    pub fn verify_fingerprint(&self, expected: PlanFingerprint) -> Result<()> {
        if expected == self.fingerprint {
            return Ok(());
        }
        Err(TreesError::PlanFingerprintMismatch {
            chrom: self.chrom.clone(),
            expected: expected.value(),
            found: self.fingerprint.value(),
        })
    }

    /// The record the JSON report carries.
    pub fn summary(&self) -> PlanSummary {
        PlanSummary {
            chrom: self.chrom.clone(),
            rows: self.row_count() as u64,
            sites: self.site_count,
            individuals: self.sample_columns.num_individuals(),
            fingerprint: self.fingerprint,
            policy: self.policy,
            irregularities: self.irregularities,
        }
    }

    /// Heap the plan's columns occupy, for a run that wants to report it.
    ///
    /// Capacities rather than lengths: what a run has to fit in RAM is what was
    /// allocated, not what was filled.
    pub fn heap_bytes(&self) -> usize {
        self.positions.capacity() * mem::size_of::<u32>()
            + self.site_rows.capacity() * mem::size_of::<u32>()
            + self.ref_codes.capacity() * mem::size_of::<AlleleCode>()
            + self.alt_codes.capacity() * mem::size_of::<AlleleCode>()
            + self.mutation_offsets.capacity() * mem::size_of::<u32>()
            + self.mutation_rows.capacity() * mem::size_of::<u32>()
    }
}

/// Hand-written: the columns are tens of millions of entries long, and a derived
/// impl would make a failing assertion print all of them. The shape is what a
/// debug print is for here.
impl fmt::Debug for ChromPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChromPlan")
            .field("chrom", &self.chrom)
            .field("rows", &self.row_count())
            .field("sites", &self.site_count)
            .field("individuals", &self.sample_columns.num_individuals())
            .field("first_bp", &self.positions.first())
            .field("last_bp", &self.positions.last())
            .field("fingerprint", &self.fingerprint)
            .field("irregularities", &self.irregularities)
            .finish()
    }
}

/// Iterator over a window of planned rows.
///
/// A named type rather than `impl Iterator` so a decoder can store one, and
/// [`ExactSizeIterator`] so a batch builder can size its buffers before it starts.
#[derive(Debug, Clone)]
pub struct PlannedRows<'a> {
    plan: &'a ChromPlan,
    next: usize,
    end: usize,
}

impl<'a> Iterator for PlannedRows<'a> {
    type Item = PlannedRow<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.end {
            return None;
        }
        let row = self.plan.row(self.next);
        self.next += 1;
        row
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.end - self.next;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for PlannedRows<'_> {}

/// The one forward pass over the site and mutation tables.
///
/// `wanted[i]` selects the chromosomes to build; the rest are skipped but still
/// counted, because [`PlanIrregularities::sites_in_no_chromosome`] is a fact about
/// the spec and must not depend on which chromosome was asked for.
fn plan_chromosomes(
    handle: &TreeSeqHandle,
    spec: &ChromSpec,
    policy: &PlanPolicy,
    wanted: &[bool],
) -> Result<Vec<ChromPlan>> {
    // Cheap, and the failure mode it catches is silent: a NaN `alt_major_fraction`
    // otherwise surfaces as "no site was ever drawn alt-major", which looks like a
    // working run. The pipeline validates too; validating twice costs a compare.
    policy.validate()?;
    // Construction cannot check the sequence length, and a spec deserialised from a
    // report has had no validation at all until now. The gaps go into every plan's
    // irregularities so the caller sees them without a second call.
    let gaps = spec.validate_for(handle.sequence_length())?;
    // Ploidy first: a haploid cohort read as diploid produces a plausible dataset
    // with every genotype wrong, so it must be rejected before a row is planned.
    let sample_columns = Arc::new(SampleColumns::from_trees(handle)?);

    let mut builders: Vec<Option<PlanBuilder>> = spec
        .chroms()
        .iter()
        .zip(wanted)
        .map(|(interval, build)| build.then(|| PlanBuilder::new(interval.name.clone(), *policy)))
        .collect();

    let num_mutations = handle.num_mutations();
    let mut mutation_cursor = 0usize;
    // Reused across sites. At tens of millions of sites, a fresh `Vec` for the two
    // or three mutations a site carries is pure allocator traffic.
    let mut site_mutations: Vec<SiteMutation<'_>> = Vec::new();
    // Likewise reused: the split's own buffers, so a site costs no allocation once
    // they have grown to the widest site the pass has seen.
    let mut split_scratch = SplitScratch::new();
    let mut sites_in_no_chromosome = 0u64;

    for site_row in 0..handle.num_sites() {
        let site = handle.site(site_row).ok_or_else(|| TreesError::Tskit {
            context: format!(
                "reading site table row {site_row} of {}",
                handle.origin().display()
            ),
            source: "the site table is shorter than its own row count".into(),
        })?;

        // tskit guarantees the mutation table is sorted by site, so one shared
        // cursor covers the whole table in a single forward pass rather than a
        // per-site search or an index.
        let site_id = i32::try_from(site_row).map_err(|_| TreesError::Tskit {
            context: format!("site table row {site_row} does not fit a tskit id"),
            source: "tskit table ids are i32".into(),
        })?;
        site_mutations.clear();
        while mutation_cursor < num_mutations {
            let mutation = handle
                .mutation(mutation_cursor)
                .ok_or_else(|| TreesError::Tskit {
                    context: format!("reading mutation table row {mutation_cursor}"),
                    source: "the mutation table is shorter than its own row count".into(),
                })?;
            if mutation.site > site_id {
                break;
            }
            if mutation.site == site_id {
                site_mutations.push(SiteMutation {
                    mutation_index: mutation_cursor,
                    derived_state: mutation.derived_state,
                });
            }
            mutation_cursor += 1;
        }

        // `local`, never `site.position`: on any chromosome after the first the two
        // differ by the preceding chromosomes' lengths, and emitting the raw
        // coordinate produces a dataset that opens fine with every variant a
        // chromosome's length from where it belongs.
        let Some(located) = spec.locate(site.position) else {
            sites_in_no_chromosome += 1;
            continue;
        };
        let local = located.local;
        let Some(builder) = builders.get_mut(located.index).and_then(Option::as_mut) else {
            continue;
        };
        builder.push_site(
            site_row,
            site.position,
            local,
            site.ancestral_state,
            &site_mutations,
            &mut split_scratch,
        )?;
    }

    Ok(builders
        .into_iter()
        .flatten()
        .map(|b| b.finish(Arc::clone(&sample_columns), gaps, sites_in_no_chromosome))
        .collect())
}

/// Accumulates one chromosome's columns while the site table is scanned.
///
/// Separate from [`ChromPlan`] so the plan has no mutable state and no half-built
/// form: a `ChromPlan` in hand is complete, fingerprinted and immutable.
struct PlanBuilder {
    chrom: String,
    policy: PlanPolicy,
    positions: Vec<u32>,
    site_rows: Vec<u32>,
    ref_codes: Vec<AlleleCode>,
    alt_codes: Vec<AlleleCode>,
    mutation_offsets: Vec<u32>,
    mutation_rows: Vec<u32>,
    mapper: PositionMapper,
    fingerprint: PlanFingerprintBuilder,
    irregularities: PlanIrregularities,
    site_count: u64,
    last_local: Option<f64>,
}

impl PlanBuilder {
    fn new(chrom: String, policy: PlanPolicy) -> Self {
        let fingerprint = PlanFingerprintBuilder::new(&policy, &chrom);
        Self {
            chrom,
            policy,
            positions: Vec::new(),
            site_rows: Vec::new(),
            ref_codes: Vec::new(),
            alt_codes: Vec::new(),
            // CSR offsets always start at zero, so row `i` spans
            // `offsets[i]..offsets[i + 1]` with no special case for the first row.
            mutation_offsets: vec![0],
            mutation_rows: Vec::new(),
            mapper: PositionMapper::new(),
            fingerprint,
            irregularities: PlanIrregularities::default(),
            site_count: 0,
            last_local: None,
        }
    }

    /// Add one site's rows.
    ///
    /// The order here is the contract both passes of the reference workflow share:
    /// split first, so a site that yields no rows never advances the position
    /// mapper; then one [`PositionMapper::next_bp`] per **site**, so a
    /// multiallelic site's rows all carry the same base pair; then one
    /// `observe_row` per **row**, in emission order.
    fn push_site(
        &mut self,
        site_row: usize,
        site_position: f64,
        local: f64,
        ancestral_state: &[u8],
        mutations: &[SiteMutation<'_>],
        scratch: &mut SplitScratch,
    ) -> Result<()> {
        // The mapper bumps a descending coordinate far forward instead of
        // rejecting it, and the only trace left would be a large `max_bump_bp`. A
        // valid tree sequence has strictly ascending site positions, so this
        // checks the assumption the mapper is being driven under rather than
        // trusting it.
        if let Some(previous) = self.last_local {
            if local <= previous {
                return Err(TreesError::Alleles {
                    site_position,
                    detail: format!(
                        "site table row {site_row} is at local coordinate {local} on {}, not \
                         past the previous site's {previous}; the plan requires ascending site \
                         positions and would otherwise emit invented base pairs",
                        self.chrom
                    ),
                });
            }
        }
        self.last_local = Some(local);

        let rows = split_site_into(
            site_position,
            ancestral_state,
            mutations,
            self.policy.allele_labelling,
            scratch,
        )?;
        if rows.is_empty() {
            self.irregularities.monomorphic_sites += 1;
            return Ok(());
        }
        if rows.len() > 1 {
            self.irregularities.multiallelic_sites += 1;
        }

        let pos = self.mapper.next_bp(local)?;
        let site_row_id = compact(site_row, site_position, "site table row")?;
        self.site_count += 1;

        for row in rows {
            let ref_code = encode(&row.ref_allele, site_position)?;
            let alt_code = encode(&row.alt_allele, site_position)?;
            for mutation in &row.mutation_indices {
                let compacted = compact(*mutation, site_position, "mutation table row")?;
                self.mutation_rows.push(compacted);
            }
            let end = compact(
                self.mutation_rows.len(),
                site_position,
                "mutation CSR offset",
            )?;
            self.positions.push(pos);
            self.site_rows.push(site_row_id);
            self.ref_codes.push(ref_code);
            self.alt_codes.push(alt_code);
            self.mutation_offsets.push(end);
            self.fingerprint
                .observe_row(pos, &row.ref_allele, &row.alt_allele);
        }
        Ok(())
    }

    fn finish(
        mut self,
        sample_columns: Arc<SampleColumns>,
        gaps: Gaps,
        sites_in_no_chromosome: u64,
    ) -> ChromPlan {
        self.irregularities.positions = self.mapper.irregularity();
        self.irregularities.gaps = gaps;
        self.irregularities.sites_in_no_chromosome = sites_in_no_chromosome;
        // Closed with the position counters, so a plan that bumped differently
        // cannot share a fingerprint with one that did not.
        let fingerprint = self.fingerprint.finish(&self.irregularities.positions);
        ChromPlan {
            chrom: self.chrom,
            policy: self.policy,
            positions: self.positions,
            site_rows: self.site_rows,
            ref_codes: self.ref_codes,
            alt_codes: self.alt_codes,
            mutation_offsets: self.mutation_offsets,
            mutation_rows: self.mutation_rows,
            sample_columns,
            site_count: self.site_count,
            fingerprint,
            irregularities: self.irregularities,
        }
    }
}

/// Pack a label into an [`AlleleCode`], naming the site if it does not fit.
fn encode(label: &str, site_position: f64) -> Result<AlleleCode> {
    AlleleCode::from_label(label).ok_or_else(|| TreesError::Alleles {
        site_position,
        detail: format!(
            "allele label {label:?} is not one or two ASCII bytes, so it does not fit the plan's \
             compact allele storage; the allele labelling vocabulary and this encoding must be \
             changed together"
        ),
    })
}

/// Narrow a table index to the `u32` the columns store.
///
/// Unreachable for any real tree sequence — tskit table ids are `i32`, so no table
/// can hold more rows than a `u32` addresses — but an `as` cast here would truncate
/// silently and point a row at the wrong mutation.
fn compact(value: usize, site_position: f64, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| TreesError::Alleles {
        site_position,
        detail: format!("{what} {value} does not fit the u32 the plan stores it in"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::plan::chroms::ChromInterval;
    use crate::trees::cursor::TreeCursor;
    use std::collections::BTreeSet;

    /// `(pos, ref, alt, mutation rows)` for every row, which is the whole of what a
    /// plan promises.
    fn rendered(plan: &ChromPlan) -> Vec<(u32, String, String, Vec<u32>)> {
        plan.rows()
            .map(|r| {
                (
                    r.pos,
                    r.ref_allele().to_owned(),
                    r.alt_allele().to_owned(),
                    r.mutation_rows.to_vec(),
                )
            })
            .collect()
    }

    fn plan_whole(handle: &TreeSeqHandle) -> ChromPlan {
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical name");
        ChromPlan::build(handle, &spec, "chr1", &PlanPolicy::default()).expect("plannable")
    }

    #[test]
    fn the_fixture_plans_the_rows_its_doc_comment_describes() {
        let handle = fixtures::three_tree_diploid_cohort();
        let plan = plan_whole(&handle);

        assert_eq!(plan.row_count(), 6);
        assert_eq!(plan.site_count(), 6);
        assert_eq!(plan.positions(), [10, 50, 110, 150, 210, 250]);
        assert_eq!(
            rendered(&plan),
            vec![
                (10, "A".into(), "T".into(), vec![0]),
                (50, "C".into(), "G".into(), vec![1]),
                (110, "G".into(), "A".into(), vec![2]),
                (150, "T".into(), "C".into(), vec![3]),
                (210, "A".into(), "G".into(), vec![4]),
                (250, "C".into(), "T".into(), vec![5]),
            ]
        );
        // The mutation a row points at must be the one whose derived state is the
        // row's ALT, on the node the fixture's topology puts the carriers under.
        for row in plan.rows() {
            let mutation = handle
                .mutation(row.mutation_rows[0] as usize)
                .expect("mutation row");
            assert_eq!(mutation.derived_state, row.alt_allele().as_bytes());
            assert_eq!(
                mutation.site as usize, row.site_row,
                "row {} points at a mutation of another site",
                row.index
            );
        }
        assert_eq!(plan.sample_columns().num_individuals(), 4);
        assert!(plan.irregularities().is_clean());
    }

    /// The central claim of the module: the row count is derivable from the tables
    /// alone. Re-derived here from the *trees* — site ids per tree, distinct derived
    /// states per site, gathered with a `BTreeSet` rather than through
    /// `plan::alleles` — so a shared bug in the splitter cannot make both sides
    /// agree.
    ///
    /// The ancestral state is removed from each site's set rather than assumed
    /// absent from it: a mutation naming it is a reversion, which is not an allele
    /// the site segregates and so is not a row. That is the same arithmetic tskit's
    /// own `variant.alleles` does when it reuses index 0 for such a state, and it is
    /// why `reverting_mutation_cohort` belongs in this loop — it is the one fixture
    /// whose site count is smaller than its number of mutated sites.
    #[test]
    fn the_planned_row_count_equals_a_full_forward_pass_over_the_trees() {
        for handle in [
            fixtures::three_tree_diploid_cohort(),
            fixtures::multiallelic_diploid_cohort(),
            fixtures::colliding_position_cohort(),
            fixtures::reverting_mutation_cohort(),
        ] {
            let mut expected_rows = 0usize;
            let mut expected_sites = 0usize;
            let mut cursor = TreeCursor::from_start(&handle).expect("cursor");
            while cursor.advance() {
                for site_row in cursor.site_ids() {
                    let ancestral = handle
                        .site(site_row)
                        .expect("site row")
                        .ancestral_state
                        .to_vec();
                    let mut states = BTreeSet::new();
                    for mutation_row in 0..handle.num_mutations() {
                        let mutation = handle.mutation(mutation_row).expect("mutation row");
                        if mutation.site as usize == site_row {
                            states.insert(mutation.derived_state.to_vec());
                        }
                    }
                    states.remove(&ancestral);
                    if states.is_empty() {
                        continue;
                    }
                    expected_sites += 1;
                    expected_rows += states.len();
                }
            }

            let plan = plan_whole(&handle);
            assert_eq!(
                plan.row_count(),
                expected_rows,
                "{handle:?}: planned row count must equal site/alt pairs found by traversal"
            );
            assert_eq!(plan.site_count(), expected_sites, "{handle:?}");
        }
    }

    #[test]
    fn a_multiallelic_site_becomes_one_row_per_alt_sharing_its_base_pair() {
        let handle = fixtures::multiallelic_diploid_cohort();
        let plan = plan_whole(&handle);

        assert_eq!(plan.row_count(), 4);
        assert_eq!(plan.site_count(), 2);
        assert_eq!(
            rendered(&plan),
            vec![
                (20, "A".into(), "C".into(), vec![2]),
                (20, "A".into(), "G".into(), vec![0]),
                (20, "A".into(), "T".into(), vec![1]),
                (60, "C".into(), "T".into(), vec![3]),
            ],
            "ALT order is the derived-state byte order, and each row keeps the mutation rows \
             carrying its own ALT rather than the table's order"
        );
        // One `next_bp` per site, not per row: three rows, one base pair, no bump.
        let site_rows: Vec<usize> = plan.rows().map(|r| r.site_row).collect();
        assert_eq!(site_rows, vec![0, 0, 0, 1]);
        assert!(plan.irregularities().positions.is_clean());
        assert_eq!(plan.irregularities().multiallelic_sites, 1);
        assert!(
            plan.irregularities().is_clean(),
            "a split site is reported, but nothing was moved or dropped, so the plan is clean"
        );
    }

    /// A reversion is not an ALT, so it plans no row of its own; a site whose every
    /// mutation reverts plans none at all.
    ///
    /// The second half is the one with reach beyond this module. A zero-row site
    /// takes the *same* branch as a site with no mutations — it never advances the
    /// [`PositionMapper`], never increments `site_count`, and is counted as
    /// monomorphic — so nothing downstream can tell the two apart, and the row count
    /// `get_variants_per_chrom` promises stays the number of rows that exist.
    #[test]
    fn a_reverting_site_plans_no_row_for_it_and_none_at_all_when_it_reverts_alone() {
        let handle = fixtures::reverting_mutation_cohort();
        let plan = plan_whole(&handle);

        assert_eq!(
            rendered(&plan),
            vec![
                (10, "A".into(), "T".into(), vec![0]),
                (50, "C".into(), "T".into(), vec![3]),
                (70, "A".into(), "C".into(), vec![5]),
                (70, "A".into(), "T".into(), vec![6]),
            ],
            "no row names a reverting mutation, and the reversion-only site at bp 30 is absent"
        );
        assert_eq!(
            plan.site_count(),
            3,
            "the site at bp 30 reverts in full, so it contributes no row and is not counted"
        );
        assert_eq!(plan.irregularities().monomorphic_sites, 1);
        assert_eq!(plan.irregularities().multiallelic_sites, 1);
        assert!(
            plan.irregularities().positions.is_clean(),
            "a site that plans no row must not have consumed a base pair"
        );
        assert!(
            !plan.irregularities().is_clean(),
            "a dropped site is reported, as a site with no mutations at all would be"
        );
    }

    #[test]
    fn two_sites_that_round_together_get_strictly_increasing_base_pairs() {
        let handle = fixtures::colliding_position_cohort();
        let plan = plan_whole(&handle);

        assert_eq!(
            rendered(&plan),
            vec![
                (4, "A".into(), "T".into(), vec![0]),
                (5, "C".into(), "G".into(), vec![1]),
            ]
        );
        assert_eq!(
            plan.irregularities().positions,
            PositionIrregularity {
                bumped_sites: 1,
                max_bump_bp: 1
            }
        );
        assert!(
            plan.positions().windows(2).all(|w| w[0] < w[1]),
            "positions must be strictly increasing"
        );
    }

    /// The bug [`crate::plan::chroms`] exists to prevent: chr2's rows must be at
    /// their own local base pairs, not offset by chr1's length. The single-chromosome
    /// case cannot catch it, because there `local == coord`.
    #[test]
    fn a_later_chromosome_is_planned_in_its_own_coordinates() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::new(vec![
            ChromInterval::new("chr1", 0.0, 100.0),
            ChromInterval::new("chr2", 100.0, 300.0),
        ])
        .expect("valid spec");

        let plans =
            ChromPlan::build_all(&handle, &spec, &PlanPolicy::default()).expect("plannable");
        assert_eq!(
            plans.iter().map(ChromPlan::chrom).collect::<Vec<_>>(),
            vec!["chr1", "chr2"]
        );
        assert_eq!(plans[0].positions(), [10, 50]);
        assert_eq!(
            plans[1].positions(),
            [10, 50, 110, 150],
            "chr2 sites at tree-sequence 110..250 are at 10..150 on chr2"
        );
        assert!(plans.iter().all(|p| p.irregularities().is_clean()));
        // A plan for chr1 cannot validate a reference written for chr2, even though
        // the two share their first two base pairs.
        assert_ne!(plans[0].fingerprint(), plans[1].fingerprint());
    }

    #[test]
    fn building_one_chromosome_agrees_with_building_them_all() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::new(vec![
            ChromInterval::new("chr1", 0.0, 100.0),
            ChromInterval::new("chr2", 100.0, 300.0),
        ])
        .expect("valid spec");
        let policy = PlanPolicy::default();

        let all = ChromPlan::build_all(&handle, &spec, &policy).expect("plannable");
        for expected in &all {
            let one =
                ChromPlan::build(&handle, &spec, expected.chrom(), &policy).expect("plannable");
            assert_eq!(one.summary(), expected.summary());
            assert_eq!(rendered(&one), rendered(expected));
        }
    }

    #[test]
    fn sites_the_specification_does_not_cover_are_reported_not_planned() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec =
            ChromSpec::new(vec![ChromInterval::new("chr1", 0.0, 100.0)]).expect("valid spec");
        let plan =
            ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default()).expect("plannable");

        assert_eq!(plan.positions(), [10, 50]);
        assert_eq!(
            plan.irregularities().sites_in_no_chromosome,
            4,
            "the four sites past bp 100 are in no chromosome and appear in no output"
        );
        assert_eq!(plan.irregularities().gaps.count, 1);
        assert_eq!(plan.irregularities().gaps.total_span, 200.0);
        assert!(!plan.irregularities().is_clean());
    }

    #[test]
    fn a_chromosome_outside_the_specification_is_rejected() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical name");
        let err = ChromPlan::build(&handle, &spec, "chr2", &PlanPolicy::default())
            .expect_err("chr2 is not in the spec");
        assert!(matches!(err, TreesError::ChromSpec { .. }), "{err}");
        assert!(err.to_string().contains("chr1"), "{err}");
    }

    #[test]
    fn a_non_diploid_cohort_is_rejected_before_any_row_is_planned() {
        let handle = fixtures::cohort_with_ploidies(&[1, 1, 1], 0);
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical name");
        let err = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default())
            .expect_err("haploid cohort must be rejected");
        assert!(matches!(err, TreesError::Ploidy { .. }), "{err}");
    }

    #[test]
    fn a_fingerprint_from_a_different_policy_is_a_mismatch_not_a_warning() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical name");
        let policy = PlanPolicy::default();
        let other = PlanPolicy {
            alt_major_seed: policy.alt_major_seed ^ 1,
            ..policy
        };

        let plan = ChromPlan::build(&handle, &spec, "chr1", &policy).expect("plannable");
        let reference_pass = ChromPlan::build(&handle, &spec, "chr1", &other).expect("plannable");

        plan.verify_fingerprint(plan.fingerprint())
            .expect("a plan validates its own fingerprint");
        let err = plan
            .verify_fingerprint(reference_pass.fingerprint())
            .expect_err("a plan built under another policy must not validate");
        match err {
            TreesError::PlanFingerprintMismatch {
                chrom,
                expected,
                found,
            } => {
                assert_eq!(chrom, "chr1");
                assert_eq!(expected, reference_pass.fingerprint().value());
                assert_eq!(found, plan.fingerprint().value());
            }
            other => panic!("expected a fingerprint mismatch, got {other}"),
        }
    }

    /// Two plans that differ only in how much they bumped must not share a
    /// fingerprint, or a reference written for one would validate the other.
    #[test]
    fn bumping_changes_the_fingerprint() {
        let clean = plan_whole(&fixtures::three_tree_diploid_cohort());
        let bumped = plan_whole(&fixtures::colliding_position_cohort());
        assert_ne!(clean.fingerprint(), bumped.fingerprint());
    }

    #[test]
    fn a_window_addresses_an_arbitrary_range_and_clamps_at_the_end() {
        let handle = fixtures::three_tree_diploid_cohort();
        let plan = plan_whole(&handle);

        let middle: Vec<u32> = plan.window(2, 3).map(|r| r.pos).collect();
        assert_eq!(middle, vec![110, 150, 210]);
        assert_eq!(
            plan.window(2, 3).len(),
            3,
            "ExactSizeIterator sizes buffers"
        );
        assert_eq!(plan.window(2, 3).next().expect("row").index, 2);

        let tail: Vec<u32> = plan.window(4, 100).map(|r| r.pos).collect();
        assert_eq!(tail, vec![210, 250], "a short final window is ordinary");
        assert_eq!(plan.window(6, 4).count(), 0);
        assert!(plan.row(6).is_none());
        assert_eq!(plan.row(5).expect("last row").pos, 250);
    }

    /// A regression guard on the memory claim in the module docs. A `String` REF or
    /// ALT, or an `f64` position column, would fail here rather than at the scale
    /// where it costs gigabytes.
    #[test]
    fn size_of_the_row_columns_stays_compact() {
        assert_eq!(mem::size_of::<AlleleCode>(), 2);
        assert_eq!(BYTES_PER_ROW, 16);

        // Six rows, one mutation each: the columns, the CSR sentinel and the flat
        // mutation array. Bounded rather than exact, because `heap_bytes` reports
        // capacity — what a run has to fit in RAM — and `Vec` growth overshoots.
        let plan = plan_whole(&fixtures::three_tree_diploid_cohort());
        let by_length = plan.row_count() * BYTES_PER_ROW
            + mem::size_of::<u32>()
            + plan.row_count() * mem::size_of::<u32>();
        assert_eq!(by_length, 124);
        assert!(plan.heap_bytes() >= by_length);
        assert!(
            plan.heap_bytes() <= 2 * by_length,
            "plan storage is {} bytes for {} bytes of rows; growth should not more than double it",
            plan.heap_bytes(),
            by_length
        );
    }

    #[test]
    fn allele_codes_round_trip_the_whole_labelling_vocabulary() {
        for index in 0..crate::plan::policy::MAX_LABELLED_STATES {
            let label = crate::plan::policy::nucleotide_label(index).expect("label");
            let code = AlleleCode::from_label(&label).expect("every label must fit two bytes");
            assert_eq!(code.as_str(), label);
            assert_eq!(code.len(), label.len());
            assert_eq!(code.to_string(), label);
        }
        assert!(AlleleCode::from_label("").is_none());
        assert!(AlleleCode::from_label("ACG").is_none());
        assert!(AlleleCode::from_label("é").is_none());
    }

    /// The report is the channel between the two passes, so what it carries must
    /// survive JSON.
    #[test]
    fn a_plan_summary_round_trips_through_json() {
        let plan = plan_whole(&fixtures::multiallelic_diploid_cohort());
        let summary = plan.summary();
        assert_eq!(summary.rows, 4);
        assert_eq!(summary.sites, 2);
        assert_eq!(summary.individuals, fixtures::MULTIALLELIC_INDIVIDUALS);
        assert_eq!(summary.fingerprint, plan.fingerprint());

        let json = serde_json::to_string(&summary).expect("serialise");
        let back: PlanSummary = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, summary);
        plan.verify_fingerprint(back.fingerprint)
            .expect("a summary read back validates the plan it came from");
    }

    /// Two plans built from the same tables must be byte-identical, since the whole
    /// two-pass design rests on it. Run twice rather than argued about.
    #[test]
    fn planning_the_same_tree_sequence_twice_is_identical() {
        let handle = fixtures::multiallelic_diploid_cohort();
        let first = plan_whole(&handle);
        let second = plan_whole(&handle);
        assert_eq!(first.fingerprint(), second.fingerprint());
        assert_eq!(rendered(&first), rendered(&second));
    }
}
