//! A loaded tree sequence and the plan for every chromosome of it.
//!
//! The reference pass and the ingest pass must walk the *same* rows. The cheapest
//! way to guarantee that is not to check it afterwards but to build the plan once
//! and hand the same [`Arc`] to both passes, which is what [`PlannedCohort`] is
//! for. Callers that build their own plan independently rely on the fingerprint in
//! the reference report to catch a divergence instead.
//!
//! Nothing here decodes a genotype or touches a FASTA. It loads a `.trees` file,
//! turns a caller's chromosome declaration into a [`ChromSpec`], and plans — which
//! is why it lives beside the planner rather than in whichever crate happens to be
//! driving it. Both `empiroar-convert`'s `--from trees` ingest and
//! `empiroar-simulation`'s reference pass need exactly this and nothing more.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{Result, TreesError};
use crate::plan::chrom_plan::{ChromPlan, PlanIrregularities, PlanSummary};
use crate::plan::chroms::ChromSpec;
use crate::plan::isolation::IsolationCandidates;
use crate::plan::PlanPolicy;
use crate::timing::StepTimings;
use crate::trees::handle::TreeSeqHandle;

/// The chromosome label a single-chromosome run gets when the caller names none.
///
/// A tree sequence has no chromosome names of its own — its coordinate space is
/// an unlabelled `[0, sequence_length)` — but every ROAR consumer keys on a
/// canonical label, and [`ChromSpec`] rejects anything that is not one. `chr1` is
/// the one label that is always valid and never surprising.
pub const DEFAULT_CHROM: &str = "chr1";

/// How a caller declares the chromosomes a tree sequence's coordinate space
/// carries.
///
/// Internally tagged so the serialised form is flat (`{"kind": "single", "name":
/// "chr1"}`), which is what a Python caller building a dict wants; an externally
/// tagged enum would nest a single-field object for no gain.
///
/// The `Spec` string's labels must already be canonical (`chr1`..`chr22`, `chrX`,
/// `chrY`, `chrM`). Canonicalising a user's spelling is the CLI's job: by the time
/// a config reaches the pipeline the labels are the ones that will be written into
/// the dataset, and rewriting them here would mean the plan, the reference report
/// and the config disagreed about what a chromosome is called.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum ChromLayout {
    /// One chromosome covering the whole coordinate space `[0, sequence_length)`.
    Single {
        #[serde(default = "default_chrom_name")]
        name: String,
    },
    /// An explicit breakpoint specification, `"NAME:START-END[,...]"`.
    Spec { spec: String },
}

fn default_chrom_name() -> String {
    DEFAULT_CHROM.to_owned()
}

impl Default for ChromLayout {
    fn default() -> Self {
        Self::Single {
            name: default_chrom_name(),
        }
    }
}

impl ChromLayout {
    /// One chromosome under `name`.
    pub fn single(name: impl Into<String>) -> Self {
        Self::Single { name: name.into() }
    }

    /// An explicit breakpoint specification.
    pub fn spec(spec: impl Into<String>) -> Self {
        Self::Spec { spec: spec.into() }
    }

    /// Turn the declaration into the spec the planner consumes.
    ///
    /// `sequence_length` is needed for [`ChromLayout::Single`] and is *also* what
    /// [`ChromSpec::validate_for`] checks a parsed spec against, which the planner
    /// does itself — so an out-of-range breakpoint is rejected there rather than
    /// here, once, with the planner's message.
    pub fn resolve(&self, sequence_length: f64) -> Result<ChromSpec> {
        match self {
            Self::Single { name } => ChromSpec::single(name.clone(), sequence_length),
            Self::Spec { spec } => ChromSpec::parse(spec),
        }
    }
}

/// Irregularities of a whole run, rolled up from its per-chromosome plans.
///
/// Not a sum of [`PlanIrregularities`]. Two of its fields — `gaps` and
/// `sites_in_no_chromosome` — are facts about the spec and the site table as a
/// whole, and [`ChromPlan::build_all`] writes the identical value into every
/// chromosome's plan. Summing them would multiply a run's uncovered coordinate
/// space by its chromosome count and report, for a two-chromosome run over a
/// clean spec, twice as many dropped sites as exist. So they are taken once and
/// the genuinely per-chromosome counters are added.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RunIrregularities {
    /// Sites moved off `round(position)` by a collision bump. Summed.
    pub bumped_sites: u64,
    /// Largest single bump anywhere in the run, in bp. A maximum, not a sum.
    pub max_bump_bp: u32,
    /// Sites that produced more than one row. Summed.
    pub multiallelic_sites: u64,
    /// Sites that produce no row: no mutation, or every mutation a reversion to
    /// the ancestral state. Summed.
    pub monomorphic_sites: u64,
    /// Maximal stretches of coordinate space the spec does not cover. A
    /// whole-spec fact, taken from one plan.
    pub gap_count: usize,
    /// Total uncovered width, in tree-sequence coordinate units. A whole-spec
    /// fact, taken from one plan.
    pub gap_total_span: f64,
    /// Sites the spec covers in no chromosome, and which therefore reach no
    /// dataset. A whole-spec fact, taken from one plan.
    pub sites_in_no_chromosome: u64,
}

impl RunIrregularities {
    /// Roll up the plans of one run.
    pub fn from_plans<'a>(plans: impl IntoIterator<Item = &'a ChromPlan>) -> Self {
        let mut out = Self::default();
        let mut whole_spec_taken = false;
        for plan in plans {
            let PlanIrregularities {
                positions,
                gaps,
                multiallelic_sites,
                monomorphic_sites,
                sites_in_no_chromosome,
            } = *plan.irregularities();
            out.bumped_sites += positions.bumped_sites;
            out.max_bump_bp = out.max_bump_bp.max(positions.max_bump_bp);
            out.multiallelic_sites += multiallelic_sites;
            out.monomorphic_sites += monomorphic_sites;
            if !whole_spec_taken {
                out.gap_count = gaps.count;
                out.gap_total_span = gaps.total_span;
                out.sites_in_no_chromosome = sites_in_no_chromosome;
                whole_spec_taken = true;
            }
        }
        out
    }

    /// True when no site was moved and none was dropped.
    ///
    /// Multiallelic splitting is not counted against cleanliness, matching
    /// [`PlanIrregularities::is_clean`]: it is the specified handling of a
    /// multiallelic site rather than a loss.
    pub fn is_clean(&self) -> bool {
        self.bumped_sites == 0
            && self.monomorphic_sites == 0
            && self.gap_count == 0
            && self.sites_in_no_chromosome == 0
    }
}

/// A loaded tree sequence and the plan for every chromosome of it.
///
/// The plans are `Arc`s because [`crate::source::TreesGenotypeSource`] holds them
/// for the whole write while a reference writer borrows them, and because an
/// orchestrator can hand the *same* ones to both passes. That is the mechanism by
/// which the two passes cannot diverge: not an equality check after the fact, but
/// one object.
pub struct PlannedCohort {
    handle: Arc<TreeSeqHandle>,
    spec: ChromSpec,
    plans: Vec<Arc<ChromPlan>>,
    /// The sample nodes this tree sequence could isolate. One per *tree
    /// sequence*, not per chromosome: parent-edge coverage is a property of the
    /// whole coordinate space, so a per-chromosome copy would re-derive one
    /// answer once per chromosome and give two of them room to disagree.
    isolation: Arc<IsolationCandidates>,
}

impl PlannedCohort {
    /// Load `trees_path` and plan every chromosome `layout` declares.
    ///
    /// Three steps, timed separately, because they fail for unrelated reasons and
    /// scale differently: loading is one read of a file, planning is one pass over
    /// the site and mutation tables, and the isolation scan is one pass over the
    /// edge table. A caller looking at a slow run needs to know which, and the
    /// edge table is the largest of the three at cohort scale.
    pub fn load(
        trees_path: &str,
        layout: &ChromLayout,
        policy: &PlanPolicy,
        timings: &mut StepTimings,
    ) -> Result<Self> {
        let handle = timings.time("load_trees", || TreeSeqHandle::load(trees_path))?;
        Self::from_handle(Arc::new(handle), layout, policy, timings)
    }

    /// Plan an already-loaded tree sequence.
    ///
    /// Exists for the fixtures: a test builds a `TreeSeqHandle` in process and has
    /// no file to load. Production callers reach [`PlannedCohort::load`].
    pub fn from_handle(
        handle: Arc<TreeSeqHandle>,
        layout: &ChromLayout,
        policy: &PlanPolicy,
        timings: &mut StepTimings,
    ) -> Result<Self> {
        let spec = layout.resolve(handle.sequence_length())?;
        let plans = timings.time("plan", || {
            ChromPlan::build_all(handle.as_ref(), &spec, policy)
        })?;
        if plans.is_empty() {
            return Err(TreesError::ChromSpec {
                detail: format!(
                    "the chromosome layout for {} produced no chromosomes; a run with none \
                     would write an empty dataset rather than fail",
                    handle.origin().display()
                ),
            });
        }
        // After the planner, because the column map it built is what bounds the
        // scan's memory to the cohort, and every plan shares the same one. Timed
        // on its own so a run's breakdown shows the edge-table pass rather than
        // folding it into `plan`.
        let columns = plans[0].shared_sample_columns();
        let isolation = timings.time("scan_isolation", || {
            IsolationCandidates::scan(handle.as_ref(), &columns)
        })?;
        Ok(Self {
            handle,
            spec,
            plans: plans.into_iter().map(Arc::new).collect(),
            isolation: Arc::new(isolation),
        })
    }

    pub fn handle(&self) -> &Arc<TreeSeqHandle> {
        &self.handle
    }

    pub fn spec(&self) -> &ChromSpec {
        &self.spec
    }

    /// The plans in spec write order, shareable.
    pub fn plans(&self) -> &[Arc<ChromPlan>] {
        &self.plans
    }

    /// The tree sequence's isolation candidates, shareable.
    ///
    /// A decode source must be given these: without them an isolated sample falls
    /// out of the carrier walk as a non-carrier and is written hom-ref. See
    /// [`crate::plan::isolation`].
    pub fn isolation_candidates(&self) -> &Arc<IsolationCandidates> {
        &self.isolation
    }

    /// The plans as plain borrows, for a reference writer and for
    /// [`crate::reference_report::ReferenceReport::verify_plans`], both of which
    /// take an iterator of `&ChromPlan`.
    pub fn plan_refs(&self) -> Vec<&ChromPlan> {
        self.plans.iter().map(Arc::as_ref).collect()
    }

    /// Diploid individuals, which is the genotype column count.
    pub fn individuals(&self) -> usize {
        self.plans
            .first()
            .map_or(0, |plan| plan.sample_columns().num_individuals())
    }

    /// Sample ids in bitmap-index order.
    pub fn sample_ids(&self) -> Vec<String> {
        self.plans
            .first()
            .map(|plan| plan.sample_columns().sample_ids().to_vec())
            .unwrap_or_default()
    }

    /// One summary per planned chromosome, including any that planned no rows —
    /// a chromosome with no sites is a legitimate outcome the caller must be able
    /// to see, and it contributes no contig to the reference and no partition to
    /// the dataset.
    pub fn summaries(&self) -> Vec<PlanSummary> {
        self.plans.iter().map(|plan| plan.summary()).collect()
    }

    /// Total rows the run will write.
    pub fn rows(&self) -> u64 {
        self.plans.iter().map(|p| p.row_count() as u64).sum()
    }

    /// Total sites the rows came from.
    pub fn sites(&self) -> u64 {
        self.plans.iter().map(|p| p.site_count() as u64).sum()
    }

    pub fn irregularities(&self) -> RunIrregularities {
        RunIrregularities::from_plans(self.plan_refs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn a_single_chromosome_layout_covers_the_whole_coordinate_space() {
        let handle = Arc::new(fixtures::three_tree_diploid_cohort());
        let mut timings = StepTimings::new();
        let cohort = PlannedCohort::from_handle(
            handle,
            &ChromLayout::default(),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan");
        assert_eq!(cohort.plans().len(), 1);
        assert_eq!(cohort.plans()[0].chrom(), DEFAULT_CHROM);
        assert_eq!(
            cohort.rows(),
            6,
            "the fixture's six sites are each biallelic"
        );
        assert_eq!(cohort.individuals(), fixtures::COHORT_INDIVIDUALS);
        assert!(
            cohort.irregularities().is_clean(),
            "one chromosome over the whole space leaves no gap and drops no site"
        );
    }

    #[test]
    fn a_spec_layout_splits_the_coordinate_space_at_its_breakpoints() {
        let handle = Arc::new(fixtures::three_tree_diploid_cohort());
        let mut timings = StepTimings::new();
        let cohort = PlannedCohort::from_handle(
            Arc::clone(&handle),
            &ChromLayout::spec("chr1:0-150,chr2:150-300"),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan");
        let names: Vec<&str> = cohort.plans().iter().map(|p| p.chrom()).collect();
        assert_eq!(names, ["chr1", "chr2"]);
        // Sites 10, 50, 110 fall in chr1; 150, 210, 250 in chr2.
        assert_eq!(cohort.plans()[0].row_count(), 3);
        assert_eq!(cohort.plans()[1].row_count(), 3);
        assert_eq!(cohort.rows(), 6);
    }

    /// The roll-up must not multiply a whole-spec fact by the chromosome count.
    /// A summing implementation reports `gap_count` 2 and
    /// `sites_in_no_chromosome` 2 for this spec instead of 1 and 1.
    #[test]
    fn whole_spec_irregularities_are_taken_once_not_summed() {
        let handle = Arc::new(fixtures::three_tree_diploid_cohort());
        let mut timings = StepTimings::new();
        // Leaves [0, 100) uncovered, which holds sites 10 and 50.
        let cohort = PlannedCohort::from_handle(
            handle,
            &ChromLayout::spec("chr1:100-200,chr2:200-300"),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan");
        let per_chrom = cohort.plans()[0].irregularities();
        assert_eq!(per_chrom.sites_in_no_chromosome, 2);
        assert_eq!(
            cohort.plans()[1].irregularities().sites_in_no_chromosome,
            per_chrom.sites_in_no_chromosome,
            "the fixture for this test only means anything if the value is duplicated per plan"
        );

        let run = cohort.irregularities();
        assert_eq!(run.sites_in_no_chromosome, 2, "taken once, not doubled");
        assert_eq!(run.gap_count, per_chrom.gaps.count);
        assert!((run.gap_total_span - per_chrom.gaps.total_span).abs() < 1e-9);
        assert!(!run.is_clean(), "two sites reached no chromosome");
    }

    /// The isolation scan is a step of the run, not a hidden cost of planning: a
    /// whole-genome cohort's edge table is the largest table it has, and a run
    /// whose breakdown folded that pass into `plan` would hide it.
    #[test]
    fn the_isolation_scan_is_timed_as_its_own_step_and_shared_once() {
        let handle = Arc::new(fixtures::three_tree_diploid_cohort());
        let mut timings = StepTimings::new();
        let cohort = PlannedCohort::from_handle(
            handle,
            &ChromLayout::spec("chr1:0-150,chr2:150-300"),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan");

        let steps: Vec<&str> = timings.steps().iter().map(|s| s.step.as_str()).collect();
        assert_eq!(
            steps,
            ["plan", "scan_isolation"],
            "one scan for the whole tree sequence, after the plan that sizes it"
        );
        assert!(
            cohort.isolation_candidates().is_empty(),
            "a coalesced fixture isolates nobody, whatever the layout"
        );
        assert_eq!(
            Arc::strong_count(cohort.isolation_candidates()),
            1,
            "the cohort is the only holder until a source asks for a clone"
        );
    }

    /// The scan must see the cohort's ancestry gap once, regardless of how many
    /// chromosomes the layout cuts the coordinate space into.
    #[test]
    fn an_ancestry_gap_is_found_once_for_the_whole_coordinate_space() {
        let handle = Arc::new(fixtures::partial_ancestry_cohort());
        let mut timings = StepTimings::new();
        let cohort = PlannedCohort::from_handle(
            handle,
            &ChromLayout::spec("chr1:0-100,chr2:100-200"),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan");
        assert_eq!(cohort.plans().len(), 2);
        assert_eq!(
            cohort
                .isolation_candidates()
                .nodes()
                .collect::<Vec<_>>()
                .len(),
            1,
            "the half-covered haplotype, counted once and not once per chromosome"
        );
    }

    #[test]
    fn the_layout_round_trips_through_json_in_its_flat_form() {
        let single = serde_json::to_value(ChromLayout::single("chr7")).expect("serialise");
        assert_eq!(single["kind"], "single");
        assert_eq!(single["name"], "chr7");
        let parsed: ChromLayout = serde_json::from_value(single).expect("deserialise");
        assert_eq!(parsed, ChromLayout::single("chr7"));

        let defaulted: ChromLayout =
            serde_json::from_str(r#"{"kind":"single"}"#).expect("name defaults");
        assert_eq!(defaulted, ChromLayout::single(DEFAULT_CHROM));

        let spec: ChromLayout =
            serde_json::from_str(r#"{"kind":"spec","spec":"chr1:0-10"}"#).expect("deserialise");
        assert_eq!(spec, ChromLayout::spec("chr1:0-10"));
    }
}
