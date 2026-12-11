//! Which ordered pairs a run fits, and how that choice stays O(K) in memory.
//!
//! # Why a policy exists at all
//!
//! The default pairwise shape is every trait against every other, both axes being
//! the source list. That is the right default and the wrong only option.
//! The pair count is the term that decides whether a run is minutes or weeks — the
//! whole reason [`crate::screen`] exists — and the screen can only reduce it
//! *statistically*, from inside a grid the caller was forced to ask for. A caller who
//! already knows the grid is smaller had no way to say so.
//!
//! Two real analyses are unrepresentable without this:
//!
//! - **Drug-target MR.** A handful of exposures against a large outcome panel. Under
//!   a full grid, 5 exposures against 3,000 outcomes is a 3,005-trait panel and
//!   9.03×10⁶ pairs, of which 15,000 were wanted — a factor of 600 in fits, outcome
//!   loads, and result rows.
//! - **A named hypothesis list.** Pairs from a previous run's hits, or a
//!   pre-registered set. Under a full grid there is no way to ask for 200 specific
//!   pairs out of a 15,000-trait panel's 2.25×10⁸.
//!
//! The policy reduces the pair count *before* any statistic is consulted, which
//! makes it the one lever that composes with the screen rather than competing with
//! it: the policy bounds the grid, the screen prunes within it.
//!
//! Two further asks are already expressible and worth naming, so nobody adds a variant
//! for them: **a full grid over a subset** is
//! [`ExposuresVsOutcomes`](PairPolicy::ExposuresVsOutcomes) with the same list on both
//! sides (the overlapping self pairs are skipped exactly as the full grid's diagonal
//! is), and **bidirectional MR over named pairs** is
//! [`ExplicitPairs`](PairPolicy::ExplicitPairs) naming both directions.
//!
//! # Resolving without running
//!
//! [`PairPlan::resolve`] is public and cheap, so a caller can price a policy before
//! committing to it: resolve, read [`PairPlan::n_pairs`], and decide. That is worth
//! having because the pair count is the term that decides a run's cost by orders of
//! magnitude, and it is the number an operator is least able to work out in their head
//! for an explicit list.
//!
//! # The trap this module is written around
//!
//! The obvious representation of a resolved plan is a list of pairs, or a list of
//! outcomes per exposure. **Both are O(K²) memory and would reintroduce, in the
//! module meant to reduce the pair count, the quadratic footprint the rest of the
//! crate is built to avoid.** At K = 15,000 a full grid materialized as
//! `Vec<Vec<usize>>` is 2.25×10⁸ `usize` — about 1.8 GB — to express "everything
//! against everything".
//!
//! So [`PairPlan`] stores the outcome axis **once** and shares it across exposures
//! whenever the policy is a cross product, which both [`PairPolicy::FullGrid`] and
//! [`PairPolicy::ExposuresVsOutcomes`] are. Only
//! [`PairPolicy::ExplicitPairs`] stores per-exposure lists, and that one is bounded
//! by the caller's own input: a policy naming N pairs costs O(N), which the caller
//! already paid to write down.
//!
//! # Slots, and why the partition axis is not the panel
//!
//! Rows are bucketed for staging by
//! [`PartitionRows`](empiroar_results::PartitionRows), which allocates one bucket per
//! partition position. Keying those buckets on the *panel* position would make every
//! exposure task allocate K buckets regardless of how few outcomes it sweeps — 5
//! exposures against 3 outcomes out of a 15,000-trait panel would allocate 75,000
//! buckets to hold 15 rows.
//!
//! So the plan defines its own dense **outcome axis**: the deduplicated panel
//! positions this plan will ever write to, in first-appearance order. A *slot* is an
//! index into that axis, and slots are what the buckets are keyed on. The staged
//! batches are grouped by slot and the Hive partition value still comes from each
//! row's own `outcome_id` column, so nothing downstream depends on the bucket index
//! meaning a panel position — see
//! [`stage_by_partition`](super::sink) which discards the key entirely.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::error::CausalError;

/// Which ordered pairs to fit.
///
/// Trait ids rather than positions throughout, because the panel is addressed by id
/// everywhere else a caller touches it — a source knows its own
/// [`trait_id`](empiroar_sumstats::SumstatSource::trait_id), and the id is what
/// becomes a partition value — and a positional policy would silently change meaning
/// when the source list is reordered.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PairPolicy {
    /// Every trait as an exposure against every trait as an outcome.
    ///
    /// The default, and what the stage did before policies existed. K² ordered
    /// pairs including the diagonal, which is skipped per pair rather than excluded
    /// here — see [`PairPlan::n_pairs`].
    #[default]
    FullGrid,
    /// A named exposure set against a named outcome set: their cross product.
    ///
    /// The drug-target shape. The two sets may overlap, in which case the overlapping
    /// self pairs are skipped like the full grid's diagonal.
    ExposuresVsOutcomes {
        exposures: Vec<String>,
        outcomes: Vec<String>,
    },
    /// Exactly these ordered `(exposure, outcome)` pairs.
    ///
    /// Grouped by exposure on resolution, so the O(K) per-exposure work — one
    /// discovery scan, one candidate load, one LD build — is still paid once per
    /// distinct exposure however the caller ordered the list.
    ExplicitPairs { pairs: Vec<(String, String)> },
}

impl PairPolicy {
    /// The discriminant, for the run metadata.
    ///
    /// A stable snake_case name rather than `Debug`, because it is written to a
    /// sidecar a consumer parses.
    pub fn kind(&self) -> &'static str {
        match self {
            PairPolicy::FullGrid => "full_grid",
            PairPolicy::ExposuresVsOutcomes { .. } => "exposures_vs_outcomes",
            PairPolicy::ExplicitPairs { .. } => "explicit_pairs",
        }
    }
}

/// Per-exposure outcome slots, stored so a cross product costs O(K) and not O(K²).
#[derive(Debug)]
enum PlanOutcomes {
    /// Every exposure sweeps the whole outcome axis. One list, shared.
    Shared,
    /// One slot list per exposure, aligned with [`PairPlan::exposures`]. Only
    /// [`PairPolicy::ExplicitPairs`] reaches this, and its size is the caller's own
    /// pair count.
    PerExposure(Vec<Vec<u32>>),
}

/// A resolved policy: which panel positions are exposures, which are outcomes, and
/// which pairs of them to fit.
#[derive(Debug)]
pub struct PairPlan {
    /// Panel positions to fan out over, deduplicated, in first-appearance order.
    exposures: Vec<usize>,
    /// Panel positions this plan writes to, deduplicated. Slot `i` is
    /// `outcome_axis[i]`.
    outcome_axis: Vec<usize>,
    /// `0..outcome_axis.len()`, materialized so [`Self::outcome_slots`] can return a
    /// slice on both arms. O(K) once for the run, rather than O(K) per exposure.
    all_slots: Vec<u32>,
    outcomes: PlanOutcomes,
    n_pairs: usize,
}

impl PairPlan {
    /// Resolve `policy` against the panel, which is the source list's trait ids in
    /// order.
    ///
    /// Every named id must be in the panel: a typo would otherwise resolve to a
    /// smaller grid, or to none at all, and a run that fits nothing is
    /// indistinguishable from a screen working extremely well. See
    /// [`CausalError::TraitNotInPanel`].
    pub fn resolve(policy: &PairPolicy, trait_ids: &[Arc<str>]) -> Result<Self, CausalError> {
        match policy {
            PairPolicy::FullGrid => {
                let all: Vec<usize> = (0..trait_ids.len()).collect();
                Ok(Self::cross(all.clone(), all))
            }
            PairPolicy::ExposuresVsOutcomes {
                exposures,
                outcomes,
            } => {
                let index = PanelIndex::new(trait_ids);
                let exposure_positions = index.resolve_all("exposure", exposures)?;
                let outcome_positions = index.resolve_all("outcome", outcomes)?;
                if exposure_positions.is_empty() || outcome_positions.is_empty() {
                    return Err(CausalError::EmptyPairPolicy {
                        detail: format!(
                            "{} exposures against {} outcomes",
                            exposure_positions.len(),
                            outcome_positions.len()
                        ),
                    });
                }
                Ok(Self::cross(exposure_positions, outcome_positions))
            }
            PairPolicy::ExplicitPairs { pairs } => {
                let index = PanelIndex::new(trait_ids);
                Self::explicit(&index, pairs)
            }
        }
    }

    /// The cross-product plan: one shared outcome axis, no per-exposure storage.
    fn cross(exposures: Vec<usize>, outcome_axis: Vec<usize>) -> Self {
        let n_pairs = exposures.len() * outcome_axis.len();
        PairPlan {
            all_slots: (0..outcome_axis.len() as u32).collect(),
            exposures,
            outcome_axis,
            outcomes: PlanOutcomes::Shared,
            n_pairs,
        }
    }

    /// Group an explicit pair list by exposure, preserving first-appearance order on
    /// both axes and dropping exact duplicates.
    ///
    /// Duplicates are dropped rather than refused: a pair list assembled from several
    /// hypothesis sets can legitimately name the same pair twice, and fitting it
    /// twice would write two identical rows that a reader could not tell from a
    /// genuine duplicate-key bug.
    fn explicit(index: &PanelIndex<'_>, pairs: &[(String, String)]) -> Result<Self, CausalError> {
        if pairs.is_empty() {
            return Err(CausalError::EmptyPairPolicy {
                detail: "the explicit pair list is empty".to_string(),
            });
        }

        let mut exposures: Vec<usize> = Vec::new();
        let mut exposure_slot: HashMap<usize, usize> = HashMap::new();
        let mut outcome_axis: Vec<usize> = Vec::new();
        let mut axis_slot: HashMap<usize, u32> = HashMap::new();
        let mut per_exposure: Vec<Vec<u32>> = Vec::new();
        let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut n_pairs = 0usize;

        for (exposure, outcome) in pairs {
            let exposure_position = index.resolve("exposure", exposure)?;
            let outcome_position = index.resolve("outcome", outcome)?;
            if !seen_pairs.insert((exposure_position, outcome_position)) {
                continue;
            }

            let slot = *axis_slot.entry(outcome_position).or_insert_with(|| {
                outcome_axis.push(outcome_position);
                (outcome_axis.len() - 1) as u32
            });
            let row = *exposure_slot.entry(exposure_position).or_insert_with(|| {
                exposures.push(exposure_position);
                per_exposure.push(Vec::new());
                exposures.len() - 1
            });
            per_exposure[row].push(slot);
            n_pairs += 1;
        }

        Ok(PairPlan {
            all_slots: (0..outcome_axis.len() as u32).collect(),
            exposures,
            outcome_axis,
            outcomes: PlanOutcomes::PerExposure(per_exposure),
            n_pairs,
        })
    }

    /// Panel positions to fan out over. The parallel axis.
    pub fn exposures(&self) -> &[usize] {
        &self.exposures
    }

    /// Width of the partition axis, i.e. how many buckets a task's
    /// [`PartitionRows`](empiroar_results::PartitionRows) needs.
    pub fn n_outcome_slots(&self) -> usize {
        self.outcome_axis.len()
    }

    /// The panel position a slot refers to.
    pub fn outcome_position(&self, slot: u32) -> usize {
        self.outcome_axis[slot as usize]
    }

    /// The slots one exposure sweeps, indexed by position *within*
    /// [`Self::exposures`] rather than by panel position.
    pub fn outcome_slots(&self, exposure_index: usize) -> &[u32] {
        match &self.outcomes {
            PlanOutcomes::Shared => &self.all_slots,
            PlanOutcomes::PerExposure(per_exposure) => &per_exposure[exposure_index],
        }
    }

    /// Every ordered pair the plan implies, **including** self pairs.
    ///
    /// Self pairs are counted here and skipped in the loop, which is what makes
    /// [`CausalCounts::self_pairs_skipped`](super::CausalCounts::self_pairs_skipped)
    /// part of the accounting identity rather than a curiosity. Excluding them here
    /// instead would work for a full grid and quietly misreport an
    /// [`ExposuresVsOutcomes`](PairPolicy::ExposuresVsOutcomes) plan whose axes
    /// partially overlap, because the overlap size is not derivable from the two
    /// counts.
    pub fn n_pairs(&self) -> usize {
        self.n_pairs
    }

    /// The outcome ids this plan will write as partition values.
    ///
    /// The list the choke-point validation runs over. Narrowed to the plan rather
    /// than the whole panel on purpose: an id only has to be a legal partition value
    /// if the run actually writes it, and rejecting a run because an *unused* source
    /// carries an awkward name would be a false refusal.
    pub fn outcome_ids(&self, trait_ids: &[Arc<str>]) -> Vec<Arc<str>> {
        self.outcome_axis
            .iter()
            .map(|&position| trait_ids[position].clone())
            .collect()
    }

    /// The exposure ids this plan will write as a file column.
    pub fn exposure_ids(&self, trait_ids: &[Arc<str>]) -> Vec<Arc<str>> {
        self.exposures
            .iter()
            .map(|&position| trait_ids[position].clone())
            .collect()
    }
}

/// Trait id to panel position, built once per resolution.
///
/// A map rather than a linear scan per named id: an explicit policy naming N pairs
/// would otherwise be O(N·K), and at the panel sizes here that is the resolution step
/// costing more than the fits it plans.
struct PanelIndex<'a> {
    positions: HashMap<&'a str, usize>,
    n_known: usize,
}

impl<'a> PanelIndex<'a> {
    fn new(trait_ids: &'a [Arc<str>]) -> Self {
        // A duplicated trait id resolves to its first position, which is also the
        // position `FullGrid` would iterate it at. Duplicated sources are a caller
        // error this module cannot see; what it can do is be consistent.
        let mut positions = HashMap::with_capacity(trait_ids.len());
        for (position, id) in trait_ids.iter().enumerate() {
            positions.entry(id.as_ref()).or_insert(position);
        }
        PanelIndex {
            positions,
            n_known: trait_ids.len(),
        }
    }

    fn resolve(&self, role: &'static str, trait_id: &str) -> Result<usize, CausalError> {
        self.positions
            .get(trait_id)
            .copied()
            .ok_or_else(|| CausalError::TraitNotInPanel {
                role,
                trait_id: trait_id.to_string(),
                n_known: self.n_known,
            })
    }

    /// Resolve a named list, deduplicating while preserving first-appearance order.
    fn resolve_all(
        &self,
        role: &'static str,
        trait_ids: &[String],
    ) -> Result<Vec<usize>, CausalError> {
        let mut resolved = Vec::with_capacity(trait_ids.len());
        let mut seen = HashSet::with_capacity(trait_ids.len());
        for trait_id in trait_ids {
            let position = self.resolve(role, trait_id)?;
            if seen.insert(position) {
                resolved.push(position);
            }
        }
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel(ids: &[&str]) -> Vec<Arc<str>> {
        ids.iter().map(|id| Arc::from(*id)).collect()
    }

    /// Every pair the plan implies, as `(exposure_position, outcome_position)`, so a
    /// test can state the grid rather than the representation.
    fn pairs_of(plan: &PairPlan) -> Vec<(usize, usize)> {
        plan.exposures()
            .iter()
            .enumerate()
            .flat_map(|(index, &exposure)| {
                plan.outcome_slots(index)
                    .iter()
                    .map(move |&slot| (exposure, plan.outcome_position(slot)))
            })
            .collect()
    }

    #[test]
    fn the_full_grid_is_every_ordered_pair_including_the_diagonal() {
        let traits = panel(&["a", "b", "c"]);
        let plan = PairPlan::resolve(&PairPolicy::FullGrid, &traits).expect("resolves");

        assert_eq!(plan.exposures(), [0, 1, 2]);
        assert_eq!(plan.n_outcome_slots(), 3);
        assert_eq!(plan.n_pairs(), 9);
        assert_eq!(pairs_of(&plan).len(), 9);
    }

    /// The drug-target shape, and the reason the policy exists: the pair count drops
    /// from the panel's square to the product of the two named sets.
    #[test]
    fn a_cross_product_fits_only_the_named_grid() {
        let traits = panel(&["e1", "e2", "o1", "o2", "o3"]);
        let policy = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["e1".to_string(), "e2".to_string()],
            outcomes: vec!["o1".to_string(), "o2".to_string(), "o3".to_string()],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");

        assert_eq!(plan.exposures(), [0, 1]);
        assert_eq!(plan.n_pairs(), 6, "2 x 3, not the panel's 25");
        assert_eq!(
            pairs_of(&plan),
            [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]
        );
        // Three outcomes out of five, so a task allocates three buckets.
        assert_eq!(plan.n_outcome_slots(), 3);
    }

    /// A cross product must not store per-exposure lists: that is the O(K²)
    /// representation this module exists to avoid. Asserted behaviourally — every
    /// exposure returns the *same* slice — because the enum arm is private.
    #[test]
    fn a_cross_product_shares_one_outcome_axis_across_exposures() {
        let traits = panel(&["a", "b", "c", "d"]);
        let plan = PairPlan::resolve(&PairPolicy::FullGrid, &traits).expect("resolves");
        let first = plan.outcome_slots(0);
        for index in 1..plan.exposures().len() {
            assert!(
                std::ptr::eq(first, plan.outcome_slots(index)),
                "exposure {index} got its own outcome list; a full grid must share one"
            );
        }
    }

    #[test]
    fn explicit_pairs_group_by_exposure_in_first_appearance_order() {
        let traits = panel(&["a", "b", "c"]);
        let policy = PairPolicy::ExplicitPairs {
            pairs: vec![
                ("b".to_string(), "c".to_string()),
                ("a".to_string(), "c".to_string()),
                ("b".to_string(), "a".to_string()),
            ],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");

        assert_eq!(plan.exposures(), [1, 0], "b appeared first");
        assert_eq!(plan.n_pairs(), 3);
        assert_eq!(pairs_of(&plan), [(1, 2), (1, 0), (0, 2)]);
        // `b` is an exposure and an outcome; the axis holds only the two outcomes
        // named, in first-appearance order.
        assert_eq!(plan.n_outcome_slots(), 2);
    }

    /// The per-exposure O(K) work is paid once per distinct exposure, so a pair list
    /// that mentions one exposure in three separate places must still fan out once.
    #[test]
    fn a_scattered_pair_list_still_visits_each_exposure_once() {
        let traits = panel(&["a", "b", "c", "d"]);
        let policy = PairPolicy::ExplicitPairs {
            pairs: vec![
                ("a".to_string(), "b".to_string()),
                ("c".to_string(), "d".to_string()),
                ("a".to_string(), "c".to_string()),
                ("a".to_string(), "d".to_string()),
            ],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");

        assert_eq!(plan.exposures(), [0, 2], "one entry per distinct exposure");
        assert_eq!(plan.outcome_slots(0).len(), 3, "a's three outcomes");
        assert_eq!(plan.n_pairs(), 4);
    }

    /// A duplicated pair must not be fitted twice: two identical result rows are
    /// indistinguishable from a duplicate-key bug in the writer.
    #[test]
    fn a_duplicated_explicit_pair_is_fitted_once() {
        let traits = panel(&["a", "b"]);
        let policy = PairPolicy::ExplicitPairs {
            pairs: vec![
                ("a".to_string(), "b".to_string()),
                ("a".to_string(), "b".to_string()),
            ],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");
        assert_eq!(plan.n_pairs(), 1);
        assert_eq!(pairs_of(&plan), [(0, 1)]);
    }

    #[test]
    fn a_duplicated_name_in_a_cross_product_is_deduplicated() {
        let traits = panel(&["a", "b"]);
        let policy = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["a".to_string(), "a".to_string()],
            outcomes: vec!["b".to_string(), "b".to_string(), "a".to_string()],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");
        assert_eq!(plan.exposures(), [0]);
        assert_eq!(
            plan.n_pairs(),
            2,
            "one exposure against two distinct outcomes"
        );
    }

    /// The failure this validation exists for: a typo must not silently shrink the
    /// grid. A run that fits nothing looks, from its timings, like a screen working
    /// extremely well.
    #[test]
    fn a_policy_naming_an_unknown_trait_is_refused_on_both_axes() {
        let traits = panel(&["a", "b"]);

        let bad_exposure = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["typo".to_string()],
            outcomes: vec!["b".to_string()],
        };
        let err = PairPlan::resolve(&bad_exposure, &traits).expect_err("must refuse");
        assert!(
            matches!(
                err,
                CausalError::TraitNotInPanel {
                    role: "exposure",
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("typo"), "{err}");
        assert!(
            err.to_string().contains('2'),
            "the panel size guides the fix: {err}"
        );

        let bad_outcome = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["a".to_string()],
            outcomes: vec!["typo".to_string()],
        };
        assert!(matches!(
            PairPlan::resolve(&bad_outcome, &traits),
            Err(CausalError::TraitNotInPanel {
                role: "outcome",
                ..
            })
        ));

        let bad_pair = PairPolicy::ExplicitPairs {
            pairs: vec![("a".to_string(), "typo".to_string())],
        };
        assert!(matches!(
            PairPlan::resolve(&bad_pair, &traits),
            Err(CausalError::TraitNotInPanel {
                role: "outcome",
                ..
            })
        ));
    }

    /// An empty policy would read every source and fit nothing, which is the same
    /// failure an empty method list is refused for.
    #[test]
    fn a_policy_selecting_no_pairs_is_refused() {
        let traits = panel(&["a", "b"]);
        for policy in [
            PairPolicy::ExposuresVsOutcomes {
                exposures: Vec::new(),
                outcomes: vec!["a".to_string()],
            },
            PairPolicy::ExposuresVsOutcomes {
                exposures: vec!["a".to_string()],
                outcomes: Vec::new(),
            },
            PairPolicy::ExplicitPairs { pairs: Vec::new() },
        ] {
            let err = PairPlan::resolve(&policy, &traits).expect_err("must refuse {policy:?}");
            assert!(
                matches!(err, CausalError::EmptyPairPolicy { .. }),
                "{err:?}"
            );
        }
    }

    /// Overlapping axes produce self pairs, and they are counted rather than
    /// filtered: the loop skips them and the skip count is what closes the
    /// accounting. Filtering here would work for the full grid and misreport this.
    #[test]
    fn overlapping_axes_keep_their_self_pairs_in_the_denominator() {
        let traits = panel(&["a", "b", "c"]);
        let policy = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["a".to_string(), "b".to_string()],
            outcomes: vec!["b".to_string(), "c".to_string()],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");
        assert_eq!(plan.n_pairs(), 4, "including (b, b), which the loop skips");
        assert!(pairs_of(&plan).contains(&(1, 1)));
    }

    #[test]
    fn only_the_ids_the_plan_writes_are_offered_for_validation() {
        let traits = panel(&["e1", "o1", "unused"]);
        let policy = PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["e1".to_string()],
            outcomes: vec!["o1".to_string()],
        };
        let plan = PairPlan::resolve(&policy, &traits).expect("resolves");

        let outcomes: Vec<String> = plan
            .outcome_ids(&traits)
            .iter()
            .map(|id| id.to_string())
            .collect();
        assert_eq!(outcomes, ["o1"], "an unused source's id is not validated");
        let exposures: Vec<String> = plan
            .exposure_ids(&traits)
            .iter()
            .map(|id| id.to_string())
            .collect();
        assert_eq!(exposures, ["e1"]);
    }

    #[test]
    fn the_policy_kind_is_a_stable_name_for_the_sidecar() {
        assert_eq!(PairPolicy::default().kind(), "full_grid");
        assert_eq!(
            PairPolicy::ExposuresVsOutcomes {
                exposures: Vec::new(),
                outcomes: Vec::new()
            }
            .kind(),
            "exposures_vs_outcomes"
        );
        assert_eq!(
            PairPolicy::ExplicitPairs { pairs: Vec::new() }.kind(),
            "explicit_pairs"
        );
    }

    /// The memory claim the module docs make, as an executable bound: a full grid's
    /// resolved plan is O(K), not O(K²).
    #[test]
    fn a_full_grid_plan_is_linear_in_the_panel() {
        const K: usize = 2_000;
        let ids: Vec<String> = (0..K).map(|i| format!("t{i}")).collect();
        let traits: Vec<Arc<str>> = ids.iter().map(|id| Arc::from(id.as_str())).collect();
        let plan = PairPlan::resolve(&PairPolicy::FullGrid, &traits).expect("resolves");

        assert_eq!(plan.n_pairs(), K * K);
        // Three O(K) vectors: exposures, the outcome axis, and the shared slot list.
        // The O(K^2) representation would be 4e6 entries here.
        let stored = plan.exposures().len() + plan.n_outcome_slots() + plan.outcome_slots(0).len();
        assert_eq!(stored, 3 * K);
    }
}
