//! Causal networks over several traits.
//!
//! # The two matrices, and why they are different things
//!
//! Pairwise MR between every ordered pair of traits gives a matrix of **total**
//! causal effects: entry `(i, j)` is the effect of trait `i` on trait `j` as an
//! MR estimate sees it, which includes everything that propagates through the
//! other traits. That is [`MrEffectMatrix`].
//!
//! What a causal network wants is the **direct** effects — the edges — which is a
//! different matrix recoverable from the first in closed form. Keeping them as
//! separate types stops a total effect being read as an edge, which is the
//! interpretive error the whole method exists to avoid.
//!
//! # Contractivity
//!
//! Recovery assumes the direct-effect matrix has spectral radius below 1: a
//! network whose feedback loops amplify has no stable equilibrium, so the
//! recovered numbers would not describe a causal system even though the algebra
//! completes. [`spectral_radius_upper_bound`] gives a cheap sufficient check.
//!
//! # What a network of N traits costs
//!
//! Two costs, and the intuitive ranking of them is backwards.
//!
//! **Recovery** is O(B x N³): one `N x N` solve per bootstrap replicate, with
//! `bootstrap_replicates` defaulting to 1000. That sounds alarming and is not.
//! Measured against this workspace's MKL-backed LU solve, 1000 replicates cost
//! 0.04 s at N=100, 5.9 s at N=800, and 1.2 min at N=2000; hours arrive nearer
//! N=8000, where the `N x N` matrices also reach ~512 MB each and memory binds
//! before time does. The full table lives on
//! [`MrMethodParams::effective_max_network_traits`](crate::registry::MrMethodParams::effective_max_network_traits),
//! which is also the validated ceiling on N.
//!
//! **Stage one** is O(N²) pairwise MR fits — every ordered pair, each with a
//! harmonization and a filtered outcome read (see [`crate::fanout`]). At N=1000
//! that is a million pair fits and a million small reads, which dominates recovery
//! by orders of magnitude.
//!
//! So the scaling wall is stage one, not the matrix algebra. Optimizing the solve
//! is the obvious move and the wrong one; the leverage is in the fan-out, which is
//! why [`crate::fanout`] exists and why it is documented as carefully as this. Two
//! things do still matter inside recovery: **solve, never form `(I - B)^-1`**
//! (measured 2.1x–2.4x cheaper), and N is bounded by a parameter so a mistyped
//! trait list fails by name instead of looking like a hung job.
//!
//! # What stage one owes a network run
//!
//! Recovery reads [`MrEffectMatrix`], which is the pairwise stage's output reshaped.
//! That makes the two stages a pipeline, and it puts a **contract on stage one that
//! stage one does not know about**. Whoever writes `run_causal_network` owns checking
//! it, because nothing else can: by the time recovery has a matrix, the run that
//! produced it is over.
//!
//! Two independent requirements, and the second is the dangerous one.
//!
//! **The grid must be square and complete over one trait set.** Entry `(i, j)` and
//! entry `(j, i)` are both read — recovery separates a direct effect from the
//! feedback path through the reverse edge — so stage one must have fitted *both*
//! directions of every pair. In terms of
//! [`PairPolicy`](crate::runner::PairPolicy) that admits exactly two shapes:
//!
//! | policy | admissible | why |
//! |---|---|---|
//! | [`FullGrid`](crate::runner::PairPolicy::FullGrid) | yes | K x K by construction |
//! | [`ExposuresVsOutcomes`](crate::runner::PairPolicy::ExposuresVsOutcomes) with the **same** list on both sides | yes | a full grid over a subset, which is how a network run gets under the N ceiling above |
//! | `ExposuresVsOutcomes` with different lists | no | rectangular: the reverse edges were never fitted |
//! | [`ExplicitPairs`](crate::runner::PairPolicy::ExplicitPairs) | no, unless it happens to name every ordered pair of some set | a builder can verify that, but must not assume it |
//!
//! The narrowing policy is not an obstacle here — it is the mechanism. The N ceiling
//! exists because the matrices are dense (`beta` and `se` are each N² `f64`: 16 MB at
//! N=1000, 3.6 GB at N=15,000), so a network run over a realistic panel *has* to
//! restrict the trait set, and the same-list cross product is how it says so.
//!
//! **A missing cell is not a zero, and this is where a silent wrong answer comes
//! from.** Even under a full grid, stage one legitimately produces no `mr_results` row
//! for a pair in three cases: the screen declined it (under
//! [`DeclineRecording::Counts`](crate::runner::DeclineRecording::Counts), which is the
//! default, a decline emits *no row at all*), the fit failed, or the exposure had no
//! instruments and abandoned its whole row of the grid.
//!
//! An off-diagonal zero in [`MrEffectMatrix`] means "no causal effect". A pair stage
//! one never estimated means "unknown". Filling the second with the first is
//! arithmetically invisible and changes every recovered edge, because recovery is a
//! solve over the whole matrix rather than a per-cell transform — one imputed zero
//! moves numbers everywhere. So a matrix builder must consult the run's own accounting
//! (`counts.declined`, `counts.failed_fits`, `counts.pairs_abandoned` on
//! [`PairwiseMrSummary`](crate::runner::PairwiseMrSummary), and the sidecar's
//! `n_pairs_planned`) and either refuse an incomplete matrix or record the imputation
//! as an explicit, reportable assumption. It must not infer completeness from the row
//! count alone, which is the same number for "declined" and "estimated as zero".
//!
//! The practical consequence: **a network run's stage one should have the screen
//! disabled**, which is the shipped default. The screen's entire purpose is to skip
//! pairs it judges not worth estimating, and that judgement is exactly the information
//! recovery needs to have measured rather than assumed.

use std::sync::Arc;

use ndarray::{Array2, ArrayView2};

use crate::correlation::{resolve_indices, validate_correlation_matrix};
use crate::error::{CausalError, CausalErrorKind};
use crate::ld_source::LdMatrix;
use crate::method::MethodIdentity;

/// Correlation between traits, over an ordered trait index.
///
/// Two distinct things live in this one matrix, which is why it cannot be
/// assumed to be the identity: genuine genetic correlation between traits, and
/// the correlation induced by overlapping samples between the studies that
/// measured them. Both bias a naive network the same way, and both are what a
/// bivariate LD-score regression estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitCorrelation {
    trait_ids: Vec<Arc<str>>,
    p: Array2<f64>,
}

impl TraitCorrelation {
    pub fn new(trait_ids: Vec<Arc<str>>, p: Array2<f64>) -> Result<Self, CausalError> {
        validate_correlation_matrix(&trait_ids, p.view(), "trait correlation matrix")?;
        Ok(TraitCorrelation { trait_ids, p })
    }

    /// Independent traits measured in non-overlapping samples.
    ///
    /// Rarely true in practice — most consortium studies share controls — so this
    /// is a deliberate simplification a caller opts into, not a default to reach
    /// for silently.
    pub fn independent(trait_ids: Vec<Arc<str>>) -> Self {
        let n = trait_ids.len();
        TraitCorrelation {
            p: Array2::eye(n),
            trait_ids,
        }
    }

    pub fn n_traits(&self) -> usize {
        self.trait_ids.len()
    }

    pub fn trait_ids(&self) -> &[Arc<str>] {
        &self.trait_ids
    }

    pub fn view(&self) -> ArrayView2<'_, f64> {
        self.p.view()
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.p[[i, j]]
    }

    /// The submatrix over `wanted`, in `wanted`'s order.
    pub fn subset(&self, wanted: &[Arc<str>]) -> Result<TraitCorrelation, CausalError> {
        let indices = resolve_indices(&self.trait_ids, wanted, "trait correlation matrix")?;
        let mut sub = Array2::zeros((indices.len(), indices.len()));
        for (row, &i) in indices.iter().enumerate() {
            for (col, &j) in indices.iter().enumerate() {
                sub[[row, col]] = self.p[[i, j]];
            }
        }
        Ok(TraitCorrelation {
            trait_ids: wanted.to_vec(),
            p: sub,
        })
    }
}

/// Supplies the trait-correlation matrix.
///
/// A trait rather than a plain argument because there is more than one way to
/// obtain `P`: read it from a file a bivariate LD-score regression produced,
/// estimate it from cross-trait z-score correlation over null variants, or
/// compute LD-score regression natively. Only the file-backed route is planned
/// initially, and this seam is what keeps the others additive.
///
/// # A note for a pheno-assoc-backed implementor
///
/// Phenotype-phenotype correlations from `pheno-assoc` are a plausible source of
/// `P`, and an adapter over them is the one place in this crate where the
/// exposure/outcome vocabulary legitimately does not apply. Pheno-assoc names its
/// axes `predictor` and `response` — statistical roles that assert nothing about
/// causal direction — and `P` is symmetric, so neither trait in a cell is the
/// outcome of anything. An adapter therefore translates `(predictor_id,
/// response_id)` into a symmetric trait-indexed matrix, and the vocabulary shift
/// at that boundary is deliberate rather than drift. Note also that a pheno-assoc
/// correlation is phenotypic, which is the sum of the genetic correlation and the
/// environmental one; `P` as the network methods use it is the genetic correlation
/// plus sample overlap. The two are not interchangeable, so such an adapter owes
/// its caller an explicit statement of which quantity it is supplying.
pub trait TraitCorrelationSource: Send + Sync {
    fn correlation(&self, trait_ids: &[Arc<str>]) -> Result<TraitCorrelation, CausalError>;
}

/// Assumes independence, for callers who have no `P`.
#[derive(Debug, Clone, Copy, Default)]
pub struct IndependentTraitCorrelation;

impl TraitCorrelationSource for IndependentTraitCorrelation {
    fn correlation(&self, trait_ids: &[Arc<str>]) -> Result<TraitCorrelation, CausalError> {
        Ok(TraitCorrelation::independent(trait_ids.to_vec()))
    }
}

/// Pairwise **total** causal effects between traits, with standard errors.
///
/// Entry `(i, j)` is the effect of trait `i` on trait `j`. The diagonal is zero
/// by construction: a trait has no causal effect on itself, and admitting one
/// would make the recovery step ill-posed.
///
/// # What [`Self::new`] checks, and the one thing it cannot
///
/// It checks the shape: both matrices are `N x N` against the trait index, and the
/// diagonal is zero. Those catch a caller who assembled the matrix wrongly.
///
/// What it cannot check is whether the off-diagonal entries were **measured**. Every
/// cell is an `f64`, so a pair the pairwise stage never estimated — screened, failed,
/// or abandoned with its exposure — arrives here as whatever the builder put there, and
/// a zero is indistinguishable from a genuine null effect. There is no representation
/// of "unknown" in an `Array2<f64>`, and adding one would put an `Option` in the hot
/// path of a bootstrap that solves this matrix a thousand times.
///
/// So the completeness obligation sits with the **builder**, above this constructor,
/// and it is not optional: recovery is a solve over the whole matrix, so one imputed
/// zero perturbs every recovered edge rather than just its own. See this module's
/// "What stage one owes a network run" for the three ways a cell legitimately goes
/// missing and what to check instead.
#[derive(Debug, Clone, PartialEq)]
pub struct MrEffectMatrix {
    trait_ids: Vec<Arc<str>>,
    beta: Array2<f64>,
    se: Array2<f64>,
}

impl MrEffectMatrix {
    pub fn new(
        trait_ids: Vec<Arc<str>>,
        beta: Array2<f64>,
        se: Array2<f64>,
    ) -> Result<Self, CausalError> {
        let n = trait_ids.len();
        if n == 0 {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                "an effect matrix needs at least one trait",
            ));
        }
        for (name, matrix) in [("beta", &beta), ("se", &se)] {
            if matrix.nrows() != n || matrix.ncols() != n {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "effect matrix '{name}' is {}x{} but {n} traits were indexed",
                        matrix.nrows(),
                        matrix.ncols()
                    ),
                ));
            }
        }
        for i in 0..n {
            if beta[[i, i]] != 0.0 {
                return Err(CausalError::analysis(
                    CausalErrorKind::IncompatibleMatrixDimensions,
                    format!(
                        "self-effect for {} is {}, but a trait cannot cause itself",
                        trait_ids[i],
                        beta[[i, i]]
                    ),
                ));
            }
        }
        Ok(MrEffectMatrix {
            trait_ids,
            beta,
            se,
        })
    }

    pub fn n_traits(&self) -> usize {
        self.trait_ids.len()
    }

    pub fn trait_ids(&self) -> &[Arc<str>] {
        &self.trait_ids
    }

    pub fn beta(&self) -> ArrayView2<'_, f64> {
        self.beta.view()
    }

    pub fn se(&self) -> ArrayView2<'_, f64> {
        self.se.view()
    }

    /// Effect of trait `from` on trait `to`.
    pub fn effect(&self, from: usize, to: usize) -> f64 {
        self.beta[[from, to]]
    }
}

/// Everything a network estimator needs.
#[derive(Debug, Clone, Copy)]
pub struct NetworkProblem<'a> {
    /// Pairwise total effects from stage-one bidirectional MR.
    pub effects: &'a MrEffectMatrix,
    /// Trait correlation, covering genetic correlation and sample overlap.
    pub trait_correlation: &'a TraitCorrelation,
    /// LD over the instruments, when the parametric bootstrap uses it.
    pub ld: Option<&'a LdMatrix>,
}

/// One recovered direct effect.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkEdge {
    pub from: Arc<str>,
    pub to: Arc<str>,
    /// Direct effect: the edge weight, with indirect paths removed.
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
}

/// A recovered direct-effect network.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkEstimate {
    pub method_id: &'static str,
    pub trait_ids: Vec<Arc<str>>,
    /// Every ordered pair, including edges that were not significant — absence
    /// from this list would be indistinguishable from "not tested".
    pub edges: Vec<NetworkEdge>,
    /// Spectral radius of the recovered direct-effect matrix. Below 1 for a
    /// network with a stable equilibrium.
    pub spectral_radius: f64,
    /// Bootstrap replicates behind the standard errors.
    pub bootstrap_replicates: u32,
    /// Family-wise significance threshold applied across the edges tested.
    pub significance_threshold: f64,
}

impl NetworkEstimate {
    pub fn edge(&self, from: &str, to: &str) -> Option<&NetworkEdge> {
        self.edges.iter().find(|e| &*e.from == from && &*e.to == to)
    }

    /// True when the network has a stable equilibrium.
    pub fn is_contractive(&self) -> bool {
        self.spectral_radius < 1.0
    }
}

/// Recovers a direct-effect network from pairwise total effects.
///
/// # Why the LD requirement is answered here and not assumed from the kind
///
/// `requires_ld` arrives from [`MethodIdentity`], shared with every other seam,
/// and defaults to `false`. A hardcoded `true` in `MethodHandle::requires_ld` for
/// every network method would assert that a network bootstrap always draws using
/// LD, which contradicts [`NetworkProblem::ld`] being `Option`. The
/// `Option` is the correct half: instruments clumped to near-independence are
/// legitimately described by [`crate::ld_source::IdentityLdSource`], and a method
/// built on that assumption should not make the runner build an LD matrix only to
/// be handed an identity. A method whose bootstrap does need LD overrides the
/// default to `true`.
pub trait CausalNetworkEstimator: MethodIdentity {
    fn fit(&self, problem: &NetworkProblem<'_>) -> Result<NetworkEstimate, CausalError>;
}

/// A cheap upper bound on the spectral radius: the maximum absolute row sum.
///
/// Every eigenvalue's magnitude is bounded by any induced matrix norm, so a
/// bound below 1 *proves* contractivity without an eigendecomposition. The
/// converse does not hold — a bound at or above 1 is inconclusive, and settling
/// those cases needs the actual dominant eigenvalue. Returning the bound rather
/// than a verdict keeps that distinction visible to the caller.
pub fn spectral_radius_upper_bound(matrix: ArrayView2<'_, f64>) -> f64 {
    matrix
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    fn traits(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    #[test]
    fn a_valid_trait_correlation_is_accepted_and_readable() {
        let p = TraitCorrelation::new(traits(&["bmi", "cad"]), array![[1.0, 0.3], [0.3, 1.0]])
            .expect("valid matrix");
        assert_eq!(p.n_traits(), 2);
        assert_abs_diff_eq!(p.get(0, 1), 0.3, epsilon = 1e-12);
    }

    /// A covariance matrix passes every check except the unit diagonal, and
    /// passing one by mistake would silently rescale the bootstrap.
    #[test]
    fn a_covariance_matrix_masquerading_as_a_correlation_is_rejected() {
        let err = TraitCorrelation::new(traits(&["bmi", "cad"]), array![[4.0, 0.3], [0.3, 1.0]])
            .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::SingularMatrix));
        assert!(
            err.to_string().contains("trait correlation matrix"),
            "{err}"
        );
    }

    #[test]
    fn independent_traits_give_the_identity() {
        let p = TraitCorrelation::independent(traits(&["a", "b", "c"]));
        assert_abs_diff_eq!(p.get(0, 1), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(1, 1), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn the_independent_source_matches_the_requested_traits() {
        let ids = traits(&["x", "y"]);
        let p = IndependentTraitCorrelation
            .correlation(&ids)
            .expect("never fails");
        assert_eq!(p.trait_ids(), ids.as_slice());
    }

    #[test]
    fn trait_correlation_subsets_in_the_requested_order() {
        let p = TraitCorrelation::new(
            traits(&["a", "b", "c"]),
            array![[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]],
        )
        .expect("valid matrix");

        let sub = p.subset(&traits(&["c", "b"])).expect("valid subset");
        assert_eq!(sub.trait_ids(), traits(&["c", "b"]).as_slice());
        assert_abs_diff_eq!(sub.get(0, 1), 0.6, epsilon = 1e-12);
    }

    #[test]
    fn an_effect_matrix_reports_directed_effects() {
        let effects = MrEffectMatrix::new(
            traits(&["bmi", "cad"]),
            array![[0.0, 0.5], [0.1, 0.0]],
            array![[0.0, 0.05], [0.02, 0.0]],
        )
        .expect("valid matrix");

        assert_abs_diff_eq!(effects.effect(0, 1), 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(effects.effect(1, 0), 0.1, epsilon = 1e-12);
        assert_eq!(effects.n_traits(), 2);
    }

    /// A non-zero diagonal would make the recovery step ill-posed, so it is
    /// rejected rather than zeroed silently.
    #[test]
    fn a_self_effect_is_rejected_by_name() {
        let err = MrEffectMatrix::new(
            traits(&["bmi", "cad"]),
            array![[0.3, 0.5], [0.1, 0.0]],
            array![[0.0, 0.05], [0.02, 0.0]],
        )
        .expect_err("must reject");
        assert!(err.to_string().contains("bmi"), "{err}");
        assert!(err.to_string().contains("cannot cause itself"), "{err}");
    }

    #[test]
    fn a_misshapen_standard_error_matrix_is_rejected() {
        let err = MrEffectMatrix::new(
            traits(&["a", "b"]),
            array![[0.0, 0.5], [0.1, 0.0]],
            Array2::zeros((2, 3)),
        )
        .expect_err("must reject");
        assert!(err.to_string().contains("'se'"), "{err}");
    }

    #[test]
    fn the_row_sum_bound_is_the_maximum_absolute_row_sum() {
        let matrix = array![[0.0, 0.3], [-0.4, 0.0]];
        assert_abs_diff_eq!(
            spectral_radius_upper_bound(matrix.view()),
            0.4,
            epsilon = 1e-12
        );
    }

    /// A bound below 1 proves contractivity; the converse is inconclusive, which
    /// is why the function returns the bound rather than a boolean.
    #[test]
    fn a_bound_below_one_proves_contractivity() {
        let contractive = array![[0.0, 0.3], [0.2, 0.0]];
        assert!(spectral_radius_upper_bound(contractive.view()) < 1.0);

        // True spectral radius is sqrt(0.9 * 0.9) = 0.9 < 1, yet the row-sum
        // bound is 0.9 as well here; a matrix with large off-diagonals in one
        // row can exceed 1 while still being contractive, so the bound alone
        // must not be read as a rejection.
        let inconclusive = array![[0.0, 0.9], [0.9, 0.0]];
        assert_abs_diff_eq!(
            spectral_radius_upper_bound(inconclusive.view()),
            0.9,
            epsilon = 1e-12
        );
    }

    #[test]
    fn a_network_estimate_answers_contractivity_and_finds_its_edges() {
        let estimate = NetworkEstimate {
            method_id: "test",
            trait_ids: traits(&["bmi", "cad"]),
            edges: vec![NetworkEdge {
                from: Arc::from("bmi"),
                to: Arc::from("cad"),
                beta: 0.4,
                se: 0.1,
                p_value: 1e-4,
            }],
            spectral_radius: 0.4,
            bootstrap_replicates: 1_000,
            significance_threshold: 0.05 / 2.0,
        };

        assert!(estimate.is_contractive());
        assert_eq!(estimate.edge("bmi", "cad").map(|e| e.beta), Some(0.4));
        // Direction matters: the reverse edge is a different, untested pair here.
        assert!(estimate.edge("cad", "bmi").is_none());
    }

    #[test]
    fn a_network_at_or_above_unit_radius_is_not_contractive() {
        let estimate = NetworkEstimate {
            method_id: "test",
            trait_ids: traits(&["a", "b"]),
            edges: vec![],
            spectral_radius: 1.0,
            bootstrap_replicates: 0,
            significance_threshold: 0.05,
        };
        assert!(!estimate.is_contractive());
    }
}
