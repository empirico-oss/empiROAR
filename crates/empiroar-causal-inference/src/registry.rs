//! The method registry.
//!
//! Modelled on the meta-analysis method descriptor table, with one change forced
//! by the problem: meta's descriptors build from a single shared collaborator,
//! whereas MR methods take genuinely heterogeneous parameters — an invariance
//! penalty weight, a bootstrap replicate count, a maximum number of invalid
//! instruments. A `fn(Collaborator) -> Estimator` signature cannot carry those.
//!
//! The adaptation follows `PhenoAssocConfig`: **one flat parameter struct** with
//! validating `effective_*` accessors, and a fallible build. Each descriptor
//! reads only the parameters its method uses and rejects out-of-range values *by
//! name*, so an operator learns which knob to change. Parameters irrelevant to
//! the chosen method are ignored rather than rejected — an operator who sets a
//! bootstrap count and then runs a closed-form method has not made an error.
//!
//! # What adding a method actually costs
//!
//! Stated precisely, because the shorter version ("one file plus one registry
//! entry") is false and a reader can falsify it in one grep — both flagship
//! methods violate it before either is written.
//!
//! A method that introduces **no new parameters and no new diagnostic columns**
//! is one new file plus one appended line in [`MR_METHODS`]. That is the case the
//! descriptor table buys, and it is a real one.
//!
//! A method that introduces **either** also touches:
//!
//! - [`MrMethodParams`] here, for a new knob (`eills_gamma`, `eills_lambda`,
//!   `cml_max_invalid` are all already this);
//! - `MrDiagnostics` in `crate::estimate`, for a new reported quantity;
//! - `MrResult` in `crate::results::mr_result`, for the column that carries it;
//! - `build_columns()` in that same file, for the column's name, type, and
//!   projection.
//!
//! `build_columns()` is where the parallel method tracks will collide, so:
//! **append only, never reorder.** Column order is the schema contract (see the
//! note on `MrResult`'s field order), so two tracks that each append are
//! trivially mergeable in either order, while one that inserts mid-table silently
//! changes the schema of every row already written by the other.
//!
//! This is a deliberate trade, not an oversight. The alternative — one narrow
//! table per method — is discussed and rejected in `crate::results::mr_result`'s
//! module docs, because it would stop a caller comparing methods on comparable
//! rows.

use std::sync::Arc;

use empiroar_regression::PValueFloor;

use crate::error::CausalError;
use crate::estimator::{MrEstimator, MultiEnvMrEstimator};
use crate::estimators::ivw::IVW_FE_DESCRIPTOR;
use crate::method::{assert_shareable, MethodIdentity};
use crate::network::CausalNetworkEstimator;

/// Which seam a method plugs into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodKind {
    /// One dataset, one instrument set.
    Univariable,
    /// Several heterogeneous datasets at once.
    MultiEnvironment,
    /// A network over many traits.
    Network,
}

/// A built, configured method.
///
/// An enum rather than a single trait object because the three seams take
/// different inputs; the runner matches on it once when dispatching, and the
/// estimators themselves stay unaware of the registry.
#[derive(Clone)]
pub enum MethodHandle {
    Univariable(Arc<dyn MrEstimator>),
    MultiEnvironment(Arc<dyn MultiEnvMrEstimator>),
    Network(Arc<dyn CausalNetworkEstimator>),
}

/// A handle is built once and cloned into every task that fits with it — the
/// `Arc` is there for exactly that. See [`assert_shareable`].
const _: () = assert_shareable::<MethodHandle>();

impl MethodHandle {
    /// The built estimator, as the one thing all three seams have in common.
    ///
    /// This is the *only* match over the estimator arms. The three seam traits declare
    /// their identifier and their LD requirement independently, so [`MethodIdentity`]
    /// is the single type to ask, and the questions
    /// delegate through one upcast instead of one match each, and a fourth
    /// question costs a one-line accessor rather than a fourth match.
    ///
    /// [`MethodHandle::kind`] stays a match on purpose: it reports which arm this
    /// *is*, which is a fact about the enum rather than about the estimator, and
    /// no estimator can be asked for it.
    fn identity(&self) -> &dyn MethodIdentity {
        match self {
            MethodHandle::Univariable(e) => &**e,
            MethodHandle::MultiEnvironment(e) => &**e,
            MethodHandle::Network(e) => &**e,
        }
    }

    pub fn method_id(&self) -> &'static str {
        self.identity().method_id()
    }

    pub fn kind(&self) -> MethodKind {
        match self {
            MethodHandle::Univariable(_) => MethodKind::Univariable,
            MethodHandle::MultiEnvironment(_) => MethodKind::MultiEnvironment,
            MethodHandle::Network(_) => MethodKind::Network,
        }
    }

    /// True when the built method reads the LD matrix.
    ///
    /// Always the estimator's own answer. A network arm that hardcoded `true` would
    /// contradict [`crate::network::NetworkProblem::ld`] being `Option`, and the
    /// `Option` is the correct half; see [`crate::network::CausalNetworkEstimator`]
    /// for why. Delegation is structural rather than a convention each arm has to
    /// keep: there is one arm-matching function and it returns the
    /// estimator, so an arm *cannot* answer on the estimator's behalf.
    pub fn requires_ld(&self) -> bool {
        self.identity().requires_ld()
    }
}

impl std::fmt::Debug for MethodHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MethodHandle")
            .field("method_id", &self.method_id())
            .field("kind", &self.kind())
            .finish()
    }
}

/// Every method parameter, in one flat struct.
///
/// Flat rather than nested-per-method so the CLI, the pyo3 config object, and
/// the run metadata each have one shape to mirror — the same reason
/// `PhenoAssocConfig` is flat. Defaults are the values the literature uses, so a
/// caller who names only a method gets a conventional analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct MrMethodParams {
    /// Smallest reportable p-value; below this, values are floored. Defaults to
    /// the smallest normal `f64`, matching the shared regression default.
    pub p_value_floor: f64,
    /// Replicates for bootstrap-based inference.
    pub bootstrap_replicates: u32,
    /// Seed, so a bootstrap interval is reproducible across runs.
    pub bootstrap_seed: u64,
    /// Invariance-penalty weight for the invariance-based estimator. `None`
    /// selects by grid search rather than defaulting to a fixed value, because
    /// the useful range is problem-dependent.
    pub eills_gamma: Option<f64>,
    /// Instrument-filter threshold for the invariance-based estimator. `None`
    /// selects from the profile of the filter statistic.
    pub eills_lambda: Option<f64>,
    /// Largest number of invalid instruments the constrained-likelihood method
    /// searches over. `None` allows up to `J - 1`.
    pub cml_max_invalid: Option<u32>,
    /// Mean instrument F below which a fit is flagged as weakly instrumented.
    pub weak_instrument_f_threshold: f64,
    /// Largest trait count a network method will attempt.
    ///
    /// A guard against a mistyped trait list turning into a job that looks hung,
    /// not a statement about what is statistically sensible. See
    /// [`MrMethodParams::effective_max_network_traits`] for the measured cost
    /// model behind the default and for why it rejects rather than warns.
    pub max_network_traits: usize,
}

impl Default for MrMethodParams {
    fn default() -> Self {
        MrMethodParams {
            p_value_floor: PValueFloor::DEFAULT,
            bootstrap_replicates: 1_000,
            bootstrap_seed: 20_250_818,
            eills_gamma: None,
            eills_lambda: None,
            cml_max_invalid: None,
            // The conventional weak-instrument line.
            weak_instrument_f_threshold: 10.0,
            // Roughly 10x beyond any realistic trait panel; see
            // `effective_max_network_traits` for the measurement.
            max_network_traits: 1_000,
        }
    }
}

impl MrMethodParams {
    /// Resolve the p-value floor, degrading an out-of-range value to the default
    /// rather than failing — mirroring `PhenoAssocConfig::effective_p_value_floor`.
    pub fn effective_p_value_floor(&self) -> PValueFloor {
        PValueFloor::new(self.p_value_floor).unwrap_or_default()
    }

    /// Validate the replicate count for a method that bootstraps.
    ///
    /// A percentile interval from a handful of replicates is not an interval, so
    /// this refuses rather than silently producing one.
    pub fn effective_bootstrap_replicates(
        &self,
        method_id: &'static str,
    ) -> Result<u32, CausalError> {
        const MINIMUM: u32 = 100;
        if self.bootstrap_replicates < MINIMUM {
            return Err(CausalError::InvalidParameter {
                method_id,
                parameter: "bootstrap_replicates",
                detail: format!(
                    "{} is too few for a usable interval; needs at least {MINIMUM}",
                    self.bootstrap_replicates
                ),
            });
        }
        Ok(self.bootstrap_replicates)
    }

    /// Validate the invariance-penalty weight, when one was named.
    pub fn effective_eills_gamma(
        &self,
        method_id: &'static str,
    ) -> Result<Option<f64>, CausalError> {
        match self.eills_gamma {
            None => Ok(None),
            Some(gamma) if gamma.is_finite() && gamma > 0.0 => Ok(Some(gamma)),
            Some(gamma) => Err(CausalError::InvalidParameter {
                method_id,
                parameter: "eills_gamma",
                detail: format!("must be positive and finite, got {gamma}"),
            }),
        }
    }

    /// Validate the instrument-filter threshold, when one was named.
    pub fn effective_eills_lambda(
        &self,
        method_id: &'static str,
    ) -> Result<Option<f64>, CausalError> {
        match self.eills_lambda {
            None => Ok(None),
            Some(lambda) if lambda.is_finite() && lambda > 0.0 => Ok(Some(lambda)),
            Some(lambda) => Err(CausalError::InvalidParameter {
                method_id,
                parameter: "eills_lambda",
                detail: format!("must be positive and finite, got {lambda}"),
            }),
        }
    }

    /// Validate the trait count a network method was handed.
    ///
    /// # The measured cost model
    ///
    /// Network recovery needs one `N x N` solve per bootstrap replicate, and
    /// [`MrMethodParams::bootstrap_replicates`] defaults to 1000. Measured on this
    /// workspace's MKL-backed LU solve (`ndarray-linalg`, release profile):
    ///
    /// ```text
    ///     N     one solve     x1000 replicates    N^2 f64
    ///   100      0.035 ms          0.04 s          80 KB
    ///   400      0.848 ms           0.8 s         1.3 MB
    ///   800      5.925 ms           5.9 s           5 MB
    ///  1200     17.444 ms          17.4 s          12 MB
    ///  1600     39.552 ms          39.6 s          20 MB
    ///  2000     74.166 ms          1.2 min         32 MB
    /// ```
    ///
    /// **The estimate behind this ceiling is wrong,**
    /// which projected "hours" at N=1000 and is wrong by about two orders of
    /// magnitude — N=1000 is roughly 12 s of solve time. Hours arrive nearer
    /// N=8000, where the matrices also reach ~512 MB each and memory becomes the
    /// binding constraint before time does. Anyone re-tuning this should re-measure
    /// rather than trust either number.
    ///
    /// # Where the real scaling wall is
    ///
    /// Not here. Recovery is O(B x N^3) but with a tiny constant; **stage one is
    /// O(N^2) pairwise MR fits**, each with a harmonization and a filtered outcome
    /// read (see [`crate::fanout`]). At N=1000 that is a million pair fits with a
    /// million small reads, which dominates recovery by orders of magnitude. A
    /// ceiling on the trait count therefore protects against a pathological
    /// *recovery* cost while stage one is what actually determines whether an
    /// analysis is feasible. Said explicitly because optimizing the solve would be
    /// the obvious move and the wrong one.
    ///
    /// # Why this rejects rather than warns
    ///
    /// The crate's precedent is split — [`Self::effective_bootstrap_replicates`]
    /// rejects, [`Self::effective_p_value_floor`] degrades silently — so this is a
    /// decision rather than a pattern match. It rejects, following
    /// [`Self::effective_cml_max_invalid`], because the failure it guards is a
    /// mistyped or over-broad trait list: the operator did not mean to ask for it,
    /// and a job that looks hung is a worse outcome than a named error. The default
    /// is set generously (1000, roughly 10x any realistic protein or metabolite
    /// panel) so no analysis anyone meant to run hits it by accident, and an
    /// operator who genuinely wants more raises it explicitly — at which point the
    /// table above tells them what they are buying.
    ///
    /// # The other up-front check a network run owes itself
    ///
    /// Bounding `N` is one of two things worth settling before the expensive part.
    /// The other is [`validate_trait_ids`](crate::results::validate_trait_ids) over
    /// the whole trait list: trait ids become Hive partition values, the writer
    /// refuses anything outside `[A-Za-z0-9._-]`, and a GWAS `phenotype_id` is not
    /// obliged to comply. Same reasoning as this ceiling — a network run that fails
    /// at its first write has already paid for O(N²) stage-one fits.
    ///
    /// # An implementation constraint for whoever writes recovery
    ///
    /// Solve, do not invert. Measured on the same harness, forming `(I - B)^-1` and
    /// multiplying costs **2.1x to 2.4x** an LU solve (2.1x at N=200, 2.4x at
    /// N=800, 2.3x at N=2000) — not the 3x that is sometimes quoted, but the same
    /// conclusion.
    pub fn effective_max_network_traits(
        &self,
        method_id: &'static str,
        n_traits: usize,
    ) -> Result<usize, CausalError> {
        // A ceiling of zero permits no network at all, so it is a mistyped or
        // zero-initialized value rather than a configuration. Caught here because
        // otherwise it accepts the degenerate `n_traits == 0` and rejects every
        // real run with "1 traits exceeds the ceiling of 0" — an error that
        // describes the symptom and hides the cause. Same shape as
        // `effective_bootstrap_replicates`, which refuses a replicate count too
        // small to mean anything rather than honouring it.
        if self.max_network_traits == 0 {
            return Err(CausalError::InvalidParameter {
                method_id,
                parameter: "max_network_traits",
                detail: "a ceiling of 0 permits no network at all; set it to the largest \
                         trait count this run should be allowed to attempt"
                    .to_string(),
            });
        }
        if n_traits > self.max_network_traits {
            return Err(CausalError::InvalidParameter {
                method_id,
                parameter: "max_network_traits",
                detail: format!(
                    "{n_traits} traits exceeds the ceiling of {}; recovery is one \
                     {n_traits}x{n_traits} solve per bootstrap replicate and stage one is \
                     {n_traits}^2 pairwise fits, so raise max_network_traits deliberately \
                     rather than by accident",
                    self.max_network_traits
                ),
            });
        }
        Ok(n_traits)
    }

    /// Resolve the invalid-instrument search ceiling against the instruments
    /// actually available.
    ///
    /// At most `J - 1`: declaring every instrument invalid leaves nothing to
    /// estimate from, so the search must stop one short.
    pub fn effective_cml_max_invalid(
        &self,
        method_id: &'static str,
        n_instruments: usize,
    ) -> Result<u32, CausalError> {
        let ceiling = n_instruments.saturating_sub(1) as u32;
        match self.cml_max_invalid {
            None => Ok(ceiling),
            Some(requested) if requested <= ceiling => Ok(requested),
            Some(requested) => Err(CausalError::InvalidParameter {
                method_id,
                parameter: "cml_max_invalid",
                detail: format!(
                    "{requested} is not below the instrument count {n_instruments}; \
                     at least one instrument must remain valid"
                ),
            }),
        }
    }
}

/// A method and its wiring contract.
#[derive(Debug, Clone, Copy)]
pub struct MrMethodDescriptor {
    /// Stable identifier, as accepted by `--method` and written to results.
    pub method_id: &'static str,
    /// Analysis type recorded in run metadata.
    pub analysis_type: &'static str,
    pub kind: MethodKind,
    /// Constructor. Private so callers ask the descriptor to build (Tell,
    /// Don't Ask) rather than reaching for a raw function pointer.
    build: fn(&MrMethodParams) -> Result<MethodHandle, CausalError>,
}

impl MrMethodDescriptor {
    /// Declare a descriptor. `const` so each method's descriptor can be a `const`
    /// item beside its implementation.
    pub const fn new(
        method_id: &'static str,
        analysis_type: &'static str,
        kind: MethodKind,
        build: fn(&MrMethodParams) -> Result<MethodHandle, CausalError>,
    ) -> Self {
        MrMethodDescriptor {
            method_id,
            analysis_type,
            kind,
            build,
        }
    }

    /// Build the method this descriptor names, validating `params`.
    pub fn build(&self, params: &MrMethodParams) -> Result<MethodHandle, CausalError> {
        (self.build)(params)
    }
}

/// Every registered method.
///
/// One entry per method, appended. The parallel method tracks each add exactly
/// one line here, which is the whole point of the descriptor table.
pub static MR_METHODS: &[MrMethodDescriptor] = &[IVW_FE_DESCRIPTOR];

pub fn all_mr_method_descriptors() -> &'static [MrMethodDescriptor] {
    MR_METHODS
}

/// Look up a method by identifier.
pub fn lookup_mr_method_descriptor(method_id: &str) -> Option<MrMethodDescriptor> {
    MR_METHODS
        .iter()
        .find(|m| m.method_id == method_id)
        .copied()
}

/// Look up a method, or fail with the list of known identifiers.
///
/// The listing matters: a mistyped `--method` should be self-correcting from the
/// error rather than sending an operator to the source.
pub fn resolve_mr_method(method_id: &str) -> Result<MrMethodDescriptor, CausalError> {
    lookup_mr_method_descriptor(method_id).ok_or_else(|| CausalError::UnknownMethod {
        method_id: method_id.to_string(),
        known: MR_METHODS.iter().map(|m| m.method_id.to_string()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::MrDataset;
    use crate::estimate::{MrDiagnostics, MrEstimate};
    use crate::network::{NetworkEstimate, NetworkProblem};

    /// Implements all three seams, answering `requires_ld` with whatever it was
    /// built with, so an arm that hardcodes an answer shows up as a disagreement
    /// between the stub and the handle.
    ///
    /// Note what this stub cannot do: give a *different* `method_id` per seam. There
    /// is one [`MethodIdentity`] impl covering all three, so the identifier is shared
    /// by construction and the test is constrained by that rather than by a comment.
    struct LdStub(bool);

    impl MethodIdentity for LdStub {
        fn method_id(&self) -> &'static str {
            "stub"
        }
        fn requires_ld(&self) -> bool {
            self.0
        }
    }

    impl MrEstimator for LdStub {
        fn fit(&self, _data: &MrDataset<'_>) -> Result<MrEstimate, CausalError> {
            unreachable!("requires_ld delegation does not fit")
        }
    }

    impl MultiEnvMrEstimator for LdStub {
        fn fit(
            &self,
            _environments: &crate::estimator::EnvironmentSet,
        ) -> Result<MrEstimate, CausalError> {
            unreachable!("requires_ld delegation does not fit")
        }
    }

    impl CausalNetworkEstimator for LdStub {
        fn fit(&self, _problem: &NetworkProblem<'_>) -> Result<NetworkEstimate, CausalError> {
            unreachable!("requires_ld delegation does not fit")
        }
    }

    /// All three arms must *ask* the estimator. A network arm that answered `true`
    /// unconditionally would contradict `NetworkProblem.ld` being optional.
    ///
    /// Asserting both polarities on every arm is what catches a hardcoded answer:
    /// a hardcoded `true` still passes the `true` half, so only the `false` half
    /// distinguishes delegation from a constant. Verified by restoring the old
    /// hardcoded arm and watching this fail with "Network did not delegate
    /// requires_ld, left: true, right: false".
    #[test]
    fn requires_ld_delegates_on_every_handle_arm() {
        for wants_ld in [false, true] {
            let handles = [
                MethodHandle::Univariable(Arc::new(LdStub(wants_ld))),
                MethodHandle::MultiEnvironment(Arc::new(LdStub(wants_ld))),
                MethodHandle::Network(Arc::new(LdStub(wants_ld))),
            ];
            for handle in handles {
                assert_eq!(
                    handle.requires_ld(),
                    wants_ld,
                    "{:?} did not delegate requires_ld",
                    handle.kind()
                );
            }
        }
    }

    /// The default is `false` on all three seams, so a method that says nothing
    /// does not make the runner build an LD matrix nothing will read.
    #[test]
    fn requires_ld_defaults_to_false_on_the_network_seam() {
        struct Silent;
        impl MethodIdentity for Silent {
            fn method_id(&self) -> &'static str {
                "silent_network"
            }
        }
        impl CausalNetworkEstimator for Silent {
            fn fit(&self, _problem: &NetworkProblem<'_>) -> Result<NetworkEstimate, CausalError> {
                unreachable!()
            }
        }
        assert!(!MethodHandle::Network(Arc::new(Silent)).requires_ld());
    }

    /// Every diagnostic defaults to absent rather than zero, which is what the
    /// failure-row path relies on to leave its columns null.
    #[test]
    fn diagnostics_default_to_absent_rather_than_zero() {
        let diagnostics = MrDiagnostics::default();
        assert_eq!(diagnostics.heterogeneity_q, None);
        assert_eq!(diagnostics.converged, None);
        assert_eq!(diagnostics.n_environments, None);
    }

    #[test]
    fn the_registry_is_not_empty_and_ivw_is_registered() {
        assert!(!MR_METHODS.is_empty());
        let descriptor = resolve_mr_method("ivw_fe").expect("ivw_fe is registered");
        assert_eq!(descriptor.kind, MethodKind::Univariable);
    }

    #[test]
    fn method_ids_are_unique() {
        let mut ids: Vec<&str> = MR_METHODS.iter().map(|m| m.method_id).collect();
        let total = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), total, "duplicate method_id in MR_METHODS");
    }

    #[test]
    fn every_registered_method_builds_with_default_parameters() {
        let params = MrMethodParams::default();
        for descriptor in MR_METHODS {
            let handle = descriptor
                .build(&params)
                .unwrap_or_else(|e| panic!("{} failed to build: {e}", descriptor.method_id));
            assert_eq!(handle.method_id(), descriptor.method_id);
            assert_eq!(
                handle.kind(),
                descriptor.kind,
                "{} builds a handle of a different kind than it declares",
                descriptor.method_id
            );
        }
    }

    /// A mistyped method must be self-correcting from the error message.
    #[test]
    fn an_unknown_method_lists_the_known_ones() {
        let err = resolve_mr_method("ivw").expect_err("must reject");
        let rendered = err.to_string();
        assert!(rendered.contains("unknown method 'ivw'"), "{rendered}");
        assert!(rendered.contains("ivw_fe"), "{rendered}");
    }

    #[test]
    fn defaults_are_conventional() {
        let params = MrMethodParams::default();
        assert_eq!(params.bootstrap_replicates, 1_000);
        assert_eq!(params.weak_instrument_f_threshold, 10.0);
        assert_eq!(params.eills_gamma, None);
    }

    /// An out-of-range floor degrades to the default rather than failing the run,
    /// matching how pheno-assoc resolves the same parameter.
    #[test]
    fn an_out_of_range_p_value_floor_degrades_to_the_default() {
        let params = MrMethodParams {
            p_value_floor: -1.0,
            ..Default::default()
        };
        assert_eq!(
            params.effective_p_value_floor(),
            PValueFloor::default(),
            "an invalid floor must degrade, not fail"
        );
    }

    /// A percentile interval from a handful of replicates is not an interval.
    #[test]
    fn too_few_bootstrap_replicates_are_rejected_by_name() {
        let params = MrMethodParams {
            bootstrap_replicates: 10,
            ..Default::default()
        };
        let err = params
            .effective_bootstrap_replicates("median")
            .expect_err("must reject");
        assert!(matches!(
            err,
            CausalError::InvalidParameter {
                parameter: "bootstrap_replicates",
                ..
            }
        ));
        assert!(err.to_string().contains("median"), "{err}");
    }

    #[test]
    fn a_sufficient_replicate_count_is_accepted() {
        assert_eq!(
            MrMethodParams::default()
                .effective_bootstrap_replicates("median")
                .expect("1000 is enough"),
            1_000
        );
    }

    #[test]
    fn an_unset_invariance_weight_means_grid_search_not_failure() {
        assert_eq!(
            MrMethodParams::default()
                .effective_eills_gamma("eills")
                .expect("None is valid"),
            None
        );
    }

    #[test]
    fn a_non_positive_invariance_weight_is_rejected_by_name() {
        for gamma in [0.0, -1.0, f64::NAN] {
            let params = MrMethodParams {
                eills_gamma: Some(gamma),
                ..Default::default()
            };
            let err = params
                .effective_eills_gamma("eills")
                .expect_err("must reject");
            assert!(
                err.to_string().contains("eills_gamma"),
                "{gamma} produced {err}"
            );
        }
    }

    #[test]
    fn a_positive_invariance_weight_is_accepted() {
        let params = MrMethodParams {
            eills_gamma: Some(0.6),
            eills_lambda: Some(2.0),
            ..Default::default()
        };
        assert_eq!(
            params.effective_eills_gamma("eills").expect("valid"),
            Some(0.6)
        );
        assert_eq!(
            params.effective_eills_lambda("eills").expect("valid"),
            Some(2.0)
        );
    }

    /// Declaring every instrument invalid leaves nothing to estimate from, so
    /// the ceiling is one short of the instrument count.
    #[test]
    fn the_invalid_instrument_ceiling_leaves_one_valid() {
        let params = MrMethodParams::default();
        assert_eq!(
            params.effective_cml_max_invalid("cml", 10).expect("valid"),
            9
        );

        let err = MrMethodParams {
            cml_max_invalid: Some(10),
            ..Default::default()
        }
        .effective_cml_max_invalid("cml", 10)
        .expect_err("must reject");
        assert!(err.to_string().contains("cml_max_invalid"), "{err}");
    }

    /// The ceiling rejects by name, following `effective_cml_max_invalid` rather
    /// than `effective_p_value_floor`'s silent degradation. A job that looks hung
    /// is a worse outcome than a named error, and the error has to say enough for
    /// an operator to decide whether to raise the limit.
    #[test]
    fn too_many_network_traits_are_rejected_by_name() {
        let params = MrMethodParams::default();
        let err = params
            .effective_max_network_traits("mr2g", params.max_network_traits + 1)
            .expect_err("must reject above the ceiling");
        assert!(matches!(
            err,
            CausalError::InvalidParameter {
                parameter: "max_network_traits",
                method_id: "mr2g",
                ..
            }
        ));
        let rendered = err.to_string();
        assert!(rendered.contains("1000"), "{rendered}");
        assert!(rendered.contains("1001"), "{rendered}");
    }

    /// Exactly at the ceiling is accepted: the limit is inclusive, so an operator
    /// who sets it to the trait count they have is not off by one.
    #[test]
    fn the_network_trait_ceiling_is_inclusive() {
        let params = MrMethodParams::default();
        assert_eq!(
            params
                .effective_max_network_traits("mr2g", params.max_network_traits)
                .expect("exactly at the ceiling is allowed"),
            params.max_network_traits
        );
    }

    /// The default is generous relative to any realistic trait panel, so no
    /// analysis anyone meant to run hits it by accident. A protein panel is
    /// hundreds of traits; a metabolite panel is dozens.
    #[test]
    fn the_default_network_ceiling_clears_a_realistic_trait_panel() {
        let params = MrMethodParams::default();
        assert_eq!(params.max_network_traits, 1_000);
        for realistic in [12usize, 50, 249, 500] {
            params
                .effective_max_network_traits("mr2g", realistic)
                .unwrap_or_else(|e| panic!("{realistic} traits must be allowed: {e}"));
        }
    }

    /// A ceiling of zero permits no network at all, so it is a mistyped or
    /// zero-initialized value, not a configuration. Without this guard it accepts
    /// the degenerate `n_traits == 0` and rejects every real run with "1 traits
    /// exceeds the ceiling of 0" — an error naming the symptom while hiding the
    /// cause. Raised in review; only reachable if the CLI or pyo3 surface ever
    /// admits an explicit zero, which is exactly when it would be hardest to
    /// diagnose.
    #[test]
    fn a_zero_network_ceiling_is_rejected_as_a_mistyped_value() {
        let params = MrMethodParams {
            max_network_traits: 0,
            ..Default::default()
        };
        for n_traits in [0usize, 1, 50] {
            let err = params
                .effective_max_network_traits("mr2g", n_traits)
                .expect_err("a ceiling of 0 is never valid");
            assert!(matches!(
                err,
                CausalError::InvalidParameter {
                    parameter: "max_network_traits",
                    ..
                }
            ));
            assert!(
                err.to_string().contains("permits no network"),
                "{n_traits}: {err}"
            );
        }
    }

    /// An operator who deliberately raises the ceiling is obeyed — the guard is
    /// against accident, not against a large run someone chose.
    #[test]
    fn a_deliberately_raised_network_ceiling_is_respected() {
        let params = MrMethodParams {
            max_network_traits: 5_000,
            ..Default::default()
        };
        assert_eq!(
            params
                .effective_max_network_traits("mr2g", 2_000)
                .expect("raised deliberately"),
            2_000
        );
    }

    /// A single instrument leaves a ceiling of zero rather than underflowing.
    #[test]
    fn the_invalid_instrument_ceiling_does_not_underflow() {
        assert_eq!(
            MrMethodParams::default()
                .effective_cml_max_invalid("cml", 0)
                .expect("valid"),
            0
        );
    }

    /// Parameters a method does not read must be ignored, not rejected: setting
    /// a bootstrap count and then running a closed-form method is not an error.
    #[test]
    fn irrelevant_parameters_do_not_prevent_a_build() {
        let params = MrMethodParams {
            eills_gamma: Some(0.5),
            cml_max_invalid: Some(3),
            ..Default::default()
        };
        resolve_mr_method("ivw_fe")
            .expect("registered")
            .build(&params)
            .expect("ivw_fe must ignore parameters it does not read");
    }
}
