//! What every method and every selection rule has in common.
//!
//! Five seams in this crate — three estimator traits and two selector traits —
//! each need to answer the same two questions: what are you called, and do you
//! need the LD matrix. Before [`MethodIdentity`] existed, all five declared both
//! independently, with four separate copies of the identical
//! `fn requires_ld(&self) -> bool { false }` default and two different names for
//! the identifier (`method_id` on the estimators, `selector_id` on the
//! selector). The cost was not only the duplication: [`MethodHandle`] had to
//! carry one three-arm `match` per question, because there was no single type it
//! could ask.
//!
//! [`MethodHandle`]: crate::registry::MethodHandle

/// Compile-time assertion that `T` can be shared across the runner's per-exposure
/// rayon tasks.
///
/// [`MethodIdentity`]'s supertrait makes every individual rule shareable but says
/// nothing about the containers the runner shares, whose shareability is a property
/// of their fields. All of them hold today, which is why pinning is worth it: nothing
/// yet *uses* them across threads, so an interior-mutable field added before the
/// runner exists would cost the property with no call site to fail.
pub(crate) const fn assert_shareable<T: Send + Sync>() {}

/// The identifier and the LD requirement every method and selection rule carries.
///
/// # Why `Send + Sync` lives here
///
/// Every implementor is shared across the runner's per-exposure rayon tasks, so
/// all five seams bounded themselves `Send + Sync` separately. Hoisting the
/// bound to the supertrait states it once. A future implementor that is
/// genuinely single-threaded does not exist and would not be usable by the
/// runner, so this is a real invariant rather than a convenience.
pub trait MethodIdentity: Send + Sync {
    /// Stable identifier for this method or rule.
    ///
    /// It reaches run metadata and, for an estimator, the `method_id` column of
    /// `mr_results`, so it must not change across runs once results exist.
    fn method_id(&self) -> &'static str;

    /// True when the implementation reads the LD matrix.
    ///
    /// The runner asks before building one: an LD matrix over an exposure's
    /// candidate set costs a genotype decode, and a configuration of
    /// LD-independent methods and rules should not pay for it. Defaulted to
    /// `false` because the standard estimators assume instruments already
    /// clumped to near-independence — see
    /// [`IdentityLdSource`](crate::ld_source::IdentityLdSource), which is why
    /// "no LD" is a configuration rather than a missing value.
    fn requires_ld(&self) -> bool {
        false
    }
}
