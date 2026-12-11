//! IVW meta-analysis aggregators.
//!
//! [`VariantMetaAggregator`] is the pure-math seam between the inline observer
//! and the meta strategy. [`InverseVarianceFE`] (fixed-effect inverse-variance
//! weighted) and [`InverseVarianceReDl`] (DerSimonian-Laird random-effects)
//! are implemented in-tree; alternative strategies (weighted-Z, other
//! random-effects estimators) plug in by adding new implementors without
//! touching the observer or the sink.
//!
//! # Math (fixed-effect IVW)
//!
//! Given per-cohort estimates `(beta_i, se_i)` for `i = 1..k`:
//!
//! ```text
//!   w_i         = 1 / se_i^2
//!   beta_pool   = sum(w_i * beta_i) / sum(w_i)
//!   se_pool     = sqrt(1 / sum(w_i))
//!   z_pool      = beta_pool / se_pool
//!   p_two_sided = erfc(|z_pool| / sqrt(2))
//! ```
//!
//! The pooled estimates are verified against hand-computed expected values for
//! `k in {1, 2, 3}` in the unit tests in this module. The formula is the
//! standard fixed-effect IVW shared with REMETA `esma` and PLINK 1.9
//! `--meta-analysis`. Agreement with PLINK 1.9 is asserted by
//! `meta::plink_oracle_tests` (`+ qt`) and `meta::plink_oracle_binary_tests`
//! (`OR`). Both check that every `.meta` field prints as PLINK prints it; the
//! quantitative oracle also checks that the pooled doubles match PLINK's
//! within derived bounds, while the binary one is print-level only:
//! `cargo test -p empiroar-gwas --lib meta::plink_oracle`.
//! `aggregator::mp_reference_tests` gates the same stages against a 50-digit
//! reference.

use std::sync::Arc;

use empiroar_runtime::run_metadata::RunKind;

use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::{MetaContribution, VariantKey};
use crate::meta::result_record::{HeterogeneityStatus, MetaResult};
use crate::meta::sink_builder::MAX_COHORTS;
use crate::stats::{chi2_sf, normal_two_sided};

/// Descriptor for a meta-analysis method and its wiring contract.
#[derive(Debug, Clone, Copy)]
pub struct MetaMethodDescriptor {
    pub method_id: &'static str,
    pub analysis_type: &'static str,
    pub metadata_file_prefix: &'static str,
    /// Aggregator constructor. Private so callers ask the descriptor to build
    /// the aggregator (Tell-Don't-Ask) rather than reach for a raw function
    /// pointer; see [`Self::build_aggregator`].
    build: fn(Arc<CohortResolver>) -> Arc<dyn VariantMetaAggregator>,
}

impl MetaMethodDescriptor {
    /// Sidecar identity of a run with this method.
    pub const fn run_kind(&self) -> RunKind {
        RunKind::new(self.analysis_type, self.metadata_file_prefix)
    }

    /// Construct the aggregator this method describes, bound to `resolver`.
    /// The one caller is [`crate::meta::sink_builder::MetaSinkBuilder::build`];
    /// crate-scoped so the constructor detail never reaches the public API.
    pub(crate) fn build_aggregator(
        &self,
        resolver: Arc<CohortResolver>,
    ) -> Arc<dyn VariantMetaAggregator> {
        (self.build)(resolver)
    }
}

fn build_ivw_fe_aggregator(resolver: Arc<CohortResolver>) -> Arc<dyn VariantMetaAggregator> {
    Arc::new(InverseVarianceFE::new(resolver))
}

fn build_ivw_re_dl_aggregator(resolver: Arc<CohortResolver>) -> Arc<dyn VariantMetaAggregator> {
    Arc::new(InverseVarianceReDl::new(resolver))
}

pub const IVW_FE_METHOD_DESCRIPTOR: MetaMethodDescriptor = MetaMethodDescriptor {
    method_id: "IVW_FE",
    analysis_type: "meta_ivw_fe",
    metadata_file_prefix: "meta_ivw_fe",
    build: build_ivw_fe_aggregator,
};

pub const IVW_RE_DL_METHOD_DESCRIPTOR: MetaMethodDescriptor = MetaMethodDescriptor {
    method_id: "IVW_RE_DL",
    analysis_type: "meta_ivw_re_dl",
    metadata_file_prefix: "meta_ivw_re_dl",
    build: build_ivw_re_dl_aggregator,
};

const ALL_META_METHOD_DESCRIPTORS: &[MetaMethodDescriptor] =
    &[IVW_FE_METHOD_DESCRIPTOR, IVW_RE_DL_METHOD_DESCRIPTOR];

pub fn all_meta_method_descriptors() -> &'static [MetaMethodDescriptor] {
    ALL_META_METHOD_DESCRIPTORS
}

pub fn lookup_meta_method_descriptor(id: &str) -> Option<MetaMethodDescriptor> {
    all_meta_method_descriptors()
        .iter()
        .find(|m| m.method_id == id)
        .copied()
}

/// Pluggable strategy for aggregating per-cohort contributions into one
/// pooled meta-analysis row.
///
/// Implementations are pure value-in / value-out functions; the trait carries
/// no per-call state. Configuration (e.g. thresholds) lives on the implementor.
pub trait VariantMetaAggregator: Send + Sync {
    /// Aggregate `contributions` for `key`. `chrom`/`position` are pre-derived
    /// per-variant invariants so the aggregator never re-parses the variant_id.
    /// Returns `None` when the aggregator declines to emit a row (e.g. all
    /// contributions had unusable SE). Filtering by `n_studies < min_cohorts`
    /// happens upstream; aggregators see only contributions that pass the gate.
    fn aggregate(
        &self,
        key: &VariantKey,
        chrom: Arc<str>,
        position: u32,
        contributions: &[MetaContribution],
    ) -> Option<MetaResult>;
}

/// The fixed effect over the usable studies, with Cochran's Q about it: the
/// one Q both the heterogeneity outputs and the DerSimonian-Laird `tau2` use.
#[derive(Debug, Clone, Copy)]
struct FixedEffectEstimate {
    beta: f64,
    se: f64,
    z: f64,
    n_studies: u16,
    q: f64,
}

#[derive(Debug, Clone, Copy)]
struct RandomEffectsEstimate {
    beta: f64,
    se: f64,
    z: f64,
    n_studies: u16,
}

#[derive(Debug, Clone, Copy, Default)]
struct StudyStat {
    beta: f64,
    se: f64,
    w_fe: f64,
}

/// Filter `contributions` to studies with a usable SE, returning the populated
/// prefix of `buf`. `None` when none are usable. The `MAX_COHORTS` bound is a
/// hard invariant (the pivot dedups per cohort and the builder rejects
/// over-cap runs), so the caller's stack buffer never overflows and the
/// `len < MAX_COHORTS` check is defensive, not a silent truncation.
#[inline]
fn collect_study_stats<'a>(
    contributions: &[MetaContribution],
    buf: &'a mut [StudyStat; MAX_COHORTS],
) -> Option<&'a [StudyStat]> {
    let mut len = 0usize;
    for c in contributions {
        let beta = c.beta as f64;
        let se = c.se as f64;
        if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
            continue;
        }
        let w_fe = 1.0 / (se * se);
        if !w_fe.is_finite() || w_fe <= 0.0 {
            continue;
        }
        if len < MAX_COHORTS {
            buf[len] = StudyStat { beta, se, w_fe };
            len += 1;
        }
    }
    if len == 0 {
        return None;
    }
    Some(&buf[..len])
}

#[inline]
fn compute_fixed_effect(stats: &[StudyStat]) -> Option<FixedEffectEstimate> {
    let mut sum_w = 0.0_f64;
    let mut sum_wb = 0.0_f64;
    for s in stats {
        sum_w += s.w_fe;
        sum_wb += s.w_fe * s.beta;
    }
    if !sum_w.is_finite() || sum_w <= 0.0 {
        return None;
    }
    let beta = sum_wb / sum_w;
    let se = (1.0 / sum_w).sqrt();
    if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
        return None;
    }
    let z = beta / se;
    if !z.is_finite() {
        return None;
    }
    let n_studies = u16::try_from(stats.len()).ok()?;
    let mut q = 0.0_f64;
    for s in stats {
        let diff = s.beta - beta;
        q += s.w_fe * diff * diff;
    }
    Some(FixedEffectEstimate {
        beta,
        se,
        z,
        n_studies,
        q,
    })
}

/// DerSimonian-Laird `c = W - sum(w^2) / W`, evaluated as
/// `sum_i w_i R_i / (w_i + R_i)` with `R_i = sum_{j != i} w_j`.
///
/// `R_i` is the sum of the prefix before and the suffix after `i`, never
/// `W - w_i`, and each term divides by its own `w_i + R_i` rather than `W`:
/// both subtractions cancel when one weight dominates, whereas here every
/// operation is on positive operands and a term's numerator and denominator
/// share the rounding of `R_i`, so the relative error stays `O(k u)` at any
/// weight ratio.
#[inline]
fn dl_c(stats: &[StudyStat]) -> f64 {
    debug_assert!(
        stats.len() <= MAX_COHORTS,
        "zipping with the suffix buffer would drop studies past MAX_COHORTS"
    );
    let mut after = [0.0_f64; MAX_COHORTS];
    let mut suffix = 0.0_f64;
    for (s, slot) in stats.iter().zip(after.iter_mut()).rev() {
        *slot = suffix;
        suffix += s.w_fe;
    }
    let mut before = 0.0_f64;
    let mut c = 0.0_f64;
    for (s, &after) in stats.iter().zip(&after) {
        let rest = before + after;
        c += s.w_fe * rest / (s.w_fe + rest);
        before += s.w_fe;
    }
    c
}

#[inline]
fn compute_dl_tau2(stats: &[StudyStat], fe: FixedEffectEstimate) -> Option<f64> {
    if stats.len() < 2 {
        return Some(0.0);
    }
    let c = dl_c(stats);
    if !fe.q.is_finite() || !c.is_finite() || c <= 0.0 {
        return None;
    }
    let df = (stats.len() - 1) as f64;
    Some(((fe.q - df) / c).max(0.0))
}

#[inline]
fn compute_random_effects_dl(
    stats: &[StudyStat],
    fe: FixedEffectEstimate,
) -> Option<RandomEffectsEstimate> {
    let tau2 = compute_dl_tau2(stats, fe)?;
    let mut sum_w_re = 0.0_f64;
    let mut sum_wb_re = 0.0_f64;
    for s in stats {
        let denom = (s.se * s.se) + tau2;
        if !denom.is_finite() || denom <= 0.0 {
            return None;
        }
        let w = 1.0 / denom;
        if !w.is_finite() || w <= 0.0 {
            return None;
        }
        sum_w_re += w;
        sum_wb_re += w * s.beta;
    }
    if !sum_w_re.is_finite() || sum_w_re <= 0.0 {
        return None;
    }
    let beta = sum_wb_re / sum_w_re;
    let se = (1.0 / sum_w_re).sqrt();
    if !beta.is_finite() || !se.is_finite() || se <= 0.0 {
        return None;
    }
    let z = beta / se;
    if !z.is_finite() {
        return None;
    }
    Some(RandomEffectsEstimate {
        beta,
        se,
        z,
        n_studies: fe.n_studies,
    })
}

#[derive(Debug, Clone, Copy)]
struct HeterogeneityStats {
    q: f64,
    i2: f64,
    status: HeterogeneityStatus,
}

/// Cochran's Q p-value and I² from `q_stat` over `n_studies` pooled studies.
#[inline]
fn compute_heterogeneity(q_stat: f64, n_studies: u16) -> HeterogeneityStats {
    let k = usize::from(n_studies);
    if k < 2 {
        return HeterogeneityStats {
            q: f64::NAN,
            i2: f64::NAN,
            status: HeterogeneityStatus::UndefinedLowK,
        };
    }

    if !q_stat.is_finite() || q_stat < 0.0 {
        return HeterogeneityStats {
            q: f64::NAN,
            i2: f64::NAN,
            status: HeterogeneityStatus::UndefinedInvalidNumeric,
        };
    }

    let df = (k - 1) as f64;
    let i2 = if q_stat > 0.0 {
        ((q_stat - df) / q_stat).clamp(0.0, 1.0) * 100.0
    } else {
        0.0
    };
    let q_p = chi2_sf(q_stat, (k - 1) as u32);

    if !q_p.is_finite() || !i2.is_finite() {
        return HeterogeneityStats {
            q: f64::NAN,
            i2: f64::NAN,
            status: HeterogeneityStatus::UndefinedInvalidNumeric,
        };
    }

    HeterogeneityStats {
        q: q_p,
        i2,
        status: HeterogeneityStatus::Computed,
    }
}

/// One pooled estimate before it is narrowed into a row.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(super) struct StageEstimate {
    pub(super) beta: f64,
    pub(super) se: f64,
    pub(super) z: f64,
    pub(super) p: f64,
}

/// The `f64` values both aggregators narrow into their rows, for oracles that
/// compare against references printed or held at more than `f32` precision.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(super) struct PooledStages {
    pub(super) n_studies: u16,
    pub(super) fe: StageEstimate,
    /// [`compute_dl_tau2`] at the fixed effect; `None` where `c` is not positive.
    pub(super) tau2: Option<f64>,
    /// [`InverseVarianceReDl`]'s estimate; `None` where it emits no row.
    pub(super) re: Option<StageEstimate>,
    pub(super) q_p: f64,
    pub(super) i2: f64,
    pub(super) status: HeterogeneityStatus,
}

#[cfg(test)]
pub(super) fn pooled_stages(contributions: &[MetaContribution]) -> Option<PooledStages> {
    let mut buf = [StudyStat::default(); MAX_COHORTS];
    let stats = collect_study_stats(contributions, &mut buf)?;
    let fe = compute_fixed_effect(stats)?;
    let re = compute_random_effects_dl(stats, fe);
    let het = compute_heterogeneity(fe.q, fe.n_studies);
    let estimate = |beta: f64, se: f64, z: f64| StageEstimate {
        beta,
        se,
        z,
        p: normal_two_sided(z),
    };
    Some(PooledStages {
        n_studies: fe.n_studies,
        fe: estimate(fe.beta, fe.se, fe.z),
        tau2: compute_dl_tau2(stats, fe),
        re: re.map(|re| estimate(re.beta, re.se, re.z)),
        q_p: het.q,
        i2: het.i2,
        status: het.status,
    })
}

/// Fixed-effect inverse-variance-weighted aggregator.
///
/// Carries the cohort registry needed to render the per-cohort `direction`
/// string and the `cohorts_included` summary in the output row. The cohort
/// registry's order defines positional semantics: `direction[i]` reflects the
/// sign of the contribution from cohort `i` (or `?` if absent).
///
/// Cohort identity is held as `Arc<CohortResolver>` rather than a private
/// `Vec<String>` so the aggregator and the observer share a single source of
/// truth; updates to one are visible to the other without copying.
pub struct InverseVarianceFE {
    shared: AggregationShared,
}

impl InverseVarianceFE {
    pub fn new(resolver: Arc<CohortResolver>) -> Self {
        Self {
            shared: AggregationShared::new(resolver),
        }
    }
}

impl VariantMetaAggregator for InverseVarianceFE {
    fn aggregate(
        &self,
        key: &VariantKey,
        chrom: Arc<str>,
        position: u32,
        contributions: &[MetaContribution],
    ) -> Option<MetaResult> {
        let mut buf = [StudyStat::default(); MAX_COHORTS];
        let fe = compute_fixed_effect(collect_study_stats(contributions, &mut buf)?)?;
        self.shared.build_result(
            key,
            chrom,
            position,
            contributions,
            IVW_FE_METHOD_DESCRIPTOR.method_id,
            fe.beta,
            fe.se,
            fe.z,
            fe.n_studies,
            compute_heterogeneity(fe.q, fe.n_studies),
        )
    }
}

pub struct InverseVarianceReDl {
    shared: AggregationShared,
}

impl InverseVarianceReDl {
    pub fn new(resolver: Arc<CohortResolver>) -> Self {
        Self {
            shared: AggregationShared::new(resolver),
        }
    }
}

impl VariantMetaAggregator for InverseVarianceReDl {
    fn aggregate(
        &self,
        key: &VariantKey,
        chrom: Arc<str>,
        position: u32,
        contributions: &[MetaContribution],
    ) -> Option<MetaResult> {
        let mut buf = [StudyStat::default(); MAX_COHORTS];
        let stats = collect_study_stats(contributions, &mut buf)?;
        let fe = compute_fixed_effect(stats)?;
        let re = compute_random_effects_dl(stats, fe)?;
        self.shared.build_result(
            key,
            chrom,
            position,
            contributions,
            IVW_RE_DL_METHOD_DESCRIPTOR.method_id,
            re.beta,
            re.se,
            re.z,
            re.n_studies,
            compute_heterogeneity(fe.q, fe.n_studies),
        )
    }
}

struct AggregationShared {
    resolver: Arc<CohortResolver>,
}

impl AggregationShared {
    fn new(resolver: Arc<CohortResolver>) -> Self {
        Self { resolver }
    }

    fn build_result(
        &self,
        key: &VariantKey,
        chrom: Arc<str>,
        position: u32,
        contributions: &[MetaContribution],
        method_id: &'static str,
        beta: f64,
        se: f64,
        z: f64,
        n_studies: u16,
        heterogeneity: HeterogeneityStats,
    ) -> Option<MetaResult> {
        // Guards the MIN sentinels below from leaking `u32::MAX` if a future
        // refactor ever reaches here with an empty slice.
        if contributions.is_empty() {
            return None;
        }

        let mut n_samples_total: u32 = 0;
        let mut n_cases_total: u32 = 0;
        let mut n_controls_total: u32 = 0;
        let mut n_alt_total: u32 = 0;
        let mut n_ref_total: u32 = 0;
        let mut meta_mcc: u32 = u32::MAX;
        let mut meta_mac: u32 = u32::MAX;
        for c in contributions {
            n_samples_total = n_samples_total.saturating_add(c.n_samples);
            n_cases_total = n_cases_total.saturating_add(c.n_cases);
            n_controls_total = n_controls_total.saturating_add(c.n_controls);
            n_alt_total = n_alt_total.saturating_add(c.n_alt_alleles);
            n_ref_total = n_ref_total.saturating_add(c.n_ref_alleles);
            meta_mcc = meta_mcc.min(c.min_cell_count);
            meta_mac = meta_mac.min(c.n_alt_alleles.min(c.n_ref_alleles));
        }

        let (regression_types, distinct_test_types) = Self::render_regression_types(contributions);
        let consistent_test_type = distinct_test_types == 1;

        Some(MetaResult {
            variant_id: Arc::clone(&key.variant_id),
            phenotype_id: key.phenotype_id.clone(),
            chrom,
            position,
            meta_method: method_id,
            meta_beta: beta as f32,
            meta_se: se as f32,
            meta_z: z as f32,
            meta_p_value: normal_two_sided(z),
            meta_q: heterogeneity.q,
            meta_i2: heterogeneity.i2,
            n_studies,
            heterogeneity_status: heterogeneity.status,
            direction: self.render_direction(contributions),
            cohorts_included: self.render_cohorts_included(contributions),
            regression_types,
            consistent_test_type,
            meta_mcc,
            meta_mac,
            n_samples_total,
            n_cases_total,
            n_controls_total,
            n_alt_alleles_total: n_alt_total,
            n_ref_alleles_total: n_ref_total,
        })
    }

    fn render_direction(&self, contributions: &[MetaContribution]) -> String {
        let names = self.resolver.cohorts();
        // Cohort count is bounded by MAX_COHORTS, so a fixed stack buffer
        // avoids a heap allocation for the scratch; only the returned String
        // allocates. Slicing to `names.len()` reproduces the prior output byte
        // for byte.
        let n = names.len().min(MAX_COHORTS);
        let mut buf = [b'?'; MAX_COHORTS];
        for c in contributions {
            let i = c.cohort_idx as usize;
            if i < n {
                buf[i] = if c.beta >= 0.0 { b'+' } else { b'-' };
            }
        }
        String::from_utf8(buf[..n].to_vec()).expect("direction bytes are ASCII")
    }

    fn render_cohorts_included(&self, contributions: &[MetaContribution]) -> String {
        let names = self.resolver.cohorts();
        // Collect cohort indices into a fixed stack scratch (bounded by
        // MAX_COHORTS), sort/dedup in place, then join the names directly into
        // the result. Avoids the intermediate `Vec<u16>` and `Vec<&str>`.
        let mut idxs = [0u16; MAX_COHORTS];
        let mut len = 0usize;
        for c in contributions {
            if len < MAX_COHORTS {
                idxs[len] = c.cohort_idx;
                len += 1;
            }
        }
        let idxs = &mut idxs[..len];
        idxs.sort_unstable();
        let mut out = String::new();
        let mut last: Option<u16> = None;
        for &i in idxs.iter() {
            if last == Some(i) {
                continue;
            }
            last = Some(i);
            if let Some(name) = names.get(i as usize) {
                if !out.is_empty() {
                    out.push(',');
                }
                out.push_str(name);
            }
        }
        out
    }

    /// Render the distinct, sorted regression-type labels observed across
    /// `contributions` as a comma-joined string, returning the label list
    /// paired with the distinct-type count. Both the `regression_types` output
    /// column and the `consistent_test_type` flag derive from this single
    /// distinct set, so they cannot drift apart.
    fn render_regression_types(contributions: &[MetaContribution]) -> (String, usize) {
        // Fixed stack scratch bounded by MAX_COHORTS; sort/dedup in place.
        let mut names = [""; MAX_COHORTS];
        let mut len = 0usize;
        for c in contributions {
            if len < MAX_COHORTS {
                names[len] = c.regression_type.label();
                len += 1;
            }
        }
        let names = &mut names[..len];
        names.sort_unstable();
        let mut out = String::new();
        let mut distinct = 0usize;
        let mut last: Option<&str> = None;
        for &name in names.iter() {
            if last == Some(name) {
                continue;
            }
            last = Some(name);
            distinct += 1;
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(name);
        }
        (out, distinct)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::RegressionType;

    fn make(beta: f32, se: f32, cohort_idx: u16) -> MetaContribution {
        MetaContribution {
            cohort_idx,
            beta,
            se,
            n_samples: 1000,
            n_cases: 100,
            n_controls: 900,
            n_alt_alleles: 500,
            n_ref_alleles: 1500,
            regression_type: RegressionType::ScoreTest,
            min_cell_count: 50,
        }
    }

    /// Build a contribution with an explicit regression type, minor-allele
    /// counts, and smallest-cell count for the mcc/mac/consistency tests.
    fn make_typed(
        beta: f32,
        se: f32,
        cohort_idx: u16,
        regression_type: RegressionType,
        n_alt_alleles: u32,
        n_ref_alleles: u32,
        min_cell_count: u32,
    ) -> MetaContribution {
        MetaContribution {
            cohort_idx,
            beta,
            se,
            n_samples: 1000,
            n_cases: 100,
            n_controls: 900,
            n_alt_alleles,
            n_ref_alleles,
            regression_type,
            min_cell_count,
        }
    }

    fn cohorts(names: &[&str]) -> Arc<CohortResolver> {
        Arc::new(CohortResolver::new(
            names.iter().map(|s| s.to_string()).collect(),
        ))
    }

    fn key(variant_id: &str) -> VariantKey {
        VariantKey::new(Arc::from("phe"), Arc::from(variant_id))
    }

    /// The heterogeneity both aggregators write for `contributions`.
    fn heterogeneity(contributions: &[MetaContribution]) -> HeterogeneityStats {
        let s = pooled_stages(contributions).expect("usable");
        HeterogeneityStats {
            q: s.q_p,
            i2: s.i2,
            status: s.status,
        }
    }

    /// Derives chrom/position from `variant_id` the way the production source
    /// does, so tests exercise the same values the pivot would supply.
    fn aggregate_variant(
        agg: &dyn VariantMetaAggregator,
        variant_id: &str,
        contributions: &[MetaContribution],
    ) -> Option<MetaResult> {
        let chrom = empiroar_core::chromosome::from_variant_id(variant_id)
            .map(|c| Arc::<str>::from(c.into_owned()))
            .unwrap_or_else(|| Arc::<str>::from("unknown"));
        let position = empiroar_core::variant_id::extract_position(variant_id).unwrap_or(0);
        agg.aggregate(&key(variant_id), chrom, position, contributions)
    }

    #[test]
    fn fixed_effect_excludes_studies_with_unusable_se() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3", "pop4"]));
        let contributions = [
            make(0.5, 0.1, 0),
            make(99.0, 0.0, 1),
            make(99.0, -1.0, 2),
            make(99.0, f32::NAN, 3),
        ];
        let result = aggregate_variant(&agg, "chr1:1:A:G", &contributions).expect("usable");
        assert_eq!(result.n_studies, 1);
        assert_eq!(result.meta_beta, contributions[0].beta);
    }

    #[test]
    fn aggregator_renders_direction_in_cohort_order() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3", "pop4"]));
        let contribs = vec![
            make(0.1, 0.05, 0),  // +
            make(-0.3, 0.05, 2), // -
        ];
        let r = aggregate_variant(&agg, "chr1:100:A:G", &contribs).unwrap();
        assert_eq!(r.direction, "+?-?");
        assert_eq!(r.cohorts_included, "pop1,pop3");
        assert_eq!(r.n_studies, 2);
    }

    #[test]
    fn aggregator_emits_chrom_and_position_supplied_by_pivot() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1)];
        let r = agg
            .aggregate(
                &key("chr21:12345:T:C"),
                Arc::from("chr21"),
                12345,
                &contribs,
            )
            .unwrap();
        assert_eq!(r.chrom.as_ref(), "chr21");
        assert_eq!(r.position, 12345);
    }

    #[test]
    fn emitted_variant_id_shares_the_interned_key_arc() {
        // Ptr-equality pins that the interned id survives to the output row
        // instead of being reallocated per row.
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1)];
        let k = key("chr1:100:A:G");
        let r = agg
            .aggregate(&k, Arc::from("chr1"), 100, &contribs)
            .unwrap();
        assert!(Arc::ptr_eq(&r.variant_id, &k.variant_id));
    }

    #[test]
    fn aggregator_returns_none_when_pool_unusable() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.1, 0.0, 0), make(0.2, -1.0, 1)];
        assert!(aggregate_variant(&agg, "chr1:1:A:G", &contribs).is_none());
    }

    #[test]
    fn aggregator_sums_sample_counts() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3"]));
        let contribs = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1), make(-0.05, 0.05, 2)];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert_eq!(r.n_samples_total, 3000);
        assert_eq!(r.n_cases_total, 300);
        assert_eq!(r.n_controls_total, 2700);
    }

    #[test]
    fn consistent_test_type_true_for_homogeneous_contributions() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![
            make_typed(0.1, 0.05, 0, RegressionType::ScoreTest, 500, 1500, 50),
            make_typed(0.2, 0.05, 1, RegressionType::ScoreTest, 400, 1600, 40),
        ];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert!(r.consistent_test_type);
        assert_eq!(r.regression_types, "ScoreTest");
    }

    #[test]
    fn consistent_test_type_false_for_mixed_contributions() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![
            make_typed(0.1, 0.05, 0, RegressionType::ScoreTest, 500, 1500, 50),
            make_typed(0.2, 0.05, 1, RegressionType::FirthRegression, 400, 1600, 40),
        ];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert!(!r.consistent_test_type);
        assert_eq!(r.regression_types, "FirthRegression,ScoreTest");
    }

    #[test]
    fn mixed_variant_including_fisher_exact_yields_single_row_with_all_types() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3"]));
        let contribs = vec![
            make_typed(0.1, 0.05, 0, RegressionType::ScoreTest, 500, 1500, 50),
            make_typed(0.2, 0.05, 1, RegressionType::FirthRegression, 400, 1600, 40),
            make_typed(0.3, 0.10, 2, RegressionType::FisherExact, 10, 1990, 3),
        ];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert!(!r.consistent_test_type);
        assert_eq!(r.regression_types, "FirthRegression,FisherExact,ScoreTest");
        assert_eq!(r.n_studies, 3, "all three contributions pool into one row");
    }

    #[test]
    fn meta_mcc_is_min_of_per_cohort_min_cell_counts() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3"]));
        let contribs = vec![
            make_typed(0.1, 0.05, 0, RegressionType::ScoreTest, 500, 1500, 50),
            make_typed(0.2, 0.05, 1, RegressionType::ScoreTest, 400, 1600, 7),
            make_typed(0.3, 0.05, 2, RegressionType::ScoreTest, 300, 1700, 30),
        ];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert_eq!(r.meta_mcc, 7);
    }

    #[test]
    fn meta_mac_is_min_of_per_cohort_minor_allele_counts() {
        // Per-cohort MAC = min(n_alt, n_ref): 500, 400, 200. Meta MAC = 200.
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2", "pop3"]));
        let contribs = vec![
            make_typed(0.1, 0.05, 0, RegressionType::ScoreTest, 500, 1500, 50),
            make_typed(0.2, 0.05, 1, RegressionType::ScoreTest, 400, 1600, 40),
            make_typed(0.3, 0.05, 2, RegressionType::ScoreTest, 1800, 200, 30),
        ];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert_eq!(r.meta_mac, 200);
    }

    #[test]
    fn aggregator_sets_meta_method_to_ivw_fe() {
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1)];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert_eq!(r.meta_method, IVW_FE_METHOD_DESCRIPTOR.method_id);
    }

    #[test]
    fn random_effects_aggregator_sets_meta_method_to_ivw_re_dl() {
        let agg = InverseVarianceReDl::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1)];
        let r = aggregate_variant(&agg, "chr1:1:A:G", &contribs).unwrap();
        assert_eq!(r.meta_method, IVW_RE_DL_METHOD_DESCRIPTOR.method_id);
    }

    /// `|x - num/den| / (num/den)`, with the difference taken exactly.
    fn rel_error_to_rational(x: f64, num: u128, den: u128) -> f64 {
        assert!(x.is_normal() && x > 0.0);
        let bits = x.to_bits();
        let mantissa = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1075;
        let (lhs, rhs) = if exp >= 0 {
            ((mantissa * den) << exp, num)
        } else {
            (mantissa * den, num << -exp)
        };
        lhs.abs_diff(rhs) as f64 / rhs as f64
    }

    #[test]
    fn dl_c_matches_the_exact_rational_when_one_weight_dominates() {
        use crate::meta::precision_bounds::dl_c_rel_bound;

        let weights: [u64; 5] = [7_140_611_199_457_437, 9, 1, 8, 22];
        let stats: Vec<StudyStat> = weights
            .iter()
            .map(|&w| StudyStat {
                beta: 0.0,
                se: (1.0 / w as f64).sqrt(),
                w_fe: w as f64,
            })
            .collect();
        let sum_w: u128 = weights.iter().map(|&w| u128::from(w)).sum();
        let num: u128 = weights
            .iter()
            .map(|&w| u128::from(w) * (sum_w - u128::from(w)))
            .sum();

        let rel = rel_error_to_rational(dl_c(&stats), num, sum_w);
        assert!(
            rel <= dl_c_rel_bound(weights.len()),
            "c relative error {rel:e} exceeds {:e}",
            dl_c_rel_bound(weights.len())
        );

        let w_sum: f64 = stats.iter().map(|s| s.w_fe).sum();
        let w_sq: f64 = stats.iter().map(|s| s.w_fe * s.w_fe).sum();
        let textbook = rel_error_to_rational(w_sum - w_sq / w_sum, num, sum_w);
        assert!(
            textbook > 1e-6,
            "W - sum(w^2)/W must cancel on this input (relative error {textbook:e})"
        );
    }

    #[test]
    fn random_effects_row_survives_a_2_pow_60_weight_ratio() {
        // Weights 2^60 and 1: `W - sum(w^2)/W` rounds to 0 and dropped the row.
        let contribs = vec![make(0.25, 2f32.powi(-30), 0), make(0.25, 1.0, 1)];
        let stages = pooled_stages(&contribs).expect("fixed effect");
        assert_eq!(stages.tau2, Some(0.0));

        let names = ["pop1", "pop2"];
        let fe = aggregate_variant(
            &InverseVarianceFE::new(cohorts(&names)),
            "chr1:1:A:G",
            &contribs,
        )
        .expect("fixed-effect row");
        let re = aggregate_variant(
            &InverseVarianceReDl::new(cohorts(&names)),
            "chr1:1:A:G",
            &contribs,
        )
        .expect("random-effects row at tau2 = 0");
        assert_eq!(re.meta_beta.to_bits(), fe.meta_beta.to_bits());
        assert_eq!(re.meta_se.to_bits(), fe.meta_se.to_bits());
        assert_eq!(re.meta_z.to_bits(), fe.meta_z.to_bits());
        assert_eq!(re.meta_p_value.to_bits(), fe.meta_p_value.to_bits());
        assert_eq!(re.n_studies, 2);
    }

    #[test]
    fn lookup_meta_method_descriptor_finds_re_method() {
        let method = lookup_meta_method_descriptor("IVW_RE_DL").expect("method exists");
        assert_eq!(method.method_id, IVW_RE_DL_METHOD_DESCRIPTOR.method_id);
    }

    #[test]
    fn heterogeneity_marks_low_k_as_undefined() {
        let c = vec![make(0.5, 0.1, 0)];
        let h = heterogeneity(&c);
        assert_eq!(h.status, HeterogeneityStatus::UndefinedLowK);
        assert!(h.q.is_nan());
        assert!(h.i2.is_nan());
    }

    #[test]
    fn heterogeneity_matches_hand_computed_two_study_case() {
        let c = vec![make(0.10, 0.10, 0), make(0.30, 0.10, 1)];
        let h = heterogeneity(&c);
        // q_stat = 2.0 at df=1 -> p = erfc(sqrt(1)) ~= 0.157299.
        assert_eq!(h.status, HeterogeneityStatus::Computed);
        let expected_q = chi2_sf(2.0, 1);
        assert!((h.q - expected_q).abs() < 5e-6);
        assert!((h.i2 - 50.0).abs() < 5e-5);
    }

    #[test]
    fn heterogeneity_clips_i2_to_zero_when_q_not_above_df() {
        let c = vec![make(0.4, 0.2, 0), make(0.4, 0.2, 1), make(0.4, 0.2, 2)];
        let h = heterogeneity(&c);
        assert_eq!(h.status, HeterogeneityStatus::Computed);
        assert_eq!(h.i2, 0.0);
        assert!(h.q <= 1.0 && h.q >= 0.0);
    }

    #[test]
    fn heterogeneity_outputs_are_finite_under_extreme_but_valid_inputs() {
        let c = vec![
            make(5.0e6, 1.0e-2, 0),
            make(-5.0e6, 1.0e-2, 1),
            make(2.5e6, 2.0e-2, 2),
        ];
        let h = heterogeneity(&c);
        assert_eq!(h.status, HeterogeneityStatus::Computed);
        assert!(h.q.is_finite());
        assert!(h.i2.is_finite());
        assert!((0.0..=100.0).contains(&h.i2));
    }

    #[test]
    fn heterogeneity_marks_invalid_numeric_when_q_is_nonfinite() {
        for q in [f64::NAN, f64::INFINITY, -1.0] {
            let h = compute_heterogeneity(q, 3);
            assert_eq!(h.status, HeterogeneityStatus::UndefinedInvalidNumeric);
            assert!(h.q.is_nan());
            assert!(h.i2.is_nan());
        }
    }

    #[test]
    fn heterogeneity_is_over_the_pooled_studies_only() {
        let usable = [make(0.1, 0.1, 0), make(0.3, 0.1, 1), make(-0.2, 0.4, 2)];
        let unusable = [
            make(5.0, 0.0, 3),
            make(5.0, f32::NAN, 4),
            make(5.0, -0.1, 5),
            make(f32::NAN, 0.1, 6),
            make(5.0, f32::INFINITY, 7),
        ];
        let expected = heterogeneity(&usable);
        assert_eq!(expected.status, HeterogeneityStatus::Computed);

        let mixed: Vec<MetaContribution> = usable.iter().chain(&unusable).cloned().collect();
        let names = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
        for agg in [
            &InverseVarianceFE::new(cohorts(&names)) as &dyn VariantMetaAggregator,
            &InverseVarianceReDl::new(cohorts(&names)),
        ] {
            let r = aggregate_variant(agg, "chr1:1:A:G", &mixed).expect("row");
            assert_eq!(r.n_studies, 3);
            assert_eq!(r.heterogeneity_status, HeterogeneityStatus::Computed);
            assert_eq!(r.meta_q.to_bits(), expected.q.to_bits());
            assert_eq!(r.meta_i2.to_bits(), expected.i2.to_bits());
        }

        // One usable study is one pooled study: heterogeneity is undefined
        // for low k, not invalid because of the unusable rows beside it.
        let one: Vec<MetaContribution> = usable[..1].iter().chain(&unusable).cloned().collect();
        let r = aggregate_variant(&InverseVarianceFE::new(cohorts(&names)), "chr1:1:A:G", &one)
            .expect("row");
        assert_eq!(r.n_studies, 1);
        assert_eq!(r.heterogeneity_status, HeterogeneityStatus::UndefinedLowK);
    }

    #[test]
    fn heterogeneity_q_stat_stays_finite_at_the_f32_input_extreme() {
        // The `q_stat` non-finite guard in `compute_heterogeneity` is
        // defensive: it can only trip if `sum(w_i * diff_i^2)` overflows to
        // +inf. This test proves that guard cannot fire for any contribution
        // set the pivot admits, pinning the invariant that keeps it dead.
        //
        // Worst case for `w = 1/se^2` is the smallest positive subnormal f32
        // SE; worst case for `diff^2` is a maximal spread of f32 betas. Even
        // at MAX_COHORTS studies, each term is ~2.4e167 and the sum is
        // ~1.5e169 -- finite (f64::MAX ~= 1.8e308). If a future change ever
        // widens the beta/SE domain (e.g. to f64) or raises MAX_COHORTS enough
        // to overflow, this test flips from `Computed` to
        // `UndefinedInvalidNumeric` and surfaces the regression here rather
        // than as silent NaN heterogeneity in production output.
        let tiny_se = f32::from_bits(1); // smallest positive subnormal f32
        let mut contribs = Vec::with_capacity(MAX_COHORTS);
        for i in 0..MAX_COHORTS {
            // Alternate the sign of a near-max beta to maximize `diff` from
            // the pooled estimate without producing a non-finite beta.
            let beta = if i % 2 == 0 { f32::MAX } else { -f32::MAX };
            contribs.push(make(beta, tiny_se, i as u16));
        }
        // The pooled beta is finite (pooling upcasts to f64 and normalizes by
        // sum_w); heterogeneity is computed against it.
        let stages = pooled_stages(&contribs).expect("usable at the f32 extreme");
        assert_eq!(stages.n_studies as usize, MAX_COHORTS);
        assert!(stages.fe.beta.is_finite());

        let h = heterogeneity(&contribs);
        assert_eq!(
            h.status,
            HeterogeneityStatus::Computed,
            "q_stat must stay finite for any pivot-admitted f32 contribution set"
        );
        assert!(h.q.is_finite());
        assert!(h.i2.is_finite());
        assert!((0.0..=100.0).contains(&h.i2));
    }

    #[test]
    fn zero_beta_renders_plus_in_direction_and_yields_p_one() {
        // Pins the existing `>= 0.0` direction-encoding convention. A
        // contribution with beta == 0.0 must render as `+`, the pooled
        // beta must be exactly 0.0, and the two-sided p-value must be
        // 1.0. A future change that flips to `> 0.0` would silently
        // shift user-visible output and is caught here.
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let contribs = vec![make(0.0, 0.05, 0), make(0.0, 0.05, 1)];
        let r = aggregate_variant(&agg, "chr1:100:A:G", &contribs).unwrap();
        assert_eq!(r.direction, "++");
        assert_eq!(r.meta_beta, 0.0);
        assert_eq!(r.meta_z, 0.0);
        assert!((r.meta_p_value - 1.0).abs() < 1e-12);
    }

    /// SPA has no meta of its own. The aggregator pools the headline beta the
    /// SPA success arm already wrote (`sgn(U) * sqrt(chi_square) * SE`) with
    /// weights `1/se^2` that do not depend on beta.
    ///
    /// `meta_p` is `normal_two_sided(meta_z)`, which is `erfc(|z|/sqrt(2))`
    /// clamped to `[P_FLOOR, 1]`. Comparing that p to a planted SPA p at
    /// absolute 1e-6 is the wrong check below ~1e-4: a 1e-12 tail and a
    /// moderate 0.01 tail are both checked as relative error on `-log10(p)`,
    /// with an absolute floor of `1e-6` so a near-1 p does not false-fail.
    /// `1e-6` relative on the log10 scale is far tighter than a 1e-6 absolute
    /// gap on p itself once p is small.
    fn spa_headline_log10_p_close(meta_p: f64, spa_p: f64) {
        let floor = 1e-6_f64;
        let meta_log = (-meta_p.log10()).max(floor);
        let spa_log = (-spa_p.log10()).max(floor);
        let rel = (meta_log - spa_log).abs() / spa_log.max(1.0);
        assert!(
            rel <= 1e-6,
            "relative -log10 distance {rel} (meta_p={meta_p}, spa_p={spa_p})"
        );
    }

    fn spa_association(
        sample_set: &str,
        score_u: f64,
        se: f32,
        chi_square: f64,
        spa_p: f64,
    ) -> crate::entities::AssociationResult {
        use crate::entities::{
            AssociationResult, BinaryContingencyTable, ResultStatus, VariantPhenotypePair,
        };
        use crate::headline_effect::spa_headline_beta;

        let beta = spa_headline_beta(score_u, chi_square, f64::from(se));
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:100:A:G".to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from(sample_set),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value: spa_p,
            score_p_value: Some(0.2),
            firth_p_value: None,
            spa_p_value: Some(spa_p),
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.01),
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: Some(beta),
            standard_error: Some(se),
            chi_square: Some(chi_square),
            score_statistic: Some(score_u),
            score_variance: None,
            regression_type: RegressionType::SPA,
            table: BinaryContingencyTable {
                n_alt_cases: 20,
                n_alt_controls: 30,
                n_ref_cases: 80,
                n_ref_controls: 70,
                n: 200,
                n_cases: 100,
                n_controls: 100,
                n_alt_alleles: 50,
                n_ref_alleles: 150,
                min_cell_count: 20,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: Some(std::sync::Arc::new(
                empiroar_core::variant_alleles::VariantAlleles::new(
                    std::sync::Arc::from("A"),
                    std::sync::Arc::from("G"),
                ),
            )),
        }
    }

    fn contribution_from_association(
        rec: &crate::entities::AssociationResult,
        cohort_idx: u16,
    ) -> MetaContribution {
        use crate::meta::contribution::MetaContribution;
        use crate::meta::input_row::MetaInputRow;
        MetaContribution::from_input_row(&MetaInputRow::from_association(rec), cohort_idx)
            .expect("SPA row is poolable")
    }

    #[test]
    fn spa_headline_single_study_meta_matches_normal_tail() {
        use crate::stats::normal_two_sided;

        // Plant chi_square, then the SPA p the row claims is the same clamped
        // normal tail the aggregator emits. |z| = 7 is about 2.6e-12 (tiny);
        // |z| = 2.575829 is about 0.01 (moderate). Both scales are required:
        // an absolute 1e-6 check on p is meaningless on the tiny tail.
        let planted = [
            (49.0_f64, 4.0_f32, 1.5_f64),
            (2.575829_f64.powi(2), 0.15_f32, -2.0_f64),
        ];
        let agg = InverseVarianceFE::new(cohorts(&["pop1"]));
        for (chi_square, se, score_u) in planted {
            let spa_p = normal_two_sided(chi_square.sqrt());
            let rec = spa_association("pop1", score_u, se, chi_square, spa_p);
            // A leftover score beta must fail the z check. The planted SPA p
            // stays the normal tail of chi-square, so it does not move with beta.
            let mut uncorrected = rec.clone();
            uncorrected.beta = Some((0.05_f64 * f64::from(se)) as f32);
            let uncorrected_z = {
                let contrib = contribution_from_association(&uncorrected, 0);
                let result =
                    aggregate_variant(&agg, "chr1:100:A:G", &[contrib]).expect("one study");
                f64::from(result.meta_beta) / f64::from(result.meta_se)
            };
            assert!(
                (uncorrected_z.abs() - chi_square.sqrt()).abs() > 0.5,
                "score-scale beta must not match sqrt(chi_square)"
            );
            let contrib = contribution_from_association(&rec, 0);
            assert_eq!(contrib.regression_type, RegressionType::SPA);
            // Meta does not read spa_p_value; the comparison below is the
            // test's, against the p planted on the row.
            assert!(rec.spa_p_value.is_some());
            let result = aggregate_variant(&agg, "chr1:100:A:G", &[contrib]).expect("one study");
            assert_eq!(result.n_studies, 1);
            let expected_z = chi_square.sqrt().copysign(score_u);
            assert!(
                (f64::from(result.meta_z) - expected_z).abs() / expected_z.abs().max(1.0) < 1e-5,
                "meta_z {} vs sqrt(chi_square) {}",
                result.meta_z,
                expected_z
            );
            // `meta_z` is stored as f32. Compare p against the f64 z the
            // aggregator passed to `normal_two_sided`, recovered as
            // `meta_beta / meta_se` before that narrowing.
            let z_f64 = f64::from(result.meta_beta) / f64::from(result.meta_se);
            let from_z = normal_two_sided(z_f64);
            assert!(
                (result.meta_p_value - from_z).abs() <= (from_z.abs() * 1e-9).max(1e-15),
                "aggregator p {} must track normal_two_sided({}) = {}",
                result.meta_p_value,
                z_f64,
                from_z
            );
            spa_headline_log10_p_close(result.meta_p_value, spa_p);
        }
    }

    #[test]
    fn spa_headline_two_study_meta_is_ivw_of_spa_betas() {
        // Distinct SEs so a beta-dependent weight would not match 1/se^2.
        let se1 = 0.20_f32;
        let se2 = 0.50_f32;
        let chi1 = 9.0_f64;
        let chi2 = 1.44_f64;
        let rec1 = spa_association(
            "pop1",
            1.0,
            se1,
            chi1,
            crate::stats::normal_two_sided(chi1.sqrt()),
        );
        let rec2 = spa_association(
            "pop2",
            -3.0,
            se2,
            chi2,
            crate::stats::normal_two_sided(chi2.sqrt()),
        );
        let c1 = contribution_from_association(&rec1, 0);
        let c2 = contribution_from_association(&rec2, 1);
        let beta1 = f64::from(c1.beta);
        let beta2 = f64::from(c2.beta);
        let w1 = 1.0 / (f64::from(se1) * f64::from(se1));
        let w2 = 1.0 / (f64::from(se2) * f64::from(se2));
        let expected_beta = (w1 * beta1 + w2 * beta2) / (w1 + w2);
        let expected_se = (1.0 / (w1 + w2)).sqrt();

        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let result = aggregate_variant(&agg, "chr1:100:A:G", &[c1, c2]).expect("two studies");
        assert_eq!(result.n_studies, 2);
        assert_eq!(result.regression_types, "SPA");
        assert!(result.consistent_test_type);
        assert!(
            (f64::from(result.meta_beta) - expected_beta).abs() < 1e-5,
            "meta_beta {} != IVW {}",
            result.meta_beta,
            expected_beta
        );
        assert!(
            (f64::from(result.meta_se) - expected_se).abs() < 1e-5,
            "meta_se {} != 1/sqrt(w1+w2) {}",
            result.meta_se,
            expected_se
        );
    }

    #[test]
    fn spa_headline_failure_row_pools_as_score_beta() {
        use crate::entities::GwasErrorKind;
        use crate::meta::contribution::MetaContribution;
        use crate::meta::input_row::MetaInputRow;

        // Meta does not special-case SpaCorrectionFailed. A finite headline
        // pools; a non-finite one is NullHeadline. This row is a replay of a
        // finite headline, which GWAS emits when the failed SPA score p is
        // at or above `--spa-pthresh`. A null headline is not this row.
        let mut failed = spa_association("pop1", 1.0, 0.25, 4.0, 0.05);
        let score_beta = 0.11_f32;
        failed.regression_type = RegressionType::ScoreTest;
        failed.error_kind = Some(GwasErrorKind::SpaCorrectionFailed);
        failed.beta = Some(score_beta);
        failed.score_beta = Some(score_beta);
        failed.spa_p_value = None;
        failed.p_value = 0.05;
        let other = spa_association("pop2", -1.0, 0.40, 2.25, 0.13);
        let other = {
            let mut row = other;
            row.regression_type = RegressionType::ScoreTest;
            row.beta = Some(-0.07);
            row.score_beta = Some(-0.07);
            row.spa_p_value = None;
            row.p_value = 0.2;
            row
        };

        let row1 = MetaInputRow::from_association(&failed);
        assert!(
            !GwasErrorKind::SpaCorrectionFailed.describes_terminal_test(&row1.regression_type),
            "a finite SPA-failure headline stays poolable"
        );
        let c1 = MetaContribution::from_input_row(&row1, 0).expect("failure row pools");
        let c2 = contribution_from_association(&other, 1);
        assert_eq!(c1.regression_type, RegressionType::ScoreTest);
        assert_eq!(c1.beta, score_beta);

        let w1 = 1.0 / (f64::from(c1.se) * f64::from(c1.se));
        let w2 = 1.0 / (f64::from(c2.se) * f64::from(c2.se));
        let expected_beta = (w1 * f64::from(c1.beta) + w2 * f64::from(c2.beta)) / (w1 + w2);
        let agg = InverseVarianceFE::new(cohorts(&["pop1", "pop2"]));
        let result = aggregate_variant(&agg, "chr1:100:A:G", &[c1, c2]).expect("pooled");
        assert_eq!(result.n_studies, 2);
        assert!(
            (f64::from(result.meta_beta) - expected_beta).abs() < 1e-5,
            "pooled beta {} != IVW of score betas {}",
            result.meta_beta,
            expected_beta
        );
        assert!(
            result.regression_types.contains("ScoreTest"),
            "failure row must not be dropped: {}",
            result.regression_types
        );
    }

    #[test]
    fn all_method_descriptors_satisfy_identity_contract() {
        let methods = all_meta_method_descriptors();
        assert!(
            !methods.is_empty(),
            "at least one method descriptor is required"
        );
        let mut seen_method_ids = std::collections::BTreeSet::new();
        let mut seen_analysis_types = std::collections::BTreeSet::new();
        let mut seen_prefixes = std::collections::BTreeSet::new();
        for method in methods {
            assert!(
                !method.method_id.trim().is_empty(),
                "method id must be non-empty"
            );
            assert!(
                !method.analysis_type.trim().is_empty(),
                "analysis_type must be non-empty"
            );
            assert!(
                !method.metadata_file_prefix.trim().is_empty(),
                "metadata_file_prefix must be non-empty"
            );
            assert_eq!(
                method.analysis_type, method.metadata_file_prefix,
                "analysis_type and metadata_file_prefix must stay aligned"
            );
            let kind = method.run_kind();
            assert_eq!(kind.analysis_type(), method.analysis_type);
            assert_eq!(
                kind.file_name("run-1"),
                format!("{}__run-1.jsonl", method.metadata_file_prefix)
            );
            assert!(
                seen_method_ids.insert(method.method_id),
                "duplicate method id: {}",
                method.method_id
            );
            assert!(
                seen_analysis_types.insert(method.analysis_type),
                "duplicate analysis_type: {}",
                method.analysis_type
            );
            assert!(
                seen_prefixes.insert(method.metadata_file_prefix),
                "duplicate metadata_file_prefix: {}",
                method.metadata_file_prefix
            );
        }
    }

    /// Every registered method must build an aggregator via its descriptor and
    /// emit a result whose `meta_method` echoes the descriptor id. Migrated
    /// from the former `tests/meta.rs` integration test so it can exercise the
    /// crate-private `build_aggregator` constructor and `MetaContribution`
    /// directly instead of forcing them onto the public API.
    #[test]
    fn all_registered_methods_build_and_emit_via_descriptor() {
        for method in all_meta_method_descriptors() {
            let resolver = cohorts(&["pop1", "pop2"]);
            let aggregator = method.build_aggregator(resolver);
            let contributions = vec![make(0.1, 0.05, 0), make(0.2, 0.05, 1)];
            let result = aggregator
                .aggregate(&key("chr1:100:A:G"), Arc::from("chr1"), 100, &contributions)
                .expect("descriptor aggregator must emit a result for valid contributions");
            assert_eq!(result.meta_method, method.method_id);
        }
    }
}

// Tier 1 condition-scaled forward-error gates against the 50-digit reference.
// A child of this module so it can run the private `f64` stages without
// widening them.
#[cfg(test)]
#[path = "mp_reference_tests.rs"]
mod mp_reference_tests;
