//! Sample-set-scoped variant QC filtering for the GWAS streaming runner.
//!
//! Filters MAC/MAF/missingness via roaring bitmap intersections on the
//! variant's `(hets, encoded_homs, missings)` bitmaps and the sample set's
//! `samples` bitmap, then arithmetic on the resulting counts. HWE is
//! intentionally out of scope; only metrics derivable from bitmap cardinality
//! and basic arithmetic on `(n_het, n_hom_alt, n_missing, n_not_missing)`
//! enter the hot path.
//!
//! Tier-C rows use orientation-aware bitmap counts without scratch. Tier-A
//! minor-encoded storage decodes through [`minor_allele_counts_for_sample_set`]
//! using one reusable scratch genotype per batch.

use std::collections::{HashMap, HashSet};

use empiroar_identity::variant_utils::Allowlist;

use croaring::Bitmap;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    minor_allele_counts_for_sample_set, orientation_aware_counts, DatasetGenotypeCoding,
};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_qc_thresholds::{GenotypeClassCounts, QcRejection};

/// Dataset-level genotype storage contract for MAC/MAF on raw block bitmaps.
///
/// `complement_universe` is the sample set a flipped Tier-A row may paint.
/// `None` complements `0..master_n_samples`. A scoped GWAS decode passes the
/// sample-set union the decoder materialized, which must cover `sample_set`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantQcGenotypeContext<'a> {
    pub coding: DatasetGenotypeCoding,
    pub master_n_samples: u32,
    pub complement_universe: Option<&'a Bitmap>,
}

impl<'a> VariantQcGenotypeContext<'a> {
    #[inline]
    pub fn new(coding: DatasetGenotypeCoding, master_n_samples: u32) -> Self {
        Self {
            coding,
            master_n_samples,
            complement_universe: None,
        }
    }

    #[inline]
    pub fn with_complement_universe(mut self, universe: &'a Bitmap) -> Self {
        self.complement_universe = Some(universe);
        self
    }

    #[inline]
    pub fn standard(master_n_samples: u32) -> Self {
        Self::new(DatasetGenotypeCoding::STANDARD, master_n_samples)
    }
}

#[inline]
fn alt_centric_allele_counts(
    genotype: &ETXRoaringGenotype,
    sample_set: &SampleSet,
    ctx: VariantQcGenotypeContext,
    scratch: &mut ETXRoaringGenotype,
) -> (u32, u32) {
    let (n_het, n_hom_alt, _) = match ctx.complement_universe {
        // A scoped decode left indices outside the universe absent. Both a
        // flipped Tier-A row and a reference-swapped row complement that
        // universe; counting the stored slot against the master range would
        // treat every undecoded index as hom-alt.
        Some(universe) => {
            empiroar_core::genotype_orientation::minor_allele_counts_for_sample_set_within(
                genotype,
                &sample_set.samples,
                genotype.encoded_allele_is_alt(),
                ctx.coding.minor_allele_encoded(),
                universe,
                scratch,
            )
        }
        None if ctx.coding.minor_allele_encoded() => minor_allele_counts_for_sample_set(
            genotype,
            &sample_set.samples,
            genotype.encoded_allele_is_alt(),
            true,
            ctx.master_n_samples,
            scratch,
        ),
        None => orientation_aware_counts(
            genotype,
            &sample_set.samples,
            genotype.encoded_allele_is_alt(),
        ),
    };
    (n_het as u32, n_hom_alt as u32)
}

/// Resolved per-sample-set variant QC policy.
///
/// Owned by [`SampleSetVariantQcFilter`]. Built by the CLI handler from the
/// merged sample-set configs so the runner sees a single source of truth.
#[derive(Debug, Clone)]
pub struct SampleSetVariantQcPolicy {
    pub sample_set_id: String,
    pub thresholds: SampleSetVariantQcConfig,
    /// Shared id set. [`Clone`] of the policy clones the outer `Arc` only.
    pub variant_id_allowlist: Option<Allowlist>,
}

/// Aggregate filter across all sample sets used by the GWAS runner.
///
/// `is_active()` returns false when no sample set configures any threshold;
/// the runner short-circuits the entire filter call in that case so the only
/// cost on un-filtered runs is one boolean check.
#[derive(Debug, Clone)]
pub struct SampleSetVariantQcFilter {
    policies: Vec<SampleSetVariantQcPolicy>,
    policy_index: HashMap<String, usize>,
}

/// Per-sample-set rejection counters accumulated across the run.
///
/// `total_input` counts how many `(variant, sample_set)` pairs were evaluated
/// (i.e. variants seen in any block, multiplied by sample sets where the
/// filter is active). `passed` counts pairs that survived all thresholds.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct VariantQcFilterStats {
    pub total_input: u64,
    pub passed: u64,
    pub rejected_by_min_mac: u64,
    pub rejected_by_max_mac: u64,
    pub rejected_by_min_maf: u64,
    pub rejected_by_max_maf: u64,
    pub rejected_by_max_missingness: u64,
}

impl VariantQcFilterStats {
    pub fn merge(&mut self, other: &VariantQcFilterStats) {
        self.total_input += other.total_input;
        self.passed += other.passed;
        self.rejected_by_min_mac += other.rejected_by_min_mac;
        self.rejected_by_max_mac += other.rejected_by_max_mac;
        self.rejected_by_min_maf += other.rejected_by_min_maf;
        self.rejected_by_max_maf += other.rejected_by_max_maf;
        self.rejected_by_max_missingness += other.rejected_by_max_missingness;
    }

    pub fn total_rejected(&self) -> u64 {
        self.rejected_by_min_mac
            + self.rejected_by_max_mac
            + self.rejected_by_min_maf
            + self.rejected_by_max_maf
            + self.rejected_by_max_missingness
    }
}

impl SampleSetVariantQcFilter {
    /// Build a filter from per-sample-set thresholds. Sample sets without any
    /// configured threshold are dropped here so `is_active()` remains a cheap
    /// check on the runner side.
    pub fn new(policies: Vec<SampleSetVariantQcPolicy>) -> Self {
        let policies: Vec<_> = policies
            .into_iter()
            .filter(|p| !p.thresholds.is_empty() || p.variant_id_allowlist.is_some())
            .collect();
        let mut policy_index = HashMap::with_capacity(policies.len());
        for (idx, policy) in policies.iter().enumerate() {
            policy_index.insert(policy.sample_set_id.clone(), idx);
        }
        Self {
            policies,
            policy_index,
        }
    }

    /// True when at least one sample set has a configured threshold.
    pub fn is_active(&self) -> bool {
        !self.policies.is_empty()
    }

    /// Return the resolved threshold for a sample set if it has any active
    /// filter. Used by the runner to decide whether to even compute counts.
    pub fn thresholds_for(&self, sample_set_id: &str) -> Option<&SampleSetVariantQcConfig> {
        self.policy_for(sample_set_id).map(|p| &p.thresholds)
    }

    /// Return the resolved policy for a sample set if it has any active
    /// filter knobs configured.
    pub fn policy_for(&self, sample_set_id: &str) -> Option<&SampleSetVariantQcPolicy> {
        self.policy_index
            .get(sample_set_id)
            .and_then(|idx| self.policies.get(*idx))
    }

    /// Evaluate a single variant against the resolved thresholds for a given
    /// sample set. Uses orientation-aware counts on Tier-C storage and decodes
    /// Tier-A minor-encoded rows via `ctx` and `scratch`.
    ///
    /// Returns `(passes, contribution_stats)` where `contribution_stats`
    /// encodes one input and either one rejection bucket increment or one
    /// `passed` increment.
    #[inline]
    pub fn evaluate(
        ctx: VariantQcGenotypeContext,
        thresholds: &SampleSetVariantQcConfig,
        sample_set: &SampleSet,
        genotype: &ETXRoaringGenotype,
        scratch: &mut ETXRoaringGenotype,
    ) -> (bool, VariantQcFilterStats) {
        let mut stats = VariantQcFilterStats {
            total_input: 1,
            ..Default::default()
        };

        let n_samples = sample_set.samples.cardinality() as u32;
        let (n_het, n_hom_alt) = if n_samples == 0 {
            (0, 0)
        } else {
            alt_centric_allele_counts(genotype, sample_set, ctx, scratch)
        };
        let n_missing = if n_samples == 0 {
            0
        } else {
            sample_set.samples.and_cardinality(&genotype.missings) as u32
        };
        let counts = GenotypeClassCounts {
            n_het,
            n_hom_alt,
            n_missing,
            n_samples,
        };
        match thresholds.thresholds().admits(&counts) {
            Ok(()) => {
                stats.passed = 1;
                (true, stats)
            }
            Err(QcRejection::MinMac) => {
                stats.rejected_by_min_mac = 1;
                (false, stats)
            }
            Err(QcRejection::MaxMac) => {
                stats.rejected_by_max_mac = 1;
                (false, stats)
            }
            Err(QcRejection::MinMaf) => {
                stats.rejected_by_min_maf = 1;
                (false, stats)
            }
            Err(QcRejection::MaxMaf) => {
                stats.rejected_by_max_maf = 1;
                (false, stats)
            }
            Err(QcRejection::MaxMissing) => {
                stats.rejected_by_max_missingness = 1;
                (false, stats)
            }
        }
    }
}

/// Build a per-sample-set "kept" bitmap over a block of variants for one
/// sample set, given the resolved thresholds. Bit `i` is set when variant `i`
/// passes the filter for `sample_set`.
///
/// The returned bitmap is a roaring bitmap so downstream consumers can `and`
/// it cheaply with another set of "to process" indices if needed. Stats are
/// accumulated across the batch in a single pass.
#[cfg(test)]
pub fn build_kept_bitmap_for_sample_set(
    ctx: VariantQcGenotypeContext,
    thresholds: &SampleSetVariantQcConfig,
    sample_set: &SampleSet,
    variants: &[ETXRoaringGenotype],
) -> (Bitmap, VariantQcFilterStats) {
    let mut kept = Bitmap::new();
    let mut batch_stats = VariantQcFilterStats::default();
    let mut scratch = ETXRoaringGenotype::new(String::new());

    for (idx, variant) in variants.iter().enumerate() {
        let (pass, contribution) =
            SampleSetVariantQcFilter::evaluate(ctx, thresholds, sample_set, variant, &mut scratch);
        batch_stats.merge(&contribution);
        if pass {
            kept.add(idx as u32);
        }
    }

    (kept, batch_stats)
}

/// Thread-safe accumulator for stats keyed by `sample_set_id`. The runner
/// records per-block stats into this accumulator and logs a final summary.
#[derive(Debug, Default)]
pub struct VariantQcFilterStatsAccumulator {
    inner: std::sync::Mutex<HashMap<String, SampleSetQcTally>>,
}

#[derive(Debug, Default)]
struct SampleSetQcTally {
    stats: VariantQcFilterStats,
    counted_blocks: HashSet<usize>,
}

impl VariantQcFilterStatsAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one block's stats for a sample set. A phenotype slice rescans
    /// every block and evaluates the same variants again, so a block already
    /// counted for the set is ignored. A block that evaluated nothing is not
    /// marked, so the first slice that does evaluate it is counted.
    pub fn record_block(&self, sample_set_id: &str, block_id: usize, stats: &VariantQcFilterStats) {
        if stats.total_input == 0 {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        let tally = match guard.get_mut(sample_set_id) {
            Some(tally) => tally,
            None => guard.entry(sample_set_id.to_string()).or_default(),
        };
        if tally.counted_blocks.insert(block_id) {
            tally.stats.merge(stats);
        }
    }

    pub fn snapshot(&self) -> HashMap<String, VariantQcFilterStats> {
        self.inner
            .lock()
            .unwrap()
            .iter()
            .map(|(sample_set_id, tally)| (sample_set_id.clone(), tally.stats.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;

    fn variant(id: &str, hets: &[u32], alts: &[u32], missing: &[u32]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        for &i in hets {
            g.hets.add(i);
        }
        for &i in alts {
            g.encoded_homs.add(i);
        }
        for &i in missing {
            g.missings.add(i);
        }
        g
    }

    fn sample_set(id: &str, n: u32) -> SampleSet {
        let mut samples = Bitmap::new();
        for i in 0..n {
            samples.add(i);
        }
        SampleSet::new(samples, id.to_string())
    }

    #[test]
    fn evaluate_and_convert_filter_agree_on_a_shared_case_table() {
        use crate::convert_filters::{qc_thresholds, ConvertVariantFilter};

        let samples: Vec<String> = (0..10).map(|i| format!("s{i}")).collect();
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let cases = [
            ("called", vec![0, 1], vec![2], vec![]),
            ("all_missing", vec![], vec![], (0..10).collect()),
            ("monomorphic", vec![], vec![], vec![]),
            ("half", (0..10).collect(), vec![], vec![]),
            ("rare", vec![0], vec![], vec![8, 9]),
        ];
        let bounds = [
            qc_thresholds(Some(1), None, None, None, None),
            qc_thresholds(None, Some(4), None, None, None),
            qc_thresholds(None, None, Some(0.05), None, None),
            qc_thresholds(None, None, None, Some(0.4), None),
            qc_thresholds(Some(1), None, Some(0.01), None, Some(0.2)),
            qc_thresholds(None, None, None, None, Some(0.99)),
        ];
        for (name, hets, alts, missing) in &cases {
            let genotype = variant(name, hets, alts, missing);
            for thresholds in bounds {
                let config = SampleSetVariantQcConfig {
                    min_mac: thresholds.min_mac,
                    max_mac: thresholds.max_mac,
                    min_maf: thresholds.min_maf,
                    max_maf: thresholds.max_maf,
                    max_missingness: thresholds.max_missingness,
                    ..Default::default()
                };
                let mut scratch = ETXRoaringGenotype::new(String::new());
                let (gwas_pass, _) =
                    SampleSetVariantQcFilter::evaluate(ctx, &config, &ss, &genotype, &mut scratch);
                let filter = ConvertVariantFilter::new(None, thresholds, None, None, &samples)
                    .expect("filter builds")
                    .expect("bounds are set");
                let (convert_pass, _) = filter.passes_filter(&genotype);
                assert_eq!(
                    gwas_pass, convert_pass,
                    "{name} diverged under {thresholds:?}"
                );
            }
        }
    }

    #[test]
    fn evaluate_passes_when_no_thresholds_configured() {
        let thresholds = SampleSetVariantQcConfig::default();
        let ss = sample_set("pop1", 10);
        let v = variant("chr1:1:A:T", &[0, 1, 2], &[3], &[]);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let (pass, stats) = SampleSetVariantQcFilter::evaluate(
            VariantQcGenotypeContext::standard(10),
            &thresholds,
            &ss,
            &v,
            &mut scratch,
        );
        assert!(pass);
        assert_eq!(stats.passed, 1);
        assert_eq!(stats.total_rejected(), 0);
    }

    #[test]
    fn evaluate_min_mac_boundary() {
        // hets at 0,1; hom_alt at 2 -> AC = 2 + 2 = 4. MAC = min(AC, 2n - AC) = min(4, 16) = 4.
        let v = variant("v", &[0, 1], &[2], &[]);
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let mut scratch = ETXRoaringGenotype::new(String::new());

        let inclusive = SampleSetVariantQcConfig {
            min_mac: Some(4),
            ..Default::default()
        };
        let (pass, _) = SampleSetVariantQcFilter::evaluate(ctx, &inclusive, &ss, &v, &mut scratch);
        assert!(pass, "MAC=4 should pass min_mac=4 (inclusive boundary)");

        let strict = SampleSetVariantQcConfig {
            min_mac: Some(5),
            ..Default::default()
        };
        let (pass, stats) = SampleSetVariantQcFilter::evaluate(ctx, &strict, &ss, &v, &mut scratch);
        assert!(!pass, "MAC=4 should fail min_mac=5");
        assert_eq!(stats.rejected_by_min_mac, 1);
    }

    #[test]
    fn evaluate_max_mac_boundary() {
        let v = variant("v", &[0, 1, 2, 3], &[4, 5], &[]);
        // AC = 4 + 4 = 8; n_not_missing = 10; 2n = 20; MAC = min(8, 12) = 8.
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let pass_cfg = SampleSetVariantQcConfig {
            max_mac: Some(8),
            ..Default::default()
        };
        assert!(SampleSetVariantQcFilter::evaluate(ctx, &pass_cfg, &ss, &v, &mut scratch).0);

        let fail_cfg = SampleSetVariantQcConfig {
            max_mac: Some(7),
            ..Default::default()
        };
        let (pass, stats) =
            SampleSetVariantQcFilter::evaluate(ctx, &fail_cfg, &ss, &v, &mut scratch);
        assert!(!pass);
        assert_eq!(stats.rejected_by_max_mac, 1);
    }

    #[test]
    fn evaluate_max_missingness_uses_sample_set_denominator() {
        // 4/10 missing -> rate = 0.4
        let v = variant("v", &[0], &[], &[6, 7, 8, 9]);
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let mut scratch = ETXRoaringGenotype::new(String::new());

        let pass_cfg = SampleSetVariantQcConfig {
            max_missingness: Some(0.4),
            ..Default::default()
        };
        let (pass, _) = SampleSetVariantQcFilter::evaluate(ctx, &pass_cfg, &ss, &v, &mut scratch);
        assert!(pass, "missingness=0.4 should pass max=0.4 inclusive");

        let fail_cfg = SampleSetVariantQcConfig {
            max_missingness: Some(0.39),
            ..Default::default()
        };
        let (pass, stats) =
            SampleSetVariantQcFilter::evaluate(ctx, &fail_cfg, &ss, &v, &mut scratch);
        assert!(!pass);
        assert_eq!(stats.rejected_by_max_missingness, 1);
    }

    #[test]
    fn evaluate_min_maf_filters_rare_variants() {
        // 1 het out of 10 samples -> AC=1, AAF=0.05, MAF=0.05
        let v = variant("v", &[0], &[], &[]);
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let mut scratch = ETXRoaringGenotype::new(String::new());

        let cfg = SampleSetVariantQcConfig {
            min_maf: Some(0.06),
            ..Default::default()
        };
        let (pass, stats) = SampleSetVariantQcFilter::evaluate(ctx, &cfg, &ss, &v, &mut scratch);
        assert!(!pass);
        assert_eq!(stats.rejected_by_min_maf, 1);
    }

    #[test]
    fn evaluate_combined_mac_and_missingness() {
        // 2 hets, 0 hom_alt, 1 missing in 10 samples
        // n_not_missing=9, AC=2, MAC=2, missingness=0.1
        let v = variant("v", &[0, 1], &[], &[2]);
        let ss = sample_set("pop1", 10);
        let ctx = VariantQcGenotypeContext::standard(10);
        let mut scratch = ETXRoaringGenotype::new(String::new());

        let cfg = SampleSetVariantQcConfig {
            min_mac: Some(2),
            max_missingness: Some(0.1),
            ..Default::default()
        };
        assert!(SampleSetVariantQcFilter::evaluate(ctx, &cfg, &ss, &v, &mut scratch).0);

        // Tighten missingness; should fail despite MAC passing.
        let cfg_strict = SampleSetVariantQcConfig {
            min_mac: Some(2),
            max_missingness: Some(0.05),
            ..Default::default()
        };
        let (pass, stats) =
            SampleSetVariantQcFilter::evaluate(ctx, &cfg_strict, &ss, &v, &mut scratch);
        assert!(!pass);
        assert_eq!(stats.rejected_by_max_missingness, 1);
    }

    #[test]
    fn evaluate_only_counts_samples_in_sample_set() {
        // 10 master samples, but sample_set only contains indices 0..5.
        // Variant has hets at 0,5; only index 0 is in the sample set.
        let v = variant("v", &[0, 5], &[], &[]);
        let mut samples = Bitmap::new();
        for i in 0..5 {
            samples.add(i);
        }
        let ss = SampleSet::new(samples, "subset".to_string());
        // For this sample set: n_het=1, n_hom_alt=0, n_missing=0, n_not_missing=5
        // AC = 1, MAC = 1
        let cfg = SampleSetVariantQcConfig {
            min_mac: Some(2),
            ..Default::default()
        };
        let ctx = VariantQcGenotypeContext::standard(5);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let (pass, stats) = SampleSetVariantQcFilter::evaluate(ctx, &cfg, &ss, &v, &mut scratch);
        assert!(!pass);
        assert_eq!(stats.rejected_by_min_mac, 1);
    }

    #[test]
    fn build_kept_bitmap_drops_failing_variants() {
        // v1 passes (MAC=4), v2 fails (MAC=1)
        let v1 = variant("v1", &[0, 1], &[2], &[]);
        let v2 = variant("v2", &[0], &[], &[]);
        let ss = sample_set("pop1", 10);
        let cfg = SampleSetVariantQcConfig {
            min_mac: Some(2),
            ..Default::default()
        };
        let (kept, stats) = build_kept_bitmap_for_sample_set(
            VariantQcGenotypeContext::standard(10),
            &cfg,
            &ss,
            &[v1, v2],
        );
        assert!(kept.contains(0));
        assert!(!kept.contains(1));
        assert_eq!(stats.total_input, 2);
        assert_eq!(stats.passed, 1);
        assert_eq!(stats.rejected_by_min_mac, 1);
    }

    #[test]
    fn filter_is_active_only_when_some_sample_set_has_thresholds() {
        let empty = SampleSetVariantQcFilter::new(vec![]);
        assert!(!empty.is_active());

        let unconfigured = SampleSetVariantQcFilter::new(vec![SampleSetVariantQcPolicy {
            sample_set_id: "pop1".to_string(),
            thresholds: SampleSetVariantQcConfig::default(),
            variant_id_allowlist: None,
        }]);
        assert!(
            !unconfigured.is_active(),
            "policies with no thresholds must be dropped to keep is_active() lean"
        );

        let active = SampleSetVariantQcFilter::new(vec![SampleSetVariantQcPolicy {
            sample_set_id: "pop1".to_string(),
            thresholds: SampleSetVariantQcConfig {
                min_mac: Some(5),
                ..Default::default()
            },
            variant_id_allowlist: None,
        }]);
        assert!(active.is_active());
        assert_eq!(active.thresholds_for("pop1").unwrap().min_mac, Some(5),);
        assert!(active.thresholds_for("pop_unknown").is_none());
    }

    #[test]
    fn filter_is_active_when_allowlist_is_configured_without_thresholds() {
        let allowlist = empiroar_identity::variant_utils::SampleSetAllowlists::new(&[], &[], None)
            .load(
                "chr1:1:A:T",
                &empiroar_identity::variant_source::SampleSetBinding::Cohort,
                "--variant-list",
            )
            .expect("one id")
            .ids;
        let filter = SampleSetVariantQcFilter::new(vec![SampleSetVariantQcPolicy {
            sample_set_id: "pop1".to_string(),
            thresholds: SampleSetVariantQcConfig::default(),
            variant_id_allowlist: Some(allowlist),
        }]);
        assert!(filter.is_active());
        assert!(filter.policy_for("pop1").is_some());
    }

    #[test]
    fn evaluate_tier_a_swapped_label_matches_decoded_mac() {
        use empiroar_core::genotype_orientation::minor_allele_mac_for_sample_set;

        let n = 8u32;
        let mut samples = Bitmap::new();
        for i in 0..n {
            samples.add(i);
        }
        let ss = SampleSet::new(samples, "pop1".to_string());
        let swapped = variant("chr1:2:C:T", &[0, 1, 2], &[6], &[7]);
        let swapped = {
            let mut g = swapped;
            g.set_encoded_allele_is_alt(false);
            g.set_encoded_allele_flip(false);
            g
        };

        let ctx = VariantQcGenotypeContext::new(DatasetGenotypeCoding::from_metadata(true), n);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let decoded_mac = minor_allele_mac_for_sample_set(
            &swapped,
            &ss.samples,
            swapped.encoded_allele_is_alt(),
            true,
            n,
            &mut scratch,
        );
        assert!(decoded_mac >= 2);

        let (pass_at_mac, _) = SampleSetVariantQcFilter::evaluate(
            ctx,
            &SampleSetVariantQcConfig {
                min_mac: Some(decoded_mac),
                ..Default::default()
            },
            &ss,
            &swapped,
            &mut scratch,
        );
        assert!(pass_at_mac);

        let (pass_above_mac, stats) = SampleSetVariantQcFilter::evaluate(
            ctx,
            &SampleSetVariantQcConfig {
                min_mac: Some(decoded_mac.saturating_add(1)),
                ..Default::default()
            },
            &ss,
            &swapped,
            &mut scratch,
        );
        assert!(!pass_above_mac);
        assert_eq!(stats.rejected_by_min_mac, 1);
    }

    /// A flipped Tier-A row counted against a subset of the decoded universe
    /// matches the full-master MAC. The untouched container is not painted.
    #[test]
    fn scoped_tier_a_mac_matches_the_full_master_count() {
        let master = 1u32 << 17;
        let mut analysed = Bitmap::new();
        analysed.add(0);
        analysed.add(1);
        analysed.add(3);
        let ss = SampleSet::new(analysed.clone(), "anc".to_string());
        let mut stored = variant("chr1:1:A:G", &[3], &[1], &[]);
        stored.set_encoded_allele_flip(true);

        let full =
            VariantQcGenotypeContext::new(DatasetGenotypeCoding::from_metadata(true), master);
        let scoped = full.with_complement_universe(&analysed);
        let thresholds = SampleSetVariantQcConfig {
            min_mac: Some(1),
            ..Default::default()
        };
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let (full_pass, full_stats) =
            SampleSetVariantQcFilter::evaluate(full, &thresholds, &ss, &stored, &mut scratch);
        let (scoped_pass, scoped_stats) =
            SampleSetVariantQcFilter::evaluate(scoped, &thresholds, &ss, &stored, &mut scratch);
        assert_eq!(scoped_pass, full_pass);
        assert_eq!(scoped_stats, full_stats);
    }

    /// A reference-swapped row counted against a subset of the decoded
    /// universe matches the full-master MAC. The untouched container is not
    /// painted as hom-alt.
    #[test]
    fn scoped_reference_swapped_mac_matches_the_full_master_count() {
        let master = 1u32 << 17;
        let mut analysed = Bitmap::new();
        analysed.add(0);
        analysed.add(1);
        analysed.add(3);
        let ss = SampleSet::new(analysed.clone(), "anc".to_string());
        let mut stored = variant("chr1:2:A:G", &[3], &[1], &[]);
        stored.set_encoded_allele_is_alt(false);

        let full = VariantQcGenotypeContext::new(
            DatasetGenotypeCoding::from_dataset_metadata(false, true),
            master,
        );
        let scoped = full.with_complement_universe(&analysed);
        let thresholds = SampleSetVariantQcConfig {
            min_mac: Some(1),
            ..Default::default()
        };
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let (full_pass, full_stats) =
            SampleSetVariantQcFilter::evaluate(full, &thresholds, &ss, &stored, &mut scratch);
        let (scoped_pass, scoped_stats) =
            SampleSetVariantQcFilter::evaluate(scoped, &thresholds, &ss, &stored, &mut scratch);
        assert!(full_pass);
        assert_eq!(scoped_pass, full_pass);
        assert_eq!(scoped_stats, full_stats);

        // The swapped complement paints sample 0 as hom-alt. A master-range
        // count on the scoped bitmaps would also paint the untouched
        // container and reject a MAC ceiling that the full decode passes.
        let ceiling = SampleSetVariantQcConfig {
            max_mac: Some(4),
            ..Default::default()
        };
        let (full_ceiling, _) =
            SampleSetVariantQcFilter::evaluate(full, &ceiling, &ss, &stored, &mut scratch);
        let (scoped_ceiling, _) =
            SampleSetVariantQcFilter::evaluate(scoped, &ceiling, &ss, &stored, &mut scratch);
        assert!(full_ceiling);
        assert_eq!(scoped_ceiling, full_ceiling);
    }

    #[test]
    fn stats_accumulator_merges_across_blocks() {
        let acc = VariantQcFilterStatsAccumulator::new();
        let a = VariantQcFilterStats {
            total_input: 3,
            passed: 2,
            rejected_by_min_mac: 1,
            ..Default::default()
        };
        let b = VariantQcFilterStats {
            total_input: 2,
            rejected_by_max_missingness: 2,
            ..Default::default()
        };

        acc.record_block("pop1", 0, &a);
        acc.record_block("pop1", 1, &b);

        let snap = acc.snapshot();
        let combined = snap.get("pop1").unwrap();
        assert_eq!(combined.total_input, 5);
        assert_eq!(combined.passed, 2);
        assert_eq!(combined.rejected_by_min_mac, 1);
        assert_eq!(combined.rejected_by_max_missingness, 2);
    }

    fn evaluated(total_input: u64) -> VariantQcFilterStats {
        VariantQcFilterStats {
            total_input,
            passed: total_input,
            ..Default::default()
        }
    }

    #[test]
    fn a_block_recorded_again_for_its_sample_set_counts_once() {
        let acc = VariantQcFilterStatsAccumulator::new();
        acc.record_block("pop1", 7, &evaluated(3));
        acc.record_block("pop1", 7, &evaluated(3));
        acc.record_block("pop2", 7, &evaluated(3));

        let snap = acc.snapshot();
        assert_eq!(snap["pop1"], evaluated(3));
        assert_eq!(snap["pop2"], evaluated(3), "the block id is per sample set");
    }

    #[test]
    fn a_block_that_evaluated_nothing_is_counted_when_a_later_record_evaluates_it() {
        let acc = VariantQcFilterStatsAccumulator::new();
        acc.record_block("pop1", 7, &VariantQcFilterStats::default());
        acc.record_block("pop1", 7, &evaluated(3));

        assert_eq!(acc.snapshot()["pop1"], evaluated(3));
    }
}
