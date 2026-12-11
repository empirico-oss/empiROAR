use super::FisherHeadline;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeScoreRowMode {
    /// Emit fe_p_value only for Fisher-primary rows.
    Off,
    /// Compute Fisher's exact p-value for all score/firth rows.
    Always,
}

#[derive(Clone)]
pub struct VectorizedBatchConfig {
    pub batch_size: usize,
    /// Every route that could write a Fisher headline asks this.
    pub(crate) fisher: FisherHeadline,
    /// Firth runs on this processor. `firth_pvalue_threshold` is read only
    /// when this is true. A GWAS run sets it from
    /// [`crate::run::GwasConfig::runs_firth`].
    pub enable_firth_fallback: bool,
    pub firth_pvalue_threshold: f64,
    /// Use sparse raw-genotype Firth path for variants with MAC below this threshold.
    pub firth_sparse_mac_threshold: u64,
    pub concurrent_batches: usize,
    /// When true, ensure the same statistical test is used across all sample sets for each variant.
    pub consistent_test_type_across_sample_sets: bool,
    /// MCC threshold for other sample sets to be eligible for forced Firth.
    pub consistent_test_type_mcc_threshold: u32,
    /// Minor allele count threshold for other sample sets to be eligible for forced Firth.
    pub consistent_test_type_mac_threshold: u32,
    /// P-value threshold for determining if a result triggers consistent test type propagation.
    pub consistent_test_type_p_threshold: f64,
    /// A row whose called min cell count is below this cannot trigger the
    /// consistent-test-type pass. Equality triggers. Independent of the
    /// Fisher route.
    pub(crate) consistent_test_type_trigger_mcc: u32,
    /// Minimum sample count required for quantitative-trait regression.
    pub min_qt_samples: usize,
    /// Controls companion Fisher exact output (fe_p_value) on score/firth
    /// rows. It is not a headline rule; the null-model route passes it to
    /// [`Self::fisher`].
    pub fe_score_row_mode: FeScoreRowMode,
    /// SPA runs on this processor. A GWAS run sets it from
    /// [`crate::run::GwasConfig::runs_spa`]. It is
    /// independent of `enable_firth_fallback`: both true is score → SPA → Firth.
    pub spa_enabled: bool,
    /// Run the covariate preflight phase (classify + skip unfittable
    /// covariate-only designs) before null-model precompute. Default false.
    pub covariate_preflight_auto_remediate: bool,
    /// Precomputed z-threshold = |Phi^{-1}(spa_pthresh/2)| for triggering SPA.
    pub spa_z_threshold: f64,
    /// Score p-value bar for attempting SPA, and for withholding a failed
    /// SPA score headline. The attempt itself uses `spa_z_threshold`.
    pub spa_pthresh: f64,
    /// Inclusive lower bound for row-level effective MAC. `None` applies no
    /// bound. The CLI fills [`crate::run::defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER`]
    /// before this config is built; a processor constructed without that step
    /// does not invent the CLI default.
    pub min_effective_mac_filter: Option<u32>,
    /// Inclusive upper bound for row-level effective MAC. `None` applies no
    /// bound.
    pub max_effective_mac_filter: Option<u32>,
    /// Carrier count (hets + alternate homozygotes) at or above which a binary
    /// phenotype-major task is one variant. One phenotype counts its cohort;
    /// two or more share the block mask. Below it, variants stay in a
    /// contiguous run capped at `selected / (threads * 4)`, where `selected`
    /// counts the selected variants in the block.
    pub common_carrier_threshold: u64,
    /// Whether a requested pair with missing LOCO offsets fails the run or
    /// is recorded as `loco_skip`.
    pub(crate) missing_loco_offsets: crate::loco_offset_repo::MissingLocoOffsets,
}

impl Default for VectorizedBatchConfig {
    fn default() -> Self {
        Self {
            batch_size: 5000,
            fisher: FisherHeadline::default(),
            enable_firth_fallback: true,
            firth_pvalue_threshold: crate::run::defaults::GWAS_FIRTH_THRESHOLD,
            firth_sparse_mac_threshold: crate::run::defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
            concurrent_batches: rayon::current_num_threads(),
            consistent_test_type_across_sample_sets: false,
            consistent_test_type_mcc_threshold: 5,
            consistent_test_type_mac_threshold: 100,
            consistent_test_type_p_threshold: 0.005,
            consistent_test_type_trigger_mcc:
                crate::run::defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
            min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT as usize,
            fe_score_row_mode: FeScoreRowMode::Off,
            spa_enabled: false,
            covariate_preflight_auto_remediate: false,
            spa_z_threshold: 1.959_963_984_540_054,
            spa_pthresh: 0.05,
            min_effective_mac_filter: None,
            max_effective_mac_filter: None,
            common_carrier_threshold: super::chunk_planner::DEFAULT_COMMON_CARRIER_THRESHOLD,
            missing_loco_offsets: Default::default(),
        }
    }
}

impl VectorizedBatchConfig {
    /// Called-cell Fisher route threshold. The consistent-test-type trigger
    /// is its own field.
    pub fn set_min_cell_count_threshold(&mut self, threshold: u32) {
        self.fisher = self.fisher.with_min_cell_count(threshold);
    }

    /// Inclusive sparse-correction Fisher ceilings, shared by SPA and Firth.
    /// `0` on either disables the route.
    pub fn set_fet_sparse_fallback(&mut self, max_mac: u32, max_emcc: f64) {
        self.fisher = self.fisher.with_sparse_fallback(max_mac, max_emcc);
    }
}

/// Compute the z-threshold for SPA triggering from a p-value threshold.
///
/// Uses Acklam's rational approximation for the inverse normal CDF.
/// Returns `|Phi^{-1}(pvalue_threshold / 2)|`.
pub fn z_threshold_from_pvalue(pvalue_threshold: f64) -> f64 {
    let p = pvalue_threshold / 2.0;
    acklam_norm_ppf(p).abs()
}

fn acklam_norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_threshold_default_pvalue_005() {
        let z = z_threshold_from_pvalue(0.05);
        assert!(
            (z - 1.96).abs() < 0.01,
            "z_threshold(0.05) should be ~1.96, got {}",
            z
        );
    }

    #[test]
    fn z_threshold_stringent_pvalue() {
        let z = z_threshold_from_pvalue(0.001);
        assert!(
            (z - 3.29).abs() < 0.02,
            "z_threshold(0.001) should be ~3.29, got {}",
            z
        );
    }

    #[test]
    fn default_config_spa_disabled() {
        let config = VectorizedBatchConfig::default();
        assert!(!config.spa_enabled);
        assert!((config.spa_z_threshold - 1.96).abs() < 0.01);
        assert!((config.spa_pthresh - 0.05).abs() < f64::EPSILON);
    }

    #[test]
    fn default_fisher_rules_match_the_engine() {
        let config = VectorizedBatchConfig::default();
        assert_eq!(
            config.fisher,
            FisherHeadline::default()
                .with_sparse_fallback(
                    crate::run::defaults::GWAS_FET_MAX_MAC,
                    crate::run::defaults::GWAS_FET_MAX_EMCC,
                )
                .with_min_cell_count(crate::run::defaults::GWAS_MIN_CELL_COUNT)
        );
        assert_eq!(
            config.consistent_test_type_trigger_mcc,
            crate::run::defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC
        );
        assert_eq!(
            config.firth_pvalue_threshold,
            crate::run::defaults::GWAS_FIRTH_THRESHOLD
        );
        assert_eq!(
            config.firth_sparse_mac_threshold,
            crate::run::defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD
        );
        assert!(config.min_effective_mac_filter.is_none());
    }
}
