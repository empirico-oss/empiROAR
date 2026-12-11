//! Reporter configuration: metrics, index pairing, and emit gates.
//!
//! Owns the inputs a window-LD or inter-chromosomal run is configured with
//! and the gate that decides whether a computed pair is written. The scan
//! and the inter-chromosomal driver resolve gates from [`LDConfig`] once
//! per run; they do not re-derive the rule.

use std::io;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::ld_prune::{DenseFastPath, PackMode, R2BoundSkip};
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::roaring_bit_counts::LdSign;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

/// Which LD metrics the reporter computes (and emits) per pair.
///
/// `r2`-only routes pairs through the cheaper r²-only kernels (the same the
/// prune scan uses) and omits the `dprime` output column. `r2,dprime`
/// additionally computes composite-disequilibrium `D'` via the
/// `(r², D')` kernel family and emits the `dprime` column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LdMetrics {
    /// Compute and emit `r²` only (default; cheapest).
    #[default]
    #[value(name = "r2")]
    R2,
    /// Compute and emit both `r²` and `D'`.
    #[value(name = "r2,dprime")]
    R2Dprime,
}

impl LdMetrics {
    /// Whether `D'` is computed and emitted.
    #[inline]
    pub fn emits_dprime(self) -> bool {
        matches!(self, LdMetrics::R2Dprime)
    }
}

/// How an [`IndexTargets`] restriction pairs its variants.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum IndexPairing {
    /// Emit every in-window pair where at least one endpoint is a requested
    /// index variant (the classic index-window scan). Neighbor identity is
    /// whatever falls inside the symmetric window / region.
    #[default]
    Touching,
    /// Emit pairs strictly *within* an explicit variant set, bypassing the
    /// sliding window entirely (set members may be arbitrarily far apart on a
    /// chromosome). When [`IndexTargets::variant_ids`] is empty this is
    /// all-by-all among [`IndexTargets::set_ids`]; when index variants are also
    /// present it is index-vs-set (one endpoint in `variant_ids`, the other in
    /// `set_ids`). No neighbor-vs-neighbor or window comparisons are computed.
    WithinSet,
}

/// Restricts the reporter to pairs that involve requested index variants.
///
/// When [`LDConfig::index_targets`] is `Some`, the reporter never emits
/// neighbor-vs-neighbor pairs. The [`Self::pairing`] mode selects the exact
/// restriction:
/// - [`IndexPairing::Touching`]: only pairs where at least one endpoint is a
///   requested index variant reach the LD kernel, within the symmetric window
///   or [`Self::region`].
/// - [`IndexPairing::WithinSet`]: only pairs strictly within
///   [`Self::set_ids`] (or index-vs-set when [`Self::variant_ids`] is also
///   set) reach the kernel, with no window restriction at all.
///
/// Requested IDs that never appear (absent from the input or dropped by QC) are
/// reported as missing in the run summary rather than aborting the run. Emit
/// gates (`window_r2` / `window_dprime*`) still decide which computed pairs are
/// written, so a set can be filtered to a strength threshold.
#[derive(Debug, Clone, Default)]
pub struct IndexTargets {
    /// Requested index variant IDs in `chr:pos:ref:alt` form. Matching is
    /// exact string equality against each variant's `variant_id`. In
    /// [`IndexPairing::WithinSet`] mode these are the index anchors (empty =
    /// all-by-all among the set).
    pub variant_ids: Vec<String>,
    /// Optional explicit base-pair region `[start, end]` (inclusive) that
    /// replaces the symmetric `window_kb` / `window_variants` neighborhood.
    /// When set, an index variant is compared against every other variant
    /// whose position lies inside the region. Only meaningful for
    /// [`IndexPairing::Touching`].
    pub region: Option<(u32, u32)>,
    /// How the requested variants are paired. See [`IndexPairing`].
    pub pairing: IndexPairing,
    /// Explicit variant-set membership for [`IndexPairing::WithinSet`]. Empty
    /// for [`IndexPairing::Touching`].
    pub set_ids: Vec<String>,
}

/// Validate that an `index_region` may be applied to `variant_ids`.
///
/// A region only has a well-defined meaning when every index variant lives on
/// the same chromosome (the region is a bp span on one chromosome). This is the
/// single source of truth shared by the CLI (`resolve_index_targets`) and the
/// pyo3 `LdConfig` constructor so both surfaces reject the same inputs with the
/// same message instead of silently scanning one chromosome's span.
///
/// Returns `Err(message)` when the region cannot apply, `Ok(())` otherwise
/// (including when `region` is `None`). An empty `variant_ids` is treated as
/// valid here: callers enforce the "region requires ≥1 index variant" rule
/// separately, with their own wording.
pub fn validate_index_region<S: AsRef<str>>(
    variant_ids: &[S],
    region: Option<(u32, u32)>,
) -> Result<(), String> {
    let Some((lo, hi)) = region else {
        return Ok(());
    };
    if hi < lo {
        return Err(format!("index_region end ({hi}) must be >= start ({lo})"));
    }
    if variant_ids.is_empty() {
        return Ok(());
    }
    let mut chroms: Vec<&str> = variant_ids
        .iter()
        .map(|id| id.as_ref().split(':').next().unwrap_or(""))
        .collect();
    chroms.sort_unstable();
    chroms.dedup();
    if chroms.len() != 1 {
        return Err(format!(
            "index_region requires all index variants on a single chromosome, got: {chroms:?}"
        ));
    }
    Ok(())
}

/// Configuration for a window-LD reporter run.
#[derive(Debug, Clone)]
pub struct LDConfig {
    /// Physical window in kilobases (PLINK `--ld-window-kb`).
    pub window_kb: u32,
    /// Maximum number of QC-passing variants between candidate pairs
    /// (PLINK `--ld-window`). Named `ld_window` for back-compat.
    pub ld_window: usize,
    /// Optional minimum `r²` gate (PLINK `--ld-window-r2`). `Some(0.0)` emits
    /// every in-window pair (the all-by-all path); `None` disables the r² gate
    /// entirely so emission is decided by the `window_dprime*` gate(s) alone.
    /// When both an r² gate and a `window_dprime*` gate are set they combine
    /// with OR semantics. At least one of `window_r2` / `window_dprime*` must
    /// be set (see [`LDConfig::validate_emit_gates`]).
    pub window_r2: Option<f64>,
    /// Optional unsigned `D'` magnitude gate, `|D'| >= t` with `t` in `[0, 1]`.
    /// Combined with `window_r2` using OR semantics: a pair is emitted if it
    /// passes `window_r2` OR any of the `window_dprime*` gates. Only valid
    /// (and only applied) when `metrics` computes `D'`.
    pub window_dprime: Option<f64>,
    /// Optional minor-allele-referenced signed `D'` gate,
    /// `minor_sign * |D'| >= t` with `t` in `[-1, 1]`. Positive `t` retains
    /// pairs whose two *minor* alleles are coupled (attraction); negative `t`
    /// retains repulsion. Stable under REF/ALT flips (unlike
    /// `window_dprime_signed`). OR-combined with `window_r2`; requires `D'`.
    pub window_dprime_minor: Option<f64>,
    /// Optional ALT-allele-referenced signed `D'` gate,
    /// `alt_sign * |D'| >= t` with `t` in `[-1, 1]`. Positive `t` retains
    /// pairs whose two ALT alleles are coupled. Orientation-sensitive: the
    /// sign flips with the dataset's REF/ALT assignment. OR-combined with
    /// `window_r2`; requires `D'`.
    pub window_dprime_signed: Option<f64>,
    /// Which metrics to compute / emit.
    pub metrics: LdMetrics,
    /// Worker threads (`0` = rayon default).
    pub num_threads: usize,
    /// Packed-bit-plane dense kernel policy. See [`DenseFastPath`].
    pub dense_fast_path: DenseFastPath,
    /// Which variants get packed when the dense fast path is on. See
    /// [`PackMode`].
    pub pack_mode: PackMode,
    /// Background block-decode prefetch depth (reserved; the wave scan
    /// decodes in parallel directly). `0` = auto.
    pub prefetch_depth: usize,
    /// Concurrent block-decode width (`0` = auto).
    pub decode_width: usize,
    /// Interior blocks per memory-bounding wave (`0` = auto).
    pub wave_blocks: usize,
    /// Per-sample-set variant QC thresholds applied while streaming.
    /// Default (all `None`) reports every variant, matching the historical
    /// reporter semantics.
    pub variant_qc: SampleSetVariantQcConfig,
    /// Optional sample subset; `None` uses every sample in the input. When
    /// `Some`, decoded bitmaps are reindexed to the subset (PLINK
    /// `--keep` analog).
    pub sample_ids: Option<Vec<String>>,
    /// Optional chromosome allowlist; empty = all chromosomes.
    pub target_chromosomes: Vec<String>,
    /// How pairs whose genotype r² upper bound is below `window_r2` skip the
    /// LD kernel (same rule as `ld-prune` / `ld-clump`). Applied only when
    /// `metrics` is [`LdMetrics::R2`] and `window_r2 > 0`; see
    /// [`Self::effective_r2_bound_skip`].
    pub r2_bound_skip: R2BoundSkip,
    /// Optional index-variant restriction. When `Some`, only pairs that
    /// involve at least one requested index variant are computed and emitted
    /// (see [`IndexTargets`]). `None` (default) runs the classic all-by-all
    /// window scan.
    pub index_targets: Option<IndexTargets>,
    /// Inter-chromosomal (ICLD) mode. When `true`, the reporter abandons the
    /// per-chromosome window entirely and instead emits every pair whose two
    /// variants are on *different* chromosomes and clear the r² / D' emit gate
    /// (see [`calculate_ld_inter_chrom`]). The window fields (`window_kb` /
    /// `ld_window`) and `index_targets.region` are ignored; `index_targets`
    /// (union of `variant_ids` + `set_ids`), when present, is used only as a
    /// candidate allowlist to bound the cross-product. `false` (default) is the
    /// classic within-chromosome window scan.
    pub inter_chrom: bool,
    /// Genotype-residency budget for [`Self::inter_chrom`], in MiB. `None`
    /// (default) auto-sizes to 60% of usable RAM (cgroup limit if set, else
    /// detected total), floored at 2 GiB when that floor fits and never above
    /// that RAM. Ignored when `inter_chrom` is `false`.
    pub icld_mem_budget_mib: Option<usize>,
    /// When `true`, emit an extended per-pair report: signed composite
    /// correlation (`r_signed`), signed D' (`dprime_signed`, only when
    /// `metrics` emits D'), the minor-referenced coupled-haplotype string
    /// (`phase`, PLINK `--r2 in-phase` parity), and the per-variant original-ALT
    /// subset frequencies (`aaf1` / `aaf2`). In index mode this additionally
    /// emits the `index_variant` / `neighbor_variant` identity columns. Adds no
    /// extra kernel work beyond widening the output; `false` (default) keeps the
    /// classic PLINK-parity columns only.
    pub extended_metrics: bool,
    /// Opt-in row-count-bounded output sharding. `0` (default) writes a single
    /// flat parquet file at the output path (historical behavior). When `> 0`,
    /// the output path is treated as a directory and pairs are written as
    /// `chrom=<C>/part-NNNN.parquet` shards, rolling a new shard file every
    /// `partition_shard_rows` emitted rows within each chromosome.
    pub partition_shard_rows: u64,
    /// How an existing output file or `chrom=` directory is handled.
    /// Default is [`WriteMode::ErrorIfExists`]. Claims are written only for
    /// [`WriteMode::AppendSkipExisting`].
    pub write_mode: empiroar_storage::WriteMode,
    /// When `true`, emit throttled progress log lines (percent complete plus a
    /// linear time-remaining estimate) as the genome-wide window scan advances.
    /// `false` (default) keeps the historical silent behavior.
    pub report_progress: bool,
    /// Minimum seconds between progress log lines. `0` uses the built-in
    /// default. Ignored when `report_progress` is `false`.
    pub progress_interval_secs: u64,
    /// Dataset genotype storage contract, derived from `metadata.json`
    /// (`minor_allele_encoded` / `reference_used`). Determines, per variant,
    /// whether the stored ALT slot differs from the original ALT allele
    /// (`DatasetGenotypeCoding::requires_alt_complement`) so signed outputs
    /// (`r_signed` / `dprime_signed`) and the `window_dprime_signed` gate are
    /// reported relative to the *original* ALT, not the minor-encoded storage
    /// orientation (the `phase` / `aaf*` columns are likewise original-ALT
    /// derived, then framed on the subset minor allele). Defaults to
    /// [`DatasetGenotypeCoding::STANDARD`] (no complement), a no-op for
    /// non-encoded datasets. Populated by [`calculate_ld_from_parquet`] from the
    /// repository metadata.
    pub genotype_coding: DatasetGenotypeCoding,
}

impl Default for LDConfig {
    fn default() -> Self {
        Self {
            window_kb: 1_000,
            ld_window: 1_000,
            window_r2: Some(0.2),
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            metrics: LdMetrics::default(),
            num_threads: 0,
            dense_fast_path: DenseFastPath::default(),
            pack_mode: PackMode::default(),
            prefetch_depth: 0,
            decode_width: 0,
            wave_blocks: 0,
            variant_qc: SampleSetVariantQcConfig::default(),
            sample_ids: None,
            target_chromosomes: Vec::new(),
            r2_bound_skip: R2BoundSkip::Exact,
            index_targets: None,
            inter_chrom: false,
            icld_mem_budget_mib: None,
            extended_metrics: false,
            partition_shard_rows: 0,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            report_progress: false,
            progress_interval_secs: 0,
            genotype_coding: DatasetGenotypeCoding::STANDARD,
        }
    }
}

impl LDConfig {
    /// The skip mode the scan actually applies. The bound covers only the r²
    /// gate, so emitting `D'` or running without a positive `window_r2`
    /// computes every pair.
    pub fn effective_r2_bound_skip(&self) -> R2BoundSkip {
        if self.metrics == LdMetrics::R2 && self.window_r2.is_some_and(|t| t > 0.0) {
            self.r2_bound_skip
        } else {
            R2BoundSkip::Off
        }
    }

    /// Whether at least one OR emit gate is active. A pair is only ever emitted
    /// if it clears the r² gate or one of the `window_dprime*` gates; with none
    /// active the scan emits zero pairs regardless of the data. The all-by-all
    /// path sets `window_r2 = Some(0.0)`, which is an active gate.
    fn has_active_gate(&self) -> bool {
        self.window_r2.is_some()
            || (self.metrics.emits_dprime()
                && (self.window_dprime.is_some()
                    || self.window_dprime_minor.is_some()
                    || self.window_dprime_signed.is_some()))
    }

    /// Fail fast on a config that cannot emit anything. The CLI (`--all-by-all`
    /// or an explicit gate) and pyo3 constructor both require an active gate up
    /// front, so this normally never trips; the guard is the common-sink safety
    /// net that turns a gateless `LDConfig` into an error instead of silently
    /// producing an empty report.
    pub(super) fn validate_emit_gates(&self) -> io::Result<()> {
        if self.has_active_gate() {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "LD report has no active emit gate: set window_r2 or a \
             window_dprime* gate (with metrics computing D'), or pass \
             --all-by-all to emit every in-window pair",
        ))
    }
}

/// The full set of per-pair emission gates, resolved once per run from
/// [`LDConfig`], plus the derived routing flags they imply.
///
/// The r² gate (`window_r2`) and the `D'` OR gates are fully independent: each
/// is optional, and a pair is emitted if **any** active OR gate passes. When
/// only the r² gate is set the report is a classic r² window; when only a
/// `D'` gate is set r² is not consulted at all (no fragile `window_r2 = 1.0`
/// sentinel). The all-by-all path is just `window_r2 = Some(0.0)`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct EmitGates {
    /// Optional r² OR gate: `r² >= window_r2`. `None` disables it.
    window_r2: Option<f64>,
    /// Unsigned OR gate: `|D'| >= window_dprime`.
    window_dprime: Option<f64>,
    /// Minor-referenced signed OR gate: `minor_sign * |D'| >= t`.
    pub(super) window_dprime_minor: Option<f64>,
    /// ALT-referenced signed OR gate: `alt_sign * |D'| >= t`.
    window_dprime_signed: Option<f64>,
}

impl EmitGates {
    /// Resolve the gates from a run config. `D'` gates only take effect when
    /// `metrics` computes `D'`; when it does not, they are cleared so the scan
    /// behaves as a pure r² report (the r² gate is always honored).
    pub(super) fn from_config(config: &LDConfig) -> Self {
        if !config.metrics.emits_dprime() {
            return Self {
                window_r2: config.window_r2,
                ..Self::default()
            };
        }
        Self {
            window_r2: config.window_r2,
            window_dprime: config.window_dprime,
            window_dprime_minor: config.window_dprime_minor,
            window_dprime_signed: config.window_dprime_signed,
        }
    }

    /// The effective r² threshold for the r² bound skip, which is only
    /// used on the r²-only path (`metrics == R2`), where `window_r2` is always
    /// `Some`. Falls back to `0.0` if the r² gate is somehow unset.
    #[inline]
    pub(super) fn r2_skip_threshold(self) -> f64 {
        self.window_r2.unwrap_or(0.0)
    }

    /// Whether a signed covariance direction must be computed (a signed OR
    /// gate is active).
    #[inline]
    pub(super) fn needs_signed(self) -> bool {
        self.window_dprime_minor.is_some() || self.window_dprime_signed.is_some()
    }

    /// Decide whether a pair passes the combined emit rule.
    ///
    /// A pair is emitted iff it passes at least one active OR gate (the r²
    /// gate or any `window_dprime*` gate). `alt_sign` is the ALT-referenced
    /// covariance direction; `minor_sign` is the same re-referenced to the
    /// minor allele at each locus. Both are only meaningful when a signed gate
    /// is active (else `needs_signed` is false and neither signed gate is
    /// consulted).
    #[inline]
    pub(super) fn emit(self, r2: f64, d_prime: f64, alt_sign: LdSign, minor_sign: LdSign) -> bool {
        self.window_r2.is_some_and(|t| r2 >= t)
            || self.window_dprime.is_some_and(|t| d_prime >= t)
            || self
                .window_dprime_minor
                .is_some_and(|t| minor_sign.multiplier() * d_prime >= t)
            || self
                .window_dprime_signed
                .is_some_and(|t| alt_sign.multiplier() * d_prime >= t)
    }
}

#[cfg(test)]
mod emit_gates_tests {
    use super::*;

    /// r² and D' gates are independent: an unset r² gate never contributes to
    /// the OR, so a D'-only run does not implicitly admit low-r² pairs and a
    /// r²-only run does not consult D'.
    #[test]
    fn r2_gate_off_is_decided_by_dprime_alone() {
        let gates = EmitGates {
            window_r2: None,
            window_dprime: Some(0.9),
            ..EmitGates::default()
        };
        // High D' passes the D' gate regardless of (low) r².
        assert!(gates.emit(0.01, 0.95, LdSign::Positive, LdSign::Zero));
        // Low D' fails: the (absent) r² gate must not rescue it.
        assert!(!gates.emit(0.99, 0.10, LdSign::Positive, LdSign::Zero));
    }

    /// A run with only the r² gate ignores D' entirely.
    #[test]
    fn r2_only_gate_ignores_dprime() {
        let gates = EmitGates {
            window_r2: Some(0.2),
            ..EmitGates::default()
        };
        assert!(gates.emit(0.5, 0.0, LdSign::Zero, LdSign::Zero));
        assert!(!gates.emit(0.1, 1.0, LdSign::Positive, LdSign::Zero));
    }

    /// When both gates are set they combine with OR: passing either emits.
    #[test]
    fn r2_and_dprime_gates_combine_with_or() {
        let gates = EmitGates {
            window_r2: Some(0.5),
            window_dprime: Some(0.9),
            ..EmitGates::default()
        };
        // r² alone.
        assert!(gates.emit(0.6, 0.1, LdSign::Zero, LdSign::Zero));
        // D' alone.
        assert!(gates.emit(0.1, 0.95, LdSign::Positive, LdSign::Zero));
        // Neither.
        assert!(!gates.emit(0.1, 0.1, LdSign::Positive, LdSign::Zero));
    }

    /// No active gate never emits (guards against a config with no thresholds
    /// slipping through the engine).
    #[test]
    fn no_active_gate_emits_nothing() {
        let gates = EmitGates::default();
        assert!(!gates.emit(1.0, 1.0, LdSign::Positive, LdSign::Positive));
    }

    /// `validate_emit_gates` accepts any config with an active OR gate and
    /// rejects a gateless one, so `calculate_ld` fails fast instead of scanning
    /// the whole dataset only to emit nothing.
    #[test]
    fn validate_emit_gates_requires_an_active_or_gate() {
        // r² gate alone is enough.
        let r2_only = LDConfig {
            window_r2: Some(0.2),
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            ..LDConfig::default()
        };
        assert!(r2_only.has_active_gate());
        assert!(r2_only.validate_emit_gates().is_ok());

        // A D' gate alone (r² disabled) is enough when D' is computed.
        let dprime_only = LDConfig {
            window_r2: None,
            metrics: LdMetrics::R2Dprime,
            window_dprime: Some(0.5),
            ..LDConfig::default()
        };
        assert!(dprime_only.has_active_gate());
        assert!(dprime_only.validate_emit_gates().is_ok());

        // A D' gate with metrics that do not compute D' is not an active gate.
        let dprime_gate_without_dprime_metric = LDConfig {
            window_r2: None,
            metrics: LdMetrics::R2,
            window_dprime: Some(0.5),
            ..LDConfig::default()
        };
        assert!(!dprime_gate_without_dprime_metric.has_active_gate());
        let err = dprime_gate_without_dprime_metric
            .validate_emit_gates()
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        // No gate at all is rejected.
        let gateless = LDConfig {
            window_r2: None,
            metrics: LdMetrics::R2Dprime,
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            ..LDConfig::default()
        };
        assert!(!gateless.has_active_gate());
        assert!(gateless.validate_emit_gates().is_err());
    }

    /// The r²-skip threshold falls back to 0.0 when the r² gate is unset
    /// (D'-only path, where the skip is never actually enabled).
    #[test]
    fn r2_skip_threshold_defaults_to_zero_without_r2_gate() {
        let with_r2 = EmitGates {
            window_r2: Some(0.3),
            ..EmitGates::default()
        };
        assert_eq!(with_r2.r2_skip_threshold(), 0.3);
        let without = EmitGates {
            window_r2: None,
            window_dprime: Some(0.5),
            ..EmitGates::default()
        };
        assert_eq!(without.r2_skip_threshold(), 0.0);
    }
}
