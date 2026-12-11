//! Region assembly: per-ancestry summary statistics and LD into engine inputs.
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.
//!
//! Mirrors `dataset::load` in `data.cpp` with empiroar inputs:
//! - an ancestry's LD panel is the region's variants that are polymorphic in
//!   its samples with MAF at or above the threshold (the reference shells out
//!   to `plink --maf` before `plink --r`);
//! - a variant enters the model when, in at least one ancestry, it is in that
//!   panel and has summary statistics;
//! - both are decided from allele counts alone ([`select`]), so LD is then
//!   computed only among the model variants in each panel
//!   ([`RegionSelection::assemble`]);
//! - variants are ordered by `(position, variant_id)`, the reference's default
//!   `--key_by 2` ordering, so arithmetic order matches the binary;
//! - `beta_std = z / sqrt(N)` with one `N` per ancestry.
//!
//! GWAS rows and LD both come from the same roar dataset and are both
//! referenced to ALT, so no allele matching is needed; a row whose effect
//! orientation is unknown is an error rather than a guess.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use empiroar_ld::{SignedLdMatrix, VariantSubsetStats};
use empiroar_sumstats::{EffectOrientation, SumstatRow};
use statrs::distribution::{ContinuousCDF, Normal};

use super::inputs::{SusiexInputError, SusiexInputs};

/// Where the per-variant z statistic comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZScoreSource {
    /// `beta / se`. What SuSiEx computes from its input columns.
    BetaSe,
    /// `sign(beta) * |Phi^-1(p / 2)|`. Uses the headline p-value when it does
    /// not come from `beta / se` (Fisher's exact).
    SignedP,
}

impl ZScoreSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BetaSe => "beta-se",
            Self::SignedP => "signed-p",
        }
    }
}

/// How the single per-ancestry GWAS sample size `N` is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleSizeMode {
    /// Largest `n_samples` among the region's rows.
    Max,
    /// `4 / (1 / N_cases + 1 / N_controls)` from the largest case and control
    /// counts among the region's rows. Binary traits only.
    Effective,
}

impl SampleSizeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Max => "max",
            Self::Effective => "effective",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssembleOptions {
    /// Per-ancestry LD-panel MAF floor (reference default 0.005).
    pub maf: f64,
    pub z_source: ZScoreSource,
    pub sample_size: SampleSizeMode,
    /// Binary traits: flag variants whose case EMAC (estimated minor-allele
    /// count among cases, `2 * n_cases * MAF`) is below this.
    pub low_case_emac: f64,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            maf: 0.005,
            z_source: ZScoreSource::BetaSe,
            sample_size: SampleSizeMode::Max,
            low_case_emac: 10.0,
        }
    }
}

/// A variant of the region's candidate list.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionVariant {
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    pub ref_allele: Arc<str>,
    pub alt_allele: Arc<str>,
}

/// One ancestry's region data before any LD is computed.
pub struct AncestryPanelInput<'a> {
    pub sample_set_id: &'a str,
    pub rows: &'a [SumstatRow],
    /// Aligned with the candidate list from [`candidate_variants`]: each
    /// candidate's allele summary in this ancestry's LD samples, `None` where
    /// it is absent or constant there.
    pub stats: &'a [Option<VariantSubsetStats>],
}

/// Per-ancestry assembly facts, recorded in run metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct AncestryAssembly {
    pub sample_set_id: String,
    pub n_gwas: u32,
    pub n_sumstat_rows: usize,
    /// Candidates polymorphic in this ancestry with MAF at or above the floor.
    pub n_panel: usize,
    /// Candidates polymorphic in this ancestry but below the MAF floor.
    pub n_maf_filtered: usize,
    /// Model variants with both LD and summary statistics here.
    pub n_present: usize,
    /// Rows dropped because their z is not finite (a NaN p-value under
    /// `--zscore-source signed-p`).
    pub n_nonfinite_z: usize,
    /// Binary traits: model variants present here whose case EMAC is below
    /// [`AssembleOptions::low_case_emac`].
    pub low_case_emac: Vec<Arc<str>>,
}

/// A GWAS row's effect, referenced to the ALT allele.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GwasEffect {
    pub beta: f64,
    pub se: f64,
    pub p_value: f64,
    pub n_samples: u32,
}

/// Engine inputs plus what the writers and the SuSiEx export need.
#[derive(Debug, Clone)]
pub struct AssembledRegion {
    /// Model variants in engine order.
    pub variants: Vec<RegionVariant>,
    pub inputs: SusiexInputs,
    pub ancestries: Vec<AncestryAssembly>,
    /// `[k][j]`: model variant `j` is in ancestry `k`'s LD panel.
    pub in_panel: Vec<Vec<bool>>,
    /// `[k][j]`: allele summary in ancestry `k`'s LD samples; `None` where the
    /// variant is absent or constant there.
    pub panel_stats: Vec<Vec<Option<VariantSubsetStats>>>,
    /// `[k][j]`: ancestry `k`'s GWAS row, whether or not the variant is in its
    /// panel; `None` where it has no row.
    pub gwas: Vec<Vec<Option<GwasEffect>>>,
    /// `[k][j]`: the z statistic fed to the model (0 where absent).
    pub z: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssembleError {
    DuplicateVariant {
        sample_set_id: String,
        variant_id: String,
    },
    ConflictingLocus {
        variant_id: String,
    },
    UnknownEffectOrientation {
        sample_set_id: String,
        variant_id: String,
    },
    StatsLengthMismatch {
        sample_set_id: String,
    },
    LdOrderMismatch {
        sample_set_id: String,
    },
    NoCaseControlCounts {
        sample_set_id: String,
    },
    NoSumstats {
        sample_set_id: String,
    },
    NoModelVariants,
    NoPresentVariants {
        sample_set_id: String,
    },
    Inputs(SusiexInputError),
}

impl fmt::Display for AssembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateVariant {
                sample_set_id,
                variant_id,
            } => write!(
                f,
                "sample set '{sample_set_id}': variant '{variant_id}' has more than one summary-statistics row"
            ),
            Self::ConflictingLocus { variant_id } => write!(
                f,
                "variant '{variant_id}' has different chromosome, position or alleles across sample sets"
            ),
            Self::UnknownEffectOrientation {
                sample_set_id,
                variant_id,
            } => write!(
                f,
                "sample set '{sample_set_id}': variant '{variant_id}' does not state whether its effect allele is ALT or REF"
            ),
            Self::StatsLengthMismatch { sample_set_id } => write!(
                f,
                "sample set '{sample_set_id}': LD-panel allele statistics are not aligned with the region's candidate variants"
            ),
            Self::LdOrderMismatch { sample_set_id } => write!(
                f,
                "sample set '{sample_set_id}': LD matrix is not over the variants selected for its panel"
            ),
            Self::NoCaseControlCounts { sample_set_id } => write!(
                f,
                "sample set '{sample_set_id}': effective sample size needs n_cases and n_controls"
            ),
            Self::NoSumstats { sample_set_id } => write!(
                f,
                "sample set '{sample_set_id}': no summary statistics in the region"
            ),
            Self::NoModelVariants => write!(
                f,
                "no variant in the region has both LD and summary statistics in any sample set"
            ),
            Self::NoPresentVariants { sample_set_id } => write!(
                f,
                "sample set '{sample_set_id}': no model variant has both LD and summary statistics here \
                 (all monomorphic, below --maf or without a GWAS row in this sample set); \
                 every sample set must contribute to the fit"
            ),
            Self::Inputs(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AssembleError {}

/// The union of every ancestry's summary-statistics variants, ordered by
/// `(position, variant_id)`. Build each ancestry's LD over this list.
pub fn candidate_variants(rows: &[&[SumstatRow]]) -> Result<Vec<RegionVariant>, AssembleError> {
    let mut by_id: HashMap<Arc<str>, RegionVariant> = HashMap::new();
    for ancestry in rows {
        for row in ancestry.iter() {
            let (ref_allele, alt_allele) = ref_alt(row);
            let variant = RegionVariant {
                variant_id: Arc::clone(&row.variant_id),
                chrom: Arc::clone(&row.chrom),
                position: row.position,
                ref_allele,
                alt_allele,
            };
            match by_id.get(&row.variant_id) {
                Some(existing) if *existing != variant => {
                    return Err(AssembleError::ConflictingLocus {
                        variant_id: row.variant_id.to_string(),
                    });
                }
                Some(_) => {}
                None => {
                    by_id.insert(Arc::clone(&row.variant_id), variant);
                }
            }
        }
    }
    let mut variants: Vec<RegionVariant> = by_id.into_values().collect();
    variants.sort_by(|a, b| {
        a.position
            .cmp(&b.position)
            .then_with(|| a.variant_id.as_bytes().cmp(b.variant_id.as_bytes()))
    });
    Ok(variants)
}

/// Allele frequency for case EMAC.
///
/// `eaf` is the effect-allele frequency, which is the REF frequency when the
/// effect is oriented to REF. Case EMAC uses MAF (`min(f, 1 - f)`), so either
/// orientation yields the same count when `eaf` is a frequency in `[0, 1]`.
/// A missing, non-finite, or out-of-range `eaf` is ignored in favor of the
/// panel ALT frequency; if that is also missing the frequency is 0.
fn case_emac_frequency(eaf: Option<f64>, alt_freq: Option<f64>) -> f64 {
    match eaf {
        Some(freq) if freq.is_finite() && (0.0..=1.0).contains(&freq) => freq,
        _ => alt_freq.unwrap_or(0.0),
    }
}

/// `(REF, ALT)` of a row whose effect orientation is known; unknown
/// orientation is rejected by [`assemble`], so the fallback is never used for
/// a model variant.
fn ref_alt(row: &SumstatRow) -> (Arc<str>, Arc<str>) {
    let effect: Arc<str> = Arc::from(row.alleles.effect().as_str());
    let other: Arc<str> = Arc::from(row.alleles.other().as_str());
    match row.effect_orientation {
        Some(EffectOrientation::Ref) => (effect, other),
        _ => (other, effect),
    }
}

/// One ancestry after selection: its rows by candidate, its LD panel, and N.
struct SelectedAncestry<'a> {
    sample_set_id: &'a str,
    n_rows: usize,
    rows: Vec<Option<(&'a SumstatRow, f64)>>,
    stats: &'a [Option<VariantSubsetStats>],
    in_panel: Vec<bool>,
    n_maf_filtered: usize,
    n_nonfinite_z: usize,
    n_gwas: u32,
}

/// A region's model variants and per-ancestry LD panels, decided from allele
/// counts before any LD is computed.
pub struct RegionSelection<'a> {
    candidates: &'a [RegionVariant],
    ancestries: Vec<SelectedAncestry<'a>>,
    /// Candidate indices of the model variants, in candidate order.
    model: Vec<usize>,
    low_case_emac: f64,
}

/// Choose each ancestry's LD panel (polymorphic, MAF at or above the floor)
/// and the model variants (in some ancestry's panel with a GWAS row there).
pub fn select<'a>(
    candidates: &'a [RegionVariant],
    ancestries: &[AncestryPanelInput<'a>],
    options: &AssembleOptions,
) -> Result<RegionSelection<'a>, AssembleError> {
    let n_candidates = candidates.len();
    let index: HashMap<&str, usize> = candidates
        .iter()
        .enumerate()
        .map(|(i, v)| (v.variant_id.as_ref(), i))
        .collect();

    let mut selected = Vec::with_capacity(ancestries.len());
    for ancestry in ancestries {
        let id = ancestry.sample_set_id;
        if ancestry.rows.is_empty() {
            return Err(AssembleError::NoSumstats {
                sample_set_id: id.to_string(),
            });
        }
        if ancestry.stats.len() != n_candidates {
            return Err(AssembleError::StatsLengthMismatch {
                sample_set_id: id.to_string(),
            });
        }
        let n_gwas = sample_size(ancestry.rows, options.sample_size, id)?;
        let mut rows = vec![None; n_candidates];
        let mut n_nonfinite_z = 0;
        for row in ancestry.rows {
            let z = oriented_z(row, options.z_source).ok_or_else(|| {
                AssembleError::UnknownEffectOrientation {
                    sample_set_id: id.to_string(),
                    variant_id: row.variant_id.to_string(),
                }
            })?;
            let slot = &mut rows[index[row.variant_id.as_ref()]];
            if slot.is_some() {
                return Err(AssembleError::DuplicateVariant {
                    sample_set_id: id.to_string(),
                    variant_id: row.variant_id.to_string(),
                });
            }
            if z.is_finite() {
                *slot = Some((row, z));
            } else {
                n_nonfinite_z += 1;
            }
        }
        let mut n_maf_filtered = 0;
        let in_panel = ancestry
            .stats
            .iter()
            .map(|stats| match stats {
                Some(s) if s.alt_freq.min(1.0 - s.alt_freq) >= options.maf => true,
                Some(_) => {
                    n_maf_filtered += 1;
                    false
                }
                None => false,
            })
            .collect();
        selected.push(SelectedAncestry {
            sample_set_id: id,
            n_rows: ancestry.rows.len(),
            rows,
            stats: ancestry.stats,
            in_panel,
            n_maf_filtered,
            n_nonfinite_z,
            n_gwas,
        });
    }

    let model: Vec<usize> = (0..n_candidates)
        .filter(|&c| {
            selected
                .iter()
                .any(|a| a.in_panel[c] && a.rows[c].is_some())
        })
        .collect();
    if model.is_empty() {
        return Err(AssembleError::NoModelVariants);
    }
    Ok(RegionSelection {
        candidates,
        ancestries: selected,
        model,
        low_case_emac: options.low_case_emac,
    })
}

impl RegionSelection<'_> {
    /// Model variants: the dimension of every ancestry's LD matrix.
    pub fn n_variants(&self) -> usize {
        self.model.len()
    }

    /// The variants ancestry `k`'s LD must cover, in model order: the model
    /// variants in its panel. LD among other variants is never read.
    pub fn ld_variants(&self, k: usize) -> Vec<Arc<str>> {
        let panel = &self.ancestries[k].in_panel;
        self.model
            .iter()
            .filter(|&&c| panel[c])
            .map(|&c| Arc::clone(&self.candidates[c].variant_id))
            .collect()
    }

    /// Build the engine inputs. `ld_for(k, ids)` returns ancestry `k`'s LD
    /// over exactly `ids` ([`Self::ld_variants`]); each matrix is dropped once
    /// copied into the model's `p x p` layout.
    pub fn assemble(
        self,
        mut ld_for: impl FnMut(usize, &[Arc<str>]) -> SignedLdMatrix,
    ) -> Result<AssembledRegion, AssembleError> {
        let p = self.model.len();
        let k_count = self.ancestries.len();
        let mut ld = Vec::with_capacity(k_count);
        let mut beta = Vec::with_capacity(k_count);
        let mut p_value = Vec::with_capacity(k_count);
        let mut present = Vec::with_capacity(k_count);
        let mut n_gwas = Vec::with_capacity(k_count);
        let mut in_panel = Vec::with_capacity(k_count);
        let mut panel_stats = Vec::with_capacity(k_count);
        let mut gwas = Vec::with_capacity(k_count);
        let mut zs = Vec::with_capacity(k_count);
        let mut summaries = Vec::with_capacity(k_count);

        for (k, ancestry) in self.ancestries.iter().enumerate() {
            let ld_ids = self.ld_variants(k);
            let panel_ld = ld_for(k, &ld_ids);
            if panel_ld.variant_ids() != ld_ids.as_slice() {
                return Err(AssembleError::LdOrderMismatch {
                    sample_set_id: ancestry.sample_set_id.to_string(),
                });
            }
            let mut slot = Vec::with_capacity(p);
            let mut next = 0;
            for &c in &self.model {
                slot.push(ancestry.in_panel[c].then(|| {
                    next += 1;
                    next - 1
                }));
            }
            let mut matrix = vec![0f32; p * p];
            for i in 0..p {
                matrix[i * p + i] = 1.0;
                let Some(a) = slot[i] else { continue };
                let row = panel_ld.row(a);
                for (j, s) in slot.iter().enumerate() {
                    if let (true, Some(b)) = (j != i, s) {
                        matrix[i * p + j] = row[*b];
                    }
                }
            }
            drop(panel_ld);

            let sqrt_n = f64::from(ancestry.n_gwas).sqrt();
            let mut b = vec![0.0; p];
            let mut pv = vec![1.0; p];
            let mut pres = vec![false; p];
            let mut z_used = vec![0.0; p];
            let mut low_case_emac = Vec::new();
            for (j, &c) in self.model.iter().enumerate() {
                let Some((row, z)) = ancestry.rows[c] else {
                    continue;
                };
                if !ancestry.in_panel[c] {
                    continue;
                }
                pres[j] = true;
                z_used[j] = z;
                b[j] = z / sqrt_n;
                pv[j] = row.p_value;
                if let Some(cases) = row.n_cases {
                    let freq = case_emac_frequency(row.eaf, ancestry.stats[c].map(|s| s.alt_freq));
                    let case_emac = 2.0 * f64::from(cases) * freq.min(1.0 - freq);
                    if case_emac < self.low_case_emac {
                        low_case_emac.push(Arc::clone(&row.variant_id));
                    }
                }
            }
            let n_present = pres.iter().filter(|v| **v).count();
            if n_present == 0 {
                return Err(AssembleError::NoPresentVariants {
                    sample_set_id: ancestry.sample_set_id.to_string(),
                });
            }
            summaries.push(AncestryAssembly {
                sample_set_id: ancestry.sample_set_id.to_string(),
                n_gwas: ancestry.n_gwas,
                n_sumstat_rows: ancestry.n_rows,
                n_panel: ancestry.in_panel.iter().filter(|v| **v).count(),
                n_maf_filtered: ancestry.n_maf_filtered,
                n_present,
                n_nonfinite_z: ancestry.n_nonfinite_z,
                low_case_emac,
            });
            in_panel.push(self.model.iter().map(|&c| ancestry.in_panel[c]).collect());
            panel_stats.push(self.model.iter().map(|&c| ancestry.stats[c]).collect());
            gwas.push(
                self.model
                    .iter()
                    .map(|&c| ancestry.rows[c].map(|(row, _)| alt_effect(row)))
                    .collect(),
            );
            ld.push(matrix);
            beta.push(b);
            p_value.push(pv);
            present.push(pres);
            n_gwas.push(ancestry.n_gwas);
            zs.push(z_used);
        }

        let inputs =
            SusiexInputs::new(ld, beta, p_value, present, n_gwas).map_err(AssembleError::Inputs)?;
        Ok(AssembledRegion {
            variants: self
                .model
                .iter()
                .map(|&c| self.candidates[c].clone())
                .collect(),
            inputs,
            ancestries: summaries,
            in_panel,
            panel_stats,
            gwas,
            z: zs,
        })
    }
}

/// The row's effect for the ALT allele. Rows of unknown orientation never
/// reach a model variant ([`select`] rejects them).
fn alt_effect(row: &SumstatRow) -> GwasEffect {
    let sign = match row.effect_orientation {
        Some(EffectOrientation::Ref) => -1.0,
        _ => 1.0,
    };
    GwasEffect {
        beta: sign * row.beta,
        se: row.se,
        p_value: row.p_value,
        n_samples: row.n_samples,
    }
}

fn sample_size(
    rows: &[SumstatRow],
    mode: SampleSizeMode,
    sample_set_id: &str,
) -> Result<u32, AssembleError> {
    match mode {
        SampleSizeMode::Max => Ok(rows.iter().map(|r| r.n_samples).max().unwrap_or(0)),
        SampleSizeMode::Effective => {
            let cases = rows.iter().filter_map(|r| r.n_cases).max();
            let controls = rows.iter().filter_map(|r| r.n_controls).max();
            match (cases, controls) {
                (Some(ca), Some(co)) if ca > 0 && co > 0 => {
                    let n_eff = 4.0 / (1.0 / f64::from(ca) + 1.0 / f64::from(co));
                    Ok(n_eff.round() as u32)
                }
                _ => Err(AssembleError::NoCaseControlCounts {
                    sample_set_id: sample_set_id.to_string(),
                }),
            }
        }
    }
}

/// The row's z statistic for the ALT allele, or `None` when the source does
/// not say which allele its effect refers to.
fn oriented_z(row: &SumstatRow, source: ZScoreSource) -> Option<f64> {
    let sign = match row.effect_orientation? {
        EffectOrientation::Alt => 1.0,
        EffectOrientation::Ref => -1.0,
    };
    let z = match source {
        ZScoreSource::BetaSe => row.beta / row.se,
        ZScoreSource::SignedP => {
            let direction = if row.beta > 0.0 {
                1.0
            } else if row.beta < 0.0 {
                -1.0
            } else {
                0.0
            };
            direction * abs_z_from_p(row.p_value)
        }
    };
    Some(sign * z)
}

/// `|Phi^-1(p / 2)|`, computed in the lower tail so small p keep precision.
fn abs_z_from_p(p: f64) -> f64 {
    if p.is_nan() {
        // `clamp` keeps NaN, and `inverse_cdf` panics on it.
        return f64::NAN;
    }
    let normal = Normal::standard();
    let half = (p / 2.0).clamp(f64::MIN_POSITIVE, 0.5);
    -normal.inverse_cdf(half)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs_z_from_p_round_trips_known_quantiles() {
        assert!((abs_z_from_p(0.05) - 1.959_963_984_540_054).abs() < 1e-9);
        assert!((abs_z_from_p(5e-8) - 5.451_310_349_265_2).abs() < 1e-6);
        assert_eq!(abs_z_from_p(1.0), 0.0);
        assert!(abs_z_from_p(0.0).is_finite());
        assert!(abs_z_from_p(f64::NAN).is_nan());
    }
}
