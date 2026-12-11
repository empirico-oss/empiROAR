//! Sparse KING pair-count updates via inclusion-exclusion against a common class.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

use crate::king::accumulator::PairCountAccumulator;
use crate::king::kernel::{
    accumulate_codes, contribute, decode_codes, pair_index, pair_len, ALT_HOM, HET, HOM_REF,
    MISSING,
};

/// Routing threshold: sparse if at most `n / 20` samples are non-common (5%).
#[inline]
pub(crate) fn max_rare_for_sparse(n: usize) -> usize {
    n / 20
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VariantClass {
    HomCommon { c: u8, k: usize },
    MissingCommon { k: usize },
    Dense,
}

#[derive(Debug, Clone, Copy, Default)]
struct SignedCounts {
    ibs0: i64,
    hethet: i64,
    het1_hom2: i64,
    het2_hom1: i64,
    homhom: i64,
}

impl SignedCounts {
    fn from_king(c: KingCounts) -> Self {
        Self {
            ibs0: c.ibs0 as i64,
            hethet: c.hethet as i64,
            het1_hom2: c.het1_hom2 as i64,
            het2_hom1: c.het2_hom1 as i64,
            homhom: c.homhom as i64,
        }
    }
}

impl std::ops::Add for SignedCounts {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            ibs0: self.ibs0 + rhs.ibs0,
            hethet: self.hethet + rhs.hethet,
            het1_hom2: self.het1_hom2 + rhs.het1_hom2,
            het2_hom1: self.het2_hom1 + rhs.het2_hom1,
            homhom: self.homhom + rhs.homhom,
        }
    }
}

impl std::ops::Sub for SignedCounts {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            ibs0: self.ibs0 - rhs.ibs0,
            hethet: self.hethet - rhs.hethet,
            het1_hom2: self.het1_hom2 - rhs.het1_hom2,
            het2_hom1: self.het2_hom1 - rhs.het2_hom1,
            homhom: self.homhom - rhs.homhom,
        }
    }
}

impl std::ops::AddAssign for SignedCounts {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

/// Same `contribute` table as the dense kernel, as a signed increment.
fn contrib(gj: u8, gi: u8) -> SignedCounts {
    let mut c = KingCounts::default();
    contribute(gj, gi, &mut c);
    SignedCounts::from_king(c)
}

pub(crate) fn classify_codes(codes: &[u8]) -> VariantClass {
    let n = codes.len();
    let mut hist = [0usize; 4];
    for &g in codes {
        debug_assert!(g <= MISSING);
        hist[g as usize] += 1;
    }
    let mut best = HOM_REF;
    let mut best_n = hist[HOM_REF as usize];
    let mut tie = false;
    for c in [HET, ALT_HOM, MISSING] {
        let n_c = hist[c as usize];
        if n_c > best_n {
            best = c;
            best_n = n_c;
            tie = false;
        } else if n_c == best_n {
            tie = true;
        }
    }
    if tie || best == HET {
        return VariantClass::Dense;
    }
    let k = n - best_n;
    if best == MISSING {
        VariantClass::MissingCommon { k }
    } else {
        VariantClass::HomCommon { c: best, k }
    }
}

pub struct HybridAccumulator {
    n: usize,
    dense_residual: Vec<KingCounts>,
    homhom_baseline: u64,
    delta_as_lower: Vec<SignedCounts>,
    delta_as_higher: Vec<SignedCounts>,
    correction: Vec<SignedCounts>,
    codes: Vec<u8>,
    rare: Vec<(usize, u8)>,
    n_sparse: usize,
    n_dense: usize,
}

impl HybridAccumulator {
    pub fn new(n_samples: usize) -> Self {
        Self {
            n: n_samples,
            dense_residual: vec![KingCounts::default(); pair_len(n_samples)],
            homhom_baseline: 0,
            delta_as_lower: vec![SignedCounts::default(); n_samples],
            delta_as_higher: vec![SignedCounts::default(); n_samples],
            correction: vec![SignedCounts::default(); pair_len(n_samples)],
            codes: vec![HOM_REF; n_samples],
            rare: Vec::new(),
            n_sparse: 0,
            n_dense: 0,
        }
    }

    pub(crate) fn path_counts(&self) -> (usize, usize) {
        (self.n_sparse, self.n_dense)
    }

    fn collect_rare(&mut self, c: u8) {
        self.rare.clear();
        for (s, &g) in self.codes.iter().enumerate() {
            if g != c {
                self.rare.push((s, g));
            }
        }
    }

    fn accumulate_hom_common(&mut self, c: u8) {
        self.homhom_baseline += 1;
        self.collect_rare(c);
        let cc = contrib(c, c);
        for &(s, g) in &self.rare {
            self.delta_as_lower[s] += contrib(g, c) - cc;
            self.delta_as_higher[s] += contrib(c, g) - cc;
        }
        // correction = true - as_lower - as_higher + common×common
        for a in 1..self.rare.len() {
            let (hi, g_hi) = self.rare[a];
            for b in 0..a {
                let (lo, g_lo) = self.rare[b];
                let corr = contrib(g_lo, g_hi) - contrib(g_lo, c) - contrib(c, g_hi) + cc;
                self.correction[pair_index(hi, lo)] += corr;
            }
        }
    }

    fn accumulate_missing_common(&mut self) {
        self.collect_rare(MISSING);
        for a in 1..self.rare.len() {
            let (hi, g_hi) = self.rare[a];
            for b in 0..a {
                let (lo, g_lo) = self.rare[b];
                self.correction[pair_index(hi, lo)] += contrib(g_lo, g_hi);
            }
        }
    }
}

fn fold_i64(base: u64, parts: [i64; 4]) -> u64 {
    let v = base as i64 + parts[0] + parts[1] + parts[2] + parts[3];
    debug_assert!(v >= 0, "negative king count {v}");
    v as u64
}

impl PairCountAccumulator for HybridAccumulator {
    fn accumulate_variant(&mut self, geno: &ETXRoaringGenotype) {
        if self.n < 2 {
            return;
        }
        decode_codes(geno, self.n, &mut self.codes);
        let max_rare = max_rare_for_sparse(self.n);
        match classify_codes(&self.codes) {
            VariantClass::HomCommon { c, k } if k <= max_rare => {
                self.n_sparse += 1;
                self.accumulate_hom_common(c);
            }
            VariantClass::MissingCommon { k } if k <= max_rare => {
                self.n_sparse += 1;
                self.accumulate_missing_common();
            }
            _ => {
                self.n_dense += 1;
                accumulate_codes(&self.codes, self.n, &mut self.dense_residual);
            }
        }
    }

    fn finish(self) -> Vec<KingCounts> {
        let mut out = self.dense_residual;
        let n = self.n;
        let baseline = self.homhom_baseline;
        for i in 1..n {
            let d_hi = self.delta_as_higher[i];
            for j in 0..i {
                let p = pair_index(i, j);
                let d_lo = self.delta_as_lower[j];
                let corr = self.correction[p];
                let dst = &mut out[p];
                dst.ibs0 = fold_i64(dst.ibs0, [0, d_lo.ibs0, d_hi.ibs0, corr.ibs0]);
                dst.hethet = fold_i64(dst.hethet, [0, d_lo.hethet, d_hi.hethet, corr.hethet]);
                dst.het1_hom2 = fold_i64(
                    dst.het1_hom2,
                    [0, d_lo.het1_hom2, d_hi.het1_hom2, corr.het1_hom2],
                );
                dst.het2_hom1 = fold_i64(
                    dst.het2_hom1,
                    [0, d_lo.het2_hom1, d_hi.het2_hom1, corr.het2_hom1],
                );
                dst.homhom = fold_i64(
                    dst.homhom,
                    [baseline as i64, d_lo.homhom, d_hi.homhom, corr.homhom],
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_one_het_rest_hom_ref() {
        let mut codes = vec![HOM_REF; 10];
        codes[7] = HET;
        assert_eq!(
            classify_codes(&codes),
            VariantClass::HomCommon { c: HOM_REF, k: 1 }
        );
    }

    #[test]
    fn classify_majority_missing_is_missing_common() {
        let mut codes = vec![HOM_REF; 10];
        for c in codes.iter_mut().take(6) {
            *c = MISSING;
        }
        assert!(6 > 10 / 20);
        assert_eq!(classify_codes(&codes), VariantClass::MissingCommon { k: 4 });
    }

    #[test]
    fn classify_het_hom_tie_is_dense() {
        let mut codes = vec![HOM_REF; 10];
        for c in codes.iter_mut().take(5) {
            *c = HET;
        }
        assert_eq!(classify_codes(&codes), VariantClass::Dense);
    }

    #[test]
    fn classify_all_hom_ref_is_hom_common_k0() {
        let codes = vec![HOM_REF; 10];
        assert_eq!(
            classify_codes(&codes),
            VariantClass::HomCommon { c: HOM_REF, k: 0 }
        );
    }

    #[test]
    fn max_rare_for_sparse_is_n_over_20() {
        assert_eq!(max_rare_for_sparse(10), 0);
        assert_eq!(max_rare_for_sparse(19), 0);
        assert_eq!(max_rare_for_sparse(20), 1);
        assert_eq!(max_rare_for_sparse(100), 5);
    }
}
