//! Assembled per-region inputs to the SuSiEx engine.
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.

use std::fmt;

/// One region, `K` ancestries over a shared variant list of length `p`.
///
/// Per ancestry `k` and variant `j`:
/// - `beta[k][j]` is the standardized effect `z / sqrt(N_k)`;
/// - `p_value[k][j]` is the GWAS p-value (purity / `pth` filtering only);
/// - `present[k][j]` says the variant has both LD and summary statistics in
///   that ancestry. Absent entries are forced to `beta = 0`, `p = 1`.
/// - `ld[k]` is the row-major `p x p` signed correlation matrix. A variant
///   missing from ancestry `k`'s LD panel must carry a zero row and column; a
///   variant in the panel keeps its LD even when its summary statistics are
///   missing, as `data.cpp` does. The diagonal is forced to 1 and NaN to 0.
#[derive(Debug, Clone)]
pub struct SusiexInputs {
    pub(crate) n_variants: usize,
    pub(crate) ld: Vec<Vec<f32>>,
    pub(crate) beta: Vec<Vec<f64>>,
    pub(crate) p_value: Vec<Vec<f64>>,
    pub(crate) present: Vec<Vec<bool>>,
    pub(crate) n_gwas: Vec<u32>,
    pub(crate) tau_sq: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SusiexInputError {
    NoAncestries,
    NoVariants,
    ShapeMismatch {
        ancestry: usize,
        field: &'static str,
        expected: usize,
        found: usize,
    },
    ZeroSampleSize {
        ancestry: usize,
    },
    NonFiniteBeta {
        ancestry: usize,
        variant: usize,
    },
    NoSignal {
        ancestry: usize,
    },
}

impl fmt::Display for SusiexInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAncestries => write!(f, "SuSiEx needs at least one ancestry"),
            Self::NoVariants => write!(f, "SuSiEx region has no variants"),
            Self::ShapeMismatch {
                ancestry,
                field,
                expected,
                found,
            } => write!(
                f,
                "ancestry {ancestry}: `{field}` has {found} entries, expected {expected}"
            ),
            Self::ZeroSampleSize { ancestry } => {
                write!(f, "ancestry {ancestry}: GWAS sample size is zero")
            }
            Self::NonFiniteBeta { ancestry, variant } => write!(
                f,
                "ancestry {ancestry}: standardized effect for variant {variant} is not finite"
            ),
            Self::NoSignal { ancestry } => write!(
                f,
                "ancestry {ancestry}: every standardized effect is zero, so the prior variance tau_sq is zero"
            ),
        }
    }
}

impl std::error::Error for SusiexInputError {}

impl SusiexInputs {
    /// Validate shapes and derive `tau_sq[k] = max_j beta[k][j]^2`, the fixed
    /// prior effect variance SuSiEx uses (never re-estimated).
    pub fn new(
        ld: Vec<Vec<f32>>,
        mut beta: Vec<Vec<f64>>,
        mut p_value: Vec<Vec<f64>>,
        present: Vec<Vec<bool>>,
        n_gwas: Vec<u32>,
    ) -> Result<Self, SusiexInputError> {
        let k = beta.len();
        if k == 0 {
            return Err(SusiexInputError::NoAncestries);
        }
        let p = beta[0].len();
        if p == 0 {
            return Err(SusiexInputError::NoVariants);
        }
        let check = |ancestry, field, expected, found| {
            if expected == found {
                Ok(())
            } else {
                Err(SusiexInputError::ShapeMismatch {
                    ancestry,
                    field,
                    expected,
                    found,
                })
            }
        };
        check(0, "ld", k, ld.len())?;
        check(0, "p_value", k, p_value.len())?;
        check(0, "present", k, present.len())?;
        check(0, "n_gwas", k, n_gwas.len())?;
        let mut ld = ld;
        let mut tau_sq = vec![0.0; k];
        for a in 0..k {
            check(a, "beta", p, beta[a].len())?;
            check(a, "p_value", p, p_value[a].len())?;
            check(a, "present", p, present[a].len())?;
            check(a, "ld", p * p, ld[a].len())?;
            if n_gwas[a] == 0 {
                return Err(SusiexInputError::ZeroSampleSize { ancestry: a });
            }
            for j in 0..p {
                if present[a][j] {
                    if !beta[a][j].is_finite() {
                        return Err(SusiexInputError::NonFiniteBeta {
                            ancestry: a,
                            variant: j,
                        });
                    }
                } else {
                    beta[a][j] = 0.0;
                    p_value[a][j] = 1.0;
                }
                let beta2 = beta[a][j] * beta[a][j];
                if beta2 > tau_sq[a] {
                    tau_sq[a] = beta2;
                }
            }
            if tau_sq[a] == 0.0 {
                return Err(SusiexInputError::NoSignal { ancestry: a });
            }
            let matrix = &mut ld[a];
            for i in 0..p {
                for j in 0..p {
                    let v = &mut matrix[i * p + j];
                    if i == j {
                        *v = 1.0;
                    } else if v.is_nan() {
                        *v = 0.0;
                    }
                }
            }
        }
        Ok(Self {
            n_variants: p,
            ld,
            beta,
            p_value,
            present,
            n_gwas,
            tau_sq,
        })
    }

    pub fn n_variants(&self) -> usize {
        self.n_variants
    }

    pub fn n_ancestries(&self) -> usize {
        self.beta.len()
    }

    pub fn tau_sq(&self) -> &[f64] {
        &self.tau_sq
    }

    pub fn n_gwas(&self) -> &[u32] {
        &self.n_gwas
    }

    pub fn is_present(&self, ancestry: usize, variant: usize) -> bool {
        self.present[ancestry][variant]
    }

    pub fn beta(&self, ancestry: usize) -> &[f64] {
        &self.beta[ancestry]
    }

    pub fn p_value(&self, ancestry: usize) -> &[f64] {
        &self.p_value[ancestry]
    }

    /// Row-major `p x p` LD after the diagonal and NaN normalization.
    pub fn ld(&self, ancestry: usize) -> &[f32] {
        &self.ld[ancestry]
    }

    #[inline]
    pub(crate) fn ld_row(&self, ancestry: usize, variant: usize) -> &[f32] {
        let p = self.n_variants;
        &self.ld[ancestry][variant * p..(variant + 1) * p]
    }
}
