//! Summary-statistics fine-mapping.
//!
//! [`susiex`] is a faithful port of SuSiEx (Yuan et al. 2024), the
//! multi-ancestry Sum of Single Effects model: one causal variant per effect,
//! shared across ancestries, with independent per-ancestry effect sizes.

mod error;
pub mod region;
pub mod susiex;

pub use error::FinemapError;
