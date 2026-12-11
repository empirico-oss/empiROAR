//! Dense KING-robust kinship (Manichaikul et al. 2010).
//!
//! Pairwise genotype-class counts are accumulated over streamed Roar variants
//! and converted to the between-family KING-robust estimator. Table, matrix,
//! and cutoff outputs interoperate with PLINK 2 `--make-king-table` /
//! `--make-king` / `--king-cutoff` result shapes.

mod accumulator;
mod bitplane;
pub mod config;
pub(crate) mod counts32;
pub mod entities;
mod kernel;
mod output;
pub(crate) mod parameter_report;
mod resident;
mod run;
mod simd;
mod sparse;
mod sparse_scan;
mod stripe;
mod triangle;

#[cfg(feature = "king-bench")]
pub use accumulator::{DenseAccumulator, PairCountAccumulator};

#[cfg(feature = "king-bench")]
pub use counts32::{KingCountsU32, KING_COUNTS_U32_BYTES};
#[cfg(feature = "king-bench")]
pub use kernel::{accumulate_block, accumulate_variant, pair_len};
#[cfg(feature = "king-bench")]
pub use sparse::HybridAccumulator;
#[cfg(feature = "king-bench")]
pub use stripe::bench::{scan_stripes, StripeEmit, StripeEngineOutput, STRIPE_RECORD_BYTES};

pub(crate) use run::execute_king;
