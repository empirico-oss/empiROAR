//! Generating synthetic cohorts from an msprime/tskit tree sequence.
//!
//! A prototype behind [`empiroar_experimental`]. Everything here is subject to
//! that crate's stability contract: schemas, entry points, CLI flags and the
//! existence of the prototype may all change without a deprecation cycle.
//!
//! Reading the tree sequence is not here. [`empiroar_trees`] owns the plan, the
//! decode, the [`GenotypeBatchSource`] over a `.trees` file and the fingerprinted
//! reference report, and it is a stable format crate outside the experimental
//! boundary. What is left here is the part that is genuinely a prototype: *drawing*
//! a synthetic reference, and masking a written dataset.
//!
//! Writing the dataset is not here either. The split freed `empiroar-convert` to
//! gain a `--from trees` direction — this crate depends on convert, so a reader
//! living here could only have been reached by closing a cycle — and once that
//! existed, `trees_to_roar` had no reason to keep its own copy of the ingest.
//! It is a projection onto a `ConvertConfig` and a call.
//!
//! # The three operations
//!
//! * `reference_from_tree` — a synthetic reference FASTA and `.fai` covering the
//!   sites a tree sequence contains, with a minority of sites made alt-major so
//!   the alignment path is genuinely exercised.
//! * `trees_to_roar` — the tree sequence, optionally aligned against that
//!   reference, written as a ROAR dataset. A thin delegation to
//!   `empiroar-convert`'s `--from trees` ingest; only the config and the result
//!   document are this crate's.
//! * `add_missingness` — a ROAR dataset rewritten with a seeded missingness mask.
//!
//! [`pipeline::cohort`] runs all three in order over one shared plan.
//!
//! # Module boundaries
//!
//! * [`align`] is the write stack for the *rewrite* alone. The ingest composes
//!   convert's stack instead, which is the same
//!   composition every other `--from` reaches. What is left is deliberately not
//!   folded into convert either — see that module: a mask is destructive over an
//!   ordinary `.roar` dataset, so `convert --inject-missingness` would be one typo
//!   away from corrupting a real cohort.
//! * [`mod@reference`] is split by role: `policy` picks the alt-major sites, `fasta`
//!   writes the `.fasta`/`.fai` pair. The fingerprinted hand-off between the two
//!   passes is [`empiroar_trees::reference_report`], because what it fingerprints is
//!   a plan.
//! * [`missingness`] draws the mask. Its cost is the number of genotypes actually
//!   masked, not the cohort size, for the same reason nothing in the read path is
//!   `O(num_samples)` per site.
//! * [`pipeline`] composes, and contains no conversion logic of its own. It is also
//!   the crate's entire public entry surface: `pyo3-empiroar-simulation` deserialises
//!   a config into one of its structs and calls the matching function, and there is
//!   no other caller.
//!
//! [`empiroar_experimental`]: https://github.com/empirico-oss/empiroar
//! [`GenotypeBatchSource`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource

/// Assert at compile time that a type is `Send + Sync`.
///
/// Used where the property is load-bearing rather than incidental: the source
/// this crate hands to the writer must be `Sync`, and the reason it can be is
/// that tskit asserts it for `TreeSequence`. A regression there should fail the
/// build at the type that depends on it.
///
/// A copy of [`empiroar_trees`]'s, deliberately. Exporting a six-line compile-time
/// assertion across a crate boundary would put a macro in that crate's public API
/// for the sake of not repeating six lines.
macro_rules! static_assert_send_sync {
    ($t:ty) => {
        const _: fn() = || {
            fn assert_send_sync<T: Send + Sync + ?Sized>() {}
            assert_send_sync::<$t>();
        };
    };
}

pub mod align;
pub mod error;
pub mod missingness;
pub mod pipeline;
pub mod reference;

// Re-exported rather than re-declared: `empiroar-trees` gates the tree-sequence
// authoring code behind its own `fixtures` feature, this crate's `fixtures` forwards
// to it, and both this crate's unit tests and its `tests/` targets reach a fixture by
// one path.
#[cfg(any(test, feature = "fixtures"))]
pub use empiroar_trees::fixtures;

pub use empiroar_trees::{StepTiming, StepTimings};
pub use error::{Result, SimulationError};
