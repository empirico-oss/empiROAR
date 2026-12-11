//! Reading an msprime/tskit tree sequence as a ROAR genotype source.
//!
//! An ordinary format crate, beside `empiroar-vcf`, `empiroar-bgen` and
//! `empiroar-pgen`, and stable in the same sense they are. It decides what rows a
//! `.trees` file holds and serves them through [`GenotypeBatchSource`]. Writing a
//! dataset, aligning one against a reference, and *generating* synthetic data are
//! all somebody else's job — `empiroar-simulation`'s, today.
//!
//! # Why this is not part of `empiroar-simulation`
//!
//! Dependencies among the format crates flow one way: `empiroar-convert` depends on
//! `empiroar-vcf`, `empiroar-bgen` and `empiroar-pgen`, and none of them depends
//! back on convert. `empiroar-simulation` is the exception — it needs convert's
//! reference-alignment stack — and a `convert --from trees` direction therefore
//! could not have lived there without closing a cycle. Splitting the reader out
//! makes this crate an ordinary downward edge again, and keeps
//! `empiroar-simulation` inside the `empiroar-experimental` boundary holding only
//! what genuinely is a prototype.
//!
//! # The shape of the read path, and why
//!
//! The target is ~500k diploid samples by tens of millions of rare variants. Two
//! consequences drive every design decision in this crate:
//!
//! **Nothing may be `O(num_samples)` per site.** A genotype matrix at that scale
//! is tens of terabytes, and even a single `Vec<i32>` of length `2N` per site is
//! 8 MB of allocation and traversal for a variant that ten samples carry. So the
//! only decode primitive is [`trees::TreeCursor::carriers`] — the sample list
//! below a mutation's node — whose cost is the number of carriers. Peak memory is
//! flat in the number of sites by construction, not by tuning.
//!
//! **The row count must be known before the first row is written.**
//! [`empiroar_genotype_io`]'s writer asks a source how many variants a chromosome
//! has, then reads windows of it concurrently and out of order from a rayon pool.
//! A `.trees` file is a forward cursor, so those two facts appear to conflict. They
//! do not: the count, the positions and the REF/ALT labelling are all derivable
//! from the site, mutation, node and individual tables *without decoding a single
//! genotype* — that is [`plan::chrom_plan::ChromPlan`] — and each `next_batch`
//! then seeks straight to its own window and streams forward through it. No spill
//! file and no buffering of anything but the batch being built.
//!
//! # Module boundaries
//!
//! * [`trees`] is the only module that touches tskit — outside `fixtures`, which
//!   authors test tree sequences and is behind a non-default feature for exactly that
//!   reason. It encapsulates three behavioural quirks of tskit 0.16.3 that would
//!   otherwise have to be handled correctly at every call site:
//!   [`trees::TreeCursor`] for `Tree::samples` under `SAMPLE_LISTS` and
//!   `tree_iterator_at_position`, and [`trees::TreeCursor::is_isolated`] for
//!   `Tree::roots()` being permanently empty under `NO_SAMPLE_COUNTS` (root tracking
//!   lives entirely behind the sample-count option).
//! * [`plan::policy`] owns every hash primitive the crate uses. Determinism across
//!   the two reference passes is the whole point of the plan fingerprint, so there is
//!   one definition of each mixer rather than a copy per consumer.
//! * [`plan`] decides *what* rows exist. It reads tables only, is deterministic,
//!   and is the single source of truth both passes of the reference workflow
//!   share. It carries a fingerprint so a mismatch is an error rather than a
//!   silently misaligned dataset.
//! * [`decode`] turns a planned row into ROAR bitmaps. It never decides what a row
//!   is.
//! * [`source`] adapts the two into a [`GenotypeBatchSource`]. Because `next_batch` is
//!   called concurrently and out of order from a rayon pool, it pools one
//!   [`trees::cursor::TreeCursor`] per (reader slot, chromosome) and seeks it *forward*
//!   rather than building a tree per window — see the note on that type for why a
//!   fresh tree is asymptotically the wrong thing at cohort scale. The pool is a field
//!   of the source, which is why the source borrows its tree sequence: that is what
//!   makes dropping the source free every tree the read built.
//! * [`reference_report`] is the fingerprinted hand-off between the two passes of a
//!   reference-aligned ingest. The reference itself is drawn and written by
//!   `empiroar-simulation`, which is what makes it a *synthetic* reference; the
//!   report is here because the plan it fingerprints is.
//!
//! [`GenotypeBatchSource`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource

/// Assert at compile time that a type is `Send + Sync`.
///
/// Used where the property is load-bearing rather than incidental: the source
/// this crate hands to the writer must be `Sync`, and the reason it can be is
/// that tskit asserts it for `TreeSequence`. A regression there should fail the
/// build at the type that depends on it.
macro_rules! static_assert_send_sync {
    ($t:ty) => {
        const _: fn() = || {
            fn assert_send_sync<T: Send + Sync + ?Sized>() {}
            assert_send_sync::<$t>();
        };
    };
}

pub mod decode;
pub mod error;
// Gated: this is the only module in the crate that *builds* tskit tables rather than
// reading them, and `lib.rs` claims above that reading a `.trees` file is all the crate
// does with tskit. Keeping the authoring code out of a default build is what makes that
// claim true. `cfg(test)` covers the unit tests; a dependent crate's `tests/` targets
// get the feature forwarded from its own `fixtures`.
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
pub mod plan;
pub mod reference_report;
pub mod source;
pub mod timing;
pub mod trees;

pub use error::{Result, TreesError};
pub use timing::{StepTiming, StepTimings};
