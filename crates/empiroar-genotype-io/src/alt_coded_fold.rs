//! Parallel parquet-ALT read of an explicit list of variant ids.
//!
//! Only the listed variants are deserialized: blocks are planned with an id
//! allowlist row filter. Each block is decoded, audited against the dataset
//! coding, and its members handed to the caller in parquet-ALT orientation
//! (via [`DatasetGenotypeCoding`]), so Tier A and Tier B storage reads the same
//! as Tier C. The block is dropped once absorbed; resident memory is the
//! caller's state plus one decoded block per worker.

use std::error::Error;
use std::fmt;
use std::num::NonZeroUsize;

use rayon::prelude::*;

use empiroar_core::cancel::Cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, ParquetAltCoded};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

use crate::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};

type SendError = Box<dyn Error + Send + Sync>;

/// Fold every variant of `repo` named in `variant_ids` into caller state,
/// reading about `block_size` variants per block.
///
/// `init` makes an empty state for each rayon job, `absorb` folds one decoded
/// variant (its id and parquet-ALT calls) into it, and `merge` combines two
/// states. Blocks arrive in no fixed order, so `absorb` and `merge` must be
/// order-insensitive for the result to be deterministic. `absorb` runs once
/// per stored row whose id is listed; listed ids the dataset lacks are
/// skipped. An empty list returns `init()` without planning a read.
///
/// Fails on a block whose storage flags contradict the dataset coding, on a
/// decode error, or with [`Cancelled`] on cancellation.
pub fn fold_alt_coded<A, I, F, M>(
    repo: &ParquetGenotypeRepository,
    variant_ids: Vec<String>,
    block_size: NonZeroUsize,
    init: I,
    absorb: F,
    merge: M,
) -> Result<A, Box<dyn Error + Send + Sync>>
where
    A: Send,
    I: Fn() -> A + Sync + Send,
    F: Fn(&mut A, &str, ParquetAltCoded<'_>) + Sync + Send,
    M: Fn(A, A) -> A + Sync + Send,
{
    if variant_ids.is_empty() {
        return Ok(init());
    }
    let plan = VariantSelectionPlan::new(None, vec![], Some(variant_ids));
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(block_size.get()).with_selection_plan(&plan))
        .map_err(sendable)?;
    let reader = BlockReader {
        plan: &plan,
        coding: DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        ),
        master_n_samples: repo.metadata.total_sample_count as u32,
    };
    blocks
        .par_iter()
        .try_fold(&init, |mut state, block| {
            reader.absorb_block(block, &mut state, &absorb)?;
            Ok::<A, SendError>(state)
        })
        .try_reduce(&init, |left, right| Ok(merge(left, right)))
}

/// What decoding a block needs from the dataset and the plan.
struct BlockReader<'a> {
    plan: &'a VariantSelectionPlan,
    coding: DatasetGenotypeCoding,
    master_n_samples: u32,
}

impl BlockReader<'_> {
    /// Decode `block`, audit it, and absorb each listed member into `state`.
    fn absorb_block<A>(
        &self,
        block: &BlockMetadata,
        state: &mut A,
        absorb: &impl Fn(&mut A, &str, ParquetAltCoded<'_>),
    ) -> Result<(), SendError> {
        empiroar_core::cancel::check_cancelled()?;
        let context = |step: &str| format!("block {} {step} failed", block.block_index);
        let decoded = ParquetGenotypeRepository::process_block_from_metadata(block)
            .map_err(|e| ReadFailure::wrap(context("decode"), sendable(e)))?;
        // Fail fast when block storage flags contradict dataset metadata.
        self.coding
            .audit_variant_block(&decoded)
            .map_err(|e| ReadFailure::wrap(context("coding audit"), e))?;

        let mut scratch = ETXRoaringGenotype::new(String::new());
        // The row filter only engages on full row-group segments, so guard
        // membership again after decode.
        for variant in decoded
            .iter()
            .filter(|variant| self.plan.matches_variant_id(&variant.variant_id, None))
        {
            let alt_coded = self
                .coding
                .alt_coded_for_analysis(variant, self.master_n_samples, &mut scratch)
                .map_err(|e| {
                    ReadFailure::wrap(format!("variant {} decode failed", variant.variant_id), e)
                })?;
            absorb(state, &variant.variant_id, alt_coded);
        }
        Ok(())
    }
}

/// The block or variant a read failed on, over the underlying error.
#[derive(Debug)]
struct ReadFailure {
    context: String,
    source: SendError,
}

impl ReadFailure {
    /// Cancellation passes through unwrapped, so callers can downcast it.
    fn wrap(context: String, source: impl Into<SendError>) -> SendError {
        let source = source.into();
        if source.is::<Cancelled>() {
            return source;
        }
        Box::new(Self { context, source })
    }
}

impl fmt::Display for ReadFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.context, self.source)
    }
}

impl Error for ReadFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

/// The repository's errors are not `Send`; keep [`Cancelled`] as itself and
/// carry anything else as its message.
fn sendable(error: Box<dyn Error>) -> SendError {
    if error.is::<Cancelled>() {
        Box::new(Cancelled)
    } else {
        error.to_string().into()
    }
}

#[cfg(test)]
mod tests;
