//! Per-burden carrier aggregation over a streaming member read.
//!
//! Member variants arrive parquet-ALT coded from [`fold_alt_coded`], which
//! decodes only mask members and drops each block once it is folded, so
//! resident memory is bounded by the burden accumulators plus one decoded
//! block per worker — not by the total number of member variants.
//!
//! Correctness of streaming: `OR` (hets, encoded_homs) and `AND` (missings)
//! are commutative and associative, so folding members in block/arrival order
//! yields the same result as a single-pass aggregation. Hom-alt wins over het
//! only once every member is folded, in `finish`.

use std::collections::hash_map::Entry;
use std::error::Error;
use std::num::NonZeroUsize;

use ahash::AHashMap;
use croaring::Bitmap;
use rayon::prelude::*;

use empiroar_core::genotype_orientation::ParquetAltCoded;
use empiroar_identity::variant_utils::VariantFilter;

use super::definition::BurdenDefinition;
use crate::alt_coded_fold::fold_alt_coded;
use crate::genetic_entity_repo::ParquetGenotypeRepository;
use crate::synthetic_dataset::{SyntheticRow, SyntheticWriteError};

/// Default decode block size (variants per block) when none is supplied.
const DEFAULT_BURDEN_BLOCK_SIZE: NonZeroUsize = NonZeroUsize::new(5000).unwrap();

/// Aggregated gene burdens plus the dataset context needed to write them.
pub(crate) struct BurdenAggregation {
    /// One pseudo-variant row per burden definition that had members, in
    /// definition order.
    pub(crate) burdens: Vec<SyntheticRow>,
    /// Sample ordering (bitmap index space) inherited from the source dataset.
    pub(crate) sample_ids: Vec<String>,
    /// Total samples in the dataset (bitmap universe size).
    pub(crate) sample_count: usize,
}

/// Per-burden fold accumulator, created from the burden's first member and
/// updated as further members arrive.
struct BurdenAccumulator {
    hets: Bitmap,
    encoded_homs: Bitmap,
    /// AND-combined across members.
    missings: Bitmap,
    /// Lowest-ordered chromosome observed among the mask's members.
    chrom: Option<String>,
    min_pos: u32,
    /// True when members span more than one chromosome (data-integrity signal).
    cross_chrom: bool,
}

impl BurdenAccumulator {
    /// Start a burden from its first decoded (parquet-ALT) member.
    fn first(coordinate: Option<&MemberCoordinate>, variant: ParquetAltCoded<'_>) -> Self {
        let genotype = variant.genotype();
        let mut accumulator = Self {
            hets: genotype.hets.clone(),
            encoded_homs: genotype.encoded_homs.clone(),
            missings: genotype.missings.clone(),
            chrom: None,
            min_pos: u32::MAX,
            cross_chrom: false,
        };
        accumulator.observe(coordinate);
        accumulator
    }

    /// Fold one further decoded (parquet-ALT) member into this burden.
    fn fold_member(&mut self, coordinate: Option<&MemberCoordinate>, variant: ParquetAltCoded<'_>) {
        let genotype = variant.genotype();
        self.hets.or_inplace(&genotype.hets);
        self.encoded_homs.or_inplace(&genotype.encoded_homs);
        self.missings.and_inplace(&genotype.missings);
        self.observe(coordinate);
    }

    fn observe(&mut self, coordinate: Option<&MemberCoordinate>) {
        if let Some((member_chrom, member_pos)) = coordinate {
            self.observe_chrom(member_chrom, *member_pos);
        }
    }

    /// Track the mask's chromosome, choosing the lowest-ordered one and
    /// flagging any disagreement so the caller can warn.
    fn observe_chrom(&mut self, member_chrom: &str, member_pos: u32) {
        match &self.chrom {
            None => {
                self.chrom = Some(member_chrom.to_owned());
                self.min_pos = member_pos;
            }
            Some(existing) if existing == member_chrom => {
                self.min_pos = self.min_pos.min(member_pos);
            }
            Some(existing) => {
                self.cross_chrom = true;
                // Deterministic pick: lowest chromosome order wins.
                if empiroar_core::chromosome::compare(member_chrom, existing)
                    == std::cmp::Ordering::Less
                {
                    self.chrom = Some(member_chrom.to_owned());
                    self.min_pos = member_pos;
                }
            }
        }
    }

    /// Merge another accumulator (from a parallel block fold) into this one.
    fn merge(&mut self, other: BurdenAccumulator) {
        self.hets.or_inplace(&other.hets);
        self.encoded_homs.or_inplace(&other.encoded_homs);
        self.missings.and_inplace(&other.missings);
        self.cross_chrom |= other.cross_chrom;
        if let Some(chrom) = &other.chrom {
            self.observe_chrom(chrom, other.min_pos);
        }
    }

    /// The burden's row: hom-alt wins over het, under the lowest-ordered
    /// member chromosome at its minimum member position there.
    fn finish(
        self,
        burden_idx: usize,
        definition: &BurdenDefinition,
    ) -> Result<SyntheticRow, SyntheticWriteError> {
        let id = definition.pseudo_variant_id();
        if self.cross_chrom {
            log::warn!(
                "burden {} ({}) spans multiple chromosomes; assigning to lowest-ordered chrom {:?}",
                burden_idx,
                id,
                self.chrom
            );
        }
        let mut hets = self.hets;
        // Max carrier: a sample hom-alt at any member is hom-alt in the burden.
        hets.andnot_inplace(&self.encoded_homs);
        let pos = if self.min_pos == u32::MAX {
            0
        } else {
            self.min_pos
        };
        SyntheticRow::new(
            id,
            self.chrom.unwrap_or_else(|| "chr0".to_string()),
            pos,
            hets,
            self.encoded_homs,
            self.missings,
        )
    }
}

/// The burdens one rayon job has touched, keyed by definition index. Only
/// burdens with a member in the job's blocks are allocated.
#[derive(Default)]
struct SparseAccumulators(AHashMap<u32, BurdenAccumulator>);

impl SparseAccumulators {
    fn fold_member(
        &mut self,
        burden_idx: u32,
        coordinate: Option<&MemberCoordinate>,
        variant: ParquetAltCoded<'_>,
    ) {
        match self.0.entry(burden_idx) {
            Entry::Occupied(entry) => entry.into_mut().fold_member(coordinate, variant),
            Entry::Vacant(entry) => {
                entry.insert(BurdenAccumulator::first(coordinate, variant));
            }
        }
    }

    fn merge(self, other: Self) -> Self {
        let (mut larger, smaller) = if self.0.len() >= other.0.len() {
            (self, other)
        } else {
            (other, self)
        };
        for (burden_idx, accumulator) in smaller.0 {
            match larger.0.entry(burden_idx) {
                Entry::Occupied(entry) => entry.into_mut().merge(accumulator),
                Entry::Vacant(entry) => {
                    entry.insert(accumulator);
                }
            }
        }
        larger
    }

    /// The touched burdens in definition order.
    fn into_ordered(self) -> Vec<(u32, BurdenAccumulator)> {
        let mut touched: Vec<_> = self.0.into_iter().collect();
        touched.sort_unstable_by_key(|(burden_idx, _)| *burden_idx);
        touched
    }
}

/// A member's `(chromosome, position)`, parsed from its `chrom:pos:ref:alt` id.
type MemberCoordinate = (String, u32);

/// Maps each member variant id to the burden indices that reference it.
struct MemberIndex {
    /// member variant id -> burden definition indices
    by_member: AHashMap<String, Vec<u32>>,
}

impl MemberIndex {
    fn build(definitions: &[BurdenDefinition]) -> Self {
        let mut by_member: AHashMap<String, Vec<u32>> = AHashMap::new();
        for (burden_idx, definition) in definitions.iter().enumerate() {
            for member in &definition.burden_positions {
                by_member
                    .entry(member.clone())
                    .or_default()
                    .push(burden_idx as u32);
            }
        }
        Self { by_member }
    }

    fn member_ids(&self) -> Vec<String> {
        self.by_member.keys().cloned().collect()
    }

    /// Fold one decoded member into every burden that references it. The
    /// fold absorbs each stored member row once, so its id is parsed once
    /// per row here rather than once per referencing burden.
    fn fold_member(
        &self,
        accumulators: &mut SparseAccumulators,
        member_id: &str,
        variant: ParquetAltCoded<'_>,
    ) {
        let Some(burden_indices) = self.by_member.get(member_id) else {
            return;
        };
        let coordinate =
            VariantFilter::parse_variant_id(member_id).map(|(chrom, pos, _, _)| (chrom, pos));
        for &burden_idx in burden_indices {
            accumulators.fold_member(burden_idx, coordinate.as_ref(), variant);
        }
    }
}

/// Aggregate gene burdens by streaming and decoding only the member variants.
///
/// Decoded member genotypes are folded into per-burden accumulators block by
/// block and dropped immediately, so peak memory is bounded by the accumulators
/// (one per burden) rather than by the total member count.
///
/// The dataset open consumes the accepted storage policy on remote paths;
/// a local dataset never consults the owner.
pub(crate) fn aggregate_gene_burdens(
    dataset_path: &str,
    definitions: &[BurdenDefinition],
    block_size: usize,
) -> Result<BurdenAggregation, Box<dyn Error>> {
    let block_size = burden_block_size(block_size);
    let repo = ParquetGenotypeRepository::new(dataset_path)?;
    let index = MemberIndex::build(definitions);
    let accumulators = fold_alt_coded(
        &repo,
        index.member_ids(),
        block_size,
        SparseAccumulators::default,
        |accumulators, member_id, calls| index.fold_member(accumulators, member_id, calls),
        SparseAccumulators::merge,
    )
    .map_err(|e| -> Box<dyn Error> { e })?;

    // Collected whole, then in order, so a refused row is the first one in
    // definition order.
    let finished: Vec<Result<SyntheticRow, Box<dyn Error + Send + Sync>>> = accumulators
        .into_ordered()
        .into_par_iter()
        .map(|(idx, acc)| {
            empiroar_core::cancel::check_cancelled()?;
            let idx = idx as usize;
            Ok(acc.finish(idx, &definitions[idx])?)
        })
        .collect();
    let burdens = finished
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| -> Box<dyn Error> { e })?;

    Ok(BurdenAggregation {
        burdens,
        sample_ids: repo.metadata.sample_ids.clone(),
        sample_count: repo.metadata.total_sample_count,
    })
}

/// A requested block size of 0 means the default.
fn burden_block_size(requested: usize) -> NonZeroUsize {
    NonZeroUsize::new(requested).unwrap_or(DEFAULT_BURDEN_BLOCK_SIZE)
}

#[cfg(test)]
mod tests;
