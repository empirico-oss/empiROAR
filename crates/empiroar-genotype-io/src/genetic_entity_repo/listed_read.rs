//! Planned read of an explicit variant list.
//!
//! With `--variant-list`, the row exporters (`convert --to vcf|plink|pgen|bgen`)
//! use [`ParquetGenotypeRepository::read_listed_variants`] to prune partitions
//! and row groups by the listed loci and push exact ID matching into parquet.

use std::collections::{HashMap, HashSet};

use arrow::array::Array;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use parquet::arrow::ProjectionMask;

use crate::parquet_utils::genotype_source::{
    genetic_entity_id_array, resolve_projection_columns, GENETIC_ENTITY_ID_COLUMN,
};
use crate::parquet_utils::{ordered_file_mappings, OrientedVariantRow};

use super::{
    BlockMetadata, BlockPlanRequest, GenericResult, GenotypeRepository, ParquetGenotypeRepository,
};

#[cfg(test)]
mod tests;

/// Rows of the listed variants, one parquet row group at a time, in the order
/// the dataset stores them (chromosome, then position, with the same
/// tie-break as [`ordered_file_mappings`]).
///
/// Built by [`ParquetGenotypeRepository::read_listed_variants`]. A row group
/// that holds no listed variant yields nothing, so the iterator can end
/// without ever yielding a row when the list names nothing the dataset holds.
/// Peak memory is one row group of listed rows, not the selection.
pub struct ListedVariantReader<'a> {
    blocks: std::vec::IntoIter<BlockMetadata>,
    ids: &'a HashSet<String>,
    matched: HashSet<&'a str>,
}

impl ListedVariantReader<'_> {
    /// Warn about listed ids that no row returned so far matched.
    ///
    /// Call after the iterator is exhausted. Returns the number of unmatched ids.
    pub fn warn_unmatched(&self) -> usize {
        let missing = self.ids.len() - self.matched.len();
        if missing > 0 {
            let example = self
                .ids
                .iter()
                .filter(|id| !self.matched.contains(id.as_str()))
                .min()
                .map_or("", String::as_str);
            log::warn!(
                "--variant-list: {missing} of {} listed ids were not found \
                 (for example `{example}`); they are ignored.",
                self.ids.len()
            );
        }
        missing
    }
}

impl<'a> Iterator for ListedVariantReader<'a> {
    type Item = GenericResult<Vec<OrientedVariantRow>>;

    fn next(&mut self) -> Option<Self::Item> {
        for block in self.blocks.by_ref() {
            let decoded = match ParquetGenotypeRepository::process_block_genotype_batch(&block) {
                Ok(batch) => batch,
                Err(error) => return Some(Err(error)),
            };
            // The decoder already enforces the plan's id set; this keeps the
            // exact-id guarantee local to the list rather than to a decoder
            // invariant the caller cannot see. It costs one hash lookup a row.
            let listed: Vec<OrientedVariantRow> = decoded
                .rows
                .into_iter()
                .filter(|row| self.ids.contains(row.metadata().id.as_str()))
                .collect();
            if !listed.is_empty() {
                for row in &listed {
                    if let Some(id) = self.ids.get(row.metadata().id.as_str()) {
                        self.matched.insert(id.as_str());
                    }
                }
                return Some(Ok(listed));
            }
        }
        None
    }
}

impl ParquetGenotypeRepository {
    /// Read the variants named in `ids`, opening only what can hold them.
    ///
    /// The read is planned from the ids: `plan_blocks` drops partitions and row
    /// groups whose position range contains no listed position, and each row
    /// group that remains decodes only the rows whose id is listed. Which ids
    /// the dataset lacks is not reported here; the caller sees only the rows
    /// that exist and decides what an absent id means.
    ///
    /// Pruning uses the chromosome and position in each `chrom:pos:ref:alt` id
    /// and assumes they agree with the row's stored locus. Ids without a
    /// parseable locus contribute no positions to the plan.
    ///
    /// # Arguments
    /// * `ids` - Exact variant ids to read. Borrowed for the life of the reader
    ///   because every decoded row is checked against it.
    ///
    /// # Returns
    /// A [`ListedVariantReader`] over the listed rows, one row group per item,
    /// in dataset order. Each row carries its locus, alleles and genotype with
    /// the stored orientation applied, so an exporter needs no second read.
    ///
    /// # Errors
    /// Planning errors (an unreadable parquet footer) are returned here; decode
    /// errors surface from the iterator.
    ///
    /// # Examples
    /// ```ignore
    /// let ids: HashSet<String> = ["chr1:100:A:G".to_string()].into();
    /// for rows in repo.read_listed_variants(&ids)? {
    ///     for row in rows? {
    ///         println!("{}", row.metadata().id);
    ///     }
    /// }
    /// ```
    pub fn read_listed_variants<'a>(
        &self,
        ids: &'a HashSet<String>,
    ) -> GenericResult<ListedVariantReader<'a>> {
        let plan = VariantSelectionPlan::new(None, Vec::new(), Some(ids.iter().cloned().collect()));
        // One row group per block: the id `RowFilter` is pushed down only for a
        // segment covering a whole row group, and a block that straddled one
        // would lose it for both neighbours (see `row_group_aligned`).
        let request = BlockPlanRequest::new(1)
            .with_selection_plan(&plan)
            .row_group_aligned(true);
        let mut blocks = self.plan_blocks(&request)?;

        // `plan_blocks` orders partitions by `(chromosome, min_pos)` alone. The
        // exporters order them by `ordered_file_mappings`, which also breaks a
        // `min_pos` tie by path. Re-sorting to that order keeps a listed export
        // byte-identical to the unplanned one it replaces.
        let rank: HashMap<String, usize> = ordered_file_mappings(&self.metadata.file_mappings)
            .into_iter()
            .enumerate()
            .map(|(rank, mapping)| (mapping.file_path, rank))
            .collect();
        blocks.sort_by_key(|block| {
            block.row_groups.first().map_or((usize::MAX, 0), |segment| {
                (
                    rank.get(&segment.metadata.file_path)
                        .copied()
                        .unwrap_or(usize::MAX),
                    segment.metadata.row_group_index,
                )
            })
        });

        Ok(ListedVariantReader {
            blocks: blocks.into_iter(),
            ids,
            matched: HashSet::new(),
        })
    }

    /// An id from the first row group of the first partition, in dataset order.
    ///
    /// Used to show an example when a planned PLINK export finds no matches.
    /// Reads only the id column and skips empty partitions. Returns `None` for
    /// a dataset holding no rows. On `gs://` and `s3://` this downloads the
    /// partition it reads.
    pub(crate) fn first_variant_id(&self) -> GenericResult<Option<String>> {
        for mapping in ordered_file_mappings(&self.metadata.file_mappings) {
            let mut builder = self.file_loader().open_builder(&mapping.file_path)?;
            let names =
                resolve_projection_columns(builder.parquet_schema(), &[GENETIC_ENTITY_ID_COLUMN]);
            let projection =
                ProjectionMask::columns(builder.parquet_schema(), names.iter().copied());
            builder = builder.with_projection(projection).with_limit(1);
            let reader = builder
                .build()
                .map_err(|e| format!("Failed to build reader for {}: {}", mapping.file_path, e))?;
            for batch in reader {
                let batch = batch.map_err(|e| format!("Failed to read batch: {e}"))?;
                if let Some(ids) = genetic_entity_id_array(&batch) {
                    if !ids.is_empty() {
                        return Ok(Some(ids.value(0).to_string()));
                    }
                }
            }
        }
        Ok(None)
    }
}
