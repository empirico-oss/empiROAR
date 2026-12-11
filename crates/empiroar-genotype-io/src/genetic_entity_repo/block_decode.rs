//! Block decode: one planned block's row-group segments, sliced to the plan.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use log::warn;

use crate::genotype_call_serialization::PortableGenotypeSerializer;

use super::allele_interner::AlleleInterner;
use super::identity::{
    map_segments_in_order, DecodedVariantIdentity, IdentityColumns, SegmentDecode,
    VariantIdentityMap,
};
use super::loader::ParquetFileLoader;
use super::{
    check_cancelled, BlockMetadata, GenericResult, ParquetGenotypeRepository, RowGroupWithOffset,
};

impl ParquetGenotypeRepository {
    /// Load and decode variants for a single block. Each segment references a
    /// specific (file, row_group_index) pair; we read exactly that row group and
    /// slice the requested variant range from it.
    pub fn process_block_from_metadata(
        block: &BlockMetadata,
    ) -> GenericResult<Vec<ETXRoaringGenotype>> {
        Ok(Self::process_block_oriented_from_metadata(block)?
            .into_iter()
            .map(ETXRoaringGenotype::from_oriented_owned)
            .collect())
    }

    /// Like [`Self::process_block_from_metadata`], but preserves per-row
    /// `encoded_allele_is_alt` from parquet (defaults to `true` when absent).
    pub fn process_block_oriented_from_metadata(
        block: &BlockMetadata,
    ) -> GenericResult<Vec<empiroar_core::genotype_orientation::OrientedGenotypeOwned>> {
        let serializer = PortableGenotypeSerializer;
        let mut block_variants = Vec::with_capacity(block.total_variants);
        let mut local_loader: Option<ParquetFileLoader> = None;
        let mut may_drop_rows = false;

        check_cancelled()?;
        for segment in &block.row_groups {
            let row_filter_ids = segment.decode_id_filter();
            may_drop_rows |= segment.decode_may_drop_rows();
            let row_group_variants = if let Some(store) = segment.metadata.store.as_ref() {
                Self::read_row_group_async_oriented(
                    store,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    segment.metadata.parquet_metadata.as_ref(),
                    segment.metadata.decode_scope.as_ref(),
                )?
            } else {
                let loader = local_loader.get_or_insert_with(|| {
                    ParquetFileLoader::new_local(segment.metadata.base_path.clone())
                });
                Self::read_row_group_sync_oriented(
                    loader,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    segment.metadata.decode_scope.as_ref(),
                )?
            };
            block_variants.extend(
                segment.select_rows(&row_group_variants, |row| row.genotype.variant_id.as_str()),
            );
        }

        Self::warn_block_variant_count(block, block_variants.len(), may_drop_rows);

        Ok(block_variants)
    }

    /// Emit a variant-count anomaly warning for a decoded block, accounting for
    /// the allowlist RowFilter.
    ///
    /// `block.total_variants` is the *planned* count (sum of each segment's
    /// `estimated_variant_count`). When an allowlist `RowFilter` fires on a full
    /// segment, the reader drops non-matching rows during decode, so a decoded
    /// count *below* the plan is expected, not a bug — warning there would flood
    /// the log (one line per block). We only warn when the outcome is actually
    /// anomalous: a mismatch with no filter applied (a genuine dropped/duplicated
    /// row), or a decoded count that *exceeds* the plan (impossible unless the
    /// footer row-count estimate is wrong). A plan counted in selected variants
    /// is exact, so its segments never set `may_drop_rows`.
    pub(super) fn warn_block_variant_count(
        block: &BlockMetadata,
        decoded: usize,
        may_drop_rows: bool,
    ) {
        if Self::block_variant_count_is_anomalous(decoded, block.total_variants, may_drop_rows) {
            warn!(
                "Block {} variant count mismatch: got {}, expected {}{}",
                block.block_index,
                decoded,
                block.total_variants,
                if may_drop_rows {
                    " (RowFilter active)"
                } else {
                    ""
                }
            );
        }
    }

    /// Decide whether a decoded block's variant count is genuinely anomalous.
    ///
    /// With no RowFilter, every planned variant must decode, so any difference
    /// is a real dropped/duplicated row. With an allowlist RowFilter active on a
    /// full segment, the decoder legitimately returns *fewer* than planned (it
    /// drops non-matching rows), so only an over-count — more rows than were
    /// planned, which the footer estimate should make impossible — is anomalous.
    pub(super) fn block_variant_count_is_anomalous(
        decoded: usize,
        planned: usize,
        may_drop_rows: bool,
    ) -> bool {
        if may_drop_rows {
            decoded > planned
        } else {
            decoded != planned
        }
    }

    /// Decode per-variant identity for a block, keyed by the `id` column.
    ///
    /// Reads only the columns `columns` names — never the heavy `genotypes`
    /// blob — so variant identity comes from real parquet columns instead of
    /// parsing `variant_id`. This is what lets the GWAS runner treat
    /// `variant_id` as opaque (it may be an RSID). Legacy shards missing
    /// `chrom`/`pos` fall back to CPRA id parsing per row for the locus only.
    /// [`IdentityColumns::LocusAndAlleles`] also projects `ref`/`alt` when the
    /// shard has them and interns the labels for the block; a legacy shard, or
    /// a [`IdentityColumns::Locus`] request, yields `alleles: None`. Alleles
    /// are never invented from a CPRA id.
    ///
    /// The result is keyed by `id` rather than positional so it composes safely
    /// with the genotype decode, which drops rows whose payload fails to
    /// deserialize; a positional join could otherwise misassign chrom/pos.
    pub fn process_block_identities_from_metadata(
        block: &BlockMetadata,
        columns: IdentityColumns,
    ) -> GenericResult<VariantIdentityMap> {
        let mut identities = VariantIdentityMap::with_capacity(block.total_variants);
        let mut local_loader: Option<ParquetFileLoader> = None;
        let mut interner = AlleleInterner::default();

        check_cancelled()?;
        for segment in &block.row_groups {
            let row_filter_ids = segment.decode_id_filter();
            let row_group_identities = if let Some(store) = segment.metadata.store.as_ref() {
                Self::read_row_group_async_identities(
                    store,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    row_filter_ids,
                    &segment.metadata.chromosome,
                    segment.metadata.parquet_metadata.as_ref(),
                    columns,
                    &mut interner,
                )?
            } else {
                let loader = local_loader.get_or_insert_with(|| {
                    ParquetFileLoader::new_local(segment.metadata.base_path.clone())
                });
                Self::read_row_group_sync_identities(
                    loader,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    row_filter_ids,
                    &segment.metadata.chromosome,
                    columns,
                    &mut interner,
                )?
            };
            for (id, identity) in segment.select_rows(&row_group_identities, |row| row.0.as_str()) {
                identities.insert(id, identity);
            }
        }

        Ok(identities)
    }

    /// Identity rows of one block in file order.
    ///
    /// [`Self::process_block_identities_from_metadata`] keys by `id`, which
    /// drops order and collapses a repeated id. Sample-axis concat needs the
    /// chromosome-local ordinal, so this returns the same projection as a
    /// `Vec` in the order the row groups store it. A segment that would drop
    /// rows is an error: an ordinal past a dropped row would address the wrong
    /// genotype.
    pub fn process_block_identities_ordered(
        block: &BlockMetadata,
        columns: IdentityColumns,
    ) -> GenericResult<Vec<(String, DecodedVariantIdentity)>> {
        let mut ordered = Vec::with_capacity(block.total_variants);
        let mut local_loader: Option<ParquetFileLoader> = None;
        let mut interner = AlleleInterner::default();

        check_cancelled()?;
        for segment in &block.row_groups {
            if segment.decode_may_drop_rows() {
                return Err(std::io::Error::other(
                    "ordered identity projection cannot apply a row-dropping filter",
                )
                .into());
            }
            let row_filter_ids = segment.decode_id_filter();
            let row_group_identities = if let Some(store) = segment.metadata.store.as_ref() {
                Self::read_row_group_async_identities(
                    store,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    row_filter_ids,
                    &segment.metadata.chromosome,
                    segment.metadata.parquet_metadata.as_ref(),
                    columns,
                    &mut interner,
                )?
            } else {
                let loader = local_loader.get_or_insert_with(|| {
                    ParquetFileLoader::new_local(segment.metadata.base_path.clone())
                });
                Self::read_row_group_sync_identities(
                    loader,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    row_filter_ids,
                    &segment.metadata.chromosome,
                    columns,
                    &mut interner,
                )?
            };
            let start = segment.start_offset.min(row_group_identities.len());
            let end =
                (segment.start_offset + segment.variant_count).min(row_group_identities.len());
            if end - start != segment.variant_count {
                return Err(std::io::Error::other(format!(
                    "ordered identity projection on {} row group {} returned {} row(s) for a \
                     segment of {}",
                    segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    end - start,
                    segment.variant_count
                ))
                .into());
            }
            ordered.extend(row_group_identities[start..end].iter().cloned());
        }
        Ok(ordered)
    }

    /// One read of genotypes plus the identity columns `columns` names.
    ///
    /// Genotype columns are required. Identity columns absent from a legacy
    /// shard are dropped, matching [`Self::process_block_identities_from_metadata`].
    /// `fan_out` is the caller's decision: a depth-1 decode passes `false`
    /// even when it is already inside a rayon pool, so it cannot join the
    /// pool scoring uses. `true` fans segments through [`map_segments_in_order`]
    /// on whichever pool the caller installed. A one-segment block stays a
    /// direct call either way.
    ///
    /// Each segment interns its own allele labels. The merge thread re-interns
    /// them so equal labels across segments share one `Arc`, which a shared
    /// interner cannot do: it is `&mut` and not `Sync`.
    pub fn process_block_with_identities_from_metadata(
        block: &BlockMetadata,
        columns: IdentityColumns,
        fan_out: bool,
    ) -> GenericResult<(Vec<ETXRoaringGenotype>, VariantIdentityMap)> {
        check_cancelled()?;
        let decode_segment = |segment: &RowGroupWithOffset| -> Result<SegmentDecode, String> {
            let serializer = PortableGenotypeSerializer;
            let row_filter_ids = segment.decode_id_filter();
            let (genotypes, identities) = if let Some(store) = segment.metadata.store.as_ref() {
                Self::read_row_group_async_with_identities(
                    store,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    segment.metadata.parquet_metadata.as_ref(),
                    &segment.metadata.chromosome,
                    columns,
                    segment.metadata.decode_scope.as_ref(),
                )
            } else {
                let loader = ParquetFileLoader::new_local(segment.metadata.base_path.clone());
                Self::read_row_group_sync_with_identities(
                    &loader,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    &segment.metadata.chromosome,
                    columns,
                    segment.metadata.decode_scope.as_ref(),
                )
            }
            .map_err(|err| err.to_string())?;
            Ok(SegmentDecode {
                genotypes: segment.select_rows(&genotypes, |row| row.variant_id.as_str()),
                identities: segment.select_rows(&identities, |row| row.0.as_str()),
                may_drop_rows: segment.decode_may_drop_rows(),
            })
        };

        let segments = map_segments_in_order(&block.row_groups, fan_out, decode_segment)?;
        let mut block_variants = Vec::with_capacity(block.total_variants);
        let mut identities = VariantIdentityMap::with_capacity(block.total_variants);
        let mut interner = AlleleInterner::default();
        let mut may_drop_rows = false;
        for segment in segments {
            may_drop_rows |= segment.may_drop_rows;
            block_variants.extend(segment.genotypes);
            for (id, mut identity) in segment.identities {
                if let Some(alleles) = identity.alleles.take() {
                    identity.alleles =
                        Some(interner.alleles(alleles.reference(), alleles.alternate()));
                }
                identities.insert(id, identity);
            }
        }
        Self::warn_block_variant_count(block, block_variants.len(), may_drop_rows);
        Ok((block_variants, identities))
    }

    /// Like [`Self::process_block_from_metadata`], but preserves per-variant
    /// parquet metadata columns (`ref`/`alt`/`encoded_allele_is_alt`/
    /// `encoded_allele_is_alt`/`info`) for convert and filter round-trips.
    pub fn process_block_genotype_batch(
        block: &BlockMetadata,
    ) -> GenericResult<crate::parquet_utils::genotype_source::GenotypeBatch> {
        check_cancelled()?;

        // Decode one row-group segment into its sliced rows, reporting whether
        // the decode may have dropped planned rows. Distinct segments touch distinct
        // parquet row groups (often distinct files), so the dominant per-block
        // cost — zstd-decompress of the genotype column plus roaring
        // deserialize — is independent across segments and safe to parallelize.
        let decode_segment = |segment: &RowGroupWithOffset| -> GenericResult<(
            Vec<crate::parquet_utils::OrientedVariantRow>,
            bool,
        )> {
            let serializer = PortableGenotypeSerializer;
            let row_filter_ids = segment.decode_id_filter();
            let row_group_batch = if let Some(store) = segment.metadata.store.as_ref() {
                Self::read_row_group_async_genotype_batch(
                    store,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    segment.metadata.parquet_metadata.as_ref(),
                    segment.metadata.decode_scope.as_ref(),
                )?
            } else {
                let loader = ParquetFileLoader::new_local(segment.metadata.base_path.clone());
                Self::read_row_group_sync_genotype_batch(
                    &loader,
                    &segment.metadata.file_path,
                    segment.metadata.row_group_index,
                    &segment.metadata.cached_sample_filter,
                    row_filter_ids,
                    &serializer,
                    segment.metadata.decode_scope.as_ref(),
                )?
            };
            Ok((
                segment.select_rows(&row_group_batch.rows, |row| row.metadata().id.as_str()),
                segment.decode_may_drop_rows(),
            ))
        };

        // Single-segment blocks (the common whole-row-group plan) skip the rayon
        // fan-out; multi-segment blocks decode segments concurrently, then merge
        // in segment order to preserve the block's variant ordering.
        let segments = map_segments_in_order(&block.row_groups, true, |segment| {
            decode_segment(segment).map_err(|e| e.to_string())
        })?;

        let mut batch = crate::parquet_utils::genotype_source::GenotypeBatch::default();
        let mut may_drop_rows = false;
        for (rows, segment_may_drop_rows) in segments {
            may_drop_rows |= segment_may_drop_rows;
            batch.rows.extend(rows);
        }

        Self::warn_block_variant_count(block, batch.len(), may_drop_rows);

        Ok(batch)
    }
}
