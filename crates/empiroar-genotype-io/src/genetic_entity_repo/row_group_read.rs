//! Row-group readers used by block decode. Each function reads one
//! `(file, row_group)` and returns the rows the caller slices.

use std::error::Error;
use std::sync::Arc;

use ahash::AHashSet;
use arrow::array::{Array, BinaryArray, StringArray};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_storage::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
use log::warn;
use object_store::ObjectStore;
use parquet::arrow::arrow_reader::ArrowReaderOptions;

use crate::genotype_call_serialization::PortableGenotypeSerializer;
use crate::parquet_utils::genotype_source::{
    apply_parquet_orientation_columns, genetic_entity_id_array, parquet_orientation_arrays,
};

use super::allele_interner::AlleleInterner;
use super::identity::{
    block_decode_pushdown_config, block_identity_pushdown_config,
    block_with_identities_pushdown_config, metadata_decode_pushdown_config,
    projected_row_group_bytes, record_materialized_batch, DecodedVariantIdentity, IdentityColumns,
    IdentityRow, ROW_PAR_THRESHOLD,
};
use super::loader::{object_store_runtime, open_row_group_stream_builder, ParquetFileLoader};
use super::{check_cancelled, CachedSampleFilter, GenericResult, ParquetGenotypeRepository};

impl ParquetGenotypeRepository {
    /// Reader options for one block-decode row group.
    ///
    /// The page index is loaded only when an id `RowFilter` is actually being
    /// pushed down, because that is the only case where it pays: it exists to let
    /// the resulting `RowSelection` skip pages without reading them (see
    /// [`ParquetFileLoader::open_builder_with_options`]). An unfiltered decode
    /// reads every page regardless, so loading the index would be pure overhead.
    pub(super) fn block_decode_reader_options(
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
    ) -> ArrowReaderOptions {
        parquet::arrow::arrow_reader::ArrowReaderOptions::new().with_page_index_policy(
            parquet::file::metadata::PageIndexPolicy::from(row_filter_ids.is_some()),
        )
    }

    /// Reader options for the genotype-batch row-group readers.
    ///
    /// Like [`Self::block_decode_reader_options`], but the page index is only
    /// *preferred* under an id `RowFilter`. These readers also serve interval
    /// reads and exports of datasets that other writers may have produced; a
    /// file with no offset index should read without page skipping rather than
    /// fail the export.
    pub(super) fn genotype_batch_reader_options(
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
    ) -> ArrowReaderOptions {
        use parquet::file::metadata::PageIndexPolicy;
        ArrowReaderOptions::new().with_page_index_policy(if row_filter_ids.is_some() {
            PageIndexPolicy::Optional
        } else {
            PageIndexPolicy::Skip
        })
    }

    pub(super) fn read_row_group_async_oriented(
        store: &Arc<dyn ObjectStore>,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<Vec<empiroar_core::genotype_orientation::OrientedGenotypeOwned>> {
        use object_store::path::Path as ObjectPath;
        use parquet::arrow::async_reader::SpawnedReader;

        let path = ObjectPath::from(file_path);
        let store =
            S3IoProfiler::global().observe(Arc::clone(store), s3_phases::ROW_GROUP_ORIENTED);
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(store, path),
            object_store_runtime()?.handle().clone(),
        );
        let batches = object_store_runtime()?.block_on(async {
            let mut builder = open_row_group_stream_builder(
                reader,
                file_path,
                footer,
                Self::block_decode_reader_options(row_filter_ids),
            )
            .await?;
            let (projection, row_filter) =
                block_decode_pushdown_config(builder.parquet_schema(), row_filter_ids);
            crate::decode_io_stats::record_row_group(projected_row_group_bytes(
                builder.metadata(),
                row_group_index,
                &projection,
            ));
            builder = builder.with_projection(projection);
            if let Some(filter) = row_filter {
                builder = builder.with_row_filter(filter);
            }

            let mut stream = builder
                .with_row_groups(vec![row_group_index])
                .build()
                .map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to build stream for '{}': {}",
                        file_path, e
                    ))
                })?;
            let mut batches = Vec::new();
            use futures::StreamExt;
            check_cancelled()?;
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to read batch from '{}': {}",
                        file_path, e
                    ))
                })?;
                batches.push(batch);
            }
            Ok::<_, Box<dyn Error>>(batches)
        })?;

        let mut variants = Vec::new();
        check_cancelled()?;
        for batch in batches {
            record_materialized_batch(&batch);
            Self::decode_batch_into_oriented(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                &mut variants,
            )?;
        }
        Ok(variants)
    }

    pub(super) fn read_row_group_sync_oriented(
        loader: &ParquetFileLoader,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<Vec<empiroar_core::genotype_orientation::OrientedGenotypeOwned>> {
        let mut builder = loader.open_builder_with_options(
            file_path,
            Self::block_decode_reader_options(row_filter_ids),
        )?;
        let (projection, row_filter) =
            block_decode_pushdown_config(builder.parquet_schema(), row_filter_ids);
        crate::decode_io_stats::record_row_group(projected_row_group_bytes(
            builder.metadata(),
            row_group_index,
            &projection,
        ));
        builder = builder.with_projection(projection);
        if let Some(filter) = row_filter {
            builder = builder.with_row_filter(filter);
        }
        let reader = builder
            .with_row_groups(vec![row_group_index])
            .build()
            .map_err(|e| {
                std::io::Error::other(format!("Failed to build reader for '{}': {}", file_path, e))
            })?;
        let mut variants = Vec::new();
        check_cancelled()?;
        for batch_result in reader {
            let batch = batch_result.map_err(|e| {
                std::io::Error::other(format!("Failed to read batch from '{}': {}", file_path, e))
            })?;
            record_materialized_batch(&batch);
            Self::decode_batch_into_oriented(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                &mut variants,
            )?;
        }
        Ok(variants)
    }

    pub(super) fn read_row_group_sync_with_identities(
        loader: &ParquetFileLoader,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        fallback_chrom: &str,
        columns: IdentityColumns,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<(Vec<ETXRoaringGenotype>, Vec<IdentityRow>)> {
        let mut builder = loader.open_builder_with_options(
            file_path,
            Self::block_decode_reader_options(row_filter_ids),
        )?;
        let (projection, row_filter) = block_with_identities_pushdown_config(
            builder.parquet_schema(),
            row_filter_ids,
            columns,
        );
        crate::decode_io_stats::record_row_group(projected_row_group_bytes(
            builder.metadata(),
            row_group_index,
            &projection,
        ));
        builder = builder.with_projection(projection);
        if let Some(filter) = row_filter {
            builder = builder.with_row_filter(filter);
        }
        let reader = builder
            .with_row_groups(vec![row_group_index])
            .build()
            .map_err(|e| {
                std::io::Error::other(format!("Failed to build reader for '{}': {}", file_path, e))
            })?;
        let mut genotypes = Vec::new();
        let mut identities = Vec::new();
        let mut interner = AlleleInterner::default();
        check_cancelled()?;
        for batch_result in reader {
            let batch = batch_result.map_err(|e| {
                std::io::Error::other(format!("Failed to read batch from '{}': {}", file_path, e))
            })?;
            record_materialized_batch(&batch);
            Self::decode_batch_with_identities(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                fallback_chrom,
                columns,
                &mut interner,
                &mut genotypes,
                &mut identities,
            )?;
        }
        Ok((genotypes, identities))
    }

    pub(super) fn read_row_group_async_with_identities(
        store: &Arc<dyn ObjectStore>,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        fallback_chrom: &str,
        columns: IdentityColumns,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<(Vec<ETXRoaringGenotype>, Vec<IdentityRow>)> {
        use object_store::path::Path as ObjectPath;
        use parquet::arrow::async_reader::SpawnedReader;

        let path = ObjectPath::from(file_path);
        // Same phase as the genotype pass this replaces. A new phase would be
        // a storage-crate change, and the GET comparison is made on the store.
        let store =
            S3IoProfiler::global().observe(Arc::clone(store), s3_phases::ROW_GROUP_ORIENTED);
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(store, path),
            object_store_runtime()?.handle().clone(),
        );
        let batches = object_store_runtime()?.block_on(async {
            let mut builder = open_row_group_stream_builder(
                reader,
                file_path,
                footer,
                Self::block_decode_reader_options(row_filter_ids),
            )
            .await?;
            let (projection, row_filter) = block_with_identities_pushdown_config(
                builder.parquet_schema(),
                row_filter_ids,
                columns,
            );
            crate::decode_io_stats::record_row_group(projected_row_group_bytes(
                builder.metadata(),
                row_group_index,
                &projection,
            ));
            builder = builder.with_projection(projection);
            if let Some(filter) = row_filter {
                builder = builder.with_row_filter(filter);
            }
            let mut stream = builder
                .with_row_groups(vec![row_group_index])
                .build()
                .map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to build stream for '{}': {}",
                        file_path, e
                    ))
                })?;
            let mut batches = Vec::new();
            use futures::StreamExt;
            check_cancelled()?;
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to read batch from '{}': {}",
                        file_path, e
                    ))
                })?;
                batches.push(batch);
            }
            Ok::<_, Box<dyn Error>>(batches)
        })?;

        let mut genotypes = Vec::new();
        let mut identities = Vec::new();
        let mut interner = AlleleInterner::default();
        check_cancelled()?;
        for batch in batches {
            record_materialized_batch(&batch);
            Self::decode_batch_with_identities(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                fallback_chrom,
                columns,
                &mut interner,
                &mut genotypes,
                &mut identities,
            )?;
        }
        Ok((genotypes, identities))
    }

    /// One batch into oriented genotypes and identity rows.
    ///
    /// Genotype decode may drop a row whose payload fails to deserialize.
    /// Identity rows are not dropped: the consumer joins by id, and a missing
    /// identity is the same outcome as the two-pass read. Alleles are interned
    /// for this segment only; the merge thread re-interns across segments.
    fn decode_batch_with_identities(
        batch: &arrow::record_batch::RecordBatch,
        sample_filter: &Option<CachedSampleFilter>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
        serializer: &PortableGenotypeSerializer,
        fallback_chrom: &str,
        columns: IdentityColumns,
        interner: &mut AlleleInterner,
        genotypes: &mut Vec<ETXRoaringGenotype>,
        identities: &mut Vec<IdentityRow>,
    ) -> GenericResult<()> {
        Self::decode_batch_into_genotypes(
            batch,
            sample_filter,
            decode_scope,
            serializer,
            genotypes,
        )?;
        Self::decode_batch_into_identities(batch, fallback_chrom, columns, interner, identities);
        Ok(())
    }

    pub(super) fn read_row_group_sync_identities(
        loader: &ParquetFileLoader,
        file_path: &str,
        row_group_index: usize,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        fallback_chrom: &str,
        columns: IdentityColumns,
        interner: &mut AlleleInterner,
    ) -> GenericResult<Vec<IdentityRow>> {
        let mut builder = loader.open_builder(file_path)?;
        let (projection, row_filter) =
            block_identity_pushdown_config(builder.parquet_schema(), row_filter_ids, columns);
        builder = builder.with_projection(projection);
        if let Some(filter) = row_filter {
            builder = builder.with_row_filter(filter);
        }
        let reader = builder
            .with_row_groups(vec![row_group_index])
            .build()
            .map_err(|e| {
                std::io::Error::other(format!("Failed to build reader for '{}': {}", file_path, e))
            })?;
        let mut identities = Vec::new();
        check_cancelled()?;
        for batch_result in reader {
            let batch = batch_result.map_err(|e| {
                std::io::Error::other(format!("Failed to read batch from '{}': {}", file_path, e))
            })?;
            Self::decode_batch_into_identities(
                &batch,
                fallback_chrom,
                columns,
                interner,
                &mut identities,
            );
        }
        Ok(identities)
    }

    pub(super) fn read_row_group_async_identities(
        store: &Arc<dyn ObjectStore>,
        file_path: &str,
        row_group_index: usize,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        fallback_chrom: &str,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        columns: IdentityColumns,
        interner: &mut AlleleInterner,
    ) -> GenericResult<Vec<IdentityRow>> {
        use object_store::path::Path as ObjectPath;
        use parquet::arrow::async_reader::SpawnedReader;

        let path = ObjectPath::from(file_path);
        let store =
            S3IoProfiler::global().observe(Arc::clone(store), s3_phases::ROW_GROUP_IDENTITIES);
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(store, path),
            object_store_runtime()?.handle().clone(),
        );
        let batches = object_store_runtime()?.block_on(async {
            let mut builder =
                open_row_group_stream_builder(reader, file_path, footer, ArrowReaderOptions::new())
                    .await?;
            let (projection, row_filter) =
                block_identity_pushdown_config(builder.parquet_schema(), row_filter_ids, columns);
            builder = builder.with_projection(projection);
            if let Some(filter) = row_filter {
                builder = builder.with_row_filter(filter);
            }
            let mut stream = builder
                .with_row_groups(vec![row_group_index])
                .build()
                .map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to build stream for '{}': {}",
                        file_path, e
                    ))
                })?;
            let mut batches = Vec::new();
            use futures::StreamExt;
            check_cancelled()?;
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to read batch from '{}': {}",
                        file_path, e
                    ))
                })?;
                batches.push(batch);
            }
            Ok::<_, Box<dyn Error>>(batches)
        })?;

        let mut identities = Vec::new();
        check_cancelled()?;
        for batch in batches {
            Self::decode_batch_into_identities(
                &batch,
                fallback_chrom,
                columns,
                interner,
                &mut identities,
            );
        }
        Ok(identities)
    }

    /// Decode one RecordBatch into identity rows.
    ///
    /// Prefers the real `chrom`/`pos` columns and falls back to CPRA id parsing
    /// (then `fallback_chrom`, `pos = 0`) for legacy shards that lack them.
    /// Alleles come only from projected `ref`/`alt` columns, interned through
    /// `interner`; a missing column, a [`IdentityColumns::Locus`] request, or a
    /// null cell all yield `alleles: None`. Alleles are never recovered from a
    /// CPRA id. Columns are downcast once per batch.
    fn decode_batch_into_identities(
        batch: &arrow::record_batch::RecordBatch,
        fallback_chrom: &str,
        columns: IdentityColumns,
        interner: &mut AlleleInterner,
        out: &mut Vec<IdentityRow>,
    ) {
        use arrow::array::{StringArray, UInt32Array};

        let id_col = genetic_entity_id_array(batch);
        let chrom_col = batch
            .column_by_name("chrom")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>());
        let pos_col = batch
            .column_by_name("pos")
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>());
        // Downcast once. Absent (not requested, or missing from a legacy shard)
        // and a failed Utf8 downcast share this `None`, so both omit alleles.
        let allele_cols = if columns.wants_alleles() {
            match (
                batch
                    .column_by_name("ref")
                    .and_then(|c| c.as_any().downcast_ref::<StringArray>()),
                batch
                    .column_by_name("alt")
                    .and_then(|c| c.as_any().downcast_ref::<StringArray>()),
            ) {
                (Some(reference), Some(alternate)) => Some((reference, alternate)),
                _ => None,
            }
        } else {
            None
        };

        out.reserve(batch.num_rows());
        for row in 0..batch.num_rows() {
            let id = id_col
                .and_then(|a| a.is_valid(row).then(|| a.value(row)))
                .unwrap_or("");

            let chrom_from_col =
                chrom_col.and_then(|a| a.is_valid(row).then(|| a.value(row).to_string()));
            let pos_from_col = pos_col.and_then(|a| a.is_valid(row).then(|| a.value(row)));

            let (chrom, pos) = match (chrom_from_col, pos_from_col) {
                (Some(chrom), Some(pos)) => (chrom, pos),
                // Legacy shard missing one or both columns: recover the locus
                // from the id (CPRA) and fill any remaining gap from column/fallback.
                (chrom_opt, pos_opt) => {
                    let parsed = empiroar_core::variant_id::parse(id);
                    let chrom = chrom_opt
                        .or_else(|| parsed.as_ref().map(|v| v.chrom.clone()))
                        .unwrap_or_else(|| fallback_chrom.to_string());
                    let pos = pos_opt
                        .or_else(|| parsed.as_ref().map(|v| v.position))
                        .unwrap_or(0);
                    (chrom, pos)
                }
            };
            let alleles = allele_cols.and_then(|(reference, alternate)| {
                (reference.is_valid(row) && alternate.is_valid(row))
                    .then(|| interner.alleles(reference.value(row), alternate.value(row)))
            });

            out.push((
                id.to_string(),
                DecodedVariantIdentity {
                    chrom,
                    position: pos,
                    alleles,
                },
            ));
        }
    }

    pub(super) fn read_row_group_async_genotype_batch(
        store: &Arc<dyn ObjectStore>,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<crate::parquet_utils::genotype_source::GenotypeBatch> {
        use object_store::path::Path as ObjectPath;
        use parquet::arrow::async_reader::SpawnedReader;

        let path = ObjectPath::from(file_path);
        let store =
            S3IoProfiler::global().observe(Arc::clone(store), s3_phases::ROW_GROUP_GENOTYPE_BATCH);
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(store, path),
            object_store_runtime()?.handle().clone(),
        );
        let batches = object_store_runtime()?.block_on(async {
            let mut builder = open_row_group_stream_builder(
                reader,
                file_path,
                footer,
                Self::genotype_batch_reader_options(row_filter_ids),
            )
            .await?;
            let (projection, row_filter) =
                metadata_decode_pushdown_config(builder.parquet_schema(), row_filter_ids);
            crate::decode_io_stats::record_row_group(projected_row_group_bytes(
                builder.metadata(),
                row_group_index,
                &projection,
            ));
            builder = builder.with_projection(projection);
            if let Some(filter) = row_filter {
                builder = builder.with_row_filter(filter);
            }

            let mut stream = builder
                .with_row_groups(vec![row_group_index])
                .build()
                .map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to build stream for '{}': {}",
                        file_path, e
                    ))
                })?;
            let mut batches = Vec::new();
            use futures::StreamExt;
            check_cancelled()?;
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result.map_err(|e| {
                    std::io::Error::other(format!(
                        "Failed to read batch from '{}': {}",
                        file_path, e
                    ))
                })?;
                batches.push(batch);
            }
            Ok::<_, Box<dyn Error>>(batches)
        })?;

        let mut out = crate::parquet_utils::genotype_source::GenotypeBatch::default();
        check_cancelled()?;
        for batch in batches {
            Self::decode_batch_into_genotype_batch(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                &mut out,
            )?;
        }
        Ok(out)
    }

    pub(super) fn read_row_group_sync_genotype_batch(
        loader: &ParquetFileLoader,
        file_path: &str,
        row_group_index: usize,
        sample_filter: &Option<CachedSampleFilter>,
        row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
        serializer: &PortableGenotypeSerializer,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
    ) -> GenericResult<crate::parquet_utils::genotype_source::GenotypeBatch> {
        let mut builder = loader.open_builder_with_options(
            file_path,
            Self::genotype_batch_reader_options(row_filter_ids),
        )?;
        let (projection, row_filter) =
            metadata_decode_pushdown_config(builder.parquet_schema(), row_filter_ids);
        crate::decode_io_stats::record_row_group(projected_row_group_bytes(
            builder.metadata(),
            row_group_index,
            &projection,
        ));
        builder = builder.with_projection(projection);
        if let Some(filter) = row_filter {
            builder = builder.with_row_filter(filter);
        }
        let reader = builder
            .with_row_groups(vec![row_group_index])
            .build()
            .map_err(|e| {
                std::io::Error::other(format!("Failed to build reader for '{}': {}", file_path, e))
            })?;
        let mut out = crate::parquet_utils::genotype_source::GenotypeBatch::default();
        check_cancelled()?;
        for batch_result in reader {
            let batch = batch_result.map_err(|e| {
                std::io::Error::other(format!("Failed to read batch from '{}': {}", file_path, e))
            })?;
            Self::decode_batch_into_genotype_batch(
                &batch,
                sample_filter,
                decode_scope,
                serializer,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Decode a single RecordBatch into oriented genotype rows.
    ///
    /// The column reads live in [`Self::decode_batch_into_genotypes`]. If a
    /// future change adds another `column_by_name` lookup there, the constant
    /// must be updated to match — the regression test
    /// `block_decode_columns_constant_matches_decoder_reads` in
    /// `tests/variant_suite/qc_pushdown.rs` is the safety net for this
    /// invariant.
    fn decode_batch_into_oriented(
        batch: &arrow::record_batch::RecordBatch,
        sample_filter: &Option<CachedSampleFilter>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
        serializer: &PortableGenotypeSerializer,
        out: &mut Vec<empiroar_core::genotype_orientation::OrientedGenotypeOwned>,
    ) -> GenericResult<()> {
        let mut genotypes = Vec::new();
        Self::decode_batch_into_genotypes(
            batch,
            sample_filter,
            decode_scope,
            serializer,
            &mut genotypes,
        )?;
        out.extend(
            genotypes
                .into_iter()
                .map(empiroar_core::genotype_orientation::OrientedGenotypeOwned::new),
        );
        Ok(())
    }

    /// Decode a single RecordBatch into genotype rows.
    ///
    /// A row whose payload fails to deserialize is dropped, which is why
    /// identity joins by id rather than by position.
    fn decode_batch_into_genotypes(
        batch: &arrow::record_batch::RecordBatch,
        sample_filter: &Option<CachedSampleFilter>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
        serializer: &PortableGenotypeSerializer,
        out: &mut Vec<ETXRoaringGenotype>,
    ) -> GenericResult<()> {
        use rayon::prelude::*;

        let id_array = genetic_entity_id_array(batch)
            .ok_or("Missing or invalid genetic_entity_id/id column")?;

        let genotypes_array = batch
            .column_by_name("genotypes")
            .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
            .ok_or("Missing or invalid 'genotypes' column")?;

        let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(batch);
        let full_scope = crate::container_scope::ContainerScope::full();
        let scope = decode_scope.unwrap_or(&full_scope);

        check_cancelled()?;
        let decoded: Vec<(
            ETXRoaringGenotype,
            crate::genotype_call_serialization::DecodeContribution,
        )> = (0..batch.num_rows())
            .into_par_iter()
            .with_min_len(ROW_PAR_THRESHOLD)
            .filter_map(|i| {
                let variant_id = id_array.value(i);
                let genotype_data = genotypes_array.value(i);
                #[cfg(test)]
                crate::genotype_call_serialization::testing::record_deserialize();
                let (mut genotype, contribution) =
                    serializer.deserialize_with_scope(genotype_data, variant_id, scope)?;
                if let Some(ref cached_filter) = sample_filter {
                    cached_filter.apply_to_genotype(&mut genotype);
                }
                apply_parquet_orientation_columns(
                    &mut genotype,
                    encoded_is_alt_col,
                    encoded_flip_col,
                    i,
                );
                Some((genotype, contribution))
            })
            .collect();
        let mut payload_bytes = 0u64;
        let mut containers_decoded = 0u64;
        let mut containers_skipped = 0u64;
        let mut cpu_ns = 0u64;
        for (genotype, contribution) in decoded {
            payload_bytes += contribution.payload_bytes;
            containers_decoded += contribution.containers_decoded;
            containers_skipped += contribution.containers_skipped;
            cpu_ns += contribution.cpu_ns;
            out.push(genotype);
        }
        if payload_bytes > 0 || containers_decoded > 0 || containers_skipped > 0 {
            crate::decode_io_stats::record_bitmap_decode(
                payload_bytes,
                containers_decoded,
                containers_skipped,
                cpu_ns,
            );
        }
        check_cancelled()?;
        Ok(())
    }

    fn decode_batch_into_genotype_batch(
        batch: &arrow::record_batch::RecordBatch,
        sample_filter: &Option<CachedSampleFilter>,
        decode_scope: Option<&crate::container_scope::ContainerScope>,
        serializer: &PortableGenotypeSerializer,
        out: &mut crate::parquet_utils::genotype_source::GenotypeBatch,
    ) -> GenericResult<()> {
        use crate::parquet_utils::genotype_source::oriented_row_from_record_batch;
        use crate::parquet_utils::OrientedVariantRow;
        use rayon::prelude::*;

        let id_array = genetic_entity_id_array(batch)
            .ok_or("Missing or invalid genetic_entity_id/id column")?;

        let genotypes_array = batch
            .column_by_name("genotypes")
            .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
            .ok_or("Missing or invalid 'genotypes' column")?;

        let fallback_chrom = batch
            .column_by_name("chrom")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .and_then(|a| a.is_valid(0).then(|| a.value(0).to_string()))
            .unwrap_or_default();
        let full_scope = crate::container_scope::ContainerScope::full();
        let scope = decode_scope.unwrap_or(&full_scope);
        check_cancelled()?;
        let decoded: Vec<(
            OrientedVariantRow,
            crate::genotype_call_serialization::DecodeContribution,
        )> = (0..batch.num_rows())
            .into_par_iter()
            .with_min_len(ROW_PAR_THRESHOLD)
            .filter_map(|i| {
                let variant_id = id_array.value(i);
                let genotype_data = genotypes_array.value(i);
                #[cfg(test)]
                crate::genotype_call_serialization::testing::record_deserialize();
                let Some((mut genotype, contribution)) =
                    serializer.deserialize_with_scope(genotype_data, variant_id, scope)
                else {
                    // Without this a row the RowFilter kept but whose payload is
                    // corrupt would vanish from an export with no trace.
                    warn!("Skipping variant with undecodable genotype: {variant_id}");
                    return None;
                };
                if let Some(ref cached_filter) = sample_filter {
                    cached_filter.apply_to_genotype(&mut genotype);
                }
                Some((
                    oriented_row_from_record_batch(batch, i, &fallback_chrom, genotype),
                    contribution,
                ))
            })
            .collect();
        let mut payload_bytes = 0u64;
        let mut containers_decoded = 0u64;
        let mut containers_skipped = 0u64;
        let mut cpu_ns = 0u64;
        let mut rows = Vec::with_capacity(decoded.len());
        for (row, contribution) in decoded {
            payload_bytes += contribution.payload_bytes;
            containers_decoded += contribution.containers_decoded;
            containers_skipped += contribution.containers_skipped;
            cpu_ns += contribution.cpu_ns;
            rows.push(row);
        }
        if payload_bytes > 0 || containers_decoded > 0 || containers_skipped > 0 {
            crate::decode_io_stats::record_bitmap_decode(
                payload_bytes,
                containers_decoded,
                containers_skipped,
                cpu_ns,
            );
        }

        out.rows.extend(rows);
        Ok(())
    }
}
