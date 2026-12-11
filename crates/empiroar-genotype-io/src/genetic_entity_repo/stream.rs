//! Variant stream that keeps one parquet file open across its row groups.

use arrow::array::{Array, BinaryArray};
use empiroar_core::cancel::is_cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use log::info;

use crate::genotype_call_serialization::PortableGenotypeSerializer;
use crate::parquet_utils::genotype_source::{
    apply_parquet_orientation_columns, genetic_entity_id_array, parquet_orientation_arrays,
};

use super::{check_cancelled, CachedSampleFilter, GenericResult, ParquetFileLoader};

/// Efficient variant streaming iterator that persists file handles/bytes across row groups.
///
/// This iterator fixes the performance bug where files were re-opened/re-downloaded for
/// each row group. Now each file is loaded once and all its row groups are read before
/// moving to the next file.
///
/// Memory behavior:
/// - For GCS: Holds one file's bytes in memory while processing all its row groups
/// - For local: Keeps file handle open while processing all its row groups
/// - Files are released when moving to the next file
pub struct VariantStreamIterator {
    /// File loader for efficient file access
    file_loader: ParquetFileLoader,
    /// Ordered list of relative file paths to process
    file_paths: Vec<String>,
    /// Current file index
    file_index: usize,

    /// Current reader for the loaded file
    current_reader: Option<parquet::arrow::arrow_reader::ParquetRecordBatchReader>,

    /// Number of row groups to yield per batch
    row_groups_per_batch: usize,
    /// Optional sample filter to apply to genotypes
    cached_sample_filter: Option<CachedSampleFilter>,
    /// Containers to deserialize. `None` keeps every container. A sample
    /// filter does not set this: it remaps after a full decode.
    decode_scope: Option<crate::container_scope::ContainerScope>,
    /// Flag to track if iteration is complete
    finished: bool,
}

impl VariantStreamIterator {
    /// Create a new variant stream iterator
    pub(super) fn new(
        file_loader: ParquetFileLoader,
        file_paths: Vec<String>,
        row_groups_per_batch: usize,
        cached_sample_filter: Option<CachedSampleFilter>,
        decode_scope: Option<crate::container_scope::ContainerScope>,
    ) -> Self {
        Self {
            file_loader,
            file_paths,
            file_index: 0,
            current_reader: None,
            row_groups_per_batch,
            cached_sample_filter,
            decode_scope,
            finished: false,
        }
    }

    /// Load the next file and create a reader for it
    fn load_next_file(&mut self) -> GenericResult<bool> {
        check_cancelled()?;
        if self.file_index >= self.file_paths.len() {
            return Ok(false);
        }

        let file_path = &self.file_paths[self.file_index];
        info!(
            "Loading parquet file {}/{}: {}",
            self.file_index + 1,
            self.file_paths.len(),
            file_path
        );

        let reader = self.file_loader.open_reader(file_path, None)?;

        self.current_reader = Some(reader);
        self.file_index += 1;

        Ok(true)
    }

    /// Read variants from the current reader
    fn read_batch(&mut self) -> GenericResult<Vec<ETXRoaringGenotype>> {
        let reader = match self.current_reader.as_mut() {
            Some(r) => r,
            None => return Ok(Vec::new()),
        };

        let serializer = PortableGenotypeSerializer;
        let mut variants = Vec::new();
        let mut row_groups_read = 0;

        // Read row_groups_per_batch row groups from the current reader
        check_cancelled()?;
        while row_groups_read < self.row_groups_per_batch {
            match reader.next() {
                Some(batch_result) => {
                    let batch = batch_result.map_err(|e| format!("Failed to read batch: {}", e))?;

                    // Get required columns
                    let id_array = genetic_entity_id_array(&batch).ok_or_else(|| {
                        "Missing or invalid genetic_entity_id/id column".to_string()
                    })?;

                    let genotypes_column = batch
                        .column_by_name("genotypes")
                        .ok_or_else(|| "Missing 'genotypes' column".to_string())?;

                    let genotypes_array = genotypes_column
                        .as_any()
                        .downcast_ref::<BinaryArray>()
                        .ok_or_else(|| {
                        "Could not convert 'genotypes' column to BinaryArray".to_string()
                    })?;

                    let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(&batch);

                    // Process each row in the batch. Counters are summed here and
                    // recorded once, so a batch is one observation.
                    let full_scope = crate::container_scope::ContainerScope::full();
                    let scope = self.decode_scope.as_ref().unwrap_or(&full_scope);
                    let mut payload_bytes = 0u64;
                    let mut containers_decoded = 0u64;
                    let mut containers_skipped = 0u64;
                    let mut cpu_ns = 0u64;
                    for i in 0..batch.num_rows() {
                        let variant_id = id_array.value(i);
                        let genotype_data = genotypes_array.value(i);

                        // The scope drops containers the caller will never read;
                        // the sample filter remaps after decode.
                        if let Some((mut genotype, contribution)) =
                            serializer.deserialize_with_scope(genotype_data, variant_id, scope)
                        {
                            payload_bytes += contribution.payload_bytes;
                            containers_decoded += contribution.containers_decoded;
                            containers_skipped += contribution.containers_skipped;
                            cpu_ns += contribution.cpu_ns;
                            apply_parquet_orientation_columns(
                                &mut genotype,
                                encoded_is_alt_col,
                                encoded_flip_col,
                                i,
                            );
                            // Apply cached sample filter if provided
                            if let Some(ref cached_filter) = self.cached_sample_filter {
                                cached_filter.apply_to_genotype(&mut genotype);
                            }
                            variants.push(genotype);
                        }
                    }
                    if payload_bytes > 0 || containers_decoded > 0 || containers_skipped > 0 {
                        crate::decode_io_stats::record_bitmap_decode(
                            payload_bytes,
                            containers_decoded,
                            containers_skipped,
                            cpu_ns,
                        );
                    }

                    row_groups_read += 1;
                }
                None => {
                    // Reader exhausted - the next call to next() will load the next file
                    self.current_reader = None;
                    break;
                }
            }
        }

        Ok(variants)
    }
}

impl Iterator for VariantStreamIterator {
    type Item = GenericResult<Vec<ETXRoaringGenotype>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        if let Err(error) = check_cancelled() {
            self.finished = true;
            return Some(Err(error));
        }

        loop {
            // Try to read from current reader
            if self.current_reader.is_some() {
                match self.read_batch() {
                    Ok(variants) if !variants.is_empty() => {
                        return Some(Ok(variants));
                    }
                    Ok(_) => {
                        // Empty batch but no error - reader was exhausted in read_batch
                        // Continue to try loading next file
                    }
                    Err(e) => {
                        if is_cancelled() {
                            self.finished = true;
                        }
                        return Some(Err(e));
                    }
                }
            }

            // Need to load next file
            match self.load_next_file() {
                Ok(true) => {
                    // Successfully loaded next file, continue loop to read from it
                }
                Ok(false) => {
                    // No more files
                    self.finished = true;
                    return None;
                }
                Err(e) => return Some(Err(e)),
            }
        }
    }
}
