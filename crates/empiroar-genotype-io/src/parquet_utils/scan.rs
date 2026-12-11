//! Row scans over written genotype parquet files.

use std::fs::File;
use std::io;
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;

use crate::genotype_call_serialization::{GenotypeSerializer, PortableGenotypeSerializer};

/// Extract the position range and row count from a parquet file.
///
/// Returns `(min_pos, max_pos, row_count)`. The scan already visits every
/// batch to compute the range, so the row count comes for free in the same
/// pass and lets the rescan path populate [`crate::parquet_utils::ChromosomeFileMapping::row_count`].
pub(super) fn extract_position_range(file_path: &Path) -> io::Result<(u32, u32, usize)> {
    use arrow::array::UInt32Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    // Read actual data to find min/max positions
    let file = File::open(file_path)?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| io::Error::other(format!("Failed to create reader: {}", e)))?;

    let reader = builder
        .build()
        .map_err(|e| io::Error::other(format!("Failed to build reader: {}", e)))?;

    let mut min_pos = u32::MAX;
    let mut max_pos = 0;
    let mut row_count = 0usize;

    // Process each batch in the file
    for batch_result in reader {
        let batch =
            batch_result.map_err(|e| io::Error::other(format!("Failed to read batch: {}", e)))?;

        // Get the 'pos' column
        let pos_column = batch
            .column_by_name("pos")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing 'pos' column"))?;

        // Downcast to concrete type
        let pos_array = pos_column
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Could not convert 'pos' column to UInt32Array",
                )
            })?;

        row_count += pos_array.len();

        // Find min and max in this batch
        for i in 0..pos_array.len() {
            let pos = pos_array.value(i);
            min_pos = min_pos.min(pos);
            max_pos = max_pos.max(pos);
        }
    }

    // If no positions were found, use defaults
    if min_pos == u32::MAX {
        min_pos = 0;
    }

    Ok((min_pos, max_pos, row_count))
}

/// Loads and deserializes ETXRoaringGenotype instances from a Parquet file
pub fn load_genotypes_from_parquet(
    file_path: &Path,
) -> io::Result<impl Iterator<Item = ETXRoaringGenotype>> {
    use arrow::array::BinaryArray;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    // Open the parquet file
    let file = File::open(file_path)?;

    // Create a batch reader from the file
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| io::Error::other(format!("Failed to create reader: {}", e)))?;

    let reader = builder
        .build()
        .map_err(|e| io::Error::other(format!("Failed to build reader: {}", e)))?;

    let mut result = Vec::new();

    // Initialize serializer once outside the loops
    let serializer = PortableGenotypeSerializer;

    // Process each batch in the file
    for batch_result in reader {
        let batch =
            batch_result.map_err(|e| io::Error::other(format!("Failed to read batch: {}", e)))?;

        // Get the identity and 'genotypes' columns
        let id_array = crate::parquet_utils::genotype_source::genetic_entity_id_array(&batch)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing or invalid genetic_entity_id/id column",
                )
            })?;

        let genotypes_column = batch.column_by_name("genotypes").ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Missing 'genotypes' column")
        })?;

        let genotypes_array = genotypes_column
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Could not convert 'genotypes' column to BinaryArray",
                )
            })?;

        // Process each row in the batch
        for i in 0..batch.num_rows() {
            let variant_id = id_array.value(i);
            let genotype_data = genotypes_array.value(i);

            // Deserialize the genotype
            if let Some(genotype) = serializer.deserialize(genotype_data, variant_id) {
                result.push(genotype);
            }
        }
    }

    println!(
        "Loaded {} genotypes from {}",
        result.len(),
        file_path.display()
    );

    // Return the collected genotypes as an iterator
    Ok(result.into_iter())
}
