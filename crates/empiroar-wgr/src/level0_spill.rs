//! Append-only raw file for one trait's Level 0 block predictions.
//!
//! The writer streams each block's matrix to disk and drops it before
//! returning. The reader reconstructs `Level0BlockResult` values; a short
//! file is an I/O error, not a short matrix.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use ndarray::{s, Array2, ArrayView2};

use crate::entities::WgrError;
use crate::loco_generator::{CompactPredictionBlock, Level0Block, Level0BlockResult};

const MAGIC: &[u8; 8] = b"L0SPILL1";
const BLOCK_COUNT_OFFSET: u64 = 24;
const MAX_CHROMOSOME_BYTES: u32 = 64;
const WRITE_BUFFER_BYTES: usize = 1024 * 1024;

/// Bytes written and blocks appended after a successful finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Level0SpillStats {
    pub bytes: u64,
    pub block_count: u64,
}

/// Appends Level 0 block predictions to a little-endian raw file.
///
/// Does not retain prediction matrices after `append` returns.
pub struct Level0SpillWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    n_union: usize,
    n_lambdas: usize,
    block_count: u64,
}

impl Level0SpillWriter {
    /// Create or truncate `path`. Header `n_union` and `n_lambdas` are fixed.
    ///
    /// Uses a 1 MiB `BufWriter`. `block_count` is 0 until `finish`.
    pub fn create(path: &Path, n_union: usize, n_lambdas: usize) -> Result<Self, WgrError> {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .read(true)
            .open(path)
            .map_err(|e| {
                WgrError::IoError(format!(
                    "Failed to create Level 0 spill {}: {e}",
                    path.display()
                ))
            })?;
        let mut writer = BufWriter::with_capacity(WRITE_BUFFER_BYTES, file);
        writer
            .write_all(MAGIC)
            .and_then(|_| writer.write_all(&(n_union as u64).to_le_bytes()))
            .and_then(|_| writer.write_all(&(n_lambdas as u64).to_le_bytes()))
            .and_then(|_| writer.write_all(&0u64.to_le_bytes()))
            .map_err(|e| {
                WgrError::IoError(format!(
                    "Failed to write Level 0 spill header {}: {e}",
                    path.display()
                ))
            })?;
        Ok(Self {
            path: path.to_path_buf(),
            writer,
            n_union,
            n_lambdas,
            block_count: 0,
        })
    }

    /// Append one block. Does not retain `result.predictions.values` after return.
    ///
    /// Rejects a block whose `n_union` or column count disagrees with the header,
    /// and a compact block whose `row_indices` length is not `nrows`.
    pub fn append(&mut self, result: Level0BlockResult) -> Result<(), WgrError> {
        let Level0BlockResult {
            block_info,
            predictions,
            block_duration_ms,
            phenotype_level0_time_ms,
            gram_matrix_time_ms,
            preprocess_time_ms,
            shared_preprocess_time_ms,
            shared_gram_time_ms,
        } = result;
        let CompactPredictionBlock {
            row_indices,
            values,
            n_union,
        } = predictions;

        if n_union != self.n_union {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 spill block {} n_union {n_union} does not match header {}",
                block_info.block_index, self.n_union
            )));
        }
        let n_rows = values.nrows();
        let n_lambdas = values.ncols();
        if n_lambdas != self.n_lambdas {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 spill block {} n_lambdas {n_lambdas} does not match header {}",
                block_info.block_index, self.n_lambdas
            )));
        }
        match &row_indices {
            Some(indices) if indices.len() != n_rows => {
                return Err(WgrError::InvalidInput(format!(
                    "Level 0 spill block {} row_indices length {} does not match n_rows {n_rows}",
                    block_info.block_index,
                    indices.len()
                )));
            }
            Some(_) | None => {}
        }

        let chrom_bytes = block_info.chromosome.as_bytes();
        if chrom_bytes.len() > MAX_CHROMOSOME_BYTES as usize {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 spill chromosome byte length {} exceeds {MAX_CHROMOSOME_BYTES}",
                chrom_bytes.len()
            )));
        }

        let row_indices_len = match &row_indices {
            Some(indices) => indices.len() as u64,
            None => 0,
        };

        let write_meta = (|| {
            self.writer
                .write_all(&(block_info.block_index as u64).to_le_bytes())?;
            self.writer
                .write_all(&(block_info.start_snp as u64).to_le_bytes())?;
            self.writer
                .write_all(&(block_info.end_snp as u64).to_le_bytes())?;
            self.writer
                .write_all(&(block_info.n_snps as u64).to_le_bytes())?;
            self.writer
                .write_all(&(chrom_bytes.len() as u32).to_le_bytes())?;
            self.writer.write_all(chrom_bytes)?;
            self.writer
                .write_all(&(block_duration_ms as u64).to_le_bytes())?;
            self.writer
                .write_all(&(phenotype_level0_time_ms as u64).to_le_bytes())?;
            self.writer
                .write_all(&(gram_matrix_time_ms as u64).to_le_bytes())?;
            self.writer
                .write_all(&(preprocess_time_ms as u64).to_le_bytes())?;
            self.writer
                .write_all(&(shared_preprocess_time_ms as u64).to_le_bytes())?;
            self.writer
                .write_all(&(shared_gram_time_ms as u64).to_le_bytes())?;
            self.writer.write_all(&(n_rows as u64).to_le_bytes())?;
            self.writer.write_all(&row_indices_len.to_le_bytes())?;
            if let Some(indices) = &row_indices {
                let mut index_bytes = Vec::with_capacity(indices.len() * 4);
                for &idx in indices {
                    index_bytes.extend_from_slice(&idx.to_le_bytes());
                }
                self.writer.write_all(&index_bytes)?;
            }
            write_f64_slice_le(&mut self.writer, values.as_slice().expect("contiguous"))?;
            Ok(())
        })();
        // Drop the matrix before returning, including on a mid-record write error.
        drop(values);
        drop(row_indices);
        write_meta.map_err(|e: std::io::Error| {
            WgrError::IoError(format!(
                "Failed to append Level 0 spill block {}: {e}",
                block_info.block_index
            ))
        })?;
        self.block_count += 1;
        Ok(())
    }

    /// Flush, patch `block_count` in the header, and sync.
    ///
    /// Returns the file length and the number of blocks written.
    pub fn finish(mut self) -> Result<Level0SpillStats, WgrError> {
        self.writer.flush().map_err(|e| {
            WgrError::IoError(format!(
                "Failed to flush Level 0 spill {}: {e}",
                self.path.display()
            ))
        })?;
        let file = self.writer.get_mut();
        file.seek(SeekFrom::Start(BLOCK_COUNT_OFFSET))
            .and_then(|_| file.write_all(&self.block_count.to_le_bytes()))
            .and_then(|_| file.sync_all())
            .map_err(|e| {
                WgrError::IoError(format!(
                    "Failed to finish Level 0 spill {}: {e}",
                    self.path.display()
                ))
            })?;
        let bytes = file.metadata().map(|m| m.len()).map_err(|e| {
            WgrError::IoError(format!(
                "Failed to stat Level 0 spill {}: {e}",
                self.path.display()
            ))
        })?;
        Ok(Level0SpillStats {
            bytes,
            block_count: self.block_count,
        })
    }
}

fn write_f64_slice_le(writer: &mut impl Write, values: &[f64]) -> std::io::Result<()> {
    // `BufWriter` already holds `WRITE_BUFFER_BYTES`. Convert one chunk at a
    // time into that same bound instead of a second `values.len() * 8` buffer.
    // `to_le_bytes` keeps the file little-endian on a big-endian host.
    let chunk_len = (WRITE_BUFFER_BYTES / 8).max(1);
    let mut value_bytes = vec![0u8; chunk_len.min(values.len()) * 8];
    for chunk in values.chunks(chunk_len) {
        let nbytes = chunk.len() * 8;
        for (index, value) in chunk.iter().enumerate() {
            let start = index * 8;
            value_bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&value_bytes[..nbytes])?;
    }
    Ok(())
}

/// Reads a finished Level 0 spill file.
#[derive(Debug)]
pub struct Level0SpillReader {
    path: PathBuf,
    reader: BufReader<File>,
    n_union: usize,
    n_lambdas: usize,
    block_count: u64,
}

impl Level0SpillReader {
    /// Open a finished spill file and parse its header.
    pub fn open(path: &Path) -> Result<Self, WgrError> {
        let mut file = File::open(path).map_err(|e| {
            WgrError::IoError(format!(
                "Failed to open Level 0 spill {}: {e}",
                path.display()
            ))
        })?;
        let mut magic = [0u8; 8];
        read_exact_io(&mut file, &mut magic, path, "header magic")?;
        if &magic != MAGIC {
            return Err(WgrError::IoError(format!(
                "Level 0 spill {} has bad magic {:02x?}",
                path.display(),
                magic
            )));
        }
        let n_union = read_u64(&mut file, path, "header n_union")? as usize;
        let n_lambdas = read_u64(&mut file, path, "header n_lambdas")? as usize;
        let block_count = read_u64(&mut file, path, "header block_count")?;
        Ok(Self {
            path: path.to_path_buf(),
            reader: BufReader::new(file),
            n_union,
            n_lambdas,
            block_count,
        })
    }

    pub fn n_union(&self) -> usize {
        self.n_union
    }

    pub fn n_lambdas(&self) -> usize {
        self.n_lambdas
    }

    pub fn block_count(&self) -> u64 {
        self.block_count
    }

    /// Read every block into `Level0BlockResult`.
    ///
    /// A short file, a bad magic, a truncated record, or a `block_count`
    /// mismatch is `WgrError::IoError`, not a short matrix.
    pub fn read_all(&mut self) -> Result<Vec<Level0BlockResult>, WgrError> {
        let mut blocks = Vec::with_capacity(usize::try_from(self.block_count).unwrap_or(0));
        for ordinal in 0..self.block_count {
            blocks.push(self.read_block(ordinal)?);
        }
        let mut extra = [0u8; 1];
        match self.reader.read(&mut extra) {
            Ok(0) => Ok(blocks),
            Ok(_) => Err(WgrError::IoError(format!(
                "Level 0 spill {} has trailing bytes after {} blocks",
                self.path.display(),
                self.block_count
            ))),
            Err(e) => Err(WgrError::IoError(format!(
                "Failed to check Level 0 spill {} trailer: {e}",
                self.path.display()
            ))),
        }
    }

    fn read_block(&mut self, ordinal: u64) -> Result<Level0BlockResult, WgrError> {
        let path = &self.path;
        let block_index = read_u64(&mut self.reader, path, "block_index")? as usize;
        let start_snp = read_u64(&mut self.reader, path, "start_snp")? as usize;
        let end_snp = read_u64(&mut self.reader, path, "end_snp")? as usize;
        let n_snps = read_u64(&mut self.reader, path, "n_snps")? as usize;
        let chrom_len = read_u32(&mut self.reader, path, "chromosome length")?;
        if chrom_len > MAX_CHROMOSOME_BYTES {
            return Err(WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} chromosome byte length {chrom_len} exceeds {MAX_CHROMOSOME_BYTES}",
                path.display()
            )));
        }
        let mut chrom_bytes = vec![0u8; chrom_len as usize];
        read_exact_io(&mut self.reader, &mut chrom_bytes, path, "chromosome bytes")?;
        let chromosome = String::from_utf8(chrom_bytes).map_err(|e| {
            WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} chromosome is not utf-8: {e}",
                path.display()
            ))
        })?;
        let block_duration_ms = read_u64(&mut self.reader, path, "block_duration_ms")? as u128;
        let phenotype_level0_time_ms =
            read_u64(&mut self.reader, path, "phenotype_level0_time_ms")? as u128;
        let gram_matrix_time_ms = read_u64(&mut self.reader, path, "gram_matrix_time_ms")? as u128;
        let preprocess_time_ms = read_u64(&mut self.reader, path, "preprocess_time_ms")? as u128;
        let shared_preprocess_time_ms =
            read_u64(&mut self.reader, path, "shared_preprocess_time_ms")? as u128;
        let shared_gram_time_ms = read_u64(&mut self.reader, path, "shared_gram_time_ms")? as u128;
        let n_rows = read_u64(&mut self.reader, path, "n_rows")? as usize;
        let row_indices_len = read_u64(&mut self.reader, path, "row_indices_len")? as usize;
        let row_indices = if row_indices_len == 0 {
            None
        } else {
            if row_indices_len != n_rows {
                return Err(WgrError::IoError(format!(
                    "Level 0 spill {} block {ordinal} row_indices_len {row_indices_len} does not match n_rows {n_rows}",
                    path.display()
                )));
            }
            let index_bytes = row_indices_len.checked_mul(4).ok_or_else(|| {
                WgrError::IoError(format!(
                    "Level 0 spill {} block {ordinal} row index byte count overflow",
                    path.display()
                ))
            })?;
            let mut raw = vec![0u8; index_bytes];
            read_exact_io(&mut self.reader, &mut raw, path, "row index")?;
            let indices = raw
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
                .collect();
            Some(indices)
        };
        let n_values = n_rows.checked_mul(self.n_lambdas).ok_or_else(|| {
            WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} value count overflow",
                path.display()
            ))
        })?;
        let value_bytes = n_values.checked_mul(8).ok_or_else(|| {
            WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} value byte count overflow",
                path.display()
            ))
        })?;
        let mut raw = vec![0u8; value_bytes];
        read_exact_io(&mut self.reader, &mut raw, path, "prediction value")?;
        let buf = raw
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8-byte chunk")))
            .collect();
        let values = Array2::from_shape_vec((n_rows, self.n_lambdas), buf).map_err(|e| {
            WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} value shape: {e}",
                path.display()
            ))
        })?;
        Ok(Level0BlockResult {
            block_info: Level0Block {
                chromosome,
                block_index,
                start_snp,
                end_snp,
                n_snps,
            },
            predictions: CompactPredictionBlock {
                row_indices,
                values,
                n_union: self.n_union,
            },
            block_duration_ms,
            phenotype_level0_time_ms,
            gram_matrix_time_ms,
            preprocess_time_ms,
            shared_preprocess_time_ms,
            shared_gram_time_ms,
        })
    }
}

/// Open `path` and read every Level 0 block.
pub fn read_level0_spill(path: &Path) -> Result<Vec<Level0BlockResult>, WgrError> {
    Level0SpillReader::open(path)?.read_all()
}

/// One column tile of a Level 0 spill, in extraction-order rows.
///
/// `col_start` is the feature index of this tile in the full combined matrix.
/// `features` borrows the reader's tile buffer and is invalid after `visit`
/// returns.
pub struct Level0FeatureTile<'a> {
    pub col_start: usize,
    pub features: ArrayView2<'a, f64>,
}

/// Stream a spill as extraction-order column tiles.
///
/// `visit` sees one tile at a time. The full combined matrix is never
/// allocated. `tile_cols` is the maximum feature width of a tile; a block is
/// not split, so a tile may be one block when the block is wider than
/// `tile_cols`.
pub fn for_each_level0_feature_tile<F>(
    path: &Path,
    extraction_order: &[usize],
    tile_cols: usize,
    mut visit: F,
) -> Result<Vec<crate::loco_generator::Level0BlockSummary>, WgrError>
where
    F: FnMut(&Level0FeatureTile<'_>) -> Result<(), WgrError>,
{
    if tile_cols == 0 {
        return Err(WgrError::InvalidInput(
            "Level 0 feature tile width must be positive".to_string(),
        ));
    }
    let mut reader = Level0SpillReader::open(path)?;
    if reader.block_count == 0 {
        return Err(WgrError::InvalidInput(
            "No Level 0 results to combine".to_string(),
        ));
    }
    let n_output_rows = extraction_order.len();
    let n_lambdas = reader.n_lambdas;
    let n_union = reader.n_union;
    let mut extraction_lookup = vec![usize::MAX; n_union];
    for (output_idx, &union_idx) in extraction_order.iter().enumerate() {
        if union_idx >= n_union {
            return Err(WgrError::InvalidInput(format!(
                "Extraction index {union_idx} out of bounds for union sample size {n_union}"
            )));
        }
        extraction_lookup[union_idx] = output_idx;
    }
    let n_blocks = usize::try_from(reader.block_count).unwrap_or(0);
    let mut summaries = Vec::with_capacity(n_blocks);
    let mut tile_start = 0usize;
    let mut tile = Array2::zeros((n_output_rows, tile_cols.min(n_lambdas).max(1)));
    let mut tile_filled = 0usize;
    for ordinal in 0..reader.block_count {
        let block = reader.read_block(ordinal)?;
        let n_block_features = block.predictions.values.ncols();
        if n_block_features != n_lambdas {
            return Err(WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} has {n_block_features} columns, header has {n_lambdas}",
                path.display()
            )));
        }
        if block.predictions.n_union != n_union {
            return Err(WgrError::InvalidInput(format!(
                "Inconsistent union sample size across Level 0 blocks: {} vs {n_union}",
                block.predictions.n_union
            )));
        }
        summaries.push(crate::loco_generator::Level0BlockSummary::from(&block));
        if tile_filled > 0 && tile_filled + n_block_features > tile.ncols() {
            visit(&Level0FeatureTile {
                col_start: tile_start,
                features: tile.slice(s![.., ..tile_filled]),
            })?;
            tile_start += tile_filled;
            tile_filled = 0;
            tile.fill(0.0);
        }
        if n_block_features > tile.ncols() {
            tile = Array2::zeros((n_output_rows, n_block_features));
        }
        for (compact_row, union_idx) in block.predictions.row_mapping() {
            if union_idx >= n_union {
                return Err(WgrError::InvalidInput(format!(
                    "Prediction row index {union_idx} out of bounds for union sample size {n_union}"
                )));
            }
            let output_row = extraction_lookup[union_idx];
            if output_row == usize::MAX {
                continue;
            }
            let src = block.predictions.values.row(compact_row);
            tile.slice_mut(s![output_row, tile_filled..tile_filled + n_block_features])
                .assign(&src);
        }
        tile_filled += n_block_features;
    }
    if tile_filled > 0 {
        visit(&Level0FeatureTile {
            col_start: tile_start,
            features: tile.slice(s![.., ..tile_filled]),
        })?;
    }
    let mut extra = [0u8; 1];
    match reader.reader.read(&mut extra) {
        Ok(0) => Ok(summaries),
        Ok(_) => Err(WgrError::IoError(format!(
            "Level 0 spill {} has trailing bytes after {} blocks",
            path.display(),
            reader.block_count
        ))),
        Err(e) => Err(WgrError::IoError(format!(
            "Failed to check Level 0 spill {} trailer: {e}",
            path.display()
        ))),
    }
}

/// Scatter one spill file into an extraction-order feature matrix.
///
/// One block is resident at a time. The returned summaries carry the column
/// counts Level 1 needs; the prediction matrices are dropped after the scatter.
pub fn combine_level0_spill(
    path: &Path,
    extraction_order: &[usize],
) -> Result<(Array2<f64>, Vec<crate::loco_generator::Level0BlockSummary>), WgrError> {
    let mut reader = Level0SpillReader::open(path)?;
    if reader.block_count == 0 {
        return Err(WgrError::InvalidInput(
            "No Level 0 results to combine".to_string(),
        ));
    }
    let n_output_rows = extraction_order.len();
    let n_lambdas = reader.n_lambdas;
    let n_blocks = usize::try_from(reader.block_count).unwrap_or(0);
    let total_features = n_blocks
        .checked_mul(n_lambdas)
        .ok_or_else(|| WgrError::InvalidInput("Level 0 feature count overflow".to_string()))?;
    if total_features == 0 {
        return Err(WgrError::InvalidInput(
            "Total features is zero - cannot combine empty feature matrices".to_string(),
        ));
    }
    let n_union = reader.n_union;
    let mut extraction_lookup = vec![usize::MAX; n_union];
    for (output_idx, &union_idx) in extraction_order.iter().enumerate() {
        if union_idx >= n_union {
            return Err(WgrError::InvalidInput(format!(
                "Extraction index {union_idx} out of bounds for union sample size {n_union}"
            )));
        }
        extraction_lookup[union_idx] = output_idx;
    }
    let mut combined = Array2::zeros((n_output_rows, total_features));
    let mut summaries = Vec::with_capacity(n_blocks);
    for ordinal in 0..reader.block_count {
        let block = reader.read_block(ordinal)?;
        let n_block_features = block.predictions.values.ncols();
        let col_offset = (ordinal as usize)
            .checked_mul(n_lambdas)
            .ok_or_else(|| WgrError::InvalidInput("Level 0 column offset overflow".to_string()))?;
        if n_block_features != n_lambdas {
            return Err(WgrError::IoError(format!(
                "Level 0 spill {} block {ordinal} has {n_block_features} columns, header has {n_lambdas}",
                path.display()
            )));
        }
        if block.predictions.n_union != n_union {
            return Err(WgrError::InvalidInput(format!(
                "Inconsistent union sample size across Level 0 blocks: {} vs {n_union}",
                block.predictions.n_union
            )));
        }
        summaries.push(crate::loco_generator::Level0BlockSummary::from(&block));
        for (compact_row, union_idx) in block.predictions.row_mapping() {
            if union_idx >= n_union {
                return Err(WgrError::InvalidInput(format!(
                    "Prediction row index {union_idx} out of bounds for union sample size {n_union}"
                )));
            }
            let output_row = extraction_lookup[union_idx];
            if output_row == usize::MAX {
                continue;
            }
            let src = block.predictions.values.row(compact_row);
            combined
                .slice_mut(s![output_row, col_offset..col_offset + n_block_features])
                .assign(&src);
        }
    }
    let mut extra = [0u8; 1];
    match reader.reader.read(&mut extra) {
        Ok(0) => Ok((combined, summaries)),
        Ok(_) => Err(WgrError::IoError(format!(
            "Level 0 spill {} has trailing bytes after {} blocks",
            path.display(),
            reader.block_count
        ))),
        Err(e) => Err(WgrError::IoError(format!(
            "Failed to check Level 0 spill {} trailer: {e}",
            path.display()
        ))),
    }
}

fn read_exact_io<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    path: &Path,
    what: &str,
) -> Result<(), WgrError> {
    reader.read_exact(buf).map_err(|e| {
        WgrError::IoError(format!(
            "Level 0 spill {} truncated while reading {what}: {e}",
            path.display()
        ))
    })
}

fn read_u64<R: Read>(reader: &mut R, path: &Path, what: &str) -> Result<u64, WgrError> {
    let mut buf = [0u8; 8];
    read_exact_io(reader, &mut buf, path, what)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_u32<R: Read>(reader: &mut R, path: &Path, what: &str) -> Result<u32, WgrError> {
    let mut buf = [0u8; 4];
    read_exact_io(reader, &mut buf, path, what)?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loco_generator::Level0BlockSummary;

    fn sample_result(
        block_index: usize,
        chromosome: &str,
        row_indices: Option<Vec<u32>>,
        values: Array2<f64>,
        n_union: usize,
    ) -> Level0BlockResult {
        Level0BlockResult {
            block_info: Level0Block {
                chromosome: chromosome.to_string(),
                block_index,
                start_snp: 10 + block_index,
                end_snp: 40 + block_index,
                n_snps: 30,
            },
            predictions: CompactPredictionBlock {
                row_indices,
                values,
                n_union,
            },
            block_duration_ms: 11 + block_index as u128,
            phenotype_level0_time_ms: 22 + block_index as u128,
            gram_matrix_time_ms: 33 + block_index as u128,
            preprocess_time_ms: 44 + block_index as u128,
            shared_preprocess_time_ms: 55 + block_index as u128,
            shared_gram_time_ms: 66 + block_index as u128,
        }
    }

    fn assert_block_eq(got: &Level0BlockResult, expect: &Level0BlockResult) {
        assert_eq!(got.block_info.block_index, expect.block_info.block_index);
        assert_eq!(got.block_info.start_snp, expect.block_info.start_snp);
        assert_eq!(got.block_info.end_snp, expect.block_info.end_snp);
        assert_eq!(got.block_info.n_snps, expect.block_info.n_snps);
        assert_eq!(got.block_info.chromosome, expect.block_info.chromosome);
        assert_eq!(got.block_duration_ms, expect.block_duration_ms);
        assert_eq!(
            got.phenotype_level0_time_ms,
            expect.phenotype_level0_time_ms
        );
        assert_eq!(got.gram_matrix_time_ms, expect.gram_matrix_time_ms);
        assert_eq!(got.preprocess_time_ms, expect.preprocess_time_ms);
        assert_eq!(
            got.shared_preprocess_time_ms,
            expect.shared_preprocess_time_ms
        );
        assert_eq!(got.shared_gram_time_ms, expect.shared_gram_time_ms);
        assert_eq!(got.predictions.n_union, expect.predictions.n_union);
        assert_eq!(got.predictions.row_indices, expect.predictions.row_indices);
        assert_eq!(got.predictions.values, expect.predictions.values);
        let summary = Level0BlockSummary::from(got);
        assert_eq!(summary.chromosome, expect.block_info.chromosome);
        assert_eq!(summary.n_features, expect.predictions.values.ncols());
    }

    #[test]
    fn spill_round_trips_compact_and_dense_blocks() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let n_union = 5usize;
        let n_lambdas = 2usize;
        let compact_values =
            Array2::from_shape_vec((3, n_lambdas), vec![1.5, -2.25, 3.0, 4.5, 0.0, -0.125])
                .expect("shape");
        let dense_values = Array2::from_shape_vec(
            (n_union, n_lambdas),
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1],
        )
        .expect("shape");
        let compact = sample_result(0, "chr1", Some(vec![4, 0, 3]), compact_values, n_union);
        let dense = sample_result(7, "chrX", None, dense_values, n_union);
        assert!(compact.predictions.row_indices.is_some());
        assert_ne!(
            compact.predictions.row_indices.as_deref(),
            Some(&[0, 1, 2][..])
        );
        assert!(dense.predictions.row_indices.is_none());
        assert_eq!(dense.predictions.values.nrows(), n_union);

        let mut writer = Level0SpillWriter::create(&path, n_union, n_lambdas).expect("create");
        writer.append(compact.clone()).expect("append compact");
        writer.append(dense.clone()).expect("append dense");
        let stats = writer.finish().expect("finish");
        assert_eq!(stats.block_count, 2);
        assert_eq!(stats.bytes, std::fs::metadata(&path).expect("stat").len());

        let mut reader = Level0SpillReader::open(&path).expect("open");
        assert_eq!(reader.n_union(), n_union);
        assert_eq!(reader.n_lambdas(), n_lambdas);
        assert_eq!(reader.block_count(), 2);
        let got = reader.read_all().expect("read_all");
        assert_eq!(got.len(), 2);
        assert_block_eq(&got[0], &compact);
        assert_block_eq(&got[1], &dense);
        assert!(got[0].predictions.row_indices.is_some());
        assert!(got[1].predictions.row_indices.is_none());

        let via_fn = read_level0_spill(&path).expect("read_level0_spill");
        assert_eq!(via_fn.len(), 2);
        assert_block_eq(&via_fn[0], &compact);
    }

    #[test]
    fn spill_truncated_file_is_io_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let n_union = 4usize;
        let values =
            Array2::from_shape_vec((n_union, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
                .expect("shape");
        let block = sample_result(1, "2", None, values, n_union);
        let mut writer = Level0SpillWriter::create(&path, n_union, 2).expect("create");
        writer.append(block).expect("append");
        let stats = writer.finish().expect("finish");
        let truncated = stats.bytes - 8;
        let file = OpenOptions::new().write(true).open(&path).expect("reopen");
        file.set_len(truncated).expect("truncate");
        drop(file);

        let err = Level0SpillReader::open(&path)
            .expect("header intact")
            .read_all()
            .expect_err("truncated payload");
        let rendered = err.to_string();
        assert!(
            rendered.contains("I/O"),
            "expected IoError display, got {rendered}"
        );
        assert!(matches!(err, WgrError::IoError(_)));
    }

    #[test]
    fn append_does_not_require_the_caller_to_keep_the_matrix() {
        // `append` takes `Level0BlockResult` by value. The writer must not store
        // the Array2 after append; it has no accessor that returns a matrix.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let mut writer = Level0SpillWriter::create(&path, 2, 1).expect("create");
        let values = Array2::from_shape_vec((2, 1), vec![9.0, 8.0]).expect("shape");
        writer
            .append(sample_result(0, "chr3", None, values, 2))
            .expect("append");
        assert_eq!(writer.block_count, 1);
        assert_eq!(
            std::mem::size_of_val(&writer.n_union),
            std::mem::size_of::<usize>()
        );
        let stats = writer.finish().expect("finish");
        assert_eq!(stats.block_count, 1);
        let got = read_level0_spill(&path).expect("read");
        assert_eq!(got[0].predictions.values[[0, 0]], 9.0);
    }

    #[test]
    fn spill_bad_magic_is_io_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let mut writer = Level0SpillWriter::create(&path, 1, 1).expect("create");
        let values = Array2::from_shape_vec((1, 1), vec![1.0]).expect("shape");
        writer
            .append(sample_result(0, "1", None, values, 1))
            .expect("append");
        writer.finish().expect("finish");
        let mut bytes = std::fs::read(&path).expect("read bytes");
        bytes[0] = b'X';
        std::fs::write(&path, bytes).expect("rewrite");
        let err = Level0SpillReader::open(&path).expect_err("bad magic");
        assert!(matches!(err, WgrError::IoError(_)));
        assert!(err.to_string().contains("I/O"));
    }

    #[test]
    fn append_rejects_n_lambdas_and_row_index_mismatch() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let mut writer = Level0SpillWriter::create(&path, 4, 2).expect("create");
        let wide = Array2::from_shape_vec((1, 3), vec![1.0, 2.0, 3.0]).expect("shape");
        let err = writer
            .append(sample_result(0, "1", Some(vec![0]), wide, 4))
            .expect_err("n_lambdas");
        assert!(matches!(err, WgrError::InvalidInput(_)));

        let short_idx = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("shape");
        let err = writer
            .append(sample_result(1, "1", Some(vec![0]), short_idx, 4))
            .expect_err("row_indices len");
        assert!(matches!(err, WgrError::InvalidInput(_)));
        assert_eq!(writer.block_count, 0);
    }

    #[test]
    fn combine_level0_spill_matches_in_memory_combine() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("level0.spill");
        let n_union = 5usize;
        let n_lambdas = 2usize;
        let compact = sample_result(
            0,
            "chr1",
            Some(vec![4, 0, 3]),
            Array2::from_shape_vec((3, n_lambdas), vec![1.5, -2.25, 3.0, 4.5, 0.0, -0.125])
                .expect("shape"),
            n_union,
        );
        let dense = sample_result(
            7,
            "chrX",
            None,
            Array2::from_shape_vec(
                (n_union, n_lambdas),
                vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1],
            )
            .expect("shape"),
            n_union,
        );
        let mut writer = Level0SpillWriter::create(&path, n_union, n_lambdas).expect("create");
        writer.append(compact.clone()).expect("append");
        writer.append(dense.clone()).expect("append");
        writer.finish().expect("finish");

        let order = vec![4usize, 0, 3];
        let (streamed, summaries) = combine_level0_spill(&path, &order).expect("stream");
        let generator = crate::loco_generator::LocoGenerator::new();
        let (combined, expected_summaries) = generator
            .combine_and_filter_level0(vec![compact, dense], &order)
            .expect("combine");
        assert_eq!(streamed, combined);
        let mut tiled = Array2::zeros(combined.dim());
        let tiled_summaries = for_each_level0_feature_tile(&path, &order, 2, |tile| {
            let end = tile.col_start + tile.features.ncols();
            tiled
                .slice_mut(s![.., tile.col_start..end])
                .assign(&tile.features);
            Ok(())
        })
        .expect("tiles");
        assert_eq!(tiled, combined);
        assert_eq!(tiled_summaries.len(), expected_summaries.len());
        assert_eq!(summaries.len(), expected_summaries.len());
        for (got, expect) in summaries.iter().zip(expected_summaries.iter()) {
            assert_eq!(got.chromosome, expect.chromosome);
            assert_eq!(got.n_features, expect.n_features);
            assert_eq!(got.n_snps, expect.n_snps);
        }
    }

    /// Quantitative LOCO from a spill file matches Level 1 on the same blocks.
    ///
    /// n=6 cannot form 5 CV folds. n=10 with explicit sizes [2, 2, 2, 2, 2]
    /// runs quantitative ridge. Dense blocks (`row_indices` None) are the
    /// shape the low-mem writer appends.
    #[test]
    fn spill_level1_agrees_with_from_level0() {
        let generator = crate::loco_generator::LocoGenerator::new();
        let n_union = 10usize;
        let phenotype = ndarray::Array1::from_vec(vec![
            1.0, 0.5, -0.25, 0.75, -1.0, 0.25, 0.1, -0.4, 0.8, -0.15,
        ]);
        let block0_values = vec![
            1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 0.15, 0.25, 0.35, 0.45, 0.55,
            0.65, 0.05, -0.1, -0.2,
        ];
        let block0 = Level0BlockResult {
            block_info: Level0Block {
                chromosome: "chr1".to_string(),
                block_index: 0,
                start_snp: 0,
                end_snp: 2,
                n_snps: 2,
            },
            predictions: CompactPredictionBlock {
                row_indices: None,
                values: Array2::from_shape_vec((n_union, 2), block0_values)
                    .expect("valid block0 shape"),
                n_union,
            },
            block_duration_ms: 1,
            phenotype_level0_time_ms: 2,
            gram_matrix_time_ms: 3,
            preprocess_time_ms: 4,
            shared_preprocess_time_ms: 5,
            shared_gram_time_ms: 6,
        };
        let block1 = Level0BlockResult {
            block_info: Level0Block {
                chromosome: "chr2".to_string(),
                block_index: 1,
                start_snp: 2,
                end_snp: 3,
                n_snps: 1,
            },
            predictions: CompactPredictionBlock {
                row_indices: None,
                values: Array2::from_shape_vec(
                    (n_union, 1),
                    vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                )
                .expect("valid block1 shape"),
                n_union,
            },
            block_duration_ms: 1,
            phenotype_level0_time_ms: 2,
            gram_matrix_time_ms: 3,
            preprocess_time_ms: 4,
            shared_preprocess_time_ms: 5,
            shared_gram_time_ms: 6,
        };
        let valid = crate::loco_generator::PhenotypeValidSamples::from_phenotype(&phenotype);
        let folds = crate::loco_generator::SharedCVFoldAssignment::new(n_union, 5).expect("folds");
        let fold_metadata = crate::loco_generator::PhenotypeFoldMetadata::new(&valid, &folds);
        let diag = crate::loco_generator::Level1DiagContext {
            pheno_id: "fixture".to_string(),
            gram_strategy_label: "independent".to_string(),
            n_blocks: 2,
            missingness_rate: 0.0,
        };
        let from_blocks = generator
            .generate_loco_predictions_from_level0(
                vec![block0.clone(), block1.clone()],
                &phenotype,
                crate::loco_generator::TraitType::Quantitative,
                None,
                None,
                Some(&fold_metadata),
                &diag,
            )
            .expect("from level0");

        let dir = tempfile::tempdir().expect("tempdir");
        let path0 = dir.path().join("block0.spill");
        let path1 = dir.path().join("block1.spill");
        let mut writer0 = Level0SpillWriter::create(&path0, n_union, 2).expect("create 0");
        writer0.append(block0).expect("append 0");
        writer0.finish().expect("finish 0");
        let mut writer1 = Level0SpillWriter::create(&path1, n_union, 1).expect("create 1");
        writer1.append(block1).expect("append 1");
        writer1.finish().expect("finish 1");
        let mut spilled = read_level0_spill(&path0).expect("read spill 0");
        spilled.extend(read_level0_spill(&path1).expect("read spill 1"));
        let from_spill = generator
            .generate_loco_predictions_from_level0(
                spilled,
                &phenotype,
                crate::loco_generator::TraitType::Quantitative,
                None,
                None,
                Some(&fold_metadata),
                &diag,
            )
            .expect("from spill");

        assert_eq!(
            from_blocks.loco_predictions.len(),
            from_spill.loco_predictions.len()
        );
        for (chrom, left) in &from_blocks.loco_predictions {
            let right = from_spill
                .loco_predictions
                .get(chrom)
                .expect("chromosome present");
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right.iter()) {
                assert!((a - b).abs() <= 1e-8, "{chrom}: {a} vs {b}");
            }
        }
        assert!(
            (from_blocks.level1_result.selected_tau - from_spill.level1_result.selected_tau).abs()
                <= 1e-8
        );
    }

    /// Production low-mem Level 1 reads the spill through `combine_level0_spill`
    /// and `generate_loco_predictions_from_features`. Reloading the spill and
    /// calling `generate_loco_predictions_from_level0` is a different path.
    #[test]
    fn production_spill_level1_matches_from_level0_quantitative_and_binary() {
        let generator = crate::loco_generator::LocoGenerator::new();
        let n_union = 10usize;
        let quantitative = ndarray::Array1::from_vec(vec![
            1.0, 0.5, -0.25, 0.75, -1.0, 0.25, 0.1, -0.4, 0.8, -0.15,
        ]);
        let mut quantitative_missing = quantitative.clone();
        quantitative_missing[2] = f64::NAN;
        quantitative_missing[7] = f64::NAN;
        let binary =
            ndarray::Array1::from_vec(vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
        let offsets = ndarray::Array1::from_vec(vec![
            0.05, -0.1, 0.2, -0.05, 0.0, 0.15, -0.2, 0.1, -0.08, 0.04,
        ]);
        let cases = [
            ("quantitative", quantitative, None, None),
            ("quantitative-missing", quantitative_missing, None, None),
            ("binary", binary.clone(), Some(binary), Some(offsets)),
        ];
        for (label, level0_phenotype, original_binary, null_offsets) in cases {
            let trait_type = if original_binary.is_some() {
                crate::loco_generator::TraitType::Binary
            } else {
                crate::loco_generator::TraitType::Quantitative
            };
            let block0 = dense_level0_block(0, "chr1", 0, 2, n_union, 2, 0.15);
            let block1 = dense_level0_block(1, "chr2", 2, 3, n_union, 1, -0.2);
            let valid =
                crate::loco_generator::PhenotypeValidSamples::from_phenotype(&level0_phenotype);
            let folds =
                crate::loco_generator::SharedCVFoldAssignment::new(n_union, 5).expect("folds");
            let fold_metadata = crate::loco_generator::PhenotypeFoldMetadata::new(&valid, &folds);
            let diag = crate::loco_generator::Level1DiagContext {
                pheno_id: label.to_string(),
                gram_strategy_label: "independent".to_string(),
                n_blocks: 2,
                missingness_rate: 0.0,
            };
            let from_level0 = generator
                .generate_loco_predictions_from_level0(
                    vec![block0.clone(), block1.clone()],
                    &level0_phenotype,
                    trait_type,
                    original_binary.as_ref(),
                    null_offsets.as_ref(),
                    Some(&fold_metadata),
                    &diag,
                )
                .unwrap_or_else(|err| panic!("{label} from_level0: {err}"));

            let dir = tempfile::tempdir().expect("tempdir");
            let path0 = dir.path().join("block0.spill");
            let path1 = dir.path().join("block1.spill");
            let mut writer0 = Level0SpillWriter::create(&path0, n_union, 2).expect("create 0");
            writer0.append(block0).expect("append 0");
            writer0.finish().expect("finish 0");
            let mut writer1 = Level0SpillWriter::create(&path1, n_union, 1).expect("create 1");
            writer1.append(block1).expect("append 1");
            writer1.finish().expect("finish 1");

            let extraction_order: Vec<usize> = fold_metadata
                .valid_per_fold
                .iter()
                .flatten()
                .copied()
                .collect();
            let (features0, summaries0) =
                combine_level0_spill(&path0, &extraction_order).expect("combine spill 0");
            let (features1, summaries1) =
                combine_level0_spill(&path1, &extraction_order).expect("combine spill 1");
            let mut features = Array2::zeros((
                extraction_order.len(),
                features0.ncols() + features1.ncols(),
            ));
            features
                .slice_mut(s![.., ..features0.ncols()])
                .assign(&features0);
            features
                .slice_mut(s![.., features0.ncols()..])
                .assign(&features1);
            let mut summaries = summaries0;
            summaries.extend(summaries1);
            let from_features = generator
                .generate_loco_predictions_from_features(
                    &features,
                    &summaries,
                    &level0_phenotype,
                    trait_type,
                    original_binary.as_ref(),
                    null_offsets.as_ref(),
                    &extraction_order,
                    Some(&fold_metadata.valid_cv_sizes),
                    &diag,
                )
                .unwrap_or_else(|err| panic!("{label} from_features: {err}"));
            assert_loco_close(&from_level0, &from_features, label);
        }
    }

    fn dense_level0_block(
        block_index: usize,
        chromosome: &str,
        start_snp: usize,
        end_snp: usize,
        n_union: usize,
        n_lambdas: usize,
        scale: f64,
    ) -> Level0BlockResult {
        let values = (0..n_union * n_lambdas)
            .map(|index| scale * (index as f64 + 1.0) * 0.1)
            .collect();
        Level0BlockResult {
            block_info: Level0Block {
                chromosome: chromosome.to_string(),
                block_index,
                start_snp,
                end_snp,
                n_snps: end_snp - start_snp,
            },
            predictions: CompactPredictionBlock {
                row_indices: None,
                values: Array2::from_shape_vec((n_union, n_lambdas), values).expect("shape"),
                n_union,
            },
            block_duration_ms: 1,
            phenotype_level0_time_ms: 2,
            gram_matrix_time_ms: 3,
            preprocess_time_ms: 4,
            shared_preprocess_time_ms: 5,
            shared_gram_time_ms: 6,
        }
    }

    fn assert_loco_close(
        left: &crate::loco_generator::LocoResult,
        right: &crate::loco_generator::LocoResult,
        label: &str,
    ) {
        assert_eq!(
            left.loco_predictions.len(),
            right.loco_predictions.len(),
            "{label} chromosome count"
        );
        for (chrom, values) in &left.loco_predictions {
            let other = right
                .loco_predictions
                .get(chrom)
                .unwrap_or_else(|| panic!("{label} missing {chrom}"));
            assert_eq!(values.len(), other.len(), "{label} {chrom}");
            for (a, b) in values.iter().zip(other.iter()) {
                assert!(
                    a.is_nan() && b.is_nan() || (a - b).abs() <= 1e-8,
                    "{label} {chrom}: {a} vs {b}"
                );
            }
        }
        assert!(
            (left.level1_result.selected_tau - right.level1_result.selected_tau).abs() <= 1e-8,
            "{label} tau"
        );
    }
}
