//! Level 0 block cache: the universe and phenotype directories, the block
//! files, and the per-phenotype manifest that makes an entry complete. A
//! phenotype's blocks are written together after its batch's Level 0 pass
//! returns; see `write_level0_cache`.

mod fingerprint;
mod manifest;

pub(super) use fingerprint::{Level0Inputs, Level0PhenotypeInputs, Level0RunInputs};

use super::level0_spill::parquet_genotype_repository;
use super::schema::{level0_cache_schema, write_local_cache_table, LEVEL0_CHROM_COLUMN};
use crate::entities::{GramStrategy, WgrError};
use crate::loco_generator::{CompactPredictionBlock, Level0BlockResult};
use arrow::array::{Float64Array, StringArray, UInt32Array, UInt64Array};
use arrow::record_batch::RecordBatch;
use empiroar_genotype_io::sidecar::fnv1a64;
use log::{debug, info};
use manifest::{block_file_name, Level0Manifest, ManifestHeader};
use ndarray::{Array2, ArrayView2};
use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc as ArrowArc;
use std::time::Instant;

use super::DefaultWgrRunner;

/// The cache directory for one ordered sample universe under a configured root.
///
/// Every cached row is addressed by its index into the universe it was built
/// on, so a cache is only valid under that exact ordered universe. The
/// directory name carries the universe size and an FNV-1a digest of the
/// length-prefixed ordered sample ids. Any other universe, including one of
/// the same size, resolves to a different directory and reads as a cold
/// cache. Files written directly under the root by builds that predate the
/// key are never read.
///
/// Each phenotype owns a subdirectory, `phenotype-{hex}`, named by the hex
/// encoding of its id's UTF-8 bytes. Ids may contain `_`, path separators,
/// or differ only in case; the hex name contains none of those, so no two
/// ids can share a directory, including on a case-insensitive filesystem.
pub(super) struct Level0CacheDir {
    path: PathBuf,
    universe: String,
    header: ManifestHeader,
}

const PHENOTYPE_DIR_PREFIX: &str = "phenotype-";

/// Result of looking up one phenotype's cache.
pub(super) enum Level0CacheLookup {
    Hit(Vec<Level0BlockResult>),
    Miss(Level0CacheMiss),
}

/// Why a phenotype's cache was not used.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Level0CacheMiss {
    NoManifest,
    Version {
        cached: Box<ManifestHeader>,
        current: Box<ManifestHeader>,
    },
    Universe,
    InputChanged(&'static str),
    NoBlocks,
    MissingBlock(String),
}

impl std::fmt::Display for Level0CacheMiss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoManifest => write!(f, "no manifest"),
            Self::Version { cached, current } => {
                write!(f, "manifest from {cached}, this build writes {current}")
            }
            Self::Universe => write!(f, "manifest is for another sample universe"),
            Self::InputChanged(input) => write!(f, "{input} changed"),
            Self::NoBlocks => write!(f, "manifest lists no blocks"),
            Self::MissingBlock(file) => write!(f, "block file {file} is missing"),
        }
    }
}

impl Level0CacheDir {
    /// The cache under `root` for this universe, or `None` when the binary
    /// does not know the commit it was built from: nothing could tell its
    /// entries from another build's, so the cache is neither read nor
    /// written.
    pub(super) fn for_universe(root: &Path, sample_ids: &[String]) -> Option<Self> {
        Some(Self::with_header(
            root,
            sample_ids,
            ManifestHeader::current()?,
        ))
    }

    fn with_header(root: &Path, sample_ids: &[String], header: ManifestHeader) -> Self {
        let mut keyed = Vec::with_capacity(sample_ids.iter().map(|id| id.len() + 8).sum());
        for id in sample_ids {
            keyed.extend_from_slice(&(id.len() as u64).to_le_bytes());
            keyed.extend_from_slice(id.as_bytes());
        }
        let universe = format!("universe-{}-{:016x}", sample_ids.len(), fnv1a64(&keyed));
        Self {
            path: root.join(&universe),
            universe,
            header,
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Longest phenotype id, in UTF-8 bytes, whose `phenotype-{hex}` name fits
    /// the 255-byte file-name limit of common filesystems.
    pub(super) const MAX_PHENOTYPE_ID_BYTES: usize = (255 - PHENOTYPE_DIR_PREFIX.len()) / 2;

    /// Whether `phenotype_id` can have a cache directory at all.
    pub(super) fn admits(phenotype_id: &str) -> bool {
        phenotype_id.len() <= Self::MAX_PHENOTYPE_ID_BYTES
    }

    fn phenotype_dir(&self, phenotype_id: &str) -> PathBuf {
        let mut name = String::with_capacity(PHENOTYPE_DIR_PREFIX.len() + 2 * phenotype_id.len());
        name.push_str(PHENOTYPE_DIR_PREFIX);
        for byte in phenotype_id.bytes() {
            let _ = write!(name, "{byte:02x}");
        }
        self.path.join(name)
    }
}

/// The result of removing `path`, where one that is already gone is success.
fn removed(result: std::io::Result<()>, path: &Path, what: &str) -> Result<(), WgrError> {
    match result {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(WgrError::IoError(format!(
            "Failed to remove Level 0 {what} {}: {e}",
            path.display()
        ))),
    }
}

impl DefaultWgrRunner {
    /// The run-wide half of every phenotype's cache key, computed once per
    /// run: one pass over `covariates` in place, and one over the variant
    /// selection.
    pub(super) fn level0_run_inputs(
        &self,
        covariates: ArrayView2<f64>,
        block_size: usize,
        total_variants: usize,
        gram_strategy: GramStrategy,
    ) -> Result<Level0RunInputs, WgrError> {
        let genotype_repo = self.genotype_repository.as_deref().ok_or_else(|| {
            WgrError::InvalidInput("No genotype repository configured".to_string())
        })?;
        let variant_plan = fingerprint::variant_plan_digest(
            &parquet_genotype_repository(genotype_repo)?.metadata,
            &self.level0_selection(),
        )?;
        Ok(Level0RunInputs::new(
            self.covariate_validation.0.clone().unwrap_or_default(),
            covariates,
            block_size,
            total_variants,
            variant_plan,
            gram_strategy,
        ))
    }

    /// Replaces one phenotype's cache entry. The old manifest is removed
    /// first, on its own, so no later failure can leave it beside a partial
    /// block set: `remove_dir_all` stops at the first entry it cannot delete,
    /// and a kill can land anywhere inside it. Then the directory is removed,
    /// every block is written under a fresh write id, and the manifest naming
    /// those blocks and `inputs` is written last. Stops at the first failure,
    /// so a failed block save leaves no manifest.
    ///
    /// The write id is what keeps two runs that share the directory apart:
    /// a manifest names only its own write's files, so if another run
    /// deletes them the entry reads as a miss, never as a mix.
    pub(super) fn write_level0_cache(
        &self,
        phenotype_id: &str,
        blocks: &[Level0BlockResult],
        inputs: &Level0Inputs,
        cache: &Level0CacheDir,
    ) -> Result<(), WgrError> {
        let dir = cache.phenotype_dir(phenotype_id);
        let manifest = Level0Manifest::path(&dir);
        removed(std::fs::remove_file(&manifest), &manifest, "manifest")?;
        removed(std::fs::remove_dir_all(&dir), &dir, "cache directory")?;
        let write_id = uuid::Uuid::new_v4().simple().to_string();
        let files = blocks
            .iter()
            .map(|block| self.save_level0_block_result(block, &dir, &write_id))
            .collect::<Result<Vec<_>, _>>()?;
        Level0Manifest::new(cache, inputs, files).write(&dir, &write_id)
    }

    /// Writes one block as `level0_{chromosome}_block{block_index}.{write_id}.features.parquet`
    /// in `dir`, in the [`level0_cache_schema`] layout: one row per (lambda,
    /// stored sample). Returns the file name.
    fn save_level0_block_result(
        &self,
        block_result: &Level0BlockResult,
        dir: &Path,
        write_id: &str,
    ) -> Result<String, WgrError> {
        let block = &block_result.block_info;
        let filename = block_file_name(&block.chromosome, block.block_index, write_id);
        let predictions = &block_result.predictions;
        let (n_rows, n_lambdas) = predictions.values.dim();

        if predictions.n_union != self.master_sample_ids.len() {
            return Err(WgrError::InvalidInput(format!(
                "Prediction block has union size {} but the run has {} samples",
                predictions.n_union,
                self.master_sample_ids.len()
            )));
        }
        if let Some(ref ri) = predictions.row_indices {
            if n_rows != ri.len() {
                return Err(WgrError::InvalidInput(format!(
                    "Compact prediction row count ({}) does not match row index count ({})",
                    n_rows,
                    ri.len()
                )));
            }
        }

        let n_records = n_rows * n_lambdas;
        let mut sample_indices = Vec::with_capacity(n_records);
        let mut lambda_indices = Vec::with_capacity(n_records);
        let mut prediction_values = Vec::with_capacity(n_records);
        for lambda_idx in 0..n_lambdas {
            for (compact_row, sample_idx) in predictions.row_mapping() {
                sample_indices.push(sample_idx as u32);
                lambda_indices.push(lambda_idx as u32);
                prediction_values.push(predictions.values[[compact_row, lambda_idx]]);
            }
        }

        let record_batch = RecordBatch::try_new(
            level0_cache_schema(),
            vec![
                ArrowArc::new(UInt32Array::from(sample_indices)),
                ArrowArc::new(UInt32Array::from(lambda_indices)),
                ArrowArc::new(Float64Array::from(prediction_values)),
                ArrowArc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    block.chromosome.as_str(),
                    n_records,
                ))),
                ArrowArc::new(UInt64Array::from_value(block.block_index as u64, n_records)),
                ArrowArc::new(UInt64Array::from_value(block.start_snp as u64, n_records)),
                ArrowArc::new(UInt64Array::from_value(block.end_snp as u64, n_records)),
                ArrowArc::new(UInt64Array::from_value(block.n_snps as u64, n_records)),
            ],
        )
        .map_err(|e| WgrError::ComputationError(format!("Failed to create record batch: {}", e)))?;

        write_local_cache_table(dir, &filename, &record_batch)?;
        debug!(
            "Saved Level 0 block {} ({} records)",
            dir.join(&filename).display(),
            n_records
        );
        Ok(filename)
    }

    /// A phenotype's cached blocks, if its manifest matches the build, the
    /// universe, and `inputs`, and every block it lists is present.
    ///
    /// The manifest is checked, and every listed block stat'd, before any
    /// block is decoded, so a miss decodes nothing. A listed block that is
    /// gone is a miss: the entry was truncated, or another run is rewriting
    /// it. One that vanishes between the stat and its decode is the same
    /// miss. A manifest that cannot be read or parsed, or a block that is
    /// present but damaged, is an error; the caller warns and recomputes.
    pub(super) fn load_level0_cache(
        &self,
        phenotype_id: &str,
        inputs: &Level0Inputs,
        n_lambdas: usize,
        cache: &Level0CacheDir,
    ) -> Result<Level0CacheLookup, WgrError> {
        let dir = cache.phenotype_dir(phenotype_id);
        let files = match Level0Manifest::accepted_blocks(&dir, cache, inputs)? {
            Ok(files) => files,
            Err(miss) => return Ok(Level0CacheLookup::Miss(miss)),
        };
        for file in &files {
            let path = dir.join(file);
            let present = path.try_exists().map_err(|e| {
                WgrError::IoError(format!(
                    "Failed to stat Level 0 block {}: {e}",
                    path.display()
                ))
            })?;
            if !present {
                return Ok(Level0CacheLookup::Miss(Level0CacheMiss::MissingBlock(
                    file.clone(),
                )));
            }
        }

        let load_start = Instant::now();
        let mut blocks = Vec::with_capacity(files.len());
        for file in files {
            let path = dir.join(&file);
            match self.load_level0_block(&path, n_lambdas) {
                Ok(block) => blocks.push(block),
                Err(_) if matches!(path.try_exists(), Ok(false)) => {
                    return Ok(Level0CacheLookup::Miss(Level0CacheMiss::MissingBlock(file)))
                }
                Err(e) => return Err(e),
            }
        }
        // Natural chromosome order then block index, for deterministic output
        // across processing workflows.
        blocks.sort_by(|a, b| {
            empiroar_core::chromosome::sort_key(&a.block_info.chromosome)
                .cmp(&empiroar_core::chromosome::sort_key(
                    &b.block_info.chromosome,
                ))
                .then(a.block_info.block_index.cmp(&b.block_info.block_index))
        });
        info!(
            "Loaded {} Level 0 blocks for phenotype {} from {} in {:.2}s",
            blocks.len(),
            phenotype_id,
            dir.display(),
            load_start.elapsed().as_secs_f64()
        );
        Ok(Level0CacheLookup::Hit(blocks))
    }

    /// Decodes one block file. A block whose lambda or sample indices fall
    /// outside `n_lambdas` and the run's universe is an error, checked before
    /// the block is allocated.
    fn load_level0_block(
        &self,
        path: &Path,
        n_lambdas: usize,
    ) -> Result<Level0BlockResult, WgrError> {
        debug!("Loading Level 0 cache file: {}", path.display());

        let pl_path = PlRefPath::try_from_path(path).map_err(|e| {
            WgrError::IoError(format!("Invalid parquet path {}: {e}", path.display()))
        })?;
        let scan = LazyFrame::scan_parquet(pl_path, ScanArgsParquet::default()).map_err(|e| {
            WgrError::IoError(format!(
                "Failed to scan parquet file {}: {}",
                path.display(),
                e
            ))
        })?;
        let df = scan
            .select(
                level0_cache_schema()
                    .fields()
                    .iter()
                    .map(|field| col(field.name().as_str()))
                    .collect::<Vec<_>>(),
            )
            .collect()
            .map_err(|e| {
                WgrError::ComputationError(format!(
                    "Failed to read parquet file {}: {}",
                    path.display(),
                    e
                ))
            })?;

        if df.height() == 0 {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 cache block {} is empty",
                path.display()
            )));
        }

        // Extract data from DataFrame
        let sample_indices = df
            .column("sample_index")
            .map_err(|e| WgrError::ComputationError(format!("Missing sample_index column: {}", e)))?
            .u32()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert sample_index to u32: {}", e))
            })?;

        let lambda_indices = df
            .column("lambda_index")
            .map_err(|e| WgrError::ComputationError(format!("Missing lambda_index column: {}", e)))?
            .u32()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert lambda_index to u32: {}", e))
            })?;

        let prediction_values = df
            .column("prediction_value")
            .map_err(|e| {
                WgrError::ComputationError(format!("Missing prediction_value column: {}", e))
            })?
            .f64()
            .map_err(|e| {
                WgrError::ComputationError(format!(
                    "Failed to convert prediction_value to f64: {}",
                    e
                ))
            })?;

        let chromosomes = df
            .column(LEVEL0_CHROM_COLUMN)
            .and_then(|c| c.str())
            .map_err(|e| {
                WgrError::ComputationError(format!(
                    "Failed to convert {} to string: {}",
                    LEVEL0_CHROM_COLUMN, e
                ))
            })?;

        let block_indices = df
            .column("block_index")
            .map_err(|e| WgrError::ComputationError(format!("Missing block_index column: {}", e)))?
            .u64()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert block_index to u64: {}", e))
            })?;

        let start_snps = df
            .column("start_snp")
            .map_err(|e| WgrError::ComputationError(format!("Missing start_snp column: {}", e)))?
            .u64()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert start_snp to u64: {}", e))
            })?;

        let end_snps = df
            .column("end_snp")
            .map_err(|e| WgrError::ComputationError(format!("Missing end_snp column: {}", e)))?
            .u64()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert end_snp to u64: {}", e))
            })?;

        let n_snps_col = df
            .column("n_snps")
            .map_err(|e| WgrError::ComputationError(format!("Missing n_snps column: {}", e)))?
            .u64()
            .map_err(|e| {
                WgrError::ComputationError(format!("Failed to convert n_snps to u64: {}", e))
            })?;

        // Extract metadata from first row
        let chromosome = chromosomes.get(0).unwrap_or("unknown").to_string();
        let block_index = block_indices.get(0).ok_or_else(|| {
            WgrError::ComputationError("No data in block_index column".to_string())
        })?;
        let start_snp = start_snps
            .get(0)
            .ok_or_else(|| WgrError::ComputationError("No data in start_snp column".to_string()))?;
        let end_snp = end_snps
            .get(0)
            .ok_or_else(|| WgrError::ComputationError("No data in end_snp column".to_string()))?;
        let n_snps = n_snps_col
            .get(0)
            .ok_or_else(|| WgrError::ComputationError("No data in n_snps column".to_string()))?;

        // Determine compact matrix dimensions
        let max_lambda_idx = lambda_indices.iter().flatten().max().unwrap_or(0) as usize;
        if max_lambda_idx + 1 != n_lambdas {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 cache file {} has lambda indices up to {} but the run's grid has {}",
                path.display(),
                max_lambda_idx,
                n_lambdas
            )));
        }
        let mut row_indices_usize: Vec<usize> = sample_indices
            .iter()
            .flatten()
            .map(|v| v as usize)
            .collect();
        row_indices_usize.sort_unstable();
        row_indices_usize.dedup();
        let n_rows = row_indices_usize.len();

        if row_indices_usize
            .iter()
            .any(|&idx| idx >= self.master_sample_ids.len())
        {
            return Err(WgrError::InvalidInput(format!(
            "Cached Level 0 contains sample index outside current master sample set for file {}",
            path.display()
        )));
        }
        let row_lookup: HashMap<usize, usize> = row_indices_usize
            .iter()
            .enumerate()
            .map(|(row, &sample_idx)| (sample_idx, row))
            .collect();

        debug!(
            "Reconstructing compact {}x{} prediction matrix for block {} ({})",
            n_rows, n_lambdas, block_index, chromosome
        );

        // Reconstruct compact prediction matrix.
        let mut predictions = Array2::zeros((n_rows, n_lambdas));

        for i in 0..df.height() {
            if let (Some(sample_idx), Some(lambda_idx), Some(prediction_value)) = (
                sample_indices.get(i),
                lambda_indices.get(i),
                prediction_values.get(i),
            ) {
                let sample_idx = sample_idx as usize;
                let lambda_idx = lambda_idx as usize;
                if let Some(&row) = row_lookup.get(&sample_idx) {
                    if lambda_idx < n_lambdas {
                        predictions[[row, lambda_idx]] = prediction_value;
                    }
                }
            }
        }

        let block_info = crate::loco_generator::Level0Block {
            chromosome: chromosome.clone(),
            block_index: block_index as usize,
            start_snp: start_snp as usize,
            end_snp: end_snp as usize,
            n_snps: n_snps as usize,
        };

        let row_indices_u32: Vec<u32> = row_indices_usize.iter().map(|&v| v as u32).collect();
        Ok(Level0BlockResult {
            block_info,
            predictions: CompactPredictionBlock::new(
                row_indices_u32,
                predictions,
                self.master_sample_ids.len(),
            ),
            block_duration_ms: 0,
            phenotype_level0_time_ms: 0,
            gram_matrix_time_ms: 0,
            preprocess_time_ms: 0,
            shared_preprocess_time_ms: 0,
            shared_gram_time_ms: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DefaultWgrRunner, Level0CacheDir, Level0CacheLookup, Level0CacheMiss, Level0Inputs,
        Level0Manifest, Level0PhenotypeInputs, Level0RunInputs, ManifestHeader,
    };
    use crate::entities::GramStrategy;
    use crate::loco_generator::{
        Level0BlockResult, PhenotypeFoldMetadata, PhenotypeValidSamples, TraitType,
    };
    use ndarray::{Array1, Array2};

    const TEST_LAMBDAS: usize = 2;

    fn assert_matrices_equal(a: &Array2<f64>, b: &Array2<f64>) {
        assert_eq!(a.dim(), b.dim());
        for (lhs, rhs) in a.iter().zip(b.iter()) {
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "matrix mismatch: lhs={} rhs={}",
                lhs,
                rhs
            );
        }
    }

    fn runner_with_samples(n_samples: usize) -> DefaultWgrRunner {
        runner_with_ids((0..n_samples).map(|i| format!("sample_{i}")).collect())
    }

    fn runner_with_ids(ids: Vec<String>) -> DefaultWgrRunner {
        let mut runner = DefaultWgrRunner::new();
        runner.master_sample_ids = ids;
        runner
    }

    /// Inputs for `n_samples` samples whose phenotype is `i + shift`.
    fn inputs_with(n_samples: usize, block_size: usize, shift: f64) -> Level0Inputs {
        let values = Array1::from_shape_fn(n_samples, |i| i as f64 + shift);
        let valid = PhenotypeValidSamples::from_phenotype(&values);
        let folds = PhenotypeFoldMetadata::from_balanced_folds(&valid, n_samples, 2).unwrap();
        Level0Inputs::new(
            Level0RunInputs::new(
                vec!["PC1".to_string()],
                Array2::zeros((n_samples, 1)).view(),
                block_size,
                100,
                0,
                GramStrategy::Independent,
            ),
            Level0PhenotypeInputs::new(TraitType::Quantitative, values.view(), &folds),
        )
    }

    fn inputs(runner: &DefaultWgrRunner) -> Level0Inputs {
        inputs_with(runner.master_sample_ids.len(), 8, 0.0)
    }

    fn write_all(
        runner: &DefaultWgrRunner,
        phenotype_id: &str,
        blocks: &[Level0BlockResult],
        cache: &Level0CacheDir,
    ) -> Result<(), crate::entities::WgrError> {
        runner.write_level0_cache(phenotype_id, blocks, &inputs(runner), cache)
    }

    const TEST_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    fn dir_for(root: &std::path::Path, ids: &[String]) -> Level0CacheDir {
        Level0CacheDir::with_header(root, ids, ManifestHeader::for_commit(TEST_COMMIT).unwrap())
    }

    fn cache_for(runner: &DefaultWgrRunner, root: &std::path::Path) -> Level0CacheDir {
        dir_for(root, &runner.master_sample_ids)
    }

    fn lookup(
        runner: &DefaultWgrRunner,
        phenotype_id: &str,
        inputs: &Level0Inputs,
        cache: &Level0CacheDir,
    ) -> Result<Vec<Level0BlockResult>, Level0CacheMiss> {
        match runner
            .load_level0_cache(phenotype_id, inputs, TEST_LAMBDAS, cache)
            .expect("lookup")
        {
            Level0CacheLookup::Hit(blocks) => Ok(blocks),
            Level0CacheLookup::Miss(reason) => Err(reason),
        }
    }

    fn lookup_miss(
        runner: &DefaultWgrRunner,
        phenotype_id: &str,
        cache: &Level0CacheDir,
    ) -> Option<Level0CacheMiss> {
        lookup(runner, phenotype_id, &inputs(runner), cache).err()
    }

    fn loaded_chromosomes(
        runner: &DefaultWgrRunner,
        phenotype_id: &str,
        cache: &Level0CacheDir,
    ) -> Vec<String> {
        lookup(runner, phenotype_id, &inputs(runner), cache)
            .expect("hit")
            .into_iter()
            .map(|block| block.block_info.chromosome)
            .collect()
    }

    fn level0_block(chromosome: &str, n_samples: usize, n_lambdas: usize) -> Level0BlockResult {
        let values = Array2::from_shape_fn((n_samples, n_lambdas), |(row, lambda)| {
            row as f64 + 0.25 * lambda as f64
        });
        Level0BlockResult {
            block_info: crate::loco_generator::Level0Block {
                chromosome: chromosome.to_string(),
                block_index: 3,
                start_snp: 100,
                end_snp: 250,
                n_snps: 150,
            },
            predictions: crate::loco_generator::CompactPredictionBlock::new(
                (0..n_samples as u32).collect(),
                values,
                n_samples,
            ),
            block_duration_ms: 0,
            phenotype_level0_time_ms: 0,
            gram_matrix_time_ms: 0,
            preprocess_time_ms: 0,
            shared_preprocess_time_ms: 0,
            shared_gram_time_ms: 0,
        }
    }

    fn two_blocks(n_samples: usize) -> [Level0BlockResult; 2] {
        [
            level0_block("chr1", n_samples, TEST_LAMBDAS),
            level0_block("chr2", n_samples, TEST_LAMBDAS),
        ]
    }

    fn file_names(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("dir")
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn level0_block_cache_round_trips_through_save_and_load() {
        let n_samples = 6;
        let runner = runner_with_samples(n_samples);
        let cache_dir = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, cache_dir.path());
        let block = level0_block("chr7", n_samples, TEST_LAMBDAS);

        write_all(&runner, "pheno_a", std::slice::from_ref(&block), &cache)
            .expect("a complete write must succeed");
        let loaded = lookup(&runner, "pheno_a", &inputs(&runner), &cache)
            .expect("an entry this build just wrote must be a hit");

        assert_eq!(loaded.len(), 1);
        let reloaded = &loaded[0];
        assert_eq!(reloaded.block_info.chromosome, "chr7");
        assert_eq!(reloaded.block_info.block_index, 3);
        assert_eq!(reloaded.block_info.start_snp, 100);
        assert_eq!(reloaded.block_info.end_snp, 250);
        assert_eq!(reloaded.block_info.n_snps, 150);
        assert_eq!(reloaded.predictions.n_union, n_samples);
        assert_matrices_equal(&reloaded.predictions.values, &block.predictions.values);
    }

    /// Same size, one id changed: a cache built on the first universe must
    /// read as cold under the second.
    #[test]
    fn same_size_universe_does_not_see_another_universes_cache() {
        let n_samples = 5;
        let warm = runner_with_samples(n_samples);
        let mut ids = warm.master_sample_ids.clone();
        ids[0] = "sample_other".to_string();
        let other = runner_with_ids(ids);
        let root = tempfile::tempdir().expect("temp dir");
        write_all(
            &warm,
            "p",
            &[level0_block("chr1", n_samples, 2)],
            &cache_for(&warm, root.path()),
        )
        .expect("write");

        assert_eq!(
            lookup_miss(&other, "p", &cache_for(&other, root.path())),
            Some(Level0CacheMiss::NoManifest)
        );
        assert_eq!(
            lookup_miss(&warm, "p", &cache_for(&warm, root.path())),
            None,
            "the universe that wrote the cache must still read it"
        );
    }

    #[test]
    fn universe_key_depends_on_order_and_id_boundaries() {
        let root = std::path::Path::new("/cache");
        let ids = |list: &[&str]| list.iter().map(|id| id.to_string()).collect::<Vec<_>>();
        let key = |list: &[&str]| dir_for(root, &ids(list)).path().to_owned();

        assert_eq!(key(&["a", "b"]), key(&["a", "b"]));
        assert_ne!(key(&["a", "b"]), key(&["b", "a"]));
        assert_ne!(key(&["ab", "c"]), key(&["a", "bc"]));
        assert!(key(&["a", "b"]).starts_with(root));
    }

    /// A manifest copied into another universe's directory names a universe
    /// that is not the run's.
    #[test]
    fn manifest_for_another_universe_is_a_miss() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("write");
        let mut ids = runner.master_sample_ids.clone();
        ids.reverse();
        let reordered = runner_with_ids(ids);
        let other = cache_for(&reordered, root.path());
        std::fs::create_dir_all(other.path()).expect("universe dir");
        let copied = other.phenotype_dir("p");
        std::fs::rename(cache.phenotype_dir("p"), &copied).expect("move entry");

        assert_eq!(
            lookup_miss(&reordered, "p", &other),
            Some(Level0CacheMiss::Universe)
        );
    }

    /// Older builds wrote `level0_{phenotype}_{chrom}_block{i}.features.parquet`
    /// under the cohort root or the universe directory, and the previous
    /// layout wrote blocks, `valid_samples.roaring`, and `total_variants.txt`
    /// in the phenotype's directory. None has a manifest, so each is a miss
    /// that the next write replaces, never an error.
    #[test]
    fn entries_from_builds_without_a_manifest_are_a_miss() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "pheno_a", &two_blocks(n_samples), &cache).expect("write");
        let dir = cache.phenotype_dir("pheno_a");
        std::fs::remove_file(Level0Manifest::path(&dir)).expect("drop manifest");
        std::fs::write(dir.join("total_variants.txt"), "100").expect("old marker");
        std::fs::write(dir.join("valid_samples.roaring"), b"").expect("old sample set");
        let block = file_names(&dir)
            .into_iter()
            .find(|name| name.starts_with("level0_"))
            .unwrap();
        let old_name = "level0_pheno_a_chr1_block3.features.parquet";
        for old_location in [root.path().join(old_name), cache.path().join(old_name)] {
            std::fs::copy(dir.join(&block), old_location).expect("place old-layout file");
        }

        assert_eq!(
            lookup_miss(&runner, "pheno_a", &cache),
            Some(Level0CacheMiss::NoManifest)
        );
        write_all(&runner, "pheno_a", &two_blocks(n_samples), &cache).expect("rewrite");
        assert_eq!(lookup_miss(&runner, "pheno_a", &cache), None);
        assert!(!file_names(&dir)
            .iter()
            .any(|name| name.ends_with(".txt") || name.ends_with(".roaring")));
    }

    /// Only a missing directory is a cold cache. A path that exists but cannot
    /// be listed (here a regular file where the phenotype directory belongs,
    /// which fails the same way for every user) is an error, so the caller
    /// warns before recomputing.
    #[test]
    fn unlistable_phenotype_directory_is_an_error_not_a_cold_cache() {
        let runner = runner_with_samples(4);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        std::fs::create_dir_all(cache.path()).expect("universe cache dir");
        std::fs::write(cache.phenotype_dir("pheno_a"), b"not a directory").expect("file");

        assert!(
            runner
                .load_level0_cache("pheno_a", &inputs(&runner), TEST_LAMBDAS, &cache)
                .is_err(),
            "an unlistable phenotype directory must not read as a cold cache"
        );
    }

    /// A phenotype id that prefixes another up to `_` must not pick up the
    /// other's blocks, and the longer id must not lose its own. Ids that
    /// differ only in case must not share a file on a case-insensitive
    /// filesystem.
    #[test]
    fn loader_returns_only_the_requested_phenotypes_blocks() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        for (phenotype, chromosome, scale) in [
            ("bmi", "chr1", 1.0),
            ("bmi_adj", "chr2", 2.0),
            ("BMI", "chr1", 3.0),
        ] {
            let mut block = level0_block(chromosome, n_samples, 2);
            block.predictions.values.mapv_inplace(|v| v * scale + scale);
            write_all(&runner, phenotype, &[block], &cache).expect("write");
        }

        let loaded = |phenotype: &str| -> Vec<(String, f64)> {
            lookup(&runner, phenotype, &inputs(&runner), &cache)
                .expect("hit")
                .into_iter()
                .map(|block| {
                    let first = block.predictions.values[[0, 0]];
                    (block.block_info.chromosome, first)
                })
                .collect()
        };
        assert_eq!(loaded("bmi"), [("chr1".to_string(), 1.0)]);
        assert_eq!(loaded("bmi_adj"), [("chr2".to_string(), 2.0)]);
        assert_eq!(loaded("BMI"), [("chr1".to_string(), 3.0)]);
    }

    #[test]
    fn phenotype_directory_is_the_hex_of_the_id() {
        let cache = dir_for(std::path::Path::new("/cache"), &[]);
        let name = |id: &str| {
            cache
                .phenotype_dir(id)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned()
        };

        assert_eq!(name("bmi"), "phenotype-626d69");
        assert_ne!(
            name("BMI").to_lowercase(),
            name("bmi").to_lowercase(),
            "ids that differ only in case must differ under case folding too"
        );
        assert_eq!(name("a/b"), "phenotype-612f62");
        assert_eq!(name("é"), "phenotype-c3a9");
        assert_eq!(cache.phenotype_dir("bmi").parent(), Some(cache.path()));
    }

    /// A rewrite whose block save fails partway leaves no manifest, staged or
    /// final, beside the blocks it did write.
    #[test]
    fn failed_block_save_leaves_no_manifest() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("complete write");

        let mut unsavable = level0_block("chr2", n_samples, 2);
        unsavable.predictions.n_union = n_samples + 1;
        let interrupted = [level0_block("chr1", n_samples, 2), unsavable];
        assert!(write_all(&runner, "p", &interrupted, &cache).is_err());

        assert_eq!(
            lookup_miss(&runner, "p", &cache),
            Some(Level0CacheMiss::NoManifest)
        );
        assert!(file_names(&cache.phenotype_dir("p"))
            .iter()
            .all(|name| name.starts_with("level0_")));
    }

    /// A rewrite with fewer blocks, as after a run on fewer chromosomes,
    /// must not leave the previous run's other blocks behind.
    #[test]
    fn rewrite_replaces_every_previous_block() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("first write");
        write_all(&runner, "p", &[level0_block("chr2", n_samples, 2)], &cache).expect("rewrite");

        assert_eq!(loaded_chromosomes(&runner, "p", &cache), ["chr2"]);
        assert_eq!(file_names(&cache.phenotype_dir("p")).len(), 2);
    }

    /// Two runs sharing a directory: the second rewrite deletes the first
    /// write's blocks. The first write's manifest, landing last, names only
    /// its own files, so the entry is a miss rather than a mix.
    #[test]
    fn manifest_never_names_another_writes_blocks() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        let dir = cache.phenotype_dir("p");
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("first write");
        let first_manifest = std::fs::read(Level0Manifest::path(&dir)).expect("manifest");
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("second write");
        std::fs::write(Level0Manifest::path(&dir), first_manifest).expect("late manifest");

        assert!(matches!(
            lookup_miss(&runner, "p", &cache),
            Some(Level0CacheMiss::MissingBlock(_))
        ));
    }

    #[test]
    fn longest_admitted_phenotype_id_round_trips_and_one_more_byte_is_refused() {
        assert_eq!(Level0CacheDir::MAX_PHENOTYPE_ID_BYTES, 122);
        let longest = "a".repeat(122);
        assert!(Level0CacheDir::admits(&longest));
        assert!(!Level0CacheDir::admits(&"a".repeat(123)));

        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(
            &runner,
            &longest,
            &[level0_block("chr1", n_samples, 2)],
            &cache,
        )
        .expect("a 122-byte id must be cacheable");
        assert_eq!(loaded_chromosomes(&runner, &longest, &cache), ["chr1"]);
    }

    /// `remove_dir_all` stops at the first entry it cannot delete, in directory
    /// order, which is a hash order on APFS and ext4. With 200 undeletable
    /// entries it almost always stops before reaching the old manifest. A
    /// rewrite whose delete fails must still leave no manifest.
    #[cfg(unix)]
    #[test]
    fn rewrite_whose_directory_delete_fails_leaves_no_manifest() {
        use std::os::unix::fs::PermissionsExt;

        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("complete write");
        let locked: Vec<_> = (0..200)
            .map(|i| cache.phenotype_dir("p").join(format!("locked-{i:03}")))
            .collect();
        for dir in &locked {
            std::fs::create_dir(dir).expect("locked dir");
            std::fs::write(dir.join("held"), b"").expect("held file");
        }
        let set_mode = |mode| {
            for dir in &locked {
                std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode))
                    .expect("chmod locked dir");
            }
        };
        set_mode(0o555);
        if std::fs::write(locked[0].join("probe"), b"").is_ok() {
            set_mode(0o755);
            eprintln!(
                "SKIPPED rewrite_whose_directory_delete_fails_leaves_no_manifest: \
                 permissions are not enforced for this user"
            );
            return;
        }

        let rewrite = write_all(&runner, "p", &[level0_block("chr1", n_samples, 2)], &cache);
        set_mode(0o755);

        assert!(rewrite.is_err(), "the locked entries must fail the delete");
        assert_eq!(
            lookup_miss(&runner, "p", &cache),
            Some(Level0CacheMiss::NoManifest),
            "the blocks that survived the failed delete must read as a miss"
        );
    }

    /// The manifest is checked before any block: a changed input is a miss
    /// that names the input, and a listed block that is gone is a miss that
    /// names the file.
    #[test]
    fn lookup_hits_only_on_matching_inputs_and_every_listed_block() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("complete write");
        let miss = |inputs: &Level0Inputs| lookup(&runner, "p", inputs, &cache).err();

        assert_eq!(miss(&inputs(&runner)), None);
        assert_eq!(
            miss(&inputs_with(n_samples, 16, 0.0)),
            Some(Level0CacheMiss::InputChanged("block size"))
        );
        assert_eq!(
            miss(&inputs_with(n_samples, 8, 0.5)),
            Some(Level0CacheMiss::InputChanged("phenotype values"))
        );

        let dir = cache.phenotype_dir("p");
        let block = file_names(&dir)
            .into_iter()
            .find(|name| name.starts_with("level0_chr2"))
            .unwrap();
        std::fs::remove_file(dir.join(&block)).expect("drop block");
        assert_eq!(
            miss(&inputs(&runner)),
            Some(Level0CacheMiss::MissingBlock(block))
        );
    }

    fn read_manifest(cache: &Level0CacheDir, phenotype: &str) -> serde_json::Value {
        let path = Level0Manifest::path(&cache.phenotype_dir(phenotype));
        serde_json::from_slice(&std::fs::read(path).expect("manifest")).expect("json")
    }

    fn write_manifest(cache: &Level0CacheDir, phenotype: &str, manifest: &serde_json::Value) {
        let path = Level0Manifest::path(&cache.phenotype_dir(phenotype));
        std::fs::write(path, serde_json::to_vec(manifest).unwrap()).expect("write manifest");
    }

    /// The header names the commit, architecture, and BLAS backend of the
    /// build; a build without a full 40-character SHA (unknown, a branch or
    /// tag name, a short SHA) has no header at all.
    #[test]
    fn manifest_header_carries_the_build_commit() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("write");
        let manifest = read_manifest(&cache, "p");

        assert_eq!(manifest["commit"], TEST_COMMIT);
        assert_eq!(manifest["arch"], std::env::consts::ARCH);
        assert_eq!(
            manifest["blas"],
            empiroar_runtime::run_metadata::blas_backend()
        );
        assert!(ManifestHeader::for_commit("unknown").is_none());
        assert!(ManifestHeader::for_commit("").is_none());
        assert!(ManifestHeader::for_commit("dev").is_none());
        assert!(ManifestHeader::for_commit("abc1234").is_none());
        assert!(ManifestHeader::for_commit(&format!("{TEST_COMMIT}0")).is_none());
        assert!(ManifestHeader::for_commit(&TEST_COMMIT.replace('0', "g")).is_none());
        assert!(ManifestHeader::for_commit(&TEST_COMMIT.to_uppercase()).is_some());
        let built_from = empiroar_runtime::run_metadata::get_git_commit_hash_full();
        assert_eq!(
            ManifestHeader::current(),
            ManifestHeader::for_commit(built_from)
        );
    }

    /// A manifest from another layout or build is a plain miss, decided from
    /// its header alone, even when the rest would not parse. One whose header
    /// matches but whose body does not parse is an error the caller warns
    /// about.
    #[test]
    fn manifest_from_another_layout_or_build_is_a_miss_and_a_damaged_one_an_error() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("complete write");
        let written = read_manifest(&cache, "p");
        let lookup_err = || runner.load_level0_cache("p", &inputs(&runner), TEST_LAMBDAS, &cache);

        for (field, other) in [
            ("version", serde_json::json!(0)),
            ("commit", serde_json::json!("def5678")),
            ("arch", serde_json::json!("other-arch")),
            ("blas", serde_json::json!("other-blas")),
        ] {
            let mut manifest = written.clone();
            manifest[field] = other;
            write_manifest(&cache, "p", &manifest);
            assert!(
                matches!(
                    lookup_miss(&runner, "p", &cache),
                    Some(Level0CacheMiss::Version { .. })
                ),
                "another {field} must be a version miss"
            );
            manifest["blocks"] = serde_json::json!(7);
            write_manifest(&cache, "p", &manifest);
            assert!(
                matches!(
                    lookup_miss(&runner, "p", &cache),
                    Some(Level0CacheMiss::Version { .. })
                ),
                "another {field} must be a miss before the body is parsed"
            );
        }

        let mut damaged = written.clone();
        damaged["blocks"] = serde_json::json!(7);
        write_manifest(&cache, "p", &damaged);
        assert!(lookup_err().is_err());
        std::fs::write(Level0Manifest::path(&cache.phenotype_dir("p")), "not json")
            .expect("damage");
        assert!(lookup_err().is_err());
    }

    /// Every listed block must be a bare `level0_*.{id}.features.parquet`
    /// name, all with one write id. Anything else is a damaged manifest.
    #[test]
    fn manifest_naming_a_path_or_two_writes_is_an_error() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        let root = tempfile::tempdir().expect("temp dir");
        let cache = cache_for(&runner, root.path());
        write_all(&runner, "p", &two_blocks(n_samples), &cache).expect("complete write");
        let written = read_manifest(&cache, "p");
        let names: Vec<String> = written["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap().to_string())
            .collect();
        let id = names[0]
            .strip_suffix(".features.parquet")
            .and_then(|stem| stem.rsplit_once('.'))
            .unwrap()
            .1
            .to_string();
        let other_id = names[1].replace(&id, &"f".repeat(id.len()));

        for blocks in [
            vec![names[0].clone(), other_id],
            vec![format!("../{}", names[0]), names[1].clone()],
            vec![names[0].clone(), names[1].replace("level0_", "other_")],
            vec![names[0].clone(), names[1].replace(&id, "not-hex")],
        ] {
            let mut manifest = written.clone();
            manifest["blocks"] = serde_json::json!(blocks);
            write_manifest(&cache, "p", &manifest);
            assert!(
                runner
                    .load_level0_cache("p", &inputs(&runner), TEST_LAMBDAS, &cache)
                    .is_err(),
                "{blocks:?} must be rejected"
            );
        }
        write_manifest(&cache, "p", &written);
        assert_eq!(lookup_miss(&runner, "p", &cache), None);
    }

    /// Rewrites the first row of `column` in every block file of `phenotype`.
    fn damage_first_row(cache: &Level0CacheDir, phenotype: &str, column: &str, value: u32) {
        use polars::prelude::*;
        for entry in std::fs::read_dir(cache.phenotype_dir(phenotype)).expect("dir") {
            let path = entry.expect("entry").path();
            if !path.to_string_lossy().ends_with(".features.parquet") {
                continue;
            }
            let mut frame = ParquetReader::new(std::fs::File::open(&path).expect("open"))
                .finish()
                .expect("read");
            let mut values: Vec<u32> = frame
                .column(column)
                .expect("column")
                .u32()
                .expect("u32")
                .into_no_null_iter()
                .collect();
            values[0] = value;
            frame
                .with_column(Series::new(column.into(), values).into())
                .expect("replace column");
            ParquetWriter::new(&mut std::fs::File::create(&path).expect("create"))
                .finish(&mut frame)
                .expect("write");
        }
    }

    /// A damaged but valid parquet file must fail the load before its
    /// indices size an allocation; the caller warns and recomputes.
    #[test]
    fn damaged_block_indices_are_an_error_not_an_allocation() {
        let n_samples = 4;
        let runner = runner_with_samples(n_samples);
        for column in ["lambda_index", "sample_index"] {
            let root = tempfile::tempdir().expect("temp dir");
            let cache = cache_for(&runner, root.path());
            write_all(&runner, "p", &[level0_block("chr1", n_samples, 2)], &cache)
                .expect("complete write");
            damage_first_row(&cache, "p", column, u32::MAX);

            assert!(
                runner
                    .load_level0_cache("p", &inputs(&runner), TEST_LAMBDAS, &cache)
                    .is_err(),
                "a block with {column} = u32::MAX must be rejected"
            );
        }
    }
}
