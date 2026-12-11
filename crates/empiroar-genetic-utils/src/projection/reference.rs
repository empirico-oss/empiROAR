//! Load a reference PCA model (loadings + per-variant allele frequency) for
//! PC projection.
//!
//! The model is read from the `loadings` parquet written by a prior PCA run
//! (see [`crate::output::make_pca_loadings_schema`]): in-file columns
//! `variant_id, PC1..PCk, af` (`sample_set_id` is encoded only in the Hive
//! partition path, not in-file). The number of PCs `k` is inferred from the
//! `PC*` columns.
//!
//! When the loadings predate the `af` column (older outputs), the caller may
//! supply a reference Roar dataset; we then recompute the allele frequency over
//! the exact kept-variant set by re-streaming it (the Option-2 fallback). The
//! recompute reuses [`crate::normalize::compute_variant_stats`] /
//! [`crate::normalize::is_polymorphic`] so the polymorphic filter is identical
//! to the original PCA run.

use std::collections::HashMap;

use arrow::array::{Array, Float64Array, StringArray};
use bytes::Bytes;
use ndarray::Array2;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_storage::{create_storage_backend, StorageBackend};

use crate::entities::PcaError;
use crate::normalize::{compute_variant_stats, is_polymorphic};

/// A loaded reference PCA model used to project query genotypes.
pub struct ReferenceModel {
    /// Reference variant ids, row-aligned with `loadings` and `af`.
    pub variant_ids: Vec<String>,
    /// Per-variant loadings, `n_variants × k`. Row `i` corresponds to
    /// `variant_ids[i]`.
    pub loadings: Array2<f64>,
    /// Per-variant reference allele frequency `p`, row-aligned with `loadings`.
    pub af: Vec<f64>,
    /// Number of principal components.
    pub k: usize,
    /// `variant_id -> row index` for the strict projection join.
    pub index: HashMap<String, usize>,
}

impl ReferenceModel {
    /// Load the reference model from a PCA `loadings` output.
    ///
    /// * `loadings_path` — either the `loadings` root (containing
    ///   `sample_set_id=.../part-*.parquet`) or a single partition directory.
    /// * `reference_genetic_data_path` — optional Roar dataset used to recompute
    ///   `af` when the loadings parquet has no `af` column.
    /// * `reference_sample_ids` — the sample subset the original PCA ran on,
    ///   used only by the `af` recompute fallback (see [`recompute_af`]).
    /// * `block_size` — streaming block size for the `af` recompute fallback.
    /// * `num_threads` — passed through to the reference repository the `af`
    ///   recompute fallback opens.
    ///
    /// Remote roots (the loadings path and the `af` recompute dataset)
    /// consume the process's accepted storage policy; a local root never
    /// consults the storage owner.
    pub fn load(
        loadings_path: &str,
        reference_genetic_data_path: Option<&str>,
        reference_sample_ids: Option<&[String]>,
        block_size: usize,
        num_threads: usize,
    ) -> Result<Self, PcaError> {
        let storage = create_storage_backend(loadings_path)
            .map_err(|e| PcaError::Io(format!("open storage for {loadings_path}: {e}")))?;

        let files = list_parquet_files(storage.as_ref(), loadings_path)?;
        if files.is_empty() {
            return Err(PcaError::Io(format!(
                "no parquet files found under loadings path: {loadings_path}"
            )));
        }

        let mut variant_ids: Vec<String> = Vec::new();
        let mut loading_rows: Vec<Vec<f64>> = Vec::new();
        let mut af: Vec<f64> = Vec::new();
        let mut k: Option<usize> = None;
        let mut have_af_column = true;

        for file in &files {
            empiroar_core::cancel::check_cancelled()?;
            let bytes = storage
                .read_file(file)
                .map_err(|e| PcaError::Io(format!("read {file}: {e}")))?;
            empiroar_core::cancel::check_cancelled()?;
            read_loadings_file(
                Bytes::from(bytes),
                file,
                &mut k,
                &mut variant_ids,
                &mut loading_rows,
                &mut af,
                &mut have_af_column,
            )?;
        }

        let k = k.ok_or_else(|| {
            PcaError::Io("loadings parquet has no PC columns (PC1..PCk)".to_string())
        })?;
        if variant_ids.is_empty() {
            return Err(PcaError::Io(
                "loadings parquet contained no variant rows".to_string(),
            ));
        }

        // Recompute af from the reference dataset when the column is absent.
        if !have_af_column {
            af = recompute_af(
                reference_genetic_data_path,
                reference_sample_ids,
                &variant_ids,
                block_size,
                num_threads,
            )?;
        }

        debug_assert_eq!(variant_ids.len(), loading_rows.len());
        debug_assert_eq!(variant_ids.len(), af.len());

        // Assemble the n_variants × k loadings matrix.
        let n = variant_ids.len();
        let mut loadings = Array2::<f64>::zeros((n, k));
        for (i, row) in loading_rows.iter().enumerate() {
            for j in 0..k {
                loadings[[i, j]] = row[j];
            }
        }

        // Build the strict-match index. Duplicate ids would corrupt the join;
        // reject them rather than silently keep the last.
        let mut index = HashMap::with_capacity(n);
        for (i, id) in variant_ids.iter().enumerate() {
            if index.insert(id.clone(), i).is_some() {
                return Err(PcaError::Io(format!(
                    "duplicate variant_id in reference loadings: {id}"
                )));
            }
        }

        Ok(ReferenceModel {
            variant_ids,
            loadings,
            af,
            k,
            index,
        })
    }
}

/// List all `.parquet` files under a loadings path (root or single partition).
fn list_parquet_files(storage: &dyn StorageBackend, path: &str) -> Result<Vec<String>, PcaError> {
    let mut files: Vec<String> = storage
        .list_all_objects_with_prefix(path)
        .map_err(|e| PcaError::Io(format!("list {path}: {e}")))?
        .into_iter()
        .filter(|p| p.ends_with(".parquet"))
        // `list_all_objects_with_prefix` returns paths relative to `path`; join
        // them back so the storage backend can read them.
        .map(|rel| storage.join_path(path, &rel))
        .collect();
    files.sort();
    Ok(files)
}

/// Read one loadings parquet file, appending rows into the accumulators and
/// validating that `k` is consistent across files.
#[allow(clippy::too_many_arguments)]
fn read_loadings_file(
    bytes: Bytes,
    file: &str,
    k: &mut Option<usize>,
    variant_ids: &mut Vec<String>,
    loading_rows: &mut Vec<Vec<f64>>,
    af: &mut Vec<f64>,
    have_af_column: &mut bool,
) -> Result<(), PcaError> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|e| PcaError::Io(format!("open parquet {file}: {e}")))?;
    let schema = builder.schema().clone();

    // Discover PC columns (PC1..PCk) in order, and whether `af` is present.
    let mut pc_cols: Vec<(usize, String)> = schema
        .fields()
        .iter()
        .filter_map(|f| {
            let name = f.name();
            name.strip_prefix("PC")
                .and_then(|rest| rest.parse::<usize>().ok())
                .map(|idx| (idx, name.to_string()))
        })
        .collect();
    pc_cols.sort_by_key(|(idx, _)| *idx);
    let file_k = pc_cols.len();
    if file_k == 0 {
        return Err(PcaError::Io(format!(
            "loadings parquet {file} has no PC columns"
        )));
    }
    // Validate contiguity PC1..PCk.
    for (expected, (idx, _)) in pc_cols.iter().enumerate() {
        if *idx != expected + 1 {
            return Err(PcaError::Io(format!(
                "loadings parquet {file} PC columns are not contiguous PC1..PCk"
            )));
        }
    }
    match k {
        Some(prev) if *prev != file_k => {
            return Err(PcaError::Io(format!(
                "inconsistent PC count across loadings files: {prev} vs {file_k} in {file}"
            )));
        }
        Some(_) => {}
        None => *k = Some(file_k),
    }

    let file_has_af = schema.field_with_name("af").is_ok();
    if !file_has_af {
        *have_af_column = false;
    }

    let mut reader = builder
        .build()
        .map_err(|e| PcaError::Io(format!("build reader {file}: {e}")))?;

    loop {
        empiroar_core::cancel::check_cancelled()?;
        let Some(batch_result) = reader.next() else {
            break;
        };
        let batch = batch_result.map_err(|e| PcaError::Io(format!("read batch {file}: {e}")))?;
        let n_rows = batch.num_rows();

        let id_array = batch
            .column_by_name("variant_id")
            .ok_or_else(|| PcaError::Io(format!("{file}: missing variant_id column")))?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| PcaError::Io(format!("{file}: variant_id is not Utf8")))?;

        // Loadings columns are non-nullable by contract (see make_pca_loadings
        // _schema). `Float64Array::value` ignores the validity bitmap, so a null
        // would silently read as 0.0 — reject nulls up front instead.
        let reject_nulls = |arr: &dyn Array, name: &str| -> Result<(), PcaError> {
            if arr.null_count() > 0 {
                return Err(PcaError::Io(format!(
                    "{file}: column {name} has {} null value(s); loadings columns must be non-null",
                    arr.null_count()
                )));
            }
            Ok(())
        };

        reject_nulls(id_array, "variant_id")?;

        // Gather PC column arrays once per batch.
        let pc_arrays: Vec<&Float64Array> = pc_cols
            .iter()
            .map(|(_, name)| {
                let arr = batch
                    .column_by_name(name)
                    .ok_or_else(|| PcaError::Io(format!("{file}: missing {name} column")))?
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| PcaError::Io(format!("{file}: {name} is not Float64")))?;
                reject_nulls(arr, name)?;
                Ok::<_, PcaError>(arr)
            })
            .collect::<Result<_, _>>()?;

        let af_array = if file_has_af {
            let arr = batch
                .column_by_name("af")
                .ok_or_else(|| PcaError::Io(format!("{file}: missing af column")))?
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| PcaError::Io(format!("{file}: af is not Float64")))?;
            reject_nulls(arr, "af")?;
            Some(arr)
        } else {
            None
        };

        for r in 0..n_rows {
            variant_ids.push(id_array.value(r).to_string());
            let mut row = Vec::with_capacity(file_k);
            for col in &pc_arrays {
                row.push(col.value(r));
            }
            loading_rows.push(row);
            if let Some(a) = af_array {
                af.push(a.value(r));
            }
        }
    }

    Ok(())
}

/// Option-2 fallback: recompute per-variant allele frequency from the reference
/// Roar dataset for the given (ordered) variant ids.
///
/// `reference_sample_ids` must be the **same sample subset the original PCA ran
/// on** — `af` and the polymorphic filter are sample-set-dependent, so using a
/// different set yields a different (wrong) reference. Pass `None` only when the
/// original PCA used the full dataset; a warning is logged in that case.
fn recompute_af(
    reference_genetic_data_path: Option<&str>,
    reference_sample_ids: Option<&[String]>,
    variant_ids: &[String],
    block_size: usize,
    num_threads: usize,
) -> Result<Vec<f64>, PcaError> {
    let ref_path = reference_genetic_data_path.ok_or_else(|| {
        PcaError::InvalidInput(
            "loadings have no `af` column; supply the reference dataset \
             (reference_genetic_data_path / --reference-genetic-data) to recompute it"
                .to_string(),
        )
    })?;

    // A remote reference dataset consumes the accepted storage policy
    // (never a worker argument).
    let repo = ParquetGenotypeRepository::new_with_config(ref_path, num_threads)
        .map_err(|e| PcaError::Io(format!("open reference dataset {ref_path}: {e}")))?;

    // Resolve the sample subset the original PCA used. `af` (mean_gt/2) and the
    // polymorphic filter are computed over exactly these samples; the bitmaps
    // are re-indexed into `[0, n_samples)` by the sample filter, so `n_samples`
    // must match the filter's cardinality (mirrors `run.rs`).
    let effective_samples: Option<Vec<String>> = match reference_sample_ids {
        Some(requested) => {
            let master: HashMap<&str, ()> = repo
                .metadata
                .sample_ids
                .iter()
                .map(|s| (s.as_str(), ()))
                .collect();
            let filtered: Vec<String> = requested
                .iter()
                .filter(|id| master.contains_key(id.as_str()))
                .cloned()
                .collect();
            if filtered.is_empty() {
                return Err(PcaError::InvalidInput(
                    "none of the requested reference sample ids are present in the \
                     reference dataset"
                        .to_string(),
                ));
            }
            Some(filtered)
        }
        None => {
            log::warn!(
                "recomputing reference af over ALL {} samples in {ref_path}; if the \
                 original PCA used a sample subset, pass the same subset \
                 (--reference-sample-list) or the af (and polymorphic filter) will differ",
                repo.metadata.sample_ids.len()
            );
            None
        }
    };
    let n_samples = effective_samples
        .as_ref()
        .map(|s| s.len())
        .unwrap_or(repo.metadata.sample_ids.len());

    // Restrict the scan to the loadings' variant set, applying the sample filter
    // when a subset was provided.
    let selection = VariantSelectionPlan::new(None, Vec::new(), Some(variant_ids.to_vec()));
    let mut request = BlockPlanRequest::new(block_size).with_selection_plan_opt(Some(&selection));
    if let Some(ref samples) = effective_samples {
        request = request.with_sample_filter(samples);
    }
    let blocks = repo
        .plan_blocks(&request)
        .map_err(|e| PcaError::Io(format!("plan reference blocks: {e}")))?;

    let mut af_by_id: HashMap<String, f64> = HashMap::with_capacity(variant_ids.len());
    for block in &blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                PcaError::Io(format!("load reference block {}: {e}", block.block_index))
            })?;
        for variant in &variants {
            let stats = compute_variant_stats(variant, n_samples);
            if is_polymorphic(&stats) {
                af_by_id.insert(variant.variant_id.clone(), stats.mean_gt / 2.0);
            }
        }
    }

    // Emit af in loadings-row order; a missing/monomorphic reference variant is
    // a hard error because it breaks row alignment with the stored loadings.
    let mut af = Vec::with_capacity(variant_ids.len());
    for id in variant_ids {
        match af_by_id.get(id) {
            Some(&p) => af.push(p),
            None => {
                return Err(PcaError::Io(format!(
                    "reference variant {id} from loadings not found (or monomorphic) in \
                     reference dataset; cannot recompute af"
                )))
            }
        }
    }
    Ok(af)
}
