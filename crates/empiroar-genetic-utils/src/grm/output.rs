//! GRM output writers.
//!
//! Four serializations, selected via [`crate::grm::config::GrmConfig::output_formats`]:
//! - **Parquet** (default): native long-form sparse triplet, `float64`,
//!   polars/spark-friendly, under `<output>/grm/sample_set_id=<id>/`.
//! - **SAIGE MatrixMarket**: `<id>.sparseGRM.mtx` + `.sampleIDs.txt`, 1-based,
//!   symmetric lower triangle, `float32` values.
//! - **GCTA sparse text**: `<id>.grm.sp` + `<id>.grm.id`, 0-based lower
//!   triangle, `float32` values.
//! - **GCTA dense binary** (dense mode only): `<id>.grm.bin` / `.grm.N.bin` /
//!   `.grm.id`, `float32` little-endian lower-triangle row-major.
//!
//! Compute in `float64`; the SAIGE / GCTA compat writers emit `float32` to
//! match those tools' precision. Native parquet stays `float64`.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{
    prepare_parquet_table, DictionaryPolicy, ParquetWriteOptions, PartitionedSchema,
    PreparedTableWrite, TableWrite, WriteOutcome,
};
use empiroar_storage::{partition_columns, StorageBackend, WriteMode, WriteModeError};

use crate::grm::dense_banded::DenseGrmBand;
use crate::grm::entities::{DenseGrmResult, GrmError, GrmOutputFormat, SparseGrmResult};

const SAIGE_MTX: &str = ".sparseGRM.mtx";
const SAIGE_SAMPLE_IDS: &str = ".sparseGRM.mtx.sampleIDs.txt";
const GCTA_SP: &str = ".grm.sp";
const GCTA_ID: &str = ".grm.id";
const GCTA_BIN: &str = ".grm.bin";
const GCTA_N_BIN: &str = ".grm.N.bin";

/// `<output>/grm/sample_set_id=<id>`, the native parquet unit of one sample
/// set. An id that is not a valid partition value is the caller's fault.
pub(crate) fn sample_set_dir(
    storage: &dyn StorageBackend,
    output_path: &str,
    sample_set_id: &str,
) -> Result<String, GrmError> {
    let segment = empiroar_storage::partition_encoding::build_partition_segment(
        partition_columns::SAMPLE_SET_ID,
        sample_set_id,
    )
    .map_err(|e| GrmError::InvalidInput(format!("invalid sample_set_id '{sample_set_id}': {e}")))?;
    Ok(storage.join_path(&flat_dir(storage, output_path), &segment))
}

/// The one file the whole-result parquet writer puts in `sample_dir`.
pub(crate) fn whole_result_file(storage: &dyn StorageBackend, sample_dir: &str) -> String {
    storage.join_path(sample_dir, GRM_PART_FILE_NAME)
}

/// `<output>/grm`, the directory every flat GRM file is written under.
pub(crate) fn flat_dir(storage: &dyn StorageBackend, output_path: &str) -> String {
    storage.join_path(output_path.trim_end_matches('/'), "grm")
}

/// The paths a flat format writes for `sample_set_id` under `<output>/grm/`.
/// Parquet writes a partition directory instead and has none.
pub(crate) fn flat_members(
    storage: &dyn StorageBackend,
    output_path: &str,
    sample_set_id: &str,
    format: GrmOutputFormat,
) -> Vec<String> {
    let suffixes: &[&str] = match format {
        GrmOutputFormat::Parquet => &[],
        GrmOutputFormat::SaigeMtx => &[SAIGE_MTX, SAIGE_SAMPLE_IDS],
        GrmOutputFormat::GctaSp => &[GCTA_SP, GCTA_ID],
        GrmOutputFormat::GctaBin => &[GCTA_BIN, GCTA_N_BIN, GCTA_ID],
    };
    let dir = flat_dir(storage, output_path);
    suffixes
        .iter()
        .map(|suffix| storage.join_path(&dir, &format!("{sample_set_id}{suffix}")))
        .collect()
}

/// Write `files` as `(suffix, bytes)` under `<output>/grm/<stem><suffix>`,
/// replacing any file already there. Returns the first path written.
fn write_flat_files(
    storage: &dyn StorageBackend,
    output_path: &str,
    stem: &str,
    files: Vec<(&str, Vec<u8>)>,
) -> Result<String, GrmError> {
    let dir = flat_dir(storage, output_path);
    storage
        .create_dir_all(&dir)
        .map_err(|e| GrmError::Io(format!("create {dir}: {e}")))?;
    let mut first = None;
    for (suffix, bytes) in files {
        let path = storage.join_path(&dir, &format!("{stem}{suffix}"));
        storage
            .write_file(&path, bytes)
            .map_err(|e| GrmError::Io(format!("write {path}: {e}")))?;
        first.get_or_insert(path);
    }
    Ok(first.unwrap_or(dir))
}

/// Schema for the native sparse-GRM parquet table.
///
/// `sample_set_id` is **not** an in-file column: it is encoded only in the Hive
/// partition path (`.../sample_set_id=<id>/`) and reconstructed by readers from
/// the directory layout.
pub fn make_grm_sparse_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("sample_i", DataType::Utf8, false),
        Field::new("sample_j", DataType::Utf8, false),
        Field::new("i", DataType::UInt32, false),
        Field::new("j", DataType::UInt32, false),
        Field::new("value", DataType::Float64, false),
    ]))
}

/// File name for a partition that holds exactly one file: the tiled sparse
/// part, and the zero-row file of a dense part that owns no rows. Also the
/// default carried by the slot [`prepare_grm_part_table`] hands back.
const GRM_PART_FILE_NAME: &str = "part-00000000.parquet";

/// Parquet write options for GRM cell files, whole-matrix and tiled alike.
///
/// Dictionary encoding is restricted to the two sample-ID columns: they are
/// drawn from the sample set, so each value repeats across many cells, while
/// `i`, `j`, and `value` are the varying axes and want the schema-derived
/// `DELTA_BINARY_PACKED` / `BYTE_STREAM_SPLIT` encodings. Leaving dictionary on
/// for those would shadow the derived encoding, since parquet-rs treats a column
/// encoding as the dictionary *fallback*.
///
/// Passing no writer properties gives parquet-rs' defaults: **uncompressed**,
/// dictionary on everywhere. Measured on
/// synthetic bands with realistic high-entropy relatedness values:
///
/// | configuration                          | 720,600 cells | 8,002,000 cells |
/// |----------------------------------------|--------------:|----------------:|
/// | no properties (tiled default)          |       7.93 MB |         90.3 MB |
/// | ZSTD-3, dictionary every column        |       5.96 MB |         68.3 MB |
/// | ZSTD-3, dictionary off entirely        |       5.34 MB |         63.6 MB |
/// | ZSTD-3, dictionary on the ID columns   |       5.40 MB |         61.3 MB |
///
/// The ID-column allowlist is the only setting that is near-best at both scales:
/// dictionary-off edges it by 1% on the small band but loses 3.7% on the large
/// one, because the ID columns are what grow with the sample count. Against the
/// uncompressed output that is a 32% reduction.
pub fn grm_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(vec![
        "sample_i".to_string(),
        "sample_j".to_string(),
    ]))
}

/// Build the native sparse-GRM `RecordBatch` (diagonal + off-diagonal survivors,
/// lower triangle incl. diagonal, sorted by `(i, j)`).
pub fn sparse_grm_record_batch(result: &SparseGrmResult) -> Result<RecordBatch, GrmError> {
    let schema = make_grm_sparse_schema();

    // Merge diagonal cells with off-diagonal entries, sorted by (i, j).
    let n = result.n_samples();
    let mut rows: Vec<(usize, usize, f64)> = Vec::with_capacity(result.nnz());
    for e in &result.entries {
        rows.push((e.i, e.j, e.value));
    }
    for (i, &d) in result.diagonal.iter().enumerate().take(n) {
        rows.push((i, i, d));
    }
    rows.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));

    let sample_i: Vec<&str> = rows
        .iter()
        .map(|r| result.sample_ids[r.0].as_str())
        .collect();
    let sample_j: Vec<&str> = rows
        .iter()
        .map(|r| result.sample_ids[r.1].as_str())
        .collect();
    let ci: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
    let cj: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
    let cv: Vec<f64> = rows.iter().map(|r| r.2).collect();

    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(sample_i)),
        Arc::new(StringArray::from(sample_j)),
        Arc::new(UInt32Array::from(ci)),
        Arc::new(UInt32Array::from(cj)),
        Arc::new(Float64Array::from(cv)),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| GrmError::ComputationError(format!("sparse grm record batch: {e}")))
}

/// Write the native parquet sparse GRM under
/// `<output>/grm/sample_set_id=<id>/part-00000000.parquet`.
///
/// The write-mode preflight runs first and the triplet batch is built only if it
/// clears: that batch sorts `nnz` rows and copies them into five arrow arrays
/// (two of them `nnz`-length string arrays), which for a real sparse GRM is
/// gigabytes an `append-skip-existing` re-run would throw away.
pub fn write_sparse_parquet(
    result: &SparseGrmResult,
    output_path: &str,
    sample_set_id: &str,
    write_mode: WriteMode,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    let root = output_path.trim_end_matches('/');
    let prepared = crate::parquet_output::prepare_sample_set_table(
        storage,
        root,
        "grm",
        sample_set_id,
        write_mode,
        make_grm_sparse_schema(),
    )
    .map_err(|e| map_write_error(sample_set_id, e))?;
    let Some(prepared) = prepared else {
        return Ok(());
    };

    crate::parquet_output::write_prepared_sample_set_table(
        storage,
        prepared,
        &sparse_grm_record_batch(result)?,
        // Same encodings as the tiled path: both write the same cell schema, so a
        // whole-matrix file and a `grm_part=` file compress identically.
        &grm_write_options(),
    )
    .map(|_| ())
    .map_err(|e| map_write_error(sample_set_id, e))
}

/// An invalid `sample_set_id` stays `InvalidInput` (caller's fault), and an
/// existing partition under `error-if-exists` is the same refusal the flat
/// formats get; everything else — storage, encoding — is `Io`.
fn map_write_error(sample_set_id: &str, e: empiroar_parquet::ParquetWriteError) -> GrmError {
    match e {
        empiroar_parquet::ParquetWriteError::WriteMode(WriteModeError::PartitionExists { dir }) => {
            existing_output_refusal("grm", &[dir])
        }
        e if e.is_invalid_partition_value() => {
            GrmError::InvalidInput(format!("invalid sample_set_id '{sample_set_id}': {e}"))
        }
        e => GrmError::Io(e.to_string()),
    }
}

/// The members of `paths` that exist. One existence check per path.
pub(crate) fn present_files(
    storage: &dyn StorageBackend,
    paths: &[String],
) -> Result<Vec<String>, GrmError> {
    let mut present = Vec::new();
    for path in paths {
        let exists = storage
            .file_exists(path)
            .map_err(|e| GrmError::Io(format!("stat {path}: {e}")))?;
        if exists {
            present.push(path.clone());
        }
    }
    Ok(present)
}

/// Refuse under `error-if-exists` when any member is `present`.
pub(crate) fn refuse_present(command: &str, present: &[String]) -> Result<(), GrmError> {
    if present.is_empty() {
        return Ok(());
    }
    Err(existing_output_refusal(command, present))
}

/// The `error-if-exists` refusal of an output whose members are `present`.
fn existing_output_refusal(command: &str, present: &[String]) -> GrmError {
    GrmError::Refused(format!(
        "{command}: refusing to write over existing output: {} already exist(s), and \
         --write-mode error-if-exists does not replace it. Pass --write-mode overwrite to \
         replace it, or choose another --output.",
        present.join(", ")
    ))
}

/// Build a `RecordBatch` from explicit lower-triangle cells `(i, j, value)`
/// (already in ascending `(i, j)` order) plus the sample-id lookup. Shared by
/// the tiled sparse writer.
pub fn sparse_cells_record_batch(
    rows: &[(usize, usize, f64)],
    sample_ids: &[String],
) -> Result<RecordBatch, GrmError> {
    let schema = make_grm_sparse_schema();
    let sample_i: Vec<&str> = rows.iter().map(|r| sample_ids[r.0].as_str()).collect();
    let sample_j: Vec<&str> = rows.iter().map(|r| sample_ids[r.1].as_str()).collect();
    let ci: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
    let cj: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
    let cv: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(sample_i)),
        Arc::new(StringArray::from(sample_j)),
        Arc::new(UInt32Array::from(ci)),
        Arc::new(UInt32Array::from(cj)),
        Arc::new(Float64Array::from(cv)),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| GrmError::ComputationError(format!("sparse cells record batch: {e}")))
}

/// Write a tiled sparse part's cells as
/// `<output>/grm/sample_set_id=<id>/grm_part=<P>/part-00000000.parquet`.
///
/// `prepared` is the `grm_part=<P>/` slot from [`prepare_grm_part_table`].
/// `rows` are lower-triangle cells `(i, j, value)` (diagonal cells have
/// `i == j`) in ascending `(i, j)` order. A part with no cells still writes a
/// zero-row file: the gather requires every part 1..K, and an object store has
/// no empty directory to show it. Returns the cells written.
pub fn write_sparse_part_parquet(
    rows: &[(usize, usize, f64)],
    sample_ids: &[String],
    prepared: &PreparedTableWrite,
    storage: &dyn StorageBackend,
) -> Result<usize, GrmError> {
    let batch = sparse_cells_record_batch(rows, sample_ids)?;
    prepared
        .write_named(
            storage,
            GRM_PART_FILE_NAME,
            std::slice::from_ref(&batch),
            &grm_write_options(),
        )
        .map(written_rows)
        .map_err(|e| GrmError::Io(e.to_string()))
}

/// Apply write-mode policy to `<output>/grm/sample_set_id=<id>/grm_part=<P>/` and
/// hand back the prepared write slot.
///
/// `Ok(None)` is `append-skip-existing` declining this part, so the caller must
/// not compute or write anything for it. Each part owns a disjoint set of sample
/// rows, so parts never collide and a reader unions all `grm_part=*` back into
/// the full lower triangle.
///
/// The slot is prepared **once per part** and then written **once per file**
/// through [`PreparedTableWrite::write_named`]: the sparse path emits one file,
/// the dense path one file per row band. Preparing per file instead would re-run
/// the preflight, and under [`WriteMode::Overwrite`] the second band would delete
/// the first.
///
/// The write-mode policy and the two-level Hive path are
/// [`empiroar_parquet::prepare_parquet_table`]'s, not hand-rolled here: this used
/// to carry its own copy of the four-arm write-mode match, byte-identical to
/// `empiroar_storage::apply_write_mode`.
pub fn prepare_grm_part_table(
    output_path: &str,
    sample_set_id: &str,
    part: usize,
    write_mode: WriteMode,
    storage: &dyn StorageBackend,
) -> Result<Option<PreparedTableWrite>, GrmError> {
    let table = grm_part_partitioned_schema().map_err(|e| map_write_error(sample_set_id, e))?;
    let part_value = part.to_string();
    prepare_parquet_table(
        storage,
        TableWrite {
            root: output_path,
            subdir: Some("grm"),
            partition: &[
                (partition_columns::SAMPLE_SET_ID, Some(sample_set_id)),
                (partition_columns::GRM_PART, Some(&part_value)),
            ],
            file_name: GRM_PART_FILE_NAME,
            write_mode,
        },
        &table,
    )
    .map_err(|e| map_write_error(sample_set_id, e))
}

/// The tiled GRM table: [`make_grm_sparse_schema`] in the file, `sample_set_id`
/// and `grm_part` in the Hive path (in that order).
///
/// `from_file` rejects a partition column that is also declared in the file
/// schema, so the "written in the path *and* in the body" bug class cannot occur
/// here.
fn grm_part_partitioned_schema() -> Result<PartitionedSchema, empiroar_parquet::ParquetWriteError> {
    Ok(PartitionedSchema::from_file(
        make_grm_sparse_schema(),
        &[
            partition_columns::SAMPLE_SET_ID,
            partition_columns::GRM_PART,
        ],
    )?)
}

/// Build the `RecordBatch` of retained lower-triangle cells for one dense band.
///
/// Emits cell `(i, j)` with `j <= i` (columns span `0..=i`) for every row `i`
/// owned by the band: the diagonal is always kept, and strict off-diagonals are
/// kept iff `value >= cutoff` (mirroring `threshold_dense_to_sparse` so the
/// tiled output matches the whole-matrix parquet exactly). `cutoff = None`
/// keeps every off-diagonal (dense, no thresholding).
pub fn dense_band_record_batch(
    band: &DenseGrmBand,
    sample_ids: &[String],
    cutoff: Option<f64>,
) -> Result<RecordBatch, GrmError> {
    let schema = make_grm_sparse_schema();
    let mut rows: Vec<(usize, usize, f64)> = Vec::new();
    for local_i in 0..band.rows() {
        let i = band.row_offset + local_i;
        for j in 0..=i {
            let value = band.values[[local_i, j]];
            let keep = if i == j {
                true
            } else {
                match cutoff {
                    Some(c) => value >= c,
                    None => true,
                }
            };
            if keep {
                rows.push((i, j, value));
            }
        }
    }
    // Rows are generated in ascending (i, j) order already.
    let sample_i: Vec<&str> = rows.iter().map(|r| sample_ids[r.0].as_str()).collect();
    let sample_j: Vec<&str> = rows.iter().map(|r| sample_ids[r.1].as_str()).collect();
    let ci: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
    let cj: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
    let cv: Vec<f64> = rows.iter().map(|r| r.2).collect();

    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(sample_i)),
        Arc::new(StringArray::from(sample_j)),
        Arc::new(UInt32Array::from(ci)),
        Arc::new(UInt32Array::from(cj)),
        Arc::new(Float64Array::from(cv)),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| GrmError::ComputationError(format!("dense band record batch: {e}")))
}

/// Write one dense GRM band to
/// `<output>/grm/sample_set_id=<id>/grm_part=<P>/band-<offset>.parquet`.
///
/// One `storage.write_file` per band (works for `gs://`/`s3://` via the storage
/// trait). Bands within a part write distinct files (keyed by the band's global
/// row offset), so a part accumulates its rows incrementally across many small
/// parquet files rather than buffering the whole part in memory. Returns the
/// cells written.
pub fn write_dense_band_parquet(
    band: &DenseGrmBand,
    sample_ids: &[String],
    cutoff: Option<f64>,
    prepared: &PreparedTableWrite,
    storage: &dyn StorageBackend,
) -> Result<usize, GrmError> {
    let batch = dense_band_record_batch(band, sample_ids, cutoff)?;
    // Row offset, not a counter: the name is a function of the band's position,
    // so re-running a part rewrites the same file rather than accumulating.
    let file_name = format!("band-{:012}.parquet", band.row_offset);
    prepared
        .write_named(
            storage,
            &file_name,
            std::slice::from_ref(&batch),
            &grm_write_options(),
        )
        .map(written_rows)
        .map_err(|e| GrmError::Io(e.to_string()))
}

fn written_rows(outcome: WriteOutcome) -> usize {
    match outcome {
        WriteOutcome::Written { rows, .. } => rows,
        WriteOutcome::Skipped => 0,
    }
}

/// Rows of a sparse GRM in lower-triangle order (`i >= j`), diagonal included,
/// sorted by `(i, j)` — the shared iteration order for the text/binary writers.
fn sparse_rows_lower_triangle(result: &SparseGrmResult) -> Vec<(usize, usize, f32)> {
    let mut rows: Vec<(usize, usize, f32)> = Vec::with_capacity(result.nnz());
    for (i, &d) in result.diagonal.iter().enumerate() {
        rows.push((i, i, d as f32));
    }
    for e in &result.entries {
        rows.push((e.i, e.j, e.value as f32));
    }
    rows.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    rows
}

/// Render GCTA `.grm.sp` bytes from explicit lower-triangle cells
/// `(i, j, value)` (`j <= i`, diagonal included), already sorted by `(i, j)`.
/// 0-based global indices, `float32`, 8 significant digits — byte-identical to
/// [`gcta_sp_bytes`] for the same cell set. Used by the scatter gather step,
/// which unions `grm_part=*` parquet parts into one flat file.
pub fn gcta_sp_from_cells_bytes(cells: &[(usize, usize, f64)]) -> Vec<u8> {
    let mut out = String::new();
    for &(i, j, v) in cells {
        let v = v as f32;
        out.push_str(&format!("{i}\t{j}\t{:.8}\n", v));
    }
    out.into_bytes()
}

/// Render SAIGE MatrixMarket `.mtx` bytes from explicit lower-triangle cells
/// `(i, j, value)` (sorted, diagonal included) and the sample count `n`.
/// 1-based, symmetric lower triangle, `float32` — byte-identical to
/// [`saige_mtx_bytes`] for the same cell set.
pub fn saige_mtx_from_cells_bytes(cells: &[(usize, usize, f64)], n: usize) -> Vec<u8> {
    let mut out = String::new();
    out.push_str("%%MatrixMarket matrix coordinate real symmetric\n");
    out.push_str(&format!("{n} {n} {}\n", cells.len()));
    for &(i, j, v) in cells {
        let v = v as f32;
        // 1-based indices.
        out.push_str(&format!("{} {} {}\n", i + 1, j + 1, v));
    }
    out.into_bytes()
}

/// Render the SAIGE MatrixMarket `.mtx` bytes (1-based, symmetric lower
/// triangle, `float32` values).
pub fn saige_mtx_bytes(result: &SparseGrmResult) -> Vec<u8> {
    let rows = sparse_rows_lower_triangle(result);
    let n = result.n_samples();
    let mut out = String::new();
    out.push_str("%%MatrixMarket matrix coordinate real symmetric\n");
    out.push_str(&format!("{n} {n} {}\n", rows.len()));
    for (i, j, v) in rows {
        // 1-based indices.
        out.push_str(&format!("{} {} {}\n", i + 1, j + 1, v));
    }
    out.into_bytes()
}

/// Render the SAIGE `.sampleIDs.txt` bytes (one IID per line, matrix order).
pub fn saige_sample_ids_bytes(result: &SparseGrmResult) -> Vec<u8> {
    saige_ids_bytes(&result.sample_ids)
}

/// Render the SAIGE `.sampleIDs.txt` bytes for an ordered sample-id list.
fn saige_ids_bytes(sample_ids: &[String]) -> Vec<u8> {
    let mut out = String::new();
    for id in sample_ids {
        out.push_str(id);
        out.push('\n');
    }
    out.into_bytes()
}

/// Write the SAIGE MatrixMarket fileset under `<output>/grm/`, replacing both
/// members. The caller has already checked the fileset against the write mode.
pub fn write_saige_mtx(
    result: &SparseGrmResult,
    output_path: &str,
    sample_set_id: &str,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    write_saige_fileset(
        storage,
        output_path,
        sample_set_id,
        saige_mtx_bytes(result),
        saige_sample_ids_bytes(result),
    )
}

/// [`write_saige_mtx`] for gathered cells and the source dataset's id list.
pub(crate) fn write_saige_mtx_cells(
    cells: &[(usize, usize, f64)],
    sample_ids: &[String],
    output_path: &str,
    sample_set_id: &str,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    write_saige_fileset(
        storage,
        output_path,
        sample_set_id,
        saige_mtx_from_cells_bytes(cells, sample_ids.len()),
        saige_ids_bytes(sample_ids),
    )
}

fn write_saige_fileset(
    storage: &dyn StorageBackend,
    output_path: &str,
    sample_set_id: &str,
    mtx: Vec<u8>,
    ids: Vec<u8>,
) -> Result<(), GrmError> {
    let mtx_path = write_flat_files(
        storage,
        output_path,
        sample_set_id,
        vec![(SAIGE_MTX, mtx), (SAIGE_SAMPLE_IDS, ids)],
    )?;
    log::info!("Wrote SAIGE sparse GRM: {mtx_path}");
    Ok(())
}

/// Render the GCTA `.grm.sp` bytes (0-based lower triangle incl. diagonal,
/// `float32` values, ~8 significant digits).
pub fn gcta_sp_bytes(result: &SparseGrmResult) -> Vec<u8> {
    let rows = sparse_rows_lower_triangle(result);
    let mut out = String::new();
    for (i, j, v) in rows {
        // digits10 for f32 is 6; GCTA uses digits10+2 = 8 significant digits.
        out.push_str(&format!("{i}\t{j}\t{:.8}\n", v));
    }
    out.into_bytes()
}

/// Render a GCTA `.grm.id` file (`FID\tIID\n` per row, matrix order). Without a
/// separate family id, FID is set equal to IID.
pub fn gcta_id_bytes(sample_ids: &[String]) -> Vec<u8> {
    let mut out = String::new();
    for id in sample_ids {
        out.push_str(&format!("{id}\t{id}\n"));
    }
    out.into_bytes()
}

/// Write the GCTA sparse text fileset under `<output>/grm/`, replacing both
/// members. The caller has already checked the fileset against the write mode.
pub fn write_gcta_sp(
    result: &SparseGrmResult,
    output_path: &str,
    sample_set_id: &str,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    write_gcta_sp_fileset(
        storage,
        output_path,
        sample_set_id,
        gcta_sp_bytes(result),
        gcta_id_bytes(&result.sample_ids),
    )
}

/// [`write_gcta_sp`] for gathered cells and the source dataset's id list.
pub(crate) fn write_gcta_sp_cells(
    cells: &[(usize, usize, f64)],
    sample_ids: &[String],
    output_path: &str,
    sample_set_id: &str,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    write_gcta_sp_fileset(
        storage,
        output_path,
        sample_set_id,
        gcta_sp_from_cells_bytes(cells),
        gcta_id_bytes(sample_ids),
    )
}

fn write_gcta_sp_fileset(
    storage: &dyn StorageBackend,
    output_path: &str,
    sample_set_id: &str,
    sp: Vec<u8>,
    id: Vec<u8>,
) -> Result<(), GrmError> {
    let sp_path = write_flat_files(
        storage,
        output_path,
        sample_set_id,
        vec![(GCTA_SP, sp), (GCTA_ID, id)],
    )?;
    log::info!("Wrote GCTA sparse GRM: {sp_path}");
    Ok(())
}

/// Render the GCTA dense `.grm.bin` bytes for one row band: `float32`,
/// little-endian, lower triangle incl. diagonal, row-major, for the global rows
/// `[band.row_offset, band.row_offset + band.rows())`, columns `0..=i`.
///
/// Concatenating the band bytes of every part in ascending part order (which is
/// ascending row order, since `plan_bands` gives each part a contiguous
/// ascending row range) reproduces [`gcta_bin_bytes`] of the whole matrix
/// byte-for-byte — this is the GCTA `--make-grm-part` + `cat` invariant.
pub fn gcta_bin_band_bytes(band: &DenseGrmBand) -> Vec<u8> {
    let n_rows = band.rows();
    // Rows [row_offset, row_offset + n_rows): row i contributes i+1 f32 cells.
    let mut out: Vec<u8> = Vec::new();
    for local_i in 0..n_rows {
        let i = band.row_offset + local_i;
        for j in 0..=i {
            let v = band.values[[local_i, j]] as f32;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Render the GCTA `.grm.N.bin` bytes for one row band: same layout as
/// [`gcta_bin_band_bytes`], storing the per-pair non-missing marker count as
/// `float32`. alg-0 mean-imputes, so co-observed counts are not tracked and this
/// is the constant `m_markers` for every pair (matching [`gcta_n_bin_bytes`]).
pub fn gcta_n_bin_band_bytes(band: &DenseGrmBand) -> Vec<u8> {
    let n_rows = band.rows();
    let m = band.m_markers as f32;
    let mut out: Vec<u8> = Vec::new();
    for local_i in 0..n_rows {
        let i = band.row_offset + local_i;
        for _j in 0..=i {
            out.extend_from_slice(&m.to_le_bytes());
        }
    }
    out
}

/// Render the GCTA `.grm.sp` text bytes for one row band: 0-based **global**
/// `i \t j \t value` lines (`j <= i`), keeping the diagonal always and strict
/// off-diagonals iff `value >= cutoff` (mirroring [`dense_band_record_batch`]).
/// `cutoff = None` keeps every off-diagonal (dense, no thresholding).
///
/// Because indices are global and parts own disjoint ascending row bands,
/// concatenating parts in ascending part order yields the whole-matrix `.grm.sp`
/// (row-sorted), the GCTA `--make-grm-part --sparse-cutoff` + `cat` invariant.
pub fn gcta_sp_band_bytes(band: &DenseGrmBand, cutoff: Option<f64>) -> Vec<u8> {
    let n_rows = band.rows();
    let mut out = String::new();
    for local_i in 0..n_rows {
        let i = band.row_offset + local_i;
        for j in 0..=i {
            let v = band.values[[local_i, j]] as f32;
            let keep = if i == j {
                true
            } else {
                match cutoff {
                    Some(c) => (v as f64) >= c,
                    None => true,
                }
            };
            if keep {
                // digits10 for f32 is 6; GCTA uses digits10+2 = 8 significant digits.
                out.push_str(&format!("{i}\t{j}\t{:.8}\n", v));
            }
        }
    }
    out.into_bytes()
}

/// Render a GCTA `.grm.id` file for a contiguous row range `[start, end)`
/// (`FID\tIID\n` per row, matrix order). Concatenating each part's band id bytes
/// in ascending part order reproduces the full [`gcta_id_bytes`] id list.
pub fn gcta_id_band_bytes(sample_ids: &[String], start: usize, end: usize) -> Vec<u8> {
    let mut out = String::new();
    for id in &sample_ids[start..end] {
        out.push_str(&format!("{id}\t{id}\n"));
    }
    out.into_bytes()
}

/// Render the GCTA dense `.grm.bin` bytes: `float32`, little-endian, lower
/// triangle incl. diagonal, row-major (`n(n+1)/2` elements, `(i,j<=i)` at
/// `i(i+1)/2+j`).
pub fn gcta_bin_bytes(dense: &DenseGrmResult) -> Vec<u8> {
    let n = dense.gram.nrows();
    let mut out: Vec<u8> = Vec::with_capacity(4 * n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            let v = dense.gram[[i, j]] as f32;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Render the GCTA dense `.grm.N.bin` bytes: same layout as `.grm.bin`, storing
/// the per-pair non-missing marker count as `float32`. For alg-0 mean-impute we
/// do not track co-observed counts, so this is the constant `M` for every pair.
pub fn gcta_n_bin_bytes(dense: &DenseGrmResult) -> Vec<u8> {
    let n = dense.gram.nrows();
    let m = dense.m_markers as f32;
    let mut out: Vec<u8> = Vec::with_capacity(4 * n * (n + 1) / 2);
    for i in 0..n {
        for _j in 0..=i {
            out.extend_from_slice(&m.to_le_bytes());
        }
    }
    out
}

/// Write the GCTA dense binary triplet under `<output>/grm/`, replacing all
/// three members. The caller has already checked the fileset against the
/// write mode.
pub fn write_gcta_bin(
    dense: &DenseGrmResult,
    output_path: &str,
    sample_set_id: &str,
    storage: &dyn StorageBackend,
) -> Result<(), GrmError> {
    let bin_path = write_flat_files(
        storage,
        output_path,
        sample_set_id,
        vec![
            (GCTA_BIN, gcta_bin_bytes(dense)),
            (GCTA_N_BIN, gcta_n_bin_bytes(dense)),
            (GCTA_ID, gcta_id_bytes(&dense.sample_ids)),
        ],
    )?;
    log::info!("Wrote GCTA dense GRM: {bin_path}");
    Ok(())
}

/// GCTA-style zero-padded part suffix `part_<K>_<0..P>` matching GCTA's
/// `--make-grm-part` filename convention (`GRM.cpp` pads `P` to the width of
/// `K`). Example: `K=100, P=3` → `part_100_003`.
pub fn gcta_part_suffix(part: usize, num_parts: usize) -> String {
    let k = num_parts.to_string();
    let p = part.to_string();
    let pad = k.len().saturating_sub(p.len());
    format!("part_{}_{}{}", k, "0".repeat(pad), p)
}

/// Accumulated per-part GCTA byte buffers for one scatter part. Each buffer is
/// the ascending-row concatenation of this part's bands; `None` means the
/// corresponding format was not requested. `n_bin` is present exactly when
/// `bin` is (dense binary triplet).
#[derive(Debug, Default)]
pub struct GctaPartBytes {
    pub bin: Option<Vec<u8>>,
    pub n_bin: Option<Vec<u8>>,
    pub sp: Option<Vec<u8>>,
    pub id: Vec<u8>,
}

/// The flat files of one GCTA scatter part, named by GCTA's
/// `--make-grm-part` convention `<id>.part_<K>_<zeropad P>.grm.{bin,N.bin,sp,id}`
/// under `<output>/grm/`, for the requested formats only.
///
/// Flat filenames (not Hive `grm_part=` directories) so downstream GCTA/fastGWA
/// consumers can `cat <id>.part_<K>_*.grm.{bin,sp,id}` to reassemble the whole
/// GRM (the parts are globally-indexed, disjoint, ascending row bands). The
/// files are one unit: the write mode is applied to all of them before the
/// part is computed, and [`Self::write`] replaces every one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GctaPartFiles {
    dir: String,
    stem: String,
    bin: bool,
    sp: bool,
}

impl GctaPartFiles {
    pub(crate) fn new(
        storage: &dyn StorageBackend,
        output_path: &str,
        sample_set_id: &str,
        (part, num_parts): (usize, usize),
        bin: bool,
        sp: bool,
    ) -> Self {
        Self {
            dir: flat_dir(storage, output_path),
            stem: format!("{sample_set_id}.{}", gcta_part_suffix(part, num_parts)),
            bin,
            sp,
        }
    }

    /// Every member path, in write order.
    pub(crate) fn members(&self, storage: &dyn StorageBackend) -> Vec<String> {
        self.suffixes()
            .map(|suffix| self.member(storage, suffix))
            .collect()
    }

    /// Empty buffers for exactly the members this part writes.
    pub(crate) fn empty_bytes(&self) -> GctaPartBytes {
        GctaPartBytes {
            bin: self.bin.then(Vec::new),
            n_bin: self.bin.then(Vec::new),
            sp: self.sp.then(Vec::new),
            id: Vec::new(),
        }
    }

    /// Why the existing members, all present, cannot be one finished write,
    /// or `None` when they can.
    ///
    /// `.grm.bin` and `.grm.N.bin` hold the same lower-triangle layout, so
    /// their lengths must agree and equal `4·(r·s + r(r+1)/2)` bytes for the
    /// `r` rows `.grm.id` lists, starting at some global row `s`. The row
    /// start depends on the sample count, which is not known before the input
    /// opens, so any whole `s ≥ 0` is accepted: a length off by a multiple of
    /// `r` cells still fits, which is why the two binary lengths must also
    /// agree. `.grm.sp` has no fixed size.
    /// Two size probes and one `.grm.id` read; nothing for an sp-only part.
    pub(crate) fn inconsistency(
        &self,
        storage: &dyn StorageBackend,
    ) -> Result<Option<String>, GrmError> {
        if !self.bin {
            return Ok(None);
        }
        let bin = self.member(storage, GCTA_BIN);
        let n_bin = self.member(storage, GCTA_N_BIN);
        let (bin_len, n_bin_len) = (size(storage, &bin)?, size(storage, &n_bin)?);
        if bin_len != n_bin_len {
            return Ok(Some(format!(
                "{bin} holds {bin_len} bytes but {n_bin} holds {n_bin_len}"
            )));
        }
        let id = self.member(storage, GCTA_ID);
        let rows = storage
            .read_file(&id)
            .map_err(|e| GrmError::Io(format!("read {id}: {e}")))?
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count() as u64;
        if !is_triangle_band(bin_len, rows) {
            return Ok(Some(format!(
                "{bin} holds {bin_len} bytes, which is not the lower triangle of the {rows} \
                 row(s) {id} lists"
            )));
        }
        Ok(None)
    }

    /// Write every member from `bytes`, replacing what is there. One
    /// `storage.write_file` per member (S3/GCS-safe).
    ///
    /// An existing `.grm.id`, the member written last, is removed first, so a
    /// rewrite cut short leaves a part that skip reads as unfinished rather
    /// than new files beside old companions.
    pub(crate) fn write(
        &self,
        bytes: GctaPartBytes,
        storage: &dyn StorageBackend,
    ) -> Result<(), GrmError> {
        let id = self.member(storage, GCTA_ID);
        let id_exists = storage
            .file_exists(&id)
            .map_err(|e| GrmError::Io(format!("stat {id}: {e}")))?;
        if id_exists {
            storage
                .remove_file(&id)
                .map_err(|e| GrmError::Io(format!("remove {id}: {e}")))?;
        }
        let files: Vec<(&str, Vec<u8>)> = [
            (GCTA_BIN, bytes.bin),
            (GCTA_N_BIN, bytes.n_bin),
            (GCTA_SP, bytes.sp),
            (GCTA_ID, Some(bytes.id)),
        ]
        .into_iter()
        .filter_map(|(suffix, data)| data.map(|data| (suffix, data)))
        .collect();
        storage
            .create_dir_all(&self.dir)
            .map_err(|e| GrmError::Io(format!("create {}: {e}", self.dir)))?;
        for (suffix, data) in files {
            let path = self.member(storage, suffix);
            storage
                .write_file(&path, data)
                .map_err(|e| GrmError::Io(format!("write {path}: {e}")))?;
        }
        log::info!(
            "Wrote GCTA part flat files: {}",
            storage.join_path(&self.dir, &format!("{}.grm.*", self.stem))
        );
        Ok(())
    }

    fn member(&self, storage: &dyn StorageBackend, suffix: &str) -> String {
        storage.join_path(&self.dir, &format!("{}{suffix}", self.stem))
    }

    fn suffixes(&self) -> impl Iterator<Item = &'static str> {
        let bin: &[&str] = if self.bin {
            &[GCTA_BIN, GCTA_N_BIN]
        } else {
            &[]
        };
        let sp: &[&str] = if self.sp { &[GCTA_SP] } else { &[] };
        bin.iter().chain(sp).chain(&[GCTA_ID]).copied()
    }
}

fn size(storage: &dyn StorageBackend, path: &str) -> Result<u64, GrmError> {
    storage
        .file_size(path)
        .map_err(|e| GrmError::Io(format!("stat {path}: {e}")))
}

/// Whether `bytes` is the `float32` lower triangle of `rows` contiguous rows
/// starting at some global row `s ≥ 0`: `4·(rows·s + rows(rows+1)/2)`.
fn is_triangle_band(bytes: u64, rows: u64) -> bool {
    if bytes % 4 != 0 {
        return false;
    }
    let cells = bytes / 4;
    if rows == 0 {
        return cells == 0;
    }
    let own = rows * (rows + 1) / 2;
    cells >= own && (cells - own) % rows == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grm::entities::SparseGrmEntry;

    fn sample_sparse() -> SparseGrmResult {
        SparseGrmResult {
            entries: vec![
                SparseGrmEntry {
                    i: 1,
                    j: 0,
                    value: 0.30,
                },
                SparseGrmEntry {
                    i: 2,
                    j: 1,
                    value: 0.125,
                },
            ],
            diagonal: vec![0.98, 1.01, 0.99],
            sample_ids: vec!["a".into(), "b".into(), "c".into()],
            m_markers: 100,
            cutoff: 0.05,
        }
    }

    #[test]
    fn parquet_record_batch_matches_schema_and_counts() {
        let r = sample_sparse();
        let batch = sparse_grm_record_batch(&r).unwrap();
        assert_eq!(batch.schema(), make_grm_sparse_schema());
        // 3 diagonal + 2 off-diagonal.
        assert_eq!(batch.num_rows(), 5);
        // sample_i, sample_j, i, j, value (sample_set_id lives in the path only).
        assert_eq!(batch.num_columns(), 5);
    }

    #[test]
    fn saige_mtx_is_one_based_symmetric_lower_triangle() {
        let r = sample_sparse();
        let text = String::from_utf8(saige_mtx_bytes(&r)).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            "%%MatrixMarket matrix coordinate real symmetric"
        );
        // size line: 3 3 nnz(=5)
        assert_eq!(lines.next().unwrap(), "3 3 5");
        // Entries are 1-based and lower triangle (row >= col). First data line
        // is the (0,0) diagonal → "1 1 ...".
        let first = lines.next().unwrap();
        assert!(first.starts_with("1 1 "), "got: {first}");
        for line in text.lines().skip(2) {
            let mut it = line.split_whitespace();
            let row: usize = it.next().unwrap().parse().unwrap();
            let col: usize = it.next().unwrap().parse().unwrap();
            assert!(row >= 1 && col >= 1, "1-based");
            assert!(row >= col, "lower triangle: {line}");
        }
    }

    #[test]
    fn gcta_sp_is_zero_based_lower_triangle() {
        let r = sample_sparse();
        let text = String::from_utf8(gcta_sp_bytes(&r)).unwrap();
        // First line is (0,0) diagonal, 0-based.
        let first = text.lines().next().unwrap();
        assert!(first.starts_with("0\t0\t"), "got: {first}");
        for line in text.lines() {
            let mut it = line.split('\t');
            let i: usize = it.next().unwrap().parse().unwrap();
            let j: usize = it.next().unwrap().parse().unwrap();
            assert!(i >= j, "lower triangle: {line}");
        }
    }

    #[test]
    fn gcta_bin_has_lower_triangle_row_major_float32_layout() {
        let mut gram = ndarray::Array2::<f64>::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                gram[[i, j]] = (i * 3 + j) as f64;
            }
        }
        let dense = DenseGrmResult {
            gram,
            sample_ids: vec!["a".into(), "b".into(), "c".into()],
            m_markers: 50,
        };
        let bytes = gcta_bin_bytes(&dense);
        // n(n+1)/2 = 6 float32 = 24 bytes.
        assert_eq!(bytes.len(), 24);
        // Element (i,j<=i) at index i(i+1)/2 + j. Decode and check (2,1) = 7.0.
        let idx = 2 * 3 / 2 + 1; // = 4
        let off = idx * 4;
        let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        assert_eq!(v, 7.0);

        // N file: same length, all == m_markers.
        let n_bytes = gcta_n_bin_bytes(&dense);
        assert_eq!(n_bytes.len(), 24);
        let n0 = f32::from_le_bytes([n_bytes[0], n_bytes[1], n_bytes[2], n_bytes[3]]);
        assert_eq!(n0, 50.0);
    }

    #[test]
    fn gcta_id_is_fid_tab_iid() {
        let bytes = gcta_id_bytes(&["a".into(), "b".into()]);
        assert_eq!(String::from_utf8(bytes).unwrap(), "a\ta\nb\tb\n");
    }

    /// Regression: the written sparse-GRM parquet file must not carry an
    /// in-file `sample_set_id` column (it lives only in the Hive partition
    /// path), so a naive Hive-partitioned read merges cleanly.
    #[test]
    fn sparse_parquet_physical_schema_drops_sample_set_id() {
        use empiroar_storage::InMemoryStorageBackend;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let storage = InMemoryStorageBackend::new();
        let r = sample_sparse();
        write_sparse_parquet(&r, "/out", "EUR", WriteMode::Overwrite, &storage).unwrap();

        let file = storage.join_path("/out/grm/sample_set_id=EUR", "part-00000000.parquet");
        let bytes = storage.read_file(&file).unwrap();
        let schema = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .unwrap()
            .schema()
            .clone();
        assert!(
            schema.field_with_name("sample_set_id").is_err(),
            "sample_set_id must not be an in-file column; schema: {schema:?}"
        );
        // The physical schema is exactly the partition-column-free schema.
        assert_eq!(schema.as_ref(), make_grm_sparse_schema().as_ref());
    }

    /// An `append-skip-existing` re-run must decide to skip *before* the triplet
    /// batch is materialized: that batch sorts and copies `nnz` rows plus two
    /// `nnz`-length string arrays, which for a real sparse GRM is gigabytes of
    /// work thrown away.
    ///
    /// The poison result below references a sample index past the end of
    /// `sample_ids`, so materializing it panics. The test can only pass if the
    /// writer returns without building it.
    #[test]
    fn skipped_partition_never_materializes_the_triplet_batch() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        write_sparse_parquet(
            &sample_sparse(),
            "/out",
            "EUR",
            WriteMode::Overwrite,
            &storage,
        )
        .unwrap();
        let file = storage.join_path("/out/grm/sample_set_id=EUR", "part-00000000.parquet");
        let before = storage.read_file(&file).unwrap();

        let poison = SparseGrmResult {
            entries: vec![SparseGrmEntry {
                i: 9,
                j: 0,
                value: 0.30,
            }],
            diagonal: vec![0.98],
            sample_ids: vec!["a".into()],
            m_markers: 100,
            cutoff: 0.05,
        };
        write_sparse_parquet(
            &poison,
            "/out",
            "EUR",
            WriteMode::AppendSkipExisting,
            &storage,
        )
        .expect("skip-existing must return before reading the result");

        assert_eq!(
            storage.read_file(&file).unwrap(),
            before,
            "the existing partition is untouched"
        );
    }

    /// A `sample_set_id` that would corrupt the Hive partition layout is
    /// rejected by the writer before any file is created.
    #[test]
    fn write_sparse_parquet_rejects_bad_sample_set_id() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        let r = sample_sparse();
        let err = write_sparse_parquet(&r, "/out", "bad/id", WriteMode::Overwrite, &storage)
            .expect_err("sample_set_id with '/' must be rejected");
        assert!(
            matches!(err, GrmError::InvalidInput(_)),
            "expected InvalidInput, got: {err:?}"
        );
    }

    /// Build a whole-matrix `DenseGrmResult` with distinct per-cell values so
    /// the band/whole byte comparisons below are sensitive to any layout drift.
    fn sample_dense(n: usize) -> DenseGrmResult {
        let mut gram = ndarray::Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                // Symmetric; the writers only touch the lower triangle.
                let v = (i * n + j) as f64 * 0.01;
                gram[[i, j]] = v;
                gram[[j, i]] = v;
            }
        }
        DenseGrmResult {
            gram,
            sample_ids: (0..n).map(|i| format!("s{i}")).collect(),
            m_markers: 42,
        }
    }

    /// Slice a whole-matrix `DenseGrmResult` into a `DenseGrmBand` covering rows
    /// `[start, end)` against all `n` columns (mirrors what `build_dense_grm_band`
    /// produces, without the streaming I/O).
    fn band_of(dense: &DenseGrmResult, start: usize, end: usize) -> DenseGrmBand {
        let n = dense.gram.ncols();
        let mut values = ndarray::Array2::<f64>::zeros((end - start, n));
        for (local_i, i) in (start..end).enumerate() {
            for j in 0..n {
                values[[local_i, j]] = dense.gram[[i, j]];
            }
        }
        DenseGrmBand {
            values,
            row_offset: start,
            m_markers: dense.m_markers,
        }
    }

    /// Partition [0, n) into contiguous ascending bands (as plan_bands does),
    /// so concatenating band bytes in order must equal the whole-matrix bytes.
    fn row_bands(n: usize, band_rows: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut s = 0;
        while s < n {
            let e = (s + band_rows).min(n);
            out.push((s, e));
            s = e;
        }
        out
    }

    /// Passing no writer properties gives parquet-rs' defaults: **uncompressed**.
    /// Measured at 32% wasted bytes on
    /// realistic band data, on the scale-out path used for the largest GRMs.
    /// Pin the codec, since a size assertion would be brittle.
    #[test]
    fn tiled_band_files_are_zstd_compressed_not_uncompressed() {
        use empiroar_storage::InMemoryStorageBackend;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::basic::Compression;

        let storage = InMemoryStorageBackend::new();
        let dense = sample_dense(6);
        let sample_ids: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
        let slot = prepare_grm_part_table("/out", "EUR", 1, WriteMode::Overwrite, &storage)
            .unwrap()
            .expect("Overwrite hands back a slot");
        write_dense_band_parquet(&band_of(&dense, 0, 6), &sample_ids, None, &slot, &storage)
            .unwrap();

        let bytes = storage
            .read_file("/out/grm/sample_set_id=EUR/grm_part=1/band-000000000000.parquet")
            .unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).unwrap();
        let row_group = reader.metadata().row_group(0);
        for i in 0..row_group.num_columns() {
            let column = row_group.column(i);
            assert!(
                matches!(column.compression(), Compression::ZSTD(_)),
                "column '{}' is {:?}, not ZSTD",
                column.column_path(),
                column.compression()
            );
        }
    }

    /// One prepared slot, many band files, all surviving in the one
    /// `grm_part=` directory. Preparing per band instead would let `Overwrite`
    /// delete the bands already written.
    #[test]
    fn every_band_of_a_part_lands_in_the_same_partition_directory() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        let n = 9;
        let dense = sample_dense(n);
        let sample_ids: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let slot = prepare_grm_part_table("/out", "EUR", 2, WriteMode::Overwrite, &storage)
            .unwrap()
            .expect("Overwrite hands back a slot");

        let bands = row_bands(n, 4);
        for (start, end) in &bands {
            write_dense_band_parquet(
                &band_of(&dense, *start, *end),
                &sample_ids,
                None,
                &slot,
                &storage,
            )
            .unwrap();
        }

        let mut written: Vec<String> = storage
            .snapshot()
            .into_iter()
            .map(|(path, _)| path)
            .filter(|p| p.ends_with(".parquet"))
            .collect();
        written.sort();
        assert_eq!(
            written,
            vec![
                "/out/grm/sample_set_id=EUR/grm_part=2/band-000000000000.parquet".to_string(),
                "/out/grm/sample_set_id=EUR/grm_part=2/band-000000000004.parquet".to_string(),
                "/out/grm/sample_set_id=EUR/grm_part=2/band-000000000008.parquet".to_string(),
            ],
            "one file per band, named by row offset, all in the part directory"
        );
        assert_eq!(written.len(), bands.len());
    }

    /// `append-skip-existing` must decline a populated part before any band is
    /// computed, and leave what is there untouched.
    #[test]
    fn skip_existing_declines_a_populated_part() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        let dense = sample_dense(4);
        let sample_ids: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let slot = prepare_grm_part_table("/out", "EUR", 1, WriteMode::Overwrite, &storage)
            .unwrap()
            .unwrap();
        write_dense_band_parquet(&band_of(&dense, 0, 4), &sample_ids, None, &slot, &storage)
            .unwrap();
        let before = storage.snapshot();

        assert!(
            prepare_grm_part_table("/out", "EUR", 1, WriteMode::AppendSkipExisting, &storage)
                .unwrap()
                .is_none(),
            "a populated part must not hand back a write slot"
        );
        assert_eq!(storage.snapshot(), before, "existing part untouched");
    }

    /// A `sample_set_id` that would corrupt the Hive layout is rejected by the
    /// shared partition-value encoder, before any directory is created.
    #[test]
    fn prepare_grm_part_table_rejects_a_bad_sample_set_id() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        let err = prepare_grm_part_table("/out", "a=b", 1, WriteMode::Overwrite, &storage)
            .expect_err("'a=b' must be rejected");
        assert!(
            matches!(err, GrmError::InvalidInput(_)),
            "caller's fault, not IO: {err:?}"
        );
        assert!(storage.snapshot().is_empty(), "nothing was created");
    }

    #[test]
    fn gcta_bin_band_concatenation_equals_whole_matrix() {
        let n = 9;
        let dense = sample_dense(n);
        let whole = gcta_bin_bytes(&dense);
        for &band_rows in &[1usize, 2, 3, 4, n, n + 3] {
            let mut cat: Vec<u8> = Vec::new();
            for (s, e) in row_bands(n, band_rows) {
                cat.extend_from_slice(&gcta_bin_band_bytes(&band_of(&dense, s, e)));
            }
            assert_eq!(cat, whole, "band_rows={band_rows}: .grm.bin cat != whole");
        }
    }

    #[test]
    fn gcta_n_bin_band_concatenation_equals_whole_matrix() {
        let n = 7;
        let dense = sample_dense(n);
        let whole = gcta_n_bin_bytes(&dense);
        for &band_rows in &[1usize, 2, 5, n] {
            let mut cat: Vec<u8> = Vec::new();
            for (s, e) in row_bands(n, band_rows) {
                cat.extend_from_slice(&gcta_n_bin_band_bytes(&band_of(&dense, s, e)));
            }
            assert_eq!(cat, whole, "band_rows={band_rows}: .grm.N.bin cat != whole");
        }
    }

    #[test]
    fn gcta_sp_band_concatenation_equals_whole_sparse() {
        // Whole-matrix .grm.sp from a thresholded SparseGrmResult vs the dense
        // band writer with the same cutoff must agree cell-for-cell. Build a
        // SparseGrmResult by thresholding the dense matrix so the two paths are
        // comparable (both 0-based global i>=j, 8-sig-digit f32).
        let n = 6;
        let cutoff = 0.30;
        let dense = sample_dense(n);
        // Dense band writer output (cat across bands).
        let mut band_cat: Vec<u8> = Vec::new();
        for (s, e) in row_bands(n, 2) {
            band_cat.extend_from_slice(&gcta_sp_band_bytes(&band_of(&dense, s, e), Some(cutoff)));
        }
        // Reference: iterate the whole lower triangle with the same keep-rule.
        let mut want = String::new();
        for i in 0..n {
            for j in 0..=i {
                let v = dense.gram[[i, j]] as f32;
                let keep = i == j || (v as f64) >= cutoff;
                if keep {
                    want.push_str(&format!("{i}\t{j}\t{:.8}\n", v));
                }
            }
        }
        assert_eq!(String::from_utf8(band_cat).unwrap(), want);
    }

    #[test]
    fn gcta_id_band_concatenation_equals_whole_id() {
        let n = 8;
        let dense = sample_dense(n);
        let whole = gcta_id_bytes(&dense.sample_ids);
        for &band_rows in &[1usize, 3, n] {
            let mut cat: Vec<u8> = Vec::new();
            for (s, e) in row_bands(n, band_rows) {
                cat.extend_from_slice(&gcta_id_band_bytes(&dense.sample_ids, s, e));
            }
            assert_eq!(cat, whole, "band_rows={band_rows}: .grm.id cat != whole");
        }
    }

    #[test]
    fn gcta_part_suffix_zero_pads_to_k_width() {
        assert_eq!(gcta_part_suffix(3, 3), "part_3_3");
        assert_eq!(gcta_part_suffix(3, 100), "part_100_003");
        assert_eq!(gcta_part_suffix(12, 100), "part_100_012");
        assert_eq!(gcta_part_suffix(100, 100), "part_100_100");
        assert_eq!(gcta_part_suffix(1, 1), "part_1_1");
    }

    #[test]
    fn gcta_part_files_write_exactly_the_requested_members_under_gcta_names() {
        use empiroar_storage::InMemoryStorageBackend;
        let storage = InMemoryStorageBackend::new();
        let files = GctaPartFiles::new(&storage, "/out", "EUR", (2, 4), true, false);
        let mut bytes = files.empty_bytes();
        bytes.bin.as_mut().unwrap().extend([1, 2, 3, 4]);
        bytes.n_bin.as_mut().unwrap().extend([5, 6, 7, 8]);
        bytes.id.extend(b"s0\ts0\n");
        assert!(bytes.sp.is_none(), "sp was not requested");

        files.write(bytes, &storage).unwrap();

        let mut written: Vec<String> = storage.snapshot().into_iter().map(|(p, _)| p).collect();
        written.sort();
        let mut members = files.members(&storage);
        members.sort();
        assert_eq!(written, members);
        assert_eq!(
            files.members(&storage),
            vec![
                "/out/grm/EUR.part_4_2.grm.bin".to_string(),
                "/out/grm/EUR.part_4_2.grm.N.bin".to_string(),
                "/out/grm/EUR.part_4_2.grm.id".to_string(),
            ]
        );
    }

    #[test]
    fn flat_members_name_every_file_the_whole_result_writers_write() {
        use empiroar_storage::InMemoryStorageBackend;
        let r = sample_sparse();
        let dense = sample_dense(3);
        let cases: [(GrmOutputFormat, Box<dyn Fn(&InMemoryStorageBackend)>); 3] = [
            (
                GrmOutputFormat::SaigeMtx,
                Box::new(|s| write_saige_mtx(&r, "/out", "EUR", s).unwrap()),
            ),
            (
                GrmOutputFormat::GctaSp,
                Box::new(|s| write_gcta_sp(&r, "/out", "EUR", s).unwrap()),
            ),
            (
                GrmOutputFormat::GctaBin,
                Box::new(|s| write_gcta_bin(&dense, "/out", "EUR", s).unwrap()),
            ),
        ];
        for (format, write) in cases {
            let storage = InMemoryStorageBackend::new();
            write(&storage);
            let mut written: Vec<String> = storage.snapshot().into_iter().map(|(p, _)| p).collect();
            written.sort();
            let mut members = flat_members(&storage, "/out", "EUR", format);
            members.sort();
            assert_eq!(written, members, "{format}");
        }
    }

    #[test]
    fn an_empty_sparse_part_still_writes_a_zero_row_file() {
        use empiroar_storage::InMemoryStorageBackend;
        let storage = InMemoryStorageBackend::new();
        let slot = prepare_grm_part_table("/out", "EUR", 3, WriteMode::Overwrite, &storage)
            .unwrap()
            .unwrap();

        write_sparse_part_parquet(&[], &[], &slot, &storage).unwrap();

        assert!(storage
            .has_parquet_files("/out/grm/sample_set_id=EUR/grm_part=3")
            .unwrap());
    }

    #[test]
    fn every_contiguous_row_band_is_a_triangle_band_and_a_cut_one_is_not() {
        let n = 9;
        let dense = sample_dense(n);
        for (start, end) in row_bands(n, 4) {
            let bytes = gcta_bin_band_bytes(&band_of(&dense, start, end)).len() as u64;
            let rows = (end - start) as u64;
            assert!(is_triangle_band(bytes, rows), "rows {start}..{end}");
            assert!(
                !is_triangle_band(bytes - 2, rows),
                "rows {start}..{end} cut mid-cell"
            );
            if rows > 1 {
                assert!(
                    !is_triangle_band(bytes - 4, rows),
                    "rows {start}..{end} cut by a cell"
                );
            }
        }
        assert!(is_triangle_band(0, 0));
        assert!(!is_triangle_band(4, 0));
    }

    /// An in-memory store whose writes of `.grm.N.bin` fail, standing in for
    /// a run killed between members.
    struct FailingNBin(empiroar_storage::InMemoryStorageBackend);

    impl StorageBackend for FailingNBin {
        fn exists(&self, p: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.0.exists(p)
        }
        fn file_exists(&self, p: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.0.file_exists(p)
        }
        fn list_directory(
            &self,
            p: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.0.list_directory(p)
        }
        fn is_directory(&self, p: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.0.is_directory(p)
        }
        fn create_dir_all(&self, p: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.0.create_dir_all(p)
        }
        fn remove_dir_all(&self, p: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.0.remove_dir_all(p)
        }
        fn remove_file(&self, p: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.0.remove_file(p)
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(
            &self,
            p: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if p.ends_with(".grm.N.bin") {
                return Err("killed".into());
            }
            self.0.write_file(p, data)
        }
        fn read_file(&self, p: &str) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.0.read_file(p)
        }
        fn copy_file_to_local(
            &self,
            source: &str,
            destination: &std::path::Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.0.copy_file_to_local(source, destination)
        }
        fn has_parquet_files(
            &self,
            p: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.0.has_parquet_files(p)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.0.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.0.list_all_objects_with_prefix(prefix)
        }
    }

    #[test]
    fn a_rewrite_cut_short_leaves_no_old_id_beside_new_members() {
        let storage = FailingNBin(empiroar_storage::InMemoryStorageBackend::new());
        let files = GctaPartFiles::new(&storage, "/out", "EUR", (1, 2), true, false);
        for member in files.members(&storage) {
            storage.0.write_file(&member, b"old".to_vec()).unwrap();
        }
        let mut bytes = files.empty_bytes();
        bytes.bin.as_mut().unwrap().extend([1u8; 4]);
        bytes.n_bin.as_mut().unwrap().extend([1u8; 4]);
        bytes.id.extend(b"s0\ts0\n");

        files
            .write(bytes, &storage)
            .expect_err("the .grm.N.bin write is killed");

        assert!(!storage.file_exists("/out/grm/EUR.part_2_1.grm.id").unwrap());
        assert_eq!(
            storage.read_file("/out/grm/EUR.part_2_1.grm.bin").unwrap(),
            vec![1u8; 4],
            "the new .grm.bin was written before the kill"
        );
    }
}
