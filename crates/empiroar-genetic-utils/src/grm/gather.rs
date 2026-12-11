//! Gather a scattered screen-refine GRM into a single flat sparse file.
//!
//! A `screen-refine --grm-part P/K` scatter writes `grm_part=<P>/` parquet
//! partitions under `grm/sample_set_id=<id>/`. A native reader unions those
//! partitions transparently, but external tools (GCTA fastGWA, SAIGE) consume a
//! single `.grm.sp` / `.mtx`. This module reads every part's parquet, unions the
//! lower-triangle cells `(i, j, value)`, sorts them by `(i, j)`, and renders one
//! flat file via the shared serializers in [`crate::grm::output`].
//!
//! The band-pair-grid scatter (`run_tiled_sparse`) does not produce contiguous,
//! globally row-ordered parts, so a naive `cat` of the parquet parts is not a
//! valid `.grm.sp`; this explicit gather (read + sort) is the assembly step. The
//! authoritative ordered sample-id list (needed for `.grm.id`) is taken from the
//! source dataset, not the parts.

use std::error::Error;

use arrow::array::{Float64Array, UInt32Array};
use empiroar_storage::{create_storage_backend, StorageBackend, WriteMode, WriteModeSupport};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::grm::entities::{GrmError, GrmOutputFormat};
use crate::grm::output;
use crate::grm::output::{present_files, refuse_present};
use crate::grm::tiled_parts::{CompletedPart, TiledPartSet};

/// Result of a gather: the counts written, for logging/summaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatherSummary {
    /// Number of unioned lower-triangle cells (diagonal + off-diagonal).
    pub cells: usize,
    /// Number of `grm_part=*` partitions read.
    pub parts_read: usize,
    /// Number of samples (from the source dataset id list).
    pub n_samples: usize,
}

/// Gather the parts of `<grm_input>/grm/sample_set_id=<id>/`, union the
/// `(i, j, value)` cells, sort by `(i, j)`, and write the requested flat
/// format(s) under `<output>/grm/` (`gcta-sp` → `<id>.grm.sp` + `<id>.grm.id`;
/// `saige-mtx` → `<id>.sparseGRM.mtx` + `.sampleIDs.txt`).
///
/// In order, before anything is written: `write_mode` is admitted (a gathered
/// fileset has no unit to skip); under `error-if-exists` an existing member of
/// any requested fileset is refused; the input must record its part count in
/// `_grm_parts.json` and hold exactly parts `1..=K`. Only then is
/// `sample_ids` called for the authoritative ordered id list (used for
/// `.grm.id` and the SAIGE sample-id sidecar) and the parts read. Overwrite
/// replaces every member of each requested fileset.
///
/// Remote roots — the scattered-parts read and the gathered write — consume
/// the process's accepted storage policy; local paths never consult the
/// storage owner.
pub fn gather_scattered_sparse(
    grm_input: &str,
    output_path: &str,
    sample_set_id: &str,
    formats: &[GrmOutputFormat],
    write_mode: WriteMode,
    sample_ids: impl FnOnce() -> Result<Vec<String>, Box<dyn Error>>,
) -> Result<GatherSummary, Box<dyn Error>> {
    let mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    }
    .admit((), write_mode, "grm-gather", "a gathered GRM fileset")?
    .mode();
    let writers = formats
        .iter()
        .map(|&format| cells_writer(format).map(|write| (format, write)))
        .collect::<Result<Vec<_>, _>>()?;

    let out_storage = create_storage_backend(output_path.trim_end_matches('/'))
        .map_err(|e| -> Box<dyn Error> { e })?;
    let out_storage = out_storage.as_ref();
    if mode == WriteMode::ErrorIfExists {
        let members: Vec<String> = writers
            .iter()
            .flat_map(|&(format, _)| {
                output::flat_members(out_storage, output_path, sample_set_id, format)
            })
            .collect();
        refuse_present("grm-gather", &present_files(out_storage, &members)?)?;
    }

    let in_storage = create_storage_backend(grm_input.trim_end_matches('/'))
        .map_err(|e| -> Box<dyn Error> { e })?;
    let in_storage = in_storage.as_ref();
    let parts =
        TiledPartSet::at(in_storage, grm_input, sample_set_id)?.complete_parts(in_storage)?;
    let sample_ids = sample_ids()?;
    let cells = read_part_cells(&parts, in_storage)?;

    for (_, write) in &writers {
        write(&cells, &sample_ids, output_path, sample_set_id, out_storage)?;
    }

    Ok(GatherSummary {
        cells: cells.len(),
        parts_read: parts.len(),
        n_samples: sample_ids.len(),
    })
}

type CellsWriter =
    fn(&[(usize, usize, f64)], &[String], &str, &str, &dyn StorageBackend) -> Result<(), GrmError>;

fn cells_writer(format: GrmOutputFormat) -> Result<CellsWriter, GrmError> {
    match format {
        GrmOutputFormat::GctaSp => Ok(output::write_gcta_sp_cells),
        GrmOutputFormat::SaigeMtx => Ok(output::write_saige_mtx_cells),
        other => Err(GrmError::InvalidInput(format!(
            "grm gather supports only gcta-sp and saige-mtx (got '{other}')"
        ))),
    }
}

/// Read and union all `(i, j, value)` cells across `parts`, returning them
/// sorted by `(i, j)`. Each part's parquet files and cells must match what
/// its completion marker records.
fn read_part_cells(
    parts: &[CompletedPart],
    storage: &dyn StorageBackend,
) -> Result<Vec<(usize, usize, f64)>, Box<dyn Error>> {
    let mut cells: Vec<(usize, usize, f64)> = Vec::new();
    for part in parts {
        let before = cells.len();
        let mut files_read = 0usize;
        for file in storage
            .list_directory(&part.dir)
            .map_err(|e| GrmError::Io(format!("list {}: {e}", part.dir)))?
        {
            let fname = file.rsplit('/').next().unwrap_or(&file);
            if !fname.ends_with(".parquet") {
                continue;
            }
            let file_path = storage.join_path(&part.dir, fname);
            let raw = storage
                .read_file(&file_path)
                .map_err(|e| GrmError::Io(format!("read {file_path}: {e}")))?;
            read_parquet_cells_into(&raw, &file_path, &mut cells)?;
            files_read += 1;
        }
        part.verify(files_read, cells.len() - before)?;
    }
    cells.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    Ok(cells)
}

/// Decode the `i` / `j` / `value` columns of one sparse-GRM parquet file into
/// `cells`. The physical schema is [`output::make_grm_sparse_schema`] (the
/// `sample_i`/`sample_j` string columns are ignored; global indices are
/// authoritative).
fn read_parquet_cells_into(
    raw: &[u8],
    file_path: &str,
    cells: &mut Vec<(usize, usize, f64)>,
) -> Result<(), Box<dyn Error>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::copy_from_slice(raw))
        .map_err(|e| GrmError::Io(format!("open parquet {file_path}: {e}")))?;
    let reader = builder
        .build()
        .map_err(|e| GrmError::Io(format!("read parquet {file_path}: {e}")))?;
    for batch in reader {
        let batch = batch.map_err(|e| GrmError::Io(format!("batch {file_path}: {e}")))?;
        let i_col = batch
            .column_by_name("i")
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
            .ok_or_else(|| {
                GrmError::Io(format!("parquet {file_path}: missing UInt32 column 'i'"))
            })?;
        let j_col = batch
            .column_by_name("j")
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
            .ok_or_else(|| {
                GrmError::Io(format!("parquet {file_path}: missing UInt32 column 'j'"))
            })?;
        let v_col = batch
            .column_by_name("value")
            .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
            .ok_or_else(|| {
                GrmError::Io(format!(
                    "parquet {file_path}: missing Float64 column 'value'"
                ))
            })?;
        for row in 0..batch.num_rows() {
            cells.push((
                i_col.value(row) as usize,
                j_col.value(row) as usize,
                v_col.value(row),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::InMemoryStorageBackend;

    /// Claim and write part `part` of `num_parts` with the production claim
    /// and writer, so the marker and the reader are exercised end to end.
    fn write_part(
        storage: &dyn StorageBackend,
        root: &str,
        (part, num_parts): (usize, usize),
        rows: &[(usize, usize, f64)],
        sample_ids: &[String],
    ) {
        let mut open = TiledPartSet::at(storage, root, "EUR")
            .unwrap()
            .claim(storage, (part, num_parts), WriteMode::ErrorIfExists)
            .unwrap()
            .expect("a fresh part is claimed")
            .open(storage)
            .unwrap();
        open.write_cells(rows, sample_ids, storage).unwrap();
        open.finish(storage).unwrap();
    }

    #[test]
    fn read_part_cells_unions_and_sorts() {
        let storage = InMemoryStorageBackend::new();
        let ids: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        // Part 1 owns some cells, part 2 owns others (disjoint), out of order.
        write_part(&storage, "/in", (1, 2), &[(0, 0, 1.0), (2, 0, 0.3)], &ids);
        write_part(&storage, "/in", (2, 2), &[(3, 1, 0.2), (1, 1, 1.0)], &ids);
        let parts = TiledPartSet::at(&storage, "/in", "EUR")
            .unwrap()
            .complete_parts(&storage)
            .unwrap();
        let cells = read_part_cells(&parts, &storage).unwrap();
        // Sorted by (i, j), unioned across parts.
        assert_eq!(
            cells,
            vec![(0, 0, 1.0), (1, 1, 1.0), (2, 0, 0.3), (3, 1, 0.2)]
        );
    }

    #[test]
    fn a_part_whose_files_differ_from_its_completion_record_is_refused() {
        let storage = InMemoryStorageBackend::new();
        let ids: Vec<String> = (0..2).map(|i| format!("s{i}")).collect();
        write_part(&storage, "/in", (1, 1), &[(0, 0, 1.0), (1, 1, 1.0)], &ids);
        storage
            .remove_file("/in/grm/sample_set_id=EUR/grm_part=1/part-00000000.parquet")
            .unwrap();
        let parts = TiledPartSet::at(&storage, "/in", "EUR")
            .unwrap()
            .complete_parts(&storage)
            .unwrap();

        let err = read_part_cells(&parts, &storage).unwrap_err().to_string();

        assert!(
            err.contains("holds 0 parquet file(s) and 0 cell(s)"),
            "{err}"
        );
        assert!(err.contains("records 1 and 2"), "{err}");
    }

    #[test]
    fn gather_writes_gcta_sp_and_id() {
        // gather_scattered_sparse builds its own storage backend via
        // create_storage_backend, so use a real temp dir (local backend) end to
        // end: scatter parts, gather, read back the flat files.
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap().to_string();
        let storage = empiroar_storage::create_storage_backend(&root).unwrap();
        let ids: Vec<String> = (0..3).map(|i| format!("s{i}")).collect();
        write_part(
            storage.as_ref(),
            &root,
            (1, 1),
            &[(0, 0, 1.0), (2, 1, 0.5)],
            &ids,
        );
        let summary = gather_scattered_sparse(
            &root,
            &root,
            "EUR",
            &[GrmOutputFormat::GctaSp],
            WriteMode::ErrorIfExists,
            || Ok(ids.clone()),
        )
        .unwrap();
        assert_eq!(summary.cells, 2);
        assert_eq!(summary.n_samples, 3);
        let grm_dir = storage.join_path(&root, "grm");
        let sp = storage
            .read_file(&storage.join_path(&grm_dir, "EUR.grm.sp"))
            .unwrap();
        let text = String::from_utf8(sp).unwrap();
        // 0-based global indices, sorted, 8 sig digits.
        assert_eq!(text, "0\t0\t1.00000000\n2\t1\t0.50000000\n");
        let id = storage
            .read_file(&storage.join_path(&grm_dir, "EUR.grm.id"))
            .unwrap();
        assert_eq!(String::from_utf8(id).unwrap(), "s0\ts0\ns1\ts1\ns2\ts2\n");
    }
}
