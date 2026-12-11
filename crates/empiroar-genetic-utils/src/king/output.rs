//! KING parquet writers: pairwise table, lower-triangle matrix, cutoff.

use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, StringArray, UInt32Array, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_core::king_counts::KingCounts;
use empiroar_parquet::{DictionaryPolicy, ParquetCompression, ParquetWriteOptions};
use empiroar_storage::{StorageBackend, WriteMode};

use crate::king::config::KingConfig;
use crate::king::entities::{split_fid_iid, KingError, KingOutputKind, KingTableRow};
use crate::king::kernel::{pair_index, pair_len};

/// Keep a `king/` row unless `table_filter` is set and kinship is below it.
///
/// NaN kinship is kept even when a filter is set (observed on PLINK 2
/// `--king-table-filter`). `-inf` fails `>= min` and is dropped.
pub(crate) fn passes_table_filter(kinship: f64, table_filter: Option<f64>) -> bool {
    match table_filter {
        Some(min_k) => kinship.is_nan() || kinship >= min_k,
        None => true,
    }
}

/// Greedy independent set over the undirected graph of pairs with kinship
/// greater than `cutoff`.
///
/// While any edge remains, drop the remaining vertex of highest degree;
/// ties break toward the higher sample index. Isolated vertices are kept.
/// The result is greedy, not a guaranteed maximum independent set.
///
/// A max-heap of `(degree, index)` with lazy deletion matches the scan: a
/// popped entry is applied only when its degree is still current and the
/// vertex has not already been dropped. Duplicate edges count toward degree,
/// same as adjacency-list length.
pub(crate) fn greedy_cutoff_kept(n: usize, related: &[(usize, usize)]) -> Vec<bool> {
    let mut adj = vec![Vec::new(); n];
    for &(i, j) in related {
        debug_assert!(i < n && j < n && i != j);
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut dropped = vec![false; n];
    let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut heap: std::collections::BinaryHeap<(usize, usize)> = degree
        .iter()
        .enumerate()
        .filter(|(_, d)| **d > 0)
        .map(|(v, d)| (*d, v))
        .collect();

    while let Some((d, v)) = heap.pop() {
        if dropped[v] || degree[v] != d {
            continue;
        }
        dropped[v] = true;
        for &u in &adj[v] {
            if dropped[u] {
                continue;
            }
            degree[u] = degree[u].saturating_sub(1);
            if degree[u] > 0 {
                heap.push((degree[u], u));
            }
        }
        degree[v] = 0;
    }

    dropped.into_iter().map(|d| !d).collect()
}

fn king_write_options(id_columns: &[&str]) -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(
        id_columns.iter().map(|s| (*s).to_string()).collect(),
    ))
}

/// Streaming table writer. Snappy rather than ZSTD-3: a 68M-row table is
/// written once, and ZSTD-3's encode time dominated the filtered emit.
fn king_table_write_options() -> ParquetWriteOptions {
    king_write_options(&["fid1", "iid1", "fid2", "iid2"])
        .with_compression(ParquetCompression::Snappy)
}

fn map_write_error(sample_set_id: &str, e: empiroar_parquet::ParquetWriteError) -> KingError {
    if e.is_invalid_partition_value() {
        KingError::InvalidInput(format!("invalid sample_set_id '{sample_set_id}': {e}"))
    } else {
        KingError::Io(e.to_string())
    }
}

fn write_kind(
    storage: &dyn StorageBackend,
    root: &str,
    kind: KingOutputKind,
    sample_set_id: &str,
    write_mode: WriteMode,
    file_schema: Arc<Schema>,
    options: &ParquetWriteOptions,
    build: impl FnOnce() -> Result<RecordBatch, KingError>,
) -> Result<(), KingError> {
    let prepared = crate::parquet_output::prepare_sample_set_table(
        storage,
        root,
        &kind.to_string(),
        sample_set_id,
        write_mode,
        file_schema,
    )
    .map_err(|e| map_write_error(sample_set_id, e))?;
    let Some(prepared) = prepared else {
        return Ok(());
    };
    crate::parquet_output::write_prepared_sample_set_table(storage, prepared, &build()?, options)
        .map(|_| ())
        .map_err(|e| map_write_error(sample_set_id, e))
}

fn count_field(name: &str, report_counts: bool) -> Field {
    let dt = if report_counts {
        DataType::UInt64
    } else {
        DataType::Float64
    };
    Field::new(name, dt, false)
}

fn make_table_schema(report_counts: bool) -> Arc<Schema> {
    // `nsnp` is the jointly-called denominator and is always a count. The
    // genotype-class columns are raw counts or `count / nsnp` proportions.
    Arc::new(Schema::new(vec![
        Field::new("fid1", DataType::Utf8, false),
        Field::new("iid1", DataType::Utf8, false),
        Field::new("fid2", DataType::Utf8, false),
        Field::new("iid2", DataType::Utf8, false),
        Field::new("i", DataType::UInt32, false),
        Field::new("j", DataType::UInt32, false),
        Field::new("nsnp", DataType::UInt64, false),
        count_field("hethet", report_counts),
        count_field("ibs0", report_counts),
        count_field("het1_hom2", report_counts),
        count_field("het2_hom1", report_counts),
        Field::new("kinship", DataType::Float64, false),
    ]))
}

fn make_matrix_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("iid1", DataType::Utf8, false),
        Field::new("iid2", DataType::Utf8, false),
        Field::new("i", DataType::UInt32, false),
        Field::new("j", DataType::UInt32, false),
        Field::new("kinship", DataType::Float64, false),
    ]))
}

fn make_cutoff_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("iid", DataType::Utf8, false),
        Field::new("fid", DataType::Utf8, false),
        Field::new("kept", DataType::Boolean, false),
    ]))
}

fn count_or_prop(count: u64, nsnp: u64, report_counts: bool) -> (Option<u64>, Option<f64>) {
    if report_counts {
        (Some(count), None)
    } else if nsnp == 0 {
        (None, Some(0.0))
    } else {
        (None, Some(count as f64 / nsnp as f64))
    }
}

fn push_count_column(
    columns: &mut Vec<ArrayRef>,
    values: &[(Option<u64>, Option<f64>)],
    report_counts: bool,
) {
    if report_counts {
        let v: Vec<u64> = values.iter().map(|p| p.0.expect("count")).collect();
        columns.push(Arc::new(UInt64Array::from(v)));
    } else {
        let v: Vec<f64> = values.iter().map(|p| p.1.expect("prop")).collect();
        columns.push(Arc::new(Float64Array::from(v)));
    }
}

/// One `king/` row, built from a pair the caller has already decided to keep.
#[allow(dead_code)] // field grouping for the streaming writer; the batch builder uses it
struct TableRowParts {
    fid1: String,
    iid1: String,
    fid2: String,
    iid2: String,
    i: u32,
    j: u32,
    nsnp: u64,
    hethet: (Option<u64>, Option<f64>),
    ibs0: (Option<u64>, Option<f64>),
    het1: (Option<u64>, Option<f64>),
    het2: (Option<u64>, Option<f64>),
    kinship: f64,
}

fn table_row_parts(
    row: &KingTableRow,
    sample_ids: &[String],
    report_counts: bool,
) -> TableRowParts {
    let (f1, i1) = split_fid_iid(&sample_ids[row.j]);
    let (f2, i2) = split_fid_iid(&sample_ids[row.i]);
    let nsnp = row.counts.nsnp();
    TableRowParts {
        fid1: f1.to_string(),
        iid1: i1.to_string(),
        fid2: f2.to_string(),
        iid2: i2.to_string(),
        i: row.i as u32,
        j: row.j as u32,
        nsnp,
        hethet: count_or_prop(row.counts.hethet, nsnp, report_counts),
        ibs0: count_or_prop(row.counts.ibs0, nsnp, report_counts),
        het1: count_or_prop(row.counts.het1_hom2, nsnp, report_counts),
        het2: count_or_prop(row.counts.het2_hom1, nsnp, report_counts),
        kinship: row.counts.kinship(),
    }
}

fn table_record_batch(
    rows: &[KingTableRow],
    sample_ids: &[String],
    table_filter: Option<f64>,
    report_counts: bool,
) -> Result<RecordBatch, KingError> {
    let schema = make_table_schema(report_counts);
    let kept: Vec<&KingTableRow> = rows
        .iter()
        .filter(|r| passes_table_filter(r.counts.kinship(), table_filter))
        .collect();

    let mut fid1 = Vec::with_capacity(kept.len());
    let mut iid1 = Vec::with_capacity(kept.len());
    let mut fid2 = Vec::with_capacity(kept.len());
    let mut iid2 = Vec::with_capacity(kept.len());
    let mut is = Vec::with_capacity(kept.len());
    let mut js = Vec::with_capacity(kept.len());
    let mut nsnp_col = Vec::with_capacity(kept.len());
    let mut hethet_col = Vec::with_capacity(kept.len());
    let mut ibs0_col = Vec::with_capacity(kept.len());
    let mut het1_col = Vec::with_capacity(kept.len());
    let mut het2_col = Vec::with_capacity(kept.len());
    let mut kinship = Vec::with_capacity(kept.len());

    for row in kept {
        let parts = table_row_parts(row, sample_ids, report_counts);
        fid1.push(parts.fid1);
        iid1.push(parts.iid1);
        fid2.push(parts.fid2);
        iid2.push(parts.iid2);
        is.push(parts.i);
        js.push(parts.j);
        nsnp_col.push(parts.nsnp);
        hethet_col.push(parts.hethet);
        ibs0_col.push(parts.ibs0);
        het1_col.push(parts.het1);
        het2_col.push(parts.het2);
        kinship.push(parts.kinship);
    }

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(fid1)),
        Arc::new(StringArray::from(iid1)),
        Arc::new(StringArray::from(fid2)),
        Arc::new(StringArray::from(iid2)),
        Arc::new(UInt32Array::from(is)),
        Arc::new(UInt32Array::from(js)),
        Arc::new(UInt64Array::from(nsnp_col)),
    ];
    push_count_column(&mut columns, &hethet_col, report_counts);
    push_count_column(&mut columns, &ibs0_col, report_counts);
    push_count_column(&mut columns, &het1_col, report_counts);
    push_count_column(&mut columns, &het2_col, report_counts);
    columns.push(Arc::new(Float64Array::from(kinship)));

    RecordBatch::try_new(schema, columns)
        .map_err(|e| KingError::ComputationError(format!("king table record batch: {e}")))
}

fn matrix_record_batch(
    acc: &[KingCounts],
    sample_ids: &[String],
) -> Result<RecordBatch, KingError> {
    let n = sample_ids.len();
    let schema = make_matrix_schema();
    let n_pairs = pair_len(n);
    let mut iid1 = Vec::with_capacity(n_pairs);
    let mut iid2 = Vec::with_capacity(n_pairs);
    let mut is = Vec::with_capacity(n_pairs);
    let mut js = Vec::with_capacity(n_pairs);
    let mut kinship = Vec::with_capacity(n_pairs);

    for i in 1..n {
        for j in 0..i {
            let c = acc[pair_index(i, j)];
            iid1.push(split_fid_iid(&sample_ids[j]).1);
            iid2.push(split_fid_iid(&sample_ids[i]).1);
            is.push(i as u32);
            js.push(j as u32);
            kinship.push(c.kinship());
        }
    }

    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(iid1)),
        Arc::new(StringArray::from(iid2)),
        Arc::new(UInt32Array::from(is)),
        Arc::new(UInt32Array::from(js)),
        Arc::new(Float64Array::from(kinship)),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| KingError::ComputationError(format!("king matrix record batch: {e}")))
}

fn cutoff_record_batch(sample_ids: &[String], kept: &[bool]) -> Result<RecordBatch, KingError> {
    let schema = make_cutoff_schema();
    let mut iid = Vec::with_capacity(sample_ids.len());
    let mut fid = Vec::with_capacity(sample_ids.len());
    for id in sample_ids {
        let (f, i) = split_fid_iid(id);
        fid.push(f);
        iid.push(i);
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(iid)),
        Arc::new(StringArray::from(fid)),
        Arc::new(BooleanArray::from(kept.to_vec())),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| KingError::ComputationError(format!("king cutoff record batch: {e}")))
}

fn edges_from_rows(rows: &[KingTableRow], cutoff: f64) -> Vec<(usize, usize)> {
    rows.iter()
        .filter(|r| r.counts.kinship() > cutoff)
        .map(|r| (r.i, r.j))
        .collect()
}

/// Write `king_cutoff/` from edges already collected during the stripe scan.
///
/// The triangle path still builds edges inside [`write_king_outputs`]. This
/// entry is the stripe path, which does not retain table rows just to
/// recover `(i, j)`.
pub(crate) fn write_cutoff_from_edges(
    config: &KingConfig,
    sample_ids: &[String],
    edges: &[(u32, u32)],
    storage: &dyn StorageBackend,
) -> Result<(), KingError> {
    let related: Vec<(usize, usize)> = edges
        .iter()
        .map(|&(i, j)| (i as usize, j as usize))
        .collect();
    let kept = greedy_cutoff_kept(sample_ids.len(), &related);
    let schema = make_cutoff_schema();
    write_kind(
        storage,
        config.output_path.trim_end_matches('/'),
        KingOutputKind::Cutoff,
        &config.sample_set_id,
        config.write_mode,
        schema,
        &king_write_options(&["iid", "fid"]),
        || cutoff_record_batch(sample_ids, &kept),
    )
}

fn related_pairs_above_cutoff(acc: &[KingCounts], n: usize, cutoff: f64) -> Vec<(usize, usize)> {
    let mut related = Vec::new();
    for i in 1..n {
        for j in 0..i {
            if acc[pair_index(i, j)].kinship() > cutoff {
                related.push((i, j));
            }
        }
    }
    related
}

/// Open a `king/` parquet writer that accepts row batches.
///
/// `Ok(None)` is `append-skip-existing` declining the write. The caller must
/// not build pair rows in that case. On a local filesystem each
/// [`KingTableWriter::push`] encodes one row group and drops the batch. Cloud
/// backends have no streaming write, so those batches stay owned until
/// [`KingTableWriter::finish`] encodes them into one buffer.
pub(crate) fn begin_king_table(
    config: &KingConfig,
    storage: &dyn StorageBackend,
) -> Result<Option<KingTableWriter>, KingError> {
    if !config.make_table {
        return Ok(None);
    }
    let file_schema = make_table_schema(config.report_counts);
    let prepared = crate::parquet_output::prepare_sample_set_table(
        storage,
        config.output_path.trim_end_matches('/'),
        &KingOutputKind::Table.to_string(),
        &config.sample_set_id,
        config.write_mode,
        Arc::clone(&file_schema),
    )
    .map_err(|e| map_write_error(&config.sample_set_id, e))?;
    let Some(prepared) = prepared else {
        return Ok(None);
    };
    let stream = match local_part_path(storage, &prepared) {
        Some(path) => Some(open_local_writer(&path, file_schema)?),
        None => None,
    };
    Ok(Some(KingTableWriter {
        prepared,
        report_counts: config.report_counts,
        batches: Vec::new(),
        stream,
        rows: 0,
    }))
}

/// Streaming `king/` writer.
///
/// A local destination encodes each push as one parquet row group and drops
/// the batch. A non-local destination keeps batches until [`Self::finish`],
/// because [`StorageBackend::write_file`] only accepts a finished buffer.
pub(crate) struct KingTableWriter {
    prepared: empiroar_parquet::PreparedTableWrite,
    report_counts: bool,
    batches: Vec<RecordBatch>,
    stream: Option<LocalTableStream>,
    rows: usize,
}

struct LocalTableStream {
    path: String,
    dir: String,
    writer: parquet::arrow::ArrowWriter<std::fs::File>,
}

impl KingTableWriter {
    /// Drop the placeholder part file opened for streaming. Call this when
    /// each sample-row band writes its own `part-{i}.parquet` instead.
    pub(crate) fn discard_placeholder(&mut self) {
        if let Some(stream) = self.stream.take() {
            drop(stream.writer);
            let _ = std::fs::remove_file(&stream.path);
        }
        self.batches.clear();
        self.rows = 0;
    }

    /// Encode one non-empty batch of already-filtered rows.
    pub(crate) fn push(
        &mut self,
        rows: &[KingTableRow],
        sample_ids: &[String],
    ) -> Result<(), KingError> {
        if rows.is_empty() {
            return Ok(());
        }
        let batch = table_record_batch(rows, sample_ids, None, self.report_counts)?;
        self.rows += batch.num_rows();
        if let Some(stream) = self.stream.as_mut() {
            stream
                .writer
                .write(&batch)
                .map_err(|e| KingError::Io(format!("king table row group: {e}")))?;
            // The encoded row group is in the writer's buffer. Drop the Arrow
            // arrays before the next 250k batch is built.
            drop(batch);
            return Ok(());
        }
        self.batches.push(batch);
        Ok(())
    }

    pub(crate) fn finish(mut self, storage: &dyn StorageBackend) -> Result<usize, KingError> {
        let rows = self.rows;
        if let Some(mut stream) = self.stream.take() {
            if rows == 0 {
                let empty = RecordBatch::new_empty(make_table_schema(self.report_counts));
                stream
                    .writer
                    .write(&empty)
                    .map_err(|e| KingError::Io(format!("king table empty row group: {e}")))?;
            }
            stream
                .writer
                .close()
                .map_err(|e| KingError::Io(format!("king table close {}: {e}", stream.path)))?;
            // fsync so a crash after "written" does not leave a torn part file.
            // ArrowWriter::close already flushes; the extra sync matches
            // StorageBackend::write_file.
            if let Ok(file) = std::fs::File::options().write(true).open(&stream.path) {
                let _ = file.sync_all();
            }
            return Ok(rows);
        }
        let options = king_table_write_options();
        let batches = if self.batches.is_empty() {
            vec![RecordBatch::new_empty(make_table_schema(
                self.report_counts,
            ))]
        } else {
            self.batches
        };
        crate::parquet_output::write_prepared_sample_set_batches(
            storage,
            self.prepared,
            &batches,
            &options,
        )
        .map_err(|e| {
            if e.is_invalid_partition_value() {
                KingError::InvalidInput(e.to_string())
            } else {
                KingError::Io(e.to_string())
            }
        })?;
        Ok(rows)
    }
}

/// Filesystem path of the part file, or `None` when the destination is an
/// object store. Streaming a row group requires a `Write` the storage trait
/// does not expose.
fn local_part_path(
    storage: &dyn StorageBackend,
    prepared: &empiroar_parquet::PreparedTableWrite,
) -> Option<String> {
    let dir = prepared.directory();
    if empiroar_storage::is_remote(dir) {
        return None;
    }
    Some(storage.join_path(dir, prepared.file_name()))
}

/// One local part file that accepts several already-filtered batches.
///
/// A filtered run opens one of these per worker thread, so the table is a
/// handful of part files rather than one file per sample-row band.
pub(crate) struct KingPartFile {
    stream: LocalTableStream,
    report_counts: bool,
    rows: usize,
}

impl KingPartFile {
    pub(crate) fn create(
        dir: &str,
        part_index: usize,
        report_counts: bool,
    ) -> Result<Self, KingError> {
        let name = format!("part-{part_index:08}.parquet");
        let path = std::path::Path::new(dir).join(name);
        let schema = make_table_schema(report_counts);
        let stream = open_local_writer(path.to_str().unwrap_or(dir), schema)?;
        Ok(Self {
            stream,
            report_counts,
            rows: 0,
        })
    }

    pub(crate) fn push(
        &mut self,
        rows: &[KingTableRow],
        sample_ids: &[String],
    ) -> Result<(), KingError> {
        if rows.is_empty() {
            return Ok(());
        }
        let batch = table_record_batch(rows, sample_ids, None, self.report_counts)?;
        self.rows += batch.num_rows();
        self.stream
            .writer
            .write(&batch)
            .map_err(|e| KingError::Io(format!("king table part: {e}")))?;
        Ok(())
    }

    /// Close the file. An unused part file is removed so readers do not see
    /// a zero-row shard.
    pub(crate) fn finish(self) -> Result<usize, KingError> {
        let rows = self.rows;
        let path = self.stream.path.clone();
        self.stream
            .writer
            .close()
            .map_err(|e| KingError::Io(format!("king table part close {path}: {e}")))?;
        if rows == 0 {
            let _ = std::fs::remove_file(&path);
        }
        Ok(rows)
    }
}

/// Partition directory the streaming writer prepared, when it is a local path.
pub(crate) fn local_table_dir(writer: &KingTableWriter) -> Option<&str> {
    writer.stream.as_ref().map(|s| s.dir.as_str())
}

fn open_local_writer(path: &str, schema: Arc<Schema>) -> Result<LocalTableStream, KingError> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| KingError::Io(format!("create {}: {e}", parent.display())))?;
    }
    let file =
        std::fs::File::create(path).map_err(|e| KingError::Io(format!("create {path}: {e}")))?;
    let props = king_table_write_options().build(schema.as_ref());
    let writer = parquet::arrow::ArrowWriter::try_new(file, schema, Some(props))
        .map_err(|e| KingError::Io(format!("king table writer {path}: {e}")))?;
    let dir = std::path::Path::new(path)
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    Ok(LocalTableStream {
        path: path.to_string(),
        dir,
        writer,
    })
}

/// Write the selected KING tables under `<output>/<kind>/sample_set_id=<id>/`.
pub(crate) fn write_king_outputs(
    config: &KingConfig,
    sample_ids: &[String],
    acc: Option<&[KingCounts]>,
    rows: &[KingTableRow],
    storage: &dyn StorageBackend,
) -> Result<(), KingError> {
    let root = config.output_path.trim_end_matches('/');
    let sample_set_id = &config.sample_set_id;

    if config.make_table {
        let schema = make_table_schema(config.report_counts);
        write_kind(
            storage,
            root,
            KingOutputKind::Table,
            sample_set_id,
            config.write_mode,
            schema,
            &king_table_write_options(),
            || table_record_batch(rows, sample_ids, config.table_filter, config.report_counts),
        )?;
    }

    if config.make_matrix {
        let acc = acc.ok_or_else(|| {
            KingError::ComputationError(
                "king matrix requires the all-pairs triangle, which the related scan does not keep"
                    .to_string(),
            )
        })?;
        let schema = make_matrix_schema();
        write_kind(
            storage,
            root,
            KingOutputKind::Matrix,
            sample_set_id,
            config.write_mode,
            schema,
            &king_write_options(&["iid1", "iid2"]),
            || matrix_record_batch(acc, sample_ids),
        )?;
    }

    if let Some(cutoff) = config.king_cutoff {
        let n = sample_ids.len();
        let related = if let Some(acc) = acc {
            related_pairs_above_cutoff(acc, n, cutoff)
        } else {
            edges_from_rows(rows, cutoff)
        };
        let kept = greedy_cutoff_kept(n, &related);
        let schema = make_cutoff_schema();
        write_kind(
            storage,
            root,
            KingOutputKind::Cutoff,
            sample_set_id,
            config.write_mode,
            schema,
            &king_write_options(&["iid", "fid"]),
            || cutoff_record_batch(sample_ids, &kept),
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_filter_keeps_negative_infinity_unless_filtered() {
        assert!(passes_table_filter(f64::NEG_INFINITY, None));
        assert!(!passes_table_filter(f64::NEG_INFINITY, Some(0.0)));
        assert!(passes_table_filter(0.5, Some(0.0442)));
        assert!(passes_table_filter(0.0442, Some(0.0442)));
        assert!(!passes_table_filter(0.0, Some(0.0442)));
        assert!(passes_table_filter(-0.1, None));
        assert!(passes_table_filter(f64::NAN, None));
        assert!(passes_table_filter(f64::NAN, Some(0.4)));
    }

    #[test]
    fn cutoff_greedy_unique_degree_triangle() {
        // Triangle on 0-1-2 plus pendant 2-3: degrees 2, 2, 3, 1.
        // Unique max degree is vertex 2; drop it. Remaining edge 0-1, both
        // degree 1; drop higher index 1. Kept: 0 and 3.
        let related = vec![(1, 0), (2, 0), (2, 1), (3, 2)];
        let kept = greedy_cutoff_kept(4, &related);
        assert_eq!(kept, vec![true, false, false, true]);
    }

    #[test]
    fn cutoff_greedy_equal_degree_triangle_breaks_ties_by_higher_index() {
        let related = vec![(1, 0), (2, 0), (2, 1)];
        let kept = greedy_cutoff_kept(3, &related);
        // All degree 2; drop 2, then remaining 0-1 drop 1. Kept: 0.
        assert_eq!(kept, vec![true, false, false]);
    }

    #[test]
    fn cutoff_edges_from_rows_match_the_triangle() {
        let n = 4;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        acc[pair_index(1, 0)] = KingCounts {
            hethet: 10,
            ..KingCounts::default()
        };
        acc[pair_index(2, 0)] = KingCounts {
            ibs0: 4,
            homhom: 4,
            ..KingCounts::default()
        };
        acc[pair_index(3, 1)] = KingCounts {
            hethet: 2,
            het1_hom2: 1,
            het2_hom1: 1,
            ..KingCounts::default()
        };
        let cutoff = 0.2;
        let mut rows = Vec::new();
        for i in 1..n {
            for j in 0..i {
                rows.push(KingTableRow {
                    i,
                    j,
                    counts: acc[pair_index(i, j)],
                });
            }
        }
        let from_rows = edges_from_rows(&rows, cutoff);
        let from_triangle = related_pairs_above_cutoff(&acc, n, cutoff);
        assert_eq!(from_rows, from_triangle);
        assert_eq!(
            greedy_cutoff_kept(n, &from_rows),
            greedy_cutoff_kept(n, &from_triangle)
        );
    }

    /// Scan implementation this heap replaced. Kept so a randomized draw can
    /// pin the tie-break (highest degree, then higher index) without depending
    /// on the heap's lazy-deletion order.
    fn greedy_cutoff_kept_scan(n: usize, related: &[(usize, usize)]) -> Vec<bool> {
        let mut adj = vec![Vec::new(); n];
        for &(i, j) in related {
            adj[i].push(j);
            adj[j].push(i);
        }
        let mut dropped = vec![false; n];
        let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
        loop {
            let mut best: Option<usize> = None;
            for v in 0..n {
                if dropped[v] || degree[v] == 0 {
                    continue;
                }
                match best {
                    None => best = Some(v),
                    Some(b) => {
                        if degree[v] > degree[b] || (degree[v] == degree[b] && v > b) {
                            best = Some(v);
                        }
                    }
                }
            }
            let Some(v) = best else {
                break;
            };
            dropped[v] = true;
            for &u in &adj[v] {
                if !dropped[u] {
                    degree[u] = degree[u].saturating_sub(1);
                }
            }
            degree[v] = 0;
        }
        dropped.into_iter().map(|d| !d).collect()
    }

    #[test]
    fn cutoff_greedy_heap_matches_scan_on_random_graphs() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let mut rng = StdRng::seed_from_u64(786);
        for trial in 0..40 {
            let n = rng.gen_range(1..=48usize);
            let n_edges = rng.gen_range(0..=n.saturating_mul(3));
            let mut related = Vec::with_capacity(n_edges);
            for _ in 0..n_edges {
                let i = rng.gen_range(0..n);
                let j = rng.gen_range(0..n);
                if i != j {
                    related.push((i, j));
                }
            }
            assert_eq!(
                greedy_cutoff_kept(n, &related),
                greedy_cutoff_kept_scan(n, &related),
                "trial {trial} n={n} edges={}",
                related.len()
            );
        }
        assert_eq!(greedy_cutoff_kept(5, &[]), vec![true; 5]);
        assert_eq!(greedy_cutoff_kept(0, &[]), Vec::<bool>::new());
    }

    #[test]
    fn table_schema_has_no_sample_set_id_column() {
        let schema = make_table_schema(false);
        assert!(schema.field_with_name("sample_set_id").is_err());
        assert!(schema.field_with_name("fid1").is_ok());
        assert_eq!(
            schema.field_with_name("hethet").unwrap().data_type(),
            &DataType::Float64
        );
        let counts = make_table_schema(true);
        assert_eq!(
            counts.field_with_name("hethet").unwrap().data_type(),
            &DataType::UInt64
        );
        assert_eq!(
            counts.field_with_name("nsnp").unwrap().data_type(),
            &DataType::UInt64
        );
    }
}
