//! Streaming sink. One worker owns one open writer per output directory.
//!
//! Not a generalization of `PartitionedShardSink`: that sink is single-column
//! and lives in the stable parquet crate. This one takes an ordered partition
//! key, or none, and rolls at the row cap passed in.
//!
//! Write mode is applied once per output directory before any worker writes.
//! Two chromosomes of one phenotype share that directory under the default
//! `--partition-by phenotype_id`, so a per-worker preflight would delete or
//! refuse a sibling's file.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use empiroar_runtime::run_metadata::METADATA_DIR;
use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{apply_write_mode, WriteMode, WriteModeAction};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

use crate::error::FilterError;
use crate::layout::OutputLayout;

/// A sink one worker writes. `part_prefix` is unique to that worker.
///
/// `allowed` is the output directories write mode already accepted. A key
/// that is absent was skipped; a key that is present may be written.
pub struct SparkSafeSink {
    output: String,
    layout: OutputLayout,
    props: WriterProperties,
    /// Schema the Arrow writer opens on. Callers that append columns past the
    /// layout physical schema pass that wider schema. Others pass the physical
    /// schema, which is what [`Self::new`] does.
    written_schema: Arc<arrow::datatypes::Schema>,
    part_prefix: String,
    row_cap: usize,
    next_index: AtomicU64,
    files_written: AtomicU64,
    storage: Arc<dyn empiroar_storage::StorageBackend>,
    allowed: Arc<std::collections::HashSet<String>>,
    open: std::sync::Mutex<Option<OpenPart>>,
    /// Parts this attempt opened. Recorded at create, before close, so a
    /// failed publish is still deleted. A later attempt has its own list, so
    /// discard does not delete files that existed before this worker ran.
    opened: std::sync::Mutex<Vec<String>>,
}

impl SparkSafeSink {
    pub fn new(
        output: &str,
        layout: OutputLayout,
        props: WriterProperties,
        worker: usize,
        row_cap: usize,
        storage: Arc<dyn empiroar_storage::StorageBackend>,
        allowed: Arc<std::collections::HashSet<String>>,
    ) -> Self {
        let written_schema = Arc::clone(layout.physical());
        Self::with_written_schema(
            output,
            layout,
            props,
            written_schema,
            worker,
            row_cap,
            storage,
            allowed,
        )
    }

    /// Same as [`Self::new`], with the file schema named separately from the Hive layout.
    pub fn with_written_schema(
        output: &str,
        layout: OutputLayout,
        props: WriterProperties,
        written_schema: Arc<arrow::datatypes::Schema>,
        worker: usize,
        row_cap: usize,
        storage: Arc<dyn empiroar_storage::StorageBackend>,
        allowed: Arc<std::collections::HashSet<String>>,
    ) -> Self {
        Self {
            output: output.to_string(),
            layout,
            props,
            written_schema,
            part_prefix: format!("w{worker:04}-part"),
            row_cap: row_cap.max(1),
            next_index: AtomicU64::new(0),
            files_written: AtomicU64::new(0),
            storage,
            allowed,
            open: std::sync::Mutex::new(None),
            opened: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub fn files_written(&self) -> u64 {
        self.files_written.load(Ordering::Relaxed)
    }

    /// Write `batch` under the Hive path `keys` names, or flat when empty.
    ///
    /// `keys` is `(column, value)` in [`OutputLayout`] order. The batch schema
    /// is the physical schema: partition columns are already absent.
    ///
    /// Returns the rows written. `0` means the partition was skipped because
    /// `--write-mode append-skip-existing` found parquet already there.
    pub fn write_batch(
        &self,
        keys: &[(&str, &str)],
        batch: &RecordBatch,
    ) -> Result<u64, FilterError> {
        if batch.num_rows() == 0 {
            return Ok(0);
        }
        let dir = self.partition_dir(keys)?;
        if !self.allowed.contains(&dir) {
            return Ok(0);
        }
        let mut offset = 0usize;
        let mut written = 0u64;
        while offset < batch.num_rows() {
            let room = self.room(&dir)?;
            let take = room.min(batch.num_rows() - offset);
            let slice = batch.slice(offset, take);
            self.append(&dir, &slice)?;
            written += take as u64;
            offset += take;
        }
        Ok(written)
    }

    /// Close the open part. A worker calls this after its last batch.
    pub fn finish(&self) -> Result<(), FilterError> {
        let mut open = self.open.lock().expect("writer lock");
        if let Some(part) = open.take() {
            close_part(part)?;
        }
        Ok(())
    }

    /// Record `path` as a part this attempt opened.
    ///
    /// The writer records a path when it creates the file. A test that must
    /// observe a missing DELETE calls this with a path the backend will 404.
    #[cfg(test)]
    pub(crate) fn record_opened(&self, path: impl Into<String>) {
        self.opened.lock().expect("opened parts").push(path.into());
    }

    /// Delete parts this attempt opened, published or still open.
    ///
    /// A later file error must not leave a closed part behind: write mode
    /// treats any parquet in the directory as the partition, so the default
    /// retry would refuse to finish it. Files that existed before this attempt
    /// were not opened by this sink and are left in place.
    pub fn discard_attempt(&self) -> Result<(), FilterError> {
        let mut open = self.open.lock().expect("writer lock");
        // Drop the writer before deleting. Closing it would publish the part.
        let open_path = open.take().map(|part| part.path);
        drop(open);
        let mut paths = self.opened.lock().expect("opened parts").clone();
        if let Some(path) = open_path {
            if !paths.contains(&path) {
                paths.push(path);
            }
        }
        let mut kept = None;
        for path in paths {
            if let Err(error) = self.storage.remove_file(&path) {
                // A missing object is already gone. Keep deleting the rest,
                // and do not report that 404 as the attempt's error.
                if is_absent(error.as_ref()) {
                    continue;
                }
                if kept.is_none() {
                    kept = Some(FilterError::Io {
                        message: format!("discard {path}: {error}"),
                    });
                }
            }
        }
        match kept {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn partition_dir(&self, keys: &[(&str, &str)]) -> Result<String, FilterError> {
        partition_dir(self.storage.as_ref(), &self.output, keys)
    }

    /// Hive path pairs for this sink's layout.
    pub fn output_keys<'a>(
        &'a self,
        sample_set_id: &'a str,
        phenotype_id: &'a str,
        chrom: &'a str,
    ) -> Vec<(&'a str, &'a str)> {
        output_keys(&self.layout, sample_set_id, phenotype_id, chrom)
    }

    fn room(&self, dir: &str) -> Result<usize, FilterError> {
        let open = self.open.lock().expect("writer lock");
        let used = open
            .as_ref()
            .filter(|part| part.dir == dir)
            .map(|part| part.rows)
            .unwrap_or(0);
        Ok(self.row_cap.saturating_sub(used).max(1).min(self.row_cap))
    }

    fn append(&self, dir: &str, batch: &RecordBatch) -> Result<(), FilterError> {
        let mut open = self.open.lock().expect("writer lock");
        let same = open.as_ref().is_some_and(|part| part.dir == dir);
        if !same {
            if let Some(part) = open.take() {
                close_part(part)?;
            }
            *open = Some(self.open_part(dir)?);
        }
        let part = open.as_mut().expect("part just opened");
        part.writer.write(batch).map_err(|error| FilterError::Io {
            message: format!("write {}: {error}", part.path),
        })?;
        part.rows += batch.num_rows();
        if part.rows >= self.row_cap {
            close_part(open.take().expect("open part"))?;
        }
        Ok(())
    }

    fn open_part(&self, dir: &str) -> Result<OpenPart, FilterError> {
        let index = self.next_index.fetch_add(1, Ordering::Relaxed);
        let name = format!("{}-{index:06}.parquet", self.part_prefix);
        let path = self.storage.join_path(dir, &name);
        // `OutputSpool` writes the file in place locally and uploads on close
        // when `path` is `s3://` or `gs://`. The same type the parquet sinks use.
        let spool = OutputSpool::create(&path, Arc::clone(&self.storage)).map_err(|error| {
            FilterError::Io {
                message: format!("create {path}: {error}"),
            }
        })?;
        let writer = ArrowWriter::try_new(
            spool,
            Arc::clone(&self.written_schema),
            Some(self.props.clone()),
        )
        .map_err(|error| FilterError::Io {
            message: format!("open writer {path}: {error}"),
        })?;
        self.files_written.fetch_add(1, Ordering::Relaxed);
        self.opened.lock().expect("opened parts").push(path.clone());
        Ok(OpenPart {
            dir: dir.to_string(),
            path,
            writer,
            rows: 0,
        })
    }
}

struct OpenPart {
    dir: String,
    path: String,
    writer: ArrowWriter<OutputSpool>,
    rows: usize,
}

fn close_part(part: OpenPart) -> Result<(), FilterError> {
    let path = part.path;
    let spool = part.writer.into_inner().map_err(|error| FilterError::Io {
        message: format!("close {path}: {error}"),
    })?;
    spool.finish().map_err(|error| FilterError::Io {
        message: format!("publish {path}: {error}"),
    })?;
    Ok(())
}

/// Refuse `append-skip-existing` before a session opens.
///
/// A mismatch returns `Err`, and [`crate::run`] writes a failed sidecar when
/// the session is already open. That document records the scheme this attempt
/// refused, so the check has to run first. Other write modes do not consult
/// the recorded scheme.
pub fn refuse_incompatible_scheme(
    output: &str,
    layout: &OutputLayout,
    write_mode: WriteMode,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<(), FilterError> {
    if write_mode == WriteMode::AppendSkipExisting {
        refuse_scheme_mismatch(output, layout, storage)?;
    }
    Ok(())
}

/// Apply write mode once per output directory, before any worker writes.
///
/// The returned set is the directories workers may write. A skipped
/// directory is absent. Two input partitions that share an output key are
/// one entry.
///
/// `append-skip-existing` also refuses a `--partition-by` that differs from
/// the scheme already on `output`, in [`refuse_incompatible_scheme`], before
/// this function runs. Skip is per directory of the requested scheme, so a
/// different scheme would leave the old tree in place and write a second one
/// beside it. `error-if-exists` and `overwrite` do not consult the recorded
/// scheme: they decide per directory of the scheme this run writes.
pub fn preflight_outputs(
    output: &str,
    layout: &OutputLayout,
    partitions: &[crate::plan::InputPartition],
    write_mode: WriteMode,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<std::collections::HashSet<String>, FilterError> {
    let mut dirs = std::collections::BTreeSet::new();
    for partition in partitions {
        let keys = output_keys(
            layout,
            &partition.sample_set_id,
            &partition.phenotype_id,
            &partition.chrom,
        );
        dirs.insert(partition_dir(storage, output, &keys)?);
    }
    let mut allowed = std::collections::HashSet::new();
    for dir in dirs {
        let action =
            apply_write_mode(storage, &dir, write_mode).map_err(|error| FilterError::Io {
                message: error.to_string(),
            })?;
        if action == WriteModeAction::Proceed {
            allowed.insert(dir);
        }
    }
    Ok(allowed)
}

/// Hive columns this run will place in the path, comma-separated.
///
/// An empty string is a flat directory. Order is the path order.
fn requested_scheme(layout: &OutputLayout) -> String {
    layout.partition_columns().join(",")
}

/// Refuse `append-skip-existing` when `output` already holds a different scheme.
///
/// A Hive directory under the root is the scheme, unless the root also holds
/// parquet files: that mix is two schemes, and skip-existing cannot continue
/// either. The walk follows the written path: at each directory it takes the
/// first unused column that has a `<column>=` child, then descends. Canonical
/// column order only breaks a tie when one directory holds several unused
/// column children. A root whose only parquet is flat has no Hive
/// directory, so the scheme is `partition_by` from the newest non-failed
/// `gwas_filter_run` sidecar, ordered by `created_at`. An empty root is not a
/// mismatch. A sidecar that does not parse is skipped. A listing or read
/// failure is an error: the scheme could not be read, so skip-existing does
/// not guess.
fn refuse_scheme_mismatch(
    output: &str,
    layout: &OutputLayout,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<(), FilterError> {
    let Some(existing) = recorded_scheme(output, storage)? else {
        return Ok(());
    };
    let requested = requested_scheme(layout);
    if existing == requested {
        return Ok(());
    }
    Err(FilterError::PartitionSchemeMismatch {
        existing,
        requested,
    })
}

fn recorded_scheme(
    output: &str,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<Option<String>, FilterError> {
    let children = storage
        .list_directory(output)
        .map_err(|error| FilterError::Io {
            message: format!("list {output}: {error}"),
        })?;
    let hive = hive_scheme(output, &children, storage)?;
    let flat = children.iter().any(|name| name.ends_with(".parquet"));
    match (hive, flat) {
        (Some(_), true) => Err(FilterError::AmbiguousOutputScheme {
            path: output.to_string(),
        }),
        (Some(scheme), false) => Ok(Some(scheme)),
        (None, false) => Ok(None),
        (None, true) => scheme_from_sidecar(output, storage),
    }
}

/// Hive columns from the root down, in the order the directories were written.
///
/// `--partition-by` is the path order, so `chrom,phenotype_id` is a different
/// scheme from `phenotype_id,chrom`. At each directory the next column is the
/// first child whose name is `<column>=` for a column not already used.
/// `metadata/` and part files are not columns. `None` means the root has no
/// Hive directory.
fn hive_scheme(
    root: &str,
    children: &[String],
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<Option<String>, FilterError> {
    let mut unused = vec![SAMPLE_SET_ID, PHENOTYPE_ID, CHROM];
    let mut scheme = Vec::new();
    let mut parent = root.to_string();
    let mut entries = children.to_vec();
    loop {
        let Some((index, name)) = next_hive_child(&entries, &unused) else {
            break;
        };
        scheme.push(unused.remove(index));
        parent = storage.join_path(&parent, &name);
        entries = storage
            .list_directory(&parent)
            .map_err(|error| FilterError::Io {
                message: format!("list {parent}: {error}"),
            })?;
    }
    if scheme.is_empty() {
        Ok(None)
    } else {
        Ok(Some(scheme.join(",")))
    }
}

/// First unused column that has a `<column>=` child, and that child's name.
fn next_hive_child(entries: &[String], unused: &[&str]) -> Option<(usize, String)> {
    unused.iter().enumerate().find_map(|(index, column)| {
        let prefix = format!("{column}=");
        entries
            .iter()
            .find(|name| name.starts_with(&prefix))
            .map(|name| (index, name.clone()))
    })
}

/// `partition_by` from the newest non-failed `gwas_filter_run` sidecar.
///
/// Newest is the greatest `created_at`. Filenames are not write order: the
/// default run id is a UUID. A failed sidecar records the scheme this attempt
/// refused, so it is skipped. A sidecar that does not parse, or that has no
/// `partition_by`, is skipped. None of them recording a scheme is not a
/// mismatch. A listing or read failure is returned: absence is an empty list,
/// and a probe that cannot look must not be treated as absence.
fn scheme_from_sidecar(
    output: &str,
    storage: &dyn empiroar_storage::StorageBackend,
) -> Result<Option<String>, FilterError> {
    let metadata = storage.join_path(output, METADATA_DIR);
    let names = storage
        .list_directory(&metadata)
        .map_err(|error| FilterError::Io {
            message: format!("list {metadata}: {error}"),
        })?;
    let mut newest: Option<(String, String)> = None;
    for name in names {
        if !(name.starts_with("gwas_filter_run__") && name.ends_with(".jsonl")) {
            continue;
        }
        let path = storage.join_path(&metadata, &name);
        let bytes = storage.read_file(&path).map_err(|error| FilterError::Io {
            message: format!("read {path}: {error}"),
        })?;
        let Some(document) = serde_json::from_slice::<serde_json::Value>(&bytes).ok() else {
            continue;
        };
        if document.get("status").and_then(|status| status.as_str()) == Some("failed") {
            continue;
        }
        let Some(scheme) = partition_by_value(&document) else {
            continue;
        };
        let created_at = document
            .get("created_at")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string();
        let replace = newest
            .as_ref()
            .is_none_or(|(previous, _)| created_at > *previous);
        if replace {
            newest = Some((created_at, scheme));
        }
    }
    Ok(newest.map(|(_, scheme)| scheme))
}

/// Normalize a recorded `partition_by` to the layout's comma-separated columns.
///
/// The CLI stores the raw flag, so `"phenotype_id, chrom"` is the same scheme
/// as `phenotype_id,chrom`. A value that is not a string does not record a scheme.
fn partition_by_value(document: &serde_json::Value) -> Option<String> {
    let entries = document.get("parameter_resolution")?.as_array()?;
    entries.iter().find_map(|entry| {
        if entry.get("name")?.as_str()? != "partition_by" {
            return None;
        }
        let raw = entry.get("value")?.as_str()?;
        Some(normalize_scheme(raw))
    })
}

fn normalize_scheme(raw: &str) -> String {
    raw.split(',')
        .map(str::trim)
        .filter(|column| !column.is_empty())
        .collect::<Vec<_>>()
        .join(",")
}

/// A delete of an object that is already gone.
///
/// [`empiroar_storage::error_is_not_found`] matches both a local
/// [`std::io::ErrorKind::NotFound`] and `object_store::Error::NotFound`. A
/// path that contains `404` is not absence: object-store puts that path in
/// `Display` for a permission failure too.
fn is_absent(error: &(dyn std::error::Error + 'static)) -> bool {
    empiroar_storage::error_is_not_found(error)
}

fn partition_dir(
    storage: &dyn empiroar_storage::StorageBackend,
    output: &str,
    keys: &[(&str, &str)],
) -> Result<String, FilterError> {
    let mut dir = output.to_string();
    for (column, value) in keys {
        let segment = build_partition_segment(column, value).map_err(|error| FilterError::Io {
            message: format!("partition {column}={value}: {error}"),
        })?;
        dir = storage.join_path(&dir, &segment);
    }
    Ok(dir)
}

/// `(column, value)` pairs for the output path, in layout order.
///
/// `sample_set_id` is empty on a meta partition. The layout check refuses that
/// column for a meta tree before a worker reaches this match.
pub fn output_keys<'a>(
    layout: &'a OutputLayout,
    sample_set_id: &'a str,
    phenotype_id: &'a str,
    chrom: &'a str,
) -> Vec<(&'a str, &'a str)> {
    layout
        .partition_columns()
        .iter()
        .map(|column| {
            let value = match column.as_str() {
                "sample_set_id" => sample_set_id,
                "phenotype_id" => phenotype_id,
                "chrom" => chrom,
                other => panic!("layout accepted a partition column the plan rejected: {other}"),
            };
            (column.as_str(), value)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    /// `remove_file` reports the object gone, which is what GCS returns for a
    /// DELETE of a part that is already absent.
    struct DeleteNotFound;

    impl empiroar_storage::StorageBackend for DeleteNotFound {
        fn exists(&self, _: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn list_directory(
            &self,
            _: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
        fn is_directory(&self, _: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn create_dir_all(&self, _: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn remove_dir_all(&self, _: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if path.ends_with("missing.parquet") {
                // The shape GCS returns: object_store::Error, not io::Error.
                return Err(object_store::Error::NotFound {
                    path: path.into(),
                    source: object_store::Error::Generic {
                        store: "memory",
                        source: "no data".into(),
                    }
                    .into(),
                }
                .into());
            }
            if path.ends_with("denied.parquet") {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("delete {path}: phenotype_404"),
                )
                .into());
            }
            Ok(())
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(
            &self,
            _: &str,
            _: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn read_file(&self, _: &str) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            Err("unused".into())
        }
        fn copy_file_from_local(
            &self,
            _: &std::path::Path,
            _: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn copy_file_to_local(
            &self,
            _: &str,
            _: &std::path::Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn file_exists(&self, _: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn file_size(&self, _: &str) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
            Ok(0)
        }
        fn join_path(&self, base: &str, child: &str) -> String {
            format!("{base}/{child}")
        }
        fn has_parquet_files(
            &self,
            _: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn list_all_objects_with_prefix(
            &self,
            _: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn discard_of_a_missing_part_continues_and_keeps_a_real_delete_error() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "p_value",
            DataType::Float64,
            true,
        )]));
        let props = crate::encoding::spark_safe_writer_props(schema.as_ref(), 10);
        let sink = SparkSafeSink::new(
            "out",
            OutputLayout::from_physical(Arc::clone(&schema)),
            props.clone(),
            0,
            10,
            Arc::new(DeleteNotFound),
            Arc::new(std::collections::HashSet::new()),
        );
        sink.record_opened("out/missing.parquet");
        sink.record_opened("out/kept.parquet");
        sink.discard_attempt()
            .expect("a 404 does not fail the discard");

        let denied = SparkSafeSink::new(
            "out",
            OutputLayout::from_physical(schema),
            props,
            1,
            10,
            Arc::new(DeleteNotFound),
            Arc::new(std::collections::HashSet::new()),
        );
        denied.record_opened("out/missing.parquet");
        denied.record_opened("out/denied.parquet");
        denied.record_opened("out/later.parquet");
        let error = denied.discard_attempt().expect_err("permission");
        assert!(error.to_string().contains("denied.parquet"), "{error}");
        assert!(!error.to_string().contains("NotFound"), "{error}");
    }
}
