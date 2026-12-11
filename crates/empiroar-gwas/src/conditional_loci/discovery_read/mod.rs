//! Significant-variant reads for locus discovery.
//!
//! Lists one target's partitioned GWAS output and decodes only the rows that
//! pass the locus p-value threshold. Local files use the synchronous reader;
//! remote files prune row groups and range-read the surviving column chunks.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{
    Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, UInt32Array,
};
use log::debug;
use object_store::ObjectStore;
use parquet::arrow::ProjectionMask;
use parquet::schema::types::SchemaDescriptor;
use rayon::prelude::*;

use empiroar_core::chromosome::selection::{ChromosomeSelection, ChromosomeSelectionError};
use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_genotype_io::row_group_pruning;
use empiroar_storage::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
use empiroar_storage::{partition_columns, partition_encoding, StorageBackend};

use super::{
    LeadCandidate, DISCOVERY_FILE_CONCURRENCY, DISCOVERY_PROJECTION_COLUMNS, P_VALUE_COLUMN,
};

/// Read every significant `(variant_id, chrom, position, p_value)` for the
/// target from the partitioned GWAS output.
pub(super) fn read_significant_candidates(
    gwas_output: &str,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
    phenotype_id: &str,
    target_chromosomes: &[String],
    p_threshold: f64,
) -> Result<Vec<LeadCandidate>, Box<dyn Error>> {
    let matched = matched_partition_files(
        gwas_output,
        storage,
        sample_set_id,
        phenotype_id,
        target_chromosomes,
    )?;
    let source = CandidateSource::open(gwas_output)?;
    source.read_candidates(&matched, p_threshold)
}

/// One GWAS result file selected for discovery.
#[derive(Debug)]
pub(super) struct MatchedFile {
    /// Chromosome recovered from the partition path.
    chrom: String,
    /// Path relative to the GWAS output root, i.e. what the reader opens.
    relative_path: String,
}

/// The root-relative Hive prefix that holds one target's result files:
/// `sample_set_id=<s>/phenotype_id=<p>`.
///
/// Built from [`partition_columns::gwas_partition_column_names`] rather than a
/// hand-written format string, because the order is what makes the prefix match:
/// the writer emits `sample_set_id`, then `phenotype_id`, then `chrom`, and a
/// prefix listing those in any other order matches zero objects and reports
/// itself as "no GWAS Parquet files found" rather than as a bad prefix.
///
/// `chrom` is deliberately *not* appended even when `target_chromosomes` is set:
/// one listing of the target's subtree returns at most 24 chromosomes' files, so
/// per-chromosome prefixes would trade one LIST for up to 24 to save nothing.
pub(super) fn target_partition_prefix(
    sample_set_id: &str,
    phenotype_id: &str,
) -> Result<String, Box<dyn Error>> {
    let columns = partition_columns::gwas_partition_column_names();
    let mut segments = Vec::with_capacity(2);
    for (column, value) in columns.iter().zip([sample_set_id, phenotype_id]) {
        // The writer builds its path segments with this same function, so a
        // value that cannot appear on disk (empty, or out-of-charset) fails here
        // with its own name instead of silently listing nothing.
        segments.push(
            partition_encoding::build_partition_segment(column, value).map_err(
                |e| -> Box<dyn Error> {
                    format!("cannot build a discovery listing prefix: {e}").into()
                },
            )?,
        );
    }
    Ok(segments.join("/"))
}

/// List the target's partition subtree and return its Parquet files, in a
/// deterministic order.
///
/// A local recursive walk returns `read_dir` order (filesystem-, not
/// name-ordered), so the sort is what makes the file list -- and every log line
/// and candidate list derived from it -- byte-for-byte reproducible across runs
/// on the same tree. The discovered *loci* do not depend on it: see
/// [`super::discover_from_candidates`], which groups through a `BTreeMap` and orders
/// candidates by a total `(p_value, position, variant_id)` key.
pub(super) fn matched_partition_files(
    gwas_output: &str,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
    phenotype_id: &str,
    target_chromosomes: &[String],
) -> Result<Vec<MatchedFile>, Box<dyn Error>> {
    let partition_prefix = target_partition_prefix(sample_set_id, phenotype_id)?;
    let list_prefix = format!("{}/{}", gwas_output.trim_end_matches('/'), partition_prefix);
    // Listed paths come back relative to `list_prefix`, so they are rejoined to
    // the partition prefix: `parse_partition_path` needs all three partition
    // segments, and the reader resolves paths against the output root.
    let listed =
        storage
            .list_all_objects_with_prefix(&list_prefix)
            .map_err(|e| -> Box<dyn Error> {
                format!("failed to list objects under '{list_prefix}': {e}").into()
            })?;

    let mut matched: Vec<MatchedFile> = Vec::new();
    for relative in listed {
        if !relative.ends_with(".parquet") {
            continue;
        }
        let root_relative = format!("{partition_prefix}/{relative}");
        let Some(parsed) = parse_partition_path(&root_relative) else {
            continue;
        };
        // The prefix already pins these two; re-checking costs nothing and keeps
        // a store that ignores the prefix (or a hand-placed stray file) from
        // being attributed to this target.
        if parsed.sample_set_id != sample_set_id || parsed.phenotype_id != phenotype_id {
            continue;
        }
        matched.push(MatchedFile {
            chrom: parsed.chrom,
            relative_path: root_relative,
        });
    }
    if matched.is_empty() {
        // Names the prefix that was actually listed, not the output root: the
        // listing is narrow now, so "nothing under the root" would be a claim
        // this code never checked.
        return Err(format!(
            "no GWAS Parquet files found for sample_set_id='{sample_set_id}', \
             phenotype_id='{phenotype_id}' under '{list_prefix}'"
        )
        .into());
    }
    let requested = resolve_requested_chromosomes(target_chromosomes, &matched)?;
    if !requested.is_all() {
        matched.retain(|file| requested.as_slice().contains(&file.chrom));
    }
    matched.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    debug!(
        "Locus discovery: {} Parquet files under '{}'",
        matched.len(),
        list_prefix
    );
    Ok(matched)
}

/// Canonicalize `target_chromosomes` and check each named chromosome against
/// the partitions this target actually has, so a name with no partition (or an
/// alias spelling the exact match below would skip) is refused rather than
/// narrowing the discovery silently. An empty request means every partition.
fn resolve_requested_chromosomes(
    target_chromosomes: &[String],
    partitions: &[MatchedFile],
) -> Result<ChromosomeSelection, Box<dyn Error>> {
    let present: Vec<String> = partitions.iter().map(|file| file.chrom.clone()).collect();
    ChromosomeSelection::parse(target_chromosomes.iter().map(String::as_str))
        .map_err(ChromosomeSelectionError::from)
        .and_then(|selection| selection.resolve(&present))
        .map_err(|err| format!("--target-chromosomes: {err}").into())
}

/// Where discovery reads Parquet from.
///
/// The two arms exist because the cost model differs, not because the APIs do:
/// a remote read pays per byte and per request, so it prunes row groups and
/// range-reads only the surviving column chunks; a local read is served from an
/// open `File` through the page cache, so it keeps the simpler synchronous
/// reader and takes only the decode saving.
pub(super) enum CandidateSource {
    Local(ParquetFileLoader),
    Remote(Arc<dyn ObjectStore>),
}

impl CandidateSource {
    /// Dispatch on `gwas_output`'s scheme, mirroring
    /// `ParquetFileLoader::from_root_path`: a remote root builds a bucket-scoped
    /// store wrapped so keys are relative to the root's prefix (the same
    /// root-relative paths [`matched_partition_files`] returns); anything else
    /// reads the local filesystem.
    pub(super) fn open(gwas_output: &str) -> Result<Self, Box<dyn Error>> {
        match empiroar_storage::parse_remote(gwas_output) {
            Some(location) => {
                let store = empiroar_storage::build_prefixed_object_store(
                    &location,
                    empiroar_storage::default_client_options(),
                )
                .map_err(|e| -> Box<dyn Error> {
                    format!("object store for '{gwas_output}': {e}").into()
                })?;
                Ok(CandidateSource::remote(store))
            }
            None => Ok(CandidateSource::Local(ParquetFileLoader::new_local(
                PathBuf::from(gwas_output),
            ))),
        }
    }

    /// The one constructor for the remote arm, so every remote discovery read is
    /// booked to [`s3_phases::DISCOVERY_ROW_GROUP`].
    ///
    /// Discovery holds its own store rather than a `ParquetFileLoader`, so it is
    /// not covered by the loader's phase and would otherwise be the one read path
    /// missing from an `s3-io-profiling` report. `observe` compiles in both
    /// feature arms; with the feature off it returns `store` unchanged.
    pub(super) fn remote(store: Arc<dyn ObjectStore>) -> Self {
        CandidateSource::Remote(
            S3IoProfiler::global().observe(store, s3_phases::DISCOVERY_ROW_GROUP),
        )
    }

    /// Read the significant rows of every matched file, in `files` order.
    pub(super) fn read_candidates(
        &self,
        files: &[MatchedFile],
        p_threshold: f64,
    ) -> Result<Vec<LeadCandidate>, Box<dyn Error>> {
        let per_file = match self {
            // Order-preserving by construction: rayon's `map`/`collect` over an
            // indexed parallel iterator yields results in input order.
            CandidateSource::Local(loader) => files
                .par_iter()
                .map(|file| read_file_local(loader, file, p_threshold))
                .collect::<Result<Vec<Vec<LeadCandidate>>, String>>()
                .map_err(|e| -> Box<dyn Error> { e.into() })?,
            CandidateSource::Remote(store) => read_files_remote(store, files, p_threshold)
                .map_err(|e| -> Box<dyn Error> { e.into() })?,
        };
        // Do not begin the inexpensive flattening/allocation phase after a
        // cancellation that arrived while the final file read completed.
        empiroar_core::cancel::check_cancelled()?;
        Ok(per_file.into_iter().flatten().collect())
    }
}

/// Preserve the canonical cancellation message when a cancellation crosses a
/// `String`-error boundary (Rayon or futures streams).
fn check_cancelled_string() -> Result<(), String> {
    empiroar_core::cancel::check_cancelled().map_err(|error| error.to_string())
}

/// The file-leaf indices one file's read needs.
///
/// Row-group statistics are indexed by the file's leaf order (which is also what
/// [`ProjectionMask::leaves`] takes), so both the projection and the pruning are
/// resolved from the parquet schema descriptor rather than from the Arrow schema:
/// the two agree for the flat GWAS results schema, but only one of them is what
/// `RowGroupMetaData::column` is indexed by.
pub(super) struct DiscoveryLeaves {
    /// Leaves to project, in [`DISCOVERY_PROJECTION_COLUMNS`] order.
    projected: Vec<usize>,
    /// Leaf of [`P_VALUE_COLUMN`], the one column whose statistics prune.
    p_value: usize,
}

impl DiscoveryLeaves {
    /// Resolve every leaf by column name.
    ///
    /// By name rather than by position within `projected`: an index into
    /// [`DISCOVERY_PROJECTION_COLUMNS`] would still compile, and still resolve to
    /// *some* column, if that list were reordered -- which would prune on the
    /// wrong statistics instead of failing.
    pub(super) fn resolve(schema: &SchemaDescriptor, relative_path: &str) -> Result<Self, String> {
        let leaf_of = |name: &str| schema.columns().iter().position(|c| c.name() == name);
        let projected = empiroar_sumstats::columns::resolve_columns(
            relative_path,
            DISCOVERY_PROJECTION_COLUMNS.iter().copied(),
            leaf_of,
        )
        .map_err(|error| error.to_string())?;
        let p_value = leaf_of(P_VALUE_COLUMN).expect("p_value is a discovery column");
        Ok(Self { projected, p_value })
    }

    /// Row groups whose statistics leave open the possibility of a hit.
    ///
    /// Only the `p_value` criterion is passed: discovery's only spatial
    /// restriction is the chromosome, which the partition path has already
    /// applied, so there is no position window and no reason to resolve
    /// `position`'s leaf for the pruning.
    fn admitted_row_groups(
        &self,
        metadata: &parquet::file::metadata::ParquetMetaData,
        p_threshold: f64,
    ) -> Vec<usize> {
        row_group_pruning::admitted_row_groups(
            metadata.row_groups(),
            None,
            Some(self.p_value),
            None,
            Some(p_threshold),
        )
    }
}

/// Read one file from the local filesystem.
///
/// Errors are `String` rather than `Box<dyn Error>` so they cross the rayon and
/// `buffer_unordered` boundaries (both need `Send`); every message already names
/// the file, so nothing is lost by flattening the chain.
fn read_file_local(
    loader: &ParquetFileLoader,
    file: &MatchedFile,
    p_threshold: f64,
) -> Result<Vec<LeadCandidate>, String> {
    // This is the Rayon task entry checkpoint. A task may have been queued
    // before another task noticed cancellation.
    check_cancelled_string()?;
    let relative_path = file.relative_path.as_str();
    let builder = loader
        .open_builder(relative_path)
        .map_err(|e| format!("open_builder('{relative_path}'): {e}"))?;
    check_cancelled_string()?;
    let leaves = DiscoveryLeaves::resolve(builder.parquet_schema(), relative_path)?;
    let admitted = leaves.admitted_row_groups(builder.metadata(), p_threshold);
    if admitted.is_empty() {
        return Ok(Vec::new());
    }
    let mask = ProjectionMask::leaves(builder.parquet_schema(), leaves.projected.clone());
    let reader = builder
        .with_projection(mask)
        .with_row_groups(admitted)
        .build()
        .map_err(|e| format!("build reader for '{relative_path}': {e}"))?;

    read_local_batches(reader, file, p_threshold)
}

pub(super) fn read_local_batches(
    reader: impl Iterator<Item = Result<RecordBatch, arrow::error::ArrowError>>,
    file: &MatchedFile,
    p_threshold: f64,
) -> Result<Vec<LeadCandidate>, String> {
    let mut out = Vec::new();
    check_cancelled_string()?;
    for batch in reader {
        let batch = batch.map_err(|e| format!("read batch '{}': {e}", file.relative_path))?;
        append_significant_rows(
            &batch,
            &file.chrom,
            p_threshold,
            &file.relative_path,
            &mut out,
        )?;
    }
    Ok(out)
}

/// Read every matched file from the object store, [`DISCOVERY_FILE_CONCURRENCY`]
/// at a time, and return per-file results in `files` order.
///
/// `buffer_unordered` yields in completion order, so the results are reassembled
/// by submission index. That is not what makes the loci deterministic -- they
/// already are, for the reasons in [`super::discover_from_candidates`] -- it is what
/// keeps the candidate list itself reproducible, so that discovery's logs and
/// any dump of its candidates do not reshuffle with the network's timing.
fn read_files_remote(
    store: &Arc<dyn ObjectStore>,
    files: &[MatchedFile],
    p_threshold: f64,
) -> Result<Vec<Vec<LeadCandidate>>, String> {
    use futures::stream::{self, StreamExt, TryStreamExt};

    let total = files.len();
    // The remote reads consume the accepted storage policy: the runtime
    // is built lazily, exactly once, and a missing acceptance fails by
    // name rather than building anything implicitly.
    let runtime = empiroar_storage::storage_runtime().map_err(|e| e.to_string())?;
    let completed: Vec<(usize, Vec<LeadCandidate>)> = runtime.block_on(async {
        stream::iter(files.iter().enumerate())
            .map(|(idx, file)| async move {
                let candidates = read_file_remote(store, file, p_threshold).await?;
                Ok::<_, String>((idx, candidates))
            })
            .buffer_unordered(DISCOVERY_FILE_CONCURRENCY)
            .try_collect()
            .await
    })?;

    let mut ordered: Vec<Option<Vec<LeadCandidate>>> = (0..total).map(|_| None).collect();
    for (idx, candidates) in completed {
        ordered[idx] = Some(candidates);
    }
    Ok(ordered
        .into_iter()
        .map(|slot| slot.expect("every submitted file index is filled or the read errored"))
        .collect())
}

/// Read one file from the object store: footer once, then the column chunks of
/// the row groups its `p_value` statistics could not rule out.
async fn read_file_remote(
    store: &Arc<dyn ObjectStore>,
    file: &MatchedFile,
    p_threshold: f64,
) -> Result<Vec<LeadCandidate>, String> {
    use futures::StreamExt;
    use object_store::path::Path as ObjectPath;
    use parquet::arrow::async_reader::SpawnedReader;
    use parquet::arrow::ParquetRecordBatchStreamBuilder;

    // This is the future entry checkpoint. Futures buffered before another
    // future observed cancellation should not issue a new object-store read.
    check_cancelled_string()?;
    let relative_path = file.relative_path.as_str();
    // The reader's spawn handle comes from the same lazily acquired shared
    // runtime as the batch driver above: one owner, one accepted policy.
    let runtime = empiroar_storage::storage_runtime().map_err(|e| e.to_string())?;
    let reader = SpawnedReader::new(
        empiroar_genotype_io::parquet_async::ObjectStoreParquetReader::new(
            Arc::clone(store),
            ObjectPath::from(relative_path),
        ),
        runtime.handle().clone(),
    );
    // The only footer fetch of this read. Everything below is derived from this
    // builder rather than from a second one, because re-opening would re-fetch
    // the footer -- on a file with statistics for many row groups that suffix is
    // larger than the column chunks a pruned read wants.
    let builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(|e| format!("parquet metadata for '{relative_path}': {e}"))?;
    check_cancelled_string()?;
    let leaves = DiscoveryLeaves::resolve(builder.parquet_schema(), relative_path)?;
    let admitted = leaves.admitted_row_groups(builder.metadata(), p_threshold);
    if admitted.is_empty() {
        // Every row group's minimum p-value is above the threshold: the footer
        // has answered the question, so no column chunk is fetched at all.
        return Ok(Vec::new());
    }
    let mask = ProjectionMask::leaves(builder.parquet_schema(), leaves.projected.clone());
    let mut stream = builder
        .with_projection(mask)
        .with_row_groups(admitted)
        .build()
        .map_err(|e| format!("build stream for '{relative_path}': {e}"))?;

    check_cancelled_string()?;
    let mut out = Vec::new();
    while let Some(batch) = stream.next().await {
        let batch = batch.map_err(|e| format!("read batch '{relative_path}': {e}"))?;
        append_significant_rows(&batch, &file.chrom, p_threshold, relative_path, &mut out)?;
    }
    Ok(out)
}

/// Append the rows of one decoded batch that pass the p-value threshold.
///
/// Shared by both read paths so the admission rule (finite, non-null,
/// `p <= threshold`) cannot drift between local and remote discovery. Row-group
/// pruning is a coarse filter over statistics; this is the exact one.
fn append_significant_rows(
    batch: &RecordBatch,
    chrom: &str,
    p_threshold: f64,
    relative_path: &str,
    out: &mut Vec<LeadCandidate>,
) -> Result<(), String> {
    let schema = batch.schema();
    let variant_idx = schema
        .index_of("genetic_entity_id")
        .map_err(|_| format!("'{relative_path}': missing genetic_entity_id after projection"))?;
    let position_idx = schema
        .index_of("position")
        .map_err(|_| format!("'{relative_path}': missing position after projection"))?;
    let p_value_idx = schema
        .index_of("p_value")
        .map_err(|_| format!("'{relative_path}': missing p_value after projection"))?;

    let variant_id = batch
        .column(variant_idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| format!("'{relative_path}': genetic_entity_id is not Utf8"))?;
    let position = PositionColumn::from_array(batch.column(position_idx), relative_path)?;
    let p_value = batch
        .column(p_value_idx)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| format!("'{relative_path}': p_value is not Float64"))?;

    for row in 0..batch.num_rows() {
        if p_value.is_null(row) {
            continue;
        }
        let p = p_value.value(row);
        if !p.is_finite() || p > p_threshold {
            continue;
        }
        out.push(LeadCandidate {
            variant_id: variant_id.value(row).to_string(),
            chrom: chrom.to_string(),
            position: position.value(row),
            p_value: p,
        });
    }
    Ok(())
}

/// Tolerate the historical UInt32/Int32/Int64 spellings of the `position`
/// column (mirrors the meta replay source's `PositionView`).
enum PositionColumn<'a> {
    UInt32(&'a UInt32Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
}

impl<'a> PositionColumn<'a> {
    fn from_array(array: &'a dyn Array, relative_path: &str) -> Result<Self, String> {
        if let Some(a) = array.as_any().downcast_ref::<UInt32Array>() {
            Ok(PositionColumn::UInt32(a))
        } else if let Some(a) = array.as_any().downcast_ref::<Int32Array>() {
            Ok(PositionColumn::Int32(a))
        } else if let Some(a) = array.as_any().downcast_ref::<Int64Array>() {
            Ok(PositionColumn::Int64(a))
        } else {
            Err(format!(
                "'{relative_path}': position column has unsupported type {:?}",
                array.data_type()
            ))
        }
    }

    fn value(&self, i: usize) -> u32 {
        match self {
            PositionColumn::UInt32(a) => a.value(i),
            PositionColumn::Int32(a) => a.value(i).max(0) as u32,
            PositionColumn::Int64(a) => a.value(i).max(0) as u32,
        }
    }
}

/// Parsed partition triple of a result file's path. The writer's layout order is
/// `sample_set_id=.../phenotype_id=.../chrom=...` (see
/// [`partition_columns::gwas_partition_column_names`]); this parser is
/// order-insensitive, but anything that builds a *prefix* is not.
pub(super) struct PartitionTriple {
    sample_set_id: String,
    chrom: String,
    phenotype_id: String,
}

pub(super) fn parse_partition_path(relative: &str) -> Option<PartitionTriple> {
    let mut sample_set_id: Option<&str> = None;
    let mut chrom: Option<&str> = None;
    let mut phenotype_id: Option<&str> = None;
    for segment in relative.split('/') {
        let Some((key, value)) = segment.split_once('=') else {
            continue;
        };
        if key == partition_columns::SAMPLE_SET_ID {
            sample_set_id = Some(value);
        } else if key == partition_columns::CHROM {
            chrom = Some(value);
        } else if key == partition_columns::PHENOTYPE_ID {
            phenotype_id = Some(value);
        }
    }
    Some(PartitionTriple {
        sample_set_id: sample_set_id?.to_string(),
        chrom: chrom?.to_string(),
        phenotype_id: phenotype_id?.to_string(),
    })
}

#[cfg(test)]
mod tests;
