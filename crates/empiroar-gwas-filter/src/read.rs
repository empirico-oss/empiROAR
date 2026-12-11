//! One input Hive directory at a time.
//!
//! Files in the directory are opened one at a time. A row group is skipped
//! only when its headline minimum is strictly above the threshold: every
//! value then fails `headline <= threshold`. The headline column is
//! `p_value` on a GWAS tree and `meta_p_value` on a meta tree. Each decoded
//! batch is filtered and handed to the sink, then dropped. A directory is
//! never collected into one frame.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, DictionaryArray, PrimitiveArray, Scalar, StringArray,
};
use arrow::compute::kernels::cmp::lt_eq;
use arrow::compute::{and, cast, filter_record_batch, is_not_null};
use arrow::datatypes::{DataType, Float64Type, Int32Type, Schema};
use arrow::record_batch::RecordBatch;
use object_store::ObjectStore;
use parquet::arrow::arrow_reader::{ArrowPredicateFn, ParquetRecordBatchReaderBuilder, RowFilter};
use parquet::arrow::async_reader::{ParquetRecordBatchStreamBuilder, SpawnedReader};
use parquet::arrow::ProjectionMask;
use parquet::file::statistics::Statistics;
use polars::prelude::{
    BooleanChunked, ChunkedArray, DataFrame, Float32Type as PolarsF32, Float64Type as PolarsF64,
    Int32Type as PolarsI32, Int64Type as PolarsI64, IntoSeries, NewChunkedArray, PlSmallStr,
    Series, StringChunked, UInt32Type as PolarsU32, UInt64Type as PolarsU64,
};

use crate::derived::{self, DerivedBounds};
use crate::error::FilterError;
use crate::funnel::{headline_p, p_at, DroppedErrorCount, PartitionFunnel, ScanOutcome};
use crate::plan::{storage_for, InputPartition};
use crate::predicate::{RowPredicate, WHERE_GRAMMAR};

/// Rows requested from the parquet reader. Larger than the 1024 default so
/// `--where` planning and writer appends are not one call per thousand rows.
/// The sink still rolls at its own row cap.
const SCAN_BATCH_ROWS: usize = 65_536;

/// Scan `partition` and call `on_batch` for each non-empty surviving batch.
///
/// `physical` is the in-file schema the sink expects. Identity columns the
/// input path encoded, and that this schema still contains, are filled from
/// `partition`. Columns that the output path will carry are absent from
/// `physical` and are not added here.
pub fn scan_partition(
    partition: &InputPartition,
    predicate: &RowPredicate,
    physical: &Schema,
    bounds: DerivedBounds,
    hit_thresholds: &[(String, f64)],
    mut on_batch: impl FnMut(RecordBatch) -> Result<(), FilterError>,
) -> Result<ScanOutcome, FilterError> {
    let files = parquet_files(&partition.path)?;
    if files.is_empty() {
        return Err(FilterError::Io {
            message: format!("no parquet files in {}", partition.path),
        });
    }
    let remote = files.iter().any(|path| empiroar_storage::is_remote(path));
    // One store for the input root. Keys passed to the reader are relative to
    // that root, the same contract locus discovery uses. Building the client
    // before the accepted-policy check would skip the named failure.
    let store = if remote {
        Some(remote_store(&partition.input_root)?)
    } else {
        None
    };
    let hit_keys: Vec<String> = hit_thresholds
        .iter()
        .map(|(token, _)| token.clone())
        .collect();
    let mut funnel = PartitionFunnel::new(partition, &hit_keys);
    let mut rows = 0u64;
    for path in files {
        rows += if let Some(store) = &store {
            scan_remote(
                store,
                &path,
                &partition.input_root,
                partition,
                predicate,
                physical,
                bounds,
                hit_thresholds,
                &mut funnel,
                &mut on_batch,
            )?
        } else {
            scan_file(
                &path,
                partition,
                predicate,
                physical,
                bounds,
                hit_thresholds,
                &mut funnel,
                &mut on_batch,
            )?
        };
    }
    let _ = rows;
    Ok(ScanOutcome { funnel })
}

fn scan_file(
    path: &str,
    partition: &InputPartition,
    predicate: &RowPredicate,
    physical: &Schema,
    bounds: DerivedBounds,
    hit_thresholds: &[(String, f64)],
    funnel: &mut PartitionFunnel,
    on_batch: &mut impl FnMut(RecordBatch) -> Result<(), FilterError>,
) -> Result<u64, FilterError> {
    let builder = open_local(path)?;
    let metadata = builder.metadata().clone();
    let headline =
        headline_column(&metadata, partition.kind.p_value_column()).ok_or_else(|| {
            FilterError::Io {
                message: format!("{path} has no {} column", partition.kind.p_value_column()),
            }
        })?;
    let keep = row_groups_that_can_match(&metadata, headline, predicate.threshold());
    funnel.add_file_rows(file_row_count(&metadata));
    if let Some(with_p) = rows_with_finite_p(&metadata, headline) {
        funnel.note_rows_with_p(with_p);
    }
    // Pruned groups never reach the row filter. Their finite-p error rows
    // still sit in the statistics seed and have to leave the count here.
    let pruned_errors = pruned_error_rows(path, &metadata, headline, &keep)?;
    funnel.note_dropped_errors(pruned_errors);
    let dropped_errors = DroppedErrorCount::new();
    let row_filter =
        retention_row_filter(&metadata, headline, predicate.threshold(), &dropped_errors);
    let reader = builder
        .with_row_groups(keep)
        .with_row_filter(row_filter)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|error| FilterError::Io {
            message: format!("open reader {path}: {error}"),
        })?;
    let mut rows = 0u64;
    for batch in reader {
        let batch = batch.map_err(|error| FilterError::Io {
            message: format!("decode {path}: {error}"),
        })?;
        rows += emit_batch(
            &batch,
            partition,
            predicate,
            physical,
            bounds,
            hit_thresholds,
            funnel,
            on_batch,
        )?;
    }
    funnel.note_dropped_errors(dropped_errors.get());
    Ok(rows)
}

/// Row groups that may contain a kept row.
///
/// A group is skippable only when its minimum is present and strictly above
/// the inclusive threshold. Missing statistics, or an all-null column, are
/// read so the row filter can drop nulls itself.
fn row_groups_that_can_match(
    metadata: &parquet::file::metadata::ParquetMetaData,
    column: usize,
    threshold: f64,
) -> Vec<usize> {
    (0..metadata.num_row_groups())
        .filter(|group| {
            let Some(stats) = metadata.row_group(*group).column(column).statistics() else {
                return true;
            };
            match stats.min_value() {
                Some(min) => min <= threshold,
                None => true,
            }
        })
        .collect()
}

fn headline_column(
    metadata: &parquet::file::metadata::ParquetMetaData,
    name: &str,
) -> Option<usize> {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| column.name() == name)
}

fn file_row_count(metadata: &parquet::file::metadata::ParquetMetaData) -> u64 {
    (0..metadata.num_row_groups())
        .map(|group| metadata.row_group(group).num_rows() as u64)
        .sum()
}

fn rows_with_finite_p(
    metadata: &parquet::file::metadata::ParquetMetaData,
    column: usize,
) -> Option<u64> {
    let mut present = 0u64;
    for group in 0..metadata.num_row_groups() {
        let stats = metadata.row_group(group).column(column).statistics()?;
        let nulls = stats.null_count_opt()?;
        present += metadata.row_group(group).num_rows() as u64 - nulls;
    }
    Some(present)
}

/// Keep `p <= threshold` and count finite-p error rows the cut drops.
///
/// File statistics cannot see `error_kind`. `note_rows_with_p` starts
/// `rows_without_error` at `rows_with_p`. This predicate sees every row the
/// reader evaluates, including rows it then drops. The caller subtracts
/// `dropped` after the reader finishes. Survivors are subtracted by
/// `observe_survivors`, so they are not counted here.
fn retention_row_filter(
    metadata: &parquet::file::metadata::ParquetMetaData,
    headline: usize,
    threshold: f64,
    dropped: &DroppedErrorCount,
) -> RowFilter {
    let schema_descr = metadata.file_metadata().schema_descr_ptr();
    let error_leaf = error_kind_column(metadata);
    let leaves: Vec<usize> = [Some(headline), error_leaf].into_iter().flatten().collect();
    let projection = ProjectionMask::leaves(schema_descr.as_ref(), leaves);
    let dropped = dropped.clone();
    let column_name = metadata
        .file_metadata()
        .schema_descr()
        .column(headline)
        .name()
        .to_string();
    RowFilter::new(vec![Box::new(ArrowPredicateFn::new(
        projection,
        move |batch| {
            let mask = headline_mask(&batch, threshold, &column_name)?;
            if let Some(error) = batch.column_by_name("error_kind") {
                let mut errors = 0u64;
                for index in 0..batch.num_rows() {
                    if !mask.value(index) && !error.is_null(index) {
                        let p = batch.column_by_name(&column_name);
                        let finite = p.is_some_and(|column| !column.is_null(index));
                        if finite {
                            errors += 1;
                        }
                    }
                }
                dropped.add(errors);
            }
            Ok(mask)
        },
    ))])
}

fn error_kind_column(metadata: &parquet::file::metadata::ParquetMetaData) -> Option<usize> {
    metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| column.name() == "error_kind")
}

fn pruned_error_rows(
    path: &str,
    metadata: &parquet::file::metadata::ParquetMetaData,
    headline: usize,
    keep: &[usize],
) -> Result<u64, FilterError> {
    let pruned: Vec<usize> = (0..metadata.num_row_groups())
        .filter(|group| !keep.contains(group))
        .collect();
    if pruned.is_empty() {
        return Ok(0);
    }
    let Some(error_leaf) = error_kind_column(metadata) else {
        return Ok(0);
    };
    let file = std::fs::File::open(path).map_err(|error| FilterError::Io {
        message: format!("open {path}: {error}"),
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|error| FilterError::Io {
            message: format!("read {path}: {error}"),
        })?;
    let schema_descr = metadata.file_metadata().schema_descr_ptr();
    let projection = ProjectionMask::leaves(schema_descr.as_ref(), [headline, error_leaf]);
    let reader = builder
        .with_row_groups(pruned)
        .with_projection(projection)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|error| FilterError::Io {
            message: format!("open pruned reader {path}: {error}"),
        })?;
    let mut errors = 0u64;
    for batch in reader {
        let batch = batch.map_err(|error| FilterError::Io {
            message: format!("decode pruned {path}: {error}"),
        })?;
        errors += finite_p_errors(&batch)?;
    }
    Ok(errors)
}

fn finite_p_errors(batch: &RecordBatch) -> Result<u64, FilterError> {
    let Some(error) = batch.column_by_name("error_kind") else {
        return Ok(0);
    };
    let p = batch
        .column(0)
        .as_primitive_opt::<Float64Type>()
        .map(|array| array.clone())
        .or_else(|| {
            batch
                .column(0)
                .as_primitive_opt::<arrow::datatypes::Float32Type>()
                .map(|array| {
                    cast(array, &DataType::Float64)
                        .expect("float32 p casts")
                        .as_primitive::<Float64Type>()
                        .clone()
                })
        });
    let Some(p) = p else {
        return Ok(0);
    };
    let mut errors = 0u64;
    for index in 0..batch.num_rows() {
        if p.is_valid(index) && !error.is_null(index) {
            errors += 1;
        }
    }
    Ok(errors)
}

/// Filter, project, append derived columns, and count the written rows.
#[allow(clippy::too_many_arguments)]
fn emit_batch(
    batch: &RecordBatch,
    partition: &InputPartition,
    predicate: &RowPredicate,
    physical: &Schema,
    bounds: DerivedBounds,
    hit_thresholds: &[(String, f64)],
    funnel: &mut PartitionFunnel,
    on_batch: &mut impl FnMut(RecordBatch) -> Result<(), FilterError>,
) -> Result<u64, FilterError> {
    // The parquet row filter already dropped null and above-threshold p.
    // Error rows above that cut are subtracted from `DroppedErrorCount`
    // after the reader finishes. This pass subtracts every surviving error
    // row, including one `--where` later drops.
    funnel.observe_survivors(batch)?;
    let filtered = apply_where(batch, predicate)?;
    if filtered.num_rows() == 0 {
        return Ok(0);
    }
    let projected = project_physical(&filtered, partition, physical)?;
    let written = derived::append_columns(&projected, bounds)?;
    count_kept(&written, hit_thresholds, funnel)?;
    let rows = written.num_rows() as u64;
    on_batch(written)?;
    Ok(rows)
}

fn count_kept(
    batch: &RecordBatch,
    hit_thresholds: &[(String, f64)],
    funnel: &mut PartitionFunnel,
) -> Result<(), FilterError> {
    let p_name = if batch.column_by_name("meta_p_value").is_some() {
        "meta_p_value"
    } else {
        "p_value"
    };
    let p = headline_p(batch, p_name)?;
    let passes = batch
        .column_by_name("passes_mac")
        .ok_or_else(|| FilterError::Io {
            message: "written batch is missing passes_mac".into(),
        })?;
    for index in 0..batch.num_rows() {
        let Some(value) = p_at(&p, index) else {
            continue;
        };
        let mac = passes.is_valid(index) && passes.as_boolean().value(index);
        funnel.observe_kept(value, mac, hit_thresholds);
    }
    Ok(())
}

fn headline_mask(
    batch: &RecordBatch,
    threshold: f64,
    column: &str,
) -> Result<BooleanArray, arrow::error::ArrowError> {
    let values = batch.column(0);
    let values = match values.data_type() {
        DataType::Float64 => Arc::clone(values),
        DataType::Float32 => cast(values, &DataType::Float64)?,
        other => {
            return Err(arrow::error::ArrowError::InvalidArgumentError(format!(
                "{column} must be Float64 or Float32, got {other}"
            )))
        }
    };
    let present = is_not_null(values.as_ref())?;
    let bound = Scalar::new(arrow::array::Float64Array::from(vec![threshold]));
    let within = lt_eq(&values.as_primitive::<Float64Type>(), &bound)?;
    and(&present, &within)
}

fn apply_where(batch: &RecordBatch, predicate: &RowPredicate) -> Result<RecordBatch, FilterError> {
    let Some(expr) = predicate.where_expr() else {
        return Ok(batch.clone());
    };
    let frame = projected_frame(batch, predicate.referenced_columns())?;
    let series = RowPredicate::evaluate(expr, &frame)?;
    let mask = boolean_mask(&series)?;
    filter_record_batch(batch, &mask).map_err(|error| FilterError::Io {
        message: format!("--where: {error}"),
    })
}

/// Columns the expression names, as one Polars frame.
///
/// Unnamed columns stay in the Arrow batch and are filtered by the mask.
/// `Series::from_arrow` takes Polars' own Arrow fork, a different crate from
/// the arrays this scan decodes, so the named columns are copied. That copy
/// is the expression width, not the ~40-column GWAS batch.
fn projected_frame(batch: &RecordBatch, names: &[String]) -> Result<DataFrame, FilterError> {
    let mut columns = Vec::with_capacity(names.len());
    for name in names {
        let array = batch.column_by_name(name).ok_or_else(|| FilterError::Io {
            message: format!("input batch is missing column {name}"),
        })?;
        let schema = batch.schema();
        let field = schema
            .field_with_name(name)
            .map_err(|error| FilterError::Io {
                message: error.to_string(),
            })?;
        columns.push(series_from_arrow(name, field.data_type(), array)?.into());
    }
    DataFrame::new_infer_height(columns).map_err(|error| FilterError::Io {
        message: format!("--where frame: {error}"),
    })
}

fn series_from_arrow(
    name: &str,
    data_type: &DataType,
    array: &ArrayRef,
) -> Result<Series, FilterError> {
    let name = PlSmallStr::from(name);
    // Polars 0.46 has no series for UInt16. Meta `n_studies` is that type.
    // UInt32 holds every UInt16 value, so the comparison is unchanged.
    if matches!(data_type, DataType::UInt16) {
        let widened = cast(array, &DataType::UInt32).map_err(|error| FilterError::Io {
            message: format!("--where cannot convert {name} (UInt16): {error}"),
        })?;
        return Ok(numeric_series::<arrow::datatypes::UInt32Type, PolarsU32>(
            name, &widened,
        ));
    }
    let series = match data_type {
        DataType::Utf8 => {
            StringChunked::from_iter_options(name, utf8_values(array.as_string::<i32>()))
                .into_series()
        }
        DataType::Float64 => ChunkedArray::<PolarsF64>::from_iter_options(
            name,
            opt_values(array.as_primitive::<Float64Type>()),
        )
        .into_series(),
        DataType::Float32 => ChunkedArray::<PolarsF32>::from_iter_options(
            name,
            opt_values(array.as_primitive::<arrow::datatypes::Float32Type>()),
        )
        .into_series(),
        DataType::UInt32 => numeric_series::<arrow::datatypes::UInt32Type, PolarsU32>(name, array),
        DataType::UInt64 => numeric_series::<arrow::datatypes::UInt64Type, PolarsU64>(name, array),
        DataType::Int32 => numeric_series::<arrow::datatypes::Int32Type, PolarsI32>(name, array),
        DataType::Int64 => numeric_series::<arrow::datatypes::Int64Type, PolarsI64>(name, array),
        DataType::Boolean => {
            BooleanChunked::from_iter_options(name, bool_values(array.as_boolean())).into_series()
        }
        other => {
            return Err(FilterError::Io {
                message: format!("--where cannot convert {name} ({other})"),
            })
        }
    };
    Ok(series)
}

/// A boolean series as an Arrow mask. Nulls drop the row.
///
/// A null-free chunk's packed bits are copied as a buffer. A series with
/// nulls is expanded once; that path is the comparison against a null cell.
fn boolean_mask(series: &Series) -> Result<BooleanArray, FilterError> {
    let chunked = series.bool().map_err(|error| FilterError::InvalidWhere {
        message: format!("{WHERE_GRAMMAR}: expression returned {error}"),
    })?;
    let mut chunks = Vec::with_capacity(chunked.chunks().len());
    for chunk in chunked.downcast_iter() {
        chunks.push(boolean_chunk(
            chunk.values().as_slice(),
            chunk.validity().map(|bitmap| bitmap.as_slice()),
        ));
    }
    if chunks.len() == 1 {
        return Ok(chunks.pop().expect("one chunk"));
    }
    arrow::compute::concat(
        &chunks
            .iter()
            .map(|chunk| chunk as &dyn Array)
            .collect::<Vec<_>>(),
    )
    .and_then(|array| {
        array
            .as_boolean_opt()
            .cloned()
            .ok_or_else(|| arrow::error::ArrowError::InvalidArgumentError("boolean mask".into()))
    })
    .map_err(|error| FilterError::InvalidWhere {
        message: format!("{WHERE_GRAMMAR}: mask: {error}"),
    })
}

fn boolean_chunk(values: BitmapSlice<'_>, validity: Option<BitmapSlice<'_>>) -> BooleanArray {
    let (bytes, offset, length) = values;
    let values =
        arrow::buffer::BooleanBuffer::new(arrow::buffer::Buffer::from(bytes), offset, length);
    let validity = validity.map(|(bytes, offset, length)| {
        arrow::buffer::NullBuffer::new(arrow::buffer::BooleanBuffer::new(
            arrow::buffer::Buffer::from(bytes),
            offset,
            length,
        ))
    });
    BooleanArray::new(values, validity)
}

type BitmapSlice<'a> = (&'a [u8], usize, usize);

fn utf8_values(array: &arrow::array::StringArray) -> impl Iterator<Item = Option<&str>> + '_ {
    (0..array.len()).map(|index| array.is_valid(index).then(|| array.value(index)))
}

fn bool_values(array: &arrow::array::BooleanArray) -> impl Iterator<Item = Option<bool>> + '_ {
    (0..array.len()).map(|index| array.is_valid(index).then(|| array.value(index)))
}

fn numeric_series<A, P>(name: PlSmallStr, array: &ArrayRef) -> Series
where
    A: arrow::datatypes::ArrowPrimitiveType,
    P: polars::prelude::PolarsNumericType,
    ChunkedArray<P>: NewChunkedArray<P, A::Native> + IntoSeries,
{
    ChunkedArray::<P>::from_iter_options(name, opt_values(array.as_primitive::<A>())).into_series()
}

fn opt_values<T: arrow::datatypes::ArrowPrimitiveType>(
    array: &arrow::array::PrimitiveArray<T>,
) -> impl Iterator<Item = Option<T::Native>> + '_
where
    T::Native: Copy,
{
    (0..array.len()).map(|index| array.is_valid(index).then(|| array.value(index)))
}

fn project_physical(
    batch: &RecordBatch,
    partition: &InputPartition,
    physical: &Schema,
) -> Result<RecordBatch, FilterError> {
    let mut columns = Vec::with_capacity(physical.fields().len());
    for field in physical.fields() {
        let array = match field.name().as_str() {
            "sample_set_id" if !partition.sample_set_id.is_empty() => {
                string_column(&partition.sample_set_id, batch.num_rows())
            }
            "phenotype_id" => string_column(&partition.phenotype_id, batch.num_rows()),
            "chrom" => string_column(&partition.chrom, batch.num_rows()),
            name => batch
                .column_by_name(name)
                .cloned()
                .ok_or_else(|| FilterError::Io {
                    message: format!("input batch is missing column {name}"),
                })?,
        };
        columns.push(array);
    }
    RecordBatch::try_new(Arc::new(physical.clone()), columns).map_err(|error| FilterError::Io {
        message: format!("project output batch: {error}"),
    })
}

/// One dictionary value, cast to the Utf8 field the physical schema declares.
///
/// The dictionary stores the string once. The cast is what `RecordBatch::try_new`
/// requires: a dictionary array does not match `DataType::Utf8`.
fn string_column(value: &str, rows: usize) -> ArrayRef {
    let keys = PrimitiveArray::<Int32Type>::from_value(0, rows);
    let values: ArrayRef = Arc::new(StringArray::from(vec![value]));
    let dict = DictionaryArray::<Int32Type>::try_new(keys, values).expect("one dictionary value");
    cast(&dict, &DataType::Utf8).expect("dictionary of one Utf8 value casts to Utf8")
}

fn open_local(path: &str) -> Result<ParquetRecordBatchReaderBuilder<std::fs::File>, FilterError> {
    let file = std::fs::File::open(path).map_err(|error| FilterError::Io {
        message: format!("open {path}: {error}"),
    })?;
    ParquetRecordBatchReaderBuilder::try_new(file).map_err(|error| FilterError::Io {
        message: format!("read {path}: {error}"),
    })
}

/// One prefixed store for the input root.
///
/// The accepted storage policy is acquired before the client is built, matching
/// [`ParquetFileLoader::from_root_path`](empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader::from_root_path).
/// Keys handed to the reader are relative to this root. Passing the full object
/// key into a store already prefixed with that key asks for the key twice.
fn remote_store(input_root: &str) -> Result<Arc<dyn ObjectStore>, FilterError> {
    let location = empiroar_storage::parse_remote(input_root).ok_or_else(|| FilterError::Io {
        message: format!("{input_root} is not a gs:// or s3:// URI"),
    })?;
    let _runtime = empiroar_storage::storage_runtime().map_err(|error| FilterError::Io {
        message: error.to_string(),
    })?;
    empiroar_storage::build_prefixed_object_store(
        &location,
        empiroar_storage::default_client_options(),
    )
    .map_err(|error| FilterError::Io {
        message: format!("object store for {input_root}: {error}"),
    })
}

/// Object key of `file` relative to `input_root`.
///
/// `input_root` is the URI the prefixed store already wraps. The remainder is
/// what [`ObjectStoreParquetReader`](empiroar_genotype_io::parquet_async::ObjectStoreParquetReader)
/// must request.
pub(crate) fn root_relative_key(input_root: &str, file: &str) -> Result<String, FilterError> {
    let root = input_root.trim_end_matches('/');
    let file = file.trim_end_matches('/');
    let relative = file
        .strip_prefix(root)
        .and_then(|rest| rest.strip_prefix('/'))
        .filter(|rest| !rest.is_empty());
    relative.map(str::to_string).ok_or_else(|| FilterError::Io {
        message: format!("{file} is not under input root {input_root}"),
    })
}

/// Scan one `gs://` or `s3://` object through the discovery reader.
///
/// `store` is the input-root store from [`remote_store`]. The reader path is
/// the key relative to that root. The footer is one ranged read; the stream
/// then ranges the column chunks of the row groups [`row_groups_that_can_match`]
/// kept. This is not a second cloud client and not a whole-object download.
fn scan_remote(
    store: &Arc<dyn ObjectStore>,
    path: &str,
    input_root: &str,
    partition: &InputPartition,
    predicate: &RowPredicate,
    physical: &Schema,
    bounds: DerivedBounds,
    hit_thresholds: &[(String, f64)],
    funnel: &mut PartitionFunnel,
    on_batch: &mut impl FnMut(RecordBatch) -> Result<(), FilterError>,
) -> Result<u64, FilterError> {
    let relative = root_relative_key(input_root, path)?;
    let runtime = empiroar_storage::storage_runtime().map_err(|error| FilterError::Io {
        message: error.to_string(),
    })?;
    scan_remote_on(
        runtime,
        store,
        &relative,
        path,
        partition,
        predicate,
        physical,
        bounds,
        hit_thresholds,
        funnel,
        on_batch,
    )
}

fn scan_remote_on(
    runtime: &empiroar_storage::StorageRuntime,
    store: &Arc<dyn ObjectStore>,
    relative: &str,
    path: &str,
    partition: &InputPartition,
    predicate: &RowPredicate,
    physical: &Schema,
    bounds: DerivedBounds,
    hit_thresholds: &[(String, f64)],
    funnel: &mut PartitionFunnel,
    on_batch: &mut impl FnMut(RecordBatch) -> Result<(), FilterError>,
) -> Result<u64, FilterError> {
    let threshold = predicate.threshold();
    let store_for_pruned = Arc::clone(store);
    runtime.block_on(async {
        let reader = SpawnedReader::new(
            empiroar_genotype_io::parquet_async::ObjectStoreParquetReader::new(
                Arc::clone(store),
                object_store::path::Path::from(relative),
            ),
            runtime.handle().clone(),
        );
        let builder = ParquetRecordBatchStreamBuilder::new(reader)
            .await
            .map_err(|error| FilterError::Io {
                message: format!("parquet metadata for {path}: {error}"),
            })?;
        let metadata = builder.metadata().clone();
        let column_name = partition.kind.p_value_column().to_string();
        let headline = headline_column(&metadata, &column_name).ok_or_else(|| FilterError::Io {
            message: format!("{path} has no {column_name} column"),
        })?;
        let keep = row_groups_that_can_match(&metadata, headline, threshold);
        funnel.add_file_rows(file_row_count(&metadata));
        if let Some(with_p) = rows_with_finite_p(&metadata, headline) {
            funnel.note_rows_with_p(with_p);
        }
        let pruned_errors = pruned_error_rows_remote(
            runtime,
            &store_for_pruned,
            relative,
            &metadata,
            headline,
            &keep,
        )
        .await?;
        funnel.note_dropped_errors(pruned_errors);
        let dropped_errors = DroppedErrorCount::new();
        let row_filter = retention_row_filter(&metadata, headline, threshold, &dropped_errors);
        let mut stream = builder
            .with_row_groups(keep)
            .with_row_filter(row_filter)
            .with_batch_size(SCAN_BATCH_ROWS)
            .build()
            .map_err(|error| FilterError::Io {
                message: format!("open stream {path}: {error}"),
            })?;
        let mut rows = 0u64;
        while let Some(batch) = futures::StreamExt::next(&mut stream).await {
            let batch = batch.map_err(|error| FilterError::Io {
                message: format!("decode {path}: {error}"),
            })?;
            rows += emit_batch(
                &batch,
                partition,
                predicate,
                physical,
                bounds,
                hit_thresholds,
                funnel,
                on_batch,
            )?;
        }
        funnel.note_dropped_errors(dropped_errors.get());
        Ok(rows)
    })
}

async fn pruned_error_rows_remote(
    runtime: &empiroar_storage::StorageRuntime,
    store: &Arc<dyn ObjectStore>,
    relative: &str,
    metadata: &parquet::file::metadata::ParquetMetaData,
    headline: usize,
    keep: &[usize],
) -> Result<u64, FilterError> {
    let pruned: Vec<usize> = (0..metadata.num_row_groups())
        .filter(|group| !keep.contains(group))
        .collect();
    if pruned.is_empty() {
        return Ok(0);
    }
    let Some(error_leaf) = error_kind_column(metadata) else {
        return Ok(0);
    };
    let reader = SpawnedReader::new(
        empiroar_genotype_io::parquet_async::ObjectStoreParquetReader::new(
            Arc::clone(store),
            object_store::path::Path::from(relative),
        ),
        runtime.handle().clone(),
    );
    let builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(|error| FilterError::Io {
            message: format!("pruned metadata {relative}: {error}"),
        })?;
    let schema_descr = metadata.file_metadata().schema_descr_ptr();
    let projection = ProjectionMask::leaves(schema_descr.as_ref(), [headline, error_leaf]);
    let mut stream = builder
        .with_row_groups(pruned)
        .with_projection(projection)
        .with_batch_size(SCAN_BATCH_ROWS)
        .build()
        .map_err(|error| FilterError::Io {
            message: format!("open pruned stream {relative}: {error}"),
        })?;
    let mut errors = 0u64;
    while let Some(batch) = futures::StreamExt::next(&mut stream).await {
        let batch = batch.map_err(|error| FilterError::Io {
            message: format!("decode pruned {relative}: {error}"),
        })?;
        errors += finite_p_errors(&batch)?;
    }
    Ok(errors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::InputPartition;
    use arrow::array::Float64Array;
    use arrow::datatypes::{Field, Schema};
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
    use parquet::arrow::ArrowWriter;
    use std::sync::Mutex;

    /// Records every key the reader asks the inner store for.
    struct RecordingStore {
        inner: InMemory,
        keys: Mutex<Vec<String>>,
    }

    impl std::fmt::Display for RecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RecordingStore")
        }
    }

    impl std::fmt::Debug for RecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RecordingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RecordingStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.keys.lock().expect("keys").push(location.to_string());
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            self.keys.lock().expect("keys").push(location.to_string());
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::RenameOptions,
        ) -> object_store::Result<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    fn hive_bytes() -> bytes::Bytes {
        // Derived MAC columns are appended on every surviving batch, so the
        // fixture carries the allele counts that computation reads.
        let schema = Arc::new(Schema::new(vec![
            Field::new("p_value", DataType::Float64, true),
            Field::new("n_alt_alleles", DataType::UInt32, true),
            Field::new("n_ref_alleles", DataType::UInt32, true),
            Field::new("min_cell_count", DataType::UInt32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(vec![Some(0.01)])),
                Arc::new(arrow::array::UInt32Array::from(vec![Some(40)])),
                Arc::new(arrow::array::UInt32Array::from(vec![Some(60)])),
                Arc::new(arrow::array::UInt32Array::from(vec![Some(11)])),
            ],
        )
        .unwrap();
        let mut buffer = Vec::new();
        {
            let mut writer = ArrowWriter::try_new(&mut buffer, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        bytes::Bytes::from(buffer)
    }

    #[test]
    fn remote_scan_requests_the_root_relative_hive_key() {
        let root = "s3://bucket/gwas/out";
        let relative = "sample_set_id=ss/phenotype_id=pheno/chrom=1/part-000.parquet";
        let file = format!("{root}/{relative}");
        let key = format!("gwas/out/{relative}");
        let recording = Arc::new(RecordingStore {
            inner: InMemory::new(),
            keys: Mutex::new(Vec::new()),
        });
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("test runtime");
        runtime
            .block_on(recording.put(&ObjectPath::from(key.as_str()), hive_bytes().into()))
            .expect("put hive object");
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::prefix::PrefixStore::new(
            recording.clone() as Arc<dyn ObjectStore>,
            ObjectPath::from("gwas/out"),
        ));
        let partition = InputPartition {
            path: format!("{root}/sample_set_id=ss/phenotype_id=pheno/chrom=1"),
            input_root: root.to_string(),
            kind: crate::kind::ResultKind::Gwas,
            sample_set_id: "ss".into(),
            phenotype_id: "pheno".into(),
            chrom: "1".into(),
        };
        let predicate = RowPredicate::compile(
            &empiroar_gwas::results_repo::gwas_results_schema(),
            1.0,
            None,
            &[],
        )
        .unwrap();
        let physical = Arc::new(Schema::new(vec![
            Field::new("p_value", DataType::Float64, true),
            Field::new("n_alt_alleles", DataType::UInt32, true),
            Field::new("n_ref_alleles", DataType::UInt32, true),
            Field::new("min_cell_count", DataType::UInt32, true),
        ]));
        let mut funnel = PartitionFunnel::new(&partition, &[]);
        let rows = scan_remote_on(
            &runtime,
            &store,
            relative,
            &file,
            &partition,
            &predicate,
            physical.as_ref(),
            DerivedBounds {
                mac_min: 20,
                mcc_min: 10,
            },
            &[],
            &mut funnel,
            &mut |_batch| Ok(()),
        )
        .unwrap_or_else(|error| panic!("root-relative read: {error}"));
        assert_eq!(rows, 1);
        let keys = recording.keys.lock().expect("keys").clone();
        assert!(
            keys.iter().any(|seen| seen == &key),
            "reader must request {key}, got {keys:?}"
        );
        assert!(
            keys.iter().all(|seen| !seen.contains("gwas/out/gwas/out")),
            "reader doubled the prefix: {keys:?}"
        );
    }

    #[test]
    fn root_relative_key_strips_only_the_input_root() {
        let root = "gs://bucket/gwas/out";
        let file = "gs://bucket/gwas/out/sample_set_id=ss/part-0.parquet";
        assert_eq!(
            root_relative_key(root, file).unwrap(),
            "sample_set_id=ss/part-0.parquet"
        );
        // The old join handed the full object key to a store already prefixed
        // with that key. PrefixStore then asked for the key twice.
        let doubled = format!(
            "{}/{}",
            "gwas/out/sample_set_id=ss/part-0.parquet", "gwas/out/sample_set_id=ss/part-0.parquet"
        );
        assert_ne!(root_relative_key(root, file).unwrap(), doubled);
    }
}

fn parquet_files(dir: &str) -> Result<Vec<String>, FilterError> {
    let storage = storage_for(dir)?;
    let mut files = Vec::new();
    let entries = storage
        .list_directory(dir)
        .map_err(|error| FilterError::Io {
            message: format!("list {dir}: {error}"),
        })?;
    for name in entries {
        if name.ends_with(".parquet") {
            files.push(storage.join_path(dir, &name));
        }
    }
    files.sort();
    Ok(files)
}

trait StatsMin {
    fn min_value(&self) -> Option<f64>;
}

impl StatsMin for Statistics {
    fn min_value(&self) -> Option<f64> {
        match self {
            Statistics::Double(stats) => stats.min_opt().copied(),
            Statistics::Float(stats) => stats.min_opt().map(|value| *value as f64),
            _ => None,
        }
    }
}
