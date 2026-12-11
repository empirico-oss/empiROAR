//! Projected GWAS Parquet reads for one cohort file.
//!
//! Opens one row group at a time, masks to the meta columns the schema
//! actually wrote, and returns bounded decoded batches plus the column plan
//! resolved once from that schema. Row iteration lives in
//! [`super::row_view`].

use std::error::Error;
use std::sync::Arc;

use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use parquet::arrow::ProjectionMask;
use parquet::file::statistics::Statistics;

use empiroar_genotype_io::genetic_entity_repo::{
    CachedParquetFooter, ParquetFileLoader, RowGroupBatchReader,
};

use super::{META_PROJECTION_COLUMNS, OPTIONAL_HEADLINE_COLUMNS};

/// Column positions of the projected meta columns within a `RecordBatch`,
/// resolved once per file. All batches from one file share the same schema,
/// so [`super::row_view::MetaArrowBatch::from_batch`] indexes columns positionally off this
/// plan instead of re-running one name->index hash lookup per column per
/// batch.
///
/// `p_value`, `error_kind`, and `chi_square` are `None` when the file schema
/// omitted them. That decision is per file, not per row.
#[derive(Clone, Copy)]
pub(super) struct MetaColumnPlan {
    pub(super) variant_id: usize,
    pub(super) position: usize,
    pub(super) p_value: Option<usize>,
    pub(super) error_kind: Option<usize>,
    pub(super) chi_square: Option<usize>,
    pub(super) beta: usize,
    pub(super) standard_error: usize,
    pub(super) regression_type: usize,
    pub(super) effect_allele: usize,
    pub(super) n_samples: usize,
    pub(super) n_cases: usize,
    pub(super) n_controls: usize,
    pub(super) n_alt_alleles: usize,
    pub(super) n_ref_alleles: usize,
    pub(super) n_alt_cases: usize,
    pub(super) n_alt_controls: usize,
    pub(super) n_ref_cases: usize,
    pub(super) n_ref_controls: usize,
    pub(super) min_cell_count: usize,
}

impl MetaColumnPlan {
    /// Resolve the projected column positions once from an Arrow schema whose
    /// fields are the required meta columns plus whichever of
    /// [`OPTIONAL_HEADLINE_COLUMNS`] the file actually wrote.
    pub(super) fn resolve(
        schema: &arrow::datatypes::Schema,
        relative_path: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let col = |name: &str| -> Result<usize, Box<dyn Error>> {
            schema.index_of(name).map_err(|_| -> Box<dyn Error> {
                format!(
                    "GWAS Parquet '{}' is missing meta-required column '{}'",
                    relative_path, name
                )
                .into()
            })
        };
        Ok(Self {
            variant_id: col("genetic_entity_id")?,
            position: col("position")?,
            p_value: schema.index_of("p_value").ok(),
            error_kind: schema.index_of("error_kind").ok(),
            chi_square: schema.index_of("chi_square").ok(),
            beta: col("beta")?,
            standard_error: col("standard_error")?,
            regression_type: col("regression_type")?,
            effect_allele: col("effect_allele")?,
            n_samples: col("n_samples")?,
            n_cases: col("n_cases")?,
            n_controls: col("n_controls")?,
            n_alt_alleles: col("n_alt_alleles")?,
            n_ref_alleles: col("n_ref_alleles")?,
            n_alt_cases: col("n_alt_cases")?,
            n_alt_controls: col("n_alt_controls")?,
            n_ref_cases: col("n_ref_cases")?,
            n_ref_controls: col("n_ref_controls")?,
            min_cell_count: col("min_cell_count")?,
        })
    }
}

/// Leaf indices of the meta columns this file wrote:
/// [`META_PROJECTION_COLUMNS`] plus [`OPTIONAL_HEADLINE_COLUMNS`].
///
/// Required columns stay a prefix. Headline columns are appended only when
/// the schema has them, so a reduced file is not a missing-column error.
fn meta_projection_indices(
    relative_path: &str,
    arrow_schema: &arrow::datatypes::Schema,
) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut indices = empiroar_sumstats::columns::resolve_columns(
        relative_path,
        META_PROJECTION_COLUMNS.iter().copied(),
        |name| arrow_schema.index_of(name).ok(),
    )
    .map_err(|error| -> Box<dyn Error> { error.to_string().into() })?;
    for name in OPTIONAL_HEADLINE_COLUMNS {
        if let Ok(index) = arrow_schema.index_of(name) {
            indices.push(index);
        }
    }
    Ok(indices)
}

/// One file opened for row-group replay.
///
/// Holds the footer discover fetched: each row-group open passes it back
/// into the loader, so the suffix is not fetched again. Row groups are not
/// position windows and are not sorted here.
pub(super) struct MetaRowGroupReader {
    relative_path: Arc<str>,
    footer: CachedParquetFooter,
    row_group_count: usize,
}

/// One decoded batch of one row group, plus the file's column plan.
///
/// Production row groups are about 1,048,576 rows. Replay decodes them a
/// bounded batch at a time, so a batch, not a group, is the resident unit.
pub(super) struct MetaRowGroupBatch {
    pub(super) batch: RecordBatch,
    pub(super) plan: MetaColumnPlan,
}

impl MetaRowGroupBatch {
    /// Smallest `position`, decoded the way the row view decodes it.
    pub(super) fn min_position(&self) -> Result<Option<u32>, Box<dyn Error>> {
        super::row_view::min_position(&self.batch, &self.plan)
    }
}

/// Open `relative_path` for row-group reads with the footer discover fetched.
///
/// The Arrow schema on `footer` is the unprojected file schema. It only
/// confirms the required columns exist before a data GET; the column plan
/// is resolved from each projected batch. A later row-group read passes
/// `footer.metadata()` back into the loader.
pub(super) fn open_meta_row_group_reader(
    relative_path: &str,
    footer: &CachedParquetFooter,
) -> Result<MetaRowGroupReader, Box<dyn Error>> {
    meta_projection_indices(relative_path, footer.arrow_schema().as_ref())?;
    Ok(MetaRowGroupReader {
        relative_path: Arc::from(relative_path),
        footer: footer.clone(),
        row_group_count: footer.metadata().num_row_groups(),
    })
}

impl MetaRowGroupReader {
    pub(super) fn row_group_count(&self) -> usize {
        self.row_group_count
    }

    pub(super) fn relative_path(&self) -> &str {
        &self.relative_path
    }

    /// Rows the footer records for one row group. Reads no column chunk.
    pub(super) fn row_group_rows(&self, index: usize) -> i64 {
        self.footer.metadata().row_group(index).num_rows()
    }

    /// Smallest `position` of one row group, when the footer proves it.
    ///
    /// Production GWAS files store chunk statistics. A `UInt32` column is
    /// physical `INT32` whose min the writer orders unsigned. A legacy signed
    /// column names the decoded min only when the whole group fits `u32`,
    /// because the row decode casts with `as`. `None` means the footer cannot
    /// name it, so the caller decodes the group. This does not read the
    /// column chunk.
    pub(super) fn row_group_min_position(&self, index: usize) -> Option<u32> {
        let field = self
            .footer
            .arrow_schema()
            .field_with_name("position")
            .ok()?;
        let metadata = self.footer.metadata();
        // Row-group chunks are indexed by Parquet leaf, not by Arrow field:
        // a nested column before `position` adds more than one leaf.
        let column = metadata
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|descriptor| descriptor.path().parts() == ["position"])?;
        let stats = metadata.row_group(index).column(column).statistics()?;
        if !stats.min_is_exact() {
            return None;
        }
        match (field.data_type(), stats) {
            (DataType::UInt32, Statistics::Int32(values)) => {
                values.min_opt().map(|min| *min as u32)
            }
            (DataType::Int32, Statistics::Int32(values)) => {
                values.min_opt().and_then(|min| u32::try_from(*min).ok())
            }
            (DataType::Int64, Statistics::Int64(values)) => {
                u32::try_from(*values.max_opt()?).ok()?;
                values.min_opt().and_then(|min| u32::try_from(*min).ok())
            }
            _ => None,
        }
    }

    /// Open one row group, decoded at most `batch_rows` rows per batch.
    ///
    /// The returned reader owns the Arrow decoder and does not borrow this
    /// reader. `cancel` is observed before the open and before each batch.
    pub(super) fn open_row_group<'c>(
        &self,
        index: usize,
        loader: &ParquetFileLoader,
        batch_rows: usize,
        cancel: Option<&'c CancelCheck<'c>>,
    ) -> Result<MetaRowGroupStream<'c>, Box<dyn Error>> {
        observe_cancel(cancel)?;
        let indices = meta_projection_indices(&self.relative_path, self.footer.arrow_schema())?;
        let mask = ProjectionMask::leaves(
            self.footer.metadata().file_metadata().schema_descr(),
            indices,
        );
        let reader = loader
            .open_row_group_reader(
                &self.relative_path,
                index,
                Some(self.footer.metadata()),
                mask,
                batch_rows,
            )
            .map_err(|e| -> Box<dyn Error> {
                format!("read row group {index} of '{}': {e}", self.relative_path).into()
            })?;
        Ok(MetaRowGroupStream {
            relative_path: Arc::clone(&self.relative_path),
            index,
            reader,
            cancel,
            plan: None,
        })
    }
}

/// One open row group. The stream keeps no decoded batch; the caller owns
/// each one [`Self::next_batch`] returns.
pub(super) struct MetaRowGroupStream<'c> {
    relative_path: Arc<str>,
    index: usize,
    reader: RowGroupBatchReader,
    cancel: Option<&'c CancelCheck<'c>>,
    plan: Option<MetaColumnPlan>,
}

/// Cancel probe a stream keeps. `Sync` so an open stream can move to the
/// thread that feeds it.
pub(super) type CancelCheck<'a> = dyn Fn() -> bool + Sync + 'a;

impl MetaRowGroupStream<'_> {
    /// Next projected batch of this group.
    ///
    /// `Ok(None)` ends the group. Cancel observed before the fetch drops the
    /// reader and returns [`empiroar_core::cancel::Cancelled`].
    pub(super) fn next_batch(&mut self) -> Result<Option<MetaRowGroupBatch>, Box<dyn Error>> {
        if observe_cancel(self.cancel).is_err() {
            return Err(Box::new(empiroar_core::cancel::Cancelled));
        }
        let batch = self.reader.next_batch().map_err(|e| -> Box<dyn Error> {
            format!(
                "read batch from row group {} of '{}': {e}",
                self.index, self.relative_path
            )
            .into()
        })?;
        let Some(batch) = batch else {
            return Ok(None);
        };
        // Positions are in the projected batch, not the file schema.
        if self.plan.is_none() {
            self.plan = Some(MetaColumnPlan::resolve(
                batch.schema().as_ref(),
                &self.relative_path,
            )?);
        }
        let Some(plan) = self.plan else {
            return Err("row-group column plan was not resolved".into());
        };
        Ok(Some(MetaRowGroupBatch { batch, plan }))
    }
}

fn observe_cancel(cancel: Option<&CancelCheck<'_>>) -> Result<(), Box<dyn Error>> {
    let cancelled = match cancel {
        Some(check) => check(),
        None => empiroar_core::cancel::is_cancelled(),
    };
    if cancelled {
        Err(Box::new(empiroar_core::cancel::Cancelled))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::recording_store::RecordingObjectStore;
    use super::super::row_view::MetaArrowBatch;
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Two row groups, optional headlines, and a legacy Int64 position. The
    /// reader decodes every row of both groups in file order, nulls included.
    #[test]
    fn row_group_reader_decodes_both_groups_in_file_order() {
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        write_two_group_fixture(dir.path(), relative);

        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let opened = open_local(&loader, relative).expect("row-group reader");
        assert_eq!(opened.row_group_count(), 2);
        let mut decoded = Vec::new();
        for index in 0..opened.row_group_count() {
            let mut stream = opened
                .open_row_group(index, &loader, 1_024, None)
                .expect("row group");
            while let Some(batch) = stream.next_batch().expect("batch") {
                decoded.extend(collect_rows(&batch.batch, &batch.plan));
            }
        }
        let summary: Vec<_> = decoded
            .iter()
            .map(|row| {
                (
                    row.variant_id.as_str(),
                    row.position,
                    row.beta_bits.is_some(),
                    row.chi_square_bits.is_some(),
                    row.unrecognized_error_kind,
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("chr1:10:A:G", 10, true, true, false),
                ("chr1:20:A:C", 20, false, false, true),
                ("chr1:30:T:G", 30, true, true, false),
                ("chr1:40:C:A", 40, false, false, true),
            ]
        );
    }

    /// A remote data GET for one requested row group is a range, not the object.
    #[test]
    fn row_group_reader_requests_one_remote_row_group_by_range() {
        crate::test_support::accept_test_storage_policy();
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        let bytes = write_two_group_fixture(dir.path(), relative);
        let store = RecordingObjectStore::new();
        store.object_len.store(bytes.len(), Ordering::SeqCst);
        empiroar_storage::storage_runtime()
            .expect("accepted policy")
            .block_on(object_store::ObjectStoreExt::put(
                store.inner.as_ref(),
                &object_store::path::Path::from(relative),
                bytes::Bytes::from(bytes).into(),
            ))
            .expect("stage object");
        let loader = ParquetFileLoader::new_remote(store.clone_store());
        let cached = loader.parquet_footer(relative).expect("footer range read");
        let suffix_gets = store.observed_gets().len();
        assert!(
            suffix_gets >= 1,
            "building the footer must fetch the suffix"
        );
        store.reset();
        let opened =
            open_meta_row_group_reader(relative, &cached).expect("reader from cached footer");
        assert!(
            store.observed_gets().is_empty(),
            "opening from a cached footer must not call parquet_footer"
        );
        let mut stream = opened
            .open_row_group(0, &loader, 1_024, None)
            .expect("one row group");
        let batch = stream.next_batch().expect("batch").expect("rows");
        drop(batch);
        drop(stream);
        let gets = store.observed_gets();
        assert!(
            !gets.is_empty(),
            "reading a row group must issue a data GET"
        );
        assert!(
            gets.iter().all(|get| !get.is_whole_object()),
            "a row-group data GET must not be the whole object: {gets:?}"
        );
        assert!(
            gets.iter().all(|get| get.bytes() < store.object_len()),
            "a row-group data GET must be smaller than the object: {gets:?}"
        );
    }

    /// A cancel observed after the first batch fails the next batch read and
    /// the next row-group open with `Cancelled`.
    #[test]
    fn row_group_reader_observes_cancel_before_each_batch_and_open() {
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        write_two_group_fixture(dir.path(), relative);
        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let opened = open_local(&loader, relative).expect("reader");
        let cancelled = AtomicBool::new(false);
        let probe = || cancelled.load(Ordering::SeqCst);
        let mut stream = opened
            .open_row_group(0, &loader, 1, Some(&probe))
            .expect("open before cancel");
        stream.next_batch().expect("batch").expect("first row");
        cancelled.store(true, Ordering::SeqCst);
        let is_cancel = |error: Box<dyn Error>| {
            error
                .downcast_ref::<empiroar_core::cancel::Cancelled>()
                .is_some()
        };
        assert!(is_cancel(
            stream.next_batch().err().expect("batch after cancel")
        ));
        assert!(is_cancel(
            opened
                .open_row_group(1, &loader, 1, Some(&probe))
                .err()
                .expect("open after cancel")
        ));
    }

    fn open_local(
        loader: &ParquetFileLoader,
        relative: &str,
    ) -> Result<MetaRowGroupReader, Box<dyn Error>> {
        let footer = loader.parquet_footer(relative).expect("footer");
        open_meta_row_group_reader(relative, &footer)
    }

    fn collect_rows(batch: &RecordBatch, plan: &MetaColumnPlan) -> Vec<DecodedMetaRow> {
        let view = MetaArrowBatch::from_batch(batch, plan).expect("view");
        let phenotype: Arc<str> = Arc::from("T2D");
        let chrom: Arc<str> = Arc::from("chr1");
        view.iter("EUR", &phenotype, &chrom)
            .map(DecodedMetaRow::from)
            .collect()
    }

    fn write_two_group_fixture(dir: &std::path::Path, relative: &str) -> Vec<u8> {
        write_two_group_fixture_with(dir, relative, &DataType::Int64, [[10, 20], [30, 40]])
    }

    /// Two row groups of two rows. `positions` are cast to `position_type`.
    fn write_two_group_fixture_with(
        dir: &std::path::Path,
        relative: &str,
        position_type: &DataType,
        positions: [[i64; 2]; 2],
    ) -> Vec<u8> {
        use arrow::array::{Float32Array, Float64Array, Int64Array, StringArray, UInt32Array};
        use arrow::datatypes::{Field, Schema};
        use parquet::basic::Compression;
        use parquet::file::properties::WriterProperties;

        let path = dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let fields = vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("position", position_type.clone(), false),
            Field::new("p_value", DataType::Float64, true),
            Field::new("error_kind", DataType::Utf8, true),
            Field::new("chi_square", DataType::Float64, true),
            Field::new("beta", DataType::Float32, true),
            Field::new("standard_error", DataType::Float32, true),
            Field::new("regression_type", DataType::Utf8, false),
            Field::new("effect_allele", DataType::Utf8, false),
            Field::new("n_samples", DataType::UInt32, false),
            Field::new("n_cases", DataType::UInt32, false),
            Field::new("n_controls", DataType::UInt32, false),
            Field::new("n_alt_alleles", DataType::UInt32, false),
            Field::new("n_ref_alleles", DataType::UInt32, false),
            Field::new("n_alt_cases", DataType::UInt32, false),
            Field::new("n_alt_controls", DataType::UInt32, false),
            Field::new("n_ref_cases", DataType::UInt32, false),
            Field::new("n_ref_controls", DataType::UInt32, false),
            Field::new("min_cell_count", DataType::UInt32, false),
        ];
        let schema = Arc::new(Schema::new(fields));
        let props = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_max_row_group_row_count(Some(2))
            .build();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        for (start, group_positions) in [0u32, 2].into_iter().zip(positions) {
            let ids: Vec<&str> = (start..start + 2)
                .map(|i| match i {
                    0 => "chr1:10:A:G",
                    1 => "chr1:20:A:C",
                    2 => "chr1:30:T:G",
                    _ => "chr1:40:C:A",
                })
                .collect();
            let positions =
                arrow::compute::cast(&Int64Array::from(group_positions.to_vec()), position_type)
                    .unwrap();
            let p_values = vec![Some(1e-4_f64), None];
            let kinds = vec![None, Some("not_a_real_kind")];
            let chi = vec![Some(12.0_f64), None];
            let beta = vec![Some(0.2_f32 + start as f32), None];
            let se = vec![Some(0.05_f32), Some(0.1)];
            let regression = vec!["ScoreTest", "FirthRegression"];
            let counts = UInt32Array::from(vec![10u32 + start, 11 + start]);
            let mut columns: Vec<Arc<dyn arrow::array::Array>> = vec![
                Arc::new(StringArray::from(ids)),
                positions,
                Arc::new(Float64Array::from(p_values)),
                Arc::new(StringArray::from(kinds)),
                Arc::new(Float64Array::from(chi)),
                Arc::new(Float32Array::from(beta)),
                Arc::new(Float32Array::from(se)),
                Arc::new(StringArray::from(regression)),
                Arc::new(StringArray::from(vec!["G", "G"])),
            ];
            for _ in 0..10 {
                columns.push(Arc::new(counts.clone()));
            }
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
            writer.write(&batch).unwrap();
        }
        writer.finish().unwrap();
        std::fs::read(&path).unwrap()
    }

    #[derive(Clone, Debug, PartialEq)]
    struct DecodedMetaRow {
        variant_id: String,
        position: u32,
        p_value_bits: u64,
        p_value_absent: bool,
        error_kind: Option<String>,
        unrecognized_error_kind: bool,
        chi_square_bits: Option<u64>,
        beta_bits: Option<u32>,
        se_bits: Option<u32>,
        regression_type: String,
        n_alt_cases: u32,
        min_cell_count: u32,
    }

    impl DecodedMetaRow {
        fn from(row: crate::meta::input_row::MetaInputRow<'_>) -> Self {
            Self {
                variant_id: row.variant_id.to_string(),
                position: row.position,
                p_value_bits: row.p_value.to_bits(),
                p_value_absent: row.p_value_absent,
                error_kind: row.error_kind.map(|kind| format!("{kind:?}")),
                unrecognized_error_kind: row.unrecognized_error_kind,
                chi_square_bits: row.chi_square.map(f64::to_bits),
                beta_bits: row.beta.map(f32::to_bits),
                se_bits: row.standard_error.map(f32::to_bits),
                regression_type: format!("{:?}", row.regression_type),
                n_alt_cases: row.n_alt_cases,
                min_cell_count: row.min_cell_count,
            }
        }
    }

    fn min_positions(position_type: &DataType, positions: [[i64; 2]; 2]) -> [Option<u32>; 2] {
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        write_two_group_fixture_with(dir.path(), relative, position_type, positions);
        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let footer = loader.parquet_footer(relative).expect("footer");
        let reader = open_meta_row_group_reader(relative, &footer).expect("reader");
        [0, 1].map(|index| reader.row_group_min_position(index))
    }

    /// The second group holds a position above `i32::MAX`. A signed order
    /// of the `INT32` bits would name it as the min instead of 7.
    #[test]
    fn footer_min_position_orders_a_uint32_column_unsigned() {
        let above_i32 = i64::from(i32::MAX) + 1;
        assert_eq!(
            min_positions(&DataType::UInt32, [[10, 20], [above_i32, 7]]),
            [Some(10), Some(7)]
        );
    }

    /// A struct column ahead of `position` adds two Parquet leaves for one
    /// Arrow field, so the Arrow field index of `position` names the struct's
    /// second leaf, whose min is 7 in both groups.
    #[test]
    fn footer_min_position_finds_the_position_leaf_behind_a_nested_column() {
        use arrow::array::{ArrayRef, Int32Array, StructArray};
        use arrow::datatypes::{Field, Fields, Schema};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::properties::WriterProperties;

        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        let bytes = write_two_group_fixture_with(
            dir.path(),
            relative,
            &DataType::UInt32,
            [[10, 20], [30, 40]],
        );
        let batch = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let leaves = Fields::from(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]);
        let leaf: ArrayRef = Arc::new(Int32Array::from(vec![7; batch.num_rows()]));
        let nested = StructArray::new(leaves.clone(), vec![Arc::clone(&leaf), leaf], None);
        let mut fields = batch.schema().fields().to_vec();
        fields.insert(
            1,
            Arc::new(Field::new("info", DataType::Struct(leaves), false)),
        );
        let mut columns = batch.columns().to_vec();
        columns.insert(1, Arc::new(nested));
        let schema = Arc::new(Schema::new(fields));
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let file = std::fs::File::create(dir.path().join(relative)).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
        writer
            .write(&RecordBatch::try_new(schema, columns).unwrap())
            .unwrap();
        writer.finish().unwrap();

        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let footer = loader.parquet_footer(relative).expect("footer");
        let reader = open_meta_row_group_reader(relative, &footer).expect("reader");
        assert_eq!(reader.row_group_count(), 2);
        assert_eq!(
            [0, 1].map(|index| reader.row_group_min_position(index)),
            [Some(10), Some(30)]
        );
    }

    #[test]
    fn footer_min_position_reads_a_legacy_int64_column_inside_u32() {
        assert_eq!(
            min_positions(&DataType::Int64, [[10, 20], [40, 30]]),
            [Some(10), Some(30)]
        );
        assert_eq!(
            min_positions(&DataType::Int64, [[10, 20], [30, i64::from(u32::MAX) + 1]]),
            [Some(10), None],
            "a value the row decode truncates is not a cursor"
        );
    }

    #[test]
    fn replay_names_missing_columns_of_a_subset_output() {
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        let path = dir.path().join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new(
                "genetic_entity_id",
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new("position", arrow::datatypes::DataType::UInt32, false),
        ]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow::array::StringArray::from(vec!["chr1:1:A:G"])),
                Arc::new(arrow::array::UInt32Array::from(vec![1u32])),
            ],
        )
        .unwrap();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let err = match open_local(&loader, relative) {
            Err(err) => err,
            Ok(_) => panic!("a subset file lacks beta"),
        };
        let message = err.to_string();
        assert!(
            message.contains("beta") && message.contains("--output-schema"),
            "{message}"
        );
    }

    /// A file that wrote every other required column and omitted
    /// `effect_allele` fails at open. Absence is not an old schema.
    #[test]
    fn a_file_missing_effect_allele_fails_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let relative = "sample_set_id=EUR/phenotype_id=T2D/chrom=chr1/data.parquet";
        let path = dir.path().join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new(
                "genetic_entity_id",
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new("position", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new("beta", arrow::datatypes::DataType::Float32, true),
            arrow::datatypes::Field::new(
                "standard_error",
                arrow::datatypes::DataType::Float32,
                true,
            ),
            arrow::datatypes::Field::new(
                "regression_type",
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new("n_samples", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new("n_cases", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new("n_controls", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new(
                "n_alt_alleles",
                arrow::datatypes::DataType::UInt32,
                false,
            ),
            arrow::datatypes::Field::new(
                "n_ref_alleles",
                arrow::datatypes::DataType::UInt32,
                false,
            ),
            arrow::datatypes::Field::new("n_alt_cases", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new(
                "n_alt_controls",
                arrow::datatypes::DataType::UInt32,
                false,
            ),
            arrow::datatypes::Field::new("n_ref_cases", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new(
                "n_ref_controls",
                arrow::datatypes::DataType::UInt32,
                false,
            ),
            arrow::datatypes::Field::new(
                "min_cell_count",
                arrow::datatypes::DataType::UInt32,
                false,
            ),
        ]));
        let n = 1;
        let counts = Arc::new(arrow::array::UInt32Array::from(vec![10u32; n]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow::array::StringArray::from(vec!["chr1:1:A:G"])),
                Arc::new(arrow::array::UInt32Array::from(vec![1u32])),
                Arc::new(arrow::array::Float32Array::from(vec![Some(0.1_f32)])),
                Arc::new(arrow::array::Float32Array::from(vec![Some(0.05_f32)])),
                Arc::new(arrow::array::StringArray::from(vec!["ScoreTest"])),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts.clone(),
                counts,
            ],
        )
        .unwrap();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        let loader = ParquetFileLoader::new_local(dir.path().to_path_buf());
        let err = match open_local(&loader, relative) {
            Err(err) => err,
            Ok(_) => panic!("a file without effect_allele must fail at open"),
        };
        let message = err.to_string();
        assert!(message.contains("effect_allele"), "{message}");
    }

    #[test]
    fn meta_projection_columns_match_association_result_schema() {
        // Pin that every column we depend on is actually emitted by the
        // GWAS path. If a future schema change drops one of these the
        // test fails before the replay path silently returns wrong rows.
        use crate::results_repo::ArrowResultRecord;
        let schema = crate::entities::AssociationResult::schema();
        let names: std::collections::HashSet<&str> =
            schema.fields().iter().map(|f| f.name().as_str()).collect();
        for col in META_PROJECTION_COLUMNS {
            assert!(
                names.contains(col),
                "GWAS schema is missing '{}'; META_PROJECTION_COLUMNS is stale",
                col
            );
        }
    }
}
