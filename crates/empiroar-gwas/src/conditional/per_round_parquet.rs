//! Round-by-round conditional results streamed to a single Parquet file.
//!
//! The optional per-round TSV files emit one file per round holding the full
//! region GWAS statistics for that round. This module provides a parquet
//! analogue that keeps memory bounded for large regions: a single open
//! [`ArrowWriter`] to which each round's rows are appended (as one row group)
//! the moment the round completes, then closed once when the region finishes.
//! Nothing accumulates across rounds in memory.
//!
//! The producer side matches this: `run_region_core` streams each round's rows
//! to a [`crate::conditional::PerRoundSink`] as the round finishes and retains
//! none, so peak memory is a single round's rows regardless of region size or
//! round count. Both writers here ([`PerRoundParquetWriter`] for the flat
//! single-region file and [`PartitionedPerRoundWriter`] for the hive-partitioned
//! genome-wide dataset) are driven one round at a time by that sink.
//!
//! `condition_num` (the round index, 0 = unconditioned) is a regular column in
//! the file, so downstream tooling can filter to a single round or scan the
//! whole sweep from one file; parquet row-group statistics on `condition_num`
//! still give effective predicate pushdown without a directory-per-round
//! layout.
//!
//! The schema mirrors the per-round TSV columns (`variant_id`, `p_value`,
//! `beta`, `standard_error`, `Z`, `is_lead`, `index_variant`, `R2`,
//! `regression_type`) plus the region/phenotype identity needed to interpret a
//! row on its own, and the allele-frequency columns already surfaced in the
//! summary.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, StringBuilder, UInt32Builder, UInt64Builder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_storage::StorageBackend;
use parquet::file::properties::WriterProperties;

use crate::conditional::layout::ConditionalOutputLayout;
use crate::conditional::lead_select::z_score;
use crate::conditional::spool_writer::SpooledParquetWriter;
use crate::entities::AssociationResult;

/// A single per-round region-variant row destined for the parquet file.
#[derive(Debug, Clone)]
pub struct PerRoundRow {
    /// Sample set this row belongs to. Empty for the single-region
    /// `gwas-conditional` command; set by the `gwas-conditional-loci`
    /// orchestrator, where it is both a hive partition key and a column so each
    /// part file is self-describing.
    pub sample_set_id: String,
    /// Discovered-locus identifier this row belongs to. Empty for the
    /// single-region `gwas-conditional` command (which analyzes one region and
    /// has no locus catalog); set by the `gwas-conditional-loci` orchestrator
    /// so many loci concatenate into one table keyed by the `locus_id` column
    /// (never a partition directory).
    pub locus_id: String,
    /// Round index (0 = unconditioned).
    pub condition_num: usize,
    pub variant_id: String,
    pub chromosome: String,
    pub position: u32,
    pub phenotype_name: String,
    pub p_value: f64,
    pub beta: f64,
    pub standard_error: f64,
    pub z: f64,
    /// Whether this variant was selected and conditioned on in this round.
    /// Independent of `index_variant`. See [`crate::conditional`].
    pub is_lead: bool,
    /// This round's peak variant id, including an unconditioned residual.
    pub index_variant: String,
    /// LD `R2` of this variant to the round's index variant, when computed.
    pub r2: Option<f64>,
    pub regression_type: String,
    pub aaf_gt: Option<f64>,
    pub maf_gt: Option<f64>,
    pub n_non_ref_gt: u32,
}

impl PerRoundRow {
    /// `index_variant` is this round's peak. `is_lead` starts true when the row
    /// is that peak; the region loop clears it when the peak is not conditioned
    /// on. See [`crate::conditional`].
    ///
    /// `sample_set_id` and `locus_id` are the shared-dataset identity keys: both
    /// empty for the single-region `gwas-conditional` command (which has no
    /// locus catalog and no partition key), set by the `gwas-conditional-loci`
    /// orchestrator. Stamping them at construction keeps the per-round rows
    /// self-describing so they can be streamed straight to a writer without a
    /// post-hoc mutation pass.
    #[allow(clippy::too_many_arguments)]
    pub fn from_result(
        result: &AssociationResult,
        sample_set_id: &str,
        locus_id: &str,
        condition_num: usize,
        phenotype_name: &str,
        index_variant: &str,
        r2: Option<f64>,
    ) -> Self {
        let variant_id = &result.variant_phenotype_pair.variant_id;
        let beta = result.beta.map(|b| b as f64).unwrap_or(f64::NAN);
        let se = result.standard_error.map(|s| s as f64).unwrap_or(f64::NAN);
        let z = z_score(result).unwrap_or(f64::NAN);
        let table = &result.table;
        let frequencies = table.allele_frequencies();
        let aaf = frequencies.overall;
        let maf = frequencies.minor();
        Self {
            sample_set_id: sample_set_id.to_string(),
            locus_id: locus_id.to_string(),
            condition_num,
            variant_id: variant_id.clone(),
            chromosome: result.chromosome.to_string(),
            position: result.position,
            phenotype_name: phenotype_name.to_string(),
            p_value: result.p_value,
            beta,
            standard_error: se,
            z,
            is_lead: variant_id == index_variant,
            index_variant: index_variant.to_string(),
            r2,
            regression_type: result.regression_type.label().to_string(),
            aaf_gt: aaf,
            maf_gt: maf,
            n_non_ref_gt: table.n_alt_alleles,
        }
    }
}

/// Arrow schema for the per-round file. `condition_num` is a regular leading
/// column so a single flat file can be filtered by round.
///
/// When `with_sample_set` is true (genome-wide `gwas-conditional-loci` mode) a
/// leading `sample_set_id` column is prepended: it is both a hive partition key
/// and a column. The single-region `gwas-conditional` command passes false,
/// preserving its original flat 17-column layout with no `sample_set_id`.
fn per_round_schema(with_sample_set: bool) -> Schema {
    let mut fields = Vec::with_capacity(18);
    if with_sample_set {
        fields.push(Field::new("sample_set_id", DataType::Utf8, false));
    }
    fields.extend([
        Field::new("locus_id", DataType::Utf8, false),
        Field::new("condition_num", DataType::UInt32, false),
        Field::new("variant_id", DataType::Utf8, false),
        Field::new("chrom", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("phenotype_name", DataType::Utf8, false),
        Field::new("p_value", DataType::Float64, false),
        Field::new("beta", DataType::Float64, false),
        Field::new("standard_error", DataType::Float64, false),
        Field::new("Z", DataType::Float64, false),
        Field::new("is_lead", DataType::Boolean, false),
        Field::new("index_variant", DataType::Utf8, false),
        Field::new("R2", DataType::Float64, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("AAF", DataType::Float64, true),
        Field::new("MAF", DataType::Float64, true),
        Field::new("n_non_ref", DataType::UInt64, false),
    ]);
    Schema::new(fields)
}

/// Writer properties for a per-round file, from
/// [`crate::conditional::conditional_write_options`].
///
/// Taking the schema matters because this module has two of them (17 columns
/// flat, 18 with the leading `sample_set_id`). Encodings are derived from
/// whichever is passed, so the float and integer columns are tuned without a
/// hand-maintained column list that a schema change could silently outdate.
///
/// Statistics stay at parquet-rs' `EnabledStatistics::Page` default, which is
/// what this module's own header claims for `condition_num` predicate pushdown.
fn writer_props(schema: &Schema) -> WriterProperties {
    crate::conditional::conditional_write_options().build(schema)
}

fn rows_to_record_batch(
    rows: &[PerRoundRow],
    schema: Arc<Schema>,
) -> Result<RecordBatch, Box<dyn Error>> {
    let mut sample_set_id = StringBuilder::new();
    let mut locus_id = StringBuilder::new();
    let mut condition_num = UInt32Builder::new();
    let mut variant_id = StringBuilder::new();
    let mut chrom = StringBuilder::new();
    let mut position = UInt32Builder::new();
    let mut phenotype_name = StringBuilder::new();
    let mut p_value = Float64Builder::new();
    let mut beta = Float64Builder::new();
    let mut standard_error = Float64Builder::new();
    let mut z = Float64Builder::new();
    let mut is_lead = BooleanBuilder::new();
    let mut index_variant = StringBuilder::new();
    let mut r2 = Float64Builder::new();
    let mut regression_type = StringBuilder::new();
    let mut aaf = Float64Builder::new();
    let mut maf = Float64Builder::new();
    let mut n_non_ref = UInt64Builder::new();

    for row in rows {
        sample_set_id.append_value(&row.sample_set_id);
        locus_id.append_value(&row.locus_id);
        condition_num.append_value(row.condition_num as u32);
        variant_id.append_value(&row.variant_id);
        chrom.append_value(&row.chromosome);
        position.append_value(row.position);
        phenotype_name.append_value(&row.phenotype_name);
        p_value.append_value(row.p_value);
        beta.append_value(row.beta);
        standard_error.append_value(row.standard_error);
        z.append_value(row.z);
        is_lead.append_value(row.is_lead);
        index_variant.append_value(&row.index_variant);
        r2.append_option(row.r2);
        regression_type.append_value(&row.regression_type);
        aaf.append_option(row.aaf_gt);
        maf.append_option(row.maf_gt);
        n_non_ref.append_value(row.n_non_ref_gt as u64);
    }

    // Match the column order to the schema: the leading `sample_set_id` array
    // is included only when the schema carries that field (loci mode).
    let with_sample_set = schema.index_of("sample_set_id").is_ok();
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(18);
    if with_sample_set {
        arrays.push(Arc::new(sample_set_id.finish()));
    }
    arrays.extend([
        Arc::new(locus_id.finish()) as ArrayRef,
        Arc::new(condition_num.finish()),
        Arc::new(variant_id.finish()),
        Arc::new(chrom.finish()),
        Arc::new(position.finish()),
        Arc::new(phenotype_name.finish()),
        Arc::new(p_value.finish()),
        Arc::new(beta.finish()),
        Arc::new(standard_error.finish()),
        Arc::new(z.finish()),
        Arc::new(is_lead.finish()),
        Arc::new(index_variant.finish()),
        Arc::new(r2.finish()),
        Arc::new(regression_type.finish()),
        Arc::new(aaf.finish()),
        Arc::new(maf.finish()),
        Arc::new(n_non_ref.finish()),
    ]);
    RecordBatch::try_new(schema, arrays).map_err(|e| -> Box<dyn Error> { Box::new(e) })
}

/// Streaming writer for the single per-round parquet file.
///
/// A thin row-encoding layer over
/// [`SpooledParquetWriter`](crate::conditional::spool_writer::SpooledParquetWriter),
/// which owns the lazy open, the local-or-remote transport, and the footer. A
/// run that emits nothing leaves no file behind; each `append_round` flushes
/// that round's rows as a dedicated row group, keeping peak memory to a single
/// round. [`finish`](Self::finish) must be called explicitly — dropping the
/// writer would leave an unfinished file and, for a remote destination, skip the
/// upload entirely.
pub struct PerRoundParquetWriter {
    schema: Arc<Schema>,
    inner: SpooledParquetWriter,
}

impl PerRoundParquetWriter {
    /// Create a writer targeting `uri`, which may be a local path or an object
    /// store URI. Nothing is opened until the first non-empty round.
    pub fn new(uri: &str, storage: Arc<dyn StorageBackend>) -> Self {
        // Single-region command: flat 17-column layout, no `sample_set_id`.
        let schema = Arc::new(per_round_schema(false));
        let props = writer_props(&schema);
        Self {
            inner: SpooledParquetWriter::new(uri, storage, Arc::clone(&schema), props),
            schema,
        }
    }

    /// Append a round's rows and flush them as one self-contained row group.
    /// Empty input is a no-op (it does not open the file).
    pub fn append_round(&mut self, rows: &[PerRoundRow]) -> Result<(), Box<dyn Error>> {
        if rows.is_empty() {
            return Ok(());
        }
        let batch = rows_to_record_batch(rows, self.schema.clone())?;
        self.inner.append(&batch)
    }

    /// Write the footer and publish the file. If no round was ever appended,
    /// this is a no-op and no file is created.
    pub fn finish(self) -> Result<(), Box<dyn Error>> {
        self.inner.finish()?;
        Ok(())
    }
}

/// Hive-partitioned per-round writer for the genome-wide `gwas-conditional-loci`
/// mode. Every locus's round is materialized as a standalone parquet file at
/// `<root>/sample_set_id=<id>/condition_num=<n>/part-<locus_idx>.parquet`, so
/// the whole run forms one partitioned dataset keyed by the `sample_set_id` and
/// `condition_num` partition dirs (both also carried as columns) and the
/// `locus_id` column. `sample_set_id` is fixed for the run (conditional-loci is
/// single-sample-set by contract).
///
/// Unlike [`PerRoundParquetWriter`] there is no persistent open file: each
/// [`write_round`](Self::write_round) opens, writes, and publishes one part
/// file, so peak memory stays bounded to a single (locus, round) and no explicit
/// `finish` is required. An empty row set is a no-op (writes nothing).
///
/// Part paths come from [`ConditionalOutputLayout`], which builds both Hive
/// segments through `build_partition_segment` (charset-validated, reserved
/// sentinel rejected) and joins through the backend so the destination may be
/// local or an object store. This writer cannot go through
/// `empiroar_parquet::write_parquet_table` — it carries `sample_set_id` and
/// `condition_num` as both path segments *and* in-file columns, which
/// `PartitionedSchema` forbids — so routing through the layout is what gives it
/// the same encoding guarantee the shared writer provides.
pub struct PartitionedPerRoundWriter {
    layout: ConditionalOutputLayout,
    root: String,
    sample_set_id: String,
    schema: Arc<Schema>,
    props: WriterProperties,
    wrote_any: bool,
}

impl PartitionedPerRoundWriter {
    /// Create a writer rooted at `root` for a single `sample_set_id`. Nothing is
    /// created until the first non-empty round.
    ///
    /// Fails if `sample_set_id` is not a legal partition value. Validating here
    /// rather than on first write means a bad id is reported before the locus
    /// loop runs any GWAS, not after the first locus finishes.
    pub fn new(
        layout: &ConditionalOutputLayout,
        root: &str,
        sample_set_id: &str,
    ) -> Result<Self, Box<dyn Error>> {
        layout.sample_set_partition(root, sample_set_id)?;
        // Loci mode: include the `sample_set_id` partition column.
        let schema = Arc::new(per_round_schema(true));
        let props = writer_props(&schema);
        Ok(Self {
            layout: layout.clone(),
            root: root.to_string(),
            sample_set_id: sample_set_id.to_string(),
            schema,
            props,
            wrote_any: false,
        })
    }

    /// Write one locus's `round` rows to
    /// `sample_set_id=<id>/condition_num=<round>/part-<locus_idx>.parquet`.
    /// Empty input is a no-op. `locus_idx` disambiguates the per-locus part
    /// files within a round partition.
    pub fn write_round(
        &mut self,
        locus_idx: usize,
        round: usize,
        rows: &[PerRoundRow],
    ) -> Result<(), Box<dyn Error>> {
        if rows.is_empty() {
            return Ok(());
        }
        let uri = self
            .layout
            .per_round_part(&self.root, &self.sample_set_id, round, locus_idx)?;
        let batch = rows_to_record_batch(rows, self.schema.clone())?;
        let mut writer = SpooledParquetWriter::new(
            &uri,
            self.layout.storage(),
            Arc::clone(&self.schema),
            self.props.clone(),
        );
        writer.append(&batch)?;
        writer.finish()?;
        self.wrote_any = true;
        Ok(())
    }

    /// Whether any part file was written (used to decide whether to report the
    /// dataset path downstream).
    pub fn wrote_any(&self) -> bool {
        self.wrote_any
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::{
        BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
    };
    use empiroar_storage::InMemoryStorageBackend;
    use std::fs::File;
    use std::sync::Arc as StdArc;

    fn zero_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 0,
            n_alt_controls: 0,
            n_ref_cases: 0,
            n_ref_controls: 0,
            n: 0,
            n_cases: 0,
            n_controls: 0,
            n_alt_alleles: 4,
            n_ref_alleles: 6,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    fn result(variant_id: &str, p_value: f64) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: variant_id.to_string(),
                phenotype_id: StdArc::from("pheno"),
            },
            sample_set_id: StdArc::from("all_samples"),
            chromosome: StdArc::from("chr1"),
            position: 100,
            p_value,
            score_p_value: Some(p_value),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.1),
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: Some(0.1),
            standard_error: Some(0.02),
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::LinearRegression,
            table: zero_table(),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    /// A layout over an in-memory backend, so tests assert the exact object key
    /// a remote run would produce rather than a local path that happens to work.
    fn remote_layout(root: &str) -> (ConditionalOutputLayout, StdArc<InMemoryStorageBackend>) {
        let storage = StdArc::new(InMemoryStorageBackend::new());
        let layout = ConditionalOutputLayout::new(root, StdArc::clone(&storage) as StdArc<_>);
        (layout, storage)
    }

    fn read_all(storage: &InMemoryStorageBackend, uri: &str) -> Vec<RecordBatch> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let bytes = storage
            .read_file(uri)
            .unwrap_or_else(|e| panic!("read {uri}: {e}"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("reader builder")
            .build()
            .expect("reader");
        reader.map(|b| b.expect("batch")).collect()
    }

    fn num_row_groups(storage: &InMemoryStorageBackend, uri: &str) -> usize {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let bytes = storage.read_file(uri).expect("read parquet");
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("reader builder");
        builder.metadata().num_row_groups()
    }

    #[test]
    fn appends_each_round_to_single_file() {
        use arrow::array::{Float64Array, UInt32Array};

        let (layout, storage) = remote_layout("gs://bucket/out");
        let uri = "gs://bucket/out/per_round.parquet";

        let a = "chr1:100:A:G";
        let b = "chr1:200:C:T";

        let mut writer = PerRoundParquetWriter::new(uri, layout.storage());
        // Round 0: two variants, A is the lead. Single-region command: empty
        // sample_set_id/locus_id.
        writer
            .append_round(&[
                PerRoundRow::from_result(&result(a, 1e-8), "", "", 0, "pheno", a, Some(1.0)),
                PerRoundRow::from_result(&result(b, 1e-4), "", "", 0, "pheno", a, Some(0.3)),
            ])
            .expect("round 0");
        // Round 1: B becomes the lead.
        writer
            .append_round(&[PerRoundRow::from_result(
                &result(b, 1e-6),
                "",
                "",
                1,
                "pheno",
                b,
                Some(1.0),
            )])
            .expect("round 1");
        writer.finish().expect("finish");

        // The exact remote key, not a local path that merely happens to exist.
        assert_eq!(
            storage
                .snapshot()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![uri.to_string()]
        );

        // All three rows land in the one file, and each append is flushed as its
        // own row group (streaming, not buffered to the end).
        let batches = read_all(&storage, uri);
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 3, "all rounds land in one file");
        assert_eq!(
            num_row_groups(&storage, uri),
            2,
            "each round is its own row group"
        );

        // condition_num is a real leading column carrying each row's round index
        // (rows read back in write order: two round-0 rows, then one round-1).
        let combined =
            arrow::compute::concat_batches(&batches[0].schema(), &batches).expect("concat batches");
        let cn = combined
            .column(combined.schema().index_of("condition_num").unwrap())
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("condition_num column");
        assert_eq!(cn.value(0), 0);
        assert_eq!(cn.value(1), 0);
        assert_eq!(cn.value(2), 1);

        // The single-region flat file keeps the original 17-column layout with
        // NO `sample_set_id` column.
        assert!(
            combined.schema().index_of("sample_set_id").is_err(),
            "single-region flat file must not carry sample_set_id"
        );
        assert_eq!(combined.num_columns(), 17, "flat schema is 17 columns");

        // locus_id is a leading column, empty for the single-region command.
        use arrow::array::StringArray;
        let locus = combined
            .column(combined.schema().index_of("locus_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("locus_id column");
        assert_eq!(locus.value(0), "");

        // The derived AAF from the contingency table (4/10) survives round-trip.
        let aaf = combined
            .column(combined.schema().index_of("AAF").unwrap())
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("AAF column");
        assert!((aaf.value(0) - 0.4).abs() < 1e-12);
    }

    /// This module's header claims that "parquet row-group statistics on
    /// `condition_num` still give effective predicate pushdown without a
    /// directory-per-round layout". That claim rested on parquet-rs' unpinned
    /// `EnabledStatistics::Page` default — nothing called `set_statistics_enabled`
    /// and no test checked the result, so switching to the shared write options
    /// could have silently invalidated the documented layout decision.
    ///
    /// Asserted end-to-end on the written file rather than on `WriterProperties`:
    /// since each round is flushed as its own row group, a reader skipping rounds
    /// needs per-row-group min/max, and here min == max == the round index, which
    /// is exactly what makes the skip exact.
    #[test]
    fn condition_num_row_groups_carry_statistics_for_pushdown() {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::statistics::Statistics;

        let (layout, storage) = remote_layout("gs://bucket/out");
        let uri = "gs://bucket/out/per_round.parquet";

        let a = "chr1:100:A:G";
        let b = "chr1:200:C:T";

        let mut writer = PerRoundParquetWriter::new(uri, layout.storage());
        writer
            .append_round(&[
                PerRoundRow::from_result(&result(a, 1e-8), "", "", 0, "pheno", a, Some(1.0)),
                PerRoundRow::from_result(&result(b, 1e-4), "", "", 0, "pheno", a, Some(0.3)),
            ])
            .expect("round 0");
        writer
            .append_round(&[PerRoundRow::from_result(
                &result(b, 1e-6),
                "",
                "",
                1,
                "pheno",
                b,
                Some(1.0),
            )])
            .expect("round 1");
        writer.finish().expect("finish");

        let bytes = storage.read_file(uri).expect("read parquet");
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let schema = Arc::new(per_round_schema(false));
        let col = schema
            .index_of("condition_num")
            .expect("condition_num column");

        assert_eq!(
            metadata.num_row_groups(),
            2,
            "one row group per round is what makes the statistics useful"
        );
        for (rg, expected_round) in (0..metadata.num_row_groups()).zip([0i32, 1]) {
            let stats = metadata
                .row_group(rg)
                .column(col)
                .statistics()
                .unwrap_or_else(|| {
                    panic!("row group {rg} has no statistics for condition_num, so the documented predicate pushdown does not work")
                });
            match stats {
                Statistics::Int32(s) => {
                    assert_eq!(s.min_opt(), Some(&expected_round));
                    assert_eq!(s.max_opt(), Some(&expected_round));
                }
                other => panic!("expected Int32 statistics for condition_num, got {other:?}"),
            }
        }

        // The shared options must also actually compress; the old local builder
        // used ZSTD level 1 rather than the workspace's level 3. Only the codec
        // is observable — parquet records no ZSTD level — so the level change
        // itself is deliberately not asserted here.
        let codec = metadata.row_group(0).column(col).compression().to_string();
        assert!(codec.starts_with("ZSTD"), "expected ZSTD, got {codec}");
    }

    /// The dictionary allowlist is what makes the derived encodings reachable.
    /// parquet-rs treats a per-column encoding as the dictionary *fallback*, so
    /// if dictionary encoding were left on for `p_value` its `BYTE_STREAM_SPLIT`
    /// would never apply and the file would be measurably larger (1.14x vs 1.39x
    /// on a synthetic region sweep). Pinned per column because the failure mode
    /// is silent: nothing about the output is invalid, it is just bigger.
    #[test]
    fn encoding_policy_splits_categorical_from_high_cardinality_columns() {
        use parquet::basic::Encoding;
        use parquet::schema::types::ColumnPath;

        let schema = per_round_schema(true);
        let props = writer_props(&schema);
        let col = |name: &str| ColumnPath::from(vec![name.to_string()]);

        for categorical in [
            "sample_set_id",
            "locus_id",
            "chrom",
            "phenotype_name",
            "index_variant",
            "regression_type",
        ] {
            assert!(
                props.dictionary_enabled(&col(categorical)),
                "{categorical} repeats within a run and should stay dictionary-encoded"
            );
        }

        // Near-unique per row: a dictionary only adds an indirection.
        for high_cardinality in ["variant_id", "p_value", "beta", "Z", "position"] {
            assert!(
                !props.dictionary_enabled(&col(high_cardinality)),
                "{high_cardinality} must not be dictionary-encoded, or its derived \
                 encoding is never reached"
            );
        }

        // Derived from the schema, so a new column of either type is tuned
        // without editing a list.
        for float_col in ["p_value", "beta", "standard_error", "Z", "R2", "AAF", "MAF"] {
            assert_eq!(
                props.encoding(&col(float_col)),
                Some(Encoding::BYTE_STREAM_SPLIT),
                "{float_col} is a float column"
            );
        }
        for int_col in ["condition_num", "position", "n_non_ref"] {
            assert_eq!(
                props.encoding(&col(int_col)),
                Some(Encoding::DELTA_BINARY_PACKED),
                "{int_col} is an integer column"
            );
        }
    }

    #[test]
    fn no_rounds_write_no_file() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        let mut writer =
            PerRoundParquetWriter::new("gs://bucket/out/per_round.parquet", layout.storage());
        writer.append_round(&[]).expect("empty round");
        writer.finish().expect("finish");
        assert!(
            storage.snapshot().is_empty(),
            "no file for a run that emits nothing"
        );
    }

    /// A local destination must keep working unchanged: the same writer now
    /// serves both, so the local path needs its own guard.
    #[test]
    fn local_destination_still_writes_a_readable_file() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("region/per_round.parquet");
        let storage: StdArc<dyn empiroar_storage::StorageBackend> =
            StdArc::new(empiroar_storage::LocalStorageBackend::new());

        let a = "chr1:100:A:G";
        let mut writer = PerRoundParquetWriter::new(&path.to_string_lossy(), storage);
        writer
            .append_round(&[PerRoundRow::from_result(
                &result(a, 1e-8),
                "",
                "",
                0,
                "pheno",
                a,
                Some(1.0),
            )])
            .expect("round 0");
        writer.finish().expect("finish");

        assert!(
            path.exists(),
            "parent directories are created for a local URI"
        );
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).expect("open"))
            .expect("builder")
            .build()
            .expect("reader");
        let rows: usize = reader.map(|b| b.expect("batch").num_rows()).sum();
        assert_eq!(rows, 1);
    }

    #[test]
    fn partitioned_writer_lays_out_hive_dataset() {
        use arrow::array::StringArray;

        let (layout, storage) = remote_layout("gs://bucket/out");
        let root = "gs://bucket/out/per_round";
        let sset = "cohortA";

        let a = "chr1:100:A:G";
        let b = "chr1:200:C:T";

        let mut writer =
            PartitionedPerRoundWriter::new(&layout, root, sset).expect("valid sample set id");
        // Locus 0: round 0 (two variants) then round 1 (one variant). Identity
        // keys are stamped at row construction.
        writer
            .write_round(
                0,
                0,
                &[
                    PerRoundRow::from_result(
                        &result(a, 1e-8),
                        sset,
                        "L0",
                        0,
                        "pheno",
                        a,
                        Some(1.0),
                    ),
                    PerRoundRow::from_result(
                        &result(b, 1e-4),
                        sset,
                        "L0",
                        0,
                        "pheno",
                        a,
                        Some(0.3),
                    ),
                ],
            )
            .expect("L0 round 0");
        writer
            .write_round(
                0,
                1,
                &[PerRoundRow::from_result(
                    &result(b, 1e-6),
                    sset,
                    "L0",
                    1,
                    "pheno",
                    b,
                    Some(1.0),
                )],
            )
            .expect("L0 round 1");
        // Locus 1: round 0 only.
        writer
            .write_round(
                1,
                0,
                &[PerRoundRow::from_result(
                    &result(a, 1e-7),
                    sset,
                    "L1",
                    0,
                    "pheno",
                    a,
                    Some(1.0),
                )],
            )
            .expect("L1 round 0");
        assert!(writer.wrote_any());

        // Hive layout: sample_set_id=<id>/condition_num=<n>/part-<locus_idx>.parquet
        let sset_dir = format!("{root}/sample_set_id={sset}");
        let r0_l0 = format!("{sset_dir}/condition_num=0/part-00000000.parquet");
        let r1_l0 = format!("{sset_dir}/condition_num=1/part-00000000.parquet");
        let r0_l1 = format!("{sset_dir}/condition_num=0/part-00000001.parquet");
        let mut keys: Vec<String> = storage.snapshot().into_iter().map(|(k, _)| k).collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![r0_l0.clone(), r0_l1.clone(), r1_l0.clone()],
            "every part file lands at its exact remote key"
        );

        // Each part file carries sample_set_id + locus_id as columns and lands
        // in the round dir matching its condition_num.
        let batches = read_all(&storage, &r0_l0);
        let combined =
            arrow::compute::concat_batches(&batches[0].schema(), &batches).expect("concat");
        assert_eq!(
            combined.num_columns(),
            18,
            "partitioned schema is 18 columns"
        );
        let sset_col = combined
            .column(combined.schema().index_of("sample_set_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("sample_set_id column");
        assert_eq!(sset_col.value(0), sset);
        let locus_col = combined
            .column(combined.schema().index_of("locus_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("locus_id column");
        assert_eq!(locus_col.value(0), "L0");
    }

    #[test]
    fn partitioned_writer_no_rows_no_dirs() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        let mut writer =
            PartitionedPerRoundWriter::new(&layout, "gs://bucket/out/per_round", "cohortA")
                .expect("valid sample set id");
        writer.write_round(0, 0, &[]).expect("empty round");
        assert!(!writer.wrote_any());
        assert!(
            storage.snapshot().is_empty(),
            "nothing written for a run that emits nothing"
        );
    }

    /// A `sample_set_id` that would corrupt the Hive layout is rejected at
    /// construction, before any locus runs. `format!("sample_set_id={id}")`
    /// accepted these silently: a value containing `/` invented a directory
    /// level, and one containing `=` made the segment unparseable.
    #[test]
    fn invalid_sample_set_id_is_rejected_at_construction() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        for bad in ["a/b", "a=b", "", "__HIVE_DEFAULT_PARTITION__"] {
            let error = PartitionedPerRoundWriter::new(&layout, "gs://bucket/out/per_round", bad)
                .err()
                .unwrap_or_else(|| panic!("{bad:?} must be rejected as a partition value"))
                .to_string();
            assert!(
                error.contains("invalid sample_set_id"),
                "error should name the offending field, got: {error}"
            );
        }
        assert!(
            storage.snapshot().is_empty(),
            "a rejected id writes nothing"
        );
    }
}
