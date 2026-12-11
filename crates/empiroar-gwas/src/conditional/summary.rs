//! Per-region conditional-analysis summary output.
//!
//! The summary is deliberately trimmed to the variants worth interpreting: the
//! lead selected in each conditioning round and any user-supplied variants of
//! interest. It emits one row per (tracked variant x round) so that each
//! tracked variant's p-value decay across rounds — and its LD `R2` to each
//! round's index lead — is visible. Columns mirror the reference
//! stepwise-conditional summary: `condition_num`, `is_lead`,
//! `is_variant_of_interest`, `lead_round`, `index_variant`, `Z`/`Z_abs`,
//! `regression_type`, `R2`, plus the association statistics and
//! allele-frequency columns available from the GWAS result rows. The full set
//! of region variants is available in the optional per-round files, not here.
//! Annotation columns (rsid, gene consequence, exome frequencies) are emitted
//! empty because they require an external annotation input that is out of scope
//! for the core engine.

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
use crate::conditional::spool_writer::{write_text, SpooledParquetWriter};
use crate::entities::AssociationResult;

/// A single row of the conditional summary. Field names mirror the reference
/// summary TSV columns.
#[derive(Debug, Clone)]
pub struct ConditionalSummaryRow {
    /// Sample set this row belongs to. Empty for the single-region
    /// `gwas-conditional` command; set by the `gwas-conditional-loci`
    /// orchestrator, where it is both a hive partition key and a column so the
    /// summary file is self-describing.
    pub sample_set_id: String,
    /// Discovered-locus identifier this row belongs to. Empty for the
    /// single-region `gwas-conditional` command; set by the
    /// `gwas-conditional-loci` orchestrator so many loci concatenate into one
    /// summary table keyed by the `locus_id` column (never a partition
    /// directory).
    pub locus_id: String,
    pub variant_id: String,
    pub rsid: String,
    pub p_value: f64,
    pub beta: f64,
    pub standard_error: f64,
    pub phenotype_name: String,
    /// Round index this row belongs to (0 = unconditioned).
    pub condition_num: usize,
    /// Whether this variant was selected and conditioned on in this round.
    /// Independent of `index_variant`, which names the round's peak even when
    /// that peak was not conditioned on. See [`crate::conditional`].
    pub is_lead: bool,
    /// Whether this variant is the region's anchor variant of interest.
    pub is_variant_of_interest: bool,
    /// Rank of this variant within the round by significance (0 = most
    /// significant). Only populated for lead rows.
    pub lead_round: Option<usize>,
    pub z: f64,
    pub z_abs: f64,
    /// This round's peak variant (`chr:pos:ref:alt`), including an unconditioned
    /// residual. Not the same as [`Self::is_lead`].
    pub index_variant: String,
    /// The association test that produced this row's headline statistics (e.g.
    /// `ScoreTest`, `FirthRegression`, `FisherExact`). Leads are always a
    /// regression type — `FisherExact` is never eligible as a conditional lead.
    pub regression_type: String,
    /// LD `R2` of this variant to the round's index variant, when computed.
    pub r2: Option<f64>,
    // Allele-frequency / count columns sourced from the contingency table.
    pub aaf_gt: Option<f64>,
    pub maf_gt: Option<f64>,
    pub n_hom_alt_gt: u32,
    pub n_het_gt: u32,
    pub n_non_ref_gt: u32,
}

impl ConditionalSummaryRow {
    /// Build a summary row from an association result.
    pub fn from_result(
        result: &AssociationResult,
        phenotype_name: &str,
        condition_num: usize,
        is_lead: bool,
        is_variant_of_interest: bool,
        lead_round: Option<usize>,
        index_variant: &str,
        r2: Option<f64>,
    ) -> Self {
        let beta = result.beta.map(|b| b as f64).unwrap_or(f64::NAN);
        let se = result.standard_error.map(|s| s as f64).unwrap_or(f64::NAN);
        let z = super::lead_select::z_score(result).unwrap_or(f64::NAN);
        let table = &result.table;
        let n_non_ref = table.n_alt_alleles;
        let frequencies = table.allele_frequencies();
        let aaf = frequencies.overall;
        let maf = frequencies.minor();

        Self {
            sample_set_id: result.sample_set_id.to_string(),
            locus_id: String::new(),
            variant_id: result.variant_phenotype_pair.variant_id.clone(),
            rsid: String::new(),
            p_value: result.p_value,
            beta,
            standard_error: se,
            phenotype_name: phenotype_name.to_string(),
            condition_num,
            is_lead,
            is_variant_of_interest,
            lead_round,
            z,
            z_abs: z.abs(),
            index_variant: index_variant.to_string(),
            regression_type: result.regression_type.label().to_string(),
            r2,
            aaf_gt: aaf,
            maf_gt: maf,
            n_hom_alt_gt: 0,
            n_het_gt: 0,
            n_non_ref_gt: n_non_ref,
        }
    }
}

/// Full conditional summary for a region: the collected rows plus region
/// identity used for output-file naming.
#[derive(Debug, Clone, Default)]
pub struct ConditionalSummary {
    pub rows: Vec<ConditionalSummaryRow>,
    /// Executed rounds the runner emitted. Stamped from the round loop, not
    /// inferred from `condition_num` on `rows`: a skipped index must not be
    /// counted, and a round can be emitted with no tracked summary row.
    pub rounds_emitted: usize,
}

impl ConditionalSummary {
    pub fn new() -> Self {
        Self {
            rows: Vec::new(),
            rounds_emitted: 0,
        }
    }

    pub fn push(&mut self, row: ConditionalSummaryRow) {
        self.rows.push(row);
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    const HEADER: &'static str = "sample_set_id\tvariant_id\trsid\tp_value\tbeta\tstandard_error\tphenotype_name\tcondition_num\tis_lead\tis_variant_of_interest\tlead_round\tZ_abs\tZ\tindex_variant\tregression_type\tR2\tAAF\tMAF\tn_non_ref";

    /// Serialize the summary to tab-separated values.
    pub fn to_tsv(&self) -> String {
        let mut out = String::new();
        out.push_str(Self::HEADER);
        out.push('\n');
        for row in &self.rows {
            let lead_round = row.lead_round.map(|v| v.to_string()).unwrap_or_default();
            let r2 = row.r2.map(|v| v.to_string()).unwrap_or_default();
            let aaf = row.aaf_gt.map(|v| v.to_string()).unwrap_or_default();
            let maf = row.maf_gt.map(|v| v.to_string()).unwrap_or_default();
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                row.sample_set_id,
                row.variant_id,
                row.rsid,
                row.p_value,
                row.beta,
                row.standard_error,
                row.phenotype_name,
                row.condition_num,
                row.is_lead,
                row.is_variant_of_interest,
                lead_round,
                row.z_abs,
                row.z,
                row.index_variant,
                row.regression_type,
                r2,
                aaf,
                maf,
                row.n_non_ref_gt,
            ));
        }
        out
    }

    /// Write the summary as a TSV at `uri`, which may be a local path or an
    /// object-store URI.
    ///
    /// The summary is bounded by tracked variants x rounds, so serializing it in
    /// full before the write costs nothing worth streaming for.
    pub fn write_tsv(
        &self,
        uri: &str,
        storage: Arc<dyn StorageBackend>,
    ) -> Result<(), Box<dyn Error>> {
        write_text(uri, &self.to_tsv(), storage)
    }
}

/// Arrow schema for the contiguous conditional-loci summary parquet. Mirrors
/// the TSV columns with a leading `locus_id` so many loci concatenate into one
/// table. Row-group statistics on `locus_id` and `condition_num` give effective
/// predicate pushdown when reading a single locus back.
fn summary_schema() -> Schema {
    Schema::new(vec![
        Field::new("sample_set_id", DataType::Utf8, false),
        Field::new("locus_id", DataType::Utf8, false),
        Field::new("variant_id", DataType::Utf8, false),
        Field::new("rsid", DataType::Utf8, false),
        Field::new("p_value", DataType::Float64, false),
        Field::new("beta", DataType::Float64, false),
        Field::new("standard_error", DataType::Float64, false),
        Field::new("phenotype_name", DataType::Utf8, false),
        Field::new("condition_num", DataType::UInt32, false),
        Field::new("is_lead", DataType::Boolean, false),
        Field::new("is_variant_of_interest", DataType::Boolean, false),
        Field::new("lead_round", DataType::UInt32, true),
        Field::new("Z", DataType::Float64, false),
        Field::new("Z_abs", DataType::Float64, false),
        Field::new("index_variant", DataType::Utf8, false),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("R2", DataType::Float64, true),
        Field::new("AAF", DataType::Float64, true),
        Field::new("MAF", DataType::Float64, true),
        Field::new("n_non_ref", DataType::UInt64, false),
    ])
}

/// Writer properties for the conditional summary file, from
/// [`crate::conditional::conditional_write_options`].
///
/// Same change as the per-round writer alongside it: this was its own
/// `WriterProperties::builder()` at `ZstdLevel::default()` (level 1) with no
/// per-column encodings. Leaving it hand-rolled would have left one ZSTD-1
/// props builder in the same module family as the one being replaced.
fn summary_writer_props(schema: &Schema) -> WriterProperties {
    crate::conditional::conditional_write_options().build(schema)
}

fn summary_rows_to_record_batch(
    rows: &[ConditionalSummaryRow],
    schema: Arc<Schema>,
) -> Result<RecordBatch, Box<dyn Error>> {
    let mut sample_set_id = StringBuilder::new();
    let mut locus_id = StringBuilder::new();
    let mut variant_id = StringBuilder::new();
    let mut rsid = StringBuilder::new();
    let mut p_value = Float64Builder::new();
    let mut beta = Float64Builder::new();
    let mut standard_error = Float64Builder::new();
    let mut phenotype_name = StringBuilder::new();
    let mut condition_num = UInt32Builder::new();
    let mut is_lead = BooleanBuilder::new();
    let mut is_voi = BooleanBuilder::new();
    let mut lead_round = UInt32Builder::new();
    let mut z = Float64Builder::new();
    let mut z_abs = Float64Builder::new();
    let mut index_variant = StringBuilder::new();
    let mut regression_type = StringBuilder::new();
    let mut r2 = Float64Builder::new();
    let mut aaf = Float64Builder::new();
    let mut maf = Float64Builder::new();
    let mut n_non_ref = UInt64Builder::new();

    for row in rows {
        sample_set_id.append_value(&row.sample_set_id);
        locus_id.append_value(&row.locus_id);
        variant_id.append_value(&row.variant_id);
        rsid.append_value(&row.rsid);
        p_value.append_value(row.p_value);
        beta.append_value(row.beta);
        standard_error.append_value(row.standard_error);
        phenotype_name.append_value(&row.phenotype_name);
        condition_num.append_value(row.condition_num as u32);
        is_lead.append_value(row.is_lead);
        is_voi.append_value(row.is_variant_of_interest);
        lead_round.append_option(row.lead_round.map(|v| v as u32));
        z.append_value(row.z);
        z_abs.append_value(row.z_abs);
        index_variant.append_value(&row.index_variant);
        regression_type.append_value(&row.regression_type);
        r2.append_option(row.r2);
        aaf.append_option(row.aaf_gt);
        maf.append_option(row.maf_gt);
        n_non_ref.append_value(row.n_non_ref_gt as u64);
    }

    let arrays: Vec<ArrayRef> = vec![
        Arc::new(sample_set_id.finish()),
        Arc::new(locus_id.finish()),
        Arc::new(variant_id.finish()),
        Arc::new(rsid.finish()),
        Arc::new(p_value.finish()),
        Arc::new(beta.finish()),
        Arc::new(standard_error.finish()),
        Arc::new(phenotype_name.finish()),
        Arc::new(condition_num.finish()),
        Arc::new(is_lead.finish()),
        Arc::new(is_voi.finish()),
        Arc::new(lead_round.finish()),
        Arc::new(z.finish()),
        Arc::new(z_abs.finish()),
        Arc::new(index_variant.finish()),
        Arc::new(regression_type.finish()),
        Arc::new(r2.finish()),
        Arc::new(aaf.finish()),
        Arc::new(maf.finish()),
        Arc::new(n_non_ref.finish()),
    ];
    RecordBatch::try_new(schema, arrays).map_err(|e| -> Box<dyn Error> { Box::new(e) })
}

/// Streaming writer for the single contiguous conditional-loci summary parquet
/// file. Each locus's summary rows are appended (as one row group) the moment
/// the locus finishes, keeping peak memory to a single locus. Mirrors
/// [`crate::conditional::per_round_parquet::PerRoundParquetWriter`]: a thin
/// row-encoding layer over
/// [`SpooledParquetWriter`](crate::conditional::spool_writer::SpooledParquetWriter),
/// which owns the lazy open, the local-or-remote transport, and the footer.
/// Callers must invoke [`finish`](Self::finish); dropping the writer would leave
/// an unfinished file and skip a remote upload entirely.
pub struct SummaryParquetWriter {
    schema: Arc<Schema>,
    inner: SpooledParquetWriter,
}

impl SummaryParquetWriter {
    /// Create a writer targeting `uri`, which may be a local path or an object
    /// store URI. Nothing is opened until the first non-empty append.
    pub fn new(uri: &str, storage: Arc<dyn StorageBackend>) -> Self {
        let schema = Arc::new(summary_schema());
        let props = summary_writer_props(&schema);
        Self {
            inner: SpooledParquetWriter::new(uri, storage, Arc::clone(&schema), props),
            schema,
        }
    }

    /// Append one locus's summary rows as a single self-contained row group.
    /// Empty input is a no-op (it does not open the file).
    pub fn append_rows(&mut self, rows: &[ConditionalSummaryRow]) -> Result<(), Box<dyn Error>> {
        if rows.is_empty() {
            return Ok(());
        }
        let batch = summary_rows_to_record_batch(rows, self.schema.clone())?;
        self.inner.append(&batch)
    }

    /// Write the footer and publish the file. A no-op if nothing was appended.
    pub fn finish(self) -> Result<(), Box<dyn Error>> {
        self.inner.finish()?;
        Ok(())
    }
}

/// Hive-partitioned summary writer for the genome-wide `gwas-conditional-loci`
/// mode. The whole run's summary is small, so it is written as a single file at
/// `<root>/sample_set_id=<id>/part-00000000.parquet`; the `sample_set_id`
/// partition dir keeps the summary consistent with the per-round dataset and
/// with GWAS/PCA/GRM conventions, while `locus_id` stays a column so all loci
/// share the one file. This is a thin wrapper over [`SummaryParquetWriter`]
/// that fixes the partitioned output path.
///
/// The path comes from [`ConditionalOutputLayout`], so the `sample_set_id`
/// segment is charset-validated by `build_partition_segment` exactly as the
/// per-round dataset's is. A raw `format!("sample_set_id={id}")` would silently
/// accept a value containing `/` (inventing a directory level) or `=` (making the
/// segment unparseable).
pub struct PartitionedSummaryWriter {
    inner: SummaryParquetWriter,
}

impl PartitionedSummaryWriter {
    /// Create a writer rooted at `root` for a single `sample_set_id`. Nothing is
    /// opened until the first non-empty append.
    ///
    /// Fails if `sample_set_id` is not a legal partition value, reported before
    /// the locus loop runs any GWAS.
    pub fn new(
        layout: &ConditionalOutputLayout,
        root: &str,
        sample_set_id: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let uri = layout.summary_part(root, sample_set_id)?;
        Ok(Self {
            inner: SummaryParquetWriter::new(&uri, layout.storage()),
        })
    }

    /// Append one locus's summary rows. Empty input is a no-op.
    pub fn append_rows(&mut self, rows: &[ConditionalSummaryRow]) -> Result<(), Box<dyn Error>> {
        self.inner.append_rows(rows)
    }

    /// Close the file, writing the parquet footer. A no-op if nothing was
    /// appended.
    pub fn finish(self) -> Result<(), Box<dyn Error>> {
        self.inner.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::InMemoryStorageBackend;

    /// A layout over an in-memory backend, so tests assert the exact object key
    /// a remote run would produce rather than a local path that happens to work.
    fn remote_layout(root: &str) -> (ConditionalOutputLayout, Arc<InMemoryStorageBackend>) {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let layout = ConditionalOutputLayout::new(root, Arc::clone(&storage) as Arc<_>);
        (layout, storage)
    }

    fn read_all(storage: &InMemoryStorageBackend, uri: &str) -> Vec<RecordBatch> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let bytes = storage
            .read_file(uri)
            .unwrap_or_else(|e| panic!("read {uri}: {e}"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("builder")
            .build()
            .expect("reader");
        reader.map(|b| b.expect("batch")).collect()
    }

    #[test]
    fn tsv_has_header_and_row_counts() {
        let mut summary = ConditionalSummary::new();
        summary.push(ConditionalSummaryRow {
            sample_set_id: String::new(),
            locus_id: String::new(),
            variant_id: "chr1:100:A:G".to_string(),
            rsid: String::new(),
            p_value: 1e-10,
            beta: -0.15,
            standard_error: 0.005,
            phenotype_name: "Urate".to_string(),
            condition_num: 0,
            is_lead: true,
            is_variant_of_interest: false,
            lead_round: Some(0),
            z: -30.0,
            z_abs: 30.0,
            index_variant: "chr1:100:A:G".to_string(),
            regression_type: "ScoreTest".to_string(),
            r2: Some(1.0),
            aaf_gt: Some(0.01),
            maf_gt: Some(0.01),
            n_hom_alt_gt: 0,
            n_het_gt: 10,
            n_non_ref_gt: 10,
        });
        let tsv = summary.to_tsv();
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("sample_set_id\tvariant_id\trsid"));
        assert!(lines[1].contains("chr1:100:A:G"));
        assert!(lines[1].contains("Urate"));
    }

    fn row(
        locus_id: &str,
        variant_id: &str,
        condition_num: usize,
        is_lead: bool,
    ) -> ConditionalSummaryRow {
        ConditionalSummaryRow {
            sample_set_id: "cohortA".to_string(),
            locus_id: locus_id.to_string(),
            variant_id: variant_id.to_string(),
            rsid: String::new(),
            p_value: 1e-9,
            beta: 0.2,
            standard_error: 0.03,
            phenotype_name: "pheno".to_string(),
            condition_num,
            is_lead,
            is_variant_of_interest: false,
            lead_round: if is_lead { Some(0) } else { None },
            z: 6.0,
            z_abs: 6.0,
            index_variant: variant_id.to_string(),
            regression_type: "ScoreTest".to_string(),
            r2: Some(1.0),
            aaf_gt: Some(0.1),
            maf_gt: Some(0.1),
            n_hom_alt_gt: 0,
            n_het_gt: 0,
            n_non_ref_gt: 12,
        }
    }

    #[test]
    fn summary_parquet_round_trips_locus_id() {
        use arrow::array::{StringArray, UInt32Array};

        let (layout, storage) = remote_layout("gs://bucket/out");
        let uri = "gs://bucket/out/summary.parquet";

        let mut writer = SummaryParquetWriter::new(uri, layout.storage());
        writer
            .append_rows(&[
                row("A_chr1_1_2", "chr1:100:A:G", 0, true),
                row("A_chr1_1_2", "chr1:200:C:T", 1, true),
            ])
            .expect("locus A");
        writer
            .append_rows(&[row("B_chr2_1_2", "chr2:300:G:A", 0, true)])
            .expect("locus B");
        writer.finish().expect("finish");

        assert_eq!(
            storage
                .snapshot()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![uri.to_string()]
        );
        let batches = read_all(&storage, uri);
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3);

        let combined =
            arrow::compute::concat_batches(&batches[0].schema(), &batches).expect("concat");
        let locus = combined
            .column(combined.schema().index_of("locus_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("locus_id column");
        assert_eq!(locus.value(0), "A_chr1_1_2");
        assert_eq!(locus.value(2), "B_chr2_1_2");
        let cn = combined
            .column(combined.schema().index_of("condition_num").unwrap())
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("condition_num column");
        assert_eq!(cn.value(1), 1);
    }

    #[test]
    fn summary_parquet_no_rows_no_file() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        let mut writer =
            SummaryParquetWriter::new("gs://bucket/out/summary.parquet", layout.storage());
        writer.append_rows(&[]).expect("empty");
        writer.finish().expect("finish");
        assert!(storage.snapshot().is_empty());
    }

    /// A local destination must keep working unchanged: the same writer now
    /// serves both, so the local path needs its own guard.
    #[test]
    fn summary_tsv_writes_to_a_local_path_and_creates_parents() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("region/summary.tsv");
        let storage: Arc<dyn StorageBackend> =
            Arc::new(empiroar_storage::LocalStorageBackend::new());

        let mut summary = ConditionalSummary::new();
        summary.push(row("A_chr1_1_2", "chr1:100:A:G", 0, true));
        summary
            .write_tsv(&path.to_string_lossy(), storage)
            .expect("write");

        let text = std::fs::read_to_string(&path).expect("read back");
        assert_eq!(text, summary.to_tsv());
    }

    #[test]
    fn summary_tsv_lands_at_the_exact_remote_key() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        let uri = "gs://bucket/out/region/summary.tsv";

        let mut summary = ConditionalSummary::new();
        summary.push(row("A_chr1_1_2", "chr1:100:A:G", 0, true));
        summary.write_tsv(uri, layout.storage()).expect("write");

        let bytes = storage.read_file(uri).expect("read back");
        assert_eq!(String::from_utf8(bytes).expect("utf8"), summary.to_tsv());
    }

    #[test]
    fn partitioned_summary_writes_single_file_under_sample_set_dir() {
        use arrow::array::StringArray;

        let (layout, storage) = remote_layout("gs://bucket/out");
        let root = "gs://bucket/out/summary";
        let sset = "cohortA";

        let stamp = |mut r: ConditionalSummaryRow| -> ConditionalSummaryRow {
            r.sample_set_id = sset.to_string();
            r
        };

        let mut writer =
            PartitionedSummaryWriter::new(&layout, root, sset).expect("valid sample set id");
        writer
            .append_rows(&[
                stamp(row("A_chr1_1_2", "chr1:100:A:G", 0, true)),
                stamp(row("A_chr1_1_2", "chr1:200:C:T", 1, true)),
            ])
            .expect("locus A");
        writer
            .append_rows(&[stamp(row("B_chr2_1_2", "chr2:300:G:A", 0, true))])
            .expect("locus B");
        writer.finish().expect("finish");

        // Single merged file under the sample_set_id partition dir.
        let uri = format!("{root}/sample_set_id={sset}/part-00000000.parquet");
        assert_eq!(
            storage
                .snapshot()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![uri.clone()],
            "summary file lands under the sample_set_id partition"
        );

        let batches = read_all(&storage, &uri);
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 3, "all loci share the one summary file");

        let combined =
            arrow::compute::concat_batches(&batches[0].schema(), &batches).expect("concat");
        assert_eq!(combined.num_columns(), 20, "summary schema is 20 columns");
        let sset_col = combined
            .column(combined.schema().index_of("sample_set_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("sample_set_id column");
        assert_eq!(sset_col.value(0), sset);
        let locus = combined
            .column(combined.schema().index_of("locus_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("locus_id column");
        assert_eq!(locus.value(0), "A_chr1_1_2");
        assert_eq!(locus.value(2), "B_chr2_1_2");
    }

    #[test]
    fn partitioned_summary_no_rows_no_file() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        let mut writer =
            PartitionedSummaryWriter::new(&layout, "gs://bucket/out/summary", "cohortA")
                .expect("valid sample set id");
        writer.append_rows(&[]).expect("empty");
        writer.finish().expect("finish");
        assert!(
            storage.snapshot().is_empty(),
            "nothing written for a run that emits nothing"
        );
    }

    /// The summary partition segment shares the per-round dataset's validation,
    /// so a value that would corrupt the Hive layout is rejected.
    #[test]
    fn partitioned_summary_rejects_an_invalid_sample_set_id() {
        let (layout, storage) = remote_layout("gs://bucket/out");
        for bad in ["a/b", "a=b", "", "__HIVE_DEFAULT_PARTITION__"] {
            let error = PartitionedSummaryWriter::new(&layout, "gs://bucket/out/summary", bad)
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
