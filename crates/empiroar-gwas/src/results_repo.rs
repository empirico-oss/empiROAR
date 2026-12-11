use arrow::array::ArrayRef;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{DictionaryPolicy, ParquetWriteOptions, PartitionedSchema};
use parquet::file::properties::WriterProperties;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;
use std::sync::Mutex;

use crate::entities::{
    FisherRoute, GwasErrorKind, GwasErrorRecorder, GwasWorkUnit, PhenotypeRegressionStats,
    RegressionCounts,
};
use crate::string_interner::StringInterner;
use crate::{AssociationResult, PartitionConfig, RegressionType};
use empiroar_storage::partition_columns;

// The `ResultsRepository` sink trait and the `ArrowResultRecord` record trait
// are the generic seam for the shared staging/consolidation engine and now
// live in `empiroar-results`. GWAS re-exports them so existing `crate::` and
// `results_repo::` paths keep resolving; the `AssociationResult` impl below
// binds the record trait to the canonical GWAS schema/writer props.
pub use empiroar_results::{ArrowResultRecord, ResultsRepository};

mod columns;
mod output_schema;

pub use output_schema::{GwasOutputSchema, OutputSchemaError};

impl ArrowResultRecord for AssociationResult {
    fn schema() -> Arc<Schema> {
        Arc::new(gwas_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        default_gwas_writer_props()
    }

    const SUPPORTS_COLUMN_SUBSET: bool = true;

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        // Reuse the canonical row-materialization path so staging writes and
        // direct writes stay byte-compatible. The materialization is a pure
        // function with no storage or filesystem side effects.
        results_to_record_batch_with_schema(records, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            partition_columns::SAMPLE_SET_ID => Some(self.sample_set_id.as_ref()),
            partition_columns::PHENOTYPE_ID => {
                Some(self.variant_phenotype_pair.phenotype_id.as_ref())
            }
            partition_columns::CHROM => Some(self.chromosome.as_ref()),
            _ => None,
        }
    }
}

/// Returns the canonical Arrow schema for GWAS association results.
///
/// Derived from [`columns::GwasColumn::ALL`], which is the single declaration
/// of name, type, nullability, and materialization for each column.
pub fn gwas_results_schema() -> Schema {
    Schema::new(
        columns::GwasColumn::ALL
            .iter()
            .map(|column| column.field())
            .collect::<Vec<_>>(),
    )
}

/// The GWAS association result table: [`gwas_results_schema`] split into the
/// partition columns that live in the Hive path and the columns that live in
/// the file.
///
/// The partition columns come from
/// [`partition_columns::GWAS_PARTITION_COLUMNS`], the same static that
/// `PartitionConfig` and the storage-side scanner use, rather than a
/// hand-repeated `matches!` list. That closes a drift hole: the file schema is
/// a *function* of the declared path columns, so the two cannot disagree.
///
/// `from_logical` also validates in both directions — it errors if a named
/// partition column is absent from the logical schema, or is not `Utf8` (Hive
/// path segments are strings). Nothing checked either before, so a typo'd or
/// removed column would silently have stripped nothing.
pub fn gwas_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(
        Arc::new(gwas_results_schema()),
        partition_columns::GWAS_PARTITION_COLUMNS,
    )
    .expect("GWAS partition columns must all be Utf8 fields of gwas_results_schema")
}

/// The partition key of one GWAS work unit: its Hive path relative to the
/// output root, spelled as `PartitionConfig::extract_partition_key` spells
/// the key of a row in that partition.
pub(crate) fn gwas_partition_key(unit: &GwasWorkUnit) -> Result<String, Box<dyn Error>> {
    let mut segments = Vec::with_capacity(partition_columns::GWAS_PARTITION_COLUMNS.len());
    for &column in partition_columns::GWAS_PARTITION_COLUMNS {
        let value = match column {
            partition_columns::SAMPLE_SET_ID => &unit.sample_set_id,
            partition_columns::PHENOTYPE_ID => &unit.phenotype_id,
            partition_columns::CHROM => &unit.chromosome,
            other => return Err(format!("no GWAS work-unit value for column {other}").into()),
        };
        segments
            .push(empiroar_storage::partition_encoding::build_partition_segment(column, value)?);
    }
    Ok(segments.join("/"))
}

/// Returns the physical Arrow schema for GWAS association result files.
///
/// This is [`gwas_results_schema`] minus the partition columns
/// (`sample_set_id`, `phenotype_id`, `chrom`), which are encoded in the
/// Hive-style directory path instead of the file body. Readers reconstruct
/// these columns from the path using the full/logical schema returned by
/// [`gwas_results_schema`].
///
/// Derived from [`gwas_partitioned_schema`] by an order-preserving filter, so
/// the declaration order of [`gwas_results_schema`] is retained.
pub fn gwas_physical_schema() -> Schema {
    (**gwas_partitioned_schema().physical()).clone()
}

/// Parquet write options for GWAS association result files: ZSTD-3 with
/// dictionary encoding limited to the low-cardinality string columns.
///
/// The float and integer encodings are *not* listed here. They are derived from
/// whichever schema [`ParquetWriteOptions::build`] is given
/// (`Float32`/`Float64` → `BYTE_STREAM_SPLIT`, integers →
/// `DELTA_BINARY_PACKED`), replacing 13 hand-listed float columns and 12
/// hand-listed integer columns. A new float or integer column is tuned by
/// default instead of silently untuned. `aaf`, `aaf_cases`, and
/// `aaf_controls` are the three floats past that original list.
///
/// The dictionary allowlist has to stay explicit: dictionary benefit depends on
/// cardinality, which cannot be derived from an Arrow type.
pub fn gwas_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(
        [
            "regression_type",
            "error_details",
            "error_kind",
            "effect_allele",
            "other_allele",
        ]
        .iter()
        .map(|c| c.to_string())
        .collect(),
    ))
}

/// Default Parquet [`WriterProperties`] for GWAS association result files.
///
/// Uses ZSTD level-3 compression, `BYTE_STREAM_SPLIT` for float columns,
/// `DELTA_BINARY_PACKED` for integer columns, and dictionary encoding for
/// low-cardinality string columns. Shared by synchronous and asynchronous write
/// paths.
///
/// Encodings are resolved against [`gwas_physical_schema`], which is what these
/// files contain — the partition columns live in the directory path.
pub fn default_gwas_writer_props() -> WriterProperties {
    gwas_write_options().build(&gwas_physical_schema())
}

/// Convert association results to a [`RecordBatch`] using a provided schema.
///
/// Pure row-materialization shared by the repository write paths and by the
/// [`ArrowResultRecord`] impl for staging. Holds no storage and performs no
/// filesystem side effects; callers pass whichever schema variant they need.
#[cfg_attr(
    feature = "otel",
    tracing::instrument(
        skip(schema),
        fields(batch_rows = results.len()),
        name = "results_repo.results_to_record_batch_with_schema"
    )
)]
pub(crate) fn results_to_record_batch_with_schema(
    results: &[AssociationResult],
    schema: &Schema,
) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
    if results.is_empty() {
        return Err("Cannot create record batch from empty results".into());
    }

    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let column = columns::GwasColumn::from_name(field.name())
            .ok_or_else(|| format!("unknown GWAS result column `{}`", field.name()))?;
        arrays.push(column.build(results));
    }

    Ok(RecordBatch::try_new(Arc::new(schema.clone()), arrays)?)
}

/// Snapshot statistics for a single sample set. The row totals are sums
/// over `phenotype_stats`, the one tally the counting repository keeps.
#[derive(Debug, Clone, Default)]
pub struct SampleSetStats {
    pub sample_set_id: String,
    pub results_file_count: u64,
    /// Sorted by phenotype id.
    pub phenotype_stats: Vec<PhenotypeRegressionStats>,
    /// Total processing time in seconds for this sample set
    pub processing_time_seconds: f64,
}

impl SampleSetStats {
    /// Rows written, including any whose type has no counter.
    pub fn results_count(&self) -> u64 {
        self.phenotype_stats.iter().map(|p| p.results_count).sum()
    }

    pub fn counts(&self) -> RegressionCounts {
        let mut counts = RegressionCounts::default();
        for phenotype in &self.phenotype_stats {
            counts.add(&phenotype.counts);
        }
        counts
    }
}

/// Rows of one (sample set, phenotype) pair. `rows` also counts a type that
/// has no counter in `counts`.
#[derive(Debug, Clone, Copy, Default)]
struct PairTally {
    rows: u64,
    counts: RegressionCounts,
}

impl PairTally {
    fn count_row(&mut self, regression_type: &RegressionType, fisher_route: Option<FisherRoute>) {
        self.rows += 1;
        self.counts.count_row(regression_type, fisher_route);
    }

    fn add(&mut self, other: &Self) {
        self.rows += other.rows;
        self.counts.add(&other.counts);
    }
}

/// Live per-sample-set state behind the counting repository's lock.
#[derive(Debug, Default)]
struct LiveSampleSet {
    results_file_count: u64,
    processing_time_seconds: f64,
    phenotypes: HashMap<Arc<str>, PairTally>,
}

impl LiveSampleSet {
    fn snapshot(&self, sample_set_id: &str) -> SampleSetStats {
        let mut phenotype_stats: Vec<PhenotypeRegressionStats> = self
            .phenotypes
            .iter()
            .map(|(phenotype_id, tally)| PhenotypeRegressionStats {
                phenotype_id: phenotype_id.to_string(),
                results_count: tally.rows,
                counts: tally.counts,
            })
            .collect();
        phenotype_stats.sort_unstable_by(|a, b| a.phenotype_id.cmp(&b.phenotype_id));
        SampleSetStats {
            sample_set_id: sample_set_id.to_string(),
            results_file_count: self.results_file_count,
            phenotype_stats,
            processing_time_seconds: self.processing_time_seconds,
        }
    }
}

/// Per-batch pair tallies. Consecutive rows of one pair, the common case,
/// reuse the open tally by pointer comparison and skip the string hash. The
/// pointers match only because callers pass `StringInterner::intern_arc`'s
/// canonical handles; the string-keyed `closed` map keeps the counts correct
/// when they do not.
#[derive(Default)]
struct BatchPairTallies {
    open: Option<((Arc<str>, Arc<str>), PairTally)>,
    closed: HashMap<(Arc<str>, Arc<str>), PairTally>,
}

impl BatchPairTallies {
    fn count_row(
        &mut self,
        sample_set: &Arc<str>,
        phenotype: &Arc<str>,
        regression_type: &RegressionType,
        fisher_route: Option<FisherRoute>,
    ) {
        let same_pair = self
            .open
            .as_ref()
            .is_some_and(|((open_set, open_pheno), _)| {
                Arc::ptr_eq(open_set, sample_set) && Arc::ptr_eq(open_pheno, phenotype)
            });
        if !same_pair {
            self.close_open();
            self.open = Some((
                (Arc::clone(sample_set), Arc::clone(phenotype)),
                PairTally::default(),
            ));
        }
        if let Some((_, tally)) = self.open.as_mut() {
            tally.count_row(regression_type, fisher_route);
        }
    }

    fn close_open(&mut self) {
        if let Some((key, tally)) = self.open.take() {
            self.closed.entry(key).or_default().add(&tally);
        }
    }

    fn into_pairs(mut self) -> HashMap<(Arc<str>, Arc<str>), PairTally> {
        self.close_open();
        self.closed
    }
}

/// Run-level statistics collected during GWAS execution.
///
/// Per-row test failures and triplet-keyed exception state live on the
/// run-shared [`GwasErrorRecorder`] passed to
/// [`CountingResultsRepository`], not in this struct. `RunStats` is the
/// numeric summary of `store_batch` calls.
#[derive(Debug, Clone)]
pub struct RunStats {
    pub total_results_count: u64,
    pub results_file_count: u64,
    /// Distinct phenotype ids across every sample set's `phenotype_stats`.
    pub phenotype_ids_processed: std::collections::HashSet<String>,
    pub sample_set_stats: Vec<SampleSetStats>,
}

impl RunStats {
    /// Override file counts with actual compacted file counts.
    ///
    /// The `CountingResultsRepository` counts batch writes, but when using
    /// `StagingResultsRepository`, all batches per partition are compacted
    /// into single files. This method updates the stats with the actual
    /// file counts from the staging repository.
    ///
    /// # Arguments
    /// * `actual_counts_by_sample_set` - Map from sample_set_id to actual file count
    pub fn override_file_counts(&mut self, actual_counts_by_sample_set: &HashMap<String, u64>) {
        // Update total file count
        self.results_file_count = actual_counts_by_sample_set.values().sum();

        // Update per-sample-set file counts
        for sample_set_stat in &mut self.sample_set_stats {
            if let Some(&actual_count) =
                actual_counts_by_sample_set.get(&sample_set_stat.sample_set_id)
            {
                sample_set_stat.results_file_count = actual_count;
            }
        }
    }
}

/// Counting wrapper around a [`ResultsRepository`] that tracks batch-level
/// statistics and forwards triplet-keyed exception information to the
/// run-shared [`GwasErrorRecorder`].
///
/// Per-batch hot path:
///   1. One `mark_emitted_batch` call per `store_batch`, with the unique
///      partition triplets observed in the batch (typically 1–3).
///   2. One [`empiroar_runtime::run_errors::ErrorRecorder::record_batch`]
///      call per failure category present in the batch, issued by
///      [`empiroar_runtime::run_errors::RowToRecorderAggregator::flush_into`].
///
/// Counter keys are the run interner's `Arc<str>` handles. A repeated,
/// already-interned id clones that handle and does not allocate the
/// string. The first observation of an id allocates the interner map key.
/// Each identity still takes one interner lookup.
pub struct CountingResultsRepository {
    inner: Box<dyn ResultsRepository<AssociationResult>>,
    total_results_count: Arc<Mutex<u64>>,
    total_file_count: Arc<Mutex<u64>>,
    sample_set_stats: Arc<Mutex<HashMap<Arc<str>, LiveSampleSet>>>,
    partition_config: Option<PartitionConfig>,
    /// Run-shared triplet error recorder (typically the
    /// `GwasErrorLedger` owned by `StreamingGwasRunner`).
    recorder: Arc<GwasErrorRecorder>,
    /// Shared interner used to produce stable `Arc<str>` keys for the
    /// recorder. Same instance the processor uses so triplet identities
    /// match across collaborator boundaries.
    interner: Arc<StringInterner>,
}

impl CountingResultsRepository {
    /// Create a counting wrapper that forwards triplet-keyed exception data
    /// to the run-shared recorder. Both `recorder` and `interner` should be
    /// the instances owned by `StreamingGwasRunner` so identity strings
    /// stay single-sourced.
    pub fn new(
        inner: Box<dyn ResultsRepository<AssociationResult>>,
        partition_config: Option<PartitionConfig>,
        recorder: Arc<GwasErrorRecorder>,
        interner: Arc<StringInterner>,
    ) -> Self {
        Self {
            inner,
            total_results_count: Arc::new(Mutex::new(0)),
            total_file_count: Arc::new(Mutex::new(0)),
            sample_set_stats: Arc::new(Mutex::new(HashMap::new())),
            partition_config,
            recorder,
            interner,
        }
    }

    /// Get the collected statistics (consuming self)
    pub fn into_stats(self) -> RunStats {
        self.snapshot_stats()
    }

    /// Get a snapshot of current statistics (non-consuming)
    pub fn get_stats(&self) -> RunStats {
        self.snapshot_stats()
    }

    fn snapshot_stats(&self) -> RunStats {
        let total_results_count = *self.total_results_count.lock().unwrap();
        let results_file_count = *self.total_file_count.lock().unwrap();
        let sample_set_stats: Vec<SampleSetStats> = self
            .sample_set_stats
            .lock()
            .unwrap()
            .iter()
            .map(|(sample_set_id, live)| live.snapshot(sample_set_id))
            .collect();
        let phenotype_ids_processed = sample_set_stats
            .iter()
            .flat_map(|stats| &stats.phenotype_stats)
            .map(|phenotype| phenotype.phenotype_id.clone())
            .collect();

        RunStats {
            total_results_count,
            results_file_count,
            phenotype_ids_processed,
            sample_set_stats,
        }
    }

    /// Add processing time for a sample set.
    ///
    /// This is called after processing completes for a sample set to record
    /// the wall-clock time spent. Timing is accumulated (can be called multiple times).
    pub fn add_sample_set_timing(&self, sample_set_id: &str, elapsed_seconds: f64) {
        let sample_set_id = self.interner.intern(sample_set_id);
        let mut stats = self.sample_set_stats.lock().unwrap();
        stats
            .entry(sample_set_id)
            .or_default()
            .processing_time_seconds += elapsed_seconds;
    }
}

impl ResultsRepository<AssociationResult> for CountingResultsRepository {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        if results.is_empty() {
            return Ok(());
        }

        // The counting concerns (per-pair regression-type counts, unique
        // partition keys) and the error-aggregation concern
        // (scope+kind+detail aggregation feeding the recorder) share one
        // per-row loop. They are otherwise independent.
        //
        // Counters are terminal-provenance buckets keyed only by
        // `result.regression_type` (not by auxiliary fields like
        // `spa_p_value`). Keys are the run interner's canonical handles.
        let mut pair_tallies = BatchPairTallies::default();
        let mut sample_set_file_counts: HashMap<Arc<str>, u64> = HashMap::new();
        // Triplets whose Hive key was already counted in this batch.
        // Membership is a hash lookup, so a flush with many partitions does
        // not scan every earlier triplet per row. `extract_partition_key`
        // runs only for a triplet that is not already in the set, including
        // a second visit to an earlier triplet in an alternating batch.
        // `Arc<str>` hashes by content, so a handle resolved through the
        // interner matches one that was inserted from a different allocation.
        let mut counted_partitions: HashSet<(Arc<str>, Arc<str>, Arc<str>)> = HashSet::new();
        let mut error_aggregator: empiroar_runtime::run_errors::RowToRecorderAggregator<
            GwasWorkUnit,
            GwasErrorKind,
            crate::entities::GwasErrorPayload,
        > = empiroar_runtime::run_errors::RowToRecorderAggregator::new();

        for result in results {
            // One interner lookup per identity. The fast path returns the
            // row's own handle when the producer already interned it, so
            // the counter key and the recorder triplet share that `Arc`.
            let sample_set_arc = self.interner.intern_arc(&result.sample_set_id);
            let phenotype_arc = self
                .interner
                .intern_arc(&result.variant_phenotype_pair.phenotype_id);
            let chromosome_arc = self.interner.intern_arc(&result.chromosome);

            pair_tallies.count_row(
                &sample_set_arc,
                &phenotype_arc,
                &result.regression_type,
                result.fisher_route,
            );

            if let Some(partition_config) = self.partition_config.as_ref() {
                let triplet = (
                    Arc::clone(&sample_set_arc),
                    Arc::clone(&phenotype_arc),
                    Arc::clone(&chromosome_arc),
                );
                if !counted_partitions.contains(&triplet) {
                    // Validates the first row of this triplet. A later row
                    // of a triplet already counted is not re-validated here.
                    let _key = partition_config.extract_partition_key(result)?;
                    counted_partitions.insert(triplet);
                    *sample_set_file_counts
                        .entry(Arc::clone(&sample_set_arc))
                        .or_default() += 1;
                }
            }

            // A clean row moves its three handles into the aggregator.
            // A failing row clones them twice: once for the failure map
            // and once for the emitted-work-unit map. Each clone is an
            // `Arc` refcount bump, not a string allocation.
            let scope_id: empiroar_runtime::run_errors::WorkUnitId = match result.error_kind {
                Some(kind) => {
                    let scope_id = (
                        Arc::clone(&sample_set_arc),
                        Arc::clone(&phenotype_arc),
                        Arc::clone(&chromosome_arc),
                    );
                    error_aggregator.observe_failure(
                        (
                            Arc::clone(&sample_set_arc),
                            Arc::clone(&phenotype_arc),
                            Arc::clone(&chromosome_arc),
                        ),
                        kind,
                        result.error_details.clone(),
                    );
                    scope_id
                }
                None => (sample_set_arc, phenotype_arc, chromosome_arc),
            };
            error_aggregator.observe_work_unit(scope_id, |id| {
                GwasWorkUnit::new(Arc::clone(&id.0), Arc::clone(&id.1), Arc::clone(&id.2))
            });
        }

        // Counters commit only after every row has passed partition
        // validation. A reserved or disallowed value returns above, so a
        // rejected batch leaves the published totals unchanged.
        {
            let mut total = self.total_results_count.lock().unwrap();
            *total += results.len() as u64;
        }

        let unique_work_unit_count = error_aggregator.unique_work_unit_count() as u64;
        let counted_file_count: u64 = sample_set_file_counts.values().sum();
        // Today's GWAS partition columns are exactly the recorder triplet,
        // so these two counts match. The file total follows the writer
        // keys: a future partition subset would still count Hive paths
        // rather than recorder triplets.
        debug_assert!(
            self.partition_config.is_none() || counted_file_count == unique_work_unit_count
        );
        let batch_file_count = if self.partition_config.is_some() {
            counted_file_count
        } else {
            1
        };
        {
            let mut file_count = self.total_file_count.lock().unwrap();
            *file_count += batch_file_count;
        }

        {
            let mut stats = self.sample_set_stats.lock().unwrap();
            for ((sample_set_id, phenotype_id), tally) in pair_tallies.into_pairs() {
                stats
                    .entry(sample_set_id)
                    .or_default()
                    .phenotypes
                    .entry(phenotype_id)
                    .or_default()
                    .add(&tally);
            }
            if self.partition_config.is_some() {
                for (sample_set_id, count) in sample_set_file_counts {
                    stats.entry(sample_set_id).or_default().results_file_count += count;
                }
            } else {
                let primary = self.interner.intern_arc(&results[0].sample_set_id);
                stats.entry(primary).or_default().results_file_count += 1;
            }
        }

        // Per-batch ledger touches: O(unique_triplets_in_batch) for the
        // emitted-bit flip and O(unique_triplet_categories_in_batch) for
        // the per-category bulk record. For batches that flush at
        // chromosome / sample-set boundaries this is typically 1-3 unique
        // triplets per call.
        error_aggregator.flush_into(self.recorder.as_ref(), |id| {
            GwasWorkUnit::new(Arc::clone(&id.0), Arc::clone(&id.1), Arc::clone(&id.2))
        });

        self.inner.store_batch(results)
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.inner.on_partition_complete(partition_key)
    }

    fn seals_partitions(&self) -> bool {
        self.inner.seals_partitions()
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        self.inner.finalize()
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        self.inner.abort()
    }
}

#[cfg(test)]
mod counting_tests {
    use super::CountingResultsRepository;
    use crate::entities::{
        AssociationResult, BinaryContingencyTable, FisherRoute, GwasErrorKind, GwasErrorLedger,
        GwasWorkUnit, RegressionType, ResultStatus, VariantPhenotypePair,
    };
    use crate::results_repo::{gwas_partitioned_schema, ResultsRepository};
    use crate::string_interner::StringInterner;
    use crate::PartitionConfig;
    use std::error::Error;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Counts `store_batch` calls and records the batch length. An empty batch
    /// is a no-op on the repository trait, so the wrapper does not forward it.
    struct RecordingRepo {
        batches: AtomicUsize,
        rows: AtomicUsize,
    }

    impl RecordingRepo {
        fn new() -> Self {
            Self {
                batches: AtomicUsize::new(0),
                rows: AtomicUsize::new(0),
            }
        }
    }

    impl ResultsRepository<AssociationResult> for RecordingRepo {
        fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
            self.batches.fetch_add(1, Ordering::SeqCst);
            self.rows.fetch_add(results.len(), Ordering::SeqCst);
            Ok(())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    fn table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 1,
            n_alt_controls: 2,
            n_ref_cases: 3,
            n_ref_controls: 4,
            n: 10,
            n_cases: 4,
            n_controls: 6,
            n_alt_alleles: 3,
            n_ref_alleles: 7,
            min_cell_count: 1,
            n_gt_missing: 0,
        }
    }

    fn row(
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
        regression_type: RegressionType,
        error_kind: Option<GwasErrorKind>,
    ) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: format!("{chromosome}:1:A:G"),
                phenotype_id: Arc::from(phenotype_id),
                // A fresh `Arc` on every row, matching a producer that did not
                // share the counting repo's interner. The counter must still
                // collapse these to one sample-set / phenotype entry.
            },
            sample_set_id: Arc::from(sample_set_id),
            chromosome: Arc::from(chromosome),
            position: 1,
            p_value: 0.05,
            score_p_value: None,
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: error_kind.map(|_| "example detail".to_string()),
            error_kind,
            result_status: if error_kind.is_some() {
                ResultStatus::Failed
            } else {
                ResultStatus::Ok
            },
            score_beta: None,
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: None,
            standard_error: None,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type,
            table: table(),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    fn fisher_row(
        phenotype_id: &str,
        error_kind: Option<GwasErrorKind>,
        route: FisherRoute,
    ) -> AssociationResult {
        let mut row = row(
            phenotype_id,
            "eur",
            "chr1",
            RegressionType::FisherExact,
            error_kind,
        );
        row.stamp_fisher_route(route);
        row
    }

    fn counting_repo(
        partition_config: Option<PartitionConfig>,
        recorder: Arc<GwasErrorLedger>,
        interner: Arc<StringInterner>,
    ) -> (CountingResultsRepository, Arc<RecordingRepo>) {
        let inner = Arc::new(RecordingRepo::new());
        let repo = CountingResultsRepository::new(
            Box::new(SharedRecordingRepo(Arc::clone(&inner))),
            partition_config,
            recorder,
            interner,
        );
        (repo, inner)
    }

    /// `ResultsRepository` is not implemented for `Arc<T>`, and the counting
    /// wrapper takes ownership of the inner sink. This forwards so the test
    /// can still read the recorded counts.
    struct SharedRecordingRepo(Arc<RecordingRepo>);

    impl ResultsRepository<AssociationResult> for SharedRecordingRepo {
        fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
            self.0.store_batch(results)
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// The runner publishes a partition by the key it renders from the
    /// planned work unit; staging files the partition's rows under the key
    /// it renders from a row. The two must be one spelling.
    #[test]
    fn a_work_units_partition_key_is_its_rows_staging_key() {
        let row = row("pheno-1.v2", "eur", "chr1", RegressionType::ScoreTest, None);
        let unit = GwasWorkUnit::new(
            Arc::clone(&row.sample_set_id),
            Arc::clone(&row.variant_phenotype_pair.phenotype_id),
            Arc::clone(&row.chromosome),
        );
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        assert_eq!(
            super::gwas_partition_key(&unit).unwrap(),
            config.extract_partition_key(&row).unwrap()
        );
    }

    /// The counter reports what its inner repository reports, so the
    /// runner refuses a block off its plan exactly when staging seals.
    #[test]
    fn a_counted_repository_seals_when_its_inner_one_does() {
        struct Sealing;
        impl ResultsRepository<AssociationResult> for Sealing {
            fn store_batch(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
                Ok(())
            }

            fn seals_partitions(&self) -> bool {
                true
            }

            fn finalize(&self) -> Result<(), Box<dyn Error>> {
                Ok(())
            }
        }
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let sealing = CountingResultsRepository::new(
            Box::new(Sealing),
            None,
            Arc::clone(&recorder) as Arc<_>,
            Arc::clone(&interner),
        );
        assert!(sealing.seals_partitions());
        let (plain, _) = counting_repo(None, recorder, interner);
        assert!(!plain.seals_partitions());
    }

    #[test]
    fn empty_batch_forwards_and_leaves_counters_at_zero() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, inner) = counting_repo(None, recorder, interner);

        repo.store_batch(&[]).unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.total_results_count, 0);
        assert_eq!(stats.results_file_count, 0);
        assert!(stats.phenotype_ids_processed.is_empty());
        assert!(stats.sample_set_stats.is_empty());
        assert_eq!(inner.batches.load(Ordering::SeqCst), 0);
        assert_eq!(inner.rows.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn repeated_ids_count_once_and_bucket_every_regression_type() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, inner) = counting_repo(None, recorder, interner);

        // Two fresh Arcs per id. Counters key by the `Arc<str>` content, so
        // these collapse to one sample-set entry and two phenotype ids.
        let batch = vec![
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
            row("height", "eur", "chr1", RegressionType::SPA, None),
            row(
                "height",
                "eur",
                "chr1",
                RegressionType::FirthRegression,
                None,
            ),
            fisher_row("height", None, FisherRoute::CalledCell),
            row("bmi", "eur", "chr1", RegressionType::LinearRegression, None),
            row(
                "bmi",
                "eur",
                "chr2",
                RegressionType::LogisticRegression,
                None,
            ),
            row("bmi", "afr", "chr1", RegressionType::None, None),
        ];

        repo.store_batch(&batch).unwrap();

        let stats = repo.into_stats();
        assert_eq!(stats.total_results_count, 7);
        // No partition config: one file per batch, not one per row.
        assert_eq!(stats.results_file_count, 1);
        assert_eq!(
            stats
                .phenotype_ids_processed
                .iter()
                .map(String::as_str)
                .collect::<std::collections::HashSet<_>>(),
            ["height", "bmi"].into_iter().collect()
        );
        assert_eq!(stats.sample_set_stats.len(), 2);

        let mut by_sample_set: std::collections::HashMap<_, _> = stats
            .sample_set_stats
            .into_iter()
            .map(|entry| (entry.sample_set_id.clone(), entry))
            .collect();
        let eur = by_sample_set.remove("eur").unwrap();
        assert_eq!(eur.results_count(), 6);
        assert_eq!(eur.results_file_count, 1);
        assert_eq!(eur.counts().n_score_tests, 1);
        assert_eq!(eur.counts().n_spa_tests, 1);
        assert_eq!(eur.counts().n_firth_regressions, 1);
        assert_eq!(eur.counts().n_fisher_exact, 1);
        assert_eq!(eur.counts().n_linear_regressions, 1);
        // LogisticRegression and None are not terminal provenance buckets.
        assert_eq!(
            eur.counts().n_score_tests
                + eur.counts().n_spa_tests
                + eur.counts().n_firth_regressions
                + eur.counts().n_fisher_exact
                + eur.counts().n_linear_regressions,
            5
        );

        let afr = by_sample_set.remove("afr").unwrap();
        assert_eq!(afr.results_count(), 1);
        assert_eq!(afr.results_file_count, 0);
        assert_eq!(afr.counts().n_score_tests, 0);
        assert!(by_sample_set.is_empty());
        assert_eq!(inner.rows.load(Ordering::SeqCst), 7);
    }

    /// Equal ids in separate allocations miss the pointer fast path and still
    /// fold into one tally through the string-keyed map.
    #[test]
    fn pair_tallies_merge_equal_ids_held_in_separate_allocations() {
        let mut tallies = super::BatchPairTallies::default();
        for _ in 0..3 {
            let sample_set: Arc<str> = Arc::from("eur");
            let phenotype: Arc<str> = Arc::from("t2d");
            tallies.count_row(&sample_set, &phenotype, &RegressionType::ScoreTest, None);
        }
        let pairs = tallies.into_pairs();
        assert_eq!(pairs.len(), 1);
        let tally = pairs.values().next().unwrap();
        assert_eq!((tally.rows, tally.counts.n_score_tests), (3, 3));
    }

    /// Pairs that interleave inside a batch, and a pair that returns in a
    /// later batch, fold into one tally each. The sample-set totals are the
    /// sums of those tallies.
    #[test]
    fn phenotype_stats_fold_interleaved_and_repeated_pairs() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _inner) = counting_repo(None, recorder, interner);

        repo.store_batch(&[
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
            row("bmi", "eur", "chr1", RegressionType::LinearRegression, None),
            row("height", "eur", "chr1", RegressionType::SPA, None),
            row("height", "eur", "chr1", RegressionType::None, None),
        ])
        .unwrap();
        repo.store_batch(&[row(
            "height",
            "eur",
            "chr2",
            RegressionType::ScoreTest,
            None,
        )])
        .unwrap();

        let eur = repo.into_stats().sample_set_stats.remove(0);
        let by_phenotype: Vec<_> = eur
            .phenotype_stats
            .iter()
            .map(|p| {
                (
                    p.phenotype_id.as_str(),
                    p.results_count,
                    p.counts.n_score_tests,
                    p.counts.n_spa_tests,
                    p.counts.n_linear_regressions,
                )
            })
            .collect();
        assert_eq!(
            by_phenotype,
            [("bmi", 1, 0, 0, 1), ("height", 4, 2, 1, 0)],
            "sorted by phenotype id; None rows count toward results_count only"
        );
        assert_eq!(eur.results_count(), 5);
        assert_eq!(eur.counts().n_score_tests, 2);
        assert_eq!(eur.counts().total(), 4);
    }

    #[test]
    fn fisher_rows_are_split_by_the_stamped_route() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _) = counting_repo(None, recorder, interner);
        let batch = vec![
            fisher_row("height", None, FisherRoute::CalledCell),
            fisher_row("height", None, FisherRoute::CalledCell),
            fisher_row(
                "height",
                Some(GwasErrorKind::FisherFallbackInsufficientSamplesForRegression),
                FisherRoute::FewSamples,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::RegressionSkippedLowSampleBound),
                FisherRoute::SparseCorrection,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::ScoreComputation),
                FisherRoute::FailedFit,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::FirthNonConvergence),
                FisherRoute::FailedFit,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::FisherFallbackNoNullModelAvailable),
                FisherRoute::NoNullModel,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::FisherFallbackDegenerateNullModel),
                FisherRoute::NoNullModel,
            ),
            row(
                "height",
                "eur",
                "chr1",
                RegressionType::ScoreTest,
                Some(GwasErrorKind::ScoreComputation),
            ),
        ];
        repo.store_batch(&batch).unwrap();

        let eur = repo
            .into_stats()
            .sample_set_stats
            .into_iter()
            .find(|entry| entry.sample_set_id == "eur")
            .unwrap();
        assert_eq!(
            eur.counts().n_fisher_exact_by_route,
            crate::entities::FisherRouteCounts {
                few_samples: 1,
                called_cell: 2,
                sparse_correction: 1,
                failed_fit: 2,
                no_null_model: 2,
            }
        );
        assert_eq!(eur.counts().n_fisher_exact, 8);
        assert_eq!(
            eur.counts().n_fisher_exact_by_route.total(),
            eur.counts().n_fisher_exact
        );
    }

    /// A called-cell row has `error_kind: None`. An unrelated kind on a
    /// stamped row must not move the count to `failed_fit`.
    #[test]
    fn fisher_route_count_follows_the_stamp_not_error_kind() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _) = counting_repo(None, recorder, interner);
        repo.store_batch(&[
            fisher_row("height", None, FisherRoute::CalledCell),
            fisher_row(
                "height",
                Some(GwasErrorKind::FirthNonConvergence),
                FisherRoute::CalledCell,
            ),
            fisher_row(
                "height",
                Some(GwasErrorKind::ScoreComputation),
                FisherRoute::SparseCorrection,
            ),
        ])
        .unwrap();

        let eur = repo
            .into_stats()
            .sample_set_stats
            .into_iter()
            .find(|entry| entry.sample_set_id == "eur")
            .unwrap();
        assert_eq!(
            eur.counts().n_fisher_exact_by_route,
            crate::entities::FisherRouteCounts {
                few_samples: 0,
                called_cell: 2,
                sparse_correction: 1,
                failed_fit: 0,
                no_null_model: 0,
            }
        );
        assert_eq!(
            eur.counts().n_fisher_exact_by_route.total(),
            eur.counts().n_fisher_exact
        );
    }

    #[test]
    fn timing_accumulates_on_the_same_sample_set_entry() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _) = counting_repo(None, recorder, interner);

        repo.add_sample_set_timing("eur", 1.5);
        repo.add_sample_set_timing("eur", 0.5);
        repo.store_batch(&[row(
            "height",
            "eur",
            "chr1",
            RegressionType::ScoreTest,
            None,
        )])
        .unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.sample_set_stats.len(), 1);
        let eur = &stats.sample_set_stats[0];
        assert_eq!(eur.sample_set_id, "eur");
        assert_eq!(eur.processing_time_seconds, 2.0);
        assert_eq!(eur.results_count(), 1);
        assert_eq!(eur.counts().n_score_tests, 1);
    }

    #[test]
    fn partitioned_file_counts_follow_distinct_partition_keys() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, _) = counting_repo(Some(config.clone()), recorder.clone(), interner);

        // Two phenotypes x two chromosomes under one sample set, plus a
        // second sample set that shares a phenotype string. File counts are
        // unique Hive keys, not unique work-unit triplets and not row counts.
        let mut batch = Vec::new();
        for _ in 0..3 {
            batch.push(row(
                "height",
                "eur",
                "chr1",
                RegressionType::ScoreTest,
                Some(GwasErrorKind::SpaCorrectionFailed),
            ));
            batch.push(row(
                "height",
                "eur",
                "chr2",
                RegressionType::ScoreTest,
                None,
            ));
        }
        batch.push(fisher_row(
            "bmi",
            Some(GwasErrorKind::FirthNonConvergence),
            FisherRoute::FailedFit,
        ));
        batch.push(row(
            "height",
            "afr",
            "chr1",
            RegressionType::ScoreTest,
            None,
        ));

        repo.store_batch(&batch).unwrap();

        let expected = config.extract_partition_key(&batch[0]).unwrap();
        assert_eq!(expected, "sample_set_id=eur/phenotype_id=height/chrom=chr1");

        let stats = repo.get_stats();
        assert_eq!(stats.total_results_count, 8);
        // sample_set_id x phenotype_id x chrom: height/eur/chr1, height/eur/chr2,
        // bmi/eur/chr1, height/afr/chr1.
        assert_eq!(stats.results_file_count, 4);

        let mut by_sample_set: std::collections::HashMap<_, _> = stats
            .sample_set_stats
            .into_iter()
            .map(|entry| (entry.sample_set_id.clone(), entry))
            .collect();
        let eur = by_sample_set.remove("eur").unwrap();
        assert_eq!(eur.results_count(), 7);
        assert_eq!(eur.results_file_count, 3);
        assert_eq!(eur.counts().n_score_tests, 6);
        assert_eq!(eur.counts().n_fisher_exact, 1);
        let afr = by_sample_set.remove("afr").unwrap();
        assert_eq!(afr.results_count(), 1);
        assert_eq!(afr.results_file_count, 1);

        let summary = recorder.drain_into_summary();
        let mut recorded: Vec<_> = summary
            .exceptions
            .iter()
            .map(|record| {
                (
                    record.work_unit.sample_set_id.as_ref(),
                    record.work_unit.phenotype_id.as_ref(),
                    record.work_unit.chromosome.as_ref(),
                    record.kind,
                    record.n_rows,
                )
            })
            .collect();
        recorded.sort_by_key(|row| (row.0.to_string(), row.1.to_string(), row.3.serde_name()));
        assert_eq!(
            recorded,
            vec![
                ("eur", "bmi", "chr1", GwasErrorKind::FirthNonConvergence, 1),
                (
                    "eur",
                    "height",
                    "chr1",
                    GwasErrorKind::SpaCorrectionFailed,
                    3
                ),
            ]
        );
    }

    #[test]
    fn a_second_batch_accumulates_on_interned_keys() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(Some(GwasErrorKind::NoResultsEmitted)));
        recorder.register_planned([GwasWorkUnit::new(
            interner.intern("eur"),
            interner.intern("height"),
            interner.intern("chr1"),
        )]);
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, _) = counting_repo(Some(config), recorder.clone(), interner);

        repo.store_batch(&[row(
            "height",
            "eur",
            "chr1",
            RegressionType::ScoreTest,
            None,
        )])
        .unwrap();
        repo.store_batch(&[row(
            "height",
            "eur",
            "chr1",
            RegressionType::ScoreTest,
            None,
        )])
        .unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.total_results_count, 2);
        assert_eq!(stats.results_file_count, 2);
        assert_eq!(stats.sample_set_stats.len(), 1);
        assert_eq!(stats.sample_set_stats[0].results_count(), 2);
        assert_eq!(stats.sample_set_stats[0].results_file_count, 2);
        assert_eq!(stats.sample_set_stats[0].counts().n_score_tests, 2);
        assert_eq!(recorder.work_units_with_results(), 1);
    }

    #[test]
    fn a_repeated_triplet_counts_as_one_file_inside_the_batch() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, _) = counting_repo(Some(config), recorder, interner);

        let batch = vec![
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
            row("height", "eur", "chr1", RegressionType::SPA, None),
        ];
        repo.store_batch(&batch).unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.results_file_count, 1);
        assert_eq!(stats.sample_set_stats.len(), 1);
        assert_eq!(stats.sample_set_stats[0].results_file_count, 1);
        assert_eq!(stats.sample_set_stats[0].results_count(), 3);
    }

    #[test]
    fn an_alternating_batch_counts_a_revisited_triplet_once() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, _) = counting_repo(Some(config), recorder, interner);

        // More than a handful of partitions, revisited out of order. The
        // file count is the distinct triplet count, not the row count.
        let mut batch = Vec::new();
        for chrom in ["chr1", "chr2", "chr3", "chr4", "chr5", "chr6"] {
            batch.push(row("height", "eur", chrom, RegressionType::ScoreTest, None));
        }
        for chrom in ["chr6", "chr1", "chr3"] {
            batch.push(row("height", "eur", chrom, RegressionType::ScoreTest, None));
        }
        repo.store_batch(&batch).unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.results_file_count, 6);
        assert_eq!(stats.sample_set_stats.len(), 1);
        assert_eq!(stats.sample_set_stats[0].results_file_count, 6);
        assert_eq!(stats.sample_set_stats[0].results_count(), 9);
    }

    #[test]
    fn interned_and_foreign_handles_share_one_partition_file_count() {
        let interner = Arc::new(StringInterner::new());
        let eur = interner.intern("eur");
        let height = interner.intern("height");
        let chr1 = interner.intern("chr1");
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, _) = counting_repo(Some(config), recorder, Arc::clone(&interner));

        let mut interned = row("height", "eur", "chr1", RegressionType::ScoreTest, None);
        interned.variant_phenotype_pair.phenotype_id = Arc::clone(&height);
        interned.sample_set_id = Arc::clone(&eur);
        interned.chromosome = Arc::clone(&chr1);
        // Same text, different allocations. `intern_arc` resolves these to
        // the handles already in the set, so the second row is not a new file.
        let foreign = row("height", "eur", "chr1", RegressionType::ScoreTest, None);
        assert!(!Arc::ptr_eq(&eur, &foreign.sample_set_id));

        repo.store_batch(&[interned, foreign]).unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.results_file_count, 1);
        assert_eq!(stats.sample_set_stats.len(), 1);
        assert_eq!(stats.sample_set_stats[0].results_file_count, 1);
        assert_eq!(stats.sample_set_stats[0].results_count(), 2);
    }

    #[test]
    fn an_unpartitioned_batch_assigns_its_one_file_to_the_first_sample_set() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _) = counting_repo(None, recorder, interner);

        repo.store_batch(&[
            row("height", "afr", "chr1", RegressionType::ScoreTest, None),
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
        ])
        .unwrap();

        let mut by_sample_set: std::collections::HashMap<_, _> = repo
            .get_stats()
            .sample_set_stats
            .into_iter()
            .map(|entry| (entry.sample_set_id.clone(), entry.results_file_count))
            .collect();
        assert_eq!(by_sample_set.remove("afr"), Some(1));
        assert_eq!(by_sample_set.remove("eur"), Some(0));
    }

    #[test]
    fn a_foreign_arc_with_the_same_text_shares_the_interned_counter() {
        let interner = Arc::new(StringInterner::new());
        interner.intern("eur");
        interner.intern("height");
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let (repo, _) = counting_repo(None, recorder, interner);

        // `row` builds a fresh `Arc` that is not the interned allocation.
        repo.store_batch(&[
            row("height", "eur", "chr1", RegressionType::ScoreTest, None),
            row("height", "eur", "chr1", RegressionType::SPA, None),
        ])
        .unwrap();

        let stats = repo.get_stats();
        assert_eq!(stats.sample_set_stats.len(), 1);
        assert_eq!(stats.sample_set_stats[0].results_count(), 2);
        assert_eq!(stats.phenotype_ids_processed.len(), 1);
    }

    #[test]
    fn an_invalid_partition_value_fails_the_batch_and_counts_no_file() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, inner) = counting_repo(Some(config), recorder, interner);

        let error = repo
            .store_batch(&[row(
                "height/extra",
                "eur",
                "chr1",
                RegressionType::ScoreTest,
                None,
            )])
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("disallowed") || message.contains("partition"),
            "{message}"
        );

        let stats = repo.get_stats();
        assert_eq!(stats.results_file_count, 0);
        assert!(stats
            .sample_set_stats
            .iter()
            .all(|entry| entry.results_file_count == 0));
        assert_eq!(inner.batches.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_valid_row_followed_by_a_reserved_partition_value_publishes_nothing() {
        let interner = Arc::new(StringInterner::new());
        let recorder = Arc::new(GwasErrorLedger::new(None));
        let config = PartitionConfig::new(gwas_partitioned_schema()).unwrap();
        let (repo, inner) = counting_repo(Some(config), recorder, interner);

        let error = repo
            .store_batch(&[
                row("height", "eur", "chr1", RegressionType::ScoreTest, None),
                row(
                    "__HIVE_DEFAULT_PARTITION__",
                    "eur",
                    "chr1",
                    RegressionType::ScoreTest,
                    None,
                ),
            ])
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("reserved") || message.contains("partition"),
            "{message}"
        );

        let stats = repo.get_stats();
        assert_eq!(stats.total_results_count, 0);
        assert_eq!(stats.results_file_count, 0);
        assert!(stats.phenotype_ids_processed.is_empty());
        assert!(stats.sample_set_stats.is_empty());
        assert_eq!(inner.batches.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod schema_tests {
    use super::{
        gwas_partitioned_schema, gwas_physical_schema, gwas_results_schema,
        results_to_record_batch_with_schema,
    };
    use crate::entities::{
        AssociationResult, BinaryContingencyTable, FisherRoute, GwasErrorKind, RegressionType,
        ResultStatus, VariantPhenotypePair,
    };
    use arrow::array::{Array, BooleanArray, Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::DataType;
    use empiroar_results::verify_schema_alignment;
    use empiroar_storage::partition_columns;
    use std::sync::Arc;

    /// The published column list. Later slices insert at named anchors; this
    /// pin is what makes an accidental reorder or type change fail here
    /// rather than in a reader.
    const PUBLISHED: &[(&str, DataType, bool)] = &[
        ("genetic_entity_id", DataType::Utf8, false),
        ("phenotype_id", DataType::Utf8, false),
        ("sample_set_id", DataType::Utf8, false),
        (partition_columns::CHROM, DataType::Utf8, false),
        ("position", DataType::UInt32, false),
        ("effect_allele", DataType::Utf8, true),
        ("other_allele", DataType::Utf8, true),
        ("p_value", DataType::Float64, true),
        ("score_p_value", DataType::Float64, true),
        ("firth_p_value", DataType::Float64, true),
        ("spa_p_value", DataType::Float64, true),
        ("fe_p_value", DataType::Float64, true),
        ("chi_square", DataType::Float64, true),
        ("neg_log10_p_value", DataType::Float64, true),
        ("error_details", DataType::Utf8, true),
        ("error_kind", DataType::Utf8, true),
        ("score_beta", DataType::Float32, true),
        ("firth_beta", DataType::Float32, true),
        ("score_odds_ratio", DataType::Float32, true),
        ("firth_odds_ratio", DataType::Float32, true),
        ("contingency_odds_ratio", DataType::Float32, true),
        ("standard_error", DataType::Float32, true),
        ("regression_type", DataType::Utf8, false),
        ("n_alt_cases", DataType::UInt32, false),
        ("n_alt_controls", DataType::UInt32, false),
        ("n_ref_cases", DataType::UInt32, false),
        ("n_ref_controls", DataType::UInt32, false),
        ("n_samples", DataType::UInt32, false),
        ("n_cases", DataType::UInt32, false),
        ("n_controls", DataType::UInt32, false),
        ("n_alt_alleles", DataType::UInt32, false),
        ("n_ref_alleles", DataType::UInt32, false),
        ("aaf", DataType::Float32, true),
        ("aaf_cases", DataType::Float32, true),
        ("aaf_controls", DataType::Float32, true),
        ("min_cell_count", DataType::UInt32, false),
        ("n_gt_missing", DataType::UInt32, false),
        ("forced_firth", DataType::Boolean, true),
        ("forced_firth_attempted", DataType::Boolean, true),
        ("odds_ratio", DataType::Float32, true),
        ("beta", DataType::Float32, true),
    ];

    fn table(
        cells: (u32, u32, u32, u32),
        n: u32,
        cases: u32,
        controls: u32,
    ) -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: cells.0,
            n_alt_controls: cells.1,
            n_ref_cases: cells.2,
            n_ref_controls: cells.3,
            n,
            n_cases: cases,
            n_controls: controls,
            n_alt_alleles: cells.0 + cells.1,
            n_ref_alleles: cells.2 + cells.3,
            min_cell_count: cells.0.min(cells.1).min(cells.2).min(cells.3),
            n_gt_missing: 2,
        }
    }

    /// Score row with every optional populated, plus a Fisher row whose
    /// optionals are all `None` and whose headline estimates fall back.
    fn fixture_rows() -> [AssociationResult; 2] {
        let score = AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:100:A:G".to_string(),
                phenotype_id: Arc::from("height"),
            },
            sample_set_id: Arc::from("eur"),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value: 1.5e-8,
            score_p_value: Some(1.5e-8),
            firth_p_value: Some(2.5e-8),
            spa_p_value: Some(3.5e-8),
            fe_p_value: Some(4.5e-8),
            error_details: Some("score caveat".to_string()),
            error_kind: Some(GwasErrorKind::SpaCorrectionFailed),
            result_status: ResultStatus::OkWithCaveat,
            score_beta: Some(0.25),
            firth_beta: Some(0.5),
            score_odds_ratio: Some(1.25),
            firth_odds_ratio: Some(1.5),
            contingency_odds_ratio: Some(1.1),
            beta: Some(0.4),
            standard_error: Some(0.05),
            chi_square: Some(30.0),
            score_statistic: Some(5.0),
            score_variance: Some(1.0),
            regression_type: RegressionType::ScoreTest,
            table: table((10, 20, 30, 40), 100, 20, 80),
            forced_firth: Some(false),
            forced_firth_attempted: Some(true),
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        };
        let fisher = AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr2:200:C:T".to_string(),
                phenotype_id: Arc::from("bmi"),
            },
            sample_set_id: Arc::from("afr"),
            chromosome: Arc::from("chr2"),
            position: 200,
            p_value: 0.04,
            score_p_value: None,
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: Some(0.04),
            error_details: None,
            error_kind: Some(GwasErrorKind::FirthNonConvergence),
            result_status: ResultStatus::Failed,
            score_beta: None,
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: Some(2.0),
            beta: None,
            standard_error: None,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::FisherExact,
            table: table((1, 2, 3, 4), 10, 2, 8),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: Some(true),
            reoriented: true,
            fisher_route: Some(FisherRoute::FailedFit),
            alleles: None,
        };
        [score, fisher]
    }

    #[test]
    fn published_gwas_schema_is_pinned() {
        let schema = gwas_results_schema();
        assert_eq!(schema.fields().len(), PUBLISHED.len());
        for (field, (name, data_type, nullable)) in schema.fields().iter().zip(PUBLISHED) {
            assert_eq!(field.name(), *name);
            assert_eq!(field.data_type(), data_type);
            assert_eq!(field.is_nullable(), *nullable);
        }
    }

    fn utf8(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
        let array = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        (0..array.len())
            .map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i).to_string())
                }
            })
            .collect()
    }

    fn f64s(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<f64>> {
        let array = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        (0..array.len())
            .map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i))
                }
            })
            .collect()
    }

    fn f32s(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<f32>> {
        let array = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        (0..array.len())
            .map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i))
                }
            })
            .collect()
    }

    fn u32s(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<u32> {
        let array = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(array.null_count(), 0, "{name} is non-nullable");
        array.values().to_vec()
    }

    fn bools(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<bool>> {
        let array = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        (0..array.len())
            .map(|i| {
                if array.is_null(i) {
                    None
                } else {
                    Some(array.value(i))
                }
            })
            .collect()
    }

    #[test]
    fn materialized_values_match_rows_for_every_column() {
        let rows = fixture_rows();
        let batch =
            results_to_record_batch_with_schema(&rows, &gwas_results_schema()).expect("batch");

        assert_eq!(
            utf8(&batch, "genetic_entity_id"),
            vec![
                Some("chr1:100:A:G".to_string()),
                Some("chr2:200:C:T".to_string())
            ]
        );
        assert_eq!(
            utf8(&batch, "phenotype_id"),
            vec![Some("height".to_string()), Some("bmi".to_string())]
        );
        assert_eq!(
            utf8(&batch, "sample_set_id"),
            vec![Some("eur".to_string()), Some("afr".to_string())]
        );
        assert_eq!(
            utf8(&batch, "chrom"),
            vec![Some("chr1".to_string()), Some("chr2".to_string())]
        );
        assert_eq!(u32s(&batch, "position"), vec![100, 200]);
        assert_eq!(f64s(&batch, "p_value"), vec![Some(1.5e-8), None]);
        assert_eq!(f64s(&batch, "score_p_value"), vec![Some(1.5e-8), None]);
        assert_eq!(f64s(&batch, "firth_p_value"), vec![Some(2.5e-8), None]);
        assert_eq!(f64s(&batch, "spa_p_value"), vec![Some(3.5e-8), None]);
        assert_eq!(f64s(&batch, "fe_p_value"), vec![Some(4.5e-8), Some(0.04)]);
        // The score row's kind does not describe ScoreTest, so -log10 follows
        // the emitted headline. The Fisher row is a salvage, so both are null.
        let score_log = rows[0].neg_log10_p_value();
        assert!(score_log.is_some());
        assert_eq!(f64s(&batch, "neg_log10_p_value"), vec![score_log, None]);
        assert_eq!(
            utf8(&batch, "error_details"),
            vec![Some("score caveat".to_string()), None]
        );
        assert_eq!(
            utf8(&batch, "error_kind"),
            vec![
                Some("spa_correction_failed".to_string()),
                Some("firth_non_convergence".to_string())
            ]
        );
        assert_eq!(f32s(&batch, "score_beta"), vec![Some(0.25), None]);
        assert_eq!(f32s(&batch, "firth_beta"), vec![Some(0.5), None]);
        assert_eq!(f32s(&batch, "score_odds_ratio"), vec![Some(1.25), None]);
        assert_eq!(f32s(&batch, "firth_odds_ratio"), vec![Some(1.5), None]);
        assert_eq!(
            f32s(&batch, "contingency_odds_ratio"),
            vec![Some(1.1), Some(2.0)]
        );
        assert_eq!(f32s(&batch, "standard_error"), vec![Some(0.05), None]);
        assert_eq!(
            utf8(&batch, "regression_type"),
            vec![
                Some("ScoreTest".to_string()),
                Some("FisherExact".to_string())
            ]
        );
        assert_eq!(u32s(&batch, "n_alt_cases"), vec![10, 1]);
        assert_eq!(u32s(&batch, "n_alt_controls"), vec![20, 2]);
        assert_eq!(u32s(&batch, "n_ref_cases"), vec![30, 3]);
        assert_eq!(u32s(&batch, "n_ref_controls"), vec![40, 4]);
        assert_eq!(u32s(&batch, "n_samples"), vec![100, 10]);
        assert_eq!(u32s(&batch, "n_cases"), vec![20, 2]);
        assert_eq!(u32s(&batch, "n_controls"), vec![80, 8]);
        assert_eq!(u32s(&batch, "n_alt_alleles"), vec![30, 3]);
        assert_eq!(u32s(&batch, "n_ref_alleles"), vec![70, 7]);
        assert_eq!(f32s(&batch, "aaf"), vec![Some(0.3), Some(0.3)]);
        assert_eq!(
            f32s(&batch, "aaf_cases"),
            vec![Some(10.0 / 40.0), Some(0.25)]
        );
        assert_eq!(
            f32s(&batch, "aaf_controls"),
            vec![Some(20.0 / 60.0), Some(2.0 / 6.0)]
        );
        assert_eq!(u32s(&batch, "min_cell_count"), vec![10, 1]);
        assert_eq!(u32s(&batch, "n_gt_missing"), vec![2, 2]);
        assert_eq!(bools(&batch, "forced_firth"), vec![Some(false), None]);
        assert_eq!(
            bools(&batch, "forced_firth_attempted"),
            vec![Some(true), None]
        );
        // Firth wins on the score row; the Fisher row has only the contingency OR.
        assert_eq!(f32s(&batch, "odds_ratio"), vec![Some(1.5), Some(2.0)]);
        // Explicit beta wins on the score row; the Fisher row has nothing to fall back to.
        assert_eq!(f32s(&batch, "beta"), vec![Some(0.4), None]);
    }

    #[test]
    fn association_result_batch_matches_its_declared_schema() {
        verify_schema_alignment(&fixture_rows())
            .expect("AssociationResult must materialize its declared physical schema");
    }

    #[test]
    fn every_column_builds_its_declared_type_and_nullability() {
        let rows = fixture_rows();
        for column in super::columns::GwasColumn::ALL {
            let array = column.build(&rows);
            assert_eq!(array.data_type(), &column.data_type(), "{}", column.name());
            assert_eq!(array.len(), rows.len());
            if column.nullable() {
                continue;
            }
            assert_eq!(array.null_count(), 0, "{} is non-nullable", column.name());
        }
    }

    #[test]
    fn an_unknown_column_is_rejected_by_name() {
        use arrow::datatypes::{DataType, Field};
        let rows = fixture_rows();
        let schema = arrow::datatypes::Schema::new(vec![Field::new(
            "not_a_gwas_column",
            DataType::Utf8,
            true,
        )]);
        let err = results_to_record_batch_with_schema(&rows, &schema)
            .expect_err("an unknown column must be named");
        assert!(
            err.to_string().contains("not_a_gwas_column"),
            "error should name the column: {err}"
        );
    }

    #[test]
    fn a_subset_schema_materializes_exactly_that_subset() {
        use arrow::datatypes::{DataType, Field};
        let rows = fixture_rows();
        let schema = arrow::datatypes::Schema::new(vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("p_value", DataType::Float64, true),
        ]);
        let batch = results_to_record_batch_with_schema(&rows, &schema).expect("subset");
        let produced = batch.schema();
        let names: Vec<&str> = produced
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(names, ["genetic_entity_id", "position", "p_value"]);
        assert_eq!(u32s(&batch, "position"), vec![100, 200]);
        assert_eq!(f64s(&batch, "p_value"), vec![Some(1.5e-8), None]);
    }

    /// Deleting a column from the catalog would drop it from every file
    /// without a compile error. Pin every column this crate depends on so
    /// a deletion is loud.
    #[test]
    fn gwas_results_schema_contains_forced_firth_attempted_nullable_boolean() {
        let schema = gwas_results_schema();
        let field = schema
            .field_with_name("forced_firth_attempted")
            .expect("forced_firth_attempted must be in the canonical GWAS results schema");
        assert_eq!(field.data_type(), &DataType::Boolean);
        assert!(
            field.is_nullable(),
            "forced_firth_attempted must remain nullable so legacy rows can omit it"
        );
    }

    #[test]
    fn gwas_results_schema_contains_forced_firth_nullable_boolean() {
        // Sister assertion for the existing forced_firth column. Pinning
        // both prevents an accidental rename or deletion of either flag.
        let schema = gwas_results_schema();
        let field = schema
            .field_with_name("forced_firth")
            .expect("forced_firth must be in the canonical GWAS results schema");
        assert_eq!(field.data_type(), &DataType::Boolean);
        assert!(field.is_nullable(), "forced_firth must remain nullable");
    }

    #[test]
    fn gwas_results_schema_contains_error_kind_nullable_utf8() {
        // The counting repo reads `error_kind` as the typed key for
        // per-triplet aggregation. Persisting it on the row alongside
        // `error_details` lets downstream consumers attribute failures
        // without parsing the human-readable diagnostic prefix. Pin the
        // column type and nullability so a deletion or rename is loud.
        let schema = gwas_results_schema();
        let field = schema
            .field_with_name("error_kind")
            .expect("error_kind must be in the canonical GWAS results schema");
        assert_eq!(field.data_type(), &DataType::Utf8);
        assert!(
            field.is_nullable(),
            "error_kind must remain nullable so success rows can omit it"
        );
    }

    #[test]
    fn gwas_results_schema_p_value_is_nullable_float64() {
        let schema = gwas_results_schema();
        let field = schema.field_with_name("p_value").expect("p_value");
        assert_eq!(field.data_type(), &DataType::Float64);
        assert!(
            field.is_nullable(),
            "p_value is null when error_kind describes the terminal test and when the headline is non-finite"
        );
    }

    /// A kind that does not describe the terminal test keeps a finite headline.
    /// A non-finite headline is null. Auxiliary p-values and `error_kind` are
    /// unchanged.
    #[test]
    fn emitted_headline_follows_the_terminal_test() {
        let mut rows = fixture_rows();
        let mut clean = rows[1].clone();
        clean.p_value = 0.04;
        clean.error_kind = None;
        clean.error_details = None;
        clean.result_status = ResultStatus::Ok;
        let mut non_finite = rows[1].clone();
        non_finite.p_value = f64::NAN;
        non_finite.error_kind = None;
        non_finite.result_status = ResultStatus::Failed;
        rows[0].p_value = 0.042;
        rows[0].fe_p_value = Some(0.042);

        let batch = results_to_record_batch_with_schema(
            &[rows[0].clone(), clean.clone(), non_finite],
            &gwas_results_schema(),
        )
        .expect("batch");

        let p_value = batch
            .column_by_name("p_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert!(!p_value.is_null(0));
        assert_eq!(p_value.value(0), 0.042);
        assert!(!p_value.is_null(1));
        assert_eq!(p_value.value(1), 0.04);
        assert!(p_value.is_null(2));
        assert_eq!(
            batch.column_by_name("p_value").unwrap().is_null(0),
            rows[0]
                .error_kind
                .is_some_and(|kind| kind.describes_terminal_test(&rows[0].regression_type))
        );
        assert_eq!(
            f64s(&batch, "fe_p_value"),
            vec![Some(0.042), Some(0.04), Some(0.04)]
        );
        assert_eq!(
            utf8(&batch, "error_kind"),
            vec![Some("spa_correction_failed".to_string()), None, None,]
        );
        assert_eq!(clean.p_value, 0.04);
    }

    #[test]
    fn physical_schema_drops_partition_columns_but_keeps_the_rest_in_order() {
        // The physical schema is what the writer actually materializes on
        // disk. It must omit phenotype_id/sample_set_id/chrom (encoded in
        // the Hive-style directory path instead) while preserving the
        // order of every other logical column.
        let logical = gwas_results_schema();
        let physical = gwas_physical_schema();

        let expected: Vec<&str> = logical
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .filter(|name| {
                !matches!(
                    *name,
                    "phenotype_id" | partition_columns::SAMPLE_SET_ID | partition_columns::CHROM
                )
            })
            .collect();
        let actual: Vec<&str> = physical
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();

        assert_eq!(actual, expected);
        assert_eq!(physical.fields().len(), logical.fields().len() - 3);
    }

    /// Stronger than the name-order check above: the physical schema is
    /// *derived* by `PartitionedSchema::from_logical` rather than by a
    /// hand-written `matches!` filter, so pin the whole field — type and
    /// nullability included — against an independently computed expectation.
    /// A derivation that silently changed nullability would still satisfy a
    /// name-set or name-order comparison.
    #[test]
    fn physical_schema_fields_match_the_logical_ones_field_for_field() {
        use arrow::datatypes::Field;

        let logical = gwas_results_schema();
        let expected: Vec<&Arc<Field>> = logical
            .fields()
            .iter()
            .filter(|f| !partition_columns::GWAS_PARTITION_COLUMNS.contains(&f.name().as_str()))
            .collect();
        let physical = gwas_physical_schema();

        assert_eq!(physical.fields().len(), expected.len());
        for (actual, expected) in physical.fields().iter().zip(expected) {
            assert_eq!(
                actual, expected,
                "field must survive the projection unchanged, including nullability"
            );
        }
    }

    /// `gwas_partitioned_schema` is the single declaration of which columns live
    /// in the path; this pins that it agrees with the canonical static rather
    /// than with a copy.
    #[test]
    fn partitioned_schema_declares_the_canonical_partition_columns() {
        assert_eq!(
            gwas_partitioned_schema().partition_columns(),
            partition_columns::GWAS_PARTITION_COLUMNS
        );
        assert_eq!(
            gwas_partitioned_schema()
                .logical()
                .expect("GWAS declares a full row schema")
                .as_ref(),
            &gwas_results_schema()
        );
    }
}

/// Encoding-policy tests for [`default_gwas_writer_props`].
///
/// Asserted against `WriterProperties` rather than by writing a file. The
/// These assertions do not depend on a read-back repository, and are exhaustive
/// over the schema where the read-back tests checked a representative subset.
#[cfg(test)]
mod write_options_tests {
    use super::{default_gwas_writer_props, gwas_physical_schema};
    use arrow::datatypes::DataType;
    use parquet::basic::{Compression, Encoding, ZstdLevel};
    use parquet::schema::types::ColumnPath;

    fn col(name: &str) -> ColumnPath {
        ColumnPath::from(vec![name.to_string()])
    }

    /// Every float column gets `BYTE_STREAM_SPLIT` and every integer column
    /// `DELTA_BINARY_PACKED`, derived from the schema rather than from the two
    /// hand-written lists (13 floats, 12 ints) this replaced. Driven off the
    /// schema itself, so a newly added column is covered without editing the
    /// test.
    #[test]
    fn every_numeric_column_gets_its_derived_encoding() {
        let schema = gwas_physical_schema();
        let props = default_gwas_writer_props();

        let mut floats = 0;
        let mut ints = 0;
        for field in schema.fields() {
            let expected = match field.data_type() {
                DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                    floats += 1;
                    Encoding::BYTE_STREAM_SPLIT
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64 => {
                    ints += 1;
                    Encoding::DELTA_BINARY_PACKED
                }
                _ => continue,
            };
            assert_eq!(
                props.encoding(&col(field.name())),
                Some(expected),
                "column '{}' ({:?})",
                field.name(),
                field.data_type()
            );
        }
        // Pins the counts the old hand-written lists carried, so a schema change
        // that drops columns cannot make this test vacuously pass.
        assert_eq!(floats, 18, "GWAS physical schema float column count");
        assert_eq!(ints, 12, "GWAS physical schema integer column count");
    }

    /// Dictionary encoding stays limited to `regression_type`, `error_details`,
    /// `error_kind`, `effect_allele`, and `other_allele`. This cannot be
    /// derived from Arrow types, so it is the one part
    /// of the policy that remains a hand-maintained list — and the only part
    /// worth pinning by name.
    #[test]
    fn dictionary_is_limited_to_the_low_cardinality_string_columns() {
        let props = default_gwas_writer_props();
        for enabled in [
            "regression_type",
            "error_details",
            "error_kind",
            "effect_allele",
            "other_allele",
        ] {
            assert!(
                props.dictionary_enabled(&col(enabled)),
                "{enabled} should stay dictionary-encoded"
            );
        }
        // `genetic_entity_id` is the variant id: near-unique per row, so a
        // dictionary would only add an indirection — and would also mask the
        // derived encodings, which parquet-rs treats as the dictionary fallback.
        for disabled in ["genetic_entity_id", "p_value", "position", "beta"] {
            assert!(
                !props.dictionary_enabled(&col(disabled)),
                "{disabled} must not be dictionary-encoded"
            );
        }
    }

    /// Allele labels are low-cardinality (SNV chunks collapse to a handful
    /// of strings). Dictionary encoding is a writer-prop concern; the Arrow
    /// type stays Utf8.
    #[test]
    fn gwas_write_options_dictionary_encodes_allele_columns() {
        let props = default_gwas_writer_props();
        for enabled in ["effect_allele", "other_allele"] {
            assert!(
                props.dictionary_enabled(&col(enabled)),
                "{enabled} should be dictionary-encoded"
            );
        }
    }

    #[test]
    fn compression_is_zstd_level_three() {
        assert_eq!(
            default_gwas_writer_props().compression(&col("p_value")),
            Compression::ZSTD(ZstdLevel::try_new(3).expect("level 3 is valid"))
        );
    }
}
