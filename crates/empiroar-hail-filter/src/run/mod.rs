//! Run owner. Compiles `--where` and lists tables before the session opens,
//! so a bad expression writes neither parquet nor a sidecar. An empty
//! selection still opens the session and writes a success sidecar.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use empiroar_gwas_filter::{spark_safe_writer_props, OutputLayout, SparkSafeSink};
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterSource,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunKind, RunReport, RunSession};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{
    apply_write_mode, create_storage_backend, error_is_not_found, StorageBackend, WriteMode,
    WriteModeAction, WriteModeSupport,
};
use flate2::read::GzDecoder;
use log::warn;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;
use std::io::Read;

use crate::decode::{decode_globals, DecodedRow, HailGlobals, PartDecoder};
use crate::error::HailError;
use crate::gwas_keys::{key_hit, load_phenotype_keys, KeySet, PhenotypeKeys};
use crate::list::{
    parse_chromosomes, parse_labels, parse_partition_by, require_partition_values, resolve_tables,
    MissingTable, SelectedTable, TableListing, TableTemplate,
};
use crate::schema::{column_map_json, mapped_physical_schema, rows_to_batch_with, SCAN_BATCH_ROWS};
use crate::spec::{
    check_row_spec, check_table_spec, contig_requested, partition_bounds, parts_overlapping,
    TableLayout,
};
use crate::where_eval::WhereExpr;

/// Sidecar identity. Prefix `hail_filter_run`, `analysis_type` `hail_filter`.
pub const HAIL_FILTER_RUN: RunKind = RunKind::new("hail_filter", "hail_filter_run");

/// Rows per rolling part file. A cap, not a target.
const PART_ROW_CAP: usize = 1_000_000;

/// What a finished filter reports. The sidecar stores this as `analysis_specific`.
#[derive(Debug, Clone, Serialize)]
pub struct HailFilterSummary {
    pub run_id: String,
    pub rows_read: u64,
    pub rows_written: u64,
    /// Rows kept because the variant id was in that phenotype's GWAS key set.
    /// A row that also passed the threshold is counted here and in
    /// `rows_kept_by_threshold`.
    pub rows_kept_by_key: u64,
    /// Rows kept because `Pvalue` was finite and at most the threshold, and
    /// `--where` passed. A key hit that fails this rule is not counted here.
    pub rows_kept_by_threshold: u64,
    /// Rows counted in both `rows_kept_by_key` and `rows_kept_by_threshold`.
    pub rows_kept_by_both: u64,
    pub tables_opened: u64,
    pub tables_missing: u64,
    /// Skipped concrete `.ht` URIs, sorted. A glob that matches no name is
    /// not an entry: nothing was requested by path.
    pub tables_skipped: Vec<String>,
    /// Named `.ht` paths that were absent. A glob that matches no name is not
    /// an entry: nothing was requested by path.
    pub missing: Vec<crate::list::MissingTable>,
    pub parts_pruned: u64,
    pub parts_scanned: u64,
    pub hail_version: String,
    pub file_version: i64,
    pub glob: String,
    pub column_map: Value,
    pub globals: Vec<TableGlobals>,
    pub sample_set_id: String,
    pub callset: String,
    pub phenotype_id: String,
    /// MAC bound recorded for the compare command. `passes_mac` is `mac >= mac_min`.
    pub mac_min: u32,
    /// One object per opened table. A missing table is not a funnel row.
    pub funnel: Vec<TableFunnel>,
    /// Per phenotype, the GWAS directory opened and how many source ids it
    /// contributed. `keys_loaded` counts each source id once. Empty when
    /// `--gwas-results` was omitted.
    pub gwas_keys: Vec<PhenotypeKeyReport>,
}

/// Sidecar row for one phenotype's GWAS key load.
#[derive(Debug, Clone, Serialize)]
pub struct PhenotypeKeyReport {
    pub phenotype_id: String,
    pub keys_loaded: u64,
    pub ids_skipped: u64,
    /// Directory opened, or empty when that phenotype had no GWAS partition.
    pub gwas_partition: String,
}

/// Counts for one opened Hail table. Not a second retention filter.
#[derive(Debug, Clone, Serialize)]
pub struct TableFunnel {
    pub table: String,
    /// Path label written for this table. The accepted template calls this
    /// `sample_set_id`; older sidecars used `ancestry` for the same label.
    pub ancestry: String,
    pub callset: String,
    pub phenotype_id: String,
    pub rows_read: u64,
    pub rows_with_p: u64,
    /// Hail has no error column, so this equals `rows_with_p`.
    pub rows_without_error: u64,
    pub rows_p_kept: u64,
    pub rows_mac_kept: u64,
    /// Subset of `rows_mac_kept` at or below each `--hit-thresholds` token.
    pub hits_at: BTreeMap<String, u64>,
}

/// Globals recorded once per table, not once per row.
#[derive(Debug, Clone, Serialize)]
pub struct TableGlobals {
    pub table: String,
    pub heritability: Option<f64>,
    pub saige_version: String,
    pub inv_normalized: String,
    pub n_cases: Option<i32>,
    pub n_controls: Option<i32>,
    pub n: Option<i32>,
}

impl From<&HailGlobals> for TableGlobals {
    fn from(globals: &HailGlobals) -> Self {
        Self {
            table: String::new(),
            heritability: globals.heritability,
            saige_version: globals.saige_version.clone(),
            inv_normalized: globals.inv_normalized.clone(),
            n_cases: globals.n_cases,
            n_controls: globals.n_controls,
            n: globals.n,
        }
    }
}

/// Inputs the CLI resolved. Owned so the session can outlive the clap args.
#[derive(Debug, Clone)]
pub struct HailFilterRequest {
    pub hail_tables: String,
    pub output: String,
    pub p_threshold: f64,
    /// Comma-separated `--sample-set-id`, or empty when the flag was omitted.
    pub sample_set_id: String,
    /// `--callset`, or empty when the flag was omitted.
    pub callset: String,
    /// Comma-separated `--phenotype-id`, or empty when the flag was omitted.
    pub phenotype_id: String,
    pub chromosomes: Option<String>,
    pub where_expr: Option<String>,
    /// Filtered empiroar GWAS or meta tree. Empty when the flag was omitted.
    pub gwas_results: String,
    /// Sample-set directory to open when the GWAS tree has more than one.
    /// Empty when the flag was omitted.
    pub gwas_sample_set: String,
    pub partition_by: String,
    pub write_mode: WriteMode,
    pub threads: usize,
    pub annotations: RunAnnotations,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `passes_mac` bound. Default 20. Does not drop rows.
    pub mac_min: u32,
    /// Extra p-value bounds counted after the MAC flag. Tokens stay the sidecar keys.
    pub hit_thresholds: String,
}

/// Filter `request`. A bad `--where` returns before `RunSession::open`. An
/// empty selection opens the session and writes a success sidecar.
pub fn run_hail_filter(request: HailFilterRequest) -> Result<HailFilterSummary, HailError> {
    run_hail_filter_traced(request).map(|(summary, _)| summary)
}

/// Same as [`run_hail_filter`], plus the directories the key load opened.
pub(crate) fn run_hail_filter_traced(
    request: HailFilterRequest,
) -> Result<(HailFilterSummary, crate::gwas_keys::KeyLoadTrace), HailError> {
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        request.write_mode,
        "experimental hail-filter",
        "filtered result partitions",
    )?
    .mode();
    if !(request.p_threshold > 0.0 && request.p_threshold <= 1.0) {
        return Err(HailError::InvalidThreshold {
            value: request.p_threshold,
        });
    }
    let where_expr = request
        .where_expr
        .as_deref()
        .map(WhereExpr::compile)
        .transpose()?;
    let chromosomes = parse_chromosomes(request.chromosomes.as_deref())?;
    let partition_by = parse_partition_by(&request.partition_by)?;
    let hit_thresholds = parse_hit_thresholds(&request.hit_thresholds)?;
    let sample_set_ids = parse_labels(&request.sample_set_id)?;
    let phenotype_ids = parse_labels(&request.phenotype_id)?;
    // sample_set_id is a path key, not a parquet column. Two labels in one
    // `phenotype_id` directory cannot be told apart, and a later launch can
    // skip the whole directory after the first sample set wrote it.
    if sample_set_ids.len() > 1 && !partition_by.iter().any(|column| column == "sample_set_id") {
        return Err(HailError::InvalidPartitionBy {
            message: "more than one --sample-set-id requires sample_set_id in --partition-by, for example sample_set_id,phenotype_id".into(),
        });
    }
    let listing = resolve_tables(
        &request.hail_tables,
        TableTemplate {
            sample_set_ids: &sample_set_ids,
            callset: &request.callset,
            phenotype_ids: &phenotype_ids,
        },
    )?;
    // Present and missing named paths both carry the values a Hive directory
    // would use. An illegal value must fail before the session opens, including
    // the all-missing skip that still writes a sidecar.
    for table in &listing.present {
        require_partition_values(
            &partition_by,
            &table.sample_set_id,
            &table.callset,
            &table.phenotype_id,
        )?;
    }
    for table in &listing.missing {
        require_partition_values(
            &partition_by,
            &table.sample_set_id,
            &table.callset,
            &table.phenotype_id,
        )?;
    }
    // Key load is before the session. A missing selected phenotype directory
    // is not an error: that phenotype uses the p-value rule only. A root that
    // cannot be opened, or an ambiguous sample set, fails here.
    let (phenotype_keys, key_trace) = if request.gwas_results.is_empty() {
        (None, crate::gwas_keys::KeyLoadTrace::default())
    } else {
        let phenotype_ids: Vec<String> = listing
            .present
            .iter()
            .map(|table| table.phenotype_id.clone())
            .collect();
        let (loaded, trace) = load_phenotype_keys(
            &request.gwas_results,
            empty_as_none(&request.gwas_sample_set),
            &phenotype_ids,
            chromosomes.as_deref(),
        )?;
        (Some(loaded), trace)
    };
    if listing.present.is_empty() {
        // Every named path was absent. That is a successful skip: write the
        // sidecar and do not create an empty parquet tree. A glob that
        // matches nothing is the same empty listing.
        let mut summary = skipped_summary(&request, &listing);
        let report = parameter_report(&request)?;
        let session = RunSession::open(
            HAIL_FILTER_RUN,
            request.annotations.clone(),
            &request.output,
            write_mode,
        )?;
        let session = session.with_parameter_report(report);
        return session
            .run(
                |session| {
                    summary.run_id = session.run_id().as_str().to_string();
                    Ok((summary.clone(), RunReport::ok(summary.clone())))
                },
                HailFilterSummary::failed,
            )
            .map(|summary| (summary, key_trace));
    }
    let report = parameter_report(&request)?;
    let session = RunSession::open(
        HAIL_FILTER_RUN,
        request.annotations.clone(),
        &request.output,
        write_mode,
    )?;
    let session = session.with_parameter_report(report);
    let request = Arc::new(request);
    session
        .run(
            |session| {
                let summary = execute(
                    &request,
                    &listing,
                    where_expr.as_ref(),
                    chromosomes.as_deref(),
                    &partition_by,
                    &hit_thresholds,
                    phenotype_keys.as_ref(),
                    write_mode,
                    session.run_id().as_str(),
                )?;
                Ok((summary.clone(), RunReport::ok(summary)))
            },
            HailFilterSummary::failed,
        )
        .map(|summary| (summary, key_trace))
}

struct ScanCtx<'a> {
    threshold: f64,
    where_expr: Option<&'a WhereExpr>,
    chromosomes: Option<&'a [String]>,
    partition_by: &'a [String],
    mac_min: u32,
    hit_thresholds: &'a [(String, f64)],
    keys: Option<&'a PhenotypeKeys>,
}

struct TableOutcome {
    rows_read: u64,
    rows_written: u64,
    rows_kept_by_key: u64,
    rows_kept_by_threshold: u64,
    rows_kept_by_both: u64,
    parts_pruned: u64,
    parts_scanned: u64,
    hail_version: String,
    file_version: i64,
    globals: TableGlobals,
    funnel: TableFunnel,
}

fn skipped_summary(request: &HailFilterRequest, listing: &TableListing) -> HailFilterSummary {
    let mut tables_skipped: Vec<String> = listing
        .missing
        .iter()
        .map(|item| item.path.clone())
        .collect();
    tables_skipped.sort();
    tables_skipped.dedup();
    HailFilterSummary {
        run_id: String::new(),
        rows_read: 0,
        rows_written: 0,
        tables_opened: 0,
        tables_missing: listing.missing.len() as u64,
        tables_skipped,
        missing: listing.missing.clone(),
        parts_pruned: 0,
        parts_scanned: 0,
        hail_version: String::new(),
        file_version: 0,
        glob: request.hail_tables.clone(),
        column_map: column_map_json(),
        globals: Vec::new(),
        sample_set_id: request.sample_set_id.clone(),
        callset: request.callset.clone(),
        phenotype_id: request.phenotype_id.clone(),
        mac_min: request.mac_min,
        funnel: Vec::new(),
        gwas_keys: Vec::new(),
        rows_kept_by_key: 0,
        rows_kept_by_threshold: 0,
        rows_kept_by_both: 0,
    }
}

fn empty_as_null(value: &str) -> Value {
    if value.is_empty() {
        Value::Null
    } else {
        serde_json::json!(value)
    }
}

fn empty_as_none(value: &str) -> Option<&str> {
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn key_reports(loaded: Option<&HashMap<String, KeySet>>) -> Vec<PhenotypeKeyReport> {
    let Some(loaded) = loaded else {
        return Vec::new();
    };
    let mut reports: Vec<PhenotypeKeyReport> = loaded
        .iter()
        .map(|(phenotype_id, keys)| match keys {
            Some(keys) => PhenotypeKeyReport {
                phenotype_id: phenotype_id.clone(),
                keys_loaded: keys.keys_loaded(),
                ids_skipped: keys.ids_skipped,
                gwas_partition: keys.gwas_partition.clone(),
            },
            None => PhenotypeKeyReport {
                phenotype_id: phenotype_id.clone(),
                keys_loaded: 0,
                ids_skipped: 0,
                gwas_partition: String::new(),
            },
        })
        .collect();
    reports.sort_by(|left, right| left.phenotype_id.cmp(&right.phenotype_id));
    reports
}

fn execute(
    request: &HailFilterRequest,
    listing: &TableListing,
    where_expr: Option<&WhereExpr>,
    chromosomes: Option<&[String]>,
    partition_by: &[String],
    hit_thresholds: &[(String, f64)],
    phenotype_keys: Option<&HashMap<String, KeySet>>,
    write_mode: WriteMode,
    run_id: &str,
) -> Result<HailFilterSummary, HailError> {
    let tables = &listing.present;
    let schema = Arc::new(mapped_physical_schema());
    let props = spark_safe_writer_props(schema.as_ref(), PART_ROW_CAP);
    let storage = create_storage_backend(&request.output).map_err(|error| HailError::Io {
        message: format!("open output {}: {error}", request.output),
    })?;
    let allowed = Arc::new(preflight(
        storage.as_ref(),
        &request.output,
        tables,
        partition_by,
        write_mode,
    )?);
    let rows_read = AtomicU64::new(0);
    let rows_written = AtomicU64::new(0);
    let rows_kept_by_key = AtomicU64::new(0);
    let rows_kept_by_threshold = AtomicU64::new(0);
    let rows_kept_by_both = AtomicU64::new(0);
    let parts_pruned = AtomicU64::new(0);
    let parts_scanned = AtomicU64::new(0);
    let failed = AtomicU64::new(0);
    let errors: Mutex<Option<HailError>> = Mutex::new(None);
    let outcomes: Mutex<Vec<TableOutcome>> = Mutex::new(Vec::new());
    let scan_misses: Mutex<Vec<MissingTable>> = Mutex::new(Vec::new());
    // A finished table keeps its partitions when a sibling fails. A miss is
    // discarded on its own sink and then marked finished so a later sibling
    // failure does not delete it again.
    let finished: Mutex<Vec<bool>> = Mutex::new(vec![false; tables.len()]);
    let sinks: Vec<Arc<SparkSafeSink>> = tables
        .iter()
        .enumerate()
        .map(|(worker, _)| {
            Arc::new(SparkSafeSink::new(
                &request.output,
                OutputLayout::from_physical(Arc::clone(&schema)),
                props.clone(),
                worker,
                PART_ROW_CAP,
                Arc::clone(&storage),
                Arc::clone(&allowed),
            ))
        })
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(request.threads.max(1))
        .build()
        .map_err(|error| HailError::Io {
            message: error.to_string(),
        })?;
    pool.install(|| {
        tables.par_iter().enumerate().for_each(|(worker, table)| {
            if failed.load(Ordering::Relaxed) != 0 {
                return;
            }
            let sink = Arc::clone(&sinks[worker]);
            let keys = phenotype_keys
                .and_then(|loaded| loaded.get(&table.phenotype_id))
                .and_then(|keys| keys.as_deref());
            let ctx = ScanCtx {
                threshold: request.p_threshold,
                where_expr,
                chromosomes,
                partition_by,
                mac_min: request.mac_min,
                hit_thresholds,
                keys,
            };
            let result = scan_table(table, &ctx, sink.as_ref());
            match result {
                Ok(outcome) => {
                    rows_read.fetch_add(outcome.rows_read, Ordering::Relaxed);
                    rows_written.fetch_add(outcome.rows_written, Ordering::Relaxed);
                    rows_kept_by_key.fetch_add(outcome.rows_kept_by_key, Ordering::Relaxed);
                    rows_kept_by_threshold
                        .fetch_add(outcome.rows_kept_by_threshold, Ordering::Relaxed);
                    rows_kept_by_both.fetch_add(outcome.rows_kept_by_both, Ordering::Relaxed);
                    parts_pruned.fetch_add(outcome.parts_pruned, Ordering::Relaxed);
                    parts_scanned.fetch_add(outcome.parts_scanned, Ordering::Relaxed);
                    outcomes.lock().expect("outcomes").push(outcome);
                    finished.lock().expect("finished")[worker] = true;
                }
                Err(ScanTableError::Missing(miss)) => {
                    warn!("hail table unreadable, skipped: {}", miss.table.uri);
                    scan_misses.lock().expect("scan misses").push(MissingTable {
                        sample_set_id: miss.table.sample_set_id,
                        callset: miss.table.callset,
                        phenotype_id: miss.table.phenotype_id,
                        path: miss.table.uri,
                    });
                    // Drop parts this table published before the missing
                    // object. A discard 404 is logged; sibling partitions stay.
                    if let Err(discard) = sink.discard_attempt() {
                        warn!("discard of skipped table {} failed: {discard}", table.uri);
                    }
                    finished.lock().expect("finished")[worker] = true;
                }
                Err(ScanTableError::Failed(error)) => {
                    failed.store(1, Ordering::Relaxed);
                    let mut slot = errors.lock().expect("error slot");
                    if slot.is_none() {
                        *slot = Some(error);
                    }
                }
            }
        });
    });
    if let Some(error) = errors.lock().expect("error slot").take() {
        let done = finished.lock().expect("finished");
        for (worker, sink) in sinks.iter().enumerate() {
            if done[worker] {
                continue;
            }
            if let Err(discard) = sink.discard_attempt() {
                warn!(
                    "discard of unfinished table {} failed: {discard}",
                    tables[worker].uri
                );
            }
        }
        return Err(error);
    }
    let mut finished_outcomes = outcomes
        .lock()
        .expect("outcomes")
        .drain(..)
        .collect::<Vec<_>>();
    finished_outcomes.sort_by(|left, right| left.globals.table.cmp(&right.globals.table));
    let mut funnel = finished_outcomes
        .iter()
        .map(|outcome| outcome.funnel.clone())
        .collect::<Vec<_>>();
    funnel.sort_by(|left, right| left.table.cmp(&right.table));
    let (hail_version, file_version) = finished_outcomes
        .first()
        .map(|outcome| (outcome.hail_version.clone(), outcome.file_version))
        .unwrap_or_default();
    let mut missing = listing.missing.clone();
    missing.extend(scan_misses.lock().expect("scan misses").drain(..));
    missing.sort();
    missing.dedup();
    let mut tables_skipped: Vec<String> = missing.iter().map(|item| item.path.clone()).collect();
    tables_skipped.sort();
    tables_skipped.dedup();
    Ok(HailFilterSummary {
        run_id: run_id.to_string(),
        rows_read: rows_read.load(Ordering::Relaxed),
        rows_written: rows_written.load(Ordering::Relaxed),
        tables_opened: finished_outcomes.len() as u64,
        tables_missing: missing.len() as u64,
        tables_skipped,
        missing,
        parts_pruned: parts_pruned.load(Ordering::Relaxed),
        parts_scanned: parts_scanned.load(Ordering::Relaxed),
        hail_version,
        file_version,
        glob: request.hail_tables.clone(),
        column_map: column_map_json(),
        globals: finished_outcomes
            .into_iter()
            .map(|outcome| outcome.globals)
            .collect(),
        sample_set_id: request.sample_set_id.clone(),
        callset: request.callset.clone(),
        phenotype_id: request.phenotype_id.clone(),
        mac_min: request.mac_min,
        funnel,
        rows_kept_by_key: rows_kept_by_key.load(Ordering::Relaxed),
        rows_kept_by_threshold: rows_kept_by_threshold.load(Ordering::Relaxed),
        rows_kept_by_both: rows_kept_by_both.load(Ordering::Relaxed),
        gwas_keys: key_reports(phenotype_keys),
    })
}

enum ScanTableError {
    /// A listed object was absent. The table is a miss; siblings continue.
    Missing(ScanMiss),
    /// Spec, phenotype, or a transport error that is not a missing object.
    Failed(HailError),
}

struct ScanMiss {
    table: SelectedTable,
}

fn scan_table(
    table: &SelectedTable,
    ctx: &ScanCtx<'_>,
    sink: &SparkSafeSink,
) -> Result<TableOutcome, ScanTableError> {
    let storage = create_storage_backend(&table.uri).map_err(|error| {
        ScanTableError::Failed(HailError::Io {
            message: format!("open {}: {error}", table.uri),
        })
    })?;
    let table_meta = read_json(
        storage.as_ref(),
        &storage.join_path(&table.uri, "metadata.json.gz"),
    )
    .map_err(|error| map_read(table, error))?;
    let identity = check_table_spec(&table_meta).map_err(ScanTableError::Failed)?;
    let rows_meta = read_json(
        storage.as_ref(),
        &storage.join_path(&table.uri, "rows/metadata.json.gz"),
    )
    .map_err(|error| map_read(table, error))?;
    let layout = check_row_spec(&rows_meta).map_err(ScanTableError::Failed)?;
    let (part_files, bounds) = partition_bounds(&rows_meta).map_err(ScanTableError::Failed)?;
    let globals = read_globals(storage.as_ref(), &table.uri, &table_meta, layout)
        .map_err(|error| map_read(table, error))?;
    if layout == TableLayout::Meta {
        let found = globals.phenoname.clone().unwrap_or_default();
        if found != table.phenotype_id {
            return Err(ScanTableError::Failed(HailError::PhenotypeMismatch {
                table: table.uri.clone(),
                expected: table.phenotype_id.clone(),
                found,
            }));
        }
    }
    let overlapping = parts_overlapping(&bounds, ctx.chromosomes);
    let parts_pruned = part_files.len().saturating_sub(overlapping.len()) as u64;
    let mut decoder = PartDecoder::new();
    let mut pending: Vec<DecodedRow> = Vec::new();
    let mut rows_read = 0u64;
    let mut rows_written = 0u64;
    let mut rows_kept_by_key = 0u64;
    let mut rows_kept_by_threshold = 0u64;
    let mut rows_kept_by_both = 0u64;
    let mut rows_with_p = 0u64;
    let mut rows_mac_kept = 0u64;
    let mut hits_at: BTreeMap<String, u64> = ctx
        .hit_thresholds
        .iter()
        .map(|(token, _)| (token.clone(), 0))
        .collect();
    for index in &overlapping {
        let name = part_files.get(*index).ok_or_else(|| {
            ScanTableError::Failed(HailError::Io {
                message: format!("part index {index} is past _partFiles"),
            })
        })?;
        let path = part_path(storage.as_ref(), &table.uri, "rows", name);
        let bytes = match storage.read_file(&path) {
            Ok(bytes) => bytes,
            Err(error) if error_is_not_found(error.as_ref()) => {
                return Err(ScanTableError::Missing(ScanMiss {
                    table: table.clone(),
                }));
            }
            Err(error) => {
                return Err(ScanTableError::Failed(HailError::Io {
                    message: format!("read {path}: {error}"),
                }));
            }
        };
        let mut decoded = decoder
            .decode_part(&bytes, layout)
            .map_err(ScanTableError::Failed)?;
        if layout == TableLayout::Meta {
            let phenoname = globals.phenoname.clone().unwrap_or_default();
            for row in &mut decoded {
                row.phenoname = phenoname.clone();
            }
        }
        rows_read += decoded.len() as u64;
        for row in decoded {
            if row.pvalue.is_some_and(|value| value.is_finite()) {
                rows_with_p += 1;
            }
            if row.phenoname != table.phenotype_id {
                return Err(ScanTableError::Failed(HailError::PhenotypeMismatch {
                    table: table.uri.clone(),
                    expected: table.phenotype_id.clone(),
                    found: row.phenoname,
                }));
            }
            // Before the chromosome filter: an unlisted contig is not a skip
            // when `chrom` is a path column, even if the caller asked for `1`.
            if ctx.partition_by.iter().any(|column| column == "chrom") {
                let chrom = hive_chrom(row.chr.as_deref().or(row.contig.as_deref()).unwrap_or(""));
                if !chrom.is_empty() && !PREFLIGHT_CHROMS.contains(&chrom.as_str()) {
                    return Err(ScanTableError::Failed(HailError::UnlistedContig {
                        contig: chrom,
                    }));
                }
            }
            if !row_requested(&row, ctx.chromosomes).map_err(ScanTableError::Failed)? {
                continue;
            }
            let hit_key = ctx.keys.is_some_and(|keys| !keys.ids.is_empty())
                && key_hit(ctx.keys, &crate::schema::genetic_entity_id(&row));
            let hit_stat = keep_pvalue(row.pvalue, ctx.threshold)
                && ctx
                    .where_expr
                    .map(|expr| expr.keep(&row))
                    .transpose()
                    .map_err(ScanTableError::Failed)?
                    .unwrap_or(true);
            if !hit_key && !hit_stat {
                continue;
            }
            if hit_key {
                rows_kept_by_key += 1;
            }
            if hit_stat {
                rows_kept_by_threshold += 1;
                note_kept(&row, &globals, ctx, &mut rows_mac_kept, &mut hits_at);
            }
            if hit_key && hit_stat {
                rows_kept_by_both += 1;
            }
            pending.push(row);
            if pending.len() >= SCAN_BATCH_ROWS {
                rows_written += flush(&mut pending, &globals, table, ctx, sink)
                    .map_err(ScanTableError::Failed)?;
            }
        }
    }
    if !pending.is_empty() {
        rows_written +=
            flush(&mut pending, &globals, table, ctx, sink).map_err(ScanTableError::Failed)?;
    }
    sink.finish()
        .map_err(|error| ScanTableError::Failed(error.into()))?;
    let mut recorded = TableGlobals::from(&globals);
    recorded.table = table.uri.clone();
    Ok(TableOutcome {
        rows_read,
        rows_written,
        rows_kept_by_key,
        rows_kept_by_threshold,
        rows_kept_by_both,
        parts_pruned,
        parts_scanned: overlapping.len() as u64,
        hail_version: identity.hail_version,
        file_version: identity.file_version,
        globals: recorded,
        funnel: TableFunnel {
            table: table.uri.clone(),
            ancestry: table.sample_set_id.clone(),
            callset: table.callset.clone(),
            phenotype_id: table.phenotype_id.clone(),
            rows_read,
            rows_with_p,
            rows_without_error: rows_with_p,
            rows_p_kept: rows_kept_by_threshold,
            rows_mac_kept,
            hits_at,
        },
    })
}

fn note_kept(
    row: &DecodedRow,
    globals: &HailGlobals,
    ctx: &ScanCtx<'_>,
    rows_mac_kept: &mut u64,
    hits_at: &mut BTreeMap<String, u64>,
) {
    let mac = crate::schema::mac_of(row.ac, globals.n);
    if !crate::schema::passes_mac(mac, ctx.mac_min) {
        return;
    }
    *rows_mac_kept += 1;
    let Some(pvalue) = row.pvalue else {
        return;
    };
    for (token, bound) in ctx.hit_thresholds {
        if pvalue <= *bound {
            *hits_at.entry(token.clone()).or_insert(0) += 1;
        }
    }
}

fn keep_pvalue(pvalue: Option<f64>, threshold: f64) -> bool {
    pvalue.is_some_and(|pvalue| pvalue.is_finite() && pvalue <= threshold)
}

/// Drop a row whose contig is outside the requested set. `chr` wins when
/// present; otherwise `contig`. Both missing cannot be mapped.
fn row_requested(row: &DecodedRow, chromosomes: Option<&[String]>) -> Result<bool, HailError> {
    let Some(chromosomes) = chromosomes.filter(|items| !items.is_empty()) else {
        return Ok(true);
    };
    let name = row
        .chr
        .as_deref()
        .or(row.contig.as_deref())
        .ok_or(HailError::MissingField { field: "CHR" })?;
    Ok(contig_requested(name, chromosomes))
}

fn flush(
    pending: &mut Vec<DecodedRow>,
    globals: &HailGlobals,
    table: &SelectedTable,
    ctx: &ScanCtx<'_>,
    sink: &SparkSafeSink,
) -> Result<u64, HailError> {
    let rows = std::mem::take(pending);
    // One batch may span chromosomes. Group so each Hive path is one write.
    let mut groups: Vec<(String, Vec<DecodedRow>)> = Vec::new();
    for row in rows {
        let chrom = hive_chrom(row.chr.as_deref().unwrap_or(""));
        if let Some((_, bucket)) = groups.iter_mut().find(|(seen, _)| seen == &chrom) {
            bucket.push(row);
        } else {
            groups.push((chrom, vec![row]));
        }
    }
    let mut written = 0u64;
    for (chrom, group) in &groups {
        let row_globals = vec![globals.clone(); group.len()];
        let batch = rows_to_batch_with(group, &row_globals, ctx.mac_min)?;
        let owned = partition_values(
            ctx.partition_by,
            &table.sample_set_id,
            &table.callset,
            &table.phenotype_id,
            chrom,
        )?;
        let keys: Vec<(&str, &str)> = owned
            .iter()
            .map(|(column, value)| (column.as_str(), value.as_str()))
            .collect();
        written += sink.write_batch(&keys, &batch)?;
    }
    Ok(written)
}

fn hive_chrom(chr: &str) -> String {
    chr.strip_prefix("chr").unwrap_or(chr).to_string()
}

fn partition_values(
    columns: &[String],
    sample_set_id: &str,
    callset: &str,
    phenotype_id: &str,
    chrom: &str,
) -> Result<Vec<(String, String)>, HailError> {
    require_partition_values(columns, sample_set_id, callset, phenotype_id)?;
    Ok(columns
        .iter()
        .map(|column| {
            let value = match column.as_str() {
                "sample_set_id" => sample_set_id,
                "callset" => callset,
                "phenotype_id" => phenotype_id,
                "chrom" => chrom,
                other => panic!("partition column {other} passed parse_partition_by"),
            };
            (column.clone(), value.to_string())
        })
        .collect())
}

fn map_read(table: &SelectedTable, error: ReadFailure) -> ScanTableError {
    match error {
        ReadFailure::Absent => ScanTableError::Missing(ScanMiss {
            table: table.clone(),
        }),
        ReadFailure::Failed(error) => ScanTableError::Failed(error),
    }
}

enum ReadFailure {
    Absent,
    Failed(HailError),
}

fn read_globals(
    storage: &dyn StorageBackend,
    table: &str,
    table_meta: &Value,
    layout: TableLayout,
) -> Result<HailGlobals, ReadFailure> {
    let rel = table_meta
        .get("components")
        .and_then(|components| components.get("globals"))
        .and_then(|globals| globals.get("rel_path"))
        .and_then(Value::as_str)
        .unwrap_or("globals");
    let component = storage.join_path(table, rel);
    let meta_path = storage.join_path(&component, "metadata.json.gz");
    let meta = read_json(storage, &meta_path)?;
    crate::spec::check_globals_spec(&meta, layout).map_err(ReadFailure::Failed)?;
    let part = meta
        .get("_partFiles")
        .and_then(Value::as_array)
        .and_then(|files| files.first())
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ReadFailure::Failed(HailError::Io {
                message: format!("{meta_path} has no _partFiles[0]"),
            })
        })?;
    let path = part_path(storage, table, rel, part);
    let bytes = match storage.read_file(&path) {
        Ok(bytes) => bytes,
        Err(error) if error_is_not_found(error.as_ref()) => return Err(ReadFailure::Absent),
        Err(error) => {
            return Err(ReadFailure::Failed(HailError::Io {
                message: format!("read {path}: {error}"),
            }));
        }
    };
    decode_globals(&bytes, layout).map_err(ReadFailure::Failed)
}

/// Parse `--hit-thresholds`. Each token must lie in `(0, 1]`. The token is the funnel key.
pub fn parse_hit_thresholds(raw: &str) -> Result<Vec<(String, f64)>, HailError> {
    let mut out = Vec::new();
    for token in raw.split(',') {
        let token = token.trim();
        if token.is_empty() {
            return Err(HailError::InvalidHitThreshold {
                token: token.to_string(),
            });
        }
        let value: f64 = token.parse().map_err(|_| HailError::InvalidHitThreshold {
            token: token.to_string(),
        })?;
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(HailError::InvalidHitThreshold {
                token: token.to_string(),
            });
        }
        out.push((token.to_string(), value));
    }
    if out.is_empty() {
        return Err(HailError::InvalidHitThreshold {
            token: raw.to_string(),
        });
    }
    Ok(out)
}

/// Hail stores component parts at `{table}/{component}/parts/{partFile}`.
fn part_path(storage: &dyn StorageBackend, table: &str, component: &str, part: &str) -> String {
    let component_dir = storage.join_path(table, component);
    let parts = storage.join_path(&component_dir, "parts");
    storage.join_path(&parts, part)
}

fn read_json(storage: &dyn StorageBackend, path: &str) -> Result<Value, ReadFailure> {
    let bytes = match storage.read_file(path) {
        Ok(bytes) => bytes,
        Err(error) if error_is_not_found(error.as_ref()) => return Err(ReadFailure::Absent),
        Err(error) => {
            return Err(ReadFailure::Failed(HailError::Io {
                message: format!("read {path}: {error}"),
            }));
        }
    };
    let mut text = String::new();
    GzDecoder::new(bytes.as_slice())
        .read_to_string(&mut text)
        .map_err(|error| {
            ReadFailure::Failed(HailError::Io {
                message: format!("gunzip {path}: {error}"),
            })
        })?;
    serde_json::from_str(&text).map_err(|error| {
        ReadFailure::Failed(HailError::Io {
            message: format!("json {path}: {error}"),
        })
    })
}

/// Contigs the reader can name. Preflight uses this only when `chrom` is a
/// path column, because the real contig is inside a part that has not been
/// read yet. Directories that receive no rows stay empty.
const PREFLIGHT_CHROMS: &[&str] = &[
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17",
    "18", "19", "20", "21", "22", "X",
];

/// Apply write mode once per output directory this attempt may create.
fn preflight(
    storage: &dyn StorageBackend,
    output: &str,
    tables: &[SelectedTable],
    partition_by: &[String],
    write_mode: WriteMode,
) -> Result<std::collections::HashSet<String>, HailError> {
    let chroms: Vec<&str> = if partition_by.iter().any(|column| column == "chrom") {
        PREFLIGHT_CHROMS.to_vec()
    } else {
        vec![""]
    };
    let mut dirs = BTreeSet::new();
    if partition_by.is_empty() {
        dirs.insert(output.to_string());
    } else {
        for table in tables {
            for chrom in &chroms {
                dirs.insert(partition_dir(
                    storage,
                    output,
                    partition_by,
                    &table.sample_set_id,
                    &table.callset,
                    &table.phenotype_id,
                    chrom,
                )?);
            }
        }
    }
    let mut allowed = std::collections::HashSet::new();
    for dir in dirs {
        let action =
            apply_write_mode(storage, &dir, write_mode).map_err(|error| HailError::Io {
                message: error.to_string(),
            })?;
        if action == WriteModeAction::Proceed {
            allowed.insert(dir);
        }
    }
    Ok(allowed)
}

fn partition_dir(
    storage: &dyn StorageBackend,
    output: &str,
    columns: &[String],
    sample_set_id: &str,
    callset: &str,
    phenotype_id: &str,
    chrom: &str,
) -> Result<String, HailError> {
    require_partition_values(columns, sample_set_id, callset, phenotype_id)?;
    let mut dir = output.to_string();
    for column in columns {
        let value = match column.as_str() {
            "sample_set_id" => sample_set_id,
            "callset" => callset,
            "phenotype_id" => phenotype_id,
            "chrom" => chrom,
            other => {
                return Err(HailError::InvalidPartitionBy {
                    message: format!("unknown partition column {other}"),
                });
            }
        };
        if column == "chrom" && value.is_empty() {
            continue;
        }
        if value.is_empty() {
            return Err(HailError::Io {
                message: format!("partition {column} has an empty value"),
            });
        }
        let segment = build_partition_segment(column, value).map_err(|error| HailError::Io {
            message: format!("partition {column}={value}: {error}"),
        })?;
        dir = storage.join_path(&dir, &segment);
    }
    Ok(dir)
}

fn parameter_report(request: &HailFilterRequest) -> Result<ParameterReport, HailError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push(
        builder,
        "hail_tables",
        ParameterKind::Input,
        serde_json::json!(request.hail_tables),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        serde_json::json!(request.output),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "p_threshold",
        ParameterKind::Parameter,
        serde_json::json!(request.p_threshold),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "sample_set_id",
        ParameterKind::Parameter,
        serde_json::json!(request.sample_set_id),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "callset",
        ParameterKind::Parameter,
        serde_json::json!(request.callset),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "phenotype_id",
        ParameterKind::Parameter,
        serde_json::json!(request.phenotype_id),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        ParameterKind::Parameter,
        request
            .chromosomes
            .clone()
            .map(|value| serde_json::json!(value))
            .unwrap_or(Value::Null),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "gwas_results",
        ParameterKind::Input,
        empty_as_null(&request.gwas_results),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "gwas_sample_set",
        ParameterKind::Parameter,
        empty_as_null(&request.gwas_sample_set),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "where_expr",
        ParameterKind::Parameter,
        request
            .where_expr
            .clone()
            .map(|value| serde_json::json!(value))
            .unwrap_or(Value::Null),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "partition_by",
        ParameterKind::Parameter,
        serde_json::json!(request.partition_by),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "mac_min",
        ParameterKind::Parameter,
        serde_json::json!(request.mac_min),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "hit_thresholds",
        ParameterKind::Parameter,
        serde_json::json!(request.hit_thresholds),
        &request.explicit,
        request.source,
    )?;
    builder = push(
        builder,
        "num_threads",
        ParameterKind::Parameter,
        serde_json::json!(request.threads),
        &request.explicit,
        request.source,
    )?;
    Ok(builder.build()?)
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, HailError> {
    let occurred =
        explicit.contains(name) || (name == "num_threads" && explicit.contains("threads"));
    if occurred {
        Ok(builder.explicit(name, kind, value, source)?)
    } else {
        Ok(builder.defaulted(name, kind, value)?)
    }
}

impl HailFilterSummary {
    fn failed() -> Self {
        Self {
            run_id: String::new(),
            rows_read: 0,
            rows_written: 0,
            tables_opened: 0,
            tables_missing: 0,
            tables_skipped: Vec::new(),
            missing: Vec::new(),
            parts_pruned: 0,
            parts_scanned: 0,
            hail_version: String::new(),
            file_version: 0,
            glob: String::new(),
            column_map: Value::Null,
            globals: Vec::new(),
            sample_set_id: String::new(),
            callset: String::new(),
            phenotype_id: String::new(),
            mac_min: 0,
            funnel: Vec::new(),
            rows_kept_by_key: 0,
            rows_kept_by_threshold: 0,
            rows_kept_by_both: 0,
            gwas_keys: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests;
