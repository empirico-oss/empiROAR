//! Run owner. Opens the session, then asks the plan, scan, and sink to work.
//!
//! Predicate compilation happens before the session opens, so a bad `--where`
//! writes neither parquet nor a sidecar. Path construction stays in the plan
//! and the sink.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterSource,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunKind, RunReport, RunSession};
use empiroar_storage::{WriteMode, WriteModeSupport};
use log::warn;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};

use crate::derived::{self, DerivedBounds};
use crate::encoding::spark_safe_writer_props;
use crate::error::FilterError;
use crate::funnel::PartitionFunnel;
use crate::kind::ResultKind;
use crate::layout::OutputLayout;
use crate::plan::storage_for;
use crate::plan::{partition_by_for_kind, FilterPlan, MissingPartition, PartitionListing};
use crate::predicate::RowPredicate;
use crate::read::scan_partition;
use crate::write::{preflight_outputs, refuse_incompatible_scheme, SparkSafeSink};
use crate::PART_ROW_CAP;

/// Sidecar identity. Prefix `gwas_filter_run`, `analysis_type` `gwas_filter`.
pub const GWAS_FILTER_RUN: RunKind = RunKind::new("gwas_filter", "gwas_filter_run");

/// What a finished filter reports. The sidecar stores this as `analysis_specific`.
///
/// `missing_partitions` counts requested directories that were absent.
/// `partitions_scanned` counts directories that were opened, not those.
#[derive(Debug, Clone, Serialize)]
pub struct GwasFilterSummary {
    pub run_id: String,
    pub rows_kept: u64,
    pub files_written: u64,
    pub partitions_scanned: u64,
    /// `gwas` or `meta`, the tree the input root's first Hive level named.
    pub result_kind: String,
    pub missing_partitions: u64,
    pub missing: Vec<MissingPartition>,
    /// MAC bound recorded for the compare command. `passes_mac` is `mac >= mac_min`.
    pub mac_min: u32,
    /// Cell-count bound. `passes_mcc` is strict `min_cell_count > mcc_min` on GWAS rows.
    pub mcc_min: u32,
    /// One object per opened partition. Missing directories stay in `missing`.
    pub funnel: Vec<PartitionFunnel>,
}

/// Inputs the CLI resolved and the report must record as the user passed them.
#[derive(Debug, Clone, Default)]
pub struct FilterReportInputs {
    pub phenotypes: Option<String>,
    pub phenotype_list: Option<String>,
    pub sample_set_id: Option<String>,
    pub chromosomes: Option<String>,
    pub where_expr: Option<String>,
    pub partition_by: Option<String>,
}

/// The report a config surface asks for without opening a session or a file.
pub fn preview_parameter_report(
    plan: &FilterPlan,
    phenotypes: Option<&str>,
    phenotype_list: Option<&str>,
    sample_set_id: Option<&str>,
    chromosomes: Option<&str>,
    where_expr: Option<&str>,
    partition_by: &str,
    threads: usize,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReport, FilterError> {
    let _ = (where_expr, partition_by);
    let inputs = FilterReportInputs {
        phenotypes: phenotypes.map(str::to_string),
        phenotype_list: phenotype_list.map(str::to_string),
        sample_set_id: sample_set_id.map(str::to_string),
        chromosomes: chromosomes.map(str::to_string),
        where_expr: where_expr.map(str::to_string),
        partition_by: Some(partition_by.to_string()),
    };
    parameter_report(plan, threads, explicit, source, &inputs)
}

/// Run `plan`. Compiles the predicate before opening the session.
pub fn run_filter(
    plan: &FilterPlan,
    annotations: RunAnnotations,
    write_mode: WriteMode,
    threads: usize,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    inputs: &FilterReportInputs,
) -> Result<GwasFilterSummary, FilterError> {
    run_filter_with_part_cap(
        plan,
        annotations,
        write_mode,
        threads,
        explicit,
        source,
        inputs,
        PART_ROW_CAP as usize,
    )
}

/// Same as [`run_filter`], with an explicit part-file row cap.
///
/// Production callers use [`run_filter`], which passes [`PART_ROW_CAP`]. Tests
/// pass a small cap so a roll is observable without a million rows.
pub fn run_filter_with_part_cap(
    plan: &FilterPlan,
    annotations: RunAnnotations,
    write_mode: WriteMode,
    threads: usize,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    inputs: &FilterReportInputs,
    row_cap: usize,
) -> Result<GwasFilterSummary, FilterError> {
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        write_mode,
        "experimental gwas-filter",
        "filtered result partitions",
    )?
    .mode();
    let (predicate, listing, layout, kind) = prepare(plan)?;
    let report = parameter_report(plan, threads, explicit, source, inputs)?;
    refuse_recorded_scheme(plan, &layout, write_mode)?;
    let session = RunSession::open(GWAS_FILTER_RUN, annotations, plan.output(), write_mode)?;
    let session = session.with_parameter_report(report);
    session.run(
        |session| {
            let summary = execute_with_cap(
                plan,
                &listing.present,
                &listing.missing,
                &predicate,
                &layout,
                kind,
                threads,
                write_mode,
                session.run_id().as_str(),
                row_cap,
            )?;
            Ok((summary.clone(), RunReport::ok(summary)))
        },
        || GwasFilterSummary::failed(kind),
    )
}

/// Scheme check for `append-skip-existing`, before the session opens.
///
/// A mismatch must not write a failed sidecar: that document records the
/// scheme this attempt refused, and a later skip would read it.
fn refuse_recorded_scheme(
    plan: &FilterPlan,
    layout: &OutputLayout,
    write_mode: WriteMode,
) -> Result<(), FilterError> {
    if write_mode != WriteMode::AppendSkipExisting {
        return Ok(());
    }
    let storage = storage_for(plan.output())?;
    refuse_incompatible_scheme(plan.output(), layout, write_mode, storage.as_ref())
}

/// Detect the tree, compile `--where` against its schema, and list its leaves.
///
/// Runs before `RunSession::open`. A bad expression, a selection that matches
/// no directory, or a root that is neither tree writes neither parquet nor a
/// sidecar. A requested directory that is absent is recorded and skipped when
/// another requested directory exists.
fn prepare(
    plan: &FilterPlan,
) -> Result<(RowPredicate, PartitionListing, OutputLayout, ResultKind), FilterError> {
    let listing = plan.list_partitions()?;
    let kind = listing.present[0].kind;
    let logical = Arc::new(kind.logical_schema());
    let predicate = RowPredicate::compile(
        logical.as_ref(),
        plan.p_threshold(),
        plan.where_expr(),
        kind.input_levels(),
    )?;
    let partition_by = partition_by_for_kind(plan.partition_by(), kind)?;
    let layout = OutputLayout::new(logical, &partition_by)?;
    Ok((predicate, listing, layout, kind))
}

fn execute_with_cap(
    plan: &FilterPlan,
    partitions: &[crate::plan::InputPartition],
    missing: &[MissingPartition],
    predicate: &RowPredicate,
    layout: &OutputLayout,
    kind: ResultKind,
    threads: usize,
    write_mode: WriteMode,
    run_id: &str,
    row_cap: usize,
) -> Result<GwasFilterSummary, FilterError> {
    // Written batches carry mac, passes_mac, and passes_mcc past the physical
    // schema. Hive paths stay on `layout`; the writer opens on the wider schema.
    let written_schema = derived::append_derived(layout.physical());
    let props = spark_safe_writer_props(written_schema.as_ref(), row_cap);
    let storage = storage_for(plan.output())?;
    let allowed = Arc::new(preflight_outputs(
        plan.output(),
        layout,
        partitions,
        write_mode,
        storage.as_ref(),
    )?);
    let rows_kept = AtomicU64::new(0);
    let files_written = AtomicU64::new(0);
    let funnels: Mutex<Vec<PartitionFunnel>> = Mutex::new(Vec::new());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|error| FilterError::Io {
            message: error.to_string(),
        })?;
    let failed = AtomicU64::new(0);
    let errors: Mutex<Option<FilterError>> = Mutex::new(None);
    // Every sink this attempt created. A sibling that already passed the
    // failure check can finish and publish after another worker fails, so
    // discarding only the failed sink leaves its parquet for error-if-exists.
    let sinks: Mutex<Vec<SparkSafeSink>> = Mutex::new(Vec::with_capacity(partitions.len()));
    pool.install(|| {
        partitions
            .par_iter()
            .enumerate()
            .for_each(|(worker, partition)| {
                if failed.load(Ordering::Relaxed) != 0 {
                    return;
                }
                let sink = SparkSafeSink::with_written_schema(
                    plan.output(),
                    layout.clone(),
                    props.clone(),
                    Arc::clone(&written_schema),
                    worker,
                    row_cap,
                    Arc::clone(&storage),
                    Arc::clone(&allowed),
                );
                let bounds = DerivedBounds {
                    mac_min: plan.mac_min(),
                    mcc_min: plan.mcc_min(),
                };
                let result = scan_partition(
                    partition,
                    predicate,
                    layout.physical().as_ref(),
                    bounds,
                    plan.hit_thresholds(),
                    |batch| {
                        let keys = sink.output_keys(
                            &partition.sample_set_id,
                            &partition.phenotype_id,
                            &partition.chrom,
                        );
                        let written = sink.write_batch(&keys, &batch)?;
                        rows_kept.fetch_add(written, Ordering::Relaxed);
                        Ok(())
                    },
                )
                .and_then(|outcome| {
                    funnels.lock().expect("funnels").push(outcome.funnel);
                    sink.finish()
                });
                match result {
                    Ok(_) => {
                        files_written.fetch_add(sink.files_written(), Ordering::Relaxed);
                    }
                    Err(error) => {
                        failed.store(1, Ordering::Relaxed);
                        *errors.lock().expect("error slot") = Some(error);
                    }
                }
                sinks.lock().expect("attempt sinks").push(sink);
            });
    });
    if let Some(error) = errors.lock().expect("error slot").take() {
        for sink in sinks.lock().expect("attempt sinks").drain(..) {
            if let Err(discard) = sink.discard_attempt() {
                warn!("discard of a partition this attempt opened failed: {discard}");
            }
        }
        return Err(error);
    }
    let mut funnel = funnels.lock().expect("funnels").clone();
    funnel.sort_by(|left, right| {
        (&left.sample_set_id, &left.phenotype_id, &left.chrom).cmp(&(
            &right.sample_set_id,
            &right.phenotype_id,
            &right.chrom,
        ))
    });
    Ok(GwasFilterSummary {
        run_id: run_id.to_string(),
        rows_kept: rows_kept.load(Ordering::Relaxed),
        files_written: files_written.load(Ordering::Relaxed),
        partitions_scanned: partitions.len() as u64,
        result_kind: kind_label(kind).to_string(),
        missing_partitions: missing.len() as u64,
        missing: missing.to_vec(),
        mac_min: plan.mac_min(),
        mcc_min: plan.mcc_min(),
        funnel,
    })
}

fn kind_label(kind: ResultKind) -> &'static str {
    match kind {
        ResultKind::Gwas => "gwas",
        ResultKind::Meta => "meta",
    }
}

impl GwasFilterSummary {
    /// Failure payload. `kind` is the tree `prepare` already detected, so a
    /// sidecar written after the session opened still names `gwas` or `meta`.
    fn failed(kind: ResultKind) -> Self {
        Self {
            run_id: String::new(),
            rows_kept: 0,
            files_written: 0,
            partitions_scanned: 0,
            result_kind: kind_label(kind).to_string(),
            missing_partitions: 0,
            missing: Vec::new(),
            mac_min: 0,
            mcc_min: 0,
            funnel: Vec::new(),
        }
    }
}

fn parameter_report(
    plan: &FilterPlan,
    threads: usize,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    inputs: &FilterReportInputs,
) -> Result<ParameterReport, FilterError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push(
        builder,
        "gwas_results",
        ParameterKind::Input,
        json!(plan.input()),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(plan.output()),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "p_threshold",
        ParameterKind::Parameter,
        json!(plan.p_threshold()),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "mac_min",
        ParameterKind::Parameter,
        json!(plan.mac_min()),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "mcc_min",
        ParameterKind::Parameter,
        json!(plan.mcc_min()),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "hit_thresholds",
        ParameterKind::Parameter,
        json!(plan
            .hit_thresholds()
            .iter()
            .map(|(token, _)| token.clone())
            .collect::<Vec<_>>()),
        explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "phenotypes",
        ParameterKind::Parameter,
        inputs.phenotypes.clone().map(|value| json!(value)),
        explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "phenotype_list",
        ParameterKind::Input,
        inputs.phenotype_list.clone().map(|value| json!(value)),
        explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "sample_set_id",
        ParameterKind::Parameter,
        inputs.sample_set_id.clone().map(|value| json!(value)),
        explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "chromosomes",
        ParameterKind::Parameter,
        inputs.chromosomes.clone().map(|value| json!(value)),
        explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "where_expr",
        ParameterKind::Parameter,
        inputs.where_expr.clone().map(|value| json!(value)),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "partition_by",
        ParameterKind::Parameter,
        json!(inputs
            .partition_by
            .clone()
            .unwrap_or_else(|| { plan.partition_by().join(",") })),
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        ParameterKind::Parameter,
        json!(threads),
        explicit,
        source,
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
) -> Result<ParameterReportBuilder, FilterError> {
    let occurred =
        explicit.contains(name) || (name == "num_threads" && explicit.contains("threads"));
    if occurred {
        Ok(builder.explicit(name, kind, value, source)?)
    } else {
        Ok(builder.defaulted(name, kind, value)?)
    }
}

fn push_opt(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Option<Value>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, FilterError> {
    push(
        builder,
        name,
        kind,
        value.unwrap_or(Value::Null),
        explicit,
        source,
    )
}
