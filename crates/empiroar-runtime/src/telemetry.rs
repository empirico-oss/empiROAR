//! OpenTelemetry tracing and metrics support (optional, enabled via `--features otel`).
//!
//! Tracing and metrics can be turned on/off at runtime via environment variables:
//! - `OTEL_SDK_DISABLED=true` — disable (no OTLP export)
//! - `OTEL_EXPORTER_OTLP_ENDPOINT` — when set and SDK not disabled, export traces and metrics
//! - `OTEL_SERVICE_NAME` — service name (default: "empiroar")
//! - `GITHASH` — when set and non-empty, added as metric label `githash` on Parquet bytes and GWAS
//!   metadata processing-time metrics, as resource attribute `vcs.ref.head.revision` on OTLP traces/metrics,
//!   and as span attributes `githash` on every exported span (same keys/values as metric labels)
//! - `GIT_BRANCH` — when set and non-empty, added as metric label `git_branch` on those metrics, as
//!   resource attribute `vcs.ref.head.name` on OTLP traces/metrics, and as span attributes `git_branch`
//!   on every exported span

use std::collections::HashMap;
use std::env;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Duration;

use opentelemetry_otlp::WithTonicConfig;

/// Capture the current OpenTelemetry context for propagation across thread boundaries.
///
/// For correct parent links in Tempo, pair with `tracing::Span::current()` on the **calling**
/// thread: before `std::thread::spawn` or `rayon` parallel work, capture
/// `let tracing_parent = tracing::Span::current()`, move both into the worker, then on the worker
/// **enter the tracing span first** (`tracing_parent.enter()` or `Span::in_scope`) and
/// call `attach_context` so `#[tracing::instrument]` children and OpenTelemetry APIs share one
/// hierarchy.
pub fn capture_context() -> opentelemetry::Context {
    opentelemetry::Context::current()
}

/// Attach a previously captured context to the current thread.
/// Returns a guard that detaches the context when dropped.
///
/// Prefer entering the parent `tracing::Span` before attaching when propagating from the root
/// CLI span (see `capture_context`).
pub fn attach_context(cx: &opentelemetry::Context) -> opentelemetry::ContextGuard {
    cx.clone().attach()
}

/// Re-export of `tracing::info_span` for the exported
/// [`span_block!`](crate::span_block) macro.
///
/// The macro's expansion goes through this re-export rather than naming
/// `tracing` directly, so a crate built with `empiroar-runtime/otel` enabled
/// while its own `otel` feature — and with it the `tracing` dependency — is
/// not still compiles. (A span's name must be a literal inside `info_span!`,
/// so the span construction itself cannot move into a plain function.)
#[cfg(feature = "otel")]
pub use tracing::info_span;

/// Attach the current (parent) span's OTEL context to the thread for the
/// body of the exported [`span_block!`](crate::span_block) macro.
///
/// The previous `span_block!` expansion imported `tracing_opentelemetry`
/// at the call site, which broke any crate built with
/// `empiroar-runtime/otel` enabled while its own `otel` feature — and with
/// it the `tracing-opentelemetry` dependency — was not; that is exactly the
/// graph `cargo test -p empiroar-runtime --features otel` builds through
/// its dev-dependencies. Together with the [`info_span`] re-export, the
/// macro's expansion now touches only `$crate::` paths.
#[cfg(feature = "otel")]
pub fn attach_current_span_context() -> opentelemetry::ContextGuard {
    use tracing_opentelemetry::OpenTelemetrySpanExt;
    tracing::Span::current().context().attach()
}

/// Returns the current trace ID when inside an active span, for log correlation.
/// Used by the logging layer to include trace_id in log output for Grafana trace-to-logs.
pub fn current_trace_id() -> Option<String> {
    use opentelemetry::trace::TraceContextExt;
    let ctx = opentelemetry::Context::current();
    let span = ctx.span();
    let span_context = span.span_context();
    if span_context.is_valid() {
        Some(span_context.trace_id().to_string())
    } else {
        None
    }
}

/// `GITHASH` / `GIT_BRANCH` snapshot (cached at first use). Shared by metrics labels and OTLP resource attributes.
fn git_env_snapshot() -> &'static (Option<String>, Option<String>) {
    static CACHE: OnceLock<(Option<String>, Option<String>)> = OnceLock::new();
    CACHE.get_or_init(|| {
        (
            env::var("GITHASH").ok().filter(|s| !s.is_empty()),
            env::var("GIT_BRANCH").ok().filter(|s| !s.is_empty()),
        )
    })
}

fn otel_resource_attributes(service_name: &str) -> Vec<opentelemetry::KeyValue> {
    let mut attrs = vec![opentelemetry::KeyValue::new(
        "service.name",
        service_name.to_string(),
    )];
    let (ref hash, ref branch) = *git_env_snapshot();
    if let Some(ref rev) = hash {
        attrs.push(opentelemetry::KeyValue::new(
            "vcs.ref.head.revision",
            rev.clone(),
        ));
    }
    if let Some(ref name) = branch {
        attrs.push(opentelemetry::KeyValue::new(
            "vcs.ref.head.name",
            name.clone(),
        ));
    }
    attrs
}

/// Optional `githash` / `git_branch` key-values from `GITHASH` and `GIT_BRANCH` (cached at first use).
/// Used for metric labels and injected onto every trace span by `GitSpanTagProcessor`.
fn optional_git_metric_attrs() -> &'static [opentelemetry::KeyValue] {
    static CACHE: OnceLock<Vec<opentelemetry::KeyValue>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let (hash, branch) = git_env_snapshot();
            let mut out = Vec::new();
            if let Some(ref s) = hash {
                out.push(opentelemetry::KeyValue::new("githash", s.clone()));
            }
            if let Some(ref s) = branch {
                out.push(opentelemetry::KeyValue::new("git_branch", s.clone()));
            }
            out
        })
        .as_slice()
}

/// Adds `githash` / `git_branch` as span attributes on every span so backends (e.g. Tempo, Jaeger)
/// show them as tags on each span, not only resource-level metadata.
#[derive(Debug)]
struct GitSpanTagProcessor {
    attrs: Vec<opentelemetry::KeyValue>,
}

impl GitSpanTagProcessor {
    fn new(attrs: Vec<opentelemetry::KeyValue>) -> Self {
        Self { attrs }
    }
}

impl opentelemetry_sdk::trace::SpanProcessor for GitSpanTagProcessor {
    fn on_start(&self, span: &mut opentelemetry_sdk::trace::Span, _cx: &opentelemetry::Context) {
        use opentelemetry::trace::Span as _;
        for kv in self.attrs.iter() {
            span.set_attribute(kv.clone());
        }
    }

    fn on_end(&self, _span: opentelemetry_sdk::trace::SpanData) {}

    fn force_flush(&self) -> opentelemetry_sdk::error::OTelSdkResult {
        Ok(())
    }

    fn shutdown_with_timeout(&self, _timeout: Duration) -> opentelemetry_sdk::error::OTelSdkResult {
        Ok(())
    }
}

fn metric_attrs_run_id_with_optional_git(run_id: String) -> Vec<opentelemetry::KeyValue> {
    let git = optional_git_metric_attrs();
    let mut attrs = Vec::with_capacity(1 + git.len());
    attrs.push(opentelemetry::KeyValue::new("run_id", run_id));
    attrs.extend_from_slice(git);
    attrs
}

fn gwas_test_total_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.gwas")
            .f64_histogram("gwas.test.total_duration_seconds")
            .with_description("Aggregate test wall time by sample set and test type")
            .build()
    })
}

fn gwas_test_variant_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.gwas")
            .f64_histogram("gwas.test.variant_duration_seconds")
            .with_description("Per-variant duration by sample set and test type")
            .build()
    })
}

fn gwas_test_variant_counter() -> &'static opentelemetry::metrics::Counter<u64> {
    static COUNTER: OnceLock<opentelemetry::metrics::Counter<u64>> = OnceLock::new();
    COUNTER.get_or_init(|| {
        opentelemetry::global::meter("empiroar.gwas")
            .u64_counter("gwas.test.variant_count")
            .with_description("Per-test variant count by sample set")
            .build()
    })
}

fn gwas_test_operation_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.gwas")
            .f64_histogram("gwas.test.operation_duration_seconds")
            .with_description("Aggregate major operation duration by sample set and test type")
            .build()
    })
}

fn results_parquet_bytes_counter() -> &'static opentelemetry::metrics::Counter<u64> {
    static COUNTER: OnceLock<opentelemetry::metrics::Counter<u64>> = OnceLock::new();
    COUNTER.get_or_init(|| {
        opentelemetry::global::meter("empiroar.results")
            .u64_counter("results.parquet.bytes_written")
            .with_description(
                "Cumulative bytes written for GWAS association result Parquet output files",
            )
            .build()
    })
}

/// Sanitize `sample_set_id` for use as a Prometheus/OTel metric name segment (after `processing_time_seconds_`).
fn sanitize_sample_set_id_metric_suffix(sample_set_id: &str) -> String {
    let mut out: String = sample_set_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    out = out.trim_matches('_').to_string();
    if out.is_empty() {
        return "unknown".to_string();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, "ss_");
    }
    out
}

fn gwas_metadata_total_processing_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.gwas")
            .f64_histogram("gwas.total_processing_time_seconds")
            .with_description(
                "Sum of per-sample-set processing_time_seconds when GWAS run metadata is written; \
                 exported to Prometheus as empiroar_gwas_total_processing_time_seconds (collector namespace)",
            )
            .build()
    })
}

fn gwas_metadata_per_sample_set_histogram_cache(
) -> &'static Mutex<HashMap<String, opentelemetry::metrics::Histogram<f64>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, opentelemetry::metrics::Histogram<f64>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn gwas_metadata_per_sample_set_histogram(
    sanitized_id: &str,
) -> opentelemetry::metrics::Histogram<f64> {
    let mut guard = gwas_metadata_per_sample_set_histogram_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard
        .entry(sanitized_id.to_string())
        .or_insert_with(|| {
            let name = format!("gwas.processing_time_seconds_{sanitized_id}");
            opentelemetry::global::meter("empiroar.gwas")
                .f64_histogram(name)
                .with_description(
                    "Per-sample-set processing_time_seconds when GWAS run metadata is written; \
                     metric name includes sanitized sample_set_id; Prometheus name prefix empiroar_gwas_",
                )
                .build()
        })
        .clone()
}

fn wgr_phase_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .f64_histogram("wgr.phase.duration_seconds")
            .with_description("WGR aggregate phase duration by sample set, strategy, and phase")
            .build()
    })
}

fn wgr_hotloop_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .f64_histogram("wgr.hotloop.duration_seconds")
            .with_description("WGR aggregate duration by sample set, strategy, stage, and phase")
            .build()
    })
}

fn wgr_level0_memory_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .f64_histogram("wgr.level0.memory.bytes")
            .with_description("WGR Level 0 aggregate memory snapshots in bytes")
            .build()
    })
}

fn wgr_level0_object_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .f64_histogram("wgr.level0.object.count")
            .with_description("WGR Level 0 aggregate object count snapshots")
            .build()
    })
}

fn wgr_level0_counter() -> &'static opentelemetry::metrics::Counter<u64> {
    static COUNTER: OnceLock<opentelemetry::metrics::Counter<u64>> = OnceLock::new();
    COUNTER.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .u64_counter("wgr.level0.counter")
            .with_description("WGR Level 0 aggregate counters by sample set, strategy, and metric")
            .build()
    })
}

fn wgr_level0_block_duration_histogram() -> &'static opentelemetry::metrics::Histogram<f64> {
    static HISTOGRAM: OnceLock<opentelemetry::metrics::Histogram<f64>> = OnceLock::new();
    HISTOGRAM.get_or_init(|| {
        opentelemetry::global::meter("empiroar.wgr")
            .f64_histogram("wgr.level0.block.duration_seconds")
            .with_description("WGR Level 0 per-block duration by phase")
            .build()
    })
}

#[inline]
fn wgr_metric_attrs(
    sample_set_id: &str,
    gram_strategy: &str,
    phase: &str,
) -> [opentelemetry::KeyValue; 4] {
    let run_id = current_trace_id().unwrap_or_else(|| "unknown".to_string());
    [
        opentelemetry::KeyValue::new("run_id", run_id),
        opentelemetry::KeyValue::new("sample_set_id", sample_set_id.to_string()),
        opentelemetry::KeyValue::new("gram_strategy", gram_strategy.to_string()),
        opentelemetry::KeyValue::new("phase", phase.to_string()),
    ]
}

#[inline]
fn wgr_hotloop_attrs(
    sample_set_id: &str,
    gram_strategy: &str,
    stage: &str,
    phase: &str,
) -> [opentelemetry::KeyValue; 5] {
    let run_id = current_trace_id().unwrap_or_else(|| "unknown".to_string());
    [
        opentelemetry::KeyValue::new("run_id", run_id),
        opentelemetry::KeyValue::new("sample_set_id", sample_set_id.to_string()),
        opentelemetry::KeyValue::new("gram_strategy", gram_strategy.to_string()),
        opentelemetry::KeyValue::new("stage", stage.to_string()),
        opentelemetry::KeyValue::new("phase", phase.to_string()),
    ]
}

#[inline]
fn wgr_level0_memory_attrs(
    sample_set_id: &str,
    gram_strategy: &str,
    metric: &str,
) -> [opentelemetry::KeyValue; 4] {
    let run_id = current_trace_id().unwrap_or_else(|| "unknown".to_string());
    [
        opentelemetry::KeyValue::new("run_id", run_id),
        opentelemetry::KeyValue::new("sample_set_id", sample_set_id.to_string()),
        opentelemetry::KeyValue::new("gram_strategy", gram_strategy.to_string()),
        opentelemetry::KeyValue::new("metric", metric.to_string()),
    ]
}

/// Record top-level WGR phase duration.
pub fn record_wgr_phase_duration(
    sample_set_id: &str,
    gram_strategy: &str,
    phase: &str,
    duration_seconds: f64,
) {
    let attrs = wgr_metric_attrs(sample_set_id, gram_strategy, phase);
    wgr_phase_duration_histogram().record(duration_seconds, &attrs);
}

/// Record aggregate WGR hot-loop duration (no per-iteration events).
pub fn record_wgr_hotloop_duration(
    sample_set_id: &str,
    gram_strategy: &str,
    stage: &str,
    phase: &str,
    duration_seconds: f64,
) {
    let attrs = wgr_hotloop_attrs(sample_set_id, gram_strategy, stage, phase);
    wgr_hotloop_duration_histogram().record(duration_seconds, &attrs);
}

/// Record aggregate WGR Level 0 memory in bytes.
pub fn record_wgr_level0_memory_bytes(
    sample_set_id: &str,
    gram_strategy: &str,
    metric: &str,
    bytes: f64,
) {
    let attrs = wgr_level0_memory_attrs(sample_set_id, gram_strategy, metric);
    wgr_level0_memory_histogram().record(bytes, &attrs);
}

/// Record aggregate WGR Level 0 object counts.
pub fn record_wgr_level0_object_count(
    sample_set_id: &str,
    gram_strategy: &str,
    metric: &str,
    count: f64,
) {
    let attrs = wgr_level0_memory_attrs(sample_set_id, gram_strategy, metric);
    wgr_level0_object_histogram().record(count, &attrs);
}

/// Increment aggregate WGR Level 0 counters.
pub fn increment_wgr_level0_counter(
    sample_set_id: &str,
    gram_strategy: &str,
    metric: &str,
    value: u64,
) {
    let attrs = wgr_level0_memory_attrs(sample_set_id, gram_strategy, metric);
    wgr_level0_counter().add(value, &attrs);
}

/// Record per-block Level 0 wall time, split by phase.
pub fn record_wgr_level0_block_duration(
    sample_set_id: &str,
    gram_strategy: &str,
    phase: &str,
    duration_seconds: f64,
) {
    let attrs = wgr_metric_attrs(sample_set_id, gram_strategy, phase);
    wgr_level0_block_duration_histogram().record(duration_seconds, &attrs);
}

fn gwas_run_id_store() -> &'static Mutex<Option<String>> {
    static STORE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(None))
}

/// Set the current GWAS run ID used for metric labeling.
pub fn set_gwas_run_id(run_id: &str) {
    if let Ok(mut guard) = gwas_run_id_store().lock() {
        *guard = Some(run_id.to_string());
    }
}

/// Clear the current GWAS run ID context.
pub fn clear_gwas_run_id() {
    if let Ok(mut guard) = gwas_run_id_store().lock() {
        *guard = None;
    }
}

#[inline]
fn current_gwas_run_id() -> Option<String> {
    gwas_run_id_store()
        .lock()
        .ok()
        .and_then(|guard| guard.clone())
}

#[inline]
fn gwas_metric_attrs(sample_set_id: &str, test_type: &str) -> [opentelemetry::KeyValue; 3] {
    let run_id = current_gwas_run_id()
        .or_else(current_trace_id)
        .unwrap_or_else(|| "unknown".to_string());
    [
        opentelemetry::KeyValue::new("run_id", run_id),
        opentelemetry::KeyValue::new("sample_set_id", sample_set_id.to_string()),
        opentelemetry::KeyValue::new("test_type", test_type.to_string()),
    ]
}

/// Record a per-variant timing sample and increment variant count.
pub fn record_gwas_test_variant_duration(
    sample_set_id: &str,
    test_type: &str,
    duration_seconds: f64,
) {
    let attrs = gwas_metric_attrs(sample_set_id, test_type);
    gwas_test_variant_duration_histogram().record(duration_seconds, &attrs);
    gwas_test_variant_counter().add(1, &attrs);
}

/// Record aggregate timing/count for a specific test type and sample set.
pub fn record_gwas_test_aggregate(
    sample_set_id: &str,
    test_type: &str,
    total_seconds: f64,
    _invocation_count: u64,
) {
    let attrs = gwas_metric_attrs(sample_set_id, test_type);
    gwas_test_total_duration_histogram().record(total_seconds, &attrs);
}

/// Record aggregate operation timing for score/firth/fisher major operations.
pub fn record_gwas_test_operation_aggregate(
    sample_set_id: &str,
    test_type: &str,
    operation: &str,
    total_seconds: f64,
) {
    let run_id = current_gwas_run_id()
        .or_else(current_trace_id)
        .unwrap_or_else(|| "unknown".to_string());
    let attrs = [
        opentelemetry::KeyValue::new("run_id", run_id),
        opentelemetry::KeyValue::new("sample_set_id", sample_set_id.to_string()),
        opentelemetry::KeyValue::new("test_type", test_type.to_string()),
        opentelemetry::KeyValue::new("operation", operation.to_string()),
    ];
    gwas_test_operation_duration_histogram().record(total_seconds, &attrs);
}

/// Records the size of one written results Parquet file (adds to the cumulative counter).
///
/// Called from the GWAS results write paths so totals include all result
/// Parquet output.
pub fn record_results_parquet_bytes_written(bytes: u64) {
    let run_id = current_gwas_run_id()
        .or_else(current_trace_id)
        .unwrap_or_else(|| "unknown".to_string());
    let attrs = metric_attrs_run_id_with_optional_git(run_id);
    results_parquet_bytes_counter().add(bytes, &attrs);
}

/// Record per-sample-set processing time from metadata (one histogram observation per metadata write).
///
/// Prometheus (collector `namespace: empiroar`): `empiroar_gwas_processing_time_seconds_<suffix>_sum`.
pub fn record_gwas_metadata_sample_set_processing_time(sample_set_id: &str, seconds: f64) {
    let suffix = sanitize_sample_set_id_metric_suffix(sample_set_id);
    let run_id = current_gwas_run_id()
        .or_else(current_trace_id)
        .unwrap_or_else(|| "unknown".to_string());
    let attrs = metric_attrs_run_id_with_optional_git(run_id);
    gwas_metadata_per_sample_set_histogram(&suffix).record(seconds, &attrs);
}

/// Record total processing time summed across sample sets at metadata write.
///
/// Prometheus: `empiroar_gwas_total_processing_time_seconds_sum`.
pub fn record_gwas_metadata_total_processing_time(seconds: f64) {
    let run_id = current_gwas_run_id()
        .or_else(current_trace_id)
        .unwrap_or_else(|| "unknown".to_string());
    let attrs = metric_attrs_run_id_with_optional_git(run_id);
    gwas_metadata_total_processing_histogram().record(seconds, &attrs);
}

/// Initialize OpenTelemetry tracing and metrics when enabled.
///
/// Returns `Some(guard)` if OTLP was initialized; the guard must be kept alive
/// for the duration of the program and dropped (or `shutdown` called) before exit to flush spans/metrics.
///
/// Returns `None` if disabled (OTEL_SDK_DISABLED=true or OTEL_EXPORTER_OTLP_ENDPOINT unset).
pub fn init_tracing() -> Option<OtelGuard> {
    if env::var("OTEL_SDK_DISABLED").as_deref() == Ok("true") {
        return None;
    }
    if env::var("OTEL_EXPORTER_OTLP_ENDPOINT").is_err() {
        return None;
    }

    match init_otel() {
        Ok((runtime, tracer_provider, meter_provider)) => {
            log::info!(
                "OpenTelemetry tracing and metrics enabled -> {}",
                env::var("OTEL_EXPORTER_OTLP_ENDPOINT").unwrap_or_default()
            );
            // The process subscriber already carries the OpenTelemetry layer.
            // Its tracer reads this global provider, so a second
            // `Subscriber::init` would replace the fmt layer rather than add
            // export. Spans opened with `opentelemetry::global::tracer` export
            // through the same provider.
            Some(OtelGuard::new(runtime, tracer_provider, meter_provider))
        }
        Err(e) => {
            log::warn!("Failed to init OTLP: {}", e);
            None
        }
    }
}

/// Guard that holds the tracer provider, meter provider, and tokio runtime. The runtime must stay
/// alive for the batch/periodic exporters' background tasks to run.
pub struct OtelGuard {
    _runtime: tokio::runtime::Runtime,
    tracer_provider: Arc<opentelemetry_sdk::trace::SdkTracerProvider>,
    meter_provider: Arc<opentelemetry_sdk::metrics::SdkMeterProvider>,
}

impl OtelGuard {
    fn new(
        runtime: tokio::runtime::Runtime,
        tracer_provider: opentelemetry_sdk::trace::SdkTracerProvider,
        meter_provider: opentelemetry_sdk::metrics::SdkMeterProvider,
    ) -> Self {
        Self {
            _runtime: runtime,
            tracer_provider: Arc::new(tracer_provider),
            meter_provider: Arc::new(meter_provider),
        }
    }

    /// Flush and shutdown tracer and meter providers. Call before process exit to ensure export.
    pub fn shutdown(&self) {
        let _ = self.tracer_provider.force_flush();
        let _ = self.tracer_provider.shutdown();
        let _ = self.meter_provider.force_flush();
        let _ = self.meter_provider.shutdown();
        // Give the OTLP exporters time to complete async send before process exits
        std::thread::sleep(Duration::from_secs(2));
    }
}

/// Global handle to the tracer provider, set once during [`init_otel`].
/// Used by [`flush_traces`] so callers can force-flush without holding the [`OtelGuard`].
static TRACER_PROVIDER: OnceLock<Arc<opentelemetry_sdk::trace::SdkTracerProvider>> =
    OnceLock::new();

/// Force-flush all pending trace spans to the OTLP collector.
///
/// Call this at the end of long-lived command functions so that child spans are exported
/// while the container network is still reachable, rather than relying solely on the
/// shutdown flush which can race against Docker container teardown.
pub fn flush_traces() {
    if let Some(provider) = TRACER_PROVIDER.get() {
        match provider.force_flush() {
            Ok(()) => log::debug!("flush_traces: force_flush succeeded"),
            Err(e) => log::warn!("flush_traces: force_flush failed: {}", e),
        }
    } else {
        log::warn!("flush_traces: TRACER_PROVIDER not set");
    }
}

impl Drop for OtelGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn init_otel() -> Result<
    (
        tokio::runtime::Runtime,
        opentelemetry_sdk::trace::SdkTracerProvider,
        opentelemetry_sdk::metrics::SdkMeterProvider,
    ),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let service_name = env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| "empiroar".to_string());
    let endpoint = env::var("OTEL_EXPORTER_OTLP_ENDPOINT")
        .unwrap_or_else(|_| "http://otel-collector:4317".to_string());
    let endpoint = endpoint
        .trim_end_matches('/')
        .replace("https://", "http://");

    let runtime = tokio::runtime::Runtime::new()?;
    let (tracer_provider, meter_provider) = runtime.block_on(async {
        // Build a tonic channel with HTTP/2 keepalive so idle connections survive
        // long-running GWAS hot loops (~90 s with no span exports).
        let channel = tonic::transport::Channel::from_shared(endpoint.clone())
            .map_err(|e| format!("invalid endpoint: {e}"))?
            .http2_keep_alive_interval(Duration::from_secs(15))
            .keep_alive_timeout(Duration::from_secs(10))
            .keep_alive_while_idle(true)
            .connect_lazy();

        let trace_exporter = opentelemetry_otlp::SpanExporter::builder()
            .with_tonic()
            .with_channel(channel.clone())
            .build()?;

        let resource = opentelemetry_sdk::Resource::builder()
            .with_attributes(otel_resource_attributes(&service_name))
            .build();

        let git_span_attrs = optional_git_metric_attrs().to_vec();
        let mut tracer_builder =
            opentelemetry_sdk::trace::SdkTracerProvider::builder().with_resource(resource);
        if !git_span_attrs.is_empty() {
            tracer_builder =
                tracer_builder.with_span_processor(GitSpanTagProcessor::new(git_span_attrs));
        }
        let tracer_provider = tracer_builder.with_batch_exporter(trace_exporter).build();

        let metrics_exporter = opentelemetry_otlp::MetricExporter::builder()
            .with_tonic()
            .with_channel(channel)
            .build()?;

        let reader = opentelemetry_sdk::metrics::PeriodicReader::builder(metrics_exporter)
            .with_interval(Duration::from_secs(5))
            .build();

        let meter_provider = opentelemetry_sdk::metrics::SdkMeterProvider::builder()
            .with_resource(
                opentelemetry_sdk::Resource::builder()
                    .with_attributes(otel_resource_attributes(&service_name))
                    .build(),
            )
            .with_reader(reader)
            .build();

        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((tracer_provider, meter_provider))
    })?;

    opentelemetry::global::set_tracer_provider(tracer_provider.clone());
    opentelemetry::global::set_meter_provider(meter_provider.clone());

    // Store a clone so flush_traces() can access the concrete SdkTracerProvider.
    let _ = TRACER_PROVIDER.set(Arc::new(tracer_provider.clone()));

    Ok((runtime, tracer_provider, meter_provider))
}
