pub mod allocator;
mod build_version;
pub use build_version::package_version;
mod citation;
pub use citation::Citation;
pub mod filter_tally;
pub mod logging;
pub mod parameter_report;
pub mod progress;
pub mod resource_profile;
pub mod run_errors;
pub mod run_log;
pub mod run_metadata;

#[cfg(feature = "otel")]
pub mod telemetry;

/// Wrap a block in a tracing span. Use for "auto" sub-spans inside a function without new functions.
/// When `otel` is enabled, the block runs under span `$name`; otherwise the block runs as-is.
///
/// Example: `span_block!("empiroar.convert", { ... })`
///
/// The expansion goes through [`telemetry::attach_current_span_context`]
/// and the [`telemetry::info_span`] re-export rather than naming
/// `tracing`/`tracing_opentelemetry` in the caller's scope, so a caller
/// needs no tracing dependency of its own however this crate's features
/// were resolved (the sibling `otel_capture_context!`/
/// `otel_attach_context!` macros established the same rule).
#[cfg(feature = "otel")]
#[macro_export]
macro_rules! span_block {
    ($name:literal, $body:block) => {{
        // Bound in this order so the span exits before the attached context
        // detaches, the same guard order a hand-written block used.
        let __otel_sync_guard = $crate::telemetry::attach_current_span_context();
        let _span = $crate::telemetry::info_span!(target: "empiroar", $name).entered();
        $body
    }};
}

#[cfg(not(feature = "otel"))]
#[macro_export]
macro_rules! span_block {
    ($name:literal, $body:block) => {{
        $body
    }};
}

/// Capture current context for propagation across rayon/thread boundaries.
#[cfg(feature = "otel")]
#[macro_export]
macro_rules! otel_capture_context {
    () => {{
        $crate::telemetry::capture_context()
    }};
}

#[cfg(not(feature = "otel"))]
#[macro_export]
macro_rules! otel_capture_context {
    () => {{}};
}

/// Attach a captured context in the current thread for child spans.
#[cfg(feature = "otel")]
#[macro_export]
macro_rules! otel_attach_context {
    ($cx:expr) => {{
        let _otel_ctx_guard = $crate::telemetry::attach_context(&$cx);
    }};
}

#[cfg(not(feature = "otel"))]
#[macro_export]
macro_rules! otel_attach_context {
    ($cx:expr) => {{
        let _ = &$cx;
    }};
}
