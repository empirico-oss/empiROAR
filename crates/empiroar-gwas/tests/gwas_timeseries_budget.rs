//! Storage-policy consumption test for the GWAS resource-profile time
//! series.
//!
//! The time-series sink is the one GWAS remote creation that can live
//! under a *different* root than the run's own output, so it can be the
//! process's first remote path while the run itself stays local — exactly
//! the shape the old code mishandled by forwarding a literal `1` budget
//! there. Under the storage-policy owner the time-series backend consumes
//! the policy the composition root accepted and never carries a budget of
//! its own, so this binary (its own integration-test process, the same
//! isolation rule the storage lifecycle suites apply) pins one serial
//! test:
//!
//! - **local laziness** — a full local run with profiling enabled and a
//!   local time-series path succeeds with nothing accepted and no runtime
//!   constructed;
//! - a **remote time-series path with nothing accepted** leaves the run
//!   succeeding (a failed time-series write is a `warn` and the run
//!   continues) and the owner `Unconfigured` — the refused backend
//!   creation accepts nothing;
//! - after the test's own composition root **accepts a policy**, the same
//!   remote time-series path proceeds past the owner, fails on the named
//!   empty-bucket store error (still best-effort: the run succeeds), and
//!   builds the runtime lazily from the accepted policy
//!   (`RuntimeAvailable`).
//!
//! The remote path is an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, which fails with a named error before
//! any request is issued, so the whole test is hermetic (no credentials,
//! no network).

#[path = "support/gwas_budget_fixture.rs"]
mod fixture;

use empiroar_settings::Source;
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};
use fixture::*;

use empiroar_gwas::run::execute_gwas_analysis;

#[test]
fn the_gwas_time_series_path_consumes_the_accepted_policy() {
    let fixture = BudgetFixture::build("timeseries").expect("fixture dataset");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local laziness: profiling on, local time-series path, local output —
    // a full successful run that accepts nothing and constructs no
    // runtime.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local");
    let local_timeseries = fixture.root.join("timeseries_local.parquet");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 1.0;
    config.resource_profile_output_timeseries =
        Some(local_timeseries.to_string_lossy().into_owned());
    execute_gwas_analysis(config).expect("the local profiling run must succeed");
    assert!(
        local_timeseries.exists(),
        "the local time series was written"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a fully local run (output and time series) must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Remote time series with nothing accepted: local output, remote
    // `gs:///` time-series path. The run succeeds (the failed time-series
    // write is a warn), and the refused backend creation accepts nothing —
    // the owner stays Unconfigured. The fixture is sized so the profiler
    // collects samples and the time-series path is actually reached.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local_remote_ts");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 1.0;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    execute_gwas_analysis(config)
        .expect("the run itself must succeed; the failed remote time-series write is a warn");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote time-series backend must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Under the composition root's accepted policy, the same remote
    // time-series path proceeds past the owner, dies on the named
    // empty-bucket store error (still best-effort: the run succeeds), and
    // builds the runtime lazily from the accepted policy. The old
    // literal-`1` forwarder would have installed `1` from the interim
    // call-site label instead of the selected count+source.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let local_output = fixture.root.join("out_local_remote_ts_configured");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 1.0;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    execute_gwas_analysis(config)
        .expect("the run itself must succeed; the failed remote time-series write is a warn");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the remote time-series path must consume the accepted policy, not a literal 1"
    );
}
