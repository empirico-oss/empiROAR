//! Integration test for the externally-initialized rayon pool.
//!
//! Its own integration-test binary on purpose: the test initializes the rayon
//! **global** pool directly — exactly what a host application or an unrelated
//! library does before empiroar's first entry point — and then asserts the
//! facade refuses to *claim* that pool. Running this in a shared test binary
//! would poison every other suite's pool state.
//!
//! The contract: rayon's global pool can only be initialized once per
//! process. A first-wins string match would silently accept any pre-existing
//! pool and report success, so an untracked pool of unknown
//! provenance (unknown count, unknown owner) silently governed all analysis
//! parallelism. The checked budget must instead fail **by name**, as
//! untracked/external, on every CLI/Python entry path, before any work.

#[test]
fn an_externally_initialized_pool_is_reported_untracked_instead_of_claimed() {
    // Simulate the outside caller: a host that initializes rayon before the
    // first empiroar entry point, at a count empiroar never chose.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global()
        .expect("the external caller initializes the global pool");

    // The typed checked request must refuse with the untracked diagnosis,
    // naming the requested count and source — never a silent claim.
    let error = empiroar::cli::configure_thread_pool_checked(&empiroar_settings::Sourced::new(
        4,
        empiroar_settings::Source::Explicit,
    ))
    .expect_err("an untracked pool must not be claimed as configured");
    let message = error.to_string();
    assert!(
        message.contains("untracked"),
        "the error names the pool as untracked: {message}"
    );
    assert!(
        message.contains("4") && message.contains("explicit"),
        "the error reports the refused request's count and source: {message}"
    );

    // No record was created: empiroar never installed this pool, so it must
    // not report a provenance it cannot establish.
    assert_eq!(
        empiroar::cli::installed_thread_budget(),
        None,
        "an external pool is never recorded as installed by empiroar"
    );

    // End to end: the CLI funnel fails the run by name before dispatch
    // instead of analyzing on the untracked pool.
    let exit = empiroar::cli::run_from_argv([
        "empiroar",
        "--threads",
        "4",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit, 1, "a run on an untracked pool stops before work");
    assert_eq!(
        rayon::current_num_threads(),
        2,
        "the external pool is left exactly as the outside caller built it"
    );
}
