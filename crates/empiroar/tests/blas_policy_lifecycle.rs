//! Integration tests for the checked BLAS thread policy owner.
//!
//! The applied-policy record and the backend thread state are process-global,
//! so this file is its own integration-test binary on purpose (the same
//! isolation rule the thread-budget and settings suites apply): the whole
//! lifecycle runs inside one serial test against a fresh process, and the
//! scenarios that need a *fresh record* (a supported count application, the
//! Accelerate SINGLE model) run as child processes
//! of this same binary — re-executed filtered to one test with a marker
//! environment variable. Backend capabilities are checked separately in
//! `crates/empiroar-cli/tests/blas_backend_probes.rs`.
//!
//! This suite checks the following process-lifecycle behaviors:
//!
//! - **inspection initializes nothing**: a `--show-effective-settings` run
//!   exits before the BLAS preflight, so the applied-policy record stays
//!   empty;
//! - the **first** run through the real CLI funnel applies the resolved
//!   `blas.threads` policy and records it with value *and* source, and the
//!   linked backend's own state confirms the application — asserted through
//!   raw backend queries in this test (`BLASGetThreading`,
//!   `mkl_get_max_threads`, `openblas_get_num_threads`), never through the
//!   policy layer's own report of success;
//! - an **equal** policy from a different source is idempotent (the first
//!   provenance stays recorded);
//! - a **differing** supported request fails by name with both values and
//!   both sources *before* the run's work, and leaves both the record and
//!   the backend state untouched;
//! - **unsupported/unverifiable counts** fail with the backend-specific
//!   remedy from the task-14 strategy table (Accelerate's absent count
//!   knob; the pre-macOS-15 env-only branch; the sequential MKL layer);
//! - the **thread-local** Accelerate semantics are applied on the calling
//!   thread, on the global pool's rayon workers, and through
//!   [`empiroar::blas::apply_blas_policy_on_this_thread`] on a fresh worker
//!   thread — the shape the pyo3 run wrapper needs;
//! - policy applied **after BLAS is already in use** (the preloaded-library
//!   shape) still applies and verifies on the backends where the task-14
//!   measurements say it can.
//!
//! On sequential MKL (linux x86_64) there is no *differing supported* pair
//! (`auto` ≡ `1`), so that target's "differing request fails before work"
//! observation is the unsupported-count funnel failure, and the auto ≡ 1
//! equivalence is asserted directly.

use empiroar::blas::{
    configure_blas_policy_checked as configure_owner, configure_blas_policy_for_workers_checked,
    installed_blas_policy, BlasOperation, BlasPolicyError,
};
use empiroar::cli::run_from_argv;
use empiroar_settings::{BlasThreads, Source, Sourced};

/// Marker environment variable that flips this binary into a child role
/// (same protocol as the task-14 probes): the parent re-executes this test
/// binary filtered to the one lifecycle test, the test sees the marker and
/// runs the child-role assertions instead of the parent scenario.
const CHILD_ROLE_ENV: &str = "EMPIROAR_BLAS_POLICY_CHILD";

/// Environment variables that could perturb BLAS threading or the settings
/// resolution in children; scrubbed before scenario variables are applied.
const BLAS_ENV_INPUTS: &[&str] = &[
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
    "MKL_NUM_THREADS",
    "MKL_DYNAMIC",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_MAIN_FREE",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
];

/// Remove every environment input the resolver or a BLAS backend consults so
/// the tests are deterministic on any developer machine (idempotent
/// removals; nothing here sets these keys).
fn scrub_resolver_env() {
    for key in BLAS_ENV_INPUTS {
        std::env::remove_var(key);
    }
}

/// The policy request helper: value plus source, the resolver's shape.
fn policy(value: BlasThreads, source: Source) -> Sourced<BlasThreads> {
    Sourced::new(value, source)
}

/// Exercise the backend-default context used by the original task-15 matrix.
fn configure_blas_policy_checked(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
    configure_owner(request, BlasOperation::BackendDefault, 2)
}

// -------------------------------------------------------------------------
// Raw backend queries (independent of the policy layer under test)
// -------------------------------------------------------------------------

/// dlopen/dlsym FFI for the targets whose backend is resolved dynamically.
/// Declared by hand so this test adds no dependency; the same discipline the
/// task-14 probes use.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64")))]
mod raw_dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_NOW: c_int = 0x2;
    /// glibc's `RTLD_DEFAULT`: search every object loaded into the process
    /// (the system OpenBLAS the aarch64 target links is found this way).
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    pub const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// dlsym a symbol into a typed function pointer, or `None` when absent.
    ///
    /// # Safety
    ///
    /// The caller must choose a function-pointer type matching the backend's
    /// documented signature for `name`.
    pub unsafe fn sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        let mut with_nul = name.to_vec();
        with_nul.push(0);
        let found = unsafe { dlsym(handle, with_nul.as_ptr().cast()) };
        if found.is_null() {
            return None;
        }
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&found) })
    }

    /// dlopen the system Accelerate framework (macOS only).
    #[cfg(target_os = "macos")]
    pub fn accelerate() -> *mut c_void {
        unsafe {
            dlopen(
                c"/System/Library/Frameworks/Accelerate.framework/Accelerate"
                    .as_ptr()
                    .cast(),
                RTLD_NOW,
            )
        }
    }
}

/// cblas_dgemm ABI shared by the raw modules (dimensions are `int`).
type Dgemm = unsafe extern "C" fn(
    layout: std::ffi::c_int,
    transa: std::ffi::c_int,
    transb: std::ffi::c_int,
    m: std::ffi::c_int,
    n: std::ffi::c_int,
    k: std::ffi::c_int,
    alpha: f64,
    a: *const f64,
    lda: std::ffi::c_int,
    b: *const f64,
    ldb: std::ffi::c_int,
    beta: f64,
    c: *mut f64,
    ldc: std::ffi::c_int,
);

/// Run one 4x4 dgemm (1s · 2s → C[0] == 8.0) through a resolved backend.
///
/// # Safety
///
/// `dgemm` must be the linked backend's `cblas_dgemm`.
unsafe fn run_dgemm(dgemm: Dgemm) -> f64 {
    let a = [1.0f64; 16];
    let b = [2.0f64; 16];
    let mut c = [0.0f64; 16];
    unsafe {
        dgemm(
            101,
            111,
            111,
            4,
            4,
            4,
            1.0,
            a.as_ptr(),
            4,
            b.as_ptr(),
            4,
            0.0,
            c.as_mut_ptr(),
            4,
        );
    }
    c[0]
}

/// Raw Apple Accelerate queries: the thread-local threading model getter and
/// a dgemm, resolved against the system framework — the same per-process
/// instance the empiroar binary links, so this observes exactly the state
/// the policy layer changed. `None` from [`Self::model`] is the pre-macOS-15
/// branch (no in-process query exists there).
#[cfg(target_os = "macos")]
mod raw {
    use super::raw_dl::*;
    use std::ffi::c_uint;

    type GetThreading = unsafe extern "C" fn() -> c_uint;

    const MULTI: c_uint = 0;
    const SINGLE: c_uint = 1;

    fn getter() -> Option<GetThreading> {
        let handle = accelerate();
        if handle.is_null() {
            return None;
        }
        unsafe { sym::<GetThreading>(handle, b"BLASGetThreading") }
    }

    /// The current thread's BLAS threading model, or `None` pre-macOS-15.
    pub fn model() -> Option<c_uint> {
        getter().map(|get| unsafe { get() })
    }

    pub fn is_multi() -> bool {
        model() == Some(MULTI)
    }

    pub fn is_single() -> bool {
        model() == Some(SINGLE)
    }

    /// Run one dgemm through the framework (loads/uses the BLAS).
    pub fn dgemm() -> Option<f64> {
        let handle = accelerate();
        if handle.is_null() {
            return None;
        }
        let dgemm = unsafe { sym::<super::Dgemm>(handle, b"cblas_dgemm")? };
        Some(unsafe { super::run_dgemm(dgemm) })
    }
}

/// Raw sequential-MKL queries (linux x86_64): direct externs, the symbols
/// the linked `libmkl_intel_lp64.a` interface layer always exports (nm
/// verified against the exact ocipkg archive this target links).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod raw {
    use std::ffi::c_int;

    extern "C" {
        fn mkl_get_max_threads() -> c_int;
    }

    /// The backend's (structurally fixed) one-thread capability.
    pub fn max_threads() -> i32 {
        unsafe { mkl_get_max_threads() }
    }
}

/// Raw system-OpenBLAS queries (linux aarch64): resolved through
/// `RTLD_DEFAULT` against the loaded `-lopenblas`.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod raw {
    use super::raw_dl::*;
    use std::ffi::c_int;

    type GetNumThreads = unsafe extern "C" fn() -> c_int;

    /// The backend's current thread count, or `None` when unresolvable.
    pub fn num_threads() -> Option<i32> {
        let get = unsafe { sym::<GetNumThreads>(RTLD_DEFAULT, b"openblas_get_num_threads") }?;
        Some(unsafe { get() })
    }

    /// Run one dgemm through the loaded backend.
    pub fn dgemm() -> Option<f64> {
        let dgemm = unsafe { sym::<super::Dgemm>(RTLD_DEFAULT, b"cblas_dgemm")? };
        Some(unsafe { super::run_dgemm(dgemm) })
    }
}

// -------------------------------------------------------------------------
// Child-process protocol (fresh-record scenarios)
// -------------------------------------------------------------------------

/// Re-execute this test binary as a scenario child: only the lifecycle test
/// runs (`--exact`), with a scrubbed environment plus the role marker, and
/// the child's assertions surface through its exit status and summary.
fn spawn_child(role: &str) -> std::process::Output {
    let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
    command.env_remove(CHILD_ROLE_ENV);
    for name in BLAS_ENV_INPUTS {
        command.env_remove(name);
    }
    command.env(CHILD_ROLE_ENV, role);
    command
        .args([
            "--exact",
            "the_blas_policy_lifecycle_is_checked_on_every_run",
            "--nocapture",
        ])
        .output()
        .expect("scenario child runs")
}

/// Assert a scenario child exited cleanly **and ran its test**: a child whose
/// `--exact` filter matched nothing would exit 0 without asserting anything,
/// which would be a false pass (same guard the task-14 probes use).
fn assert_child_ok(child: std::process::Output, role: &str) {
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{role} child failed: {stderr}");
    assert!(
        stdout.contains("1 passed"),
        "{role} child ran no test: {stdout}{stderr}"
    );
}

// -------------------------------------------------------------------------
// The lifecycle (one serial test: the record and backend state are global)
// -------------------------------------------------------------------------

/// The full lifecycle, in order, against this process's global record.
#[test]
fn the_blas_policy_lifecycle_is_checked_on_every_run() {
    // Child roles first: they run in fresh processes with fresh records.
    if let Ok(role) = std::env::var(CHILD_ROLE_ENV) {
        child_roles(&role);
        return;
    }
    scrub_resolver_env();

    // The owner records the backend-effective value, not the input spelling.
    // Default `auto` is one inner thread wherever a count can be verified.
    // macOS before 15 has no model API, and some aarch64 OpenBLAS builds
    // export no controls; both keep the spelling `auto`.
    let count_is_verifiable = blas_count_is_verifiable();
    let first_policy = policy(
        if count_is_verifiable {
            BlasThreads::Count(1)
        } else {
            BlasThreads::Auto
        },
        Source::Default,
    );

    // ------------------------------------------------------------------
    // Inspection initializes nothing: the inspection funnel exits before
    // every process resource, BLAS included.
    // ------------------------------------------------------------------
    let exit = run_from_argv(["empiroar", "--show-effective-settings"]);
    assert_eq!(exit, 0, "inspection exits successfully");
    assert_eq!(
        installed_blas_policy(),
        None,
        "inspection must not apply a BLAS policy"
    );

    // ------------------------------------------------------------------
    // A non-BLAS command validates settings but does not become the BLAS
    // policy owner. The first actual BLAS-capable run then applies the
    // default `auto` policy and records its backend-effective value and source
    // before its deliberately missing input fails.
    // ------------------------------------------------------------------
    let exit = run_from_argv(["empiroar", "help"]);
    assert_eq!(exit, 0, "the non-BLAS command runs normally");
    assert_eq!(
        installed_blas_policy(),
        None,
        "help must not claim BLAS process state"
    );
    let exit = run_from_argv([
        "empiroar",
        "pca",
        "--genetic-data",
        "/nonexistent/genetic-data.roar",
        "--output",
        "/tmp/empiroar-blas-policy-lifecycle-pca",
    ]);
    assert_eq!(exit, 1, "the BLAS run reaches its missing input");
    assert_eq!(
        installed_blas_policy(),
        Some(first_policy.clone()),
        "first application records the effective policy and its source"
    );

    // The linked backend's own state confirms the application — queried
    // raw, independent of the policy layer's report of success.
    #[cfg(target_os = "macos")]
    if raw::model().is_some() {
        assert!(raw::is_single(), "auto applies the SINGLE model");
        // The policy is thread-local on this backend: the rayon workers the
        // funnel's pool created must carry it too (the funnel installs the
        // pool before the BLAS preflight, so the broadcast covered them).
        let models = rayon::broadcast(|_| raw::model());
        assert!(
            models.iter().all(|model| *model == Some(1)),
            "every rayon worker carries SINGLE: {models:?}"
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        assert_eq!(raw::max_threads(), 1, "auto ≡ 1 on the sequential layer");
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if let Some(threads) = raw::num_threads() {
        assert_eq!(
            threads, 1,
            "auto sets one inner thread when the getter is visible"
        );
    }

    // ------------------------------------------------------------------
    // Equal policy from a different source: idempotent, first provenance
    // kept.
    // ------------------------------------------------------------------
    configure_blas_policy_checked(&policy(
        BlasThreads::Auto,
        Source::Env {
            name: "EMPIROAR_BLAS_THREADS",
        },
    ))
    .expect("an equal policy from another source is idempotent");
    assert_eq!(
        installed_blas_policy(),
        Some(first_policy.clone()),
        "an idempotent request leaves the first provenance in place"
    );

    // A later non-BLAS CLI run still succeeds without changing the record.
    let exit = run_from_argv(["empiroar", "help"]);
    assert_eq!(exit, 0, "the non-BLAS command remains independent");

    // ------------------------------------------------------------------
    // Unsupported/unverifiable counts fail with the backend-specific
    // remedy, before the record comparison, leaving the record untouched.
    // ------------------------------------------------------------------
    #[cfg(target_os = "macos")]
    {
        let error = configure_blas_policy_checked(&policy(
            BlasThreads::Count(4),
            Source::Env {
                name: "EMPIROAR_BLAS_THREADS",
            },
        ))
        .expect_err("an explicit count is never silently served on Accelerate");
        let message = error.to_string();
        assert!(
            message.contains("Accelerate"),
            "the backend is named: {message}"
        );
        assert!(
            message.contains("1") && message.contains("auto"),
            "the remedy names the supported values: {message}"
        );
        assert!(
            message.contains("4") && message.contains("env(EMPIROAR_BLAS_THREADS)"),
            "the refused request is named: {message}"
        );
        if raw::model().is_some() {
            // macOS 15+: the model query exists, so the refusal is the
            // count-knob absence and the backend keeps the applied model.
            assert!(
                raw::is_single(),
                "the backend keeps the applied SINGLE model"
            );
        } else {
            // Pre-macOS-15: no in-process query or control exists at all,
            // so every explicit count gets the env-only restart remedy.
            assert!(
                message.contains("VECLIB_MAXIMUM_THREADS"),
                "the pre-15 remedy is named: {message}"
            );
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let error = configure_blas_policy_checked(&policy(
            BlasThreads::Count(2),
            Source::Env {
                name: "EMPIROAR_BLAS_THREADS",
            },
        ))
        .expect_err("a count > 1 is unsupported on the sequential MKL layer");
        let message = error.to_string();
        assert!(
            message.contains("sequential"),
            "the sequential layer is named: {message}"
        );
        assert!(
            message.contains("1") && message.contains("auto"),
            "the remedy names the supported values: {message}"
        );
        assert!(
            message.contains('2') && message.contains("env(EMPIROAR_BLAS_THREADS)"),
            "the refused request is named: {message}"
        );
    }
    assert_eq!(
        installed_blas_policy(),
        Some(first_policy.clone()),
        "the refused request left the record untouched"
    );

    // ------------------------------------------------------------------
    // A differing supported request fails by name with both values and
    // both sources, before the run's work.
    //
    // On sequential MKL there is no differing *supported* pair (auto ≡ 1),
    // so that target asserts the equivalence instead — an explicit 1
    // against the recorded effective 1 is idempotent — and observes the "fails
    // before work" contract through the unsupported-count funnel failure.
    // ------------------------------------------------------------------
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64")))]
    assert_differing_supported_policy_fails_before_work();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        configure_blas_policy_checked(&policy(BlasThreads::Count(1), Source::Explicit))
            .expect("on the sequential layer auto ≡ 1: the explicit 1 is idempotent");
        assert_eq!(
            installed_blas_policy(),
            Some(first_policy.clone()),
            "the equivalent request keeps the first provenance"
        );
        // The differing request that can never be served (2 on a
        // sequential layer) fails end to end through the funnel, before
        // the run's work.
        std::env::set_var("EMPIROAR_BLAS_THREADS", "2");
        let exit = run_from_argv([
            "empiroar",
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ]);
        std::env::remove_var("EMPIROAR_BLAS_THREADS");
        assert_eq!(exit, 1, "the unsupported CLI run stops before work");
        assert_eq!(
            installed_blas_policy(),
            Some(first_policy.clone()),
            "the stopped run left the record untouched"
        );
    }

    // ------------------------------------------------------------------
    // Policy after BLAS is already in use (the preloaded-library shape):
    // an equal request re-applies and verifies instead of failing.
    // ------------------------------------------------------------------
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64")))]
    {
        assert_eq!(raw::dgemm().expect("raw dgemm runs"), 8.0);
        configure_blas_policy_checked(&policy(BlasThreads::Auto, Source::Explicit))
            .expect("the equal policy re-verifies after BLAS is in use");
    }

    // ------------------------------------------------------------------
    // The fresh-thread application the pyo3 run wrapper performs: a thread
    // that did not exist at preflight time still gets the recorded policy.
    // ------------------------------------------------------------------
    {
        let applied = std::thread::spawn(empiroar::blas::apply_blas_policy_on_this_thread)
            .join()
            .expect("application thread joins");
        applied.expect("the recorded policy re-applies on a fresh thread");
    }

    // ------------------------------------------------------------------
    // Fresh-record scenarios run as children: a supported count application
    // (Accelerate SINGLE / OpenBLAS counts) needs an empty record, which
    // this process does not have.
    // ------------------------------------------------------------------
    #[cfg(target_os = "macos")]
    if raw::model().is_some() {
        assert_child_ok(
            spawn_child("accelerate_single_model"),
            "accelerate_single_model",
        );
        assert_child_ok(
            spawn_child("accelerate_workers_only"),
            "accelerate_workers_only",
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if raw::num_threads().is_some() {
        assert_child_ok(
            spawn_child("openblas_count_application"),
            "openblas_count_application",
        );
    }
}

/// Whether this process can apply and verify a numeric BLAS count.
///
/// Compile target is not enough: macOS before 15 has no model API, and a
/// static OpenBLAS build may export no thread controls. Treating those as
/// countable records `1` for a default the owner must leave as `auto`.
fn blas_count_is_verifiable() -> bool {
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu",
        feature = "_mkl-linked"
    ))]
    {
        true
    }
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        not(all(target_env = "gnu", feature = "_mkl-linked"))
    ))]
    {
        false
    }
    #[cfg(target_os = "macos")]
    {
        raw::model().is_some()
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        raw::num_threads().is_some()
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    {
        false
    }
}

/// The in-process differing-supported-policy scenario, shared by the
/// backends that have one (Accelerate and system OpenBLAS): an explicit
/// count of 2 conflicts with the recorded serial default, naming both
/// values and both sources, and the funnel run carrying it exits nonzero
/// before its work.
///
/// Gated as a function (not an inline statement) because the pre-macOS-15
/// skip consults the macOS-only model query: on aarch64-linux that query's
/// module is compiled out, and a runtime condition referencing it would
/// not typecheck there.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64")))]
fn assert_differing_supported_policy_fails_before_work() {
    // Pre-macOS-15: no count is servable at all, so there is no supported
    // differing pair either — the unsupported/unverifiable block already
    // pinned that branch.
    #[cfg(target_os = "macos")]
    if raw::model().is_none() {
        return;
    }

    let requested = policy(
        BlasThreads::Count(2),
        Source::Env {
            name: "EMPIROAR_BLAS_THREADS",
        },
    );
    let error =
        configure_blas_policy_checked(&requested).expect_err("a differing supported policy");
    let message = error.to_string();
    assert!(
        message.contains('1') && message.contains('2'),
        "both values are named: {message}"
    );
    assert!(
        message.contains("default") && message.contains("env(EMPIROAR_BLAS_THREADS)"),
        "both sources are named: {message}"
    );
    assert!(
        message.contains("restart"),
        "the remedy names the restart: {message}"
    );
    assert_eq!(
        installed_blas_policy(),
        Some(policy(BlasThreads::Count(1), Source::Default)),
        "the refused request left the record untouched"
    );
    #[cfg(target_os = "macos")]
    assert!(
        raw::is_single(),
        "the refused request never changed the applied model"
    );

    // End to end: the CLI run carrying the conflicting policy exits nonzero
    // before its dispatch — the run's work never starts.
    std::env::set_var("EMPIROAR_BLAS_THREADS", "2");
    let exit = run_from_argv([
        "empiroar",
        "pheno-assoc",
        "--predictor-data",
        "/nonexistent/predictors.parquet",
        "--response-data",
        "/nonexistent/responses.parquet",
        "--output",
        "/tmp/empiroar-blas-policy-lifecycle-pheno",
    ]);
    std::env::remove_var("EMPIROAR_BLAS_THREADS");
    assert_eq!(exit, 1, "the conflicting CLI run stops before work");
    #[cfg(target_os = "macos")]
    assert!(raw::is_single(), "the stopped run left the applied model");
}

/// Fresh-record child scenarios (the parent spawns this binary with the role
/// marker; the child runs against an empty record). Each role's arm is
/// target-gated because its raw queries exist only on that backend's
/// targets.
fn child_roles(role: &str) {
    match role {
        // macOS 15+: the supported explicit count is 1, applied through the
        // thread-local model API — after BLAS is in use, on rayon workers,
        // and on a fresh thread via the pyo3-shaped entry point.
        #[cfg(target_os = "macos")]
        "accelerate_single_model" => {
            assert_eq!(
                raw::dgemm().expect("raw dgemm runs"),
                8.0,
                "BLAS is in use before the policy applies (the preloaded shape)"
            );
            // The pool first: the funnels install it before the BLAS
            // preflight, and the worker broadcast depends on that order.
            empiroar::cli::configure_thread_pool_checked(&Sourced::new(2, Source::Explicit))
                .expect("pool installs");
            configure_blas_policy_checked(&policy(
                BlasThreads::Count(1),
                Source::Env {
                    name: "EMPIROAR_BLAS_THREADS",
                },
            ))
            .expect("the supported count applies after BLAS is in use");
            assert!(raw::is_single(), "the backend confirms SINGLE");
            assert_eq!(
                installed_blas_policy(),
                Some(policy(
                    BlasThreads::Count(1),
                    Source::Env {
                        name: "EMPIROAR_BLAS_THREADS",
                    }
                )),
                "the count policy is recorded with its source"
            );
            // Thread-local: a fresh thread that has not applied the policy
            // still sees the default model — the measured fact that makes
            // the fresh-thread entry point necessary on this backend.
            let fresh_default = std::thread::spawn(raw::model)
                .join()
                .expect("fresh thread joins");
            assert!(
                fresh_default.is_some_and(|model| model == 0),
                "a fresh thread does not inherit the model"
            );
            // The pyo3-shaped application reaches that thread.
            let applied = std::thread::spawn(|| {
                empiroar::blas::apply_blas_policy_on_this_thread().expect("applies");
                raw::model()
            })
            .join()
            .expect("application thread joins");
            assert_eq!(applied, Some(1), "the fresh thread now carries it");
            // And the rayon workers the pool created carry it too.
            let models = rayon::broadcast(|_| raw::model());
            assert!(
                models.iter().all(|model| *model == Some(1)),
                "every rayon worker carries SINGLE: {models:?}"
            );
            // An equal later request from another source is idempotent.
            configure_blas_policy_checked(&policy(BlasThreads::Count(1), Source::Explicit))
                .expect("an equal count from another source is idempotent");
        }
        #[cfg(target_os = "macos")]
        "accelerate_workers_only" => {
            empiroar::cli::configure_thread_pool_checked(&Sourced::new(2, Source::Explicit))
                .expect("pool installs");
            assert!(
                raw::is_multi(),
                "the Python caller starts at its own default"
            );
            configure_blas_policy_for_workers_checked(
                &policy(BlasThreads::Auto, Source::Default),
                BlasOperation::Gwas,
                2,
            )
            .expect("worker-only GWAS auto applies");
            assert!(
                raw::is_multi(),
                "the worker-only path must not mutate the Python caller thread"
            );
            let models = rayon::broadcast(|_| raw::model());
            assert!(
                models.iter().all(|model| *model == Some(1)),
                "every Rayon worker carries SINGLE: {models:?}"
            );
        }
        // System OpenBLAS: counts apply and verify through the getter (the
        // setter is void).
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        "openblas_count_application" => {
            assert_eq!(
                raw::dgemm().expect("raw dgemm runs"),
                8.0,
                "BLAS is in use before the policy applies"
            );
            // A supported count applies and the getter verifies it.
            configure_blas_policy_checked(&policy(BlasThreads::Count(2), Source::Explicit))
                .expect("a count within the cap applies");
            assert_eq!(raw::num_threads(), Some(2), "the getter confirms the count");
            // Equal from another source is idempotent. Default `auto` is
            // one thread, so it conflicts with the applied count of 2.
            configure_blas_policy_checked(&policy(BlasThreads::Count(2), Source::Default))
                .expect("an equal count from another source is idempotent");
            let error = configure_blas_policy_checked(&policy(BlasThreads::Auto, Source::Default))
                .expect_err("serial auto differs from the applied count");
            let message = error.to_string();
            assert!(
                message.contains('1') && message.contains('2'),
                "both values are named: {message}"
            );
        }
        other => panic!("unknown child role: {other}"),
    }
}
