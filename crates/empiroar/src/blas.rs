//! Backend-aware BLAS thread policy: application and verification.
//!
//! The resolver keeps `blas.threads` as a typed **policy** (`auto` or a
//! positive count); this module is the resource-owning half that *applies*
//! it to the actually linked BLAS backend and *verifies* it through that
//! backend's own query API, before the first applicable BLAS operation of a
//! run. The pure [`empiroar_settings`] crate owns no process-global state, and the facade (which already owns the checked
//! Rayon pool owner in [`crate::cli::common`]) owns the applied-policy
//! record.
//!
//! # Which backend, and what the measured evidence says
//!
//! The linked backend is fixed by the compile target (no runtime choice),
//! and every behavior this module relies on was measured on each backend:
//!
//! | Target | Backend | Supported policy |
//! |---|---|---|
//! | macOS | Apple Accelerate (15+ model API) | default `auto` and explicit `1` are the SINGLE model — settable and verifiable at any time, **thread-local**; `>1` not expressible (no count knob). Pre-15 has no API, so `auto` stays the inherent default |
//! | macOS < 15 | Accelerate (no API) | `auto` is the inherent default (nothing to apply); every explicit count is unverifiable — pre-start `VECLIB_MAXIMUM_THREADS` + restart is the only remedy |
//! | linux x86_64 GNU with `_mkl-linked` | Intel MKL, static sequential layer | capability structurally **one thread**: `auto` ≡ `1`, verified by `mkl_get_max_threads() == 1`; `>1` unsupported (the setters are no-ops, and the lowercase ones are Fortran by-reference thunks that crash when called with the documented C signature — never declared here) |
//! | linux aarch64 | system OpenBLAS (`-lopenblas`) | default `auto` is one thread when the runtime controls are visible, set and verified through the getter (the setter is `void`); above-cap explicit counts are clamped and reported as requested vs measured; builds without the controls keep `auto` backend-managed and refuse every explicit count |
//! | other | — | `auto` is the inherent default; explicit counts are refused with a named remedy |
//!
//! Application never happens through environment writes: on MKL-seq the
//! capability ignores them, on macOS they are unverifiable through the only
//! query, and on OpenBLAS they apply only before the library's one-time
//! init — an env write is at best pre-start configuration, never
//! application. The runners do not write these variables per command, so this
//! owner is the one production application site for supported BLAS thread
//! policy. Such writes are redundant on MKL-seq, unverifiable on Accelerate,
//! and effective on OpenBLAS only before its one-time initialization.
//!
//! # The owner contract
//!
//! [`configure_blas_policy_checked`] is the preflight step every run funnel
//! performs after the pool and storage checks:
//!
//! - **Servability first**: a request the linked backend cannot serve
//!   fails immediately with a backend-specific remedy (the named diagnostic
//!   for that backend), even when a conflicting policy is also
//!   recorded — the remedy is what the user can act on.
//! - **One synchronized record**: the first applied policy is remembered
//!   with value *and* source. An equal effective request from any source is
//!   idempotent (re-applied and re-verified, first provenance kept); a
//!   differing supported request is a named conflict carrying both values
//!   and both sources, raised before the run's work.
//! - **Thread-local backends** (Accelerate) are applied on the calling
//!   thread for CLI runs and on the global pool's Rayon workers. PyO3 uses
//!   [`configure_blas_policy_for_workers_checked`] so its unrelated Python
//!   caller thread remains unchanged. In both cases, through
//!   [`apply_blas_policy_on_this_thread`] — on the worker thread the pyo3
//!   run wrapper spawns; a set on one thread is invisible on another
//!   (measured), so "applied" must mean "applied on every thread that
//!   calls BLAS".
//! - **Inspection initializes nothing**: the `--show-effective-settings`
//!   funnel exits before this module runs; [`installed_blas_policy`] reads
//!   the record without touching the backend.
//!
//! The worker broadcast happens only when empiroar itself installed the
//! global pool (checked through [`crate::cli::installed_thread_budget`]):
//! calling `rayon::broadcast` with no pool would silently *create* the
//! default global pool, which would then trip the pool owner's untracked
//! diagnosis on the next funnel. Every real funnel installs the pool
//! before its BLAS preflight, so the ordering holds; a direct caller that
//! configures BLAS before any pool gets calling-thread application only.
//!
//! A failed count application may leave the backend at its clamped value
//! (OpenBLAS has no reset): the record stays empty in that case, so the
//! next request proceeds normally and re-applies.

use std::error::Error;
use std::fmt;
use std::sync::{Mutex, MutexGuard};

use empiroar_settings::{BlasThreads, Sourced};

/// The analysis operation a run is about to perform.
///
/// The settings document stores only the user's policy. This context tells
/// the owner whether the command can call BLAS at all. `auto` is one inner
/// BLAS thread for every BLAS-capable operation: Rayon owns analysis
/// parallelism, so the default must not invent a second, operation-specific
/// BLAS pool. Explicit counts ignore the operation.
///
/// # Examples
///
/// ```
/// use empiroar::blas::BlasOperation;
///
/// let operation = BlasOperation::Gwas;
/// assert_eq!(operation, BlasOperation::Gwas);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlasOperation {
    /// The command cannot call BLAS; validate explicit policy servability without applying it.
    NoBlas,
    /// GWAS and conditional-GWAS kernels.
    Gwas,
    /// Pheno-assoc pair regressions, parallelized by Rayon.
    PhenoAssoc,
    /// Whole-genome regression.
    Wgr,
    /// The explicitly selected Gram-free PCA engine.
    PcaStreaming,
    /// Dense PCA, projection, GRM, and other BLAS-capable analyses.
    BackendDefault,
}

/// Resolve `auto` to one thread when the backend can inspect a count.
///
/// OpenBLAS may omit its dynamic controls, and Accelerate before macOS 15
/// has no model API. In either case an automatic request stays
/// backend-managed: converting it to `1` would manufacture an unverifiable
/// promise and reject a default run that previously succeeded. Explicit
/// counts remain counts so backend validation can return the named remedy.
/// The Rayon budget is not a BLAS count.
#[cfg(any(
    test,
    target_os = "macos",
    all(target_os = "linux", target_arch = "aarch64")
))]
fn operation_count_preference(
    policy: BlasThreads,
    operation: BlasOperation,
    _rayon_threads: u32,
    count_is_inspectable: bool,
) -> BlasThreads {
    if !count_is_inspectable {
        return policy;
    }
    match (policy, operation) {
        (BlasThreads::Auto, BlasOperation::NoBlas) => policy,
        (BlasThreads::Auto, _) => BlasThreads::Count(1),
        (policy, _) => policy,
    }
}

// -------------------------------------------------------------------------
// The linked backend, per target
// -------------------------------------------------------------------------

/// Apple Accelerate (macOS): the macOS 15+ single/automatic model API.
///
/// The API is resolved at runtime (`dlopen`/`dlsym`) because macOS < 15
/// machines must not fail to build or load: its absence is a **named**
/// branch (the env-only pre-start remedy), never a link failure — the
/// task-14 decision for every symbol a target build may lack.
#[cfg(target_os = "macos")]
mod accelerate {
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    use super::{BlasOperation, BlasPolicyError, BlasThreads, Sourced};

    pub(super) const NAME: &str = "Apple Accelerate";

    /// The model API is thread-local (measured in both directions), so the
    /// owner must apply the policy on every BLAS-calling thread.
    pub(super) const THREAD_LOCAL: bool = true;

    /// `BLAS_THREADING_SINGLE_THREADED`. Default `auto` and explicit `1`
    /// both apply this model.
    const SINGLE: c_uint = 1;

    type SetThreading = unsafe extern "C" fn(threading: c_uint) -> c_int;
    type GetThreading = unsafe extern "C" fn() -> c_uint;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    const RTLD_NOW: c_int = 0x2;

    /// The resolved macOS 15+ model API, or `None` before macOS 15.
    struct ModelApi {
        set: SetThreading,
        get: GetThreading,
    }

    /// Resolved once per process: the framework is the one per-process
    /// instance the binary's own BLAS linkage already loaded, and the
    /// resolve is a handful of symbol lookups.
    static MODEL_API: OnceLock<Option<ModelApi>> = OnceLock::new();

    fn model_api() -> Option<&'static ModelApi> {
        MODEL_API
            .get_or_init(|| {
                // SAFETY: dlopen of the system Accelerate path; the handle
                // stays valid for the process lifetime (the framework is
                // never unloaded).
                let handle = unsafe {
                    dlopen(
                        c"/System/Library/Frameworks/Accelerate.framework/Accelerate"
                            .as_ptr()
                            .cast(),
                        RTLD_NOW,
                    )
                };
                if handle.is_null() {
                    return None;
                }
                let resolve = |name: &[u8]| -> Option<*mut c_void> {
                    let mut with_nul = name.to_vec();
                    with_nul.push(0);
                    // SAFETY: the handle comes from dlopen above.
                    let found = unsafe { dlsym(handle, with_nul.as_ptr().cast()) };
                    (found as usize != 0).then_some(found)
                };
                match (resolve(b"BLASSetThreading"), resolve(b"BLASGetThreading")) {
                    (Some(set), Some(get)) => {
                        // SAFETY: both symbols are documented C functions
                        // of the macOS 15+ threading API with exactly these
                        // signatures (SDK header, task-14 record).
                        Some(ModelApi {
                            set: unsafe { std::mem::transmute::<*mut c_void, SetThreading>(set) },
                            get: unsafe { std::mem::transmute::<*mut c_void, GetThreading>(get) },
                        })
                    }
                    _ => None,
                }
            })
            .as_ref()
    }

    /// The pre-macOS-15 remedy: the only control is the environment
    /// variable, read before process start, and no in-process query can
    /// verify it (see the backend table in the module docs).
    const PRE_15_REMEDY: &str = "this macOS version has no in-process BLAS \
         threading query or control; set `VECLIB_MAXIMUM_THREADS` before \
         process start and restart — the result cannot be verified in-process";

    /// The count-knob remedy: the model API expresses single vs automatic
    /// only — no thread count exists to set.
    const COUNT_KNOB_REMEDY: &str = "Apple Accelerate exposes only \
         single-threaded or automatic threading, and empiroar applies both \
         as one inner thread — no thread-count control exists; set \
         `blas.threads: 1` or `auto`";

    /// `auto` is one inner thread (SINGLE) for every BLAS-capable operation
    /// when the model API exists.
    ///
    /// Before macOS 15 there is no query, so `auto` stays the inherent
    /// default. Mapping it to `1` would fail `check` as unverifiable and
    /// refuse WGR, dense PCA, and GRM, which previously ran. An explicit
    /// count of 1 is the same effective policy only where the API exists.
    pub(super) fn effective(
        policy: BlasThreads,
        operation: BlasOperation,
        rayon_threads: u32,
    ) -> BlasThreads {
        super::operation_count_preference(policy, operation, rayon_threads, model_api().is_some())
    }

    pub(super) fn check(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        if let BlasThreads::Count(count) = request.value {
            if model_api().is_none() {
                // Before macOS 15 no count can be applied or verified at
                // all — fail before the record comparison so the remedy,
                // not a conflict, is what the user sees.
                return Err(BlasPolicyError::Unverifiable {
                    backend: NAME,
                    requested: request.clone(),
                    remedy: PRE_15_REMEDY,
                });
            }
            if count > 1 {
                return Err(BlasPolicyError::UnsupportedCount {
                    backend: NAME,
                    requested: request.clone(),
                    remedy: COUNT_KNOB_REMEDY,
                });
            }
        }
        Ok(())
    }

    pub(super) fn apply_and_verify(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        let Some(api) = model_api() else {
            // Pre-macOS-15: `auto` is the backend's inherent default with
            // no control to apply (the support matrix's row); a count was
            // already refused by `check` with the pre-start remedy.
            return match request.value {
                BlasThreads::Auto => Ok(()),
                BlasThreads::Count(_) => check(request),
            };
        };
        let (model, spelled) = match request.value {
            // Default `auto` and an explicit 1 are the same SINGLE model.
            // A caller that skips `effective` must not restore MULTI.
            BlasThreads::Auto | BlasThreads::Count(1) => (SINGLE, "single-threaded"),
            // Defensive arm: `check` refuses larger counts before any
            // application, so reaching here means an unchecked direct
            // call — answer with the same named remedy.
            BlasThreads::Count(_) => return check(request),
        };
        // SAFETY: the macOS 15+ model API, thread-local by design; this
        // call applies it to the current thread only, which is exactly the
        // contract this owner documents.
        let code = unsafe { (api.set)(model) };
        if code != 0 {
            return Err(BlasPolicyError::Verification {
                backend: NAME,
                requested: request.clone(),
                observed: format!(
                    "the model API rejected the {spelled} model (return code {code})"
                ),
            });
        }
        // SAFETY: as above; the getter is the only verification path.
        let observed = unsafe { (api.get)() };
        if observed != model {
            return Err(BlasPolicyError::Verification {
                backend: NAME,
                requested: request.clone(),
                observed: format!(
                    "the query reports model {observed} instead of the requested {spelled} model"
                ),
            });
        }
        Ok(())
    }
}

/// Intel MKL, static sequential layer (linux x86_64).
///
/// The linked build contains no threading layer at all, so the capability
/// is structurally one thread: `auto` means 1 and an explicit `1` is
/// already in effect — both verified through the getter. The getter is the
/// **only** MKL symbol declared here: the by-value C setters are measured
/// silent no-ops on this layer, and the *lowercase* `mkl_set_num_threads`
/// et al. are Fortran by-reference thunks in the linked archive — calling
/// one with the documented C by-value signature dereferences the integer as
/// a pointer and SIGSEGVs (verified by disassembly). This module never
/// calls any setter, under any signature.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu",
    feature = "_mkl-linked"
))]
mod mkl_sequential {
    use std::ffi::c_int;

    use super::{BlasOperation, BlasPolicyError, BlasThreads, Sourced};

    pub(super) const NAME: &str = "Intel MKL (static sequential layer)";

    /// The capability is process-global (there is no thread-locality to
    /// account for: the count is pinned at one for every thread).
    pub(super) const THREAD_LOCAL: bool = false;

    // Direct extern is the task-14 decision: `mkl_get_max_threads` is
    // nm-verified in `libmkl_intel_lp64.a` (the interface layer every
    // x86_64-linux build of this workspace links through
    // `intel-mkl-static`), unlike a dlsym lookup, which cannot find
    // statically-linked symbols in the main executable. The module itself is
    // gated by `_mkl-linked`, which composition features enable only when the
    // final Linux x86_64 graph actually carries an MKL-linking dependency.
    extern "C" {
        fn mkl_get_max_threads() -> c_int;
    }

    const SEQ_REMEDY: &str = "the linked Intel MKL build is the sequential \
         layer and cannot run multithreaded BLAS; set `blas.threads: 1` or \
         `auto` (its thread setters are no-ops, and the lowercase \
         Fortran-ABI forms are unsafe to call)";

    /// On this layer `auto` ≡ `1`: the effective-policy comparison treats
    /// them as equal so a mixed-process sequence of the two is idempotent
    /// (WGR does not claim a multithreaded BLAS here).
    pub(super) fn effective(
        policy: BlasThreads,
        _operation: BlasOperation,
        _rayon_threads: u32,
    ) -> BlasThreads {
        match policy {
            BlasThreads::Auto => BlasThreads::Count(1),
            count => count,
        }
    }

    pub(super) fn check(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        if let BlasThreads::Count(count) = request.value {
            if count > 1 {
                return Err(BlasPolicyError::UnsupportedCount {
                    backend: NAME,
                    requested: request.clone(),
                    remedy: SEQ_REMEDY,
                });
            }
        }
        Ok(())
    }

    pub(super) fn apply_and_verify(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        check(request)?;
        // SAFETY: the measured getter; a pure query with no side effects on
        // this layer (the env var and the setters cannot move it).
        let observed = unsafe { mkl_get_max_threads() };
        if observed == 1 {
            Ok(())
        } else {
            Err(BlasPolicyError::Verification {
                backend: NAME,
                requested: request.clone(),
                observed: format!(
                    "{observed} threads — the capability is pinned to one by \
                     the sequential layer, so the observed state is unexpected"
                ),
            })
        }
    }
}

/// System OpenBLAS (linux aarch64), linked dynamically as `-lopenblas`.
///
/// The runtime controls are resolved with `dlsym`/`RTLD_DEFAULT` against
/// the loaded library so an older or SMP-less build surfaces a **named**
/// unsupported branch instead of a link failure.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod openblas_system {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    use super::{BlasOperation, BlasPolicyError, BlasThreads, Sourced};

    pub(super) const NAME: &str = "system OpenBLAS";

    /// The count is process-global in this backend (no thread-local
    /// application needed).
    pub(super) const THREAD_LOCAL: bool = false;

    type GetNumThreads = unsafe extern "C" fn() -> c_int;
    // The 0.3.x setter is `void`: reading a return "status" from it yields
    // garbage, so verification is always the getter.
    type SetNumThreads = unsafe extern "C" fn(c_int);

    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// glibc's `RTLD_DEFAULT`: search every object loaded into the process;
    /// the dynamically linked `-lopenblas` is found this way.
    const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

    /// The runtime controls the loaded build actually exports.
    enum Controls {
        /// Query and setter both present (an SMP build).
        Full {
            get: GetNumThreads,
            set: SetNumThreads,
        },
        /// Query only: no runtime setter exists; a count can still be
        /// *verified* when a pre-start `OPENBLAS_NUM_THREADS` already set
        /// it to the requested value.
        QueryOnly { get: GetNumThreads },
        /// No query at all: nothing can be applied or verified in-process.
        Absent,
    }

    static CONTROLS: OnceLock<Controls> = OnceLock::new();

    fn controls() -> &'static Controls {
        CONTROLS.get_or_init(|| {
            let resolve = |name: &[u8]| -> Option<*mut c_void> {
                let mut with_nul = name.to_vec();
                with_nul.push(0);
                // SAFETY: RTLD_DEFAULT searches the process's loaded
                // objects; the symbols come from the linked libopenblas.
                let found = unsafe { dlsym(RTLD_DEFAULT, with_nul.as_ptr().cast()) };
                (found as usize != 0).then_some(found)
            };
            match (
                resolve(b"openblas_get_num_threads"),
                resolve(b"openblas_set_num_threads"),
            ) {
                (Some(get), Some(set)) => Controls::Full {
                    // SAFETY: the documented C signatures of OpenBLAS's
                    // SMP controls (task-14 record).
                    get: unsafe { std::mem::transmute::<*mut c_void, GetNumThreads>(get) },
                    set: unsafe { std::mem::transmute::<*mut c_void, SetNumThreads>(set) },
                },
                (Some(get), None) => Controls::QueryOnly {
                    get: unsafe { std::mem::transmute::<*mut c_void, GetNumThreads>(get) },
                },
                _ => Controls::Absent,
            }
        })
    }

    const MISSING_CONTROLS_REMEDY: &str = "the linked system OpenBLAS runtime \
         controls are unavailable through dynamic symbol lookup (the library \
         may be static or may omit the exports); set `OPENBLAS_NUM_THREADS` \
         before process start and restart";

    /// Countable `auto` is one thread. A build with no controls keeps
    /// `auto` as the backend-managed default.
    pub(super) fn effective(
        policy: BlasThreads,
        operation: BlasOperation,
        rayon_threads: u32,
    ) -> BlasThreads {
        super::operation_count_preference(
            policy,
            operation,
            rayon_threads,
            !matches!(controls(), Controls::Absent),
        )
    }

    pub(super) fn check(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        // With no query API at all, no explicit count can be verified —
        // the named pre-start/restart remedy, before the record
        // comparison. (A build with a query but no setter keeps the
        // count path open: the getter can still verify a pre-start value,
        // so servability is decided at application time.)
        if matches!(controls(), Controls::Absent) && matches!(request.value, BlasThreads::Count(_))
        {
            return Err(BlasPolicyError::Unverifiable {
                backend: NAME,
                requested: request.clone(),
                remedy: MISSING_CONTROLS_REMEDY,
            });
        }
        Ok(())
    }

    pub(super) fn apply_and_verify(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        match (controls(), request.value) {
            // No controls at all: `auto` is the backend's inherent,
            // self-managed default — nothing to apply and nothing numeric
            // claimed for it.
            (Controls::Absent, BlasThreads::Auto) => Ok(()),
            // A count with no query API was already refused by `check`;
            // re-answer with the same named remedy.
            (Controls::Absent, BlasThreads::Count(_)) => check(request),
            // `auto` on a queryable build is resolved to a count before this
            // call for every BLAS-capable operation. This arm covers a
            // direct `auto` request, which stays backend-managed.
            (Controls::Full { .. } | Controls::QueryOnly { .. }, BlasThreads::Auto) => {
                let observed = getter();
                if observed >= 1 {
                    Ok(())
                } else {
                    Err(BlasPolicyError::Verification {
                        backend: NAME,
                        requested: request.clone(),
                        observed: format!("{observed} threads"),
                    })
                }
            }
            // A count with no setter: servable only when the pre-start
            // environment already set exactly this value, which the getter
            // can prove; otherwise the restart remedy.
            (Controls::QueryOnly { get }, BlasThreads::Count(count)) => {
                // SAFETY: the resolved OpenBLAS getter.
                let observed = unsafe { get() };
                if i64::from(observed) == i64::from(count) {
                    Ok(())
                } else {
                    Err(BlasPolicyError::Unverifiable {
                        backend: NAME,
                        requested: request.clone(),
                        remedy: MISSING_CONTROLS_REMEDY,
                    })
                }
            }
            // The SMP build: set (void — the getter is the only verdict)
            // then verify. A request above the backend's cap is clamped
            // (measured), so the getter reporting anything other than the
            // request means the request was not applied as written.
            (Controls::Full { get, set }, BlasThreads::Count(count)) => {
                let requested = c_int::try_from(count).unwrap_or(c_int::MAX);
                // SAFETY: the resolved OpenBLAS setter; `void` on the 0.3.x
                // line, so nothing is read back from it.
                unsafe { set(requested) };
                // SAFETY: the resolved getter — the verification path.
                let observed = unsafe { get() };
                if i64::from(observed) == i64::from(count) {
                    Ok(())
                } else {
                    Err(BlasPolicyError::Verification {
                        backend: NAME,
                        requested: request.clone(),
                        observed: format!(
                            "{observed} threads — the backend clamps requests \
                             above its maximum, so the request is not verifiable \
                             as written"
                        ),
                    })
                }
            }
        }
    }

    /// The current backend thread count through the resolved getter.
    fn getter() -> i32 {
        match controls() {
            Controls::Full { get, .. } | Controls::QueryOnly { get } => {
                // SAFETY: the resolved OpenBLAS getter.
                unsafe { get() }
            }
            Controls::Absent => 0,
        }
    }
}

/// Any other target: no BLAS thread control is supported, so `auto` (the
/// backend's own default) is the only servable policy.
#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu",
        feature = "_mkl-linked"
    ),
    all(target_os = "linux", target_arch = "aarch64"),
)))]
mod unsupported {
    use super::{BlasOperation, BlasPolicyError, BlasThreads, Sourced};

    pub(super) const NAME: &str = "this target's BLAS backend";

    pub(super) const THREAD_LOCAL: bool = false;

    const UNSUPPORTED_REMEDY: &str = "no BLAS thread control is supported \
         for the linked backend of this target; use `blas.threads: auto` \
         (the backend's own default)";

    pub(super) fn effective(
        policy: BlasThreads,
        _operation: BlasOperation,
        _rayon_threads: u32,
    ) -> BlasThreads {
        policy
    }

    pub(super) fn check(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        if let BlasThreads::Count(_) = request.value {
            return Err(BlasPolicyError::UnsupportedCount {
                backend: NAME,
                requested: request.clone(),
                remedy: UNSUPPORTED_REMEDY,
            });
        }
        Ok(())
    }

    pub(super) fn apply_and_verify(request: &Sourced<BlasThreads>) -> Result<(), BlasPolicyError> {
        match request.value {
            BlasThreads::Auto => Ok(()),
            BlasThreads::Count(_) => check(request),
        }
    }
}

#[cfg(target_os = "macos")]
use accelerate as backend;
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu",
    feature = "_mkl-linked"
))]
use mkl_sequential as backend;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
use openblas_system as backend;
#[cfg(not(any(
    target_os = "macos",
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu",
        feature = "_mkl-linked"
    ),
    all(target_os = "linux", target_arch = "aarch64"),
)))]
use unsupported as backend;

// -------------------------------------------------------------------------
// The named failures
// -------------------------------------------------------------------------

/// Why a BLAS policy request failed, with the resource, the offending
/// request, and — for every unsupported/unverifiable case — the
/// backend-specific remedy from the task-14 strategy table.
#[derive(Debug)]
pub enum BlasPolicyError {
    /// A non-positive explicit count: the resolver already rejects it, so
    /// this is the last guard before any backend call (never a silent
    /// backend "default").
    Invalid {
        /// The offending value as supplied.
        found: String,
        /// Where the refused request claimed to come from.
        source: empiroar_settings::Source,
    },
    /// The request conflicts with the policy this process already applied:
    /// carries both values and both sources (process bookkeeping — no
    /// backend offers uniform introspection for a late change, which is
    /// exactly why the record exists).
    Conflict {
        /// The policy the process already applied.
        installed: Sourced<BlasThreads>,
        /// The refused request.
        requested: Sourced<BlasThreads>,
    },
    /// The linked backend cannot express or serve the requested count; the
    /// remedy names the supported values or the pre-start action.
    UnsupportedCount {
        /// The backend, as named in the task-14 support matrix.
        backend: &'static str,
        /// The refused request.
        requested: Sourced<BlasThreads>,
        /// The backend-specific remedy.
        remedy: &'static str,
    },
    /// The backend offers no in-process control able to apply and verify
    /// the request; the remedy is pre-start configuration plus a restart.
    Unverifiable {
        /// The backend, as named in the task-14 support matrix.
        backend: &'static str,
        /// The refused request.
        requested: Sourced<BlasThreads>,
        /// The pre-start/restart remedy.
        remedy: &'static str,
    },
    /// The backend did not confirm the applied policy: the query reports
    /// something other than the request (e.g. OpenBLAS's measured cap
    /// clamp).
    Verification {
        /// The backend, as named in the task-14 support matrix.
        backend: &'static str,
        /// The request that was being applied.
        requested: Sourced<BlasThreads>,
        /// What the backend's query reported instead.
        observed: String,
    },
}

impl Error for BlasPolicyError {}

impl fmt::Display for BlasPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlasPolicyError::Invalid { found, source } => write!(
                f,
                "invalid BLAS thread policy: blas.threads must be `auto` or a \
                 positive integer, got {found} from {source}"
            ),
            BlasPolicyError::Conflict {
                installed,
                requested,
            } => write!(
                f,
                "process BLAS thread policy conflict: the process is already \
                 running with {installed} from {source_installed}; refusing the \
                 requested {requested} from {source_requested} (blas.threads); \
                 restart the process with a single BLAS policy or make the \
                 requests agree",
                installed = installed.value,
                source_installed = installed.source,
                requested = requested.value,
                source_requested = requested.source,
            ),
            BlasPolicyError::UnsupportedCount {
                backend,
                requested,
                remedy,
            } => write!(
                f,
                "unsupported BLAS thread policy: {backend} cannot serve the \
                 requested {requested} from {source} (blas.threads); {remedy}",
                requested = requested.value,
                source = requested.source,
            ),
            BlasPolicyError::Unverifiable {
                backend,
                requested,
                remedy,
            } => write!(
                f,
                "unverifiable BLAS thread policy: {remedy}; the requested \
                 {requested} from {source} (blas.threads) cannot be applied or \
                 verified in this process ({backend})",
                requested = requested.value,
                source = requested.source,
            ),
            BlasPolicyError::Verification {
                backend,
                requested,
                observed,
            } => write!(
                f,
                "BLAS thread policy verification failed: {backend} reports \
                 {observed} after applying the requested {requested} from \
                 {source} (blas.threads)",
                requested = requested.value,
                source = requested.source,
            ),
        }
    }
}

// -------------------------------------------------------------------------
// The applied-policy record and the checked owner
// -------------------------------------------------------------------------

/// The BLAS thread policy this process applied, if empiroar applied one.
///
/// The synchronized value+source record of the checked owner: the first
/// application writes it, and every subsequent request is compared against
/// it under the same lock — equal *effective* policies are idempotent, a
/// differing supported policy is a named conflict. `None` means no run
/// preflight has applied a policy yet; the linked backend's own default
/// governs the process (which is what `auto` resolves to on every
/// supported backend).
static APPLIED_BLAS_POLICY: Mutex<Option<Sourced<BlasThreads>>> = Mutex::new(None);

/// Lock the applied-policy record, recovering from poisoning.
///
/// A panic while holding the lock can only leave the previous record
/// intact (the write is a plain assignment), so the poisoned guard is
/// recovered rather than propagated — the same discipline the pool,
/// storage, and logging owners use.
fn lock_applied_policy() -> MutexGuard<'static, Option<Sourced<BlasThreads>>> {
    APPLIED_BLAS_POLICY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What a policy request must do against the record.
///
/// The pure half of [`configure_blas_policy_checked`], factored out with
/// the backend's effective-policy normalization injected so the decision
/// table is testable without touching the process-global record.
#[derive(Debug)]
enum PolicyDecision {
    /// The record is empty: the caller must apply and then record.
    NotApplied,
    /// An equal effective policy is already applied: the request is
    /// satisfied (the caller still re-applies and re-verifies, so a drifted
    /// backend state is re-asserted rather than silently trusted).
    Satisfied,
}

/// Resolve the policy into the backend value that is compared, applied, and recorded.
fn effective_request(
    requested: &Sourced<BlasThreads>,
    operation: BlasOperation,
    rayon_threads: u32,
) -> Sourced<BlasThreads> {
    Sourced::new(
        backend::effective(requested.value, operation, rayon_threads),
        requested.source.clone(),
    )
}

/// Compare already-resolved backend-effective requests.
fn decide_effective_policy(
    record: Option<&Sourced<BlasThreads>>,
    requested: &Sourced<BlasThreads>,
) -> Result<PolicyDecision, BlasPolicyError> {
    match record {
        None => Ok(PolicyDecision::NotApplied),
        Some(installed) if installed.value == requested.value => Ok(PolicyDecision::Satisfied),
        Some(installed) => Err(BlasPolicyError::Conflict {
            installed: installed.clone(),
            requested: requested.clone(),
        }),
    }
}

/// Compare a policy request against the applied record (pure).
///
/// Equality is on **effective** policies — the backend's own normalization
/// (`auto` ≡ `1` on the sequential MKL layer; identity everywhere else) —
/// so equivalent requests from different sources and spellings are
/// idempotent, while a genuinely differing request is a conflict carrying
/// both values and both sources.
#[cfg(test)]
fn decide_policy(
    record: Option<&Sourced<BlasThreads>>,
    requested: &Sourced<BlasThreads>,
    effective: impl Fn(BlasThreads) -> BlasThreads,
) -> Result<PolicyDecision, BlasPolicyError> {
    let effective_record =
        record.map(|installed| Sourced::new(effective(installed.value), installed.source.clone()));
    let effective_requested = Sourced::new(effective(requested.value), requested.source.clone());
    decide_effective_policy(effective_record.as_ref(), &effective_requested)
}

/// Apply and verify a request on this thread and — for thread-local
/// backends — on the global pool's rayon workers.
fn apply_on_this_thread_and_workers(
    request: &Sourced<BlasThreads>,
    apply_current_thread: bool,
) -> Result<(), BlasPolicyError> {
    if apply_current_thread || !backend::THREAD_LOCAL {
        backend::apply_and_verify(request)?;
    }
    if backend::THREAD_LOCAL {
        // Only broadcast when empiroar installed the global pool: with no
        // pool, `rayon::broadcast` would silently *create* the default
        // one, which the pool owner would then diagnose as untracked. The
        // run funnels install the pool before their BLAS preflight, so
        // this guard only limits direct callers.
        if crate::cli::installed_thread_budget().is_some() {
            let request = request.clone();
            let results = rayon::broadcast(move |_| backend::apply_and_verify(&request));
            for result in results {
                result?;
            }
        }
    }
    Ok(())
}

/// Configure the process BLAS thread policy from a resolved snapshot value.
///
/// The checked owner of the applied policy. Callers hand
/// the *resolved* `blas.threads` field — policy value plus its settings
/// source — and this function:
///
/// 1. refuses a non-positive count by name (the last guard; the resolver
///    already rejects it);
/// 2. checks servability against the linked backend **first**, so an
///    unsupported or unverifiable request fails with its backend-specific
///    remedy even when a conflicting policy is also recorded;
/// 3. compares against the applied record: an equal *effective* policy
///    (backend-normalized — `auto` ≡ `1` on the sequential MKL layer) is
///    idempotent, a differing supported policy is
///    [`BlasPolicyError::Conflict`] naming both values and both sources;
/// 4. applies and verifies on this thread — and, on thread-local backends
///    (Apple Accelerate), on the global pool's rayon workers — through the
///    backend's own query APIs only, never through environment writes;
/// 5. records the applied policy (value and source) on first
///    application, keeping the first provenance on idempotent requests.
///
/// # Arguments
///
/// * `policy` — the resolved `blas.threads` field of the process settings
///   snapshot (value and source together).
/// * `operation` — whether this run can call BLAS. `auto` is one thread for
///   every BLAS-capable operation.
///   [`BlasOperation::NoBlas`] validates backend servability of an explicit count but
///   intentionally does not apply, record, or conflict with process BLAS state.
/// * `rayon_threads` — the effective Rayon budget. It sizes the analysis pool
///   and is not a BLAS thread count.
///
/// # Errors
///
/// Returns [`BlasPolicyError`] — never a silent first-wins swallow:
/// `Invalid` for a non-positive count, `UnsupportedCount`/`Unverifiable`
/// with the task-14 remedy for requests the linked backend cannot serve,
/// `Verification` when the backend's query does not confirm the
/// application (e.g. OpenBLAS's cap clamp, reported as requested vs
/// measured), and `Conflict` for a differing supported policy against the
/// applied record — all before the caller's work starts.
pub fn configure_blas_policy_checked(
    policy: &Sourced<BlasThreads>,
    operation: BlasOperation,
    rayon_threads: u32,
) -> Result<(), BlasPolicyError> {
    configure_blas_policy_impl(policy, operation, rayon_threads, true)
}

/// Configure BLAS for analysis workers without changing the calling thread.
///
/// PyO3 invokes preflight on the Python caller thread while native analysis
/// runs on a helper and Rayon workers. Accelerate's model is thread-local, so
/// changing the caller would leak policy into unrelated NumPy/SciPy work. This
/// entry point records the same checked effective policy and applies it to the
/// existing Rayon workers; [`apply_blas_policy_on_this_thread`] applies it when
/// the helper starts.
///
/// # Arguments
///
/// * `policy` — resolved `blas.threads` value and source.
/// * `operation` — whether this run can call BLAS. `auto` is one thread for
///   every BLAS-capable operation.
/// * `rayon_threads` — effective Rayon budget. It is not a BLAS thread count.
///
/// # Errors
///
/// Returns [`BlasPolicyError`] for invalid, unsupported, unverifiable,
/// conflicting, or unverified effective policies.
pub fn configure_blas_policy_for_workers_checked(
    policy: &Sourced<BlasThreads>,
    operation: BlasOperation,
    rayon_threads: u32,
) -> Result<(), BlasPolicyError> {
    configure_blas_policy_impl(policy, operation, rayon_threads, false)
}

fn configure_blas_policy_impl(
    policy: &Sourced<BlasThreads>,
    operation: BlasOperation,
    rayon_threads: u32,
    apply_current_thread: bool,
) -> Result<(), BlasPolicyError> {
    if let BlasThreads::Count(0) = policy.value {
        return Err(BlasPolicyError::Invalid {
            found: "0".to_owned(),
            source: policy.source.clone(),
        });
    }
    if operation == BlasOperation::NoBlas {
        // A non-BLAS command must not become the process's accidental first
        // BLAS owner. We still reject an explicit count the linked backend
        // cannot serve, so configuration mistakes are deterministic rather
        // than depending on which later analysis happens to call BLAS first.
        backend::check(policy)?;
        return Ok(());
    }
    let effective = effective_request(policy, operation, rayon_threads);
    backend::check(&effective)?;
    // The whole check/apply/record is one critical section: two concurrent
    // entry points cannot race the application, and the record write
    // happens before the lock releases. The broadcast inside joins pool
    // workers that never re-enter this record, so holding the lock across
    // it is safe.
    let mut record = lock_applied_policy();
    let first_application = match decide_effective_policy(record.as_ref(), &effective)? {
        PolicyDecision::Satisfied => false,
        PolicyDecision::NotApplied => true,
    };
    apply_on_this_thread_and_workers(&effective, apply_current_thread)?;
    if first_application {
        *record = Some(effective.clone());
        log::info!(
            "Applied effective BLAS thread policy {} from {} ({})",
            effective.value,
            effective.source,
            backend::NAME
        );
    }
    Ok(())
}

/// Re-apply the recorded BLAS policy on the calling thread.
///
/// The entry point for threads that did not exist when
/// [`configure_blas_policy_checked`] ran — the worker thread the pyo3 run
/// wrapper spawns for each `run_*` — because the one thread-local backend
/// (Apple Accelerate) keeps its model per thread and a policy applied
/// elsewhere never reaches it (measured in both directions).
/// On process-global backends this is a cheap re-verification; with no
/// recorded policy the backend's own default governs the thread and the
/// call is a no-op.
///
/// # Errors
///
/// Returns the [`BlasPolicyError`] of the recorded policy's application —
/// a backend that cannot re-assert and verify the policy fails by name
/// instead of letting the thread run under an unverified state.
pub fn apply_blas_policy_on_this_thread() -> Result<(), BlasPolicyError> {
    let recorded = lock_applied_policy().clone();
    match recorded {
        None => Ok(()),
        Some(policy) => backend::apply_and_verify(&policy),
    }
}

/// The effective BLAS thread policy this process applied, if any.
///
/// A side-effect-free diagnostic of the applied-policy record: reading it
/// initializes nothing — no backend call, no pool, no logger — so entry
/// points and tests may inspect it before any run. `None` means empiroar
/// has not applied a policy in this process. On a backend that can verify a
/// count, applied `auto` is reported as `1` rather than with the original
/// `auto` spelling.
pub fn installed_blas_policy() -> Option<Sourced<BlasThreads>> {
    lock_applied_policy().clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_settings::Source;

    fn policy(value: BlasThreads, source: Source) -> Sourced<BlasThreads> {
        Sourced::new(value, source)
    }

    // These tests exercise the pure halves (the decision table and the
    // error wordings) plus the guards that return before any state is
    // touched. The process-global lifecycle — real applications,
    // idempotence, conflicts, backend-state verification — lives in
    // tests/blas_policy_lifecycle.rs, its own process.

    /// The backend's own effective-policy normalization, mirrored here so
    /// the decision table is testable on every host (the real call site
    /// passes `backend::effective`; the sequential-MKL mapping itself is
    /// pinned by the x86_64-linux-gated test below).
    fn mkl_normalization(policy: BlasThreads) -> BlasThreads {
        match policy {
            BlasThreads::Auto => BlasThreads::Count(1),
            count => count,
        }
    }

    #[test]
    fn an_empty_record_requests_an_application() {
        let requested = policy(BlasThreads::Auto, Source::Default);
        assert!(matches!(
            decide_policy(None, &requested, |value| {
                backend::effective(value, BlasOperation::BackendDefault, 1)
            })
            .unwrap(),
            PolicyDecision::NotApplied
        ));
    }

    #[test]
    fn an_equal_effective_policy_from_any_source_is_satisfied() {
        let requested = policy(BlasThreads::Auto, Source::Default);
        for installed in [
            policy(BlasThreads::Auto, Source::Explicit),
            policy(
                BlasThreads::Auto,
                Source::Env {
                    name: "EMPIROAR_BLAS_THREADS",
                },
            ),
        ] {
            assert!(matches!(
                decide_policy(Some(&installed), &requested, |value| {
                    backend::effective(value, BlasOperation::BackendDefault, 1)
                })
                .unwrap(),
                PolicyDecision::Satisfied
            ));
        }
    }

    #[test]
    fn a_differing_policy_conflicts_with_both_values_and_both_sources() {
        // `auto` and `1` are equivalent on sequential MKL. Use counts that
        // stay distinct under both normalization models, regardless of host.
        let installed = policy(BlasThreads::Count(1), Source::Default);
        let requested = policy(
            BlasThreads::Count(2),
            Source::Env {
                name: "EMPIROAR_BLAS_THREADS",
            },
        );
        let normalizations: [fn(BlasThreads) -> BlasThreads; 2] =
            [|value| value, mkl_normalization];
        for normalize in normalizations {
            let error = decide_policy(Some(&installed), &requested, normalize)
                .expect_err("a differing policy must conflict");
            let message = error.to_string();
            assert!(
                message.contains("1") && message.contains("2"),
                "both values: {message}"
            );
            assert!(
                message.contains("default") && message.contains("env(EMPIROAR_BLAS_THREADS)"),
                "both sources: {message}"
            );
            assert!(
                message.contains("restart"),
                "the remedy names the restart: {message}"
            );
        }
    }

    #[test]
    fn effective_normalization_makes_equivalent_spellings_idempotent() {
        // The sequential-MKL equivalence (`auto` ≡ `1`) flows through the
        // decision table as satisfaction, not a conflict: "do not claim a
        // multithreaded BLAS there" is idempotent.
        let installed = policy(BlasThreads::Auto, Source::Default);
        let requested = policy(BlasThreads::Count(1), Source::Explicit);
        assert!(matches!(
            decide_policy(Some(&installed), &requested, mkl_normalization).unwrap(),
            PolicyDecision::Satisfied
        ));
        let differing = policy(BlasThreads::Count(2), Source::Explicit);
        assert!(decide_policy(Some(&installed), &differing, mkl_normalization).is_err());
    }

    #[test]
    fn auto_resolves_to_one_thread_for_every_blas_capable_operation() {
        // Rayon owns analysis parallelism. Default `auto` must not invent a
        // second, operation-specific BLAS pool: WGR then GWAS in one process
        // (the Python quickstart) used to conflict because WGR kept Accelerate
        // MULTI / a half-pool OpenBLAS count while GWAS requested 1.
        // macOS before 15 and OpenBLAS without controls keep `auto`; those
        // hosts are covered by the no-control mapping test, not this count.
        let rayon_threads = 8;
        let operations = [
            BlasOperation::Gwas,
            BlasOperation::PhenoAssoc,
            BlasOperation::Wgr,
            BlasOperation::PcaStreaming,
            BlasOperation::BackendDefault,
        ];

        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu",
            feature = "_mkl-linked"
        ))]
        {
            for operation in operations {
                assert_eq!(
                    backend::effective(BlasThreads::Auto, operation, rayon_threads),
                    BlasThreads::Count(1),
                    "{operation:?} auto must be one inner BLAS thread"
                );
            }
        }

        let auto = policy(BlasThreads::Auto, Source::Default);
        let gwas = effective_request(&auto, BlasOperation::Gwas, rayon_threads);
        let wgr = effective_request(&auto, BlasOperation::Wgr, rayon_threads);
        assert_eq!(
            gwas.value, wgr.value,
            "default auto must agree across WGR and GWAS"
        );
        assert!(
            decide_effective_policy(Some(&gwas), &wgr).is_ok(),
            "WGR then GWAS under default auto must not be a process conflict"
        );

        assert_eq!(
            backend::effective(BlasThreads::Count(3), BlasOperation::Gwas, rayon_threads,),
            BlasThreads::Count(3),
            "an explicit policy overrides the operation's auto preference"
        );
    }

    #[test]
    fn countable_auto_is_one_thread_for_every_blas_capable_operation() {
        // This mapping is what OpenBLAS applies when its thread controls are
        // visible. It must not keep WGR at half the Rayon budget: that value
        // conflicts with GWAS's serial request in one process.
        for operation in [
            BlasOperation::Gwas,
            BlasOperation::PhenoAssoc,
            BlasOperation::Wgr,
            BlasOperation::PcaStreaming,
            BlasOperation::BackendDefault,
        ] {
            assert_eq!(
                operation_count_preference(BlasThreads::Auto, operation, 8, true),
                BlasThreads::Count(1),
                "{operation:?}"
            );
        }
    }

    #[test]
    fn operation_auto_falls_back_to_backend_management_without_count_control() {
        // macOS before 15 and OpenBLAS without controls both pass `false`.
        // The resolved spelling must stay `auto`: `check` refuses every
        // `Count`, so mapping the default to `1` would fail preflight for
        // WGR, dense PCA, and GRM as well as GWAS.
        for operation in [
            BlasOperation::Gwas,
            BlasOperation::PhenoAssoc,
            BlasOperation::Wgr,
            BlasOperation::PcaStreaming,
            BlasOperation::BackendDefault,
        ] {
            assert_eq!(
                operation_count_preference(BlasThreads::Auto, operation, 8, false),
                BlasThreads::Auto,
                "{operation:?}"
            );
        }
        assert_eq!(
            operation_count_preference(BlasThreads::Auto, BlasOperation::NoBlas, 8, false),
            BlasThreads::Auto
        );
        assert_eq!(
            operation_count_preference(BlasThreads::Count(3), BlasOperation::Gwas, 8, false),
            BlasThreads::Count(3),
            "an explicit count remains explicit so backend validation can refuse it"
        );
    }

    #[test]
    fn a_non_blas_operation_does_not_apply_or_record_auto_policy() {
        configure_blas_policy_checked(
            &policy(BlasThreads::Auto, Source::Default),
            BlasOperation::NoBlas,
            8,
        )
        .expect("the backend-managed default is servable without application");

        assert_eq!(
            installed_blas_policy(),
            None,
            "a command that cannot call BLAS must not claim process policy"
        );
    }

    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    #[test]
    fn a_non_blas_operation_still_refuses_an_unservable_explicit_count() {
        let error = configure_blas_policy_checked(
            &policy(BlasThreads::Count(4), Source::Explicit),
            BlasOperation::NoBlas,
            8,
        )
        .expect_err("the linked backend cannot serve an explicit count of four");

        let message = error.to_string();
        assert!(message.contains('4'), "the request is named: {message}");
        assert!(
            message.contains("blas.threads"),
            "the policy field is named: {message}"
        );
        assert_eq!(
            installed_blas_policy(),
            None,
            "validation must not turn a non-BLAS command into the policy owner"
        );
    }

    #[test]
    fn default_auto_agrees_across_wgr_and_gwas() {
        let auto = policy(BlasThreads::Auto, Source::Default);
        let installed = effective_request(&auto, BlasOperation::Wgr, 8);
        let requested = effective_request(&auto, BlasOperation::Gwas, 8);
        assert_eq!(installed.value, requested.value);
        assert!(
            decide_effective_policy(Some(&installed), &requested).is_ok(),
            "the Python quickstart runs WGR and then GWAS under one default"
        );
    }

    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu",
        feature = "_mkl-linked"
    ))]
    #[test]
    fn the_sequential_mkl_backend_normalizes_auto_to_one() {
        assert_eq!(
            backend::effective(BlasThreads::Auto, BlasOperation::BackendDefault, 1),
            BlasThreads::Count(1)
        );
        assert_eq!(
            backend::effective(BlasThreads::Count(1), BlasOperation::BackendDefault, 1,),
            BlasThreads::Count(1)
        );
    }

    #[test]
    fn a_non_positive_count_is_refused_by_name_before_any_backend_call() {
        let error = configure_blas_policy_checked(
            &policy(BlasThreads::Count(0), Source::Explicit),
            BlasOperation::BackendDefault,
            1,
        )
        .expect_err("a zero count must be refused");
        let message = error.to_string();
        assert!(
            message.contains("positive") && message.contains("0"),
            "{message}"
        );
        assert!(
            message.contains("blas.threads"),
            "the field is named: {message}"
        );
        // The guard returns before the record is taken, so nothing was
        // recorded or applied.
        // (On this test binary no lifecycle test ran, so the record is
        // still empty; the lifecycle binary owns the applied cases.)
        assert_eq!(installed_blas_policy(), None);
    }

    #[test]
    fn the_unsupported_remedies_name_the_backend_and_the_supported_values() {
        let requested = policy(BlasThreads::Count(4), Source::Explicit);
        let error = BlasPolicyError::UnsupportedCount {
            backend: "Apple Accelerate",
            requested: requested.clone(),
            remedy: "set `blas.threads: 1` or `auto`",
        };
        let message = error.to_string();
        assert!(
            message.contains("Apple Accelerate") && message.contains("4") && message.contains("1"),
            "{message}"
        );
        assert!(
            message.contains("explicit"),
            "the refused request's source is named: {message}"
        );

        let error = BlasPolicyError::Unverifiable {
            backend: "Apple Accelerate",
            requested,
            remedy: "set `VECLIB_MAXIMUM_THREADS` before process start and restart",
        };
        let message = error.to_string();
        assert!(
            message.contains("VECLIB_MAXIMUM_THREADS") && message.contains("restart"),
            "{message}"
        );

        let error = BlasPolicyError::Verification {
            backend: "system OpenBLAS",
            requested: policy(BlasThreads::Count(100), Source::Explicit),
            observed: "10 threads".to_owned(),
        };
        let message = error.to_string();
        assert!(
            message.contains("100") && message.contains("10"),
            "requested vs measured: {message}"
        );
    }
}
