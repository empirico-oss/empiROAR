//! Compact per-backend BLAS thread-control regressions: exactly the
//! backend capabilities current production depends on.
//!
//! `crates/empiroar/src/blas.rs` is the one production application site
//! for BLAS thread policy (runners do not set per-command environment
//! variables): it resolves each backend's controls — at runtime
//! wherever a target's build may lack them — applies a policy only through
//! those controls, and verifies it only through the backend's own query
//! API, never through an environment write. This file pins those
//! dependencies as small executable regressions, one per backend:
//!
//! | Module | Target | Production dependency (`blas.rs`) | Pinned here |
//! |---|---|---|---|
//! | [`accelerate`] | macOS | runtime-resolved `BLASSetThreading`/`BLASGetThreading`; default `auto` and explicit `1` are both SINGLE, applied and verified; a nonzero setter code is a failure; the model is **thread-local**, so the owner broadcasts it to the pool's workers and re-applies it on fresh threads | both models' set/get round trip with the success return code, and thread-locality in both directions |
//! | [`mkl_sequential`] | `x86_64-unknown-linux-gnu` | `mkl_get_max_threads()` — the *only* MKL symbol production declares; the sequential layer pins the capability to one thread, which is the verification for both `auto` and an explicit `1` | the getter returns 1 |
//! | [`openblas_system`] | `aarch64-unknown-linux-gnu` | `dlsym`-resolved `openblas_get_num_threads`/`openblas_set_num_threads`; the setter is `void`, so the getter is the only verdict; the `Full`/`QueryOnly`/`Absent` trichotomy with its named remedies | a positive getter; the void-set/getter round trip when both controls export; the named outcomes for query-only and absent controls |
//!
//! The task-14 characterization that production does **not** depend on —
//! rejected-option return codes, environment precedence chains, late-write
//! and zero-set introspection, the MKL setter no-op tables and the
//! Fortran-thunk ABI hazard (an intentional-crash child), OpenBLAS
//! config/parallel introspection — has no executable probes here.
//! The owner's process-lifecycle behaviors (idempotence, conflicts, post-BLAS-use
//! application, cap clamps, the worker broadcast) are pinned by
//! `crates/empiroar/tests/blas_policy_lifecycle.rs`.
//!
//! Layout and honesty rules:
//!
//! - Each backend module is **one sequential test**: the OpenBLAS count is
//!   process-global state and the Accelerate model is thread-local state,
//!   and a test binary's `#[test]`s run on parallel threads, so one test
//!   per module is the isolation. Every test restores the state it
//!   touched.
//! - A capability the target's build may lack is a **named outcome the
//!   test prints and passes with** — never a link failure (the symbols
//!   are resolved at runtime precisely so a build without them still
//!   runs), and never a manufactured pass: production carries the
//!   matching named remedy branch, and the test output keeps the
//!   distinction between "tested" and "unavailable on this build"
//!   visible.

// Runtime-resolution helpers for the two backends whose controls are
// dlsym-resolved (Accelerate and system OpenBLAS). The MKL module mirrors
// production's direct extern instead, so the gate keeps this module out of
// the x86_64-linux build entirely.
#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "aarch64"),))]
mod probe {
    use std::ffi::c_void;

    // Declared by hand so this file adds no dependency; the dynamic linker
    // is present on every supported target (libSystem on macOS, glibc's
    // libc on Linux), so these resolve without any explicit link
    // attribute. Each declaration is gated to the backend module that
    // uses it, so no target compiles dead ones.
    pub mod dl {
        #[cfg(target_os = "macos")]
        use std::ffi::c_int;
        use std::ffi::{c_char, c_void};

        /// macOS: the Accelerate module opens the framework explicitly.
        #[cfg(target_os = "macos")]
        pub const RTLD_NOW: c_int = 0x2;
        /// glibc's `RTLD_DEFAULT`: search every object loaded into the
        /// process. Only the system-OpenBLAS module resolves through it
        /// (against the dynamically linked `-lopenblas`).
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        pub const RTLD_DEFAULT: *mut c_void = std::ptr::null_mut();

        #[cfg(target_os = "macos")]
        extern "C" {
            pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        }
        extern "C" {
            pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
    }

    /// dlsym a symbol into a typed function pointer, or `None` when absent.
    ///
    /// Absence is a *named* unsupported outcome at the call site, never a
    /// link failure: production blas.rs carries the matching named-remedy
    /// branch for every symbol a target build may lack (pre-macOS-15
    /// Accelerate; OpenBLAS builds without the runtime-control exports),
    /// and so does every probe that resolves dynamically.
    ///
    /// # Safety
    ///
    /// The caller must choose a function-pointer type matching the
    /// backend's documented signature for `name`.
    pub unsafe fn sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        let mut with_nul = name.to_vec();
        with_nul.push(0);
        // SAFETY: `handle` is a live dlopen handle or `RTLD_DEFAULT` from
        // the caller, and `with_nul` is a NUL-terminated symbol name.
        let found = unsafe { dl::dlsym(handle, with_nul.as_ptr().cast()) };
        if found.is_null() {
            return None;
        }
        // SAFETY: the caller chose `T` to match the documented signature.
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&found) })
    }
}

// -------------------------------------------------------------------------
// Apple Accelerate (all darwin targets)
// -------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod accelerate {
    use super::probe::*;
    use std::ffi::{c_int, c_uint};

    /// `BLAS_THREADING_MULTI_THREADED` — "Accelerate decides how many
    /// threads to use" (the model production maps `blas.threads: auto` to).
    const MULTI: c_uint = 0;
    /// `BLAS_THREADING_SINGLE_THREADED` (the model production maps an
    /// explicit `blas.threads: 1` to).
    const SINGLE: c_uint = 1;

    type SetThreading = unsafe extern "C" fn(threading: c_uint) -> c_int;
    type GetThreading = unsafe extern "C" fn() -> c_uint;

    /// The macOS 15+ model API, resolved at runtime exactly the way
    /// production resolves it: both symbols together (the setter is
    /// applied, the getter is the only verification path), and absence is
    /// the pre-macOS-15 branch, where production reports the
    /// `VECLIB_MAXIMUM_THREADS` pre-start remedy and applies nothing
    /// in-process.
    struct ModelApi {
        set: SetThreading,
        get: GetThreading,
    }

    /// Resolve the model API, or name the pre-macOS-15 gap.
    ///
    /// # Safety
    ///
    /// dlopen of the system Accelerate path; the framework is already
    /// loaded by this binary's own BLAS linkage, so the handle is the
    /// process-wide instance either way.
    unsafe fn resolve() -> Result<ModelApi, String> {
        // SAFETY: as the doc comment states.
        let handle = unsafe {
            dl::dlopen(
                c"/System/Library/Frameworks/Accelerate.framework/Accelerate"
                    .as_ptr()
                    .cast(),
                dl::RTLD_NOW,
            )
        };
        if handle.is_null() {
            return Err("Accelerate framework did not load".to_string());
        }
        // SAFETY: the handle comes from the dlopen above.
        let (set, get) = unsafe {
            (
                sym::<SetThreading>(handle, b"BLASSetThreading"),
                sym::<GetThreading>(handle, b"BLASGetThreading"),
            )
        };
        match (set, get) {
            (Some(set), Some(get)) => Ok(ModelApi { set, get }),
            _ => Err("macOS < 15: BLASSetThreading/BLASGetThreading are absent; \
                 the only control is VECLIB_MAXIMUM_THREADS before process \
                 start, and no in-process query can verify it"
                .to_string()),
        }
    }

    /// The capabilities production's Accelerate owner depends on: the
    /// supported-model set/get round trip with its success return code
    /// (the owner fails on any nonzero code and on a getter disagreement),
    /// and the thread-locality that makes the owner broadcast the model
    /// to every BLAS-calling thread and re-apply it on fresh ones.
    #[test]
    fn supported_models_round_trip_and_thread_locality() {
        // The macOS < 15 branch: nothing is queryable, so the honest
        // outcome is the named gap printed below — production's pre-start
        // remedy, never a manufactured "verified" here.
        let api = match unsafe { resolve() } {
            Ok(api) => api,
            Err(reason) => {
                eprintln!("accelerate probe: {reason}");
                return;
            }
        };

        // 1. A fresh thread's library default is MULTI. Production maps
        //    `auto` to SINGLE and must set that model itself; this probe
        //    only pins the library default and the set/get round trip.
        // SAFETY: the resolved getter, a pure per-thread query.
        unsafe { assert_eq!((api.get)(), MULTI) };

        // 2. The explicit-`1` application: the setter reports success
        //    (production fails on any nonzero return code) and the
        //    getter — the only verification path — confirms the model.
        // SAFETY: the resolved macOS 15+ model API with the documented
        // signature, thread-local by design.
        assert_eq!(unsafe { (api.set)(SINGLE) }, 0);
        // SAFETY: as above.
        unsafe { assert_eq!((api.get)(), SINGLE) };

        // 3. Thread-locality, direction one: a thread that did not apply
        //    the policy still sees the default model — a set on this
        //    thread is invisible there. This is why production applies
        //    the policy on every thread that calls BLAS.
        let fresh_default = std::thread::spawn({
            let get = api.get;
            // SAFETY: the same resolved getter, queried on its own thread.
            move || unsafe { get() }
        })
        .join()
        .expect("probe thread joins");
        assert_eq!(fresh_default, MULTI);

        // 4. Restore the library default this test started from. Production
        //    `auto` is SINGLE, not this MULTI model.
        // SAFETY: as step 2.
        assert_eq!(unsafe { (api.set)(MULTI) }, 0);
        // SAFETY: as above.
        unsafe { assert_eq!((api.get)(), MULTI) };

        // 5. Thread-locality, direction two: a set on another thread does
        //    not reach this one — the reason production's fresh-thread
        //    reapplication entry point exists.
        std::thread::spawn({
            let set = api.set;
            let get = api.get;
            move || {
                // SAFETY: the resolved model API, applied and queried on this thread.
                assert_eq!(unsafe { set(SINGLE) }, 0);
                assert_eq!(unsafe { get() }, SINGLE);
            }
        })
        .join()
        .expect("probe thread joins");
        // SAFETY: as step 1.
        unsafe { assert_eq!((api.get)(), MULTI) };
    }
}

// -------------------------------------------------------------------------
// Intel MKL, static sequential layer (x86_64-unknown-linux-gnu)
// -------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod mkl_sequential {
    use std::ffi::c_int;

    // The direct extern mirrors production exactly: `mkl_get_max_threads`
    // is the one MKL symbol blas.rs declares (nm-verified in
    // `libmkl_intel_lp64.a`, the interface layer every x86_64-linux build
    // of this workspace links), and a dlsym lookup could not find a
    // statically linked symbol anyway. No setter, dynamic-mode query, or
    // Fortran-thunk declaration exists here because production declares
    // none — on this layer the setters are measured no-ops and the
    // lowercase ones are the documented ABI hazard.
    // This standalone test does not reference a workspace rlib, so Cargo
    // propagates MKL's search path but not its native library link flags.
    // Link all three sequential-layer archives to keep the probe self-contained.
    #[link(name = "mkl_intel_lp64", kind = "static")]
    #[link(name = "mkl_sequential", kind = "static")]
    #[link(name = "mkl_core", kind = "static")]
    extern "C" {
        fn mkl_get_max_threads() -> c_int;
    }

    /// The one fact production's sequential-MKL owner asserts: the linked
    /// layer has no threading layer at all, so the capability is pinned
    /// to one thread — the verification for both `auto` (normalized to 1)
    /// and an explicit `blas.threads: 1`.
    #[test]
    fn mkl_get_max_threads_pins_the_capability_to_one_thread() {
        // SAFETY: a pure query with no side effects on this layer.
        assert_eq!(unsafe { mkl_get_max_threads() }, 1);
    }
}

// -------------------------------------------------------------------------
// System OpenBLAS (aarch64-unknown-linux-gnu)
// -------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod openblas_system {
    use super::probe::*;
    use std::ffi::c_int;

    type GetNumThreads = unsafe extern "C" fn() -> c_int;
    // The 0.3.x setter is `void`: reading a return "status" from it yields
    // garbage, so — exactly as in production — it is called for its side
    // effect and the getter is the only verdict.
    type SetNumThreads = unsafe extern "C" fn(c_int);

    /// The runtime controls production resolves, with its trichotomy: both
    /// controls (an SMP build), query only (no runtime setter — a count
    /// can still be verified when pre-start env already set it), or none
    /// (nothing can be applied or verified in-process; `auto` stays the
    /// backend's inherent default).
    enum Controls {
        Full {
            get: GetNumThreads,
            set: SetNumThreads,
        },
        QueryOnly {
            get: GetNumThreads,
        },
        Absent,
    }

    /// Resolve the runtime controls exactly the way production does:
    /// `dlsym`/`RTLD_DEFAULT` against the loaded `-lopenblas`, on the two
    /// control symbols alone. A build without the exports (for example
    /// static linkage, where the static symbols are not dlsym-visible)
    /// surfaces as `Absent` — a named outcome, never a link failure and
    /// never an assumption that a shared system OpenBLAS exists.
    ///
    /// # Safety
    ///
    /// The function-pointer types match OpenBLAS's documented SMP-control
    /// signatures.
    unsafe fn resolve() -> Controls {
        // SAFETY: as the doc comment states; the symbols come from the
        // already-loaded system OpenBLAS.
        let (get, set) = unsafe {
            (
                sym::<GetNumThreads>(dl::RTLD_DEFAULT, b"openblas_get_num_threads"),
                sym::<SetNumThreads>(dl::RTLD_DEFAULT, b"openblas_set_num_threads"),
            )
        };
        match (get, set) {
            (Some(get), Some(set)) => Controls::Full { get, set },
            (Some(get), None) => Controls::QueryOnly { get },
            (None, _) => Controls::Absent,
        }
    }

    /// The capabilities production's OpenBLAS owner depends on: a positive
    /// getter (its `auto` verification), the void-setter/getter round trip
    /// for a count (its count application), and the named outcomes for
    /// the builds whose controls are missing.
    #[test]
    fn positive_getter_and_void_setter_round_trip_when_exported() {
        match unsafe { resolve() } {
            Controls::Full { get, set } => {
                // `auto` on a queryable build: the backend-managed default
                // is queryable and sane — production verifies exactly "at
                // least one" and claims no number.
                // SAFETY: the resolved getter.
                let default = unsafe { get() };
                assert!(default >= 1, "default thread count {default}");

                // A count application: the setter for its side effect only,
                // the getter as the verdict. `1` is a production path
                // (GWAS/pair-parallel-pheno/streaming-PCA `auto` resolves
                // to it) and the one count guaranteed within any backend
                // cap, so it cannot be silently clamped away.
                // SAFETY: the resolved SMP controls.
                unsafe { set(1) };
                // SAFETY: as above.
                assert_eq!(unsafe { get() }, 1);

                // Restore the backend-managed default this test started
                // from — the count is process-global state.
                // SAFETY: as above.
                unsafe { set(default) };
                // SAFETY: as above.
                assert_eq!(unsafe { get() }, default);
            }
            Controls::QueryOnly { get } => {
                // The named branch production reports for a build without
                // the runtime setter: the count is still queryable (a
                // pre-start value is verifiable), but changing it requires
                // the pre-start env and a restart.
                eprintln!(
                    "openblas probe: build exports openblas_get_num_threads \
                     but no openblas_set_num_threads; the count is queryable \
                     but runtime control is unavailable — pre-start \
                     OPENBLAS_NUM_THREADS (restart) is the only remedy"
                );
                // SAFETY: the resolved getter — the `auto` verification.
                assert!(unsafe { get() } >= 1);
            }
            Controls::Absent => {
                // The named branch production carries for controls that
                // are not dlsym-visible at all (a static or stripped
                // build): nothing can be applied or verified in-process,
                // and `auto` remains the backend's inherent default with
                // nothing numeric claimed for it. The honest outcome is
                // the printed gap, not a manufactured pass.
                eprintln!(
                    "openblas probe: no runtime controls are dlsym-visible \
                     (the library may be static or omit the exports); \
                     production reports the pre-start OPENBLAS_NUM_THREADS \
                     remedy and claims nothing in-process"
                );
            }
        }
    }
}
