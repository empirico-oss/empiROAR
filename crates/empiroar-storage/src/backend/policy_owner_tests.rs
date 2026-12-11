//! Tests for the accepted-policy owner.
//!
//! Moved with the owner so the parent module stays a move, not new logic.

use super::{
    accept_policy_into, accepted_storage_policy, configure_storage_policy, decide_storage_policy,
    ensure_runtime_built_via, inject_runtime_into, runtime_state_of, storage_runtime,
    StoragePolicyDecision, StorageRuntimeError, StorageRuntimeState, StorageWorkers,
    StorageWorkersSource,
};
use once_cell::sync::OnceCell;
use std::io;
use std::sync::Mutex;
use tokio::runtime::Runtime;

// -----------------------------------------------------------------
// The accepted-policy storage owner. The decision, acceptance,
// acquisition, and injection cores are pinned here against
// owner-internal state — a local record, a local runtime cell, and an
// injected build closure — so build-failure retry, sizing, and
// single-construction semantics are testable without racing this
// module's other tests (which share the one process-global runtime).
// The process-global lifecycle lives in the dedicated fresh-process
// binaries tests/storage_runtime_lifecycle.rs,
// tests/storage_helper_budget.rs, and
// tests/storage_owner_composition_root.rs — the same isolation rule
// the thread-budget suites apply.
// -----------------------------------------------------------------

fn call_site(count: u32) -> StorageWorkers {
    StorageWorkers {
        workers: count,
        source: StorageWorkersSource::CallSite,
    }
}

fn settings_policy(count: u32, source: empiroar_settings::Source) -> StorageWorkers {
    StorageWorkers::from_settings(&empiroar_settings::Sourced::new(count, source))
}

/// A tiny real runtime for the owner-state replica tests: one worker is
/// the smallest legal build. Build *failure* is exercised by injecting
/// a failing closure through the owner-internal construction seam —
/// never by requesting an oversized runtime.
fn replica_runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("owner-replica-runtime")
        .enable_all()
        .build()
        .expect("build a one-worker replica runtime")
}

#[test]
fn an_empty_record_must_accept_the_policy() {
    let requested = settings_policy(4, empiroar_settings::Source::Explicit);
    assert!(matches!(
        decide_storage_policy(None, &requested).unwrap(),
        StoragePolicyDecision::NotAccepted
    ));
}

/// The idempotence rule: an equal effective count from *any* source
/// satisfies the request — including the test call-site label, which
/// must not be treated as a different policy just because its
/// provenance differs.
#[test]
fn an_equal_count_from_any_source_is_satisfied() {
    let requested = settings_policy(4, empiroar_settings::Source::Explicit);
    for accepted in [
        settings_policy(4, empiroar_settings::Source::Explicit),
        settings_policy(
            4,
            empiroar_settings::Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            },
        ),
        settings_policy(4, empiroar_settings::Source::Derived),
        call_site(4),
    ] {
        assert!(
            matches!(
                decide_storage_policy(Some(&accepted), &requested).unwrap(),
                StoragePolicyDecision::Satisfied
            ),
            "an equal count from {} must satisfy the request",
            accepted.source
        );
    }
}

/// A differing count is a conflict carrying both counts and both
/// source labels, so the caller can name the accepted tier and the
/// refused tier.
#[test]
fn a_differing_count_conflicts_with_both_counts_and_both_sources() {
    let accepted = settings_policy(
        3,
        empiroar_settings::Source::Yaml {
            path: Some(std::path::PathBuf::from("/selected/settings.yaml")),
            key: "runtime.storage_workers",
        },
    );
    let requested = settings_policy(
        8,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    let error = decide_storage_policy(Some(&accepted), &requested).unwrap_err();
    let StorageRuntimeError::Conflict {
        accepted: err_accepted,
        requested: err_requested,
    } = &error
    else {
        panic!("expected a conflict, got {error:?}");
    };
    assert_eq!(err_accepted.workers, 3);
    assert_eq!(err_requested.workers, 8);
    let message = error.to_string();
    assert!(
        message.contains("3") && message.contains("8"),
        "both counts: {message}"
    );
    assert!(
        message.contains("yaml(/selected/settings.yaml, runtime.storage_workers)"),
        "the accepted source label: {message}"
    );
    assert!(
        message.contains("env(EMPIROAR_STORAGE_WORKERS)"),
        "the requested source label: {message}"
    );
    assert!(
        message.contains("storage runtime") && message.contains("runtime.storage_workers"),
        "the resource is named: {message}"
    );
}

/// The acceptance core: the first acceptance records count and
/// provenance, an equal count from another source is idempotent (the
/// FIRST provenance is retained), a differing count conflicts, and a
/// zero count is refused — all without touching a runtime.
#[test]
fn acceptance_records_count_and_provenance_and_keeps_the_first() {
    let mut record: Option<StorageWorkers> = None;
    let first = settings_policy(4, empiroar_settings::Source::Explicit);
    accept_policy_into(&mut record, &first).expect("the first acceptance records");
    assert_eq!(record.as_ref(), Some(&first));

    let equal_other_tier = settings_policy(
        4,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    accept_policy_into(&mut record, &equal_other_tier)
        .expect("an equal count from another source is idempotent");
    assert_eq!(
        record.as_ref(),
        Some(&first),
        "an idempotent acceptance keeps the first provenance"
    );

    let differing = settings_policy(
        8,
        empiroar_settings::Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    );
    let error =
        accept_policy_into(&mut record, &differing).expect_err("a differing count conflicts");
    assert!(
        matches!(error, StorageRuntimeError::Conflict { .. }),
        "got {error:?}"
    );
    assert_eq!(record.as_ref(), Some(&first), "the refusal changed nothing");

    let error = accept_policy_into(
        &mut record,
        &settings_policy(0, empiroar_settings::Source::Explicit),
    )
    .expect_err("a zero count is refused by name");
    assert!(matches!(error, StorageRuntimeError::Invalid { .. }));
    assert_eq!(record.as_ref(), Some(&first), "the refusal changed nothing");
}

/// First acceptance under a genuine conflicting race from `None`,
/// against a fresh owner-internal record (the process-global owner has
/// no reset, by contract, and this binary already shares it). Two
/// threads with differing counts race the acceptance core through the
/// same lock discipline `configure_storage_policy` applies: exactly one
/// policy is recorded with its own provenance, the loser refuses with
/// the conflict naming both counts and both sources, and the winner's
/// count from another source then stays idempotent with the first
/// provenance retained.
#[test]
fn a_conflicting_race_from_unconfigured_accepts_exactly_one_policy() {
    let low = settings_policy(
        2,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    let high = settings_policy(
        3,
        empiroar_settings::Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    );

    // The owner-internal twin of the global record: fresh (`None`) and
    // raced under a lock, so first acceptance is decided by the
    // mutex — the invariant the production owner rests on.
    let record: Mutex<Option<StorageWorkers>> = Mutex::new(None);
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));

    let (low_result, high_result) = std::thread::scope(|scope| {
        let record = &record;
        let barrier = &barrier;
        let low = low.clone();
        let high = high.clone();
        let low_join = scope.spawn(move || {
            barrier.wait();
            let mut guard = record
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            accept_policy_into(&mut guard, &low)
        });
        let high_join = scope.spawn(move || {
            barrier.wait();
            let mut guard = record
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            accept_policy_into(&mut guard, &high)
        });
        (
            low_join.join().expect("the low-count racer must not panic"),
            high_join
                .join()
                .expect("the high-count racer must not panic"),
        )
    });

    // Exactly one racer recorded its policy; which one is decided by
    // the race, so every assertion below holds for either winner.
    let (winner, loser, loser_message) = match (low_result, high_result) {
        (Ok(()), Err(error)) => (low, high, error.to_string()),
        (Err(error), Ok(())) => (high, low, error.to_string()),
        (Ok(()), Ok(())) => panic!("both conflicting counts were accepted"),
        (Err(error), Err(_)) => panic!("neither conflicting count was accepted: {error}"),
    };

    let accepted = record
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert_eq!(
        accepted,
        Some(winner.clone()),
        "the empty record accepted exactly the winner's policy, with its provenance"
    );

    assert!(
        loser_message.contains("storage runtime conflict"),
        "the loser's refusal is the named conflict: {loser_message}"
    );
    assert!(
        loser_message.contains("2") && loser_message.contains("3"),
        "both counts are named: {loser_message}"
    );
    assert!(
        loser_message.contains("env(EMPIROAR_STORAGE_WORKERS)")
            && loser_message.contains("yaml(runtime.storage_workers)"),
        "both provenance labels are named: {loser_message}"
    );

    // The winner's count from another source is idempotent, and the
    // first provenance is retained.
    let equal_other_tier = settings_policy(winner.workers, empiroar_settings::Source::Explicit);
    {
        let mut guard = record
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        accept_policy_into(&mut guard, &equal_other_tier)
            .expect("the winner's count from another source is idempotent");
        assert_eq!(
            guard.clone(),
            Some(winner.clone()),
            "the idempotent request kept the winner's first provenance"
        );
    }

    // The loser stays refused after the race, without changing the
    // record.
    {
        let mut guard = record
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let error = accept_policy_into(&mut guard, &loser)
            .expect_err("the loser's count stays refused after the race");
        assert!(
            matches!(error, StorageRuntimeError::Conflict { .. }),
            "got {error:?}"
        );
        assert_eq!(
            guard.clone(),
            Some(winner),
            "the second refusal changed nothing"
        );
    }
}

/// The direct-I/O refusal: remote object-store work without an
/// accepted policy must name the composition-root remedy — never an
/// implicit default runtime — so a caller can tell missing setup from
/// a network failure.
#[test]
fn the_policy_not_accepted_diagnosis_names_the_composition_root_remedy() {
    let message = StorageRuntimeError::PolicyNotAccepted.to_string();
    assert!(message.contains("storage policy not accepted"), "{message}");
    assert!(
        message.contains("configure_storage_policy"),
        "the remedy names the acceptance API: {message}"
    );
    assert!(
        message.contains("composition root"),
        "the remedy names where acceptance belongs: {message}"
    );
    assert!(
        message.contains("refusing to construct an implicit"),
        "the removed silent fallback is refused by name: {message}"
    );
}

/// The entry-point acceptance validates the same way: a zero count is
/// a named error, never a count tokio would reinterpret as "your own
/// default".
#[test]
fn a_non_positive_policy_is_refused_by_name() {
    let error = configure_storage_policy(&call_site(0)).expect_err("zero workers must be refused");
    assert!(matches!(error, StorageRuntimeError::Invalid { .. }));
    assert!(error.to_string().contains("positive"), "{}", error);
    assert!(error.to_string().contains("0"), "{}", error);
}

#[test]
fn an_overflowing_call_site_count_is_refused_by_name() {
    let error = StorageWorkers::from_call_site(usize::MAX)
        .expect_err("an overflowing count must be refused");
    let message = error.to_string();
    assert!(message.contains("positive"), "{message}");
    assert!(
        message.contains(usize::MAX.to_string().as_str()),
        "{message}"
    );
}

/// The settings-sourced request carries the resolved count and its
/// settings provenance verbatim, so a conflict reports the tier that
/// accepted and the tier that was refused.
#[test]
fn from_settings_carries_the_resolved_policy_and_its_settings_source() {
    let policy = settings_policy(
        7,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    assert_eq!(policy.workers, 7);
    assert_eq!(
        policy.source,
        StorageWorkersSource::Settings(empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS"
        })
    );
}

/// A test/benchmark request is labeled as what it is — never a settings
/// tier — so diagnostics cannot misattribute it to user configuration.
#[test]
fn a_test_call_site_request_is_labeled_as_such() {
    let policy = StorageWorkers::from_call_site(4).expect("a positive count maps to a request");
    assert_eq!(policy.workers, 4);
    assert_eq!(policy.source, StorageWorkersSource::CallSite);
    let message = policy.source.to_string();
    assert!(message.contains("test or benchmark"), "got {message}");
    // The settings label renders as its settings source, unchanged.
    assert_eq!(
        settings_policy(7, empiroar_settings::Source::Explicit)
            .source
            .to_string(),
        "explicit"
    );
}

// -----------------------------------------------------------------
// Acquisition core over owner-internal state (the construction seam):
// a failing build is injected through the closure, so build-failure
// retry semantics are tested without an oversized runtime and without
// touching the process-global cell this module's other tests share.
// -----------------------------------------------------------------

/// Without an accepted policy, acquisition refuses with the named
/// error and never invokes the builder.
#[test]
fn acquisition_without_an_accepted_policy_is_refused_by_name() {
    let record: Option<StorageWorkers> = None;
    let cell: OnceCell<Runtime> = OnceCell::new();
    let error = ensure_runtime_built_via(&record, &cell, |_| {
        panic!("no builder may run without an accepted policy")
    })
    .expect_err("unconfigured acquisition must fail");
    assert!(
        matches!(error, StorageRuntimeError::PolicyNotAccepted),
        "got {error:?}"
    );
    assert!(cell.get().is_none(), "nothing was constructed");
}

/// A failed build retains the accepted policy, leaves the runtime
/// unset, and reports the build error with the policy's count and
/// source — and a later acquisition safely retries the build.
#[test]
fn a_failed_build_retains_the_policy_and_leaves_the_runtime_retryable() {
    let policy = settings_policy(
        3,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    let record: Option<StorageWorkers> = Some(policy.clone());
    let cell: OnceCell<Runtime> = OnceCell::new();

    let error = ensure_runtime_built_via(&record, &cell, |workers| {
        assert_eq!(workers, 3, "the build is sized by the accepted policy");
        Err(io::Error::other("simulated build failure"))
    })
    .expect_err("the failing build must surface");
    match &error {
        StorageRuntimeError::Build {
            workers,
            source,
            error: cause,
        } => {
            assert_eq!(*workers, 3);
            assert_eq!(*source, policy.source);
            assert!(
                cause.to_string().contains("simulated build failure"),
                "the tokio build failure is carried: {cause}"
            );
        }
        other => panic!("expected a build error, got {other:?}"),
    }
    let message = error.to_string();
    assert!(
        message.contains("3") && message.contains("env(EMPIROAR_STORAGE_WORKERS)"),
        "the accepted policy's count and source are named: {message}"
    );
    assert_eq!(
        record.as_ref(),
        Some(&policy),
        "the failed build retained the accepted policy"
    );
    assert!(cell.get().is_none(), "the failed build left no runtime");

    // The retry is safe: the same owner state builds and publishes on
    // the later acquisition, sized by the unchanged accepted policy.
    ensure_runtime_built_via(&record, &cell, |workers| {
        assert_eq!(workers, 3, "the retry is sized by the accepted policy");
        Ok(replica_runtime())
    })
    .expect("the retry builds the runtime");
    assert!(cell.get().is_some(), "the retry published the runtime");
    assert_eq!(
        record.as_ref(),
        Some(&policy),
        "the successful retry kept the accepted policy"
    );
}

/// Once a runtime exists, acquisition hands it out without invoking
/// the builder again — the build-once invariant.
#[test]
fn an_already_built_runtime_is_handed_out_without_rebuilding() {
    let record: Option<StorageWorkers> = Some(call_site(2));
    let cell: OnceCell<Runtime> = OnceCell::new();
    cell.set(replica_runtime()).expect("seed the replica cell");
    let existing = cell.get().expect("the seeded runtime");

    let handed_back = ensure_runtime_built_via(&record, &cell, |_| {
        panic!("an existing runtime must be handed out, not rebuilt")
    })
    .expect("an existing runtime satisfies acquisition");
    assert!(
        std::ptr::eq(handed_back, existing),
        "the existing runtime is handed out"
    );
}

// -----------------------------------------------------------------
// Injection core over owner-internal state: the same policy checks,
// with the injected runtime distinct from an accepted-only policy.
// -----------------------------------------------------------------

/// From unconfigured, injection records the claimed policy together
/// with the runtime.
#[test]
fn injection_from_unconfigured_records_the_policy_with_the_runtime() {
    let mut record: Option<StorageWorkers> = None;
    let cell: OnceCell<Runtime> = OnceCell::new();
    let claimed = settings_policy(
        2,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    inject_runtime_into(&mut record, &cell, replica_runtime(), &claimed)
        .expect("injection from unconfigured records and installs");
    assert_eq!(record.as_ref(), Some(&claimed));
    assert!(cell.get().is_some());
}

/// Into an accepted-only policy, an equal claim installs the injected
/// runtime while the FIRST provenance is retained.
#[test]
fn injection_into_accepted_only_sets_the_runtime_and_keeps_provenance() {
    let first = settings_policy(2, empiroar_settings::Source::Explicit);
    let mut record: Option<StorageWorkers> = Some(first.clone());
    let cell: OnceCell<Runtime> = OnceCell::new();
    let equal_other_tier = settings_policy(
        2,
        empiroar_settings::Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    );
    inject_runtime_into(&mut record, &cell, replica_runtime(), &equal_other_tier)
        .expect("an equal claim installs the injected runtime");
    assert_eq!(
        record.as_ref(),
        Some(&first),
        "the injected claim did not replace the first provenance"
    );
    assert!(cell.get().is_some());
}

/// Into a built runtime, an equal claim is idempotent: the passed
/// runtime is dropped unused and the existing one stays.
#[test]
fn injection_into_a_built_runtime_is_idempotent() {
    let mut record: Option<StorageWorkers> = Some(call_site(2));
    let cell: OnceCell<Runtime> = OnceCell::new();
    cell.set(replica_runtime()).expect("seed the replica cell");
    let existing = cell.get().expect("the seeded runtime");

    inject_runtime_into(&mut record, &cell, replica_runtime(), &call_site(2))
        .expect("an equal claim against a built runtime is idempotent");
    assert!(
        std::ptr::eq(cell.get().expect("the runtime cell"), existing),
        "the injected-equal runtime did not replace the built one"
    );
}

/// A differing claim conflicts and a zero count is refused — neither
/// changes the record or the runtime.
#[test]
fn a_differing_or_invalid_injection_conflicts_without_changing_state() {
    let first = settings_policy(2, empiroar_settings::Source::Explicit);
    let mut record: Option<StorageWorkers> = Some(first.clone());
    let cell: OnceCell<Runtime> = OnceCell::new();

    let error = inject_runtime_into(
        &mut record,
        &cell,
        replica_runtime(),
        &settings_policy(8, empiroar_settings::Source::Derived),
    )
    .expect_err("a differing claim conflicts");
    assert!(matches!(error, StorageRuntimeError::Conflict { .. }));
    assert_eq!(record.as_ref(), Some(&first));
    assert!(
        cell.get().is_none(),
        "the differing claim installed nothing"
    );

    let error = inject_runtime_into(&mut record, &cell, replica_runtime(), &call_site(0))
        .expect_err("a zero count is refused");
    assert!(matches!(error, StorageRuntimeError::Invalid { .. }));
    assert_eq!(record.as_ref(), Some(&first));
    assert!(cell.get().is_none());
}

// -----------------------------------------------------------------
// The owner-state mapping: accepted policy and runtime existence are
// two distinct facts, never conflated.
// -----------------------------------------------------------------

#[test]
fn the_owner_state_distinguishes_accepted_policy_from_built_runtime() {
    let policy = call_site(2);
    assert_eq!(
        runtime_state_of(&None, &OnceCell::new()),
        StorageRuntimeState::Unconfigured
    );
    assert_eq!(
        runtime_state_of(&Some(policy.clone()), &OnceCell::new()),
        StorageRuntimeState::AcceptedOnly(policy.clone()),
        "an accepted-only policy is not an initialized runtime"
    );
    let built: OnceCell<Runtime> = OnceCell::new();
    built.set(replica_runtime()).expect("seed the replica cell");
    assert_eq!(
        runtime_state_of(&Some(policy.clone()), &built),
        StorageRuntimeState::RuntimeAvailable(policy)
    );
}

// -----------------------------------------------------------------
// Concurrency through the real process-global owner. All in-crate
// tests share the count-2 discipline, so a pre-accepted equal policy
// makes the threads' outcomes deterministic whatever order they
// arrive in: every equal acceptance is satisfied, every conflicting
// one fails by name, and every acquisition hands out the same,
// single-constructed runtime.
// -----------------------------------------------------------------

#[test]
fn concurrent_acceptance_and_acquisition_build_once_and_name_conflicts() {
    // The shared in-crate policy, accepted first.
    configure_storage_policy(&call_site(2)).expect("accept the shared test policy");
    let expected = call_site(2);

    const EQUAL_THREADS: usize = 4;
    const CONFLICT_THREADS: usize = 4;
    const ACQUIRE_THREADS: usize = 5;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(
        EQUAL_THREADS + CONFLICT_THREADS + ACQUIRE_THREADS,
    ));
    let equal = settings_policy(2, empiroar_settings::Source::Derived);
    let conflicting = settings_policy(3, empiroar_settings::Source::Explicit);

    let (equal_results, conflict_results, runtime_results) = std::thread::scope(|scope| {
        let mut equal_joins = Vec::new();
        for _ in 0..EQUAL_THREADS {
            let equal = equal.clone();
            let barrier = std::sync::Arc::clone(&barrier);
            equal_joins.push(scope.spawn(move || {
                barrier.wait();
                configure_storage_policy(&equal)
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            }));
        }
        let mut conflict_joins = Vec::new();
        for _ in 0..CONFLICT_THREADS {
            let conflicting = conflicting.clone();
            let barrier = std::sync::Arc::clone(&barrier);
            conflict_joins.push(scope.spawn(move || {
                barrier.wait();
                // A conflicting acceptance must FAIL by name.
                let error = configure_storage_policy(&conflicting)
                    .err()
                    .expect("a conflicting acceptance must fail");
                error.to_string()
            }));
        }
        let mut acquire_joins = Vec::new();
        for _ in 0..ACQUIRE_THREADS {
            let barrier = std::sync::Arc::clone(&barrier);
            acquire_joins.push(scope.spawn(move || {
                barrier.wait();
                storage_runtime()
                    // The pointer is flattened to an address so the
                    // result is `Send` out of the scoped thread.
                    .map(|runtime| runtime as *const Runtime as usize)
                    .map_err(|error| error.to_string())
            }));
        }

        let equal_results: Vec<_> = equal_joins
            .into_iter()
            .map(|join| join.join().expect("no panic"))
            .collect();
        let conflict_results: Vec<String> = conflict_joins
            .into_iter()
            .map(|join| join.join().expect("no panic"))
            .collect();
        let runtime_results: Vec<_> = acquire_joins
            .into_iter()
            .map(|join| join.join().expect("no panic"))
            .collect();
        (equal_results, conflict_results, runtime_results)
    });

    for (index, result) in equal_results.into_iter().enumerate() {
        result.unwrap_or_else(|message| panic!("equal acceptance {index} failed: {message}"));
    }
    for (index, message) in conflict_results.into_iter().enumerate() {
        assert!(
            message.contains("storage runtime conflict"),
            "conflicting acceptance {index} failed without the named conflict: {message}"
        );
        assert!(
            message.contains("2") && message.contains("3"),
            "both counts are named: {message}"
        );
    }
    let pointers: Vec<usize> = runtime_results
        .into_iter()
        .enumerate()
        .map(|(index, result)| {
            result.unwrap_or_else(|message| panic!("acquisition {index} failed: {message}"))
        })
        .collect();
    assert!(
        pointers.iter().all(|pointer| *pointer == pointers[0]),
        "every concurrent acquisition handed out the same runtime"
    );

    assert_eq!(
        accepted_storage_policy(),
        Some(expected),
        "the concurrent requests kept the first provenance"
    );
    assert_eq!(
        storage_runtime().expect("re-acquire") as *const Runtime as usize,
        pointers[0],
        "acquisition stays single-construction stable"
    );
}
