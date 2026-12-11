//! Process storage policy and the shared Tokio runtime it sizes.
//!
//! The accepted-policy record and the runtime cell are process-global.
//! Acceptance never builds the runtime; the first remote acquisition does.

use log::{debug, info};
use once_cell::sync::OnceCell;
use std::error::Error;
use std::fmt;
use std::io;
use std::sync::{Mutex, MutexGuard};
use tokio::runtime::Runtime;

/// Shared tokio runtime for all storage backend remote object-store operations.
///
/// Built lazily from the **accepted policy** the first time a remote
/// (`gs://`, `s3://`) operation acquires it — never at policy acceptance.
/// Local-FS-only runs never trigger construction, so they pay zero thread
/// overhead — the laziness the entry-point contract pins.
///
/// Tokio worker threads cap how many concurrent CPU-bound tasks the runtime
/// can drive (TLS handshake, response parsing, etc.). For network-bound GCS
/// PUT/GET futures the per-future CPU cost is small, so a few workers can
/// drive many concurrent in-flight requests; sizing the pool to the
/// accepted storage policy keeps the runtime from becoming the bottleneck
/// under parallel compaction.
static STORAGE_RUNTIME: OnceCell<Runtime> = OnceCell::new();

/// The storage policy this process accepted: the effective worker count
/// plus its provenance, recorded by [`configure_storage_policy`] at a
/// composition root, **independent of whether the shared runtime has been
/// built**.
///
/// The synchronized value+source record of the checked owner: the first
/// acceptance writes it, and every later request — a repeated
/// `configure`, an injection claim, or the entry-point preflight — is
/// compared against it under the same lock. Equal counts from any source
/// are idempotent; a differing count is a typed conflict carrying both
/// counts and both source labels. `None` means this process has accepted
/// no storage policy; nothing may read this as permission to construct a
/// runtime with a made-up size.
static ACCEPTED_STORAGE_POLICY: Mutex<Option<StorageWorkers>> = Mutex::new(None);

/// Lock the accepted-policy record, recovering from poisoning.
///
/// A panic while holding the lock can only leave the previous record intact
/// (the write is a plain assignment), so the poisoned guard is recovered
/// rather than propagated — the same discipline the process-logging and
/// Rayon-budget owners use.
fn lock_accepted_policy() -> MutexGuard<'static, Option<StorageWorkers>> {
    ACCEPTED_STORAGE_POLICY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Safe provenance label for a storage-runtime worker-budget request.
///
/// A "safe" label names where a budget came from without exposing anything
/// beyond what a user already chose to put on the command line, the
/// environment, or the selected settings file. The settings crate owns the
/// vocabulary for settings-sourced values; this enum is the storage owner's
/// extension of it, with a distinct label for the bare counts test helpers
/// and benchmarks forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageWorkersSource {
    /// The resolved `runtime.storage_workers` process-settings budget. The
    /// payload is the settings source that supplied the effective count
    /// (`explicit`, `env(...)`, `yaml(...)`, `default`, or `derived`), so a
    /// conflict reports exactly which tier accepted and which tier was
    /// refused.
    Settings(empiroar_settings::Source),
    /// A test or benchmark helper forwarding a bare worker count. Production
    /// composition roots use [`StorageWorkersSource::Settings`]; retaining a
    /// separate label keeps fixture budgets honest in diagnostics.
    CallSite,
}

impl fmt::Display for StorageWorkersSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageWorkersSource::Settings(source) => write!(f, "{source}"),
            StorageWorkersSource::CallSite => write!(f, "a test or benchmark call site"),
        }
    }
}

/// A worker-policy request for the shared storage Tokio runtime: the
/// effective worker count plus the safe source label it came from.
///
/// This is the storage twin of the Rayon budget (`Sourced<u32>` in the
/// facade's checked pool owner): the count is compared for equality, the
/// source is only ever reported, and the pair is what the accepted-policy
/// record remembers so a conflicting later request can name both sides.
/// Builds from the resolved settings field via
/// [`StorageWorkers::from_settings`].
///
/// # Examples
///
/// ```
/// use empiroar_settings::{Source, Sourced};
/// use empiroar_storage::StorageWorkers;
///
/// let resolved = Sourced::new(4, Source::Env { name: "EMPIROAR_STORAGE_WORKERS" });
/// let budget = StorageWorkers::from_settings(&resolved);
/// assert_eq!(budget.workers, 4);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageWorkers {
    /// The effective worker count. Validated positive by the owner before
    /// any runtime is built.
    pub workers: u32,
    /// Where the count came from; reported (never compared) on conflicts.
    pub source: StorageWorkersSource,
}

impl StorageWorkers {
    /// A budget request from the resolved `runtime.storage_workers` settings
    /// field — the effective count plus its settings source, verbatim.
    pub fn from_settings(workers: &empiroar_settings::Sourced<u32>) -> Self {
        StorageWorkers {
            workers: workers.value,
            source: StorageWorkersSource::Settings(workers.source.clone()),
        }
    }

    /// Build a labeled bare-count budget for tests and benchmarks.
    ///
    /// # Errors
    ///
    /// Returns [`StorageRuntimeError::Invalid`] when the count does not fit
    /// a positive `u32` — an overflowing count is refused by name rather
    /// than truncated.
    pub fn from_call_site(count: usize) -> Result<Self, StorageRuntimeError> {
        let source = StorageWorkersSource::CallSite;
        let workers = u32::try_from(count).map_err(|_| StorageRuntimeError::Invalid {
            found: count.to_string(),
            source: source.clone(),
        })?;
        Ok(StorageWorkers { workers, source })
    }
}

/// Why a storage-policy request or runtime acquisition failed, naming the
/// resource, the offending values, and their safe source labels.
///
/// Every variant is a *diagnosis*: the contract is that an incompatible
/// later request reports the accepted and requested values with their
/// sources before work starts, that remote I/O never constructs an
/// implicit one-worker runtime, and that a missing composition-root setup
/// is refused with the remedy rather than an implicit default.
#[derive(Debug)]
pub enum StorageRuntimeError {
    /// The request conflicts with the policy this process already
    /// accepted: carries both counts and both source labels.
    Conflict {
        /// The policy the process already accepted.
        accepted: StorageWorkers,
        /// The refused request.
        requested: StorageWorkers,
    },
    /// Remote object-store I/O was attempted before any storage policy
    /// was accepted. The message names the composition-root remedy; no
    /// implicit default runtime, environment read, or hidden fallback ever
    /// answers this refusal.
    PolicyNotAccepted,
    /// A non-positive count. `0` must never reach the tokio builder, where
    /// it would mean "your own default" rather than the requested policy.
    Invalid {
        /// The offending count as supplied (a display string so an
        /// overflowing `usize` stays representable).
        found: String,
        /// Where the refused request claimed to come from.
        source: StorageWorkersSource,
    },
    /// tokio itself failed to build the runtime (for example spawning the
    /// worker threads failed). The accepted policy is retained and a later
    /// acquisition safely retries the build.
    Build {
        /// The requested count.
        workers: u32,
        /// Where the request came from.
        source: StorageWorkersSource,
        /// The tokio build failure.
        error: io::Error,
    },
}

impl Error for StorageRuntimeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            StorageRuntimeError::Build { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl fmt::Display for StorageRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageRuntimeError::Conflict {
                accepted,
                requested,
            } => write!(
                f,
                "process storage runtime conflict: the process storage \
                 policy is already accepted with {} worker(s) from {}; \
                 refusing the requested {} worker(s) from {} \
                 (runtime.storage_workers); restart the process with a single \
                 storage budget or make the requests agree",
                accepted.workers, accepted.source, requested.workers, requested.source
            ),
            StorageRuntimeError::PolicyNotAccepted => write!(
                f,
                "storage policy not accepted: remote object-store I/O \
                 requires the process storage policy to be accepted first — \
                 call configure_storage_policy (the resolved \
                 runtime.storage_workers) at the composition root, before \
                 any analysis or remote I/O; an entry-point preflight does \
                 this; refusing to construct an implicit default storage \
                 runtime"
            ),
            StorageRuntimeError::Invalid { found, source } => write!(
                f,
                "invalid storage worker policy: runtime.storage_workers must \
                 be a positive integer, got {} from {}",
                found, source
            ),
            StorageRuntimeError::Build {
                workers,
                source,
                error,
            } => write!(
                f,
                "failed to build the shared storage runtime with {} worker(s) \
                 from {}: {}",
                workers, source, error
            ),
        }
    }
}

/// What a policy request must do against the accepted record.
///
/// The pure half of the checked owner: everything except the runtime
/// construction itself, factored out so the decision table (first
/// acceptance / equal idempotence / conflict) is testable without touching
/// the process-global runtime.
#[derive(Debug)]
pub(super) enum StoragePolicyDecision {
    /// The record is empty: the caller must accept and record the policy.
    NotAccepted,
    /// An equal count is already accepted: the request is satisfied.
    Satisfied,
}

/// Compare a policy request against the accepted record (pure).
///
/// Equal counts are idempotent regardless of their sources — the
/// "equivalent effective resource values from different sources are
/// idempotent" rule — while a differing count is a conflict carrying both
/// counts and both source labels.
///
/// # Arguments
///
/// * `record` — the accepted policy, if any, to compare against.
/// * `requested` — the policy request being checked.
pub(super) fn decide_storage_policy(
    record: Option<&StorageWorkers>,
    requested: &StorageWorkers,
) -> Result<StoragePolicyDecision, StorageRuntimeError> {
    match record {
        None => Ok(StoragePolicyDecision::NotAccepted),
        Some(accepted) if accepted.workers == requested.workers => {
            Ok(StoragePolicyDecision::Satisfied)
        }
        Some(accepted) => Err(StorageRuntimeError::Conflict {
            accepted: accepted.clone(),
            requested: requested.clone(),
        }),
    }
}

/// Validate a policy request as the guard before any acceptance: a
/// non-positive count is refused by name rather than reaching tokio, where
/// `0` would silently mean "tokio's own default".
fn validate_policy(requested: &StorageWorkers) -> Result<(), StorageRuntimeError> {
    if requested.workers == 0 {
        return Err(StorageRuntimeError::Invalid {
            found: requested.workers.to_string(),
            source: requested.source.clone(),
        });
    }
    Ok(())
}

/// The acceptance core: validate the request, then either record it (first
/// acceptance) or check it against the already-accepted policy (equal is
/// idempotent with the first provenance retained, differing conflicts).
///
/// Pure over the record it is handed — no runtime, thread, client, or I/O —
/// so acceptance is testable against owner-internal state.
///
/// # Arguments
///
/// * `record` — the accepted-policy record to update or check against.
/// * `requested` — the policy request being accepted.
pub(super) fn accept_policy_into(
    record: &mut Option<StorageWorkers>,
    requested: &StorageWorkers,
) -> Result<(), StorageRuntimeError> {
    validate_policy(requested)?;
    match decide_storage_policy(record.as_ref(), requested)? {
        StoragePolicyDecision::Satisfied => Ok(()),
        StoragePolicyDecision::NotAccepted => {
            *record = Some(requested.clone());
            Ok(())
        }
    }
}

/// The acquisition core: build the shared runtime exactly once from the
/// accepted policy, into the cell it is handed.
///
/// This is the owner-internal construction seam: the builder arrives as a
/// closure so build-failure and retry semantics are testable against
/// owner-internal state (a local record and cell) rather than by
/// simulating failures with oversized runtimes. The caller must hold the
/// owner lock — every setter of the runtime cell runs under it, which is
/// what makes the `set` below exactly-once by construction.
///
/// # Arguments
///
/// * `record` — the accepted-policy record the build is sized by.
/// * `cell` — the runtime cell to publish into (already set means the
///   runtime exists and the builder is not invoked).
/// * `build` — the construction to run, receiving the accepted worker
///   count.
pub(super) fn ensure_runtime_built_via<'cell>(
    record: &Option<StorageWorkers>,
    cell: &'cell OnceCell<Runtime>,
    build: impl FnOnce(u32) -> Result<Runtime, io::Error>,
) -> Result<&'cell Runtime, StorageRuntimeError> {
    let policy = record
        .as_ref()
        .ok_or(StorageRuntimeError::PolicyNotAccepted)?;
    if let Some(runtime) = cell.get() {
        return Ok(runtime);
    }
    let runtime = build(policy.workers).map_err(|error| StorageRuntimeError::Build {
        workers: policy.workers,
        source: policy.source.clone(),
        error,
    })?;
    // Every setter of the runtime cell runs under the owner lock, so a
    // `set` failure here would mean the lock discipline was broken
    // elsewhere — unreachable by construction. A *failed build* returns
    // above, leaving the cell unset and the accepted policy retained, so a
    // later acquisition safely retries.
    cell.set(runtime)
        .expect("storage runtime set exactly once by the checked owner");
    info!(
        "Initialized shared storage runtime with {} worker thread(s) from {}",
        policy.workers, policy.source
    );
    Ok(cell.get().expect("just set"))
}

/// The injection core: install a caller-owned runtime as the shared
/// runtime under the same policy checks as acceptance.
///
/// Injection is admitted from unconfigured (the claimed policy is recorded
/// together with the runtime) and against an accepted-only policy with an
/// equal count (the runtime is published, the first provenance retained).
/// Against an already-built runtime an equal claim is idempotent — the
/// passed runtime is dropped unused — and a differing count conflicts
/// without changing anything. tokio exposes no worker-count getter, so the
/// caller asserts the count the runtime was sized with; passing one it was
/// not sized with is a caller error this API cannot detect.
///
/// # Arguments
///
/// * `record` — the accepted-policy record, updated when injecting from
///   unconfigured.
/// * `cell` — the runtime cell the injected runtime is published into.
/// * `runtime` — the caller-owned runtime, transferred to the owner for
///   the process lifetime.
/// * `workers` — the policy the runtime was sized with.
pub(super) fn inject_runtime_into(
    record: &mut Option<StorageWorkers>,
    cell: &OnceCell<Runtime>,
    runtime: Runtime,
    workers: &StorageWorkers,
) -> Result<(), StorageRuntimeError> {
    validate_policy(workers)?;
    match decide_storage_policy(record.as_ref(), workers)? {
        StoragePolicyDecision::Satisfied => {
            if cell.get().is_none() {
                // See `ensure_runtime_built_via` for why the `set` cannot
                // fail under the owner lock discipline.
                cell.set(runtime)
                    .expect("storage runtime set exactly once by the checked owner");
                info!(
                    "Adopted a caller-injected storage runtime claimed with {} worker(s) from {}",
                    workers.workers, workers.source
                );
            }
            // An equal claim against a built runtime is satisfied by the
            // existing one: the passed runtime is dropped unused.
            Ok(())
        }
        StoragePolicyDecision::NotAccepted => {
            // Unconfigured: the claimed policy is recorded together with
            // the injected runtime — see `ensure_runtime_built_via` for why
            // the `set` cannot fail under the owner lock discipline.
            cell.set(runtime)
                .expect("storage runtime set exactly once by the checked owner");
            *record = Some(workers.clone());
            info!(
                "Adopted a caller-injected storage runtime claimed with {} worker(s) from {}",
                workers.workers, workers.source
            );
            Ok(())
        }
    }
}

/// The owner-state mapping: which of the three process states the accepted
/// policy and the runtime cell describe. Shared by the atomic public getter
/// so an accepted-only policy is never mistaken for an initialized runtime.
pub(super) fn runtime_state_of(
    record: &Option<StorageWorkers>,
    cell: &OnceCell<Runtime>,
) -> StorageRuntimeState {
    match record {
        // No policy is accepted: no runtime can exist either (every
        // runtime setter records the policy first, under the owner lock).
        None => StorageRuntimeState::Unconfigured,
        Some(policy) => {
            if cell.get().is_some() {
                StorageRuntimeState::RuntimeAvailable(policy.clone())
            } else {
                StorageRuntimeState::AcceptedOnly(policy.clone())
            }
        }
    }
}

/// Accept (or check agreement with) the process storage policy.
///
/// The composition-root acceptance step: validates the count, then either
/// records the policy (first acceptance, keeping the first provenance) or
/// checks the request against the already-accepted policy — an equal count
/// from any source is idempotent, a differing count fails with
/// [`StorageRuntimeError::Conflict`] naming both counts and both source
/// labels. It creates **no Tokio runtime, thread, client, or remote I/O**:
/// the runtime is built lazily by the first remote acquisition.
///
/// # Arguments
///
/// * `workers` — the policy request: effective count plus safe source,
///   normally the resolved `runtime.storage_workers` snapshot field.
///
/// # Errors
///
/// Returns [`StorageRuntimeError`]: `Invalid` for a non-positive count,
/// `Conflict` for a differing count against the accepted policy.
pub fn configure_storage_policy(workers: &StorageWorkers) -> Result<(), StorageRuntimeError> {
    let mut record = lock_accepted_policy();
    accept_policy_into(&mut record, workers)?;
    debug!(
        "Storage policy accepted or satisfied: {} worker(s) from {}",
        workers.workers, workers.source
    );
    Ok(())
}

/// The storage policy this process accepted, if any.
///
/// A side-effect-free diagnostic of the accepted record: reading it
/// initializes nothing — no runtime, no logger — so composition roots,
/// entry points, and tests may inspect the accepted policy before any
/// run. `None` means this process has accepted no storage policy.
pub fn accepted_storage_policy() -> Option<StorageWorkers> {
    lock_accepted_policy().clone()
}

/// The atomically-read owner state: nothing accepted, an accepted policy
/// without a runtime, or an accepted policy whose runtime has been built
/// (built or injected — both are a published runtime).
///
/// Reading both facts under the one owner lock is what makes the answer
/// atomic: a concurrent acquire cannot be observed halfway. The two
/// `AcceptedOnly`/`RuntimeAvailable` states are deliberately distinct so
/// diagnostics never present an accepted-only policy as an initialized
/// runtime.
pub fn storage_runtime_state() -> StorageRuntimeState {
    let record = lock_accepted_policy();
    runtime_state_of(&record, &STORAGE_RUNTIME)
}

/// The accepted-or-available process storage state, distinguishing an
/// accepted-only policy from a published runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageRuntimeState {
    /// No policy accepted, no runtime.
    Unconfigured,
    /// Policy accepted; the runtime does not exist yet.
    AcceptedOnly(StorageWorkers),
    /// Policy accepted and the runtime built (or injected).
    RuntimeAvailable(StorageWorkers),
}

/// Adopt a caller-built runtime as the process's shared storage runtime,
/// under the same policy checks as acceptance.
///
/// Injection is admitted from unconfigured (the claimed policy is recorded
/// together with the runtime) and against an accepted-only policy with an
/// equal count (the runtime is published; the first provenance is
/// retained). Against an already-built runtime an equal claim is a no-op —
/// the passed runtime is dropped unused — and a differing count conflicts
/// by name without changing anything. tokio exposes no worker-count getter,
/// so the caller asserts the count the runtime was sized with; passing one
/// it was not sized with is a caller error this API cannot detect.
///
/// # Arguments
///
/// * `runtime` — the caller-owned runtime, transferred to the owner for the
///   process lifetime.
/// * `workers` — the policy the runtime was sized with.
///
/// # Errors
///
/// Returns [`StorageRuntimeError`]: `Invalid` for a non-positive count and
/// `Conflict` for a count that differs from the accepted or recorded
/// policy.
pub fn inject_storage_runtime(
    runtime: Runtime,
    workers: StorageWorkers,
) -> Result<(), StorageRuntimeError> {
    let mut record = lock_accepted_policy();
    inject_runtime_into(&mut record, &STORAGE_RUNTIME, runtime, &workers)
}

/// The shared storage runtime, or a typed error.
///
/// The accessor for **direct object-store callers**: code that holds its
/// own `object_store::ObjectStore` — the genotype-io parquet readers, a
/// loci-discovery scan — must `block_on` (and hand parquet's async reader
/// the handle of) this one runtime rather than building a private Tokio
/// pool, so every remote fetch in the process fans out on the worker
/// budget the owner accepted.
///
/// With a policy accepted and no runtime built, this acquires it: the
/// runtime is constructed exactly once, from the accepted policy, inside
/// the owner's critical section, so concurrent acquisitions cannot
/// publish conflicting policies or construct competing runtimes. A failed
/// build retains the accepted policy and leaves the runtime unset — the
/// error is the typed `Build` diagnosis and a later call safely retries.
///
/// # Errors
///
/// [`StorageRuntimeError::PolicyNotAccepted`] when no storage policy has
/// been accepted — the message names the composition-root remedy — and
/// [`StorageRuntimeError::Build`] when tokio cannot construct the runtime.
pub fn storage_runtime() -> Result<&'static Runtime, StorageRuntimeError> {
    // Fast path: an already-built runtime is handed out without the owner
    // lock (OnceCell reads are thread-safe; every setter holds the lock).
    if let Some(runtime) = STORAGE_RUNTIME.get() {
        return Ok(runtime);
    }
    // Slow path under the owner lock, re-checking the cell after acquiring
    // it (another thread may have built between the fast path and here).
    let record = lock_accepted_policy();
    ensure_runtime_built_via(&record, &STORAGE_RUNTIME, build_storage_runtime)
}

/// Build the shared storage runtime with `workers` worker threads.
///
/// `worker_threads(0)` would mean "tokio's own default", so the count is
/// floored at one here only as the final guard after the owner's positive
/// validation — the owner itself refuses zero by name.
fn build_storage_runtime(workers: u32) -> Result<Runtime, io::Error> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers.max(1) as usize)
        .thread_name("storage-backend")
        .enable_all()
        .build()
}

#[cfg(test)]
#[path = "policy_owner_tests.rs"]
mod tests;
