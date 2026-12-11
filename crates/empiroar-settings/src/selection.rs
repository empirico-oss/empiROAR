//! The process-global, immutable record of the process settings selection.
//!
//! Within one native module, one owner serves every consumer that records
//! or reads a selection — the facade's resolution helpers and the stable
//! PyO3 bindings — so no consumer keeps a second authoritative registry and
//! the record cannot drift between tiers. The simulation extension is
//! deliberately not among them: it never records or reads a selection
//! here, but resolves the current environment and settings file on each
//! call and accepts the resulting policy into its own, separately linked
//! storage owner. (Native-extension boundary caveat: the two Python
//! extensions link separately and may each carry their own copy of this
//! static; the extension-boundary tests pin that isolation rather than
//! assume sharing.)
//!
//! A [`ProcessSelection`] is the *inputs* of a resolution — the environment
//! map captured once at configure time (frozen: a later `os.environ` or
//! process-env change cannot leak in), the explicitly selected settings
//! file, and the typed explicit overrides — plus the snapshot resolved from
//! those inputs at capture. Recording is therefore validate-then-publish:
//! `capture` resolves once, so a bad request (a missing selected file, an
//! invalid override) is a named error before anything is recorded.
//!
//! # What this owner is not
//!
//! - It is not a resource owner: recording and retrieving initialize no
//!   logger, Rayon pool, storage policy or Tokio runtime, and no BLAS
//!   policy. The crate links none of those owners, so this is structural,
//!   and the resource application a run needs stays with the resource-owning
//!   crates (the logging owner, the pool owner, the storage policy owner,
//!   the BLAS owner).
//! - It is not the storage accepted-policy record: the storage owner is the
//!   authority on accepted worker policy; this record only holds settings
//!   inputs and snapshots.
//! - There is deliberately no reset or clear API: a selection can only be
//!   replaced (a replacement affects future resolutions, never a run in
//!   progress), and tests that need "nothing recorded" run in a fresh
//!   process.
//!
//! # Re-resolution semantics
//!
//! The recorded snapshot is immutable and already-recorded data: the getter
//! returns it without capturing the environment, reading the selected file,
//! resolving defaults, or performing any I/O. A *run* does not reuse that
//! snapshot directly — it re-resolves through [`ProcessSelection::
//! resolve_with_overrides`], which layers the run's explicit overrides onto
//! the recorded set and runs the shared select → load → resolve stages
//! again. Two consequences are pinned by contract and tests:
//!
//! - the selected file is **reloaded** on every later resolution (a run sees
//!   the file as it is now, not as it was at configure time), while the
//!   recorded snapshot stays frozen;
//! - derived fields are recomputed by the resolver (a run-level `threads`
//!   override re-derives `storage_workers`), never patched onto a stale
//!   snapshot.
//!
//! # The documented Rust setup path
//!
//! A Rust embedder that drives the facade's embed entries composes the same
//! roots the CLI and Python funnels do: record the selection (this module),
//! accept the storage policy
//! (`empiroar_storage::configure_storage_policy(&StorageWorkers::from_settings(
//! &snapshot.runtime.storage_workers))`), and let the entry funnel own the
//! logging, pool, and BLAS application. There is deliberately no default
//! initializer hidden inside a domain runner.
//!
//! # Examples
//!
//! Each doctest runs in its own process, so recording here is safe:
//!
//! ```
//! use empiroar_settings::{
//!     configure_process_selection, configured_process_settings, ExplicitSettings,
//!     EnvMap, ProcessSelection,
//! };
//!
//! let selection = ProcessSelection::capture(
//!     EnvMap::default(),
//!     None,
//!     ExplicitSettings::new().with_threads(4),
//!     false,
//! )
//! .expect("the request is valid");
//! configure_process_selection(selection);
//! let recorded = configured_process_settings().expect("now recorded");
//! // The frozen environment supplies every env tier of later resolutions.
//! assert_eq!(recorded.env().get("EMPIROAR_THREADS"), None);
//! // Per-run overrides re-resolve through the recorded inputs.
//! let snapshot = recorded
//!     .resolve_with_overrides(ExplicitSettings::new(), false)
//!     .expect("re-resolution is valid");
//! assert_eq!(snapshot.runtime.threads.value, 4);
//! ```

use std::sync::{Arc, Mutex, MutexGuard};

use crate::error::SettingsError;
use crate::loader::load_selected_document;
use crate::resolver::{
    resolve_settings, select_settings_file, EnvMap, ExplicitSettings, ResolveInputs,
    ResolvedSettings, SelectedDocument,
};

/// The recorded process selection, if this process configured one.
///
/// `None` means every consumer falls back to its own lazy capture (the
/// process environment captured at the consumer's call, selection falling
/// through to `EMPIROAR_SETTINGS_FILE`). `Arc` because replacement must leave
/// an earlier selection — and its snapshot — intact for every holder, and the
/// getter hands the recorded value out without copying its inputs.
///
/// The lock is a plain `Mutex` over the slot: recording is an assignment and
/// reading is a clone-out, so no invariant spans the guard, and a panic
/// while holding it can only leave the previous selection intact — the
/// poisoned guard is recovered rather than propagated, the same discipline
/// the process-logging and storage-policy owners use.
static CONFIGURED_SELECTION: Mutex<Option<Arc<ProcessSelection>>> = Mutex::new(None);

/// Lock the selection slot, recovering from poisoning (see
/// [`CONFIGURED_SELECTION`] for why no invariant spans the guard).
fn lock_selection() -> MutexGuard<'static, Option<Arc<ProcessSelection>>> {
    CONFIGURED_SELECTION
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// An immutable process-settings selection: the inputs of a resolution plus
/// the snapshot resolved from them at capture.
///
/// Built and validated by [`ProcessSelection::capture`], recorded with
/// [`configure_process_selection`]. The three inputs are exactly what a
/// resolution needs and nothing else:
///
/// - `env` — the environment map captured once at configure time. Frozen by
///   construction: later process-environment changes never reach a
///   resolution made through this selection.
/// - `settings_selector` — the explicitly selected settings file, if the
///   caller supplied one (an empty value is rejected at capture, never read
///   as "no selection").
/// - `explicit` — the typed explicit overrides recorded with the selection;
///   a run's per-run overrides layer onto this set field by field.
///
/// The snapshot is what `capture` resolved from these inputs with the quiet
/// profile the capturer chose; it is already-recorded data, immutable for
/// the life of the value, and the getter hands it out without re-resolving.
///
/// See the [module documentation](self) for the re-resolution semantics and
/// the resource-purity contract.
#[derive(Debug)]
pub struct ProcessSelection {
    env: EnvMap,
    settings_selector: Option<String>,
    explicit: ExplicitSettings,
    snapshot: Arc<ResolvedSettings>,
}

impl ProcessSelection {
    /// Capture and validate one selection request.
    ///
    /// This is the composition-root configure step: it resolves the request
    /// once through the shared stages ([`resolve_selected_settings`]) so a
    /// bad input — a missing or invalid selected file, an invalid typed
    /// override, an invalid environment value — is a named
    /// [`SettingsError`] *before* anything is recorded. The resolved
    /// snapshot is carried on the value, so the recording call needs no
    /// second resolution to show what was recorded.
    ///
    /// # Arguments
    ///
    /// * `env` — the environment to freeze into the selection. Entry points
    ///   capture this once (the facade exposes
    ///   `capture_process_env`); the resolver never reads the process
    ///   environment itself.
    /// * `settings_selector` — the explicitly selected settings file, if
    ///   any. Selection between this and `EMPIROAR_SETTINGS_FILE` happens
    ///   inside the shared stages on every resolution, per the pinned
    ///   selection table.
    /// * `explicit` — the typed explicit overrides to record.
    /// * `quiet` — the resolution profile for the configure-time snapshot
    ///   (a later run may resolve with its own profile; see
    ///   [`Self::resolve_with_overrides`]).
    ///
    /// # Errors
    ///
    /// Every error of [`resolve_selected_settings`]: an empty selector, a
    /// missing or invalid selected document, an unknown YAML key, invalid
    /// typed environment values and invalid explicit
    /// values — all before anything is recorded.
    pub fn capture(
        env: EnvMap,
        settings_selector: Option<String>,
        explicit: ExplicitSettings,
        quiet: bool,
    ) -> Result<Self, SettingsError> {
        let snapshot =
            resolve_selected_settings(&env, settings_selector.as_deref(), explicit.clone(), quiet)?;
        Ok(ProcessSelection {
            env,
            settings_selector,
            explicit,
            snapshot: Arc::new(snapshot),
        })
    }

    /// The frozen environment captured at configure time.
    ///
    /// Every env tier of every resolution made through this selection reads
    /// this map, never the process environment.
    pub fn env(&self) -> &EnvMap {
        &self.env
    }

    /// The explicitly selected settings file, if the caller supplied one.
    ///
    /// Exposed so a consumer re-resolving with per-run overrides reuses the
    /// recorded selection rather than re-deriving it.
    pub fn settings_selector(&self) -> Option<&str> {
        self.settings_selector.as_deref()
    }

    /// The typed explicit overrides recorded with the selection.
    ///
    /// A run's per-run overrides layer onto this set field by field in
    /// [`Self::resolve_with_overrides`]; fields the run does not override
    /// keep the recorded values.
    pub fn explicit(&self) -> &ExplicitSettings {
        &self.explicit
    }

    /// The snapshot resolved from the recorded inputs at capture.
    ///
    /// Already-recorded, immutable data — the configure-time view of this
    /// selection. A run re-resolves rather than reusing it (see
    /// [`Self::resolve_with_overrides`]); this accessor exists for callers
    /// that need the recorded resolution without performing any I/O (for
    /// example to render what was configured).
    pub fn snapshot(&self) -> &ResolvedSettings {
        &self.snapshot
    }

    /// Layer per-run explicit overrides onto the recorded set and resolve.
    ///
    /// The re-resolution a run performs instead of reusing the recorded
    /// snapshot: the run's overrides replace the recorded fields it supplies
    /// (an unsupplied field keeps the recorded value), and the shared stages
    /// run again — the selected file is **reloaded** from disk, so a run
    /// sees the file as it is now, and derived fields are recomputed by the
    /// resolver (a `threads` override re-derives `storage_workers`; no field
    /// of a previously resolved snapshot is patched). The frozen
    /// environment supplies every env tier.
    ///
    /// This resolves and records nothing: the recorded selection and its
    /// snapshot are unchanged, and a later call sees the same inputs.
    ///
    /// # Arguments
    ///
    /// * `overrides` — the run's explicit inputs (for example a typed
    ///   config's `threads` field, a run-scoped log destination, or a
    ///   serialized storage-worker override at a simulation boundary).
    /// * `quiet` — the resolution profile for this run only.
    ///
    /// # Errors
    ///
    /// Every error of [`resolve_selected_settings`] against the recorded
    /// inputs with the overrides layered in.
    pub fn resolve_with_overrides(
        &self,
        overrides: ExplicitSettings,
        quiet: bool,
    ) -> Result<ResolvedSettings, SettingsError> {
        let explicit = self.explicit.overlay(&overrides);
        resolve_selected_settings(
            &self.env,
            self.settings_selector.as_deref(),
            explicit,
            quiet,
        )
    }
}

/// Record (or replace) the process selection.
///
/// Publishing is infallible: `capture` already validated the request, so
/// recording is a plain assignment under the lock. A replacement affects
/// future resolutions only — anyone holding an earlier
/// [`Arc<ProcessSelection>`] keeps it, immutable, with its own inputs and
/// snapshot. There is deliberately no reset or clear API (see the module
/// documentation).
pub fn configure_process_selection(selection: ProcessSelection) {
    *lock_selection() = Some(Arc::new(selection));
}

/// The recorded process selection, if this process configured one.
///
/// Read-only retrieval of already-recorded data: no capture, resolution,
/// resource initialization, or I/O — the value comes back exactly as
/// recorded. `None` means consumers fall back to their own lazy capture.
pub fn configured_process_settings() -> Option<Arc<ProcessSelection>> {
    lock_selection().clone()
}

/// Select, load, and resolve the process settings through the shared stages.
///
/// The single composition of [`select_settings_file`] →
/// [`load_selected_document`] → [`resolve_settings`]: entry-point funnels,
/// [`ProcessSelection::capture`], and
/// [`ProcessSelection::resolve_with_overrides`] all go through it, so the
/// stage order cannot drift between callers. Side-effect-free like the
/// stages it composes: no logger, pool, storage runtime, or BLAS policy is
/// initialized, and nothing is recorded.
///
/// # Arguments
///
/// * `env` — the captured environment to resolve against.
/// * `settings_selector` — the explicitly selected settings file, if any
///   (an empty string is a named error, never "no selection"; selection
///   between it and `EMPIROAR_SETTINGS_FILE` follows the pinned selection
///   table).
/// * `explicit` — typed caller overrides; counts are validated positive by
///   the resolver.
/// * `quiet` — the initialization profile for this resolution only.
///
/// # Errors
///
/// Returns a [`SettingsError`] naming the offending input for an empty
/// selector, a missing/unreadable/malformed selected document, an unknown
/// YAML key, invalid typed environment values, and
/// invalid explicit values — all before any resource would be created.
pub fn resolve_selected_settings(
    env: &EnvMap,
    settings_selector: Option<&str>,
    explicit: ExplicitSettings,
    quiet: bool,
) -> Result<ResolvedSettings, SettingsError> {
    let selected_path = select_settings_file(settings_selector, env)?;
    let document = load_selected_document(selected_path.as_deref())?;
    // A document is present exactly when a path was selected, so pairing
    // them is total and YAML provenance can always name the file.
    let selected = document
        .as_ref()
        .zip(selected_path.as_deref())
        .map(|(document, path)| SelectedDocument::from_file(path, document));
    resolve_settings(ResolveInputs {
        env,
        selected,
        explicit,
        quiet,
    })
}
