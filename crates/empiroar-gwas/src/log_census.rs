//! Info-level invocation census for the GWAS block hot path.
//!
//! Under info, a block must not emit an `info!` line per
//! variant or per block. The count is taken on the `log` facade, not a
//! tracing subscriber.
//!
//! `log::set_logger` accepts one logger per process. Cargo runs this crate's
//! unit tests in one binary and in parallel, so the census installs that logger
//! once and a measured window holds [`CensusGuard`]. A test that cannot observe
//! the counter fails instead of returning: a silent skip would report the
//! hot-path budget as covered while counting nothing.
//!
//! Sibling tests emit their own `info!` while a guard is held. [`NotedCall`]
//! counts a call the test invoked, and only info emitted inside that call is
//! part of the budget. Warnings emitted inside a noted call are kept by text.
//!
//! Production code enters a noted call under `cfg(test)`
//! (`ContiguousBlock::from_variants_batch`) on whatever thread scores, in any
//! test. So a noted call counts only on the thread that holds the window:
//! elsewhere [`NotedCall::enter`] notes nothing, and a sibling test scoring
//! during a window adds no call, info, warning or line to it.

use log::{Level, LevelFilter, Log, Metadata, Record};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Process-wide counter shared by every census test in this binary.
///
/// `log::logger()` returns a proxy, not this value, so ownership cannot be
/// checked by pointer. The marker is what the proxy forwards `log` to.
/// Log targets of this workspace's crates (`empiroar_gwas::run`, ...).
const WORKSPACE_TARGET_PREFIX: &str = "empiroar";

struct CountingLogger {
    info_enabled: AtomicU64,
    info_records: AtomicU64,
    marker: AtomicU64,
    /// Calls that entered [`NotedCall`] on the window's thread since the
    /// last [`Census::reset`].
    noted_calls: AtomicU64,
    /// Info records emitted while a [`NotedCall`] is alive on the window's
    /// thread.
    noted_info: AtomicU64,
    /// Warnings emitted while a [`NotedCall`] is alive on the window's
    /// thread.
    noted_warnings: Mutex<Vec<String>>,
    /// Info (and, in a debug window, debug) records of this workspace's
    /// crates emitted while a [`NotedCall`] is alive on the window's thread,
    /// in order. A dependency's records are left out: their text and order
    /// are not ours to pin.
    noted_lines: Mutex<Vec<String>>,
    /// 1 while a [`CensusGuard::install_debug`] window is open.
    debug_enabled: AtomicU64,
}

impl CountingLogger {
    const fn new() -> Self {
        Self {
            info_enabled: AtomicU64::new(1),
            info_records: AtomicU64::new(0),
            marker: AtomicU64::new(0),
            noted_calls: AtomicU64::new(0),
            noted_info: AtomicU64::new(0),
            noted_warnings: Mutex::new(Vec::new()),
            noted_lines: Mutex::new(Vec::new()),
            debug_enabled: AtomicU64::new(0),
        }
    }
}

impl Log for CountingLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        let ceiling = if self.debug_enabled.load(Ordering::Relaxed) == 1 {
            Level::Debug
        } else {
            Level::Info
        };
        metadata.level() <= ceiling && self.info_enabled.load(Ordering::Relaxed) == 1
    }

    fn log(&self, record: &Record) {
        if record.target() == CENSUS_PROBE_TARGET {
            self.marker.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let noting = noting();
        if record.level() == Level::Warn && noting {
            self.noted_warnings
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(record.args().to_string());
        }
        if record.level() == Level::Info && self.enabled(record.metadata()) {
            self.info_records.fetch_add(1, Ordering::Relaxed);
            if noting {
                self.noted_info.fetch_add(1, Ordering::Relaxed);
            }
        }
        if record.level() >= Level::Info
            && self.enabled(record.metadata())
            && noting
            && record.target().starts_with(WORKSPACE_TARGET_PREFIX)
        {
            self.noted_lines
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

static LOGGER: CountingLogger = CountingLogger::new();
static INSTALL: std::sync::Once = std::sync::Once::new();
static WINDOW: Mutex<()> = Mutex::new(());

/// Target the probe uses. Not an analysis target, so it never counts as a
/// hot-path info record.
const CENSUS_PROBE_TARGET: &str = "empiroar_gwas_log_census_probe";

thread_local! {
    static NOTE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// True on the thread whose [`CensusGuard`] holds the window. The guard
    /// holds a `MutexGuard`, so it is created and dropped on one thread.
    static HOLDS_WINDOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn holds_window() -> bool {
    HOLDS_WINDOW.with(|holds| holds.get())
}

/// Whether a [`NotedCall`] is alive on this thread, which holds the window.
fn noting() -> bool {
    holds_window() && NOTE_DEPTH.with(|depth| depth.get()) > 0
}

/// Raises the thread-local depth for one call of the function under census.
///
/// Info emitted on this thread while the guard is alive counts as
/// [`CensusGuard::noted_info`]. Only the thread holding the window notes a
/// call: elsewhere, as in a sibling test, `enter` returns `None` and notes
/// nothing. The note is also skipped when this logger does not own the
/// process slot: the install probe already failed that test.
pub(crate) struct NotedCall;

impl NotedCall {
    pub(crate) fn enter() -> Option<Self> {
        if LOGGER.marker.load(Ordering::Relaxed) == 0 || !holds_window() {
            return None;
        }
        NOTE_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
        LOGGER.noted_calls.fetch_add(1, Ordering::Relaxed);
        Some(Self)
    }
}

impl Drop for NotedCall {
    fn drop(&mut self) {
        NOTE_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// A window over the process-wide counting logger.
pub(crate) struct Census {
    installed: bool,
}

/// Exclusive census window. Hold it across `reset`, the measured calls, and
/// the assertion so a parallel test cannot clear or inflate the count.
pub(crate) struct CensusGuard {
    census: Census,
    _window: MutexGuard<'static, ()>,
}

impl Drop for CensusGuard {
    fn drop(&mut self) {
        HOLDS_WINDOW.with(|holds| holds.set(false));
        LOGGER.debug_enabled.store(0, Ordering::Relaxed);
        log::set_max_level(LevelFilter::Info);
    }
}

impl CensusGuard {
    pub(crate) fn install_info() -> Self {
        // Poison means a previous census test panicked while holding the
        // window. The counter is still usable; the next reset starts a window.
        let window = WINDOW
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let census = Census::install_info();
        HOLDS_WINDOW.with(|holds| holds.set(true));
        Self {
            census,
            _window: window,
        }
    }

    /// [`Self::install_info`], also recording debug lines inside
    /// [`NotedCall`] until the guard drops.
    pub(crate) fn install_debug() -> Self {
        let guard = Self::install_info();
        LOGGER.debug_enabled.store(1, Ordering::Relaxed);
        log::set_max_level(LevelFilter::Debug);
        guard
    }

    pub(crate) fn reset(&self) {
        self.census.reset();
    }

    pub(crate) fn info_records(&self) -> u64 {
        self.census.info_records()
    }

    /// Invocations that entered [`NotedCall`] since the last [`Self::reset`].
    pub(crate) fn noted_calls(&self) -> u64 {
        LOGGER.noted_calls.load(Ordering::Relaxed)
    }

    /// Info records emitted inside [`NotedCall`], since the last [`Self::reset`].
    pub(crate) fn noted_info(&self) -> u64 {
        LOGGER.noted_info.load(Ordering::Relaxed)
    }

    /// Info records of this workspace's crates emitted inside
    /// [`NotedCall`] on this guard's thread, and their debug records in a
    /// debug window, by text and in order, since the last [`Self::reset`].
    pub(crate) fn noted_lines(&self) -> Vec<String> {
        LOGGER
            .noted_lines
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Warnings emitted inside [`NotedCall`], since the last [`Self::reset`].
    pub(crate) fn noted_warnings(&self) -> Vec<String> {
        LOGGER
            .noted_warnings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

impl Census {
    /// Install the counting logger at info and return a window that can see it.
    ///
    /// Panics when another logger already owns the global slot. The `log` crate
    /// allows one logger, and a skipped count would pass CI without measuring
    /// the hot path. `log::logger()` returns a proxy, so ownership is checked
    /// by sending a probe record and seeing whether this logger's marker moves.
    ///
    /// Callers that assert a count take [`CensusGuard`] instead. This method
    /// does not exclude parallel tests.
    fn install_info() -> Self {
        let census = Self::try_install_info();
        assert!(
            census.installed,
            "log census could not install its logger; another logger owns the process slot, so the info count would not be observed"
        );
        census
    }

    fn try_install_info() -> Self {
        INSTALL.call_once(|| {
            // The error is expected when a sibling test already installed a
            // logger. The probe below distinguishes the two cases.
            let _ = log::set_logger(&LOGGER);
        });
        log::set_max_level(LevelFilter::Info);
        LOGGER.debug_enabled.store(0, Ordering::Relaxed);
        let before = LOGGER.marker.load(Ordering::Relaxed);
        log::info!(target: CENSUS_PROBE_TARGET, "probe");
        let installed = LOGGER.marker.load(Ordering::Relaxed) > before;
        if installed {
            LOGGER.info_enabled.store(1, Ordering::Relaxed);
            LOGGER.info_records.store(0, Ordering::Relaxed);
            LOGGER.noted_calls.store(0, Ordering::Relaxed);
            LOGGER.noted_info.store(0, Ordering::Relaxed);
            Self::clear_warnings();
        }
        Self { installed }
    }

    pub(crate) fn reset(&self) {
        LOGGER.info_records.store(0, Ordering::Relaxed);
        LOGGER.noted_calls.store(0, Ordering::Relaxed);
        LOGGER.noted_info.store(0, Ordering::Relaxed);
        Self::clear_warnings();
    }

    fn clear_warnings() {
        LOGGER
            .noted_warnings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        LOGGER
            .noted_lines
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    pub(crate) fn info_records(&self) -> u64 {
        LOGGER.info_records.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_counts_info_and_ignores_the_probe_target() {
        let census = CensusGuard::install_info();
        census.reset();
        log::info!("hot path line");
        log::debug!("below the info gate");
        log::info!(target: CENSUS_PROBE_TARGET, "probe must not count");
        assert_eq!(census.info_records(), 1);
    }

    #[test]
    fn census_reset_scopes_the_window() {
        let census = CensusGuard::install_info();
        log::info!("before reset");
        census.reset();
        assert_eq!(census.info_records(), 0);
        log::info!("after reset");
        assert_eq!(census.info_records(), 1);
    }

    #[test]
    fn noted_lines_keep_only_this_workspaces_targets() {
        let census = CensusGuard::install_debug();
        census.reset();
        {
            let _noted = NotedCall::enter().expect("installed census");
            log::debug!(target: "polars_io::parquet", "a dependency's line");
            log::debug!(target: "empiroar_gwas::run", "ours");
            log::info!(target: "hyper::client", "another dependency's line");
        }
        assert_eq!(census.noted_lines(), ["ours"]);
    }

    /// A sibling test's noted call on its own thread, as
    /// `ContiguousBlock::from_variants_batch` enters one in any test, notes
    /// nothing in this window: no call, info, warning or line.
    #[test]
    fn a_noted_call_on_another_thread_notes_nothing_in_the_window() {
        let census = CensusGuard::install_debug();
        census.reset();
        {
            let _noted = NotedCall::enter().expect("installed census");
            log::debug!(target: "empiroar_gwas::run", "the window's line");
            std::thread::spawn(|| {
                assert!(NotedCall::enter().is_none(), "no window on this thread");
                log::debug!(target: "empiroar_gwas::cache_optimized_blocks", "a sibling's line");
                log::info!(target: "empiroar_gwas::cache_optimized_blocks", "a sibling's info");
                log::warn!(target: "empiroar_gwas::cache_optimized_blocks", "a sibling's warning");
            })
            .join()
            .expect("sibling thread");
        }
        assert_eq!(census.noted_lines(), ["the window's line"]);
        assert_eq!(census.noted_calls(), 1);
        assert_eq!(census.noted_info(), 0);
        assert!(census.noted_warnings().is_empty());
    }
}
