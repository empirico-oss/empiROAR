//! CLI SIGTERM handling.
//!
//! A preempted batch job delivers SIGTERM. Without a handler the process dies
//! on the kernel default and never reaches a cancel checkpoint. The handler
//! only calls [`empiroar_core::cancel::request_cancel`] and returns, so the run
//! unwinds through the existing cooperative cancel path.
//!
//! SIGINT is intentionally not installed. A terminal interrupt stays with the
//! shell, and the Python bindings already poll pending signals.
//!
//! `request_cancel` is an atomic store: no allocation and no lock, so it is
//! safe to call from a signal handler. Installing replaces the kernel default
//! for the life of the process. A second SIGTERM is not a force-exit.

use std::sync::Once;

/// Requests cooperative cancellation. The signal handler and its unit test
/// both go through this so the handler body stays a single non-allocating call.
///
/// Must stay async-signal-safe: one atomic store, no allocation, no lock, no
/// log. A second delivery finds the flag already set and returns; it is not a
/// force-exit.
extern "C" fn on_sigterm(_sig: libc::c_int) {
    empiroar_core::cancel::request_cancel();
}

/// Installs the process SIGTERM handler exactly once.
///
/// Idempotent across repeated CLI entry calls in one process. Does not install
/// SIGINT and does not reset the cancel flag.
pub(crate) fn install_sigterm_handler() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(install_sigterm_handler_once);
}

fn install_sigterm_handler_once() {
    // SAFETY: `on_sigterm` is `extern "C"` and only stores to an atomic. The
    // handler is registered with an empty mask and no SA_RESTART/SA_NODEFER
    // flags, and it does not call async-signal-unsafe functions. `sa_flags` is
    // left at 0, so the kernel calls the one-argument handler.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigterm as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = 0;
        libc::sigemptyset(&mut action.sa_mask);
        let rc = libc::sigaction(libc::SIGTERM, &action, std::ptr::null_mut());
        if rc != 0 {
            log::warn!(
                "failed to install SIGTERM handler ({}); cancellation on preemption will not run",
                std::io::Error::last_os_error()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::on_sigterm;

    /// The cancel flag is process-global. Serialize the tests that mutate it
    /// so the default parallel harness cannot interleave their assertions.
    /// The core crate's own lock is private; this one covers the CLI tests.
    static SERIALIZE: Mutex<()> = Mutex::new(());

    #[test]
    fn on_sigterm_requests_cancel_and_stays_set() {
        let _guard = SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        // Test control plane: domain code and the handler must not reset.
        empiroar_core::cancel::reset_cancel();
        assert!(!empiroar_core::cancel::is_cancelled());

        on_sigterm(libc::SIGTERM);
        assert!(empiroar_core::cancel::is_cancelled());

        // A second delivery is not a force-exit; the flag stays set.
        on_sigterm(libc::SIGTERM);
        assert!(empiroar_core::cancel::is_cancelled());

        empiroar_core::cancel::reset_cancel();
    }

    /// Child process only. The parent test harness must never receive SIGTERM:
    /// the default action would kill the cargo test runner. `fork` copies the
    /// parent's `Once`, so the child registers directly rather than treating a
    /// completed parent install as its own.
    fn sigterm_child() -> i32 {
        // Do not take SERIALIZE here. This runs after fork, and a mutex held
        // across fork is undefined in the child.
        empiroar_core::cancel::reset_cancel();
        super::install_sigterm_handler_once();

        // SAFETY: raises SIGTERM in this child only. The installed handler
        // returns, so the default terminate action must not run.
        let rc = unsafe { libc::raise(libc::SIGTERM) };
        if rc != 0 || !empiroar_core::cancel::is_cancelled() {
            return 1;
        }
        0
    }

    /// Reaps `pid`, retrying the one transient interrupt. A failed reap is a
    /// test setup error: the child must not be left for the cargo harness.
    fn reap(pid: libc::pid_t) -> libc::c_int {
        let mut status: libc::c_int = 0;
        let waited = loop {
            let waited = unsafe { libc::waitpid(pid, &mut status, 0) };
            if waited < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break waited;
        };
        assert_eq!(waited, pid, "waitpid: {}", std::io::Error::last_os_error());
        status
    }

    #[test]
    fn installed_handler_survives_sigterm_in_a_child() {
        let _guard = SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());
        let mut child = unsafe { libc::fork() };
        // Retry the one transient failure. `fork` failing means no child exists.
        if child < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EAGAIN) {
            child = unsafe { libc::fork() };
        }
        assert!(
            child >= 0,
            "fork failed: {}",
            std::io::Error::last_os_error()
        );

        if child == 0 {
            let code = sigterm_child();
            // SAFETY: `libc::_exit` is async-signal-safe, which a freshly
            // forked child requires. `std::process::exit` would run Rust's
            // runtime cleanup — locking and flushing the process-global
            // stdout buffer — and then libc `exit()`, which runs atexit
            // handlers (MKL registers teardown handlers, and a sibling test
            // in this binary initializes its thread pool). After `fork`, a
            // lock held at the fork instant by a parent thread that does
            // not exist in the child is never released, so either path can
            // deadlock the child while the parent blocks in `waitpid`
            // forever. `_exit` skips both paths; the exit status still
            // reaches the parent's `waitpid`, this child's only observer,
            // and nothing the child buffered needs flushing (its assertions
            // ran before any harness output).
            unsafe { libc::_exit(code) };
        }

        let status = reap(child);
        assert!(
            libc::WIFEXITED(status),
            "child died from a signal (status {status:#x}); SIGTERM handler did not replace the default terminate action"
        );
        assert_eq!(
            libc::WEXITSTATUS(status),
            0,
            "child exited without observing cancellation"
        );
    }
}
