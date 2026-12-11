//! Cancellation tests in a process of their own.
//!
//! The cancel flag is process-global and most tests in this binary poll it
//! without taking `cancel_test_lock`, so setting it beside them would cancel
//! them too. A cancellation test reruns itself alone in a child process.

use std::sync::MutexGuard;

use empiroar_core::cancel;

const CHILD: &str = "EMPIROAR_GENOTYPE_IO_CANCEL_CHILD";

/// Holds `cancel_test_lock` and resets the flag on drop, so a failing assert
/// still leaves it clear.
pub(crate) struct CancelChild {
    _lock: MutexGuard<'static, ()>,
}

impl CancelChild {
    /// In the test process: rerun the test at `test_path` alone in a child,
    /// assert exactly that one test ran and passed, and return `None`. In that
    /// child: return the guard.
    pub(crate) fn enter(test_path: &str) -> Option<Self> {
        if std::env::var_os(CHILD).is_some() {
            return Some(Self {
                _lock: cancel::cancel_test_lock(),
            });
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_path])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{test_path} did not pass alone in its child process\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        None
    }

    pub(crate) fn request(&self) {
        cancel::request_cancel();
    }
}

impl Drop for CancelChild {
    fn drop(&mut self) {
        cancel::reset_cancel();
    }
}
