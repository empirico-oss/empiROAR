//! Admission of a requested [`WriteMode`] against what one output plan supports.
//!
//! A domain resolves its output plan, declares which optional modes that plan
//! supports, and admits the requested mode once at its entry point, before any
//! input is read or session opened. `error-if-exists` is always supported.
//! The admitted plan is the only way to reach that domain's writer; shared
//! helpers keep taking the bare [`WriteMode`] through [`AdmittedWritePlan::mode`].

use std::error::Error;
use std::fmt;

use crate::WriteMode;

/// The optional write modes one output plan supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteModeSupport {
    /// The plan can replace what its output already holds.
    pub overwrite: bool,
    /// The plan has a unit it can skip when that unit is already written.
    pub append_skip_existing: bool,
}

impl WriteModeSupport {
    /// Admit `mode` for `plan`, or refuse it with the error that names
    /// `command`, `scope` and the supported modes. Does no I/O.
    pub fn admit<P>(
        self,
        plan: P,
        mode: WriteMode,
        command: &'static str,
        scope: &'static str,
    ) -> Result<AdmittedWritePlan<P>, UnsupportedWriteMode> {
        if self.allows(mode) {
            return Ok(AdmittedWritePlan { plan, mode });
        }
        Err(UnsupportedWriteMode {
            command,
            scope,
            requested: mode,
            allowed: self,
        })
    }

    fn allows(self, mode: WriteMode) -> bool {
        match mode {
            WriteMode::ErrorIfExists => true,
            WriteMode::Overwrite => self.overwrite,
            WriteMode::AppendSkipExisting => self.append_skip_existing,
        }
    }
}

impl fmt::Display for WriteModeSupport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&WriteMode::ErrorIfExists.to_string())?;
        for mode in [WriteMode::Overwrite, WriteMode::AppendSkipExisting] {
            if self.allows(mode) {
                write!(f, ", {mode}")?;
            }
        }
        Ok(())
    }
}

/// A requested mode the output plan does not support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedWriteMode {
    command: &'static str,
    scope: &'static str,
    requested: WriteMode,
    allowed: WriteModeSupport,
}

impl fmt::Display for UnsupportedWriteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: --write-mode {} is not supported for {}; supported: {}",
            self.command, self.requested, self.scope, self.allowed
        )
    }
}

impl Error for UnsupportedWriteMode {}

/// An output plan whose requested mode has been admitted.
///
/// Built only by [`WriteModeSupport::admit`].
#[derive(Debug)]
pub struct AdmittedWritePlan<P> {
    plan: P,
    mode: WriteMode,
}

impl<P> AdmittedWritePlan<P> {
    /// The admitted mode, for the shared helpers that take a bare [`WriteMode`].
    pub fn mode(&self) -> WriteMode {
        self.mode
    }

    /// The output plan the mode was admitted for.
    pub fn plan(&self) -> &P {
        &self.plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: WriteModeSupport = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    };
    const NO_SKIP: WriteModeSupport = WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    };
    const REFUSE_ONLY: WriteModeSupport = WriteModeSupport {
        overwrite: false,
        append_skip_existing: false,
    };

    fn refusal(support: WriteModeSupport, mode: WriteMode) -> String {
        support
            .admit((), mode, "convert", "--to pgen")
            .expect_err("mode must be refused")
            .to_string()
    }

    #[test]
    fn error_if_exists_is_admitted_whatever_the_support() {
        for support in [ALL, NO_SKIP, REFUSE_ONLY] {
            let admitted = support
                .admit("plan", WriteMode::ErrorIfExists, "convert", "--to pgen")
                .expect("error-if-exists is always supported");
            assert_eq!(admitted.mode(), WriteMode::ErrorIfExists);
            assert_eq!(*admitted.plan(), "plan");
        }
    }

    #[test]
    fn a_supported_optional_mode_is_admitted_unchanged() {
        for mode in [WriteMode::Overwrite, WriteMode::AppendSkipExisting] {
            let admitted = ALL.admit(7u8, mode, "convert", "--from roar").unwrap();
            assert_eq!(admitted.mode(), mode);
            assert_eq!(*admitted.plan(), 7);
        }
    }

    #[test]
    fn an_unsupported_skip_names_command_scope_and_the_supported_modes() {
        assert_eq!(
            refusal(NO_SKIP, WriteMode::AppendSkipExisting),
            "convert: --write-mode append-skip-existing is not supported for --to pgen; \
             supported: error-if-exists, overwrite"
        );
    }

    #[test]
    fn an_unsupported_overwrite_lists_only_error_if_exists() {
        assert_eq!(
            refusal(REFUSE_ONLY, WriteMode::Overwrite),
            "convert: --write-mode overwrite is not supported for --to pgen; \
             supported: error-if-exists"
        );
    }

    #[test]
    fn the_supported_list_follows_the_write_mode_order() {
        let skip_only = WriteModeSupport {
            overwrite: false,
            append_skip_existing: true,
        };
        assert_eq!(
            ALL.to_string(),
            "error-if-exists, overwrite, append-skip-existing"
        );
        assert_eq!(
            skip_only.to_string(),
            "error-if-exists, append-skip-existing"
        );
    }
}
