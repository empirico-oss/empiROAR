//! The PyO3 adapter between the generated tool surface and the native
//! execution contract: the only place that maps PyO3 configs to native
//! args and dispatches the generated [`ToolKind`] identities to their native
//! markers.
//!
//! # Why a dedicated adapter
//!
//! The `empiroar` facade owns the PyO3-free contract
//! ([`empiroar::cli::tool_execution`]); this module is its exhaustive
//! binding. Every `ToolKind` match here is exhaustive, so a generated
//! identity without an adapter arm fails compilation — the guard that keeps
//! the closed tool set honest, and the reason there is no string-keyed or
//! dynamically registered dispatch. The marker pairing (identity → marker)
//! lives in exactly one place per tool: the dispatch arm.
//!
//! # The shared engine drive
//!
//! [`execute_native`] is the single PyO3 entry every marker runs through: it
//! owns the settings preflight, the run-id binding, and the
//! [`crate::run_cancellable`] call.
//! `run_cancellable` remains the sole owner of the analysis mutex, the
//! GIL-release, and Python-signal precedence — no per-tool path may open a
//! second run mechanism.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use empiroar::cli::args::RunAnnotated;
use empiroar::cli::tool_execution::{self as native, ToolExecution};

#[cfg(feature = "experimental")]
use crate::config::{
    BurdenConfig, FinemapSusiexConfig, GwasFilterConfig, HailFilterConfig, MrConfig,
    MulticomboConfig, SampleConfig,
};
use crate::config::{
    ConvertConfig, GrmConfig, GwasConfig, KingConfig, LdClumpConfig, LdConfig, LdPruneConfig,
    MetaConfig, PcaConfig, PhenoAssocConfig, ProjectionConfig, SampleQcConfig, ToolKind,
    VariantFilterConfig, VariantQcConfig, WgrConfig,
};
use crate::error::EmpiroarError;

/// Reads the output path `config` will write, after checking it is an
/// instance of exactly `kind`'s generated config class.
///
/// This is the check `Tool.run` performs before any engine work: a wrong
/// config class is a `TypeError` naming the tool and both classes, and the
/// returned path is the config's own `output` field, unmodified — the raw
/// output path the handle carries.
///
/// Args:
///     kind: the generated tool identity the config claims to drive.
///     py: the interpreter token (for the type objects).
///     config: the Python config object to validate and read.
///
/// Returns:
///     The config's `output` field.
///
/// Raises:
///     TypeError: If `config` is not an instance of exactly the tool's
///         config class (subclassing is not accepted).
pub(crate) fn output_path(
    kind: ToolKind,
    py: Python<'_>,
    config: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let expected = kind.config_type(py);
    if !config.get_type().is(&expected) {
        return Err(PyTypeError::new_err(format!(
            "tool {:?} accepts configs of type {}, got {}",
            kind.name(),
            expected.name()?.to_string_lossy(),
            config.get_type().name()?.to_string_lossy()
        )));
    }

    // Typed extraction, one arm per generated tool identity. The match is
    // exhaustive over `ToolKind`, so adding a tool to the codegen table
    // without an arm here is a compile error. The exact-type check above
    // already pinned the config to this identity's type object, so the
    // matching arm's downcast cannot fail; `?` keeps it a checked conversion
    // anyway.
    let output = match kind {
        ToolKind::Gwas => config.cast_exact::<GwasConfig>()?.borrow().output.clone(),
        ToolKind::Wgr => config.cast_exact::<WgrConfig>()?.borrow().output.clone(),
        ToolKind::Meta => config.cast_exact::<MetaConfig>()?.borrow().output.clone(),
        ToolKind::Pca => config.cast_exact::<PcaConfig>()?.borrow().output.clone(),
        ToolKind::PcaProject => config
            .cast_exact::<ProjectionConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::Grm => config.cast_exact::<GrmConfig>()?.borrow().output.clone(),
        ToolKind::King => config.cast_exact::<KingConfig>()?.borrow().output.clone(),
        ToolKind::Convert => config
            .cast_exact::<ConvertConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::VariantQc => config
            .cast_exact::<VariantQcConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::VariantFilter => config
            .cast_exact::<VariantFilterConfig>()?
            .borrow()
            .output
            .clone(),
        #[cfg(feature = "experimental")]
        ToolKind::Sample => config.cast_exact::<SampleConfig>()?.borrow().output.clone(),
        #[cfg(feature = "experimental")]
        ToolKind::Burden => config.cast_exact::<BurdenConfig>()?.borrow().output.clone(),
        ToolKind::SampleQc => config
            .cast_exact::<SampleQcConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::Ld => config.cast_exact::<LdConfig>()?.borrow().output.clone(),
        ToolKind::LdPrune => config
            .cast_exact::<LdPruneConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::LdClump => config
            .cast_exact::<LdClumpConfig>()?
            .borrow()
            .output
            .clone(),
        ToolKind::PhenoAssoc => config
            .cast_exact::<PhenoAssocConfig>()?
            .borrow()
            .output
            .clone(),
        // The nested `experimental mr` command's identity is the one
        // feature-gated tool, so its arm compiles out without the feature
        // and the match above stays exhaustive in that build too.
        #[cfg(feature = "experimental")]
        ToolKind::Mr => config.cast_exact::<MrConfig>()?.borrow().output.clone(),
        #[cfg(feature = "experimental")]
        ToolKind::GwasFilter => config
            .cast_exact::<GwasFilterConfig>()?
            .borrow()
            .output
            .clone(),
        #[cfg(feature = "experimental")]
        ToolKind::HailFilter => config
            .cast_exact::<HailFilterConfig>()?
            .borrow()
            .output
            .clone(),
        #[cfg(feature = "experimental")]
        ToolKind::FinemapSusiex => config
            .cast_exact::<FinemapSusiexConfig>()?
            .borrow()
            .output
            .clone(),
        #[cfg(feature = "experimental")]
        ToolKind::Multicombo => config
            .cast_exact::<MulticomboConfig>()?
            .borrow()
            .output
            .clone(),
    };
    Ok(output)
}

/// The one shared engine drive behind every dispatched run: the settings
/// preflight (snapshot resolution, typed logging, pool configuration and
/// storage-policy acceptance, BLAS policy), the run-id binding, and the single
/// [`crate::run_cancellable`] call that owns the analysis mutex, the GIL
/// release, and Python-signal precedence. The marker's native `execute` runs
/// on the worker thread.
///
/// Returns the bound run id: the config's `run_id` when set, otherwise a
/// generated one. Binding happens before the worker starts, so an invalid
/// explicit id raises before any log path is joined.
fn execute_native<T>(
    py: Python<'_>,
    mut args: T::Args,
    threads: Option<usize>,
    flags: empiroar::cli::EmbedLogFlags,
) -> PyResult<String>
where
    T: ToolExecution,
{
    // The shared preflight layers the typed `log`/`quiet` into the snapshot,
    // applies logging, configures the pool, accepts the storage policy, and
    // applies the BLAS policy before the session opens, so a refused request
    // (a conflicting process setting, an unopenable log file) is named before
    // any run-log part exists. `--no-log` is the session policy the marker
    // passes through, not a preflight input. The resolved thread budget is
    // the one execution value transported onward; the accepted storage
    // policy is consumed by the facade through the owner, never forwarded.
    let threads =
        crate::settings::preflight_process_settings(threads, &flags, T::blas_operation(&args))?;
    let run_id = args
        .annotations_mut()
        .assign_run_id()
        .map_err(|error| EmpiroarError::new_err(error.to_string()))?;
    crate::run_cancellable(py, move || {
        T::execute(args, &threads, flags).map_err(|error| format!("{error}"))
    })?;
    Ok(run_id)
}

/// Runs `config` through its tool's native marker and returns the bound run
/// id.
///
/// The dispatch is the exhaustive `match` over the generated [`ToolKind`] —
/// every tool reaches its marker through the same shared drive, one arm
/// per generated identity, so a new identity without an arm is a compile
/// error. The exact-type check happens in [`output_path`] (which
/// `Tool.run` calls first), so a wrong config class fails before any engine
/// work or run-id generation.
///
/// Args:
///     kind: the generated tool identity to dispatch.
///     py: the interpreter token.
///     config: the Python config object, already validated against `kind`.
///
/// Returns:
///     The run id the dispatch bound, for the handle.
pub(crate) fn run(kind: ToolKind, py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<String> {
    // One arm per generated tool identity: cast to the identity's config
    // class (pinned by the exact-type check in `output_path`), map the PyO3
    // config to its native args under a single short-lived borrow — never
    // held across the engine drive — and dispatch to the marker. Each arm
    // attaches the occurrence set; `into_args` projects values only.
    let run_id = match kind {
        // `into_args` projects values only. Read the occurrence set here and
        // store it on the skip fields `gwas::run` already consults. A keyword
        // equal to the default stays explicit. `threads` is excluded from that
        // set; a passed `threads` keyword is `threads_explicit`.
        ToolKind::Gwas => {
            let typed = config.cast_exact::<GwasConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Gwas>(py, args, threads, flags)?
        }
        ToolKind::Wgr => {
            let typed = config.cast_exact::<WgrConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Wgr>(py, args, threads, flags)?
        }
        ToolKind::Meta => {
            let typed = config.cast_exact::<MetaConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Meta>(py, args, threads, flags)?
        }
        ToolKind::Pca => {
            let typed = config.cast_exact::<PcaConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Pca>(py, args, threads, flags)?
        }
        ToolKind::PcaProject => {
            let typed = config.cast_exact::<ProjectionConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::PcaProject>(py, args, threads, flags)?
        }
        ToolKind::Grm => {
            let typed = config.cast_exact::<GrmConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Grm>(py, args, threads, flags)?
        }
        ToolKind::King => {
            let typed = config.cast_exact::<KingConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::King>(py, args, threads, flags)?
        }
        ToolKind::Convert => {
            let typed = config.cast_exact::<ConvertConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Convert>(py, args, threads, flags)?
        }
        ToolKind::VariantQc => {
            let typed = config.cast_exact::<VariantQcConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::VariantQc>(py, args, threads, flags)?
        }
        ToolKind::SampleQc => {
            let typed = config.cast_exact::<SampleQcConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::SampleQc>(py, args, threads, flags)?
        }
        ToolKind::VariantFilter => {
            let typed = config.cast_exact::<VariantFilterConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::VariantFilter>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::Sample => {
            let typed = config.cast_exact::<SampleConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Sample>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::Burden => {
            let typed = config.cast_exact::<BurdenConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Burden>(py, args, threads, flags)?
        }
        // `into_args` projects values only. The occurrence set and the
        // excluded `threads` keyword travel on the skip fields `ld::run`
        // already consults. A keyword equal to the default stays explicit.
        ToolKind::Ld => {
            let typed = config.cast_exact::<LdConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Ld>(py, args, threads, flags)?
        }
        ToolKind::LdPrune => {
            let typed = config.cast_exact::<LdPruneConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::LdPrune>(py, args, threads, flags)?
        }
        ToolKind::LdClump => {
            let typed = config.cast_exact::<LdClumpConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::LdClump>(py, args, threads, flags)?
        }
        ToolKind::PhenoAssoc => {
            let typed = config.cast_exact::<PhenoAssocConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::PhenoAssoc>(py, args, threads, flags)?
        }
        // The MR tool runs ungated. The experimental boundary is a
        // build-time feature; the dispatch applies no runtime gate, and
        // the arm compiles out without the feature so the match stays
        // exhaustive in that build too.
        #[cfg(feature = "experimental")]
        ToolKind::Mr => {
            let typed = config.cast_exact::<MrConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Mr>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::GwasFilter => {
            let typed = config.cast_exact::<GwasFilterConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::GwasFilter>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::HailFilter => {
            let typed = config.cast_exact::<HailFilterConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::HailFilter>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::FinemapSusiex => {
            let typed = config.cast_exact::<FinemapSusiexConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::FinemapSusiex>(py, args, threads, flags)?
        }
        #[cfg(feature = "experimental")]
        ToolKind::Multicombo => {
            let typed = config.cast_exact::<MulticomboConfig>()?;
            let (args, threads, flags) = {
                let borrowed = typed.borrow();
                let mut args = borrowed.into_args()?;
                args.occurrences = borrowed.explicit_parameters();
                args.threads_explicit = borrowed.threads.is_some();
                args.from_python = true;
                (args, borrowed.threads, borrowed.embed_log_flags())
            };
            execute_native::<native::Multicombo>(py, args, threads, flags)?
        }
    };

    Ok(run_id)
}
