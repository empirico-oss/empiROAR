//! What every causal stage is configured with, regardless of what it computes.
//!
//! # Why this is a separate struct
//!
//! This crate's shape is **one entry point per topology**, following
//! `empiroar-ld`'s `run_ld_prune` / `run_ld_clump` and `empiroar-convert`'s
//! `run_convert` / `run_export`: two analyses in one crate, two entry points, two
//! configs — never one runner with a mode field. A method that plugs into a
//! different seam is not a variant of the pairwise loop, so
//! [`PairwiseMrConfig`](super::PairwiseMrConfig) is the *pairwise stage's* config
//! and a network stage will have its own.
//!
//! What every such stage shares is this: where output lands, how it stages, which
//! run id it writes under, how many threads it gets, and whether it profiles.
//! Flattening them into each stage's config would duplicate every one of them per
//! stage, and — the part that actually breaks — a caller running two stages under
//! one run would hold two copies of `output_path` and the run id with nothing making
//! them agree. Stage two reads the table stage one wrote, so a disagreement is not a
//! cosmetic drift; it is stage two pointed somewhere stage one never wrote.
//!
//! That is the same argument that keeps the trait panel out of the stage config and
//! on the source list: one fact, one place, no second copy to disagree. It is why
//! `run_pairwise_mr` takes this **beside** the stage config rather than nested
//! inside it — a nested copy is a copy.
//!
//! # Why the shared struct is split by concern
//!
//! A single flat struct would suit the CLI, the pyo3 config object, and the run
//! metadata, which each have one shape to mirror. This struct is mirrored **once**
//! and reused by every stage's surface — `clap`'s `#[command(flatten)]` and a
//! shared pyo3 base class are the same shape — whereas one flat struct per stage
//! would have each surface mirroring the plumbing fields again per subcommand. The
//! flat-per-*concern* principle holds; it applies across more than one stage.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;

/// The plumbing every causal stage runs on: output, staging, identity, parallelism,
/// profiling.
///
/// Deliberately free of anything analysis-specific. If a field here only makes sense
/// for one topology, it belongs on that topology's config instead.
#[derive(Debug, Clone)]
pub struct CausalRunConfig {
    /// Root the stage's result tables are written under.
    pub output_path: String,
    /// Local directory rows are staged to before compaction. `None` uses the
    /// system temp directory.
    pub staging_dir: Option<String>,
    /// Run id, description, and tags for the metadata sidecar. A `None`
    /// run id generates one.
    ///
    /// Set the run id explicitly to run several stages under one id, which is
    /// what makes their sidecars joinable.
    pub annotations: RunAnnotations,
    /// Enforced against a pre-existing output root and the stage's sidecar before
    /// anything is read.
    pub write_mode: WriteMode,

    /// Threads for the stage's fan-out and for compaction.
    pub num_threads: usize,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,

    /// Canonical field names the operator passed. Not compared to defaults.
    ///
    /// Empty for a constructed config, including every existing test literal
    /// that uses [`Default`]. The facade fills it from `mr_occurrences` or
    /// from the Python config's `explicit_parameters`. Membership decides
    /// origin; this crate does not depend on the CLI crate to read the set.
    pub explicit: BTreeSet<String>,
    /// `Cli` unless the Python boundary set `Python`.
    pub parameter_source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The occurrence extractor
    /// excludes `threads`, so this is recorded beside [`Self::explicit`].
    pub threads_explicit: bool,
    /// Sample set the facade discovered the panel under. Empty when a caller
    /// did not set it; the report then records that empty string.
    pub sample_set_id: String,
}

impl Default for CausalRunConfig {
    fn default() -> Self {
        CausalRunConfig {
            output_path: String::new(),
            staging_dir: None,
            annotations: RunAnnotations::default(),
            write_mode: WriteMode::ErrorIfExists,
            num_threads: 0,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 1.0,
            resource_profile_output_timeseries: None,
            explicit: BTreeSet::new(),
            parameter_source: ParameterSource::Cli,
            threads_explicit: false,
            sample_set_id: String::new(),
        }
    }
}

impl CausalRunConfig {
    /// The thread count to actually use, resolving `0` to the machine's parallelism.
    ///
    /// `0` means "decide for me" rather than "run nothing", matching every other
    /// engine's config in this workspace.
    pub fn effective_num_threads(&self) -> usize {
        if self.num_threads == 0 {
            num_cpus::get().max(1)
        } else {
            self.num_threads
        }
    }

    /// The output root with any trailing slash removed, so the table paths and the
    /// metadata path agree on it.
    pub fn output_root(&self) -> &str {
        self.output_path.trim_end_matches('/')
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_threads_resolves_to_the_machines_parallelism() {
        let config = CausalRunConfig::default();
        assert_eq!(config.effective_num_threads(), num_cpus::get().max(1));
        assert_eq!(
            CausalRunConfig {
                num_threads: 3,
                ..CausalRunConfig::default()
            }
            .effective_num_threads(),
            3
        );
    }

    /// The sidecar path and the table paths are both derived from the root, so the
    /// trim has to happen in one place rather than at each call site.
    #[test]
    fn the_output_root_drops_a_trailing_slash() {
        let config = CausalRunConfig {
            output_path: "/tmp/out/".to_string(),
            ..CausalRunConfig::default()
        };
        assert_eq!(config.output_root(), "/tmp/out");
    }
}
