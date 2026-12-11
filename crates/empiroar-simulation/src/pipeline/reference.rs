//! `reference_from_tree`: a tree sequence in, a synthetic reference FASTA out.
//!
//! Pass one of the two-pass reference workflow. It plans the cohort, walks each
//! chromosome's plan and writes the FASTA, its `.fai` and the JSON report that
//! pass two re-checks itself against. No genotype is decoded here: the reference
//! is a function of the site and mutation tables only, which is exactly why the
//! two passes can agree without either of them reading the other's data.
//!
//! Every byte-level decision — line width, `.fai` arithmetic, the alt-major draw,
//! what happens to a multi-base ALT — belongs to [`crate::reference`]. This module
//! validates a config, builds a plan, calls it, and turns what it returns into a
//! result a Python caller can read.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use empiroar_storage::{create_storage_backend, StorageBackend};

use empiroar_trees::plan::chrom_plan::PlanSummary;
use empiroar_trees::plan::{ChromLayout, PlanPolicy, PlannedCohort, RunIrregularities};
use empiroar_trees::StepTimings;

use crate::error::{Result, SimulationError};
use crate::reference::{
    fai_uri_for, report_uri_for, write_reference, ReferenceReport, ReferenceTally,
};

/// Inputs to [`reference_from_tree`].
///
/// `#[serde(default)]` on the container so a Python caller may send only the two
/// paths and get the documented defaults for everything else; `deny_unknown_fields`
/// so a misspelled key is an error rather than a silently ignored setting — the
/// difference between the two is a run that quietly used the default `alt_major`
/// policy and a run that told the caller it did not understand them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReferenceFromTreeConfig {
    /// Path to the `.trees` file. Required; the default is empty and is rejected.
    pub trees_path: String,
    /// Destination FASTA. The `.fai` and the JSON report are derived from it by
    /// [`fai_uri_for`] and [`report_uri_for`], never named separately, so the
    /// reader cannot be pointed at an index that describes a different FASTA.
    pub fasta_path: String,
    /// How the coordinate space is divided into chromosomes.
    pub chroms: ChromLayout,
    /// The policy both passes must share. Defaults to [`PlanPolicy::default`].
    pub policy: PlanPolicy,
    /// Explicit `runtime.storage_workers` override for this run, when the
    /// caller names one; `None` runs under the process's selected budget
    /// (env / settings file / derived). This field predates the
    /// storage-budget work and stays part of the wire contract: the
    /// composition root that receives this document (the pyo3 simulation
    /// extension for Python callers) resolves it as the *explicit* tier of
    /// the same `explicit > env > YAML > derived` layering every other
    /// empiroar input uses and accepts the resulting policy through
    /// [`empiroar_storage::configure_storage_policy`] before this entry
    /// point runs; positive overrides are validated up front, and legacy
    /// zero means "use the selected default". A direct Rust caller owns
    /// that consumption itself: this entry point never reads the field,
    /// so a positive override that no composition root resolved is
    /// **ignored** (never a gate on the run and never a storage size) — a
    /// Rust embedder that wants the override honored must resolve and
    /// accept it at its own composition root before calling this entry
    /// point.
    pub storage_workers: Option<usize>,
}

impl ReferenceFromTreeConfig {
    pub fn new(trees_path: impl Into<String>, fasta_path: impl Into<String>) -> Self {
        Self {
            trees_path: trees_path.into(),
            fasta_path: fasta_path.into(),
            ..Default::default()
        }
    }

    /// Reject a config that cannot be executed, before anything is opened.
    ///
    /// One place, so the CLI, the Python caller and the orchestrator all get the
    /// same rejection with the same message. The policy's own range check is
    /// delegated to [`PlanPolicy::validate`] rather than restated.
    pub fn validate(&self) -> Result<()> {
        require_path("trees_path", &self.trees_path)?;
        require_path("fasta_path", &self.fasta_path)?;
        Ok(self.policy.validate()?)
    }
}

/// What [`reference_from_tree`] wrote.
///
/// These field names are the Python API's, so they are chosen for a reader who has
/// not seen this crate: `contigs_written` rather than `contigs` because it is a
/// count and not the contigs, `chroms` for the per-chromosome plan facts because
/// that is the word the dataset uses, and `tally` kept as the nested
/// [`ReferenceTally`] because its five fields satisfy an audit identity that would
/// be lost if they were flattened into unrelated top-level counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceFromTreeResult {
    pub fasta_path: String,
    pub fai_path: String,
    /// The JSON report `trees_to_roar` reads to re-check the plan.
    pub report_path: String,
    /// The policy stamped into the report, which pass two must match exactly.
    pub policy: PlanPolicy,
    /// Diploid individuals in the cohort. Not used by the FASTA, reported because
    /// it is the first number a caller checks after a run.
    pub individuals: usize,
    /// One entry per planned chromosome, in write order, including any that
    /// planned no rows and therefore contributed no contig.
    pub chroms: Vec<PlanSummary>,
    /// Contigs the FASTA actually holds, which excludes empty plans.
    pub contigs_written: usize,
    pub rows: u64,
    pub sites: u64,
    pub tally: ReferenceTally,
    /// Fraction of planned positions actually written alt-major. Compare against
    /// `policy.alt_major_fraction`: they differ when a draw had to be declined.
    pub realised_alt_major_fraction: f64,
    pub irregularities: RunIrregularities,
    pub timings: StepTimings,
}

/// Write a synthetic reference for a tree sequence.
///
/// A remote FASTA destination consumes the process's accepted storage
/// policy through [`empiroar_storage::configure_storage_policy`] — a
/// missing acceptance is the named missing-policy error, never an
/// implicit default — while a local destination never consults the
/// storage owner, so a local run needs no setup. The wire-level
/// `storage_workers` override this config may carry is consumed by the
/// caller's composition root (the pyo3 extension for Python callers, the
/// embedder's own root for a direct Rust caller) and **ignored here**:
/// this runner never reads the field and is sized, on remote paths,
/// solely by the accepted policy.
pub fn reference_from_tree(config: &ReferenceFromTreeConfig) -> Result<ReferenceFromTreeResult> {
    config.validate()?;
    let mut timings = StepTimings::new();
    let storage = storage_for(&config.fasta_path)?;
    let cohort = PlannedCohort::load(
        &config.trees_path,
        &config.chroms,
        &config.policy,
        &mut timings,
    )?;
    write_for(&cohort, &config.fasta_path, storage.as_ref(), &mut timings)
}

/// The half of [`reference_from_tree`] that runs against an existing plan.
///
/// Split out so [`super::cohort`] can drive it over the plan the ingest pass will
/// also use. That sharing is the point: a fingerprint check between two
/// independently built plans can only detect a divergence, whereas one plan makes
/// divergence unrepresentable.
pub fn write_for(
    cohort: &PlannedCohort,
    fasta_path: &str,
    storage: &dyn StorageBackend,
    timings: &mut StepTimings,
) -> Result<ReferenceFromTreeResult> {
    let report: ReferenceReport = timings.time("write_reference", || {
        write_reference(cohort.plan_refs(), fasta_path, storage)
    })?;
    let tally = report.tally();
    Ok(ReferenceFromTreeResult {
        fasta_path: report.fasta_uri.clone(),
        fai_path: report.fai_uri.clone(),
        report_path: report_uri_for(fasta_path),
        policy: report.policy,
        individuals: cohort.individuals(),
        chroms: cohort.summaries(),
        contigs_written: report.contigs.len(),
        rows: cohort.rows(),
        sites: cohort.sites(),
        realised_alt_major_fraction: tally.realised_alt_major_rate(),
        tally,
        irregularities: cohort.irregularities(),
        timings: timings.clone(),
    })
}

/// The `.fai` path a config implies, without running anything.
///
/// Exposed because the CLI prints it and the orchestrator reports it before the
/// FASTA exists.
pub fn fai_path_for(fasta_path: &str) -> String {
    fai_uri_for(fasta_path)
}

/// A backend for `path`, local or remote through one code path.
///
/// A remote path consumes the process's accepted storage policy, so an
/// unconfigured process fails with the named missing-policy error before
/// any store or client is constructed; a local path never consults the
/// storage owner.
pub(super) fn storage_for(path: &str) -> Result<Arc<dyn StorageBackend>> {
    create_storage_backend(path).map_err(|e| {
        SimulationError::Io(std::io::Error::other(format!(
            "could not open a storage backend for {path}: {e}"
        )))
    })
}

/// Reject an empty required path.
///
/// An empty string is what a caller who forgot a field sends, and it would
/// otherwise reach the filesystem as the current directory or as a zero-length
/// object key, which fails much later and much less clearly.
pub(super) fn require_path(field: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(SimulationError::Config {
            detail: format!("{field} is required and must not be empty"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::reference::REFERENCE_REPORT_VERSION;
    use empiroar_storage::LocalStorageBackend;
    use empiroar_trees::TreesError;

    fn fixture_trees(dir: &tempfile::TempDir, name: &str) -> String {
        let path = dir.path().join(name);
        fixtures::dump(&fixtures::three_tree_diploid_cohort(), &path).expect("dump trees");
        path.to_str().expect("utf8 path").to_owned()
    }

    #[test]
    fn a_missing_trees_path_is_rejected_before_anything_is_opened() {
        let config = ReferenceFromTreeConfig {
            fasta_path: "/tmp/ref.fasta".to_owned(),
            ..Default::default()
        };
        let err = config.validate().expect_err("empty trees_path");
        assert!(matches!(err, SimulationError::Config { .. }), "got {err:?}");
    }

    /// The range check is [`PlanPolicy::validate`]'s, so the rejection arrives
    /// wrapped: `validate` delegates to `empiroar-trees` rather than restating the
    /// bounds, and this asserts the delegation as much as the bound.
    #[test]
    fn an_out_of_range_alt_major_fraction_is_rejected_by_config_validation() {
        let mut config = ReferenceFromTreeConfig::new("/tmp/x.trees", "/tmp/ref.fasta");
        config.policy.alt_major_fraction = 1.5;
        assert!(matches!(
            config.validate(),
            Err(SimulationError::Trees(TreesError::Config { .. }))
        ));
    }

    #[test]
    fn writing_a_reference_produces_a_fasta_an_index_and_a_readable_report() {
        let dir = tempfile::tempdir().expect("tempdir");
        let trees = fixture_trees(&dir, "cohort.trees");
        let fasta = dir
            .path()
            .join("ref.fasta")
            .to_str()
            .expect("utf8")
            .to_owned();

        let result = reference_from_tree(&ReferenceFromTreeConfig::new(&trees, &fasta))
            .expect("reference_from_tree");

        assert_eq!(result.fasta_path, fasta);
        assert_eq!(result.fai_path, fai_path_for(&fasta));
        assert_eq!(result.contigs_written, 1);
        assert_eq!(result.rows, 6);
        assert_eq!(result.sites, 6);
        assert_eq!(result.individuals, fixtures::COHORT_INDIVIDUALS);
        assert_eq!(result.tally.positions, 6);
        assert!(result.irregularities.is_clean());

        let storage = LocalStorageBackend::new();
        let report = ReferenceReport::read(&result.report_path, &storage).expect("read report");
        assert_eq!(report.version, REFERENCE_REPORT_VERSION);
        assert_eq!(report.policy, result.policy);
        report
            .verify_plans(
                PlannedCohort::load(
                    &trees,
                    &ChromLayout::default(),
                    &result.policy,
                    &mut StepTimings::new(),
                )
                .expect("replan")
                .plan_refs(),
            )
            .expect("a replanned cohort must verify against its own reference");
    }

    /// Every step must appear even though nothing here is slow, because the
    /// breakdown is a documented part of the result and a caller keys on the names.
    #[test]
    fn the_result_carries_a_step_for_every_phase() {
        let dir = tempfile::tempdir().expect("tempdir");
        let trees = fixture_trees(&dir, "cohort.trees");
        let fasta = dir
            .path()
            .join("ref.fasta")
            .to_str()
            .expect("utf8")
            .to_owned();
        let result =
            reference_from_tree(&ReferenceFromTreeConfig::new(&trees, &fasta)).expect("run");
        let names: Vec<&str> = result
            .timings
            .steps()
            .iter()
            .map(|s| s.step.as_str())
            .collect();
        assert_eq!(
            names,
            ["load_trees", "plan", "scan_isolation", "write_reference"]
        );
    }

    #[test]
    fn the_config_round_trips_through_json_and_rejects_an_unknown_field() {
        let config = ReferenceFromTreeConfig::new("/tmp/x.trees", "/tmp/ref.fasta");
        let json = serde_json::to_string(&config).expect("serialise");
        let back: ReferenceFromTreeConfig = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, config);

        let err = serde_json::from_str::<ReferenceFromTreeConfig>(
            r#"{"trees_path":"a","fasta_path":"b","alt_major_fraciton":0.5}"#,
        );
        assert!(err.is_err(), "a misspelled key must not be ignored");
    }

    /// `storage_workers` predates the storage-budget work: a payload carrying
    /// it must stay valid (the analysis-input contract does not change under
    /// this plan), and the field must round-trip through a serialised config.
    #[test]
    fn an_old_payload_with_storage_workers_is_still_valid() {
        let config: ReferenceFromTreeConfig =
            serde_json::from_str(r#"{"trees_path":"a","fasta_path":"b","storage_workers":4}"#)
                .expect("the pre-storage-budget payload must deserialize");

        assert_eq!(config.storage_workers, Some(4));

        // And a config carrying it serialises back with the field intact.
        let json = serde_json::to_string(&config).expect("serialise");
        let back: ReferenceFromTreeConfig = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back.storage_workers, Some(4));
    }

    /// The override is the composition root's input, never the domain
    /// run's: a config naming a positive `storage_workers` runs locally
    /// with *nothing* accepted, because this entry point never consults
    /// the field and a local path never consults the storage owner. The
    /// field's resolution-and-acceptance contract is pinned at the pyo3
    /// composition root and in this crate's remote-budget contract binary.
    #[test]
    fn a_config_override_never_gates_a_local_domain_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let trees = fixture_trees(&dir, "cohort.trees");
        let fasta = dir
            .path()
            .join("ref.fasta")
            .to_str()
            .expect("utf8")
            .to_owned();

        let mut config = ReferenceFromTreeConfig::new(&trees, &fasta);
        config.storage_workers = Some(4);
        reference_from_tree(&config).expect(
            "the domain run consumes the accepted policy on remote paths only; \
             the override is the composition root's input, not a gate on the run",
        );
    }
}
