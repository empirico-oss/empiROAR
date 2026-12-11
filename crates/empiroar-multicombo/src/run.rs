//! The `experimental multicombo` run: parse the combos, read every referenced
//! variant once, evaluate the combos in parallel, then write the composite
//! dataset, its manifest and the run sidecar.
//!
//! The pure modules decide what each combo is. This module and its children
//! are the only ones that touch storage, the log or the run session.

mod error;
mod evaluate;
mod location;
mod metadata;
mod output;
mod report;
mod sites;

use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use empiroar_genotype_io::alt_coded_fold::fold_alt_coded;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::synthetic_dataset::SyntheticDatasetWriter;
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{StorageBackend, WriteMode};

use crate::{
    CallTable, ComboManifest, ComboPlan, ComboSpec, ConditionWalk, ManifestRun, MissingPolicy,
    OrientationPolicy, VariantResolver,
};
use output::Partitions;

pub use error::MulticomboError;
pub use metadata::{parameter_report, MULTICOMBO_RUN};
pub use report::RunTally;

/// One resolved `experimental multicombo` invocation.
#[derive(Debug, Clone)]
pub struct MulticomboRequest {
    /// Source roar dataset.
    pub input: String,
    /// JSONL combo definitions, local or remote.
    pub combos: String,
    /// Destination roar dataset.
    pub output: String,
    pub missing_policy: MissingPolicy,
    pub orientation: OrientationPolicy,
    /// Target variants per decode block.
    pub block_size: NonZeroUsize,
    pub write_mode: WriteMode,
    /// Recorded in the report; the global rayon pool does the work.
    pub num_threads: usize,
    pub annotations: RunAnnotations,
    /// Clap field ids the caller passed. Decides each report entry's origin.
    pub explicit: BTreeSet<String>,
    /// `--threads` / the Python `threads` keyword was passed.
    pub threads_explicit: bool,
    pub source: ParameterSource,
}

/// Refuse an `--output` that is, contains or sits inside `--input`. Needs
/// only the two paths and touches neither, so a caller that creates files
/// under `--output` before [`run_multicombo`] (a run log under `logs/`)
/// calls it first.
pub fn refuse_output_in_input(input: &str, output: &str) -> Result<(), MulticomboError> {
    location::refuse_overlap(input, output)
}

/// Run one invocation end to end. Refusals that need no input (an
/// `--output` overlapping `--input`, write mode, an existing dataset under
/// `error-if-exists`, an invalid combos file)
/// happen before the run session opens, so they leave no sidecar.
pub fn run_multicombo(request: &MulticomboRequest) -> Result<RunTally, MulticomboError> {
    refuse_output_in_input(&request.input, &request.output)?;
    let admitted = output::admit(&request.output, request.write_mode)?;
    let spec = read_spec(&request.combos)?;
    report::warn_spec(spec.combos());
    let storage = output::storage_for(&request.output)?;
    let writer = SyntheticDatasetWriter::survey(&admitted, storage.clone())?;
    let session = RunSession::start(
        storage.clone(),
        MULTICOMBO_RUN,
        request.annotations.clone(),
        request.output.clone(),
        request.write_mode,
    )?
    .with_parameter_report(parameter_report(request)?);
    session.run_reporting(
        |session| {
            session
                .parameter_report()
                .log("multicombo", Some(session.run_id().as_str()));
            let run = ManifestRun {
                run_id: session.run_id().as_str().to_owned(),
                missing_policy: request.missing_policy.label(),
                allele_swap_remap: request.orientation == OrientationPolicy::RemapSwapped,
            };
            let tally = execute(request, spec, run, writer, storage.as_ref())?;
            let payload = metadata::payload(request, Some(tally.clone()));
            Ok((tally, RunReport::ok(payload)))
        },
        |error: &MulticomboError| metadata::payload(request, error.tally().cloned()),
    )
}

fn read_spec(path: &str) -> Result<ComboSpec, MulticomboError> {
    let text = empiroar_storage::read_text_file(path)
        .map_err(|e| MulticomboError::refused(format!("cannot read --combos '{path}': {e}")))?;
    ComboSpec::from_jsonl(text.as_bytes())
        .map_err(|e| MulticomboError::refused(format!("--combos '{path}': {e}")))
}

fn execute(
    request: &MulticomboRequest,
    spec: ComboSpec,
    run: ManifestRun,
    writer: SyntheticDatasetWriter,
    storage: &dyn StorageBackend,
) -> Result<RunTally, MulticomboError> {
    let repo = ParquetGenotypeRepository::new(&request.input).map_err(|e| {
        MulticomboError::refused(format!("cannot open --input '{}': {e}", request.input))
    })?;
    let resolver = VariantResolver::new(request.orientation);
    let plan = ComboPlan::new(spec, &resolver);
    let partitions = Partitions::for_anchors(&repo, plan.combos())?;
    let table = read_calls(&repo, &plan, request.block_size)?;
    let mut resolution = resolver.resolve(&plan, &table);
    let swapped = resolution.swapped_sites();
    if !swapped.is_empty() {
        let ids = sites::ids_at(&repo, &swapped, request.block_size)?;
        resolution.withhold_multiallelic_swaps(&ids);
    }
    let outcomes = evaluate::evaluate_all(
        &plan,
        &resolution,
        &table,
        ConditionWalk::new(request.missing_policy),
    );
    outcomes.iter().for_each(report::warn_outcome);
    let tally = RunTally::new(&outcomes);
    let manifest_path = output::manifest_path(&request.output);
    let all_skipped = tally
        .all_skipped()
        .then(|| report::all_skipped_message(request, &outcomes, &manifest_path));

    let mut manifest = ComboManifest::new(run);
    let mut rows = Vec::with_capacity(tally.n_written());
    for outcome in outcomes {
        let partition = partitions.of(outcome.combo.anchor().chrom);
        manifest.record(outcome.combo, &resolution, outcome.status(), partition);
        if let Some(row) = partitions.row(outcome)? {
            rows.push(row);
        }
    }
    drop(table);

    // Stage before either commit. A failure here changes nothing a reader
    // sees: the previous dataset and the previous manifest both remain.
    output::stage_manifest(storage, &request.output, &manifest)?;
    if let Some(message) = all_skipped {
        writer.retire()?;
        output::publish_manifest(storage, &request.output)?;
        tally.log(&manifest_path);
        return Err(MulticomboError::AllSkipped {
            message,
            tally: Box::new(tally),
        });
    }
    writer.write(output::header(&repo), rows)?;
    output::publish_manifest(storage, &request.output)?;
    tally.log(&manifest_path);
    Ok(tally)
}

/// One parallel read of the plan's allowlist. Ids the dataset lacks are
/// skipped, so the table doubles as the set of ids the dataset holds.
fn read_calls(
    repo: &ParquetGenotypeRepository,
    plan: &ComboPlan,
    block_size: NonZeroUsize,
) -> Result<CallTable, MulticomboError> {
    let n_samples = repo.metadata.total_sample_count as u32;
    let table = fold_alt_coded(
        repo,
        plan.read_allowlist().to_vec(),
        block_size,
        || CallTable::new(n_samples),
        |table, id, calls| table.insert(id, calls),
        CallTable::merge,
    )?;
    Ok(table)
}
