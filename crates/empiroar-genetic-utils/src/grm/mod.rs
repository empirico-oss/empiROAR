//! Sparse (and optionally dense) GRM construction.
//!
//! Computes the VanRaden / Yang 2010 standardized GRM (GCTA `--make-grm-alg 0`
//! / SAIGE default):
//!
//! ```text
//! A_jk = (1/M) · Σ_i (x_ij - 2p_i)(x_ik - 2p_i) / (2 p_i (1 - p_i))
//! ```
//!
//! Missing genotypes are mean-imputed (contribute 0 after centering) and `p_i`
//! is estimated from the analyzed sample set — reusing the crate's `normalize`
//! standardization (`sd0 = 2·sqrt(p(1-p))`, corrected by `×2` in the finalize).
//!
//! The scalable default is a SAIGE-style **screen + refine**: a random-marker
//! screen finds candidate related pairs (parallel banded GEMM), then the exact
//! GRM is recomputed only for those pairs. A **dense** mode materializes the
//! full `n×n` matrix (also the sparse-exactness oracle in tests).

mod band_plan;
pub(crate) mod config;
mod dense;
mod dense_banded;
pub mod entities;
pub mod gather;
pub(crate) mod gather_report;
mod output;
mod output_plan;
mod qc;
mod refine;
mod screen;
mod screen_plan;
mod tiled_parts;

use std::collections::HashSet;
use std::error::Error;

use log::{info, warn};

use empiroar_genotype_io::chromosome_request::resolve_chromosome_request;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_storage::create_storage_backend;

use crate::grm::band_plan::plan_bands;
use crate::grm::band_plan::BandPlan;
use crate::grm::config::GrmConfig;
use crate::grm::dense::{build_dense_grm, threshold_dense_to_sparse};
use crate::grm::dense_banded::build_dense_grm_band;
use crate::grm::entities::{GrmComputeMode, GrmError, GrmOutputFormat, GrmResult, TiledGrmSummary};
use crate::grm::output::GctaPartFiles;
use crate::grm::output_plan::{GrmOutputPlan, GrmOutputTarget};
use crate::grm::qc::GrmQc;
use crate::grm::refine::{refine_candidates, refine_candidates_partial};
use crate::grm::screen::{
    build_banded_screen_matrix, build_screen_matrix, find_candidate_pairs,
    find_candidate_pairs_for_part,
};
use crate::grm::screen_plan::plan_screen_part;
use crate::grm::tiled_parts::OpenPart;
use crate::parameter_report::GrmInvocation;
use crate::run_metadata::{grm_payload, output_root, GRM_RUN};
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_runtime::run_metadata::{RunReport, RunSession};
use empiroar_storage::{StorageBackend, WriteMode};

/// Execute a GRM analysis end to end and write the selected output formats.
///
/// Logs the resolved-parameter banner once, after the session id is known and
/// before any input is opened. A session that cannot open still logs, with
/// the configured run id when one was supplied.
///
/// The write mode is admitted for the resolved output plan before the session
/// opens, and the planned output is claimed after it opens and before any
/// input is read. A refusal at either point writes no result and no sidecar.
pub fn execute_grm(invocation: GrmInvocation) -> Result<GrmResult, Box<dyn Error>> {
    let config = &invocation.config;
    let num_threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = invocation
        .parameter_report_with_threads(num_threads)
        .map_err(|error| format!("GRM parameter report: {error}"))?;
    let opened = admit_outputs(config).and_then(|admitted| {
        let session = RunSession::open(
            GRM_RUN,
            config.annotations.clone(),
            output_root(&config.output_path),
            admitted.mode(),
        )?;
        Ok((admitted, session))
    });
    let (admitted, session) = match opened {
        Ok(opened) => opened,
        Err(error) => {
            report.log(
                "grm",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error);
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("grm", Some(session.run_id().as_str()));
    // Remote output roots consume the accepted storage policy.
    let storage = create_storage_backend(config.output_path.trim_end_matches('/'))
        .map_err(|e| -> Box<dyn Error> { e })?;
    let target = GrmOutputTarget::claim(admitted, config, storage.as_ref())?;
    session.run(
        |_| {
            let result = execute_grm_inner(config, target, storage.as_ref(), num_threads)?;
            let written = RunReport::ok(grm_payload(config, num_threads, Some(&result)));
            Ok((result, written))
        },
        || grm_payload(config, num_threads, None),
    )
}

/// Validate the config and admit its write mode for the output plan it
/// resolves to. Does no I/O.
fn admit_outputs(
    config: &GrmConfig,
) -> Result<empiroar_storage::AdmittedWritePlan<GrmOutputPlan>, Box<dyn Error>> {
    validate_config(config)?;
    Ok(GrmOutputPlan::resolve(config).admit(config.write_mode)?)
}

fn execute_grm_inner(
    config: &GrmConfig,
    target: GrmOutputTarget,
    storage: &dyn StorageBackend,
    num_threads: usize,
) -> Result<GrmResult, Box<dyn Error>> {
    if let Some((part, num_parts)) = target.skipped_part() {
        return Ok(skipped_part_result(config.compute_mode, part, num_parts));
    }

    // --- Open repository + resolve the sample subset --------------------
    let (repo, effective_sample_ids) = empiroar_runtime::span_block!("grm.open_repository", {
        // A remote dataset open consumes the accepted storage policy
        // (never a worker argument); the row-group width stays a function
        // of the thread budget (decode parallelism).
        let repo =
            ParquetGenotypeRepository::new_with_config(&config.genetic_data_path, num_threads)?;
        let master = &repo.metadata.sample_ids;
        let effective = match &config.sample_ids {
            Some(requested) => {
                let master_set: HashSet<&str> = master.iter().map(|s| s.as_str()).collect();
                let filtered: Vec<String> = requested
                    .iter()
                    .filter(|id| master_set.contains(id.as_str()))
                    .cloned()
                    .collect();
                if filtered.is_empty() {
                    return Err(Box::new(GrmError::InvalidInput(
                        "none of the requested sample ids are present in the dataset".to_string(),
                    )) as Box<dyn Error>);
                }
                if filtered.len() < requested.len() {
                    warn!(
                        "{} of {} requested sample ids were not found and were dropped",
                        requested.len() - filtered.len(),
                        requested.len()
                    );
                }
                filtered
            }
            None => master.clone(),
        };
        info!(
            "GRM sample subset: {} of {} dataset samples",
            effective.len(),
            master.len()
        );
        Ok::<_, Box<dyn Error>>((repo, effective))
    })?;

    let n_samples = effective_sample_ids.len();
    let qc = GrmQc::new(config.min_maf, config.max_missing_rate, n_samples);

    // --- Plan blocks (sample filter + variant selection pushed down) ----
    let blocks = empiroar_runtime::span_block!("grm.plan_blocks", {
        let dataset_chromosomes = repo.dataset_chromosomes();
        let requested_chromosomes = resolve_chromosome_request(
            "--target-chromosomes",
            &config.chromosomes,
            &dataset_chromosomes,
        )?;
        let chromosome_filter: Option<HashSet<String>> = if requested_chromosomes.is_empty() {
            None
        } else {
            Some(requested_chromosomes.iter().cloned().collect())
        };
        let variant_ids = config
            .variant_list
            .as_ref()
            .map(|list| list.id_strs().map(str::to_string).collect());
        let selection_plan = if chromosome_filter.is_some() || variant_ids.is_some() {
            Some(VariantSelectionPlan::new(
                chromosome_filter,
                Vec::new(),
                variant_ids,
            ))
        } else {
            None
        };
        // With a variant selection, count `block_size` in selected variants so
        // the id `RowFilter` pushdown applies to every segment (no partial
        // segment is decoded unfiltered) and row groups holding none of the
        // selection are dropped at plan time. No effect without a variant-id set.
        let request = BlockPlanRequest::new(config.block_size)
            .with_sample_filter(&effective_sample_ids)
            .with_selection_plan_opt(selection_plan.as_ref())
            .count_selected_variants(config.variant_list.is_some());
        if let Some(list) = &config.variant_list {
            list.report_coverage(
                &dataset_chromosomes,
                &requested_chromosomes,
                Some("--target-chromosomes"),
            );
        }
        let blocks = repo.plan_blocks(&request)?;
        info!("GRM planned {} variant block(s)", blocks.len());
        Ok::<_, Box<dyn Error>>(blocks)
    })?;

    // --- Compute --------------------------------------------------------
    let result = match (config.compute_mode, target) {
        (
            GrmComputeMode::Dense,
            GrmOutputTarget::TiledParquet {
                part: grm_part,
                claimed: Some(claimed),
            },
        ) => {
            let summary = empiroar_runtime::span_block!("grm.build_dense_tiled", {
                let plan = plan_bands(n_samples, config.grm_band_rows, Some(grm_part))?;
                let part = claimed.open(storage)?;
                run_tiled_dense_parquet(
                    config,
                    &blocks,
                    n_samples,
                    &qc,
                    &effective_sample_ids,
                    &plan,
                    part,
                    storage,
                )
            })?;
            log_tiled_dense(&summary);
            GrmResult::Tiled(summary)
        }
        (
            GrmComputeMode::Dense,
            GrmOutputTarget::GctaScatter {
                part: grm_part,
                files: Some(files),
            },
        ) => {
            let summary = empiroar_runtime::span_block!("grm.build_dense_tiled", {
                let plan = plan_bands(n_samples, config.grm_band_rows, Some(grm_part))?;
                run_tiled_dense_gcta(
                    config,
                    &blocks,
                    n_samples,
                    &qc,
                    &effective_sample_ids,
                    &plan,
                    &files,
                    storage,
                )
            })?;
            log_tiled_dense(&summary);
            GrmResult::Tiled(summary)
        }
        (
            GrmComputeMode::Dense,
            GrmOutputTarget::WholeResult {
                formats,
                mode,
                replace_tiled,
            },
        ) => {
            let dense = empiroar_runtime::span_block!("grm.build_dense", {
                build_dense_grm(
                    &blocks,
                    n_samples,
                    &qc,
                    config.set_diagonal_one,
                    effective_sample_ids.clone(),
                )
            })?;
            info!("GRM dense matrix over {} marker(s)", dense.m_markers);
            // Threshold to sparse when a cutoff is set (keeps dense too for GctaBin).
            let sparse = config
                .relatedness_cutoff
                .map(|cutoff| threshold_dense_to_sparse(&dense, cutoff));
            let outputs = WholeResultOutputs {
                formats: &formats,
                mode,
                replace_tiled: replace_tiled.as_deref(),
            };
            write_outputs(config, &outputs, storage, sparse.as_ref(), Some(&dense))?;
            GrmResult::Dense(dense)
        }
        (
            GrmComputeMode::ScreenRefine,
            GrmOutputTarget::TiledParquet {
                claimed: Some(claimed),
                ..
            },
        ) => {
            let summary = empiroar_runtime::span_block!("grm.build_sparse_tiled", {
                run_tiled_sparse(
                    config,
                    &blocks,
                    n_samples,
                    &qc,
                    &effective_sample_ids,
                    claimed.open(storage)?,
                    storage,
                )
            })?;
            info!(
                "GRM tiled sparse: part {}/{}, {} band-pair(s), {} candidate pair(s) retained, {} diagonal(s), {} marker(s)",
                summary.part,
                summary.num_parts,
                summary.band_pairs,
                summary.entries_written,
                summary.diagonals_written,
                summary.m_markers
            );
            GrmResult::TiledSparse(summary)
        }
        (
            GrmComputeMode::ScreenRefine,
            GrmOutputTarget::WholeResult {
                formats,
                mode,
                replace_tiled,
            },
        ) => {
            let cutoff = config.relatedness_cutoff.ok_or_else(|| {
                Box::new(GrmError::InvalidInput(
                    "screen-refine requires a relatedness_cutoff (None is dense-only)".to_string(),
                )) as Box<dyn Error>
            })?;

            let z = empiroar_runtime::span_block!("grm.screen_matrix", {
                build_screen_matrix(
                    &blocks,
                    n_samples,
                    &qc,
                    config.num_screen_markers,
                    config.screen_seed,
                )
            })?;
            info!(
                "GRM screen matrix: {} samples × {} markers",
                z.nrows(),
                z.ncols()
            );

            let candidates = empiroar_runtime::span_block!("grm.candidate_pairs", {
                Ok::<_, Box<dyn Error>>(find_candidate_pairs(&z, config.band_size, cutoff))
            })?;
            empiroar_core::cancel::check_cancelled()?;
            drop(z);
            info!("GRM screen found {} candidate pair(s)", candidates.len());

            let sparse = empiroar_runtime::span_block!("grm.refine", {
                refine_candidates(
                    &blocks,
                    n_samples,
                    &qc,
                    &candidates,
                    cutoff,
                    config.set_diagonal_one,
                    effective_sample_ids.clone(),
                )
            })?;
            info!(
                "GRM refined: {} retained pair(s) over {} marker(s)",
                sparse.entries.len(),
                sparse.m_markers
            );
            let outputs = WholeResultOutputs {
                formats: &formats,
                mode,
                replace_tiled: replace_tiled.as_deref(),
            };
            write_outputs(config, &outputs, storage, Some(&sparse), None)?;
            GrmResult::Sparse(sparse)
        }
        (compute_mode, _) => {
            return Err(
                format!("internal: no {compute_mode} GRM path writes this output plan").into(),
            )
        }
    };

    info!("GRM completed over {} samples", n_samples);
    Ok(result)
}

/// The result of a tiled part that skip left alone: only its identity.
fn skipped_part_result(compute_mode: GrmComputeMode, part: usize, num_parts: usize) -> GrmResult {
    match compute_mode {
        GrmComputeMode::Dense => GrmResult::Tiled(TiledGrmSummary {
            part,
            num_parts,
            bands_written: 0,
            rows_written: 0,
            m_markers: 0,
        }),
        GrmComputeMode::ScreenRefine => GrmResult::TiledSparse(entities::TiledSparseGrmSummary {
            part,
            num_parts,
            band_pairs: 0,
            entries_written: 0,
            diagonals_written: 0,
            m_markers: 0,
        }),
    }
}

fn log_tiled_dense(summary: &TiledGrmSummary) {
    info!(
        "GRM tiled dense: part {}/{}, {} band(s), {} row(s), {} marker(s)",
        summary.part,
        summary.num_parts,
        summary.bands_written,
        summary.rows_written,
        summary.m_markers
    );
}

/// Native parquet emission: one parquet file per band under the Hive
/// `grm_part=<P>/` directory (readers union `grm_part=*`). For each band,
/// stream all markers, compute the `band × n` block, write it, and drop it,
/// so the full `n×n` matrix is never materialized (peak memory
/// `8·band_rows·n`). The part is finished only after its last band.
#[allow(clippy::too_many_arguments)]
fn run_tiled_dense_parquet(
    config: &GrmConfig,
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    sample_ids: &[String],
    plan: &BandPlan,
    mut part: OpenPart,
    storage: &dyn StorageBackend,
) -> Result<TiledGrmSummary, Box<dyn Error>> {
    let cutoff = config.relatedness_cutoff; // Some(..) guaranteed by the plan.
    let mut m_markers = 0usize;
    let mut rows_written = 0usize;
    for band in &plan.bands {
        empiroar_core::cancel::check_cancelled()?;
        let computed = build_dense_grm_band(blocks, n_samples, *band, qc, config.set_diagonal_one)?;
        m_markers = computed.m_markers;
        rows_written += computed.rows();
        part.write_dense_band(&computed, sample_ids, cutoff, storage)?;
    }
    part.finish(storage)?;

    Ok(TiledGrmSummary {
        part: plan.part,
        num_parts: plan.num_parts,
        bands_written: plan.bands.len(),
        rows_written,
        m_markers,
    })
}

/// GCTA flat emission: accumulate this part's band bytes (ascending row order)
/// into single contiguous `.grm.bin`/`.grm.N.bin`/`.grm.sp`/`.grm.id` buffers
/// and write them as `<id>.part_<K>_<P>.grm.*` flat files, so downstream
/// consumers `cat <id>.part_<K>_*.grm.{bin,sp,id}` to reassemble the whole GRM.
///
/// `gcta-bin` writes the full lower triangle (requires `--no-cutoff`);
/// `gcta-sp` writes the thresholded lower triangle (requires a cutoff). Both are
/// guarded by `validate_config`.
#[allow(clippy::too_many_arguments)]
fn run_tiled_dense_gcta(
    config: &GrmConfig,
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    sample_ids: &[String],
    plan: &BandPlan,
    files: &GctaPartFiles,
    storage: &dyn StorageBackend,
) -> Result<TiledGrmSummary, Box<dyn Error>> {
    let cutoff = config.relatedness_cutoff; // None for gcta-bin (full), Some for gcta-sp.
    let mut bytes = files.empty_bytes();
    let mut m_markers = 0usize;
    let mut rows_written = 0usize;

    for band in &plan.bands {
        empiroar_core::cancel::check_cancelled()?;
        let computed = build_dense_grm_band(blocks, n_samples, *band, qc, config.set_diagonal_one)?;
        m_markers = computed.m_markers;
        rows_written += computed.rows();
        if let Some(bin) = bytes.bin.as_mut() {
            bin.extend_from_slice(&output::gcta_bin_band_bytes(&computed));
        }
        if let Some(n_bin) = bytes.n_bin.as_mut() {
            n_bin.extend_from_slice(&output::gcta_n_bin_band_bytes(&computed));
        }
        if let Some(sp) = bytes.sp.as_mut() {
            sp.extend_from_slice(&output::gcta_sp_band_bytes(&computed, cutoff));
        }
        bytes.id.extend_from_slice(&output::gcta_id_band_bytes(
            sample_ids, band.start, band.end,
        ));
    }
    files.write(bytes, storage)?;

    Ok(TiledGrmSummary {
        part: plan.part,
        num_parts: plan.num_parts,
        bands_written: plan.bands.len(),
        rows_written,
        m_markers,
    })
}

/// Run the tiled sparse (screen + refine) GRM for this process's part.
///
/// Plans the part's disjoint slice of the lower-triangle band-pair grid, builds
/// the screen matrix for only the bands this part touches, screens its band
/// pairs into local candidate pairs, refines them (plus the diagonals for the
/// sample bands this part owns), and writes the retained off-diagonals +
/// diagonals to `grm/sample_set_id=<id>/grm_part=<P>/`. The full `n × m_screen`
/// screen matrix is never materialized; peak screen memory is
/// `#touched_bands · band · m_screen`.
///
/// The screen/refine kernels run on the caller's thread budget.
fn run_tiled_sparse(
    config: &GrmConfig,
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    sample_ids: &[String],
    mut part: OpenPart,
    storage: &dyn StorageBackend,
) -> Result<entities::TiledSparseGrmSummary, Box<dyn Error>> {
    let cutoff = config.relatedness_cutoff.ok_or_else(|| {
        Box::new(GrmError::InvalidInput(
            "tiled sparse requires a relatedness_cutoff".to_string(),
        )) as Box<dyn Error>
    })?;

    let plan = plan_screen_part(n_samples, config.band_size, Some(part.part()))?;

    // A part that owns no band pairs (K > #band pairs) finishes empty.
    if plan.band_pairs.is_empty() {
        part.finish(storage)?;
        return Ok(entities::TiledSparseGrmSummary {
            part: plan.part,
            num_parts: plan.num_parts,
            band_pairs: 0,
            entries_written: 0,
            diagonals_written: 0,
            m_markers: 0,
        });
    }

    // Screen: build the compact Z for the touched bands, then find this part's
    // candidate pairs (identical to the whole-matrix candidates for these
    // band pairs, since the marker selection is part-independent).
    let banded = build_banded_screen_matrix(
        blocks,
        n_samples,
        qc,
        config.num_screen_markers,
        config.screen_seed,
        plan.band,
        &plan.touched_bands,
    )?;
    let candidates = find_candidate_pairs_for_part(&banded, &plan.band_pairs, n_samples, cutoff);
    empiroar_core::cancel::check_cancelled()?;
    drop(banded);

    // Diagonal rows this part owns: expand each owned diagonal band to its
    // global sample range.
    let mut diagonal_rows: Vec<usize> = Vec::new();
    for &band_idx in &plan.diagonal_bands {
        let (start, end) = plan.band_range(band_idx, n_samples);
        diagonal_rows.extend(start..end);
    }

    // Refine only this part's candidates + owned diagonals.
    let refined = refine_candidates_partial(
        blocks,
        n_samples,
        qc,
        &candidates,
        &diagonal_rows,
        cutoff,
        config.set_diagonal_one,
    )?;

    // Assemble the part's lower-triangle cells (owned diagonals + retained
    // off-diagonals), sorted by (i, j), and write to the part directory.
    let mut rows: Vec<(usize, usize, f64)> =
        Vec::with_capacity(refined.entries.len() + refined.diagonal_rows.len());
    for (i, &v) in refined
        .diagonal_rows
        .iter()
        .zip(refined.diagonal_values.iter())
    {
        rows.push((*i, *i, v));
    }
    for e in &refined.entries {
        rows.push((e.i, e.j, e.value));
    }
    rows.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));

    part.write_cells(&rows, sample_ids, storage)?;
    part.finish(storage)?;

    Ok(entities::TiledSparseGrmSummary {
        part: plan.part,
        num_parts: plan.num_parts,
        band_pairs: plan.band_pairs.len(),
        entries_written: refined.entries.len(),
        diagonals_written: refined.diagonal_rows.len(),
        m_markers: refined.m_markers,
    })
}

/// Validate config invariants before doing any work.
fn validate_config(config: &GrmConfig) -> Result<(), Box<dyn Error>> {
    if config.block_size == 0 {
        return Err(Box::new(GrmError::InvalidInput(
            "block_size must be >= 1".to_string(),
        )));
    }
    if config.band_size == 0 {
        return Err(Box::new(GrmError::InvalidInput(
            "band_size must be >= 1".to_string(),
        )));
    }
    if config.output_formats.is_empty() {
        return Err(Box::new(GrmError::InvalidInput(
            "at least one output format must be selected".to_string(),
        )));
    }
    if config.compute_mode == GrmComputeMode::ScreenRefine {
        if config.relatedness_cutoff.is_none() {
            return Err(Box::new(GrmError::InvalidInput(
                "screen-refine requires a relatedness_cutoff".to_string(),
            )));
        }
        if config.num_screen_markers == 0 {
            return Err(Box::new(GrmError::InvalidInput(
                "num_screen_markers must be >= 1 in screen-refine mode".to_string(),
            )));
        }
    }
    // GCTA dense binary is only valid in dense mode.
    if config.output_formats.contains(&GrmOutputFormat::GctaBin)
        && config.compute_mode != GrmComputeMode::Dense
    {
        return Err(Box::new(GrmError::InvalidInput(
            "gcta-bin output requires compute_mode = dense".to_string(),
        )));
    }
    // Sparse text/parquet formats serialize a thresholded result, so a cutoff
    // must be set. Without one (dense + --no-cutoff) only gcta-bin can hold the
    // full dense matrix; catch this up front rather than failing at write time.
    if config.relatedness_cutoff.is_none() {
        if let Some(fmt) = config
            .output_formats
            .iter()
            .find(|f| f.requires_sparse_result())
        {
            return Err(Box::new(GrmError::InvalidInput(format!(
                "output format '{fmt}' needs a thresholded (sparse) result; set a \
                 relatedness_cutoff, or use gcta-bin for the full dense matrix"
            ))));
        }
    }

    // Tiled / scatter-gather constraints. Tiling engages for both dense
    // (sample-row bands) and screen-refine (band-pair grid); output may be
    // parquet, or the GCTA cat-mergeable flat formats (gcta-bin/gcta-sp) on the
    // dense path (see the grm_part block below).
    if config.grm_band_rows == 0 {
        return Err(Box::new(GrmError::InvalidInput(
            "grm_band_rows must be >= 1".to_string(),
        )));
    }
    if let Some((part, num_parts)) = config.grm_part {
        // Tiling (scatter/gather) is supported for both dense and screen-refine
        // (sparse). Dense tiles the sample-row bands; sparse tiles the
        // lower-triangle band-pair grid.
        if num_parts == 0 || part == 0 || part > num_parts {
            return Err(Box::new(GrmError::InvalidInput(format!(
                "grm_part must satisfy 1 <= P <= K (got P={part}, K={num_parts})"
            ))));
        }
        let has_parquet = config.output_formats.contains(&GrmOutputFormat::Parquet);
        let has_gcta_bin = config.output_formats.contains(&GrmOutputFormat::GctaBin);
        let has_gcta_sp = config.output_formats.contains(&GrmOutputFormat::GctaSp);
        let has_saige = config.output_formats.contains(&GrmOutputFormat::SaigeMtx);

        // SAIGE MatrixMarket carries a global `rows cols nnz` header, so its
        // parts are not cat-mergeable and it cannot be tiled. Gather the sparse
        // parquet parts with `grm gather` instead.
        if has_saige {
            return Err(Box::new(GrmError::InvalidInput(
                "grm_part tiling does not support saige-mtx (its global header is not \
                 cat-mergeable); tile to parquet or gcta-sp, or gather the parquet parts"
                    .to_string(),
            )));
        }
        // GCTA flat scatter (cat-mergeable per-part .grm.bin / .grm.sp) must not
        // be mixed with parquet in the same tiled run: they use different
        // directory conventions (flat .part_K_P.* vs Hive grm_part=<P>/).
        let has_gcta_flat = has_gcta_bin || has_gcta_sp;
        if has_gcta_flat && has_parquet {
            return Err(Box::new(GrmError::InvalidInput(
                "grm_part tiling cannot mix parquet with gcta-bin/gcta-sp (different layouts); \
                 request either parquet, or gcta-bin/gcta-sp, per run"
                    .to_string(),
            )));
        }
        if has_gcta_bin {
            // gcta-bin is the full dense lower triangle: it needs --no-cutoff.
            if config.relatedness_cutoff.is_some() {
                return Err(Box::new(GrmError::InvalidInput(
                    "gcta-bin tiling emits the full dense matrix; use --no-cutoff \
                     (drop --relatedness-cutoff) or choose gcta-sp for a thresholded GRM"
                        .to_string(),
                )));
            }
        } else if config.relatedness_cutoff.is_none() {
            // Parquet and gcta-sp both serialize a thresholded triplet.
            return Err(Box::new(GrmError::InvalidInput(
                "grm_part tiling requires a relatedness_cutoff (thresholded parquet/gcta-sp); \
                 --no-cutoff emits the full dense matrix, which only gcta-bin can hold"
                    .to_string(),
            )));
        }
    }
    Ok(())
}

/// The whole-result writes a claimed target allows.
struct WholeResultOutputs<'a> {
    formats: &'a [GrmOutputFormat],
    mode: WriteMode,
    /// The sample-set directory to delete before the parquet write: overwrite
    /// found tiled parts there, which the parquet writer's own check does not see.
    replace_tiled: Option<&'a str>,
}

/// Write the whole result in each of its formats.
///
/// Parquet applies the mode to its directory itself. The flat filesets were
/// checked against the mode before compute and are replaced whole here.
fn write_outputs(
    config: &GrmConfig,
    outputs: &WholeResultOutputs<'_>,
    storage: &dyn StorageBackend,
    sparse: Option<&entities::SparseGrmResult>,
    dense: Option<&entities::DenseGrmResult>,
) -> Result<(), Box<dyn Error>> {
    empiroar_runtime::span_block!("grm.write_output", {
        for format in outputs.formats {
            empiroar_core::cancel::check_cancelled()?;
            match format {
                GrmOutputFormat::Parquet => {
                    let s = sparse.ok_or_else(|| {
                        Box::new(GrmError::InvalidInput(
                            "parquet output requires a cutoff (sparse result); dense-only output \
                             supports gcta-bin"
                                .to_string(),
                        )) as Box<dyn Error>
                    })?;
                    if let Some(dir) = outputs.replace_tiled {
                        storage
                            .remove_dir_all(dir)
                            .map_err(|e| GrmError::Io(format!("overwrite {dir}: {e}")))?;
                    }
                    output::write_sparse_parquet(
                        s,
                        &config.output_path,
                        &config.sample_set_id,
                        outputs.mode,
                        storage,
                    )?;
                }
                GrmOutputFormat::SaigeMtx => {
                    let s = sparse.ok_or_else(|| {
                        Box::new(GrmError::InvalidInput(
                            "saige-mtx output requires a cutoff (sparse result)".to_string(),
                        )) as Box<dyn Error>
                    })?;
                    output::write_saige_mtx(
                        s,
                        &config.output_path,
                        &config.sample_set_id,
                        storage,
                    )?;
                }
                GrmOutputFormat::GctaSp => {
                    let s = sparse.ok_or_else(|| {
                        Box::new(GrmError::InvalidInput(
                            "gcta-sp output requires a cutoff (sparse result)".to_string(),
                        )) as Box<dyn Error>
                    })?;
                    output::write_gcta_sp(s, &config.output_path, &config.sample_set_id, storage)?;
                }
                GrmOutputFormat::GctaBin => {
                    let d = dense.ok_or_else(|| {
                        Box::new(GrmError::InvalidInput(
                            "gcta-bin output requires dense mode".to_string(),
                        )) as Box<dyn Error>
                    })?;
                    output::write_gcta_bin(d, &config.output_path, &config.sample_set_id, storage)?;
                }
            }
        }
        Ok::<_, Box<dyn Error>>(())
    })?;
    Ok(())
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;

    #[test]
    fn cancellation_before_grm_output_format_writes_no_table() {
        const CHILD: &str = "EMPIROAR_GRM_OUTPUT_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "grm::cancellation_tests::cancellation_before_grm_output_format_writes_no_table",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("grm");
        let config = GrmConfig::with_required_paths("unused.roar", output.to_string_lossy());
        empiroar_core::cancel::request_cancel();

        let outputs = WholeResultOutputs {
            formats: &[GrmOutputFormat::Parquet],
            mode: WriteMode::Overwrite,
            replace_tiled: None,
        };
        let err = write_outputs(
            &config,
            &outputs,
            &empiroar_storage::LocalStorageBackend::new(),
            None,
            None,
        )
        .expect_err("cancelled output scheduler");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &err.to_string()
        ));
        assert!(!output.exists());
    }
}
