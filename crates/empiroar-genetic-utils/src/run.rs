//! PCA orchestration: open repository → plan blocks → Gram (Pass A) → solve →
//! optional loadings (Pass B) → assemble + write [`PcaResult`].

use std::collections::HashSet;
use std::error::Error;

use log::{info, warn};

use empiroar_genotype_io::chromosome_request::resolve_chromosome_request;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_runtime::run_metadata::{RunReport, RunSession};
use empiroar_storage::{create_storage_backend, WriteMode, WriteModeSupport};

use crate::config::{PcaConfig, DENSE_POWER_ITERATIONS, STREAMING_POWER_ITERATIONS};
use crate::entities::{MissingnessMode, PcaError, PcaResult, PcaSolverKind, ScoreScaling};
use crate::gram::build_gram;
use crate::loadings::compute_loadings;
use crate::output::write_pca_result;
use crate::parameter_report::PcaInvocation;
use crate::run_metadata::{output_root, pca_payload, PCA_RUN};
use crate::solver::solve;
use crate::streaming::solve_streaming_randomized;

/// Execute a PCA analysis end to end and write the partitioned parquet output.
///
/// Logs the resolved-parameter banner once, after the session id is known and
/// before any input is opened. A session that cannot open still logs, with
/// the configured run id when one was supplied.
pub fn execute_pca_analysis(invocation: PcaInvocation) -> Result<PcaResult, Box<dyn Error>> {
    let config = &invocation.config;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit((), config.write_mode, "pca", "per-sample-set PCA tables")?
    .mode();
    let num_threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = invocation
        .parameter_report_with_threads(num_threads)
        .map_err(|error| format!("PCA parameter report: {error}"))?;
    let opened = RunSession::open(
        PCA_RUN,
        config.annotations.clone(),
        output_root(&config.output_path),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "pca",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("pca", Some(session.run_id().as_str()));
    session.run(
        |_| {
            let result = execute_pca_analysis_inner(config, num_threads, write_mode)?;
            let written = RunReport::ok(pca_payload(config, num_threads, Some(&result)));
            Ok((result, written))
        },
        || pca_payload(config, num_threads, None),
    )
}

fn execute_pca_analysis_inner(
    config: &PcaConfig,
    num_threads: usize,
    write_mode: WriteMode,
) -> Result<PcaResult, Box<dyn Error>> {
    if config.k == 0 {
        return Err(Box::new(PcaError::InvalidInput(
            "k must be >= 1".to_string(),
        )));
    }
    if config.block_size == 0 {
        return Err(Box::new(PcaError::InvalidInput(
            "block_size must be >= 1".to_string(),
        )));
    }
    // Pass B (loadings) always uses the mean-impute normalization, so its
    // loadings would not match per-pair eigenvectors and would break
    // pc_project (which assumes Hail mean-impute). Reject the combination.
    if config.compute_loadings && config.missingness_mode == MissingnessMode::PerPair {
        return Err(Box::new(PcaError::InvalidInput(
            "--loadings is incompatible with --missingness per-pair; loadings use the \
             mean-impute normalization and would not match the per-pair eigenvectors. \
             Use --missingness mean-impute (the default) to emit loadings."
                .to_string(),
        )));
    }
    let started = std::time::Instant::now();

    // --- Open repository + resolve the sample subset --------------------
    let (repo, effective_sample_ids) = empiroar_runtime::span_block!("pca.open_repository", {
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
                    return Err(Box::new(PcaError::InvalidInput(
                        "none of the requested sample ids are present in the dataset".to_string(),
                    )));
                }
                if filtered.len() < requested.len() {
                    warn!(
                        "{} of {} requested sample ids were not found in the dataset and were \
                         dropped (check for id typos / formatting)",
                        requested.len() - filtered.len(),
                        requested.len()
                    );
                }
                filtered
            }
            None => master.clone(),
        };
        info!(
            "PCA sample subset: {} of {} dataset samples",
            effective.len(),
            master.len()
        );
        Ok::<_, Box<dyn Error>>((repo, effective))
    })?;

    let n_samples = effective_sample_ids.len();
    if config.k > n_samples {
        return Err(Box::new(PcaError::InvalidInput(format!(
            "k ({}) must not exceed the number of samples ({n_samples})",
            config.k
        ))));
    }

    // --- Plan blocks (sample filter + variant selection pushed down) ----
    let blocks = empiroar_runtime::span_block!("pca.plan_blocks", {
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
        // segment is decoded unfiltered), row groups holding none of the
        // selection are dropped at plan time, and `block_size` stays exact. No
        // effect without a variant-id set.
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
        info!("PCA planned {} variant block(s)", blocks.len());
        Ok::<_, Box<dyn Error>>(blocks)
    })?;

    // --- Engine selection: in-memory Gram vs Gram-free streaming --------
    // Stream when explicitly requested, or (auto) when the n×n Gram would
    // exceed the configured budget. Streaming is randomized + mean-impute only.
    let gram_bytes = 8.0 * (n_samples as f64) * (n_samples as f64);
    let auto_stream = gram_bytes > config.max_gram_gb * 1024.0 * 1024.0 * 1024.0;
    let use_streaming = config.gram_free.unwrap_or(auto_stream);

    // Resolve the engine-aware power-iteration count. The dense Gram path can
    // afford many cheap iterations (they multiply the small in-memory matrix),
    // but each streaming iteration is a full re-stream + re-normalize pass, so
    // the streaming engine uses a low default unless the user set one.
    let q_iterations = config.q_iterations.unwrap_or(if use_streaming {
        STREAMING_POWER_ITERATIONS
    } else {
        DENSE_POWER_ITERATIONS
    });
    info!(
        "PCA power iterations: {} ({})",
        q_iterations,
        if config.q_iterations.is_some() {
            "user-specified"
        } else if use_streaming {
            "engine default: streaming"
        } else {
            "engine default: dense"
        }
    );

    if use_streaming {
        if config.missingness_mode != MissingnessMode::MeanImpute {
            return Err(Box::new(PcaError::InvalidInput(
                "gram-free streaming PCA supports only --missingness mean-impute".to_string(),
            )));
        }
        // The streaming engine is inherently randomized — it never forms the
        // dense Gram the exact solver needs.
        if config.solver == PcaSolverKind::Exact {
            if config.gram_free == Some(true) {
                // Explicit contradiction: the user forced streaming AND exact.
                return Err(Box::new(PcaError::InvalidInput(
                    "--gram-free requires the randomized solver (exact needs the dense Gram)"
                        .to_string(),
                )));
            }
            // Auto-selected streaming (the n×n Gram exceeds --max-gram-gb). The
            // exact dense solver is infeasible at this scale, so we proceed with
            // the streaming randomized engine — but say so loudly rather than
            // silently returning approximate eigenpairs under solver=exact.
            warn!(
                "the n×n Gram would be {:.1} GB (> --max-gram-gb {:.1}); the exact solver \
                 cannot stream, so this run uses the Gram-free randomized engine. Pass \
                 --solver randomized to silence this, or raise --max-gram-gb / pass \
                 --no-gram-free to force the dense exact solver.",
                gram_bytes / 1024.0 / 1024.0 / 1024.0,
                config.max_gram_gb
            );
        }
    }

    let total_planned_variants: usize = blocks.iter().map(|b| b.total_variants).sum();
    let (decomposition, m, kept_variant_ids) = if use_streaming {
        info!(
            "PCA engine: Gram-free streaming randomized (n={}, Gram would be {:.1} GB)",
            n_samples,
            gram_bytes / 1024.0 / 1024.0 / 1024.0
        );
        // BLAS threading is process policy, not engine-local: the run
        // funnels apply the resolved `blas.threads` through the checked
        // owner (`empiroar::blas::configure_blas_policy_checked`) before
        // this function. Default `auto` is one inner BLAS thread for both
        // the Gram-free engine and the dense engine, so the choice made
        // after the dataset opens cannot change the process policy. An env
        // pin is redundant on sequential MKL,
        // unverifiable through Accelerate's model query, and effective on
        // OpenBLAS only before its one-time initialization.
        let out = empiroar_runtime::span_block!("pca.streaming_solve", {
            solve_streaming_randomized(
                &blocks,
                n_samples,
                config.k,
                config.oversampling,
                q_iterations,
                config.random_seed,
                None,
                num_threads,
            )
        })?;
        info!(
            "PCA streaming solve ({})",
            monomorphic_tally(total_planned_variants, out.m)
        );
        (out.decomposition, out.m, out.kept_variant_ids)
    } else {
        // --- Pass A: Gram ------------------------------------------------
        let gram_out = empiroar_runtime::span_block!("pca.build_gram", {
            build_gram(&blocks, n_samples, config.missingness_mode)
        })?;
        info!(
            "PCA Gram assembled ({})",
            monomorphic_tally(total_planned_variants, gram_out.m)
        );

        // --- Solve -------------------------------------------------------
        let decomposition = empiroar_runtime::span_block!("pca.solve", {
            solve(
                &gram_out.gram,
                config.k,
                config.solver,
                config.oversampling,
                q_iterations,
                config.random_seed,
            )
        })?;
        (decomposition, gram_out.m, gram_out.kept_variant_ids)
    };

    empiroar_core::cancel::check_cancelled()?;

    // --- Scores ----------------------------------------------------------
    let mut scores = decomposition.eigenvectors.clone();
    if config.score_scaling == ScoreScaling::Scaled {
        for j in 0..scores.ncols() {
            let s = decomposition.singular_values[j];
            scores.column_mut(j).mapv_inplace(|v| v * s);
        }
    }

    // --- Pass B: loadings (optional) ------------------------------------
    let (loadings, variant_ids, loadings_af) = if config.compute_loadings {
        empiroar_core::cancel::check_cancelled()?;
        let out = empiroar_runtime::span_block!("pca.compute_loadings", {
            compute_loadings(
                &blocks,
                n_samples,
                &decomposition.eigenvectors,
                &decomposition.singular_values,
                m,
                &kept_variant_ids,
            )
        })?;
        (Some(out.loadings), Some(out.variant_ids), Some(out.af))
    } else {
        (None, None, None)
    };

    let result = PcaResult {
        eigenvalues: decomposition.eigenvalues,
        scores,
        loadings,
        sample_ids: effective_sample_ids,
        variant_ids,
        loadings_af,
        n_variants_used: m,
    };

    // --- Write -----------------------------------------------------------
    empiroar_core::cancel::check_cancelled()?;
    empiroar_runtime::span_block!("pca.write_output", {
        // Remote output roots consume the accepted storage policy.
        let storage = create_storage_backend(config.output_path.trim_end_matches('/'))
            .map_err(|e| -> Box<dyn Error> { e })?;
        write_pca_result(
            &result,
            &config.output_path,
            &config.sample_set_id,
            write_mode,
            storage.as_ref(),
        )?;
        Ok::<_, Box<dyn Error>>(())
    })?;

    let top_evals: Vec<String> = result
        .eigenvalues
        .iter()
        .take(5)
        .map(|v| format!("{v:.4}"))
        .collect();
    info!(
        "Genetic PCA completed in {:.2?}: {} PCs over {} samples (top eigenvalues=[{}]) -> {}",
        started.elapsed(),
        result.eigenvalues.len(),
        n_samples,
        top_evals.join(", "),
        config.output_path
    );
    Ok(result)
}

/// Planned variants that never reach the decomposition were dropped as monomorphic
/// (zero variance under the chosen missingness mode); no other filter runs between
/// the block plan and the Gram/streaming pass.
fn monomorphic_tally(planned: usize, kept: usize) -> empiroar_runtime::filter_tally::FilterTally {
    empiroar_runtime::filter_tally::FilterTally::new("variants", planned)
        .excluded("monomorphic", planned.saturating_sub(kept))
        .with_remaining(kept)
}

#[cfg(test)]
mod tests {
    use super::monomorphic_tally;

    #[test]
    fn monomorphic_tally_reports_the_dropped_variants() {
        assert_eq!(
            monomorphic_tally(1_000, 940).to_string(),
            "1000 variants loaded; 60 excluded by monomorphic; 940 remaining"
        );
    }

    #[test]
    fn monomorphic_tally_omits_the_step_when_nothing_is_dropped() {
        assert_eq!(monomorphic_tally(5, 5).to_string(), "5 variants loaded");
    }
}
