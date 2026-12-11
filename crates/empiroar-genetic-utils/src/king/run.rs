//! KING-robust orchestration: open repository → plan blocks → accumulate → write.

use std::collections::HashSet;
use std::error::Error;

use log::{info, warn};

use empiroar_genotype_io::chromosome_request::resolve_chromosome_request;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_storage::{create_storage_backend, WriteModeSupport};

use crate::king::accumulator::{accumulator_for, PairCountAccumulator};
use crate::king::config::KingConfig;
use crate::king::entities::{
    pair_passes_restriction, KingError, KingResult, KingTableRow, KING_DENSE_MAX_SAMPLES,
};
use crate::king::kernel::pair_index;
use crate::king::output::{begin_king_table, write_cutoff_from_edges, write_king_outputs};
use crate::king::sparse_scan::ClassifiedGenotypes;
use crate::king::stripe::{
    min_stripe_row_bytes, resident_genotype_bytes, scan_stripes_classified, EmitPolicy, StripeEmit,
};

/// Execute a KING-robust analysis end to end and write the selected tables.
pub fn execute_king(
    config: KingConfig,
    _run_id: Option<String>,
) -> Result<KingResult, Box<dyn Error>> {
    validate_config(&config)?;
    WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit((), config.write_mode, "king", "KING output tables")?;

    let num_threads = config.num_threads.unwrap_or_else(num_cpus::get);

    let (repo, effective_sample_ids) = empiroar_runtime::span_block!("king.open_repository", {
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
                    return Err(Box::new(KingError::InvalidInput(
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
            "KING sample subset: {} of {} dataset samples",
            effective.len(),
            master.len()
        );
        Ok::<_, Box<dyn Error>>((repo, effective))
    })?;

    let n_samples = effective_sample_ids.len();
    if n_samples == 0 {
        return Err(Box::new(KingError::InvalidInput(
            "sample subset is empty".to_string(),
        )));
    }

    let blocks = empiroar_runtime::span_block!("king.plan_blocks", {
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
        let selection_plan = if chromosome_filter.is_some() || config.variants.is_some() {
            Some(VariantSelectionPlan::new(
                chromosome_filter,
                Vec::new(),
                config.variants.clone(),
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
            .count_selected_variants(config.variants.is_some());
        let blocks = repo.plan_blocks(&request)?;
        info!("KING planned {} variant block(s)", blocks.len());
        Ok::<_, Box<dyn Error>>(blocks)
    })?;

    let floor = scan_floor(&config, n_samples)?;
    // A finite floor with no matrix uses the stripe engine: classify once,
    // score a budget-sized slice, emit, reuse the buffer. The square slab
    // and the pre-count decode pass are not used on this path.
    let mut table_already_written = false;
    let mut cutoff_edges: Option<Vec<(u32, u32)>> = None;
    let (rows, triangle, n_variants_used) = if let Some(floor) = floor {
        let budget = pair_budget_bytes(config.pair_budget_mib, n_samples)?;
        info!(
            "KING stripe scan: floor={floor}, budget={} MiB, samples={n_samples}",
            budget / (1024 * 1024)
        );
        let mut classified = ClassifiedGenotypes::new(n_samples);
        let mut n_variants_used = 0usize;
        for block in &blocks {
            empiroar_core::cancel::check_cancelled()?;
            if is_non_autosome_chrom(&block.chromosome) {
                continue;
            }
            let variants =
                ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                    KingError::Io(format!("failed to load block {}: {e}", block.block_index))
                })?;
            let autosomal: Vec<_> = variants
                .into_iter()
                .filter(|g| !is_non_autosome(&g.variant_id))
                .collect();
            if autosomal.is_empty() {
                continue;
            }
            classified.ingest(&autosomal)?;
            n_variants_used += autosomal.len();
        }
        if n_variants_used == 0 {
            return Err(Box::new(KingError::NoVariantsAfterFilter));
        }
        info!(
            "KING classified: dense={}, sparse={}, variants={n_variants_used}",
            classified.n_dense(),
            classified.n_sparse()
        );
        // A cutoff keeps `(u32, u32)` edges, not table rows. The table streams
        // unless the caller asked to retain rows. A remote table pushes batches
        // into the writer; collecting and then discarding those rows would
        // write an empty table.
        let collect_rows = config.retain_rows;
        let edge_budget = config.king_cutoff.map(|_| {
            budget
                .saturating_sub(resident_genotype_bytes(&classified))
                .saturating_sub(min_stripe_row_bytes(n_samples))
        });
        let policy = EmitPolicy {
            collect_rows,
            edge_cutoff: config.king_cutoff,
            edge_budget_bytes: edge_budget.unwrap_or(0),
            // Floor may be the cutoff when it is below the table filter. The
            // table sink applies the table filter itself so those pairs stay
            // available as edges and out of `king/`.
            table_filter: config.table_filter.filter(|_| !collect_rows),
        };
        // Remote output roots consume the accepted storage policy.
        let storage = create_storage_backend(config.output_path.trim_end_matches('/'))
            .map_err(|e| -> Box<dyn Error> { e })?;
        let mut table_writer = if !config.make_table || collect_rows {
            None
        } else {
            begin_king_table(&config, storage.as_ref())
                .map_err(|e| -> Box<dyn Error> { Box::new(e) })?
        };
        let part_dir = table_writer
            .as_ref()
            .and_then(crate::king::output::local_table_dir)
            .map(str::to_string);
        if part_dir.is_some() {
            if let Some(writer) = table_writer.as_mut() {
                writer.discard_placeholder();
            }
        }
        let scan = if let Some(dir) = part_dir.as_deref() {
            scan_stripes_classified(
                &classified,
                floor,
                budget,
                StripeEmit::Parts {
                    dir,
                    sample_ids: &effective_sample_ids,
                    report_counts: config.report_counts,
                    restriction: config.pair_restriction,
                    policy,
                },
            )
            .map_err(|e| -> Box<dyn Error> { Box::new(e) })?
        } else if let Some(writer) = table_writer.as_mut() {
            scan_stripes_classified(
                &classified,
                floor,
                budget,
                StripeEmit::Writer {
                    writer,
                    sample_ids: &effective_sample_ids,
                    restriction: config.pair_restriction,
                    policy,
                },
            )
            .map_err(|e| -> Box<dyn Error> { Box::new(e) })?
        } else {
            scan_stripes_classified(&classified, floor, budget, StripeEmit::Collect { policy })
                .map_err(|e| -> Box<dyn Error> { Box::new(e) })?
        };
        drop(classified);
        let mut rows = scan.rows;
        // Parts and Writer already applied the restriction. Collect has not.
        if part_dir.is_none() && table_writer.is_none() {
            rows.retain(|r| {
                pair_passes_restriction(
                    config.pair_restriction,
                    &effective_sample_ids[r.i],
                    &effective_sample_ids[r.j],
                )
            });
        }
        let retained = if part_dir.is_some() || table_writer.is_some() {
            scan.retained
        } else {
            rows.len()
        };
        info!(
            "KING stripe scan: stripes={}, dense={}, sparse={}, resident={} MiB, retained={}, cutoff_edges={}",
            scan.stripes,
            scan.n_dense,
            scan.n_sparse,
            scan.resident_bytes / (1024 * 1024),
            retained,
            scan.edges.len()
        );
        if part_dir.is_some() {
            drop(table_writer);
            table_already_written = true;
            info!("KING table written as part files, {} row(s)", retained);
        } else if let Some(writer) = table_writer {
            let written = writer
                .finish(storage.as_ref())
                .map_err(|e| -> Box<dyn Error> { Box::new(e) })?;
            table_already_written = true;
            info!("KING table streamed {written} row(s)");
        }
        if config.king_cutoff.is_some() {
            cutoff_edges = Some(scan.edges);
        }
        let kept = if config.retain_rows { rows } else { Vec::new() };
        (kept, None, n_variants_used)
    } else {
        let mut acc = accumulator_for(n_samples, config.force_dense);
        let mut n_variants_used = 0usize;
        for block in &blocks {
            empiroar_core::cancel::check_cancelled()?;
            let variants =
                ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                    KingError::Io(format!("failed to load block {}: {e}", block.block_index))
                })?;
            for geno in variants {
                if is_non_autosome(&geno.variant_id) {
                    continue;
                }
                n_variants_used += 1;
                acc.accumulate_variant(&geno);
            }
        }
        if n_variants_used == 0 {
            return Err(Box::new(KingError::NoVariantsAfterFilter));
        }
        let (n_sparse, n_dense) = acc.path_counts();
        info!("KING accumulator paths: {n_sparse} sparse, {n_dense} dense");
        let acc = acc.finish();
        let mut rows = Vec::new();
        for i in 1..n_samples {
            for j in 0..i {
                if !pair_passes_restriction(
                    config.pair_restriction,
                    &effective_sample_ids[i],
                    &effective_sample_ids[j],
                ) {
                    continue;
                }
                rows.push(KingTableRow {
                    i,
                    j,
                    counts: acc[pair_index(i, j)],
                });
            }
        }
        (rows, Some(acc), n_variants_used)
    };

    empiroar_runtime::span_block!("king.write_output", {
        // Remote output roots consume the accepted storage policy.
        let storage = create_storage_backend(config.output_path.trim_end_matches('/'))
            .map_err(|e| -> Box<dyn Error> { e })?;
        let mut write_config = config.clone();
        if table_already_written {
            write_config.make_table = false;
        }
        if cutoff_edges.is_some() {
            // Stripe path already filtered `kinship > cutoff`. The triangle
            // walk would see an empty row vec and write an all-kept cutoff.
            write_config.king_cutoff = None;
        }
        write_king_outputs(
            &write_config,
            &effective_sample_ids,
            triangle.as_deref(),
            &rows,
            storage.as_ref(),
        )?;
        if let Some(edges) = cutoff_edges.as_deref() {
            write_cutoff_from_edges(&config, &effective_sample_ids, edges, storage.as_ref())?;
        }
        Ok::<_, Box<dyn Error>>(())
    })?;

    info!(
        "KING completed over {} samples, {} in-memory pair(s), {} variant(s)",
        n_samples,
        rows.len(),
        n_variants_used
    );

    Ok(KingResult {
        sample_ids: effective_sample_ids,
        rows,
        n_variants_used,
    })
}

/// PLINK 2 KING uses autosomes only. Skip chrX / chrY / chrM when the id is
/// CPRA-shaped; unparseable ids are kept (opaque labels, including tests).
fn is_non_autosome(variant_id: &str) -> bool {
    let Some(parsed) = empiroar_core::variant_id::parse(variant_id) else {
        return false;
    };
    matches!(
        empiroar_core::chromosome::canonical(&parsed.chrom).as_deref(),
        Some("chrX") | Some("chrY") | Some("chrM")
    )
}

/// Floor for the stripe engine. `None` keeps the triangle path.
///
/// `--make-king` always needs the triangle. A table or cutoff above
/// [`KING_DENSE_MAX_SAMPLES`] needs a floor.
fn scan_floor(config: &KingConfig, n: usize) -> Result<Option<f64>, Box<dyn Error>> {
    if config.force_dense || config.make_matrix {
        if n > KING_DENSE_MAX_SAMPLES {
            return Err(Box::new(KingError::TriangleTooLarge {
                n,
                cap: KING_DENSE_MAX_SAMPLES,
            }));
        }
        return Ok(None);
    }
    let floor = match (config.table_filter, config.king_cutoff) {
        (Some(t), Some(c)) => Some(t.min(c)),
        (Some(t), None) => Some(t),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    if floor.is_none() && n > KING_DENSE_MAX_SAMPLES {
        return Err(Box::new(KingError::TriangleTooLarge {
            n,
            cap: KING_DENSE_MAX_SAMPLES,
        }));
    }
    Ok(floor)
}

fn pair_budget_bytes(explicit_mib: Option<usize>, _n: usize) -> Result<usize, Box<dyn Error>> {
    let bytes = match explicit_mib {
        Some(0) => {
            return Err(Box::new(KingError::InvalidInput(
                "--king-memory-mib must be > 0".to_string(),
            )));
        }
        Some(mib) => mib.saturating_mul(1024 * 1024),
        None => {
            let usable = empiroar_runtime::run_metadata::detect_usable_ram_bytes().unwrap_or(0);
            let auto = (usable / 4).max(2048 * 1024 * 1024);
            let cap = if usable == 0 { auto } else { auto.min(usable) };
            cap as usize
        }
    };
    Ok(bytes)
}

fn is_non_autosome_chrom(chromosome: &str) -> bool {
    matches!(
        empiroar_core::chromosome::canonical(chromosome).as_deref(),
        Some("chrX") | Some("chrY") | Some("chrM")
    )
}

fn validate_config(config: &KingConfig) -> Result<(), Box<dyn Error>> {
    if config.block_size == 0 {
        return Err(Box::new(KingError::InvalidInput(
            "block_size must be >= 1".to_string(),
        )));
    }
    Ok(())
}

#[cfg(test)]
mod floor_tests {
    use super::*;

    fn config() -> KingConfig {
        KingConfig::with_required_paths("/tmp/g", "/tmp/o")
    }

    #[test]
    fn unfiltered_above_cap_is_refused() {
        let err = scan_floor(&config(), KING_DENSE_MAX_SAMPLES + 1).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("20000"), "{msg}");
        assert!(msg.contains("--king-table-filter"), "{msg}");
    }

    #[test]
    fn unfiltered_at_cap_stays_on_the_triangle() {
        assert_eq!(scan_floor(&config(), KING_DENSE_MAX_SAMPLES).unwrap(), None);
    }

    #[test]
    fn filter_selects_the_related_scan_below_and_above_the_cap() {
        let mut c = config();
        c.table_filter = Some(0.0442);
        assert_eq!(scan_floor(&c, 8).unwrap(), Some(0.0442));
        assert_eq!(
            scan_floor(&c, KING_DENSE_MAX_SAMPLES + 1).unwrap(),
            Some(0.0442)
        );
    }

    #[test]
    fn matrix_above_cap_is_refused_even_with_a_filter() {
        let mut c = config();
        c.make_matrix = true;
        c.table_filter = Some(0.0442);
        let err = scan_floor(&c, KING_DENSE_MAX_SAMPLES + 1).unwrap_err();
        assert!(err.to_string().contains("--make-king"), "{}", err);
    }

    #[test]
    fn cutoff_and_filter_use_the_lower_floor() {
        let mut c = config();
        c.make_table = true;
        c.table_filter = Some(0.1);
        c.king_cutoff = Some(0.0442);
        assert_eq!(scan_floor(&c, 8).unwrap(), Some(0.0442));
    }
}
