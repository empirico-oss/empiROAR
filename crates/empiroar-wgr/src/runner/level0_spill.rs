//! Low-mem Level 0 spill paths, prefetch scheduling, and arena cap.
//!
//! Sibling of `crate::level0_spill`, which owns the spill file format. This
//! module owns the runner's path layout, prefetch map, and malloc-arena cap.

use crate::entities::WgrError;
use crate::loco_generator::{CompactPredictionBlock, Level0BlockResult};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::block_prefetch::{
    DecodeExecutor, PrefetchConfig, PrefetchingBlockScanner,
};
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, GenotypeRepository, ParquetGenotypeRepository,
};
use log::warn;
use std::collections::HashMap;
use std::path::Path;

pub(super) fn parquet_genotype_repository(
    genotype_repo: &dyn GenotypeRepository,
) -> Result<&ParquetGenotypeRepository, WgrError> {
    genotype_repo
        .as_any()
        .downcast_ref::<ParquetGenotypeRepository>()
        .ok_or_else(|| {
            WgrError::IntegrationError(
                "Cannot access ParquetGenotypeRepository metadata".to_string(),
            )
        })
}

/// Resolves CLI/config `prefetch_depth` to a scanner channel depth.
///
/// `None` keeps the `par_iter` over blocks. Auto (`0`) is `par_iter` until
/// measured timings say otherwise; a later one-line change can flip
/// `0` to `Some(threads.min(4).max(1))` without touching call sites.
pub(super) fn resolved_wgr_level0_prefetch_depth(
    prefetch_depth: usize,
    threads: usize,
) -> Option<usize> {
    let _ = threads;
    match prefetch_depth {
        0 | 1 => None,
        depth => Some(depth),
    }
}

/// Spill paths for one low-mem Level 0 pass, keyed by phenotype id.
pub(crate) struct LowMemLevel0 {
    pub(crate) spill_paths: HashMap<String, std::path::PathBuf>,
    #[allow(dead_code)]
    pub(crate) n_union: usize,
    #[allow(dead_code)]
    pub(crate) n_lambdas: usize,
    pub(crate) block_count: u64,
    pub(crate) spill_bytes: u64,
    pub(crate) genotype_scans: u64,
    pub(crate) live_block_high_water_bytes: u64,
    pub(crate) spill_dir: std::path::PathBuf,
}

pub(super) fn sanitize_spill_file_name(phenotype_id: &str) -> String {
    let mut name = phenotype_id
        .chars()
        .map(|ch| match ch {
            '/' | '\\' | '\0' => '_',
            other => other,
        })
        .collect::<String>();
    if name.is_empty() || name == "." || name == ".." {
        name = "phenotype".to_string();
    }
    name
}

/// Spill file for invocation index `index`.
///
/// Level 1 looks the path up by phenotype id. The index keeps two ids that
/// sanitize to the same suffix from sharing a file. The suffix is readable
/// only.
pub(super) fn spill_file_path(
    run_dir: &Path,
    index: usize,
    phenotype_id: &str,
) -> std::path::PathBuf {
    run_dir.join(format!(
        "{index:04}_{}.spill",
        sanitize_spill_file_name(phenotype_id)
    ))
}

/// Level 1 path for one phenotype. A missing id is an error. Extra spill
/// keys are ignored so a trait skipped after Level 0 does not attach
/// another trait's file and does not fail the traits that did finish.
pub(super) fn level1_spill_path<'a>(
    spill_paths: &'a HashMap<String, std::path::PathBuf>,
    phenotype_id: &str,
) -> Result<&'a std::path::Path, WgrError> {
    spill_paths
        .get(phenotype_id)
        .map(std::path::PathBuf::as_path)
        .ok_or_else(|| {
            WgrError::ConfigError(format!(
                "--low-mem Level 1 has no spill for phenotype {phenotype_id}"
            ))
        })
}

/// Decoded block plus the plan indices Level 0 compute needs after the scanner.
pub(super) struct PrefetchedLevel0Block {
    pub(super) block_index: usize,
    pub(super) global_start_snp: usize,
    pub(super) global_end_snp: usize,
    pub(super) variants: Vec<ETXRoaringGenotype>,
}

/// Prefetch decode on a dedicated producer; the caller thread feeds a bounded
/// job queue while dedicated OS-thread workers run compute up to `max_in_flight`.
///
/// Decode runs on a 2-thread pool of its own. `process_block_from_metadata`
/// still starts a `par_iter`, and `install` keeps that `par_iter` on the
/// dedicated pool. Compute stays on OS threads for the same reason it always
/// did: parking it on `rayon::scope` would occupy the global pool, which the
/// depth 0/1 `par_iter` kill switch still joins. Decode errors fail the run
/// and discard partial results. Yield order after sort is plan order.
pub(super) fn map_prefetched_blocks<T, R, D, C>(
    blocks: Vec<BlockMetadata>,
    depth: usize,
    max_in_flight: usize,
    decode: D,
    compute: C,
) -> Result<Vec<R>, WgrError>
where
    T: Send + 'static,
    R: Send,
    D: Fn(&BlockMetadata) -> Result<T, Box<dyn std::error::Error + Send + Sync>>
        + Send
        + Sync
        + 'static,
    C: Fn(T) -> Result<R, WgrError> + Sync,
{
    let prefetch = PrefetchConfig::try_new(depth, 1, DecodeExecutor::Dedicated { threads: 2 })
        .map_err(|e| WgrError::ConfigError(format!("invalid Level 0 prefetch config: {e}")))?;
    let mut scanner = PrefetchingBlockScanner::spawn(blocks, prefetch, decode);

    let max_in_flight = max_in_flight.max(1);
    let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<(usize, T)>(max_in_flight);
    let job_rx = std::sync::Arc::new(std::sync::Mutex::new(job_rx));
    let (out_tx, out_rx) = std::sync::mpsc::channel::<Result<(usize, R), WgrError>>();

    let mut submitted = 0usize;
    let mut fatal: Option<WgrError> = None;

    // OS threads, not rayon::scope: the depth 0/1 kill switch still joins
    // the global pool, and occupying it deadlocks that path.
    std::thread::scope(|scope| {
        let compute = &compute;
        for _ in 0..max_in_flight {
            let job_rx = std::sync::Arc::clone(&job_rx);
            let out_tx = out_tx.clone();
            scope.spawn(move || loop {
                let next = {
                    let rx = job_rx
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    rx.recv()
                };
                match next {
                    Ok((order, item)) => {
                        let result = compute(item).map(|value| (order, value));
                        if out_tx.send(result).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            });
        }

        loop {
            match scanner.recv() {
                Ok(None) => break,
                Ok(Some(Ok(item))) => {
                    let order = submitted;
                    submitted += 1;
                    if job_tx.send((order, item)).is_err() {
                        fatal = Some(WgrError::IntegrationError(
                            "Level 0 compute workers ended early".to_string(),
                        ));
                        break;
                    }
                }
                Ok(Some(Err(err))) => {
                    fatal = Some(WgrError::InvalidInput(format!(
                        "Failed to load block {}: {}",
                        err.block_index, err.message
                    )));
                    break;
                }
                Err(cancelled) => {
                    fatal = Some(cancelled.into());
                    break;
                }
            }
        }
        drop(job_tx);
        drop(out_tx);
    });
    drop(scanner);

    if let Some(err) = fatal {
        while out_rx.recv().is_ok() {}
        return Err(err);
    }

    let mut ordered = Vec::with_capacity(submitted);
    for _ in 0..submitted {
        match out_rx.recv() {
            Ok(Ok(pair)) => ordered.push(pair),
            Ok(Err(err)) => return Err(err),
            Err(_) => {
                return Err(WgrError::IntegrationError(
                    "Level 0 compute worker ended early".to_string(),
                ));
            }
        }
    }
    ordered.sort_by_key(|(order, _)| *order);
    Ok(ordered.into_iter().map(|(_, value)| value).collect())
}

pub(super) fn local_level0_spill_dir(output: &str) -> Result<std::path::PathBuf, WgrError> {
    if empiroar_storage::is_remote(output) {
        return Err(WgrError::ConfigError(
            "--low-mem spill requires a local output directory".to_string(),
        ));
    }
    Ok(Path::new(output.trim_end_matches('/')).join(".level0-spill"))
}

/// One cohort's spill directory. Cohorts share `run_id`, so the sample set
/// is part of the path. A later cohort must not truncate or remove an earlier
/// cohort's retained files.
pub(super) fn level0_spill_run_dir(
    spill_parent: &Path,
    run_id: &str,
    sample_set_id: &str,
) -> std::path::PathBuf {
    spill_parent
        .join(run_id)
        .join(sanitize_spill_file_name(sample_set_id))
}

/// `--low-mem` policy: two malloc arenas cover the trait loop. Call it
/// before the process thread pool starts. See
/// [`empiroar_runtime::allocator::cap_malloc_arenas`].
pub fn cap_low_mem_malloc_arenas() {
    const LOW_MEM_ARENAS: std::num::NonZeroU16 = std::num::NonZeroU16::new(2).unwrap();
    empiroar_runtime::allocator::cap_malloc_arenas(LOW_MEM_ARENAS);
}

pub(super) fn level0_block_from_owned_ridge(
    chromosome: &str,
    block_idx: usize,
    global_start_snp: usize,
    global_end_snp: usize,
    n_variants: usize,
    block_time: u128,
    result: crate::loco_generator::MultiPhenotypeBlockResult,
) -> Level0BlockResult {
    Level0BlockResult {
        block_info: crate::loco_generator::Level0Block {
            chromosome: chromosome.to_string(),
            block_index: block_idx,
            start_snp: global_start_snp,
            end_snp: global_end_snp,
            n_snps: n_variants,
        },
        predictions: CompactPredictionBlock::new(
            result.prediction_row_indices,
            result.predictions,
            result.n_union_samples,
        ),
        block_duration_ms: block_time,
        phenotype_level0_time_ms: result.phenotype_time_ms,
        gram_matrix_time_ms: result.gram_time_ms,
        preprocess_time_ms: result.preprocess_time_ms,
        shared_preprocess_time_ms: result.shared_preprocess_time_ms,
        shared_gram_time_ms: result.shared_gram_time_ms,
    }
}

pub(super) fn log_level0_spill_retained(spill_dir: Option<&Path>) {
    if let Some(spill_dir) = spill_dir {
        warn!(
            "level0_spill retained at {} after a failed run",
            spill_dir.display()
        );
    }
}

pub(super) fn remap_bitmap(
    bitmap: &croaring::Bitmap,
    sample_filter: &empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter,
) -> croaring::Bitmap {
    let mapping = sample_filter.index_mapping();
    let mut remapped = croaring::Bitmap::new();
    for index in bitmap.iter() {
        let mapped = mapping.get(index as usize).copied().unwrap_or(u32::MAX);
        if mapped != empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter::DROPPED {
            remapped.add(mapped);
        }
    }
    remapped
}

pub(super) fn level0_decode_scope(
    genotype_repo: &dyn GenotypeRepository,
    master_sample_ids: &[String],
) -> Result<croaring::Bitmap, WgrError> {
    let repo = parquet_genotype_repository(genotype_repo)?;
    let mut kept = croaring::Bitmap::new();
    for sample_id in master_sample_ids {
        if let Some(index) = repo.sample_index().get_index(sample_id) {
            kept.add(index);
        }
    }
    Ok(union_decode_scope(&[&kept]))
}

pub(super) fn parquet_genotype_coding(
    genotype_repo: &dyn GenotypeRepository,
) -> Result<DatasetGenotypeCoding, WgrError> {
    let repo = parquet_genotype_repository(genotype_repo)?;
    Ok(DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    ))
}

#[cfg(test)]
pub(crate) mod spill_path_tests {
    use super::spill_file_path;
    use std::collections::HashSet;
    use std::path::Path;

    #[test]
    fn indexed_spill_names_do_not_collide_after_sanitizing() {
        let run_dir = Path::new("/tmp/spill-run");
        let ids = ["a/b", "a\\b", "a:b", "a b", ""];
        let paths: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(index, id)| spill_file_path(run_dir, index, id))
            .collect();
        let unique: HashSet<_> = paths.iter().collect();
        assert_eq!(unique.len(), ids.len());
        assert_ne!(paths[0], paths[1]);
        assert_ne!(paths[2], paths[3]);
        assert_ne!(paths[2], paths[0]);
        assert_ne!(paths[3], paths[1]);
        for (index, path) in paths.iter().enumerate() {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .expect("name");
            assert!(name.starts_with(&format!("{index:04}_")), "{name}");
            assert!(name.ends_with(".spill"), "{name}");
            assert!(name.len() > format!("{index:04}_.spill").len(), "{name}");
        }
    }

    /// A skipped id must not receive the next trait's file. Lookup is by
    /// phenotype id, and an extra spill key does not fail the remaining ids.
    #[test]
    fn level1_pairs_spill_by_phenotype_id_when_an_id_is_skipped() {
        use super::level1_spill_path;
        use std::collections::HashMap;

        let run_dir = Path::new("/tmp/spill-run");
        let fitted = ["trait_a", "skipped", "trait_b"];
        let mut spill_paths = HashMap::new();
        for (index, id) in fitted.iter().enumerate() {
            spill_paths.insert((*id).to_string(), spill_file_path(run_dir, index, id));
        }
        let entries = ["trait_b", "trait_a"];
        let paired: Vec<_> = entries
            .iter()
            .map(|id| {
                level1_spill_path(&spill_paths, id)
                    .unwrap_or_else(|_| panic!("spill for {id}"))
                    .to_path_buf()
            })
            .collect();
        assert_eq!(paired[0], spill_paths["trait_b"]);
        assert_eq!(paired[1], spill_paths["trait_a"]);
        assert_ne!(paired[0], spill_paths["skipped"]);
        assert_ne!(paired[0], spill_paths["trait_a"]);
        let missing = level1_spill_path(&spill_paths, "not_spilled");
        assert!(
            missing.is_err(),
            "a missing id must not borrow another file"
        );
    }

    /// Two cohorts share a run id. Their spill directories must differ so a
    /// later cohort cannot truncate or remove the earlier cohort's files.
    #[test]
    fn spill_run_dirs_differ_by_sample_set() {
        use super::level0_spill_run_dir;

        let parent = Path::new("/tmp/out/.level0-spill");
        let eur = level0_spill_run_dir(parent, "run-1", "EUR");
        let afr = level0_spill_run_dir(parent, "run-1", "AFR");
        assert_ne!(eur, afr);
        assert!(eur.starts_with(parent.join("run-1")));
        assert!(afr.starts_with(parent.join("run-1")));
        assert_eq!(
            level0_spill_run_dir(parent, "run-1", "A/B"),
            level0_spill_run_dir(parent, "run-1", "A\\B")
        );
        assert_ne!(
            level0_spill_run_dir(parent, "run-1", "A/B"),
            level0_spill_run_dir(parent, "run-1", "AB")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{map_prefetched_blocks, resolved_wgr_level0_prefetch_depth};

    #[test]
    fn auto_and_depth_one_keep_par_iter_schedule() {
        assert_eq!(resolved_wgr_level0_prefetch_depth(0, 8), None);
        assert_eq!(resolved_wgr_level0_prefetch_depth(1, 8), None);
        assert_eq!(resolved_wgr_level0_prefetch_depth(2, 8), Some(2));
        assert_eq!(resolved_wgr_level0_prefetch_depth(7, 4), Some(7));
    }

    #[test]
    fn decode_error_on_block_one_discards_partial_level0() {
        use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let blocks: Vec<BlockMetadata> = (0..4)
            .map(|block_index| BlockMetadata {
                row_groups: Vec::new(),
                block_index,
                total_variants: 1,
                global_start_snp: block_index,
                global_end_snp: block_index + 1,
                chromosome: format!("chr{block_index}"),
            })
            .collect();
        let compute_count = Arc::new(AtomicUsize::new(0));
        let compute_count_worker = Arc::clone(&compute_count);

        let result = map_prefetched_blocks(
            blocks,
            2,
            2,
            |block| {
                if block.block_index == 1 {
                    return Err("synthetic decode failure".into());
                }
                Ok(block.block_index)
            },
            move |block_index| {
                compute_count_worker.fetch_add(1, Ordering::SeqCst);
                Ok(block_index * 10)
            },
        );

        let err = result.expect_err("decode failure must fail the run");
        match err {
            crate::entities::WgrError::InvalidInput(msg) => {
                assert!(
                    msg.contains("block 1"),
                    "error should name the failed block, got: {msg}"
                );
                assert!(
                    msg.contains("synthetic decode failure"),
                    "error should carry the decode message, got: {msg}"
                );
            }
            other => panic!("expected InvalidInput, got {other}"),
        }
        // In-flight compute for block 0 may finish; nothing is returned as Ok.
        let _ = compute_count.load(Ordering::SeqCst);
    }

    /// Regression for the depth>=2 hang: the decode closure joins a rayon pool
    /// (as `process_block_from_metadata` does) while compute workers run.
    /// `install` must wrap that closure, or a `Dedicated` pool never sees the
    /// nested `rayon::join` and the old `rayon::scope` compute shape deadlocks.
    /// Fail via timeout rather than hanging the suite.
    #[test]
    fn map_prefetched_blocks_survives_rayon_nested_in_decode() {
        use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
        use rayon::prelude::*;
        use std::sync::mpsc;
        use std::time::Duration;

        let max_in_flight = rayon::current_num_threads().max(2);
        let n_blocks = max_in_flight * 4;
        let depth = 4;

        let blocks: Vec<BlockMetadata> = (0..n_blocks)
            .map(|block_index| BlockMetadata {
                row_groups: Vec::new(),
                block_index,
                total_variants: 1,
                global_start_snp: block_index,
                global_end_snp: block_index + 1,
                chromosome: format!("chr{block_index}"),
            })
            .collect();

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = map_prefetched_blocks(
                blocks,
                depth,
                max_in_flight,
                |block| {
                    // Mirror production: decode starts rayon work while compute
                    // workers are live (depth >= 2, more blocks than threads).
                    // rayon::join + par_iter is enough to deadlock the old
                    // rayon::scope compute shape, and to miss install if it
                    // wraps only decode_chunk's own par_iter.
                    let (left, right) = rayon::join(
                        || block.block_index,
                        || {
                            (0..64usize)
                                .into_par_iter()
                                .map(|i| i.wrapping_mul(block.block_index.wrapping_add(1)))
                                .sum::<usize>()
                        },
                    );
                    let _ = right;
                    Ok(left)
                },
                |block_index| {
                    // Hold the worker briefly so decode overlaps compute.
                    std::thread::sleep(Duration::from_millis(2));
                    Ok(block_index)
                },
            );
            let _ = done_tx.send(result);
        });

        let result = done_rx
            .recv_timeout(Duration::from_secs(15))
            .unwrap_or_else(|_| {
                panic!(
                    "map_prefetched_blocks deadlocked: decode nested rayon while \
                     compute occupied the global pool (depth>={depth}, \
                     max_in_flight={max_in_flight}, n_blocks={n_blocks})"
                )
            });

        let values = result.expect("map_prefetched_blocks should succeed");
        assert_eq!(values, (0..n_blocks).collect::<Vec<_>>());
    }
}
