//! Opt-in Phase-2 profiling for `run_ld_clump`.
//!
//! The clumping kernel is parallel by `(decode group, chromosome)` (outer
//! `par_iter`), by block within decode (`decode_block_range` is a `par_iter`),
//! and by candidate within member assignment (`resolve::assign_clumps` is a
//! `par_iter`). When a real run nevertheless pins ~1 core for minutes, the open
//! question is *which* phase eats the wall time and whether the pool is actually
//! being fed. Static reading cannot answer that; this module attributes it at
//! runtime.
//!
//! Zero cost unless `EMPIROAR_LD_CLUMP_PROFILE` is set to a truthy value
//! (`1`/`true`/`yes`): every hook is a cheap atomic-bool guard that returns
//! immediately when profiling is off. When on, it accumulates, process-globally
//! via a `OnceLock`:
//!
//! - wall-clock nanoseconds spent in decode, lead selection, and member
//!   assignment, summed across worker threads (so `sum / phase2_wall` is the
//!   mean parallelism of each phase),
//! - the set of distinct rayon worker threads that executed each phase (a low
//!   distinct count is direct evidence of a starved pool), and
//! - per-`(group, chrom)` job records, printed sorted by wall descending, so a
//!   straggler tail shows up as one or two jobs dominating the makespan.
//!
//! Decode-I/O is reported only as a Phase-2 total, never per job. The counters in
//! `decode_io_stats` are process-cumulative, so attributing them to one job would
//! need thread-local accounting inside the decode path; a `capture`/`delta`
//! bracket around a single job instead picks up every concurrent job's increments
//! (see [`report`]).
//!
//! It is deliberately a side-channel rather than threaded through the call
//! signatures: the hooks sit on the hot path inside a nested `par_iter`, and the
//! goal is a diagnostic we can toggle on a cluster run via an env var without
//! reshaping the parallel region.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::decode_io_stats::PageProbeSnapshot;
use log::info;

/// Whether profiling is on. Public so callers can guard an expensive capture
/// (e.g. a `DecodeIoSnapshot`) without paying for it when the flag is unset.
pub(crate) fn enabled() -> bool {
    profiling_enabled()
}

/// Truthy-env check, evaluated once.
fn profiling_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("EMPIROAR_LD_CLUMP_PROFILE")
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                v == "1" || v == "true" || v == "yes"
            })
            .unwrap_or(false)
    })
}

/// Which phase a [`PhaseGuard`] folds its span into on drop.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Decode,
    Select,
    Assign,
}

struct JobRecord {
    group_idx: usize,
    chrom: String,
    units: usize,
    blocks: usize,
    working_set: usize,
    decode_ns: u64,
    kernel_ns: u64,
    wall_ns: u64,
    worker: usize,
}

#[derive(Default)]
struct Accumulator {
    decode_ns: AtomicU64,
    select_ns: AtomicU64,
    assign_ns: AtomicU64,
    decode_workers: Mutex<HashSet<usize>>,
    kernel_workers: Mutex<HashSet<usize>>,
    jobs: Mutex<Vec<JobRecord>>,
}

fn accumulator() -> &'static Accumulator {
    static ACC: OnceLock<Accumulator> = OnceLock::new();
    ACC.get_or_init(Accumulator::default)
}

/// Best-effort worker identifier. rayon exposes an index inside the pool; on the
/// main thread (outside any pool) it is `None`, mapped to a sentinel so the
/// "distinct workers" count still distinguishes it from pool workers.
fn worker_id() -> usize {
    rayon::current_thread_index().unwrap_or(usize::MAX)
}

/// Guard that folds the measured span into the right bucket on drop. A no-op
/// (start is `None`) when profiling is off, so the hot path pays only a branch.
pub(crate) struct PhaseGuard {
    start: Option<Instant>,
    phase: Phase,
}

impl PhaseGuard {
    /// Elapsed wall time since the guard was created, or zero when profiling is
    /// off. Lets the caller record a job's per-phase split without a second
    /// clock read.
    pub(crate) fn elapsed(&self) -> Duration {
        self.start.map(|s| s.elapsed()).unwrap_or_default()
    }
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let ns = start.elapsed().as_nanos() as u64;
        let acc = accumulator();
        match self.phase {
            Phase::Decode => {
                acc.decode_ns.fetch_add(ns, Ordering::Relaxed);
                if let Ok(mut w) = acc.decode_workers.lock() {
                    w.insert(worker_id());
                }
            }
            Phase::Select => {
                acc.select_ns.fetch_add(ns, Ordering::Relaxed);
                if let Ok(mut w) = acc.kernel_workers.lock() {
                    w.insert(worker_id());
                }
            }
            Phase::Assign => {
                acc.assign_ns.fetch_add(ns, Ordering::Relaxed);
                if let Ok(mut w) = acc.kernel_workers.lock() {
                    w.insert(worker_id());
                }
            }
        }
    }
}

/// Start timing a phase. The returned guard records on drop; hold it for exactly
/// the span being measured.
pub(crate) fn start(phase: Phase) -> PhaseGuard {
    PhaseGuard {
        start: profiling_enabled().then(Instant::now),
        phase,
    }
}

/// Record one completed `(group, chrom)` job. Cheap-guarded; a no-op when off.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_job(
    group_idx: usize,
    chrom: &str,
    units: usize,
    blocks: usize,
    working_set: usize,
    decode: Duration,
    kernel: Duration,
    wall: Duration,
) {
    if !profiling_enabled() {
        return;
    }
    if let Ok(mut jobs) = accumulator().jobs.lock() {
        jobs.push(JobRecord {
            group_idx,
            chrom: chrom.to_string(),
            units,
            blocks,
            working_set,
            decode_ns: decode.as_nanos() as u64,
            kernel_ns: kernel.as_nanos() as u64,
            wall_ns: wall.as_nanos() as u64,
            worker: worker_id(),
        });
    }
}

/// Emit the Phase-2 attribution summary. Call once after the parallel region.
/// A no-op when profiling is off.
///
/// `io_before` must be the [`DecodeIoSnapshot`] captured immediately *before*
/// the parallel region (`None` when profiling is off). The decode-I/O totals are
/// the single delta over that one bracket, which is exact under any concurrency.
/// They cannot be reconstructed by summing the per-job deltas: those counters are
/// process-cumulative, so a bracket taken around one job's decode also captures
/// every concurrently-running job's increments, and summing `N` overlapping
/// brackets inflates the total by roughly the mean concurrency. An earlier
/// version of this function did exactly that and reported a 16.4x-inflated
/// `storage_bytes`/`row_groups`/`rows_materialized`, which read as a catastrophic
/// over-read when the decode was in fact touching each selected row group once.
pub(crate) fn report(
    phase2_wall: Duration,
    io_before: Option<DecodeIoSnapshot>,
    page_probe_before: Option<PageProbeSnapshot>,
) {
    if !profiling_enabled() {
        return;
    }
    let acc = accumulator();
    // Drain rather than read: the accumulators are process-global and `report` is
    // called once per `run_ld_clump`, so a second invocation in the same process
    // (benches sweeping `--groups`, tests, any future batching) would otherwise
    // report the first run's spans too. That produced a `mean_par` above the pool
    // size — 21.1x on an 8-core pool — which is how the leak was found. `jobs` was
    // already drained; these were not.
    let decode_ns = acc.decode_ns.swap(0, Ordering::Relaxed);
    let select_ns = acc.select_ns.swap(0, Ordering::Relaxed);
    let assign_ns = acc.assign_ns.swap(0, Ordering::Relaxed);
    let kernel_ns = select_ns + assign_ns;
    let wall_ns = phase2_wall.as_nanos().max(1) as u64;
    let decode_workers = acc
        .decode_workers
        .lock()
        .map(|mut w| std::mem::take(&mut *w).len())
        .unwrap_or(0);
    let kernel_workers = acc
        .kernel_workers
        .lock()
        .map(|mut w| std::mem::take(&mut *w).len())
        .unwrap_or(0);
    let cores = rayon::current_num_threads();

    let ms = |ns: u64| ns as f64 / 1e6;
    let par = |ns: u64| ns as f64 / wall_ns as f64;

    info!(
        "ld-clump PROFILE Phase 2: wall={:.1}ms  pool={} core(s)",
        ms(wall_ns),
        cores,
    );
    info!(
        "ld-clump PROFILE   decode: sum={:.1}ms  mean_par={:.1}x over {} worker(s)",
        ms(decode_ns),
        par(decode_ns),
        decode_workers,
    );
    info!(
        "ld-clump PROFILE   kernel: sum={:.1}ms  mean_par={:.1}x over {} worker(s)  \
         [select={:.1}ms assign={:.1}ms]",
        ms(kernel_ns),
        par(kernel_ns),
        kernel_workers,
        ms(select_ns),
        ms(assign_ns),
    );

    let mut jobs = match acc.jobs.lock() {
        Ok(mut j) => std::mem::take(&mut *j),
        Err(_) => return,
    };
    jobs.sort_by(|a, b| b.wall_ns.cmp(&a.wall_ns));

    // Phase-2 decode-I/O totals: one delta over the whole parallel region. See
    // the note on this function for why this cannot be a sum of per-job deltas.
    let io_total = io_before
        .map(|before| DecodeIoSnapshot::capture().delta(&before))
        .unwrap_or_default();
    let working_set_total: u64 = jobs.iter().map(|j| j.working_set as u64).sum();
    let mat_ratio = if working_set_total > 0 {
        io_total.rows_materialized as f64 / working_set_total as f64
    } else {
        0.0
    };
    let fmt_amp = |a: Option<f64>| {
        a.map(|v| format!("{v:.1}x"))
            .unwrap_or_else(|| "n/a".into())
    };
    info!(
        "ld-clump PROFILE   decode I/O: rows_materialized={} working_set={} \
         (materialized/working_set={:.1}x)  row_groups={}  projected_bytes={} \
         storage_bytes={} storage_requests={}  amplification={} storage_amplification={}",
        io_total.rows_materialized,
        working_set_total,
        mat_ratio,
        io_total.row_groups_read,
        io_total.projected_bytes,
        io_total.storage_bytes,
        io_total.storage_requests,
        fmt_amp(io_total.amplification()),
        fmt_amp(io_total.storage_amplification()),
    );

    // Page occupancy: the decode reads whole data pages, so the only way a finer
    // page layout can pay is if the allowlist leaves whole pages untouched. That
    // is a property of the association p-values, so it is measured here rather
    // than assumed. `touched/spanned == 1.00` means re-paginating saves nothing.
    if let Some(before) = page_probe_before {
        let probe = PageProbeSnapshot::capture().delta(&before);
        if probe.rows_scanned > 0 {
            let cols: Vec<String> = probe
                .per_page_size
                .iter()
                .map(|&(rows, touched, spanned)| {
                    let frac = if spanned > 0 {
                        touched as f64 / spanned as f64
                    } else {
                        0.0
                    };
                    format!("page_rows={rows}: {touched}/{spanned} touched={frac:.3}")
                })
                .collect();
            info!(
                "ld-clump PROFILE   page occupancy: rows_scanned={} rows_kept={} \
                 (keep_density={:.4});  {}",
                probe.rows_scanned,
                probe.rows_kept,
                probe.rows_kept as f64 / probe.rows_scanned as f64,
                cols.join("  "),
            );
        }
    }

    let total_job_wall: u64 = jobs.iter().map(|j| j.wall_ns).sum();
    let n_jobs = jobs.len();
    info!(
        "ld-clump PROFILE: {n_jobs} (group,chrom) job(s), summed job wall={:.1}ms; \
         top jobs by wall (straggler tail is visible here):",
        ms(total_job_wall),
    );
    for j in jobs.iter().take(12) {
        info!(
            "ld-clump PROFILE  job g{:<2} {:<6} units={} blocks={:<5} working_set={:<7} \
             wall={:>9.1}ms  decode={:>9.1}ms  kernel={:>9.1}ms  worker={}",
            j.group_idx,
            j.chrom,
            j.units,
            j.blocks,
            j.working_set,
            ms(j.wall_ns),
            ms(j.decode_ns),
            ms(j.kernel_ns),
            j.worker,
        );
    }
}
