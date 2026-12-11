//! Process-wide accounting for genotype block-decode I/O.
//!
//! The block-decode path reads a genotype panel through a `ProjectionMask` plus
//! an optional id-allowlist `RowFilter`. When the allowlist is sparse — the
//! LD-clump case, where only variants with `p <= clump_p2` participate — the
//! *useful* payload is a tiny fraction of what storage has to deliver, because
//! the parquet **data page** is the atomic read unit and genotype shards written
//! with `DEFAULT_ROWS_PER_BATCH` rows per batch put ~1000 variants in one page.
//! Wall-clock hides this on a page-cached local disk, so the ratio has to be
//! counted rather than timed.
//!
//! These counters make that ratio observable in production runs: every row group
//! the decoder touches contributes the compressed size of its *projected*
//! columns, and every row it materialises contributes its genotype payload size.
//! `projected_bytes / materialized_genotype_bytes` is the read amplification.
//!
//! Counting is a handful of relaxed atomic adds per row group (not per row), so
//! it is free relative to the decode itself. Counters are cumulative for the
//! process; callers bracket a phase with [`DecodeIoSnapshot::capture`] and
//! [`DecodeIoSnapshot::delta`] rather than resetting, so concurrent phases do
//! not clobber each other.
//!
//! **Brackets do not compose.** Because the counters are process-global, a delta
//! measures everything the *process* did during that wall-clock span, not what
//! the bracketing caller did. Summing `N` overlapping brackets therefore inflates
//! the total by roughly the mean concurrency rather than partitioning it — see
//! `overlapping_brackets_do_not_sum_to_the_true_total`. To measure a concurrent
//! phase, take exactly one bracket around the whole phase. Per-task attribution
//! would need thread-local accounting inside the decode path; these counters
//! cannot provide it.

use std::sync::atomic::{AtomicU64, Ordering};

/// Tests that assert exact counter values hold [`test_exclusive::ExclusiveGuard`]
/// for their whole body. `std::sync::Mutex` is not reentrant, so the holding
/// thread records that fact in a thread-local and skips the lock; every other
/// thread waits. Release builds do not take the lock.
#[cfg(test)]
mod test_exclusive {
    use std::cell::Cell;
    use std::sync::{Mutex, MutexGuard};

    thread_local! {
        static HOLDING: Cell<bool> = const { Cell::new(false) };
    }

    fn raw_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Held by a test for its whole body. Drop clears the thread-local flag,
    /// including when the test panics, so a later `record_*` can take the lock.
    pub(super) struct ExclusiveGuard {
        _guard: MutexGuard<'static, ()>,
    }

    impl ExclusiveGuard {
        pub(super) fn from_lock() -> Self {
            let guard = raw_lock();
            HOLDING.with(|holding| holding.set(true));
            Self { _guard: guard }
        }
    }

    impl Drop for ExclusiveGuard {
        fn drop(&mut self) {
            HOLDING.with(|holding| holding.set(false));
        }
    }

    /// `None` when this thread already holds the test lock, so `record_*`
    /// called from that test does not deadlock on the non-reentrant mutex.
    pub(super) fn enter() -> Option<ExclusiveGuard> {
        if HOLDING.with(Cell::get) {
            None
        } else {
            Some(ExclusiveGuard::from_lock())
        }
    }
}

/// Run `update` only while no other test holds the globals mutex.
#[cfg(test)]
fn with_test_exclusive(update: impl FnOnce()) {
    let _guard = test_exclusive::enter();
    update();
}

#[cfg(not(test))]
#[inline(always)]
fn with_test_exclusive(update: impl FnOnce()) {
    update();
}

static ROW_GROUPS_READ: AtomicU64 = AtomicU64::new(0);
static PROJECTED_BYTES: AtomicU64 = AtomicU64::new(0);
static ROWS_MATERIALIZED: AtomicU64 = AtomicU64::new(0);
static GENOTYPE_BYTES: AtomicU64 = AtomicU64::new(0);
static STORAGE_BYTES: AtomicU64 = AtomicU64::new(0);
static STORAGE_REQUESTS: AtomicU64 = AtomicU64::new(0);
static DECODED_PAYLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static CONTAINERS_DECODED: AtomicU64 = AtomicU64::new(0);
static CONTAINERS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DECODE_CPU_NS: AtomicU64 = AtomicU64::new(0);

/// Candidate `data_page_row_count_limit` values the page-occupancy probe scores.
///
/// The panel in production writes one page per row group (`DEFAULT_ROWS_PER_BATCH`
/// rows), so a `RowFilter` matching even one row costs the whole chunk. Whether a
/// *finer* page layout would help depends entirely on how the kept rows are
/// distributed: 16 rows spread evenly across 1000 touch every 64-row page and
/// save nothing, while 16 *consecutive* rows touch one page and save ~30x. That
/// is a property of the association p-values, not of the panel, so it has to be
/// measured on real sumstats rather than assumed.
pub const PAGE_PROBE_ROWS: [u32; 4] = [128, 32, 16, 8];

static PROBE_ROWS_SCANNED: AtomicU64 = AtomicU64::new(0);
static PROBE_ROWS_KEPT: AtomicU64 = AtomicU64::new(0);
static PROBE_PAGES_TOUCHED: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static PROBE_PAGES_SPANNED: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Whether the page-occupancy probe should account this batch.
///
/// Reads `EMPIROAR_LD_CLUMP_PROFILE` (so the existing profile switch turns it on)
/// or `EMPIROAR_DECODE_PAGE_PROBE` on its own. Cached, because the `RowFilter`
/// predicate runs per batch on every rayon worker.
pub fn page_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        ["EMPIROAR_LD_CLUMP_PROFILE", "EMPIROAR_DECODE_PAGE_PROBE"]
            .iter()
            .any(|k| {
                std::env::var(k)
                    .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(false)
            })
    })
}

/// Score one `RowFilter` keep-mask against each candidate page size.
///
/// `kept` must be the ascending row indices the predicate retained, and `len` the
/// rows it examined. For each candidate page row count this accumulates the pages
/// the batch spans and the pages holding at least one kept row; the ratio is the
/// fraction of a re-paginated panel the same allowlist would still have to read.
///
/// Pages are counted relative to the *batch* start rather than the row group's,
/// because the predicate is not told its offset. Batches are ~1024 rows against
/// candidates of at most 128, so this misaligns at most one page per batch per
/// candidate, and in the direction of over-counting touched pages.
#[inline]
pub fn record_keep_mask(len: usize, kept: &[u32]) {
    with_test_exclusive(|| {
        if len == 0 {
            return;
        }
        PROBE_ROWS_SCANNED.fetch_add(len as u64, Ordering::Relaxed);
        PROBE_ROWS_KEPT.fetch_add(kept.len() as u64, Ordering::Relaxed);
        for (slot, page_rows) in PAGE_PROBE_ROWS.iter().enumerate() {
            let page_rows = *page_rows as usize;
            PROBE_PAGES_SPANNED[slot].fetch_add(len.div_ceil(page_rows) as u64, Ordering::Relaxed);
            // `kept` is ascending, so distinct pages are the bucket transitions.
            let mut touched = 0u64;
            let mut last = usize::MAX;
            for &i in kept {
                let page = (i as usize) / page_rows;
                if page != last {
                    touched += 1;
                    last = page;
                }
            }
            PROBE_PAGES_TOUCHED[slot].fetch_add(touched, Ordering::Relaxed);
        }
    });
}

/// Record one row group read: `projected_bytes` is the summed compressed size of
/// the columns the projection actually selects.
#[inline]
pub fn record_row_group(projected_bytes: u64) {
    with_test_exclusive(|| {
        ROW_GROUPS_READ.fetch_add(1, Ordering::Relaxed);
        PROJECTED_BYTES.fetch_add(projected_bytes, Ordering::Relaxed);
    });
}

/// Record the rows a row group actually materialised past the `RowFilter`, and
/// the total size of their `genotypes` payloads.
#[inline]
pub fn record_materialized(rows: u64, genotype_bytes: u64) {
    with_test_exclusive(|| {
        ROWS_MATERIALIZED.fetch_add(rows, Ordering::Relaxed);
        GENOTYPE_BYTES.fetch_add(genotype_bytes, Ordering::Relaxed);
    });
}

/// Record one range request that actually crossed the storage boundary.
///
/// [`Self::projected_bytes`](DecodeIoSnapshot::projected_bytes) is a *row-group*
/// figure: it charges the whole projected column chunk whether or not the reader
/// went on to skip pages inside it. That is the right denominator for judging row
/// group granularity, but it cannot see the page-level win from a fine-grained
/// page layout plus the offset index, where most of a column chunk is skipped
/// without being fetched. This counter is the ground truth underneath both: bytes
/// and requests as issued to the file.
///
/// Covers the synchronous `ParquetFileLoader` path (local files and the
/// download-then-parse remote path). The asynchronous `ParquetObjectReader` path
/// issues its ranges inside `object_store` and is not counted here.
#[inline]
pub fn record_storage_read(bytes: u64) {
    with_test_exclusive(|| {
        STORAGE_REQUESTS.fetch_add(1, Ordering::Relaxed);
        STORAGE_BYTES.fetch_add(bytes, Ordering::Relaxed);
    });
}

/// Record one batch's roaring decode. Call once per batch, with the sum of
/// the per-row contributions, not once per row.
#[inline]
pub fn record_bitmap_decode(
    payload_bytes: u64,
    containers_decoded: u64,
    containers_skipped: u64,
    cpu_ns: u64,
) {
    with_test_exclusive(|| {
        DECODED_PAYLOAD_BYTES.fetch_add(payload_bytes, Ordering::Relaxed);
        CONTAINERS_DECODED.fetch_add(containers_decoded, Ordering::Relaxed);
        CONTAINERS_SKIPPED.fetch_add(containers_skipped, Ordering::Relaxed);
        DECODE_CPU_NS.fetch_add(cpu_ns, Ordering::Relaxed);
    });
}

/// Cumulative decode-I/O counters at one instant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeIoSnapshot {
    pub row_groups_read: u64,
    pub projected_bytes: u64,
    pub rows_materialized: u64,
    pub genotype_bytes: u64,
    /// Bytes actually requested from storage (see [`record_storage_read`]).
    pub storage_bytes: u64,
    /// Range requests actually issued to storage. The metric that dominates on
    /// object storage, where per-request latency rather than bandwidth is the
    /// limit.
    pub storage_requests: u64,
    /// Source portable bytes of every deserialized cell, including containers
    /// a scope then skipped. The skip is `containers_skipped`.
    pub decoded_payload_bytes: u64,
    /// Roaring containers materialized.
    pub containers_decoded: u64,
    /// Roaring containers dropped by a [`crate::container_scope::ContainerScope`].
    pub containers_skipped: u64,
    /// Summed roaring-deserialize CPU time. This is a sum across workers, so
    /// it can exceed the wall clock of the phase that recorded it.
    pub decode_cpu_ns: u64,
}

impl DecodeIoSnapshot {
    /// Read the current cumulative counters.
    pub fn capture() -> Self {
        Self {
            row_groups_read: ROW_GROUPS_READ.load(Ordering::Relaxed),
            projected_bytes: PROJECTED_BYTES.load(Ordering::Relaxed),
            rows_materialized: ROWS_MATERIALIZED.load(Ordering::Relaxed),
            genotype_bytes: GENOTYPE_BYTES.load(Ordering::Relaxed),
            storage_bytes: STORAGE_BYTES.load(Ordering::Relaxed),
            storage_requests: STORAGE_REQUESTS.load(Ordering::Relaxed),
            decoded_payload_bytes: DECODED_PAYLOAD_BYTES.load(Ordering::Relaxed),
            containers_decoded: CONTAINERS_DECODED.load(Ordering::Relaxed),
            containers_skipped: CONTAINERS_SKIPPED.load(Ordering::Relaxed),
            decode_cpu_ns: DECODE_CPU_NS.load(Ordering::Relaxed),
        }
    }

    /// Counters accumulated since `earlier` (saturating, so an interleaved
    /// reset or wrap reports zero rather than a nonsense huge number).
    pub fn delta(&self, earlier: &Self) -> Self {
        Self {
            row_groups_read: self.row_groups_read.saturating_sub(earlier.row_groups_read),
            projected_bytes: self.projected_bytes.saturating_sub(earlier.projected_bytes),
            rows_materialized: self
                .rows_materialized
                .saturating_sub(earlier.rows_materialized),
            genotype_bytes: self.genotype_bytes.saturating_sub(earlier.genotype_bytes),
            storage_bytes: self.storage_bytes.saturating_sub(earlier.storage_bytes),
            storage_requests: self
                .storage_requests
                .saturating_sub(earlier.storage_requests),
            decoded_payload_bytes: self
                .decoded_payload_bytes
                .saturating_sub(earlier.decoded_payload_bytes),
            containers_decoded: self
                .containers_decoded
                .saturating_sub(earlier.containers_decoded),
            containers_skipped: self
                .containers_skipped
                .saturating_sub(earlier.containers_skipped),
            decode_cpu_ns: self.decode_cpu_ns.saturating_sub(earlier.decode_cpu_ns),
        }
    }

    /// One line a GWAS run logs at the end. Decode CPU is a worker sum.
    pub fn summary_line(&self) -> String {
        format!(
            "decode stats: payload_bytes={} containers_decoded={} containers_skipped={} decode_cpu_ns={} rows={} genotype_bytes={}",
            self.decoded_payload_bytes,
            self.containers_decoded,
            self.containers_skipped,
            self.decode_cpu_ns,
            self.rows_materialized,
            self.genotype_bytes
        )
    }

    /// Bytes storage had to deliver per useful genotype byte. `None` when
    /// nothing was materialised (no denominator).
    ///
    /// **The ratio mixes units and so understates the waste.** The numerator is
    /// `compressed_size()` of the projected column chunks; the denominator is the
    /// *decompressed* `genotypes` payload of the materialised rows. The
    /// like-for-like over-read is therefore this figure times the panel's
    /// compression ratio (~4.5x on dense imputed genotype pages under zstd-3),
    /// e.g. a reported 3.8x is ~17x of decompressed bytes read per useful byte.
    /// Cross-check against the row-level ratio, which needs no correction:
    /// `rows_materialized / row_groups_read` against the panel's rows per row
    /// group. The units are left as-is because both are what the reader actually
    /// pays — compressed bytes off the device, decompressed bytes in memory.
    pub fn amplification(&self) -> Option<f64> {
        (self.genotype_bytes > 0).then(|| self.projected_bytes as f64 / self.genotype_bytes as f64)
    }

    /// Bytes storage actually delivered per useful genotype byte. Unlike
    /// [`Self::amplification`] this sees page-level skipping, so it is the figure
    /// that responds to the panel's data page granularity. `None` when nothing
    /// was materialised, or when the run took the uncounted async path.
    ///
    /// Mixes units the same way [`Self::amplification`] does; see the note there.
    pub fn storage_amplification(&self) -> Option<f64> {
        (self.genotype_bytes > 0 && self.storage_bytes > 0)
            .then(|| self.storage_bytes as f64 / self.genotype_bytes as f64)
    }
}

/// Reset the cumulative counters. Test/bench helper only — production callers
/// bracket with [`DecodeIoSnapshot::delta`] so they compose with concurrent work.
pub fn reset() {
    with_test_exclusive(|| {
        ROW_GROUPS_READ.store(0, Ordering::Relaxed);
        PROJECTED_BYTES.store(0, Ordering::Relaxed);
        ROWS_MATERIALIZED.store(0, Ordering::Relaxed);
        GENOTYPE_BYTES.store(0, Ordering::Relaxed);
        STORAGE_BYTES.store(0, Ordering::Relaxed);
        STORAGE_REQUESTS.store(0, Ordering::Relaxed);
        DECODED_PAYLOAD_BYTES.store(0, Ordering::Relaxed);
        CONTAINERS_DECODED.store(0, Ordering::Relaxed);
        CONTAINERS_SKIPPED.store(0, Ordering::Relaxed);
        DECODE_CPU_NS.store(0, Ordering::Relaxed);
        PROBE_ROWS_SCANNED.store(0, Ordering::Relaxed);
        PROBE_ROWS_KEPT.store(0, Ordering::Relaxed);
        for slot in 0..PAGE_PROBE_ROWS.len() {
            PROBE_PAGES_TOUCHED[slot].store(0, Ordering::Relaxed);
            PROBE_PAGES_SPANNED[slot].store(0, Ordering::Relaxed);
        }
    });
}

/// Page-occupancy probe result: for each candidate page size, the fraction of
/// pages a re-paginated panel would still have to read for the same allowlist.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageProbeSnapshot {
    pub rows_scanned: u64,
    pub rows_kept: u64,
    /// Parallel to [`PAGE_PROBE_ROWS`]: `(page_rows, pages_touched, pages_spanned)`.
    pub per_page_size: Vec<(u32, u64, u64)>,
}

impl PageProbeSnapshot {
    pub fn capture() -> Self {
        Self {
            rows_scanned: PROBE_ROWS_SCANNED.load(Ordering::Relaxed),
            rows_kept: PROBE_ROWS_KEPT.load(Ordering::Relaxed),
            per_page_size: PAGE_PROBE_ROWS
                .iter()
                .enumerate()
                .map(|(slot, rows)| {
                    (
                        *rows,
                        PROBE_PAGES_TOUCHED[slot].load(Ordering::Relaxed),
                        PROBE_PAGES_SPANNED[slot].load(Ordering::Relaxed),
                    )
                })
                .collect(),
        }
    }

    pub fn delta(&self, earlier: &Self) -> Self {
        let per_page_size = self
            .per_page_size
            .iter()
            .zip(earlier.per_page_size.iter())
            .map(|(&(rows, t, s), &(_, et, es))| (rows, t.saturating_sub(et), s.saturating_sub(es)))
            .collect();
        Self {
            rows_scanned: self.rows_scanned.saturating_sub(earlier.rows_scanned),
            rows_kept: self.rows_kept.saturating_sub(earlier.rows_kept),
            per_page_size,
        }
    }

    /// Bytes a candidate page size would read relative to the current one-page-per
    /// row-group layout, before accounting for the storage each layout costs.
    ///
    /// This is `pages_touched / pages_spanned`: 1.0 means every page still holds a
    /// wanted row and re-paginating saves nothing (and costs whatever the finer
    /// layout adds to the panel), while 0.05 means a 20x byte reduction is on the
    /// table. It deliberately ignores the storage inflation a finer page layout
    /// carries — measure that on the rewritten panel, since it depends on how well
    /// the codec compresses smaller blocks.
    pub fn touched_fraction(&self, page_rows: u32) -> Option<f64> {
        self.per_page_size
            .iter()
            .find(|(r, _, _)| *r == page_rows)
            .and_then(|&(_, touched, spanned)| {
                (spanned > 0).then(|| touched as f64 / spanned as f64)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::test_exclusive;
    use super::*;

    /// The counters are process-global and `reset` clobbers them, so tests that
    /// assert exact values must not run concurrently with each other. The same
    /// mutex blocks foreign `record_*` calls for as long as this guard is held.
    fn globals_lock() -> test_exclusive::ExclusiveGuard {
        test_exclusive::ExclusiveGuard::from_lock()
    }

    #[test]
    fn delta_reports_only_the_bracketed_work() {
        let _guard = globals_lock();
        reset();
        record_row_group(1000);
        let before = DecodeIoSnapshot::capture();
        record_row_group(4000);
        record_materialized(2, 500);
        let d = DecodeIoSnapshot::capture().delta(&before);
        assert_eq!(d.row_groups_read, 1);
        assert_eq!(d.projected_bytes, 4000);
        assert_eq!(d.rows_materialized, 2);
        assert_eq!(d.genotype_bytes, 500);
        assert_eq!(d.amplification(), Some(8.0));
        record_bitmap_decode(90, 3, 4, 1_000);
        let decode = DecodeIoSnapshot::capture().delta(&before);
        assert_eq!(decode.decoded_payload_bytes, 90);
        assert_eq!(decode.containers_decoded, 3);
        assert_eq!(decode.containers_skipped, 4);
        assert_eq!(decode.decode_cpu_ns, 1_000);
        assert!(decode.summary_line().contains("containers_skipped=4"));
    }

    /// Regression guard: overlapping brackets over process-global counters are
    /// not a partition of the work, so their deltas cannot be summed. Job A and
    /// job B each read one row group, but A's bracket encloses B's read as well,
    /// so `delta_a + delta_b` reports three row groups for two actual reads. The
    /// LD-clump profiler summed 66 such brackets at ~16x concurrency and reported
    /// 1.789 TB read against an actual ~109 GB; the fix is a single bracket around
    /// the whole concurrent phase, which this test also pins.
    #[test]
    fn overlapping_brackets_do_not_sum_to_the_true_total() {
        let _guard = globals_lock();
        reset();

        let phase_before = DecodeIoSnapshot::capture();

        let a_before = DecodeIoSnapshot::capture();
        record_row_group(1_000); // job A's own read
        let b_before = DecodeIoSnapshot::capture();
        record_row_group(1_000); // job B's own read, inside A's still-open bracket
        let delta_a = DecodeIoSnapshot::capture().delta(&a_before);
        let delta_b = DecodeIoSnapshot::capture().delta(&b_before);

        // A's bracket picked up B's read too.
        assert_eq!(delta_a.row_groups_read, 2);
        assert_eq!(delta_b.row_groups_read, 1);
        // So the sum overcounts: 3 reported for 2 actual.
        assert_eq!(delta_a.row_groups_read + delta_b.row_groups_read, 3);
        assert_eq!(delta_a.projected_bytes + delta_b.projected_bytes, 3_000);

        // One bracket around the whole phase is exact.
        let phase = DecodeIoSnapshot::capture().delta(&phase_before);
        assert_eq!(phase.row_groups_read, 2);
        assert_eq!(phase.projected_bytes, 2_000);
    }

    #[test]
    fn amplification_needs_a_denominator() {
        let empty = DecodeIoSnapshot::default();
        assert_eq!(empty.amplification(), None);
    }
    /// The occupancy probe is the instrument that decides whether re-paginating
    /// the panel is worth anything, so its arithmetic is pinned against a mask
    /// whose answer can be counted by hand rather than only against the
    /// closed-form Bernoulli occupancy it happens to match in the field.
    #[test]
    fn page_probe_counts_pages_holding_a_kept_row() {
        let _guard = globals_lock();
        reset();
        let before = PageProbeSnapshot::capture();
        // 256 rows examined; kept rows chosen so each candidate page size has a
        // hand-checkable answer. Rows 0,1,2 sit in one 8-row page; row 100 in
        // another; rows 200 and 207 share a third.
        record_keep_mask(256, &[0, 1, 2, 100, 200, 207]);
        let probe = PageProbeSnapshot::capture().delta(&before);
        assert_eq!(probe.rows_scanned, 256);
        assert_eq!(probe.rows_kept, 6);

        let pages = |rows: u32| {
            probe
                .per_page_size
                .iter()
                .find(|(r, _, _)| *r == rows)
                .map(|&(_, touched, spanned)| (touched, spanned))
                .expect("candidate present")
        };
        // page_rows=8: pages 0 (rows 0-2), 12 (row 100), 25 (rows 200,207) -> 3 of 32.
        assert_eq!(pages(8), (3, 32));
        // page_rows=16: pages 0, 6, 12 (rows 200 and 207 both land in page 12) -> 3 of 16.
        assert_eq!(pages(16), (3, 16));
        // page_rows=32: pages 0, 3, 6 -> 3 of 8.
        assert_eq!(pages(32), (3, 8));
        // page_rows=128: pages 0 (rows 0-2,100) and 1 (rows 200,207) -> 2 of 2, i.e.
        // every page still needed. This is the shape that makes re-pagination
        // worthless, and the ratio reports 1.0 rather than hiding it.
        assert_eq!(pages(128), (2, 2));
        assert_eq!(probe.touched_fraction(128), Some(1.0));
        assert_eq!(probe.touched_fraction(8), Some(3.0 / 32.0));
        assert_eq!(probe.touched_fraction(64), None); // not a probed candidate
        reset();
    }

    /// A kept-row set that leaves no page empty must report 1.0 for every
    /// candidate, so the report cannot be read as promising a saving that a
    /// re-paginated panel would not deliver.
    #[test]
    fn page_probe_reports_no_saving_when_every_page_is_wanted() {
        let _guard = globals_lock();
        reset();
        let before = PageProbeSnapshot::capture();
        // One kept row in each 8-row page across 64 rows: every candidate page
        // size, being a multiple of 8, therefore holds a kept row.
        let kept: Vec<u32> = (0..8).map(|p| p * 8 + 3).collect();
        record_keep_mask(64, &kept);
        let probe = PageProbeSnapshot::capture().delta(&before);
        for &(rows, touched, spanned) in &probe.per_page_size {
            assert_eq!(
                touched, spanned,
                "page_rows={rows} should have every page touched"
            );
            assert_eq!(probe.touched_fraction(rows), Some(1.0));
        }
        reset();
    }
}
