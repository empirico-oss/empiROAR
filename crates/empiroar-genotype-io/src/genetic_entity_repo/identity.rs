//! Variant identity projection: which columns a consumer asked for, the
//! decoded row, and the id-allowlist `RowFilter` shared with selected-variant
//! counting.

use std::error::Error;
use std::sync::Arc;

use ahash::AHashSet;
use arrow::array::{Array, BinaryArray, BooleanArray, StringArray};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::variant_alleles::VariantAlleles;
use parquet::arrow::arrow_reader::{ArrowPredicateFn, RowFilter};
use parquet::arrow::ProjectionMask;

use crate::parquet_utils::genotype_source::{
    genetic_entity_id_array, resolve_id_column_name, resolve_projection_columns,
    GENETIC_ENTITY_ID_COLUMN,
};

use super::{GenericResult, RowGroupWithOffset};

/// Which identity columns a consumer asked the identity pass to project.
///
/// [`IdentityColumns::Locus`] is chrom/pos only. [`IdentityColumns::LocusAndAlleles`]
/// also projects `ref`/`alt` when the shard has them. The request is what the
/// consumer needs, not what the file happens to store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityColumns {
    Locus,
    LocusAndAlleles,
}

impl IdentityColumns {
    pub(super) fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Locus => LOCUS_IDENTITY_COLUMNS,
            Self::LocusAndAlleles => ALLELE_IDENTITY_COLUMNS,
        }
    }

    pub(super) fn wants_alleles(self) -> bool {
        matches!(self, Self::LocusAndAlleles)
    }
}

/// One decoded variant identity: locus, plus stored alleles when they were
/// requested and present.
///
/// `alleles` is `None` for a [`IdentityColumns::Locus`] request, a legacy shard
/// missing `ref`/`alt`, or a null allele cell. Alleles are never invented from
/// a CPRA id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVariantIdentity {
    pub chrom: String,
    pub position: u32,
    pub alleles: Option<Arc<VariantAlleles>>,
}

/// Per-variant identity keyed by the parquet `id` column.
///
/// Keyed rather than positional so it composes with the genotype decode (which
/// may drop rows) without risk of misassigning identity. Values come from the
/// real `chrom`/`pos` columns, with CPRA id parsing as a legacy fallback for
/// the locus only.
pub type VariantIdentityMap = std::collections::HashMap<String, DecodedVariantIdentity>;

/// One decoded identity row, still in file order so segment slicing
/// (`start_offset`/`variant_count`) stays valid before the map is built.
pub(super) type IdentityRow = (String, DecodedVariantIdentity);

/// One segment of a combined genotype-plus-identity read, still in file order.
pub(super) struct SegmentDecode {
    pub(super) genotypes: Vec<ETXRoaringGenotype>,
    pub(super) identities: Vec<IdentityRow>,
    pub(super) may_drop_rows: bool,
}

/// Decode `segments` in order: [`map_in_order`], with the error boxed.
pub(super) fn map_segments_in_order<T, F>(
    segments: &[RowGroupWithOffset],
    fan_out: bool,
    decode: F,
) -> GenericResult<Vec<T>>
where
    T: Send,
    F: Fn(&RowGroupWithOffset) -> Result<T, String> + Sync,
{
    map_in_order(segments, fan_out, decode).map_err(|err| -> Box<dyn Error> { err.into() })
}

/// `decode` of each of `items`, in order, or the first error in order.
///
/// A single item, or `fan_out == false`, is a direct call on this thread.
/// `fan_out` is the caller's decision: it is not inferred from
/// `rayon::current_thread_index`, because a depth-1 decode can already be
/// inside a pool and must stay serial. Errors are `String` because rayon
/// moves them across threads and `Box<dyn Error>` is not `Send`.
///
/// Fanned out, one call decodes at most the current pool's thread count of
/// items at once ([`InFlightChains`]); concurrent calls each hold their own.
/// Once an item fails or its decode panics, each chain starts at most one
/// further item: one it claimed before it saw the failure.
fn map_in_order<I, T, F>(items: &[I], fan_out: bool, decode: F) -> Result<Vec<T>, String>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> Result<T, String> + Sync,
{
    if !fan_out || items.len() <= 1 {
        return items.iter().map(decode).collect();
    }
    fan_out_in_order(items, decode, &std::sync::atomic::AtomicBool::new(false))
}

/// The fanned-out half of [`map_in_order`]. `failed` is the chains' stop
/// flag, supplied by the caller so a test can observe the moment it is set
/// instead of timing it against the panic hook, which runs before the flag
/// is stored. Production callers pass a fresh, unset flag.
fn fan_out_in_order<I, T, F>(
    items: &[I],
    decode: F,
    failed: &std::sync::atomic::AtomicBool,
) -> Result<Vec<T>, String>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> Result<T, String> + Sync,
{
    let slots: Vec<std::sync::Mutex<Option<Result<T, String>>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let chains = InFlightChains {
        next: std::sync::atomic::AtomicUsize::new(0),
        failed,
        items,
        slots: &slots,
        decode: &decode,
    };
    rayon::scope(|scope| {
        for _ in 0..rayon::current_num_threads().clamp(1, items.len()) {
            scope.spawn(|scope| chains.run(scope));
        }
    });
    // Every claimed slot is filled once the scope returns, and items are
    // claimed in order, so a slot left empty comes after the failure.
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|poison| poison.into_inner())
                .unwrap_or_else(|| Err("internal error: an item was not decoded".into()))
        })
        .collect()
}

/// Fanned-out decodes, one chain per pool thread: a chain claims the next
/// undecoded item, decodes it, then spawns its own successor. A decode may
/// run parallel work of its own, and a thread waiting on that work steals;
/// since an item's job exists only once its chain's previous item is done,
/// what it steals never takes the items in flight past the chains. A failed
/// or panicking item ends its chain and stops every chain from claiming
/// more.
struct InFlightChains<'a, I, T, F> {
    next: std::sync::atomic::AtomicUsize,
    failed: &'a std::sync::atomic::AtomicBool,
    items: &'a [I],
    slots: &'a [std::sync::Mutex<Option<Result<T, String>>>],
    decode: &'a F,
}

impl<'a, I, T, F> InFlightChains<'a, I, T, F>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> Result<T, String> + Sync,
{
    fn run<'s>(&'s self, scope: &rayon::Scope<'s>)
    where
        'a: 's,
    {
        use std::sync::atomic::Ordering;
        if self.failed.load(Ordering::Relaxed) {
            return;
        }
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(item) = self.items.get(index) else {
            return;
        };
        // Catch here, on the normal path. A Drop that stores the stop flag
        // only while unwinding does not run under `-C instrument-coverage`:
        // that flag omits landing pads, and the coverage job then decoded
        // every item after the panic.
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.decode)(item))) {
            Ok(decoded) => {
                let failed = decoded.is_err();
                *self.slots[index]
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner()) = Some(decoded);
                if failed {
                    self.failed.store(true, Ordering::Relaxed);
                } else {
                    scope.spawn(move |scope| self.run(scope));
                }
            }
            Err(payload) => {
                self.failed.store(true, Ordering::Relaxed);
                std::panic::resume_unwind(payload);
            }
        }
    }
}

/// The only parquet columns [`ParquetGenotypeRepository::decode_batch_into_genotypes`]
/// and [`ParquetGenotypeRepository::decode_batch_into_genotype_batch`] consume.
/// Hardcoded here because the projection is dictated by
/// `ETXRoaringGenotype`'s shape (variant_id + three bitmap columns), not by
/// the repository's caller. Other paths that need the full schema
/// (`vcf_export`, `plink_export`, planning footer reads) do not go through
/// `process_block_from_metadata` and so are unaffected.
///
/// **Invariant:** every `column_by_name` call inside those decoders must
/// have its column named here. The regression test
/// `block_decode_columns_constant_matches_decoder_reads` in
/// `tests/variant_suite/qc_pushdown.rs` decodes a fixture twice (once via
/// this constant, once via a full-schema decode) and asserts byte-equality
/// of the resulting `Vec<ETXRoaringGenotype>` so a drift between the two is
/// caught at CI time, not at runtime.
pub(super) const BLOCK_DECODE_COLUMNS: &[&str] = &[
    GENETIC_ENTITY_ID_COLUMN,
    "genotypes",
    "encoded_allele_is_alt",
    "encoded_allele_flip",
];

pub const ROW_PAR_THRESHOLD: usize = 256;

/// Summed compressed size of the columns `projection` selects in one row group.
///
/// This is the volume storage has to deliver for that row group: with genotype
/// shards written at `DEFAULT_ROWS_PER_BATCH` rows per batch the `genotypes`
/// column of a row group is a single data page, and a data page is parquet's
/// atomic read unit, so an allowlist `RowFilter` matching even one row still
/// costs the whole chunk. On a finer page layout this becomes an upper bound.
pub(super) fn projected_row_group_bytes(
    metadata: &parquet::file::metadata::ParquetMetaData,
    row_group_index: usize,
    projection: &ProjectionMask,
) -> u64 {
    let rg = metadata.row_group(row_group_index);
    (0..rg.num_columns())
        .filter(|&i| projection.leaf_included(i))
        .map(|i| rg.column(i).compressed_size().max(0) as u64)
        .sum()
}
/// Account the rows a batch materialised past the `RowFilter`, plus the total
/// size of their `genotypes` payloads: the useful denominator for read
/// amplification.
#[inline]
pub(super) fn record_materialized_batch(batch: &arrow::record_batch::RecordBatch) {
    let genotype_bytes = batch
        .column_by_name("genotypes")
        .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
        .map(|a| a.value_data().len() as u64)
        .unwrap_or(0);
    crate::decode_io_stats::record_materialized(batch.num_rows() as u64, genotype_bytes);
}

pub(super) fn block_decode_pushdown_config(
    schema: &parquet::schema::types::SchemaDescriptor,
    row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
) -> (ProjectionMask, Option<RowFilter>) {
    // Map the canonical identity name to the legacy `id` for v2 datasets so the
    // projection references a column that actually exists in the file.
    let names = resolve_projection_columns(schema, BLOCK_DECODE_COLUMNS);
    let projection = ProjectionMask::columns(schema, names.iter().copied());
    let row_filter = row_filter_ids.map(|ids| build_id_allowlist_row_filter(schema, ids));
    (projection, row_filter)
}

pub(super) fn metadata_decode_pushdown_config(
    schema: &parquet::schema::types::SchemaDescriptor,
    row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
) -> (ProjectionMask, Option<RowFilter>) {
    use crate::parquet_utils::genotype_source::METADATA_DECODE_COLUMNS;

    let names: Vec<&str> = resolve_projection_columns(schema, METADATA_DECODE_COLUMNS)
        .into_iter()
        .filter(|name| schema.columns().iter().any(|col| col.name() == *name))
        .collect();
    let projection = ProjectionMask::columns(schema, names.iter().copied());
    let row_filter = row_filter_ids.map(|ids| build_id_allowlist_row_filter(schema, ids));
    (projection, row_filter)
}

/// Locus projection: `id` plus `chrom`/`pos`, excluding the heavy `genotypes`
/// blob and the allele columns. A consumer that does not read alleles
/// ([`IdentityColumns::Locus`]) pays nothing for them.
const LOCUS_IDENTITY_COLUMNS: &[&str] = &[GENETIC_ENTITY_ID_COLUMN, "chrom", "pos"];

/// Locus plus stored `ref`/`alt`. Names absent from a legacy shard are dropped
/// by [`block_identity_pushdown_config`], which is what keeps that shard's
/// decode on the same path.
const ALLELE_IDENTITY_COLUMNS: &[&str] = &[GENETIC_ENTITY_ID_COLUMN, "chrom", "pos", "ref", "alt"];

/// Genotype columns plus the identity columns the file actually has.
///
/// [`resolve_projection_columns`] does not drop an absent name, and a
/// projection that names one fails the read. Genotype columns stay required.
/// Identity columns follow [`block_identity_pushdown_config`]: a legacy shard
/// missing `chrom`/`pos`/`ref`/`alt` drops those names and decodes anyway.
pub(super) fn block_with_identities_pushdown_config(
    schema: &parquet::schema::types::SchemaDescriptor,
    row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
    columns: IdentityColumns,
) -> (ProjectionMask, Option<RowFilter>) {
    let mut names = resolve_projection_columns(schema, BLOCK_DECODE_COLUMNS);
    let present: Vec<&str> = resolve_projection_columns(schema, columns.columns())
        .into_iter()
        .filter(|name| schema.columns().iter().any(|col| col.name() == *name))
        .filter(|name| !names.contains(name))
        .collect();
    names.extend(present);
    let projection = ProjectionMask::columns(schema, names.iter().copied());
    let row_filter = row_filter_ids.map(|ids| build_id_allowlist_row_filter(schema, ids));
    (projection, row_filter)
}

pub(super) fn block_identity_pushdown_config(
    schema: &parquet::schema::types::SchemaDescriptor,
    row_filter_ids: Option<&Arc<AHashSet<Arc<str>>>>,
    columns: IdentityColumns,
) -> (ProjectionMask, Option<RowFilter>) {
    let names: Vec<&str> = resolve_projection_columns(schema, columns.columns())
        .into_iter()
        .filter(|name| schema.columns().iter().any(|col| col.name() == *name))
        .collect();
    let projection = ProjectionMask::columns(schema, names.iter().copied());
    let row_filter = row_filter_ids.map(|ids| build_id_allowlist_row_filter(schema, ids));
    (projection, row_filter)
}

/// Build a parquet `RowFilter` that retains only rows whose identity column
/// value is contained in `allowlist`. The closure clones a single `Arc` so the
/// allowlist is shared across all blocks (and across all rayon workers) without
/// any string copies. The predicate column itself is decoded by parquet, but
/// the binary `genotypes` column is only materialised for matching rows. The
/// identity column resolves to `genetic_entity_id` (v3+) or legacy `id` (v2).
pub(super) fn build_id_allowlist_row_filter(
    schema: &parquet::schema::types::SchemaDescriptor,
    allowlist: &Arc<AHashSet<Arc<str>>>,
) -> RowFilter {
    let id_mask = id_only_projection(schema);
    let allowlist = Arc::clone(allowlist);
    let predicate = ArrowPredicateFn::new(
        id_mask,
        move |batch: arrow::record_batch::RecordBatch| -> Result<BooleanArray, arrow::error::ArrowError> {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    arrow::error::ArrowError::SchemaError(
                        "RowFilter: expected identity column to be StringArray".to_string(),
                    )
                })?;
            let mut builder = arrow::array::BooleanBuilder::with_capacity(ids.len());
            // The keep mask is the only place the decoder sees *which* rows the
            // allowlist wants, so it is the only place the page-occupancy probe
            // can score candidate page layouts. Collecting indices costs an
            // allocation per batch, so it happens only when the probe is on.
            let probe = crate::decode_io_stats::page_probe_enabled();
            let mut kept: Vec<u32> = if probe { Vec::with_capacity(64) } else { Vec::new() };
            for i in 0..ids.len() {
                let keep = allowlist_keeps(ids, i, &allowlist);
                if keep && probe {
                    kept.push(i as u32);
                }
                builder.append_value(keep);
            }
            if probe {
                crate::decode_io_stats::record_keep_mask(ids.len(), &kept);
            }
            Ok(builder.finish())
        },
    );
    RowFilter::new(vec![Box::new(predicate)])
}

/// Row membership shared by the id `RowFilter` and plan-time selected-variant
/// counting; the two must agree or selected-row segment offsets misalign.
#[inline]
pub(super) fn allowlist_keeps(
    ids: &StringArray,
    row: usize,
    allowlist: &AHashSet<Arc<str>>,
) -> bool {
    ids.is_valid(row) && allowlist.contains(ids.value(row))
}

/// Which rows of an identity column a count keeps.
pub(super) type KeepRow<'a> = dyn Fn(&StringArray, usize) -> bool + Sync + 'a;

/// Rows of `batch` whose identity `keep` keeps.
pub(super) fn count_kept_rows(
    batch: &arrow::record_batch::RecordBatch,
    keep: &KeepRow<'_>,
) -> GenericResult<usize> {
    let ids =
        genetic_entity_id_array(batch).ok_or("Missing or invalid genetic_entity_id/id column")?;
    Ok((0..ids.len()).filter(|&row| keep(ids, row)).count())
}

pub(super) fn id_only_projection(
    schema: &parquet::schema::types::SchemaDescriptor,
) -> ProjectionMask {
    ProjectionMask::columns(schema, [resolve_id_column_name(schema)])
}

#[cfg(test)]
mod map_in_order_tests {
    use super::{fan_out_in_order, map_in_order};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// Items in flight now and the most at once, counted by the decode.
    #[derive(Default)]
    struct InFlight {
        now: AtomicUsize,
        most: AtomicUsize,
    }

    impl InFlight {
        fn decode<T>(&self, work: impl FnOnce() -> T) -> T {
            let now = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            let out = work();
            self.now.fetch_sub(1, Ordering::SeqCst);
            out
        }
    }

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// Each decode joins a short half it runs itself and a long half an idle
    /// thread steals, so it waits, and a waiting thread steals: over every
    /// item at once that started more items than threads. The items vary in
    /// length so threads go idle while others still hold work.
    fn nested_decode(in_flight: &InFlight, item: &u64) -> Result<u64, String> {
        in_flight.decode(|| {
            rayon::join(
                || std::thread::sleep(Duration::from_micros(200)),
                || std::thread::sleep(Duration::from_micros(300 + (item % 7) * 400)),
            );
            Ok(item * 2)
        })
    }

    #[test]
    fn a_fanned_out_call_decodes_at_most_the_pools_threads_items_at_once() {
        let items: Vec<u64> = (0..96).collect();
        let doubled: Vec<u64> = items.iter().map(|item| item * 2).collect();
        let mut most = 0;
        for _ in 0..10 {
            let in_flight = InFlight::default();
            let out = pool(8)
                .install(|| map_in_order(&items, true, |item| nested_decode(&in_flight, item)))
                .unwrap();
            assert_eq!(out, doubled, "in order");
            most = most.max(in_flight.most.load(Ordering::SeqCst));
        }
        println!("96 items on 8 threads, 10 calls: at most {most} at once");
        assert!(most <= 8, "{most} items decoded at once on 8 threads");
    }

    /// On one thread, or not fanned out, items decode one at a time, in
    /// order.
    #[test]
    fn one_thread_or_no_fan_out_decodes_one_item_at_a_time_in_order() {
        let items: Vec<u64> = (0..20).collect();
        let doubled: Vec<u64> = items.iter().map(|item| item * 2).collect();
        for (threads, fan_out) in [(1, true), (4, false)] {
            let in_flight = InFlight::default();
            let out = pool(threads)
                .install(|| map_in_order(&items, fan_out, |item| nested_decode(&in_flight, item)))
                .unwrap();
            assert_eq!(out, doubled, "{threads} thread(s), fan out {fan_out}");
            assert_eq!(in_flight.most.load(Ordering::SeqCst), 1);
        }
    }

    /// After an item fails, no chain claims another: on one thread nothing
    /// after it is decoded, and the first failure in order is returned.
    #[test]
    fn a_failed_item_stops_every_chain_from_claiming_more() {
        let items: Vec<u64> = (0..40).collect();
        let decoded = AtomicUsize::new(0);
        let decode = |item: &u64| {
            decoded.fetch_add(1, Ordering::SeqCst);
            if *item == 2 || *item == 30 {
                Err(format!("item {item} failed"))
            } else {
                Ok(*item)
            }
        };
        let error = pool(1)
            .install(|| map_in_order(&items, true, decode))
            .unwrap_err();
        assert_eq!(error, "item 2 failed");
        assert_eq!(decoded.load(Ordering::SeqCst), 3, "items 0 to 2 only");

        decoded.store(0, Ordering::SeqCst);
        let error = pool(4)
            .install(|| map_in_order(&items, true, decode))
            .unwrap_err();
        assert_eq!(error, "item 2 failed");
        assert!(
            decoded.load(Ordering::SeqCst) < items.len(),
            "the chains stopped claiming"
        );
    }

    /// A panicking decode panics the call instead of returning a partial
    /// result or hanging, and stops the chains from claiming more items.
    ///
    /// The panic hook (which prints, and under `RUST_BACKTRACE=1` symbolizes,
    /// a backtrace) runs before the stop flag is stored, so how long it takes
    /// is unbounded on an instrumented build. The test therefore does not
    /// race it: every item but the panicking one holds its chain until the
    /// flag is set. The panicking item is among the first `THREADS` claimed,
    /// so it always has a free thread, and the other chains are each parked on
    /// their first item when it panics. Any further claim would be a chain
    /// ignoring the flag.
    #[test]
    fn a_panicking_item_panics_the_call_and_stops_the_chains() {
        const THREADS: usize = 4;
        const PANICKING: u64 = 2;
        // Only a broken stop flag reaches this; it fails the test instead of
        // hanging it.
        const PARKED_AT_MOST: Duration = Duration::from_secs(60);
        let items: Vec<u64> = (0..64).collect();
        let decoded = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let never_stopped = AtomicBool::new(false);
        let outcome = std::panic::catch_unwind(|| {
            pool(THREADS).install(|| {
                fan_out_in_order(
                    &items,
                    |item| {
                        decoded.fetch_add(1, Ordering::SeqCst);
                        if *item == PANICKING {
                            panic!("item 2 panicked");
                        }
                        let parked = Instant::now();
                        while !stop.load(Ordering::Acquire) {
                            if parked.elapsed() > PARKED_AT_MOST {
                                never_stopped.store(true, Ordering::SeqCst);
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Ok(*item)
                    },
                    &stop,
                )
            })
        });
        assert!(
            !never_stopped.load(Ordering::SeqCst),
            "the stop flag was never set after the panic"
        );
        // Each chain claimed one item before the flag was set, and none
        // claimed another once it was.
        let decoded = decoded.load(Ordering::SeqCst);
        assert!(
            decoded <= THREADS,
            "{decoded} of {} items decoded after the panic",
            items.len()
        );
        let payload = outcome.expect_err("the panic reaches the caller");
        let message = payload
            .downcast_ref::<&str>()
            .map(|message| message.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        assert_eq!(message, "item 2 panicked");
    }
}
