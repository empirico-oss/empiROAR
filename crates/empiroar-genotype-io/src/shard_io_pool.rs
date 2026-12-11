//! Per-thread reuse of open shard readers, bounded by file descriptor budget.
//!
//! # The problem every sharded format has
//!
//! [`GenotypeBatchSource::next_batch`] is stateless random access called
//! concurrently from a rayon pool, but the thing that answers it is a *stateful*
//! reader: a bgzf cursor, a seekable byte stream, a PGEN record reader. Opening
//! one per call would reopen the same file for every batch; keeping one per
//! shard would hold `threads * shards` descriptors open, and a thousand-shard
//! cohort on sixteen workers exhausts the process limit long before it exhausts
//! memory.
//!
//! What actually happens is narrow: a worker processes one output part file at a
//! time and pulls consecutive batches for it, so it reads the same shard over
//! and over, and at most two when a window straddles a boundary. A small
//! most-recently-used cache per thread therefore hits almost always.
//!
//! # Why eviction is scoped to one pool
//!
//! A decorator stack can hold two sources at once — a reordering source wrapping
//! a reference-checking source wrapping the format's own — and each has its own
//! open readers. Evicting globally would make the two sources evict each other
//! on every batch, turning a cache into a reopen-per-call. So each
//! [`ShardReaderPool`] evicts only its own entries.
//!
//! # Why the handle type is erased
//!
//! The three formats cache three different types, and a thread-local cannot be
//! generic. Storing `Box<dyn Any>` keyed by [`TypeId`] costs one downcast per
//! *span read* — not per variant, and not per byte — which is invisible next to
//! decompressing a genotype block. The alternative, a macro that declares a
//! thread-local per handle type, moves that cost to zero and the readability
//! cost somewhere worse.
//!
//! [`GenotypeBatchSource::next_batch`]: crate::parquet_utils::GenotypeBatchSource::next_batch

use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

/// Open readers kept per worker thread, per pool.
///
/// Four is ample for the "one shard, occasionally two" access pattern while
/// keeping descriptors bounded at `threads * 4` per source.
const READERS_PER_THREAD: usize = 4;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(0);

struct CachedReader {
    pool: u64,
    shard: usize,
    handle: Box<dyn Any>,
}

thread_local! {
    /// One most-recently-used list per handle type. A linear scan beats a map
    /// at this size, and the ordering is the eviction policy.
    static READERS: RefCell<HashMap<TypeId, Vec<CachedReader>>> =
        RefCell::new(HashMap::new());
}

/// A per-source handle onto the calling thread's reader cache.
///
/// Cheap to construct and cheap to clone; the readers themselves live in
/// thread-local storage, so a pool shared across threads gives each of them its
/// own set rather than synchronising one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardReaderPool {
    id: u64,
}

impl ShardReaderPool {
    /// A pool whose entries are evicted independently of every other pool's.
    pub fn new() -> Self {
        Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Run `use_handle` against this thread's reader for `shard`, opening one
    /// with `open` if it is not cached.
    ///
    /// The handle is positioned wherever the last caller left it, so a caller
    /// that needs a known position must seek. That is deliberate: the formats
    /// that use this all seek to a record offset first anyway, and a pool that
    /// rewound on every call would throw away the sequential case it exists to
    /// serve.
    pub fn with_handle<H: 'static, T>(
        &self,
        shard: usize,
        open: impl FnOnce() -> io::Result<H>,
        use_handle: impl FnOnce(&mut H) -> io::Result<T>,
    ) -> io::Result<T> {
        READERS.with(|cell| {
            let mut by_type = cell.borrow_mut();
            let cache = by_type.entry(TypeId::of::<H>()).or_default();

            match cache
                .iter()
                .position(|entry| entry.pool == self.id && entry.shard == shard)
            {
                Some(index) => {
                    let entry = cache.remove(index);
                    cache.insert(0, entry);
                }
                None => {
                    let handle = open()?;
                    cache.insert(
                        0,
                        CachedReader {
                            pool: self.id,
                            shard,
                            handle: Box::new(handle),
                        },
                    );
                    if cache.len() > READERS_PER_THREAD {
                        if let Some(index) = cache
                            .iter()
                            .rposition(|entry| entry.pool == self.id && entry.shard != shard)
                        {
                            cache.remove(index);
                        }
                    }
                }
            }

            let handle = cache[0]
                .handle
                .downcast_mut::<H>()
                .expect("cache is keyed by TypeId, so the handle type cannot differ");
            use_handle(handle)
        })
    }
}

impl Default for ShardReaderPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[derive(Debug)]
    struct Handle(usize);

    #[test]
    fn a_cached_handle_is_reused_rather_than_reopened() {
        let pool = ShardReaderPool::new();
        let opens = AtomicUsize::new(0);

        for _ in 0..5 {
            pool.with_handle(
                0,
                || {
                    opens.fetch_add(1, Ordering::SeqCst);
                    Ok(Handle(0))
                },
                |handle| {
                    handle.0 += 1;
                    Ok(())
                },
            )
            .unwrap();
        }

        assert_eq!(opens.load(Ordering::SeqCst), 1, "one open for five reads");
        let observed = pool
            .with_handle(0, || Ok(Handle(0)), |handle| Ok(handle.0))
            .unwrap();
        assert_eq!(observed, 5, "the same handle must carry its state forward");
    }

    /// The straddling-batch case: alternating between two shards must not
    /// reopen either, or a cohort sharded finely enough would reopen twice per
    /// batch forever.
    #[test]
    fn alternating_between_two_shards_keeps_both_open() {
        let pool = ShardReaderPool::new();
        let opens = AtomicUsize::new(0);

        for round in 0..6 {
            pool.with_handle(
                round % 2,
                || {
                    opens.fetch_add(1, Ordering::SeqCst);
                    Ok(Handle(round))
                },
                |_| Ok(()),
            )
            .unwrap();
        }

        assert_eq!(opens.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn the_cache_is_bounded_and_evicts_the_least_recently_used() {
        let pool = ShardReaderPool::new();
        let opens = AtomicUsize::new(0);

        // Touch more shards than the cache holds; the oldest must go.
        for shard in 0..READERS_PER_THREAD + 2 {
            pool.with_handle(
                shard,
                || {
                    opens.fetch_add(1, Ordering::SeqCst);
                    Ok(Handle(shard))
                },
                |_| Ok(()),
            )
            .unwrap();
        }
        assert_eq!(opens.load(Ordering::SeqCst), READERS_PER_THREAD + 2);

        // The most recent are still cached.
        pool.with_handle(
            READERS_PER_THREAD + 1,
            || -> io::Result<Handle> {
                panic!("the most recently used shard must still be cached")
            },
            |_| Ok(()),
        )
        .unwrap();
    }

    /// The decorator-stack case. Two pools sharing a thread must not evict each
    /// other, or each batch would reopen both.
    #[test]
    fn two_pools_do_not_evict_one_another() {
        let first = ShardReaderPool::new();
        let second = ShardReaderPool::new();
        let opens = AtomicUsize::new(0);

        let open_once = |pool: &ShardReaderPool, shard: usize| {
            pool.with_handle(
                shard,
                || {
                    opens.fetch_add(1, Ordering::SeqCst);
                    Ok(Handle(shard))
                },
                |_| Ok(()),
            )
            .unwrap();
        };

        // Fill the first pool to capacity, then use the second, then come back.
        for shard in 0..READERS_PER_THREAD {
            open_once(&first, shard);
        }
        for shard in 0..READERS_PER_THREAD {
            open_once(&second, shard);
        }
        let before = opens.load(Ordering::SeqCst);
        for shard in 0..READERS_PER_THREAD {
            open_once(&first, shard);
        }
        assert_eq!(
            opens.load(Ordering::SeqCst),
            before,
            "the second pool's entries must not have displaced the first's"
        );
    }

    /// Two formats caching different handle types share a thread but not a
    /// list, so neither can be handed the other's reader.
    #[test]
    fn handles_of_different_types_are_kept_apart() {
        #[derive(Debug)]
        struct Other(&'static str);

        let pool = ShardReaderPool::new();
        pool.with_handle(0, || Ok(Handle(7)), |_| Ok(())).unwrap();
        let other = pool
            .with_handle(0, || Ok(Other("fresh")), |handle| Ok(handle.0))
            .unwrap();
        assert_eq!(other, "fresh");
        let original = pool
            .with_handle(0, || Ok(Handle(0)), |handle| Ok(handle.0))
            .unwrap();
        assert_eq!(original, 7, "the first type's entry must be untouched");
    }

    #[test]
    fn each_thread_gets_its_own_readers() {
        let pool = ShardReaderPool::new();
        let opens = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..3 {
                let opens = Arc::clone(&opens);
                scope.spawn(move || {
                    for _ in 0..4 {
                        pool.with_handle(
                            0,
                            || {
                                opens.fetch_add(1, Ordering::SeqCst);
                                Ok(Handle(0))
                            },
                            |_| Ok(()),
                        )
                        .unwrap();
                    }
                });
            }
        });

        assert_eq!(
            opens.load(Ordering::SeqCst),
            3,
            "one open per thread, not one per call and not one shared"
        );
    }

    #[test]
    fn a_failed_open_is_propagated_and_caches_nothing() {
        let pool = ShardReaderPool::new();
        let error = pool
            .with_handle::<Handle, ()>(9, || Err(io::Error::other("cannot open")), |_| Ok(()))
            .expect_err("the open failure must surface");
        assert_eq!(error.to_string(), "cannot open");

        // Nothing was cached, so a later successful open still runs.
        let opened = pool
            .with_handle(9, || Ok(Handle(1)), |handle| Ok(handle.0))
            .unwrap();
        assert_eq!(opened, 1);
    }
}
