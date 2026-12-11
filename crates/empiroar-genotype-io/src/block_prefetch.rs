//! Ordered decode-ahead over a [`BlockMetadata`] plan.
//!
//! One producer, one ordered [`PrefetchingBlockScanner::recv`]. The caller
//! supplies the decode. QC, identity policy, and what a decode error means
//! stay outside this module.
//!
//! `depth` is the channel capacity in decoded blocks. Peak decoded blocks
//! are that capacity, plus the item the worker is blocked sending, plus
//! the item the caller currently holds. Depth 2 is therefore up to four
//! decoded blocks, not two.

use std::error::Error;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::genetic_entity_repo::BlockMetadata;
use empiroar_core::cancel::{self, Cancelled};

/// Which rayon pool a prefetch decode may join.
///
/// `SharedGlobal` is the LD adapter: its compute does not occupy the global
/// pool, so a `decode_width > 1` chunk may `par_iter` there. `Dedicated` is
/// GWAS and explicit WGR prefetch. The scanner builds one pool and wraps the
/// caller decode in `install`, so a `par_iter` the closure starts cannot
/// join the pool scoring uses. A `par_iter` outside `install` joins the
/// global pool; that is the defect this enum exists to close.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeExecutor {
    SharedGlobal,
    /// `threads` is the dedicated pool size. `0` is rejected: auto-sizing
    /// belongs at the call site.
    Dedicated {
        threads: usize,
    },
}

/// How the worker decodes a plan.
///
/// `depth` is clamped to at least 1. `decode_width` of 0 is rejected:
/// auto-sizing belongs at the call site, where the caller knows which
/// rayon pool it is allowed to use.
#[derive(Debug, Clone, Copy)]
pub struct PrefetchConfig {
    /// Channel capacity in decoded blocks. Clamped to >= 1.
    /// Callers that want LD's current rule pass `max(depth, decode_width)`.
    depth: usize,
    /// Blocks decoded together on the worker. `1` is serial.
    /// `0` is rejected here; auto-sizing stays at the call site.
    decode_width: usize,
    executor: DecodeExecutor,
}

impl PrefetchConfig {
    pub fn try_new(
        depth: usize,
        decode_width: usize,
        executor: DecodeExecutor,
    ) -> Result<Self, PrefetchConfigError> {
        if decode_width == 0 {
            return Err(PrefetchConfigError::ZeroDecodeWidth);
        }
        if let DecodeExecutor::Dedicated { threads: 0 } = executor {
            return Err(PrefetchConfigError::ZeroDedicatedThreads);
        }
        Ok(Self {
            depth: depth.max(1),
            decode_width,
            executor,
        })
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn decode_width(&self) -> usize {
        self.decode_width
    }

    pub fn executor(&self) -> DecodeExecutor {
        self.executor
    }
}

/// `decode_width` or a dedicated pool size was 0. Auto-sizing is the caller's job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchConfigError {
    ZeroDecodeWidth,
    ZeroDedicatedThreads,
}

impl std::fmt::Display for PrefetchConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroDecodeWidth => {
                write!(f, "decode_width 0 is rejected; auto-size at the call site")
            }
            Self::ZeroDedicatedThreads => {
                write!(
                    f,
                    "Dedicated threads 0 is rejected; resolve the pool size at the call site"
                )
            }
        }
    }
}

impl Error for PrefetchConfigError {}

/// A decode failure, in plan order. The scanner does not skip, log, or abort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockDecodeError {
    pub block_index: usize,
    pub message: String,
}

type ScanItem<T> = Result<T, BlockDecodeError>;

/// How long `Drop` waits for a worker stuck inside a caller decode.
///
/// A dropped receiver already unblocks the next `send`. A decode that does
/// not poll cancel cannot be interrupted; waiting out that call would pin
/// the caller for the rest of the I/O. Two seconds covers a worker that is
/// between blocks. Past that the join moves to a short-lived thread so
/// `Drop` returns and the worker is still joined rather than detached.
const DROP_JOIN_BUDGET: Duration = Duration::from_secs(2);

/// Background decoder over a block plan.
///
/// Yield order is [`BlockMetadata`] plan order. A rayon chunk, when the
/// caller asks for one, is collected in order before send. `Drop` closes
/// the channel and waits up to [`DROP_JOIN_BUDGET`] for the worker. After
/// that the join continues on a helper thread, so the worker is not
/// detached. A caller decode that ignores cancel can outlive `Drop`.
pub struct PrefetchingBlockScanner<T> {
    rx: Option<Receiver<ScanItem<T>>>,
    worker: Option<JoinHandle<()>>,
    /// Set by the worker when it returns because cancel was observed, so a
    /// disconnected `recv` is `Err(Cancelled)` even if the flag was already
    /// cleared by the time the caller wakes.
    worker_saw_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl<T: Send + 'static> PrefetchingBlockScanner<T> {
    /// Spawn a worker over `blocks` in the order given.
    ///
    /// A decode failure is delivered as `Ok(Err(BlockDecodeError))` and does
    /// not stop the worker. The caller decides whether to keep pulling.
    pub fn spawn(
        blocks: Vec<BlockMetadata>,
        config: PrefetchConfig,
        decode: impl Fn(&BlockMetadata) -> Result<T, Box<dyn Error + Send + Sync>>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        let (tx, rx) = sync_channel(config.depth);
        let executor = config.executor;
        let width = config.decode_width;
        let worker_saw_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_cancel = std::sync::Arc::clone(&worker_saw_cancel);
        let worker = std::thread::Builder::new()
            .name("block-prefetch".to_string())
            .spawn(move || {
                run_worker(blocks, tx, width, executor, &decode, &saw_cancel);
            })
            .expect("spawn block prefetch worker");
        Self {
            rx: Some(rx),
            worker: Some(worker),
            worker_saw_cancel,
        }
    }

    /// Next block in plan order, or `Ok(None)` when the plan is exhausted.
    ///
    /// `Err(Cancelled)` if the run was cancelled before the next item.
    /// A decode failure is `Ok(Err(BlockDecodeError))` and does not stop
    /// the worker; the caller decides whether to keep pulling.
    pub fn recv(&mut self) -> Result<Option<ScanItem<T>>, Cancelled> {
        cancel::check_cancelled()?;
        let Some(rx) = self.rx.as_ref() else {
            return self.finish_disconnected();
        };
        match rx.recv() {
            Ok(item) => {
                cancel::check_cancelled()?;
                Ok(Some(item))
            }
            Err(_) => self.finish_disconnected(),
        }
    }

    fn finish_disconnected(&mut self) -> Result<Option<ScanItem<T>>, Cancelled> {
        if let Some(handle) = self.worker.take() {
            if let Err(panic) = handle.join() {
                std::panic::resume_unwind(panic);
            }
        }
        if cancel::is_cancelled()
            || self
                .worker_saw_cancel
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(Cancelled);
        }
        Ok(None)
    }
}

fn join_within(handle: JoinHandle<()>, budget: Duration) {
    let start = Instant::now();
    loop {
        if handle.is_finished() {
            let _ = handle.join();
            return;
        }
        if start.elapsed() >= budget {
            std::thread::spawn(move || {
                let _ = handle.join();
            });
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

impl<T> Drop for PrefetchingBlockScanner<T> {
    fn drop(&mut self) {
        drop(self.rx.take());
        if let Some(handle) = self.worker.take() {
            join_within(handle, DROP_JOIN_BUDGET);
        }
    }
}

fn run_worker<T: Send + 'static>(
    blocks: Vec<BlockMetadata>,
    tx: SyncSender<ScanItem<T>>,
    width: usize,
    executor: DecodeExecutor,
    decode: &(impl Fn(&BlockMetadata) -> Result<T, Box<dyn Error + Send + Sync>> + Send + Sync),
    saw_cancel: &std::sync::atomic::AtomicBool,
) {
    match executor {
        DecodeExecutor::SharedGlobal => {
            run_worker_on(blocks, tx, width, decode, saw_cancel);
        }
        DecodeExecutor::Dedicated { threads } => {
            // install wraps the caller closure, not only decode_chunk's
            // par_iter: a nested par_iter the closure starts must stay off
            // the global pool scoring uses.
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("block-decode-{index}"))
                .build()
                .expect("dedicated decode pool");
            pool.install(|| {
                run_worker_on(blocks, tx, width, decode, saw_cancel);
            });
        }
    }
}

fn run_worker_on<T: Send + 'static>(
    blocks: Vec<BlockMetadata>,
    tx: SyncSender<ScanItem<T>>,
    width: usize,
    decode: &(impl Fn(&BlockMetadata) -> Result<T, Box<dyn Error + Send + Sync>> + Send + Sync),
    saw_cancel: &std::sync::atomic::AtomicBool,
) {
    if note_cancel(saw_cancel) {
        return;
    }
    for chunk in blocks.chunks(width) {
        if note_cancel(saw_cancel) {
            return;
        }
        let decoded = decode_chunk(chunk, &decode);
        if note_cancel(saw_cancel) {
            return;
        }
        for item in decoded {
            if note_cancel(saw_cancel) {
                return;
            }
            if tx.send(item).is_err() {
                return;
            }
        }
    }
}

fn note_cancel(saw_cancel: &std::sync::atomic::AtomicBool) -> bool {
    if cancel::is_cancelled() {
        saw_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        true
    } else {
        false
    }
}

fn decode_chunk<T: Send>(
    chunk: &[BlockMetadata],
    decode: &(impl Fn(&BlockMetadata) -> Result<T, Box<dyn Error + Send + Sync>> + Sync),
) -> Vec<ScanItem<T>> {
    // A one-block chunk stays a direct call. Under Dedicated that call is
    // already inside install, so the closure's own par_iter stays on the
    // dedicated pool. A wider chunk's par_iter joins whichever pool the
    // worker is in: the global pool for SharedGlobal, the dedicated pool
    // when install is active.
    if chunk.len() > 1 {
        chunk
            .par_iter()
            .map(|block| decode_one(block, decode))
            .collect()
    } else {
        chunk
            .iter()
            .map(|block| decode_one(block, decode))
            .collect()
    }
}

fn decode_one<T>(
    block: &BlockMetadata,
    decode: &impl Fn(&BlockMetadata) -> Result<T, Box<dyn Error + Send + Sync>>,
) -> ScanItem<T> {
    decode(block).map_err(|err| BlockDecodeError {
        block_index: block.block_index,
        message: err.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    /// The cancel flag is process-global. Tests that set it run in a child
    /// process; this guard only resets the flag if that child unwinds.
    struct ResetCancel;

    impl Drop for ResetCancel {
        fn drop(&mut self) {
            cancel::reset_cancel();
        }
    }

    fn run_isolated(child: &str) {
        let exact = format!("block_prefetch::tests::{child}");
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                exact.as_str(),
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .expect("run isolated cancel child");
        assert!(
            output.status.success(),
            "isolated child {child} failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn block(index: usize) -> BlockMetadata {
        BlockMetadata {
            row_groups: Vec::new(),
            block_index: index,
            total_variants: 0,
            global_start_snp: 0,
            global_end_snp: 0,
            chromosome: format!("chr{index}"),
        }
    }

    fn config(depth: usize, decode_width: usize, executor: DecodeExecutor) -> PrefetchConfig {
        PrefetchConfig::try_new(depth, decode_width, executor).expect("config")
    }

    fn off_pool() -> DecodeExecutor {
        DecodeExecutor::Dedicated { threads: 1 }
    }

    #[test]
    fn rejects_zero_decode_width() {
        assert!(matches!(
            PrefetchConfig::try_new(2, 0, off_pool()),
            Err(PrefetchConfigError::ZeroDecodeWidth)
        ));
    }

    #[test]
    fn rejects_zero_dedicated_threads() {
        assert!(matches!(
            PrefetchConfig::try_new(2, 1, DecodeExecutor::Dedicated { threads: 0 }),
            Err(PrefetchConfigError::ZeroDedicatedThreads)
        ));
    }

    #[test]
    fn yields_plan_order_when_middle_block_is_slow() {
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);
        let release_worker = Arc::clone(&release);
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1), block(2)],
            config(4, 1, off_pool()),
            move |meta| {
                if meta.block_index == 1 {
                    entered_worker.wait();
                    release_worker.wait();
                }
                Ok(meta.block_index)
            },
        );
        assert_eq!(scanner.recv().unwrap(), Some(Ok(0)));
        entered.wait();
        let (tx, rx) = std::sync::mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || {
            tx.send(scanner.recv()).ok();
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "block 2 must not overtake the blocked middle block"
        );
        release.wait();
        let item = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("middle block");
        assert!(started.elapsed() >= Duration::from_millis(80));
        assert_eq!(item.unwrap(), Some(Ok(1)));
    }

    #[test]
    fn depth_one_blocks_worker_until_recv() {
        let started = Arc::new(Mutex::new(Vec::new()));
        let started_worker = Arc::clone(&started);
        let release = Arc::new(Barrier::new(2));
        let release_worker = Arc::clone(&release);
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1), block(2)],
            config(1, 1, off_pool()),
            move |meta| {
                started_worker.lock().unwrap().push(meta.block_index);
                if meta.block_index == 0 {
                    release_worker.wait();
                }
                Ok(meta.block_index)
            },
        );
        release.wait();
        std::thread::sleep(Duration::from_millis(40));
        // Capacity 1 holds one decoded item. The worker may finish decoding
        // the next block and then block on send. It must not start a third.
        let seen = started.lock().unwrap().clone();
        assert!(
            !seen.contains(&2),
            "depth 1 must block the worker before the third block, saw {seen:?}"
        );
        assert!(seen.contains(&0));
        assert_eq!(scanner.recv().unwrap(), Some(Ok(0)));
        let deadline = Instant::now() + Duration::from_secs(2);
        while started.lock().unwrap().len() < 2 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(started.lock().unwrap().contains(&1));
        assert_eq!(scanner.recv().unwrap(), Some(Ok(1)));
        assert_eq!(scanner.recv().unwrap(), Some(Ok(2)));
        assert_eq!(scanner.recv().unwrap(), None);
    }

    #[test]
    fn drop_joins_worker_blocked_on_send() {
        let entered = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);
        let scanner = PrefetchingBlockScanner::<usize>::spawn(
            vec![block(0), block(1)],
            config(1, 1, off_pool()),
            move |meta| {
                if meta.block_index == 0 {
                    entered_worker.wait();
                }
                Ok(meta.block_index)
            },
        );
        entered.wait();
        // Depth 1: the worker is parked on send of block 0. Drop must
        // close that channel and join, not wait on a timeout.
        let started = Instant::now();
        drop(scanner);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "Drop joined in {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn cancel_before_recv_returns_cancelled_and_worker_exits() {
        run_isolated("cancel_before_recv_child");
    }

    #[test]
    #[ignore = "runs through an isolated parent test"]
    fn cancel_before_recv_child() {
        let _reset = ResetCancel;
        let entered = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1)],
            config(1, 1, off_pool()),
            move |meta| {
                if meta.block_index == 0 {
                    entered_worker.wait();
                }
                Ok(meta.block_index)
            },
        );
        entered.wait();
        cancel::request_cancel();
        let started = Instant::now();
        let result = scanner.recv();
        assert!(matches!(result, Err(Cancelled)));
        drop(scanner);
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn cancel_while_recv_is_blocked_returns_cancelled() {
        run_isolated("cancel_while_recv_is_blocked_child");
    }

    #[test]
    #[ignore = "runs through an isolated parent test"]
    fn cancel_while_recv_is_blocked_child() {
        let _reset = ResetCancel;
        let entered = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);
        let mut scanner = PrefetchingBlockScanner::<usize>::spawn(
            vec![block(0)],
            config(1, 1, off_pool()),
            move |_| {
                entered_worker.wait();
                while !cancel::is_cancelled() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(0)
            },
        );
        entered.wait();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            tx.send(scanner.recv()).ok();
        });
        std::thread::sleep(Duration::from_millis(20));
        cancel::request_cancel();
        let result = rx.recv_timeout(Duration::from_secs(2)).expect("recv");
        assert!(matches!(result, Err(Cancelled)));
    }

    #[test]
    fn panicking_decode_resumes_on_recv() {
        let mut scanner = PrefetchingBlockScanner::<usize>::spawn(
            vec![block(0)],
            config(1, 1, off_pool()),
            |_| panic!("decode panicked"),
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scanner.recv()));
        assert!(result.is_err(), "a panicking decode must not look like EOF");
    }

    #[test]
    fn failing_middle_block_is_returned_and_next_block_follows() {
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1), block(2)],
            config(2, 1, off_pool()),
            |meta| {
                if meta.block_index == 1 {
                    Err("bad block".into())
                } else {
                    Ok(meta.block_index)
                }
            },
        );
        assert_eq!(scanner.recv().unwrap(), Some(Ok(0)));
        match scanner.recv().unwrap() {
            Some(Err(err)) => {
                assert_eq!(err.block_index, 1);
                assert!(err.message.contains("bad block"));
            }
            other => panic!("expected decode error, got {other:?}"),
        }
        assert_eq!(scanner.recv().unwrap(), Some(Ok(2)));
        assert_eq!(scanner.recv().unwrap(), None);
    }

    #[test]
    fn parallel_chunk_preserves_plan_order() {
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1), block(2), block(3)],
            config(4, 4, DecodeExecutor::SharedGlobal),
            |meta| {
                if meta.block_index == 1 {
                    std::thread::sleep(Duration::from_millis(30));
                }
                Ok(meta.block_index)
            },
        );
        let got: Vec<usize> = std::iter::from_fn(|| scanner.recv().unwrap())
            .map(|item| item.expect("decode"))
            .collect();
        assert_eq!(got, vec![0, 1, 2, 3]);
    }

    #[test]
    fn dedicated_decode_stays_on_its_pool() {
        const POOL: usize = 3;
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1)],
            config(2, 2, DecodeExecutor::Dedicated { threads: POOL }),
            |_| {
                assert_eq!(
                    rayon::current_num_threads(),
                    POOL,
                    "dedicated decode must report its own pool size"
                );
                assert!(
                    rayon::current_thread_index().is_some(),
                    "dedicated decode must run inside its pool"
                );
                Ok(0)
            },
        );
        assert!(scanner.recv().unwrap().is_some());
        assert!(scanner.recv().unwrap().is_some());
    }

    /// A one-block chunk does not call `par_iter`. SharedGlobal therefore
    /// stays on the worker thread even when `decode_width` is wider.
    #[test]
    fn one_block_remainder_stays_off_the_pool() {
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0)],
            config(1, 4, DecodeExecutor::SharedGlobal),
            |_| {
                assert!(
                    rayon::current_thread_index().is_none(),
                    "a one-block chunk must not call par_iter"
                );
                Ok(0)
            },
        );
        assert_eq!(scanner.recv().unwrap(), Some(Ok(0)));
    }

    /// SharedGlobal with `decode_width > 1` joins the global pool. That is
    /// the LD path, and it is intentional.
    #[test]
    fn shared_global_wide_chunk_joins_the_global_pool() {
        let global = rayon::current_num_threads();
        let mut scanner = PrefetchingBlockScanner::spawn(
            vec![block(0), block(1)],
            config(2, 2, DecodeExecutor::SharedGlobal),
            move |_| {
                assert!(
                    rayon::current_thread_index().is_some(),
                    "decode_width > 1 on SharedGlobal must join the global pool"
                );
                assert_eq!(rayon::current_num_threads(), global);
                Ok(0)
            },
        );
        assert!(scanner.recv().unwrap().is_some());
        assert!(scanner.recv().unwrap().is_some());
    }

    /// Dedicated decode must not need a free global-pool worker. The consumer
    /// fills that pool with twice as many spinning tasks as it has threads;
    /// the decode's own `par_iter` still sets the flag, and the consumer
    /// finishes. SharedGlobal's chunk `par_iter` waits on the same pool and
    /// hits the timeout.
    #[test]
    fn dedicated_decode_overlaps_a_saturated_global_pool() {
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (outcome, elapsed) = saturate_global_pool(Duration::from_secs(2), {
            let flag = Arc::clone(&flag);
            move || {
                let mut scanner = PrefetchingBlockScanner::spawn(
                    vec![block(0), block(1)],
                    config(2, 2, DecodeExecutor::Dedicated { threads: 2 }),
                    move |_| {
                        (0..4usize).into_par_iter().for_each(|_| {
                            flag.store(true, std::sync::atomic::Ordering::SeqCst);
                        });
                        Ok(0)
                    },
                );
                (scanner.recv().unwrap(), scanner.recv().unwrap())
            }
        });
        assert_eq!(outcome, Some((Some(Ok(0)), Some(Ok(0)))));
        assert!(
            flag.load(std::sync::atomic::Ordering::SeqCst),
            "dedicated inner par_iter must run"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "dedicated decode blocked on the global pool for {elapsed:?}"
        );
    }

    #[test]
    fn shared_global_decode_waits_on_a_saturated_global_pool() {
        let (finished, elapsed) = saturate_global_pool(Duration::from_secs(2), || {
            let mut scanner = PrefetchingBlockScanner::spawn(
                vec![block(0), block(1)],
                config(2, 2, DecodeExecutor::SharedGlobal),
                |_| Ok(0),
            );
            let _ = scanner.recv();
            true
        });
        assert!(
            finished.is_none() && elapsed >= Duration::from_secs(2),
            "SharedGlobal finished={finished:?} in {elapsed:?}; it must wait on the saturated pool"
        );
    }

    /// Fill the global pool, then run `body`.
    ///
    /// `body` starts only after `current_num_threads()` workers are spinning,
    /// so a decode spawned earlier cannot finish on a still-idle pool. On
    /// timeout the workers are released and this waits for `body`, so a
    /// decode that joined the pool cannot outlive the test. `Ok(None)` is
    /// the timeout: `body` had not returned a value.
    fn saturate_global_pool<T: Send + 'static>(
        budget: Duration,
        body: impl FnOnce() -> T + Send + 'static,
    ) -> (Option<T>, Duration) {
        let hold = Arc::new(std::sync::atomic::AtomicBool::new(true));
        // A Barrier deadlocks here: its last arrival can be queued behind the
        // spinners it is trying to release. An atomic count does not.
        let spinning = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let n = rayon::current_num_threads() * 2;
        for _ in 0..n {
            let hold = Arc::clone(&hold);
            let spinning = Arc::clone(&spinning);
            rayon::spawn(move || {
                spinning.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                while hold.load(std::sync::atomic::Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
                spinning.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            });
        }
        let ready_by = Instant::now() + Duration::from_secs(2);
        while spinning.load(std::sync::atomic::Ordering::SeqCst) < rayon::current_num_threads() {
            assert!(Instant::now() < ready_by, "global pool did not fill");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let started = Instant::now();
            let value = body();
            let _ = done_tx.send((value, started.elapsed()));
        });
        let outcome = match done_rx.recv_timeout(budget) {
            Ok((value, elapsed)) => (Some(value), elapsed),
            Err(_) => {
                hold.store(false, std::sync::atomic::Ordering::SeqCst);
                let _ = done_rx
                    .recv()
                    .expect("body returns once the pool is released");
                (None, budget)
            }
        };
        hold.store(false, std::sync::atomic::Ordering::SeqCst);
        outcome
    }
}
