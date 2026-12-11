//! Caller latency of an info line on the session subscriber.
//!
//! Reports absolute p50/p99 and the drop count, compares info against off,
//! and records the stalls the issue names. A stalled stderr pipe fills the
//! lossy console queue (`CONSOLE_QUEUE_BOUND`); further lines are dropped and
//! the caller still returns. A stalled console writer is the same queue in
//! front of a writer that parks after accepting one line. It does not hold the
//! session lock and does not measure `RunLogSession`. Off stays an atomic
//! `log::max_level` check.
//!
//! `tracing::info!` is used for the stall cases. `log::info!` is forwarded by
//! the process `LogTracer` to the subscriber `init_logging` already installed,
//! so it cannot be redirected with `with_default`.
//!
//! ```text
//! cargo bench -p empiroar-runtime --bench run_log_latency
//! ```

use std::io::{self, Write};

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use tracing_appender::non_blocking::NonBlockingBuilder;
use tracing_subscriber::layer::SubscriberExt;

const CALLS: usize = 4_000;
const THREADS: usize = 4;
/// Smaller than production so the stall fills the bound inside the bench.
const STALL_QUEUE_BOUND: usize = 64;

fn percentile(mut samples: Vec<Duration>, p: f64) -> Duration {
    assert!(!samples.is_empty(), "percentile of an empty sample");
    samples.sort();
    let index = ((samples.len() as f64) * p).ceil() as usize - 1;
    samples[index.min(samples.len() - 1)]
}

fn report(label: &str, samples: &[Duration], dropped: u64, bound: usize) {
    let p50 = percentile(samples.to_vec(), 0.50);
    let p99 = percentile(samples.to_vec(), 0.99);
    eprintln!(
        "{label}: n={} p50={p50:?} p99={p99:?} dropped={dropped} queue_bound={bound}",
        samples.len()
    );
}

fn time_log_info(calls: usize) -> Vec<Duration> {
    let mut samples = Vec::with_capacity(calls);
    for index in 0..calls {
        let start = Instant::now();
        log::info!("latency sample {index}");
        samples.push(start.elapsed());
    }
    samples
}

/// Writer that accepts `accept` lines, then parks. The worker blocks in
/// `write`, which is what fills the lossy queue.
struct Stall {
    release: Arc<Mutex<bool>>,
    accepted: Arc<Mutex<usize>>,
    accept: usize,
}

impl Write for Stall {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut accepted = self.accepted.lock().unwrap_or_else(|err| err.into_inner());
        if *accepted >= self.accept || *self.release.lock().unwrap_or_else(|err| err.into_inner()) {
            drop(accepted);
            thread::park();
            return Ok(buf.len());
        }
        *accepted += 1;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Stall {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        Stall {
            release: Arc::clone(&self.release),
            accepted: Arc::clone(&self.accepted),
            accept: self.accept,
        }
    }
}

struct Measured {
    samples: Vec<Duration>,
    dropped: u64,
}

/// Time `tracing::info!` against a local subscriber whose worker writes to
/// `stall`. Once the worker parks, the caller meets the bounded lossy queue.
fn measure_stalled(stall: Stall) -> Measured {
    let (non_blocking, guard) = NonBlockingBuilder::default()
        .buffered_lines_limit(STALL_QUEUE_BOUND)
        .lossy(true)
        .finish(stall);
    let dropped = non_blocking.error_counter();
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(non_blocking)
        .event_format(empiroar_runtime::logging::EmpiroarFormat);
    let subscriber = tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new("info"))
        .with(layer);
    let before = dropped.dropped_lines();
    let mut samples = Vec::with_capacity(CALLS);
    tracing::subscriber::with_default(subscriber, || {
        for index in 0..CALLS {
            let start = Instant::now();
            tracing::info!("stall sample {index}");
            samples.push(start.elapsed());
        }
    });
    let dropped = dropped.dropped_lines().saturating_sub(before) as u64;
    drop(guard);
    Measured { samples, dropped }
}

fn measure_threads(calls_per_thread: usize) -> Vec<Duration> {
    let samples = Mutex::new(Vec::with_capacity(calls_per_thread * THREADS));
    thread::scope(|scope| {
        for _ in 0..THREADS {
            let samples = &samples;
            scope.spawn(move || {
                for index in 0..calls_per_thread {
                    let start = Instant::now();
                    log::info!("threaded sample {index}");
                    samples
                        .lock()
                        .unwrap_or_else(|err| err.into_inner())
                        .push(start.elapsed());
                }
            });
        }
    });
    samples.into_inner().unwrap_or_else(|err| err.into_inner())
}

fn main() {
    empiroar_runtime::logging::init_logging();
    log::set_max_level(log::LevelFilter::Info);
    let info = time_log_info(CALLS);
    report(
        "info",
        &info,
        0,
        empiroar_runtime::logging::CONSOLE_QUEUE_BOUND,
    );

    log::set_max_level(log::LevelFilter::Off);
    let off = time_log_info(CALLS);
    report("off", &off, 0, 0);
    log::set_max_level(log::LevelFilter::Info);

    let threaded = measure_threads(CALLS / THREADS);
    report(
        "threaded info",
        &threaded,
        0,
        empiroar_runtime::logging::CONSOLE_QUEUE_BOUND,
    );

    // Stalled stderr: the worker parks after one line. The caller still
    // returns. Drops are counted against the bench queue bound.
    let stderr = measure_stalled(Stall {
        release: Arc::new(Mutex::new(true)),
        accepted: Arc::new(Mutex::new(0)),
        accept: 0,
    });
    assert!(
        stderr.dropped > 0,
        "stalled stderr did not fill the queue (dropped={})",
        stderr.dropped
    );
    report(
        "stalled stderr",
        &stderr.samples,
        stderr.dropped,
        STALL_QUEUE_BOUND,
    );

    // Stalled console writer: same lossy queue, writer parks after accepting
    // one line. This does not hold the session lock and does not measure
    // `RunLogSession`. The session spool is its own lossy queue, attached
    // after the subscriber is installed. The bound recorded here is the
    // console queue bound.
    let console = measure_stalled(Stall {
        release: Arc::new(Mutex::new(false)),
        accepted: Arc::new(Mutex::new(0)),
        accept: 1,
    });
    assert!(
        console.dropped > 0,
        "stalled console writer did not fill the queue (dropped={})",
        console.dropped
    );
    report(
        "stalled console writer",
        &console.samples,
        console.dropped,
        STALL_QUEUE_BOUND,
    );
}
