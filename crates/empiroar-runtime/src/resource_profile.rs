use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arrow::array::{ArrayRef, Float64Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use empiroar_parquet::{
    record_batch_by_name, ParquetWriteOptions, PartitionedSchema, PreparedTableWrite,
};
use sysinfo::{
    CpuRefreshKind, ProcessesToUpdate, RefreshKind, System, MINIMUM_CPU_UPDATE_INTERVAL,
};

use empiroar_storage::StorageBackend;

use crate::run_metadata::ResourceProfileSummary;

#[derive(Debug, Clone)]
pub struct ResourceSample {
    /// Unix epoch milliseconds. The series is sampled at sub-second intervals,
    /// so whole seconds would collapse every sample in a second onto one timestamp.
    pub timestamp_unix_millis: i64,
    pub mem_resident_gib: f64,
    pub cpu_percent: f64,
    pub vms_gib: f64,
}

#[derive(Debug, Clone)]
pub struct ResourceProfileConfig {
    pub enabled: bool,
    pub interval: Duration,
    pub output_timeseries_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResourceProfileOutcome {
    pub summary: Option<ResourceProfileSummary>,
    pub samples: Option<Vec<ResourceSample>>,
    pub output_timeseries_path: Option<String>,
}

#[derive(Debug, Default)]
pub struct ResourceProfileAccumulator {
    count: u64,
    mem_resident_sum_gib: f64,
    cpu_sum_pct: f64,
    mem_resident_min_gib: f64,
    mem_resident_max_gib: f64,
    cpu_min_pct: f64,
    cpu_max_pct: f64,
}

impl ResourceProfileAccumulator {
    pub fn add_sample(&mut self, sample: &ResourceSample) {
        if self.count == 0 {
            self.mem_resident_min_gib = sample.mem_resident_gib;
            self.mem_resident_max_gib = sample.mem_resident_gib;
            self.cpu_min_pct = sample.cpu_percent;
            self.cpu_max_pct = sample.cpu_percent;
        } else {
            self.mem_resident_min_gib = self.mem_resident_min_gib.min(sample.mem_resident_gib);
            self.mem_resident_max_gib = self.mem_resident_max_gib.max(sample.mem_resident_gib);
            self.cpu_min_pct = self.cpu_min_pct.min(sample.cpu_percent);
            self.cpu_max_pct = self.cpu_max_pct.max(sample.cpu_percent);
        }

        self.count += 1;
        self.mem_resident_sum_gib += sample.mem_resident_gib;
        self.cpu_sum_pct += sample.cpu_percent;
    }

    pub fn summary(&self) -> Option<ResourceProfileSummary> {
        if self.count == 0 {
            return None;
        }

        let count = self.count as f64;
        Some(ResourceProfileSummary {
            mem_resident_min_gib: self.mem_resident_min_gib,
            mem_resident_max_gib: self.mem_resident_max_gib,
            mem_resident_mean_gib: self.mem_resident_sum_gib / count,
            cpu_min_pct: self.cpu_min_pct,
            cpu_max_pct: self.cpu_max_pct,
            cpu_mean_pct: self.cpu_sum_pct / count,
        })
    }
}

pub struct ResourceProfileSession {
    profiler: Option<ResourceProfiler>,
    output_timeseries_path: Option<String>,
}

impl ResourceProfileSession {
    pub fn start(config: ResourceProfileConfig) -> Self {
        let profiler = if config.enabled {
            Some(ResourceProfiler::start(
                config.interval.max(Duration::from_millis(100)),
                config.output_timeseries_path.is_some(),
            ))
        } else {
            None
        };

        Self {
            profiler,
            output_timeseries_path: config.output_timeseries_path,
        }
    }

    pub fn finish(mut self) -> ResourceProfileOutcome {
        let (summary, samples) = match self.profiler.take() {
            Some(profiler) => profiler.stop_and_collect(),
            None => (None, None),
        };

        ResourceProfileOutcome {
            summary,
            samples,
            output_timeseries_path: self.output_timeseries_path,
        }
    }

    pub fn abort(mut self) {
        if let Some(profiler) = self.profiler.take() {
            let _ = profiler.stop_and_collect();
        }
    }
}

pub struct ResourceProfiler {
    stop: Arc<AtomicBool>,
    stop_tx: Option<mpsc::Sender<()>>,
    handle: Option<thread::JoinHandle<()>>,
    accumulator: Arc<Mutex<ResourceProfileAccumulator>>,
    samples: Option<Arc<Mutex<Vec<ResourceSample>>>>,
}

impl ResourceProfiler {
    pub fn start(interval: Duration, record_timeseries: bool) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_tx, stop_rx) = mpsc::channel();
        let accumulator = Arc::new(Mutex::new(ResourceProfileAccumulator::default()));
        let samples = if record_timeseries {
            Some(Arc::new(Mutex::new(Vec::new())))
        } else {
            None
        };

        let stop_thread = stop.clone();
        let accumulator_thread = accumulator.clone();
        let samples_thread = samples.clone();
        // Allow sub-second sampling to capture short-lived memory spikes in Level 0.
        // CPU% may be less stable at very small intervals, but RSS/VMS snapshots remain useful.
        let sample_interval = interval.max(Duration::from_millis(100));

        let handle = thread::spawn(move || {
            let mut system = System::new_with_specifics(
                RefreshKind::nothing().with_cpu(CpuRefreshKind::nothing()),
            );
            system.refresh_cpu_list(CpuRefreshKind::nothing());
            let num_cpus = system.cpus().len();
            let max_cpu_percent = (num_cpus * 100) as f64;

            let pid = sysinfo::get_current_pid().ok();

            // One sample before the CPU-usage wait. sysinfo needs
            // `MINIMUM_CPU_UPDATE_INTERVAL` between refreshes before
            // `cpu_usage` is meaningful, but RSS and VMS are valid on the
            // first refresh. A run shorter than that wait — the ci-profile
            // GWAS policy fixture — otherwise stops with an empty series
            // and writes no time-series file.
            record_sample(
                &mut system,
                pid,
                max_cpu_percent,
                &accumulator_thread,
                samples_thread.as_ref(),
            );

            if pid.is_some() {
                match stop_rx.recv_timeout(MINIMUM_CPU_UPDATE_INTERVAL) {
                    Ok(_) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }

            while !stop_thread.load(Ordering::Relaxed) {
                let sample_start = std::time::Instant::now();
                record_sample(
                    &mut system,
                    pid,
                    max_cpu_percent,
                    &accumulator_thread,
                    samples_thread.as_ref(),
                );

                let elapsed = sample_start.elapsed();
                if elapsed < sample_interval {
                    let remaining = sample_interval - elapsed;
                    match stop_rx.recv_timeout(remaining) {
                        Ok(_) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
        });

        Self {
            stop,
            stop_tx: Some(stop_tx),
            handle: Some(handle),
            accumulator,
            samples,
        }
    }

    pub fn stop_and_collect(
        mut self,
    ) -> (Option<ResourceProfileSummary>, Option<Vec<ResourceSample>>) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }

        let summary = self
            .accumulator
            .lock()
            .ok()
            .and_then(|stats| stats.summary());

        let samples = match self.samples {
            Some(samples) => samples.lock().ok().map(|vec| vec.clone()),
            None => None,
        };

        (summary, samples)
    }
}

/// One RSS/VMS/CPU snapshot of `pid`, recorded into the accumulator and,
/// when a time series was requested, into `samples`.
///
/// A missing pid or a process that has already exited records nothing.
/// `cpu_usage` is 0 until sysinfo has seen two refreshes
/// `MINIMUM_CPU_UPDATE_INTERVAL` apart; the memory fields are valid on the
/// first call.
fn record_sample(
    system: &mut System,
    pid: Option<sysinfo::Pid>,
    max_cpu_percent: f64,
    accumulator: &Mutex<ResourceProfileAccumulator>,
    samples: Option<&Arc<Mutex<Vec<ResourceSample>>>>,
) {
    let Some(pid) = pid else {
        return;
    };
    let pid_list = [pid];
    system.refresh_processes(ProcessesToUpdate::Some(&pid_list), false);
    let Some(process) = system.process(pid) else {
        return;
    };
    let sample = ResourceSample {
        timestamp_unix_millis: current_unix_millis(),
        mem_resident_gib: bytes_to_gib(process.memory()),
        vms_gib: bytes_to_gib(process.virtual_memory()),
        cpu_percent: (process.cpu_usage() as f64).min(max_cpu_percent),
    };
    record_sample_into(&sample, accumulator, samples);
}

/// Push `sample` into the accumulator and, when a time series was requested,
/// into `samples`. Both guards are taken before either structure is mutated,
/// so a poisoned samples lock cannot leave the summary ahead of the series.
fn record_sample_into(
    sample: &ResourceSample,
    accumulator: &Mutex<ResourceProfileAccumulator>,
    samples: Option<&Arc<Mutex<Vec<ResourceSample>>>>,
) {
    let mut stats = accumulator
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut samples_guard = samples.map(|samples| {
        samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    stats.add_sample(sample);
    if let Some(samples_guard) = samples_guard.as_mut() {
        samples_guard.push(sample.clone());
    }
}

pub fn write_resource_profile_timeseries(
    samples: &[ResourceSample],
    output_path: &str,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if samples.is_empty() {
        return Ok(());
    }

    let timestamps: Vec<i64> = samples.iter().map(|s| s.timestamp_unix_millis).collect();
    let mem_resident_gib: Vec<f64> = samples.iter().map(|s| s.mem_resident_gib).collect();
    let cpu_percent: Vec<f64> = samples.iter().map(|s| s.cpu_percent).collect();
    let vms_gib: Vec<f64> = samples.iter().map(|s| s.vms_gib).collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_unix_millis", DataType::Int64, false),
        Field::new("mem_resident_gib", DataType::Float64, false),
        Field::new("cpu_percent", DataType::Float64, false),
        Field::new("vms_gib", DataType::Float64, false),
    ]));

    let record_batch = record_batch_by_name(
        &schema,
        vec![
            (
                "timestamp_unix_millis",
                Arc::new(Int64Array::from(timestamps)) as ArrayRef,
            ),
            (
                "mem_resident_gib",
                Arc::new(Float64Array::from(mem_resident_gib)),
            ),
            ("cpu_percent", Arc::new(Float64Array::from(cpu_percent))),
            ("vms_gib", Arc::new(Float64Array::from(vms_gib))),
        ],
    )?;

    // `output_path` names the file, so split off its directory. Splitting on
    // '/' rather than using `Path` keeps `gs://bucket/...` intact.
    let (dir, file_name) = output_path.rsplit_once('/').unwrap_or((".", output_path));

    // One unpartitioned file written to its exact path: a re-run replaces
    // just this file, and the containing directory — shared with run
    // metadata and logs — is never cleared or refused by directory-level
    // write-mode policy.
    PreparedTableWrite::exact_file(
        storage,
        dir,
        file_name,
        &PartitionedSchema::from_file(schema, &[])?,
    )?
    .write(
        storage,
        std::slice::from_ref(&record_batch),
        &ParquetWriteOptions::default(),
    )?;
    Ok(())
}

fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / crate::run_metadata::BYTES_PER_GIB
}

fn unix_millis_from_duration(d: Duration) -> i64 {
    i64::try_from(d.as_millis()).unwrap_or(i64::MAX)
}

fn current_unix_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(unix_millis_from_duration)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unix_millis_from_duration_keeps_in_range_values() {
        assert_eq!(unix_millis_from_duration(Duration::from_millis(0)), 0);
        assert_eq!(
            unix_millis_from_duration(Duration::from_millis(1_700_000_000_000)),
            1_700_000_000_000
        );
    }

    #[test]
    fn unix_millis_from_duration_saturates_past_i64_max() {
        assert!(Duration::from_millis(u64::MAX).as_millis() > i64::MAX as u128);
        assert_eq!(
            unix_millis_from_duration(Duration::from_millis(u64::MAX)),
            i64::MAX
        );
    }

    #[test]
    fn record_sample_into_writes_the_same_sample_to_summary_and_series() {
        let sample = ResourceSample {
            timestamp_unix_millis: 1_700_000_000_000,
            mem_resident_gib: 1.25,
            cpu_percent: 40.0,
            vms_gib: 3.5,
        };
        let accumulator = Mutex::new(ResourceProfileAccumulator::default());
        let samples = Arc::new(Mutex::new(Vec::new()));

        record_sample_into(&sample, &accumulator, Some(&samples));

        let summary = accumulator
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .summary()
            .expect("the sample is counted");
        assert_eq!(summary.mem_resident_min_gib, sample.mem_resident_gib);
        assert_eq!(summary.mem_resident_max_gib, sample.mem_resident_gib);
        assert_eq!(summary.cpu_min_pct, sample.cpu_percent);
        assert_eq!(summary.cpu_max_pct, sample.cpu_percent);

        let recorded = samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(recorded.len(), 1);
        assert_eq!(
            recorded[0].timestamp_unix_millis,
            sample.timestamp_unix_millis
        );
        assert_eq!(recorded[0].mem_resident_gib, sample.mem_resident_gib);
        assert_eq!(recorded[0].cpu_percent, sample.cpu_percent);
        assert_eq!(recorded[0].vms_gib, sample.vms_gib);
    }

    #[test]
    fn the_summary_returns_the_sampled_peak_in_the_bytes_it_was_read_in() {
        let mut accumulator = ResourceProfileAccumulator::default();
        for bytes in [3_000_000_000u64, 5_123_456_789, (1 << 53) - 1, 1] {
            accumulator.add_sample(&ResourceSample {
                timestamp_unix_millis: 0,
                mem_resident_gib: bytes_to_gib(bytes),
                cpu_percent: 0.0,
                vms_gib: 0.0,
            });
        }
        let summary = accumulator.summary().expect("samples were counted");
        assert_eq!(summary.mem_resident_max_bytes(), (1 << 53) - 1);
    }

    #[test]
    fn record_sample_into_without_a_series_only_updates_the_accumulator() {
        let sample = ResourceSample {
            timestamp_unix_millis: 2,
            mem_resident_gib: 0.5,
            cpu_percent: 5.0,
            vms_gib: 1.0,
        };
        let accumulator = Mutex::new(ResourceProfileAccumulator::default());

        record_sample_into(&sample, &accumulator, None);

        assert!(accumulator
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .summary()
            .is_some());
    }
}
