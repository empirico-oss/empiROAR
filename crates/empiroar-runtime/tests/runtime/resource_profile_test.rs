#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use empiroar_runtime::resource_profile::{ResourceProfileAccumulator, ResourceSample};

    #[test]
    fn test_resource_profile_accumulator_summary() {
        let mut accumulator = ResourceProfileAccumulator::default();
        assert!(accumulator.summary().is_none());

        let samples = vec![
            ResourceSample {
                timestamp_unix_millis: 1,
                mem_resident_gib: 1.0,
                cpu_percent: 10.0,
                vms_gib: 2.0,
            },
            ResourceSample {
                timestamp_unix_millis: 2,
                mem_resident_gib: 2.0,
                cpu_percent: 30.0,
                vms_gib: 4.0,
            },
            ResourceSample {
                timestamp_unix_millis: 3,
                mem_resident_gib: 1.5,
                cpu_percent: 20.0,
                vms_gib: 3.0,
            },
        ];

        for sample in &samples {
            accumulator.add_sample(sample);
        }

        let summary = accumulator
            .summary()
            .expect("Expected summary after samples");
        assert_relative_eq!(summary.mem_resident_min_gib, 1.0);
        assert_relative_eq!(summary.mem_resident_max_gib, 2.0);
        assert_relative_eq!(summary.mem_resident_mean_gib, 1.5);
        assert_relative_eq!(summary.cpu_min_pct, 10.0);
        assert_relative_eq!(summary.cpu_max_pct, 30.0);
        assert_relative_eq!(summary.cpu_mean_pct, 20.0);
    }

    /// The resource profile writes through the shared table writer, so this pins
    /// the file it produces: the named path, the schema, the
    /// values, and a compressed codec.
    #[test]
    fn resource_profile_timeseries_round_trips_through_storage() {
        use arrow::array::{Float64Array, Int64Array};
        use empiroar_storage::LocalStorageBackend;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let samples = vec![
            ResourceSample {
                timestamp_unix_millis: 100,
                mem_resident_gib: 1.5,
                cpu_percent: 25.0,
                vms_gib: 3.0,
            },
            ResourceSample {
                timestamp_unix_millis: 160,
                mem_resident_gib: 2.5,
                cpu_percent: 75.0,
                vms_gib: 4.0,
            },
        ];

        let dir = tempfile::tempdir().expect("temp dir");
        // A nested path the writer must create: the old code did this itself for
        // local paths only, `apply_write_mode` now does it for every backend.
        let output_path = dir
            .path()
            .join("run-artifacts")
            .join("resource_profile.parquet")
            .to_string_lossy()
            .to_string();

        empiroar_runtime::resource_profile::write_resource_profile_timeseries(
            &samples,
            &output_path,
            &LocalStorageBackend::new(),
        )
        .expect("writing the timeseries must succeed");

        let file = std::fs::File::open(&output_path)
            .expect("timeseries must land at exactly the requested path");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader");
        let compression = builder
            .metadata()
            .row_group(0)
            .column(0)
            .compression()
            .to_string();
        let batch = builder
            .build()
            .expect("reader")
            .next()
            .expect("one row group")
            .expect("readable batch");

        assert_eq!(
            batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            [
                "timestamp_unix_millis",
                "mem_resident_gib",
                "cpu_percent",
                "vms_gib"
            ],
            "column order is part of the on-disk contract"
        );

        let ints = batch
            .column_by_name("timestamp_unix_millis")
            .expect("timestamp_unix_millis")
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("i64");
        assert_eq!(ints.values(), &[100, 160]);

        let floats = |name: &str| -> Vec<f64> {
            batch
                .column_by_name(name)
                .unwrap_or_else(|| panic!("missing column {name}"))
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("f64")
                .values()
                .to_vec()
        };
        assert_eq!(floats("mem_resident_gib"), vec![1.5, 2.5]);
        assert_eq!(floats("cpu_percent"), vec![25.0, 75.0]);
        assert_eq!(floats("vms_gib"), vec![3.0, 4.0]);

        // Only the codec survives into the footer; parquet stores no ZSTD level.
        assert!(
            compression.starts_with("ZSTD"),
            "the timeseries was uncompressed before adopting the shared write \
             options; got {compression}"
        );
    }

    /// A bare file name has no directory component. The writer falls back to
    /// `"."`, which must not become an empty root or a `create_dir_all("")`.
    #[test]
    fn resource_profile_timeseries_accepts_a_bare_file_name() {
        use empiroar_storage::{InMemoryStorageBackend, StorageBackend};

        let storage = InMemoryStorageBackend::new();
        empiroar_runtime::resource_profile::write_resource_profile_timeseries(
            &[ResourceSample {
                timestamp_unix_millis: 1,
                mem_resident_gib: 1.0,
                cpu_percent: 10.0,
                vms_gib: 2.0,
            }],
            "resource_profile.parquet",
            &storage,
        )
        .expect("a bare file name must be writable");

        assert!(!storage
            .read_file("./resource_profile.parquet")
            .expect("file written under the '.' fallback root")
            .is_empty());
    }

    /// No samples, no file: the summary path is still useful without a
    /// timeseries, and an empty parquet would be noise.
    #[test]
    fn resource_profile_timeseries_writes_no_file_without_samples() {
        use empiroar_storage::LocalStorageBackend;

        let dir = tempfile::tempdir().expect("temp dir");
        let output_path = dir
            .path()
            .join("resource_profile.parquet")
            .to_string_lossy()
            .to_string();

        empiroar_runtime::resource_profile::write_resource_profile_timeseries(
            &[],
            &output_path,
            &LocalStorageBackend::new(),
        )
        .expect("an empty sample set is not an error");

        assert!(!std::path::Path::new(&output_path).exists());
    }

    /// A session stopped before the CPU-usage wait still has a sample.
    ///
    /// The first refresh is RSS/VMS only (`cpu_percent` stays 0 until
    /// sysinfo has seen two refreshes). A run shorter than that wait must
    /// still hand the caller a non-empty series, or a requested local
    /// time-series file is never created.
    #[test]
    fn a_session_stopped_immediately_still_recorded_a_sample() {
        use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
        use std::time::Duration;

        let session = ResourceProfileSession::start(ResourceProfileConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            output_timeseries_path: Some("unused.parquet".to_string()),
        });
        let outcome = session.finish();
        let samples = outcome.samples.expect("a requested series is collected");
        assert!(
            !samples.is_empty(),
            "the first sample is taken before the CPU-usage wait"
        );
        assert!(samples[0].mem_resident_gib > 0.0);
        assert_eq!(samples[0].cpu_percent, 0.0);
    }
}
