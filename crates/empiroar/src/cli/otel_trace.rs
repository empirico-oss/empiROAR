//! `otel-trace` workload loop dispatched when the `otel` feature is on.

use std::error::Error;

use super::args;

#[cfg(feature = "otel")]
pub(super) fn run_otel_trace_command(args: &args::OtelTraceArgs) -> Result<(), Box<dyn Error>> {
    use log::info;
    use opentelemetry::KeyValue;
    use rand::Rng;
    use std::time::{Duration, Instant};

    let guard = match empiroar_runtime::telemetry::init_tracing() {
        Some(g) => g,
        None => {
            log::error!(
                "OTEL tracing not enabled. Set OTEL_EXPORTER_OTLP_ENDPOINT and ensure OTEL_SDK_DISABLED is not 'true'."
            );
            return Ok(());
        }
    };

    let iterations = args.iterations.unwrap_or(60);

    info!(
        "Trace + metrics loop started. Iterations: {} (0 = infinite)",
        iterations
    );

    let meter = opentelemetry::global::meter("empiroar");

    let counter = meter
        .u64_counter("workload.iterations")
        .with_description("Number of workload loop iterations")
        .build();
    let cpu_histogram = meter
        .f64_histogram("workload.cpu_seconds")
        .with_description("CPU burn time per iteration in seconds")
        .build();
    let memory_histogram = meter
        .f64_histogram("workload.memory_mb")
        .with_description("Memory allocated per iteration (MB)")
        .build();

    let mut rng = rand::thread_rng();
    let mut n = 0u64;

    loop {
        n += 1;
        let cpu_ms: u64 = rng.gen_range(50..500);
        let mem_mb: usize = rng.gen_range(1..100);
        let mem_bytes = mem_mb * 1024 * 1024;

        empiroar_runtime::span_block!("empiroar.otel_trace.iteration", {
            let cpu_duration = Duration::from_millis(cpu_ms);
            let end = Instant::now() + cpu_duration;
            while Instant::now() < end {
                std::hint::spin_loop();
            }
            let allocation = vec![0u8; mem_bytes];
            std::hint::black_box(allocation.as_ptr());
        });

        counter.add(1, [KeyValue::new("workload", "otel-trace")].as_slice());
        cpu_histogram.record(
            cpu_ms as f64 / 1000.0,
            [KeyValue::new("workload", "otel-trace")].as_slice(),
        );
        memory_histogram.record(
            mem_mb as f64,
            [KeyValue::new("workload", "otel-trace")].as_slice(),
        );

        if iterations > 0 && n >= iterations {
            info!("Completed {} iterations, exiting.", n);
            break;
        }

        let sleep_ms: u64 = rng.gen_range(100..800);
        std::thread::sleep(Duration::from_millis(sleep_ms));
    }

    guard.shutdown();
    Ok(())
}
