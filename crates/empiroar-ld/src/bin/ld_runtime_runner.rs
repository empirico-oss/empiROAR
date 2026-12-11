use std::env;
use std::path::Path;
use std::time::Instant;

use empiroar_ld::parquet_ld::{calculate_ld_from_parquet, LDConfig, LdMetrics};
use empiroar_runtime::logging::init_logging;

fn parse_arg<T: std::str::FromStr>(args: &[String], idx: usize, name: &str) -> T {
    args.get(idx)
        .unwrap_or_else(|| panic!("missing argument: {name}"))
        .parse::<T>()
        .unwrap_or_else(|_| panic!("invalid value for {name}: {}", args[idx]))
}

fn main() {
    init_logging();
    let args: Vec<String> = env::args().collect();
    if args.len() != 7 {
        eprintln!(
            "usage: ld_runtime_runner <input_roar_dir> <output_parquet> <window_kb> <window_variants> <window_r2> <threads>"
        );
        std::process::exit(2);
    }

    let input_roar_dir = &args[1];
    let output_parquet = &args[2];
    let window_kb: u32 = parse_arg(&args, 3, "window_kb");
    let window_variants: usize = parse_arg(&args, 4, "window_variants");
    let window_r2: f64 = parse_arg(&args, 5, "window_r2");
    let threads: usize = parse_arg(&args, 6, "threads");

    // Thin shim: preserve the historical reporter output (both r² and D').
    // The richer flag surface lives behind `empiroar ld`.
    let config = LDConfig {
        window_kb,
        ld_window: window_variants,
        window_r2: Some(window_r2),
        num_threads: threads,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };

    let start = Instant::now();
    calculate_ld_from_parquet(Path::new(input_roar_dir), config, Path::new(output_parquet))
        .unwrap_or_else(|e| {
            eprintln!("roar ld run failed: {e}");
            std::process::exit(1);
        });
    let elapsed = start.elapsed();
    println!("ROAR_LD_ELAPSED_SECONDS={:.6}", elapsed.as_secs_f64());
}
