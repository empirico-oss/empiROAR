//! `run_spa` timing over a fixed fixture grid. Run with
//! `cargo test -p empiroar-gwas --release --lib -- --ignored --nocapture bench_run_spa_grid`.

use super::tests::{intercept_only_common_variant_spa_case, prod_like_rare_spa_case};
use super::{run_spa, FastSpaCarriers, SpaBoundsInput, SpaConfig};
use std::hint::black_box;
use std::time::{Duration, Instant};

const WARMUP: Duration = Duration::from_millis(100);
const MIN_BATCH: Duration = Duration::from_millis(4);
const SAMPLES: usize = 31;

struct Fixture {
    name: &'static str,
    input: SpaBoundsInput,
    fast: FastSpaCarriers,
    information: f64,
    score_stat: f64,
}

impl Fixture {
    fn new(
        name: &'static str,
        (input, fast, information, score_stat): (SpaBoundsInput, FastSpaCarriers, f64, f64),
    ) -> Self {
        Self {
            name,
            input,
            fast,
            information,
            score_stat,
        }
    }
}

fn grid() -> Vec<Fixture> {
    let rare = |name, mac, case_rate, case_carriers| {
        Fixture::new(
            name,
            prod_like_rare_spa_case(mac, case_rate, case_carriers, 360_000),
        )
    };
    let common = |name, n_total, n_cases, homs, hets| {
        Fixture::new(
            name,
            intercept_only_common_variant_spa_case(n_total, n_cases, homs, hets),
        )
    };
    vec![
        rare("rare_mac40_cc8", 40, 0.045, 8),
        rare("rare_mac126_cc14", 126, 0.045, 14),
        rare("rare_mac126_cc22", 126, 0.045, 22),
        rare("rare_mac126_cc35", 126, 0.045, 35),
        rare("rare_mac126_cc113_sep0.90", 126, 0.045, 113),
        rare("rare_mac1000_cc75", 1_000, 0.045, 75),
        rare("rare_mac1000_cc110", 1_000, 0.045, 110),
        rare("rare_mac260_cc234_extreme", 260, 0.02, 234),
        common(
            "common_af0.2_mild",
            100_000,
            10_000,
            (4_000, 440),
            (32_000, 3_330),
        ),
        common(
            "common_af0.2_mod",
            100_000,
            10_000,
            (4_000, 520),
            (32_000, 3_600),
        ),
        common(
            "common_af0.2_strong",
            100_000,
            10_000,
            (4_000, 640),
            (32_000, 3_900),
        ),
        common(
            "common_af0.05_mod",
            100_000,
            10_000,
            (250, 45),
            (9_500, 1_150),
        ),
        common(
            "common_hfe_extreme",
            400_000,
            790,
            (1_440, 250),
            (45_120, 225),
        ),
    ]
}

fn ns_per_call(fixture: &Fixture, config: &SpaConfig, iters: u64) -> f64 {
    let start = Instant::now();
    for _ in 0..iters {
        black_box(run_spa(
            black_box(fixture.score_stat),
            black_box(fixture.information),
            black_box(&fixture.input),
            black_box(&fixture.fast),
            config,
        ))
        .ok();
    }
    start.elapsed().as_nanos() as f64 / iters as f64
}

fn batch_size(fixture: &Fixture, config: &SpaConfig) -> u64 {
    let mut iters = 1_u64;
    let warm_until = Instant::now() + WARMUP;
    while Instant::now() < warm_until {
        ns_per_call(fixture, config, iters);
    }
    loop {
        let start = Instant::now();
        ns_per_call(fixture, config, iters);
        if start.elapsed() >= MIN_BATCH {
            return iters;
        }
        iters *= 2;
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

#[test]
#[ignore = "timing harness; run with --release --ignored --nocapture"]
fn bench_run_spa_grid() {
    let config = SpaConfig::default();
    for fixture in grid() {
        let outcome = match run_spa(
            fixture.score_stat,
            fixture.information,
            &fixture.input,
            &fixture.fast,
            &config,
        ) {
            Ok(r) => format!(
                "ok p={:.3e} neg_log10_p={:.3}",
                r.p_value(),
                empiroar_regression::neg_log10_chi2_1df_sf(r.chi_square())
            ),
            Err(e) => format!("err={e:?}"),
        };
        let iters = batch_size(&fixture, &config);
        let mut samples: Vec<f64> = (0..SAMPLES)
            .map(|_| ns_per_call(&fixture, &config, iters))
            .collect();
        samples.sort_by(f64::total_cmp);
        let median = quantile(&samples, 0.5);
        println!(
            "spa_bench fixture={} carriers={} median_ns={:.1} p25_ns={:.1} p75_ns={:.1} iters={} {}",
            fixture.name,
            fixture.fast.c.len(),
            median,
            quantile(&samples, 0.25),
            quantile(&samples, 0.75),
            iters,
            outcome,
        );
    }
}
