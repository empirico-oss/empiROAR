//! In-process throughput of the IVW aggregators, isolated from parquet I/O.
//!
//! `empiroar meta` wall time is dominated by reading and writing parquet, so an
//! end-to-end A/B cannot resolve a change to the pooling arithmetic on a shared
//! host. This test times `aggregate` alone over a deterministic synthetic
//! workload and prints ns per variant. It asserts nothing about speed and is
//! `#[ignore]`d; run it in release on both refs being compared:
//!
//! ```text
//! cargo test --release -p empiroar-gwas --lib meta::aggregate_throughput_tests -- --ignored --nocapture
//! ```
//!
//! Deltas of about 2% or less between two builds may be code-layout effects
//! (function and loop alignment), not the change under test. Confirm an
//! attribution with a codegen diff of the hot functions, or by pinning
//! function alignment on both arms, e.g.
//! `RUSTFLAGS='-C llvm-args=-align-all-functions=6'`.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use crate::entities::RegressionType;
use crate::meta::aggregator::{InverseVarianceFE, InverseVarianceReDl, VariantMetaAggregator};
use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::{MetaContribution, VariantKey};

const N_VARIANTS: usize = 200_000;
const N_COHORTS: usize = 10;
const REPEATS: usize = 7;

/// SplitMix64, so the workload is identical on every ref without a rand dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn workload() -> Vec<Vec<MetaContribution>> {
    let mut rng = SplitMix64(0x6d65_7461);
    (0..N_VARIANTS)
        .map(|v| {
            let dominated = v % 50 == 0;
            (0..N_COHORTS)
                .map(|c| {
                    let se = if dominated && c == 0 {
                        1e-4
                    } else {
                        0.01 + 0.2 * rng.unit()
                    };
                    MetaContribution {
                        cohort_idx: c as u16,
                        beta: (rng.unit() - 0.5) as f32 * 0.4,
                        se: se as f32,
                        n_samples: 10_000,
                        n_cases: 0,
                        n_controls: 0,
                        n_alt_alleles: 0,
                        n_ref_alleles: 0,
                        regression_type: RegressionType::LinearRegression,
                        min_cell_count: 0,
                    }
                })
                .collect()
        })
        .collect()
}

fn time_ns_per_variant(
    agg: &dyn VariantMetaAggregator,
    rows: &[Vec<MetaContribution>],
) -> Vec<f64> {
    let key = VariantKey::new(Arc::from("qt"), Arc::from("chr1:1:A:C"));
    let chrom: Arc<str> = Arc::from("chr1");
    let mut samples = Vec::with_capacity(REPEATS);
    for _ in 0..=REPEATS {
        let start = Instant::now();
        for contribs in rows {
            black_box(agg.aggregate(&key, Arc::clone(&chrom), 1, black_box(contribs)));
        }
        samples.push(start.elapsed().as_nanos() as f64 / rows.len() as f64);
    }
    samples.remove(0);
    samples.sort_by(f64::total_cmp);
    samples
}

#[test]
#[ignore = "throughput measurement; run in release with --ignored --nocapture"]
fn aggregate_throughput() {
    let rows = workload();
    let resolver = Arc::new(CohortResolver::new(
        (0..N_COHORTS).map(|c| format!("c{c}")).collect(),
    ));
    let fe = InverseVarianceFE::new(Arc::clone(&resolver));
    let re = InverseVarianceReDl::new(resolver);
    println!("| method | variants x cohorts | repeats | min ns/variant | median ns/variant | max ns/variant |");
    println!("|---|---|---|---|---|---|");
    for (name, agg) in [
        ("IVW_FE", &fe as &dyn VariantMetaAggregator),
        ("IVW_RE_DL", &re),
    ] {
        let s = time_ns_per_variant(agg, &rows);
        println!(
            "| {name} | {N_VARIANTS} x {N_COHORTS} | {REPEATS} | {:.1} | {:.1} | {:.1} |",
            s[0],
            s[REPEATS / 2],
            s[REPEATS - 1]
        );
    }
}
