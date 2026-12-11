//! Peak memory and wall time of evaluating many carrier-term combos over one
//! shared call table. Ignored by default; run in release under a peak-RSS
//! probe, for example:
//!
//! `/usr/bin/time -l cargo test --release -p empiroar-multicombo --lib walk::bench_tests -- --ignored --nocapture`

use std::time::Instant;

use empiroar_core::genotype_orientation::ParquetAltCoded;
use empiroar_core::ETXRoaringGenotype;
use rayon::prelude::*;
use serde_json::json;

use crate::test_cohort::{plan, resolve};
use crate::{CallTable, ConditionWalk, MissingPolicy, OrientationPolicy};

const N_SAMPLES: usize = 100_000;
const N_VARIANTS: usize = 2_000;
const N_COMBOS: usize = 1_000;

/// SplitMix64: deterministic and dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn id(v: usize) -> String {
    format!("chr1:{}:A:G", v + 1)
}

/// 5% het, 1% hom-alt, 2% missing per variant.
fn variant(rng: &mut Rng, v: usize) -> ETXRoaringGenotype {
    let mut row = ETXRoaringGenotype::new(id(v));
    for sample in 0..N_SAMPLES as u32 {
        match rng.below(100) {
            0..=4 => row.hets.add(sample),
            5 => row.encoded_homs.add(sample),
            6..=7 => row.missings.add(sample),
            _ => {}
        }
    }
    row
}

/// Three conditions of two `[1, 2]` terms each.
fn combos(rng: &mut Rng) -> String {
    (0..N_COMBOS)
        .map(|c| {
            let conditions: Vec<_> = (0..3)
                .map(|k| {
                    let a = rng.below(N_VARIANTS);
                    let b = (a + 1 + rng.below(N_VARIANTS - 1)) % N_VARIANTS;
                    json!({"output_value": 2 - k.min(2), "variant_calls": [
                        {"variant": id(a), "call": [1, 2]},
                        {"variant": id(b), "call": [1, 2]}]})
                })
                .collect();
            json!({"type": "multicombo", "name": format!("c{c}"), "default_value": 0,
                   "conditions": conditions})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn carrier_term_combos_over_a_shared_table() {
    let mut rng = Rng(41);
    let mut table = CallTable::new(N_SAMPLES as u32);
    for v in 0..N_VARIANTS {
        let row = variant(&mut rng, v);
        table.insert(
            &row.variant_id,
            ParquetAltCoded::from_harmonized_genotype(&row),
        );
    }
    let jsonl = combos(&mut rng);

    let orientation = OrientationPolicy::RemapSwapped;
    let plan = plan(&jsonl, orientation);
    let resolution = resolve(&plan, &table, orientation);
    let walk = ConditionWalk::new(MissingPolicy::NullIfAmbiguous);
    let start = Instant::now();
    let nulls: u64 = plan
        .combos()
        .par_iter()
        .map(|combo| {
            let bound = resolution
                .bind(combo, &table)
                .expect("every variant present");
            walk.evaluate(&bound).counts().null
        })
        .sum();
    eprintln!(
        "multicombo bench: {N_COMBOS} combos x 3 conditions x 2 [1,2] terms over \
         {N_VARIANTS} variants x {N_SAMPLES} samples: {:.3} s, {nulls} nulls",
        start.elapsed().as_secs_f64()
    );
}
