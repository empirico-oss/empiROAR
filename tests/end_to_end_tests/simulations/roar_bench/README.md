# `.roar` vs PLINK BED — sample-subset deep dive

This workspace contains a focused technical deep dive and a reproducible
simulation comparing the `.roar` Roaring-bitmap genotype encoding used in
`empiroar` against the PLINK BED variant-major 2-bit encoding for the
**sample-subsetting** workload at population scale (500k samples, millions of
variants).

## Layout

```
roar_bench/
├── README.md                         # this file
├── docs/
│   ├── overview_roar_vs_plink_bed.md
│   ├── simd_cache_optimizations_roar_vs_plink.md
│   └── sample_set_operations_roar_vs_array_mask.md
├── sample_subset_simulation.rs       # registered as a Cargo example
├── run_simulation.sh                 # benchmark + profiler driver
└── results/                          # JSON + markdown + profiler artifacts
```

The simulation is registered in `crates/empiroar/Cargo.toml` as the
`sample_subset_simulation` example so that `cargo run --example
sample_subset_simulation` builds it through the normal toolchain while keeping
all related artifacts colocated under this folder.

## What the simulation measures

For a fixed population size (default **500 000 samples**) and a configurable
total variant count (default **1 000 000 variants**, streamed in batches), it
runs two independent arms over the **same** synthetic genotype data:

1. **BED arm (full-row read + mask).** Per variant, decode every packed
   2-bit genotype, apply the sample-subset mask, and count selected
   het/hom-alt/missing samples. This mirrors how a tool that reads raw `.bed`
   bytes and applies a sample filter would access memory.
2. **Roar arm (bitmap intersect).** Per variant, intersect the het, hom-alt,
   and missing Roaring bitmaps with the subset bitmap and read the
   cardinality, mirroring [`SampleFilterBuilder`](../../../../crates/empiroar/src/sample_utils.rs)
   in production code.

Both arms produce identical counts (verified at the end of every batch); the
comparison is purely about CPU work, memory traffic, and cache behavior.

## Quick start (Apple Silicon)

```bash
# 1. Build (release)
cargo build --release --example sample_subset_simulation

# 2. Smoke test (small N, single batch) — completes in seconds.
./tests/end_to_end_tests/simulations/roar_bench/run_simulation.sh --smoke

# 3. Full default scenario (500k samples, 1M variants, 10% subset).
./tests/end_to_end_tests/simulations/roar_bench/run_simulation.sh

# 4. With Apple Silicon CPU/cache counters via xctrace.
./tests/end_to_end_tests/simulations/roar_bench/run_simulation.sh --profile xctrace

# 5. With samply user-space sampling profiler.
cargo install samply           # one-time install
./tests/end_to_end_tests/simulations/roar_bench/run_simulation.sh --profile samply
```

Results are written to `results/<scenario_label>/` as `metrics.json`,
`summary.md`, and (when `--profile` is enabled) the corresponding `.trace`
bundle or `samply` profile JSON.

## Output schema

Each scenario writes the following files into
`results/<scenario_label>/`:

| file                      | content                                                                   |
|---------------------------|---------------------------------------------------------------------------|
| `metrics.json`            | structured run record (schema below)                                      |
| `summary.md`              | human-readable summary table + headline speedup                           |
| `cpu_counters.trace`      | only with `--profile xctrace`: Instruments trace bundle (open in Instruments) |
| `samply_profile.json.gz`  | only with `--profile samply`: Firefox-profiler-compatible profile         |

### `metrics.json` schema

```jsonc
{
  "scenario": {
    "label":            "string",        // directory name under results/
    "num_samples":      500000,          // N
    "num_variants":     1000000,         // M (total, streamed)
    "batch_size":       10000,           // variants generated/processed per batch
    "subset_fraction":  0.10,            // 0 < f <= 1
    "maf":              0.05,            // synthetic data MAF
    "missing_rate":     0.01,            // synthetic data per-call missingness
    "seed":             12648430         // deterministic RNG seed
  },
  "host": {
    "arch":             "aarch64",
    "os":               "macos",
    "cpus_logical":     14,
    "cpus_physical":    14
  },
  "subset_size":        50000,           // |S|, exact bitmap cardinality
  "bed_arm": {
    "arm":                          "bed",
    "elapsed_secs":                 0.000,
    "variants_processed":           1000000,
    "bytes_streamed":               125_000_000_000, // bytes_per_variant * M + mask_bytes * M
    "throughput_variants_per_sec":  0,
    "throughput_bytes_per_sec":     0,
    "het_count":                    0,    // sum across all variants of |hets ∩ S|
    "alt_hom_count":                0,    // sum across all variants of |alt_homs ∩ S|
    "miss_count":                   0     // sum across all variants of |missings ∩ S|
  },
  "roar_arm": {
    "arm":                          "roar",
    "elapsed_secs":                 0.000,
    "variants_processed":           1000000,
    "bytes_streamed":               0,    // sum of Portable-serialized bitmap sizes touched
    "throughput_variants_per_sec":  0,
    "throughput_bytes_per_sec":     0,
    "het_count":                    0,    // identical to bed_arm.het_count by construction
    "alt_hom_count":                0,
    "miss_count":                   0
  },
  "summary": {
    "bed_bytes_per_roar_byte":      0.0,  // bed_arm.bytes_streamed / roar_arm.bytes_streamed
    "roar_speedup_vs_bed":          0.0   // bed_arm.elapsed_secs / roar_arm.elapsed_secs
  }
}
```

The benchmark **asserts** that `bed_arm.{het,alt_hom,miss}_count` equals the
corresponding `roar_arm.*_count` at the end of every run. Any divergence
panics with a clear message; the JSON is only written when both arms agree.

### How to interpret the summary

- `roar_speedup_vs_bed` is the headline number: how many times faster the
  Roaring AND-cardinality kernel is than the BED full-row read kernel **on
  the same logical work** (identical per-variant counts).
- `bed_bytes_per_roar_byte` quantifies the cache-traffic asymmetry described
  in [`docs/simd_cache_optimizations_roar_vs_plink.md`](docs/simd_cache_optimizations_roar_vs_plink.md).
  Values ≫ 1 mean the BED arm is moving substantially more memory per unit
  of useful work, which is the dominant cause of the speedup at scale.
- `bytes_streamed` for the BED arm is deterministic: `M × (bytes_per_variant
  + ceil(N / 8))`, where the second term is the subset-mask bitmap. For the
  Roar arm it is the sum of `Portable`-serialized bitmap sizes, which is a
  conservative *upper bound* on the actual bytes touched by the
  AND-cardinality kernel (the kernel often visits only a subset of
  containers).

For Apple Silicon cache-counter views, open `cpu_counters.trace` in
Instruments and switch to the **CPU Counters** track. The deep-dive doc
[`docs/simd_cache_optimizations_roar_vs_plink.md`](docs/simd_cache_optimizations_roar_vs_plink.md)
lists the relevant counters and how to read them.

## Why this is not a `[[bench]]`

The simulation operates on hundreds of millions to billions of genotype calls
per run. Criterion-style microbenchmarking is not a good fit; we want a single
end-to-end reproducible run that produces auditable artifacts (JSON + profiler
trace) rather than a statistical distribution over short iterations. This
mirrors the existing [`examples/fisher_bench.rs`](../../../../examples/fisher_bench.rs)
pattern in the repository.
