# SuSiEx reference oracle

Checks `empiroar experimental finemap-susiex` against the SuSiEx reference
binary ([getian107/SuSiEx](https://github.com/getian107/SuSiEx), MIT) at
commit `1db2f58`, the revision the port was written from.

## What this is for

The engine is a port, so its unit tests can only check that the Rust does
what the porter believed the C++ does. This harness runs the C++ on the same
inputs and compares the fits:

```text
simulated K-ancestry cohort (PLINK 1, missing-free)
  └─> empiroar convert ─> empiroar gwas (per sample set, quant + binary)
        └─> empiroar experimental finemap-susiex --export-susiex-inputs
              ├─> port tables + run sidecar ───────────────┐
              └─> exported region (precomputed LD, sumstats) │
                    └─> SuSiEx ─> .summary / .cs / .snp ────┴─> gates
```

The export writes the port's own LD (raw `f32`), standardized effects (as
`BETA = z`, `SE = 1`), p-values and panel frequencies with round-trip float
formatting, so SuSiEx fits exactly what the port fitted. A disagreement is
therefore an algorithm difference, never an LD or harmonization one.

Because that design hides LD bugs, the cases marked `check_ld` also compare
every exported panel LD matrix with `plink2 --r-unphased square ref-based`
over the same samples and variants. `ref-based` signs r by ALT dosage, the
orientation the port uses.

## Gates

SuSiEx prints with C++ stream defaults (six significant digits), which sets
the tolerances:

| Quantity | Gate |
|---|---|
| status (`FAIL` vs `max_iter_reached`/`diverged`; `NULL` vs converged with no set) | exact |
| `L` and iteration count of the final fit (parsed from SuSiEx's progress log) | exact |
| credible-set count, membership, length, lead variant | exact |
| purity, `MAX_PIP`, `CS_PIP`, `OVRL_PIP`, post-hoc probabilities, per-effect PIP (`.snp`) | absolute 1e-5 |
| per-effect, per-ancestry log Bayes factor (`.snp`) | 1e-5 relative to max(1, \|x\|) |
| panel LD vs plink2 | absolute 1e-5 |

Observed errors sit at print precision: at most 5e-7 on probabilities, at
most 5e-6 relative on log Bayes factors, and 5e-7 on LD.

Every case also states a precondition on the port's sidecar (a credible set
is found, a variant is MAF-filtered, a region does not converge, mult-step
settles on L > 5, a variant is missing from one ancestry). A case that stops
exercising what it is named for fails rather than passing vacuously.

## Prerequisites

| Dependency | Used for | If missing |
|---|---|---|
| `numpy`, `pyarrow` | cohort simulation, reading the port's tables | whole run `SKIPPED` |
| a SuSiEx checkout at `1db2f58`, a C++ compiler and OpenMP (`brew install libomp` on macOS) | the reference | every fit check `SKIPPED` |
| `plink2` | the LD check | LD checks `SKIPPED` |
| an `empiroar` binary | the port | built (debug) unless `--empiroar` is given |

The shipped `bin_static/SuSiEx` is Linux x86-64 only, so the harness builds
the reference from `$SUSIEX_SRC` (default `~/repos/SuSiEx`) into its work
directory and refuses a checkout at any other commit. Set `$SUSIEX` to use a
prebuilt binary instead. The build uses `-O3 -ffp-contract=off`: upstream
compiles `model.cpp` unoptimized, and `-ffp-contract=off` stops clang fusing
multiply-adds on arm64, which would otherwise move the last bits. SuSiEx is
always run with `--threads 1`, because it accumulates per-variant log Bayes
factors under `omp critical` and the summation order would otherwise depend
on scheduling.

The cohort is simulated with numpy rather than msprime. msprime is GPLv3 and
kept out of the workspace lock; the model here only needs LD that differs by
ancestry, a fraction of population-private variants, and tag variants in
near-perfect LD with each causal one (without them every credible set is a
singleton). See `susiex_oracle/cohort.py`.

An all-skipped run exits non-zero unless `--allow-all-skipped` is passed.

## Running

```bash
cargo build --release -p empiroar-cli --bin empiroar
uv run --no-project python tests/susiex_reference_oracle/run_oracle.py \
  --empiroar target/release/empiroar
```

`--case NAME` (repeatable) runs a subset, `--work DIR` keeps the workspace.
The whole suite takes under ten seconds against a release binary.

## Cases

| Case | Cohort | What it adds |
|---|---|---|
| `k2-quant` | EUR + AFR | defaults; a variant missing from one ancestry; LD vs plink2 |
| `k2-binary` | EUR + AFR | binary trait |
| `k2-quant-iteration-cap` | EUR + AFR | `max_iter = 2`: `FAIL` vs `max_iter_reached` |
| `k3-quant-mult-step` | EUR + AFR + EAS | `--mult-step`; LD vs plink2 |
| `k3-quant-fixed-L10` | EUR + AFR + EAS | `--n-sig 10` |
| `k3-binary-maf-filter` | EUR + AFR + EAS | `--maf 0.1` filters panel variants per ancestry |
| `dense-quant-mult-step` | EUR + AFR, ten signals | mult-step finds five sets at L = 5 and refits at L = 10 |
| `fixture-*` | small three-ancestry regions | source of the checked-in Rust fixtures |

## Checked-in fixtures

`cargo test -p empiroar-finemap --test susiex_reference_fixtures` replays
the `fixture-*` cases' exports through the engine and gates against the
SuSiEx outputs stored next to them, so CI checks the model against the
reference without needing the binary. The fixtures cover a multi-variant
set, a region with several sets, a `NULL` region, a `FAIL` region and a
mult-step fit; a second test asserts that coverage. Regenerate with:

```bash
uv run --no-project python tests/susiex_reference_oracle/run_oracle.py \
  --empiroar target/release/empiroar \
  --case fixture-k3-quant --case fixture-k3-binary-mult-step \
  --case fixture-k3-quant-iteration-cap \
  --save-fixtures crates/empiroar-finemap/tests/fixtures/susiex_reference
```

The simulation is seeded, so an unchanged engine regenerates them byte for
byte.

## Binary-trait z source

`measure_zscore_sources.py` checks how far `beta / se` is from the p-value's z
on binary-trait GWAS rows, which is what `--zscore-source beta-se` versus
`signed-p` changes. It simulates a 5%-prevalence trait in EUR (4000) and AFR
(2500) with rare variants, runs GWAS under each `--binary-correction`, and
fine-maps one region under both sources:

```bash
uv run --no-project python tests/susiex_reference_oracle/measure_zscore_sources.py \
  --empiroar target/release/empiroar
```

Result at the time of writing: score, SPA and Firth rows agree to `f32`
precision (largest |dz| 2.3e-6), because GWAS writes p-matched beta and SE.
Fisher's-exact rows (148 of 600) differ, with median |dz| 0.08 and largest
0.47, because their SE is rebuilt from the 2x2 cells. The credible sets were
identical under both sources. The user guide's binary-trait section is based
on these numbers.

## Benchmark

`bench.py` times one region of `p` variants over `K` ancestries (1000
samples each) for the port and for SuSiEx on the port's export:

```bash
uv run --no-project python tests/susiex_reference_oracle/bench.py \
  --empiroar target/release/empiroar --json bench.json
```

The two sides do different work. The port's time includes reading the GWAS
tree and computing each panel's LD from genotypes; SuSiEx's includes reading
the precomputed LD. Peak RSS is per process.

Apple M1 Max, 10 cores, 1000 samples per ancestry, three causal variants
per region, default parameters:

| p | K | port wall s (1 thread) | port wall s (10 threads) | port peak RSS MiB | SuSiEx wall s | SuSiEx peak RSS MiB | L | iterations |
|---|---|---|---|---|---|---|---|---|
| 2000 | 2 | 1.22 | 0.30 | 112 | 1.03 | 37 | 5 | 9 |
| 5000 | 2 | 7.45 | 1.26 | 474 | 6.44 | 214 | 5 | 9 |
| 10000 | 2 | 152.24 | 21.81 | 1757 | 149.13 | 934 | 5 | 54 |
| 2000 | 3 | 1.21 | 0.31 | 149 | 0.89 | 52 | 5 | 5 |
| 5000 | 3 | 15.28 | 2.43 | 690 | 13.72 | 323 | 5 | 13 |
| 10000 | 3 | 35.62 | 5.63 | 2593 | 30.00 | 1416 | 5 | 7 |
| 2000 | 5 | 2.72 | 0.58 | 224 | 2.23 | 86 | 5 | 8 |
| 5000 | 5 | 14.80 | 2.46 | 1100 | 12.56 | 538 | 5 | 7 |
| 10000 | 5 | 66.43 | 10.18 | 4148 | 56.47 | 2366 | 5 | 8 |

`L` and `iterations` are the port's (from its run metadata); the oracle
gates them equal to SuSiEx's. Time follows `iterations * K * p^2`: the
10000 x 2 region needed 54 iterations and is the slowest cell. At one
thread the port is 2-36% slower than SuSiEx while also computing LD from
genotypes; with ten threads it is 3-7x faster (5-7x from p = 5000). Peak
memory is 1.8-1.9x SuSiEx's at p = 10000 and up to 3x on small regions,
where the GWAS and genotype readers dominate; at large p it is each
ancestry's `f32` LD matrix plus the transient upper triangle built first.
