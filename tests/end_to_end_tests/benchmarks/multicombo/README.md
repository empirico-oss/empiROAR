# experimental multicombo benchmark

Peak RSS and wall time of `empiroar experimental multicombo` on a synthetic
cohort. Checks the scale
estimates in the multicombo design: peak memory of the one-pass CallTable,
the read and decode of the referenced rows, and the wall time of one
many-condition combo. Not part of CI.

## What it does

1. Synthesizes a PLINK cohort under `--workdir` (default 100,000 samples;
   10,000 common variants on `chr1` with MAF 0.2-0.4 and 10,000 rare ones on
   `chr2` with MAF 0.0005-0.005; 0.5% of calls missing; seeded), converts it
   to ROAR with `--bin`, and deletes the PLINK files. The ROAR is cached and
   rebuilt only when the spec changes.
2. Runs each workload once as a warmup, then `--runs` times (default 5).
   Wall time is measured around the child; peak RSS is that child's
   `ru_maxrss` from `os.wait4`. `--no-log` keeps the run log out of the
   timing.
3. Prints one markdown table of each workload's distinct referenced variants,
   median, min and max wall and median peak RSS,
   and the serialized size of the stored bitmaps of every common and every
   rare variant: a floor on what the CallTable must hold for them.

| Workload | Isolates |
| --- | --- |
| `startup_10_common` | Process start, dataset open, writing a near-empty dataset |
| `table_{N}_common` | Reading N common variants into the CallTable. Each combo ANDs ten hom-alt terms, so the output rows are near empty and the evaluation is trivial |
| `table_{N}_rare` | The same over rare variants |
| `pool_100_one_condition` | Reading the 100 variants the many-condition combo uses, with one trivial condition |
| `many_50_conditions_x100_*` | 100 copies of one combo with 50 two- or three-term conditions drawn from those 100 variants (71 distinct), under each policy. Single-threaded; the difference from `pool_100_one_condition` over 100 is the cost of evaluating one combo and writing its row, an upper bound on evaluation |
| `realistic_{N}_combos` | N carrier combos of 2-3 terms, two thirds over common variants and one third over rare ones |
| `table_realistic_ids` | The realistic set's distinct variants read with near-empty rows; the difference from `realistic_{N}_combos` is evaluation plus row writes |

## Usage

```bash
cargo build --release -p empiroar-cli   # experimental is in the CLI's default features
uv run tests/end_to_end_tests/benchmarks/multicombo/bench_multicombo.py \
    --bin target/release/empiroar
```

`--samples`, `--common`, `--rare`, `--combos`, `--conditions`, `--copies` and
`--runs` change the scale; `--block-size` is passed to every run; `--workdir` (default `/tmp/multicombo-bench`)
holds the cached cohort, about 250 MB at the default scale.

## Reading the numbers

Peak RSS is the whole process, not the CallTable alone: it also holds the
parquet pages and decoded blocks in flight, and the allocator does not return
every freed page. The slope between two `table_*` sizes is the marginal cost
of one more referenced variant; compare it with the serialized floor. A
single-threaded run bounds the blocks in flight to one.

Recorded runs and their machine are in [RESULTS.md](RESULTS.md).
