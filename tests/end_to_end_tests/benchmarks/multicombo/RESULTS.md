# experimental multicombo results

## 2026-11-23, first run (before the CallTable slot-precedence change)

`cargo build --release -p empiroar-cli`, rustc 1.89.0, Apple M4 Pro (14
cores, 48 GiB), macOS 27.2.1. Synthetic cohort as in [README.md](README.md),
1,000 variants per parquet row group. Wall seconds are medians of the timed
runs after one warmup; RSS is the median peak. These tables predate the
referenced-variant column; the workloads are the same, so the counts below
apply (the realistic sets reference 13,808 and 3,254 distinct variants, the
50-condition combo 71).

### 100,000 samples, 10,000 common + 10,000 rare variants (5 runs)

| workload | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|
| startup_10_common | 0.054 | 0.048 | 0.057 | 50 |
| table_1000_common | 0.093 | 0.091 | 0.098 | 151 |
| table_5000_common | 0.254 | 0.250 | 0.255 | 518 |
| table_10000_common | 0.333 | 0.328 | 0.339 | 994 |
| table_1000_common (1 thread) | 0.096 | 0.095 | 0.102 | 149 |
| table_10000_common (1 thread) | 0.514 | 0.512 | 0.534 | 684 |
| table_10000_rare | 0.151 | 0.149 | 0.189 | 127 |
| pool_100_one_condition (1 thread) | 0.054 | 0.050 | 0.057 | 57 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 0.139 | 0.138 | 0.152 | 72 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 0.117 | 0.114 | 0.118 | 69 |
| realistic_10000_combos | 1.114 | 1.086 | 1.149 | 1353 |

Stored bitmaps: 298.5 MiB for the 10,000 common variants, 20.6 MiB for the
10,000 rare ones.

### 500,000 samples, 5,000 common + 1,000 rare variants (3 runs)

| workload | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|
| startup_10_common | 0.139 | 0.138 | 0.142 | 160 |
| table_1000_common | 0.287 | 0.285 | 0.299 | 530 |
| table_5000_common | 0.869 | 0.858 | 0.879 | 1933 |
| table_1000_common (1 thread) | 0.320 | 0.314 | 0.333 | 532 |
| table_5000_common (1 thread) | 1.026 | 1.021 | 1.032 | 1937 |
| table_1000_rare | 0.165 | 0.149 | 0.167 | 189 |
| pool_100_one_condition (1 thread) | 0.151 | 0.151 | 0.161 | 201 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 0.557 | 0.555 | 0.558 | 235 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 0.449 | 0.437 | 0.449 | 221 |
| realistic_2000_combos | 1.325 | 1.310 | 1.326 | 1562 |

Stored bitmaps: 629.5 MiB for the 5,000 common variants, 10.0 MiB for the
1,000 rare ones.

## 2026-11-23, current (crate-cli 06309e17b)

Same machine, `cargo build --release -p empiroar-cli` on the branch. The host
was shared: 1-minute load average 7-16 during these runs, so compare rows
within a table, not across days. Commands, from the repository root:

```bash
B=target/release/empiroar
S=tests/end_to_end_tests/benchmarks/multicombo/bench_multicombo.py
uv run $S --bin $B --workdir /tmp/mcbench-100k
uv run $S --bin $B --workdir /tmp/mcbench-100k --block-size 1000
uv run $S --bin $B --workdir /tmp/mcbench-500k --samples 500000 --common 5000 --rare 1000 --combos 2000 --runs 3
uv run $S --bin $B --workdir /tmp/mcbench-500k --samples 500000 --common 5000 --rare 1000 --combos 2000 --runs 3 --block-size 1000
```

### 100,000 samples, default block size (5000)

| workload | referenced variants | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|---|
| startup_10_common | 10 | 0.057 | 0.055 | 0.066 | 50 |
| table_1000_common | 1000 | 0.099 | 0.097 | 0.124 | 149 |
| table_5000_common | 5000 | 0.294 | 0.285 | 0.299 | 515 |
| table_10000_common | 10000 | 0.374 | 0.363 | 0.393 | 996 |
| table_1000_common (1 thread) | 1000 | 0.111 | 0.105 | 0.123 | 149 |
| table_10000_common (1 thread) | 10000 | 0.583 | 0.576 | 0.611 | 683 |
| table_10000_rare | 10000 | 0.168 | 0.159 | 0.179 | 131 |
| pool_100_one_condition (1 thread) | 100 | 0.059 | 0.054 | 0.071 | 55 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 71 | 0.194 | 0.191 | 0.199 | 71 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 71 | 0.134 | 0.128 | 0.140 | 69 |
| realistic_10000_combos | 13808 | 1.127 | 1.115 | 1.141 | 1130 |
| table_realistic_ids | 13808 | 0.396 | 0.382 | 0.398 | 946 |

### 100,000 samples, `--block-size 1000`

| workload | referenced variants | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|---|
| startup_10_common | 10 | 0.058 | 0.056 | 0.063 | 50 |
| table_1000_common | 1000 | 0.105 | 0.103 | 0.110 | 149 |
| table_5000_common | 5000 | 0.163 | 0.157 | 0.178 | 536 |
| table_10000_common | 10000 | 0.235 | 0.225 | 0.245 | 978 |
| table_1000_common (1 thread) | 1000 | 0.106 | 0.101 | 0.113 | 149 |
| table_10000_common (1 thread) | 10000 | 0.565 | 0.562 | 0.576 | 710 |
| table_10000_rare | 10000 | 0.150 | 0.144 | 0.152 | 183 |
| pool_100_one_condition (1 thread) | 100 | 0.055 | 0.053 | 0.062 | 56 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 71 | 0.196 | 0.194 | 0.204 | 70 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 71 | 0.130 | 0.121 | 0.136 | 69 |
| realistic_10000_combos | 13808 | 1.003 | 0.993 | 1.021 | 1170 |
| table_realistic_ids | 13808 | 0.277 | 0.269 | 0.286 | 1063 |

### 500,000 samples, default block size (5000)

| workload | referenced variants | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|---|
| startup_10_common | 10 | 0.135 | 0.131 | 0.137 | 160 |
| table_1000_common | 1000 | 0.291 | 0.291 | 0.294 | 527 |
| table_5000_common | 5000 | 0.924 | 0.919 | 0.926 | 1936 |
| table_1000_common (1 thread) | 1000 | 0.313 | 0.304 | 0.314 | 525 |
| table_5000_common (1 thread) | 5000 | 1.080 | 1.056 | 1.084 | 1935 |
| table_1000_rare | 1000 | 0.170 | 0.167 | 0.177 | 182 |
| pool_100_one_condition (1 thread) | 100 | 0.145 | 0.143 | 0.147 | 198 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 71 | 0.736 | 0.734 | 0.746 | 230 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 71 | 0.465 | 0.463 | 0.467 | 213 |
| realistic_2000_combos | 3254 | 1.346 | 1.330 | 1.382 | 1526 |
| table_realistic_ids | 3254 | 0.783 | 0.782 | 0.803 | 1532 |

### 500,000 samples, `--block-size 1000`

| workload | referenced variants | median wall s | min | max | median peak RSS MiB |
|---|---|---|---|---|---|
| startup_10_common | 10 | 0.146 | 0.143 | 0.153 | 160 |
| table_1000_common | 1000 | 0.330 | 0.313 | 0.341 | 531 |
| table_5000_common | 5000 | 0.460 | 0.458 | 0.471 | 2095 |
| table_1000_common (1 thread) | 1000 | 0.323 | 0.322 | 0.324 | 524 |
| table_5000_common (1 thread) | 5000 | 1.040 | 1.028 | 1.044 | 1422 |
| table_1000_rare | 1000 | 0.184 | 0.172 | 0.186 | 186 |
| pool_100_one_condition (1 thread) | 100 | 0.148 | 0.146 | 0.159 | 198 |
| many_50_conditions_x100_null-if-ambiguous (1 thread) | 71 | 0.747 | 0.743 | 0.751 | 222 |
| many_50_conditions_x100_default-if-any-missing (1 thread) | 71 | 0.495 | 0.495 | 0.505 | 218 |
| realistic_2000_combos | 3254 | 0.949 | 0.940 | 0.965 | 1542 |
| table_realistic_ids | 3254 | 0.370 | 0.369 | 0.379 | 1540 |

Stored bitmaps: 30.6 KiB per common variant at 100,000 samples (298.5 MiB for
10,000) and 129 KiB at 500,000 (629.5 MiB for 5,000).

### What the numbers say

**CallTable memory.** The stored bitmaps match the design's arithmetic (about
130 KiB per MAF-0.30 variant at 500,000 samples). The process peak grows
faster than that floor: per extra referenced common variant, about 61 KiB
(1 thread) to 96 KiB (14 threads) at 100,000 samples and 360 KiB at 500,000,
2-3 times the floor. The excess (decoded blocks in flight, parquet pages,
allocator retention) is not attributed; that needs instrumentation in the
crate. Extrapolated, 15,000 common variants at 500,000 samples hold 1.9 GiB
of bitmaps and would peak near 5.3 GiB; that scale was not run.

**Read and decode.** Startup subtracted, 10,000 common variants (10 row
groups of 1,000, 224 MiB on disk) read in 0.32 s on 14 threads and 0.53 s on
one at 100,000 samples; 10,000 rare variants (21 MiB) in 0.11 s. At 500,000
samples 5,000 common variants (5 row groups) take 0.79 s on 14 threads and
0.95 s on one.

**`--block-size` and small reads.** A plan of at most 5,000 variants is one
block at the default and decodes on one thread, so 14 threads barely beat
one. `--block-size 1000` cuts `table_5000_common` from 0.924 to 0.460 s at
500,000 samples (+8% peak RSS, 1,936 to 2,095 MiB) and from 0.294 to 0.163 s
at 100,000; `table_10000_common` at 100,000 from 0.374 to 0.235 s. It does
not help a single-threaded run.

**One many-condition combo.** 50 conditions of 2-3 terms over 71 distinct
common variants, single-threaded, 100 copies. `(many - pool_100) / 100` is
the cost of evaluating one combo and writing its row, an upper bound on
evaluation: 1.35 ms (`null-if-ambiguous`) and 0.75 ms
(`default-if-any-missing`) at 100,000 samples, 5.9 ms and 3.2 ms at 500,000.
The pool reads 29 more variants than the combo, worth about 0.02 ms
(100,000) and 0.06 ms (500,000) per combo at the measured read rate.

**Realistic set.** 10,000 carrier combos over 13,808 distinct variants at
100,000 samples: 1.127 s and 1,130 MiB; `table_realistic_ids`, the same reads
with near-empty rows, takes 0.396 s and 946 MiB. Evaluating the 10,000 combos
and writing their rows therefore costs about 0.73 s and 184 MiB. At 500,000
samples (2,000 combos, 3,254 variants) that difference is 0.56 s with no
measurable memory difference.
