# `trees_ingest_scale` — measured cost of a `--from trees` ingest

`--from trees` targets a biobank-shaped cohort: ~500k diploid individuals by ~100M
variants, authored one chromosome at a time. This directory measures that path
against the arithmetic cost model in `empiroar-trees/src/decode/budget.rs`. The
numbers below are what the shipped path did, not what the model says it should
do.

Every "modelled" figure includes `TreeSeqFootprint`, which prices the loaded
`TreeSequence` the cursors walk: the largest term at cohort scale. It is derived
from the vendored tskit headers and then charged ten bytes an edge above that
derivation, because a figure that admits a run has to sit above the measurements
(see below).

## Running it

```
cargo run --release -p empiroar-simulation --example trees_ingest_scale -- \
    --individuals 10000 --sites 500000 --trees 1024 --output-dir /tmp/tis
```

`--help` lists every knob. **Release is required**: the carrier walk, the roaring
set operations and the parquet encode are exactly the kind of code a debug build
slows by an order of magnitude and not uniformly, so a debug figure is neither
usable as a throughput number nor comparable between two shapes.

Each run prints one machine-readable JSON line followed by a human summary. The
cohort comes from `empiroar_trees::fixtures::scaled_diploid_cohort`, behind that
crate's non-default `fixtures` feature; there is no msprime anywhere in the path,
because msprime is GPLv3 and deliberately absent from the workspace lock, and a
benchmark that needed it would be one nobody could run.

## Machine

| | |
|---|---|
| CPU | Apple M4 Pro, 14 cores |
| Memory | 48 GiB |
| OS | macOS 15.7.7 |
| Build | `cargo build --release`, workspace default profile |
| rayon pool | 14 threads (the default; `--threads 0`) |

## Measurements

One chromosome, no reference, seed `0x5ca1ab1e`, 14 threads. Times are wall-clock
seconds of the named `StepTimings` step; `write_chroms` is the phase's own elapsed
time and `write_chrom.chr1` is identical here because there is one chromosome.
"modelled" is `BatchBudget::peak_bytes()`; "measured" is
`ResourceProfileSummary::mem_resident_max_gib` from the ingest's own resource
profile session, surfaced out of the `metadata.json` the run writes. "tree seq" is
`TreeSeqFootprint::bytes()`, the part of the modelled figure that is the loaded
file rather than the read — the *charged* figure, which prices the edge table
above what tskit's headers derive. `TreeSeqFootprint::derived_floor_bytes()` is
the header figure and is 10 bytes per edge lower; see "what the model gets right
now" below for why a ceiling is decided by the first and not the second.

| individuals | sites | trees | nodes | edges | load_trees | plan | scan_isolation | write_chroms | commit_metadata | whole ingest | rows/s | genotype calls/s | rows/batch | tree seq GiB | modelled GiB | measured GiB | measured/modelled |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 000 | 500 000 | 1 024 | 4 001 | 2 050 000 | 0.097 | 0.018 | 0.003 | 2.067 | 0.005 | 2.198 | 227 498 | 2.27e8 | 68 356 | 0.199 | 2.201 | 0.559 | **0.25x** |
| 10 000 | 500 000 | 1 024 | 40 005 | 20 500 004 | 1.171 | 0.020 | 0.034 | 2.639 | 0.005 | 3.887 | 128 639 | 1.29e9 | 17 235 | 1.060 | 3.083 | 1.266 | **0.41x** |
| 10 000 | 500 000 | 4 096 | 40 005 | 81 940 004 | 4.987 | 0.019 | 0.121 | 9.627 | 0.005 | 14.818 | 33 744 | 3.37e8 | 17 235 | 3.921 | 5.944 | 4.078 | **0.69x** |
| 50 000 | 500 000 | 512 | 200 006 | 51 300 005 | 3.229 | 0.021 | 0.106 | 3.822 | 0.008 | 7.227 | 69 184 | 3.46e9 | 8 691 | 2.504 | 4.615 | 2.714 | **0.59x** |
| 100 000 | 500 000 | 256 | 400 006 | 51 400 005 | 3.385 | 0.023 | 0.115 | 3.067 | 0.015 | 6.668 | 74 990 | 7.50e9 | 4 498 | 2.521 | 4.741 | 2.852 | **0.60x** |
| 500 000 | 100 000 | 64 | 2 000 007 | 65 000 006 | 4.720 | 0.030 | 0.315 | 4.967 | 0.067 | 10.357 | 9 656 | 4.83e9 | 1 155 | 3.169 | 6.271 | 3.742 | **0.60x** |

Repeat runs land within a few percent: the 10 000 x 500 000 x 1 024 row above came
back at 3.740 s and 1.227 GiB on a second run against 3.887 s and 1.266 GiB on the
first, and the 500 000-individual row at 10.357 s against 10.322 s. Peak memory is
a *sampled* maximum at a 100 ms interval rather than a watermark the kernel keeps,
so the last digit of the memory columns is not meaningful and a run under a second
reports no peak at all.

One control run, which holds the tree sequence fixed and shrinks the row work to a
single batch on a single reader, so that whatever peak remains is not batches:

| individuals | sites | trees | edges | write_chroms | rows/s | tree seq GiB | modelled GiB | measured GiB | measured/modelled |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 000 | 5 000 | 512 | 51 300 005 | 21.040 | 205 | 2.402 | 4.512 | 2.484 | **0.55x** |

## What the model gets right now, and what it still gets wrong

The measured/modelled ratio ranges from 0.25x to 0.69x, and the four
widest-cohort rows sit at 0.59-0.69x. It stays below one, which is the safe
direction: the model is conservative, and a ratio above one would be a run
OOM-killed with its ceiling honoured on paper.

**The loaded tree sequence is modelled two ways on purpose, and a ceiling is
decided by the higher one.** `TreeSeqFootprint::derived_floor_bytes()` charges 40
bytes per edge-table row, read off tskit 0.16.3's own headers: `tsk_edge_table_t`
gives `left` and `right` as `double`, `parent` and `child` as `tsk_id_t` (`i32`),
and `metadata_offset` as `tsk_size_t`; the tree sequence's `edge_insertion_order`
and `edge_removal_order` indexes add one `tsk_id_t` each. Three independent
measurements of that same quantity — 41.1 and 47.4 bytes/edge from two runs of the
8-thread pair, 49.1 from the 14-thread rows above — all sit *above* 40, which is
the right side for a figure that describes a layout.

It is the wrong side for a figure that *admits a run*. `BatchBudget::new`
subtracts the footprint from a stated `--trees-memory-ceiling-bytes` and then
names the remainder as the smallest workable ceiling, so a container sized from
that message would be sized from a number the process is known to exceed by up to
23%. `TreeSeqFootprint::bytes()` therefore charges 50 bytes per edge — the highest
of the three measurements, rounded up — and both refusals print the derived floor
beside it. The ten-byte difference is not a better model of a C struct, which is
exact; it is the growth-doubling slack and page rounding a real allocation costs
on top of a layout. The other four tables stay at their derived price: they are
3.4% of a real footprint between them and nothing measured them apart from each
other, which is also why the refusal names the edge count.

**The batch and cursor term is 2x to 5x conservative, and that is the whole
residual.** Subtracting the charged footprint from each measured peak in the table
above leaves 0.16–0.57 GiB of batches in flight, pooled cursors, parquet row-group
buffers and allocator slack against a modelled allowance of 2.0–3.1 GiB — 8% to
19% of it. The control run, which deliberately holds one batch on one reader,
leaves 0.08 GiB, so the charged edge rate stays under every measured peak
including the one with almost no batch work in it.
The model assumes every reader holds a full batch at the same instant; in practice
readers are staggered by the writer's file fan-out and by the decode, so the
allowance is never fully spent. **No batch or cursor constant was tuned to close
that gap**, and none should be: shrinking the batch term to fit would trade a
conservative model for one that is right on this machine and wrong on the next.
The one constant that *was* raised above its derivation is the edge rate, and it
was raised to the top of its own measured range rather than fitted to the
residual — an admission figure and a description are different jobs.

The process-level numbers agree that this is a property of the ingest and not of
the fixture generator sharing the process: `/usr/bin/time -l` reported a whole-run
maximum RSS of 4.88 GB for the 50 000-individual run and 6.33 GB for the
500 000-individual one, both above the profiler's in-ingest peak, which is the
generator's tables being built and then returned before the ingest starts.

## Where the time goes

**`scan_isolation` does not dominate, and is not close to dominating.** It is a
single-threaded pass over the whole edge table through per-row accessors, which
was the open question. Measured, it runs at 206M–683M edge rows per second and
accounts for **0.1% to 3.0%** of any ingest in the table — 0.315 s of a 10.357 s
run at 500 000 individuals and 65M edges, its worst showing. The per-row accessor
cost is not the problem it looks like on paper: the four column reads are a linear
scan over four arrays, and the coverage array it accumulates into is bounded by
the cohort rather than by the node table. Its rate does fall with cohort width
(683M/s at 2 000 haplotypes against 206M/s at 1 000 000) because the coverage
array stops fitting in cache, which is worth knowing but is a factor of three on a
term worth 3% of the run.

**`plan` is negligible** at every size measured: 18–32 ms, flat in the cohort,
because it reads only the site, mutation, node and individual tables.

**`load_trees` scales with the edge table** at roughly 13.8M edges/s and is a
one-off per process.

**`write_chroms` is everything else**, and it has two terms rather than one. The
control run separates them: 5 000 rows over 512 trees took 21.04 s on one reader
while 500 000 rows over the same 512 trees took 3.82 s on fourteen. The row count
is not what that run was spending its time on — the tree transitions were. At
100 000 haplotypes a full re-pair of the leaves costs about **41 ms per
breakpoint**, and it scales with haplotypes rather than with sites.

## Extrapolation to 500k x 100M

Stated as assumptions first, because the confidence in each is different.

1. **Per-row decode cost is flat in the site count.** Nothing in the read path is
   `O(sites)`: the plan is built from tables, the carrier walk touches only the
   samples below a mutation, and batches are bounded by `BatchBudget`. Supported
   by the 500 000-individual run, which sustained its rate over 100 000 rows in 11
   files with no drift.
2. **Throughput is taken from the 500 000-individual row**, the one measured at
   the target cohort width: `write_chroms` did 100 000 rows in 4.967 s = **20 133
   rows/s = 1.01e10 genotype calls/s** on 14 cores.
3. **Authored one chromosome per process**, which is the documented shape, so
   `load_trees`, `plan` and `scan_isolation` are paid once per chromosome and not
   once per 100M variants.
4. **A production ARG has far more recombination breakpoints than these fixtures
   do, and far cheaper ones.** This is the assumption with the least support and
   it is why the time projection below is a range rather than a figure — see the
   caveat.

### Time

100M rows at 20 133 rows/s is **4 967 s ≈ 1.4 hours** of decode-and-write on this
one 14-core machine, plus per-chromosome overheads. Scaling `load_trees` at 13.8M
edges/s and `scan_isolation` at 206M edges/s, a chromosome whose ARG holds 1e9
edges adds ~72 s of load and ~4.9 s of isolation scan — together under 2% of the
run, and both one-off. Across 22 chromosomes ingested concurrently on separate
machines, the wall-clock is one chromosome's share.

**The caveat that dominates this number.** `scaled_diploid_cohort` re-pairs *every*
leaf at every breakpoint, which is deliberate — it is what makes a cursor-desync
bug visible — but it means each of its tree transitions moves `2 x individuals`
edges, where a real coalescent ARG's recombination event moves a handful. At the
measured 41 ms per full re-pair of 100 000 haplotypes, scaling linearly, a
1 000 000-haplotype cohort would pay ~0.41 s per breakpoint; 100 000 breakpoints
on a chromosome would be ~41 000 CPU-seconds, ~49 min across 14 readers, and would
become the dominant term. **That figure is an upper bound and not an estimate.**
Measuring the real term needs an ARG with realistic edge-diff sizes, which this
generator does not produce and which msprime's licence keeps out of the
repository. Treat the 1.4-hour figure as valid for the decode and write, and treat
the tree-transition term as unmeasured for production topologies.

### Memory — this is the binding constraint

Resident memory, not throughput, is what decides whether 500k x 100M is feasible
in one process per chromosome, and the binding term is the tree sequence:

```
peak ~= 50 bytes x edge_rows + the four other tables  <- TreeSeqFootprint, charged (40 derived)
      + readers x resident_bytes_per_reader           <- pooled cursors, modelled
      + concurrent batches x bytes_per_row            <- modelled, over-counted 2-5x
```

At 500 000 diploids the second term is 84.6 MB per reader, or **1.2 GiB at 14
readers**. The third is bounded by `--memory-ceiling-bytes` and in practice comes
in well under it. The first now enters the stated ceiling, which means a
chromosome that will not fit is a startup error naming its edge count rather than
an OOM kill an hour in — but it is still the term no flag can lower. At the charged
50 bytes per edge, plus 222 bytes per biallelic site-and-mutation pair and 132 per
individual:

| chromosome edge rows | resident tree sequence | plus 100M sites and 500k individuals |
|---:|---:|---:|
| 1e8 | 4.7 GiB | 25.5 GiB |
| 5e8 | 23.3 GiB | 44.1 GiB |
| 1e9 | 46.6 GiB | 67.4 GiB |
| 5e9 | 232.8 GiB | 253.6 GiB |

The right-hand column is the one to plan against for the target shape: 100M
biallelic sites are 20.7 GiB of site and mutation tables on their own. A 500k-diploid chromosome-scale
ARG is plausibly in the 1e8–1e9 edge range depending on recombination rate and how
much simplification the author applied, so the machine requirement for one
chromosome is roughly **its tree sequence plus 2–4 GiB**, and the memory ceiling
flag governs only that last part.

**No claim of biobank-scale feasibility is made beyond what was measured.** What was
measured is 500 000 diploids by 100 000 sites, in 10.4 s, at 3.74 GiB. That is
1/1000th of the variant count and it ran on a laptop. What was *not* measured is a
production-topology ARG at chromosome scale, and the memory table above says that
is where the question is decided.

## Findings worth acting on

1. **`BatchBudget` priced the cursors but not the tree sequence they walk.**
   `TreeSeqFootprint` charges the five tables and the arrays a
   `tsk_treeseq_t` derives from them, `BatchBudget::new` subtracts it from a
   stated ceiling once for the run, and a ceiling it does not fit inside is a
   startup error naming the edge count — the case that actually OOMs, since the
   largest allocation is made by `TreeSeqHandle::load` before any budget exists.
   The edge term is charged at 50 bytes rather than at the 40 the headers derive,
   because the figure a refusal names as workable has to be one the process does
   not exceed. Left open: only the edge table was measured in isolation, so a tree
   sequence carrying populated metadata or long indel states still costs more than
   the other four tables say.
2. **The batch allowance is spent at 8–19% of its model.** Readers do not
   synchronise on full batches, so a run configured to the ceiling leaves most of
   it unused. Raising `rows_per_batch` would buy larger parquet row groups for
   free. The headroom is genuinely headroom rather than an unmodelled term's
   in disguise — the gap between the derived 40 bytes/edge floor and what an
   allocator really spends is charged explicitly rather than absorbed here — but
   it should still be measured against a production-topology ARG before it is
   claimed.
3. **`scan_isolation`'s per-row accessor loop is not a bottleneck** and does not
   need optimising. Its rate does drop 3x from the narrowest to the widest cohort
   measured, which is the coverage array falling out of cache; a haplotype-slot
   array of `u32` spans rather than `f64` would halve it, and would be worth
   roughly 0.15 s on a 10-second run.
