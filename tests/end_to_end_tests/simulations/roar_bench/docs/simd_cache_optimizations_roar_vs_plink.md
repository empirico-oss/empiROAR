# SIMD and CPU-cache behavior — `.roar` vs PLINK BED

This doc analyzes the SIMD / cache properties of the two access paths
described in
[`overview_roar_vs_plink_bed.md`](overview_roar_vs_plink_bed.md). It is
intentionally narrow in scope: only the sample-subsetting kernel
(`count(genotype ∩ S)` per variant) is in view.

## 1. The two kernels we are comparing

### BED full-row read + mask

Per variant, for `i ∈ [0, N)`:

```rust
let byte = bed_row[i / 4];
let code = (byte >> ((i % 4) * 2)) & 0b11;
if subset_mask_byte[i / 8] & (1 << (i & 7)) != 0 {
    counters[code as usize] += 1;
}
```

Memory traffic per variant:

- BED row: `ceil(N / 4)` bytes.
- Subset mask: `ceil(N / 8)` bytes.
- Counters: 4 × `usize` (always L1-resident).

For N = 500 000 that is 122 KiB + 61 KiB ≈ 183 KiB streamed end-to-end **per
variant**.

### Roar AND-cardinality

Per variant, for each of the three bitmaps `B ∈ {hets, alt_homs, miss}`:

```rust
let count = B.and_cardinality(&subset_bitmap);
```

The `croaring` library implements `and_cardinality` as a chunk-wise walk
over matching 16-bit-key chunks, dispatching to one of:

- **array ∩ array**: galloping intersect, returns count by length.
- **array ∩ bitmap**: probe each `u16` in the array, popcount the answer.
- **bitmap ∩ bitmap**: pairwise `AND` over `u64` words plus
  hardware-accelerated `popcount`. **No materialization** of the result is
  needed for cardinality; the popcount is summed inline.
- **run ∩ X**: linear walk, one branch per run.

The total bytes read scale with the **smaller** of the two operands per
chunk, capped by the dense lower bound (8 KiB per fully populated chunk).
For low-MAF variants this is tens of bytes; for common variants it is up to
8 KiB × number_of_overlapping_chunks.

## 2. Cache hierarchy considerations

### Apple Silicon (e.g. M4 Pro, the simulation host)

- **128-byte L1 cache lines** (twice the 64 B Intel/AMD line). A BED row of
  122 KiB occupies ~976 cache lines.
- P-core L1 D-cache is in the 128–192 KiB range depending on chip
  generation. A 122 KiB BED row plus a 61 KiB subset mask exceeds L1
  capacity on most M-series cores; the row spills into L2 on every variant.
- L2 / SLC are large (multi-megabyte cluster L2 plus tens-of-megabytes
  System Level Cache). Streaming reads benefit from hardware prefetch but
  every byte still consumes L1 fill bandwidth.

### Implications for the BED arm

Per variant, the BED scan is a **streaming** read whose working set is
larger than L1. There is no temporal reuse across variants — each variant
brings fresh bytes — so the only available locality is spatial within the
row. Hardware prefetchers handle this well, but the floor for memory
traffic is fixed at `bytes_per_variant + subset_mask_bytes` regardless of
how clever the inner loop is.

### Implications for the Roar arm

A singleton variant's bitmap fits in a single 128 B cache line. A 50% MAF
variant's bitmap chunk is exactly 8 KiB and stays resident across consecutive
variants in the same MAF regime, so chunks of the **subset bitmap** (which
is constant across variants in a batch) hit warm. The *subset bitmap stays
in L1* across the entire batch because it is read repeatedly; its working
set is ≤ N / 8 bytes (61 KiB at N = 500k) and it does not interleave with
fresh data.

This is the single biggest qualitative difference. The BED arm reads
122 KiB of fresh data per variant; the Roar arm reads variable but typically
much smaller amounts, and benefits from the subset bitmap staying hot.

## 3. SIMD opportunities in each kernel

### BED full-row read + mask

The 2-bit decode is amenable to vectorization but bounded by memory:

- NEON / SSE2 can unpack 16 bytes (= 64 samples) per cycle into 16-bit
  lanes via shuffles and shifts.
- The mask test compiles to a vector AND, a non-zero compare, and a
  per-lane increment of four counters (typically via gather-scatter or
  histogram tricks).
- Even with perfect vectorization, the kernel is **memory-bound** at this
  scale. A memcpy of 122 KiB over a DRAM-bound link is the floor.

The `wide` crate is already a workspace dependency and could be used to
hand-vectorize the decode, but it cannot remove the floor of one streaming
pass through the row.

### Roar AND-cardinality

Roaring's `bitmap ∩ bitmap` cardinality is the textbook
**popcount-after-AND** kernel:

```rust
let mut total = 0u64;
for i in 0..(8192 / 8) {
    total += (a_words[i] & b_words[i]).count_ones() as u64;
}
```

On Apple Silicon, NEON `cnt.16b` + horizontal add gives roughly 32
popcounts per cycle; on x86-64 with `popcnt` it is ~1 word per cycle, on
AVX2 / AVX-512 (`vpopcntq`) it is dramatically faster. The `croaring`
library uses these instruction sets via its C/C++ implementation. For our
scale, this kernel routinely runs at >5 GiB/s effective bitmap throughput
on a single core.

For the array container path, the work is a galloping intersect that returns
the merged length. This is branch-heavy but operates on tiny inputs; for
singletons and doubletons it is essentially a few comparisons.

## 4. Branch and instruction profile

### BED arm hot loop (per variant)

- ~N / 4 byte loads
- ~N shifts + ANDs for the 2-bit decode
- ~N mask tests (predictable when the mask is dense, unpredictable when
  sparse)
- ~|S| counter updates with potential bank conflict if multiple lanes
  target the same counter

When `|S|` is small (say 1% of N), the `if i ∈ S` branch is highly biased
*toward not-taken*. Modern branch predictors handle this well, but the
work to read the byte still happens; the branch only saves the counter
increment.

### Roar arm hot loop

The dispatch on container types is the only meaningful branch. Within each
container the loops are tight, predictable, and SIMD-friendly. There is no
per-sample branch.

## 5. What the simulation should reveal

Concrete predictions (to be confirmed by the runner output and `xctrace`
counters):

1. **Wall time.** Roar arm should be at least 1–2 orders of magnitude faster
   than the BED arm at MAF ≪ 0.5, narrowing to roughly 2–5× at MAF ≈ 0.5
   (where the bitmap container path approaches the dense lower bound).
2. **L1 miss rate.** BED arm shows a high L1 miss rate driven by streaming;
   Roar arm shows a much lower miss rate because the subset bitmap stays
   resident.
3. **Memory bandwidth.** BED arm saturates per-core memory bandwidth before
   it saturates issue width; Roar arm is compute-bound on `popcount` and
   leaves bandwidth on the floor.
4. **Bytes per variant.** Reported in `metrics.json`. The ratio of
   `bytes_streamed_bed / bytes_streamed_roar` is the cleanest single
   summary of the cache-traffic asymmetry.

## 6. How to read the cache counters

When the runner is invoked with `--profile xctrace`, it records the **CPU
Counters** template, which on Apple Silicon exposes (among others):

- `INST_ALL` — retired instructions
- `CYCLES` — core cycles
- `L1D_CACHE_MISS_LD` / `L1D_CACHE_MISS_ST` — L1 D-cache misses (load/store)
- `LD_NONSPEC_MISS_L2_TLB_MISS` / `LD_NONSPEC_MISS_L1_DTLB_MISS` — TLB misses
- `MAP_DISPATCH_BUBBLE` and friends — pipeline stalls

The cleanest comparison is **L1D miss rate per retired instruction** and
**L2 fill bytes**. The BED arm should dominate both; the Roar arm should
dominate IPC because it is doing useful work per cache line read.

`samply` does not surface hardware counters but it gives a stack-sampled
view of where time is spent. Use it as a sanity check that the BED arm time
is in the decode/mask loop and the Roar arm time is in `popcount`-dominated
internal symbols of `croaring`.

## 7. Why we did not adopt cachegrind

`valgrind --tool=cachegrind` simulates a generic two-level cache and
**dramatically slows the run** (10–50×). The simulated cache parameters do
not match Apple Silicon's 128 B lines, the cluster L2 / SLC topology, or
the prefetcher behavior, so the conclusions would be misleading. We rely
on `xctrace`'s real hardware counters instead.

## 8. Cross-references

- Algebraic shape of the subset operation:
  [`sample_set_operations_roar_vs_array_mask.md`](sample_set_operations_roar_vs_array_mask.md).
- Production sample-filter implementation:
  [`SampleFilterBuilder`](../../../../../crates/empiroar/src/sample_utils.rs).
- BED packed-byte decoding in production:
  [`convert_plink_data_into_etx_roaring_genotypes`](../../../../../crates/empiroar/src/plink_utils.rs).
- Existing cache-aware blocks in the GWAS hot path:
  [`src/gwas/cache_optimized_blocks.rs`](../../../../../crates/empiroar/src/gwas/cache_optimized_blocks.rs)
  and [`src/gwas/vectorized_batch_processor.rs`](../../../../../crates/empiroar/src/gwas/vectorized_batch_processor.rs).
