# `.roar` vs PLINK BED — encoding and access-path overview

This doc compares how genotype data is laid out in the two formats and how
that layout determines the cost of sample-subsetting at population scale
(N ≈ 500 000 samples, M in the millions of variants).

## 1. PLINK BED

A PLINK fileset is `.bed` + `.bim` + `.fam`. The `.bed` is variant-major,
2-bit packed:

- 3-byte magic header: `0x6C 0x1B 0x01` (see
  [`PLINK_MAGIC`](../../../../../crates/empiroar/src/plink_utils.rs)).
- One row per variant, `bytes_per_variant = ceil(N / 4)` bytes per row.
- Each byte stores four samples' genotypes as 2-bit codes, low order first:

  | code | PLINK semantics       | empiroar mapping                        |
  |------|-----------------------|-----------------------------------------|
  | `00` | Hom alt (a1/a1)       | `encoded_homs.add(idx)` in `.roar`    |
  | `01` | Missing               | `missings.add(idx)`                     |
  | `10` | Het                   | `hets.add(idx)`                         |
  | `11` | Hom ref (a2/a2)       | not stored (implicit)                   |

- Random access to variant `v`: `seek(3 + v * bytes_per_variant)`, `read
  bytes_per_variant`. See
  [`process_plink_specific_variants`](../../../../../crates/empiroar/src/plink_utils.rs).

For N = 500 000:

```
bytes_per_variant = ceil(500_000 / 4) = 125_000 bytes  ≈ 122 KiB per variant
```

Every variant row is the same width regardless of allele frequency: a
singleton (1 alt allele in 1 000 000) costs the same 122 KiB as a 50% MAF
common variant.

## 2. `.roar` (this repo)

A `.roar` dataset is a Hive-partitioned parquet directory:

```
<dataset>/
  metadata.json
  chrom=chr1/
    part-0.parquet
    part-1.parquet
  chrom=chr2/ ...
```

Each parquet has columns `[chrom, pos, id, ref, alt, encoded_allele_is_alt, info, genotypes]` (see
[`docs/user-guide/formats.md`](../../../../docs/user-guide/formats.md)). The
`genotypes` column stores three serialized [Roaring bitmaps] per variant:

- `hets`: sample indices with one alt allele
- `encoded_homs`: sample indices homozygous for the encoded allele — ALT/ALT when `encoded_allele_is_alt && !encoded_allele_flip` (including an unflipped minor-encoded row whose minor allele is the `alt` label), and REF/REF when `encoded_allele_flip` is set or reference alignment swapped the labels (`encoded_allele_is_alt` is false)
- `missings`: sample indices with missing call

Hom-ref samples are **not** stored — they are inferred as the complement of
the union of the three bitmaps. The in-memory representation is
[`ETXRoaringGenotype`](../../../../../crates/empiroar/src/genetic_utils.rs).

[Roaring bitmaps]: https://roaringbitmap.org/

### Why three bitmaps and not one

Three bitmaps preserve the genotype dosage information needed by GWAS,
quality-control, and aggregation kernels (e.g. carrier counts, dosage sums,
Hardy–Weinberg) without ever materializing a dense vector. Population-scale
operations are expressed as bitmap algebra over those three bitmaps and the
sample-subset bitmap, so the working set is proportional to the **number of
non-zero genotypes**, not to N.

### On-disk size

Roaring uses three container types (`array`, `bitmap`, `run`) chosen
adaptively per 2¹⁶-key chunk. For typical biobank-scale genotype data:

- Rare variants (MAC ≪ 65536 within a chunk) → `array` container, ~2 bytes
  per set bit.
- Common variants (~50% MAF) → `bitmap` container, exactly 8 KiB per chunk
  (matching the 1-bit-per-sample dense lower bound).
- Long runs → `run` container, two `u16`s per run.

For N = 500 000 organized into 8 chunks of 65 536 keys, the dense lower bound
is 62.5 KiB per fully-saturated bitmap. Sparse bitmaps are far smaller. A
singleton variant occupies a single `array` container with one `u16`
(plus container header, on the order of tens of bytes). PLINK's BED row for
the same variant is always 122 KiB.

## 3. Sample-subsetting access paths

Define a subset `S ⊆ {0, …, N − 1}` of sample indices. The deliverable is
typically counts per variant: `|hets ∩ S|`, `|encoded_homs ∩ S|`,
`|missings ∩ S|`, and (by complement) `|hom_ref ∩ S|`.

### BED full-row read (the comparison the user requested)

For each variant:

1. Read the 122 KiB row from disk or memory (mmap).
2. Iterate every sample index `i ∈ [0, N)`.
3. Decode 2 bits at offset `(i % 4) * 2` of byte `i / 4`.
4. If `i ∈ S`, accumulate into the right counter.

The work is **O(N)** memory traffic per variant, regardless of the size of
`S`. The mask-application step is a per-byte test against the precomputed
mask byte; even highly optimized variants of this loop must read the full
row to know which 2-bit codes belong to selected samples.

### Roar bitmap intersect

For each variant:

1. Deserialize the three bitmaps for that variant (or, in production,
   reuse the in-memory `ETXRoaringGenotype` already produced by the parquet
   scan).
2. Compute three Roaring `AND` cardinalities against the subset bitmap:
   `|hets ∩ S|`, `|encoded_homs ∩ S|`, `|missings ∩ S|`.
3. The hom-ref count is `|S| − sum_of_above`.

The work scales with the **non-zero genotype counts** of the variant
intersected with the subset's chunk distribution, not with N. For rare
variants the AND-cardinality runs through tens of bytes; for common variants
it runs through dense bitmap chunks of exactly 8 KiB each.

### Asymptotics summary

| operation                          | BED full-row read           | Roar AND-cardinality                            |
|------------------------------------|-----------------------------|-------------------------------------------------|
| bytes per variant (N = 500k)       | 122 KiB (fixed)             | proportional to non-zero genotypes per variant  |
| dependence on subset size \|S\|    | none (always full row)      | ≤ \|S\| chunk overlaps                          |
| dependence on MAF                  | none                        | strong: rare variants are nearly free           |
| sequential vs random memory access | sequential (cache friendly) | mostly sequential within a container            |
| decode cost                        | 2-bit unpack per sample     | none (counts come from popcount / merge length) |

In a typical biobank cohort the variant distribution is heavily skewed toward
low MAF. For a subsetting scan over millions of variants, the Roar arm's
total cytoplasm is roughly **Σ\_v (|hets\_v| + |alt\_homs\_v| + |miss\_v|)**
across all variants intersected with `S`, while the BED arm's traffic is
**M × 122 KiB**, independent of biology. The BED traffic is the dominant
constant for this workload.

## 4. Why this matters at 500 000 samples

At N = 500 000 a single BED row (122 KiB) does **not** fit in the per-core
L1 D-cache (typically 64–192 KiB on modern Apple Silicon and Intel/AMD
server cores). Even when the row sits warm in L2, every variant scan is a
streaming pass that evicts whatever was useful from L1. A scan over 1 M
variants moves ~120 GB of bytes through the cache hierarchy regardless of
how sparse the genotype data is.

The Roar arm has the opposite property: its working set is proportional to
the genotype non-zeros and the subset bitmap. For low-MAF variants the
relevant containers fit in a handful of cache lines (often a single 64-byte
line for singletons), so the AND-cardinality is essentially register work
plus one or two cache-line fetches per variant. The cache-counter
implications and the SIMD shape of these primitives are detailed in
[`simd_cache_optimizations_roar_vs_plink.md`](simd_cache_optimizations_roar_vs_plink.md);
the algebra of the subset operation itself is in
[`sample_set_operations_roar_vs_array_mask.md`](sample_set_operations_roar_vs_array_mask.md).

## 5. Design implications for the simulation

The benchmark accompanying this doc exercises this asymmetry directly:

- It generates a deterministic synthetic batch with a configurable MAF and
  missingness profile, in **both** representations from the same source of
  truth.
- It runs the BED arm by reading the in-memory packed buffer the same way a
  consumer reading raw `.bed` bytes would.
- It runs the Roar arm by intersecting the three `ETXRoaringGenotype`
  bitmaps with a subset bitmap and reading cardinalities, the same primitive
  used by [`SampleFilterBuilder`](../../../../../crates/empiroar/src/sample_utils.rs) in
  production.
- It cross-checks that the two arms agree on every per-variant count before
  reporting timing, so the speedup is measured on identical work, not on a
  cheaper approximation.

See [`../sample_subset_simulation.rs`](../sample_subset_simulation.rs) and
[`../run_simulation.sh`](../run_simulation.sh).
