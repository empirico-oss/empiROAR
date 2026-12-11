# Sample-set operations — Roaring bitmaps vs array + boolean mask

This doc focuses on the **algebra** of sample subsetting, comparing the
Roaring-bitmap approach used in `.roar`/`empiroar` against the two patterns
common in genetics tooling:

1. **Array + boolean mask** (e.g. `numpy` boolean indexing,
   PLINK / hail dense matrices).
2. **Sorted index list** (e.g. precomputed PLINK `--keep` index gather).

The reference implementation in this repo is
[`SampleFilterBuilder`](../../../../../crates/empiroar/src/sample_utils.rs), which composes
`master ∩ loco ∩ ancestry ∩ ¬missing` and then per-variant
`base ∩ ¬genotype.missings`. Every operator there is a Roaring set
operation.

## 1. The set operations a GWAS / QC pipeline actually needs

Across `empiroar`'s VariantQC, WGR, GWAS, and convert pipelines the operators
that come up repeatedly are:

| operation                        | meaning                                            |
|----------------------------------|----------------------------------------------------|
| `A ∩ B`                          | "valid samples for this variant" composition       |
| `A ∖ B` (`A & ¬B`)               | "exclude missing", "exclude non-finite QT"         |
| `\|A\|` (cardinality)             | count carriers, MAC, sample size                   |
| `\|A ∩ B\|` (and-cardinality)     | dosage / carrier counts within a subset            |
| `A ∪ B`                          | "all samples touched by either bitmap"             |
| iteration over `A`               | rare-path: iterate carriers (not all samples)      |
| `flip` / complement              | "hom-ref carriers" (rarely materialized)           |

The non-obvious property is that **none** of these operators need to know
N (sample count) explicitly. They consume only the represented samples.

## 2. The three representations

For N samples, define a logical sample set `S ⊆ {0, …, N − 1}`.

### (a) Boolean mask (dense)

`mask: [u8; ceil(N / 8)]` — one bit per sample.

| operator | cost                               | notes                              |
|----------|------------------------------------|------------------------------------|
| `A ∩ B`  | `ceil(N / 64)` words, one AND each | always proportional to N           |
| `A ∖ B`  | same                               | `a & !b`                           |
| `\|A\|`   | `ceil(N / 64)` popcounts           | hardware accelerated               |
| `\|A ∩ B\|` | `ceil(N / 64)` AND + popcount    | one fused pass                     |
| iterate over `A` | scan all bits                | unsuitable for very sparse `A`     |
| memory   | `N / 8` bytes per set              | 62.5 KiB at N = 500k               |

### (b) Sorted index list

`indices: Vec<u32>` — strictly increasing sample indices.

| operator | cost                                    | notes                          |
|----------|-----------------------------------------|--------------------------------|
| `A ∩ B`  | `O(\|A\| + \|B\|)` two-pointer merge      | branchy                        |
| `A ∖ B`  | same                                    | branchy                        |
| `\|A\|`   | `O(1)` (length)                         |                                |
| `\|A ∩ B\|` | `O(\|A\| + \|B\|)` merge                | branchy, hard to vectorize     |
| iterate over `A` | linear                          | optimal                        |
| memory   | `4 \|A\|` bytes                          | 2 bytes/element with `u16` rebase |

### (c) Roaring bitmap (`croaring::Bitmap`)

A Roaring bitmap partitions `[0, 2³²)` into 2¹⁶-key chunks; each chunk picks
the smallest of three container types adaptively:

- `array` (≤ 4096 set bits): sorted `Vec<u16>`. Memory ≈ 2 bytes per bit.
- `bitmap` (> 4096 set bits): dense 8 KiB chunk.
- `run` (long runs): `Vec<(u16 start, u16 length)>`.

| operator | cost                                                | notes                                       |
|----------|-----------------------------------------------------|---------------------------------------------|
| `A ∩ B`  | per-chunk dispatch over container pairs             | sparse pairs short-circuit; bitmaps SIMD     |
| `A ∖ B`  | same dispatch                                       |                                             |
| `\|A\|`   | `O(C)` where C = number of chunks                  | each container caches its cardinality       |
| `\|A ∩ B\|` | per-chunk and-cardinality, no result allocation  | bitmap arm is `popcount(A_word & B_word)`    |
| iterate over `A` | per-chunk iterator, optimal per type        | sparse-friendly                             |
| memory   | adaptive: ~2 bytes/bit (sparse) or 8 KiB/chunk (dense) | strict ≤ dense lower bound               |

## 3. Asymptotic comparison for `\|A ∩ S\|` (the subset count operator)

This is the single hottest operation in the simulation: per-variant
"how many carriers are in the subset?".

| representation | cost as function of `\|S\|` and `\|A\|`             | dependence on N |
|----------------|-----------------------------------------------|-----------------|
| boolean mask   | Θ(N)                                          | linear in N     |
| sorted indices | Θ(`\|A\| + \|S\|`)                             | none directly   |
| Roaring        | sum over overlapping chunks; bounded by min(`\|A\|`, `\|S\|`) | none directly |

For biobank workloads `\|A\|` (carriers per variant) is heavily skewed toward
zero (most variants are rare). The boolean-mask path pays the same cost
regardless. This is why arrays + masks are rarely the right primitive for
sample subsetting in genetics: they make the *common* case (rare variant
× small subset) as expensive as the worst case.

## 4. When do array + mask wins?

There is a regime where the dense mask is the right answer:

- `\|S\| ≈ N` and `\|A\| ≈ N` — every chunk is a saturated bitmap container
  in the Roaring path anyway, and the dense layout has lower per-chunk
  bookkeeping.
- The pipeline already has the data in column-major dense form (e.g.
  per-sample dosage matrices for PCA) and is paying for the dense layout
  for unrelated reasons.
- The set operation must be fused with arithmetic on per-sample values
  (e.g. dosage sums) where you *need* per-sample iteration.

For the third bullet, `empiroar` uses the bitmap to drive the iteration but
materializes per-sample work using the bitmap iterator (e.g.
`hets.iter().for_each(|i| acc += x[i])`), which keeps the work proportional
to non-zeros without ever scanning N.

## 5. When do sorted index lists win?

- The set is small and *constant* across many operations, and the operations
  are pure iteration (no algebra). E.g. "always look at these 1000
  samples".
- The operation is a streamed gather from a dense per-sample array on the
  *consumer* side, and the consumer's loop wants pre-sorted indices.

For multi-pipeline composition (`master ∩ loco ∩ ancestry ∩ ¬miss`),
sorted index lists force you back to merge-on-merge-on-merge, which is
slower than pairwise Roaring ANDs and produces less reusable intermediate
artifacts.

## 6. Composition: the real reason `empiroar` uses Roaring everywhere

The production filter chain is:

```rust
master_samples
    & loco_samples?            // bitmap
    & ancestry_samples?        // bitmap
    & !phenotype.missing       // bitmap
    & !genotype.missings       // bitmap (per variant, last to apply)
```

Two properties make this efficient on Roaring:

1. **Associativity + commutativity allow precomputation.** The first three
   factors are constant across all variants in a phenotype/ancestry. The
   `phenotype_base_mask` is computed once per (phenotype, ancestry) and
   reused (see
   [`SampleFilterBuilder::phenotype_base_mask`](../../../../../crates/empiroar/src/sample_utils.rs)).
   The per-variant work is one `& !genotype.missings`.
2. **Cardinality without materialization.** Once we have the per-variant
   `valid_samples` bitmap, `valid_samples.and_cardinality(&hets)` /
   `&alt_homs` / `&missings` give the per-variant carrier counts in three
   passes that do not allocate.

The boolean-mask version of the same thing must rebuild the dense mask, AND
it word-by-word, then popcount. It is ~the same cost regardless of how
sparse the per-variant bitmap is, and it cannot exploit the fact that 99%
of the carriers' work is irrelevant on a rare variant.

## 7. Composition: a worked example at biobank scale

Consider N = 500 000, a per-(phenotype, ancestry) base mask of `\|B\| =
400 000`, a singleton variant (`\|hets\| = 1`, `\|alt_homs\| = 0`,
`\|miss\| = 0`).

- Boolean mask: 7 813 × `u64` AND for `B ∩ hets`, then popcount. Total ~62 KB
  of memory traffic. Result: 0 or 1.
- Sorted indices: merge `\|B\|` against `\|hets\| = 1`. Single binary
  search. ~tens of bytes.
- Roaring: one chunk dispatch (array ∩ bitmap), reads one `u16`, popcounts
  one `u64`. ~tens of bytes.

For 1 000 000 such variants:

- Boolean mask: ~62 GB of memory traffic. None of it is actually useful
  because the result is mostly 0.
- Roaring: ~tens of MB total. Subset bitmap stays warm in L1.

## 8. Cross-references

- Encoding overview:
  [`overview_roar_vs_plink_bed.md`](overview_roar_vs_plink_bed.md).
- Cache and SIMD analysis:
  [`simd_cache_optimizations_roar_vs_plink.md`](simd_cache_optimizations_roar_vs_plink.md).
- Production set-operation chain:
  [`SampleFilterBuilder`](../../../../../crates/empiroar/src/sample_utils.rs).
- `croaring` documentation: <https://github.com/RoaringBitmap/CRoaring>.
