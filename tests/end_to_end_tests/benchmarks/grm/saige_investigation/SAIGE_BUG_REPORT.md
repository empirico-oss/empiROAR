# SAIGE `createSparseGRM` corrupts the self-relatedness of the first samples in the file

## Summary

`createSparseGRM.R` assigns physically-impossible GRM diagonal (self-relatedness)
values to the **first one-to-a-few samples in the PLINK `.fam`**, and emits
hundreds of spurious "related" pairs involving those samples. On a plain
synthetic dataset the affected samples get self-relatedness of ~3–8 (correct
value ≈ 1.0), and pairwise values up to ~4–5 with otherwise-unrelated samples
(correct ≈ 0).

The defect is **positional**: it always hits the samples at the front of the
file, regardless of who they are. Shuffling the `.fam` moves the corruption to
whichever samples sit at positions ~2–4.

## Root cause (pinned to a single line)

`genoClass::Get_OneSNP_Geno_atBeginning` (in `src/SAIGE_fitGLMM_fast.cpp`) packs
each marker's genotypes into a `unsigned char geno2` and pushes it into the
stored genotype vector. `geno2` is declared **uninitialized**:

```cpp
unsigned char geno2;                 // line ~464, NOT initialized
...
for(int indx=0; indx < Nnomissing; indx++){
    u = indx & 3;
    bufferGeno = m_OneSNP_GenoTemp[ptrsubSampleInGeno[indx] - 1];
    if(bufferGeno == 3) bufferGeno = fillinMissingGeno;
    if(bufferGeno == 0)      setGenotype(&geno2, u, HOM_ALT);
    else if(bufferGeno == 1) setGenotype(&geno2, u, HET);
    else if(bufferGeno == 2) setGenotype(&geno2, u, HOM_REF);
    if(u == 3 || indx == (Nnomissing-1)){
        ...
        genoVecofPointers[SNPIdx_new/numMarkersofEachArray]->push_back(geno2);
        geno2 = 0;                   // only cleared AFTER a group of 4
    }
}
```

`setGenotype` only **OR**s bits in — it never clears the byte:

```cpp
void setGenotype(unsigned char* c, const int pos, const int geno) {
    (*c) |= (geno << (pos << 1));    // line 181-183
}
```

So for the **first group of 4 samples of every marker** (`indx` 0–3), the code
ORs bits into a `geno2` that still holds **stale/garbage stack bits** — it is
only zeroed at the end of a completed group (`geno2 = 0`), i.e. *after* the
first byte has already been built and pushed. Any high bits that the correct
genotype does not set (e.g. `HOM_REF`/`HOM_ALT` samples) leak the garbage into
the stored 2-bit code for samples 0–3. Those are exactly the leading file rows
that come out corrupted.

This is an **uninitialized-read** defect, not an out-of-bounds access, which is
why:
- the wrong value depends on stack/heap layout (varies with N and between runs),
- it is confined to the first packed byte (first 4 samples), and
- **AddressSanitizer does not flag it** (ASan detects OOB / use-after-free, not
  reads of uninitialized in-bounds memory; MemorySanitizer would, but MSan is
  unavailable on macOS/arm64). We verified ASan was fully active in-process (it
  traps a deliberately planted heap overflow in the same `.so`) yet reports
  nothing on this path, and that building with ASan even *hides* the corruption
  for some N because the redzones change the stack/heap contents.

### Fix and confirming experiment

Initializing the byte fixes it:

```cpp
unsigned char geno2 = 0;
```

Rebuilding the identical source with only this one-character change makes the
corruption disappear on every failing case:

| N   | unfixed `diag[3]` | fixed `diag[3]` |
|-----|-------------------|-----------------|
| 50  | 6.66              | 0.96            |
| 100 | 6.51              | 0.88            |
| 300 | 6.20              | 0.97            |
| 500 | 6.21              | 1.04            |

(The same declaration pattern exists in the missing-genotype / variance-ratio
branches; all `geno2` locals used with the OR-based `setGenotype` should be
zero-initialized.)

## Affected versions / environment (confirmed)

| SAIGE | source | build / compiler | arch | threads | reproduced |
|---|---|---|---|---|---|
| 1.3.1 | bioconda `r-saige` (osx-arm64) | conda gcc/clang toolchain | arm64 (Apple M1) | 1 | **yes** |
| 1.3.1 | bioconda `r-saige` (osx-arm64) | conda toolchain | arm64 | 8 | **yes** (byte-identical to 1-thread) |
| 1.5.1 | git `HEAD` `SAIGE_fitGLMM_fast.cpp`, compiled verbatim | Apple clang 16.0.0 | arm64 | 1 | **yes** |

- Not a threading race: `--nThreads 1` and `--nThreads 8` give byte-identical
  output.
- Not a bioconda-packaging artifact: reproduced from the current 1.5.1 source
  compiled with the system Apple clang (a different toolchain than bioconda).
- Not data-dependent / not missingness: reproduced with no missing genotypes and
  with multiple random seeds; and it follows file position, not the sample.
- The genotype-store + diagonal code (`SAIGE_fitGLMM_fast.cpp` lines ~160–682,
  `Get_OneSNP_Geno`, `Get_OneSNP_Geno_atBeginning`, `Get_OneSNP_StdGeno`,
  `Get_Diagof_StdGeno`) is byte-identical between the released 1.3.1 and current
  1.5.1, so the report applies to the latest code.

> Note: the exact defective statement is pinned below (uninitialized `geno2` in
> `Get_OneSNP_Geno_atBeginning`) and confirmed by a one-line fix. ASan does not
> flag it because it is an uninitialized-read, not an OOB access. The one
> remaining strengthening step is a Linux x86_64 run (no Docker in this
> environment); the defect is architecture-independent by inspection (a
> zero-init omission), so it will reproduce anywhere the stack byte happens to
> be nonzero.

## Minimal reproduction

One command, fully synthetic (no real samples), via SAIGE's own CLI:

```
tests/end_to_end_tests/benchmarks/grm/saige_investigation/saige_bug_repro.sh 200 500
```

It (1) writes a synthetic PLINK1 fileset with `make_synth_plink.py`, (2) runs the
official `createSparseGRM.R --plinkFile ... --numRandomMarkerforSparseKin M
--relatednessCutoff 0.05`, and (3) compares SAIGE's diagonal to the correct
VanRaden value. Triggers down to **N=50 samples, M=300 markers**.

### Example output (N=200, M=500, no missing)

```
corrupted diagonals (|SAIGE - correct| > 0.2): 3
  file row    2 id  S000001  SAIGE diag = 2.988   correct = 1.001
  file row    3 id  S000002  SAIGE diag = 6.147   correct = 1.031
  file row    4 id  S000003  SAIGE diag = 3.126   correct = 1.038
spurious related pairs involving corrupted samples: 44
  (S000002,S000001)  SAIGE = 3.811   correct ~= 0.016
```

## What the values mean

For a standardized (VanRaden) GRM the diagonal is
`A_ii = (1/M) Σ_m (x_im − 2p_m)² / (2p_m(1−p_m))`, expectation ≈ 1, and
off-diagonals of unrelated samples ≈ 0. SAIGE's emitted 3–8 diagonals and ~4
off-diagonals are outside any biologically possible range, so they are not a
standardization or imputation difference — they are wrong reads.

## Diagnosis (evidence)

1. **Inputs correct.** SAIGE's stored genotypes match the `.bed` for the
   unaffected samples exactly, and `getAlleleFreqVec()` matches the correct
   frequencies to ~1e-8.
2. **The wrong value is in the genotype the store returns**, not the downstream
   math: re-deriving the diagonal from SAIGE's own `Get_OneSNP_StdGeno` readback
   reproduces `get_DiagofKin()`, and the off-diagonal (`refineKin`) path shows
   the same corruption (a spurious pair equals the value you get by feeding the
   corrupted genotypes into the correct formula).
3. **Positional, not per-sample.** Shuffling the `.fam` moves the corruption to
   the new front rows; the corrupted value tracks position, not the sample.
4. **Layout dependent.** The number of corrupted leading rows and the exact
   values change with N (sample count) and between separate process invocations
   of the identical command — a hallmark of reading uninitialized/adjacent heap.
5. **Heap damage.** Re-initialising the genotype store (`setgeno`) twice in one R
   process segfaults with `invalid permissions`.

The corruption is confined to the head of `genoClass`'s per-marker packed
genotype buffer (`genoVecofPointers`, first byte covering samples 0–3), i.e. a
read of memory before/around the start of that buffer for the leading samples.

## Practical impact

For SAIGE's intended workflow the footprint is small (a couple of leading samples
get wrong self-relatedness; a small number of spurious pairs among them), which
is likely why it has gone unnoticed: the sparse GRM feeds GLMM fitting where the
diagonal is dominated by variance components, and users compare association
p-values rather than raw GRM entries. But the emitted GRM is objectively
incorrect for those samples, so any analysis that consumes the raw sparse GRM
(relatedness QC, sample-pair filtering, GRM diagnostics) can be misled.

## Files

- `make_synth_plink.py` — synthetic PLINK1 generator (shareable data).
- `saige_bug_repro.sh` — one-command official-CLI reproducer.
- `verify_saige_corruption.py` — reads a `.sparseGRM.mtx` and quantifies the
  corruption vs the correct diagonal/pairs.
- `saige_diag_probe.R`, `saige_boundary_probe.R` — SAIGE-internal probes.
