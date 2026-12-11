# Why SAIGE diverges from empiroar even on the identical 2,000-marker set

The fixed-2K parity condition (`--fixed-markers 2000`) feeds empiroar, SAIGE, and
GCTA the *identical* 2,000 markers with no random subsampling (`screen == refine
== the same 2,000`). empiroar reproduces the exact VanRaden GRM to machine
precision; SAIGE does **not**. This documents exactly why, traced through the
SAIGE 1.3.1 source (`SAIGE/src/SAIGE_fitGLMM_fast.cpp`, `R/SAIGE_createSparseGRM.R`).

Observed residual (fixed-2000, 5,329 samples):

| Quantity | SAIGE vs exact |
|---|---|
| off-diagonal Pearson r | 0.9979 |
| off-diagonal max \|Δ\| | 0.0198 |
| diagonal max \|Δ\| | 0.620 |
| related pairs | 290,933 (vs 289,012 exact) |

## The algorithm is the same two-stage design as empiroar

`createSparseGRM` (R, lines 60–101) → C++:

1. **Screen** (`SAIGE_fitGLMM_fast.cpp:6359–6381`): candidate related pairs from
   the sub-marker standardized matrix, `dot(col_i, col_j) / nSubMarker`,
   thresholded at `relatednessCutoff`. All diagonal pairs are always pushed.
2. **Refine** (`:6388–6396`): for each candidate pair, the final kinship is
   accumulated over **all** QC-passing markers,
   `kin[j] += z_i · z_j / Mmarker`.

With a fixed 2,000-marker file, `nSubMarker == Mmarker == 2000`, so screen and
refine use the identical markers — the sampling variance is genuinely gone. The
residual is therefore purely in the *standardization math*, not the algorithm.

## Root cause 1 — off-diagonals: rounded imputation + post-imputation frequency

empiroar / GCTA / the NumPy oracle standardize as VanRaden intends:

- allele frequency `p` from the **non-missing** calls,
- center by `2p`, scale by `sqrt(2p(1-p))`,
- **missing → mean-imputed**, i.e. the standardized value is `0`
  (`crates/empiroar-genetic-utils/src/normalize.rs:67–96`).

SAIGE instead (`Get_OneSNP_Geno_atBeginning`, `:425`, `:462`, `:529–553`):

- computes `altFreq` from non-missing calls, then
- **hard-imputes each missing genotype to the integer `round(2·altFreq)`**
  (`int fillinMissingGeno = int(round(2*altFreq)); … bufferGeno = fillinMissingGeno;`)
  and re-packs it into the 2-bit genotype vector, then
- **recomputes `altFreq` on the now-filled genotypes** (`:462
  altFreq = alleleCount/float(Nnomissing*2)`), and standardizes with that
  post-imputation frequency (`invstdvVec` built from it, `:894/:974`),
- all in single precision (`arma::fmat` / `float`).

This is not mean-imputation: rounding `2p` to the nearest hard genotype {0,1,2}
biases every missing cell, and re-deriving `p` from the filled data shifts the
center and scale for every marker.

**Verified numerically** (`geno_fixed2k.vcf`, 400-sample subset, 1,710 shared
off-diagonal pairs):

```
|SAIGE − SAIGE-model(round-impute + refreq)| : max 2.6e-07, mean 3.1e-08   ← float32-exact
|SAIGE − oracle(mean-impute)|                : max 3.3e-03, mean 4.6e-04
```

Reimplementing SAIGE's rounded-imputation + post-imputation-frequency recipe
reproduces its off-diagonals to float32 precision, while proper mean-imputation
(empiroar/GCTA/oracle) differs by up to ~3e-3. That ~1e-3–2e-2 per-pair bias also
explains why SAIGE retains ~1,900 more borderline pairs than the exact GRM.

## On the diagonal: it is not supposed to be 1.0

A common misconception: the VanRaden GRM diagonal is **not** fixed at 1.0. It is

    A_ii = (1/M) Σ_m (x_im − 2p_m)² / (2p_m(1−p_m)),

whose *expectation* is ≈1 but whose per-individual value fluctuates around 1
(higher for more homozygous-for-minor-allele genomes, lower for more
heterozygous ones). The oracle's [0.76, 1.29] spread is the correct, expected
biological range; empiroar and GCTA reproduce it. (Only `--isDiagofKinSetAsOne
TRUE`, which we do **not** set, would force every diagonal to exactly 1.) So a
diagonal ≠ 1 is expected — the question is only the three SAIGE samples that fall
*far outside* that band.

## Root cause 2 — diagonal: a memory-safety defect in SAIGE's genotype store

The diagonal max error is **not** the imputation effect (round-imputation moves
the diagonal by ≤0.011; the samples with the *most* missing, 86–96, show only
that ~0.01 shift). In the authoritative CLI `.sparseGRM.mtx` (5,329 samples) the
gross outliers are the **first two file rows**:

| id | row idx | oracle diag | SAIGE diag | n_missing |
|---|---|---|---|---|
| 1000717 | 1 | 0.913 | 0.347 | **0** |
| 1002301 | 2 | 0.998 | 0.378 | 21 |

Every other diagonal is within the normal biological band. (Standalone probes
that call `Get_OneSNP_Geno` outside the normal pipeline corrupt a slightly larger
leading set — up to rows 1–4 — which is itself evidence for the memory-safety
diagnosis below.)

We drove this down to the exact layer using SAIGE's own Rcpp-exported entry
points (`setgeno`, `get_DiagofKin`, `Get_OneSNP_Geno`, `Get_OneSNP_StdGeno`) and
cross-checked against the CLI's emitted matrix. Reproduce with
`saige_diag_probe.R` / `saige_boundary_probe.R`.

**1. The genotype input is correct.** For every outlier sample the fixed-2K
`.bed` genotypes are bit-identical to the `.vcf`, and the missing counts match
(`saige_diag_probe` cross-check). SAIGE's `getAlleleFreqVec()` matches the
oracle's post-imputation frequency to 1.5e-8, and for marker 0 SAIGE's *stored*
genotype vector (`Get_OneSNP_Geno(0)`) matches the bed for all 5,329 samples with
**zero** diffs. So the inputs and per-marker frequencies are right.

**2. The corruption is in the genotype the storage layer returns, not the
downstream math.** Re-deriving the diagonal as `Σ_m Get_OneSNP_StdGeno(m)² / M`
reproduces `get_DiagofKin()` to <1e-6, and re-deriving off-diagonals as
`Σ_m z_i z_j / M` reproduces `refineKin`. So neither the diagonal accumulator
(`Get_Diagof_StdGeno`, `:643–682`) nor the lookup-table off-diagonal path
(`sparseGRMUsingOneMarker`) is at fault — the wrong values are already present in
the per-marker genotype (`Get_OneSNP_Geno`, `Get_OneSNP_StdGeno`) that the store
hands back for the affected leading rows.

**3. It corrupts the genotype as `truth − 1` for a subset of markers, and it
contaminates the off-diagonal too — not only the diagonal.** For `1000717` the
stored genotype equals `truth − 1` at 439 of 2,000 markers (every non-hom-ref
call read one dosage low; delta distribution exactly `{−1, 0}`). The definitive
proof this is genuine — not a probe artifact — comes from the *CLI's own*
`.sparseGRM.mtx`: it emits a spurious related pair `(1000717, 1002301) = 0.2742`
whose true value is `−0.0008`. Recomputing that pair with *both* samples' stored
genotypes corrupted to `truth − 1` gives **exactly 0.2742**. So `refineKin` read
the same corrupted genotypes, so a diagonal-only explanation does not hold.

The reason the *net* damage looks diagonal-dominated is arithmetic, and it
answers "why don't we see bigger problems": the bias enters as `z → z − invσ` on
~⅕ of markers. On the **diagonal** (`Σ z²`) those per-marker errors are squared
and all add with the same sign, collapsing 0.91 → 0.35. On an **off-diagonal**
with an *uncorrupted* partner (`Σ z_i z_j`) the error is `−invσ · z_j` summed over
markers, and `z_j` has mean ≈0, so it largely averages out — leaving the pair
near its true value. It only blows up when **both** members are corrupted (the
`0.2742` pair), because then the error term is `invσ²`, always positive. Hence:
two wrong diagonals, one spurious pair, everything else intact.

**4. It is memory corruption, not a computation.** Signatures:

   - **It corrupts only a tiny, unstable set of the first file rows.** In the
     authoritative CLI `.mtx` (5,329 samples) exactly **two** diagonals are wrong
     (`1000717`, `1002301`) and **two** of 290,933 off-diagonal pairs are spurious
     — all involving those first samples. Probes corrupt a slightly different set
     (up to rows 1–4). A deterministic algorithm cannot corrupt a *different* set
     of rows on identical input.
   - **Boundary dependence.** Truncating to the first *N* samples changes the
     corrupted value (`1000717` diagonal: 0.359 at N=200, 0.358 at N=501, 0.352 at
     N=1000, 0.347 at N=5329) and the count of corrupted rows grows with *N*.
   - **Heap damage.** Calling `setgeno()` a **second time in the same process**
     segfaults with `caught segfault … cause 'invalid permissions'` inside
     `get_DiagofKin()`.

The corrupted genotypes do not cleanly alias any single neighbouring sample
(match ≈0.72–0.77 to every one of the first six samples — i.e. noise), so it is a
read of stale/adjacent memory at the head of `genoClass`'s per-marker genotype
buffer (`genoVecofPointers`), not an off-by-one row swap.

**Why hasn't this been caught in a widely-used package?** Because its footprint
is almost invisible in normal use: (a) it hits only the first one or two samples
of the file and only the *self*-relatedness plus, rarely, a single pair among
those same leading samples; (b) `createSparseGRM` output is fed to GLMM fitting
where the diagonal is dominated by the estimated variance components, so a couple
of off self-relatedness values do not visibly move association results; (c) the
affected count is layout-dependent and often zero on other datasets/build
configs, so it does not reliably reproduce; and (d) SAIGE users compare
association p-values, not raw GRM diagonals against an exact oracle — which is
exactly the check this benchmark added. The bug is real but low-impact for
SAIGE's intended workflow, which is consistent with it having gone unnoticed.

What is **not** pinned: the precise C++ statement that reads past the buffer.
That would need an AddressSanitizer build of SAIGE. But the characterization is
a **layout-dependent heap read corrupting the
genotypes of the first one-to-a-few file samples**, confirmed by the CLI's
spurious `0.2742` pair matching the corrupt-genotype recomputation, the corrupted
set differing between processes, boundary scaling, and a reproducible segfault on
re-init.

**Impact on who-is-related.** The effect is tiny but not strictly zero: in the
full CLI run it adds exactly **2 spurious pairs out of 290,933** (both between the
first few file samples: `1000717`–`1002301` at 0.274 and `1000717`–`2394399` at
0.053, true values ≈0). It does not perturb any other pair. So it is negligible
for the who-is-related answer but should be described honestly as "a handful of
spurious leading-sample pairs," not "diagonal-only."

## Conclusion

The fixed-2K experiment did exactly what it was designed to do — it removed the
random-subsampling variance — and thereby proved that the empiroar↔SAIGE gap is
**not** sampling. It is:

1. **A modelling difference (off-diagonals):** SAIGE's rounded (non-mean)
   missing-genotype imputation plus its post-imputation allele-frequency
   recomputation, in single precision — verified to float32 precision. This
   explains the off-diagonal spread and the extra retained pairs.
2. **A software defect (leading samples):** a memory-safety bug in SAIGE's
   genotype storage that reads the genotypes of the first one-to-a-few file
   samples as `truth − 1` on a subset of markers. Proven by: correct inputs and
   frequencies; the CLI's own spurious pair `(1000717,1002301)=0.2742` matching a
   recompute with *both* genotypes corrupted (true value −0.0008); the diagonal
   and off-diagonal both being faithful to that corrupted readback; the corrupted
   set differing across processes; value dependence on N; and a reproducible
   segfault when `setgeno()` runs twice. Net footprint in the full run: 2 wrong
   diagonals and 2 spurious pairs of 290,933 — arithmetically diagonal-dominated
   because the per-marker bias adds in the self-product but averages out against
   uncorrupted partners.

empiroar's screen+refine reproduces the exact VanRaden / GCTA `--make-grm-alg 0`
GRM to machine precision on the identical markers; SAIGE deviates for the two
reasons above. This is why the parity report gates empiroar against the exact
oracle (bit-exact) and treats the empiroar-vs-SAIGE comparison as informational.

## Reproduce

Scripts live in this folder (`tests/end_to_end_tests/benchmarks/grm/saige_investigation/`);
paths below are relative to the repo root.

```
source tools/saige/saige_env.sh
cd tests/end_to_end_tests/benchmarks/grm/saige_investigation
# 1. inputs, frequencies, diagonal faithful to SAIGE's own readback, corrupted rows
"$SAIGE_ENV_PREFIX/bin/Rscript" saige_diag_probe.R tmp/grm_compare/geno_fixed2k
# 2. boundary sweep: corrupted-row count grows with N, values shift with layout
for p in sub200 sub501 sub1000 geno_fixed2k; do
  "$SAIGE_ENV_PREFIX/bin/Rscript" saige_boundary_probe.R tmp/grm_compare/$p
done
# 3. the off-diagonal (modelling) reproduction
python analyze_saige_discrepancy.py
```
