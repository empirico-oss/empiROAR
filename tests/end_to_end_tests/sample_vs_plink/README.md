# sample_vs_plink

Distributional validation of `empiroar experimental sample` against PLINK 2.0
`--thin-count` / `--thin` on a synthetic multi-chromosome panel.

## What this proves (and what it deliberately does not)

`empiroar experimental sample` and PLINK use **different RNGs**:

- PLINK draws from a Mersenne-Twister stream keyed on marker order.
- empiroar keys a stateless per-variant hash on `(seed, genetic_entity_id)`,
  so selection is a pure function of the variant id — invariant to ordering,
  partitioning, and thread count (the improvement over PLINK, and the same
  design idea as Hail's counter-based RNG).

Because the RNGs differ, the two tools **do not pick the same variants**, and
they should not: two independent uniform draws of size `N` from `M` variants
overlap only at the chance rate `N²/M`. Expecting an identical set would be
wrong.

What must — and does — agree is the **distribution** of the kept variants,
which is the property that matters for downstream genetics. The suite checks:

| Check | Method | Why it matters |
|-------|--------|----------------|
| Exact count | both keep exactly `N` | `--count` / `--thin-count` contract |
| Per-chromosome proportionality | chi-square GOF vs panel sizes | no contig bias |
| MAF spectrum vs panel | two-sample KS | no allele-frequency bias (the genetics-critical one) |
| empiroar MAF vs PLINK MAF | two-sample KS | the two samples are interchangeable |
| Overlap vs chance | hypergeometric z-score | both draws are uniform **and** independent (not one a biased subset) |
| Fraction rate/shape | rate ≈ `p`, plus chrom/MAF GOF | `--fraction` / `--thin p` contract |

Everything is deterministic (fixture seed, PLINK `--seed`, empiroar `--seed`
all fixed), so a passing configuration stays passing — there is no
run-to-run flakiness.

## The panel

`fixture.py` writes a PLINK1 trio with three unequal chromosomes
(`chr1=4000`, `chr2=3000`, `chr3=2000`; 9000 variants, 500 samples) and a
log-uniform MAF spectrum spanning rare→common. Unequal contigs make a
proportionality test able to fail; a broad MAF spectrum makes a MAF-bias test
able to fail. Variant ids are `chr{c}:{pos}:{ref}:{alt}`, so PLINK's
`--write-snplist` ids and empiroar's `genetic_entity_id`
(`convert --ref-from-id`) join verbatim.

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **PLINK 2.0** | `brew install plink-ng`; or set `PLINK2=/path/to/plink2`. |
| **empiroar CLI** | `cargo build -p empiroar-cli --bin empiroar`; or set `EMPIROAR_BIN`. |
| **uv** | Runs the harness in an isolated venv. |

The suite **skips** (does not fail) when either binary is missing.

## Run

```bash
# from this directory
uv run --group dev pytest -v

# human-readable one-shot report
uv run python -m sample_vs_plink.report --count 2000 --seed 7 --fraction 0.25
```

## Representative output

```
== count mode (N=2000, seed=7) ==
  PLINK    kept 2000
  empiroar kept 2000
  [PLINK]    per-chrom chr1=867 chr2=687 chr3=446  chi2=1.16 p=0.559 | MAF-vs-panel KS D=0.0177 p=0.677
  [empiroar] per-chrom chr1=887 chr2=666 chr3=447  chi2=0.02 p=0.990 | MAF-vs-panel KS D=0.0126 p=0.956
  empiroar-vs-PLINK MAF KS D=0.0250 p=0.560
  overlap 417 (chance 444.4 +/- 16.4, z=-1.67)
```

Interpretation: both keep exactly 2000; per-chromosome counts are proportional
to panel size (large chi-square p); the kept MAF spectra are indistinguishable
from the panel and from each other (large KS p); and the overlap (417) sits at
the independent-draw chance level (444 ± 16) — confirming empiroar's sample is
a genuine uniform random subset, equivalent to PLINK's up to the RNG.

## Layout

```
src/sample_vs_plink/
  fixture.py   synthetic multi-chrom PLINK bed/bim/fam + ground-truth MAF
  oracle.py    locate tools, convert to roar, run both samplers, load kept ids
  stats.py     chi-square proportionality, MAF KS, hypergeometric overlap
  report.py    human-readable one-shot comparison
tests/
  test_sample_vs_plink.py  pytest assertions of the checks above
```
