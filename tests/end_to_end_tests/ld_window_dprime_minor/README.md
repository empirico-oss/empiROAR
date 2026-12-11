# LD window signed-D' gate oracle (minor-allele & ALT referenced)

End-to-end validation of `empiroar ld`'s **signed** D' window gates and its
**original-ALT-centric** signed report:

- `--window-dprime-signed` — original-ALT-allele-referenced signed D' (`alt_sign * |D'| >= t`)
- `--window-dprime-minor` — subset-minor-allele-referenced signed D' (`minor_sign * |D'| >= t`)

The sibling [`ld_window_or_filter`](../ld_window_or_filter/README.md) oracle
deliberately covers only the **unsigned** `--window-dprime` gate, because the
signed gates depend on empiroar's per-locus minor/ALT sign convention. This
suite closes that gap end to end.

## What the two signs mean (after the ALT-centric fix)

The composite disequilibrium `D` is defined relative to ALT dosage at both loci.
`empiroar convert` minor-allele-encodes every variant for storage efficiency (a
variant whose input ALT frequency exceeds `0.5` is stored complemented, so the
stored ALT slot holds the *minor* allele). Critically, the LD reporter now
**decodes the composite sign back to the original ALT allele** before reporting,
so storage orientation never leaks into user-facing outputs:

- `dprime_signed` / `r_signed` and `--window-dprime-signed` are referenced to the
  **original ALT** (`chr:pos:ref:alt`), *regardless* of minor-allele encoding.
- `--window-dprime-minor` is referenced to the **minor allele of the analyzed
  subset** (decided from the post-QC observed original-ALT frequency), so a
  positive threshold keeps pairs whose two *minor* alleles are coupled — the
  biologically stable "rare-variant tag" case — stable under REF/ALT flips.

A direct consequence: on a *converted* (minor-encoded) roar
dataset the two gates **diverge** on any ALT-major (REF-minor) locus. The signed gate
must not leak the minor-encoded storage sign, which would force the two gates
equal on converted data; this suite guards against that leak.

## Isolated allele configurations

The fixture hand-builds four pairs with a-priori-known frequencies and coupling.
`alt_sign`/`minor_sign` are on the **original-ALT PLINK input**:

| pair | left / right allele identity | `alt_sign` | `minor_sign` |
| --- | --- | ---: | ---: |
| `bothminor_coupled` | ALT minor / ALT minor, minor coupled | + | + |
| `altmajor_divergent` | ALT minor / **ALT major (REF minor)**, alt-coupled | + | **−** |
| `bothminor_repulsed` | ALT minor / ALT minor, minor repulsed | − | − |
| `refminor_coupled` | ALT major / ALT major, REF(minor) coupled | + | + |

`altmajor_divergent` is the sharp case: its original-ALT alleles are coupled
(`alt_sign = +`) but its minor alleles are in repulsion (`minor_sign = −`). So a
positive `--window-dprime-signed` **keeps** it while a positive
`--window-dprime-minor` **drops** it — the two gates diverge on exactly this pair.

## What it does

1. Writes a small missing-free biallelic PLINK `bed/bim/fam` with the four
   isolated pairs (variant ids `chr:pos:ref:alt`, so PLINK ids match empiroar's).
2. Recomputes, independently in NumPy from the **original-ALT** genotype matrix:
   - per-variant original-ALT allele frequency (AAF) and MAF, and which allele is
     minor (`alt_af <= 0.5`), matching empiroar's `variant_orig_alt_freq`;
   - composite `r2`, `|D'|`, and both sign conventions (`alt_sign`, `minor_sign`,
     the latter mirroring Rust `LdSign::minor_referenced`).
   PLINK 2.0 `--r2-unphased` provides an external composite-r² anchor.
3. Runs the **real convert pipeline** (`empiroar convert --ref-from-id`), which
   minor-allele-encodes the dataset (the ALT-major loci are stored complemented,
   `encoded_allele_flip = true`).
4. Asserts:
   - the input isolates the intended `(alt_sign, minor_sign)` combos, including
     the divergence pair whose ALT and minor signs disagree;
   - the fixture contains both ALT-minor and ALT-major (REF-minor) inputs;
   - the independent AAF is exact and the minor-allele decision is well-defined;
   - empiroar's r² matches PLINK 2.0 `--r2-unphased`;
   - empiroar's `dprime_signed`/`r_signed` equal the
     **original-ALT** reference computed on the *raw* dosages — even on the
     ALT-major loci the minor-encoded storage would otherwise report inverted;
   - `phase` (minor-referenced `hap1/hap2`) puts the two minor alleles on hap1
     for positive minor-referenced coupling, matching the `--window-dprime-minor`
     frame;
   - the emitted pair set equals the signed OR predicate for
     `--window-dprime-minor` (positive and negative thresholds),
     `--window-dprime-signed`, and a `--r2 OR --window-dprime-minor`
     combination;
   - **the mechanism**: a positive `--window-dprime-minor` keeps minor-coupled
     pairs and drops minor-repulsed pairs (`altmajor_divergent` included);
   - **the divergence**: `--window-dprime-minor` and `--window-dprime-signed` emit
     *different* pair sets on the converted (minor-encoded) dataset, with
     `altmajor_divergent` in the signed set but not the minor set.
5. Optional real-data smoke test: runs the production LD reporter on the real
   chr21 imputed roar dataset (index-variant mode) and checks `dprime_signed`
   against an original-ALT oracle exported from the same dataset via
   `convert --to plink`. Skips when the dataset is absent.

A boundary guard asserts no reference pair sits within `1e-3` of any gate
threshold, so the exact set comparisons are robust to sub-tolerance drift.

## Prerequisites

- PLINK 2.0 at `tools/bin/plink2` (bundled), or set `PLINK2=/path/to/plink2`.
- The empiroar CLI at `target/debug/empiroar`
  (`cargo build -p empiroar-cli`; `ld` is a default feature), or set `EMPIROAR_BIN`.
- (Optional, smoke test only) set `ROAR_INPUT` to a chr21 roar dataset.

All are auto-discovered; the tests `skip` (not fail) if a prerequisite is missing.

## Run

```bash
uv run --no-project --with numpy --with pyarrow --with pytest \
  pytest tests/end_to_end_tests/ld_window_dprime_minor/tests -q
```
