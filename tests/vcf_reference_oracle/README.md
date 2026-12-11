# VCF/BCF reference oracle

Temporary workspace harness that validates `empiroar convert --from vcf` and
`empiroar convert --to vcf` against **bcftools** on synthetic data covering the
genotype-decoding decisions ROAR cannot record for itself.

Dependencies of the bcftools harness (`run_oracle.sh`): `bash`, `perl`-free
(pure bash), `jq`, `cargo`, and **bcftools** with its `bgzip`/`tabix`
companions. The bcftools harness needs no Python.

The `--hard-calls dosage` window edges are checked separately against
**plink2** by `dosage_parity.py`, which needs Python 3.11+ (stdlib only, run
with `uv run` or `python3`), `cargo`, and plink2; see
[Dosage parity against plink2](#dosage-parity-against-plink2).

## The one trap

At a multiallelic site the input and the export **do not have the same rows**.
empiroar splits every ALT into its own ROAR row — `bcftools norm -m-any`
semantics — because `ETXRoaringGenotype` is three bitmaps with hom-ref implicit
and the schema carries one `alt` string per row. So the input is always passed
through `bcftools norm -m-any` before either side is read. **Never** compare an
export against un-normalised input: it false-fails a correct export, exactly the
way the PLINK oracle's `--make-bed` warning does.

## Cases

| Fixture | Exercises | Rows | GT-diffable |
|---|---|---:|---|
| `snv` | 4 biallelic SNVs from `GT`, one phased | 4 | yes |
| `indel` | a deletion and an insertion, both already left-aligned | 2 | yes |
| `missing_heavy` | mostly no-calls, including one variant with `AN=0` | 3 | yes |
| `multiallelic` | one 3-ALT site splitting into 3 rows, other ALTs folded to REF | 3 | no |
| `ds_only` | `--hard-calls dosage` at distance 0.5: `DS` exactly on both shared window edges and out of `[0, 2]` | 3 | no |
| `gp_only` | `--hard-calls probability`: `GP` argmax around the `0.9` floor, incl. a flat posterior | 2 | no |
| `half_call` | `./1` → no-call, haploid `1` → `1/1` (the defaults) | 2 | no |
| `ref_mismatch` | one deliberately wrong REF: reported, never dropped | 2 | yes |
| `cohort` | 3-shard glob, one sample set, disjoint chromosomes | 5 | yes |

Reference for every fixture: `ACGT` repeated to 40 bp, so the base at 1-based
position `p` is `"ACGT"[(p - 1) % 4]`. Derive any new variant's REF from that
rule or `--vcf-reference-check` will (correctly) report a mismatch.

**`gt_diffable: false`** means the input's own `GT` column cannot be the oracle
for that fixture, by design — there is no `GT` at all (`ds_only`, `gp_only`), or
the export's spelling differs from the input's by policy (`half_call`,
`multiallelic`). Those fixtures carry a hand-derived `genotypes` array in
`expected.json` instead, which is a *stricter* check than a diff against a
canonicaliser that would have to encode the same rule the implementation does.
`half_call` additionally cannot be AC/AN-compared: bcftools counts the known
allele of `./1`, empiroar makes the whole sample missing.

## Checks per case

1. `metadata.json` variant count
2. `vcf_ingest_report.json` — `rows`, `hard_calls` (the rule and the `FORMAT`
   field it read) and the `--vcf-reference-check` tallies, field by field
   against `expected.json`; `metadata.json` must record the same `hard_calls`.
   A fixture whose header declares `DS` or `GP` names its rule in
   `expected.json`'s `convert_args`
3. `bcftools index` succeeds on the export — **this is what proves the
   `##contig` lines are really there**; the hand-rolled writer this path replaced
   emitted none, so its output could not be indexed at all
4. `bcftools query -l` — sample set and order survive the round trip
5. `bcftools stats` record count
6. `CHROM/POS/REF/ALT` vs `bcftools norm -m-any` on the input
7. per-sample `GT` vs the normalised input (GT-diffable fixtures) or vs
   `expected.json` (the rest)
8. `AC`/`AN` via `bcftools +fill-tags` on both sides (GT-diffable fixtures).
   Reported as SKIPPED, not silently dropped, when the plugin is unavailable

Plus three cases that are not per-fixture:

- **`cohort`** — a 3-shard glob concatenating into one dataset
- **refusals** — a shard with a different sample set, a shard whose span
  overlaps another, and a `DS` header converted with no `--hard-calls`, must
  each be refused *before any part file exists*
- **round trip** — VCF → ROAR → VCF → ROAR on `snv` and `multiallelic`; the
  second dataset's metadata and every exported `GT` must be identical to the
  first's

## What deliberately does not survive

`INFO`, `QUAL`, `FILTER`, dosages, posteriors, and the source VCF `ID`. The id is
rewritten to `chrom:pos:REF:ALT` — not a preference: after a multiallelic split
one VCF line yields N rows that would share one id, so preserving it would break
per-row uniqueness. **rsIDs therefore do not round-trip.**

## Run

```bash
# bcftools on PATH is enough; override if you have several
# export BCFTOOLS=/opt/homebrew/bin/bcftools
# export WORKDIR=/tmp/my-vcf-oracle   # optional fixed workspace

bash tests/vcf_reference_oracle/run_oracle.sh
```

On success the script prints the temp workspace path (`mktemp`) with fixtures,
roar datasets, exported VCFs, and every bcftools intermediate for inspection.

Regenerate fixtures only:

```bash
bash tests/vcf_reference_oracle/generate_fixtures.sh /tmp/fixtures
```

Fixture generation works without htslib — it writes plain `.vcf` and notes that
it skipped the `.vcf.gz`/`.tbi` pair. The oracle driver itself requires htslib.

## Dosage parity against plink2

`dosage_parity.py` compares `--hard-calls dosage --hard-call-max-dosage-distance
0.1` with plink2's own VCF dosage import at `--hard-call-threshold 0.1`. The
bcftools `ds_only` case runs at distance 0.5 and `gp_only` under
`probability`, both against hand-derived genotypes. This check uses a second
implementation instead.

```bash
# plink2 on PATH, or PLINK2=/path/to/plink2; EMPIROAR or --empiroar skips the build
uv run tests/vcf_reference_oracle/dosage_parity.py
python3 tests/vcf_reference_oracle/test_dosage_parity_exit_codes.py
uv run tests/vcf_reference_oracle/probe_gp_half_units.py
```

`--empiroar` (or `$EMPIROAR`) and `PLINK2` must name executable files; any
other value stops the run with a message naming the override.

It writes three single-variant biallelic VCFs and needs no checked-in files:

| Fixture | Samples | empiroar reads | plink2 import | Pinned disagreements |
|---|---:|---|---|---:|
| `ds_only` | 62 | `DS` | `dosage=DS` | 10 |
| `gp_only` | 97 | `GP` (expected dosage) | `dosage=GP` | 16 |
| `gt_ds_gp` | 62 | `DS` | `dosage=DS` | 11 |

Around each window edge (0.1, 0.9, 1.1, 1.9) the samples sit on the edge, a
ten-thousandth and a millionth to either side, on empiroar's f32 bound and one
f32 step to either side of it, between the edge and that bound, on the
neighbouring whole 1/16384ths, and (`DS` only) on the neighbouring half units.
`gp_only` writes each dosage twice: with the mass on het and the nearer
homozygote, and with no het mass, so at 0.9 and 1.1 the most probable genotype
is a homozygote while the nearest whole dosage is het. It adds vectors such as
`0.52,0,0.48` whose argmax and nearest whole dosage differ. `gt_ds_gp` is
`ds_only` with a `GT` and a certain `GP` that call every sample differently
from either tool's `DS` rule, so reading the wrong field fails.

plink2 runs as `--vcf <f> dosage=<DS|GP> --double-id --hard-call-threshold 0.1
--import-dosage-certainty 0 --threads 1 --make-pgen erase-dosage`, then
`--pfile <p> --export A --export-allele <file naming ALT>`. empiroar runs
`convert --from vcf --hard-calls dosage --hard-call-max-dosage-distance 0.1`.
Its calls are read back through `convert --to plink`, using the BGEN oracle's
`roar.py`. The exported `.fam` must list the VCF's samples in the VCF's order,
and the `.bim` must hold exactly the one fixture locus, because the `.bed`
calls are read by position. `vcf_ingest_report.json` and `metadata.json` must
both record `{"rule":"dosage","max_dosage_distance":0.1,"field":<DS|GP>}`.

### The models

Each tool is held to a model of its own rule, sample by sample. A call off its
model fails the run:

- **empiroar.** The closed windows `[0, t]`, `[1 - t, 1 + t]` and `[2 - t, 2]`
  with het tested first, and missing otherwise. The `DS` value, the four bounds
  and the `GP` sum (`GP[i] * i` accumulated in index order) are f32. The
  windows therefore end at `f32(0.1)`, `f32(1 - f32(0.1))` and so on. Each of
  those lies just outside its decimal edge.
- **plink2.** The same windows, in exact arithmetic, on the dosage rounded to
  a whole number of 1/16384ths. A sample whose dosage field is `.` keeps its
  `GT` call.

The tools then have to disagree on exactly the samples where the two models
do. Those samples are pinned per fixture by label, and the observed set must
equal the pinned set. A fixture that loses an edge sample, or trades one
disagreement for another, therefore fails too. A separate coverage check
requires samples on every edge and within half a 1/16384th of it on both
sides. For `gp_only` it also requires 26 samples whose unique most probable
genotype is not the whole genotype nearest their dosage.

### What plink2 was observed to do (v2.0.0-a.7.4)

- **`DS` on a half unit rounds up.** `DS 0.100006103515625` (1638.5/16384) is
  missing and `DS 1.100006103515625` (18022.5/16384) is missing. Half-to-even
  would round both onto the window. Both samples are in `ds_only`, and a
  half-to-even model fails on them.
- **`GP` on a half unit has no rule.** The same dosage rounds differently
  depending on how the probabilities split it. `probe_gp_half_units.py`
  imports 14 half-unit vectors with `dosage=GP`, keeps the dosages, and reads
  the stored 1/16384th count back with `--export vcf vcf-dosage=DS-force`. It
  exits 1 if any direction differs from the expected one:

  | Dosage | Mass on het and the nearer homozygote | No het mass |
  |---|---|---|
  | 0.5/16384 | up | |
  | 3.5/16384 | down | up |
  | 4.5/16384 | up | |
  | 6.5/16384 | down | up |
  | 1638.5/16384 (past 0.1) | down (`0.899993896484375,0.100006103515625,0`) | up (`0.9499969482421875,0,0.0500030517578125`) |
  | 14745.5/16384 (past 0.9) | down | up |
  | 18022.5/16384 (past 1.1) | up | up |
  | 31129.5/16384 (past 1.9) | down | up |

  At 1638.5/16384 the same dosage is stored as 1638 or 1639 depending only on
  the split, so no rounding rule on the dosage describes it. The `GP` fixture
  therefore stays off half units, and the plink2 model refuses a `GP` fixture
  that has one.
- **A missing `DS` falls back to `GT`.** `DS .` with `GT 1/1` is hom-alt
  under `dosage=DS`. empiroar reads one field per run and calls it missing.
  This is one of the 11 `gt_ds_gp` disagreements.

### The disagreements

All the others are dosages within half a 1/16384th past an edge. plink2 rounds
them back onto the window, and empiroar does not:

```text
DS 0.100001                      empiroar missing (f32 0.100001)    plink2 hom-ref (1638/16384)
DS 0.10000000894069671630859375  empiroar missing (f32 step past)   plink2 hom-ref (1638/16384)
DS 0.899993896484375             empiroar missing                   plink2 het     (14745.5 -> 14746/16384)
DS 1.899999                      empiroar missing                   plink2 hom-alt (31130/16384)
```

`ds_only` pins 10 labels. Eight are the samples a millionth past each edge and
one f32 step past each bound (`PAST_THE_EDGE`). The other two are the half
units past 0.9 and 1.9, which round up into the window
(`DS_HALF_UNITS_ROUNDED_ON`). The half units past 0.1 and 1.1 round up away
from the window and agree. `gp_only` pins the eight `PAST_THE_EDGE` labels in
both splits, which makes 16. `gt_ds_gp` pins the `ds_only` set plus
`DS missing`.

### What it cannot see

Het-first only decides a dosage on a shared edge, and shared edges exist only
at distance 0.5. plink2 refuses `--hard-call-threshold 0.5`, so a model that
tests the homozygotes first passes at 0.1. That tie is covered by
`crates/empiroar-core/tests/core/hard_call_rule_test.rs`, where 0.5 and 1.5
are het at distance 0.5.

## Files

| Script | Role |
|---|---|
| `generate_fixtures.sh` | Synthetic VCFs + FASTA + `.fai` + expected JSON |
| `compare_with_bcftools.sh` | Per-fixture bcftools comparison |
| `run_oracle.sh` | End-to-end driver: build, fixtures, all cases |
| `dosage_parity.py` | `--hard-calls dosage` at 0.1 vs. plink2's `dosage=DS`/`dosage=GP` import |
| `test_dosage_parity_exit_codes.py` | Exit codes of `dosage_parity.py` and `probe_gp_half_units.py`: plink2 present, missing, missing with `--allow-missing-tools`, or a non-executable override; an unknown `--fixture` |
| `probe_gp_half_units.py` | Which way plink2 rounds a `GP` dosage on a half 1/16384th, for each split |
