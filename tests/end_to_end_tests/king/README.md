# king-oracle

Interoperability check of `empiroar king` against a **released PLINK 2.0
binary** (`--make-king-table counts`) on constructed PLINK1 fixtures.

The default tests count jointly called genotypes directly from the input
matrix and check both tools against those counts. Every expected IID pair
must appear exactly once, with both mixed counts attached to the correct
IID. The harness compares files; it does not read plink-ng source.

## Permitted provenance

- Manichaikul et al., *Bioinformatics* 26(22), 2010 (the KING-robust paper).
- Observed output of a released PLINK 2.0 binary. Reference for the sparse
  regression: `PLINK v2.0.0-b.1.5LM AVX2 Intel (30 Nov 2026)`. Command:

  ```
  plink2 --bfile <prefix> --make-king-table counts cols=+ibs1 --out <out>
  ```

  (`cols=+ibs1` is added so the table includes `HET1_HOM2` / `HET2_HOM1`;
  those columns are omitted from the default `.kin0` column set.)

On that binary's `.kin0` with the `counts` modifier, printed `KINSHIP` matches

```
0.5 - (4*IBS0 + HET1_HOM2 + HET2_HOM1) / (4 * (HETHET + min(HET1_HOM2, HET2_HOM1)))
```

For a zero denominator, `0/0` yields `NaN`; a positive numerator yields
`-inf`. Identical autosomal samples with a heterozygote are `0.5`. Only
autosomes are used (chrX is present in the fixture and ignored). Pedigree in
the `.fam` is ignored; the between-family estimator is used for every pair.

## The fixture

`fixture.py` writes a six-sample, eight-SNP PLINK1 trio (`ident_*`, `mixed_*`,
`hom_*`) with:

- two samples identical on autosomes and different on chrX
- an asymmetric mixed-het pair
- a missing autosome call
- a no-heterozygote pair (denominator zero)
- one chrX SNP

Variant ids are `chr1:POS:A:G` / `chrX:POS:A:G` so
`empiroar convert --ref-from-id` joins them as `genetic_entity_id`.

The second panel has 66 samples. Its end samples take all 16 ordered call
combinations on each of three backgrounds (hom-ref, hom-alt, missing).
All 2,145 pairs are checked unfiltered. At the inclusive `0.25` floor,
three survive: one with mixed counts `(7, 6)` exactly at the floor, one
whose missing/opposite-homozygote sites must not count as IBS0, and one
with kinship `5/12` (printed `0.416667`). Unfiltered NaNs are required;
at a finite floor PLINK b.1.5 also prints NaNs, while empiroar omits them.

The dense regression uses six samples and 8,191, 8,192 or 8,193 autosomal
variants. Three samples are heterozygous at every site: each of their pairs
must have `NSNP = HETHET = number of variants` and kinship `0.5` at a `0.25`
table floor. The expected rows come from the input calls and are checked
against both released PLINK 2 (`--king-table-filter 0.25`, with the count
columns above) and empiroar. Checking counts matters: an overflowing counter
can leave kinship at `0.5` while reporting just one shared heterozygote.

## Coalescent fixture

`coalescent.py` is a fixture generator, not a change to the KING estimator.
msprime (GPLv3) draws a 25000-sample cohort; tskit writes a VCF with its own
writer; plink2 `--vcf --make-bed` makes the BED; both KING implementations
score that BED. Genotypes are not hand-edited after `write_vcf`. The trees
reader (`convert --from trees`) is not used.

```
msprime.sim_ancestry + sim_mutations → .trees
        └→ tskit write_vcf → plink2 --vcf --make-bed → BED
                              ├→ plink2 --bfile --make-king-table counts cols=+ibs1 --king-table-filter 0.0442
                              └→ empiroar convert --from plink → empiroar king --make-king-table --counts --king-table-filter 0.0442
```

Using the BED plink2 wrote keeps one genotype matrix and two KING
implementations. Variant ids are rewritten on the VCF ID column only
(`chr1:POS:REF:ALT`) so `empiroar convert --ref-from-id` joins.

The draw (seed `20260925`): 40 nuclear families (two sampled parents + four
full sibs) plus unrelated remainder, recapitated with a Hudson coalescent
(`Ne=10000`), sequence length 2 Mb, recombination `1e-8`, JC69 mutations at
`2e-8`, `discrete_genome=True`. Sites that would be multiallelic, non-nucleotide,
or round to a colliding / sub-1 bp are dropped; the rest are thinned to 4000
biallelic autosomal SNVs on contig `1`. The BED is cached under the test
`tmp_path` and is not committed.

`generate_bed(out_dir, plink2_bin, spec=None)` without a spec is that draw.
The 25000-sample `slow` test calls it positionally and is unchanged.

### `CoalescentSpec`

A frozen dataclass. Omitted fields use the constants above.

| Field | Default | Role |
|-------|---------|------|
| `n_samples` | `25000` | Individuals, including the family block. |
| `sequence_length` | `2000000` | Contig length passed to msprime. Not hardcoded inside the simulator once a spec is supplied. |
| `target_snvs` | `4000` | Sites kept when the biallelic draw exceeds `max_snvs`. |
| `min_snvs` | `target_snvs // 2` | A short draw fails. Default band is half to twice the target (2000–8000 at the default target). |
| `max_snvs` | `target_snvs * 2` | Upper edge of that band. |
| `n_families` | `40` | Nuclear families (two sampled parents + `sibs_per_family` full sibs). The block must leave an unrelated remainder (`n_families * (2 + sibs_per_family) < n_samples`). |
| `sibs_per_family` | `4` | |
| `seed` | `20260925` | Ancestry, recapitation, mutation, and thinning seeds are `seed` … `seed+3`. |

Sample ids stay zero-padded and unique: `S{i:05d}` when `n_samples <= 99999`
(the 25k test's printed ids), `S{i:07d}` above that (enough for 400k).

Scale-series family recipe, fixed so 25k still has 40 families:

```
n_families = max(4, n_samples // 625)
```

### Calibration

Today's 2 Mb / 25k fixture retains about 22% of pairs at floor `0.0442`.
That fraction is unusable at 400k (the table would be enormous, and unrelated
kinship is not near zero). Do not change the default sequence length: the
existing `slow` test depends on 2 Mb. Before a large `scale` run, calibrate
on 25k and pass that length as `KING_SCALE_LENGTH` so unrelated kinship sits
near zero. The empty default of `KING_SCALE_LENGTH` is the 2 Mb starting
length, not a calibrated one.

A 25k × 4000 SNV draw on this host (plink2 a.7.8 AVX2, floor 0.0442, seed
`20260925`, 40 families) retained:

| sequence length | biallelic before thin | retained pairs | fraction |
| --- | ---: | ---: | ---: |
| 2 Mb | 18,164 | 69,178,417 | 0.221 |
| 20 Mb | 181,678 | 24,007,825 | 0.077 |
| 50 Mb | 452,673 | 15,154,981 | 0.048 |
| 200 Mb | 1,805,285 | 8,938,640 | 0.029 |

Thinned to 4000 sites, kinship variance falls slowly. A series that must keep
output small should use a longer sequence, or the 0.177 floor, and should
delete the `.kin0` after the comparison. `generate_bed` deletes the VCF once
plink2 has written the BED; the trees file is what remains of the draw.

### Disk

Genotypes are only written by `tskit.write_vcf` (the VCF ID column is
rewritten; GT is not). There is no second genotype path. A 400k-sample ×
4k-site VCF is tens of GB of GT text (on the order of 400e3 samples × 4e3
sites × a few bytes of genotype text per call, plus the header). This
machine has about 16 GB free on `/mnt/devdata`. Pytest tmp is often `/tmp`
on `/`; put a 400k run on a volume that has the space (`TMPDIR`, or
`--basetemp`). The `scale` tests are marked and are not part of a default
or CI run.

Comparison is the non-NaN pair set at floor `0.0442`, joined one-to-one
in Polars after orienting mixed-het counts by IID. All five count columns
must match exactly; only printed `.kin0` kinship gets six-significant-digit
rounding tolerance. The fixture must keep
at least one pair and drop at least one. The 25000-sample test is marked
`slow` and is excluded from a default `pytest` run. Its fixture call and
2 Mb / 40-family / 4000-SNV draw are unchanged by the scale series.

msprime is not in `uv.lock` or this package's dependencies. If it cannot be
imported, the coalescent test **skips** (and prints why). A skip is not a pass.

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **PLINK 2.0** | Set `$PLINK2` to the reference binary, or use `tests/end_to_end_tests/external_bins/plink2` in the repo, then `PATH`. |
| **empiroar CLI** | `cargo build -p empiroar-cli --bin empiroar`, or set `EMPIROAR_BIN`. Needed only for the empiroar comparison test. |
| **uv** | Runs the harness in an isolated venv. |
| **msprime** (coalescent test only) | GPLv3 fixture generator. Not a package dependency. `uv pip install msprime` in the process that runs the generator. |

Missing plink2 (or empiroar, for the comparison test) **skips**, it does not fail.
Missing msprime **skips** the coalescent test only.
If `empiroar --help` does not yet list `king`, the comparison test skips so this
package can land before the CLI. If `king` is present but the numbers disagree,
that test **fails**.

Intended empiroar invocation (used when the subcommand exists):

```
empiroar king --genetic-data <roar> --output <dir> --make-king-table --counts
```

`--counts` matches PLINK's `counts` modifier.

## Run

```bash
# from this directory
uv run --group dev pytest -v

# override binary locations
PLINK2=/path/to/plink2 EMPIROAR_BIN=/path/to/empiroar uv run --group dev pytest -v

# 25000-sample coalescent comparison (msprime must already be importable)
EMPIROAR_BIN=/path/to/empiroar PLINK2=/usr/local/bin/plink2 uv run pytest -q -m slow tests/test_king_matches_plink2.py
```

Default `pytest` uses `-m 'not slow and not scale'`. The 25k coalescent
comparison stays `-m slow`. The multi-hundred-thousand series is `-m scale`
and is not a CI run. Do not run it without msprime, plink2, and a volume
that can hold the VCF (tens of GB at 400k × 4k sites).

```bash
# sample-size series. Empty KING_SCALE_LENGTH keeps the 2 Mb starting length.
KING_SCALE_N=25000,50000,100000,200000 \
KING_SCALE_SNVS=4000 \
KING_SCALE_LENGTH= \
KING_SCALE_FLOOR=0.0442 \
KING_MEMORY_MIB= \
KING_SCALE_TSV=/path/with/space/king_scale.tsv \
TMPDIR=/path/with/space \
EMPIROAR_BIN=/path/to/empiroar PLINK2=/usr/local/bin/plink2 \
  uv run --no-sync pytest -q -m scale tests/test_king_matches_plink2.py -k series

# 400k at a first-degree floor (limits output; does not change compute)
KING_SCALE_N400=400000 \
KING_SCALE_SNVS=4000 \
KING_SCALE_LENGTH=<calibrated bp> \
KING_SCALE_FLOOR400=0.177 \
TMPDIR=/path/with/space \
EMPIROAR_BIN=/path/to/empiroar PLINK2=/usr/local/bin/plink2 \
  uv run --no-sync pytest -q -m scale tests/test_king_matches_plink2.py -k 400k
```

| Env | Default | Used by |
|-----|---------|---------|
| `KING_SCALE_N` | `25000,50000,100000,200000` | series |
| `KING_SCALE_N400` | `400000` | 400k test |
| `KING_SCALE_SNVS` | `4000` | both |
| `KING_SCALE_LENGTH` | empty = 2 Mb starting length | both; set after a 25k calibration |
| `KING_SCALE_FLOOR` | `0.0442` | series |
| `KING_SCALE_FLOOR400` | `0.177` | 400k test |
| `KING_MEMORY_MIB` | unset | both; passed as `--king-memory-mib` when set |
| `KING_SCALE_TSV` | unset (print only) | both; TSV of `n, n_variants, floor, empiroar_s, plink2_s, empiroar_rss, plink2_rss, retained, stripes` |

Each point generates a fixture with `n_families = max(4, n_samples // 625)`,
runs plink2 and empiroar at the floor, and requires the same non-NaN pair
set as the slow test (`compare_king_tables_polars`). Wall time is always
recorded. Peak RSS is GNU `/usr/bin/time -v` ("Maximum resident set size",
KiB) when that binary exists; if it does not, RSS is blank and the
comparison still runs. `stripes` is parsed from an empiroar stderr line
containing `stripes=`; a missing line is blank, not a failure. The current
The CLI cap is `--king-memory-mib`. The scale
tests pass `KING_MEMORY_MIB` as `--king-memory-mib`, the name this series
uses; set it only on a binary whose `king --help` lists that flag.

`uv run` without `--no-sync` restores the lock and will drop a job-local
msprime install. Install with `uv pip install msprime` and then
`uv run --no-sync pytest ...` if the coalescent test skips on import.

## Layout

```
src/king_oracle/
  fixture.py      synthetic PLINK1 bed/bim/fam with KING edge-case pairs
  coalescent.py   msprime/tskit VCF → plink2 BED (not in uv.lock)
  oracle.py       locate tools, convert to roar, run both KING tables, parse rows
tests/
  test_king_matches_plink2.py  formula sanity + empiroar comparison
```
