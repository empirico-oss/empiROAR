# Input/Output Formats

[Roar genotypes](#genetic-data-roar-format) · [Phenotypes](#phenotype-data) · [Covariates](#covariate-data) · [GWAS result columns](gwas.md#output-schema)

## ROAR format { #genetic-data-roar-format }

Directory containing chromosome-partitioned parquet files with Roaring bitmap-encoded genotypes:

```
<dataset>/
  metadata.json
  chrom=chr1/
    part-0.parquet
    part-1.parquet
  chrom=chr2/
    ...
```

**Parquet Schema** (per variant row):

| Column | Type | Description |
| ------ | ---- | ----------- |
| `chrom` | string | Chromosome |
| `pos` | uint32 | 1-based position |
| `genetic_entity_id` | string | Genetic-entity identifier. Named `id` on v2 and earlier datasets, still read via fallback. See [Variant identifiers](#variant-identifiers) for how convert builds it |
| `ref` | string | Reference allele |
| `alt` | string | Alternate allele |
| `encoded_allele_is_alt` | bool | Legacy orientation flag; `false` when reference alignment swapped labels |
| `encoded_allele_flip` | bool | Convert-time hom-complement audit on minor-allele-encoded datasets (`minor_allele_encoded=true`); `true` when full-cohort minor is the `ref` label |
| `info` | struct | Extension metadata: nullable `variant_qc`, optional `reference_alignment` on fallback-kept rows |
| `genotypes` | binary | Roaring bitmap-encoded genotype data |

**Storage contract:** `ref`/`alt` strings are convention-based (genome REF/ALT when aligned, else PLINK A1=ALT). The `encoded_homs` bitmap slot holds homozygotes of the encoded allele. When `minor_allele_encoded=true` that is the full-cohort minor homozygote: ALT/ALT if `encoded_allele_flip` is false (the minor allele is the `alt` label), REF/REF if it is true. When `minor_allele_encoded=false`, the slot is parquet ALT only if `encoded_allele_is_alt` is true, and REF/REF if reference alignment swapped the labels. Analyses recover the ALT-coded count from those flags, not from the slot name. GWAS tests stored `alt` by default; MAC/MAF filters use sample-set minor counts from labels, not the storage slot.

The `genotypes` column contains Roaring bitmap-encoded genotype data for efficient storage and SIMD-optimized operations.

**Dataset metadata** (`metadata.json`):

| Field | Description |
| ----- | ----------- |
| `roar_format_version` | On-disk format version (see [compatibility policy](#roar-format-versioning)). Absent on pre-versioning datasets, read as `1` |
| `reference_used` | `true` when convert was run with `--reference`; `false` otherwise |
| `minor_allele_encoded` | `true` when full-cohort minor-allele bitmap encoding was applied |
| `reference_unaligned_variants` | `keep` or `drop` policy applied to reference-unaligned rows (`Mismatch`/`Ambiguous`) during reference-aware convert |
| `sample_ids` | Canonical sample ordering for all bitmap indices |
| `hard_calls` | How the stored hard calls were made: `rule`, its threshold, and the source `field` the rule read. See [How hard calls were made](#how-hard-calls-were-made). Absent when no single rule is known for every partition |

<a id="hard-call-provenance"></a>

#### How hard calls were made { #how-hard-calls-were-made }

##### Hard calls only

empiROAR analyzes hard-call genotypes: each sample at each variant is homozygous reference,
heterozygous, homozygous alternate, or missing.
Imputed genotype probabilities and dosages are hard-called once, at `convert`, by the rule you
choose with `--hard-calls`. They are not copied into the dataset, and the source file is not
modified. A dosage-based association analysis has to be run on the source file, with a tool that
analyses dosages. [Dosage analysis vs hard-call analysis](dosage-vs-hard-calls.md) measures
the effect of hard calling on one simulated imputed cohort.

The rules, their thresholds, which field each format reads, and when a rule is required are
described in the [convert guide](convert.md#hard-calls). The rule a dataset was made by is
recorded in `metadata.json` as [`hard_calls`](#how-hard-calls-were-made).

##### Recorded settings

`hard_calls` is an object that always has `rule` and `field`, plus the one threshold its rule
uses:

| Key | Value |
| --- | ----- |
| `rule` | `file`, `probability`, or `dosage` (see the [rule table](convert.md#the-rules)) |
| `field` | The source field the rule read, as the input names it: `GT`, `DS` or `GP` (`--from vcf`), `probabilities` (`--from bgen`), `hard-call track` (`--from pgen`), `genotypes` (`--from plink`, `--from trees`), or `mixed` |
| `min_probability` | Only under `probability`: the threshold, a number held at six decimals |
| `max_dosage_distance` | Only under `dosage`: the threshold, a number held at six decimals |

Examples for each rule, followed by a dataset merged from different source fields:

```json
{ "rule": "file", "field": "GT" }
```

```json
{ "rule": "probability", "min_probability": 0.9, "field": "probabilities" }
```

```json
{ "rule": "dosage", "max_dosage_distance": 0.1, "field": "DS" }
```

```json
{ "rule": "file", "field": "mixed" }
```

How these settings are preserved when datasets are copied or merged:

- **Derived datasets carry it forward.** `--from roar`, `variant-filter`, and the simulation
  rewrites copy the input's value.
- **Merges compare rule and threshold.** An append, a concurrent commit into a shared prefix, or a
  ROAR `--concat-samples` whose partitions were made by a different rule or threshold is refused,
  naming both. Thresholds are compared at six decimals.
- **A field-only difference records `mixed`.** Partitions made by the same rule and threshold from
  different source fields, such as a cohort read `--from plink` (`genotypes`) and one read
  `--from pgen` (`hard-call track`), merge to `"field": "mixed"`. Only a merge produces `mixed`.
- **Absent means unknown.** The key is absent for output whose writer states no rule (gene
  burden output) and for any merge with data whose rule is unknown. Such a merge warns.
  Appending to a dataset that lacks the key never adds it, because it would then describe
  partitions that were not called under that rule.

Python exposes it as `RoarDatasetSummary.hard_calls`.

### Variant identifiers

`genetic_entity_id` is not always `chrom:pos:ref:alt`, so do not derive allele orientation
from it; read `ref` and `alt`.

| Input | `genetic_entity_id` |
| ----- | ------------------- |
| `--from vcf`, `--from bgen`, `--from pgen`, `--from trees` | `chrom:pos:REF:ALT` |
| `--from plink` with `--reference`, `--ref-from-id`, or `--bim-ref-allele a1\|a2` | `chrom:pos:ref:alt`, rebuilt from the aligned alleles |
| `--from plink` without any of those flags | The `.bim` SNP ID (column 2) when it contains `:`, with its chromosome prefix replaced by the canonical chromosome; otherwise `chrom:pos:A1:A2` in `.bim` column order |

Without an orienting flag, PLINK ingest stores A1 as `alt` and A2 as `ref`, so a synthesized
`chrom:pos:A1:A2` reads as `chrom:pos:alt:ref`. For example, a `.bim` row
`1  rs1  0  100  G  A` becomes `genetic_entity_id = chr1:100:G:A` with `ref = A` and `alt = G`.

### Parquet writer settings

Every ROAR Parquet file that `convert`, `variant-filter` and `experimental sample` write uses the same writer
settings. Storage sizes for a ROAR dataset depend on them.

| Setting | Default | Flag |
| ------- | ------- | ---- |
| Rows per row group | At most 1,000, except `--from trees` (below) | `--rows-per-batch` |
| Row groups per file | At most 10, so at most 10,000 rows per file except `--from trees` | `--batches-per-file` |
| `genotypes` compression | ZSTD level 3 | `--genotype-compression zstd\|snappy\|uncompressed` |
| Compression of every other column | ZSTD level 3 | None |
| Dictionary encoding | On for `chrom`, `ref` and `alt` only; off for every other column | None |
| `pos` encoding | `DELTA_BINARY_PACKED` | None |

Choose the `genotypes` codec with `--genotype-compression`; every other column always uses ZSTD.

| Codec | When to use |
| ----- | ----------- |
| `zstd` (default, level 3) | General default: modest CPU cost, smaller files and less I/O for cloud or network reads. Matches the GWAS and WGR result writers. |
| `snappy` | Faster compression and decompression than ZSTD with a weaker ratio; useful when CPU is the bottleneck but some size reduction is still wanted. |
| `uncompressed` | No compression CPU on write or read; files are larger. Use when storage is cheap or decompression latency matters more than disk space. |

`--from trees` ignores `--rows-per-batch`. Its row-group width is the decode window that
`--trees-memory-ceiling-bytes` allows (2 GiB of batches by default), which is not capped at
1,000 and can be much wider. A file holds up to that width times `--batches-per-file` rows.
The run logs the width as `window width N rows`. Before comparing storage sizes across inputs,
read the row-group counts from the Parquet footers of any trees-derived dataset.

The Parquet footer carries no ROAR key-value metadata. Its only key-value entry is the
`ARROW:schema` entry the Arrow writer adds. Dataset-level metadata lives in `metadata.json`.

#### ROAR format versioning

`roar_format_version` identifies the file format and determines which empiROAR
versions can read it. It is separate from `package_version`, which records the
software release that last wrote the metadata:

- **Backward-compatible reads.** A reader opens any dataset whose
  `roar_format_version` is at or below the version it supports.
- **Not forward-compatible.** Opening a dataset newer than the reader supports
  fails loudly (`incompatible .roar format version`) rather than silently
  misinterpreting minor-allele bitmap semantics. Upgrade empiroar to read it.
- **Uniform within a dataset.** Append requires the existing dataset's version to
  match the writer's version. Overwrite writes the writer's version.

Version map:

| Version | Format changes |
| ------- | -------- |
| `1` (default when absent) | (Legacy) core parquet columns; `encoded_homs` holds ALT homs; `minor_allele_encoded` absent or `false` |
| `2` | Orientation columns (`encoded_allele_is_alt`, `encoded_allele_flip`), optional `info` struct; minor-allele bitmap encoding when `minor_allele_encoded=true` |
| `3` | Genotype identity column renamed `id` → `genetic_entity_id`. Readers accept v2 datasets by falling back to the legacy `id` column when `genetic_entity_id` is absent, so no re-conversion is required |

Per-variant reference-alignment status (`Aligned` / `Swapped` / `NoReference`) is not stored in parquet. When `reference_used` is true, orientation is recoverable from `encoded_allele_is_alt` (`true` = aligned, `false` = swapped). For PLINK input without reference alignment, allele labels are provisional and `encoded_allele_is_alt = true`.

#### How analyses interpret stored alleles { #consumer-orientation-support }

The storage choice does not change which allele a genotype refers to in analysis
or export. empiROAR uses the dataset metadata and per-variant flags to interpret it.

| Analysis or export | How stored alleles are handled |
| --- | --- |
| GWAS / WGR | Genotypes are interpreted relative to the stored ALT allele. |
| PLINK and VCF export | Genotypes are written relative to the output allele labels. |
| Variant QC / filtering | Allele counts account for the storage encoding. |
| LD, pruning, and clumping | Squared correlation, unsigned D′, and MAF are unchanged when allele coding is reversed. |
| Gene burdens | Genotypes are decoded before aggregation. |

#### Sample order

`metadata.json:sample_ids` records the sample order used throughout the dataset.
This order may differ from the original FAM file after layout optimization.

Sample order within `metadata.json:sample_ids` depends on the input and layout options; within a ROAR dataset samples maintain a consistent ordering regardless of these cases:

- **FAM / source order.** What you get when `convert` was run with
  `--optimize-layout=false` or with no layout-optimization inputs (the
  documented no-op fallback). For PLINK ingest this is the FAM column-2
  order. A repeated column 2, and a line whose first field is a comment
  marker (`#` or `//`), are `InvalidData` naming the path and the line. For
  `--from roar` it is the input dataset's `sample_ids` verbatim.
  `--concat-samples` output order is the concatenation of each input's
  `sample_ids` in flag order. With `--concat-outer`, a sample whose cohort
  lacks a site is stored as missing at that site.
- **VCF header order.** For `--from vcf` it is the `#CHROM` line's sample
  order, which every shard of a globbed cohort must declare identically.
- **Ancestry-blocked order.** What you get when `convert --optimize-layout`
  (the default) is given `--sample-set-config` / `--sample-set`. Samples
  are grouped in the declared sample-set order, keeping each cohort together
  for efficient filtering. See
  [`docs/user-guide/convert.md`](convert.md#layout-optimization) for the
  full resolution table.

The ROAR format itself does not change between these cases — only the
order of `metadata.json:sample_ids` differs.

### VCF / BCF

`convert --from vcf` reads VCF and BCF as an input format, and `convert --to vcf` writes them back
out. See [`convert.md`](convert.md#vcf-ingest-from-vcf) for the flags; this section describes the supported files and stored data.

**Accepted containers:** plain VCF, bgzipped VCF (`.vcf.gz`, `.vcf.bgz`), and BCF (`.bcf`,
`.bcf.gz`). The container is determined by sniffing the file's magic bytes, so a misnamed file is
read correctly rather than misparsed. On output, the container is chosen by the `--output`
extension, and an unrecognised extension is refused.

#### What ingest reads

| VCF element        | How it maps to ROAR                                                             |
| ------------------ | ------------------------------------------------------------------------------- |
| `#CHROM` samples   | `metadata.json:sample_ids`, in header order                                      |
| `CHROM`, `POS`     | `chrom` (canonicalized), `pos`                                                  |
| `REF`, `ALT`       | `ref`, `alt`, verbatim -- VCF alleles are authoritative and are never realigned  |
| `FORMAT/GT`, `DS` or `GP` | het / hom-alt / missing bitmaps, from the one field the `--hard-calls` rule reads |
| Multiallelic sites | By default, one row per ALT. With `--hard-calls file`, other ALTs count as REF for that row. Probability and dosage rules differ; see [Multiallelic sites](convert.md#multiallelic-sites-split)     |

A header that declares `FORMAT/DS` or `FORMAT/GP` requires `--hard-calls`; one that declares
neither is read from `GT`. `file` reads `GT`, `probability` reads `GP`, and `dosage` reads `DS`, or
the expected ALT dosage under `GP` when the header declares no `DS`. The field is decided once
from the header and every record is read from it: a record that lacks it is refused before any
write, and so is a cohort whose shards resolve to different fields. See
[What each input reads](convert.md#what-each-input-reads).

#### What ingest drops

| Dropped                  | Why                                                                  |
| ------------------------ | -------------------------------------------------------------------- |
| The VCF `ID` (rsIDs)     | `genetic_entity_id` is always rewritten to `chrom:pos:REF:ALT`; after a multiallelic split one VCF ID would cover several rows, breaking per-row uniqueness |
| `INFO`, `QUAL`, `FILTER` | Not represented in the ROAR schema                                    |
| Phase                    | ROAR stores het/hom-alt/missing bitmaps; `0\|1` and `1/0` are one row   |
| `DS` / `GP` values       | Hard-called at ingest; see [Hard calls only](#hard-calls-only)       |
| Symbolic/structural ALTs | `<DEL>`, `<*>`, breakends are not literal alleles; refused by default   |

The hard-call rule and the field it read are recorded as `hard_calls` in `metadata.json`. How many
ALTs a policy dropped and how many REF alleles disagreed with a reference FASTA are recorded per
run in `vcf_ingest_report.json`, written beside `metadata.json`, together with the same
`hard_calls`. Those counts are not recoverable from the parquet files afterwards.

`metadata.json:reference_used` follows `--reference` exactly as for PLINK ingest, and
`minor_allele_encoded` is set exactly as for PLINK ingest, so it means the same thing whatever the input format was.

#### Round trip

VCF -> ROAR -> VCF is stable in the elements ROAR stores: sample set and order, chromosome,
position, REF, ALT, and genotypes. It is **not** byte-identical to the input, and the differences
are exactly the dropped elements above plus:

- The `ID` column carries `chrom:pos:REF:ALT`, not the source rsID.
- Genotypes are written unphased.
- A multiallelic input site comes back as N biallelic records.
- The header is `##fileformat=VCFv4.2` with `##contig` lines empiROAR generated, plus `##reference`
  when `--reference` was given. `##contig` carries a `length=` only when a `<reference>.fai`
  supplied one.

ROAR -> VCF -> ROAR is stable in schema, sample order, row count, and bitmaps.

### BGEN

`convert --from bgen` reads BGEN as an input format, and `convert --to bgen` writes it back out.
See [`convert.md`](convert.md#bgen-ingest-from-bgen) for the flags; this section describes the supported files and stored data.

**Accepted files:** BGEN v1.1 (layout 1) and v1.2/v1.3 (layout 2), uncompressed, zlib, or zstd,
at any probability bit depth from 1 to 32. The layout and codec come from the header's flags, not
from the filename. `--to bgen` always writes layout 2 with embedded sample identifiers.

#### What ingest reads

| BGEN element        | How it maps to ROAR                                                          |
| ------------------- | ----------------------------------------------------------------------------- |
| Sample identifiers  | `metadata.json:sample_ids`, in file order (see below)                         |
| Chromosome, position | `chrom` (canonicalized), `pos`                                               |
| Allele 0            | `ref` -- BGEN allele 0 is REF, and is never realigned                          |
| Alleles 1..K        | `alt`, one ROAR row per ALT                                                   |
| Probability blocks  | Hard-called into het / hom-alt / missing bitmaps by the `--hard-calls` rule (field `probabilities`) |
| Ploidy byte         | Passed through to the call: a haploid ALT is hom-alt, not het                 |
| Missingness bit     | The sample is missing, whatever its stored probabilities say                  |

**Probabilities become hard calls by the rule you choose** (see [Hard calls only](#hard-calls-only)).
Every BGEN ingest, including `--concat-samples`, requires `--hard-calls probability` or
`--hard-calls dosage`; both read the probability blocks, and `file` is refused because a BGEN stores
no hard calls. How each rule treats multiallelic sites and phased blocks is in
[Hard calls](convert.md#hard-calls). The rule is
recorded as `hard_calls` and included in the index-file fingerprint used to detect changes in conversion settings.

#### Where sample identifiers come from

A BGEN written with `SampleIdentifiers=1` names its own cohort. One written with
`SampleIdentifiers=0`, which is what UK Biobank ships, carries no names, and `--bgen-sample` must
supply an Oxford `.sample` file; the identifier is taken from `ID_2` when the file declares that
column and from `ID_1` otherwise. When both are present they must agree exactly, and a
disagreement is refused rather than resolved, because there is no basis for preferring one.

**With an external `.sample`, the cross-shard sample order is assumed, not verified.** Shards
without embedded identifiers carry nothing to compare against, so only the sample *count* can be
checked, and the run warns. The ingest report records which source was used.

#### What ingest drops

| Dropped                     | Why                                                                |
| --------------------------- | ------------------------------------------------------------------- |
| The variant ID and rsID      | `genetic_entity_id` is always rewritten to `chrom:pos:REF:ALT`; after a multiallelic split one ID would cover several rows |
| Probability values           | Hard-called at ingest; see [Hard calls only](#hard-calls-only)      |
| Phase                        | A phased block's haplotypes are called and counted; ROAR has no phase slot |
| Ploidy above 2 on export     | ROAR records only the call, so every exported sample is written diploid |
| Non-literal alleles          | Symbolic and structural alleles are not base strings; refused by default, skippable with `--bgen-symbolic-allele skip` |

All of it is summarised per run in `bgen_ingest_report.json`, written beside `metadata.json`:
the `hard_calls` rule, the layouts and codecs seen, phased versus unphased row counts, the four
call-class totals, how many no-calls the *source* declared versus how many the rule declined to
call, and the multiallelic split counts. Apart from `hard_calls`, which `metadata.json` also
records, none of it is recoverable from the parquet afterwards.

`minor_allele_encoded` is set exactly as for PLINK and VCF ingest. `--reference` is *not* consulted:
BGEN allele 0 is REF by definition, exactly as VCF REF/ALT are.

#### Round trip

BGEN -> ROAR -> BGEN is stable in the elements ROAR stores: sample set and order, chromosome,
position, REF, ALT, and the four call classes. It is **not** byte-identical, and the differences
are the dropped elements above plus:

- **Exported probabilities represent the hard calls.** A called genotype has probability 1.0,
  and the other genotypes have probability 0.0. Re-exporting an imputed BGEN through ROAR does not recover
  its probabilities; they stay in the source file (see [Hard calls only](#hard-calls-only)).
- Every sample is written diploid and unphased.
- A multiallelic input site comes back as N biallelic records.
- The variant ID and rsID columns both carry `chrom:pos:REF:ALT`.

ROAR -> BGEN -> ROAR is stable in schema, sample order, row count, and bitmaps.

### PGEN (PLINK 2)

`convert --from pgen` reads a PLINK 2 fileset, and `convert --to pgen` writes one back out.

**A fileset contains three files:** `X.pgen` stores genotypes, `X.pvar` describes variants,
and `X.psam` describes samples. Import and export use the **prefix** `X`, rather than an
individual filename. An output path ending in `.pgen` is rejected; use the prefix instead.

**Accepted files:** storage modes `0x01` (a PLINK 1 variant-major `.bed` body behind a PGEN magic
number), `0x02` (fixed-width), `0x10` and `0x11` (the usual variable-width modes, which is what
`plink2 --make-pgen` writes). Within those, every main-track encoding for biallelic hard calls:
uncompressed, one-bit, difflist, LD-compressed, and inverted LD-compressed. **Written files** are
always mode `0x10`, using the same set of encodings.

Companions may be plain text `.pvar`/`.psam`, or a headerless PLINK 1 `.bim`/`.fam`, which the
specification defines as valid PVAR and PSAM. **Zstandard-compressed `.pvar.zst` is refused**: it
cannot be read at an offset, so it would have to be decompressed whole, which is the memory
behaviour this reader exists to avoid. Re-export it plain with `plink2 --make-just-pvar`.

| PGEN element                | How it maps to ROAR                                                       |
| --------------------------- | ------------------------------------------------------------------------- |
| Main data track             | The three bitmaps: het, hom-ALT, missing; hom-REF is implicit (field `hard-call track`) |
| Dosage track (record-type bits 5-7) | Skipped in storage modes `0x10`/`0x11`, which then require `--hard-calls file` (see below) |
| `.pvar` `#CHROM`, `POS`     | `chrom` (canonicalised), `pos`                                             |
| `.pvar` `REF`, `ALT`        | `ref`, `alt` -- taken as given and never realigned                         |
| `.pvar` `ID`                | **Not carried.** The row id is rebuilt as `chrom:pos:REF:ALT`              |
| `.psam` `IID`               | `metadata.json:sample_ids`, in file order                                  |
| `.psam` `FID`, `SID`, `SEX` | Not carried; ROAR identifies a sample by IID, as the PLINK 1 path does     |
| Everything below            | Refused rather than approximated                                           |

#### Dosage tracks

A record's dosage track follows its hard-call track, and empiROAR reads only the hard-call track
(see [Hard calls only](#hard-calls-only)). A variable-width fileset (storage modes `0x10`/`0x11`)
in which any record carries a dosage track therefore requires `--hard-calls file`: the hard-call
track is read and the dosage bytes are skipped by record length. Without it, or with `--hard-calls probability` or `dosage`, the run is
refused before any write, and the refusal gives the remedy: to call genotypes from the dosages
with a threshold of your choosing, re-call them and drop the dosage track first, then convert the
result, which then needs no `--hard-calls`:

```bash
plink2 --pfile <in> --hard-call-threshold <t> --make-pgen erase-dosage --out <out>
```

The fixed-width dosage modes `0x03`/`0x04` stay refused whatever `--hard-calls` says (see the
table below). A fileset without dosage tracks holds only hard calls and needs no flag. Both kinds
of accepted fileset record `{"rule": "file", "field": "hard-call track"}`.

#### What PGEN ingest refuses

ROAR stores three bitmaps per variant and one ALT per row. A fileset carrying phase or a third
allele is **refused with the `plink2` re-export that removes it**, rather than silently
approximated.

| Refused                                | Why                                    | Re-export with                                     |
| -------------------------------------- | -------------------------------------- | -------------------------------------------------- |
| Fixed-width dosage modes `0x03`/`0x04` | Every record carries a dosage track, and these modes are not read | `--make-pgen erase-dosage erase-phase` |
| Hard-call phase (bit 4)                | No phase slot                          | `--make-pgen erase-phase`                           |
| Multiallelic hard calls (bit 3, or header allele counts) | One ALT per row      | `--make-pgen multiallelics=-`                       |
| Mixed provisional REF                  | ROAR records one coding decision per dataset | `--make-pgen` after `--ref-allele` or `--real-ref-alleles` |
| A separate `.pgi` index (modes `0x20`/`0x21`) | The index is not read from a sibling | `--make-pgen`                                |

#### PGEN uses its built-in index { #there-is-no-sidecar }

Unlike VCF and BGEN, a PGEN ingest writes no `.roaridx`. The PGEN header already carries the byte
offset of every 65,536-variant block plus the type and length of every record, so the index is
read rather than built -- there is no scan pass and nothing to invalidate.

#### Round trip

PGEN -> ROAR -> PGEN is stable in the elements ROAR stores: sample set and order, chromosome,
position, REF/ALT, and every call including the missing ones.

What does not survive:

- Dosage tracks, which ingest skips, and phase, which it refuses. An export writes hard calls only.
- The `.pvar` `ID` column, the `FID`/`SID`/`SEX` columns, `QUAL`, `FILTER`, `INFO`, and `CM`.
- The exact record encodings. Which encoding a variant had on the way in is not recorded, so the
  export re-derives one from the calls.

### Tree sequences (msprime/tskit)

`convert --from trees` reads an msprime/tskit `.trees` file as an ordinary genotype source.
There is no `--to trees`. See [`convert.md`](convert.md#tree-sequence-ingest-from-trees) for
the flags; this section describes the supported files and stored data.

**Authoring is not ingest.** empiROAR never imports msprime. You write the `.trees` file
yourself -- typically `msprime.sim_ancestry` then `msprime.sim_mutations` with a nucleotide model
such as JC69 -- then pass the path. `empiroar.simulation.simulate_cohort_to_roar` is the
orchestrator: one plan, optional synthetic FASTA, ingest, optional missingness mask.

| Tree-sequence element | How it maps to ROAR |
| --------------------- | ------------------- |
| Individuals / sample nodes | `metadata.json:sample_ids`, diploid, two haplotypes per individual |
| Site position | `pos` = `round(site.position)`, with an order-dependent collision bump |
| Ancestral / derived states | `ref` / `alt`; default `require-nucleotide` refuses non-ACGT. Nested mutations last-write-wins; reversions are dropped |
| Mutation carriers | het / hom-alt bitmaps via a per-mutation sample-list walk; never `ts.genotype_matrix()` |
| Isolated samples (no ancestry on that tree) | Missing. Either haplotype isolated makes the individual missing |
| Chromosome layout | `ChromSpec` / `--trees-chroms`: the ARG's one coordinate space sliced into named chromosomes with local positions |

Hom-ref is implicit, as for every other ingest. A site with no derived carriers is not a row.

**What ingest refuses or does not carry**

| Dropped / refused | Why |
| ----------------- | --- |
| Remote paths | Local file only; a tree sequence is one cohort in one file |
| `--rows-per-batch` as the window | Decode width comes from `BatchBudget` / `--trees-memory-ceiling-bytes` |
| Row-dropping QC filters | Plan ordinals count unfiltered rows; convert first, then `variant-filter` |
| Phenotypes, relatedness, GRCh38 | Not supplied by genotype conversion; phenotype data and reference-genome coordinates require separate preparation |

## Genotype table (TSV)

`convert --to tsv` writes a long-format genotype table. It is an **output-only inspection view**,
not an interchange format: there is no `--from tsv`, nothing reads it back into a dataset, and it
is deliberately bounded to fewer than 20 variants because it emits one row per (variant, sample).
See [`convert.md`](convert.md#exporting-a-genotype-table-to-tsv) for the flags.

**Container:** UTF-8 text, LF line endings, tab-separated, no quoting layer. Local paths only.
The first line is always the header below.

| Column              | Value                                                                    |
| ------------------- | ------------------------------------------------------------------------ |
| `genomic_entity_id` | The variant id as stored -- `chrom:pos:REF:ALT`, the `genetic_entity_id` column |
| `sample_id`         | A `metadata.json:sample_ids` entry, after `--filter-samples` / `--exclude-samples` |
| `gt`                | `0/0`, `0/1`, `1/1`, or `./.`                                            |

The header says `genomic_entity_id` while the parquet column is `genetic_entity_id`. The values
are identical; only the header spelling differs, so a join against a ROAR dataset or a GWAS result
keys on the same strings under a different column name.

**Output order:** variants by chromosome then position, samples within each
variant in dataset order (never the include file's order). The same command twice produces
byte-identical output.

**What it does not carry.** Everything except the three columns: no REF/ALT, no position column,
no phase (ROAR has none), no dosage or posterior (hard-called at ingest), and no allele counts.
Genotypes are reported relative to ALT, regardless of how the alleles are encoded
in the ROAR dataset. Because there is no reader, there is no
round trip: recover a dataset from its source, not from this file.

## Phenotype Data

Wide table, one row per sample. The sample-id column is named by `--sample-id-column` (default `person_id`; GWAS tables often use `eid`). Every other column is a phenotype, and the column name is the phenotype id.

| Column          | Description                                                    |
| --------------- | -------------------------------------------------------------- |
| `person_id`     | Sample ID (configurable via `--sample-id-column`)              |
| `<phenotype_1>` | Phenotype values (0/1, 1/2, or 0/1/2 for binary; float for quantitative) |
| `<phenotype_2>` | ...                                                            |

A header is required. `--phenotype-data`, and the pheno-assoc `--predictor-data` / `--response-data` flags, accept:

- a Parquet file or directory on a local path
- one local `.csv` (comma), `.tsv` (tab), `.txt`, or extensionless delimited file

A directory is always a parquet input. A remote `.csv`, `.tsv`, or `.txt` is rejected. Detection for `.txt` and extensionless paths uses the first non-empty line: tab wins over comma, and an extensionless line that contains both is an error. A delimited file whose columns are exactly `FieldName` and `CASE_CONTROL` is rejected; long format stays parquet-only. A wide file that merely contains a column named `FieldName` is loaded.

Missing cells are null. In a delimited file that means an empty field, or one of `NA`, `NaN`, `nan`, `N/A`, `n/a`, `NULL`, `null`, `None`, `none`, `.`. The sample-id column is read as text, so a zero-padded id such as `0001` is not rewritten as `1`. Duplicate sample ids in a delimited phenotype file are an error.

### Covariate Data

Wide table with a sample-id column and one column per covariate. `--covariate-data` accepts the same containers as phenotype data. Each sample ID must occur only once across all files under the path, for both Parquet and delimited covariate tables.

| Column            | Description           |
| ----------------- | --------------------- |
| `person_id`       | Sample ID (configurable via `--sample-id-column`) |
| `PC1`, `PC2`, ... | Principal components  |
| `Sex`, `Age`, ... | Additional covariates |

When `--covariates` is omitted, every column except the sample-id column and the id aliases (`eid`, `person_id`, `FID`, `IID`, `master_index`, `master_idx`, `sample_id`, `id`, `index`) enters the model. A non-numeric column is an error; pass `--covariates` to select the numeric columns and leave it out. A name in `--covariates` that is absent from the file, or that is a sample-id alias, is an error. The resolved column list is logged and recorded in the run metadata.

A covariate file that also holds other numeric columns, such as `BMI`, adjusts for those columns unless `--covariates` names the intended set.

## Sample Lists { #sample-files }

Sample files (for `--sample-list`, `--include-samples`, `--exclude-samples`, and
`--sample-set <ID>=<FILE>`, for example) support:

- **Plain format**: One sample ID per line
- **FAM format**: Uses second column (individual ID)
- Lines starting with `#` are treated as comments
- Inline comments (text after `#`) are stripped
- Empty lines and leading/trailing whitespace are ignored

```
sample_001
sample_002
sample_003  # inline comment is stripped
# This entire line is a comment
```

### Sample Set Configuration (JSONL)

For multi-ancestry analysis, you can provide a JSONL file with one JSON object per line, or use the CLI option:

```json
{"sample_set_id": "pop1", "sample_set_ids": "pop1.fam", "loco_offsets_root": "/data/loco/"}
{"sample_set_id": "pop2", "sample_set_ids": "pop2.fam", "loco_offsets_root": "/data/loco/"}
```

| Field               | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `sample_set_id`     | Unique identifier for the sample set (e.g., ancestry code) |
| `sample_set_ids`    | Path to FAM file or plain text file with sample IDs        |
| `loco_offsets_root` | Optional path to LOCO offsets root directory               |
| `variant_qc`        | Optional object of per-set variant filters: `min_mac`, `max_mac`, `min_maf`, `max_maf`, `max_missing`, `variant_list`. An unknown key inside it is an error. See [Variant QC filters](gwas.md#variant-qc-filters) |

Comments starting with `#` or `//` are ignored.

**Precedence with CLI Options**:

- CLI `--sample-set <ID>=<FILE>` overrides JSONL entries with the same `sample_set_id`
- LOCO offset resolution order: CLI `--loco-root-override` > JSONL `loco_offsets_root` > CLI `--loco-root`

### Sample sets and cohorts { #sample-sets }

A **sample set** is a named subset of the samples in a dataset, such as one
ancestry group or one study cohort. Commands that accept sample sets analyze
each set separately and label every output with its `sample_set_id`. In
results and metadata, "cohort" means the same thing: `meta` pools results
across `sample_set_id` values.

Name each set on the command line with a sample file:

```bash
--sample-set EUR=cohorts/eur.txt --sample-set AFR=cohorts/afr.txt
```

or list them in a JSONL file passed with `--sample-set-config`, one set per
line, using the fields in the table above. When both are given, a
`--sample-set` entry replaces the JSONL row with the same ID and keeps that
row's other fields.

In Python, the same settings are config fields (`sample_set`,
`sample_set_config`). `sample_set` is a `dict` from set id to file path.

With no sample sets configured, a command analyzes every eligible sample as one
implicit set labeled `all_samples`. `wgr` and the single-set commands (`grm`,
`king`, `pca`, `pheno-assoc`) let you change that label with
`--sample-set-id`; it names the output and changes nothing else.

A sample set does not add samples. For each set, the analyzed samples are the
set's IDs intersected with the samples the run can use: those in the genotype
data, with phenotype and covariate values, and inside any sample filter.
Sample IDs in a set file that are absent from the dataset are dropped, and the
log reports how many.

`gwas` reads each block of variants once and tests every sample set against
it, so adding a set does not add another pass over the genotypes. A set whose
intersection is empty produces no rows; the run records an
`empty_ancestry_intersection` failure for that set and continues with the
other sets. `wgr` fits one cohort at a time over the same opened dataset; each
cohort gets its own folds, model, and offset partition.

Variant filters such as `--min-mac`, `--min-maf`, and `--max-missing` are
evaluated inside each set, so a variant can be kept in one set and dropped in
another. Per-set values use the `-override` flags (for example
`--min-mac-override AFR=10`) or the `variant_qc` field of a JSONL row. See
[gwas: Variant QC Filters](gwas.md#variant-qc-filters) and
[wgr: Per-cohort variant filters](wgr.md#per-cohort-variant-filters).

#### Sample filters are not sample sets { #sample-filters-are-not-sample-sets }

`--include-samples`, `--exclude-samples`, `--filter-samples`, and
`--sample-list` restrict which samples a run uses. They do not create a named
set or a separate output partition.

| Command | Sample sets | Sample filter |
| --- | --- | --- |
| [`wgr`](wgr.md) | `--sample-set`, `--sample-set-config` | — |
| [`gwas`](gwas.md) | `--sample-set`, `--sample-set-config` | — |
| [`meta`](meta.md) | `--cohorts` pools existing results by `sample_set_id` | — |
| [`variant-qc`](variant-qc.md) | `--sample-set`, `--sample-set-config`, `--all-samples` | — |
| [`sample-qc`](sample-qc.md) | `--sample-set`, `--all-samples` | — |
| [`ld-prune`, `ld-clump`](ld.md) | `--sample-set`, `--sample-set-config` | `--include-samples` is the single-set shorthand |
| [`ld`](ld.md) | — | `--include-samples` |
| [`convert`](convert.md) | `--sample-set`, `--sample-set-config` | `--filter-samples`, `--exclude-samples` |
| [`variant-filter`](variant-filter.md) | — | `--include-samples`, `--exclude-samples` |
| [`grm`](grm.md), [`king`](king.md), [`pca`](pca.md) | `--sample-set-id` only | `--sample-list` |
| [`pheno-assoc`](pheno-assoc.md) | `--sample-set-id` only | — |

The usual multi-cohort pipeline fits null models per cohort, runs association
per cohort, then pools:

1. `wgr --sample-set EUR=... --sample-set AFR=...` writes LOCO offsets under
   `sample_set_id=EUR/` and `sample_set_id=AFR/`.
2. `gwas` with the same sample sets reads each cohort's offsets and writes
   results partitioned by `sample_set_id`. Adding `--meta-output-dir` also
   writes a meta-analysis in the same run.
3. `meta --cohorts EUR,AFR` pools the GWAS results afterwards.

`--sample-set-id` only names the implicit full cohort; it does not select a
sample file, so use `--sample-set` to select ancestries.

## Variant Lists { #variant-list-files }

Variant list files (for `--variant-list`) use the same format as sample files: one variant ID per line, matching the `genetic_entity_id` column (legacy `id` on v2 datasets) in the ROAR dataset. Comments and whitespace rules are identical.

```
chr1:12345:A:G
chr2:67890:C:T  # trailing comment is stripped
# This is a comment
```
