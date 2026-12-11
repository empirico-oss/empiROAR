# `convert`: genotypes to and from ROAR

Convert PLINK, VCF/BCF, BGEN, PGEN, or tree-sequence genotypes into a ROAR
Parquet dataset, re-layout or merge existing ROAR datasets, and export a ROAR
dataset back to PLINK, VCF/BCF, BGEN, PGEN, or a small genotype table.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | PLINK `.bed`/`.bim`/`.fam` (one set or a glob) · VCF/BCF shards · BGEN shards · PGEN filesets · msprime/tskit `.trees` · an existing ROAR dataset |
    | **Outputs** | ROAR dataset (`chrom=` partitioned Parquet + `metadata.json`, plus an ingest report for VCF/BGEN/PGEN) · *or* an export file (PLINK, VCF/BCF, BGEN, PGEN, TSV) · run log. No run metadata file. |
    | **Comes before** | [`variant-filter`](variant-filter.md) · [`variant-qc`](variant-qc.md) · [`king`](king.md) · [`wgr`](wgr.md) · [`gwas`](gwas.md) |
    | **Comes after** | Nothing: `convert` is the first step of a pipeline |
    | **Python** | `empiroar.core.ConvertConfig` → `empiroar.results.RoarDataset` (ROAR output only) |

## Quick start

=== "CLI"

    ```bash
    empiroar convert --bed data.bed --bim data.bim --fam data.fam --output data_roar
    ```

=== "Python"

    ```python
    from empiroar.core import ConvertConfig
    from empiroar.results import RoarDataset

    handle = ConvertConfig(
        "data_roar",
        bed="data.bed",
        bim="data.bim",
        fam="data.fam",
    ).run()
    dataset = RoarDataset.from_run(handle)
    ```

This writes one `chrom=` directory of Parquet part files per chromosome, plus
`metadata.json`, under `data_roar/`. See [Outputs](#outputs) for the layout and
[Working with results](#working-with-results) to read it back.

## Common tasks

### Convert a PLINK set split by chromosome

=== "CLI"

    ```bash
    empiroar convert --bed-glob 'data/chr*.bed' --output full_dataset
    ```

=== "Python"

    ```python
    ConvertConfig("full_dataset", bed_glob="data/chr*.bed").run()
    ```

Each `.bed` in the glob needs its `.bim` and `.fam` beside it.

### Filter variants while converting

=== "CLI"

    ```bash
    empiroar convert --bed-glob 'data/chr*.bed' --output qc_dataset \
        --min-mac 5 --min-maf 0.01 --max-missing 0.05 --min-hwe 1e-6
    ```

=== "Python"

    ```python
    ConvertConfig(
        "qc_dataset",
        bed_glob="data/chr*.bed",
        min_mac=5,
        min_maf=0.01,
        max_missing=0.05,
        min_hwe=1e-6,
    ).run()
    ```

Use any subset of the thresholds, for example `--min-mac 10 --max-missing 0.05`.
They apply to `--from plink` (and the `--to plink` export) only; filter an existing
ROAR dataset with [`variant-filter`](variant-filter.md). See
[Variant Filtering Options](#variant-filtering-options).

### Read PLINK from and write to Google Cloud Storage

=== "CLI"

    ```bash
    empiroar convert \
      --bed gs://my-bucket/plink/chr1.bed \
      --bim gs://my-bucket/plink/chr1.bim \
      --fam gs://my-bucket/plink/chr1.fam \
      --output gs://my-bucket/roar/chr1 \
      --working-dir /tmp/empiroar/convert
    ```

=== "Python"

    ```python
    ConvertConfig(
        "gs://my-bucket/roar/chr1",
        bed="gs://my-bucket/plink/chr1.bed",
        bim="gs://my-bucket/plink/chr1.bim",
        fam="gs://my-bucket/plink/chr1.fam",
        working_dir="/tmp/empiroar/convert",
    ).run()
    ```

`gs://` PLINK files are staged under `--working-dir` first. A glob works the
same way: `--bed-glob 'gs://my-bucket/plink/chr*.bed' --output gs://my-bucket/roar/full_dataset`.
See `--working-dir` in [Options](#options) for the local staging directory.

### Convert a VCF or BCF file of hard calls

=== "CLI"

    ```bash
    # Single VCF/BCF shard of hard calls (its header declares no FORMAT/DS or FORMAT/GP)
    empiroar convert --from vcf --vcf data/cohort.vcf.gz --output cohort_roar
    ```

=== "Python"

    ```python
    ConvertConfig("cohort_roar", vcf="data/cohort.vcf.gz", **{"from": "vcf"}).run()
    ```

`from` is a Python keyword, so `--from` is passed as `**{"from": ...}`. A VCF
whose header declares `FORMAT/DS` or `FORMAT/GP` also needs `--hard-calls`; see
[Hard calls](#hard-calls) and [What each input reads](#what-each-input-reads).

### Convert a sharded imputed VCF cohort from object storage

Roar stores hard calls. Conversion does not retain the original dosages or genotype probabilities, so keep the source files for dosage-based analyses. Choose the [hard-call rule](#the-rules) before converting.

=== "CLI"

    ```bash
    empiroar convert --from vcf --vcf-glob 's3://bucket/cohort/chr*.vcf.gz' \
      --hard-calls dosage \
      --output s3://bucket/roar/cohort
    ```

=== "Python"

    ```python
    ConvertConfig(
        "s3://bucket/roar/cohort",
        vcf_glob="s3://bucket/cohort/chr*.vcf.gz",
        hard_calls="dosage",
        **{"from": "vcf"},
    ).run()
    ```

The shards must have identical samples in the same order and nonoverlapping variant positions.
See [Remote shards](#remote-shards).

### Convert a BGEN file

=== "CLI"

    ```bash
    # A BGEN always needs --hard-calls.
    empiroar convert --from bgen --bgen data/cohort.bgen --hard-calls probability --output cohort_roar
    ```

=== "Python"

    ```python
    ConvertConfig(
        "cohort_roar",
        bgen="data/cohort.bgen",
        hard_calls="probability",
        **{"from": "bgen"},
    ).run()
    ```

A BGEN stores probabilities, so every BGEN ingest names a `--hard-calls` rule. See
[Probabilities become hard calls](#probabilities-become-hard-calls). A BGEN that embeds no sample
identifiers, such as UK Biobank's, also needs `--bgen-sample cohort.sample`, an Oxford `.sample`
file; see [Where sample identifiers come from](formats.md#where-sample-identifiers-come-from).

### Convert a PLINK 2 fileset

=== "CLI"

    ```bash
    empiroar convert --from pgen --pgen cohort.pgen --output cohort_roar
    ```

=== "Python"

    ```python
    ConvertConfig("cohort_roar", pgen="cohort.pgen", **{"from": "pgen"}).run()
    ```

The `.pvar` and `.psam` are found from the `.pgen` stem. See
[PGEN ingest](#pgen-ingest-from-pgen).

### Convert a tree sequence

See [Tree-sequence support](../getting-started/standard-install.md#tree-sequence-support)
for installation.

=== "CLI"

    ```bash
    empiroar convert --from trees --trees chr21.trees --output chr21.roar --trees-chroms chr21
    ```

=== "Python"

    ```python
    from empiroar.simulation import SingleChrom, TreesToRoarConfig, trees_to_roar

    trees_to_roar(
        TreesToRoarConfig("chr21.trees", "chr21.roar", chroms=SingleChrom("chr21"))
    )
    ```

See [Tree-sequence ingest](#tree-sequence-ingest-from-trees).

### Merge cohorts on the sample axis

=== "CLI"

    ```bash
    empiroar convert --from roar --to roar \
      --input cohort_a.roar \
      --concat-samples cohort_b.roar \
      --concat-samples cohort_c.roar \
      --output merged.roar
    ```

=== "Python"

    ```python
    ConvertConfig(
        "merged.roar",
        input="cohort_a.roar",
        concat_samples=["cohort_b.roar", "cohort_c.roar"],
        to="roar",
        **{"from": "roar"},
    ).run()
    ```

Sample IDs must be disjoint. Add `--concat-outer` to keep sites missing from
some cohorts. See [Concatenating samples](#concatenating-samples-concat-samples).

### Group samples by ancestry for faster cohort filters

=== "CLI"

    ```bash
    # Full layout optimization on a PLINK ingest, blocked by ancestry, ordered
    # within block by a Hilbert curve over PC1..PC4.
    empiroar convert \
      --bed-glob 'plink/chr*.bed' \
      --output data/roar \
      --sample-set-config ancestries.jsonl \
      --covariate-data covariates.parquet
    ```

=== "Python"

    ```python
    ConvertConfig(
        "data/roar",
        bed_glob="plink/chr*.bed",
        sample_set_config="ancestries.jsonl",
        covariate_data="covariates.parquet",
    ).run()
    ```

### Re-optimizing a ROAR dataset layout
To re-layout an existing Roar dataset, pass `--from roar --input data/roar_unoptimized` instead of the PLINK flags.
See [Layout Optimization](#layout-optimization).

### Keep the input sample order

=== "CLI"

    ```bash
    # Reproducible cross-tool comparison: explicitly disable optimization to
    # preserve FAM order.
    empiroar convert \
      --bed data.bed --bim data.bim --fam data.fam \
      --output data_roar \
      --optimize-layout=false
    ```

=== "Python"

    ```python
    ConvertConfig(
        "data_roar",
        bed="data.bed",
        bim="data.bim",
        fam="data.fam",
        optimize_layout=False,
    ).run()
    ```

See [Preserving input sample order](#preserving-input-sample-order).

### Split a conversion across processes by chromosome

=== "CLI"

    ```bash
    empiroar convert --bed-glob 'gs://my-bucket/plink/chr*.bed' \
      --output gs://my-bucket/roar/full_dataset --chromosomes chr1,chr2,chr3 \
      --write-mode append-skip-existing
    ```

=== "Python"

    ```python
    ConvertConfig(
        "gs://my-bucket/roar/full_dataset",
        bed_glob="gs://my-bucket/plink/chr*.bed",
        chromosomes=["chr1", "chr2", "chr3"],
        write_mode="append-skip-existing",
    ).run()
    ```

Run one process per disjoint chromosome subset against the same `--output`.

### Export a ROAR dataset to VCF

=== "CLI"

    ```bash
    empiroar convert --to vcf --input cohort_roar --output cohort.vcf.gz
    ```

=== "Python"

    ```python
    ConvertConfig("cohort.vcf.gz", input="cohort_roar", to="vcf").run()
    ```

The output extension selects VCF, bgzipped VCF, or BCF. See
[Exporting to VCF/BCF](#exporting-to-vcfbcf-to-vcf).

### Export a ROAR dataset to BGEN

=== "CLI"

    ```bash
    empiroar convert --to bgen --input cohort_roar --output cohort.bgen
    ```

=== "Python"

    ```python
    ConvertConfig("cohort.bgen", input="cohort_roar", to="bgen").run()
    ```

See [Exporting to BGEN](#exporting-to-bgen-to-bgen).

### Export a ROAR dataset to a PLINK 2 fileset

=== "CLI"

    ```bash
    # ROAR -> PLINK 2 fileset. --output names the prefix: cohort.pgen/.pvar/.psam.
    empiroar convert --to pgen --input cohort_roar --output cohort
    ```

=== "Python"

    ```python
    ConvertConfig("cohort", input="cohort_roar", to="pgen").run()
    ```

See [Exporting to PGEN](#exporting-to-pgen-to-pgen).

### See who carries a handful of sites

=== "CLI"

    ```bash
    empiroar convert --to tsv --input cohort_roar \
      --variant-list sites.txt \
      --output carriers.tsv
    ```

=== "Python"

    ```python
    ConvertConfig(
        "carriers.tsv",
        input="cohort_roar",
        to="tsv",
        variant_list="sites.txt",
    ).run()
    ```

The list must name fewer than 20 variants. See
[Exporting a genotype table](#exporting-a-genotype-table-to-tsv).

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| PLINK 1 set | `--bed`, `--bim`, `--fam` / `bed`, `bim`, `fam` | One `.bed`/`.bim`/`.fam` triplet.  | Genotypes, variant information, and sample information to convert from PLINK 1. |
| PLINK 1 sets | `--bed-glob` / `bed_glob` | Glob over `.bed` files, each with its `.bim` and `.fam`.  | Multiple PLINK 1 filesets to convert in one run. |
| VCF/BCF | `--vcf`, `--vcf-glob` / `vcf`, `vcf_glob` | Plain VCF, `.vcf.gz` / `.vcf.bgz`, or BCF.  | Variant records and sample genotypes to convert. |
| BGEN | `--bgen`, `--bgen-glob` / `bgen`, `bgen_glob` | Layout 1 or 2; optional Oxford `.sample` via `--bgen-sample`.  | Genotype probabilities to convert to hard calls, with sample identifiers. |
| PGEN | `--pgen`, `--pgen-glob` / `pgen`, `pgen_glob` | `.pgen` with `.pvar` and `.psam`.  | PLINK 2 genotypes and their variant and sample information. |
| Tree sequence | `--trees` / `trees` | Local msprime/tskit `.trees` file. Local files only; `gs://` and `s3://` are not supported. | Tree-sequence variants and sample genotypes to convert. |
| ROAR dataset | `-i, --input` / `input` | ROAR dataset, for `--from roar` and every `--to` export.  | Existing genotypes to reorganize or export to another format. |
| More cohorts | `--concat-samples` / `concat_samples` | ROAR datasets, or BGEN files.  | Additional cohorts to merge along the sample axis. |
| Reference genome | `--reference` / `reference` | FASTA. Local files only; `gs://` and `s3://` are not supported. | Genome sequence used to check and align variant alleles. |
| Sample sets, covariates | `--sample-set-config`, `--sample-set`, `--covariate-data` | JSONL and ID lists: local paths. Covariates: local Parquet files or directories; delimited input must be a single local file (layout optimization) | Sample-group and covariate information used to organize the dataset layout. |

Formats are described in [Input/Output Formats](formats.md).

empiROAR analyses hard calls only; see [Hard calls only](formats.md#hard-calls-only).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--working-dir` → `working_dir`). Comma-separated
lists (`--chromosomes`, `--similarity-covariates`) become a `list`, repeatable
`--concat-samples` is a `list[str]`, and repeatable `--sample-set NAME=PATH` is
a `dict`. `from` is a Python keyword, so pass `--from` as `**{"from": "vcf"}`.
See [Python API](python-api/core.md#configs-mirror-cli-flags).

### Input and output

| Option                 | Description                                                |
| ---------------------- | ---------------------------------------------------------- |
| `--bed <FILE>`         | Path to PLINK BED file (with `--bim` and `--fam`)          |
| `--bim <FILE>`         | Path to PLINK BIM file                                     |
| `--fam <FILE>`         | Path to PLINK FAM file. A repeated column 2, and a line whose first field is a comment marker (`#` or `//`), are `InvalidData` naming the path and the line. |
| `--bed-glob <PATTERN>` | Glob pattern for BED files (mutually exclusive with above) |
| `--vcf <FILE>`         | Single VCF/BCF shard (`--from vcf`)                        |
| `--vcf-glob <PATTERN>` | Glob over VCF/BCF shards of one cohort (`--from vcf`)      |
| `--bgen <FILE>`        | Single BGEN sample set (`--from bgen`). With `--concat-samples`, the first sample set. |
| `--bgen-glob <PATTERN>` | Glob over BGEN shards of one cohort (`--from bgen`). Not a sample-axis concat. |
| `--pgen <PATH>`        | Single PLINK 2 `.pgen` (`--from pgen`); see [PGEN ingest options](#pgen-ingest-options) |
| `--pgen-glob <PATTERN>` | Glob over the `.pgen` files of one cohort (`--from pgen`)  |
| `--bgen-sample <FILE>` | Oxford `.sample` file naming a BGEN cohort whose shards embed no identifiers |
| `--trees <FILE>`       | Local msprime/tskit `.trees` file (`--from trees`) |
| `-i, --input <PATH>`   | Existing roar dataset (`--from roar`, or any `--to` export). With `--concat-samples`, the first cohort. |
| `--concat-samples <PATH>` | Repeatable. Additional sample sets concatenated on the sample axis. Each path is a roar dataset for `--from roar`, or one BGEN file for `--from bgen`. See [Concatenating samples](#concatenating-samples-concat-samples). |
| `--concat-outer` | With `--concat-samples`, keep a site present in only some cohorts. Samples from a cohort that lacks the site are stored as missing. |
| `-o, --output <DIR>`   | Output directory for parquet dataset, or output file for an export (the fileset prefix for `--to pgen`). The only required flag. |

Every input flag is an alternative: exactly one input spelling applies per mode, and the
combinations are listed under [Modes](#modes).

### Modes

`convert` is a two-axis mode switch: `--from` names the input format, `--to` names the output.

| `--to`  | `--from` | Input flags                            | Output                          |
| ------- | -------- | -------------------------------------- | ------------------------------- |
| `roar`  | `plink`  | `--bed`/`--bim`/`--fam` or `--bed-glob` | ROAR parquet dataset directory   |
| `roar`  | `roar`   | `--input`, plus `--concat-samples` to union cohorts on the sample axis | ROAR parquet dataset directory   |
| `roar`  | `vcf`    | `--vcf` or `--vcf-glob`                | ROAR parquet dataset directory   |
| `roar`  | `bgen`   | `--bgen` or `--bgen-glob` for one sample set; `--bgen` plus `--concat-samples` when each BGEN is a different sample set | ROAR parquet dataset directory |
| `roar`  | `pgen`   | `--pgen` or `--pgen-glob`              | ROAR parquet dataset directory   |
| `roar`  | `trees`  | `--trees` (local `.trees`) | ROAR parquet dataset directory |
| `plink` | ignored  | `--input`                              | `.bed`/`.bim`/`.fam` triplet     |
| `vcf`   | ignored  | `--input`                              | `.vcf`, `.vcf.gz`, `.vcf.bgz`, or `.bcf` |
| `bgen`  | ignored  | `--input`                              | `.bgen` (layout 2, embedded sample identifiers) |
| `pgen`  | ignored  | `--input`                              | `<prefix>.pgen`/`.pvar`/`.psam` fileset; `--output` is the prefix |
| `tsv`   | ignored  | `--input`                              | One local `(variant, sample)` genotype table, fewer than 20 variants |

`--to` defaults to `roar` and `--from` defaults to `plink`, so a bare
`convert --bed ... --output ...` ingests PLINK into Roar.

Every export reads the dataset at `--input`, so `--from` says nothing on those paths and is
ignored rather than validated.

Mixing input spellings across modes is a startup error, not a silent preference: `--input` with
`--from vcf`, `--bed-glob` with `--to vcf`, and `--vcf` together with `--vcf-glob` are each
rejected before anything is read.

#### Concatenating samples (`--concat-samples`)

`convert --concat-samples` concatenates cohorts along the sample axis and writes a fresh roar dataset. `--write-mode append-skip-existing` is refused before any cohort is opened, because a sample-axis concat rewrites every chromosome it emits (see [Write modes](#write-modes)).

The ROAR form is described in the [cohort merging section](#merge-cohorts-on-the-sample-axis). 

The BGEN form requires `--hard-calls`:
```bash
empiroar convert --from bgen --to roar \
  --bgen cohort_a.bgen \
  --concat-samples cohort_b.bgen \
  --concat-outer \
  --hard-calls probability \
  --output merged.roar
```

For ROAR, each path is a ROAR dataset. For BGEN, each path is one sample set: `--bgen` is the first cohort, and each `--concat-samples` path is another BGEN file. `--bgen-glob` remains shards of one sample set and cannot be combined with `--concat-samples`. Each BGEN must embed its own sample identifiers; one `--bgen-sample` file cannot name more than one sample set. A BGEN concat needs `--hard-calls`, as every BGEN ingest does; one rule hard-calls every cohort, and the output records it.

##### Requirements for sample concatenation
The ordered cohort list is the first cohort (`--input` or `--bgen`, when present) followed by each `--concat-samples` path in flag order. At least two paths are required. The contract:

- Sample ids must be disjoint. There is no automatic rename.
- Output `sample_ids` is the concatenation of each input's `sample_ids` in that flag order. Concat does not ancestry-block. Ancestry blocking is a second `convert --from roar` with `--sample-set`, not part of concat.
- The default join is an inner join. Every cohort must have the same variant rows in chromosome-local order. The site key is `(chrom, pos, ref, alt)`, and `genetic_entity_id` must agree on that row. A chromosome present in only one input is an error.
- `--concat-outer` selects the full outer join. A site present in only some cohorts is kept. Every sample from a cohort that lacks that site is stored as missing, not as homozygous reference. That includes a cohort that lacks the whole chromosome: every site on that chromosome is missing for that cohort's samples. The log says this at start and reports how many sites each cohort filled as missing. `genetic_entity_id` must still agree when more than one cohort has the site. The first cohort that has the site supplies the row id.
- `--chromosomes` is honored. On the inner join every input must contain each requested chromosome. On the outer join a requested chromosome must exist in at least one cohort; the others are filled as missing.
- Minor-allele encoding is recomputed on the merged cohort. Each present row is decoded to parquet-ALT before its bitmap indices are shifted. The outer join reads site identity first and decodes genotypes only for the window being written.
- For ROAR inputs, `hard_calls` in `metadata.json` is carried over when every input records the same rule and threshold, compared at six decimals. Inputs that share a rule and threshold but read different source fields record `"field": "mixed"`. When any input records no `hard_calls`, the output records none either, and the run warns. See [How hard calls were made](formats.md#how-hard-calls-were-made).

Violations of the contract above (a shared sample id, a variant-row or `genetic_entity_id` mismatch, a different `hard_calls` rule or threshold) are hard errors. So are these, each naming the paths and the key or id:

- fewer than two inputs, or the same path listed twice
- `encoded_allele_is_alt` disagrees on a row both cohorts have (`encoded_allele_flip` need not agree)
- `genetic_entity_type`, `roar_format_version`, `reference_used`, or `reference_unaligned_variants` disagree (re-convert before concatenating mixed format versions)
- a bitmap index past that input's sample count
- `--reference`, or layout optimization that would actually permute samples
- `--variant-list`, `--filter-samples`, `--exclude-samples`, or a MAC/MAF/missingness/HWE threshold (filter the merged dataset afterwards)
- an output chromosome that already has parquet files under the default `--write-mode error-if-exists` (use `--write-mode overwrite` to replace that chromosome)
- `--concat-samples` with any mode other than `--from roar --to roar` or `--from bgen --to roar`
- `--concat-outer` without `--concat-samples`
- `--bgen-glob` or `--bgen-sample` together with `--concat-samples`

### Options

| Option                     | Default                | Description                                                                                     |
| -------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------- |
| `-t, --threads <NUM>`      | num_cpus               | Number of threads                                                                               |
| `--rows-per-batch <N>`     | 1000                   | Rows per parquet batch                                                                          |
| `--batches-per-file <N>`   | 10                     | Batches per parquet file                                                                        |
| `--genotype-compression <CODEC>` | zstd             | Codec for the `genotypes` column: `zstd`, `uncompressed`, `snappy`. See [Parquet writer settings](formats.md#parquet-writer-settings) |
| `-d, --description <TEXT>` | -                      | Dataset description                                                                             |
| `--write-mode <MODE>`      | error-if-exists        | Partition conflict handling (`error-if-exists`, `overwrite`, `append-skip-existing`) |
| `--chromosomes <LIST>`     | all                    | Comma-separated chromosome subset to convert or export |
| `--backup-metadata`        | false                  | Backup metadata.json before updating                                                            |
| `--working-dir <DIR>`      | `/tmp/empiroar/convert` | Local directory in which PLINK inputs and sidecar files (`--variant-list`, `--filter-samples`) downloaded from object storage are downloaded to prior to analysis |
| `--tags <CSV>`             | -                      | Comma-separated tags. Accepted; `convert` writes no run record, so they are not stored yet. |
| `--resource-profile`       | false                  | Enable lightweight resource profiling (resident memory and CPU). |
| `--resource-profile-interval <SECS>` | 10.0         | Sampling interval (seconds) when profiling is enabled. |
| `--resource-profile-output-timeseries <PATH>` | -   | Parquet path for the full resource-sample time series. |

#### PLINK allele orientation

A PLINK `.bim` does not record which allele is REF, so column order alone cannot orient variants.
These flags apply to `--from plink`. Without any of them, A1 is stored as `alt` and A2 as `ref`
(see [Variant identifiers](formats.md#variant-identifiers)).

| Option | Default | Description |
| ------ | ------- | ----------- |
| `--reference <FASTA>` | - | Indexed FASTA (needs a `.fai`) used to orient each variant by matching alleles against the reference span. |
| `--bim-ref-allele <a1\|a2\|unknown>` | `unknown` | Which `.bim` column is REF. `a1` / `a2` assert it (a supplied `--reference` validates the assertion). `unknown` orients by matching alleles against the FASTA span, which tells a deletion (`CT->C`) from an insertion (`C->CT`) at one site. |
| `--ref-from-id` | false | Parse REF/ALT from a `chrom:pos:ref:alt` variant id and orient by it, validating against the `.bim` alleles and `--reference` when supplied. Takes precedence over `--bim-ref-allele`. For sources whose ids are already reference-normalized. |
| `--reference-unaligned-variants <keep\|drop>` | `keep` | What to do with a variant that cannot be oriented: no allele matches the reference, a declaration conflicts, both orders match (a homopolymer), or no reference is available under `--bim-ref-allele unknown`. `keep` writes the row with PLINK A1=ALT labels; `drop` omits it. Palindromic SNVs are oriented by the reference base and are not unaligned. |

#### Write modes

The [write-mode table](configuration.md#write-modes) says which modes each direction supports and
when an existing output is refused; an unsupported mode is refused before any input is opened.
Convert-specific notes:

- The export files checked under `error-if-exists` are `<prefix>.bed`, `.bim` and `.fam` for
  `--to plink`, `<prefix>.pgen`, `.pvar` and `.psam` for `--to pgen`, and the `--output` file for
  `--to vcf`, `--to bgen` and `--to tsv`. A Roar dataset is checked by planning every chromosome
  before any is written: one chromosome that already has parts refuses the run before a part, a
  `.claim` marker or a `--backup-metadata` copy is written for any other. A rerun therefore leaves an
  existing export or dataset untouched.

**Overwrite replaces the dataset catalog.** The new `metadata.json` lists only what the overwrite run wrote

### Variant Filtering Options

| Option                    | Description                                |
| ------------------------- | ------------------------------------------ |
| `--variant-list <FILE>`   | Include only variants listed in file. For PLINK import, read from local paths. For exports, the list must be a local file. |
| `--min-mac <N>`           | Minimum minor allele count                 |
| `--max-mac <N>`           | Maximum minor allele count                 |
| `--min-maf <F>`           | Minimum minor allele frequency (0.0-0.5)   |
| `--max-maf <F>`           | Maximum minor allele frequency (0.0-0.5)   |
| `--max-missing <F>`       | Maximum missingness rate (0.0-1.0)         |
| `--min-hwe <F>`           | Minimum Hardy-Weinberg equilibrium p-value |
| `--filter-samples <FILE>` | Keep only the samples listed in file (FAM, column 2, or one id per line). The exported cohort *and* the scope of the QC filters above. A trailing comment is column 2: `S4  # missing here` selects `#`, not `S4`. See [Sample Files](formats.md#sample-files) |
| `--exclude-samples <FILE>` | Sample IDs to drop (FAM, column 2, or one id per line), applied after `--filter-samples` (row exports only: `--to vcf`, `--to bgen`, `--to pgen`, `--to tsv`). Same trailing-comment rule as `--filter-samples` |

`--from plink` honours all of these except `--exclude-samples`; name the samples to keep with
`--filter-samples` instead. That list is the written cohort: the output `sample_ids` are the listed
samples in `.fam` order, and the QC thresholds are computed over them.

`--variant-list` ids are matched exactly as stored, with the canonical chromosome name: `chr1:1:C:A`,
not `1:1:C:A`. Under `--from plink` the list is checked against the `.bim` ids before any genotype
is read. Under `--to plink` the list guides the read, and only rows with matching ids are decoded.
A list that matches no ids is refused, quoting one listed id and one input id; `--to plink` then
removes the empty `.bed`/`.bim`/`.fam` it had opened (including, under `--write-mode overwrite`,
any earlier export at the same prefix). Listed ids the input does not have are counted in a warning.

A run whose filters reject every variant is an error that names the flags that rejected them, not an
empty dataset. It is an error only when the output would hold no variants: an
`append-skip-existing` run whose chromosomes are all rejected succeeds while the dataset keeps the
variants of earlier runs, and an overwrite that adds no variants is that error and does not commit,
leaving the chromosomes already written in place.

#### Filters are refused on ingest

`--from vcf`, `--from bgen`, `--from pgen` and `--from trees` **refuse** the row-dropping filters above
(`--from pgen` also refuses `--exclude-samples`) rather than ignoring them. The ingest plan's row
anchors count *unfiltered* rows, so dropping rows between the reader and the writer would make an
ordinal mean two different things. `--from roar` refuses them too, all in one message, with the
[`variant-filter`](variant-filter.md) command built from the arguments given.

Convert first, then filter the Roar dataset with `variant-filter`. It keeps the input's sample
order, so filtering *and* re-laying out a dataset takes two passes:

```bash
empiroar variant-filter -i cohort.roar -o filtered.roar --min-maf 0.01 --include-samples keep.txt
empiroar convert --from roar -i filtered.roar -o optimized.roar --sample-set-config ancestries.jsonl
```

With `--concat-samples`, concatenate first, then filter the merged dataset.

### Hard calls

`--hard-calls` says how an input's genotype probabilities or dosages become the hard calls empiROAR
stores and analyses. This section is the reference for the rules; the
[formats guide](formats.md#hard-calls-only) links here for each format.

| Option                                 | Default | Description                                                    |
| -------------------------------------- | ------- | -------------------------------------------------------------- |
| `--hard-calls <RULE>`                  | none    | `file`, `probability`, or `dosage`; see the rule table below.   |
| `--hard-call-min-probability <P>`      | `0.9`   | `P` for `--hard-calls probability`. Between 0 and 1.            |
| `--hard-call-max-dosage-distance <T>`  | `0.1`   | `T` for `--hard-calls dosage`. Between 0 and 0.5.               |

#### The rules

| Rule          | Reads                                          | Call                                                                                                              |
| ------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `file`        | The hard calls stored in the input             | As written                                                                                                        |
| `probability` | The genotype probabilities                     | The most probable genotype, if its probability is at least `P`; otherwise missing                                 |
| `dosage`      | The expected ALT dosage `d`, on a `0..2` scale | The nearest whole genotype, if `d` is within `T` of it: het when `1 - T <= d <= 1 + T`, else hom-ref when `0 <= d <= T`, else hom-alt when `2 - T <= d <= 2`; otherwise missing |

- **Defaults.** `P = 0.9` and `T = 0.1` are empiROAR's defaults. There is no default rule: an input
  that carries probabilities or dosages must name one (see [When a rule is required](#when-a-rule-is-required)).
- **Dosage windows.** The three windows are closed, and het is tested first. They touch only at
  `T = 0.5`, where they tile `[0, 2]` and `d = 0.5` and `d = 1.5` are het. A dosage that is not
  finite, or lies outside `[0, 2]`, is missing rather than clamped.
- **Threshold precision.** A threshold is checked against its range exactly as given, so a value
  outside it, NaN, or an infinity is refused with that value. An accepted value is then held at six
  decimals (`0.1234567` becomes `0.123457`): that is the value calls are made with, the value
  `metadata.json` records, and the value appends and concats compare.
- **A threshold needs its rule.** `--hard-call-min-probability` without `--hard-calls probability`,
  or `--hard-call-max-dosage-distance` without `--hard-calls dosage`, is refused, even at its
  default value.

The two computed rules genuinely disagree. For the probabilities `(0.35, 0, 0.65)` of hom-ref, het
and hom-alt, the most probable genotype is hom-alt while the expected dosage, 1.3, is nearest het:
`--hard-calls probability --hard-call-min-probability 0.6` calls hom-alt,
`--hard-calls dosage --hard-call-max-dosage-distance 0.5` calls het, and both rules at their
defaults call missing.

#### What each input reads

Each rule reads one field of the input, decided once for the whole run, never record by record. The
`field` names below are the ones `metadata.json` records.

| Input | `file` | `probability` | `dosage` |
| ----- | ------ | ------------- | -------- |
| `--from vcf` | `GT` | `GP` | `DS` when the header declares `FORMAT/DS`; otherwise the expected ALT dosage under `GP` (field `GP`). |
| `--from bgen`, including `--concat-samples` | Refused: a BGEN file stores genotype probabilities, not hard calls | The probability blocks (`probabilities`) | The expected ALT dosage under the probability blocks (`probabilities`) |
| `--from pgen` | The hard-call track (`hard-call track`); a dosage track in a variable-width fileset (storage modes `0x10`/`0x11`) is skipped, while the fixed-width dosage modes `0x03`/`0x04` stay refused whatever `--hard-calls` says | Refused: a PGEN fileset stores no genotype probabilities | Refused: empiROAR reads only the hard-call track. See [Dosage tracks](formats.md#dosage-tracks). |

A rule the input cannot supply is refused before anything is written, with the reason above and
the rules it can supply.

`--from plink` and `--from trees` refuse all three flags: the input holds only hard calls, and the
dataset records `file` over `genotypes`. `--from roar` and a ROAR `--concat-samples` refuse them
too, and carry the input datasets' recorded `hard_calls` forward. Every `--to` export refuses them.

#### When a rule is required

| Input | `--hard-calls` is required when |
| ----- | ------------------------------- |
| `--from bgen` | Always |
| `--from vcf` | The header of any shard declares `FORMAT/DS` or `FORMAT/GP` |
| `--from pgen` | Any record of a variable-width fileset (storage modes `0x10`/`0x11`) carries a dosage track |

Otherwise the input holds only hard calls, and no flag means `file`. Without a required rule the
run is refused before any write, listing the rules this input can supply. For a VCF whose header
declares `GT`, `DS` and `GP`:

```text
cohort.chr21.vcf.gz stores genotype dosages and probabilities as well as hard calls. Choose how hard calls are made:
  --hard-calls file          use GT as written; the genotype dosages and probabilities are ignored
  --hard-calls probability   most probable genotype if its probability is at least 0.9
                             (tune with --hard-call-min-probability)
  --hard-calls dosage        nearest whole genotype if the dosage is within 0.1 of it
                             (tune with --hard-call-max-dosage-distance)
empiroar analyses hard calls only; the genotype dosages and probabilities stay in cohort.chr21.vcf.gz and are not copied.
```

#### Where the rule is recorded

- `metadata.json` records it as `hard_calls`, for example
  `{"rule": "dosage", "max_dosage_distance": 0.1, "field": "DS"}`. Datasets derived from it carry
  it forward, and an append under a different rule or threshold is refused. See
  [How hard calls were made](formats.md#how-hard-calls-were-made).
- Each ingest report (`vcf_ingest_report.json`, `bgen_ingest_report.json`,
  `pgen_ingest_report.json`) carries the same `hard_calls` object.
- The convert log states it as, for example, `hard calls: dosage (DS, max dosage distance 0.1)`.
- Python reads it as `RoarDatasetSummary.hard_calls`.
- The VCF and BGEN sidecar fingerprints cover the rule and its threshold, so a sidecar built under
  one choice is never read under another.

### Layout Optimization

`convert` reorders samples in the output dataset by default so that downstream
cohort filters (e.g. ancestry-stratified GWAS) intersect a *contiguous* block
of sample indices instead of a scattered set. This typically collapses the
filter bitmap from a sparse `bitmap` container to a single `run` container and
lets the bitmap-intersection kernel short-circuit chunks that contain no
relevant samples.

| Workload | Effect |
| --- | --- |
| Ancestry-stratified GWAS, QC, LD | **Big win**: the cohort filter collapses to a run container |
| Population-specific variants near the array/bitmap cusp | **Modest win**: concentrating carriers can flip one chunk to a denser representation |
| Common-variant GWAS (MAF > 0.05) | **No effect**: every chunk is already a saturated bitmap |
| Singletons and ultra-rare variants | **No effect**: already a single array entry |
| Continuous-covariate sort (PC1, age) with no grouping | **No reliable benefit**: does not produce runs |
| Full-cohort, all-ancestry analyses | **Neutral**: all samples are present everywhere |

The secondary covariate-similarity ordering inside each block is a starting
point, not a proven win for every cohort.

#### Layout flags

| Option                              | Default              | Description                                                                                                                                                  |
| ----------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--optimize-layout`                 | `true`               | Reorder samples in the output. Set `--optimize-layout=false` to preserve input sample order exactly.                                                        |
| `--sample-set-config <JSONL>`       | -                    | JSONL file with one `MultiAncestrySampleSetConfig` per line. Same file format the GWAS subcommand consumes.                                                  |
| `--sample-set <NAME=PATH>`          | repeatable           | Per-block CLI override (FAM file or one-ID-per-line list). Order on the command line defines block order in the output.                                      |
| `--covariate-data <PATH>`           | -                    | Covariate table for secondary ordering: parquet file or directory, or a local `.csv` / `.tsv` / `.txt` / extensionless delimited file. A sample ID on more than one row is an error.    |
| `--similarity-covariates <NAMES>`   | `PC1,PC2,PC3,PC4`    | Covariate columns the ordering strategy consults.                                                                                                            |
| `--sample-id-column <NAME>`         | `person_id`          | Sample-id column in `--covariate-data`. Only consulted when `--covariate-data` is given.                                                                     |
| `--ordering-strategy <NAME>`        | `hilbert`            | Within-block ordering. `hilbert` (default), `single:PC1` (sort ascending by a single named covariate), or `single` (defaults to the first similarity covariate). |

#### Resolution table (when `--optimize-layout` is on)

| `--sample-set-config` / `--sample-set` | `--covariate-data` | Resulting behavior                                                                                                                                                                                                                                       |
| -------------------------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Present                                | Present            | **Full optimization**: primary block by sample set, secondary order by covariate similarity within each block.                                                                                                                                          |
| Present                                | Absent             | **Group-only**: primary block by sample set, identity order within each block.                                                                                                                                                                          |
| Absent                                 | Present            | **Covariate-only**: single block over all samples, ordered by covariate similarity.                                                                                                                                                                     |
| Absent                                 | Absent             | **No-op**: source order is kept and one warning suggests `--optimize-layout=false`. |

When sample-set files contain IDs not present in the input dataset's master
sample index, those IDs are ignored and counted in a `warn!` log line for
that sample set. Under `--from plink --filter-samples`, the master is the
kept cohort, so the sample sets order only the samples that are written.

#### Preserving input sample order

`--optimize-layout=false` keeps the source order exactly: output `metadata.json:sample_ids` equals
the FAM column-2 order for `--from plink`, and the input's `sample_ids` for `--from roar`.
`--sample-set-config`, `--sample-set`, `--covariate-data`, `--similarity-covariates` and
`--ordering-strategy` are **ignored** when it is set (they do not error).


### VCF ingest (`--from vcf`)

`--vcf` names one shard; `--vcf-glob` names many. Both accept local paths,
and both accept plain VCF, bgzipped VCF (`.vcf.gz` / `.vcf.bgz`), and BCF -- the container is
sniffed from the file's magic bytes, not trusted from the extension.

#### VCF ingest options

| Option                          | Default    | Description                                                                                      |
| ------------------------------- | ---------- | ------------------------------------------------------------------------------------------------ |
| `--vcf <FILE>`                  | -          | Single shard. Mutually exclusive with `--vcf-glob`.  |
| `--vcf-glob <PATTERN>`          | -          | Glob over shards of one cohort.  |
| `--hard-calls <RULE>`           | none       | Required when a header declares `FORMAT/DS` or `FORMAT/GP`. See [Hard calls](#hard-calls).        |
| `--vcf-multiallelic <POLICY>`   | `split`    | How to handle sites with multiple ALT alleles: write one row per ALT (`split`), keep only the first ALT (`first-alt-only`), or stop with an error (`error`). See [Multiallelic sites](#multiallelic-sites-split). |
| `--vcf-symbolic-alt <POLICY>`   | `error`    | `<DEL>` / `<*>` / breakend ALTs: `error`, `skip`.                                                |
| `--vcf-unknown-contig <POLICY>` | `error`    | Contig name that does not canonicalize: `error`, `skip`.                                          |
| `--vcf-ploidy <POLICY>`         | `collapse` | `collapse`, `haploid-as-missing`, `diploid-only`.                                                |
| `--vcf-half-call <POLICY>`      | `missing`  | `./1`: `missing`, `reference`, `error`.                                                          |
| `--vcf-index-cache <POLICY>`    | `auto`     | Row-anchor index file caching: `auto`, `write`, `read-only`, `off`.                                  |
| `--vcf-remote-access <MODE>`    | `range`    | `range`, `stage`.                                                                                |
| `--vcf-read-block-size <BYTES>` | `4194304`  | Readahead window for ranged reads of a remote shard.                                             |
| `--vcf-reference-check`         | `false`    | Compare each record's REF against `--reference`. Requires `--reference`; report-only.             |

Every `--vcf-*` flag is **refused** in a mode that would ignore it: `--vcf-multiallelic error`
alongside `--from plink` is an error, not a no-op.

#### Multiallelic sites split

`--vcf-multiallelic` controls which ALT alleles are retained. Each ROAR row
represents one REF/ALT pair.

| Policy | Result |
| --- | --- |
| `split` (default) | Writes one row per ALT allele. |
| `first-alt-only` | Keeps the first ALT listed in the VCF record and records the number of dropped ALTs in the ingest report. Other ALT alleles are lost. |
| `error` | Stops conversion when a record contains more than one ALT allele. |

With `--hard-calls file`, each row counts copies of its own ALT; other ALT
alleles count as REF for that row's genotype. For example, a `C → A,G,T`
record becomes three rows. A sample with `GT=1/2` is heterozygous in the `C/A`
and `C/G` rows and homozygous reference in the `C/T` row. Here, “reference”
means no copies of that row's ALT; it does not necessarily mean the original
genotype contained only the VCF REF allele.

The calling rule matters for probability and dosage inputs. With
`--hard-calls probability`, a most-probable genotype containing another ALT is
missing in that row, even if it passes the probability threshold. With
`--hard-calls dosage`, each row uses its own ALT dosage and the configured
distance threshold. See [Hard calls](#hard-calls) for the rules and thresholds.

#### Reference checking

`--vcf-reference-check` (with `--reference <FASTA>`) compares each row's REF against the reference
genome and reports disagreements. It is **report-only**: unlike the PLINK path it never relabels,
flips, or drops a row. It exists to catch a GRCh37 cohort ingested against GRCh38, or a
lifted-over file whose REF was never updated.

The report distinguishes three outcomes, deliberately:

| Outcome       | Meaning                                                                             |
| ------------- | ----------------------------------------------------------------------------------- |
| `matched`     | The reference agreed.                                                               |
| `mismatched`  | The reference disagreed.                                                            |
| `unavailable` | The reference had nothing to say: absent contig, position past the contig end, or a non-ACGTN byte. |

`unavailable` is separate from `mismatched` because a FASTA naming its contigs `1..22` against a
cohort on `chr1..chr22` answers *nothing*, and "0 mismatches" would misreport a reference that was
never consulted.

`--reference` without `--vcf-reference-check` warns: the FASTA is used only for `##contig` lengths.

#### Row-anchor index files { #row-anchor-sidecars }

A VCF is a single-pass compressed stream, but the parquet writer needs stateless random access by
chromosome-local variant ordinal. The bridge is a **row-anchor index file**, `<shard>.roaridx`: a
table of byte anchors keyed by emitted-row ordinal, built by one sequential pass over the shard.

`--vcf-index-cache` controls its lifecycle:

| Value       | Behaviour                                                                       |
| ----------- | ------------------------------------------------------------------------------- |
| `auto`      | Reuse a fingerprint-matching sidecar; otherwise build and try to write one.      |
| `write`     | As `auto`, but a sidecar that cannot be written fails the run instead of warning. |
| `read-only` | Reuse a matching sidecar, never write one.                                      |
| `off`       | Never read or write a sidecar; always build in memory.                           |

The fingerprint covers shard size, mtime, index file format version, **and a hash of the decode
policy** -- anchors are ordinals in *emitted-row* space, so they are only valid under the splitter
policy that produced them. Changing `--vcf-multiallelic`, `--vcf-symbolic-alt`, or any other
policy that changes how many rows a record yields invalidates the index file; a stale one is a hard
error naming the `.roaridx` files to delete, never a silently wrong read.

The hash also covers the `--hard-calls` rule and threshold, and the index file stores which of `GT`,
`DS` and `GP` the header declares. A warm run therefore resolves its field without reading a
header, and reuses an index file only under the choice whose index pass already checked every record.

Use `off` on a filesystem whose mtime granularity is too coarse to trust -- one where a same-size
edit inside a single mtime tick could otherwise be served from a stale index.

A cold run (no index file) pays one full pass over the shard set before writing; a warm run skips it.
Cold and warm runs produce byte-identical output.

#### Remote shards

| `--vcf-remote-access` | Behaviour                                                                             |
| --------------------- | ------------------------------------------------------------------------------------- |
| `range` (default)     | Fetch bgzf blocks with ranged GETs. No local scratch disk needed, at any cohort size.  |
| `stage`               | Copy each whole shard into `--working-dir` first, then read locally.                    |

`range` is the default because staging needs local scratch disk at least the size of the cohort.
Choose `stage` when the network is too slow for per-batch round trips. `--vcf-read-block-size` sets
the readahead window, so the index-building pass is one streaming scan and each batch is one or two
ranged GETs. Sidecar caching matters more under `range`, because a cold run pays a full network scan.

### Exporting to VCF/BCF (`--to vcf`)

The **output extension selects the container**: `.vcf`, `.vcf.gz`, `.vcf.bgz`, or `.bcf`. An
unrecognised extension is refused rather than silently written as uncompressed text.

`--filter-samples` selects samples to keep, `--exclude-samples` drops samples after that, and
`--variant-list` selects rows, and `--chromosomes` restricts them to the listed chromosomes without
reading the others; every export honours it, so a large export can be split into one process per
chromosome. `--filter-samples` means the same thing under `--to plink`, where
the `.fam` and the packed `.bed` carry exactly the kept cohort. The MAC/MAF/missingness/HWE filters are **refused** for `--to vcf`
-- the exporter filters rows by variant ID only, and accepting a threshold flag while writing an
unfiltered VCF would leave the caller no way to see that it did not apply. Pre-filter with
[`variant-filter`](variant-filter.md), or export via `--to plink`, which does honour them.

Under `--variant-list`, `--to vcf`, `--to plink`, `--to pgen` and `--to bgen` plan their read the way
[`variant-filter`](variant-filter.md) does. Use the exact IDs stored in the Roar dataset, in
`chrom:pos:ref:alt` form. The chromosome and position in each ID must agree with the stored locus.
The planner opens only partitions and row groups that overlap a listed locus. On `gs://` and `s3://`,
it uses ranged reads for the selected data. The exporters still check IDs exactly and write variants
in dataset order. IDs without a parseable locus contribute no positions to the plan.

`--to plink` refuses a list that matches nothing. Otherwise, all four exporters warn about unmatched
IDs. Without `--variant-list`, the dataset streams in order. Rows an export did not read are not
counted as skipped, and a listed row whose genotype cannot be decoded is dropped with a warning
rather than counted.

The export writes `##fileformat=VCFv4.2`, one `##contig` line per exported chromosome, and
`##reference` when `--reference` was supplied. `##contig` carries a `length=` only when a
`<reference>.fai` supplies one -- a contig is longer than its last variant, so `max_pos` is not a
length. Those header lines are what let `bcftools index` or `tabix` index the output in one
command; empiROAR does not emit a `.tbi`/`.csi` itself.

Genotypes are emitted unphased (`0/0`, `0/1`, `1/1`, `./.`), with storage orientation undone first.
A remote `--output` spools to a temp file and uploads once, rather than buffering the whole VCF in
memory.

### BGEN ingest (`--from bgen`)

`--bgen` names one shard; `--bgen-glob` names many.
The layout and codec come from the header's flags, not the filename; see
[BGEN](formats.md#bgen) for the accepted files.

#### BGEN ingest options

| Option                          | Default        | Description                                                                 |
| ------------------------------- | -------------- | --------------------------------------------------------------------------- |
| `--bgen <FILE>`                 | -              | Single shard. Mutually exclusive with `--bgen-glob`.  |
| `--bgen-glob <PATTERN>`         | -              | Glob over shards of one cohort.  |
| `--bgen-sample <FILE>`          | -              | Oxford `.sample` file naming the cohort. Required when the shards embed no identifiers.  |
| `--hard-calls <RULE>`           | none           | Required: `probability` or `dosage`. See [Hard calls](#hard-calls).          |
| `--bgen-symbolic-allele <POLICY>` | `error`      | Non-literal alleles: `error` or `skip`.                                     |
| `--bgen-index-cache <POLICY>`   | `auto`         | Row-anchor index file caching: `auto`, `write`, `read-only`, `off`.            |
| `--bgen-remote-access <MODE>`   | `range`        | `range` or `stage`, as for `--vcf-remote-access`.                           |
| `--bgen-read-block-size <N>`    | `4194304`      | Readahead window for ranged reads.                                          |

### Exporting to BGEN (`--to bgen`)

Reads the dataset at `--input` and writes one layout-2 BGEN at `--output`, with sample identifiers
embedded so no sibling file is needed.

| Option                       | Default | Description                                        |
| ---------------------------- | ------- | -------------------------------------------------- |
| `--bgen-bits <N>`            | `8`     | Bits per stored probability, 1 to 32.              |
| `--bgen-compression <CODEC>` | `zlib`  | `zlib`, `zstd`, or `none`.                         |
| `--variant-list <FILE>`      | -       | Keep only these variant ids.                       |
| `--chromosomes <LIST>`       | all     | Keep only these chromosomes                        |
| `--filter-samples <FILE>`    | -       | The exported cohort.                               |
| `--exclude-samples <FILE>`   | -       | Dropped after `--filter-samples`.                  |

Exported probabilities are hard calls: every variant is written with 1.0 on the called genotype and
0.0 elsewhere (8 bits is exact for that), and every sample is written diploid and unphased.
Re-exporting an imputed BGEN through roar does not recover its probabilities; see
[BGEN](formats.md#bgen).

### PGEN ingest (`--from pgen`)

```bash
# One cohort split across filesets, each with its own companions.
empiroar convert --from pgen --pgen-glob 's3://bucket/cohort/chr*.pgen' --output cohort_roar
```

A PLINK 2 fileset is three files and the `.pgen` names the set: its `.pvar` and `.psam` are found
from the same stem. `--pgen-pvar` / `--pgen-psam` override that for a single fileset, and are
refused against a glob, where one companion cannot be right for every shard.

#### PGEN ingest options

| Option                          | Default   | Description                                                    |
| ------------------------------- | --------- | -------------------------------------------------------------- |
| `--pgen <PATH>`                 | -         | One `.pgen`.  |
| `--pgen-glob <PATTERN>`         | -         | A glob over the `.pgen` files of **one** cohort.  |
| `--pgen-pvar <PATH>`            | stem      | A `.pvar` that does not share the `.pgen`'s stem.  |
| `--pgen-psam <PATH>`            | stem      | A `.psam` that does not share the `.pgen`'s stem.  |
| `--pgen-remote-access <MODE>`   | `range`   | `range` seeks records with ranged GETs; `stage` copies whole.   |
| `--pgen-read-block-size <BYTES>`| `4194304` | Readahead window for ranged reads.                              |
| `--hard-calls file`             | none      | Required when any record of a variable-width fileset carries a dosage track. See [Dosage tracks](formats.md#dosage-tracks). |

`range` needs no local scratch space, so a cohort larger than local disk still reads. The `.pvar`
is streamed and indexed rather than loaded, so its memory cost does not scale with the number of
variants. `stage` is worth it on a link too slow for per-batch round trips.

A glob names **shards of one cohort**, under the [sharded-cohort contract](#the-sharded-cohort-contract).

### Tree-sequence ingest (`--from trees`)

```bash
# Convert chr21 against a synthetic FASTA generated with reference_from_tree():
empiroar convert --from trees --trees chr21.trees --output chr21.roar \
  --trees-chroms 'chr21:0-48174152' \
  --trees-allele-labelling require-nucleotide \
  --reference chr21.sim.fasta
```

A tree sequence is one cohort in one local file: there is no glob spelling and no `gs://` /
`s3://` reader. Author the `.trees` file with `msprime` or any other tskit writer; Python
`empiroar.simulation.simulate_cohort_to_roar` is the whole-pipeline entry. See
[Tree sequences](formats.md#tree-sequences-msprimetskit) for the authoring note and genotype contract.

#### Tree-sequence ingest options

| Option | Default | Description |
| ------ | ------- | ----------- |
| `--trees <FILE>` | - | Local `.trees` path. Local files only; `gs://` and `s3://` are not supported. |
| `--trees-chroms <SPEC>` | the whole sequence labelled `chr1` | Bare name (`chr21`) or breakpoint spec `NAME:START-END[,...]` in tree-sequence coordinates. One process per chromosome is the intended whole-genome shape; append with `--write-mode append-skip-existing`. |
| `--trees-allele-labelling <POLICY>` | `require-nucleotide` | `require-nucleotide` refuses non-ACGT states; `relabel-non-nucleotide` maps binary `0`/`1` onto nucleotides positionally (not biologically). |
| `--trees-memory-ceiling-bytes <N>` | 2 GiB of batches plus the charged tree-sequence footprint | Explicit ceiling is admission: the edge table is charged at 50 bytes/row (tskit layout floor is 40). A ceiling that cannot hold the loaded ARG is a startup error naming the edge count. `--rows-per-batch` does not size this window. |
| `--trees-reference-report <PATH>` | the report beside `--reference` | Plan fingerprint to verify against. A mismatch is a hard error. Local files only; `gs://` and `s3://` are not supported. |
| `--trees-alt-major-fraction` / `--trees-alt-major-seed` | reference-pass values | Only meaningful with `--reference`; they must match the report the reference pass wrote. |

A diploid individual is **missing** if either haplotype has no ancestry over
a tree's interval, matching VCF `--vcf-half-call missing` on a `./1`.
`empiroar.simulation.add_missingness` applies a separate, seeded mask to an
already-written dataset.

### Exporting to PGEN (`--to pgen`)

**`--output` names the prefix, not a file.** A fileset is three files, so `--output cohort.pgen`
is refused with the corrected command. `--output cohort` writes `cohort.pgen`, `cohort.pvar` and
`cohort.psam`.

| Option                     | Default | Description                       |
| -------------------------- | ------- | --------------------------------- |
| `--variant-list <FILE>`    | -       | Keep only these variant ids.      |
| `--chromosomes <LIST>`     | all     | Keep only these chromosomes.      |
| `--filter-samples <FILE>`  | -       | The exported cohort.              |
| `--exclude-samples <FILE>` | -       | Dropped after `--filter-samples`. |

The output is **storage mode `0x10`**, as `plink2 --make-pgen` writes, with each variant in its
smallest encoding (uncompressed, 1-bit, difflist, LD-compressed, or inverted LD-compressed), so a
rare variant costs a list of its carriers rather than two bits per sample. `plink2` reads it
(`plink2 --validate`, `--export vcf` and `--pgen-diff` run against exported filesets in the test
suite). It is not byte-identical to a `plink2` export: where two encodings tie, the choice is an
implementation detail. The fileset is **hard calls only**; see
[PGEN round trip](formats.md#pgen-plink-2).

The three files are published as a set, companions first and `.pgen` last, so a reader that tests
for the `.pgen` never finds a fileset missing a companion. Under `--write-mode overwrite`, a failure
after the old `.pgen` is removed leaves no usable fileset at the prefix; rerun the export.

### Exporting a genotype table (`--to tsv`)

Answers "who carries these sites" without a VCF round trip. It is **not an interchange format**:
nothing reads it back into a dataset. It writes one row per (variant, sample) with columns
`genomic_entity_id`, `sample_id` and `gt`; [Genotype table (TSV)](formats.md#genotype-table-tsv)
has the column and ordering contract.

```
genomic_entity_id	sample_id	gt
chr1:100:A:G	S0	0/1
chr1:100:A:G	S1	1/1
chr1:100:A:G	S2	./.
chr1:100:A:G	S3	0/0
```

`--variant-list` selects rows and `--filter-samples` / `--exclude-samples` select columns, as under
`--to vcf`. Ids in `--variant-list` that the dataset does not hold are named in a warning and
skipped, not fatal. The MAC/MAF/missingness/HWE filters are **refused**, as for `--to vcf`.

`--output` must be a **local path** when `--to tsv` is set; `gs://` and `s3://` are refused rather than failing inside
the writer. The file is written beside its destination and renamed on success, so a run that
fails partway leaves whatever was there before rather than a half-written table. A sample or
variant id containing a tab or a newline is refused before any row is written: a TSV has no
quoting layer, so such an id would produce a file that parses cleanly into wrong data.

## Outputs

### Output Format

```
<output>/
  chrom=chr1/
    part-0.parquet
    part-1.parquet
    ...
  chrom=chr2/
    part-0.parquet
    ...
  metadata.json
```

### Ingest reports

#### `vcf_ingest_report.json`

Written beside `metadata.json` in the output dataset:

```json
{
  "hard_calls": { "rule": "dosage", "max_dosage_distance": 0.1, "field": "DS" },
  "rows": 41230,
  "reference_checked": 41230,
  "reference_mismatched": 0,
  "reference_unavailable": 0,
  "skipped": { "not_first_alt": 0, "symbolic_alt": 0, "unknown_contig": 0 }
}
```

`hard_calls` is the rule every row was called by, in the shape `metadata.json` records. `rows` is the
number of rows decoded: a run reads one field, so one count is enough.

The counts are **decode-time** counters: they describe the rows *this run* wrote. Under
`--write-mode append-skip-existing`, windows already present in the dataset are never decoded, so
the counts are not a whole-dataset audit.

`metadata.json` also records `"Converted from VCF/BCF input"` as the description instead of the
PLINK-shaped default, so the next reader is not told the cohort came from a bed/bim/fam triplet.

#### `bgen_ingest_report.json`

Written beside `metadata.json`. It carries what the dataset itself cannot:

| Field | Meaning |
| ----- | ------- |
| `hard_calls` | The rule that produced every call, in the shape `metadata.json` records, for example `{"rule": "probability", "min_probability": 0.9, "field": "probabilities"}` |
| `policy_digest` | The digest the sidecar fingerprint carries |
| `sample_identity` | `embedded` or `sample-file` |
| `layouts`, `compressions`, `bit_depths` | What the cohort's shards actually were |
| `rows_unphased`, `rows_phased` | Phase is discarded, so a non-zero phased count is worth knowing |
| `calls_hom_ref`, `calls_het`, `calls_hom_alt`, `calls_missing` | The four call classes |
| `source_missing` | Of the missing calls, how many the *file* declared rather than the rule declining to call |
| `multiallelic_sites`, `alts_skipped` | The split accounting |

#### The PGEN ingest report

`pgen_ingest_report.json` lands beside `metadata.json` and records what the dataset itself cannot:
the storage modes read, how many records used each encoding (raw, one-bit, difflist, LD, inverted
LD), the call-class counts, and whether any shard declared its reference alleles provisional. Its
`hard_calls` key carries the rule in the shape `metadata.json` records,
`{"rule": "file", "field": "hard-call track"}`.

## Run metadata

`convert` does not write a run metadata file. When it writes a ROAR dataset,
`metadata.json` is the [dataset catalog](formats.md), alongside any ingest report.

## Working with results

Use `RoarDataset.variants` to inspect positions, IDs, and alleles, for example
to build an extract list or join variants with GWAS results. The view does not
read the packed genotypes, and building a view reads nothing: the summary and
Parquet files are opened by the call that returns data.

The examples below use a small dataset of eight variants: `chr1` positions
2, 6, 10, 20, 100 and 120, and `chr2` positions 12 and 14.

### Opening a dataset

```python
from empiroar.results import GenomicInterval, Filter, RoarDataset

dataset = RoarDataset.from_path("data_roar")      # or RoarDataset.from_run(handle)
summary = dataset.summary                  # None if metadata.json is absent
if summary is not None:
    print(summary.total_sample_count, summary.sample_ids[:5])

variants = dataset.variants
print(variants.count_rows())               # 8
```

`from_path` accepts a local path or an S3 or GCS URI. `from_run(handle)` opens the
output of a `ConvertConfig(...).run()` (or `variant-filter`, `experimental sample`, `experimental burden`)
handle. The default columns are `chrom`, `pos`, `genetic_entity_id`, `ref`, and
`alt`, in that order.

Every view is immutable. `subset()`, `filter()` and `sort()` each return a new
view and leave the one they were called on unchanged, so a base view can be
reused:

```python
chr1 = variants.subset([GenomicInterval("1")])
by_pos = chr1.sort("pos", increasing=False)
print(variants.count_rows(), chr1.count_rows())   # 8 6
```

Each of the three may be applied once per view. Pass every region to one
`subset()`, combine predicates into one `filter()`, and pass every sort column
to one `sort()`; a second call raises `TypeError`.

### Selecting regions

```python
view = variants.subset([
    GenomicInterval("1", 100, 200),        # chr1:100-200
    GenomicInterval("chr2", end=12),       # chr2, positions up to 12
])
print(view.to_arrow()["pos"].to_pylist())   # [12, 100, 120]
```

Coordinates are 1-based and inclusive; use `None` (the default) for an
unbounded start or end, and `GenomicInterval("1")` for the whole chromosome.
`GenomicInterval` normalizes aliases, so `"1"`, `"chr1"` and `"01"` select the same
chromosome. `subset()` combines regions by union, so overlapping ranges do not
duplicate rows, and rows come back in file and row order, not in the order the
regions were listed. An empty list selects no rows:

```python
overlap = variants.subset([GenomicInterval("1", 1, 10), GenomicInterval("chr1", 5, 20)])
print(overlap.count_rows())                 # 4  (positions 2, 6, 10, 20)
print(variants.subset([]).count_rows())     # 0
```

`subset()` prunes whole files using the summary's per-file chromosome and
position ranges, so it is the efficient way to select variants and the only
selection that every backend accepts. A matching chromosome stored under a
non-canonical name in a legacy dataset raises an error instead of silently
omitting its rows. A view can be subset only once.

### Filtering

For predicates that regions cannot express, pass an Arrow-backed `Filter` built
from a PyArrow dataset expression over the public variant columns:

```python
import pyarrow.dataset as ds

late = variants.filter(Filter(ds.field("pos") >= 100))
print(late.count_rows())                              # 2
print(late.to_arrow(columns=["genetic_entity_id"])["genetic_entity_id"].to_pylist())
# ['chr1:100:A:G', 'chr1:120:A:G']
```

A filter combines with a `subset()` by intersection. To combine several
predicates, build one expression or use `and_`, `or_` and `not_` from
`empiroar.results.filters`:

```python
from empiroar.results.filters import and_, chroms

low_chr1 = variants.filter(and_(chroms("chr1"), Filter(ds.field("pos") < 100)))
print(low_chr1.to_arrow()["pos"].to_pylist())         # [2, 6, 10, 20]
```

`chroms()` matches the stored partition names exactly, with no alias handling;
prefer `subset()` to select chromosomes.

An Arrow filter applies to Arrow reads (`to_arrow()`, `iter_batches()`,
`to_records()`, `take()`, `to_pandas()`, `to_polars(lazy=False)`) and to
`count_rows()`. Lazy Polars and Spark scans refuse it with a `TypeError` rather
than ignoring it. Use `subset()` for regions, or filter the lazy frame itself:

```python
late.to_polars()                        # TypeError: ... use .subset() for regions ...
late.to_polars(lazy=False)              # Arrow-backed read, applies the filter

import polars as pl
variants.to_polars().filter(pl.col("pos") >= 100).collect()   # filter in Polars
```

### Sorting

```python
newest_first = variants.sort("pos", increasing=False)
print(newest_first.to_arrow(columns=["pos"], limit=3)["pos"].to_pylist())  # [120, 100, 20]

mixed = variants.sort("chrom", "pos", increasing=(True, False))   # one direction per column
print(mixed.to_arrow()["pos"].to_pylist())   # [120, 100, 20, 10, 6, 2, 14, 12]
```

Sort columns must be public variant columns; sorting by `genotypes` or an
unknown name raises `ValueError`. The sort is applied before `limit` on
`to_arrow()`, `to_pandas()`, `to_polars()` and `to_pyspark()`.

Streaming reads cannot sort. `iter_batches()` always, and `to_records()` and
`take()` by default, return rows in file and row order and ignore the sort (a
warning is logged only when `EMPIROAR_WARN_ON_SORTED_STREAMING=true`). Pass
`streaming=False` to `to_records()` or `take()` to honor it:

```python
for record in newest_first.to_records(limit=2, streaming=False):
    print(record.pos)                   # 120, then 100
```

Without a sort, Arrow and Polars preserve file and row order. Spark DataFrames
have no guaranteed row order, so sort the view before limiting when the order
matters. When a summary is present, its file order may differ from the natural
chromosome order of a PLINK export. Without a summary, files are discovered by
chromosome and numeric part number.

### Counting

```python
print(variants.count_rows())                                  # 8
print(variants.subset([GenomicInterval("chr2")]).count_rows())    # 2
```

An unfiltered, unsubset view returns the summary's `total_entity_count` without
opening any Parquet file. A view with a `subset()` or `filter()` is counted by
Arrow over the selected files. Use `count_rows()` for a count; the view has no
`len()`.

### Reading rows

Use `columns=` on every read to select and order the public columns. Besides
the defaults, `encoded_allele_is_alt`, `encoded_allele_flip` and `info` may be
requested; `genotypes` and unknown names raise `ValueError`, as do duplicate or
empty column lists. `limit=` caps the rows after filtering and sorting.

```python
view = variants.subset([GenomicInterval("1")])

table = view.to_arrow(columns=["pos", "ref", "alt"], limit=3)   # pyarrow.Table
for batch in view.iter_batches(batch_size=100_000):
    ...  # pyarrow.RecordBatch, file and row order, never sorted

for record in view.to_records(limit=2):   # typed RoarVariantRecord, five default fields
    print(record.chrom, record.pos, record.genetic_entity_id)
result_set = view.take(limit=100)         # the same records as one ResultSet
```


### Converting to pandas, Polars and Spark

```python
df = view.to_pandas(columns=["pos", "alt"], limit=1000)       # pandas.DataFrame

lf = view.to_polars(columns=["genetic_entity_id", "pos"])     # pl.LazyFrame
df = view.to_polars(lazy=False, columns=["pos"])              # pl.DataFrame, read via Arrow

from empiroar.core.ext.pyspark import get_spark_session
spark = get_spark_session()   # or your own session, see below
sdf = view.sort("pos").to_pyspark(spark, limit=3, columns=["pos", "alt"])
```

## How it works

The orientation and call rules behind these conversions are covered in
[Dosage vs Hard Calls](dosage-vs-hard-calls.md), and the sample layout in
[Layout Optimization](#layout-optimization).

### Staging remote PLINK inputs

For `gs://` PLINK inputs, files are staged into a local working directory first, then processed
through the same local PLINK parser path. This preserves fast `File + Seek` behavior for BED
decoding while still supporting cloud inputs. Local file paths are read directly and do not use
staging.

#### Staging lifecycle

- Remote PLINK inputs are staged under `--working-dir`.
- Staging is deterministic per run and reused within that run if the same object is referenced.
- Staged files are cleaned up automatically after conversion completes (success or failure).
- Local PLINK inputs bypass staging and are processed directly from their local paths.
- Staging downloads stream to local disk and do not buffer entire objects in memory.
- Large staged objects use resumable range copy, and transient GCS failures are retried with backoff.

### VCF records

#### The sharded-cohort contract

A `--vcf-glob`, `--bgen-glob` or `--pgen-glob` expands to shards of **one** cohort, which concatenate
into a single dataset. Three invariants are checked before anything is written; the first two hold
for VCF, BGEN and PGEN shards alike:

1. **Identical sample IDs in identical order** across every shard. A permutation is *refused*, not
   silently reordered: Roar bitmaps are positional over one master sample order, so a reordered
   shard would corrupt every genotype in it. (Deliberate reordering is what
   [`--optimize-layout`](#layout-optimization) is for.)
2. **No two shards covering overlapping `(chromosome, position)` spans.** Overlap would make the
   concatenated ordinal space ambiguous.
3. **A deterministic shard order** -- `(canonical chromosome, min position, URI)` -- so part-file
   assignment is reproducible run to run regardless of the order the glob enumerated in.

All three surface as clean pre-write errors, before a single parquet file exists.

#### Which FORMAT field is read

The header decides the field, once per shard, for the rule `--hard-calls` names (see the
[rule table](#the-rules)):

| Rule          | Field | The header must declare                                      | How a call is made |
| ------------- | ----- | ------------------------------------------------------------ | ------------------ |
| `file`        | `GT`  | `GT`, or neither `DS` nor `GP`                               | As written, under `--vcf-ploidy` and `--vcf-half-call` |
| `probability` | `GP`  | `GP`                                                         | The most probable genotype of the sample's `GP` vector, if its probability is at least `P`. On a split multiallelic row, a winner that carries an ALT other than the row's own is missing. |
| `dosage`      | `DS`  | `DS` with one value per ALT: `Number=A`, a fixed count, or `.` | The row's ALT component, rescaled onto `0..2` by the ploidy of the sample's `GT` (diploid when the record has no `GT`) |
| `dosage`      | `GP`  | `GP`, and no `DS`                                            | The expected ALT dosage under `GP`: each genotype's probability times its copies of the row's ALT, summed, then rescaled onto `0..2` by the ploidy the vector's length implies. A vector with an absent value is missing. |

- **No per-record fallback.** Every record of the run is read from that one field. A record whose
  `FORMAT` column lacks it is refused before anything is written, naming the shard and the record
  number. The check runs in the index pass, and a reused sidecar was built under the same choice,
  so a warm run is held to it too.
- **One field per cohort.** A `--vcf-glob` whose shards resolve the rule to different fields (one
  declares `DS`, another only `GP`) is refused, naming both shards.
- **`DS` must be one value per ALT.** Under `dosage`, a header declaring `DS` with `Number=R`
  (REF first) or any other `Number` is refused rather than read from `GP`: indexed per ALT, a
  REF-first `DS` would invert every call. A record whose `DS` value count differs from its ALT count
  is a hard error.
- **The probability floor lets a call be "uncertain".** At the default `0.9`, `0.90,0.05,0.05` is a
  call and `0.89,0.06,0.05` is missing; without a floor a flat `0.34,0.33,0.33` would become a
  confident hom-ref.

#### Multiallelic sites split

`--vcf-multiallelic split` (the default) emits **one Roar row per ALT allele**, with the other ALTs
folded to REF in that row's calls -- the same semantics as `bcftools norm -m-any`. A `C -> A,G,T`
site becomes three rows; a sample called `1/2` is het for ALT 1, het for ALT 2, and hom-ref for
ALT 3.

This is forced by storage: Roar stores three bitmaps per variant and one `alt` string per row.

`first-alt-only` keeps ALT 1 and counts the dropped ALTs in the ingest report. `error` refuses a
multiallelic record outright.

Normalise multiallelic input with `bcftools norm -m-any` before comparing it with empiroar's output.

### BGEN probabilities and samples

#### Probabilities become hard calls

A BGEN stores probabilities, so every BGEN ingest names a rule, and both rules read the probability
blocks (see [the rule table](#the-rules)). There is no `file` rule for a BGEN. Without
`--hard-calls`, the run is refused before anything is written, listing `probability` and `dosage`
with their thresholds.

- **`probability`** calls the most probable genotype of an unphased block if its probability is at
  least `P`. At a multiallelic site, an unphased winner that carries an ALT other than the row's own
  is missing on that row, as it is for VCF `GP`.
- **`dosage`** sums each genotype's probability times its copies of this row's ALT, rescales the
  sum onto `0..2` by `2 / ploidy`, and calls the nearest whole genotype within `T`.
- **Phased blocks** keep per-haplotype calling. Under `probability` each haplotype's most probable
  allele must reach `P`, and one haplotype below it makes the sample missing. Under `dosage` the
  haplotypes' probabilities of this row's ALT are summed and rescaled as above.
- **The missingness bit** makes a sample missing whatever its stored probabilities say.

Ploidy is read per sample and passed through to the call, so a haploid ALT on chrX or chrY is a
homozygote rather than a het -- read as a het it would contribute one copy where the cohort carries
one of one.

The rule is recorded as described under [Where the rule is recorded](#where-the-rule-is-recorded).

Sample identifiers come from the BGEN itself or from `--bgen-sample`; see
[Where sample identifiers come from](formats.md#where-sample-identifiers-come-from). A glob names
shards of one cohort, under the [sharded-cohort contract](#the-sharded-cohort-contract). A BGEN shard
whose chromosomes are not each one contiguous, position-sorted block is refused with a
`plink2 --sort-vars` remedy.

#### Write-mode behavior under concurrency

Same-chromosome protection depends on `--write-mode`:

| `--write-mode`         | Concurrent same-chromosome writers | Mechanism |
| ---------------------- | ---------------------------------- | --------- |
| `error-if-exists`      | Not guarded against concurrent collisions | Pre-existing partition files cause an error, but the check-then-write probe does not claim the chromosome. |
| `overwrite`            | **Not** a concurrent mode; single-writer only | Two overwriters on one prefix are unsafe. See [Overwrite replaces the dataset catalog](#write-modes) for the publish order. |
| `append-skip-existing` | Guarded — the second writer gets a clear error | A per-chromosome `.claim` marker is created (create-only conditional write) **before** any part file. A second writer with a different owner fails with `chromosome <x> already being written by another process`. |

For concurrent fan-out, use `append-skip-existing`: it is the only mode that catches a
same-chromosome collision, and it does so at claim time, before any `part-*.parquet` is written (the
CAS on `metadata.json` cannot undo a colliding part file).

#### Semantics and caveats

- Every process writing to a specific output directory must make its hard calls by the same `--hard-calls` rule and threshold. A commit
  under a different one is refused, so the prefix never contains outputs written using different rules. See [Hard-call provenance](formats.md#hard-call-provenance).

#### Fan-out orchestration

Launch one process per disjoint chromosome subset against a shared prefix. The
first writer creates the dataset; the rest append-merge via CAS:

```bash
PREFIX=gs://my-bucket/roar/full_dataset

empiroar convert --bed-glob 'gs://my-bucket/plink/chr*.bed' \
  --output "$PREFIX" --chromosomes chr1,chr2,chr3 \
  --write-mode append-skip-existing &

empiroar convert --bed-glob 'gs://my-bucket/plink/chr*.bed' \
  --output "$PREFIX" --chromosomes chr4,chr5,chr6 \
  --write-mode append-skip-existing &

wait
# $PREFIX/metadata.json now contains the union of all six chromosomes.
```

A workflow orchestrator can fan convert out the same way: one task per chromosome subset, all
pointing at the shared `--output` with `--write-mode append-skip-existing`. The output is
**byte-identical** to a single-process convert of the same input, so downstream WGR/GWAS steps
consume it unchanged.

## Limits & troubleshooting

- **A filter flag is refused under any `--from`:** ingest cannot drop rows, and `--from roar`
  never applied them. Convert first, then filter with [`variant-filter`](variant-filter.md). See
  [Filters are refused on ingest](#filters-are-refused-on-ingest).
- **A run is refused for a missing `--hard-calls`:** the input stores
  probabilities or dosages. See [When a rule is required](#when-a-rule-is-required).
- **A glob is refused for sample order or overlapping positions:** the shards
  must have identical samples in the same order and nonoverlapping variant positions.
- **A stale `.roaridx` index file error:** a decode policy changed since the
  index file was built. Delete the named files. See [Row-anchor index files](#row-anchor-sidecars).
- **`chromosome <x> already being written by another process`:** another
  owner holds that chromosome's `.claim`.
- **`--to tsv` refused:** the selection has 20 or more variants. See
  [The 20-variant limit](#the-20-variant-limit).
- **A PGEN fileset is refused for phase, multiallelic calls, a `.pgi` index or fixed-width dosage
  modes:** the error names the `plink2` re-export that removes it. See
  [What PGEN ingest refuses](formats.md#what-pgen-ingest-refuses) and
  [Dosage tracks](formats.md#dosage-tracks).

### What does not survive ingest

rsIDs do not survive VCF, BGEN, PGEN, or trees ingest: every variant ID is rewritten to
`chrom:pos:REF:ALT`. INFO, QUAL, FILTER, phase and the DS/GP values are dropped too, and REF and ALT
are kept exactly as the input declares them (never realigned). See what ingest drops for
[VCF](formats.md#vcf-bcf) and [BGEN](formats.md#bgen), and
[Variant identifiers](formats.md#variant-identifiers) for PLINK. `--reference` is accepted but not
consulted under `--from bgen` (allele 0 is REF by definition) and ignored with a warning under
`--from pgen` (a `.pvar` names REF and ALT).

### The 20-variant limit

The output is `variants * samples` rows, so a selection of **20 or more variants is refused**:
19 is the most that exports. The limit is on what you *asked for*, not on what was found, and it
is checked before anything is read -- with `--variant-list` it is the length of the list, and
without one it is the variant count of the chromosomes selected by `--chromosomes`, or of the whole
dataset when that is omitted. A refused export writes no file.

Use `--variant-list` to name the sites. For anything larger, export the dataset with `--to vcf`,
`--to bgen`, or `--to plink`, or narrow it first with [`variant-filter`](variant-filter.md).

## See also

- [Input/Output Formats](formats.md): what each input and export format holds
- [`variant-filter`](variant-filter.md): filter a Roar dataset after conversion
- [Dosage vs Hard Calls](dosage-vs-hard-calls.md): what is lost when probabilities become calls
- [Cloud Storage](cloud-storage.md): authentication for `gs://` and `s3://` paths
