# `variant-qc`: per-variant quality control metrics

Per-variant call counts, allele frequencies and optional HWE p-values, with optional per-genotype sample-id lists.

`variant-qc` reports metrics and applies no filter. To drop variants or
samples, use [`variant-filter`](variant-filter.md).

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · *optional* named sample sets · *optional* variant list |
    | **Outputs** | Hive-partitioned Parquet (`sample_set_id=/chrom=`) · run metadata file |
    | **Comes before** | [`variant-filter`](variant-filter.md) (choose thresholds) · [`gwas`](gwas.md) |
    | **Comes after** | [`convert`](convert.md) |
    | **Python** | `empiroar.core.VariantQcConfig` → `empiroar.results.VariantQcResults` |

## Quick start

=== "CLI"

    ```bash
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc
    ```

=== "Python"

    ```python
    from empiroar.core import VariantQcConfig
    from empiroar.results import VariantQcResults

    handle = VariantQcConfig("data/genotypes", "results/qc").run()
    qc = VariantQcResults.from_run(handle)
    ```

This writes one row per variant, for all samples, under
`results/qc/sample_set_id=all_samples/chrom=<chrom>/`. See [Outputs](#outputs)
for the columns and [Working with results](#working-with-results) to read them
back.

## Common tasks

### Test Hardy-Weinberg equilibrium

=== "CLI"

    ```bash
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc \
        --hwe \
        --batch-size 5000 \
        --threads 8
    ```

=== "Python"

    ```python
    VariantQcConfig(
        "data/genotypes",
        "results/qc",
        hwe=True,
        batch_size=5000,
        threads=8,
    ).run()
    ```

The HWE p-value lands in the `hwe_pvalue` column. See
[Calculated Metrics](#calculated-metrics).

### List carrier samples for specific variants

=== "CLI"

    ```bash
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc \
        --variant-list interesting_variants.txt \
        --sample-ids
    ```

=== "Python"

    ```python
    VariantQcConfig(
        "data/genotypes",
        "results/qc",
        variant_list="interesting_variants.txt",
        sample_ids=True,
    ).run()
    ```

`--sample-ids` fills `het_sample_ids` and `hom_alt_sample_ids`. To also list
missing and hom-ref samples, add the other two flags:

=== "CLI"

    ```bash
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc \
        --variant-list variants.txt \
        --sample-ids --missing-sample-ids --ref-sample-ids
    ```

=== "Python"

    ```python
    VariantQcConfig(
        "data/genotypes",
        "results/qc",
        variant_list="variants.txt",
        sample_ids=True,
        missing_sample_ids=True,
        ref_sample_ids=True,
    ).run()
    ```

These lists can be large. See the note under [Output Format](#output-format).

### Run QC per ancestry in one pass

=== "CLI"

    ```bash
    # Writes sample_set_id=EUR and sample_set_id=AFR
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc \
        --sample-set EUR=samples_eur.txt \
        --sample-set AFR=samples_afr.txt
    ```

=== "Python"

    ```python
    # Writes sample_set_id=EUR and sample_set_id=AFR
    VariantQcConfig(
        "data/genotypes",
        "results/qc",
        sample_set={"EUR": "samples_eur.txt", "AFR": "samples_afr.txt"},
    ).run()
    ```

Add `--all-samples` (`all_samples=True`) to also write an `all_samples` set.
See [Sample sets](#sample-sets).

### Run one job per chromosome into one dataset

=== "CLI"

    ```bash
    # Existing partitions are skipped
    empiroar variant-qc \
        --genetic-data data/genotypes \
        --output results/qc \
        --chromosomes chr21 \
        --write-mode append-skip-existing
    ```

=== "Python"

    ```python
    # Existing partitions are skipped
    for chrom in ("chr21", "chr22"):
        VariantQcConfig(
            "data/genotypes",
            "results/qc",
            chromosomes=[chrom],
            write_mode="append-skip-existing",
        ).run()

    qc = VariantQcResults.from_path("results/qc")
    ```

Each run writes to the same output directory. See [Write modes](#write-modes)
for how existing partitions are skipped.

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | ROAR dataset from [`convert`](convert.md); local paths | Genotypes used to calculate per-variant quality metrics. |
| Sample sets | `--sample-set` / `sample_set`, `--sample-set-config` / `sample_set_config` | Sample ID files, or a JSONL config in the same format as [`gwas`](gwas.md). JSONL config: local paths. Sample ID files must be local. | Groups of samples in which to calculate metrics separately. |
| Variants | `--variant-list` / `variant_list` | One variant ID per line. Local files only; `gs://` and `s3://` are not supported. | Variants to include in the QC report. |
| Regions | `--region` / `region` | Genomic intervals, inline or in a file. | Restricts the report to those intervals. |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--variant-list` → `variant_list`). See
[Python API](python-api/core.md#configs-mirror-cli-flags). Named sample sets are a `sample_set` mapping and `chromosomes` is a list.

### Required Options

| Option                  | Description                     |
| ----------------------- | ------------------------------- |
| `--genetic-data <PATH>` | Path to ROAR parquet directory. |
| `-o, --output <PATH>`   | Output directory for QC results. |

### Options

| Option                    | Default  | Description                                             |
| ------------------------- | -------- | ------------------------------------------------------- |
| `-t, --threads <NUM>`     | num_cpus | Number of threads                                       |
| `--batch-size <NUM>`      | 10000    | Variants per processing batch                           |
| `--hwe` | false    | Enable Hardy-Weinberg equilibrium testing               |
| `--all-samples`           | see below | Add an `all_samples` set beside any named sets          |
| `--sample-set <ID=FILE>`  | -        | Named sample set (repeatable). `ID` becomes the output `sample_set_id` |
| `--sample-set-config <JSONL>` | -    | Named sample sets from a JSONL file (same format as `gwas`); `--sample-set` entries override or extend it |
| `--variant-list <FILE>`   | -        | Only include variants listed in file                    |
| `--region <REGIONS>`      | -        | Only include variants in the specified intervals. See [Selecting a region](#selecting-a-region). |
| `--chromosomes <LIST>`    | all      | Comma-separated chromosome partitions to read (`chr21,chr22`). A chromosome absent from the dataset is an error before any claim or output. Combined with `--variant-list`, both apply: only listed ids on the listed chromosomes, and the list never narrows the chromosome set |
| `--write-mode <MODE>`     | error-if-exists | How existing `sample_set_id`/`chrom` partitions are handled (`error-if-exists`, `overwrite`, `append-skip-existing`) |
| `-d, --description <TEXT>`| -        | Operator description stored on the envelope             |
| `--tags <LIST>`           | -        | Comma-separated tags stored on the envelope             |
| `--sample-ids <BOOL>`  | false    | Include het and hom-alt sample ID lists in output       |
| `--missing-sample-ids <BOOL>`    | false    | Include missing sample ID list (implies `--sample-ids`) |
| `--ref-sample-ids <BOOL>`        | false    | Include hom-ref sample ID list (implies `--sample-ids`) |

### Sample sets

Each sample set is one `sample_set_id` partition in the output. With no sample-set option, the run uses a single `all_samples` set. With `--sample-set` or `--sample-set-config`, the run uses exactly the named sets, in declaration order, and adds `all_samples` only when `--all-samples` is also given. A named set called `all_samples` cannot be combined with `--all-samples`. 

Name each set with `--sample-set ID=FILE`; the id is exactly the partition name, and changing a name changes the output partitions. `--sample-set` entries override or extend `--sample-set-config` entries with the same id, and a config that declares no sample sets is an error. The run metadata records each named set's id and its source file. Per-set `variant_qc` thresholds in a JSONL config are ignored with a warning, because `variant-qc` reports metrics and applies no filter.

### Write modes

`--write-mode` decides each `sample_set_id`/`chrom` partition:

| Mode | Existing partition | Action |
| --- | --- | --- |
| `error-if-exists` (default) | parquet already present | exit with an error; nothing in that partition is replaced |
| `overwrite` | parquet already present | delete the partition directory and write `part-0.parquet` |
| `append-skip-existing` | parquet already present | leave the partition unchanged |

`append-skip-existing` is how a later run adds a sample set, or a chromosome, without rewriting pairs that already exist. A per-chromosome job passes `--chromosomes chr21` and does not need a variant list: the reader skips every other `chrom=` directory in the ROAR dataset. Under that mode each requested chromosome is claimed before genotypes are read, under `sample_set_id=<id>/chrom=<chrom>/`, with the same `.claim` marker as `convert`. A second writer on a claimed chromosome fails.

### Selecting a region

`--region chr6:28510120-33480577` restricts the report to variants whose stored
chromosome and position fall within a 1-based, inclusive interval. Pass several
intervals separated by commas, or pass a file such as `--region regions.txt`.
The file can contain comma-separated intervals on each line; blank lines and
`#` comments are skipped. With `--variant-list`, a variant must satisfy both.

The reader prunes row groups by position and drops decoded rows outside every
interval before computing metrics. Those rows do not count as processed
variants. The [run metadata](#run-metadata) records the resolved intervals.

## Outputs

### Output Format

Per-variant metrics are written as a Hive dataset, one partition per sample set and chromosome:

```text
{output}/sample_set_id=<id>/chrom=<chrom>/part-<n>.parquet
```

`sample_set_id` and `chrom` live in the path, matching the ROAR genotype layout. `chrom` is the chromosome directory the variant was read from.

In-file columns:
`genetic_entity_id, n_het, n_hom_alt, n_hom_ref, n_missing, n_not_missing, ac, aaf, maf, mac, hwe_pvalue`

The sample-id list columns (`het_sample_ids`, `hom_alt_sample_ids`, `missing_sample_ids`, `hom_ref_sample_ids`) are always in the file schema and null when the matching flag is off, so the file schema is the same whether or not those lists are populated. `--sample-ids` fills the het and hom-alt lists. `--missing-sample-ids` fills `missing_sample_ids`. `--ref-sample-ids` fills `hom_ref_sample_ids`. Either flag also turns on `--sample-ids`, so the het and hom-alt lists are filled too.

**Note:** Sample ID list columns can produce large output, especially `--ref-sample-ids` on rare variants (most samples are hom-ref) or `--sample-ids` on common variants (many carriers). Combine with `--variant-list` to restrict to variants of interest.

### Calculated Metrics

| Metric          | Description                                  |
| --------------- | -------------------------------------------- |
| `n_het`         | Number of heterozygous samples               |
| `n_hom_alt`     | Number of alternate homozygous samples       |
| `n_hom_ref`     | Number of reference homozygous samples       |
| `n_missing`     | Number of samples with missing genotypes     |
| `n_not_missing` | Number of samples with valid genotypes       |
| `ac`            | Allele count (n_het + 2*n_hom_alt)           |
| `aaf`           | Alternate allele frequency                   |
| `maf`           | Minor allele frequency                       |
| `mac`           | Minor allele count                           |
| `hwe_pvalue`    | Hardy-Weinberg equilibrium test (if enabled) |

## Run metadata

Variant QC writes `{output}/metadata/variant_qc_run__{run_id}.jsonl`. Use it to
check the inputs and how many variants were processed, or to distinguish
partitions written by this run from those it skipped.

See the [variant QC JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/variant_qc_run_metadata.schema.json),
the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json),
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

`VariantQcResults` reads both the per-variant table and the run metadata.
`sample_set_id` and `chrom` are partition columns, so filtering on them opens
only the matching files:

```python
from empiroar.results import VariantQcResults, chroms, sample_sets

qc = VariantQcResults.from_path("results/qc")  # or VariantQcResults.from_run(handle)

view = qc.results.filter(sample_sets("EUR") & chroms("chr21"))
for rec in view.to_records(limit=5):
    print(rec.genetic_entity_id, rec.maf, rec.hwe_pvalue)

df = view.to_pandas()                             # needs empiroar[pandas]

for meta in qc.metadata.to_records():
    print(meta.run_id, meta.status)
```

The reader API shared by every tool is described in
[Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **Run fails because a partition exists:** the default write mode is
  `error-if-exists`. Pass `--write-mode overwrite`, or
  `append-skip-existing` to keep existing partitions. See
  [Write modes](#write-modes).
- **A second job on the same chromosome fails:** under
  `append-skip-existing` each chromosome is claimed by one writer.
- **`all_samples` rejected:** a named set called `all_samples` cannot be
  combined with `--all-samples`. See [Sample sets](#sample-sets).
- **Very large output:** sample ID list columns grow with carriers or
  hom-ref samples. Restrict with `--variant-list`.

## See also

- [`variant-filter`](variant-filter.md) — drop variants and samples by QC thresholds.
- [`sample-qc`](sample-qc.md) — per-sample metrics over the same genotypes.
- [`gwas`](gwas.md) — the sample-set JSONL format shared with `--sample-set-config`.
- [Python API](python-api/core.md) — configs, running tools, and the shared results reader.
