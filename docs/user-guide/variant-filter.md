# `variant-filter`: filter variants and samples

Write a new ROAR dataset from an existing one, keeping only the samples and
variants that pass sample lists and variant QC thresholds.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · *optional* sample lists · *optional* variant list |
    | **Outputs** | ROAR dataset (`chrom=` partitioned Parquet + `metadata.json` with filter provenance) · run log. No run metadata file. |
    | **Comes before** | [`king`](king.md) · [`pca`](pca.md) · [`wgr`](wgr.md) · [`gwas`](gwas.md) |
    | **Comes after** | [`convert`](convert.md) · [`variant-qc`](variant-qc.md) · [`king`](king.md) (to drop related samples) |
    | **Python** | `empiroar.core.VariantFilterConfig` → `empiroar.results.RoarDataset` |

## Quick start

=== "CLI"

    ```bash
    empiroar variant-filter \
        --input full_dataset \
        --output filtered_dataset \
        --include-samples european_samples.txt \
        --min-mac 20
    ```

=== "Python"

    ```python
    from empiroar.core import VariantFilterConfig
    from empiroar.results import RoarDataset

    handle = VariantFilterConfig(
        "full_dataset",
        "filtered_dataset",
        include_samples="european_samples.txt",
        min_mac=20,
    ).run()
    filtered = RoarDataset.from_run(handle)
    ```

This writes a ROAR dataset with the listed samples and the variants with minor
allele count of at least 20 to `filtered_dataset/`. See [Outputs](#outputs)
for the filter provenance it records.

## Common tasks

### Filter to specific samples

=== "CLI"

    ```bash
    empiroar variant-filter \
        -i full_dataset \
        -o european_subset \
        --include-samples european_samples.txt
    ```

=== "Python"

    ```python
    VariantFilterConfig(
        "full_dataset",
        "european_subset",
        include_samples="european_samples.txt",
    ).run()
    ```

### Remove related samples

=== "CLI"

    ```bash
    empiroar variant-filter \
        -i full_dataset \
        -o unrelated \
        --exclude-samples related_samples.txt
    ```

=== "Python"

    ```python
    VariantFilterConfig(
        "full_dataset",
        "unrelated",
        exclude_samples="related_samples.txt",
    ).run()
    ```

A [`king --king-cutoff`](king.md#get-a-list-of-unrelated-samples) run gives
the samples to keep or drop.

### Keep variants above a minor allele count

=== "CLI"

    ```bash
    empiroar variant-filter \
        -i full_dataset \
        -o common_variants \
        --min-mac 20
    ```

=== "Python"

    ```python
    VariantFilterConfig("full_dataset", "common_variants", min_mac=20).run()
    ```

### Keep the variants an ld-prune run retained

=== "CLI"

    ```bash
    empiroar variant-filter \
        -i full_dataset \
        -o pruned \
        --variant-list prune_out
    ```

=== "Python"

    ```python
    VariantFilterConfig("full_dataset", "pruned", variant_list="prune_out").run()
    ```

`prune_out` is an `ld-prune` output root, or one `sample_set_id=` partition of
it. See [Variant list](#variant-list).

### Combine sample and variant filters

=== "CLI"

    ```bash
    empiroar variant-filter \
        -i full_dataset \
        -o filtered \
        --include-samples cases.txt \
        --min-maf 0.01 \
        --max-missing 0.05
    ```

=== "Python"

    ```python
    VariantFilterConfig(
        "full_dataset",
        "filtered",
        include_samples="cases.txt",
        min_maf=0.01,
        max_missing=0.05,
    ).run()
    ```

Use `--qc-samples` to compute the QC metrics on a different sample subset. See
[Variant QC Filters](#variant-qc-filters).

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| Genotypes | `-i, --input` / `input` | Roar dataset from [`convert`](convert.md) |
| Samples to keep | `--include-samples` / `include_samples` | FAM (column 2) or one id per line |
| Samples to drop | `--exclude-samples` / `exclude_samples` | FAM (column 2) or one id per line |
| QC samples | `--qc-samples` / `qc_samples` | FAM (column 2) or one id per line |
| Variants | `--variant-list` / `variant_list` | A file of variant ids, an `ld-prune` output root, or one `sample_set_id=` partition of it |
| Regions | `--region` / `region` | Genomic intervals to keep, inline or in a file |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--min-mac` → `min_mac`). `input` and `output` are
the first two positional arguments.

### Required Options

| Option                | Description                      |
| --------------------- | -------------------------------- |
| `-i, --input <PATH>`  | Path to input ROAR dataset. |
| `-o, --output <PATH>` | Path for output filtered dataset. |

### Sample Filtering Options

| Option                     | Description                      |
| -------------------------- | -------------------------------- |
| `--include-samples <FILE>` | Keep only samples listed in file. |
| `--exclude-samples <FILE>` | Remove samples listed in file. |

When both are specified, only listed inclusion samples are retained, and any samples also listed for exclusion are removed.

### Variant QC Filters

| Option                  | Description                                |
| ----------------------- | ------------------------------------------ |
| `--variant-list <PATH>` | Include only these variants: a file of ids, an `ld-prune` output root, or one `sample_set_id=<id>` partition of it (see below). |
| `--region <REGIONS>`    | Include only variants inside these intervals (see below). |
| `--min-mac <N>`         | Minimum minor allele count; variants below this count are removed |
| `--max-mac <N>`         | Maximum minor allele count; variants above this count are removed |
| `--min-maf <F>`         | Minimum minor allele frequency; variants below this frequency are removed |
| `--max-maf <F>`         | Maximum minor allele frequency; variants above this frequency are removed |
| `--max-missing <F>`     | Maximum fraction of missing genotypes per variant (0.0–1.0); variants above this fraction are removed |
| `--min-hwe <F>`         | Minimum Hardy–Weinberg equilibrium p-value; variants below this p-value or without an available HWE p-value are removed |
| `--qc-samples <FILE>`   | Samples used to calculate variant QC metrics. Defaults to the output samples. Listed samples may be outside `--include-samples`, but samples in `--exclude-samples` are excluded from QC. |

### Variant list

`--variant-list` takes one of three values:

- A file of variant ids, one per line (see [Variant List Files](formats.md#variant-list-files)).
- An `ld-prune` output root, e.g. `prune_out`. The `prune.in` files its runs
  recorded are read for every chromosome. The root must hold one sample set.
- One partition of a root, e.g. `prune_out/sample_set_id=eur`. Use this when
  the prune run had several sample sets; a multi-set root is refused with a
  message that lists the partition paths.

The list is resolved before the output is prepared, so a missing path or a
multi-set root fails without touching an `--write-mode overwrite` target. The
run logs one line with the runs read, the id count, and an order-independent
digest of the ids:

```text
variant list --variant-list 'single' for sample set all_samples: run run-a 2 chromosomes; 20 ids, digest 00426c9b2d1eb7b8
```

A list file that names no variant on some of the input's chromosomes gets a
warning naming them. `variant-filter` has no chromosome flag, so pass a list
that covers every chromosome you want to keep. `metadata.json` records the
value you passed as `variant_list_file`; the digest appears only in the log.

Filtering an `ld-prune` root once freezes that variant set: the output dataset
is unaffected by later writes to the `ld-prune` root. See
[Using prune output as a variant list](ld.md#using-prune-output-as-a-variant-list)
for write-mode behavior and the errors for unfinished chromosomes.

### Selecting a region

`--region` accepts comma-separated `chr:start-end` intervals (1-based and
inclusive), or a file containing intervals. Chromosome names are canonicalized
(`6` and `chr6` both work). Blank lines and `#` comments are skipped; a line can
contain several comma-separated intervals.

```bash
empiroar variant-filter -i full_dataset -o mhc --region chr6:28510120-33480577
empiroar variant-filter -i full_dataset -o panel --region regions.txt
```

The reader prunes row groups by their stored position ranges. Within decoded
row groups, rows outside every interval count toward `rejected_by_region`.
With `--variant-list`, a variant must be listed and lie inside an interval.

### Output Options

| Option                     | Default  | Description                    |
| -------------------------- | -------- | ------------------------------ |
| `-t, --threads <NUM>`      | num_cpus | Number of threads              |
| `-d, --description <TEXT>` | -        | Description for output dataset |
| `--rows-per-batch <N>`     | 1000     | Rows per parquet batch         |
| `--batches-per-file <N>`   | 10       | Batches per parquet file       |
| `--genotype-compression <CODEC>` | zstd | Codec for the `genotypes` column: `zstd`, `uncompressed`, `snappy`. See [Parquet writer settings](formats.md#parquet-writer-settings) |
| `--write-mode <MODE>`      | error-if-exists | Output conflict handling (`error-if-exists`, `overwrite`, `append-skip-existing`) |
| `--resource-profile` | false | Enable lightweight resource profiling |
| `--resource-profile-interval <SECS>` | 10.0 | Sampling interval (seconds) when profiling is enabled |
| `--resource-profile-output-timeseries <PATH>` | - | Parquet file for the full time series of resource-usage measurements. |

`append-skip-existing` in `variant-filter` is chromosome-partition scoped: if output already contains files for `chrom=<X>`, new rows for that chromosome are skipped.

## Outputs

### Output Format

Creates a new ROAR dataset with `metadata.json` including full filter provenance.

#### `metadata.json` schema (`variant-filter`)

`variant-filter` writes standard dataset metadata plus filter provenance and run metrics:

```json
{
  "total_sample_count": 12345,
  "total_entity_count": 67890,
  "sample_ids": ["sample_1", "sample_2"],
  "description": "Filtered dataset",
  "file_mappings": [
    {
      "chrom": "chr1",
      "min_pos": 1000,
      "max_pos": 2000,
      "file_path": "chrom=chr1/part-0.parquet"
    }
  ],
  "package_version": "0.3.0",
  "last_updated_utc": "2026-05-01T12:00:00Z",
  "duration_seconds": 42.37,
  "resource_profile": {
    "mem_resident_min_gib": 1.23,
    "mem_resident_max_gib": 2.34,
    "mem_resident_mean_gib": 1.78,
    "cpu_min_pct": 12.0,
    "cpu_max_pct": 790.0,
    "cpu_mean_pct": 412.0
  },
  "filter_provenance": {
    "source_path": "full_dataset",
    "original_sample_count": 20000,
    "filtered_sample_count": 12345,
    "include_samples_file": "european_samples.txt",
    "include_samples_count": 13000,
    "exclude_samples_file": null,
    "exclude_samples_count": null,
    "variant_qc_criteria": {
      "min_mac": 20,
      "max_mac": null,
      "min_maf": 0.01,
      "max_maf": null,
      "max_missing": 0.05,
      "min_hwe": null,
      "variant_list_file": null,
      "variant_list_count": null,
      "regions": ["chr1:1-5000000"]
    },
    "qc_samples_file": null,
    "variant_filter_stats": {
      "total_input": 1000000,
      "passed": 67890,
      "rejected_by_invalid_id": 0,
      "rejected_by_variant_list": 0,
      "rejected_by_mac": 120000,
      "rejected_by_maf": 700000,
      "rejected_by_missingness": 111000,
      "rejected_by_hwe": 0,
      "rejected_by_region": 1100
    },
    "filtered_at_utc": "2026-05-01T12:00:00Z",
    "package_version": "0.3.0"
  }
}
```

#### Field descriptions

- `duration_seconds`: total wall-clock runtime for the command.
- `resource_profile`: summary of process RSS memory and CPU over sampled points; `null` when profiling is disabled.
- `filter_provenance`: reproducibility record of input, sample filters, QC thresholds, and rejection counters.
- `variant_filter_stats`: per-reason counts for variants removed by the configured filters. `rejected_by_invalid_id` is always 0.
- `variant_filter_stats.rejected_by_region`: decoded rows outside every interval. Pruned row groups do not contribute to this count. Older metadata reads as zero.
- `variant_qc_criteria.regions`: canonical `chr:start-end` intervals, present when a region was specified.
- `file_mappings`: chromosome/position ranges mapped to parquet part files, used for efficient downstream reads.

## Run metadata

`variant-filter` does not write a run metadata file. It records filter
provenance in the output dataset's [`metadata.json`](#metadatajson-schema-variant-filter).

## Working with results

`RoarDataset.summary` reads the dataset's `metadata.json`. The filter provenance is not
on the typed record, so read it from the file:

```python
import json
from upath import UPath
from empiroar.results import RoarDataset

dataset = RoarDataset.from_path("filtered_dataset")   # or RoarDataset.from_run(handle)
summary = dataset.summary
print(summary.total_sample_count, summary.total_entity_count)

# Inspect exactly which IDs variant-filter retained, without reading genotypes.
retained = dataset.variants.to_polars(columns=["genetic_entity_id"])

raw = json.loads(UPath("filtered_dataset/metadata.json").read_text())
raw["filter_provenance"]["variant_filter_stats"]
```

Region selection, filtering, sorting and conversion to Arrow, pandas, Polars and
Spark are described in [Working with results](convert.md#working-with-results).

Pass the reader, rather than its path, to the next tool so the downstream
config records which run produced its input. See
[Python API](python-api/core.md#chain-one-tool-into-the-next).

## How it works

### Concurrent writes to a shared output prefix

`variant-filter` uses the same claim and compare-and-swap mechanism as `convert`, so concurrent
writes to one output prefix either merge cleanly or **fail loud**; they never silently corrupt
output. The mechanism, the write-mode behaviour under concurrency, and the supported filesystems
are described in [Concurrent multi-process convert](convert.md#write-mode-behavior-under-concurrency).

`variant-filter` has no `--chromosomes` or dedicated chromosome fan-out mode.
The claim guard makes a second writer on the same chromosome fail cleanly.
`--write-mode overwrite` clears the output directory (except `logs/`) before
writing and is single-writer only; two overwriters on one prefix are unsafe.
The input and output roots must be separate trees, in every `--write-mode`.
An output that equals the input, aliases it (including `./` and a symlink),
contains it, or sits inside it is refused before anything is cleared or
written. Write the filtered dataset to a different `--output`.

## Limits & troubleshooting

- **A second writer fails with `chromosome <x> already being written by another process`:**
  another `variant-filter` holds that chromosome's `.claim`. `variant-filter`
  does not support concurrent writes to the same chromosome.
- **A re-run under `append-skip-existing` errors on existing claims:** the claims
  persist even after success. Use a fresh output prefix to avoid existing claims.
- **`filter_provenance` does not match a chromosome's settings:** several
  writers committed to one prefix with different filters. See below.

### Semantics and caveats

- **Filter provenance is last-writer-wins.** `metadata.json` holds a single `filter_provenance`
  record, so with several processes on one prefix it is whichever writer committed last. It is
  unambiguous only when every writer applied the **same** filters; do not use it to tell
  per-chromosome filter settings apart.

## See also

- [`convert`](convert.md): filter while converting PLINK or ROAR input
- [`variant-qc`](variant-qc.md): compute the per-variant QC metrics before choosing thresholds
- [`king`](king.md): find related samples to exclude
- [Python API](python-api/core.md): run and chain tools from Python
