# `sample-qc`: per-sample quality control metrics

Computes per-sample quality metrics with the column names and definitions of
Hail's [`hl.sample_qc`](https://hail.is/docs/0.2/methods/genetics.html#hail.methods.sample_qc).
Every sample set is evaluated in one pass over the genotypes.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · *optional* sample subset files · *optional* variant list |
    | **Outputs** | Hive-partitioned Parquet (`sample_set_id=`) · run metadata file |
    | **Comes before** | [`variant-filter`](variant-filter.md) (drop failing samples) · [`king`](king.md), [`pca`](pca.md), [`gwas`](gwas.md) |
    | **Comes after** | [`convert`](convert.md) |
    | **Python** | `empiroar.core.SampleQcConfig` → `empiroar.results.SampleQcResults` |
    | **Reference method** | Hail `hl.sample_qc` column names and definitions (see [Metrics](#metrics) for the multiallelic caveat) |

## Quick start

=== "CLI"

    ```bash
    empiroar sample-qc \
        --genetic-data data/genotypes \
        --output results/sample_qc
    ```

=== "Python"

    ```python
    from empiroar.core import SampleQcConfig
    from empiroar.results import SampleQcResults

    handle = SampleQcConfig("data/genotypes", "results/sample_qc").run()
    results = SampleQcResults.from_run(handle)
    ```

This writes one row per sample under
`results/sample_qc/sample_set_id=all_samples/`. See [Outputs](#outputs) for the
columns and [Working with results](#working-with-results) to read them back.

## Common tasks

### QC all samples and ancestry subsets in one pass

=== "CLI"

    ```bash
    empiroar sample-qc \
        --genetic-data data/genotypes \
        --output results/sample_qc \
        --all-samples \
        --sample-set eur=samples_eur.txt \
        --sample-set afr=samples_afr.txt
    ```

=== "Python"

    ```python
    SampleQcConfig(
        "data/genotypes",
        "results/sample_qc",
        all_samples=True,
        sample_set={"eur": "samples_eur.txt", "afr": "samples_afr.txt"},
    ).run()
    ```

Each `--sample-set` becomes its own sample set, named with the id written
on the flag. The file is FAM (column 2, the individual id) or one id per
line; see [Sample Files](formats.md#sample-files). `n_singleton` is computed
within each set. See [Metrics](#metrics).

### Restrict to a curated variant set on two chromosomes

=== "CLI"

    ```bash
    empiroar sample-qc \
        --genetic-data data/genotypes \
        --output results/sample_qc \
        --variant-list high_quality_sites.txt \
        --chromosomes chr21,chr22
    ```

=== "Python"

    ```python
    SampleQcConfig(
        "data/genotypes",
        "results/sample_qc",
        variant_list="high_quality_sites.txt",
        chromosomes="chr21,chr22",
    ).run()
    ```

`call_rate` and the other counts are over the variants this run evaluated.

### Add a sample set to an existing output

=== "CLI"

    ```bash
    # Existing sample sets are not recomputed
    empiroar sample-qc \
        --genetic-data data/genotypes \
        --output results/sample_qc \
        --all-samples \
        --sample-set sample_set_2=new_batch.txt \
        --write-mode append-skip-existing
    ```

=== "Python"

    ```python
    # Existing sample sets are not recomputed
    SampleQcConfig(
        "data/genotypes",
        "results/sample_qc",
        all_samples=True,
        sample_set={"sample_set_2": "new_batch.txt"},
        write_mode="append-skip-existing",
    ).run()
    ```

See [Write modes](#write-modes).

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | Roar dataset from [`convert`](convert.md) |
| Sample sets | `--sample-set` / `sample_set` | Repeatable `ID=FILE` on the CLI; a dict from IDs to file paths in Python |
| Variants | `--variant-list` / `variant_list` | One variant ID per line |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

### Required Options

| Option                  | Description                            |
| ----------------------- | -------------------------------------- |
| `--genetic-data <PATH>` | Path to ROAR parquet directory. |
| `-o, --output <PATH>`   | Output directory for sample-QC results. |

### Options

| Option                          | Default         | Description |
| ------------------------------- | --------------- | ----------- |
| `-t, --threads <NUM>`           | num_cpus        | Number of threads |
| `--batch-size <NUM>`            | 10000           | Variants per planned read block |
| `--all-samples`                 | see description | Add an `all_samples` set. Implied when no `--sample-set` is given |
| `--sample-set <ID>=<FILE>`      | -               | Named sample set (repeatable). `ID` is the output `sample_set_id`. The file is FAM (column 2) or one id per line; see [Sample Files](formats.md#sample-files) |
| `--variant-list <FILE>`         | -               | Only evaluate variants listed in file |
| `--chromosomes <LIST>`          | all             | Comma-separated chromosome partitions to read (`chr21,chr22`). A chromosome absent from the dataset is an error |
| `--sample-qc-memory-mib <MIB>`  | auto            | Memory budget for the per-thread accumulators; see [Memory](#memory) |
| `--write-mode <MODE>`           | error-if-exists | How an existing `sample_set_id` partition is handled (`error-if-exists`, `overwrite`, `append-skip-existing`) |
| `-d, --description <TEXT>`      | -               | Operator description stored on the envelope |
| `--tags <LIST>`                 | -               | Comma-separated tags stored on the envelope |

Name each set with `--sample-set ID=FILE`; the partition name is exactly that id. There is no
`--sample-set-config`: a variant-qc JSONL cannot be passed here. A named set that matches nobody fails before any partition
directory is created. The error quotes the set id, the path, and one id from
the file and one id from the dataset. A partial miss is a warning; the run
continues with the ids that matched.

### Write modes

`--write-mode` is decided per `sample_set_id` partition before any genotype is
read. Under `append-skip-existing`, sample sets with existing Parquet results are
skipped. If every requested set is skipped, no genotypes are read. Check the
[run metadata](#run-metadata) for the skipped sets.

## Outputs

### Output Format

Per-sample metrics are written as a Hive dataset, one partition per sample set:

```text
{output}/sample_set_id=<id>/part-<n>.parquet
```

In-file columns, in order:
`sample_id, call_rate, n_called, n_not_called, n_hom_ref, n_het, n_hom_var, n_non_ref, n_singleton, n_snp, n_insertion, n_deletion, n_transition, n_transversion, n_star, r_ti_tv, r_het_hom_var, r_insertion_deletion`

### Metrics

One row per sample per sample set. `n_variants` below is the number of
variants the run evaluated (after `--variant-list` and `--chromosomes`).

| Column | Definition |
| --- | --- |
| `call_rate` | `n_called / n_variants`; null when no variant was evaluated |
| `n_called` | Variants with a non-missing call for the sample |
| `n_not_called` | Variants with a missing call |
| `n_hom_ref` | Homozygous reference calls |
| `n_het` | Heterozygous calls |
| `n_hom_var` | Homozygous alternate calls |
| `n_non_ref` | `n_het + n_hom_var` |
| `n_singleton` | Het calls on variants whose alternate allele count **within the sample set** is exactly 1 |
| `n_snp` | `n_transition + n_transversion` |
| `n_insertion`, `n_deletion` | Alternate allele copies on insertion / deletion variants |
| `n_transition`, `n_transversion` | Alternate allele copies on transition / transversion SNPs |
| `n_star` | Alternate allele copies on `*` (spanning deletion) alleles |
| `r_ti_tv` | `n_transition / n_transversion` |
| `r_het_hom_var` | `n_het / n_hom_var` |
| `r_insertion_deletion` | `n_insertion / n_deletion` |

Ratios are null when the denominator is 0. Allele counts are per copy:
a heterozygous call contributes 1 alternate allele, and a homozygous alternate
call contributes 2.

Allele classes follow Hail's `numeric_allele_type`, applied to the stored
`ref`/`alt`:

- Equal-length alleles over `ACGTNM` that differ at one position are a SNP.
  A↔G and C↔T are transitions; every other substitution is a transversion.
  Equal-length alleles that differ at more than one position (MNPs) count in
  no class.
- `ref` shorter than `alt`, same first base, `alt` ending in `ref[1:]`, is an
  insertion; the mirror case is a deletion. Other indels (complex) count in
  no class.
- `*` is a star allele. Symbolic alleles (`<DEL>`, breakends) count in no class.

Each ROAR row is biallelic, so a multiallelic site converted with the default
`--vcf-multiallelic split` contributes one row per alternate allele. Hail
evaluates the unsplit site once. Split the Hail input with
`hl.split_multi_hts` before comparing. VCF ingest refuses or drops `*` alternates,
so `n_star` is 0 on VCF-derived datasets.

`n_singleton` is relative to each sample set: a variant seen once in a subset
but twice in the full cohort is a singleton for the subset only. This matches
running Hail's `sample_qc` on the subset's matrix table.

## Run metadata

Sample QC writes `{output}/metadata/sample_qc_run__{run_id}.jsonl`. Use it to
check how many variants were evaluated, which sample sets were skipped, and
what memory plan the run used.

See the [sample QC JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/sample_qc_run_metadata.schema.json),
the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json),
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

`SampleQcResults` reads both the per-sample table and the run metadata:

```python
from empiroar.core import SampleQcConfig
from empiroar.results import SampleQcResults

handle = SampleQcConfig("data/genotypes", "results/sample_qc", threads=8).run()
results = SampleQcResults.from_run(handle)
for record in results.results.to_records():
    print(record.sample_id, record.call_rate, record.r_het_hom_var)
print(results.metadata.get(handle.run_id).analysis_specific.summary)
```

`sample_set_id` is a partition column, so `results.results.filter(sample_sets("eur"))`
(with `sample_sets` from `empiroar.results`) opens only that set's files. Open an
existing output with `SampleQcResults.from_path("results/sample_qc")`. The
reader API shared by every tool, including DataFrame export, is described in
[Python API](python-api/core.md#working-with-results).

## How it works

### Memory

The run holds `min(threads, budget / slot_bytes)` accumulators, not one per
thread. One accumulator is
`n_samples × (2 × allele_buckets + 2 + n_sample_sets) × 4 + span × 19` bytes,
which is `n_samples × (14 + n_sample_sets) × 4 + span × 19` while there are six
allele buckets. `n_samples` counts the union of the requested sample sets, and
`span` is one past the largest dataset sample index in that union: the bit-sliced
counters cover the whole index range so a subset's dense rows can use them.
Threads beyond that slot count share an accumulator, so the allocated
accumulators stay inside the budget. A dense row can also reuse a scratch buffer
of about `span / 4` bytes that the slot size does not include. The partial
results are summed once at the end.

Without `--sample-qc-memory-mib`, the budget is a quarter of the usable RAM
(cgroup limit or physical memory), at least 2 GiB but never more than usable
RAM. A budget smaller than one accumulator is refused before any genotype is
read. For 500,000 samples and one sample set, one accumulator is about 38 MiB.
A 1,000-sample subset of a 500,000-sample dataset is about 9 MiB, almost all
of it bit-sliced counters.

### Performance

Per variant, the work is proportional to the het, stored-hom and missing calls, capped at one pass
over `span / 64` words, so the most common genotype class is never visited. Rows with at least
`span / 32` stored calls are added 64 samples at a time through bit-sliced counters. On rows stored
with implicit hom-alt coding, hom-alt counts are recovered from per-block variant counts, so no
complement bitmap is built.

## Limits & troubleshooting

- **Memory budget refused:** the budget is smaller than one accumulator.
  Raise `--sample-qc-memory-mib`.
- **Counts differ from Hail on multiallelic sites:** ROAR splits them into
  biallelic rows. Run `hl.split_multi_hts` before comparing. See
  [Metrics](#metrics).
- **`n_star` is always 0:** VCF ingest drops or refuses `*` alternates.
- **Null `call_rate` or ratios:** no variant was evaluated, or the ratio's
  denominator is 0.
- **Run reads nothing:** under `append-skip-existing` every requested sample
  set already exists. See [Write modes](#write-modes).
- **Named set matches nobody:** the error quotes the set id, the path, and
  one id from each side, and no partition directory is created. A partial
  miss is a warning. See [Options](#options).

## See also

- [`variant-qc`](variant-qc.md) — per-variant metrics over the same genotypes.
- [`variant-filter`](variant-filter.md) — drop samples that fail QC.
- [`king`](king.md) — relatedness checks after sample QC.
