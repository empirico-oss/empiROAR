# `king`: KING-robust kinship

Estimate kinship between pairs of samples and optionally select a maximal
set of unrelated samples using the KING-robust between-family estimator.

The method follows Manichaikul et al. 2010 and provides analyses similar to
PLINK 2 `--make-king-table` / `--make-king` / `--king-cutoff`. Results are
written as Parquet files.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset (autosomes) |
    | **Outputs** | Kinship table `king/` · *optional* matrix `king_matrix/` · *optional* unrelated-sample selection `king_cutoff/` · run log. No run metadata file. |
    | **Comes before** | [`wgr`](wgr.md) and [`gwas`](gwas.md) (to choose unrelated samples) |
    | **Comes after** | [`convert`](convert.md), usually [`variant-filter`](variant-filter.md) or [`ld-prune`](ld.md#ld-pruning-ld-prune) |
    | **Python** | `empiroar.core.KingConfig` (no typed results reader) |
    | **Estimator** | [KING-robust, Manichaikul et al. (2010)](https://doi.org/10.1093/bioinformatics/btq559) |
    | **Table compatibility check** | Raw genotype counts and released PLINK 2 `--make-king-table counts` output on synthetic fixtures |

!!! note "Feature gate"
    The standard CLI build includes `king`. For a custom build with reduced
    features, enable the `pca` feature to include this command.

## Quick start

=== "CLI"

    ```bash
    empiroar king \
        --genetic-data data/genotypes.roar \
        --output results/king/ \
        --king-table-filter 0.0442
    ```

=== "Python"

    ```python
    from empiroar.core import KingConfig

    KingConfig("data/genotypes.roar", "results/king/", king_table_filter=0.0442).run()
    ```

This writes pairs with kinship of at least `0.0442`, the threshold for
3rd-degree relationships, to `results/king/king/sample_set_id=all_samples/`.

## Common tasks

### Get a list of unrelated samples

=== "CLI"

    ```bash
    empiroar king \
        --genetic-data data/genotypes.roar \
        --output results/king/ \
        --make-king-table=false \
        --king-cutoff 0.0884
    ```

=== "Python"

    ```python
    KingConfig(
        "data/genotypes.roar",
        "results/king/",
        make_king_table=False,
        king_cutoff=0.0884,
    ).run()
    ```

`king_cutoff/` records whether each sample was kept. With a cutoff of
`0.0884`, no pair of kept samples has estimated kinship above that value,
excluding inferred 2nd-degree or closer relationships.

### Write the full kinship matrix

=== "CLI"

    ```bash
    empiroar king \
        --genetic-data data/genotypes.roar \
        --output results/king/ \
        --make-king
    ```

=== "Python"

    ```python
    KingConfig("data/genotypes.roar", "results/king/", make_king=True).run()
    ```

The full matrix is limited to 20,000 samples. See [Options](#options) for filtered and cutoff-only analyses.

### Restrict to a cohort

=== "CLI"

    ```bash
    empiroar king \
        --genetic-data data/genotypes.roar \
        --output results/king/ \
        --sample-list eur_samples.txt \
        --sample-set-id eur \
        --king-table-filter 0.0442
    ```

=== "Python"

    ```python
    KingConfig(
        "data/genotypes.roar",
        "results/king/",
        sample_list="eur_samples.txt",
        sample_set_id="eur",
        king_table_filter=0.0442,
    ).run()
    ```

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | Roar dataset, local or `gs://`. Only autosomal variants are analyzed. |
| Samples | `--sample-list` / `sample_list` | FAM (column 2) or one id per line |
| Variants | `--variants` / `variants` | One variant ID per line, typically from an LD-pruned set. |

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores.

### Required options

| Option | Description |
| --- | --- |
| `--genetic-data <PATH>` | ROAR genotype dataset. |
| `-o, --output <PATH>` | Directory for the kinship table and optional matrix and unrelated-sample selection. |

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-t, --threads <NUM>` | all CPUs | Number of analysis threads. |
| `--make-king-table` | `true` | Write pairwise kinship estimates to `king/`. Set to `false` to omit this table. |
| `--make-king` | `false` | Write the kinship matrix to `king_matrix/`, with each sample pair listed once. Limited to 20,000 samples. |
| `--king-cutoff <F>` | unset | Select unrelated samples so no retained pair has kinship above this value. Write each sample's selection status to `king_cutoff/`. See [Choosing a kinship cutoff](#choosing-a-kinship-cutoff). |
| `--king-table-filter <F>` | unset | Minimum kinship to include in the pairwise table. For more than 20,000 samples, set this or `--king-cutoff` and leave `--make-king` off. |
| `--king-memory-mib <MIB>` | auto | Memory budget in MiB for filtered or cutoff-only analyses when `--make-king` is off. Automatically uses 25% of detected RAM, with a 2048 MiB minimum capped at available RAM. The run stops if the budget is insufficient. |
| `--counts` | `false` | Report genotype counts instead of proportions of jointly non-missing variants. |
| `--rel-check` | `false` | Restrict the pairwise table to samples with the same family ID (FID). |
| `--concordance-check` | `false` | Restrict the pairwise table to samples with the same individual ID (IID), even if their family IDs differ. |
| `--block-size <NUM>` | `10000` | Number of variants loaded per block. |
| `--sample-set-id <ID>` | `all_samples` | Sample-set label used in output directory names. |
| `--sample-list <FILE>` | all samples | FAM (column 2, the individual id) or one id per line |
| `--target-chromosomes <CSV>` | autosomes in the dataset | Comma-separated chromosomes to analyze, for example `chr21,chr22`. Only autosomes are used. |
| `--variants <FILE>` | all markers | File listing variants to analyze, one variant ID per line. |
| `--write-mode <MODE>` | `error-if-exists` | How to handle existing result partitions: `error-if-exists`, `overwrite`, or `append-skip-existing`. |
| `-d, --description <TEXT>`, `--tags <CSV>` | - | Accepted for consistency with other tools. KING writes no run record, so neither is stored. |

`--rel-check` and `--concordance-check` cannot be combined. Sample IDs containing
a space or tab are read as `FID IID`; otherwise, the full ID is used for both
FID and IID. Underscores do not split an ID.

### How the filtered scan counts pairs

The estimator is the same in filtered and unfiltered runs. The filtered
engine scores pairs in stripes, using 20 bytes per pair in the active stripe.
At a site dominated by one genotype (including heterozygous or missing), it
represents each sample as the common genotype plus a difference. Joint calls,
heterozygotes on each side among those calls, shared heterozygotes and opposite
homozygotes can each be counted by products of genotype indicators. The common
part is counted once per site; only pairs where **both** samples differ from
the common genotype need a pair-specific update. Other sites use dense bit
planes. The memory planner accounts for the planes, stored exceptions and
per-sample adjustments before sizing the stripe. The packed counts support
up to 4,294,967,295 autosomal variants per filtered run.

### Choosing a kinship cutoff

`--king-cutoff <F>` selects a subset of samples by removing samples until no
retained pair has an estimated kinship **greater than** `F`. A pair exactly at
the cutoff is allowed. Lower cutoffs exclude more distant relationships and
can leave fewer samples. The selection is greedy, so it is not guaranteed to
retain the largest possible number of samples.

The relationship ranges below help interpret the cutoff (Manichaikul et al.
2010, Table 1). These are inference ranges, not definitive pedigree assignments.

| Relationship | Expected kinship | Inference cut-point |
| --- | --- | --- |
| Duplicate / monozygotic twin | `0.5` | `> 0.354` |
| 1st-degree (parent–offspring, full sib) | `0.25` | `(0.177, 0.354]` |
| 2nd-degree | `0.125` | `(0.0884, 0.177]` |
| 3rd-degree | `0.0625` | `(0.0442, 0.0884]` |
| Unrelated | `~0` (may be slightly negative) | `<= 0.0442` |

For example, `--king-cutoff 0.0884` excludes pairs inferred to be second-degree
relatives or closer from the retained set; `0.0442` also excludes inferred
third-degree pairs. `0.354` targets duplicate samples and monozygotic twins.
At least one sample from each pair above the cutoff is removed.

Selection status is written to `king_cutoff/`. This option selects samples;
`--king-table-filter` instead controls which pairs appear in the kinship table.

## Outputs

Results are grouped in directories named `sample_set_id=<ID>/`, with data in
`part-00000000.parquet`. The sample-set label is stored in the directory path,
not as a column in the file.

### Table (`king/`)

Columns: `fid1`, `iid1`, `fid2`, `iid2`, `i`, `j`, `nsnp`, `hethet`, `ibs0`,
`het1_hom2`, `het2_hom1`, `kinship`. Each row describes one sample pair:
sample 1 has index `j`, and sample 2 has index `i`, with `j < i`.
Genotype counts are reported as `Float64` proportions unless `--counts` is
set, which writes `UInt64` counts. `nsnp` is always a count.

### Matrix (`king_matrix/`)

Columns: `iid1`, `iid2`, `i`, `j`, `kinship`. Includes every sample pair once,
without applying `--king-table-filter`.

### Cutoff (`king_cutoff/`)

Columns: `iid`, `fid`, `kept`. Use rows where `kept` is true as the unrelated
sample selection.

## Run metadata

`king` writes a run log but no run metadata file.

## Working with results

Scan the Parquet results with Polars. `king` does not
currently provide a typed results reader:

```python
import polars as pl

pairs = pl.scan_parquet("results/king/king/", hive_partitioning=True)
related = pairs.filter(pl.col("kinship") > 0.0884).collect()

kept = (
    pl.scan_parquet("results/king/king_cutoff/", hive_partitioning=True)
    .filter(pl.col("kept"))
    .select("iid")
    .collect()
    .get_column("iid")
    .to_list()
)
```

## Limits & troubleshooting

- **Refused above 20,000 samples:** leave `--make-king` off and set
  `--king-table-filter` or `--king-cutoff`, or select fewer samples with
  `--sample-list`.
- **Out of memory budget:** use an LD-pruned variant set, select fewer variants
  with `--variants`, or increase `--king-memory-mib`. The error reports the
  memory required.
- **`NaN` or `-inf` kinship:** the kinship denominator is zero, so no finite
  estimate is available.

## See also

- [`grm`](grm.md): genetic relatedness matrix
- [`pca`](pca.md): population structure
- [Manichaikul et al. (2010), KING](https://doi.org/10.1093/bioinformatics/btq559): the KING-robust kinship estimator and relationship inference thresholds.
- [Chang et al. (2015), *Second-generation PLINK*](https://doi.org/10.1186/s13742-015-0047-8): the software used as the external comparison tool.
- [PLINK 2 KING commands](https://www.cog-genomics.org/plink/2.0/distance#make_king) and [`.kin0` column definitions](https://www.cog-genomics.org/plink/2.0/formats#kin0): the command and file-format references used for output comparisons, not a specification of empiROAR's sparse counting algorithm.
