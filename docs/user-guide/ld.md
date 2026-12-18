# `ld`, `ld-prune`, `ld-clump`: linkage disequilibrium

Compute linkage disequilibrium (LD) between variants in a ROAR dataset: report
correlated pairs, prune to a near-independent variant set, or clump
association results around independent lead signals. All three stream genotype
blocks from a ROAR dataset with bounded memory and a packed-bitplane SIMD r²
kernel.

| Operation | CLI | Python | Purpose | PLINK analogue |
| --- | --- | --- | --- | --- |
| [Windowed LD report](#quick-start) | `empiroar ld` | `LdConfig(...).run()` | Per-pair r² (and optionally D') for every variant pair inside a genomic window | `--r2-unphased` / `--ld-window*` |
| [LD pruning](#prune-to-a-near-independent-variant-set) | `empiroar ld-prune` | `LdPruneConfig(...).run()` | Retain a near-independent variant set (drop one of any highly-correlated pair) | `--indep-pairwise` |
| [LD clumping](#clump-gwas-results) | `empiroar ld-clump` | `LdClumpConfig(...).run()` | Group associated variants around independent lead signals | `--clump` |

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset (the LD reference) · for `ld-clump`, one p-value source: [`gwas`](gwas.md) results, a PLINK-style association table, or any Parquet dataset |
    | **Outputs** | `ld`: pairs Parquet (one file or `chrom=` shards) · `ld-prune`: `prune.in` / `prune.out` / `clusters.tsv` per sample set and chromosome · `ld-clump`: clumps Parquet, TSV, and a `.clumped` text file per unit · one run metadata file per run |
    | **Comes before** | [`pca`](pca.md), [`grm`](grm.md), and [`king`](king.md) (`ld-prune` gives the near-independent variant set) · fine-mapping and reporting (`ld-clump`) |
    | **Comes after** | [`convert`](convert.md) · [`gwas`](gwas.md) (for `ld-clump`) |
    | **Python** | `empiroar.core.LdConfig` → `empiroar.results.LdPairsResults` · `LdPruneConfig` → `LdPruneResults` · `LdClumpConfig` → `LdClumpResults` |
    | **Reference method** | PLINK `--r2-unphased`, `--indep-pairwise`, and `--clump`. See [LD result columns](#ld-pairs-report) |

Built with the `ld` cargo feature, which is on by default in `empiroar-cli`;
released binaries, the Docker image and wheels include it.

## Quick start

=== "CLI"

    ```bash
    empiroar -t 8 ld \
      --genetic-data data.roar \
      --output ld_pairs.parquet \
      --window-kb 1000 --window-variants 100 --r2 0.2
    ```

=== "Python"

    ```python
    from empiroar.core import LdConfig

    report = LdConfig(
        "data.roar",
        "ld_pairs.parquet",
        window_kb=1000,
        window_variants=100,
        r2=0.2,
        metrics="r2",  # or "r2,dprime"
        threads=8,
    ).run()
    ```

This writes one row per in-window variant pair with r² ≥ 0.2 to
`ld_pairs.parquet`. For each pair, r² is the squared Pearson correlation of hard-call allele counts among samples called at both variants. Request `--metrics r2,dprime` to also report composite D′. That D′ matches PLINK `--r2-unphased`, not `--r2 dprime` or `--r2-phased`. [Outputs](#outputs) for the columns, and
[Working with results](#working-with-results) to read it back.

## Skipping pairs that cannot reach the r² threshold { #r2-bound-skip }

Most variant pairs in an LD window are nowhere near the `--r2` threshold.
Two variants with very different genotype frequencies cannot be highly
correlated: a variant with 10 carriers and one with 10,000 carriers have a
low maximum possible r², whatever the samples are. empiROAR computes that
maximum from each variant's hom-ref, het and hom-alt counts, and skips the
full r² calculation for any pair whose maximum is below `--r2`. A skipped pair
could not have passed the threshold, so skipping never changes the output.

`--r2-bound-skip` (Python `r2_bound_skip`) chooses which pairs can be skipped:

| Mode | Pairs skipped |
| --- | --- |
| `exact` (default) | Pairs where neither variant has missing calls |
| `fast` | Also pairs with missing calls, when a bound that covers every possible value of the missing calls is below `--r2` |
| `off` | None; every pair in the window is computed |

All three modes give the same result as computing every pair. `fast` only adds
skips, and is faster on cohorts with missing calls. On a missing-free cohort
`fast` and `exact` skip the same pairs.

Skipping applies to `ld-prune`, `ld-clump`, and `ld` with an `--r2` threshold
and `--metrics r2`. `ld` computes every pair with `--metrics r2,dprime` or
`--all-by-all`. Each run records its mode in run metadata; `ld-prune` also
records the number of skipped pairs per chromosome as `r2_bound_skipped`.

## Common tasks

### Emit every in-window pair

=== "CLI"

    ```bash
    empiroar -t 8 ld \
      --genetic-data data.roar \
      --output ld_pairs.parquet \
      --all-by-all
    ```

=== "Python"

    ```python
    LdConfig("data.roar", "ld_pairs.parquet", all_by_all=True, threads=8).run()
    ```

`--all-by-all` is an explicit opt-in and the output can be very large. See
[the emit gates](#windowed-ld-report-ld).

### Gate on D'

An `ld` pair is emitted when it clears **any** active gate. Add `--window-dprime`
to keep strongly linked pairs that have low r², for example every pair with
r² >= 0.2 or |D'| >= 0.9:

=== "CLI"

    ```bash
    empiroar -t 8 ld \
      --genetic-data data.roar \
      --output ld_pairs.parquet \
      --metrics r2,dprime --r2 0.2 --window-dprime 0.9
    ```

=== "Python"

    ```python
    LdConfig(
        "data.roar",
        "ld_pairs.parquet",
        metrics="r2,dprime",
        r2=0.2,
        window_dprime=0.9,
        threads=8,
    ).run()
    ```

Two variants of the same idea:

- **D' alone.** Omit `--r2` (Python: leave `r2` at `None`) to
  disable the r² gate and emit any pair with |D'| >= 0.9.
- **Coupled minor alleles.** Replace `--window-dprime 0.9` with
  `--window-dprime-minor 0.9` (Python `window_dprime_minor=0.9`) and drop
  `--r2` (Python: `r2` left at `None`) to keep only pairs whose two
  minor alleles are coupled, with no r² gate. The minor allele follows the
  analyzed subset; see the `--window-dprime-minor` row in
  [Options reference](#windowed-ld-report-ld) and
  [ALT frame vs minor frame](#extended-metrics-signed-ld-and-coupled-alleles).

### Shard a genome-wide report by chromosome

=== "CLI"

    ```bash
    empiroar -t 8 ld \
      --genetic-data data.roar \
      --output ld_pairs/ \
      --r2 0.0 \
      --partition-shard-rows 5000000
    # ld_pairs/chrom=chr1/part-0000.parquet
    # ld_pairs/chrom=chr1/part-0001.parquet
    # ld_pairs/chrom=chr2/part-0000.parquet
    # ...
    # ld_pairs/metadata/ld_run__<run_id>.jsonl
    ```

=== "Python"

    ```python
    from empiroar.core import LdConfig
    from empiroar.results import LdPairsResults

    report = LdConfig(
        "data.roar",
        "ld_pairs/",  # a directory when sharding
        r2=0.0,
        partition_shard_rows=5_000_000,
        threads=8,
    ).run()

    # LdPairsResults reads the sharded directory transparently (it walks every
    # part file), so downstream code is identical to the single-file case.
    pairs = LdPairsResults.from_run(report)
    print(pairs.results.count_rows())
    ```

See [Partitioned output for large window reports](#partitioned-output-for-large-window-reports).

### Report LD around a lead variant

LD emanating from a single named variant (r² and D'):

=== "CLI"

    ```bash
    empiroar -t 8 ld \
      --genetic-data data.roar \
      --output index_pairs.parquet \
      --index-variant chr21:11000:A:T \
      --window-kb 500 --r2 0.0 --metrics r2,dprime
    ```

=== "Python"

    ```python
    from empiroar.core import LdConfig
    from empiroar.results import LdPairsResults

    report = LdConfig(
        "data.roar",
        "index_pairs.parquet",
        index_variant=["chr21:11000:A:T"],
        window_kb=500,
        r2=0.0,
        metrics="r2,dprime",
        # index_region=(10000, 12000),  # optional explicit bp span
        threads=8,
    ).run()

    pairs = LdPairsResults.from_run(report)
    summary = pairs.metadata.get(report.run_id).analysis_specific.summary
    print(summary.index_variants_matched)  # 1 when the id was present
    print(summary.index_variants_missing)  # [] when nothing was dropped

    index_id = "chr21:11000:A:T"
    # The index id can be in either column, so match both:
    for row in pairs.results.to_records():
        if index_id in (row.variant1, row.variant2):
            neighbor = row.variant2 if row.variant1 == index_id else row.variant1
            print(neighbor, row.r2, row.dprime)
    ```

The index variant can be in `variant1` or `variant2`. See
[Index-variant mode](#index-variant-mode) and
[Output layout](#output-layout-single-vs-multiple-index-variants).

Variations on the same recipe:

- **Several lead variants.** `--index-variant` is repeatable and
  comma-separated, and `--index-variant-list FILE` adds ids from a file
  (Python: `index_variant=[...]`, `index_variant_list="more_leads.txt"`).
- **Explicit region.** `--index-region 10000-12000` (Python
  `index_region=(10000, 12000)`) replaces the symmetric window with an inclusive
  bp span on a single chromosome.

### Get signed LD and coupled alleles

All-by-all, signed r² and D' plus coupled alleles:

=== "CLI"

    ```bash
    empiroar -t 8 ld --genetic-data data.roar -o ld_pairs.parquet \
      --metrics r2,dprime --r2 0.0 --extended-metrics
    ```

=== "Python"

    ```python
    LdConfig(
        "data.roar",
        "ld_pairs.parquet",
        metrics="r2,dprime",
        r2=0.0,
        extended_metrics=True,
        threads=8,
    ).run()
    ```

See [Extended metrics](#extended-metrics-signed-ld-and-coupled-alleles) for
what the sign and `phase` mean.

For an index-mode report that joins to GWAS directly, add `--extended-metrics`
to the index run above. The `index_variant` / `neighbor_variant` columns then
remove the need to match both `variant1` and `variant2`:

```python
pairs = LdPairsResults.from_run(report)
for row in pairs.results.to_records():
    # phase is the minor-referenced hap1/hap2 string; aaf1/aaf2 are the
    # per-variant original-ALT subset frequencies (MAF = min(aaf, 1 - aaf)).
    print(row.index_variant, row.neighbor_variant,
          row.r_signed, row.dprime_signed, row.phase, row.aaf1, row.aaf2)
```

### Check a candidate panel for cross-chromosome LD

Cross-chromosome LD within a candidate panel, r2 >= 0.2:

=== "CLI"

    ```bash
    empiroar ld \
      --genetic-data cohort.roar \
      --output icld_pairs.parquet \
      --variant-set-list panel.txt \
      --inter-chrom \
      --r2 0.2
    ```

=== "Python"

    ```python
    LdConfig(
        "cohort.roar",
        "icld_pairs.parquet",
        variant_set_list="panel.txt",
        inter_chrom=True,
        r2=0.2,
    ).run()
    ```

Row order is not deterministic in this mode, and cost grows with the square of
the panel size. See [Inter-chromosomal mode](#inter-chromosomal-mode-inter-chrom).

### Prune to a near-independent variant set

=== "CLI"

    ```bash
    # Whole-genome: omit --prune-mode. greedy (the default) runs one chromosome per thread.
    empiroar -t 8 ld-prune \
      --genetic-data data.roar \
      --output prune_out \
      --r2 0.1 --window-kb 1000 --window-variants 50

    # One chromosome: pass --prune-mode parallel so -t uses the thread pool.
    empiroar -t 8 ld-prune \
      --genetic-data data.roar \
      --output prune_chr21 \
      --target-chromosomes chr21 \
      --prune-mode parallel \
      --r2 0.1 --window-kb 1000 --window-variants 50
    ```

=== "Python"

    ```python
    from empiroar.core import LdPruneConfig

    # Whole-genome: the default greedy mode runs chromosomes in parallel.
    prune = LdPruneConfig(
        "data.roar",
        "prune_out",
        r2=0.1,
        window_kb=1000,
        window_variants=50,
        threads=8,
    ).run()

    # One chromosome: parallel mode can use multiple threads on chr21.
    LdPruneConfig(
        "data.roar",
        "prune_chr21",
        r2=0.1,
        window_kb=1000,
        window_variants=50,
        target_chromosomes=["chr21"],
        prune_mode="parallel",
        threads=8,
    ).run()
    ```

Pass the output root to `pca --variants`, `grm --variants`, or
`variant-filter --variant-list`. See
[Using prune output as a variant list](#using-prune-output-as-a-variant-list).

### Prune common variants in one population or per ancestry

Pruned common-variant set for a single population:

=== "CLI"

    ```bash
    empiroar -t 16 ld-prune --genetic-data data.roar -o prune_out \
      --r2 0.2 --window-kb 500 --window-variants 50 \
      --min-maf 0.01 --include-samples eur_ids.txt
    ```

=== "Python"

    ```python
    from empiroar.core import LdPruneConfig

    prune = LdPruneConfig(
        "data.roar",
        "prune_out",
        r2=0.2,
        window_kb=500,
        window_variants=50,
        min_maf=0.01,
        include_samples="eur_ids.txt",
        threads=16,
    ).run()
    ```

### Prune each ancestry separately

=== "CLI"

    ```bash
    empiroar -t 8 ld-prune --genetic-data data.roar -o prune_out \
      --r2 0.2 --window-kb 500 --window-variants 50 \
      --sample-set eur=eur.fam --sample-set afr=afr.fam
    ```

=== "Python"

    ```python
    LdPruneConfig(
        "data.roar",
        "prune_out",
        r2=0.2,
        window_kb=500,
        window_variants=50,
        sample_set={"eur": "eur.fam", "afr": "afr.fam"},
        threads=8,
    ).run()
    ```

Multi-ancestry: pass `sample_set={"eur": "eur.fam", "afr": "afr.fam"}` (repeatable
`NAME=PATH` overrides) or `sample_set_config="sets.jsonl"` instead of
`include_samples` (the two families are mutually exclusive).

### Build a PCA-ready variant set from PLINK files

=== "CLI"

    ```bash
    # 1. PLINK -> ROAR
    empiroar convert --bed data.bed --bim data.bim --fam data.fam \
      --output data.roar/ --write-mode overwrite

    # 2. LD-prune to a near-independent common-variant set
    empiroar ld-prune --genetic-data data.roar -o prune_out \
      --r2 0.2 --window-kb 500 --window-variants 50 --min-maf 0.01

    # 3. PCA and GRM on the retained variants, read straight from the prune root
    empiroar pca --genetic-data data.roar -o pca_out --variants prune_out
    empiroar grm --genetic-data data.roar -o grm_out --variants prune_out
    ```

=== "Python"

    ```python
    from empiroar.core import ConvertConfig, GrmConfig, LdPruneConfig, PcaConfig
    from empiroar.results import LdPruneResults

    # 1. PLINK -> ROAR
    ConvertConfig(
        "data.roar/",
        bed="data.bed",
        bim="data.bim",
        fam="data.fam",
        write_mode="overwrite",
    ).run()

    # 2. LD-prune to a near-independent common-variant set
    prune = LdPruneConfig(
        "data.roar",
        "prune_out",
        r2=0.2,
        window_kb=500,
        window_variants=50,
        min_maf=0.01,
    ).run()
    meta = LdPruneResults.from_run(prune).metadata.get(prune.run_id)
    sample_sets = meta.analysis_specific.sample_sets
    kept = sample_sets[0].total_kept
    print(
        f"retained {kept} variants under "
        f"prune_out/sample_set_id={sample_sets[0].sample_set_id}/chrom=*/prune.in"
    )

    # 3. PCA and GRM on the retained variants, read straight from the prune root
    PcaConfig("data.roar", "pca_out", variants="prune_out").run()
    GrmConfig("data.roar", "grm_out", variants="prune_out").run()
    ```

The prune run above has one sample set, so the root is enough. With
`--sample-set` / `--sample-set-config` it has one partition per set; pass one,
for example `--variants prune_out/sample_set_id=eur` together with the matching
`--sample-list`. See
[Using prune output as a variant list](#using-prune-output-as-a-variant-list).

### Clump GWAS results

=== "CLI"

    ```bash
    empiroar -t 8 ld-clump \
      --genetic-data ld_reference.roar \
      --gwas-results gwas_out \
      --output clump_out \
      --clump-p1 5e-8 --clump-p2 1e-5 --r2 0.1 --clump-kb 250
    ```

=== "Python"

    ```python
    from empiroar.core import LdClumpConfig

    clump = LdClumpConfig(
        "ld_reference.roar",
        "clump_out",
        gwas_results="gwas_out",  # exactly one of gwas_results / assoc / parquet_results
        clump_p1=5e-8,
        clump_p2=1e-5,
        r2=0.1,
        clump_kb=250,
        threads=8,
    ).run()
    ```

In Python, `gwas_results` also accepts a `GwasResults` reader, which records
which run produced the associations. See
[Python API](python-api/core.md#chain-one-tool-into-the-next).

### Clump a PLINK `.assoc` table

=== "CLI"

    ```bash
    empiroar -t 8 ld-clump --genetic-data ld_reference.roar \
      --assoc results.assoc --clump-id-field SNP --clump-p-field P \
      --output clump_out
    ```

=== "Python"

    ```python
    clump = LdClumpConfig(
        "ld_reference.roar",
        "clump_out",
        assoc="results.assoc",
        clump_id_field="SNP",
        clump_p_field="P",
        threads=8,
    ).run()
    ```

### Clump several phenotypes in one run { #clump-several-phenotypes }

`ld-clump` can clump a few phenotypes in one run. It is not built to clump a
whole phenome in a single call. This example clumps three phenotypes from a
partitioned association dataset and writes Hive output.

=== "CLI"

    ```bash
    empiroar -t 32 ld-clump \
      --genetic-data ld_reference.roar \
      --parquet-results gs://bucket/assoc/ \
      --parquet-variant-id-field variant_id \
      --parquet-p-field p --parquet-chrom-field chrom --parquet-pos-field pos \
      --parquet-effect-size-field beta \
      --parquet-phenotype-field phenotype \
      --phenotype phenA,phenB,phenC \
      --output-layout hive \
      --clump-p1 5e-8 --clump-p2 1e-5 --r2 0.1 --clump-kb 250 \
      --output clumps/
    ```

=== "Python"

    ```python
    from empiroar.core import LdClumpConfig
    from empiroar.results import LdClumpResults

    clump = LdClumpConfig(
        "ld_reference.roar",
        "clumps/",
        parquet_results="gs://bucket/assoc/",
        parquet_variant_id_field="variant_id",
        parquet_p_field="p",
        parquet_chrom_field="chrom",
        parquet_pos_field="pos",
        parquet_effect_size_field="beta",
        parquet_phenotype_field="phenotype",
        phenotype=["phenA", "phenB", "phenC"],
        output_layout="hive",
        clump_p1=5e-8, clump_p2=1e-5, r2=0.1, clump_kb=250,
        threads=32,
    ).run()
    clumps = LdClumpResults.from_run(clump)
    clump_meta = clumps.metadata.get(clump.run_id)
    for u in clump_meta.analysis_specific.units:
        coverage = u.panel_matched_variants / max(u.significant_records, 1)
        print(u.phenotype_id, u.num_clumps, f"panel_coverage={coverage:.2%}")
    ```

`--phenotype` and `--phenotype-list FILE` choose the phenotypes before any
association rows are read, so partitions for other phenotypes are never opened.

#### How a multi-phenotype run works

Each `(sample_set, phenotype)` pair is clumped on its own, using only that
phenotype's variants with `p <= --clump-p2`. Its clumps are the same as they
would be in a run with that phenotype alone. Running several phenotypes
together only changes how often the LD reference is read:

1. Every selected phenotype's significant variants are loaded first.
2. Phenotypes that share a sample set are grouped. Each group reads the LD
   reference once, for the union of its members' significant variants, rather
   than once per phenotype. Group size is limited by available memory.
3. Each phenotype is clumped against its own variants from that shared read.
4. The outputs are written after every phenotype in the run has been clumped.

This is why a run should hold only a few phenotypes:

- Memory grows with the number of phenotypes. All of them are loaded before
  clumping starts, and the union of significant variants grows with each
  phenotype added.
- Nothing is written until the whole run finishes. If a large run fails or is
  stopped, you lose all of its work.
- `--write-mode append-skip-existing` doesn't make reruns cheap. It checks for
  an existing output only at write time, after that phenotype has already been
  loaded and clumped.

Phenotypes that share many significant variants, such as related traits or the
same trait across cohorts, gain the most from the shared read.

#### Clumping many phenotypes in batches

To clump a long phenotype list, split it into small batches and run
`ld-clump` once per batch, writing to the same `--output` root:

```bash
split -l 5 phenotypes.txt batch_

for batch in batch_*; do
  empiroar -t 32 ld-clump \
    --genetic-data ld_reference.roar \
    --parquet-results gs://bucket/assoc/ \
    --parquet-variant-id-field variant_id \
    --parquet-p-field p --parquet-chrom-field chrom --parquet-pos-field pos \
    --parquet-effect-size-field beta \
    --parquet-phenotype-field phenotype \
    --phenotype-list "$batch" \
    --output-layout hive \
    --clump-p1 5e-8 --clump-p2 1e-5 --r2 0.1 --clump-kb 250 \
    --output clumps/
done
```

Start with a batch size of about five and check memory use and run time in the
run log before increasing it. Each batch writes its own run metadata file, and
`LdClumpResults.from_path("clumps/")` reads the clumps from every batch.

See [`ld-clump` p-value sources](#ld-clump-p-value-sources) for the supported
input layouts.

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| Genotypes (LD reference) | `--genetic-data` / `genetic_data` | Roar dataset from [`convert`](convert.md), local |
| Association results (`ld-clump`) | `--gwas-results` / `gwas_results`, `--assoc` / `assoc`, or `--parquet-results` / `parquet_results` | Exactly one. See [`ld-clump` p-value sources](#ld-clump-p-value-sources) |
| Samples | `--include-samples` / `include_samples` | FAM (column 2) or one id per line |
| Sample sets (`ld-prune`, `ld-clump`) | `--sample-set`, `--sample-set-config` | `NAME=PATH` ID lists or a JSONL config. See [Sample sets & multi-ancestry](#sample-sets-multi-ancestry) |
| Index variants (`ld`) | `--index-variant-list` / `index_variant_list` | One `chr:pos:ref:alt` id per line |
| Variant set (`ld`) | `--variant-set-list` / `variant_set_list` | One `chr:pos:ref:alt` id per line |
| Candidate variants (`ld-prune`) | `--variant-list` / `variant_list` | One variant id per line |
| Phenotypes (`ld-clump`) | `--phenotype-list` / `phenotype_list` | One phenotype id per line |

Formats are described in [Input/Output Formats](formats.md).

All three read a **Roar** dataset from [`convert`](convert.md) and accept local,
`gs://`, or `s3://` paths for `--genetic-data` and `--output`. Each command also
writes one run-metadata file to the same scheme. See [Cloud Storage](cloud-storage.md).

### `ld-clump` p-value sources

Exactly one p-value source:

- `--gwas-results <DIR>` / `gwas_results=` — an empiROAR GWAS results parquet
  root (hive-partitioned; the current GWAS layout: `chrom`, `phenotype_id` and
  `sample_set_id` are read from the `…=` path segments), or
- `--assoc <FILE>` / `assoc=` — a PLINK-style delimited association table (the
  `clump_*_field` / `assoc_*` options describe its columns), or
- `--parquet-results <DIR>` / `parquet_results=` — an **arbitrary** parquet
  dataset (single file, a directory of files, or a Hive-partitioned tree) with
  user-mapped column names (the `--parquet-*` options below).

### Sample sets & multi-ancestry

`ld-prune` and `ld-clump` support multi-ancestry runs via a shared mechanism:

- `--include-samples <FILE>` / `include_samples=` — single set, samples from a
  FAM (column 2) or one-id-per-line file.
- `--sample-set NAME=PATH` / `sample_set={"NAME": "PATH", …}` — repeatable per-set
  override.
- `--sample-set-config <JSONL>` / `sample_set_config=` — a multi-ancestry config
  (same JSONL format as `gwas`).

`ld` (the window report) operates on a single sample set only (`--include-samples`
or all samples).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--window-kb` → `window_kb`). All three commands
use `--r2` (`r2` in Python) for the r² threshold. Comma-separated lists
become a `list`, and the repeatable `--sample-set NAME=PATH` on `ld-prune` /
`ld-clump` becomes a `dict` (`{"eur": "eur.fam"}`). The tables below give each
Python name. Configs validate their arguments in the constructor and raise
`ValueError` on bad input (see [Validation](#config-validation)).

`-t/--threads N` is a global CLI flag (Python: `threads=N`).

### Windowed LD report (`ld`)

Emits one row per in-window variant pair that clears an emit gate. Optionally
adds a composite-disequilibrium `D'` column. Operates on a single sample set
(all samples by default, or the subset in `--include-samples`).

The r² gate and the D' gates are **independent and optional**. A pair is
emitted if it clears **any** active gate (r² OR any `--window-dprime*` gate).
There is **no default gate**: you must set at least one gate or pass
`--all-by-all`, otherwise the run errors (this prevents an accidental
genome-scale all-by-all report).

- **r² only**: set `--r2` (e.g. `0.2`) and omit the D' flags.
- **r² OR D'**: set both `--r2` and a `--window-dprime*` gate — a pair
  is emitted if it clears either.
- **D' only**: set a `--window-dprime*` gate and omit `--r2` (Python:
  `r2=None`). The r² gate is then disabled entirely.
- **All-by-all**: pass `--all-by-all` (Python `all_by_all=True`) to emit
  **every** in-window pair (equivalent to `--r2 0.0`). It is mutually
  exclusive with any gate, and the output can be very large.

D'-based gates keep pairs in strong linkage (`D'` near 1) even when r² is low,
the common rare-variant case.

| CLI flag | Python (`LdConfig`) | Default | Meaning |
| --- | --- | --- | --- |
| `--genetic-data <PATH>` | `genetic_data` | *(required)* | Input ROAR genotype dataset. |
| `-o, --output <PATH>` | `output` | *(required)* | Output Parquet path. See [Run metadata](#run-metadata) for the metadata location. |
| `--window-kb <KB>` | `window_kb` | `1000` | Physical window in kilobases |
| `--window-variants <N>` | `window_variants` | `1000` | Max QC-passing variants between candidate pairs |
| `--r2 <R2>` | `r2` | `None` | Minimum r² to emit a pair (`0.0` = every in-window pair). Omit / `None` to filter on D' alone |
| `--all-by-all` | `all_by_all` | `False` | Emit every in-window pair (unfiltered); mutually exclusive with any gate |
| `--index-variant <CSV>` | `index_variant` (`list[str]`) | `[]` | Enable [index-variant mode](#index-variant-mode): emit only pairs touching one of these `chr:pos:ref:alt` ids (repeatable / comma-separated) |
| `--index-variant-list <FILE>` | `index_variant_list` | `None` | File of index variant ids (one per line; `#`/`//` comments and blanks ignored). Merged with `--index-variant`. |
| `--index-region <START-END>` | `index_region` (`tuple[int, int]`) | `None` | Inclusive bp span replacing the symmetric window for the index variants (requires ≥1 index variant, all on one chromosome) |
| `--variant-set <CSV>` | `variant_set` (`list[str]`) | `[]` | Restrict LD to pairs *within* this explicit set of `chr:pos:ref:alt` ids, bypassing the sliding window (set members may be arbitrarily far apart). With `--index-variant`, emits index-vs-set pairs only. Emit gates still apply (repeatable / comma-separated) |
| `--variant-set-list <FILE>` | `variant_set_list` | `None` | File of variant-set ids (one per line; `#`/`//` comments and blanks ignored). Merged with `--variant-set`. |
| `--extended-metrics` | `extended_metrics` | `False` | Emit the [extended report](#extended-metrics-signed-ld-and-coupled-alleles): signed `r_signed` / `dprime_signed`, the minor-referenced coupled-haplotype string `phase`, and the per-variant original-ALT subset frequencies `aaf1` / `aaf2` (plus `index_variant` / `neighbor_variant` in index mode) |
| `--partition-shard-rows <N>` | `partition_shard_rows` | `0` | `0` writes a single flat parquet file. `>0` treats `--output` as a directory and writes [`chrom=<C>/part-NNNN.parquet` shards](#partitioned-output-for-large-window-reports), rolling a new shard file every `N` emitted rows per chromosome |
| `--metrics <r2\|r2,dprime>` | `metrics` | `"r2"` | Add the `dprime` column (composite-disequilibrium D') |
| `--window-dprime <D>` | `window_dprime` | `None` | **OR** gate: emit if this OR any other active gate passes; `\|D'\| >= t`, `t` in `[0, 1]`. Set alone (omit `--r2`) to filter on D' only (**requires** `metrics="r2,dprime"`) |
| `--window-dprime-minor <D>` | `window_dprime_minor` | `None` | **OR** gate on the minor-allele-referenced signed D', `minor_sign · \|D'\| >= t`, `t` in `[-1, 1]`. Positive `t` keeps pairs whose two minor alleles are coupled. The minor allele is decided from each variant's ALT frequency over the analyzed (post-QC observed) subset, so it is stable under REF/ALT flips and follows the subset (**requires** `metrics="r2,dprime"`) |
| `--window-dprime-signed <D>` | `window_dprime_signed` | `None` | **OR** gate on the original-ALT-referenced signed D', `alt_sign · \|D'\| >= t`, `t` in `[-1, 1]`. Referenced to the original ALT allele even on minor-encoded datasets (storage orientation never leaks); for the "ALT-ALT coupled" query (**requires** `metrics="r2,dprime"`) |
| `--min-mac/--max-mac` | `min_mac`/`max_mac` | `None` | Keep variants whose minor allele count is within these limits |
| `--min-maf/--max-maf` | `min_maf`/`max_maf` | `None` | Keep variants whose minor allele frequency is within these limits |
| `--max-missing <F>` | `max_missing` | `None` | Maximum per-variant missingness rate |
| `--include-samples <FILE>` | `include_samples` | all | Restrict LD/QC to these samples (FAM, column 2, or one id per line) |
| `--target-chromosomes <CSV>` | `target_chromosomes` (`list[str]`) | all | Chromosome allowlist; see [Shared options](#shared-options) |
| `--write-mode <MODE>` | `write_mode` | `"error-if-exists"` | How an existing output file, or an existing `chrom=` directory when `--partition-shard-rows` is set, is handled. `append-skip-existing` requires `--partition-shard-rows` |
| `-d, --description <STR>` | `description` | `None` | Operator description on the envelope |
| `--tags <CSV>` | `tags` | `None` | Comma-separated tags on the envelope |
| `--dense-fast-path <auto\|on\|off>` | `dense_fast_path` | `"auto"` | Packed-bitplane kernel policy (output-identical; tuning only) |
| `--ld-pack-mode <all\|gated>` | `ld_pack_mode` | `"all"` | Which variants get packed bit-planes (output-identical) |
| `--r2-bound-skip <exact\|fast\|off>` | `r2_bound_skip` | `"exact"` | Which pairs skip exact r² because their genotype r² upper bound is below `--r2` (`--metrics r2` only). Output-identical; see [Skipping pairs](#r2-bound-skip) |
| `--decode-width/--prefetch-depth/--wave-blocks` | `decode_width`/`prefetch_depth`/`wave_blocks` | `0` (auto) | Streaming/parallelism tuning knobs |
| `--inter-chrom` | `inter_chrom` | `False` | Cross-chromosome pair report ([inter-chromosomal mode](#inter-chromosomal-mode-inter-chrom)) |
| `--icld-mem-budget-mib <MIB>` | `icld_mem_budget_mib` | `None` (auto) | Memory budget in MiB for genotypes during cross-chromosome LD analysis. Automatically uses 60% of available RAM, with a 2048 MiB minimum capped at available RAM. Set explicitly if the detected memory limit is incorrect. Used only with `--inter-chrom` |
| `--report-progress` | `report_progress` | `False` | Emit throttled progress log lines (percent complete plus a time-remaining estimate) as the window scan advances |
| `--progress-interval-secs <N>` | `progress_interval_secs` | `10` | Minimum seconds between progress lines when `--report-progress` is set |

#### Index-variant mode

By default `ld` runs an **all-by-all** scan: every in-window pair is a candidate.
Passing one or more index variants switches the report to **index mode**, where
the only pairs evaluated (and emitted) are those with at least one endpoint in the
requested set. This avoids the neighbor-vs-neighbor comparisons you don't need
when you only care about LD *around* a specific variant (e.g. a GWAS lead, an eQTL,
or a fine-mapping target).

- **Works with a single variant.** One id is the common case:
  `--index-variant chr21:11000:A:T` emits one row per QC-passing neighbor inside
  the window. No index variant is compared to another unless you list more than one.
- **Multiple index variants** are a union: a pair is emitted if *either* endpoint
  is an index variant. A pair between two listed index variants that fall inside
  each other's window is emitted **exactly once** (no duplicate rows).
- **Neighborhood.** Neighbors are taken from the same `--window-kb` /
  `--window-variants` bounds and the same `--r2` /
  `--window-dprime*` / `--metrics` filters as all-by-all mode. Supply `--index-region START-END` to
  replace the symmetric window with an explicit inclusive bp span (both endpoints
  of a pair must lie inside it); it requires the index variants to share one
  chromosome.
- **Missing ids are non-fatal.** A requested id that is absent from the input (or
  dropped by QC) is skipped with a warning and reported in the summary rather than
  aborting the run.

Examples: [Report LD around a lead variant](#report-ld-around-a-lead-variant).
The output layout is in [Outputs](#output-layout-single-vs-multiple-index-variants).

#### Inter-chromosomal mode (`--inter-chrom`)

`--inter-chrom` emits pairs whose two variants are on **different**
chromosomes, and only those — the intra-chromosomal pairs a windowed run would
produce are never considered. It is available on `ld`, and its motivating use
is checking a candidate panel (a WGR variant set, say) for long-range
correlation that a sliding window cannot see by construction.

The window is meaningless across chromosomes, so `--window-kb`,
`--window-variants`, and any `--index-region` are ignored.
Restrict the candidate set instead, with
`--variant-set-list` / `--variant-set` (and `--target-chromosomes` to narrow
the chromosomes considered). Everything else — the r²/D' gates, extended
metrics, QC filters, sharded output, the pairs schema — behaves exactly as in a
windowed run, so downstream readers need no changes.

When `--dense-fast-path` is on (the default), `--inter-chrom` always packs
every QC-passing variant and runs the packed bitplane kernel for every pair.
That skips the 4096-carrier gate windowed LD still uses, which otherwise
leaves common SNPs on the croaring path at modest sample counts. Pass
`--dense-fast-path off` to keep croaring. `--ld-pack-mode gated` is ignored
in this mode.

Example: [Check a candidate panel for cross-chromosome LD](#check-a-candidate-panel-for-cross-chromosome-ld).

!!! warning "Row order is unspecified in `--inter-chrom` mode"
    The cross-chromosome scan emits rows from a parallel grid of workers, so
    **row order in the pairs parquet is scheduling-dependent and may differ
    between runs of the same command**, including between runs at different
    thread counts. The set of pairs and every metric value are deterministic;
    only the order in which rows land is not.

    Sort explicitly, or compare as a set keyed on `(variant1, variant2)`, if
    your code depends on ordering. This differs from the windowed and
    index-variant modes above, which do emit rows in position order.

Cost scales as the product of the candidate counts, not as a window: a panel of
`n` variants spread over `k` chromosomes yields on the order of `n²` pairs, so
prefer restricting the candidate set over restricting the gate. Peak genotype
memory is bounded independently of the candidate count — genotypes are streamed
in chromosome-major tranches and emitted rows are flushed in bounded batches
rather than accumulated. The auto residency budget is 60% of usable RAM (the
cgroup limit if set, otherwise detected total), floored at 2 GiB and never above
usable RAM. If the probe cannot see a container limit, or a wide cohort starves
the tranche cache, set `--icld-mem-budget-mib` (`icld_mem_budget_mib`)
explicitly, for example `--icld-mem-budget-mib 32768`.

### LD pruning (`ld-prune`)

Emits per-sample-set **retained / pruned** variant lists (PLINK-equivalent).
Use the retained set (`prune.in`) as a near-independent variant list for PCA,
GRM, etc.: pass the output root to `pca --variants` or `grm --variants` (see
[Using prune output as a variant list](#using-prune-output-as-a-variant-list)).

| CLI flag | Python (`LdPruneConfig`) | Default | Meaning |
| --- | --- | --- | --- |
| `--genetic-data <PATH>` | `genetic_data` | *(required)* | Input ROAR genotype dataset. |
| `-o, --output <DIR>` | `output` | *(required)* | Directory for retained and removed variant lists, grouped by sample set and chromosome. |
| `--r2 <R2>` | `r2` | `0.1` | Max r² between any retained pair in the window |
| `--window-kb <KB>` | `window_kb` | `10000` | Physical window in kilobases |
| `--window-variants <N>` | `window_variants` | `1024` | Maximum number of previously retained variants compared with each new variant within the genomic window |
| `--prune-mode <MODE>` | `prune_mode` | `"greedy"` | Choose a pruning strategy. `greedy` runs one chromosome per thread; `parallel` splits one chromosome across the thread pool. A one-chromosome run, including `--target-chromosomes` of a single chromosome, should pass `--prune-mode parallel` so that pool is used. Both retain the same variants. `parallel-tiling` bounds memory and keeps the same variants, but a chromosome too small to tile runs whole-chromosome greedy. `approx-mis` uses a different selection method and can retain a different set |
| `--min-mac/--max-mac` | `min_mac`/`max_mac` | `None` | Keep variants whose minor allele count is within these limits before pruning |
| `--min-maf/--max-maf` | `min_maf`/`max_maf` | `None` | Keep variants whose minor allele frequency is within these limits |
| `--max-missing <F>` | `max_missing` | `None` | Maximum per-variant missingness rate |
| `--variant-list <FILE>` | `variant_list` | all | Restrict candidates to these variant ids |
| `--target-chromosomes <CSV>` | `target_chromosomes` (`list[str]`) | all | Chromosome allowlist; see [Shared options](#shared-options) |
| `--include-samples <FILE>` | `include_samples` | all | Single-set shorthand (FAM, column 2, or one id per line; mutually exclusive with the two below) |
| `--sample-set NAME=PATH` | `sample_set` (`dict[str, str]`) | - | Repeatable per-set override |
| `--sample-set-config <JSONL>` | `sample_set_config` | `None` | Multi-ancestry JSONL config (same format as `gwas`) |
| `--write-mode <MODE>` | `write_mode` | `"error-if-exists"` | How an existing chromosome partition is handled |
| `-d, --description <STR>` | `description` | `None` | Operator description on the envelope |
| `--tags <CSV>` | `tags` | `None` | Comma-separated tags on the envelope |
| `--prune-batch-size` / `--prune-prefetch-depth` / `--prune-decode-width` / `--prune-tile-blocks` / `--prune-tile-halo-blocks` / `--prune-wave-blocks` / `--dense-fast-path` / `--ld-pack-mode` | `prune_batch_size`, … , `ld_pack_mode` | `0` / auto | Output-identical tuning knobs; leave at defaults for normal use |
| `--r2-bound-skip <exact\|fast\|off>` | `r2_bound_skip` | `"exact"` | Which pairs skip exact r² because their genotype r² upper bound is below `--r2`. Output-identical; see [Skipping pairs](#r2-bound-skip) |

`ld-prune` also accepts `--resource-profile`, `--resource-profile-interval`,
and `--resource-profile-output-timeseries` on the CLI. `LdPruneConfig` has no
equivalent keywords.

### LD clumping (`ld-clump`)

Groups correlated significant variants around independent **lead** signals,
combining association p-values with genotype LD. The parquet and TSV files are
the result contract. The companion `.clumped` file uses the PLINK 1.9 column
header, and its `TOTAL` and histogram count only assigned members with
`p < --clump-p2`. See [`ld-clump` clumps](#ld-clump-clumps).

| CLI flag | Python (`LdClumpConfig`) | Default | Meaning |
| --- | --- | --- | --- |
| `--genetic-data <PATH>` | `genetic_data` | *(required)* | Input ROAR dataset (LD reference). |
| `-o, --output <DIR>` | `output` | *(required)* | Directory for clump results, with separate files for each sample set and phenotype. |
| `--gwas-results <DIR>` | `gwas_results` | `None` | empiROAR GWAS parquet root (one p-value source). |
| `--assoc <FILE>` | `assoc` | `None` | PLINK-style association table (another p-value source). Local files only; `gs://` and `s3://` are not supported. |
| `--parquet-results <DIR>` | `parquet_results` | `None` | Arbitrary/Hive-partitioned parquet root (the third p-value source). |
| `--parquet-variant-id-field <COL>` | `parquet_variant_id_field` | `None` | Variant-id column in `--parquet-results` (must match the ROAR ids). Provide this **or** `--parquet-ref-field`/`--parquet-alt-field` |
| `--parquet-ref-field <COL>` | `parquet_ref_field` | `None` | REF-allele column used with `--parquet-alt-field` to compose `chrom:pos:ref:alt` when no id column is mapped |
| `--parquet-alt-field <COL>` | `parquet_alt_field` | `None` | ALT-allele column (with `--parquet-ref-field`) for id composition |
| `--parquet-p-field <COL>` | `parquet_p_field` | `None` | P-value column (required with `--parquet-results`) |
| `--parquet-chrom-field <COL>` | `parquet_chrom_field` | `None` | Chromosome column (required with `--parquet-results`; read from the file body, else the `<field>=` / `chrom=` Hive path segment) |
| `--parquet-pos-field <COL>` | `parquet_pos_field` | `None` | Position column (required with `--parquet-results`) |
| `--parquet-effect-size-field <COL>` | `parquet_effect_size_field` | `None` | Optional effect column, carried to `lead_effect_size` |
| `--parquet-phenotype-field <COL>` | `parquet_phenotype_field` | `None` | Optional per-row phenotype grouping column; else all rows group under `--assoc-phenotype` (or the `phenotype_id=` Hive path segment) |
| `--parquet-sample-set-field <COL>` | `parquet_sample_set_field` | `None` | Optional per-row sample-set grouping column; else `--assoc-sample-set` (or the `sample_set_id=` Hive path segment) |
| `--clump-id-field <COL>` | `clump_id_field` | `"SNP"` | Variant-id column in `--assoc` |
| `--clump-p-field <COL>` | `clump_p_field` | `"P"` | P-value column in `--assoc` |
| `--clump-chrom-field <COL>` | `clump_chrom_field` | `None` | Optional chrom column (else parsed from the variant id) |
| `--clump-pos-field <COL>` | `clump_pos_field` | `None` | Optional position column (else parsed from the variant id) |
| `--assoc-sample-set <ID>` | `assoc_sample_set` | `"all_samples"` | `sample_set_id` recorded for an `--assoc` run |
| `--assoc-phenotype <ID>` | `assoc_phenotype` | `"phenotype"` | `phenotype_id` recorded for an `--assoc` run |
| `--clump-p1 <P>` | `clump_p1` | `1e-4` | Index (lead) significance threshold |
| `--clump-p2 <P>` | `clump_p2` | `1e-2` | Member / reporting significance threshold |
| `--r2 <R2>` | `r2` | `0.5` | Minimum r² for clump membership |
| `--clump-kb <KB>` | `clump_kb` | `250` | Clump window in kilobases (radius `kb*1000-1`) |
| `--clump-mode <parallel\|greedy>` | `clump_mode` | `"greedy"` | Choose sequential (`greedy`) or multi-threaded (`parallel`) clumping. Both produce the same clumps |
| `--output-layout <flat\|hive>` | `output_layout` | `"flat"` | Write separate files for each sample set and phenotype (`flat`), or a dataset organized as `sample_set_id=…/phenotype_id=…/clumps.parquet` (`hive`) |
| `--phenotype <CSV>` | `phenotype` (`list[str]`) | all | Restrict to these phenotype ids. Applied at **discovery time** (unmatched partitions are never opened) |
| `--phenotype-list <FILE>` | `phenotype_list` | `None` | File of phenotype ids (one per line); merged with `--phenotype`. Applied at discovery time |
| `--include-samples <FILE>` | `include_samples` | all | Single-set LD-reference shorthand (FAM, column 2, or one id per line) |
| `--sample-set NAME=PATH` | `sample_set` (`dict[str, str]`) | - | Per-set LD-reference override |
| `--sample-set-config <JSONL>` | `sample_set_config` | `None` | Multi-ancestry JSONL config |
| `--target-chromosomes <CSV>` | `target_chromosomes` (`list[str]`) | all | Chromosome allowlist; see [Shared options](#shared-options) |
| `--r2-bound-skip <exact\|fast\|off>` | `r2_bound_skip` | `"exact"` | Which pairs skip exact r² because their genotype r² upper bound is below `--r2`. Output-identical; see [Skipping pairs](#r2-bound-skip) |
| `--write-mode <MODE>` | `write_mode` | `"error-if-exists"` | How an existing unnumbered unit parquet (`clumps.parquet` or `<unit>.clumps.parquet`) is handled |
| `-d, --description <STR>` | `description` | `None` | Operator description on the envelope |
| `--tags <CSV>` | `tags` | `None` | Comma-separated tags on the envelope |

### Shared options

`--min-mac`, `--max-mac`, `--min-maf`, `--max-maf`, `--max-missing` (and their
snake_case Python equivalents) apply on all three LD commands before the
analysis. For ancestry PCA / GRM on common, near-independent variants,
pre-filter with `ld-prune` and pass its output root to `pca --variants` /
`grm --variants` (see
[Using prune output as a variant list](#using-prune-output-as-a-variant-list)).

`--target-chromosomes` is a chromosome allowlist. Tokens are canonicalized
(`1`, `chr1`, `X`, `23`; `XY` and `25` are treated as `chrX`; `MT` as `chrM`). A chromosome absent from
the dataset is an error raised before any result file or `chrom=` claim is
written, and so is a dataset that spells a requested chromosome
non-canonically (for example `chrom=1`). A failed run still writes its
run metadata file.

### Config validation

The Python configs validate in the constructor and raise `ValueError`:

| Rule | Applies to | Meaning |
| --- | --- | --- |
| `metrics` ∈ {`"r2"`, `"r2,dprime"`} | `LdConfig` | Choose r² alone or r² together with D'. |
| `dense_fast_path` ∈ {`"auto"`, `"on"`, `"off"`}; `ld_pack_mode` ∈ {`"all"`, `"gated"`} | `LdConfig`, `LdPruneConfig` | Choose how LD calculations are optimized; these settings change performance, not results. |
| `prune_mode` ∈ {`"greedy"`, `"parallel"`, `"approx-mis"`, `"parallel-tiling"`} | `LdPruneConfig` | Choose a pruning strategy (default `"greedy"`). `greedy` runs one chromosome per thread; pass `"parallel"` on a one-chromosome run so the thread pool is used. `"parallel-tiling"` bounds memory and only tiles a chromosome large enough to split; a smaller one runs whole-chromosome greedy. `greedy` and `parallel` retain the same variants; `approx-mis` can retain a different set. |
| `clump_mode` ∈ {`"parallel"`, `"greedy"`} | `LdClumpConfig` | Choose sequential or parallel clumping; both produce the same clumps. |
| `r2` ∈ `[0, 1]` when set (`None` disables the r² gate); `window_kb > 0`; `window_variants >= 2` | `LdConfig` | Use an r² threshold from 0 to 1, a positive distance, and a window containing at least two variants. |
| `r2` ∈ `[0, 1]`; `window_kb > 0`; `window_variants >= 2` | `LdPruneConfig` | Use an r² threshold from 0 to 1, a positive distance, and a window containing at least two variants. |
| `clump_p1`, `clump_p2` ∈ `(0, 1]`; `r2` ∈ `[0, 1]`; `clump_p1 <= clump_p2`; `clump_kb > 0` | `LdClumpConfig` | The lead-variant p-value threshold must be at least as strict as the member threshold. Use valid p-values, an r² threshold from 0 to 1, and a positive window size. |
| `output_layout` ∈ {`"flat"`, `"hive"`} | `LdClumpConfig` | Choose separate result files (`flat`) or directories grouped by sample set and phenotype (`hive`). |
| At least one of `r2` / `window_dprime*` set, or `all_by_all=True`; `all_by_all` mutually exclusive with any gate | `LdConfig` | Explicitly choose which pairs to report. To report every pair in the window, use `all_by_all` without other reporting thresholds. |
| `window_dprime` ∈ `[0, 1]`; `window_dprime_minor`, `window_dprime_signed` ∈ `[-1, 1]`; each requires `metrics="r2,dprime"` | `LdConfig` | Request D' metrics before filtering on D'. Unsigned thresholds range from 0 to 1; signed thresholds range from -1 to 1. |
| `index_region` requires ≥1 `index_variant`/`index_variant_list` entry and `end >= start` | `LdConfig` | An explicit region needs at least one index variant, and its end cannot precede its start. |
| Exactly one of `gwas_results` / `assoc` / `parquet_results`; `parquet_results` requires `parquet_p_field` / `parquet_chrom_field` / `parquet_pos_field` and exactly one of (`parquet_variant_id_field`) or (`parquet_ref_field` + `parquet_alt_field`) | `LdClumpConfig` | Choose one source of association results. For custom Parquet data, map the p-value and position columns and provide either a variant ID column or reference and alternate allele columns. |
| `include_samples` is mutually exclusive with `sample_set` / `sample_set_config` | `LdPruneConfig`, `LdClumpConfig` | Choose either one sample file or named sample sets, not both. |

```python
from empiroar.core import LdClumpConfig

LdClumpConfig("g.roar", "out")  # ValueError: exactly one p-value source
LdClumpConfig(
    "g.roar",
    "out",
    gwas_results="gw",
    assoc="a",
)  # ValueError: exactly one p-value source
```

## Outputs

### `ld` pairs report

A Parquet file (or dataset) at `--output`, one row per emitted pair.

| Column | Python (`LdPairRecord`) | Type | Meaning |
| --- | --- | --- | --- |
| `variant1` | `variant1` | string | First variant id of the pair |
| `variant2` | `variant2` | string | Second variant id of the pair |
| `r2` | `r2` | float64 | Composite genotypic r² (squared Pearson of `{0,1,2}` hard-call allele counts over jointly non-missing samples; PLINK `--r2-unphased`). |
| `dprime` | `dprime` | float64 | Composite-disequilibrium D' (`\|D\| / D_max` with `D = cov/2`) — present only with `metrics="r2,dprime"`: the column is absent from the file for r²-only runs (`LdPairRecord.dprime` is then `None`). This is *composite* D', not PLINK's phased/EM `--r2 dprime` |

`--extended-metrics` appends signed and coupled-allele columns to this schema;
see [Extended metrics](#extended-metrics-signed-ld-and-coupled-alleles).

#### Partitioned output for large window reports

A genome-wide all-by-all window report is quadratic in window density and can
produce one very large parquet file. `--partition-shard-rows N` (Python
`partition_shard_rows=N`) treats `--output` as a directory and writes
`chrom=<C>/part-NNNN.parquet` shards, rolling a new part file every `N` emitted
rows within each chromosome. The default (`0`) writes a single file.

`--write-mode` applies to the file for a single-file report and to each
`chrom=` directory for a sharded one (general rules:
[Write modes](configuration.md#write-modes)):

- A single file has no unit to skip, so single-file `ld` supports only
  `error-if-exists` and `overwrite`. `append-skip-existing` fails before the
  run metadata file is written or the genotype dataset is read, with
  `ld: --write-mode append-skip-existing is not supported for single-file output; supported: error-if-exists, overwrite`.
- Sharded `error-if-exists` refuses an occupied chromosome directory;
  `append-skip-existing` leaves a `chrom=` directory that already holds parquet
  and does not read that chromosome.
- In every write mode, an `--output` that the run would delete out from under
  the genotype read is refused before that delete. Sharded output is refused
  when it equals `--genetic-data`, aliases it, contains it, or is a `chrom=`
  directory under it. Single-file output is refused when it is a genotype
  part named in `metadata.json`, or a directory that contains one. A new file
  inside the dataset, such as `dataset/ld.parquet`, deletes nothing the run
  reads and is allowed.
- Only `append-skip-existing` claims chromosomes before reading genotypes.
  It claims only the chromosomes this run will write, using canonical names
  (`chrom=chr21`, never `chrom=21`). It requires a non-empty
  `--target-chromosomes` list, and every listed chromosome must exist in the
  Roar dataset.

The in-file schema is unchanged — `chrom` is a Hive partition key (a
directory), not a row column — so the emitted pairs are byte-for-byte the same
pairs a single-file run produces, just split across files.

Example: [Shard a genome-wide report by chromosome](#shard-a-genome-wide-report-by-chromosome).

#### Output layout (single vs. multiple index variants)

The output is the **same parquet schema and run metadata document** as all-by-all
mode — index mode only changes *which rows* are present, never the columns.

!!! warning "The index variant can be in `variant1` **or** `variant2`"
    `variant1`/`variant2` are ordered by genomic position (`variant1` is the
    earlier one), **not** by which endpoint is the index. An index variant appears
    in `variant2` whenever it pairs with a neighbor that sits to its left. To
    collect all rows touching an index id, match **both** columns:
    `variant1 == id or variant2 == id`.

For example, an index at `chr1:1100` with neighbors at `1000` and `1200` yields:

| `variant1` | `variant2` | note |
| --- | --- | --- |
| `chr1:1000:A:T` | `chr1:1100:A:T` | index is the **right** endpoint |
| `chr1:1100:A:T` | `chr1:1200:A:T` | index is the **left** endpoint |

With multiple index variants the rows are simply the union of each index's
touching pairs (de-duplicated), interleaved in position order — there is no
per-index grouping column, so group client-side on the index id you care about.

The summary (`LdReportSummary`) gains three index-mode fields (all `0` / empty for
all-by-all runs):

| Field | Type | Meaning |
| --- | --- | --- |
| `index_variants_requested` | int | Count of distinct index ids requested |
| `index_variants_matched` | int | How many were resident and QC-passing |
| `index_variants_missing` | list[str] | Requested ids that never appeared (sorted) |

!!! tip "Unambiguous joins in index mode"
    The `variant1`/`variant2`-in-either-column caveat above disappears with
    [`--extended-metrics`](#extended-metrics-signed-ld-and-coupled-alleles):
    that mode adds `index_variant` / `neighbor_variant` columns so an
    index-mode report joins to GWAS on `neighbor_variant` directly.

#### Extended metrics: signed LD and coupled alleles

By default the report emits **unsigned** `r2` (a square) and `dprime` (`|D| /
D_max`) — matching PLINK `--r2-unphased` (composite; see [LD result columns](#ld-pairs-report)) and the pruning/window paths. That
discards the *direction* of the association, which you need to interpret D/D' and
to compose LD with signed GWAS effects. Passing `--extended-metrics` (Python
`extended_metrics=True`) appends directional columns to **any** `ld` run
(all-by-all or index mode):

| Column | Type | Meaning |
| --- | --- | --- |
| `r_signed` | float64 | Signed composite correlation: `sign(D) · sqrt(r2)` (ALT-referenced). Same magnitude as `sqrt(r2)`; the sign is the coupling direction |
| `dprime_signed` | float64 | Signed D' (`sign(D) · dprime`, ALT-referenced). Present only with `--metrics r2,dprime` (absent from the file otherwise) |
| `phase` | string | Minor-referenced coupled haplotypes `hap1/hap2` (e.g. `TC/CG`), PLINK `--r2 in-phase` parity. `hap1` couples the two minor alleles when they are positively associated |
| `aaf1` | float64 | `variant1` original-ALT allele frequency over the analyzed subset. MAF is `min(aaf1, 1 - aaf1)`; the minor allele is ALT iff `aaf1 <= 0.5` |
| `aaf2` | float64 | `variant2` original-ALT allele frequency over the analyzed subset (as `aaf1`) |
| `index_variant` | string | (index mode only) the requested index variant of the pair |
| `neighbor_variant` | string | (index mode only) the other endpoint |

**What the sign means.** empiROAR computes *composite (genotype-covariance) LD*
— `D = cov(X, Y) / 2` over `{0,1,2}` hard-call allele counts, then
re-referenced to the original ALT allele — the same statistic PLINK
reports as `--r2-unphased`. The sign of `D` (hence of `r_signed` /
`dprime_signed`) is the direction of association between the two **ALT** alleles:

- `r_signed > 0`: the two ALT alleles are positively associated (coupled pairs
  `ALT₁–ALT₂` and `REF₁–REF₂`).
- `r_signed < 0`: ALT at one locus tracks REF at the other.

**Reading `phase`.** The `phase` column is **minor-allele-referenced** (PLINK
`--r2 in-phase` parity), a *different frame* from `r_signed`/`dprime_signed`. It
picks each locus's minor allele from `aaf` (ALT is minor iff `aaf <= 0.5`) and
prints the two coupled haplotypes as `hap1/hap2`:

- positive minor-referenced coupling → `minor1 minor2 / other1 other2` (the two
  minor alleles co-inherited on the first haplotype);
- negative → `minor1 other2 / other1 minor2`.

This is why `phase` can look "opposite" to `dprime_signed`: on an **ALT-major
(REF-minor) locus** the ALT frame and the minor frame differ by a sign flip. For
example a pair with `dprime_signed = -1` where `variant1` is ALT-major and
`variant2` ALT is a singleton reports `phase = "TC/CG"` — the two *minor* alleles
(`T`, `C`) are coupled, matching PLINK's `A1A1/A2A2`. Use `aaf1`/`aaf2` to see
each locus's minor allele and MAF without a downstream join.

!!! note "ALT frame vs minor frame"
    `r_signed` / `dprime_signed` (and the `--window-dprime-signed` gate) are
    referenced to the **original ALT allele** from the `variant_id`
    (`chr:pos:ref:alt`), *regardless of storage encoding*. `empiroar convert`
    minor-allele-encodes genotypes for storage efficiency (the stored slot holds
    the minor allele), but the LD reporter decodes the covariance sign back to
    the original ALT before reporting, so `dprime_signed` on a minor-encoded
    dataset means exactly the same thing as on a reference-aligned one. The
    `phase` column and the `--window-dprime-minor` gate instead reference the
    **minor allele of the analyzed subset** (decided from `aaf`, the post-QC
    observed original-ALT frequency), so `phase` matches the `--window-dprime-minor`
    frame and diverges from `dprime_signed` on any ALT-major (REF-minor) locus.

!!! note "Composite LD, not EM haplotype phase"
    This is the coupling *direction* of composite LD, not an EM-inferred
    haplotype phase (PLINK's phased family, `--r2-phased` / 1.9 `--r2 dprime`).
    empiROAR works from hard-call allele counts, so it reports the
    covariance direction rather than estimating haplotype frequencies.
    The sign is symmetric in the two variants, so it is well-defined
    regardless of which endpoint is the
    index, and it is framed on the ALT allele — the same frame as GWAS `beta`
    (which is per-ALT and keyed on `variant_id`). That makes `r_signed` and the
    two GWAS betas directly composable when reasoning about conditional signals.

`--extended-metrics` adds **no** extra kernel work (the sign is already computed
inside the LD kernel); the only cost is a wider output file, which is why it is
opt-in. The base `r2` / `dprime` columns are bit-identical with and without the
flag, so a default run stays PLINK/window-parity.

The `LdPairRecord` and the results loader expose these as optional fields
(`None` when a column is absent, e.g. a classic run or an all-by-all extended
run's `index_variant` / `neighbor_variant`).

Example: [Get signed LD and coupled alleles](#get-signed-ld-and-coupled-alleles).

### `ld-prune` file sets

One hive partition per sample set and chromosome. The three files are one unit:

```
{output}/sample_set_id=<id>/chrom=<chrom>/prune.in
{output}/sample_set_id=<id>/chrom=<chrom>/prune.out
{output}/sample_set_id=<id>/chrom=<chrom>/clusters.tsv
```

| File | Format | Contents |
| --- | --- | --- |
| `prune.in` | text | Retained variant ids, one per line (the near-independent set). Pass the output root, or one `sample_set_id=<id>` partition, to `pca --variants`, `grm --variants`, or `variant-filter --variant-list`; see [Using prune output as a variant list](#using-prune-output-as-a-variant-list) |
| `prune.out` | text | Pruned (removed) variant ids, one per line |
| `clusters.tsv` | TSV | `representative_variant_id`, `clustered_variant_id`, `r2_at_removal` — which retained variant each pruned variant was removed against |

`--write-mode` decides that directory: `overwrite` removes it, and
`append-skip-existing` leaves it when any of the three files exists and does not
read that chromosome. Claims are written only for `append-skip-existing`, under
each `sample_set_id=` directory, before genotypes are read.

### Using prune output as a variant list

`pca --variants`, `grm --variants`, `variant-filter --variant-list`,
`gwas --variant-list`, and `wgr --variants` accept three forms of value:

| Value | Example | Reads |
| --- | --- | --- |
| A variant-list file | `kept_variants.txt` | One id per line |
| An `ld-prune` output root | `prune_out` | Every chromosome's `prune.in` for the root's only sample set |
| One partition of a root | `prune_out/sample_set_id=eur` | Every chromosome's `prune.in` for that sample set |

Python configs take the same string: `PcaConfig(..., variants="prune_out")`,
`GrmConfig(..., variants="prune_out/sample_set_id=eur")`,
`VariantFilterConfig(..., variant_list="prune_out")`,
`GwasConfig(..., variant_list="prune_out")`, and
`WgrConfig(..., variants="prune_out")`. On `GwasConfig` and `WgrConfig`,
`variant_list_override={"eur": "prune_out"}` selects that sample set's
partition of a multi-set root. A single-cohort command cannot do that.
Other commands that take a variant list (`king`, `ld-prune --variant-list`,
`convert`, `variant-qc`, `sample-qc`) still read a file only.

**The root is read through its run metadata, not by listing files.** Each
`ld-prune` metadata document under `{output}/metadata/` records the `prune.in` path its
run wrote for every chromosome, and only those recorded paths are read. As a
result:

- For a root written by multiple runs using `--write-mode append-skip-existing`,
  the reader combines their chromosomes. The log names each run and how many
  chromosomes it contributed.
- A root rerun with `--write-mode overwrite` reads the newest run's files.
- A chromosome whose `prune.in` was recorded but is empty (the run kept
  nothing) counts as covered and contributes no ids.

**One sample set for a single-cohort command.** `pca`, `grm`, and
`variant-filter` refuse a root with more than one sample set. The message
lists a partition path for each set; pass one of them. `gwas` and `wgr`
refuse that root on the run-wide flag, and accept it on
`--variant-list-override` or JSONL `variant_qc.variant_list`, where each
sample set reads its own partition:

```text
--variants 'multi_set' has sample sets afr, eur. Pass one of: multi_set/sample_set_id=afr, multi_set/sample_set_id=eur
```

**Unfinished chromosomes are errors.** A chromosome whose only run failed, or
that a run claimed but has not finished, stops the command and names the
chromosome, for example:

```text
--variants 'failed' chromosome chr2 for sample set all_samples has no completed run (run run-b failed). …
```

A `chrom=<c>` directory is refused: pass the partition for every chromosome, or
that chromosome's `prune.in` file for one.

**Chromosome coverage.** When a plain list file names no variant on some
dataset chromosomes, the command warns and names them (`pca` and `grm` suggest
`--target-chromosomes` and stay quiet when it is set). A list whose ids are not
`chrom:pos:ref:alt` (rsIDs, for example) gets no warning. For a root or
partition, the command warns about dataset chromosomes that no recorded
`prune.in` covers. It logs at info level when `--target-chromosomes`
intentionally excluded a chromosome.

**List file format.** See [Variant list files](formats.md#variant-list-files);
the same rules apply to each `prune.in` read from a root.

**Provenance.** Each resolution logs one line naming the runs read, their
chromosome counts, the id count, and an order-independent digest of the ids.
`pca`, `grm`, `gwas`, and `wgr` also record this provenance in their run metadata
(see [Variant-list sources](run-metadata.md#variant-list-sources));
[`variant-filter`](variant-filter.md#run-metadata) keeps the value you passed
in its dataset catalog. A root and the concatenation of its
`prune.in` files give the same digest.

**Freezing a list.** Later `ld-prune` writes can change the list read from a root.
To pin the variant set, run `variant-filter --variant-list <root>` once and use
the written dataset as the input to later analyses, or keep the digest and
compare it on later runs.

### `ld-clump` clumps

#### Output columns

| Column | Python (`LdClumpRecord`) | Type | Meaning |
| --- | --- | --- | --- |
| `chrom` | `chrom` | string | Chromosome of the lead variant |
| `lead_variant_id` | `lead_variant_id` | string | Index (lead) variant id |
| `lead_position` | `lead_position` | uint32 | Lead variant position |
| `lead_p_value` | `lead_p_value` | float64 | Lead variant p-value |
| `lead_effect_size` | `lead_effect_size` | float64 \| null | Lead variant effect size when the source maps one (`--parquet-effect-size-field`); null otherwise |
| `in_window_candidates` | `in_window_candidates` | uint32 | Candidate variants seen in the window |
| `n_clumped` | `n_clumped` | uint32 | Members assigned to this clump |
| `nsig` | `nsig` | uint32 | Assigned members with `p >= 0.05` |
| `s05` | `s05` | uint32 | Assigned members with `0.01 <= p < 0.05` |
| `s01` | `s01` | uint32 | Assigned members with `0.001 <= p < 0.01` |
| `s001` | `s001` | uint32 | Assigned members with `0.0001 <= p < 0.001` |
| `s0001` | `s0001` | uint32 | Assigned members with `p < 0.0001` |
| `members` | `members` | string | Comma-separated member variant ids (each `id(r2)`) |

#### Output layout

| File | Format | Contents |
| --- | --- | --- |
| `<unit>.clumps.parquet` | parquet | The clumps |
| `<unit>.clumps.tsv` | TSV | Same clumps, tab-delimited |
| `<unit>.clumped` | text | Same header as a PLINK 1.9 `.clumped` file. `TOTAL` and the histogram count only assigned members with `p < --clump-p2` |


The `.clumped` header is `CHR F SNP BP P TOTAL NSIG S05 S01 S001 S0001 SP2`.
`F` is `1`. Each `SP2` entry is the variant id immediately followed by `(1)`.
That `(1)` is the PLINK file number of the single p-value source, not an r².
`TOTAL` is the assigned-member count. PLINK's `TOTAL` also counts r² partners
with `p >= --clump-p2`, which this run never loads. The real r² is in the
parquet and TSV `members` field, written as `id(r2)`.

The clumps parquet schema is the same in both layouts. Hive layout writes one
`sample_set_id=…/phenotype_id=…/` directory per phenotype, which keeps batched
runs that share an `--output` root easy to browse; see
[Clump several phenotypes in one run](#clump-several-phenotypes). Hive layout
also writes `clumps.tsv` and `clumps.clumped` beside `clumps.parquet`. `LdClumpResults.from_path` reads either layout (it walks every
parquet file beneath the root), and `from_run` opens only the files recorded
for that run.

`--write-mode` applies to the unit, which is the parquet file (`clumps.parquet`
in hive, `<unit>.clumps.parquet` in flat); directory occupancy does not decide
skip or refuse. `append-skip-existing` leaves a unit whose parquet already
exists and reports the skip in run metadata.
`overwrite` removes every file that shares that stem and does not remove another
phenotype's files. There is no chromosome claim: the unit key is
`(sample_set_id, phenotype_id)`.

## Run metadata

Each run writes one file under `metadata/`. For single-file `ld`, look beside
the output file; for sharded `ld`, `ld-prune`, and `ld-clump`, look under
the output directory.

| Command | Metadata file | JSON Schema |
| --- | --- | --- |
| `ld` | `ld_run__{run_id}.jsonl` | [LD](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_run_metadata.schema.json) |
| `ld-prune` | `ld_prune_run__{run_id}.jsonl` | [LD pruning](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_prune_run_metadata.schema.json) |
| `ld-clump` | `ld_clump_run__{run_id}.jsonl` | [LD clumping](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_clump_run_metadata.schema.json) |

Use these files to check pair counts, identify the prune files a run wrote, or
diagnose a phenotype with zero clumps by checking how many of its significant
variants were found in the LD reference (the Python example in
[Clump several phenotypes in one run](#clump-several-phenotypes)).
See the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json)
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads
them. The reader API that every tool shares (filters, streaming, DataFrames)
is described in [Python API](python-api/core.md#working-with-results).

### Loading results

`LdPairsResults` (window report) and `LdClumpResults` (clumping) load parquet
through the same lazy `results` accessor as `GwasResults` / `WgrResults`;
`LdPruneResults` (pruning) has no `results` accessor — it reads the prune
file-set triples it covers through `partitions()`. Each loader can read run
metadata with `results.metadata.get(run_id)`, where `run_id` is the ID on the
handle returned by `config.run()`.

For the window report `from_path` accepts a single parquet file or, with
[`--partition-shard-rows`](#partitioned-output-for-large-window-reports), the
directory of `chrom=<C>/part-NNNN.parquet` shards; for clumping and pruning it
takes an output directory. Every `from_path` read is **cumulative** (all shard or
unit files under the path, or every prune file-set the directory lists).
Clumping and pruning also have run-scoped loading: `from_run(handle)` or
`from_path(path).for_run(run_id)` loads exactly the artifacts that run's
envelope recorded, never the units other runs wrote into the same directory,
and a run that recorded no paths (a write-time skip) scopes to an empty result.
The window report has no `for_run`: its `from_run(handle)` opens the handle's
output path as the cumulative read.

```python
from empiroar.results import LdPairsResults, LdClumpResults

pairs = LdPairsResults.from_path("ld_pairs.parquet")   # or a sharded directory
clumps = LdClumpResults.from_path("clump_out")

# Same accessor surface as GWAS/WGR: filter / sort / take / to_records / counts
pairs.results.count_rows()
strong = pairs.results.sort("r2", increasing=False).take(100, streaming=False)   # sort needs streaming=False
leads = list(clumps.results.to_records())
```

### Read the window report

`report` is the handle from the [Quick start](#quick-start) run.

```python
from empiroar.results import LdPairsResults

print(report.run_id)  # generated run id
print(report.output_path)  # "ld_pairs.parquet"
print(report.tool.name)  # "ld"

results = LdPairsResults.from_run(report)
meta = results.metadata.get(report.run_id)
summary = (
    meta.analysis_specific.summary
)  # empiROAR.core.LdReportSummary (or None on failure)
print(summary.total_pairs)  # pairs emitted across all chromosomes
print(summary.total_comparisons)  # candidate pairs evaluated
for chrom in summary.per_chromosome:  # list[LdChromosomeStats]
    print(chrom.chromosome, chrom.pairs_emitted, chrom.comparisons)

# Load the emitted pairs parquet through the typed results API
for row in results.results.to_records(limit=10):
    print(row.variant1, row.variant2, row.r2, row.dprime)
```

### Read prune summaries and partitions

`prune` is the handle from an `ld-prune` run, such as
[Prune common variants in one population](#prune-common-variants-in-one-population-or-per-ancestry).

```python
from empiroar.results import LdPruneResults

results = LdPruneResults.from_run(prune)
meta = results.metadata.get(prune.run_id)

# One record per sample set (empiROAR.core.LdPruneSampleSetSummary)
for s in meta.analysis_specific.sample_sets:
    print(s.sample_set_id, s.total_kept, s.total_pruned, s.total_input)
    for (
        chrom_name,
        stats,
    ) in s.per_chromosome:  # list[tuple[str, LdPruneChromosomeStats]]
        print(chrom_name, stats.kept, stats.pruned)

# The exact file-set triples this run wrote, resolved against its output root
for part in results.partitions():
    print(part.sample_set_id, part.chrom, part.prune_in, part.prune_out, part.clusters)
```

`LdPruneResults.from_path("prune_out")` is cumulative: `partitions()` groups
every complete `sample_set_id=<id>/chrom=<chrom>/` triple on disk.
`LdPruneResults.from_run(prune)` (or `from_path(...).for_run(run_id)`) retrieves
a reader scoped to the given `run_id`.

```python
results = LdPruneResults.from_path("prune_out")
for part in results.partitions():  # cumulative: the whole root
    print(part.sample_set_id, part.chrom, part.prune_in)

scoped = results.for_run(prune.run_id)  # scoped: exactly this run's triples
print([part.chrom for part in scoped.partitions()])
```

### Read clump summaries and leads

`clump` is the handle from an `ld-clump` run, such as
[Clump GWAS results](#clump-gwas-results).

```python
from empiroar.results import LdClumpResults

clumps = LdClumpResults.from_run(clump)
meta = clumps.metadata.get(clump.run_id)
# One record per (sample_set, phenotype) unit (LdClumpUnitSummary)
units = meta.analysis_specific.units
for u in units:
    print(u.sample_set_id, u.phenotype_id, u.num_clumps, u.num_members)

# Read leads from the files this run wrote
for lead in clumps.results.to_records():
    print(lead.chrom, lead.lead_variant_id, lead.lead_p_value, lead.n_clumped)
```

### DataFrame integrations

Both loaders' `results` accessors have `to_pandas()`, `to_polars()`, and `to_pyspark()` (installed with
the `empiroar[pandas]` / `empiroar[polars]` / `empiroar[pyspark]` extras):

```python
df = pairs.results.sort("r2").to_pandas(limit=10_000)
pl_df = clumps.results.to_polars(lazy=False)   # eager; the default is a LazyFrame
```

!!! warning "Materialization on large outputs"
    A genome-wide window report can be very large. Prefer a `limit=` and/or an
    r²/D' filter (`--r2`, `--window-dprime*`) at run time, and use
    `to_records(limit=…)` / `.to_pandas(limit=…)` rather than materializing the
    whole file.

## Limits & troubleshooting

- **`ld` fails with "no LD emit gate set"?** There is no default gate. Pass
  `--r2`, a `--window-dprime*` gate, or `--all-by-all`. See
  [Windowed LD report](#windowed-ld-report-ld).
- **`--window-dprime*` rejected?** The D' gates need `--metrics r2,dprime`.
- **Index mode emitted fewer neighbors than expected, or none?** A requested id
  that is absent or dropped by QC is skipped with a warning. Check
  `index_variants_missing` in the summary. See
  [Output layout](#output-layout-single-vs-multiple-index-variants).
- **`--inter-chrom` rows come back in a different order?** Row order is
  scheduling-dependent in that mode. Sort, or compare as a set. See
  [Inter-chromosomal mode](#inter-chromosomal-mode-inter-chrom).
- **`--inter-chrom` runs out of memory in a container?** Set
  `--icld-mem-budget-mib` under the job's memory limit.
- **`ld-clump` produced zero clumps for a unit?** Compare
  `panel_matched_variants` with `significant_records`. Zero overlap usually
  means a `chr` prefix or REF/ALT-orientation mismatch. See
  [association input options](#ld-clumping-ld-clump).
- **A prune or clump with `--r2-bound-skip fast` differs from `exact`?** Every
  mode is designed to give the same output, including with missing calls (see
  [Skipping pairs](#r2-bound-skip)). A difference under otherwise identical
  settings is a bug; compare with `off` and report a reproducible example.

## See also

- [`pca`](pca.md) and [`grm`](grm.md): take the `ld-prune` retained set via `--variants` (see [Using prune output as a variant list](#using-prune-output-as-a-variant-list))
- [`king`](king.md): kinship on an LD-pruned variant set
- [`gwas`](gwas.md): produces the association results `ld-clump` reads
- [`convert`](convert.md): builds the ROAR dataset from PLINK, VCF, BGEN, or PGEN
- [Python API](python-api/core.md): config-to-flag mapping, run handles, and the shared reader API
- [PLINK 2 LD documentation](https://www.cog-genomics.org/plink/2.0/ld): the distinction between unphased genotype-correlation r² and phased haplotype-frequency r². The unphased statistic is the appropriate comparison for empiROAR r².
- [PLINK 1.9 clumping](https://www.cog-genomics.org/plink/1.9/postproc#clump): the comparable procedure for grouping association hits by p-value, distance, and LD.
