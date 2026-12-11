# End-to-end Python example

This example takes a small 1000 Genomes VCF<sup><a href="#reference-1">1</a>,<a href="#reference-2">2</a></sup> through conversion, quality
control, PCA, whole-genome regression (WGR), GWAS, meta-analysis, and LD clumping.
The VCF is the repository's [1000 Genomes tutorial dataset](https://github.com/empirico-oss/empiroar/tree/main/examples/1000-genomes):
2,504 samples and 1,000 SNPs on GRCh38.
The phenotypes are synthetic: the example demonstrates the workflow, rather
than drawing conclusions about disease risk.

Run the Python blocks in order in the same session, starting from the root
of an empiROAR repository checkout. The example runs locally with the core
`empiroar` Python package.

## 1. Set up Python

Use Python 3.11 or later and install the tutorial dependencies:

```bash
pip install "empiroar[polars,viz]" scikit-learn
```

Use a new output directory each time you repeat the example to keep earlier
results separate.

```python
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl

DATA = f"empiroar-example/{uuid4().hex[:8]}"
Path(DATA).mkdir(parents=True)
```

## 2. Locate the example data

The example data is in `examples/1000-genomes/data/` of an empiROAR repository
checkout. It holds the 2,504 samples of the 1000 Genomes Phase 3 panel, taken
from the high-coverage phased release, and 1,000 SNPs selected across
chromosomes 1–22, with no missing calls. `samples.tsv` gives each sample's
official population and superpopulation. See the dataset's
[README](https://github.com/empirico-oss/empiroar/tree/main/examples/1000-genomes)
for how the variants were selected and how to regenerate the files.

```python
EXAMPLE_DATA = "examples/1000-genomes/data"
vcf_path = f"{EXAMPLE_DATA}/1000g-grch38-2504-1000snps.vcf.gz"
sample_labels = pl.read_csv(f"{EXAMPLE_DATA}/samples.tsv", separator="\t")
print(sample_labels.group_by("superpopulation").len().sort("superpopulation"))
```

## 3. Convert the VCF to ROAR

[Conversion](convert.md) creates the shared ROAR input for the later analyses.
Here, hard calls come from the VCF's genotype calls.

`config.run()` returns a handle for the completed analysis.
`RoarDataset.from_run(handle)` opens the ROAR output. Later configs accept this
reader in place of a path and record which run produced their input.

```python
from empiroar.core import ConvertConfig
from empiroar.results import RoarDataset

raw_handle = ConvertConfig(
    f"{DATA}/raw.roar",
    vcf=vcf_path,
    hard_calls="file",
    **{"from": "vcf"},
).run()
raw = RoarDataset.from_run(raw_handle)
summary = raw.summary
if summary is not None:
    print(f"{raw.variants.count_rows():,} variants, {summary.total_sample_count:,} samples")
```

See [input and output formats](formats.md) for other genotype formats.

## 4. Check sample and variant quality

[Variant QC](variant-qc.md) summarizes allele frequencies and missing calls.
[Sample QC](sample-qc.md) summarizes call rates and other sample-level metrics.
The sample-ID lists requested here will also help create a synthetic phenotype.

```python
from empiroar.core import SampleQcConfig, VariantQcConfig

VariantQcConfig(raw, f"{DATA}/variant-qc", sample_ids=True).run()
SampleQcConfig(raw, f"{DATA}/sample-qc").run()
vqc = pl.scan_parquet(
    f"{DATA}/variant-qc/**/*.parquet", hive_partitioning=True
).with_columns(
    (pl.col("n_missing") / (pl.col("n_missing") + pl.col("n_not_missing")))
    .alias("missing_fraction")
)
sqc = pl.scan_parquet(
    f"{DATA}/sample-qc/**/*.parquet", hive_partitioning=True
)
print(vqc.select("maf", "missing_fraction").collect().describe())
print(sqc.select("call_rate").collect().describe())
```

For this demonstration, retain variants with at most 2.5% missing calls and at
least two alternate-allele copies. These are example thresholds, not a complete
study QC protocol. In a real analysis, review sample quality and relatedness too;
see [KING](king.md). Hardy–Weinberg filtering needs particular care when a dataset
contains several populations, so this example does not apply a pooled HWE filter.

```python
from empiroar.core import VariantFilterConfig

filtered_handle = VariantFilterConfig(
    raw,
    f"{DATA}/filtered.roar",
    max_missing=0.025,
    min_mac=2,
).run()
filtered = RoarDataset.from_run(filtered_handle)
print(f"{filtered.variants.count_rows():,} variants after filtering")
```

See [variant filtering](variant-filter.md) for filtering by sample set or variant list.

## 5. Prune variants and calculate PCs

For PCA, use common variants with reduced LD so that dense groups of correlated
variants do not dominate the result. The pruning parameters below are for this
example; see [choosing PCA variants](pca.md#choosing-variants).

```python
from empiroar.core import LdPruneConfig, PcaConfig

pca_prune = f"{DATA}/pca-prune"
LdPruneConfig(
    filtered,
    pca_prune,
    r2=0.1,
    min_maf=0.01,
    max_missing=0.025,
).run()
PcaConfig(
    filtered,
    f"{DATA}/pca",
    variants=pca_prune,
    k=4,
    solver="randomized",
    power_iterations=20,
    seed=1,
    loadings=True,
).run()
pcs = pl.scan_parquet(
    f"{DATA}/pca/scores/**/*.parquet", hive_partitioning=True
).select("sample_id", "PC1", "PC2", "PC3", "PC4").drop_nulls().collect()
```

`variants=pca_prune` reads the retained variants directly from the pruning
output. There is no need to concatenate chromosome files or create another
ROAR dataset for PCA. See [using pruning output as a variant list](ld.md#using-prune-output-as-a-variant-list).
The saved loadings can also be used to [project other samples](pca.md).

## 6. Define sample sets and create example phenotypes

To demonstrate multiple sample sets, group samples into
clusters using PC1 and PC2. With limited example variants, the data clusters
into 2 groups. These are exploratory clusters, not validated ancestry labels.
Real cohort definitions need study-specific review. The table compares each
cluster with the official superpopulation labels.

```python
from sklearn.cluster import KMeans

labels = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(
    pcs.select("PC1", "PC2").to_numpy()
)
pcs = pcs.with_columns(pl.Series("cluster", labels))
sample_sets = {}
for label in sorted(set(labels.tolist())):
    name = f"cluster_{label}"
    members = pcs.filter(pl.col("cluster") == label)
    path = f"{DATA}/{name}.txt"
    Path(path).write_text("\n".join(members["sample_id"].to_list()) + "\n")
    sample_sets[name] = path

print(
    pcs.join(sample_labels.select(pl.col("iid").alias("sample_id"), "superpopulation"), on="sample_id")
    .pivot(on="superpopulation", index="cluster", values="sample_id", aggregate_function="len")
    .fill_null(0)
    .sort("cluster")
)
```

Create one binary trait influenced by two common variants and one random
binary trait. The first variant has weight 1 and the second weight 0.5, so the
second has a smaller effect. Normal noise with standard deviation 2 keeps the
first trait from being a deterministic genotype label. Splitting at each
cluster's median gives balanced cases and controls within that cluster. The
random trait has the same case count, with cases assigned at random. Neither
trait represents an observed disease.

```python
causal = (
    vqc.filter((pl.col("maf") > 0.4) & (pl.col("n_missing") == 0))
    .sort("genetic_entity_id")
    .unique("chrom", keep="first", maintain_order=True)
    .select("genetic_entity_id", "het_sample_ids", "hom_alt_sample_ids")
    .limit(2)
    .collect()
)
if causal.height < 2:
    raise RuntimeError("Fewer than two complete common variants are available for the synthetic trait.")
ids = pcs["sample_id"].to_list()
rng = np.random.default_rng(42)
risk = rng.normal(0, 2.0, len(ids))
for variant, weight in zip(causal.iter_rows(named=True), [1.0, 0.5]):
    hets = set(variant["het_sample_ids"])
    hom_alts = set(variant["hom_alt_sample_ids"])
    risk += weight * np.array([int(i in hets) + 2 * int(i in hom_alts) for i in ids])
planted = np.zeros(len(ids), dtype=np.int64)
for label in np.unique(labels):
    mask = labels == label
    planted[mask] = (risk[mask] > np.median(risk[mask])).astype(np.int64)
phenotypes = pl.DataFrame({
    "person_id": ids,
    "planted_trait": planted,
    "noise_trait": rng.permutation(planted),
})
covariates = pcs.select(
    pl.col("sample_id").alias("person_id"), "PC1", "PC2", "PC3", "PC4"
)
pheno_path = f"{DATA}/phenotypes.parquet"
covar_path = f"{DATA}/covariates.parquet"
phenotypes.write_parquet(pheno_path)
covariates.write_parquet(covar_path)
print("Variants used to generate planted_trait:", causal["genetic_entity_id"].to_list())
```

See [phenotype and covariate formats](formats.md#phenotype-data) for sample
IDs, missing values, and supported types.

## 7. Fit WGR and generate LOCO offsets

[WGR](wgr.md) fits a whole-genome model and produces leave-one-chromosome-out
(LOCO) offsets for GWAS. This example uses a separate, less stringently pruned
set of common variants for WGR. Pruning checks variants within its configured
windows; it does not guarantee that every retained pair across the genome has
an r² below the threshold. For study-scale marker selection, see [WGR](wgr.md).

Like PCA, WGR reads the retained variants directly from the pruning output
through `variants`. GWAS still tests the full filtered dataset.

```python
from empiroar.core import WgrConfig
from empiroar.results import WgrResults

wgr_prune = f"{DATA}/wgr-prune"
LdPruneConfig(
    filtered,
    wgr_prune,
    r2=0.15,
    min_maf=0.01,
    max_missing=0.025,
).run()
traits = ["planted_trait", "noise_trait"]
wgr_handle = WgrConfig(
    filtered,
    pheno_path,
    covar_path,
    f"{DATA}/wgr",
    variants=wgr_prune,
    phenotypes=traits,
    trait_type="binary",
    sample_set=sample_sets,
).run()
wgr = WgrResults.from_run(wgr_handle)
```

## 8. Run GWAS and combine cohort results

[GWAS](gwas.md) tests the variants in the filtered dataset using the WGR offsets.
It uses the same phenotypes, covariates, and sample sets as WGR. Setting
`meta_output_dir` also requests [fixed-effect meta-analysis](meta.md) across
eligible cohort results.

```python
from empiroar.core import GwasConfig
from empiroar.results import GwasResults

gwas_handle = GwasConfig(
    filtered,
    pheno_path,
    f"{DATA}/gwas",
    covariate_data=covar_path,
    loco_root=wgr,
    phenotypes=traits,
    trait_type="binary",
    sample_set=sample_sets,
    meta_output_dir=f"{DATA}/meta",
).run()
gwas = GwasResults.from_run(gwas_handle)
associations = pl.scan_parquet(
    f"{DATA}/gwas/**/*.parquet", hive_partitioning=True
)
print(
    associations.select("sample_set_id", "phenotype_id", "p_value")
    .group_by("sample_set_id", "phenotype_id")
    .agg(pl.len().alias("variants"), pl.col("p_value").min().alias("smallest_p"))
    .sort("sample_set_id", "phenotype_id")
    .collect()
)
```

This small dataset may yield few eligible meta-analysis rows or no significant
associations. Case counts, allele counts, and the regression test used determine
which rows enter meta-analysis; see [meta-analysis filters](meta.md). A missing
meta-analysis result does not necessarily mean the GWAS job failed.

## 9. Plot results and clump association signals

[QQ and Manhattan plots](gwas.md#plot-qq-and-manhattan) show the distribution of
p-values and the locations of association signals. Plot one phenotype in one
sample set at a time. By default, the Manhattan plot draws variants with
p ≥ 10⁻³ as one point per 1 Mb background cell; `keep_all_below=1.0` draws
every tested variant, which suits a dataset this small.

```python
from empiroar.results import phenotypes as select_phenotypes, sample_sets as select_sets
from empiroar.integrations.viz.qq import qq_plot
from empiroar.integrations.viz.manhattan import manhattan_plot

cohort = next(iter(sample_sets))
results = gwas.results.filter(select_phenotypes("planted_trait") & select_sets(cohort))
qq_plot(results)
manhattan_plot(results, keep_all_below=1.0)
```

If meta-analysis produced results, [LD clumping](ld.md#ld-clumping-ld-clump)
groups nearby associated variants using an LD reference. This example uses one
cluster as the reference rather than pooling all clusters. For real multi-ancestry
results, choose an appropriate reference population and assess differences in LD.
The generic Parquet input identifies the meta-analysis p-value column explicitly.

```python
from empiroar.core import LdClumpConfig

# Run this block only when the meta-analysis output contains result rows.
LdClumpConfig(
    filtered,
    f"{DATA}/clumps",
    parquet_results=f"{DATA}/meta",
    parquet_variant_id_field="genetic_entity_id",
    parquet_p_field="meta_p_value",
    parquet_chrom_field="chrom",
    parquet_pos_field="position",
    parquet_phenotype_field="phenotype_id",
    include_samples=sample_sets[cohort],
    clump_p1=5e-8,
).run()
```

No clumps are expected if no eligible variant meets the p-value threshold.
See [reading clump results](ld.md#read-clump-summaries-and-leads).

## Find outputs and run details

All inputs created by Python and all analysis outputs are under `DATA`.
Conversion and filtering write a dataset catalog in `metadata.json`. The
other analyses write [run metadata](run-metadata.md) with their parameters and
execution details.

| Output | Location under `DATA` |
| --- | --- |
| Converted and filtered genotypes | `raw.roar/`, `filtered.roar/` |
| Variant and sample QC | `variant-qc/`, `sample-qc/` |
| PCA marker selection and scores | `pca-prune/`, `pca/` |
| WGR marker selection and offsets | `wgr-prune/`, `wgr/` |
| Per-cohort associations | `gwas/` |
| Meta-analysis | `meta/` |
| Optional LD clumps | `clumps/` |

## Acknowledgements

The 1000 Genomes data in this example were generated at the New York Genome
Center with funds provided by NHGRI Grants 3UM1HG008901-03S1 and
3UM1HG008901-04S2. Some of the cell lines were obtained from the NIGMS Human
Genetic Cell Repository at the Coriell Institute for Medical Research. See the
[dataset README](https://github.com/empirico-oss/empiroar/tree/main/examples/1000-genomes#data-use-and-acknowledgements)
for the data reuse terms.

## References

1. <a id="reference-1"></a>[1000 Genomes Project / International Genome Sample Resource](https://www.internationalgenome.org/): the public genetic variation resource used in this example.
2. <a id="reference-2"></a>[Byrska-Bishop et al. (2022), High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios](https://doi.org/10.1016/j.cell.2022.08.004): the phased release the example variants are selected from.
