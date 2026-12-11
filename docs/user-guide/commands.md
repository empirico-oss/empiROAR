# Tools

`empiroar` commands are referred to as **tools**. Tools primarily operate on and output files, with configuration options passed via CLI flags or Python configuration class arguments. 

Operations can be chained by passing the output from one tool as an input to the next. The graph below shows which tools take outputs from other tools as inputs:

```mermaid
flowchart LR
    raw[PLINK / BGEN / PGEN / VCF] --> convert
    convert --> vf[variant-filter]
    convert --> vqc[variant-qc]
    convert --> sqc[sample-qc]
    vf --> king & grm & pca
    king -- unrelated samples --> wgr
    pca -- PC covariates --> wgr
    convert --> gwas
    wgr -- optional LOCO offsets --> gwas
    gwas --> meta & ld[ld-clump] & cond[gwas-conditional]
    meta --> mr[experimental mr]
```

## Tool index
See the tool directory page for links to tool-specific user guides

## Find the right tool

| I want to… | Tool | Primary Inputs | Primary Outputs |
| --- | --- | --- | --- |
| Convert PLINK / BGEN / PGEN / VCF to or from ROAR | [`convert`](convert.md) | Genotype files | ROAR dataset |
| Drop variants by MAC, MAF, missingness, or explicit list | [`variant-filter`](variant-filter.md) | ROAR dataset | Filtered ROAR dataset |
| Get per-variant QC statistics | [`variant-qc`](variant-qc.md) | ROAR dataset | QC table |
| Get per-sample QC statistics | [`sample-qc`](sample-qc.md) | ROAR dataset | QC table |
| Find related samples | [`king`](king.md) | ROAR dataset | Kinship table, prune list |
| Build a relatedness matrix | [`grm`](grm.md) | ROAR dataset | GRM |
| Compute or project principal components | [`pca`](pca.md) | ROAR dataset | PCs, loadings |
| Fit whole-genome regression (REGENIE step 1) | [`wgr`](wgr.md) | ROAR, phenotypes, covariates | LOCO offsets |
| Run a GWAS (REGENIE step 2) | [`gwas`](gwas.md) | ROAR, phenotypes, optional covariates and LOCO offsets | Association results |
| Condition on lead variants | [`gwas-conditional`](gwas-conditional.md) | GWAS inputs and lead variants | Conditional GWAS results |
| Test phenotype–phenotype associations | [`pheno-assoc`](pheno-assoc.md) | Phenotype tables | Association results |
| Combine cohorts | [`meta`](meta.md) | GWAS results | Meta-analysis results |
| Compute LD, prune, or clump | [`ld`](ld.md) | ROAR, optional GWAS results | LD pairs, prune lists, clumps |
| Run Mendelian randomization | [`experimental mr`](#experimental-tools) | GWAS / meta results | MR estimates |

Each tool page shows both **CLI** and **Python** usage examples.

## Command line

```
empiroar <TOOL> [OPTIONS]

COMMANDS:
    gwas                   Run GWAS analysis
    gwas-conditional       Run stepwise conditional GWAS analysis within a region
    gwas-conditional-loci  Discover loci from a GWAS output, then run stepwise conditioning in each
    meta                   Run IVW meta-analysis on existing GWAS Parquet output
    convert                Ingest PLINK, VCF/BCF, BGEN, PGEN, trees, or Roar, or export with --to
    wgr                    Run WGR analysis (LOCO offset generation)
    pca                    Run principal component analysis
    pca-project            Project genotypes onto a reference PCA's loadings
    grm                    Build a standardized genetic relationship matrix (sparse or dense)
    grm-gather             Gather a scattered screen-refine GRM into one GCTA/SAIGE file
    king                   KING-robust pairwise kinship
    variant-qc             Run variant quality control analysis
    sample-qc              Per-sample quality control metrics
    variant-filter         Filter variants and samples from a Roar dataset
    ld-prune               LD-pruning (variant-list output)
    ld-clump               LD-clumping around independent lead signals
    ld                     Window-based pairwise LD report
    pheno-assoc            Phenotype-phenotype association
    experimental           Prototype analyses (see below)
    citation               Print the citation for this build
    help                   Show help message
```

`empiroar citation` prints one sentence naming this build's version and
commit. `empiroar citation --bibtex` prints the same facts as a BibTeX entry.
A build with no recorded commit points at the repository.

For command-specific help:

```bash
empiroar <tool> --help
```

See each tool's page for detailed options, output formats, and examples. The
[Run Metadata catalog](run-metadata.md#analysis-catalog) lists the tools that
write run metadata files.

## Experimental tools

Experimental tools that are currently in early development are exposed as subcommands nested under `empiroar experimental`.
These tools provide no stability guarantees and may lack features standard in other tools.
Experimental tools may experience breaking changes or be removed in any future release.

```
empiroar experimental <TOOL> [OPTIONS]

TOOLS:
    mr             Pairwise Mendelian randomization from GWAS summary statistics
    finemap-susiex Multi-ancestry fine-mapping of GWAS regions (SuSiEx port)
    gwas-filter    Keep GWAS rows at or below a p-value threshold
    hail-filter    Filter an AoU Hail Table GWAS by Pvalue
    multicombo     Composite genotypes from ordered conditions over several variants
    burden         Aggregate gene burdens into pseudo-variants
    sample         Draw a reproducible random genome-wide subset of variants
```

Run `empiroar experimental <tool> --help` for its options.

### Migrating `burden` and `sample`

Replace `empiroar burden` with `empiroar experimental burden` and
`empiroar sample` with `empiroar experimental sample` in scripts and workflows.
The old top-level spellings are no longer accepted. Flags, defaults, ROAR outputs,
and [write modes](configuration.md#write-modes) are unchanged. Both tools ship
in the default CLI build. `sample-qc` remains a separate top-level command.

```bash
empiroar experimental burden --input cohort.roar --burdens masks.parquet --output burden.roar
empiroar experimental sample --input cohort.roar --count 100 --seed 42 --output subset.roar
```
