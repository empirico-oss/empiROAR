# References

empiROAR and the methods it implements are described in academic publications. If you use empiROAR in published work, please cite empiROAR and the papers for the methods you used.

## Citing empiROAR

> Jakubosky, D., Avila, R., Bartell, E., Romer, Z., Stepanovich, G., Karra, N., McInnes, G., Bruse, S., Cajes, B. & Gottesman, O. empiROAR: a next-generation toolkit for biobank-scale genetic studies. Manuscript in preparation (2026).

This entry will be replaced with the preprint reference when it is posted.

`empiroar citation` and `empiroar.core.citation()` print the citation for the build you ran, including the version and commit. `empiroar citation --bibtex` prints the same facts as a BibTeX entry.

## Methods by command

### Quality control

[`variant-qc`](user-guide/variant-qc.md) tests Hardy–Weinberg equilibrium with a two-sided exact test with mid-p correction, matching Hail's `hardy_weinberg_test`.

- Wigginton JE, Cutler DJ, Abecasis GR. A note on exact tests of Hardy–Weinberg equilibrium. *Am. J. Hum. Genet.* 76(5), 887–893 (2005). [doi:10.1086/429864](https://doi.org/10.1086/429864)
- Graffelman J, Moreno V. The mid p-value in exact tests for Hardy–Weinberg equilibrium. *Stat. Appl. Genet. Mol. Biol.* 12(4) (2013). [doi:10.1515/sagmb-2012-0039](https://doi.org/10.1515/sagmb-2012-0039)

[`sample-qc`](user-guide/sample-qc.md) computes Hail's `sample_qc` metrics, with Hail's column names and definitions. Cite Hail, listed under [Formats and command conventions](#formats-and-command-conventions).

### Principal components

[`pca`](user-guide/pca.md) normalizes each variant by its allele frequency, as in Hail's `hwe_normalized_pca`, following Patterson et al. The randomized solver uses the randomized range finder with subspace iteration of Halko et al.

- Patterson N, Price AL, Reich D. Population structure and eigenanalysis. *PLoS Genet.* 2(12), e190 (2006). [doi:10.1371/journal.pgen.0020190](https://doi.org/10.1371/journal.pgen.0020190)
- Halko N, Martinsson PG, Tropp JA. Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Rev.* 53(2), 217–288 (2011). [doi:10.1137/090771806](https://doi.org/10.1137/090771806)

### Whole-genome regression and association testing

[`wgr`](user-guide/wgr.md) and [`gwas`](user-guide/gwas.md) follow the two-step approach introduced by REGENIE: ridge regression on the whole genome to produce leave-one-chromosome-out predictions, then association tests that use those predictions.

- Mbatchou J, Barnard L, Backman J, et al. Computationally efficient whole-genome regression for quantitative and binary traits. *Nat. Genet.* 53, 1097–1103 (2021). [doi:10.1038/s41588-021-00870-7](https://doi.org/10.1038/s41588-021-00870-7)

- Firth D. Bias reduction of maximum likelihood estimates. *Biometrika* 80(1), 27–38 (1993). [doi:10.1093/biomet/80.1.27](https://doi.org/10.1093/biomet/80.1.27)
- Dey R, Schmidt EM, Abecasis GR, Lee S. A fast and accurate algorithm to test for binary phenotypes and its application to PheWAS. *Am. J. Hum. Genet.* 101(1), 37–49 (2017). [doi:10.1016/j.ajhg.2017.05.014](https://doi.org/10.1016/j.ajhg.2017.05.014)
- Zhou W, Nielsen JB, Fritsche LG, et al. Efficiently controlling for case-control imbalance and sample relatedness in large-scale genetic association studies. *Nat. Genet.* 50, 1335–1341 (2018). [doi:10.1038/s41588-018-0184-y](https://doi.org/10.1038/s41588-018-0184-y)

### Kinship

[`king`](user-guide/king.md) implements the KING-robust kinship estimator. The kinship table columns follow PLINK 2's `--make-king-table`, and results are validated against PLINK 2.

- Manichaikul A, Mychaleckyj JC, Rich SS, et al. Robust relationship inference in genome-wide association studies. *Bioinformatics* 26(22), 2867–2873 (2010). [doi:10.1093/bioinformatics/btq559](https://doi.org/10.1093/bioinformatics/btq559)

### Relationship matrix

[`grm`](user-guide/grm.md) uses the per-variant standardization of VanRaden (method 2) and Yang et al., and writes matrices that SAIGE and GCTA/fastGWA can read.

- VanRaden PM. Efficient methods to compute genomic predictions. *J. Dairy Sci.* 91(11), 4414–4423 (2008). [doi:10.3168/jds.2007-0980](https://doi.org/10.3168/jds.2007-0980)
- Yang J, Benyamin B, McEvoy BP, et al. Common SNPs explain a large proportion of the heritability for human height. *Nat. Genet.* 42, 565–569 (2010). [doi:10.1038/ng.608](https://doi.org/10.1038/ng.608)
- Jiang L, Zheng Z, Qi T, et al. A resource-efficient tool for mixed model association analysis of large-scale data. *Nat. Genet.* 51, 1749–1755 (2019). [doi:10.1038/s41588-019-0530-8](https://doi.org/10.1038/s41588-019-0530-8)

### Linkage disequilibrium

[`ld`, `ld-prune` and `ld-clump`](user-guide/ld.md) follow PLINK's options and output conventions for unphased r², pruning and clumping, and are tested against PLINK output. Cite PLINK, listed under [Formats and command conventions](#formats-and-command-conventions).

### Meta-analysis

[`meta`](user-guide/meta.md) implements inverse-variance-weighted fixed effects, as in METAL, and DerSimonian–Laird random effects. Results are tested against PLINK 1.9 `--meta-analysis`.

- Willer CJ, Li Y, Abecasis GR. METAL: fast and efficient meta-analysis of genomewide association scans. *Bioinformatics* 26(17), 2190–2191 (2010). [doi:10.1093/bioinformatics/btq340](https://doi.org/10.1093/bioinformatics/btq340)
- DerSimonian R, Laird N. Meta-analysis in clinical trials. *Control. Clin. Trials* 7(3), 177–188 (1986). [doi:10.1016/0197-2456(86)90046-2](https://doi.org/10.1016/0197-2456(86)90046-2)

### Experimental tools

`experimental finemap-susiex` implements SuSiEx multi-ancestry fine-mapping.

- Yuan K, Longchamps RJ, Pardiñas AF, et al. Fine-mapping across diverse ancestries drives the discovery of putative causal variants underlying human complex traits and diseases. *Nat. Genet.* 56, 1841–1850 (2024). [doi:10.1038/s41588-024-01870-z](https://doi.org/10.1038/s41588-024-01870-z)

`experimental mr` computes inverse-variance-weighted Mendelian randomization estimates from summary statistics.

- Burgess S, Butterworth A, Thompson SG. Mendelian randomization analysis with multiple genetic variants using summarized data. *Genet. Epidemiol.* 37(7), 658–665 (2013). [doi:10.1002/gepi.21758](https://doi.org/10.1002/gepi.21758)

## Formats and command conventions

[`convert`](user-guide/convert.md) reads and writes PLINK 1 BED and PLINK 2 PGEN filesets, and several commands follow PLINK's options and output conventions.

- Purcell S, Neale B, Todd-Brown K, et al. PLINK: a tool set for whole-genome association and population-based linkage analyses. *Am. J. Hum. Genet.* 81(3), 559–575 (2007). [doi:10.1086/519795](https://doi.org/10.1086/519795)
- Chang CC, Chow CC, Tellier LCAM, et al. Second-generation PLINK: rising to the challenge of larger and richer datasets. *GigaScience* 4(1) (2015). [doi:10.1186/s13742-015-0047-8](https://doi.org/10.1186/s13742-015-0047-8)

[`sample-qc`](user-guide/sample-qc.md), [`variant-qc`](user-guide/variant-qc.md) and [`pca`](user-guide/pca.md) match Hail's definitions, and `hail-filter` reads Hail tables. Hail asks to be cited by the version used; `hl.citation()` prints it.

- Hail Team. Hail 0.2. [https://github.com/hail-is/hail](https://github.com/hail-is/hail)

ROAR datasets store genotypes as [Roaring bitmaps](https://roaringbitmap.org/) in [Apache Parquet](https://parquet.apache.org/) files. See [Input/Output Formats](user-guide/formats.md).

## Data

The [end-to-end example](user-guide/end-to-end-example.md) uses a subset of the 1000 Genomes Project high-coverage data, generated at the New York Genome Center and distributed by the [International Genome Sample Resource](https://www.internationalgenome.org/). The [dataset README](https://github.com/empirico-oss/empiroar/tree/main/examples/1000-genomes) describes the subset and its data reuse terms.

- Byrska-Bishop M, Evani US, Zhao X, et al. High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell* 185(18), 3426–3440.e19 (2022). [doi:10.1016/j.cell.2022.08.004](https://doi.org/10.1016/j.cell.2022.08.004)

## Licenses

Citations are separate from software licenses. Third-party license notices are in [THIRD_PARTY_NOTICES.md](https://github.com/empirico-oss/empiroar/blob/main/THIRD_PARTY_NOTICES.md) and [THIRD_PARTY_LICENSES.md](https://github.com/empirico-oss/empiroar/blob/main/THIRD_PARTY_LICENSES.md) at the repository root.
