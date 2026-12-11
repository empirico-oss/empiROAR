# Sample-QC Hail oracle

Checks that every per-sample field `empiroar sample-qc` writes agrees with
`hl.sample_qc` on the same input files.

## What this is for

`cargo test -p empiroar-variant-ops` already proves the sample-qc kernel
against a dense per-genotype count, over every storage coding a dataset can
carry (alt-major, minor-encoded, reference-aligned, and complemented rows). That
catches a coding mistake in the kernel. It cannot catch a shared
misunderstanding of what a field *means*: both sides of that test are ours.

This harness asks Hail:

```text
synthetic cohort ──> cohort.vcf / cohort.{bed,bim,fam}
                      ├──> empiroar convert ──> empiroar sample-qc ──> parquet
                      └──> hl.import_vcf / hl.import_plink ──> hl.sample_qc
assert parquet == hail, field by field, sample by sample
```

Both sides read the file the generator wrote, so no empiroar code touches the
reference side.

## Prerequisites

| Dependency | Used for | If missing |
|---|---|---|
| `hail` and a JVM (Java 8 or 11) | the reference implementation | the whole run reports `SKIPPED` |
| `pyarrow` | reading the empiroar parquet back | the whole run reports `SKIPPED` |
| an `empiroar` binary | `convert` and `sample-qc` | built by the run itself |

Hail pulls in PySpark and is not in `uv.lock`. Install it into an isolated
environment:

```bash
uv venv /tmp/hail-oracle -p 3.11
uv pip install -p /tmp/hail-oracle/bin/python hail pyarrow
/tmp/hail-oracle/bin/python tests/end_to_end_tests/sample_qc_hail_oracle/run_oracle.py
```

A run where nothing was compared exits non-zero unless `--allow-all-skipped` is
passed: a silent all-skip is indistinguishable from a pass.

Useful flags:

- `--workdir DIR` keep the workspace instead of a temporary directory
- `--empiroar PATH` use an existing binary
- `--case NAME` run one case (repeatable)
- `--allow-all-skipped` exit zero when Hail is absent

## Cases

Every case runs `--all-samples` plus one or more random `--sample-set`
subsets (`sample_set_<n>=<file>`, the names the `--sample-file` numbering
produces), and each subset is compared against Hail after `filter_cols` to the
same IDs, so `n_singleton` is checked against allele counts taken within the
subset.

| Case | What it exercises |
|---|---|
| `vcf_mixed` | transitions, transversions, single-mismatch equal-length alleles (a SNP to Hail), MNPs, insertions, deletions, and complex alleles; rare, common and ALT-frequency-above-half sites, the last stored complemented after minor-allele encoding |
| `vcf_missing_heavy` | sites 30-60% missing next to complete ones, mostly rare |
| `vcf_multiallelic` | up to three ALTs per record; `convert` splits them, Hail runs `split_multi_hts` |
| `vcf_chromosome_restricted` | `--chromosomes chr2,chr3` against a Hail contig filter, single-threaded |
| `vcf_sparse` | 40 rare sites, so most samples have no hom-var, transversion or deletion and the ratios come back null on both sides |
| `vcf_many_slots` | 4000 samples under `--sample-qc-memory-mib 1` with 8 threads, so partial accumulators from several slots are merged |
| `plink_mixed` | the same allele shapes through a PLINK 1 fileset (A1 = ALT, read by Hail with `a2_reference=True`) |

Not covered here, and why:

- `*` alleles: `convert --from vcf` refuses them, so there is no dataset to run.
  `n_star` is still compared (it is zero on both sides).
- Reference-aligned datasets (`convert --reference`): alignment can swap REF and
  ALT relative to the input file, which Hail does not see. That storage tier is
  covered by the kernel equivalence test.

## What is compared

All 17 `sample_qc` fields empiroar writes: `call_rate`, the thirteen counts and
the three ratios. Counts must be equal. Floats must agree to a relative
tolerance of `1e-12`, since both sides divide the same two integers. A null on
one side must be a null on the other. The set of sample IDs must match too.

## Reading the output

One line per (case, sample set): `OK`, or `FAIL` with the first disagreements as
`sample.field: empiroar=... hail=...`. The summary counts both, and the exit
code is non-zero if anything failed or nothing was compared.
