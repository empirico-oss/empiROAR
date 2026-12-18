# Run metadata

The analyses in the [catalog](#analysis-catalog) write one **run metadata file**
next to their results. It records the run ID, annotations, tool version,
machine, completion status, inputs, parameters, and summary counts. This file
lets you find and interpret a run without opening its result tables.

This page explains the metadata format shared by these analyses. The per-command pages
describe each command's result files.

## Where the run metadata file is { #where-the-run-metadata-file-is }

```text
{output_root}/metadata/{prefix}__{run_id}.jsonl
{output_root}/logs/{command}_run__{run_id}.log
```

- One file per run, one JSON object on one line.
- `{prefix}` identifies the analysis (see [the catalog](#analysis-catalog)); the
  `__` separator is part of the name.
- The CLI generates a UUID for each run by default and uses the same ID in the
  run metadata file and log.
- `{output_root}` is usually the command's `--output`. The exceptions are in the
  catalog.

Run metadata files are written under the result root,
subject to the command's output restrictions.

For example, if `ld-prune` runs with `--output /results/ld-prune` and generates
the ID `8bf76aa8-e6d7-4cea-a244-bc8945145320`, it writes
`/results/ld-prune/metadata/ld_prune_run__8bf76aa8-e6d7-4cea-a244-bc8945145320.jsonl`
and `/results/ld-prune/logs/ld_prune_run__8bf76aa8-e6d7-4cea-a244-bc8945145320.log`.

## Document shape

The metadata document has common fields describing the run and an
`analysis_specific` object containing results and settings for that analysis.
The common fields are shared by all analyses; `analysis_specific` contains
the fields unique to each analysis.

```json
{
  "metadata_schema_version": 3,
  "parameter_resolution": [
    { "name": "r2_threshold", "kind": "parameter", "value": 0.1, "origin": "explicit", "source": "cli" }
  ],
  "analysis_type": "ld-prune",
  "run_id": "8bf76aa8-e6d7-4cea-a244-bc8945145320",
  "created_at": "2026-01-01T00:00:00Z",
  "output_root": "/results/ld-prune",
  "duration_seconds": 12.5,
  "tool_version": "0.3.0",
  "git_commit_hash": "abc123def456",
  "machine_info": { "os": "linux", "arch": "x86_64", "num_cpus": 8, "cpu_info": "...", "blas_backend": "Intel MKL (static)", "total_ram_gb": 64.0 },
  "tags": ["ukb", "eur"],
  "description": "EUR pruning for PCA",
  "status": "ok",
  "analysis_specific": {
    "inputs": { "genetic_data_path": "/data/cohort.roar", "output_dir": "/results/ld-prune" },
    "parameters": { "r2_threshold": 0.1, "window_kb": 500, "window_variants": 50, "...": "..." },
    "sample_sets": [ { "sample_set_id": "EUR", "total_input": 200, "total_kept": 60, "...": "..." } ]
  }
}
```

### Common metadata fields { #envelope-fields }

| Field | Always present | Meaning |
|---|---|---|
| `metadata_schema_version` | yes | Always `3`. Readers reject documents without it. |
| `analysis_type` | yes | Which analysis wrote the document (for example `gwas`, `ld-prune`, `meta_ivw_fe`). |
| `run_id` | yes | The run's id; also the suffix of the file name. |
| `created_at` | yes | RFC 3339 time the run started. |
| `output_root` | yes | Output directory containing this run's `metadata/` folder. |
| `duration_seconds` | yes | Wall-clock seconds from run start to the run metadata file write: setup, input loading, compute, and output finalization. For a failed run, the time until the failure. |
| `tool_version`, `git_commit_hash` | yes | The empiROAR build that ran. |
| `machine_info` | yes | OS, architecture, CPU count and model, BLAS backend, total RAM. |
| `tags` | yes | From `--tags`; `[]` when none were given. |
| `description` | no | From `--description`; absent when not given. |
| `status` | yes | `ok`, `completed_with_failures`, or `failed`. See [Status](#status). |
| `error_totals` | no | Counts of analysis tasks with exceptions, failures, or diagnostics, grouped by kind. Reported by GWAS, WGR, pheno-assoc, and pairwise MR. Details are in `analysis_specific.error_summary`. |
| `resource_profile` | no | Memory and CPU summary. Present when `--resource-profile` was set. |
| `parameter_resolution` | yes | Effective parameter values and inputs, including whether they were supplied explicitly, defaulted, or derived. Present even for failed runs; `[]` if none were recorded. The startup log displays the same information, grouped into parameters and inputs and sorted by name. |
| `analysis_specific` | yes | Settings, summary counts, and other details specific to the analysis; documented in its schema. |

Each `parameter_resolution` entry has `name`, `kind` (`parameter` or `input`),
`value` (any JSON value), and `origin` (`explicit`, `default`, or `derived`).
`source` (`cli` or `python`) is present only when `origin` is `explicit`.
`derived_from` (parent names, in stored order) is present only when `origin`
is `derived`.

GWAS also writes `analysis_specific.resolved_strategy`. That object states the
path the run will take (score versus Fisher's exact, Firth versus SPA, LOCO,
inline meta, consistent-test-type) and lists explicit flags the resolved
configuration ignored, in CLI spelling (`--firth-threshold`). The startup log
prints the trait type, the first test, and the correction after the parameter
banner. It adds a feature line only when that feature is on, or when it was
requested and could not run. A default-off feature stays in this object and is
omitted from the log. The log warns on each inert flag.
When `--trait-type` is omitted, the block says `auto-detect` and states the
binary path; a quantitative cohort is resolved only after phenotypes load, so
that startup block is the binary default rather than the path the rows will
take.

GWAS writes `analysis_specific.scheduling` when `--phenotype-batch-size` or
`--memory-budget` was given. A run with neither flag omits the key. The object has three
parts, each present under its own rule:

- `estimated` is the decision made before the scan. It is present whenever
  `scheduling` is, even if the run failed or had nothing to scan. The one
  exception is a `--memory-budget` run that failed before its budget was
  decided, for example on an unreadable input; that
  failed run's metadata has no `scheduling`.
    - `source`: `explicit` (`--phenotype-batch-size`), `budget`
      (`--memory-budget` with a size), or `auto` (`--memory-budget auto`).
    - `width`: the width chosen. This is the `--phenotype-batch-size` value,
      or the widest slice the budget fits over every resolved phenotype. It
      is not clamped to the phenotypes with unwritten partitions.
    - For `budget` and `auto` only: `budget_bytes`, `baseline_bytes`,
      `per_phenotype_bytes`, and `availability_pass_bytes`. All include the
      allocator factor. The estimated scan peak is exactly
      `baseline_bytes + width * per_phenotype_bytes`. The run's estimated
      peak is the larger of that and `availability_pass_bytes`, the setup
      pass that reads phenotype availability. An explicit width is not
      estimated, so it has none of the four.
- `executed` describes the completed scan over phenotypes with partitions to
  write. It is absent if the run failed or planned no slices.
    - `width`: the chosen width clamped to those phenotypes.
    - `slice_count`: at least 1.
    - `genotype_passes`: the slices that decoded a genotype block. It is below
      `slice_count` when a slice's phenotypes load no value or have no block
      on a planned chromosome.
- `observed` is present only beside `executed`, with `--resource-profile`.
  It is absent if the run decoded no blocks, even when the sampler ran.
  `peak_rss_bytes` is the envelope's `resource_profile.mem_resident_max_gib` in bytes. The
  sampler runs from the end of setup (inputs opened, phenotype availability read, existing
  partitions checked) through the scan, compaction, and inline meta replay,
  and takes its first sample when it starts. The availability pass is not
  sampled, so `peak_rss_bytes` is a lower bound on the peak of that window,
  not of the whole run.

`parameter_resolution` has a `memory_budget` entry only when `--memory-budget`
was given (`48GiB` or `auto`).
That entry is how a budgeted run that failed before its budget was decided,
and so has no `scheduling`, still names its budget.

A budgeted run, and a later run with `--phenotype-batch-size 2` and
`--write-mode append-skip-existing` when only one phenotype has unwritten
partitions:

```json
"scheduling": {
  "estimated": {
    "source": "budget", "budget_bytes": 439157680, "baseline_bytes": 439134168,
    "per_phenotype_bytes": 15675, "availability_pass_bytes": 439114145, "width": 1
  },
  "executed": { "width": 1, "slice_count": 3, "genotype_passes": 3 }
}
```

```json
"scheduling": {
  "estimated": { "source": "explicit", "width": 2 },
  "executed": { "width": 1, "slice_count": 1, "genotype_passes": 1 }
}
```

Each GWAS `analysis_specific.sample_sets[]` entry can carry `phenotype_stats`,
one object per phenotype, sorted by `phenotype_id`. An entry has
`phenotype_id`, `results_count`, `n_score_tests`, `n_spa_tests`,
`n_firth_regressions`, `n_fisher_exact`, `n_fisher_exact_by_route`, and
`n_linear_regressions`; every key is always written. The counters use the same
terminal `regression_type` buckets as the sample set's `regression_stats`, and
`n_fisher_exact_by_route` has the same five fields (`few_samples`,
`called_cell`, `sparse_correction`, `failed_fit`, `no_null_model`).
`results_count` counts every row written for the phenotype, including rows
whose `regression_type` has no counter. `phenotype_stats` is absent when the
sample set wrote no rows, and on a document written before the field. The
end-of-run summary in the GWAS log does not list phenotypes; this field is
where the per-phenotype counts are.

GWAS writes `analysis_specific.error_message` only on a `failed` run. It holds
the text of the error that ended the run. A run that finished omits it.

```python
from empiroar.results import GwasResults

meta = GwasResults.from_path("/results/gwas").metadata.get(run_id)
for stats in meta.analysis_specific.sample_sets[0].phenotype_stats or []:
    print(stats.phenotype_id, stats.results_count, stats.n_fisher_exact)
if meta.status == "failed":
    print(meta.analysis_specific.error_message)
```

### Analysis-specific metadata

Analysis-specific metadata is placed under the `analysis_specific` key. This object always has the following keys at a minimum:

- inputs
- parameters

Most tools include additional summary statistics under the `analysis_specific` key:

| Analysis | Summary fields |
|---|---|
| gwas, wgr | `sample_sets` (per-cohort counts and timings), `global_sample_intersection`, `error_summary`, and the variant-filtering blocks. GWAS `parameters.output_columns` lists the columns a subset run wrote, in catalog order, including the Hive partition keys. Absent means every column that version writes. `parameters.min_case_count`, `parameters.min_case_count_overrides`, `parameters.min_control_count`, and `parameters.min_control_count_overrides` are omitted when unset. `parameters.min_qt_samples` is the quantitative complete-sample floor (default 3). GWAS `gated_sample_sets` lists ancestries whose every requested binary phenotype was declined, and is omitted when empty. GWAS `scheduling` records the phenotype slice width chosen before the scan, the slices it ran, and the sampled peak; it is omitted unless `--phenotype-batch-size` or `--memory-budget` was given (see above). GWAS `sample_sets[].phenotype_stats` holds per-phenotype row counts, and `error_message` is written on a failed run (see above). |
| ld | `summary` (pair counts) and `skipped_partitions` (sharded chromosomes left unread) |
| ld-prune | `sample_sets` (kept / pruned per sample set and chromosome; each chromosome row records the `prune_in_path` / `prune_out_path` / `clusters_path` receipts it actually wrote, relative to the metadata document's `output_root`, empty when nothing was written) and `skipped_partitions` |
| ld-clump | `units` (one entry per sample set and phenotype; a skipped unit has an empty `parquet_path`) and `skipped_units` |
| pca, pca-project, grm | `summary` (samples, components or markers, variants used) |
| meta | `cohorts`, counters, `error_message` on failure |
| variant-qc | `summary`: `n_variants_processed`, `n_metric_rows` (rows computed), `n_sample_sets`, `processing_time_ms`, `rows_written` and `skipped_partitions` (the write outcome; a skipped partition is not in `rows_written`) |
| sample-qc | `summary`: `n_variants_processed`, `n_variants_complemented` (rows whose hom-alt calls are implicit), `n_variants_without_alleles`, `variants_by_allele_type`, `n_sample_sets`, `rows_written`, `skipped_sample_sets`, `processing_time_ms`, and the accumulator plan (`accumulator_slots`, `accumulator_slot_bytes`, `memory_budget_bytes`, `memory_budget_source`) |
| multicombo | `summary`: `n_combos`, `n_written`, `n_skipped_absent`, `n_skipped_multiallelic_swap` (a variant stored only swapped at a split multiallelic site; the two skip counts sum to the summary line's skipped count), `n_remapped`, `n_terms_swapped`, `n_palindromic_swap`, `n_conditions_dropped`, `n_high_null`, and the first 100 names in `skipped_absent_names`, `remapped_names`, `high_null_names`. Remap counts cover written combos only, and `n_remapped` counts combos, not terms; high-null is more than 10% of samples null. Present in the `failed` metadata of a run whose every combo was skipped; that run writes no dataset, and under `--write-mode overwrite` it removes the earlier one, so `{output}` holds only the manifest and run files. Per-combo detail is in `{output}/_empiroar/multicombo_manifest.parquet`. |
| gwas-conditional, pheno-assoc, pairwise MR | See the [analysis catalog](#analysis-catalog) for schema and Python reader availability. Conditional run metadata does not record case-count skips. |

The loaded GWAS variant-id vector is never copied into the run metadata file payload,
`parameter_resolution`, or the run log. A GWAS variant filter records a path
when the list was a file, or `inline` when it was not, plus the loaded count.

#### Variant-list sources

`inputs.variant_list_sources` records which variant list each analysis sample
set read, one entry per sample set. `pca` and `grm` write it when `--variants`
is given. `gwas` writes it when `--variant-list` is given, including a
per-sample-set `--variant-list-override`. `wgr` writes it when
`--variants` or a cohort allowlist is given. It is omitted otherwise.
`variant-filter` writes no run metadata file, so its dataset `metadata.json` keeps
only the value passed. Each entry has these fields:

| Field | Meaning |
|---|---|
| `analysis_sample_set_id` | The analysis sample set the entry served. `all_samples` for a GWAS or WGR run with one implicit cohort. Omitted for a single-cohort command that has no sample-set id (`pca`, `grm`). |
| `kind` | `file` (a variant-list file), `prune_root` (an `ld-prune` output root), `prune_partition` (one `sample_set_id=` partition of that root), or `inline` (ids passed directly). |
| `path` | The value the user passed. Inline ids are never recorded; their `path` is `inline`. |
| `partition_sample_set_id` | The `ld-prune` partition read. Omitted for a file or inline ids. |
| `owner_run_ids` | The `ld-prune` runs whose receipts were read, sorted. Omitted when empty (a file or inline ids). |
| `resolved_file_count` | Files read: 1 for a file, the receipt count for a prune source, 0 for inline ids. |
| `id_count` | Distinct variant ids after deduplication. |
| `id_digest` | A digest of the deduplicated ids that does not depend on their order. |

`id_digest` is 16 lowercase hex characters, zero-padded. To compute it, take
the FNV-1a-64 hash of each deduplicated id's UTF-8 bytes (offset basis
`0xcbf29ce484222325`, prime `0x100000001b3`) and add the hashes as unsigned
64-bit integers, letting the sum wrap. An empty list gives
`0000000000000000`. Two runs with the same `path` but different digests read
different lists, for example because a later `ld-prune` run changed the root.

Analysis schemas reference the entry as
`run_metadata_envelope.schema.json#/$defs/VariantListSourceProvenance`. Python
reads it as `VariantListSourceProvenance` from
`empiroar.results.records.metadata`.

## Status

| `status` | What happened | What to do |
|---|---|---|
| `ok` | The run finished without recorded task failures. Informational diagnostics, including skipped analyses, may still be present. | Use the results. |
| `completed_with_failures` | The run finished, but at least one work unit failed (`error_totals.work_units_with_failures > 0`). Results exist for the rest. | Inspect `analysis_specific.error_summary` before using the results. |
| `failed` | The run hit an error after its id was assigned. `analysis_specific` holds the inputs and configured parameters; summary fields are empty or absent. With a new run ID, a rerun refused by an existing-output check inside the session gets its own failed metadata file and leaves the earlier document intact. A GWAS failure also records the error text in `analysis_specific.error_message`. | Read the error in the run log, and for GWAS in `analysis_specific.error_message`. For existing-output conflicts, see [Write modes](configuration.md#write-modes). |
| no run metadata file | The run failed before opening its metadata session, the command writes no run metadata file, or the process was killed before the terminal write. For example, `grm` can refuse existing output before writing metadata. | Check the command's exit status and any run log. A missing file is not the same as `status=failed`. |

A metadata file can describe a failed run; check `status` before using the results.

An `insufficient_cases` diagnostic does not change `status`. `gwas` and `wgr`
record it when `--min-case-count` or `--min-control-count` skips a binary
(sample set, phenotype) pair. The diagnostic includes the observed `n_cases` and `n_controls`, identified
by `payload_kind: case_count_gate`. `threshold` and
`threshold_source` (`global` or `override`) are the case threshold and are
omitted when the case side did not fire. `gate` is `case`, `control`, or
`both`, and may be omitted. A control skip also stores `min_control_count` and
`min_control_count_source`. `kind` stays `insufficient_cases`; a consumer that
matches `kind` against a private list of known strings will not recognize it.
WGR writes one record per skipped pair. GWAS writes one per genetic chromosome,
with the same payload. Conditional-analysis metadata does not record this diagnostic.

A GWAS `loco_skip` failure carries a payload (`payload_kind` `loco_skip`) whose
`cause` says why the pair had no usable LOCO offsets. `partition_absent` and
`search_path_empty` are missing offsets: the sample set has no partition for
the phenotype on a required chromosome, or nothing under its LOCO search path
matched any requested pair (or the set has no LOCO root while other sets in the
run have one, even when the case gate leaves those sets nothing to load). `no_sample_overlap` is also a missing offset: the partitions exist,
but on a required chromosome none of the set's samples appears in them, as when
the offsets are keyed on other sample ids. By default a missing offset
fails the run, so these three causes appear only under `--allow-missing-loco-offsets`
(`parameters.allow_missing_loco_offsets`). `below_min_samples` is a sparse
partition: every partition exists, but fewer samples than `--min-qt-samples`
have a finite offset. It is recorded, with or without the flag, and does not
fail the run.

GWAS `analysis_specific.gated_sample_sets` is an array of
`{sample_set_id, n_pairs}`. An entry means every requested binary phenotype in
that ancestry was declined, so the LOCO offset load for that ancestry was
skipped. `n_pairs` is at least 1. The field is omitted when no ancestry was
fully gated. It is stored directly under `analysis_specific`, separate from
`error_summary`. WGR does not write this field.

## Result file names

Partitioned result tables are written as Hive directories
(`sample_set_id=<ID>/phenotype_id=<ID>/chrom=<CHR>/` and similar). Each
partition a run writes holds one file named after the run:

```text
<partition>/<run_id>-part-001.parquet
```

`<run_id>` is the run ID recorded in the run metadata file under `metadata/`. The file
name identifies the run that wrote it without opening the file or the metadata. `001`
is the part index, zero-padded to at least three digits, and always `001` today.
`gwas`, `meta` (standalone and inline `--meta-output-dir`, using the meta
session's own run id), `pheno-assoc`, `experimental mr` (both tables carry the
same session run id) write this layout.

Several runs can write into one output root, and a partition can hold files
from different runs, for example partitions an earlier `append-skip-existing`
run wrote. Readers treat every `*.parquet` file in a partition directory as part
of that partition: the typed results readers (`GwasResults`, `MetaResults`,
`PhenoAssocResults`, `MrResults`, and so on) and any Hive-partitioned parquet
reader (PyArrow, Polars, DuckDB) return the union of all files. Metadata
lookup is separate: `results.metadata.get(run_id)` addresses one run's metadata file
and does not filter the rows read, so selecting one run's rows is not a
file-name operation. To keep runs apart, write each to its own `--output`.

No write mode adds one run's file beside another run's inside a partition it
writes: `error-if-exists` refuses a planned partition that already exists,
`append-skip-existing` leaves it untouched and writes only the missing ones, and
`overwrite` replaces it.

## Analysis catalog

| Command | `analysis_type` | File name | `output_root` | Python reader | Schema |
|---|---|---|---|---|---|
| `gwas` | `gwas` | `gwas_run__{id}.jsonl` | `--output` | `GwasResults` | [GWAS](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/gwas_run_metadata.schema.json) |
| `gwas-conditional` | `gwas-conditional` | `gwas_conditional_run__{id}.jsonl` | `--output` | `GwasConditionalResults` | [Conditional GWAS](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/gwas_conditional_run_metadata.schema.json) |
| `gwas-conditional-loci` | `gwas_conditional_loci` | `conditional_loci_run__{id}.jsonl` | `{output}/conditional_loci/{label}_{pheno}_{sample_set}_{id}` (the run root the entry point returns) | — | No published schema |
| `wgr` | `wgr` | `wgr_run__{id}.jsonl` | `--output` | `WgrResults` | [WGR](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/wgr_run_metadata.schema.json) |
| `meta` (and inline `gwas --meta-output-dir`) | `meta_ivw_fe` or `meta_ivw_re_dl` | `meta_ivw_fe__{id}.jsonl` or `meta_ivw_re_dl__{id}.jsonl` | `--output` (or `--meta-output-dir`) | `MetaResults` | [Meta-analysis](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/meta_run_metadata.schema.json) |
| `pheno-assoc` | `pheno_assoc` | `pheno_assoc_run__{id}.jsonl` | `--output` | `PhenoAssocResults` | No published schema |
| `experimental mr` | `causal_pairwise_mr` | `causal_pairwise_mr__{id}.jsonl` | the run root (`--output`) | `MrResults` | No published schema |
| `experimental gwas-filter` | `gwas_filter` | `gwas_filter_run__{id}.jsonl` | `--output` | `GwasFilterResults` | No published schema |
| `experimental hail-filter` | `hail_filter` | `hail_filter_run__{id}.jsonl` | `--output` | — | No published schema |
| `experimental finemap-susiex` | `finemap_susiex` | `finemap_susiex_run__{id}.jsonl` | `--output` | `SusiexResults` | [SuSiEx](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/finemap_susiex_run_metadata.schema.json) |
| `experimental multicombo` | `multicombo` | `multicombo_run__{id}.jsonl` | `--output` (the composite roar dataset) | `MulticomboResults` | [Multicombo](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/multicombo_run_metadata.schema.json) |
| `ld` | `ld` | `ld_run__{id}.jsonl` | parent directory of a single-file `--output`; the directory itself when partitioned | `LdPairsResults` | [LD](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_run_metadata.schema.json) |
| `ld-prune` | `ld-prune` | `ld_prune_run__{id}.jsonl` | `--output` | `LdPruneResults` | [LD pruning](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_prune_run_metadata.schema.json) |
| `ld-clump` | `ld-clump` | `ld_clump_run__{id}.jsonl` | `--output` | `LdClumpResults` | [LD clumping](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/ld_clump_run_metadata.schema.json) |
| `pca` | `pca` | `pca_run__{id}.jsonl` | `--output` | `PcaResults` | [PCA](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/pca_run_metadata.schema.json) |
| `pca-project` | `pca-project` | `pca_project_run__{id}.jsonl` | `--output` | `PcaProjectResults` | [PCA projection](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/pca_project_run_metadata.schema.json) |
| `grm` | `grm` | `grm_run__{id}.jsonl` | `--output` | `GrmResults` | [GRM](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/grm_run_metadata.schema.json) |
| `variant-qc` | `variant-qc` | `variant_qc_run__{id}.jsonl` | `--output` | `VariantQcResults` | [Variant QC](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/variant_qc_run_metadata.schema.json) |
| `sample-qc` | `sample-qc` | `sample_qc_run__{id}.jsonl` | `--output` | `SampleQcResults` | [Sample QC](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/sample_qc_run_metadata.schema.json) |

Each tool-specific schema has a `$ref` to the
[shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json).
To validate a run's metadata, register the shared schema alongside the
tool-specific schema.

`convert`, `variant-filter`, `sample`, and `burden` write a dataset catalog
(`metadata.json` inside the ROAR dataset); run-level metadata recording will be added in a future release. `king`,
`grm-gather` and `otel-trace` write no run metadata.

## Reading run metadata

### Python

Use the `run_id` on the handle returned by `config.run()` to read that run's
metadata.

```python
from empiroar.core import PcaConfig
from empiroar.results import PcaResults

handle = PcaConfig(
    "/data/cohort.roar",
    "/results/pca",
    run_id="ancestry-v1",
    description="Ancestry PCs for the EUR cohort",
    tags=["ukb", "eur"],
).run()

results = PcaResults.from_run(handle)
meta = results.metadata.get(handle.run_id)  # typed PcaRunMetadata
meta.status  # "ok"
meta.analysis_specific.parameters.k
meta.to_dict()  # the document exactly as written

results.metadata.list_files()  # every run metadata file of this analysis under the root
```

- `metadata.get(run_id)` raises `FileNotFoundError` when no run metadata file exists for
  that id. For meta, it looks for both methods' files and raises `ValueError` if
  both exist for one id.
- `to_dict()` reproduces the document key for key; keys the writer left out are
  also absent.
- Readers raise `ValueError` on documents without `metadata_schema_version: 3` and `parameter_resolution`.
- For `experimental mr`, a run that failed before writing any table has no
  `mr_results/` directory: use `MrResults.from_path(run_root).metadata.get(run_id)`.

### Shell

```bash
# Status of every run under an output
for f in /results/ld-prune/metadata/*.jsonl; do
  jq -r '[.run_id, .status, .created_at] | @tsv' "$f"
done

# Parameters of one run
jq '.analysis_specific.parameters' /results/ld-prune/metadata/ld_prune_run__8bf76aa8-e6d7-4cea-a244-bc8945145320.jsonl
```

## Versioning

- `metadata_schema_version` is `3` for every analysis; readers reject other
  versions.
- The schemas are strict: a document with an extra key fails validation. The
  Python readers ignore unknown keys when reading, so a newer writer does not
  break an older reader, but a test in the repository fails if the Python
  dataclasses stop reading a field the Rust writer emits.

## For contributors: adding an analysis

1. Define a `RunKind` constant next to the payload type:
   `pub const MY_RUN: RunKind = RunKind::new("my-analysis", "my_analysis_run");`
2. Open the session as soon as the run id and output root are known, with the
   command's result write mode, and run the work through it:

    ```rust
    RunSession::open(MY_RUN, config.annotations.clone(), output_root, config.write_mode)?
        .run(
            |session| {
                let result = do_work(&config, session.run_id())?;
                Ok((result, RunReport::ok(payload(&config, Some(&result)))))
            },
            || payload(&config, None), // infallible, no I/O
        )
    ```

    `RunSession::run` is the only writer. Return `RunReport::failed(payload)`
    when the work finished but the run failed as a whole, and attach
    `with_error_totals` / `with_resource_profile` as needed.
3. Flatten `RunAnnotationArgs` into the command's clap args and convert with
   `RunAnnotations::try_from(&args.annotations)?`.
4. Add `crates/empiroar/schemas/<analysis>_run_metadata.schema.json` that
   `$ref`s the metadata document schema and sets `additionalProperties: false`.
5. Add completed and failed golden run metadata files through
   `empiroar-run-metadata-conformance` (regenerate with
   `EMPIROAR_UPDATE_RUN_METADATA_FIXTURES=1`), a Python reader with the matching
   prefix, and register the kind in `crates/pyo3-empiroar/src/run_metadata.rs` so
   `test_schema_alignment.py` checks the prefix.
