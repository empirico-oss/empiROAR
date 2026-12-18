# Configuration

## Write Modes

`--write-mode` (Python `write_mode`) decides what a run does with output that
already exists:

| Mode                   | Description                                             |
| ---------------------- | ------------------------------------------------------- |
| `error-if-exists`      | Refuse output that already exists (default, safe)       |
| `overwrite`            | Replace the units this run writes                       |
| `append-skip-existing` | Keep the units already written and write the rest       |

Each command checks the requested mode before it reads input or writes a result,
on a fresh output too. An unsupported mode is refused with one message:

```text
{command}: --write-mode {mode} is not supported for {scope}; supported: {allowed}
```

A run refused for an unsupported mode changes no result and writes no
run metadata file; only its run log under `logs/` is written.

The table lists every command and argument case that takes `--write-mode`.
**Unit** is what one write-mode decision covers. **Existing output refused** is
when `error-if-exists` refuses output that is already there: before compute,
before the first write (once every unit is planned), or as reached (each unit
when the run gets to it, so earlier units may already be written). **Skip avoids
compute** is whether `append-skip-existing` also leaves a kept unit out of the
computation; "no" means the run computes it and skips only the write.

<!-- @generated write-mode-matrix begin -->
<!-- Rendered from WRITE_MODE_MATRIX in xtask/src/write_mode_matrix.rs by `cargo xtask codegen`; edit it there. -->

| Command | Case | Unit | `overwrite` | `append-skip-existing` | Existing output refused | Skip avoids compute |
| --- | --- | --- | --- | --- | --- | --- |
| `gwas` |  | `(sample_set_id, phenotype_id, chrom)` partition | yes | yes | before compute | yes |
| `gwas-conditional` |  | the run's region files, named by its run id | yes | refused | before compute | — |
| `gwas-conditional-loci` |  | the sample set's per-round and summary partitions, under a root named by the run id | yes | refused | before compute | — |
| `meta` |  | `(phenotype_id, chrom)` partition | yes | yes | before compute | yes |
| `convert` | `--from plink` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--from vcf` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--from bgen` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--from pgen` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--from trees` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--from roar` | chromosome; `overwrite` replaces the dataset catalog | yes | yes | before first write | yes |
| `convert` | `--concat-samples` | chromosome; `overwrite` replaces the dataset catalog | yes | refused | before first write | — |
| `convert` | `--to plink` | the export's files | yes | refused | before compute | — |
| `convert` | `--to vcf` | the export's files | yes | refused | before compute | — |
| `convert` | `--to bgen` | the export's files | yes | refused | before compute | — |
| `convert` | `--to pgen` | the export's files | yes | refused | before compute | — |
| `convert` | `--to tsv` | the export's files | yes | refused | before compute | — |
| `wgr` |  | `(sample_set_id, chrom, phenotype_id)` partition; `error-if-exists` refuses any partition of a planned sample set, and a skip run whose partitions all exist computes nothing | yes | yes | before compute | no |
| `pca` |  | per-sample-set table | yes | yes | as reached | no |
| `pca-project` |  | per-sample-set table | yes | yes | as reached | no |
| `grm` | `--output-formats parquet` (screen-refine without `--grm-part`) | `grm/sample_set_id=<id>/` | yes | yes | before compute | no |
| `grm` | `--output-formats saige-mtx` | `<id>.sparseGRM.mtx` and `.sampleIDs.txt` | yes | refused | before compute | — |
| `grm` | `--output-formats gcta-sp` (without a dense `--grm-part`) | `<id>.grm.sp` and `.grm.id` | yes | refused | before compute | — |
| `grm` | `--output-formats gcta-bin` (without a dense `--grm-part`) | `<id>.grm.bin`, `.grm.N.bin` and `.grm.id` | yes | refused | before compute | — |
| `grm` | parquet with a flat format | each requested format's files | yes | refused | before compute | — |
| `grm` | tiled parquet part (parquet only, with a cutoff: dense, or screen-refine with `--grm-part`) | `grm_part=<P>/`, skipped only with `_part_complete.json` | yes | yes | before compute | yes |
| `grm` | GCTA scatter part (dense `--grm-part` with `gcta-sp` or `gcta-bin`) | `<id>.part_<K>_<P>.grm.*`, skipped only when complete | yes | yes | before compute | yes |
| `grm-gather` |  | the gathered files of each requested format | yes | refused | before compute | — |
| `king` |  | per-sample-set table | yes | yes | as reached | no |
| `variant-qc` |  | `(sample_set_id, chrom)` partition | yes | yes | as reached | no |
| `sample-qc` |  | `sample_set_id` partition | yes | yes | before compute | yes |
| `variant-filter` |  | chromosome under `append-skip-existing`; the dataset otherwise | yes | yes | before compute | no |
| `experimental sample` |  | chromosome under `append-skip-existing`; the dataset otherwise | yes | yes | before first write | no |
| `experimental burden` |  | the whole dataset | yes | refused | before compute | — |
| `ld-prune` |  | `(sample_set_id, chrom)` partition | yes | yes | as reached | yes |
| `ld-clump` |  | `(sample_set_id, phenotype_id)` unit | yes | yes | as reached | no |
| `ld` | single-file output | the output file | yes | refused | before compute | — |
| `ld` | `--partition-shard-rows` | `chrom=` directory | yes | yes | as reached | yes |
| `pheno-assoc` |  | `(sample_set_id, response_id)` partition under `append-skip-existing`; the output root otherwise | yes | yes | before compute | yes |
| `experimental mr` |  | the pairwise tables' outcome partitions | yes | refused | before compute | — |
| `experimental finemap-susiex` |  | the four tables' phenotype partition | yes | refused | before compute | — |
| `experimental multicombo` |  | the whole dataset and its manifest | yes | refused | before compute | — |
| `experimental gwas-filter` |  | `--partition-by` directory | yes | yes | before compute | no |
| `experimental hail-filter` |  | `--partition-by` directory | yes | yes | before compute | no |
<!-- @generated write-mode-matrix end -->

**`convert` overwrite works on the dataset.** `error-if-exists` and
`append-skip-existing` decide each chromosome, but `overwrite` commits a
`metadata.json` that lists only what this run wrote: a chromosome the run did
not write drops out of the dataset, and its parts stay on disk unreferenced
until a later overwrite of that chromosome removes them. See
[convert: Write modes](convert.md#write-modes).

### How each mode behaves

- **`error-if-exists`** conflicts only on the units this run plans to write. For
  `gwas` and `meta` that is each `(sample_set_id, phenotype_id, chrom)` or
  `(phenotype_id, chrom)` partition, so a run that adds phenotypes or
  chromosomes to a root that already holds other results succeeds, and batched
  runs that write disjoint partitions into one shared root work under the
  default mode. A planned partition that already exists fails the run with the
  exact conflict count and example keys. It only probes existing files, so it is
  not collision protection between concurrent processes.
- **`overwrite`** deletes and rewrites the units this run writes. Units it does
  not write stay, and so do other runs' metadata files under `metadata/`. The
  exceptions are `pheno-assoc` and `variant-filter`, which clear the output root
  except `logs/`: use a new `--output` to keep other results or run metadata.
  In every write mode, `variant-filter` and `pheno-assoc` refuse an `--output`
  that equals an input, aliases it, contains it, or sits inside it, before that
  clear.
- **`append-skip-existing`** keeps the units already written and writes the
  missing units. A skipped unit is counted in `skipped_partitions` or
  `skipped_units`, and the table says whether the run
  still computes it. It does not make two processes that are still writing the
  same unit safe; start the next process after the previous one has exited. For
  concurrent per-chromosome `convert`.

`experimental burden` treats the whole dataset as its unit: `error-if-exists` refuses an
output that holds `metadata.json` or any `chrom=` directory, before the burden
definitions or the dataset are read. `overwrite` replaces the dataset and, after
the commit, removes every part the new catalog does not reference, including
those of chromosomes the new aggregation lacks. A
run whose masks resolve no member is an error and leaves the output as it was.

Write modes control how a run handles existing output. Keep independent
versions of the same results under separate `--output` paths.

`error-if-exists` and `append-skip-existing` both decide what to write from a
listing of the output path. If listing fails (an authentication error, a
throttled bucket, an unreadable directory), the run exits with an error rather
than treating the output as empty. The storage layer already retries transient
failures, so an error here means the listing failed repeatedly; re-run once the
credential or bucket problem is resolved.

## Running a config from Python

See the core [Python API docs](./python-api/core.md#configs-mirror-cli-flags)


The hand-written `GwasConditionalConfig` and `GwasConditionalLociConfig`
have no `Tool` descriptor or `run()` method; use `run_gwas_conditional(config)`
and `run_gwas_conditional_loci(config)` instead.

Every typed run — `config.run()` and the two
conditional GWAS wrappers — resolves the process settings and logging
selection described below. For Python examples, see
[Configure logging](python-api/core.md#logging).

## Process settings

Every empiroar process — the CLI binary, a Python interpreter that has imported
the bindings, and each workflow child process or Google Cloud Batch job (empiroar-workflows `GcpBatchInvoker`) — resolves **one process
settings snapshot** before analysis starts. The snapshot is built from up to
three input layers, and precedence is always:

```text
explicit (CLI flag / Python argument)  >  environment  >  YAML document  >  default
```

Equivalent requests from different layers are idempotent — only the effective
value matters — and every resolved field carries its source (`explicit`,
`env(NAME)`, `yaml(<path>, <key>)`, `default`, or `derived`), so you can always
ask which layer won. Nothing is ever merged implicitly: the testkit/workflows
settings documents are separate systems and are never read or included here.

### Selecting a settings document

There is **no working-directory discovery**: no implicit `./empiroar.settings.yaml`,
and `testkit.settings.yaml` is never interpreted as a runtime document. A
document is used only when explicitly selected:

| Selector | Behavior |
| --- | --- |
| `--settings FILE` (root flag, may appear before or after the subcommand) | selects that file; beats the environment selector, and a missing file is a named error — the env selector is *not* a fallback for a bad explicit selection |
| `EMPIROAR_SETTINGS_FILE` | selects that file when `--settings` is absent |
| neither | no document: environment-only resolution; no `version` is required because there is no document |

An empty selector at either layer is a named error, never "unset". A selected
file must be readable YAML carrying integer `version: 1`; a missing version, a
newer version, a non-integer version, malformed YAML, unknown keys (including
`tools`, `packages`, `datasets`), and explicit `null` for **any** field are all
named errors, so the format can only expand intentionally.

```yaml
version: 1
runtime:
  threads: 8
  storage_workers: 8
logging:
  level: INFO
  format: json
  target: stderr
```

### Fields, environment inputs, and defaults

| YAML key | Type | Environment input | Default when nothing supplies it |
| --- | --- | --- | --- |
| `runtime.threads` | positive integer | `EMPIROAR_THREADS` | `num_cpus::get()` (`default`) |
| `runtime.storage_workers` | positive integer | `EMPIROAR_STORAGE_WORKERS` | `max(1, effective runtime.threads)` (`derived`) — the only derived field; no hidden cap |
| `logging.level` | [Root log level for Rust and Python](#logging-levels) | `EMPIROAR_LOG_LEVEL` | `INFO` for normal resolution, `WARNING` for quiet runs |
| `logging.format` | `plain \| json` (strict lowercase) | `EMPIROAR_LOG_FORMAT` | `plain` |
| `logging.target` | `stderr \| stdout` (strict lowercase) | `EMPIROAR_LOG_TARGET` | `stderr` |
| `logging.file` | filesystem path, optional | `EMPIROAR_LOG_FILE` | unset: no file tee; commands with an output root write a separate live run log under `logs/` by default (see [Environment variables](#environment-variables)) |

The explicit tier is the `--threads` flag (or the `threads` field on a Python
run config): it is layered in as the highest tier, and the *resolved* budget —
whatever tier supplied it — is what sizes the run. The per-command option
tables elsewhere in this guide list `num_cpus` as the `--threads` default; that
is the floor of this chain, i.e. the default when no environment value, YAML
document, or explicit flag supplies a budget.

An empty canonical level, format, target, count, or settings selector is a
named error. The empty string for `EMPIROAR_LOG_FILE` is treated as unset, so
YAML can still supply a path.

### Logging levels

One process root level controls Rust logging and empiroar's Python loggers.
`configure_process_settings(log_level=...)` takes precedence over
`EMPIROAR_LOG_LEVEL`, which takes precedence over YAML `logging.level`, then
the default (`INFO`, or `WARNING` when resolving a quiet run). Level names
are case-insensitive and surrounding whitespace is ignored.

| Accepted name | `logging.level` in the snapshot | Rust | Python |
| --- | --- | --- | --- |
| `TRACE` | `TRACE` | `trace` | `DEBUG` |
| `DEBUG` | `DEBUG` | `debug` | `DEBUG` |
| `INFO` | `INFO` | `info` | `INFO` |
| `WARN`, `WARNING` | `WARNING` | `warn` | `WARNING` |
| `ERROR` | `ERROR` | `error` | `ERROR` |
| `CRITICAL`, `FATAL` | `CRITICAL` | `error` | `CRITICAL` |
| `OFF` | `OFF` | suppressed | suppressed |

Process settings reject `NOTSET`, module-filter directives, and other
unsupported values. Python's `get_logger()` queries settings with the normal
default (`INFO`); an explicit process level, environment value, or YAML
value takes precedence over it. A per-logger `get_logger(log_level=...)`
continues to override the process selection for that logger and still accepts
Python's `NOTSET` (level 0).

```bash
EMPIROAR_LOG_LEVEL=DEBUG empiroar --show-effective-settings
```

```python
from empiroar.core.settings import configure_process_settings

configure_process_settings(log_level="DEBUG")
```

### Inspecting the effective settings

`--show-effective-settings` prints the whole snapshot — every effective value
and its source — as JSON and exits 0 **without initializing anything**: no
logger, no Rayon pool, no storage policy or runtime, no BLAS policy. It may be
combined with a subcommand token (the subcommand is not run). File and
validation errors are reported to stderr with exit code 2.

```bash
EMPIROAR_THREADS=3 empiroar --show-effective-settings
# ...
#   "runtime": {
#     "threads":      { "source": "env(EMPIROAR_THREADS)", "value": 3 },
#     "storage_workers": { "source": "derived", "value": 3 }
#   }
```

The level appears once as `logging.level`, with the normalized name as
`value` and the winning `source` (for example, `env(EMPIROAR_LOG_LEVEL)`).

### BLAS threading policy

The default is `auto`: one inner BLAS thread wherever the linked backend can
apply and verify a count. Rayon owns analysis parallelism. PCA, WGR, GWAS, and
the other analyses that call BLAS share that default in one process.

Leave the setting unset.

## Environment variables

| Variable             | Description                                                                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `EMPIROAR_SETTINGS_FILE` | Select the process settings document (YAML, `version: 1`); beaten by `--settings`; empty is a named error |
| `EMPIROAR_THREADS`   | Process Rayon thread budget (`runtime.threads`); overridden by `--threads`/the Python config `threads` field |
| `EMPIROAR_STORAGE_WORKERS` | Storage runtime worker budget (`runtime.storage_workers`); defaults to `max(1, effective threads)` when unset |
| `EMPIROAR_BLAS_THREADS` | Optional override of the default `auto` [BLAS thread policy](#blas-threading-policy). Leave it unset. |
| `EMPIROAR_RUST_LOG`  | Rust root log level (strict: `off`, `error`, `warn`, `info`, `debug`, `trace`) |
| `EMPIROAR_LOG_LEVEL` | Python log level (`logging.python_level`); also the Rust fallback tier when neither `EMPIROAR_RUST_LOG` nor `RUST_LOG` is set |
| `EMPIROAR_LOG_FORMAT` / `LOG_FORMAT` | Log format: `plain` \| `json` (strict) / `json` else `plain` (legacy) |
| `EMPIROAR_LOG_TARGET` / `LOG_TARGET` | Log target: `stderr` \| `stdout` (strict) / `stdout` else `stderr` (legacy) |
| `EMPIROAR_LOG_FILE`  | When set to a non-empty path, logs are also written to that file (same format as the console). Relative paths use the process working directory; parent directories are created if missing. `--log` takes precedence. Only accepts local paths with no scheme prefix (e.g. `file://` / `gs://` etc.). |

## Logging CLI args

These flags are global: they may appear before or after the subcommand.

| Flag | Default | Effect |
| ---- | ------- | ------ |
| `--log <path>` | unset | The explicit tier of `logging.file`: also appends every formatted log line to a local `<path>` for the life of the process. The tee is installed before the first log line, so that line is included. Logging currently 
only supports local paths. Takes precedence over `EMPIROAR_LOG_FILE`. Conflicts with `--no-log`. |
| `--no-log` | off | Writes no per-run log under `logs/`. The command still records its run id in its metadata. The console and `EMPIROAR_LOG_FILE` still apply. Conflicts with `--log`. |
| `--quiet` | off | Selects the quiet default: `warn` when no Rust level is set at any tier (`EMPIROAR_RUST_LOG`, `RUST_LOG`, `EMPIROAR_LOG_LEVEL`, YAML, or explicit). Does not change a level set at any of those tiers. |
