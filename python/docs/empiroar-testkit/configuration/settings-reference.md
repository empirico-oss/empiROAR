# Settings reference

This is a compact reference for the live `TestkitSettings` model. It should be generated from `python/empiroar-testkit/empiroar/testkit/settings.py` later if possible. For discovery order, precedence, and usage guidance, see [Settings](settings.md).

## Settings file selection

| Input | Meaning |
|-------|---------|
| `testkit --settings <path>` | Explicit settings file path for a command. |
| `TESTKIT_SETTINGS_FILE` | Settings file path used when `--settings` is not provided. |
| `./testkit.settings.yaml` | Project-local default, used when present in the current working directory. |
| `~/.empiroar_testkit/testkit.settings.yaml` | User default, used when no project-local file is found. |

## Field reference

Environment variables use the `TESTKIT_` prefix and `__` for nested fields. For example, `paths.root` becomes `TESTKIT_PATHS__ROOT`.

| Field | Default | Env var | Notes |
|-------|---------|---------|-------|
| `paths.root` | `~/.empiroar_testkit` | `TESTKIT_PATHS__ROOT` | Base directory for testkit-managed state. `~` is expanded for local paths. May be an object-storage URI (`s3://`, `gs://`). |
| `paths.storage_root` | `paths.root / "storage"` | `TESTKIT_PATHS__STORAGE_ROOT` | Root for persisted tool output blobs. Derived when omitted. Local path or `s3://` / `gs://` URI. |
| `paths.history_store_root` | `paths.root / "history_store"` | `TESTKIT_PATHS__HISTORY_STORE_ROOT` | Root for Delta-backed runs, metrics, checks, artifacts, and baselines. Derived when omitted. Local path or `s3://` / `gs://` URI. |
| `paths.reference_cache_dir` | `paths.root / "reference_cache"` | `TESTKIT_PATHS__REFERENCE_CACHE_DIR` | Root for downloaded and extracted catalog sources. Derived when omitted. **Must be local**: it exists to bring remote sources onto a disk the empiroar binary can read, so a `s3://` / `gs://` value is rejected. Set it explicitly when `paths.root` is remote. |
| `reference.force_download` | `false` | `TESTKIT_REFERENCE__FORCE_DOWNLOAD` | Re-download and re-materialize catalog sources even when a completed cache entry exists. |
| `reference.gcs_bearer_token` | `null` | `TESTKIT_REFERENCE__GCS_BEARER_TOKEN` | Optional bearer token for GCS object reads. Leave unset in YAML and use env for secrets. |
| `empiroar.bin` | `null` | `TESTKIT_EMPIROAR__BIN` | Required when `empiroar.mechanism` is `cli`. Must be executable. |
| `empiroar.mechanism` | `pyo3` | `TESTKIT_EMPIROAR__MECHANISM` | `pyo3` calls Python bindings. `cli` launches the empiroar binary. |
| `empiroar.build_profile` | `dev` | `TESTKIT_EMPIROAR__BUILD_PROFILE` | Recorded on output and baseline provenance. |
| `empiroar.commit` | `""` | `TESTKIT_EMPIROAR__COMMIT` | Git commit label recorded on provenance. |
| `empiroar.version` | `""` | `TESTKIT_EMPIROAR__VERSION` | Empiroar version label recorded on provenance. |
| `empiroar.feature_flags` | `""` | `TESTKIT_EMPIROAR__FEATURE_FLAGS` | Feature flag label recorded on provenance. |
| `empiroar.target` | `""` | `TESTKIT_EMPIROAR__TARGET` | Target architecture label recorded on provenance. |
| `providers.definitions` | `[]` | `TESTKIT_PROVIDERS__DEFINITIONS` | `module:attribute` refs, each resolving to a `TestkitDefinitions` bundle (an instance, or a zero-argument callable returning one) that carries a distribution's cases, case files, strategies, checks, GWAS config builders, and readers. Relative `case_files` inside a bundle resolve from the defining module's directory. See [provider definition bundles](../extensions/provider-definitions.md). |
| `providers.case_files` | `[]` | `TESTKIT_PROVIDERS__CASE_FILES` | YAML case files authored by this settings file. Relative paths resolve from the settings file directory. |
| `providers.cases` | `[]` | `TESTKIT_PROVIDERS__CASES` | `module:factory` refs to zero-argument Python case factories. |
| `providers.strategies` | `[]` | `TESTKIT_PROVIDERS__STRATEGIES` | A bare module ref scans that module for concrete strategy classes; a `module:attribute` ref names one strategy class or instance. |
| `providers.checks` | `[]` | `TESTKIT_PROVIDERS__CHECKS` | `module:attribute` refs to custom check classes. |
| `providers.gwas_config_builders` | `{}` | `TESTKIT_PROVIDERS__GWAS_CONFIG_BUILDERS` | Mapping from builder name to a `module:attribute` ref for its callable. |
| `providers.readers` | `{}` | `TESTKIT_PROVIDERS__READERS` | Mapping from output type to a `module:attribute` ref for its reader factory. |
| `catalog` | `null` | `TESTKIT_CATALOG__...` | Optional settings-authored dataset catalog. Absence is valid. |
| `catalog.storage_prefix` | `null` | `TESTKIT_CATALOG__STORAGE_PREFIX` | Base for convention rows. Required only when a dataset row omits `source`; relative local values resolve from the settings file directory. |
| `catalog.datasets` | `[]` | `TESTKIT_CATALOG__DATASETS` | Catalog rows keyed in memory by `(alias, version)`. |
| `catalog.default_input_mapping` | `{}` | `TESTKIT_CATALOG__DEFAULT_INPUT_MAPPING` | Complete slot-to-ref defaults used when a case authors `datasets: {}`. |

There is no settings-level reference data prefix. Dataset locations live under `catalog.datasets[].source`, with `catalog.storage_prefix` covering rows that omit `source`.

## Catalog validation

Each `catalog.datasets` row requires a non-blank `alias`; `version` defaults to `v1`, `kind` defaults to `file`, and `source` is optional. Supported kinds are `file`, `directory`, and `archive`. Duplicate `(alias, version)` rows fail validation.

Rows without `source` use `{storage_prefix}/datasets/{alias}/{version}/`; conversion fails if such a row has no non-blank `storage_prefix`. A source-only catalog may omit `storage_prefix`. Explicit relative local sources and relative local storage prefixes resolve from the active settings file's directory.

`default_input_mapping` keys must be non-blank and values must parse as `alias` or `alias@version`. References are validated against the settings-authored catalog. Missing exact refs and ambiguous unversioned refs fail before assets are built.

The removed top-level `datasets` setting is not a fallback and must not be used. Catalog path overrides are read only from `TESTKIT_DATASETS__<ALIAS>` during resolution.

## Environment variables outside the settings model

| Variable | Meaning |
|----------|---------|
| `DAGSTER_HOME` | Dagster instance directory. Defaults to `~/.empiroar_testkit/dagster` when unset. |
| `TESTKIT_DATASETS__<ALIAS>` | Alias-only local path override for an existing catalog entry. Shadows every version of the alias. |

`EMPIROAR_BIN` is not a testkit setting. Use `TESTKIT_EMPIROAR__BIN`.

The testkit settings model does not parse legacy harness variables such as `REFERENCE_BUCKET` and `REFERENCE_S3_PATH`, and there is no settings-level data prefix. Author each dataset location as `catalog.datasets[].source`, or set `catalog.storage_prefix` for convention rows.

## Dataset env var gotcha

`TESTKIT_DATASETS__<ALIAS>` uppercases the alias and keeps punctuation. For `e2e-vcf-cohort`, the derived name is:

```bash
TESTKIT_DATASETS__E2E-VCF-COHORT
```

Some shells do not allow `export TESTKIT_DATASETS__E2E-VCF-COHORT=...` syntax because of the hyphen. Pass the variable through a tool that supports arbitrary environment names:

```bash
env 'TESTKIT_DATASETS__E2E-VCF-COHORT=/data/vcf_cohort' \
  testkit run --in-process --select "case:pheno_assoc_grid_perf"
```

This override is not version-specific, does not create a catalog entry, and is applied only after catalog tuple selection. Prefer an explicit local `source` in catalog YAML for stable project settings.

## Related docs

- [Settings](settings.md)
- [Datasets and catalogs](datasets-and-catalogs.md)
- [Run modes](../operations/run-modes.md)
- [CLI reference](../operations/cli-reference.md)
