# Settings

`empiroar-testkit` reads one settings model for CLI runs, Dagster runs, dataset lookup, reference data caching, provider definitions, and provenance. Most projects should keep a small `testkit.settings.yaml` in the project root, then use environment variables or CLI flags for paths that change between local development and CI.

Use this page when you need to know which settings file testkit will read, which source wins when the same field is set in two places, and where to put provider definitions and runtime roots. For the field list, see [Settings reference](settings-reference.md), or run `testkit settings help`; use `testkit settings help --json-output` for the same live reference keyed by dotted setting name.

## How settings are discovered

When a command starts, testkit locks onto one settings file path. Discovery uses this order:

1. The explicit CLI path, for example `testkit --settings ./ci.settings.yaml ...`.
2. `TESTKIT_SETTINGS_FILE`, if set.
3. `./testkit.settings.yaml` in the current working directory.
4. `~/.empiroar_testkit/testkit.settings.yaml`, if it exists.
5. No settings file. Defaults still apply.

An explicit path does not need to be named `testkit.settings.yaml`. `testkit settings validate` reports an error if the selected path does not exist.

## How sources override each other

For each field, the winning source is:

1. CLI-provided or programmatic init settings.
2. `TESTKIT_*` environment variables.
3. `.env`.
4. The discovered YAML settings file.
5. Defaults from `settings.py`.

Environment variables beat the YAML file for the same field. That is deliberate: the committed `testkit.settings.yaml` is the same file CI reads, and a CI job overrides the invocation mechanism, binary path, and build profile per run through `TESTKIT_EMPIROAR__*`. With the file ranked higher those variables were silently dropped for every key the file happened to set, while appearing to work for every key it omitted.

### Merging is per field, not per block

Sources are merged key by key, all the way down the nested models -- they do not replace each other wholesale. Supplying `providers.strategies` programmatically therefore leaves every *other* `providers` key, and the whole `catalog` block, to be filled in from the environment and the discovered YAML file.

This matters most in tests and in code that has already read a settings document itself, because `TestkitSettings(...)` and `TestkitSettings.model_validate({...})` are **not** "use only what I passed" -- they run the full source pipeline. Use `TestkitSettings.isolated(**values)` when the supplied values must be the entire input:

```python
from empiroar.testkit.settings import TestkitSettings

# Ambient: inherits providers/catalog/paths from the discovered settings file.
settings = TestkitSettings(providers={"strategies": ["my_project.strategies"]})

# Isolated: exactly these providers, plus field defaults. No file, env, or .env.
settings = TestkitSettings.isolated(providers={"strategies": ["my_project.strategies"]})
```

Both validate identically and both still derive `paths.storage_root` and friends; only the sources differ.

Inspect the resolved result before a run:

```bash
testkit settings help
testkit settings show
testkit settings show --provenance
testkit settings validate
```

`settings help` is generated from the Pydantic settings models and lists each
setting's description, declared default, and `TESTKIT_*` override. Defaults are
the schema-level values a document may omit, so the derived `paths.*` roots show
`null` rather than the paths they resolve to; `settings show` reports the
resolved runtime values. `settings help` does not load ambient settings, so it
remains available when a settings file or environment value is invalid.

`--provenance` marks whether each resolved field came from `cli`, `yaml`, `env`, `dotenv`, `default`, or `derived`.

## Start a settings file

Create a starter file from the project root:

```bash
testkit settings init
```

The command refuses to overwrite an existing file. To write to a custom path:

```bash
testkit settings init --output ./ci.settings.yaml
```

Normal users do not need a project-local Dagster `workspace.yaml`. `testkit dev` materializes a framework-owned workspace under the configured testkit root. If you need to run raw `dagster dev` yourself, use:

```bash
testkit settings init --with-workspace
```

## Configure roots

`paths.root` defaults to `~/.empiroar_testkit`. If you set only `paths.root`, testkit derives these child paths:

```yaml
paths:
  root: ~/.empiroar_testkit
  # Derived when omitted:
  # storage_root: ~/.empiroar_testkit/storage
  # history_store_root: ~/.empiroar_testkit/history_store
  # reference_cache_dir: ~/.empiroar_testkit/reference_cache
```

Set child paths only when they must live somewhere else:

```yaml
paths:
  root: ~/.empiroar_testkit
  storage_root: /scratch/testkit/storage
  history_store_root: /scratch/testkit/history_store
```

For one-off runs, prefer run flags instead of editing YAML:

```bash
testkit run \
  --select "case:pheno_assoc_grid_perf" \
  --storage-root /tmp/testkit-storage \
  --history-store-root /tmp/testkit-history
```

These flags affect the runtime for that command. In subprocess mode, testkit passes them to the child Dagster process through `TESTKIT_PATHS__STORAGE_ROOT` and `TESTKIT_PATHS__HISTORY_STORE_ROOT`.

## Use object storage for shared roots

`paths.storage_root` and `paths.history_store_root` accept `s3://` and `gs://` URIs, which is how several machines or CI jobs share one output store and one history store:

```yaml
paths:
  root: ~/.empiroar_testkit          # local scratch, still used for the reference cache
  storage_root: s3://my-bucket/testkit/storage
  history_store_root: s3://my-bucket/testkit/history_store
```

Two constraints apply:

- `paths.reference_cache_dir` must stay local. Its job is to materialize remote catalog sources onto a disk the empiroar binary can open, and it relies on local-filesystem semantics (atomic rename, archive extraction). A remote value is rejected with an error naming the setting. Leave it derived from a local `paths.root`, or set it explicitly when `paths.root` is remote.
- Credentials are read from the ambient environment, not from settings, because roots cross the Dagster resource boundary as plain strings. S3 uses the standard AWS chain (`AWS_*` env vars, shared config, instance or role profile). GCS uses application default credentials, or `EMPIROAR_GCS_BEARER_TOKEN` when exported -- the same variable the result readers use.

```bash
export EMPIROAR_GCS_BEARER_TOKEN="$(gcloud auth print-access-token)"
testkit run --select "case:pheno_assoc_grid_perf" \
  --storage-root gs://my-bucket/testkit/storage \
  --history-store-root gs://my-bucket/testkit/history_store
```

Paths are composed with [universal_pathlib](https://github.com/fsspec/universal_pathlib) rather than `pathlib`, so a scheme survives joins: `pathlib.Path("s3://bucket/x") / "y"` collapses to the relative local path `s3:/bucket/x/y`, which would silently write into a directory named `s3:` next to the current working directory.

`testkit sync --force` copies history tables between any two roots, including local to remote and remote to local. The required flag acknowledges that copied destination table directories are replaced rather than merged; do not point it at a shared destination unless replacing those tables is intentional.

## Configure providers through settings

The default path uses the framework-owned definitions module,
`empiroar.testkit.dagster.definitions`. Your project owns provider modules and
YAML files; settings name the definitions to resolve for each build.

```yaml
# testkit.settings.yaml
paths:
  root: ~/.empiroar_testkit/my-project

providers:
  definitions:
    - my_project.provider:project_provider
  case_files:
    - cases/local_gwas.yaml
```

`providers.definitions` entries are explicit `module:attribute` references to a
`TestkitDefinitions` instance or zero-argument provider function. A bundle can
declare cases, package-relative YAML `case_files`, strategies, checks, GWAS
config builders, and readers together. Use the per-entity `providers.cases`,
`providers.strategies`, `providers.checks`, `providers.gwas_config_builders`,
and `providers.readers` fields for one-off explicit references.

`providers.case_files` entries are settings-owned YAML documents. Relative paths
resolve from the discovered settings file. See [provider definition bundles](../extensions/provider-definitions.md).

Example project shape:

```text
my-empiroar-tests/
  testkit.settings.yaml
  my_project/
    provider.py
  cases/
    local_gwas.yaml
```

## Configure empiroar invocation

The default invocation mechanism is `pyo3`, which calls the Python bindings in process. Use `cli` only when you need to exercise the installed `empiroar` CLI binary.

Both mechanisms project the same generated config into the same clap `Args` value.
CLI execution renders tokens directly from that value, so adding a CLI flag cannot
silently make a test case behave differently between `pyo3` and `cli`.

```yaml
empiroar:
  mechanism: pyo3
  build_profile: dev
  commit: ""
  version: ""
  feature_flags: ""
  target: ""
```

For CLI mode, set the binary path:

```yaml
empiroar:
  mechanism: cli
  bin: /path/to/empiroar
```

or:

```bash
export TESTKIT_EMPIROAR__BIN=/path/to/empiroar
testkit settings validate
```

`testkit settings validate` checks that `empiroar.bin` exists and is executable when `empiroar.mechanism=cli`.

## Configure reference data

Dataset locations are authored per row under `catalog.datasets[].source`; `reference` only controls how those remote sources are fetched. Materialized sources are cached under `paths.reference_cache_dir`:

```yaml
reference:
  force_download: false
  # gcs_bearer_token: prefer TESTKIT_REFERENCE__GCS_BEARER_TOKEN
```

Use `force_download: true` when you need to refresh an existing cache entry. For GCS sources that require a bearer token, prefer the environment variable so tokens do not land in YAML:

```bash
export TESTKIT_REFERENCE__GCS_BEARER_TOKEN="$TOKEN"
```

For dataset aliases, local path overrides belong in [Datasets and catalogs](datasets-and-catalogs.md).

## Local and CI recommendations

For local development:

- Keep `testkit.settings.yaml` in the project root.
- Set `paths.root` to a user-owned directory under `~/.empiroar_testkit` or a scratch disk.
- Use `providers.definitions` for project or distribution definitions and
  `providers.case_files` for settings-owned YAML.
- Use `TESTKIT_DATASETS__<ALIAS>` overrides for stable local fixture paths.
- Use per-run `--storage-root` and `--history-store-root` for experiments you plan to delete.

For CI:

- Pass an explicit settings file with `testkit --settings ./ci.settings.yaml ...`, or set `TESTKIT_SETTINGS_FILE`.
- Use isolated `--storage-root` and `--history-store-root` values per job.
- Keep secrets in environment variables, not YAML.
- Use `testkit settings show --provenance` and `testkit settings validate` early in the job.
- Set `DAGSTER_HOME` if you need a persisted Dagster instance. Otherwise `testkit run` uses a temporary Dagster home under the default testkit Dagster directory.

## Advanced definitions module override

`testkit list` and `testkit run` expose `--module` as an escape hatch for teams
that must merge testkit assets with other Dagster definitions. Most projects
should not create their own `workspace.yaml`. Put cases, provider definitions,
and settings-authored catalogs in your project, configure providers through
settings, and let `empiroar.testkit.dagster.definitions` build the Dagster
definitions.

## Related docs

- [Settings reference](settings-reference.md)
- [Datasets and catalogs](datasets-and-catalogs.md)
- [Built-in catalogs](built-in-catalogs.md)
- [CLI reference](../operations/cli-reference.md)
- [Run modes](../operations/run-modes.md)
- [Troubleshooting](../getting-started/troubleshooting.md)
