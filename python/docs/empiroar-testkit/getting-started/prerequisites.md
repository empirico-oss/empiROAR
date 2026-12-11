# Prerequisites

This page covers the setup you need before the [Quickstart](quickstart.md). It does not cover every setting. For the full settings model, see [Settings](../configuration/settings.md).

## What you need

- A checkout of the empiroar repository.
- `uv` and `just`, as used by the repo.
- The `empiroar-testkit` Python package installed in the workspace environment.
- A `testkit.settings.yaml` file for the case project you want to run.

Run repository setup commands from `/workspace` or from the root of your empiroar checkout:

```bash
cd /workspace
uv sync --all-packages --all-groups
```

After that, the `testkit` console command should be available through the workspace environment. If it is not on your shell `PATH`, run it through uv:

```bash
testkit settings show
```

## Fixture-backed examples and real empiroar runs

Some examples use packaged fixtures and do not invoke empiroar itself. The quickstart is in this group. It exercises the testkit flow: settings, case registration, listing, running, run reports, history, checks, and baseline promotion.

Examples that call real `convert`, `wgr`, or `gwas` need the empiroar Python bindings or the empiroar CLI; testkit uses the python bindings by default.


For CLI execution, set `empiroar.mechanism: cli` in `testkit.settings.yaml` and provide `empiroar.bin` in settings or `TESTKIT_EMPIROAR__BIN` in the environment: 

```
empiroar:
  bin: /path/to/empiroar/bin
  mechanism: cli
  build_profile: dev
```

`testkit settings validate` fails if CLI mode is selected without an executable.

## Create a settings file

Start every project by creating settings:

```bash
testkit settings init
```

By default this writes `./testkit.settings.yaml` and refuses to overwrite an existing file. To write somewhere else:

```bash
testkit settings init --output /tmp/my-testkit-project/testkit.settings.yaml
```

The generated file includes the main sections:

```yaml
paths:
  root: ~/.empiroar_testkit

reference:
  force_download: false
  # gcs_bearer_token: prefer TESTKIT_REFERENCE__GCS_BEARER_TOKEN env

empiroar:
  bin: null
  mechanism: pyo3
  build_profile: dev

providers:
  definitions: []
  # case_files:
  #   - cases/example.yaml

# catalog:
#   storage_prefix: s3://bucket/testkit/catalog
#   datasets:
#     - alias: genetic
#       version: v1
#       kind: directory
#   default_input_mapping:
#     genetic: genetic@v1
```

`providers.definitions` names zero-argument provider functions returning
`TestkitDefinitions`. `providers.case_files` loads settings-owned YAML; relative
paths resolve from the discovered settings file.

## Check your settings

Use these commands before a first run:

```bash
testkit settings validate
testkit settings show --provenance # shows where settings were resolved from
```

Settings file discovery uses this order:

1. `--settings` on the `testkit` command.
2. `TESTKIT_SETTINGS_FILE`.
3. `./testkit.settings.yaml`.
4. `~/.empiroar_testkit/testkit.settings.yaml`.

Settings values then resolve from CLI or init overrides, the settings file, `TESTKIT_*` environment variables, `.env`, and defaults.

## Dagster UI setup is optional

The first run can use the CLI only. Use Dagster when you want to inspect the graph, launch assets manually, or debug checks:

```bash
testkit dev
```

The default path uses the framework-owned definitions module, `empiroar.testkit.dagster.definitions`, and writes a cached workspace file under your configured testkit root. You do not need a project-local `workspace.yaml` unless you intentionally run raw `dagster dev` outside `testkit dev`:

```bash
testkit settings init --with-workspace
```

Treat `--with-workspace` as an escape hatch. Most projects should use `testkit dev`.

## Related docs

- [Quickstart](quickstart.md)
- [Python authoring](python-authoring.md)
- [Dagster vs CLI](dagster-vs-cli.md)
- [Troubleshooting](troubleshooting.md)
- [Case providers](../authoring/case-registration.md)
- [Settings](../configuration/settings.md)
