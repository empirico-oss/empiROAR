# End-to-end testkit cases

Dagster-backed performance cases for empiroar, plus the build and packaging tests for the
AoU artifacts. Cases live under `empiroar/e2e/cases/` and are registered through
`empiroar/e2e/provider.py`, which the repo-root `testkit.settings.yaml` names under
`providers.definitions`. The package ships as the local-only `empiroar-e2e` distribution,
so `empiroar.e2e.cases.*` resolves as an installed package (no `PYTHONPATH` needed).

Two cases are registered, both on local inputs; the real-data end-to-end suite lives
outside this repository.

- `pheno_assoc_grid_perf` (Python) generates its inputs synthetically.
- `multicombo_gwas_e2e` (YAML, `cases/multicombo_gwas_e2e/case.yaml`) runs
  `experimental multicombo` over the checked-in LOCO cohort
  (`tests/loco_oracle/fixtures`), then GWAS with WGR LOCO offsets on the source
  variants and on the combos. It runs multicombo through the CLI to check its
  stderr summary line, so it needs a binary built with the `experimental`
  feature (`cargo build -p empiroar-cli`):

  ```bash
  TESTKIT_EMPIROAR__BIN=$PWD/target/debug/empiroar \
    testkit run --in-process --select "case:multicombo_gwas_e2e" --json
  ```

For architecture, baseline promotion, and the full CLI reference, see [`python/docs/empiroar-testkit/`](../docs/empiroar-testkit/index.md).

## Prerequisites

From the repo root:

```bash
uv sync --package empiroar-e2e
just py-dev   # build empiroar Python bindings (required for pyo3 invocation)
```

Validate settings before running:

```bash
testkit settings validate
testkit settings show --provenance
```

## Run cases via CLI

```bash
testkit list
testkit run --select "case:pheno_assoc_grid_perf" --json
```

`testkit dev` starts the Dagster UI against a persisted instance; see the testkit docs for
the instance layout, history store, and baseline promotion.

## Configuration

The repo-root `testkit.settings.yaml` controls paths, reference-data prefix, empiroar
invocation (`pyo3` vs `cli`), the provider definitions to load, and the dataset catalog.
Override individual dataset paths via the `datasets:` block or
`TESTKIT_DATASETS__<ID>` environment variables.
