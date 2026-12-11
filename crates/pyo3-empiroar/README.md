# empiroar (Python extension)

This crate is the [PyO3](https://pyo3.rs/) / [maturin](https://www.maturin.rs/) layer that compiles the native module `empiroar.core._empiroar`. The published [Python package layout](../../python/empiroar/) ships `empiroar.core` (the extension, configs, run entrypoints, LD summaries, logging, settings, CLI shim) and `empiroar.results` (the results readers) as regular packages under a PEP 420 `empiroar` namespace, and is merged into the wheel by maturin (`python-source` in `pyproject.toml`).

For using the package (configs, running tools, reading results, dataframes, streaming, cloud paths), see the [Python API guide](../../docs/user-guide/python-api/core.md). For the read-side design, see [`python/docs/empiroar/architecture.md`](../../python/docs/empiroar/architecture.md), [`integrations-protocol.md`](../../python/docs/empiroar/integrations-protocol.md) and [`usage-examples.md`](../../python/docs/empiroar/usage-examples.md).

## Install from source

From the repository root (uv workspace), with Python 3.11+ and a Rust toolchain:

```bash
# Editable install: syncs the workspace venv and builds the extension
just py-dev
```

After install, the `empiroar` console script is on your PATH (same clap CLI as the Rust binary), and `import empiroar.core, empiroar.results` works. Runtime dependencies are listed in this crate's `pyproject.toml`.

## Versioning

Python package versions come from Git tags via `uv-dynamic-versioning` (PEP 440). Maturin takes the `empiroar` wheel version from this crate's `[project].version` (a static value, with `"version"` absent from `project.dynamic`), which makes `Cargo.toml` irrelevant to wheel versioning. Before `maturin develop` or wheel builds, `just _sync-workspace-version` runs the `sync-workspace-version` console script (from the `empiroar-dev` workspace package in `python/empiroar-dev`), which resolves the VCS state with **dunamai** and writes it into `[project].version`; each recipe then runs `just _reset-pyproject-version` to restore the committed `0.0.0` placeholder. The same resolution is written to `.cargo/build-version.toml`, which the Rust build embeds, so the CLI and the wheel report one version. `[workspace.package].version` in the root `Cargo.toml` is never touched by this flow and is not a version source.

| Checkout | Python wheel (hatch / maturin) | `[project].version` during sync |
|----------|--------------------------------|---------------------------------|
| Tag `v0.2.0` | `0.2.0` | `0.2.0` |
| Untagged dev commit | PEP 440 dev local (e.g. `0.1.3.dev3+<sha>`) | Cargo semver (e.g. `0.1.3-dev.3+<sha>`) |
| Committed state (no build in flight) | n/a | `0.0.0` placeholder |

Companion wheels (`empiroar-viz`, `empiroar-simulation`, `empiroar-workflows`) pin `empiroar=={{ version }}` via hatch metadata hooks so published versions stay aligned.

## Layout

- **`crates/pyo3-empiroar`**: this crate, `pyproject.toml`, and maturin build for `empiroar.core._empiroar`.
- **`python/empiroar`**: pure Python, accessors, engines, and `py.typed` published alongside the built extension.
- **`python/empiroar-viz`**: optional plotting wheel (`empiroar.integrations.viz`).
