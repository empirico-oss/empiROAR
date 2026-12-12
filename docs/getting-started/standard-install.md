# Installation

## Core python package
The core engine is distributed as a python package and hosted on pypi.org. Install it with your favorite package manager that supports pypi:
```bash
# uv
## install as a global tool
uv tool install empiroar
## install in an existing project
uv add empiroar

# pip
source venv/bin/activate
python -m pip install empiroar

# conda
conda activate <env>
conda pip install empiroar

# pixi
pixi add --pypi empiroar

# Verification
empiroar --version
```

The `empiroar` package includes the core CLI as well as an object-oriented interface that wraps the core CLI operations. It also provides basic functionality for accessing and querying result files and execution metadata. See the [python API docs](../user-guide/python-api/index.md) for more details.

## Optional dependencies and packages
Additional features that are not required to perform core analyses are included as package extras, and can be installed using the standard extras syntax:
```bash
pip install empiroar[polars] # include polars for use with `.to_polars()` converter methods
pip install empiroar[workflows] # include `empiroar-workflows` library for orchestration capabilities
pip install empiroar[polars,pandas,workflows] # install multiple extras at once
pip install empiroar[all] # install all packages
```

### Extras

| Extra | Description |
|-------|-------------|
| `pandas` | Adds pandas for use with the `.to_pandas()` conversion methods. |
| `polars` | Adds Polars for use with the `.to_polars()` conversion methods. |
| `pyspark` | Adds PySpark for use with the `.to_pyspark()` conversion methods. |
| `viz` | Adds `empiroar-viz`, a matplotlib-based library for plotting empiroar results. See the [GWAS docs](../user-guide/gwas.md#plot-qq-and-manhattan) for examples |
| `simulation` | Adds `empiroar-simulation` for tree-sequence support: converting `.trees` files to ROAR and generating reference FASTA files via `empiroar.simulation`. See [Tree-sequence support](#tree-sequence-support). |
| `workflows` | Adds `empiroar-workflows` for managing multiprocess or distributed analyses locally and in GCP Batch (supported in All-of-Us Researcher Workbench) |
| `all` | Installs pandas, Polars, PySpark, and viz support in one step. `simulation` is not included. |

### Tree-sequence support

Install `empiroar[simulation]` to use `empiroar.simulation` in Python for
converting `.trees` files to ROAR or generating a reference FASTA from a tree
sequence. This install does not include the `msprime` binary; to generate `trees` files users will need to install `msprime` manually. 
For the `empiroar convert --from trees` CLI command, [build from
source](installing-from-source.md) with
`cargo build --release -p empiroar-cli --features trees`.

## Supported platforms / architectures
Wheels are published for Linux x86-64, Linux ARM64 and Apple Silicon Macs. Installing with `pip` needs Python 3.11 or later and no Rust toolchain.

| Build | Requirements | Linear algebra |
| --- | --- | --- |
| Wheel, Linux x86-64 | glibc 2.35 or later; a CPU with AVX2 or later | Intel MKL |
| Wheel, Linux ARM64 | glibc 2.35 or later | OpenBLAS |
| Wheel, macOS | Apple Silicon, macOS 11 or later | Apple Accelerate |
| Docker image | `linux/amd64`, Debian 12 (bookworm); a CPU with AVX2 or later | Intel MKL |

The x86-64 builds are compiled for the x86-64-v3 level. They fail with an illegal-instruction error on older CPUs, and run unchanged on newer ones, including those with AVX-512. There are no Windows or Intel Mac builds. For other platforms or architectures, [build from source](installing-from-source.md), which requires Rust.

## Learn more
- [Commands Overview](../user-guide/commands.md) for all available commands.
- [Python API](../user-guide/python-api/index.md) for an overview of the Python packages and how to get started.
- [Input formats](../user-guide/formats.md) to understand what formats are interoperable with empiroar.
