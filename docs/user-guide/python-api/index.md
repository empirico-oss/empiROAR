# Python API

Use empiROAR from Python to configure and run genetic analyses, read their
results, and pass those results into the next analysis. Start with `empiroar`
and add the companion packages you need. These packages require Python 3.11 or
newer.

## Python packages

| Package | Import namespace | What it does | Install |
| --- | --- | --- | --- |
| `empiroar` | `empiroar.core`, `empiroar.results` | [Configure and run analyses](core.md) with the same engine as the CLI, and [read results and run metadata](core.md#working-with-results). | `pip install empiroar` |
| `empiroar-workflows` | `empiroar.workflows` | [Run and track analyses](empiroar-workflows/quickstart.md) in local subprocesses or on Google Cloud Batch. | `pip install empiroar-workflows` |
| `empiroar-simulation` | `empiroar.simulation` | [Build a ROAR dataset from a simulated tree sequence](../formats.md#tree-sequences-msprimetskit). | `pip install "empiroar[simulation]"` |
| `empiroar-viz` | `empiroar.integrations.viz` | [Create QQ and Manhattan plots](../end-to-end-example.md#9-plot-results-and-clump-association-signals) and compute genomic inflation factors from GWAS results. | `pip install "empiroar[viz]"` |

For a complete walkthrough from genotype conversion through GWAS and plotting,
see the [end-to-end example](../end-to-end-example.md). Individual tool guides
include both CLI and Python examples.

