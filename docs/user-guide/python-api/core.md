# Core Python API

Tool guides include **CLI** and **Python** examples. This page covers Python
installation, configuration, running and chaining analyses, and reading results.

The `empiroar` Python package runs using the same core engine as the CLI. Every
analysis subcommand except `grm-gather` has a config class in `empiroar.core`.
Most also have a typed results reader in `empiroar.results`.

`empiroar.core.citation()` returns the citation for the build that is running,
the same string `empiroar citation` prints. `empiroar.core.citation(bibtex=True)`
returns the BibTeX entry.

## Install

empiroar requires Python 3.11 or newer.

```bash
pip install empiroar                  # run tools and read results
pip install "empiroar[pandas]"        # + pandas, for .to_pandas()
pip install "empiroar[polars]"        # + Polars, for .to_polars() (lazy and eager)
pip install "empiroar[pyspark]"       # + PySpark, for .to_pyspark()
pip install "empiroar[viz]"    # + QQ and Manhattan plots
```

## Configs mirror CLI flags

Each config is generated from the same definition as the CLI, so the config classes exposed by the python API should include the same arguments, with some minor differences in how they are represented (rules listed below). Python config classes are fully-typed to enable static type checking and user inspection. 

### CLI -> Python API translation for arguments
1) Dashes in CLI args become underscores: `--phenotype-data` -> `phenotype_data`
2) CLI arguments represented as comma-separated lists become `list` values: `list,of,vlues` -> `["list", "of", "values"]`
3) Repeatable `ID=VALUE` CLI arguments become a `dict`: `--sample-set AFR=/some/path --sample-set EUR=/another/path` -> `{"AFR": "/some/path", "EUR": "/another/path"}`
4) Lists represented as comma-separated strings in the CLI become a `list[str]` in Python config classes.

| CLI | Python |
| --- | --- |
| `--loco-root results/wgr/` | `loco_root="results/wgr/"` |
| `--phenotypes A,B` | `phenotypes=["A", "B"]` |
| `--sample-set eur=eur.fam --sample-set afr=afr.fam` | `sample_set={"eur": "eur.fam", "afr": "afr.fam"}` |
| `--binary-correction spa` | `binary_correction="spa"` |

Any config can print its CLI equivalent, which helps when moving a notebook
run into a batch job:

```python
from empiroar.core import KingConfig

KingConfig(
    "data/genotypes.roar", "results/king/", king_cutoff=0.0884
).to_cli_str()
```

## Run a tool

Call `config.run()` to run an analysis in the current Python process. It waits
for the analysis to finish and returns a `RunHandle` with the run ID and output
path.

```python
from empiroar.core import GwasConfig

config = GwasConfig(
    genetic_data="data/genotypes.roar",
    phenotype_data="data/pheno.parquet",
    output="results/gwas",
)
handle = config.run()
print(handle.run_id, handle.output_path)
```

The run ID identifies the log and, for tools that write one, the run metadata
file. [Conditional GWAS](../gwas-conditional.md) has its own entry points.


## Chain one tool into the next

A results reader can be passed wherever a path to that artifact is expected.
The downstream config resolves the path and records which run produced it:

```python
from empiroar.core import ConvertConfig, VariantFilterConfig
from empiroar.results import RoarDataset

convert_run = ConvertConfig(
    output="results/cohort.roar",
    bed="plink/mini.bed",
    bim="plink/mini.bim",
    fam="plink/mini.fam",
).run()
raw = RoarDataset.from_run(convert_run)

filtered = VariantFilterConfig(
    input=raw, output="results/filtered.roar", max_missing=0.025
)
filtered.input_provenance["input"]["run_id"]  # convert_run.run_id
filtered.run()
```

| Reader | Accepted by |
| --- | --- |
| `RoarDataset` | ROAR genotype inputs, such as `gwas` `genetic_data` or `variant-filter` `input` |
| `WgrResults` | `gwas` `loco_root` |
| `GwasResults` | `meta` `gwas_output`, `ld-clump` `gwas_results` |

## Working with results

`GwasResults`, `WgrResults`, `MetaResults`, `PhenoAssocResults`, and `MrResults`
have the three accessors below. Other readers expose the accessors supported by
their output. `RoarDataset` exposes variant rows through `.variants` and the
dataset catalog through `.summary`.

| Attribute | What it reads | Main methods |
| --- | --- | --- |
| `.results` | Result rows (read from storage) | `filter`, `sort`, `take`, `to_records`, `count_rows`, `partitions`, `list_files` |
| `.metadata` | Run metadata files (`metadata/*.jsonl`) | `get(run_id)`, `to_records()`, `list_files()` |
| `.logs` | Run logs (`logs/*.log`) | `read(run_id)`, `iter_lines(run_id)`, `list_files()` |

### Open results

```python
from empiroar.results import GwasResults

gwas = GwasResults.from_run(handle)  # use the handle from the GWAS example above

# Or open existing output by path:
gwas = GwasResults.from_path("results/gwas")
gwas = GwasResults.from_path("gs://bucket/gwas-results")
```

`from_run()` keeps the run ID with the reader for
[chaining into another tool](#chain-one-tool-into-the-next). `from_path()` opens
existing output without assigning it a run ID.

### Filter and sort

`filter` and `sort` are lazy and return a new accessor. Partition filters
skip whole files, so filtering by phenotype or chromosome on a large run reads
only what it needs.

```python
from empiroar.results import phenotypes, sample_sets, chroms, not_

view = gwas.results.filter(
    phenotypes("asthma", "copd")
    & sample_sets("eur")
    & not_(chroms("chrX"))
).sort("p_value")

view.count_rows()
view.partitions()      # [{"sample_set_id": "eur", "phenotype_id": ..., "chrom": ...}, ...]
```

| Helper | Matches |
| --- | --- |
| `phenotypes(*ids)` | `phenotype_id` partition |
| `sample_sets(*ids)` / `sample_set(id)` | `sample_set_id` partition |
| `chroms(*chroms)` | `chrom` partition |
| `outcomes(*ids)` / `outcome(id)` | `outcome_id` partition (MR only) |
| `and_`, `or_`, `not_`, `&`, `\|` | combinations |

Call `filter` and `sort` once each. To add a condition, combine the
predicates with `&` instead of chaining a second `filter`.

### Materialize

```python
for rec in view.to_records(limit=100, streaming=False):  # typed records, sorted, e.g. GwasResultRecord
    print(rec.genetic_entity_id, rec.p_value)

rs = view.take(limit=1_000, streaming=False)   # one ResultSet, sort applied
```

With `streaming=True`, the default, rows are read batch by batch and **the
sort is ignored**. Pass `streaming=False` when order matters (`to_pandas` always
materializes with filter and sort). Set `EMPIROAR_WARN_ON_SORTED_STREAMING=true`
or `EMPIROAR_VERBOSE=true` to log a warning when a sorted accessor uses a
streaming terminal method.

#### ResultSet objects

A `ResultSet` holds typed result rows in memory (for example,
`GwasResultRecord` objects). Use it to inspect rows or convert them to a
DataFrame or Arrow table without rereading the output files. A results
accessor's `take()` returns one `ResultSet`, as shown above;
`to_result_sets()` yields one `ResultSet` per batch.

Using `rs` from the `take()` example above:

```python
import pyarrow as pa
gwas = GwasResults.from_path("gs://bucket/gwas-results")

view = gwas.results.filter(
    phenotypes("asthma", "copd")
    & sample_sets("eur")
    & not_(chroms("chrX"))
).sort("p_value")
# Materialize ResultSet container of up to 1000 records
rs: ResultSet = view.take(limit=1_000, streaming=False)

# ResultSet objects are sliceable
first_five = rs[:5]  # a list of records
for record in first_five:
    print(record)

pandas_df = rs.to_pandas()              # empiroar[pandas]
polars_df = rs.to_polars(lazy=False)    # empiroar[polars]
arrow_table = pa.Table.from_pylist(rs.to_dicts())
```

### DataFrames

The core `empiroar` package includes support for generating Arrow tables from results via the `.to_arrow_table()` and `.to_arrow_batches()` (streaming) methods that results accessors expose. 

Support for additional dataframe conversions (e.g. `polars`, `pandas`, `pyspark`) can be added by [installing the appropriate extras](#install).

```python
# Conversions are methods; each library is imported only when called and a
# missing one raises ImportError naming the extra to install.
df = view.to_pandas(limit=10_000)                  # empiroar[pandas]
lf = gwas.results.to_polars()                      # empiroar[polars]; LazyFrame, scans Parquet lazily
df = gwas.results.to_polars(lazy=False, limit=10_000)  # eager DataFrame
sdf = gwas.results.to_pyspark()                    # empiroar[pyspark]; lazy Spark DataFrame
```

`to_pandas` forwards keyword arguments accepted by `pyarrow.Table.to_pandas`
and has no implicit row limit. `to_pyspark` takes an optional Spark session; see
`empiroar.core.ext.pyspark.REQUIRED_SPARK_CONFS` for the confs the session must
set.

### Run metadata and logs

Use `handle.run_id` to look up metadata and logs for that analysis. For PCA,
projection, and GRM metadata, use `PcaResults.from_run()`,
`PcaProjectResults.from_run()`, or `GrmResults.from_run()` with the corresponding
handle. KING has no typed reader. For LD pruning and clumping, `from_run()`
opens only the files recorded for that run.

```python
meta = gwas.metadata.get(handle.run_id)
meta.status  # "ok", or a failure status
meta.analysis_specific  # tool-specific: error summary, filtering counts, ...

print(gwas.logs.read(handle.run_id))
```

### Logging

Call `configure_process_settings()` before your first run to share logging
settings across configs. For example, send Rust debug logs as JSON to stderr
and append a copy to a local file, while keeping Python logging at `INFO`:

```python
from empiroar.core.settings import configure_process_settings

configure_process_settings(
    rust_level="debug",
    python_level="INFO",
    log_format="json",
    log_target="stderr",
    log_file="logs/empiroar.log",
)
```

To skip the log under the output's `logs/` directory for just one run, pass
`no_log=True`. Console logging and the process log file still apply:

```python
from empiroar.core import GwasConfig

handle = GwasConfig(
    genetic_data="data/genotypes.roar",
    phenotype_data="data/pheno.parquet",
    output="results/gwas",
    no_log=True,
).run()
```

Once logging is initialized, a later
run that requests a different effective Rust logging configuration raises
`ProcessSettingsError`. See [Process settings](../configuration.md#process-settings)
for YAML and environment options.


Field reference: [Run Metadata](../run-metadata.md). For credentials on remote
paths, see [Cloud Storage](../cloud-storage.md).

## Learn more

- [empiroar-workflows quickstart](./empiroar-workflows/quickstart.md)
