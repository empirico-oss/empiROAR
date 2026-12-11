# Hive-Partitioning Interoperability Contract

> **STATUS: FINALIZED.** Round-trip-verified across PyArrow, Polars,
> pandas, DuckDB, and Spark.

empiroar writes its GWAS and WGR (and convert) results as Hive-partitioned
Parquet: a directory tree of `key=value/` segments with Parquet part files at the
leaves. This document is the authoritative statement of the layout empiroar
guarantees so that external engines (PyArrow, Polars, pandas, DuckDB, Spark,
Trino, Athena) read empiroar output correctly and identically.

This document is the interop contract. The layout below is what external
engines must be able to read.

---

## 1. Guaranteed layout

A GWAS result dataset is laid out as:

```
<root>/
  sample_set_id=<SAMPLE_SET_ID>/
    phenotype_id=<PHENOTYPE_ID>/
      chrom=<CHROM>/
        part-0.parquet
        part-1.parquet
        ...
```

WGR LOCO offsets use the same partition columns in a different key order:

```
<root>/
  sample_set_id=<SAMPLE_SET_ID>/
    chrom=<CHROM>/
      phenotype_id=<PHENOTYPE_ID>/
        *.parquet
```

pheno-assoc results are partitioned on `sample_set_id` then `response_id` (the
response phenotype id — the axis pheno-assoc writes one partition per). Each
run publishes one leaf per written partition, named after the run's own id
(`<run_id>-part-001.parquet`). Current write modes do not add a run's leaf
beside another run's in an occupied partition (`overwrite` replaces the
partition, `error-if-exists` refuses the run, `append-skip-existing` skips the
partition). Independently of writer admission, readers must take the union of
every `*.parquet` leaf in a partition directory, whatever produced those leaves:

```
<root>/
  sample_set_id=<SAMPLE_SET_ID>/
    response_id=<RESPONSE_ID>/
      <run_id>-part-001.parquet
```

convert (roar genotype) output is partitioned on `chrom` only:

```
<dataset>/
  metadata.json
  chrom=<CHROM>/
    part-0.parquet
    ...
```

**Partition column set:** `sample_set_id`, `phenotype_id`, `chrom`, `response_id`
(defined once in `crates/empiroar-storage/src/partition_columns.rs`). `chrom`-only
for convert output; `sample_set_id` + `response_id` for pheno-assoc.

**Partition column order:** determined by each writer's configured order, not
alphabetical. Hive-style readers reconstruct partition columns by key name from
the path regardless of order, so the exact directory nesting order does not affect
correctness for name-based readers.

---

## 2. Partition-value encoding

**Allowed charset:** `[A-Za-z0-9._-]` — ASCII letters, ASCII digits, period `.`,
underscore `_`, hyphen `-`.

- Values are **never** percent-encoded, escaped, or rewritten. What you pass in
  is exactly what appears on the path (byte-for-byte).
- A value containing any character outside the allowed charset is a **hard error
  at write time** (reject-on-invalid). empiroar will not produce a partition path
  from an invalid ID.
- **Empty values are rejected.** (A legitimately-missing value uses the null
  sentinel below, which is distinct from empty.)
- **Non-ASCII is rejected**, to keep paths byte-identical across every engine
  with no Unicode-encoding ambiguity.
- **Never present on a path:** `/`, `=`, `:`, space, `%`, control characters.

**Why this matters for interop:** because values are byte-stable and never
encoded, every reader parses the identical byte sequence with no decode step.
There is no reader that needs a special decoder or percent-unescaping to recover
the original `sample_set_id` / `phenotype_id`.

---

## 3. Null / missing partition values

A missing or null partition value is written using the standard Hive sentinel:

```
__HIVE_DEFAULT_PARTITION__
```

(e.g. `sample_set_id=__HIVE_DEFAULT_PARTITION__/`). This replaces empiroar's
legacy `"unknown"` string. The sentinel is composed only of `A-Z` and `_`, so it
is inside the allowed charset and byte-stable.

Readers are expected to surface it as **NULL** for that partition column. See the
verified-readers table below for per-reader status.

---

## 4. chrom value typing

- `chrom` is always **string-typed** (never inferred as an integer).
- A single dataset uses **one canonical form** for `chrom` across all partitions —
  either consistently `chr`-prefixed (`chr1`, `chr2`, …) or consistently bare
  (`1`, `2`, …), never mixed within one dataset.

**Why:** mixing `1` and `chr1` across partitions can cause a strict reader to
infer an integer type for one partition and a string type for another, breaking
schema inference. empiroar enforces a single canonical form at write time.

The directory key and the in-file/logical column are both named `chrom`, so a
reader never sees a `chromosome` alias for the same value.

---

## 5. In-file partition columns — BREAKING CHANGE

> **BREAKING CHANGE — read this before pointing any reader at empiroar output.**

empiroar does **not** write the partition columns (`sample_set_id`,
`phenotype_id`, `chrom`, and pheno-assoc's `response_id`) into the Parquet part
files. They exist **only** in the directory path and are reconstructed by the
reader via Hive partition inference.

pheno-assoc follows the same rule as GWAS, meta, and WGR. A pheno-assoc dataset
written by an earlier empiroar version carries `sample_set_id` and `response_id`
in the file body as well as the path and must be regenerated.

Consequences:

- **You must enable Hive partitioning in your reader** (see the table below) or
  the partition columns will be missing from the result.
- **Legacy datasets are unsupported.** Datasets produced by older empiroar
  versions — which embedded the partition columns inside the part files, and/or
  used the `"unknown"` null string, and/or contain a legacy `chromosome` in-file
  column — are **not supported** by the new readers. There is **no dual-read, no
  migration shim, and no duplicate-column tolerance**. Such datasets must be
  **regenerated** with the current empiroar version.
- Mixing old (in-file columns) and new (stripped) files under one root is
  unsupported and may fail or produce duplicate/conflicting columns.

Internally this is implemented as a **logical vs physical schema split**: the
exported/logical schema (what the Python `*ResultRecord` objects and
`*_schema_ipc` present) still includes the partition columns, while the physical
on-disk schema omits them. From a user's perspective the result objects are
unchanged — they still expose `sample_set_id`, `phenotype_id`, `chrom`, and
`response_id`.

---

## 6. Verified readers

Verified by `tests/empiroar/test_hive_roundtrip.py` (PyArrow, Polars, pandas,
DuckDB) and `tests/empiroar/test_hive_roundtrip_spark.py` (Spark, CI-gated via
`.github/workflows/ci-spark.yml`). Each reader recovers the exact original
partition values, surfaces `__HIVE_DEFAULT_PARTITION__` as NULL, and shows no
partition column appearing twice.

| Reader | How to load (Hive flag) | Status |
| ------ | ----------------------- | ------ |
| PyArrow | `pyarrow.dataset.dataset(root, partitioning="hive", schema=<logical schema>, format="parquet")` (see `tests/empiroar/test_hive_roundtrip.py:52-58`) | Verified |
| Polars | via empiroar loader `GwasResults.from_path(root)` → `.results.to_polars().collect()` (hive `scan_parquet` path; `test_hive_roundtrip.py:70-77`). Raw-polars equivalent: `pl.scan_parquet(root, hive_partitioning=True, hive_schema={<partition columns>: pl.String})`; without `hive_schema`, Polars infers an integer for `chrom=1` | Verified |
| pandas | via empiroar loader `GwasResults.from_path(root)` → `.results.to_pandas()` (Arrow-materialization path; `test_hive_roundtrip.py:89-96`); sentinel → `NaN`/`None` | Verified |
| DuckDB | `read_parquet('<root>/**/*.parquet', hive_partitioning=true)` (`test_hive_roundtrip.py:112-120`) | Verified |
| Spark | `spark.read.parquet('<root>')` (partition discovery; `tests/empiroar/test_hive_roundtrip_spark.py`) | Verified (CI-gated) |

> For empiroar's own Python API, use the packaged result loaders
> (`GwasResults` / `WgrResults`); they already apply the correct Hive settings
> and present the full logical schema. The table above is for users reading the
> raw dataset directly with an external engine.

---

## 7. Summary of guarantees

1. Partition values use only `[A-Za-z0-9._-]`; invalid values are rejected at
   write time and never rewritten.
2. Missing/null values are written as `__HIVE_DEFAULT_PARTITION__` and read as
   NULL.
3. `chrom` is string-typed with a single canonical form per dataset.
4. Partition columns are **not** stored in part files; readers reconstruct them
   from the path. Legacy datasets must be regenerated.
5. `chrom` is the canonical name for both the directory key and the logical
   column.
