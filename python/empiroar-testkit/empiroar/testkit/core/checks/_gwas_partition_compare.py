"""Polars partition-join comparison for GWAS results.

Ported from the legacy bash E2E harness's run comparator with
MVP defaults ``rtol=1e-3``, ``atol=1e-6``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Protocol, runtime_checkable

import polars as pl
from upath import UPath

from empiroar.testkit.core.paths import to_upath


@runtime_checkable
class ParquetPartitionReader(Protocol):
    """Read-side result exposing a partitioned parquet tree.

    Both ``GwasResults`` and ``MetaResults`` satisfy this: an ``output_path``
    root plus a ``results`` accessor that can list the parquet shard files.
    """

    output_path: str

    @property
    def results(self) -> _ResultsFileLister: ...


@runtime_checkable
class _ResultsFileLister(Protocol):
    def list_files(self) -> list[str]: ...


EXCLUDED_PARQUET = frozenset({"resource_profile_timeseries.parquet"})
# Candidate key columns across gwas_results (per-cohort, keyed by variant within
# a sample_set/phenotype/chrom partition) and meta_results (keyed by variant
# within a phenotype/chrom partition). ``chrom`` is included so meta rows, which
# lack sample_set_id, still resolve a unique per-partition key.
KEY_CANDIDATES = (
    "genetic_entity_id",
    "sample_id",
    "phenotype_id",
    "sample_set_id",
    "chrom",
)
P_VALUE_COLUMNS = (
    "p_value",
    "score_p_value",
    "firth_p_value",
    "fe_p_value",
    "meta_p_value",
)


@dataclass(frozen=True, slots=True)
class PartitionDiff:
    partition_path: str
    baseline_rows: int
    current_rows: int
    matched_rows: int
    baseline_only_count: int
    current_only_count: int
    columns_with_diffs: dict[str, int]
    max_pvalue_abs_delta: float | None = None


@dataclass(frozen=True, slots=True)
class GwasComparisonSummary:
    passed: bool
    baseline_only_rows: int = 0
    current_only_rows: int = 0
    columns_with_diffs: dict[str, int] = field(default_factory=dict)
    partition_diffs: tuple[PartitionDiff, ...] = ()
    max_pvalue_abs_delta: float | None = None


def compare_gwas_results(
    *,
    baseline: ParquetPartitionReader,
    current: ParquetPartitionReader,
    rtol: float,
    atol: float,
    r2_threshold: float | None = None,
) -> GwasComparisonSummary:
    """Partition-join comparison for parquet result readers.

    Works for any reader exposing ``output_path`` and ``results.list_files()``
    (``GwasResults`` and ``MetaResults``); key and p-value columns are detected
    from the schema, so gwas_results and meta_results share one code path.
    """
    if r2_threshold is not None:
        return _compare_r2_correlation(
            baseline=baseline,
            current=current,
            r2_threshold=r2_threshold,
        )

    (
        partition_diffs,
        baseline_only,
        current_only,
        max_pvalue_delta,
    ) = _compare_partitions_incrementally(
        baseline=baseline,
        current=current,
        rtol=rtol,
        atol=atol,
    )

    columns_with_diffs: dict[str, int] = {}
    for diff in partition_diffs:
        for col, count in diff.columns_with_diffs.items():
            columns_with_diffs[col] = columns_with_diffs.get(col, 0) + count

    passed = not partition_diffs
    return GwasComparisonSummary(
        passed=passed,
        baseline_only_rows=baseline_only,
        current_only_rows=current_only,
        columns_with_diffs=columns_with_diffs,
        partition_diffs=tuple(partition_diffs),
        max_pvalue_abs_delta=max_pvalue_delta,
    )


def detect_key_columns(schema: pl.Schema) -> list[str]:
    return [col for col in KEY_CANDIDATES if col in schema.names()]


def _files_by_partition(gwas: ParquetPartitionReader) -> dict[tuple[str, ...], UPath]:
    """Map each Hive partition to its lexicographically first part file.

    Part files are re-anchored on ``output_path`` rather than used as returned:
    ``OutputReader.list_files`` yields *filesystem*-relative paths (for object
    storage, ``bucket/key/...`` with no scheme), which polars cannot open and
    which share no prefix with a ``s3://`` root. Re-joining onto the root
    restores a scheme-qualified path and makes baseline/current partition keys
    comparable.
    """
    root = to_upath(gwas.output_path)
    by_partition: dict[tuple[str, ...], UPath] = {}
    for file_path in gwas.results.list_files():
        relative = _relative_parquet_path(file_path, root)
        if relative.name in EXCLUDED_PARQUET:
            continue
        resolved = root.joinpath(*relative.parts)
        partition_key = relative.parent.parts
        existing = by_partition.get(partition_key)
        if existing is None or resolved.name < existing.name:
            by_partition[partition_key] = resolved
    return by_partition


def _relative_parquet_path(file_path: str, root: UPath) -> PurePosixPath:
    """Strip whichever spelling of ``root`` prefixes a listed part file.

    ``list_files`` output may be scheme-qualified (``s3://bucket/key``), store
    relative (``bucket/key``, what pyarrow wants), or already partition relative.
    Each candidate prefix is tried in longest-first order so a store-relative
    root cannot shadow the scheme-qualified one.
    """
    candidate = PurePosixPath(str(file_path).replace("\\", "/"))
    for prefix in sorted({str(root), root.path}, key=len, reverse=True):
        normalized = PurePosixPath(prefix)
        if candidate == normalized:
            continue
        try:
            return candidate.relative_to(normalized)
        except ValueError:
            continue
    return candidate


def _compare_partitions_incrementally(
    *,
    baseline: ParquetPartitionReader,
    current: ParquetPartitionReader,
    rtol: float,
    atol: float,
) -> tuple[list[PartitionDiff], int, int, float | None]:
    baseline_by_partition = _files_by_partition(baseline)
    current_by_partition = _files_by_partition(current)

    if not baseline_by_partition:
        raise FileNotFoundError(
            f"No parquet files in baseline directory: {baseline.output_path}"
        )
    if not current_by_partition:
        raise FileNotFoundError(
            f"No parquet files in current directory: {current.output_path}"
        )

    first_baseline = next(iter(baseline_by_partition.values()))
    key_cols = detect_key_columns(pl.scan_parquet(str(first_baseline)).collect_schema())
    if not key_cols:
        raise ValueError(
            "No key columns found. Expected one of: " + ", ".join(KEY_CANDIDATES)
        )

    all_partitions = sorted(
        set(baseline_by_partition.keys()) | set(current_by_partition.keys())
    )

    all_diffs: list[PartitionDiff] = []
    total_baseline_only = 0
    total_current_only = 0
    max_pvalue_delta: float | None = None

    for partition in all_partitions:
        partition_label = "/".join(partition) if partition else "."

        if partition not in baseline_by_partition:
            current_path = current_by_partition[partition]
            row_count = (
                pl.scan_parquet(str(current_path)).select(pl.len()).collect().item()
            )
            total_current_only += row_count
            all_diffs.append(
                PartitionDiff(
                    partition_path=partition_label,
                    baseline_rows=0,
                    current_rows=row_count,
                    matched_rows=0,
                    baseline_only_count=0,
                    current_only_count=row_count,
                    columns_with_diffs={"_only_in_current": row_count},
                )
            )
            continue

        if partition not in current_by_partition:
            baseline_path = baseline_by_partition[partition]
            row_count = (
                pl.scan_parquet(str(baseline_path)).select(pl.len()).collect().item()
            )
            total_baseline_only += row_count
            all_diffs.append(
                PartitionDiff(
                    partition_path=partition_label,
                    baseline_rows=row_count,
                    current_rows=0,
                    matched_rows=0,
                    baseline_only_count=row_count,
                    current_only_count=0,
                    columns_with_diffs={"_only_in_baseline": row_count},
                )
            )
            continue

        baseline_path = baseline_by_partition[partition]
        current_path = current_by_partition[partition]
        partition_diff, partition_max_pvalue = _compare_single_partition(
            baseline_path=baseline_path,
            current_path=current_path,
            key_cols=key_cols,
            rtol=rtol,
            atol=atol,
        )
        if partition_max_pvalue is not None:
            if max_pvalue_delta is None:
                max_pvalue_delta = partition_max_pvalue
            else:
                max_pvalue_delta = max(max_pvalue_delta, partition_max_pvalue)
        if partition_diff is not None:
            all_diffs.append(partition_diff)
            total_baseline_only += partition_diff.baseline_only_count
            total_current_only += partition_diff.current_only_count

    return all_diffs, total_baseline_only, total_current_only, max_pvalue_delta


def _compare_single_partition(
    *,
    baseline_path: UPath,
    current_path: UPath,
    key_cols: list[str],
    rtol: float,
    atol: float,
) -> tuple[PartitionDiff | None, float | None]:
    baseline_lf = pl.scan_parquet(str(baseline_path))
    current_lf = pl.scan_parquet(str(current_path))

    baseline_count = baseline_lf.select(pl.len()).collect().item()
    current_count = current_lf.select(pl.len()).collect().item()
    baseline_schema = baseline_lf.collect_schema()
    current_schema = current_lf.collect_schema()

    baseline_cols = set(baseline_schema.names()) - set(key_cols)
    current_cols = set(current_schema.names()) - set(key_cols)
    value_cols = sorted(baseline_cols & current_cols)

    baseline_only_count = (
        baseline_lf.select(key_cols)
        .join(current_lf.select(key_cols), on=key_cols, how="anti")
        .select(pl.len())
        .collect()
        .item()
    )
    current_only_count = (
        current_lf.select(key_cols)
        .join(baseline_lf.select(key_cols), on=key_cols, how="anti")
        .select(pl.len())
        .collect()
        .item()
    )

    baseline_only_cols = sorted(baseline_cols - current_cols)
    current_only_cols = sorted(current_cols - baseline_cols)
    has_schema_diff = bool(baseline_only_cols) or bool(current_only_cols)

    if not value_cols:
        has_row_diffs = baseline_only_count > 0 or current_only_count > 0
        if has_row_diffs or has_schema_diff:
            columns_with_diffs: dict[str, int] = {}
            if baseline_only_count > 0:
                columns_with_diffs["_baseline_only_rows"] = baseline_only_count
            if current_only_count > 0:
                columns_with_diffs["_current_only_rows"] = current_only_count
            if has_schema_diff:
                columns_with_diffs["_schema_mismatch"] = 1
            return (
                PartitionDiff(
                    partition_path=str(baseline_path.name),
                    baseline_rows=baseline_count,
                    current_rows=current_count,
                    matched_rows=0,
                    baseline_only_count=baseline_only_count,
                    current_only_count=current_only_count,
                    columns_with_diffs=columns_with_diffs,
                ),
                None,
            )
        return None, None

    merged = baseline_lf.join(current_lf, on=key_cols, how="inner", suffix="_current")
    matched_count = merged.select(pl.len()).collect().item()

    if matched_count == 0:
        if baseline_only_count > 0 or current_only_count > 0:
            return (
                PartitionDiff(
                    partition_path=str(baseline_path.name),
                    baseline_rows=baseline_count,
                    current_rows=current_count,
                    matched_rows=0,
                    baseline_only_count=baseline_only_count,
                    current_only_count=current_only_count,
                    columns_with_diffs={
                        "_no_matching_rows": baseline_only_count + current_only_count
                    },
                ),
                None,
            )
        return None, None

    diff_exprs = []
    for col in value_cols:
        baseline_col = pl.col(col)
        current_col = pl.col(f"{col}_current")
        col_type = baseline_schema[col]

        baseline_is_null = baseline_col.is_null()
        current_is_null = current_col.is_null()
        null_mismatch = baseline_is_null ^ current_is_null

        if col_type.is_numeric():
            value_diff = (
                (baseline_col - current_col).abs()
                > (pl.lit(atol) + pl.lit(rtol) * current_col.abs())
            ).fill_null(False)

            baseline_is_nan = baseline_col.is_nan()
            current_is_nan = current_col.is_nan()
            nan_mismatch = baseline_is_nan ^ current_is_nan

            baseline_is_inf = baseline_col.is_infinite()
            current_is_inf = current_col.is_infinite()
            both_inf_same_sign = (
                baseline_is_inf
                & current_is_inf
                & ((baseline_col > 0) == (current_col > 0))
            )

            adjusted_value_diff = value_diff & ~both_inf_same_sign
            diff_expr = (null_mismatch | nan_mismatch | adjusted_value_diff).alias(
                f"_diff_{col}"
            )
        else:
            value_diff = (baseline_col != current_col).fill_null(False)
            diff_expr = (null_mismatch | value_diff).alias(f"_diff_{col}")

        diff_exprs.append(diff_expr)

    result = merged.with_columns(diff_exprs).collect()

    columns_with_diffs: dict[str, int] = {}
    for col in value_cols:
        diff_count = int(result[f"_diff_{col}"].sum())
        if diff_count > 0:
            columns_with_diffs[col] = diff_count

    max_pvalue_delta = _max_pvalue_abs_delta(result)

    has_value_diffs = len(columns_with_diffs) > 0
    has_row_diffs = baseline_only_count > 0 or current_only_count > 0
    if not has_value_diffs and not has_row_diffs:
        return None, max_pvalue_delta

    return (
        PartitionDiff(
            partition_path=str(baseline_path.name),
            baseline_rows=baseline_count,
            current_rows=current_count,
            matched_rows=matched_count,
            baseline_only_count=baseline_only_count,
            current_only_count=current_only_count,
            columns_with_diffs=columns_with_diffs,
            max_pvalue_abs_delta=max_pvalue_delta,
        ),
        max_pvalue_delta,
    )


def _max_pvalue_abs_delta(result: pl.DataFrame) -> float | None:
    max_delta: float | None = None
    for col in P_VALUE_COLUMNS:
        current_col = f"{col}_current"
        if col not in result.columns or current_col not in result.columns:
            continue
        deltas = (
            result.select(
                (pl.col(col).cast(pl.Float64) - pl.col(current_col).cast(pl.Float64))
                .abs()
                .alias("_delta")
            )
            .filter(pl.col("_delta").is_finite())
            .to_series()
        )
        if len(deltas) == 0:
            continue
        partition_max = float(deltas.cast(pl.Float64).max())  # type: ignore[arg-type]
        if max_delta is None or partition_max > max_delta:
            max_delta = partition_max
    return max_delta


def _compare_r2_correlation(
    *,
    baseline: ParquetPartitionReader,
    current: ParquetPartitionReader,
    r2_threshold: float,
) -> GwasComparisonSummary:
    baseline_files = [
        path for paths in _files_by_partition(baseline).values() for path in [paths]
    ]
    current_files = [
        path for paths in _files_by_partition(current).values() for path in [paths]
    ]

    baseline_df = pl.concat([pl.scan_parquet(str(f)) for f in baseline_files]).collect()
    current_df = pl.concat([pl.scan_parquet(str(f)) for f in current_files]).collect()

    baseline_schema = baseline_df.schema
    current_schema = current_df.schema
    key_cols = [
        c
        for c in KEY_CANDIDATES
        if c in baseline_schema.names() and c in current_schema.names()
    ]
    if not key_cols:
        return GwasComparisonSummary(
            passed=False,
            columns_with_diffs={"_no_key_columns": 1},
        )

    merged = baseline_df.join(current_df, on=key_cols, how="inner", suffix="_current")
    if merged.height == 0:
        return GwasComparisonSummary(
            passed=False,
            columns_with_diffs={"_no_matching_rows": 1},
        )

    shared_cols = set(baseline_schema.names()) & set(current_schema.names())
    numeric_cols = [
        c
        for c in sorted(shared_cols)
        if c not in key_cols and baseline_schema[c].is_numeric()
    ]

    baseline_only_cols = set(baseline_schema.names()) - set(current_schema.names())
    current_only_cols = set(current_schema.names()) - set(baseline_schema.names())
    schema_mismatch = bool(baseline_only_cols or current_only_cols)

    import numpy as np

    r2_failed = False
    columns_with_diffs: dict[str, int] = {}
    max_pvalue_delta: float | None = None

    for col in numeric_cols:
        current_col = f"{col}_current"
        b = merged[col].to_numpy().astype(np.float64)
        c = merged[current_col].to_numpy().astype(np.float64)
        finite_mask = np.isfinite(b) & np.isfinite(c)
        b_fin = b[finite_mask]
        c_fin = c[finite_mask]

        if col in P_VALUE_COLUMNS and len(b_fin) > 0:
            col_max = float(np.max(np.abs(c_fin - b_fin)))
            if max_pvalue_delta is None or col_max > max_pvalue_delta:
                max_pvalue_delta = col_max

        if len(b_fin) < 2:
            continue

        corr = np.corrcoef(b_fin, c_fin)[0, 1]
        r2 = corr**2
        if np.isnan(r2):
            if not np.allclose(b_fin, c_fin, rtol=1e-7, atol=1e-10):
                r2_failed = True
                columns_with_diffs[col] = 1
            continue
        if r2 < r2_threshold:
            r2_failed = True
            columns_with_diffs[col] = 1

    if schema_mismatch:
        columns_with_diffs["_schema_mismatch"] = 1

    passed = not schema_mismatch and not r2_failed
    return GwasComparisonSummary(
        passed=passed,
        columns_with_diffs=columns_with_diffs,
        max_pvalue_abs_delta=max_pvalue_delta,
    )
