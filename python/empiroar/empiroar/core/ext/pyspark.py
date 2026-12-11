"""Spark session configuration and the filesystem-backed reader for ``to_pyspark``.

:data:`REQUIRED_SPARK_CONFS` and :func:`get_spark_session` are public.
:func:`dataframe_from_handoff` is called by ``ResultsAccessor.to_pyspark``
(``empiroar.results._dataframes``), not directly by users.

Importing this module never imports PySpark: the library is loaded only when a
function here needs it, so the module is safe to import (and
:data:`REQUIRED_SPARK_CONFS` safe to read) in an environment without the
``empiroar[pyspark]`` extra. It sits in ``empiroar.core`` and therefore takes a
reader callable and structural types for what it consumes rather than results
objects: ``core`` must not import ``empiroar.results``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Protocol

import pyarrow

from empiroar.core.ext.optional import require_optional_dependency

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession
    from pyspark.sql.types import StructType

# Spark SQL confs that must be set on the session that *executes* the lazy
# DataFrame returned by ``to_pyspark``. Both are runtime (not static) confs read
# at planning/execution time, which is why they must live on the session passed to
# ``to_pyspark`` (or built by ``get_spark_session``) rather than being passable as
# reader options. Exported so users can configure their own sessions from the same
# source of truth.
REQUIRED_SPARK_CONFS: Mapping[str, str] = {
    "spark.sql.parquet.enableVectorizedReader": "false",
    "spark.sql.sources.partitionColumnTypeInference.enabled": "false",
}

_SPARK_CONF_REASONS: Mapping[str, str] = {
    "spark.sql.parquet.enableVectorizedReader": (
        "Spark's vectorized parquet reader cannot decode the BYTE_STREAM_SPLIT "
        "encoding empiroar applies to every float column "
        "(crates/empiroar-parquet/src/options.rs); it raises "
        "SparkUnsupportedOperationException: Unsupported encoding: BYTE_STREAM_SPLIT"
    ),
    "spark.sql.sources.partitionColumnTypeInference.enabled": (
        "otherwise Spark infers sample_set_id=123 / chrom=1 partition values as "
        "integers, violating the Hive interop contract that empiroar partition "
        "columns are always Utf8 strings "
        "(python/docs/empiroar/hive-partition-interop-contract.md)"
    ),
}


def _spark_conf_fix_snippet() -> str:
    """Build the ``SparkSession.builder.config(...).getOrCreate()`` fix snippet."""
    lines = ["    spark = (", "        SparkSession.builder"]
    for key, value in REQUIRED_SPARK_CONFS.items():
        lines.append(f'        .config("{key}", "{value}")')
    lines.append("        .getOrCreate()")
    lines.append("    )")
    return "\n".join(lines)


def _validate_spark_session(session: SparkSession) -> None:
    """Raise ``ValueError`` if ``session`` is missing any required conf.

    Values are compared case-insensitively (``spark.conf.get`` returns
    ``"true"``/``"false"`` strings). The error names each offending conf, its
    current value, the required value, and why it is required, and ends with the
    exact fix.

    Args:
        session: The Spark session that will execute the lazy DataFrame.

    Raises:
        ValueError: If any entry of :data:`REQUIRED_SPARK_CONFS` differs.
    """
    wrong: list[tuple[str, str, str]] = []
    for key, required in REQUIRED_SPARK_CONFS.items():
        current = str(session.conf.get(key))
        if current.lower() != required.lower():
            wrong.append((key, current, required))
    if not wrong:
        return
    lines = [
        "empiroar to_pyspark requires Spark SQL configurations that are not set "
        "on this SparkSession:",
        "",
    ]
    for key, current, required in wrong:
        lines.append(
            f"  - {key} is {current!r}, must be {required!r}: "
            f"{_SPARK_CONF_REASONS[key]}."
        )
    lines.append("")
    lines.append("Configure the session before passing it to to_pyspark:")
    lines.append("")
    lines.append(_spark_conf_fix_snippet())
    lines.append("")
    lines.append("or call empiroar.core.ext.pyspark.get_spark_session().")
    raise ValueError("\n".join(lines))


def get_spark_session() -> SparkSession:
    """Return a SparkSession with the confs empiroar's parquet output requires.

    Builds the session with
    ``SparkSession.builder.config(...).getOrCreate()`` using every entry of
    :data:`REQUIRED_SPARK_CONFS`, then validates the result and raises
    ``ValueError`` if any conf did not take (which can happen if a pre-existing
    session was returned whose confs could not be overridden).

    Caveat: only one SparkSession may exist per JVM.
    ``SparkSession.builder.config(...).getOrCreate()`` against a pre-existing
    session applies these runtime confs to that existing session and returns the
    SAME object. So when a session is already active in the process, this
    function mutates that session's confs in place rather than creating an
    independent second session. A caller who needs ``master``, an app name,
    connectors, or cloud credentials should build their own session and pass it
    to ``ResultsAccessor.to_pyspark`` directly.

    Returns:
        A SparkSession satisfying :data:`REQUIRED_SPARK_CONFS`.

    Raises:
        ImportError: If PySpark is not installed (``pip install
            "empiroar[pyspark]"``). Raised before any session setup.
        ValueError: If any required conf is not set to its required value on the
            returned session.
    """
    require_optional_dependency("pyspark", "get_spark_session()")
    from pyspark.sql import SparkSession

    builder = SparkSession.builder
    for key, value in REQUIRED_SPARK_CONFS.items():
        builder = builder.config(key, value)
    session = builder.getOrCreate()
    _validate_spark_session(session)
    return session


class _SortLike(Protocol):
    """The part of ``empiroar.results.sort.Sort`` this module reads."""

    @property
    def columns(self) -> Sequence[str]: ...

    @property
    def increasing(self) -> bool | Sequence[bool]: ...


class _FilesystemHandoffLike(Protocol):
    """The part of ``EmpiroarFilesystemHandoff`` this module reads.

    Declared here, by the consumer, so ``core`` does not import ``results``.
    """

    @property
    def root_prefix(self) -> str: ...

    @property
    def parquet_files(self) -> list[str]: ...

    @property
    def schema(self) -> pyarrow.Schema: ...

    @property
    def filter(self) -> object | None: ...

    @property
    def sort(self) -> _SortLike | None: ...

    @property
    def uri_prefix(self) -> str | None: ...

    @property
    def exact_paths(self) -> bool: ...

    @property
    def where_sql(self) -> str | None: ...

    @property
    def columns(self) -> tuple[str, ...] | None: ...


def dataframe_from_handoff(
    read_handoff: Callable[[], _FilesystemHandoffLike],
    spark: SparkSession | None,
    limit: int | None,
    uri_prefix: str | None,
    reader_options: dict[str, str],
) -> DataFrame:
    """Build the lazy Spark DataFrame for a filesystem-backed source.

    Called by ``ResultsAccessor.to_pyspark``. Everything that can fail cheaply
    runs before any file listing: the dependency check, the reader options,
    then the session (the caller's, validated, or one from
    :func:`get_spark_session`); only then is ``read_handoff`` called.

    Args:
        read_handoff: Zero-argument callable returning the file listing, filter,
            sort and schema of the source.
        spark: Caller-provided session, or ``None`` to build one.
        limit: Optional row cap applied after sorting.
        uri_prefix: Optional storage URI prefix overriding the handoff's.
        reader_options: Options forwarded to Spark's parquet reader.

    Returns:
        A lazy DataFrame belonging to the session that executes it.

    Raises:
        ImportError: If PySpark is not installed.
        ValueError: On managed reader options or a misconfigured ``spark``.
    """
    require_optional_dependency("pyspark", "to_pyspark()")
    _validate_reader_options(reader_options)
    if spark is None:
        spark = get_spark_session()
    else:
        _validate_spark_session(spark)
    handoff = read_handoff()
    root = _qualify(handoff.root_prefix, handoff.uri_prefix, uri_prefix)
    paths, base_path = _load_target(
        root,
        [
            _qualify(path, handoff.uri_prefix, uri_prefix)
            for path in handoff.parquet_files
        ],
        handoff.filter is not None,
        exact_paths=handoff.exact_paths,
    )
    if not paths:
        df = _empty_dataframe(spark, handoff)
    else:
        reader = spark.read.options(**reader_options)
        if handoff.exact_paths:
            # Spark's DataSource normally interprets supplied paths as Hadoop
            # globs, even for a literal path containing a '['.
            reader = reader.option("__globPaths__", "false")
        if base_path is not None:
            reader = reader.option("basePath", base_path)
        if handoff.columns is not None:
            # ROAR has a fixed public schema. Supplying it avoids schema
            # inference and excludes the genotype column from the relation.
            reader = reader.schema(_spark_schema(handoff))
        df = reader.parquet(*paths)
    if handoff.where_sql is not None:
        df = df.filter(handoff.where_sql)
    if handoff.sort is not None:
        df = _apply_sort(df, handoff.sort)
    if handoff.columns is not None:
        df = df.select(*handoff.columns)
    if limit is not None:
        df = df.limit(limit)
    return df


def _validate_reader_options(reader_options: dict[str, str]) -> None:
    forbidden = {"basepath", "path", "paths"}
    invalid = sorted(key for key in reader_options if key.lower() in forbidden)
    if invalid:
        raise ValueError(f"to_pyspark manages reader options: {', '.join(invalid)}")


def _qualify(path: str, derived_prefix: str | None, override_prefix: str | None) -> str:
    """Return a Spark-readable path with the selected URI prefix."""
    prefix = override_prefix if override_prefix is not None else derived_prefix
    if prefix is None or "://" in path or path.startswith("dbfs:"):
        return path
    if override_prefix is None and prefix == "s3://":
        prefix = "s3a://"
    return f"{prefix}{path.lstrip('/')}"


def _load_target(
    root: str,
    relative_or_absolute_files: list[str],
    filtered: bool,
    *,
    exact_paths: bool = False,
) -> tuple[list[str], str | None]:
    """Return reader paths and an optional Hive partition base path.

    This normalizes separators for parsing, but does not provide full Windows
    path support.
    """
    if not relative_or_absolute_files:
        return [], None
    normalized_root = _normalize_path(root).rstrip("/") or "/"
    normalized_files = [_normalize_path(path) for path in relative_or_absolute_files]
    relative_files = [
        _relative_path(normalized_root, path) for path in normalized_files
    ]
    hive_files: list[tuple[str, str]] = []
    flat_files: list[str] = []
    for path, relative_path in zip(normalized_files, relative_files, strict=True):
        directory_parts = PurePosixPath(relative_path).parent.parts
        first_directory = directory_parts[0] if directory_parts else ""
        if "=" in first_directory:
            hive_files.append((path, first_directory))
        else:
            flat_files.append(path)
    if flat_files and hive_files:
        raise ValueError(
            "A result location must not mix Hive-partitioned and flat parquet "
            f"layouts (for example, {hive_files[0][0]!r} and {flat_files[0]!r})."
        )
    if exact_paths:
        return normalized_files, normalized_root if hive_files else None
    if flat_files:
        return sorted(flat_files), None
    if not filtered:
        keys = sorted({segment.split("=", 1)[0] for _, segment in hive_files})
        return [f"{normalized_root}/{key}=*" for key in keys], normalized_root
    parents = {
        f"{normalized_root}/{str(PurePosixPath(path).parent)}"
        for path in relative_files
    }
    return sorted(parents), normalized_root


def _relative_path(root: str, path: str) -> str:
    """Return a normalized relative path, rejecting paths outside ``root``."""
    normalized_root = _normalize_path(root).rstrip("/") or "/"
    normalized_path = _normalize_path(path)
    if normalized_path == normalized_root:
        return ""
    root_with_separator = (
        normalized_root if normalized_root.endswith("/") else normalized_root + "/"
    )
    if normalized_path.startswith(root_with_separator):
        return normalized_path[len(root_with_separator) :]
    if normalized_path.startswith("/") or "://" in normalized_path:
        raise ValueError(f"Parquet file {path!r} is not beneath result root {root!r}")
    return normalized_path


def _normalize_path(path: str) -> str:
    """Normalize separators used by result-file parsing."""
    return path.replace("\\", "/")


def _empty_dataframe(
    session: SparkSession, handoff: _FilesystemHandoffLike
) -> DataFrame:
    """Create an empty Spark DataFrame matching the handoff Arrow schema."""
    return session.createDataFrame([], _spark_schema(handoff))


def _spark_schema(handoff: _FilesystemHandoffLike) -> StructType:
    try:
        from pyspark.sql.pandas.types import from_arrow_schema
    except ImportError as error:  # pragma: no cover - compatibility guard
        raise RuntimeError(
            "PySpark no longer exposes pyspark.sql.pandas.types.from_arrow_schema"
        ) from error
    return from_arrow_schema(_spark_compatible_schema(handoff))


def _spark_compatible_schema(handoff: _FilesystemHandoffLike) -> pyarrow.Schema:
    """Convert unsigned Arrow fields to Spark's supported signed integer type."""

    def compatible_field(field: pyarrow.Field) -> pyarrow.Field:
        if pyarrow.types.is_unsigned_integer(field.type):
            return field.with_type(pyarrow.int64())
        if pyarrow.types.is_struct(field.type):
            return field.with_type(
                pyarrow.struct([compatible_field(sub) for sub in field.type])
            )
        return field

    return pyarrow.schema([compatible_field(field) for field in handoff.schema])


def _apply_sort(df: DataFrame, sort: _SortLike) -> DataFrame:
    """Apply an empiroar sort specification to a Spark DataFrame."""
    if isinstance(sort.increasing, bool):
        increasing = (sort.increasing,) * len(sort.columns)
    else:
        increasing = sort.increasing
    from pyspark.sql import functions as spark_functions

    columns = [
        spark_functions.col(column).asc() if asc else spark_functions.col(column).desc()
        for column, asc in zip(sort.columns, increasing, strict=True)
    ]
    return df.orderBy(*columns)
