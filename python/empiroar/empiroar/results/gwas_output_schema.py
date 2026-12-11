"""Resolve the column set a GWAS output root was written with.

A default run omits ``parameters.output_columns``, which means every column
this empiroar version writes. A subset run records the names it wrote. One
root must hold one of those, so a reader can project the canonical schema
once rather than null-filling columns a subset never wrote.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pyarrow as pa

from empiroar.results.exceptions import EmpiroarSchemaMismatchError

_ALL = object()


def resolve_gwas_schema(
    canonical: pa.Schema,
    sidecars: Iterable[tuple[str, dict[str, object]]],
    first_file_schema: Callable[[], pa.Schema | None],
    *,
    root: str,
) -> pa.Schema:
    """Project ``canonical`` to the columns this root wrote.

    ``sidecars`` yields ``(run_id, document)``. A document without
    ``parameters.output_columns`` wrote every column. Distinct selections
    are a mixed root. With no sidecars, the first parquet footer plus the
    Hive keys in its path stand in for the selection.
    """
    selections: dict[tuple[str, ...] | object, list[str]] = {}
    for run_id, document in sidecars:
        columns = _recorded_columns(document)
        key: tuple[str, ...] | object = _ALL if columns is None else tuple(columns)
        selections.setdefault(key, []).append(run_id)

    if len(selections) > 1:
        parts = [_selection_phrase(run_ids, key) for key, run_ids in selections.items()]
        raise EmpiroarSchemaMismatchError(
            f"GWAS output at '{root}' mixes output schemas: "
            + "; ".join(parts)
            + ". Read each run's partitions from a separate output root."
        )

    if not selections:
        footer = first_file_schema()
        if footer is None:
            return canonical
        return _project(canonical, list(footer.names), root=root)

    key = next(iter(selections))
    if key is _ALL:
        return canonical
    if not isinstance(key, tuple):
        raise EmpiroarSchemaMismatchError(
            f"GWAS output at '{root}' has an unreadable output schema"
        )
    return _project(canonical, list(key), root=root)


def _recorded_columns(document: dict[str, object]) -> list[str] | None:
    analysis = document.get("analysis_specific")
    if not isinstance(analysis, dict):
        return None
    parameters = analysis.get("parameters")
    if not isinstance(parameters, dict) or "output_columns" not in parameters:
        return None
    recorded = parameters["output_columns"]
    if recorded is None:
        return None
    if not isinstance(recorded, list) or not all(
        isinstance(name, str) for name in recorded
    ):
        raise EmpiroarSchemaMismatchError(
            "parameters.output_columns must be a list of column names"
        )
    return list(recorded)


def _selection_phrase(run_ids: list[str], key: tuple[str, ...] | object) -> str:
    runs = ", ".join(run_ids)
    if key is _ALL:
        return f"run(s) {runs} wrote all columns"
    if not isinstance(key, tuple):
        return f"run(s) {runs} wrote an unreadable output schema"
    return f"run(s) {runs} wrote {len(key)} columns (--output-schema)"


def _project(canonical: pa.Schema, names: list[str], *, root: str) -> pa.Schema:
    fields = []
    for name in names:
        index = canonical.get_field_index(name)
        if index < 0:
            raise EmpiroarSchemaMismatchError(
                f"GWAS output at '{root}' records column '{name}', which this "
                "empiroar version does not know (written by a newer empiroar; "
                "upgrade empiroar)"
            )
        fields.append(canonical.field(index))
    return pa.schema(fields)
