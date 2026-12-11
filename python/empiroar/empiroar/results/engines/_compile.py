"""Compile opaque filters to PyArrow dataset expressions at the engine boundary."""

from pyarrow.dataset import Expression

from empiroar.results.filters import Filter


def compile_filter(filter: Filter | None) -> Expression | None:
    if filter is None:
        return None
    return filter._expression
