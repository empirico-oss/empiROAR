"""Sort specification for results accessors."""

from dataclasses import dataclass
from typing import Literal


_Order = Literal["ascending", "descending"]


@dataclass(frozen=True, slots=True)
class Sort:
    """Column sort order applied after filter pushdown."""

    columns: tuple[str, ...]
    increasing: bool | tuple[bool, ...]

    def __post_init__(self) -> None:
        if isinstance(self.increasing, tuple):
            if len(self.increasing) != len(self.columns):
                msg = (
                    "increasing tuple length must match columns "
                    f"({len(self.increasing)} != {len(self.columns)})"
                )
                raise ValueError(msg)

    def to_pa_sort_keys(self) -> list[tuple[str, _Order]]:
        if isinstance(self.increasing, bool):
            direction: _Order = "ascending" if self.increasing else "descending"
            return [(column, direction) for column in self.columns]
        return [
            (column, "ascending" if asc else "descending")
            for column, asc in zip(self.columns, self.increasing, strict=True)
        ]


def sort_from_columns(
    *columns: str,
    increasing: bool | tuple[bool, ...] = True,
) -> Sort:
    if not columns:
        msg = "sort requires at least one column"
        raise ValueError(msg)
    return Sort(columns=columns, increasing=increasing)
