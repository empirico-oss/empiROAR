"""pandas conversion behind ``to_pandas`` on empiroar sources.

Called by the ``to_pandas`` method of the results types
(``empiroar.results._dataframes``), not directly by users. pandas is imported
only when a conversion runs, so this module imports without the
``empiroar[pandas]`` extra. It sits in ``empiroar.core`` and therefore takes a
reader callable rather than a results object: ``core`` must not import
``empiroar.results``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

from empiroar.core.ext.optional import require_optional_dependency

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow
    from pandas.core.dtypes.base import ExtensionDtype
    from pyarrow import DataType


class ToPandasKwargs(TypedDict, total=False):
    """Keyword arguments forwarded to ``pyarrow.Table.to_pandas``."""

    categories: list[str] | None
    strings_to_categorical: bool
    zero_copy_only: bool
    maps_as_pydicts: Literal["None", "lossy", "strict"] | None
    safe: bool
    split_blocks: bool
    self_destruct: bool
    ignore_metadata: bool
    types_mapper: Callable[[DataType], ExtensionDtype | None]


def dataframe_from_arrow(
    read_table: Callable[[], pyarrow.Table],
    **pandas_options: Unpack[ToPandasKwargs],
) -> pd.DataFrame:
    """Convert the Arrow table produced by ``read_table`` into a pandas DataFrame.

    The dependency check runs before ``read_table`` so a missing pandas fails
    without reading any data. Only caller-supplied options are forwarded:
    there is no implicit row limit and no ``self_destruct`` default.

    Args:
        read_table: Zero-argument callable that materializes the source
            (filters, sort and limit already applied).
        **pandas_options: Forwarded unchanged to ``pyarrow.Table.to_pandas``.

    Returns:
        A pandas DataFrame.

    Raises:
        ImportError: If pandas is not installed (``pip install
            "empiroar[pandas]"``).
    """
    require_optional_dependency("pandas", "to_pandas()")
    return read_table().to_pandas(**pandas_options)
