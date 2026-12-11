"""empiroar-testkit: Dagster-backed regression and performance testing for empiroar."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("empiroar-testkit")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"

from empiroar.testkit.core.catalog_registry import (
    AmbiguousVersionError,
    DatasetCatalogRegistry,
)
from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.primitives import DatasetRef
from empiroar.testkit.core.readers import read_roar_summary

from empiroar.testkit.core.case_config import (
    load_case_configs_from_paths,
)
from empiroar.testkit.settings import CatalogDatasetEntrySettings, CatalogSettings

__all__ = [
    "AmbiguousVersionError",
    "CatalogDatasetEntrySettings",
    "CatalogSettings",
    "DatasetCatalogEntry",
    "DatasetCatalogRegistry",
    "DatasetRef",
    "__version__",
    "load_case_configs_from_paths",
    "read_roar_summary",
]
