"""Pytest fixtures for empiroar-testkit tests.

Provides framework test fixtures without mutating module-level registries.
"""

from __future__ import annotations

import os
import pathlib
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from empiroar.dev.fixtures import (
    write_iter1_gwas_fixture,
)
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import DatasetCatalogEntry, DatasetRegistry
from empiroar.testkit.core.primitives import DatasetRef
from empiroar.testkit.dagster.runtime_config import (
    TestkitRuntime,
    build_testkit_runtime,
)

# Settings-isolation fixtures live in one module shared with the e2e conftest.
from settings_fixtures import (  # noqa: F401
    no_ambient_settings_file,
    reset_testkit_settings,
)

# Local test-helper modules (gwas_raw_asset, skeleton_definitions,
# sample_strategies, ...) are imported by name from sibling test files; expose
# this directory on sys.path for them.
_TESTKIT_TEST_DIR = pathlib.Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _skeleton_definitions_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose test-local Dagster defs to subprocess ``dagster`` CLI invocations."""
    existing = os.environ.get("PYTHONPATH", "")
    test_dir = str(_TESTKIT_TEST_DIR)
    combined = test_dir if not existing else f"{test_dir}{os.pathsep}{existing}"
    monkeypatch.setenv("PYTHONPATH", combined)


# Synthetic catalog standing in for a project's dataset catalog: framework tests
# only need a realistic slot -> ref mapping and a registry that resolves it.
_SYNTHETIC_CATALOG = (
    DatasetCatalogEntry(
        alias="sample-genetic",
        version="v1",
        source="s3://example-bucket/sample/genetic.roar",
        kind="directory",
    ),
    DatasetCatalogEntry(
        alias="sample-pheno-bt",
        version="v1",
        source="s3://example-bucket/sample/pheno_bt.parquet",
        kind="directory",
    ),
)
_SYNTHETIC_SLOTS = {
    "genetic": "sample-genetic@v1",
    "phenotype_bt": "sample-pheno-bt@v1",
}


@pytest.fixture
def settings_dataset_refs() -> dict[str, DatasetRef]:
    """Slot -> DatasetRef mapping over the synthetic catalog above.

    Framework tests that resolve dataset slots through a registry need a realistic
    mapping; a synthetic one keeps them independent of any project settings file.
    """
    return {slot: DatasetRef.parse(ref) for slot, ref in _SYNTHETIC_SLOTS.items()}


@pytest.fixture
def sample_dataset_refs() -> dict[str, DatasetRef]:
    """Synthetic dataset refs for the sample strategies' two slots.

    Framework tests that wire a gridded case against the sample ``sample``-
    variant strategies need only the synthetic ``source`` / ``phenotype``
    slots; this avoids depending on the repository e2e catalog (15 slots) and
    keeps the framework suite free of e2e domain slots.
    """
    return {
        "source": DatasetRef.parse("sample-source@v1"),
        "phenotype": DatasetRef.parse("sample-phenotype@v1"),
    }


@pytest.fixture
def repository_catalog_registry(
    settings_dataset_refs: dict[str, DatasetRef],
) -> Callable[..., DatasetRegistry]:
    """Dataset registry over the synthetic catalog.

    Kept for ``test_dataset_registry.py``.
    """

    catalog = DatasetCatalogRegistry().register_many(_SYNTHETIC_CATALOG)

    def _registry(
        *,
        local_overrides: dict[str, str] | None = None,
        repo_root: Path | None = None,
    ) -> DatasetRegistry:
        return DatasetRegistry(
            catalog,
            local_overrides=local_overrides,
            repo_root=repo_root,
        )

    return _registry


@pytest.fixture(scope="session")
def iter1_gwas_fixture(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Generated into a pytest tmp dir, never cached in the source tree (the writer
    deletes and replaces matching partitions under random UUID filenames).
    """
    return write_iter1_gwas_fixture(tmp_path_factory.mktemp("iter1_gwas"))


@pytest.fixture
def gwas_fixture_copy(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> pathlib.Path:
    dest = tmp_path / "gwas_copy"
    shutil.copytree(iter1_gwas_fixture, dest)
    return dest


@pytest.fixture
def testkit_runtime(tmp_path: pathlib.Path) -> TestkitRuntime:
    return build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history_store",
    )
