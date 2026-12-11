"""Unit tests for the installed-wheel import check (pytest_installed_wheels.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from pytest_installed_wheels import find_source_imports


def _module(
    name: str, file: str | None = None, path: list[str] | None = None
) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = file
    if path is not None:
        module.__path__ = path  # type: ignore[attr-defined]
    return module


class FindSourceImportsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name).resolve()
        self.checkout = base / "checkout"
        self.site = base / "venv" / "site-packages"
        for directory in (
            self.checkout / "python" / "empiroar" / "empiroar",
            self.site / "empiroar",
        ):
            directory.mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_installed_modules_pass(self) -> None:
        modules = {
            "empiroar": _module("empiroar", path=[str(self.site / "empiroar")]),
            "empiroar.core": _module(
                "empiroar.core",
                file=str(self.site / "empiroar" / "core" / "__init__.py"),
            ),
        }
        self.assertEqual(find_source_imports(modules, self.checkout, [self.site]), [])

    def test_module_file_in_checkout_is_reported(self) -> None:
        source_file = (
            self.checkout / "python" / "empiroar" / "empiroar" / "core" / "__init__.py"
        )
        modules = {"empiroar.core": _module("empiroar.core", file=str(source_file))}
        self.assertEqual(
            find_source_imports(modules, self.checkout, [self.site]),
            [f"empiroar.core: {source_file}"],
        )

    def test_namespace_portion_in_checkout_is_reported(self) -> None:
        # The shadowing case that matters most: a source directory merged into the
        # PEP 420 namespace next to the installed portion.
        source_portion = str(self.checkout / "python" / "empiroar" / "empiroar")
        modules = {
            "empiroar": _module(
                "empiroar", path=[str(self.site / "empiroar"), source_portion]
            )
        }
        self.assertEqual(
            find_source_imports(modules, self.checkout, [self.site]),
            [f"empiroar: {source_portion}"],
        )

    def test_environment_inside_the_checkout_counts_as_installed(self) -> None:
        # The CI layout: uv's project environment is <checkout>/.venv.
        in_repo_site = self.checkout / ".venv" / "lib" / "site-packages"
        (in_repo_site / "empiroar").mkdir(parents=True)
        modules = {
            "empiroar": _module("empiroar", path=[str(in_repo_site / "empiroar")]),
            "empiroar.core": _module(
                "empiroar.core",
                file=str(in_repo_site / "empiroar" / "core" / "__init__.py"),
            ),
        }
        self.assertEqual(
            find_source_imports(modules, self.checkout, [in_repo_site]), []
        )

    def test_other_packages_and_unloaded_entries_are_ignored(self) -> None:
        modules = {
            "conftest": _module("conftest", file=str(self.checkout / "conftest.py")),
            "empiroar_like": _module("empiroar_like", file=str(self.checkout / "x.py")),
            "empiroar.missing": None,
        }
        self.assertEqual(find_source_imports(modules, self.checkout, [self.site]), [])


if __name__ == "__main__":
    unittest.main()
