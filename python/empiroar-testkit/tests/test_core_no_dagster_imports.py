"""Layering invariants for the ``core/`` domain package.

``core/`` must not import dagster, must not import the settings models, and
must not hide an intra-core cycle behind a function-level import.
"""

from __future__ import annotations

import ast
from pathlib import Path

CORE_PACKAGE_ROOT = (
    Path(__file__).resolve().parents[3]
    / "python"
    / "empiroar-testkit"
    / "empiroar"
    / "testkit"
    / "core"
)


def _dagster_imports_in_module(source: str, module_path: Path) -> list[str]:
    tree = ast.parse(source, filename=str(module_path))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dagster" or alias.name.startswith("dagster."):
                    offenders.append(f"{module_path}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module == "dagster" or node.module.startswith("dagster.")
            ):
                offenders.append(f"{module_path}: from {node.module} import ...")
    return offenders


def test_core_modules_do_not_import_dagster() -> None:
    offenders: list[str] = []
    for path in sorted(CORE_PACKAGE_ROOT.rglob("*.py")):
        offenders.extend(
            _dagster_imports_in_module(path.read_text(encoding="utf-8"), path)
        )
    assert offenders == [], "core/ must not import dagster:\n" + "\n".join(offenders)


def test_core_modules_do_not_import_settings() -> None:
    """``core/`` depends on the protocols it declares, never on settings models."""
    offenders: list[str] = []
    for path in sorted(CORE_PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "empiroar.testkit.settings"
            ):
                offenders.append(str(path))
            elif isinstance(node, ast.Import) and any(
                alias.name == "empiroar.testkit.settings" for alias in node.names
            ):
                offenders.append(str(path))
    assert offenders == [], "core/ must not import settings:\n" + "\n".join(offenders)


def test_primitives_defers_no_empiroar_import_outside_type_checking() -> None:
    """A function-level ``from empiroar`` import in primitives hides a cycle.

    Function-level imports can hide a cycle such as ``core.config_builders``
    importing ``core.invokers``, which imports ``core.primitives``. Only
    module-level ``TYPE_CHECKING`` imports are legitimate here.
    """
    path = CORE_PACKAGE_ROOT / "primitives.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module_level = {id(node) for node in ast.iter_child_nodes(tree)}
    type_checking_bodies = {
        id(child)
        for node in ast.iter_child_nodes(tree)
        if isinstance(node, ast.If)
        for child in node.body
    }
    offenders = [
        f"line {node.lineno}: from {node.module} import ..."
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.startswith("empiroar")
        and id(node) not in module_level
        and id(node) not in type_checking_bodies
    ]
    assert offenders == [], (
        "core/primitives.py must not defer empiroar imports into function bodies:\n"
        + "\n".join(offenders)
    )
