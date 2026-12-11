"""PEP 420 layout invariant guard.

Enforces the PEP 420 namespace-package shape: every
Python distribution contributes exactly one regular package subtree under a
single implicit ``empiroar`` namespace, with no namespace-root or
``integrations`` ``__init__.py``, no PEP 382 / setuptools-style namespace shims,
and PEP 561 ``py.typed`` markers only on the regular packages.

The checks below are the layout list. This test is the regression guard that
stops the layout drifting back to a
regular ``empiroar`` package with ``extend_path`` shims and hand-written stubs.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.metadata
import importlib.util
import sysconfig
from pathlib import Path

from empiroar.dev.verify_wheel_layout import (
    WHEEL_OWNERSHIP,
    inspect_wheels,
    wheel_prefix,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = REPOSITORY_ROOT / "python"

# Every distribution ships its regular package subtree under
# ``python/<dist>/empiroar/``. The two maturin-built distributions keep their
# pyprojects at ``crates/pyo3-empiroar/`` and
# ``crates/pyo3-empiroar-simulation/`` rather than beside their sources, but their
# namespace portions are still ``python/empiroar/empiroar/`` and
# ``python/empiroar-simulation/empiroar/``. The seven
# portions: empiroar, empiroar-dev, empiroar-viz, empiroar-testkit,
# empiroar-e2e, empiroar-simulation, empiroar-workflows.
EXPECTED_NAMESPACE_PORTIONS: frozenset[str] = frozenset(
    {
        "empiroar",
        "empiroar-dev",
        "empiroar-viz",
        "empiroar-testkit",
        "empiroar-e2e",
        "empiroar-simulation",
        "empiroar-workflows",
    }
)

# The nine regular packages owned by the distributions. Each must carry a
# PEP 561 ``py.typed`` marker (markers live on the regular packages, not on the
# namespace root).
EXPECTED_REGULAR_PACKAGES_WITH_PY_TYPED: tuple[tuple[str, Path], ...] = (
    ("empiroar.core", PYTHON_ROOT / "empiroar" / "empiroar" / "core"),
    ("empiroar.results", PYTHON_ROOT / "empiroar" / "empiroar" / "results"),
    ("empiroar.utils", PYTHON_ROOT / "empiroar" / "empiroar" / "utils"),
    ("empiroar.dev", PYTHON_ROOT / "empiroar-dev" / "empiroar" / "dev"),
    (
        "empiroar.integrations.viz",
        PYTHON_ROOT / "empiroar-viz" / "empiroar" / "integrations" / "viz",
    ),
    ("empiroar.testkit", PYTHON_ROOT / "empiroar-testkit" / "empiroar" / "testkit"),
    ("empiroar.e2e", PYTHON_ROOT / "empiroar-e2e" / "empiroar" / "e2e"),
    (
        "empiroar.simulation",
        PYTHON_ROOT / "empiroar-simulation" / "empiroar" / "simulation",
    ),
    (
        "empiroar.workflows",
        PYTHON_ROOT / "empiroar-workflows" / "empiroar" / "workflows",
    ),
)

CORE_PACKAGE_ROOT = PYTHON_ROOT / "empiroar" / "empiroar" / "core"
TESTKIT_DIST_ROOT = PYTHON_ROOT / "empiroar-testkit"


def _namespace_portions() -> list[Path]:
    """Return the real ``empiroar`` namespace-portion roots under ``python/``.

    A bare ``python/*/empiroar/`` glob also matches ``python/docs/empiroar/``,
    which is a docs directory, not a namespace portion. A real portion must
    contain at least one regular package subtree (a subdirectory holding an
    ``__init__.py``); the docs directory contains only ``.md`` files.
    """
    portions: list[Path] = []
    for candidate in sorted(PYTHON_ROOT.glob("*/empiroar")):
        if not candidate.is_dir():
            continue
        if any(p.is_file() and p.name == "__init__.py" for p in candidate.rglob("*")):
            portions.append(candidate)
    return portions


def _walk_python_py_files() -> list[Path]:
    return sorted(PYTHON_ROOT.rglob("*.py"))


def _import_references(source: str, *, dotted_prefix: str) -> list[str]:
    """Return ``empiroar.<x>`` dotted references found in ``source`` as text.

    Catches both ``import empiroar.<x>`` / ``import empiroar.<x> as y`` and
    ``from empiroar.<x> import ...`` plus bare ``importlib.import_module`` /
    ``find_spec`` string literals. A textual scan is deliberately conservative
    here: the guard is a regression tripwire, not a control-flow analyser.
    """
    offenders: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == dotted_prefix or alias.name.startswith(
                    dotted_prefix + "."
                ):
                    offenders.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module == dotted_prefix
                or node.module.startswith(dotted_prefix + ".")
            ):
                offenders.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == dotted_prefix or node.value.startswith(
                dotted_prefix + "."
            ):
                offenders.append(f"string {node.value!r}")
    return offenders


def test_namespace_portion_count_and_no_root_init() -> None:
    """Exactly seven namespace portions; no ``__init__.py`` at the
    namespace root or at ``empiroar/integrations/`` in any portion.
    """
    portions = _namespace_portions()
    portion_names = {p.parent.name for p in portions}
    assert portion_names == EXPECTED_NAMESPACE_PORTIONS, (
        f"namespace portion set drifted: got {sorted(portion_names)}, "
        f"expected {sorted(EXPECTED_NAMESPACE_PORTIONS)}"
    )

    offenders: list[str] = []
    for portion in portions:
        namespace_init = portion / "__init__.py"
        if namespace_init.is_file():
            offenders.append(str(namespace_init.relative_to(REPOSITORY_ROOT)))
        integrations_init = portion / "integrations" / "__init__.py"
        if integrations_init.is_file():
            offenders.append(str(integrations_init.relative_to(REPOSITORY_ROOT)))
    assert offenders == [], (
        "namespace portion roots must not carry __init__.py "
        "(would make `empiroar` a regular package and stop namespace scanning):\n"
        + "\n".join(offenders)
    )


def test_no_extend_path_or_declare_namespace_under_python() -> None:
    """No PEP 382 / setuptools-style namespace shims anywhere in the tree.

    The guard itself is excluded: it must name the shim APIs to assert against
    them. Every other ``.py`` file under ``python/`` is scanned.
    """
    guard = Path(__file__).resolve()
    offenders: list[str] = []
    for path in _walk_python_py_files():
        if path.resolve() == guard:
            continue
        text = path.read_text(encoding="utf-8")
        if "extend_path" in text or "declare_namespace" in text:
            offenders.append(str(path.relative_to(REPOSITORY_ROOT)))
    assert offenders == [], (
        "PEP 382 / setuptools namespace shims (extend_path / declare_namespace) "
        "are forbidden under PEP 420:\n" + "\n".join(offenders)
    )


def _is_in_checkout(location: str) -> bool:
    """Whether a namespace portion is source in this checkout, not an installed copy.

    A uv environment usually lives at ``<checkout>/.venv``, so a site-packages
    directory can sit inside the checkout; anything under this interpreter's install
    directories counts as installed.
    """
    path = Path(location).resolve()
    install_dirs = {
        Path(sysconfig.get_paths()[key]).resolve() for key in ("purelib", "platlib")
    }
    if any(path.is_relative_to(install_dir) for install_dir in install_dirs):
        return False
    return path.is_relative_to(REPOSITORY_ROOT)


def _installed_distributions_owning_empiroar_files() -> set[str]:
    """Names of installed distributions whose RECORD lists files under ``empiroar/``."""
    return {
        dist.metadata["Name"]
        for dist in importlib.metadata.distributions()
        if any(str(file).startswith("empiroar/") for file in dist.files or ())
    }


def test_runtime_empiroar_is_implicit_namespace_with_multiple_portions() -> None:
    """``empiroar`` resolves at runtime as an implicit namespace package
    backed by multiple portions.

    Uses the stable namespace assertions rather than a loader-only check:
    ``spec.loader is None`` is order-dependent after imports on Python 3.12, so
    the primary signals are ``origin is None`` and a non-empty
    ``submodule_search_locations`` with more than one entry. The runtime
    ``__file__`` of a namespace package is also ``None``.
    """
    spec = importlib.util.find_spec("empiroar")
    assert spec is not None, "empiroar must be importable"
    assert spec.origin is None, (
        f"empiroar must be an implicit namespace package (origin is None), "
        f"got origin={spec.origin!r}"
    )
    locations = list(spec.submodule_search_locations or [])
    if any(_is_in_checkout(location) for location in locations):
        # Editable / source layout: each distribution contributes its own directory.
        assert len(locations) > 1, (
            "empiroar must be backed by multiple namespace portions, "
            f"got {len(locations)} location(s): {locations}"
        )
    else:
        # Installed wheels unpack into one site-packages/empiroar directory, so the
        # portions merge into a single location. The namespace is still shared:
        # several installed distributions must own files under it.
        owners = _installed_distributions_owning_empiroar_files()
        assert len(owners) > 1, (
            "empiroar must be contributed by multiple installed distributions, "
            f"got {sorted(owners)} at {locations}"
        )
    empiroar = importlib.import_module("empiroar")
    assert getattr(empiroar, "__file__", None) is None, (
        "a namespace package has no __file__; empiroar.__file__ must be None"
    )
    assert not hasattr(empiroar, "__all__"), (
        "the top-level namespace must not re-export the API"
    )


def test_every_owned_regular_package_has_py_typed() -> None:
    """All nine distribution-owned regular packages carry a PEP 561 marker."""
    missing: list[str] = []
    for dotted, root in EXPECTED_REGULAR_PACKAGES_WITH_PY_TYPED:
        marker = root / "py.typed"
        if not marker.is_file():
            missing.append(
                f"{dotted} -> {marker.relative_to(REPOSITORY_ROOT)} (missing)"
            )
    assert missing == [], (
        "every owned regular package must carry a py.typed marker:\n"
        + "\n".join(missing)
    )


def test_core_does_not_import_results() -> None:
    """``empiroar.core`` must not import ``empiroar.results``.

    The real layering is ``results -> core``: ``results``
    imports ``runs`` / ``logs`` / ``settings`` at runtime; ``core`` has no
    ``results`` references. ``_empiroar.pyi`` is exempted: it imports
    ``empiroar.results.records.results`` under ``TYPE_CHECKING`` and lives next
    to the compiled extension, so the guard walks ``.py`` files only.
    """
    offenders: list[str] = []
    for path in sorted(CORE_PACKAGE_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for ref in _import_references(source, dotted_prefix="empiroar.results"):
            offenders.append(f"{path.relative_to(REPOSITORY_ROOT)}: {ref}")
    assert offenders == [], (
        "empiroar.core must not import empiroar.results (layering: results -> core):\n"
        + "\n".join(offenders)
    )


def test_no_py_typed_at_namespace_portion_roots() -> None:
    """A ``py.typed`` marker on a namespace-portion root is forbidden: markers
    belong on the regular packages.
    """
    offenders: list[str] = []
    for portion in _namespace_portions():
        marker = portion / "py.typed"
        if marker.is_file():
            offenders.append(str(marker.relative_to(REPOSITORY_ROOT)))
        integrations_marker = portion / "integrations" / "py.typed"
        if integrations_marker.is_file():
            offenders.append(str(integrations_marker.relative_to(REPOSITORY_ROOT)))
    assert offenders == [], (
        "py.typed must live on regular packages, not on namespace-portion roots:\n"
        + "\n".join(offenders)
    )


def test_empiroar_testkit_does_not_reference_empiroar_e2e() -> None:
    """No file under ``python/empiroar-testkit/`` references ``empiroar.e2e``.

    The framework must not depend on its downstream consumer. This catches both
    real imports and residual docstring/prose mentions, so a prose reference
    does not weaken the guard to imports only.
    """
    offenders: list[str] = []
    for path in sorted(TESTKIT_DIST_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in {".py", ".pyi", ".md", ".yaml", ".yml", ".toml", ".rst"}:
            continue
        text = path.read_text(encoding="utf-8")
        if "empiroar.e2e" in text:
            offenders.append(str(path.relative_to(REPOSITORY_ROOT)))
    assert offenders == [], (
        "python/empiroar-testkit/ must not reference empiroar.e2e "
        "(framework must not depend on its downstream consumer):\n"
        + "\n".join(offenders)
    )


def _wheels_dir() -> Path:
    return REPOSITORY_ROOT / "dist" / "empiroar"


def _built_wheels() -> list[Path]:
    """Wheels produced by ``just py-dev-wheel`` (or ``py-release-wheel``)."""
    wheels_dir = _wheels_dir()
    if not wheels_dir.is_dir():
        return []
    return sorted(wheels_dir.glob("*.whl"))


@functools.cache
def _built_wheel_offenders() -> tuple[str, ...]:
    """Every layout violation across the built wheels, computed once.

    Cached because the three invariant tests below each assert on a different
    slice of the same inspection, and each call reads every wheel's zip index.
    """
    return tuple(inspect_wheels(_built_wheels()))


def _skip_unless_wheels_built() -> None:
    if _built_wheels():
        return
    import pytest

    pytest.skip(
        "no wheels in dist/empiroar/ — run `just py-dev-wheel` "
        "(this runs in CI after the wheel-build step)"
    )


def test_wheels_do_not_ship_empiroar_namespace_init() -> None:
    """Every built wheel must omit
    ``empiroar/__init__.py`` and ``empiroar/integrations/__init__.py``.

    This is the CI-side guarantee that ``test_namespace_integration.py``'s
    docstrings describe truthfully. A wheel that ships a namespace-root
    ``__init__.py`` would make ``empiroar`` a regular package on install and
    shadow the other portions. Skipped locally when no wheels have been built.
    """
    _skip_unless_wheels_built()
    offenders = [line for line in _built_wheel_offenders() if "ships forbidden" in line]
    assert offenders == [], (
        "wheels must not ship empiroar/__init__.py or "
        "empiroar/integrations/__init__.py (would break the namespace merge):\n"
        + "\n".join(offenders)
    )


def test_wheels_carry_expected_py_typed_markers() -> None:
    """Each of the five wheels built by
    ``just py-dev-wheel`` must carry the PEP 561 ``py.typed`` marker(s) for the
    regular packages it owns, so type information reaches consumers on install.

    Also fails when a distribution in the ownership map produced no wheel at
    all: a silently unbuilt wheel is as broken as an untyped one.
    """
    _skip_unless_wheels_built()
    offenders = [
        line
        for line in _built_wheel_offenders()
        if "missing expected" in line
        or "missing wheel for prefix" in line
        or "unknown wheel prefix" in line
    ]
    assert offenders == [], (
        "every built wheel must carry its distribution's py.typed marker(s):\n"
        + "\n".join(offenders)
    )


def test_wheels_own_no_foreign_or_unknown_subtree() -> None:
    """Every file member a wheel places under
    ``empiroar/`` must be at or beneath one of that wheel's owned regular roots.

    A wheel that places a file under a root owned by another distribution would
    shadow that distribution's package on install; a wheel that places a file
    under an unknown root (e.g. ``empiroar/foo``) smuggles a subtree no
    distribution owns. Nested packages under an owned root (e.g.
    ``empiroar/results/records``) are permitted.
    """
    _skip_unless_wheels_built()
    offenders = [
        line
        for line in _built_wheel_offenders()
        if "ships foreign subtree" in line
        or "ships unknown subtree" in line
        or "file member under namespace dir" in line
    ]
    assert offenders == [], (
        "a wheel must not place files under a foreign or unknown subtree "
        "under empiroar/:\n" + "\n".join(offenders)
    )


# Wheel filename prefix -> the namespace portion directory whose regular
# packages that distribution ships. ``empiroar-dev`` and ``empiroar-e2e`` are
# absent for the same reason they are absent from ``WHEEL_OWNERSHIP``: neither
# is ever built into a wheel or published.
_WHEEL_PREFIX_TO_PORTION: dict[str, Path] = {
    "empiroar-": PYTHON_ROOT / "empiroar" / "empiroar",
    "empiroar_viz-": PYTHON_ROOT / "empiroar-viz" / "empiroar",
    "empiroar_simulation-": PYTHON_ROOT / "empiroar-simulation" / "empiroar",
    "empiroar_testkit-": PYTHON_ROOT / "empiroar-testkit" / "empiroar",
    "empiroar_workflows-": PYTHON_ROOT / "empiroar-workflows" / "empiroar",
}


def _regular_package_roots(portion: Path) -> set[str]:
    """Topmost regular package roots in ``portion``, as wheel member paths.

    Descends only through directories that are *not* regular packages (the
    ``integrations`` aggregation dir), so ``empiroar/results/records`` is reported as
    part of ``empiroar/results`` rather than as a root of its own -- matching what
    ``WHEEL_OWNERSHIP`` declares.
    """
    roots: set[str] = set()

    def walk(directory: Path, relative: str) -> None:
        for child in sorted(directory.iterdir()):
            if not child.is_dir() or child.name.startswith((".", "__pycache__")):
                continue
            child_relative = f"{relative}/{child.name}"
            if (child / "__init__.py").is_file():
                roots.add(child_relative)
            else:
                walk(child, child_relative)

    walk(portion, "empiroar")
    return roots


def test_wheel_ownership_map_matches_packages_on_disk() -> None:
    """The declared wheel ownership must match the regular packages that exist.

    Without this check, a regular package missing from the ownership map is
    caught only by the CI wheel gate ("ships unknown subtree empiroar/utils/..."),
    after a full wheel build. This test turns that drift into a fast local
    failure: add or remove a regular package and it
    names the exact ``WHEEL_OWNERSHIP`` entry to update in
    ``empiroar.dev.verify_wheel_layout``.
    """
    assert set(_WHEEL_PREFIX_TO_PORTION) == set(WHEEL_OWNERSHIP), (
        "this test's prefix->portion table must cover exactly the distributions "
        "in WHEEL_OWNERSHIP"
    )
    mismatches: list[str] = []
    for prefix, portion in sorted(_WHEEL_PREFIX_TO_PORTION.items()):
        on_disk = _regular_package_roots(portion)
        declared = set(WHEEL_OWNERSHIP[prefix].owned_roots)
        for root in sorted(on_disk - declared):
            mismatches.append(
                f"{prefix}: {root} exists on disk but is not declared as owned "
                f"(a wheel shipping it would be rejected as an unknown subtree)"
            )
        for root in sorted(declared - on_disk):
            mismatches.append(
                f"{prefix}: {root} is declared as owned but no such regular "
                f"package exists under {portion.relative_to(REPOSITORY_ROOT)}"
            )
    assert mismatches == [], (
        "WHEEL_OWNERSHIP in empiroar.dev.verify_wheel_layout has drifted from "
        "the packages on disk:\n" + "\n".join(mismatches)
    )


def test_every_wheel_prefix_resolves_to_its_ownership_entry() -> None:
    """``wheel_prefix`` must map a realistic wheel filename to its own entry.

    ``empiroar-`` is a prefix of no other key, but ``empiroar_viz-0.1...``
    must not fall back to it; a mis-resolved prefix would check a wheel against
    the wrong distribution's ownership.
    """
    resolved = {
        prefix: wheel_prefix(f"{prefix}0.1.0-py3-none-any.whl")
        for prefix in WHEEL_OWNERSHIP
    }
    wrong = {p: got for p, got in resolved.items() if got != p}
    assert wrong == {}, f"wheel prefixes resolved to the wrong entry: {wrong}"
