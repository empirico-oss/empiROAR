"""Pytest plugin: fail the session unless every ``empiroar`` import came from an install.

CI runs the source test files against installed wheels to test what ships. A source
directory on ``sys.path`` (an editable install, a stray ``pythonpath`` entry, a
``conftest.py`` path hack) would silently shadow the installed distributions, and the
suite would pass while testing the checkout instead of the artifact. This plugin checks
at the end of the session, after collection and every test has imported what it needs:

* every loaded ``empiroar`` / ``empiroar.*`` module file, and
* every portion of the ``empiroar`` namespace package (PEP 420, so it may span several
  directories)

lies either outside the checkout or inside this interpreter's site-packages (a uv
environment is usually ``<checkout>/.venv``, inside the checkout).

Load with ``-p pytest_installed_wheels`` and this directory on ``PYTHONPATH``. The
checkout root comes from ``EMPIROAR_CHECKOUT_ROOT`` (default: the pytest rootdir).
Standard library only at import time; the hooks run inside pytest.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pytest is only needed by the hooks, which pytest itself calls.
    import pytest

PACKAGE = "empiroar"
# pytest.ExitCode.TESTS_FAILED, spelled out so the pure helpers import without pytest
# (the CI scripts unit tests run on the runner's bare python3).
_EXIT_TESTS_FAILED = 1


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _module_locations(module: ModuleType) -> Iterable[str]:
    """File and package-path locations a module was loaded from."""
    module_file = getattr(module, "__file__", None)
    if module_file:
        yield module_file
    # Namespace packages have no __file__; their portions are in __path__. Regular
    # packages list their own directory, which the __file__ check already covers.
    yield from getattr(module, "__path__", None) or ()


def installed_roots() -> list[Path]:
    """This interpreter's install directories (site-packages, pure and platform).

    A uv project environment lives at ``<checkout>/.venv``, so installed files can sit
    *inside* the checkout; location within these roots is what makes them installed.
    """
    paths = sysconfig.get_paths()
    return sorted({Path(paths[key]).resolve() for key in ("purelib", "platlib")})


def find_source_imports(
    modules: Mapping[str, ModuleType | None],
    checkout_root: Path,
    installed: Iterable[Path],
) -> list[str]:
    """Return ``"<module>: <location>"`` for each empiroar import from the checkout.

    A location is a problem when it is inside ``checkout_root`` and outside every
    ``installed`` root.
    """
    root = checkout_root.resolve()
    installed_roots_ = [path.resolve() for path in installed]
    problems: list[str] = []
    for name, module in sorted(modules.items()):
        if module is None or not (name == PACKAGE or name.startswith(f"{PACKAGE}.")):
            continue
        problems.extend(
            f"{name}: {location}"
            for location in _module_locations(module)
            if _is_within(Path(location), root)
            and not any(_is_within(Path(location), base) for base in installed_roots_)
        )
    return problems


def _checkout_root(config: pytest.Config) -> Path:
    configured = os.environ.get("EMPIROAR_CHECKOUT_ROOT")
    return Path(configured) if configured else Path(config.rootpath)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:  # noqa: ARG001
    problems = find_source_imports(
        sys.modules, _checkout_root(session.config), installed_roots()
    )
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if not problems:
        if reporter is not None:
            loaded = sum(
                1 for n in sys.modules if n == PACKAGE or n.startswith(f"{PACKAGE}.")
            )
            reporter.write_line(
                f"pytest_installed_wheels: all {loaded} loaded {PACKAGE} modules "
                "come from installed distributions"
            )
        return
    if reporter is not None:
        reporter.write_line(
            f"pytest_installed_wheels: {len(problems)} {PACKAGE} import(s) resolved "
            "to the source checkout instead of the installed wheels:",
            red=True,
            bold=True,
        )
        for problem in problems:
            reporter.write_line(f"  {problem}", red=True)
    session.exitstatus = _EXIT_TESTS_FAILED
