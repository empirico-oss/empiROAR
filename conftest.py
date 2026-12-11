"""Repository-wide pytest configuration: platform markers.

A handful of tests only make sense on one build platform, because each platform
links a different BLAS/LAPACK backend (Apple Accelerate on macOS, static MKL on
Linux x86_64, static OpenBLAS on Linux aarch64) and the tests drive that backend
directly. Those tests carry one of the markers below, which does two jobs with a
single source of truth:

* it *labels* the test, so CI can select exactly the platform-specific tests with
  ``-m macos`` / ``-m linux_aarch64`` / ``-m linux_x86_64``; and
* it *gates* the test, so a run on any other platform reports it as skipped, with
  no per-test ``skipif`` to keep in step with the label.

Mark a test that is meaningful on more than one platform with each of them; it runs
when the current platform is any one of the listed platforms. A test with none of
these markers runs everywhere.

The Linux x86_64 tests already run in the full-suite wheel job, because that job
runs on x86_64. The ``-m`` selection exists for the other platforms, whose wheels
that job cannot test.

Set ``EMPIROAR_TEST_PLATFORM`` to one of the marker names to override the detected
platform. It exists so the gating itself can be tested from any host
(``python/empiroar-dev/tests/test_platform_markers.py``); do not set it elsewhere.
"""

from __future__ import annotations

import os
import platform
import sys

import pytest

# Marker name -> what it means. Registered here instead of in pyproject.toml so the
# description sits next to the gating it describes; pytest merges both sources.
PLATFORM_MARKERS = {
    "linux_x86_64": "runs only on Linux x86_64 (static MKL)",
    "linux_aarch64": "runs only on Linux aarch64 (static OpenBLAS)",
    "macos": "runs only on macOS (Apple Accelerate)",
}


def current_platform() -> str | None:
    """Name the current platform with the marker that selects it.

    Returns:
        One of the ``PLATFORM_MARKERS`` names, or ``None`` on a platform no marker
        names (the platform-marked tests are then all skipped).
    """
    override = os.environ.get("EMPIROAR_TEST_PLATFORM")
    if override:
        return override
    if sys.platform == "darwin":
        return "macos"
    machine = platform.machine()
    if sys.platform == "linux" and machine in ("x86_64", "AMD64"):
        return "linux_x86_64"
    if sys.platform == "linux" and machine in ("aarch64", "arm64"):
        return "linux_aarch64"
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Register the platform markers (so ``--strict-markers`` accepts them)."""
    for name, description in PLATFORM_MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip each platform-marked test on a platform it is not marked for."""
    here = current_platform()
    for item in items:
        wanted = [name for name in PLATFORM_MARKERS if item.get_closest_marker(name)]
        if wanted and here not in wanted:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"platform-specific test for {', '.join(wanted)}; "
                    f"this platform is {here or 'unsupported'}"
                )
            )
