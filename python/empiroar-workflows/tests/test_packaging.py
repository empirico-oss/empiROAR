"""Packaging guard for the empiroar-workflows distribution.

The distribution is a pure-Python workspace member built by ``just
py-dev-wheel`` / ``py-release-wheel``. Its version must be derived from the
same VCS state as every other pure-Python distribution (uv-dynamic-versioning's
hatch hook, ``pep440`` with ``bump=true``) and its ``empiroar`` requirement
must move with that version through the established ``{{ version }}``
template. A static ``version = "0.0.0"`` in this project's pyproject.toml is
the regression this suite guards: it labels every wheel
``empiroar_workflows-0.0.0-py3-none-any.whl`` and pins the ``empiroar``
requirement to a sibling release that was never published.

The config-level tests need no build. The wheel-level tests follow the
``test_pep420_layout.py`` convention: they inspect the wheels actually built
by the ``just py-dev-wheel`` recipe and skip locally when none exist.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
import tomlkit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DISTRIBUTION_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_TOML = DISTRIBUTION_ROOT / "pyproject.toml"

WHEELS_DIR = REPOSITORY_ROOT / "dist" / "empiroar"
STATIC_PLACEHOLDER = "0.0.0"
STATIC_PLACEHOLDER_REQUIRES_DIST = f"empiroar=={STATIC_PLACEHOLDER}"


def _pyproject_doc() -> Any:
    """Parse this distribution's pyproject.toml (tomlkit, as the dev tooling does)."""
    return tomlkit.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))


def test_pyproject_derives_the_version_from_vcs() -> None:
    """The static ``version = "0.0.0"`` placeholder must not come back.

    A static version is what re-labels the wheel 0.0.0. The version must come
    from uv-dynamic-versioning off git state instead, matching the
    repository-standard pure-Python pattern, with 0.0.0 only as the
    deliberate fallback for a non-git build.
    """
    doc = _pyproject_doc()
    build_system = doc.get("build-system") or {}
    assert "uv-dynamic-versioning" in build_system.get("requires", []), (
        "uv-dynamic-versioning must be a build requirement"
    )
    project = doc.get("project") or {}
    assert "version" not in project, (
        "a static [project].version reintroduces the 0.0.0 wheel this "
        "guard exists to catch"
    )
    assert "version" in project.get("dynamic", []), (
        '[project].dynamic must include "version"'
    )
    hatch = doc.get("tool", {}).get("hatch", {})
    assert hatch.get("version", {}).get("source") == "uv-dynamic-versioning", (
        "[tool.hatch.version].source must be uv-dynamic-versioning"
    )
    versioning = doc.get("tool", {}).get("uv-dynamic-versioning", {})
    assert versioning.get("vcs") == "git"
    assert versioning.get("style") == "pep440"
    assert versioning.get("bump") is True
    assert versioning.get("fallback-version") == STATIC_PLACEHOLDER, (
        "fallback-version must stay the same 0.0.0 sentinel every other "
        "pure-Python distribution declares"
    )


def test_pyproject_pins_empiroar_to_the_same_vcs_version() -> None:
    """The ``empiroar`` requirement moves with the version via ``{{ version }}``.

    This is the repository-standard Hook pattern for pure-Python distributions:
    every build derives the distribution version and its exact ``empiroar``
    pin from one VCS read, so the two wheels cut from one commit name each
    other. An absent or static pin would publish a wheel whose sibling
    requirement names a release that was never published (or drifts free).
    """
    doc = _pyproject_doc()
    hooks = (
        doc.get("tool", {})
        .get("hatch", {})
        .get("metadata", {})
        .get("hooks", {})
        .get("uv-dynamic-versioning", {})
    )
    dependencies = hooks.get("dependencies") or []
    pins = [
        str(requirement)
        for requirement in dependencies
        if str(requirement).partition("==")[0] == "empiroar"
        and str(requirement).partition("==")[2]
    ]
    assert pins == ["empiroar=={{ version }}"], (
        f"expected the empiroar requirement to be the {{ version }} "
        f"template pin; got: {pins}"
    )


def _built_wheels(pattern: str) -> list[Path]:
    """Wheels produced by ``just py-dev-wheel`` (or ``py-release-wheel``)."""
    if not WHEELS_DIR.is_dir():
        return []
    return sorted(WHEELS_DIR.glob(pattern))


def _built_workflows_wheels() -> list[Path]:
    return _built_wheels("empiroar_workflows-*.whl")


def _built_native_wheels() -> list[Path]:
    # "empiroar-" with the trailing dash matches only the native base
    # distribution, never empiroar_viz-/empiroar_testkit- and friends.
    return _built_wheels("empiroar-*.whl")


def _wheel_version(path: Path) -> str:
    """The version segment of one wheel filename.

    Wheel filenames are ``<name>-<version>-<py>-<abi>-<platform>.whl`` with the
    name normalized to underscores, so the second ``-``-separated segment is
    always the version (a PEP 440 version cannot contain ``-``).
    """
    return path.name.removesuffix(".whl").split("-")[1]


def _skip_unless_workflows_wheels_built() -> None:
    if _built_workflows_wheels():
        return
    pytest.skip(
        "no empiroar_workflows wheels in dist/empiroar/ — run "
        "`just py-dev-wheel` (this runs in CI after the wheel-build step)"
    )


def test_built_workflows_wheels_never_carry_the_static_placeholder() -> None:
    """A wheel labelled 0.0.0 means the metadata hook never ran.

    That is exactly what a static ``version = "0.0.0"`` produces, so a build
    of this distribution must never emit it: the placeholder equals the
    fallback version, which uv-dynamic-versioning only uses outside a git
    checkout.
    """
    _skip_unless_workflows_wheels_built()
    offenders = [
        wheel.name
        for wheel in _built_workflows_wheels()
        if _wheel_version(wheel) == STATIC_PLACEHOLDER
    ]
    assert offenders == [], (
        f"workflows wheels must never be labelled {STATIC_PLACEHOLDER}; "
        f"the VCS-derived version hook did not run for: {offenders}"
    )


def test_built_workflows_wheel_metadata_agrees_with_the_filename() -> None:
    """METADATA Version and the ``empiroar`` pin must carry the same VCS version.

    The wheel filename, the metadata version, and the emitted
    ``empiroar==<version>`` requirement all derive from one build's VCS read;
    a mismatch means part of the dynamic-versioning configuration was not
    applied. This is the artifact-level check for the {{ version }} template.
    """
    _skip_unless_workflows_wheels_built()
    for wheel in _built_workflows_wheels():
        filename_version = _wheel_version(wheel)
        with zipfile.ZipFile(wheel) as archive:
            metadata_name = next(
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            )
            metadata = archive.read(metadata_name).decode("utf-8")
        match = re.search(r"^Version: (.+)$", metadata, re.MULTILINE)
        assert match is not None, f"{wheel.name}: no Version header in METADATA"
        assert match.group(1) == filename_version, (
            f"{wheel.name}: METADATA Version {match.group(1)!r} disagrees with "
            f"the filename version {filename_version!r}"
        )
        requires_dist = [
            line
            for line in metadata.splitlines()
            if line.startswith("Requires-Dist: empiroar")
        ]
        assert any(
            line == f"Requires-Dist: empiroar=={filename_version}"
            for line in requires_dist
        ), (
            f"{wheel.name}: expected Requires-Dist empiroar=={filename_version}; "
            f"got: {requires_dist}"
        )
        assert not any(
            STATIC_PLACEHOLDER_REQUIRES_DIST in line for line in requires_dist
        ), f"{wheel.name}: requires-dist still names {STATIC_PLACEHOLDER}"


def test_built_workflows_and_empiroar_wheels_share_one_vcs_version() -> None:
    """Both wheels cut from one commit must carry the same version string.

    The pure-Python wheels derive ``0.1.2.dev1+<hash>`` from uv-dynamic-versioning
    while the native wheel arrives there via ``sync-workspace-version`` +
    maturin normalization; ``just py-dev-wheel`` builds all of them from one
    VCS state, so a mismatch means one side was not versioned dynamically.
    """
    workflows_wheels = _built_workflows_wheels()
    native_wheels = _built_native_wheels()
    if not workflows_wheels or not native_wheels:
        pytest.skip(
            "needs both empiroar_workflows-*.whl and empiroar-*.whl in "
            "dist/empiroar/ — run `just py-dev-wheel`"
        )
    workflows_versions = {_wheel_version(wheel) for wheel in workflows_wheels}
    native_versions = {_wheel_version(wheel) for wheel in native_wheels}
    assert len(workflows_versions) == 1, (
        f"every workflows wheel in one build must share one version; "
        f"got {workflows_versions}"
    )
    assert workflows_versions == native_versions, (
        "workflows and native wheels built from one commit must share the "
        f"same version; workflows={workflows_versions}, "
        f"empiroar={native_versions}"
    )
