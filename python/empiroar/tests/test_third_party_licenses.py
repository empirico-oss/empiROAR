"""THIRD_PARTY_LICENSES.md and its inputs stay wired to the artifacts and each other."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import tomllib
from types import ModuleType

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_LICENSES = _REPO_ROOT / "THIRD_PARTY_LICENSES.md"
_RENDERER = _REPO_ROOT / ".github" / "scripts" / "third_party_licenses.py"
_WHEEL_CRATES = {
    "pyo3-empiroar": ["LICENSE", "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.md"],
    "pyo3-empiroar-simulation": ["LICENSE", "THIRD_PARTY_LICENSES.md"],
}


def _load_toml(path: pathlib.Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _renderer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("third_party_licenses", _RENDERER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("crate", sorted(_WHEEL_CRATES))
def test_wheel_licenses_is_a_relative_symlink_to_the_root_file(crate: str) -> None:
    link = _REPO_ROOT / "crates" / crate / "THIRD_PARTY_LICENSES.md"
    assert link.is_symlink()
    assert not os.path.isabs(os.readlink(link))
    assert link.resolve() == _LICENSES.resolve()


@pytest.mark.parametrize(("crate", "expected"), sorted(_WHEEL_CRATES.items()))
def test_wheel_declares_the_license_files(crate: str, expected: list[str]) -> None:
    pyproject = _load_toml(_REPO_ROOT / "crates" / crate / "pyproject.toml")
    assert pyproject["project"]["license-files"] == expected


def test_about_accepted_licenses_match_the_cargo_deny_allow_list() -> None:
    accepted = _load_toml(_REPO_ROOT / "about.toml")["accepted"]
    allowed = _load_toml(_REPO_ROOT / "deny.toml")["licenses"]["allow"]
    assert set(accepted) == set(allowed)


def test_openblas_shim_path_matches_the_cargo_patch() -> None:
    patch = _load_toml(_REPO_ROOT / "Cargo.toml")["patch"]["crates-io"]["openblas-src"]
    entries = [e for e in _renderer().STATIC_ENTRIES if e.crate == "openblas-src"]
    assert len(entries) == 1
    assert entries[0].location == "repo"
    shim_license = pathlib.PurePosixPath(patch["path"]) / "LICENSE.md"
    assert pathlib.PurePosixPath(entries[0].relative_path) == shim_license
    assert (_REPO_ROOT / entries[0].relative_path).is_file()


def test_override_files_exist_and_name_crates_in_the_lockfile() -> None:
    overrides = _load_toml(_REPO_ROOT / "licenses" / "overrides.toml")["override"]
    assert overrides
    locked = {p["name"] for p in _load_toml(_REPO_ROOT / "Cargo.lock")["package"]}
    for entry in overrides:
        for crate in entry["crates"]:
            assert crate in locked, f"{crate} is not in Cargo.lock"
        for relative in [*entry["files"].values(), *entry.get("also", {}).values()]:
            path = _REPO_ROOT / "licenses" / "overrides" / relative
            assert path.is_file() and not path.is_symlink(), relative
        assert set(entry.get("display", {})) <= set(entry["files"])


def test_action_installs_the_cargo_about_version_the_renderer_requires() -> None:
    action = (
        _REPO_ROOT / ".github" / "actions" / "license-check" / "action.yml"
    ).read_text(encoding="utf-8")
    match = re.search(r'cargo_about_version:.*?default: "([^"]+)"', action, re.DOTALL)
    assert match, "cargo_about_version input has no default"
    default = match.group(1)
    assert default == _renderer().CARGO_ABOUT_VERSION
    assert f"cargo-about {default}" in _LICENSES.read_text(encoding="utf-8")


def test_docker_image_copies_the_licenses_file() -> None:
    dockerfile = (_REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    assert "THIRD_PARTY_LICENSES.md" in dockerfile.rsplit("\nFROM ", 1)[1]
    ignored = (_REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "THIRD_PARTY_LICENSES.md" not in ignored
