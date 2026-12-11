"""Guardrails for empiroar.dev.sync_workspace_version (Cargo semver, not PEP 440)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import tomlkit
from dunamai import Style, Vcs, Version
from packaging.version import Version as PackagingVersion

from empiroar.dev.sync_workspace_version import (
    MATURIN_PROJECT_DIRS,
    PINNED_SIBLINGS,
    PLACEHOLDER_VERSION,
    _cargo_dev_format,
    _emit_rust_build_version,
    _resolve_cargo_version,
    _update_pyproject_version,
    main,
    pep440_to_cargo,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Cargo accepts semver pre-release and build metadata, not PEP 440 .post / .dev segments.
_CARGO_SEMVER = re.compile(
    r"^\d+\.\d+\.\d+(-[0-9A-Za-z][-0-9A-Za-z.]*)?(\+[0-9A-Za-z][-0-9A-Za-z.]*)?$"
)

_PEP440_DEV_FIXTURES = (
    "0.0.0.post1.dev0+abc",
    "0.0.0.post1076.dev0+973687d",
    "0.1.0.post1.dev0+2d4addb",
)


@pytest.mark.parametrize("pep440_version", _PEP440_DEV_FIXTURES)
def test_pep440_dev_versions_are_not_cargo_semver(pep440_version: str) -> None:
    assert _CARGO_SEMVER.fullmatch(pep440_version) is None


@pytest.mark.parametrize(
    ("pep440", "cargo"),
    [
        ("0.2.4", "0.2.4"),
        ("0.2.4.dev253+db6400472", "0.2.4-dev.253+db6400472"),
        ("1.0.0.dev1+abc", "1.0.0-dev.1+abc"),
        ("0.3.0rc1", "0.3.0-rc.1"),
        ("0.3.0a2", "0.3.0-alpha.2"),
        ("0.3.0b1", "0.3.0-beta.1"),
        ("0.3.0rc2.dev4+abc", "0.3.0-rc.2-dev.4+abc"),
    ],
)
def test_pep440_to_cargo_is_what_maturin_normalizes_back(
    pep440: str, cargo: str
) -> None:
    assert pep440_to_cargo(pep440) == cargo
    assert str(PackagingVersion(cargo)) == pep440
    # The workflow script is a stdlib copy of this function. One table.
    script = _REPO_ROOT / ".github" / "scripts" / "pep440_to_cargo.py"
    rendered = subprocess.run(
        [sys.executable, str(script), pep440],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert rendered == cargo


def test_reset_removes_the_rust_build_version_stamp(tmp_path: Path) -> None:
    """A missing stamp is the manifest fallback, so reset deletes the file."""
    pyprojects = _fake_workspace(
        tmp_path, '[project]\nname = "empiroar"\nversion = "0.5.0"\n'
    )
    _emit_rust_build_version(tmp_path, "0.2.4.dev3+abc1234")
    with patch("sys.argv", ["sync-workspace-version", "--reset", str(tmp_path)]):
        assert main() == 0
    assert not (tmp_path / ".cargo" / "build-version.toml").exists()
    assert _read_versions(pyprojects) == [PLACEHOLDER_VERSION] * len(pyprojects)


def test_emit_rust_build_version_writes_the_cargo_env_file(tmp_path: Path) -> None:
    _emit_rust_build_version(tmp_path, "0.2.4.dev3+abc1234")
    stamp = (tmp_path / ".cargo" / "build-version.toml").read_text(encoding="utf-8")
    assert 'EMPIROAR_BUILD_VERSION = "0.2.4-dev.3+abc1234"' in stamp


def test_cargo_dev_format_on_tag_returns_bare_base() -> None:
    """On a final tag (distance==0) the bare base is returned."""
    v = Version(base="0.1.1", distance=0, commit="abc", dirty=False)
    assert _cargo_dev_format(v) == "0.1.1"


def test_cargo_dev_format_keeps_a_prerelease_stage() -> None:
    """A pre-release tag is not the final base, and the next RC keeps its number."""
    on_tag = Version(
        base="0.3.0", stage=("rc", 1), distance=0, commit="abc", dirty=False
    )
    assert _cargo_dev_format(on_tag) == "0.3.0-rc.1"
    off_tag = Version(
        base="0.3.0", stage=("rc", 2), distance=4, commit="abc", dirty=False
    )
    assert _cargo_dev_format(off_tag) == "0.3.0-rc.2-dev.4+abc"
    # dunamai stores the PEP 440 letter. Cargo and the Docker converter
    # spell those as alpha and beta, and the release citation gate only
    # accepts that spelling.
    alpha = Version(base="0.3.0", stage=("a", 1), distance=0, commit="abc", dirty=False)
    assert _cargo_dev_format(alpha) == "0.3.0-alpha.1"
    beta = Version(base="0.3.0", stage=("b", 2), distance=1, commit="abc", dirty=False)
    assert _cargo_dev_format(beta) == "0.3.0-beta.2-dev.1+abc"


@pytest.mark.parametrize(
    "base,distance,commit",
    [
        ("0.1.1", 1, "edb6609e"),
        ("0.1.1", 5, "abc1234"),
        ("2.0.0", 3, "deadbee"),
    ],
)
def test_cargo_dev_format_off_tag_uses_dev_pre_release(
    base: str,
    distance: int,
    commit: str,
) -> None:
    """Off tag, the pre-release segment is `-dev.<distance>` (Cargo semver).

    Cargo semver has no `.devN`; using `-dev.<distance>` as the pre-release
    identifier makes maturin render the wheel as `0.1.2.dev1+<hash>`,
    matching the pure-python wheels' `pep440(bump=True)` output.
    """
    v = Version(base=base, distance=distance, commit=commit, dirty=False)
    formatted = _cargo_dev_format(v)
    assert _CARGO_SEMVER.fullmatch(formatted)
    # Pre-release segment is `-dev.<distance>`; build metadata is `+<commit>`.
    assert f"-dev.{distance}+{commit}" in formatted
    assert ".post" not in formatted


@patch("empiroar.dev.sync_workspace_version.Version")
def test_resolve_cargo_version_passes_bump_and_format(mock_version_cls) -> None:
    """_resolve_cargo_version must serialize with bump=True and the dev format."""
    mock_version = mock_version_cls.from_vcs.return_value
    mock_version.serialize.return_value = "0.1.2-dev.1+edb6609e"
    version = _resolve_cargo_version(_REPO_ROOT / "crates" / "pyo3-empiroar")
    assert version == "0.1.2-dev.1+edb6609e"
    # serialize must be called with bump=True and our format callback.
    _, kwargs = mock_version.serialize.call_args
    assert kwargs.get("bump") is True
    assert kwargs.get("format") is _cargo_dev_format


def test_resolve_cargo_version_on_current_checkout() -> None:
    """Integration: dunamai semver for this repo must be writable to Cargo.toml."""
    version = _resolve_cargo_version(_REPO_ROOT / "crates" / "pyo3-empiroar")
    assert _CARGO_SEMVER.fullmatch(version)
    assert ".post" not in version


def test_cargo_version_matches_pep440_wheels_after_maturin_normalization() -> None:
    """The Cargo semver, after maturin's `-dev.` -> `.dev` normalization, must
    equal the pure-python wheels' `pep440(bump=True)` output so all five wheels
    share the same version string.
    """
    project_dir = _REPO_ROOT / "crates" / "pyo3-empiroar"
    cargo_version = _resolve_cargo_version(project_dir)
    pep440_version = Version.from_vcs(
        Vcs.Any,
        path=project_dir,
    ).serialize(style=Style.Pep440, bump=True)
    # maturin renders Cargo `0.1.2-dev.1+<hash>` as PEP 440 `0.1.2.dev1+<hash>`.
    maturin_normalized = cargo_version.replace("-dev.", ".dev", 1)
    assert maturin_normalized == pep440_version


# PEP 440: release segment, optional pre/post/dev, optional +local metadata.
_PEP440 = re.compile(
    r"^\d+(\.\d+)*"
    r"((a|b|rc)\d+)?"
    r"(\.post\d+)?"
    r"(\.dev\d+)?"
    r"(\+[0-9A-Za-z]+([.-][0-9A-Za-z]+)*)?$"
)


def test_update_pyproject_version_sets_static_version_and_drops_dynamic(
    tmp_path: Path,
) -> None:
    """maturin only ignores Cargo.toml's version once ``dynamic`` drops ``"version"``."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "empiroar"\ndynamic = ["version"]\n',
        encoding="utf-8",
    )
    _update_pyproject_version(pyproject, "0.1.2.dev1+edb6609e")
    doc = tomlkit.parse(pyproject.read_text(encoding="utf-8"))
    assert doc["project"]["version"] == "0.1.2.dev1+edb6609e"  # type: ignore[index]
    assert "version" not in doc["project"].get("dynamic", [])  # type: ignore[union-attr]


def test_update_pyproject_version_preserves_comments(tmp_path: Path) -> None:
    """tomlkit is used specifically to keep hand-written comments intact on re-sync."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '# a helpful comment\n[project]\nname = "empiroar"\nversion = "0.0.0"\n',
        encoding="utf-8",
    )
    _update_pyproject_version(pyproject, "0.1.2.dev1+edb6609e")
    assert "# a helpful comment" in pyproject.read_text(encoding="utf-8")


def _fake_workspace(root: Path, pyproject_body: str) -> list[Path]:
    """Build the minimum tree `_resolve_repo_root` accepts, plus every crate pyproject.

    One per `MATURIN_PROJECT_DIRS` rather than one for `pyo3-empiroar` alone: the
    tool walks all of them, and a fixture that built only the first would let a
    distribution be dropped from the sync without any test noticing.
    """
    (root / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
    pyprojects: list[Path] = []
    for relative in MATURIN_PROJECT_DIRS:
        crate_dir = root / relative
        crate_dir.mkdir(parents=True)
        pyproject = crate_dir / "pyproject.toml"
        pyproject.write_text(pyproject_body, encoding="utf-8")
        pyprojects.append(pyproject)
    return pyprojects


def test_main_reset_writes_placeholder_version(tmp_path: Path) -> None:
    """`--reset` returns the committed baseline so a dev version is never committed."""
    pyprojects = _fake_workspace(
        tmp_path,
        '[project]\nname = "empiroar"\nversion = "0.1.3-dev.26+010a2342"\n',
    )
    with patch("sys.argv", ["sync-workspace-version", "--reset", str(tmp_path)]):
        assert main() == 0
    for pyproject in pyprojects:
        doc = tomlkit.parse(pyproject.read_text(encoding="utf-8"))
        assert doc["project"]["version"] == PLACEHOLDER_VERSION  # type: ignore[index]


def test_main_reset_preserves_unrelated_uncommitted_edits(tmp_path: Path) -> None:
    """The reason this is a tomlkit rewrite and not `git checkout <file>`.

    `git checkout` is file-granular and would discard in-flight edits (a new
    dependency, a `[tool.maturin]` tweak) made before the build ran.
    """
    pyprojects = _fake_workspace(
        tmp_path,
        "# hand-written comment\n"
        '[project]\nname = "empiroar"\nversion = "0.1.3-dev.26+010a2342"\n'
        'dependencies = ["brand-new-dep>=1.0"]\n\n'
        '[tool.maturin]\nprofile = "release"\n',
    )
    with patch("sys.argv", ["sync-workspace-version", "--reset", str(tmp_path)]):
        assert main() == 0
    for pyproject in pyprojects:
        contents = pyproject.read_text(encoding="utf-8")
        assert "# hand-written comment" in contents
        assert "brand-new-dep>=1.0" in contents
        assert 'profile = "release"' in contents
        assert PLACEHOLDER_VERSION in contents


def test_main_reset_is_idempotent(tmp_path: Path) -> None:
    """Re-running the reset (e.g. two builds in a row) is a no-op, so the file
    stops showing up in `git status` rather than flip-flopping.
    """
    pyprojects = _fake_workspace(
        tmp_path,
        f'[project]\nname = "empiroar"\nversion = "{PLACEHOLDER_VERSION}"\n',
    )
    originals = [path.read_text(encoding="utf-8") for path in pyprojects]
    with patch("sys.argv", ["sync-workspace-version", "--reset", str(tmp_path)]):
        assert main() == 0
    for pyproject, original in zip(pyprojects, originals):
        assert pyproject.read_text(encoding="utf-8") == original


def test_an_exact_sibling_pin_moves_with_the_version(tmp_path: Path) -> None:
    """A maturin distribution that pins a sibling exactly must name the version
    being built. The two wheels are cut from one commit and published together, so
    a pin left at the committed placeholder names a release that does not exist.
    """
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "empiroar-simulation"\nversion = "0.0.0"\n'
        'dependencies = ["empiroar==0.0.0", "msprime>=1.3"]\n',
        encoding="utf-8",
    )
    _update_pyproject_version(pyproject, "0.1.2.dev1+edb6609e")
    doc = tomlkit.parse(pyproject.read_text(encoding="utf-8"))
    dependencies = list(doc["project"]["dependencies"])  # type: ignore[index]
    assert "empiroar==0.1.2.dev1+edb6609e" in dependencies
    # A floor is a deliberate compatibility statement and must survive untouched.
    assert "msprime>=1.3" in dependencies


@pytest.mark.parametrize("relative", MATURIN_PROJECT_DIRS, ids=str)
def test_committed_crate_pyproject_version_is_the_placeholder(relative: Path) -> None:
    """The committed baseline must stay the placeholder.

    A real dev version here is stale the moment it lands (it embeds the *previous*
    commit's hash), leaks into `uv.lock`, and mislabels any wheel built outside
    the `just` recipes. `0.0.0` matches `fallback-version` so such a build is
    obviously wrong instead of plausibly wrong. The same argument applies to an
    exact sibling pin, which the sync moves in step with the version.
    """
    doc = tomlkit.parse(
        (_REPO_ROOT / relative / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert doc["project"]["version"] == PLACEHOLDER_VERSION  # type: ignore[index]
    for requirement in doc["project"].get("dependencies", []):  # type: ignore[union-attr]
        name, separator, pinned = str(requirement).partition("==")
        if separator and name in PINNED_SIBLINGS:
            assert pinned == PLACEHOLDER_VERSION


def test_update_pyproject_version_on_real_crate_file() -> None:
    """Integration: the real crate pyproject.toml round-trips through the updater."""
    pyproject = _REPO_ROOT / "crates" / "pyo3-empiroar" / "pyproject.toml"
    original = pyproject.read_text(encoding="utf-8")
    try:
        _update_pyproject_version(pyproject, "0.1.2.dev1+edb6609e")
        doc = tomlkit.parse(pyproject.read_text(encoding="utf-8"))
        assert doc["project"]["version"] == "0.1.2.dev1+edb6609e"  # type: ignore[index]
    finally:
        pyproject.write_text(original, encoding="utf-8")


_EXPLICIT_VERSION = "0.1.2.dev3+gabc1234"


def _read_versions(pyprojects: list[Path]) -> list[str]:
    return [
        str(tomlkit.parse(path.read_text(encoding="utf-8"))["project"]["version"])  # type: ignore[index]
        for path in pyprojects
    ]


def test_main_explicit_version_writes_it_without_consulting_vcs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Docker build has no .git; the explicit version must never reach dunamai."""
    pyprojects = _fake_workspace(
        tmp_path,
        f'[project]\nname = "empiroar"\nversion = "{PLACEHOLDER_VERSION}"\n',
    )
    with (
        patch(
            "empiroar.dev.sync_workspace_version._resolve_cargo_version",
            side_effect=AssertionError("VCS must not be consulted"),
        ),
        patch(
            "sys.argv",
            ["sync-workspace-version", "--version", _EXPLICIT_VERSION, str(tmp_path)],
        ),
    ):
        assert main() == 0
    assert _read_versions(pyprojects) == [_EXPLICIT_VERSION] * len(pyprojects)
    assert capsys.readouterr().out.strip() == _EXPLICIT_VERSION


def test_main_explicit_version_repins_sibling_and_drops_dynamic(
    tmp_path: Path,
) -> None:
    pyprojects = _fake_workspace(
        tmp_path,
        '[project]\nname = "empiroar-simulation"\ndynamic = ["version"]\n'
        'dependencies = ["empiroar==0.0.0", "msprime>=1.3"]\n',
    )
    with patch(
        "sys.argv",
        ["sync-workspace-version", "--version", _EXPLICIT_VERSION, str(tmp_path)],
    ):
        assert main() == 0
    for pyproject in pyprojects:
        project = tomlkit.parse(pyproject.read_text(encoding="utf-8"))["project"]
        assert project["version"] == _EXPLICIT_VERSION  # type: ignore[index]
        assert "version" not in project.get("dynamic", [])  # type: ignore[union-attr]
        assert list(project["dependencies"]) == [  # type: ignore[index]
            f"empiroar=={_EXPLICIT_VERSION}",
            "msprime>=1.3",
        ]


def test_main_without_version_flag_still_resolves_from_vcs(tmp_path: Path) -> None:
    pyprojects = _fake_workspace(
        tmp_path,
        f'[project]\nname = "empiroar"\nversion = "{PLACEHOLDER_VERSION}"\n',
    )
    with (
        patch(
            "empiroar.dev.sync_workspace_version._resolve_cargo_version",
            return_value="0.9.9-dev.1+deadbee",
        ) as resolve,
        patch("sys.argv", ["sync-workspace-version", str(tmp_path)]),
    ):
        assert main() == 0
    resolve.assert_called_once()
    assert _read_versions(pyprojects) == ["0.9.9-dev.1+deadbee"] * len(pyprojects)


def test_main_version_and_reset_are_mutually_exclusive(tmp_path: Path) -> None:
    pyprojects = _fake_workspace(
        tmp_path, '[project]\nname = "empiroar"\nversion = "0.5.0"\n'
    )
    with patch(
        "sys.argv",
        [
            "sync-workspace-version",
            "--reset",
            "--version",
            _EXPLICIT_VERSION,
            str(tmp_path),
        ],
    ):
        with pytest.raises(SystemExit) as exit_info:
            main()
    assert exit_info.value.code == 2
    assert _read_versions(pyprojects) == ["0.5.0"] * len(pyprojects)


@pytest.mark.parametrize(
    "bad_version",
    [
        "not-a-version",
        "",
        "v1.2.3.dev1",
        "0.1.2-dev.3+gabc1234",
        PLACEHOLDER_VERSION,
    ],
)
def test_main_rejects_invalid_or_placeholder_explicit_version(
    tmp_path: Path, bad_version: str
) -> None:
    """Non-PEP 440 / non-normalized strings would yield wheels whose filename and
    pin disagree; the placeholder would defeat the point of passing a version.
    """
    pyprojects = _fake_workspace(
        tmp_path, '[project]\nname = "empiroar"\nversion = "0.5.0"\n'
    )
    with patch(
        "sys.argv",
        ["sync-workspace-version", "--version", bad_version, str(tmp_path)],
    ):
        with pytest.raises(SystemExit) as exit_info:
            main()
    assert exit_info.value.code == 2
    assert _read_versions(pyprojects) == ["0.5.0"] * len(pyprojects)
