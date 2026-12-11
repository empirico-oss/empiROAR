#!/usr/bin/env python3
"""Sync the workspace version by deriving a semantic version from git state."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import cast

import tomlkit
import tomlkit.items
from dunamai import Vcs, Version
from packaging.version import InvalidVersion
from packaging.version import Version as PackagingVersion

# The committed baseline for `[project].version` in every maturin pyproject.toml.
# Deliberately matches `fallback-version` in `[tool.uv-dynamic-versioning]`: any wheel
# labelled 0.0.0 means the sync step did not run, which is a build-configuration bug
# rather than a publishable artifact. `--reset` restores this after every build so the
# per-commit dev version never gets committed.
PLACEHOLDER_VERSION = "0.0.0"

# Every maturin-built distribution, relative to the workspace root. The pure-Python
# packages are absent on purpose: `uv-dynamic-versioning`'s hatch hook derives their
# version and their `empiroar=={{ version }}` pin from the same VCS state, which
# maturin has no equivalent of — which is exactly why these need rewriting by hand.
MATURIN_PROJECT_DIRS = (
    Path("crates") / "pyo3-empiroar",
    Path("crates") / "pyo3-empiroar-simulation",
)

# Distributions in `MATURIN_PROJECT_DIRS` whose `[project].dependencies` pin a
# workspace sibling exactly. The pin has to move with the version or a released
# wheel names a sibling that was never published.
PINNED_SIBLINGS = ("empiroar",)


def _resolve_repo_root(root: Path) -> Path:
    """Validate that ``root`` is the workspace root (owns Cargo.toml and crates/)."""
    root = root.resolve()
    if (root / "Cargo.toml").is_file() and (root / "crates").is_dir():
        return root
    msg = f"{root} is not a workspace root (expected Cargo.toml with crates/ dir)"
    raise RuntimeError(msg)


_PEP440_PRE = re.compile(r"^(?P<base>\d+\.\d+\.\d+)(?P<label>a|b|rc)(?P<number>\d+)$")
_CARGO_PRE_LABEL = {"a": "alpha", "b": "beta", "rc": "rc"}


def _stage_prefix(version: Version) -> str:
    """The Cargo pre-release segment dunamai already bumped, or ``""``.

    The constructor takes ``stage=("rc", 1)`` and stores the label and the
    revision separately. ``serialize(bump=True)`` hands the callback the next
    pre-release, so an ``rc`` tag is revision ``1`` and four commits later is
    revision ``2``. Dropping the stage would stamp ``0.3.0`` for a
    ``v0.3.0rc1`` tag.
    """
    if not version.stage:
        return ""
    # dunamai's label is the PEP 440 letter (`a`, `b`, `rc`). Cargo and the
    # Docker converter spell the first two as `alpha` and `beta`.
    label = _CARGO_PRE_LABEL.get("".join(version.stage), "".join(version.stage))
    if version.revision is None:
        msg = f"pre-release {label!r} has no revision"
        raise RuntimeError(msg)
    return f"-{label}.{version.revision}"


def _cargo_dev_format(version: Version) -> str:
    """Render a VCS version as Cargo semver that maturin maps to PEP 440.

    The pure-python wheels use ``uv-dynamic-versioning`` with
    ``style = "pep440", bump = true``. Maturin takes the pyo3 wheel version
    from ``[project].version`` and rewrites a Cargo ``-dev.`` separator to
    PEP 440 ``.dev``. A final tag is the bare base. A pre-release tag keeps
    its stage (``0.3.0-rc.1``). Off a tag the distance is a ``-dev.N``
    segment after that stage, with the commit as build metadata.
    """
    prefix = f"{version.base}{_stage_prefix(version)}"
    if version.distance == 0:
        return prefix
    return f"{prefix}-dev.{version.distance}+{version.commit}"


def pep440_to_cargo(version: str) -> str:
    """Render a normalized PEP 440 version as the Cargo semver maturin accepts.

    ``0.1.2.dev3+gabc1234`` becomes ``0.1.2-dev.3+gabc1234``. A pre-release
    keeps its stage: ``0.3.0rc1`` becomes ``0.3.0-rc.1``, and
    ``0.3.0rc2.dev4+abc`` becomes ``0.3.0-rc.2-dev.4+abc``. A bare release is
    unchanged. This is the inverse of the rewrite maturin applies to the
    wheel filename, so a Rust binary stamped with the result reports the same
    version the wheel's METADATA carries.
    """
    base, separator, local = version.partition("+")
    local_suffix = f"+{local}" if separator else ""
    release, dev_marker, distance = base.partition(".dev")
    if dev_marker and not distance.isdigit():
        msg = f"{version!r} has a non-numeric dev segment; expected N in .devN"
        raise RuntimeError(msg)
    dev_suffix = f"-dev.{distance}" if dev_marker else ""
    match = _PEP440_PRE.match(release)
    if match is None:
        return f"{release}{dev_suffix}{local_suffix}"
    label = _CARGO_PRE_LABEL[match["label"]]
    return f"{match['base']}-{label}.{match['number']}{dev_suffix}{local_suffix}"


def _resolve_cargo_version(project_dir: Path) -> str:
    """Resolve a Cargo-compatible semver from the same VCS state as Python packages.

    Uses a custom ``format`` callback (``_cargo_dev_format``) so that the value
    written to pyproject.toml's``[project].version`` both satisfies Cargo's semver
    grammar and — after maturin's semver-to-PEP-440 normalization — matches the
    version string the pure-python wheels emit via ``uv-dynamic-versioning``
    (``pep440, bump=true``). ``bump=True`` increments the patch so a post-tag
    build reports the next planned release (``0.1.2-dev.1+<hash>``) rather than a
    post-release on the prior tag (``0.1.1-post.1+<hash>``).
    """
    version = Version.from_vcs(Vcs.Any, path=project_dir).serialize(
        format=_cargo_dev_format,
        bump=True,
    )
    if not version:
        msg = "dunamai returned an empty version"
        raise RuntimeError(msg)

    return version


def _update_pyproject_version(pyproject_toml: Path, version: str) -> None:
    """Set a static ``[project].version`` in ``pyproject_toml``, dropping it from ``dynamic``.

    maturin uses a static ``[project].version`` verbatim for the wheel's
    filename/metadata and ignores ``Cargo.toml``'s version entirely once
    ``"version"`` is absent from ``project.dynamic`` — this is the seam that
    lets the dev version land here instead of in ``Cargo.toml``.
    """
    doc = tomlkit.parse(pyproject_toml.read_text(encoding="utf-8"))
    project = cast(tomlkit.items.Table, doc["project"])
    dynamic = project.get("dynamic")
    if dynamic is not None and "version" in dynamic:
        dynamic.remove("version")
    project["version"] = version
    _repin_siblings(project, version)
    pyproject_toml.write_text(tomlkit.dumps(doc), encoding="utf-8")


def _repin_siblings(project: tomlkit.items.Table, version: str) -> None:
    """Move any ``<sibling>==<version>`` requirement onto ``version``.

    A maturin distribution that depends on another workspace distribution must
    name the version being built, not the one committed: the two wheels are cut
    from one commit and published together, so a stale pin names a release that
    does not exist. Only exact pins are rewritten -- a floor or a range is a
    deliberate statement about compatibility and is left alone.
    """
    dependencies = project.get("dependencies")
    if dependencies is None:
        return
    for index, requirement in enumerate(dependencies):
        name, separator, _ = str(requirement).partition("==")
        if separator and name in PINNED_SIBLINGS:
            dependencies[index] = f"{name}=={version}"


def _explicit_version(raw: str) -> str:
    """Argparse type for ``--version``: a normalized PEP 440 version, not the placeholder.

    The value lands verbatim in ``[project].version`` and in the sibling exact pin,
    while the wheel filename and METADATA carry the *normalized* form. Accepting a
    string that normalizes differently (``0.1.2-dev.3`` vs ``0.1.2.dev3``) would let
    the pin name a version that no built wheel carries. The placeholder is refused
    because passing it explicitly could only reproduce the unsynced-build bug it
    exists to flag.
    """
    try:
        normalized = str(PackagingVersion(raw))
    except InvalidVersion as exc:
        msg = f"{raw!r} is not a valid PEP 440 version"
        raise argparse.ArgumentTypeError(msg) from exc
    if normalized != raw:
        msg = f"{raw!r} is not normalized PEP 440; use {normalized!r}"
        raise argparse.ArgumentTypeError(msg)
    if raw == PLACEHOLDER_VERSION:
        msg = f"{raw!r} is the unsynced-build placeholder, not a buildable version"
        raise argparse.ArgumentTypeError(msg)
    return raw


def _emit_rust_build_version(root: Path, version: str | None) -> None:
    """Write the stamp ``empiroar-runtime``'s build script reads.

    The script reads ``EMPIROAR_BUILD_VERSION`` from the environment first,
    then from this file, then falls back to the manifest. The file is
    gitignored: it records the checkout that produced the build, and
    committing it would freeze a stale hash the way ``Cargo.toml`` did. A
    missing file is the same fallback, so a fresh checkout still compiles.

    ``version`` of ``None`` removes a stamp this step wrote earlier. Reset
    must not leave the previous checkout's version behind for the next
    ``cargo build``.
    """
    destination = root / ".cargo" / "build-version.toml"
    if version is None:
        destination.unlink(missing_ok=True)
        return
    destination.parent.mkdir(exist_ok=True)
    rendered = pep440_to_cargo(version)
    destination.write_text(
        "# Generated by sync-workspace-version. Do not edit or commit.\n"
        "# empiroar-runtime's build script reads this assignment.\n"
        f'EMPIROAR_BUILD_VERSION = "{rendered}"\n',
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync the pyo3 wheel version from VCS (or reset it to the placeholder).",
    )
    parser.add_argument(
        "repo_root",
        type=Path,
        help="Path to the workspace root (directory owning Cargo.toml and crates/).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--version",
        type=_explicit_version,
        metavar="VERSION",
        help=(
            "Write this normalized PEP 440 version (e.g. 0.1.2.dev3+gabc1234) "
            "instead of deriving one from git. For builds without VCS history, "
            "such as Docker, where one resolved version is passed in."
        ),
    )
    mode.add_argument(
        "--reset",
        action="store_true",
        help=(
            f"Restore the committed placeholder ({PLACEHOLDER_VERSION}) instead of "
            "deriving a version. Run after a build so the per-commit dev version is "
            "not left in the working tree."
        ),
    )
    args = parser.parse_args()

    root = _resolve_repo_root(args.repo_root)
    project_dirs = [root / relative for relative in MATURIN_PROJECT_DIRS]

    if args.reset:
        # Only the `version` key and exact sibling pins are rewritten (tomlkit
        # round-trip), so unrelated in-flight edits to these files survive —
        # unlike a `git checkout` of them. The generated Rust stamp is removed
        # with them: a leftover file would stamp the next `cargo` invocation
        # with the previous checkout's version.
        for project_dir in project_dirs:
            _update_pyproject_version(
                project_dir / "pyproject.toml", PLACEHOLDER_VERSION
            )
        _emit_rust_build_version(root, None)
        print(PLACEHOLDER_VERSION)
        return 0

    # One version for every maturin distribution, resolved once: they are built and
    # published together, and resolving per directory would let two wheels from the
    # same commit disagree if a tag landed mid-build. The same string, in Cargo
    # form, is what the Rust build embeds.
    version = args.version or _resolve_cargo_version(project_dirs[0])
    for project_dir in project_dirs:
        _update_pyproject_version(project_dir / "pyproject.toml", version)
    _emit_rust_build_version(root, version)
    print(version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
