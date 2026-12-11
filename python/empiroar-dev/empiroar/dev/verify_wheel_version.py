"""Publish gate: a wheel set must carry one real, consistent version.

Regression context: ``0.0.0`` is the committed placeholder for every maturin
``[project].version`` and the ``fallback-version`` of ``uv-dynamic-versioning``.
A build with no ``.git`` (Docker) and no explicit version silently produces
``0.0.0`` wheels, and nothing downstream distinguishes them from a release.
This module fails a wheel directory that

- lacks any of the canonical distributions (or has duplicates / extras);
- spans more than one version;
- carries the ``0.0.0`` placeholder;
- pins a workspace sibling (``Requires-Dist: empiroar==X``) at a version other
  than its own; or
- does not equal ``--expect`` when one is given.

Every violation is reported in one run so a failing publish shows the full picture.
"""

from __future__ import annotations

import argparse
import email.parser
import sys
import zipfile
from collections.abc import Iterable
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from empiroar.dev.relabel_wheel import (
    REQUIRED_DISTRIBUTIONS,
    RelabelWheelError,
    WheelInput,
    inspect_wheel,
    is_placeholder_version,
)


class WheelVersionError(Exception):
    """A wheel set is not publishable under a single real version."""


def _requirements(wheel: Path) -> list[Requirement]:
    """Parse the ``Requires-Dist`` entries of a wheel's METADATA."""
    with zipfile.ZipFile(wheel) as archive:
        metadata_name = next(
            name
            for name in archive.namelist()
            if name.endswith(".dist-info/METADATA") and name.count("/") == 1
        )
        message = email.parser.BytesParser().parsebytes(archive.read(metadata_name))
    requirements: list[Requirement] = []
    for raw in message.get_all("Requires-Dist") or []:
        try:
            requirements.append(Requirement(raw))
        except InvalidRequirement:
            continue
    return requirements


def _stale_pins(wheel: WheelInput) -> list[str]:
    """Exact pins on a workspace sibling that name a different version than the wheel."""
    siblings = {canonicalize_name(name) for name in REQUIRED_DISTRIBUTIONS}
    own = Version(wheel.version)
    problems: list[str] = []
    for requirement in _requirements(wheel.path):
        if canonicalize_name(requirement.name) not in siblings:
            continue
        for specifier in requirement.specifier:
            if specifier.operator == "==" and Version(specifier.version) != own:
                problems.append(
                    f"{wheel.path.name}: pins {requirement.name}=={specifier.version} "
                    f"but is itself {wheel.version}"
                )
    return problems


def _distribution_problems(wheels: list[WheelInput]) -> list[str]:
    names = [wheel.distribution.replace("_", "-") for wheel in wheels]
    missing = sorted(set(REQUIRED_DISTRIBUTIONS) - set(names))
    duplicates = sorted(name for name in set(names) if names.count(name) > 1)
    unexpected = sorted(set(names) - set(REQUIRED_DISTRIBUTIONS))
    problems: list[str] = []
    if missing:
        problems.append(f"missing distributions: {', '.join(missing)}")
    if duplicates:
        problems.append(f"duplicate distributions: {', '.join(duplicates)}")
    if unexpected:
        problems.append(f"unexpected distributions: {', '.join(unexpected)}")
    return problems


def _version_problems(wheels: list[WheelInput], expect: str | None) -> list[str]:
    versions = sorted({wheel.version for wheel in wheels})
    problems: list[str] = []
    if len(versions) > 1:
        problems.append(f"wheels must share one version; found {versions}")
    placeholders = [v for v in versions if is_placeholder_version(Version(v))]
    if placeholders:
        problems.append(
            f"version(s) {placeholders} are the 0.0.0 placeholder; the version "
            "sync did not run for this build"
        )
    if expect is not None:
        try:
            expected = Version(expect)
        except InvalidVersion as exc:
            msg = f"--expect {expect!r} is not a valid PEP 440 version"
            raise WheelVersionError(msg) from exc
        mismatched = [v for v in versions if Version(v) != expected]
        if mismatched:
            problems.append(f"version(s) {mismatched}, expected {str(expected)!r}")
    return problems


def verify_wheel_set(paths: Iterable[Path], expect: str | None = None) -> str:
    """Verify a wheel set and return the one version it carries.

    Args:
        paths: Every wheel intended for publication.
        expect: When given, the version all wheels must equal (compared after
            PEP 440 normalization).

    Returns:
        The shared version string.

    Raises:
        WheelVersionError: Listing every violation found.
    """
    paths = list(paths)
    if not paths:
        msg = "No wheels supplied to verify"
        raise WheelVersionError(msg)
    try:
        wheels = [inspect_wheel(path) for path in paths]
    except RelabelWheelError as exc:
        raise WheelVersionError(str(exc)) from exc

    problems = _distribution_problems(wheels) + _version_problems(wheels, expect)
    for wheel in wheels:
        problems.extend(_stale_pins(wheel))
    if problems:
        raise WheelVersionError("\n".join(problems))
    return wheels[0].version


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a directory of wheels is a complete set sharing one real "
            "(non-0.0.0) version before publication."
        ),
    )
    parser.add_argument(
        "wheel_dir", type=Path, help="Directory containing the *.whl files."
    )
    parser.add_argument(
        "--expect",
        metavar="VERSION",
        help="Require every wheel to carry exactly this version.",
    )
    args = parser.parse_args()

    try:
        version = verify_wheel_set(sorted(args.wheel_dir.glob("*.whl")), args.expect)
    except WheelVersionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    count = len(list(args.wheel_dir.glob("*.whl")))
    print(f"OK   {count} wheels at {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
