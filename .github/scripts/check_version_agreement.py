"""Fail when the CLI version, the wheel version, and CITATION.cff disagree.

The wheels take their version from the git tag through ``sync-workspace-version``.
The same script writes ``.cargo/build-version.toml``, which is the version the
Rust CLI and every analysis embed. Source Checks compares that stamp with the
wheel pyproject on every commit. ``--citation`` is the release job: it checks
that ``CITATION.cff`` names the tagged release (``0.3.0-rc.1`` cites
``0.3.0rc1``). A caller that omits it does not check the citation.

Standard library only, so source-checks can run it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path

CARGO_VERSION_RE = re.compile(
    r"^(?P<base>\d+\.\d+\.\d+)"
    r"(?:-(?P<label>alpha|beta|rc)\.(?P<number>\d+))?"
    r"(?:-dev\.\d+\+[0-9a-fA-F]+)?$"
)
PEP440_PRE_LABEL = {"alpha": "a", "beta": "b", "rc": "rc"}


class AgreementError(Exception):
    """The three version surfaces do not name one release."""


def rust_build_version(stamp: Path) -> str:
    """``EMPIROAR_BUILD_VERSION`` from the generated Cargo env file."""
    text = stamp.read_text(encoding="utf-8")
    match = re.search(r'^EMPIROAR_BUILD_VERSION = "([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise AgreementError(f"{stamp}: EMPIROAR_BUILD_VERSION is missing")
    return match.group(1)


def citation_version(citation: Path) -> str:
    """The ``version`` field of a Citation File Format document."""
    match = re.search(r"^version:\s*(\S+)\s*$", citation.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise AgreementError(f"{citation}: version field is missing")
    return match.group(1).strip('"')


def wheel_version(pyproject: Path) -> str:
    """``[project].version`` from a maturin pyproject the sync step wrote."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise AgreementError(f"{pyproject}: [project].version is missing")
    return version


def release_base(cargo_version: str) -> str:
    """The release a Cargo-form build version cites.

    A final build cites its base. A pre-release cites that pre-release in
    the PEP 440 spelling ``CITATION.cff`` uses (``0.3.0-rc.1`` cites
    ``0.3.0rc1``), including a dev build off that tag.
    """
    match = CARGO_VERSION_RE.fullmatch(cargo_version)
    if match is None:
        raise AgreementError(
            f"{cargo_version!r} is not a release or a dev build version"
        )
    if match["label"] is None:
        return match["base"]
    return f"{match['base']}{PEP440_PRE_LABEL[match['label']]}{match['number']}"


def as_cargo(version: str) -> str:
    """The Cargo spelling of a version, whether it arrived as Cargo or PEP 440.

    ``sync-workspace-version`` writes the Cargo form into the maturin
    pyproject (maturin normalizes ``-dev.`` to ``.dev`` and ``-rc.`` to
    ``rc`` for the wheel) and the same form into the Rust stamp. An explicit
    ``--version`` is PEP 440, and the stamp converts it. Both spellings name
    one version here.
    """
    base, separator, local = version.partition("+")
    local_suffix = f"+{local}" if separator else ""
    release, dev_marker, distance = base.partition(".dev")
    if ".dev" not in base and "-dev." in base:
        release, _, distance = base.partition("-dev.")
        dev_marker = "-dev."
    dev_suffix = f"-dev.{distance}" if dev_marker else ""
    match = re.match(
        r"^(?P<base>\d+\.\d+\.\d+)(?:(?P<pep>a|b|rc)|-(?P<cargo>alpha|beta|rc)\.?)-?(?P<number>\d+)$",
        release,
    )
    if match is None:
        return f"{release}{dev_suffix}{local_suffix}"
    label = match["cargo"] or {"a": "alpha", "b": "beta", "rc": "rc"}[match["pep"]]
    return f"{match['base']}-{label}.{match['number']}{dev_suffix}{local_suffix}"


def check(stamp: Path, citation: Path | None, pyproject: Path) -> None:
    """Raise ``AgreementError`` naming the first surface that disagrees.

    ``citation`` is checked only when the caller passes it. The release job
    passes it, because that job knows the tag. Source Checks does not: a PR
    and a push to ``main`` are not on a tag, and the resolved base off a tag
    is the next planned patch.
    """
    cargo = rust_build_version(stamp)
    wheel = wheel_version(pyproject)
    problems = []
    if citation is not None:
        cited = citation_version(citation)
        expected_citation = release_base(as_cargo(cargo))
        if cited != expected_citation:
            problems.append(
                f"CITATION.cff version is {cited}, but the build cites {expected_citation}"
            )
    # The local segment is a commit hash. The two resolvers do not agree on
    # its case, so that segment compares case-insensitively.
    if as_cargo(wheel).lower() != as_cargo(cargo).lower():
        problems.append(
            f"wheel version is {wheel}, but the Rust build version is {cargo}"
        )
    if problems:
        raise AgreementError("\n".join(problems))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", type=Path, required=True)
    parser.add_argument(
        "--citation",
        type=Path,
        help="CITATION.cff. Omit off a tag; required when HEAD is a release tag.",
    )
    parser.add_argument("--pyproject", type=Path, required=True)
    args = parser.parse_args()
    try:
        check(args.stamp, args.citation, args.pyproject)
    except (AgreementError, OSError, tomllib.TOMLDecodeError) as error:
        for line in str(error).splitlines():
            print(f"::error::{line}")
        return 1
    print("CLI, wheel, and CITATION.cff name the same release")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
