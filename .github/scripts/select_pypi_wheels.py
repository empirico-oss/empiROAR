"""Select and verify the wheels that release-pypi.yml uploads to PyPI.

The wheel build (build-wheels) produces every workspace distribution, but
only an allowlisted subset is published. This script copies that subset out of
the merged per-architecture artifacts and refuses to continue when the set
cannot be published correctly. A version uploaded to PyPI can never be reused,
so each gate below catches a mistake that would otherwise be permanent:

1. Off-tag builds carry PEP 440 local metadata (``+<commit>``), which no index
   accepts. A shallow checkout makes dunamai fall back to ``0.0.1.dev*``.
2. The built version must equal the release tag (``v<version>``), so the tag
   stays the single source of truth for the release number.
3. Every selected wheel must share one version, and pins on allowlisted
   siblings (empiroar-workflows pins ``empiroar==<version>``) must match it.
4. A native package must have a wheel for every required platform (OS and
   architecture together, e.g. ``linux-aarch64`` or ``macos-arm64``), so a
   missing matrix leg fails here instead of publishing a partial release. A
   wheel for one platform never satisfies another: ``macosx_*_arm64`` is not
   ``linux-aarch64``. A native wheel for a platform that is not required is
   rejected too, because a stray wheel would otherwise be published for good.
5. ``Private :: Do Not Upload`` is still set on internal-only packages. PyPI
   rejects it at upload time; failing here names the package to fix first.
6. The Rust build version must equal the release. ``empiroar --version`` and
   the ``package_version`` recorded in result metadata read
   ``EMPIROAR_BUILD_VERSION``, which the release build resolves from the same
   git tag as the wheels. The check reads that resolved value (Cargo form,
   ``0.3.0-rc.1``) and accepts it when it names the release. A ``v0.3.0rc1``
   build must embed ``0.3.0-rc.1``, and the final base does not satisfy that RC.
7. Wheel METADATA must carry ``License-Expression``, a non-empty ``Summary`` and
   at least one ``Project-URL``. PyPI accepts a wheel without them, and a
   published file can never be amended, so a package that lost its license or
   description would stay that way for the release.

Standard library only, so CI can unit-test it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path

DO_NOT_UPLOAD = "Private :: Do Not Upload"
# A pin on a sibling in Requires-Dist, e.g. "empiroar==0.3.0" or "empiroar ==0.3.0".
PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9._-]+)\s*==\s*(?P<version>[^\s;,]+)\s*(?:;.*)?$"
)


# Cargo semver for a release or pre-release: 0.3.0, 0.3.0-rc.1, 0.3.0-alpha1, ...
CARGO_VERSION_RE = re.compile(
    r"^(?P<base>\d+\.\d+\.\d+)(?:-(?P<label>alpha|a|beta|b|rc)\.?(?P<number>\d+))?$"
)
PEP440_PRE_LABEL = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "rc": "rc"}

# Wheel platform tag -> "<os>-<arch>" key, the unit release-pypi.yml requires.
# Unqualified ``linux_*``, PEP 600 ``manylinux_X_Y`` and the legacy
# ``manylinux2014`` spellings are all Linux.
# macOS tags are ``macosx_<major>_<minor>_<arch>``; ``universal2`` and any other
# arch deliberately map to no required platform.
LINUX_TAG_RE = re.compile(
    r"^(?:many|musl)?linux(?:_\d+_\d+|\d+)?_(?P<arch>x86_64|aarch64)$"
)
MACOS_TAG_RE = re.compile(r"^macosx_\d+_\d+_(?P<arch>arm64|x86_64)$")


class SelectionError(Exception):
    """The selected wheel set must not be published."""


def normalize(name: str) -> str:
    """PEP 503 name normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Wheel:
    path: Path
    name: str
    version: str
    platform: str

    @property
    def is_pure(self) -> bool:
        return self.platform == "any"

    @property
    def platforms(self) -> set[str]:
        """Every ``<os>-<arch>`` this wheel installs on, from its platform tag.

        A platform component may be a ``.``-separated compressed tag set
        (``manylinux_2_17_x86_64.manylinux2014_x86_64``). Tags that are neither
        Linux nor macOS on a known architecture contribute nothing, so such a
        wheel satisfies no requirement.
        """
        found: set[str] = set()
        for tag in self.platform.split("."):
            if match := LINUX_TAG_RE.match(tag):
                found.add(f"linux-{match['arch']}")
            elif match := MACOS_TAG_RE.match(tag):
                found.add(f"macos-{match['arch']}")
        return found

    @classmethod
    def from_path(cls, path: Path) -> Wheel:
        parts = path.name[: -len(".whl")].split("-")
        # name-version(-build)?-python-abi-platform
        if len(parts) not in (5, 6):
            raise SelectionError(f"{path.name}: not a valid wheel filename")
        return cls(
            path=path, name=normalize(parts[0]), version=parts[1], platform=parts[-1]
        )

    def metadata(self) -> dict[str, list[str]]:
        with zipfile.ZipFile(self.path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise SelectionError(
                    f"{self.path.name}: expected one METADATA file, found {len(names)}"
                )
            message = Parser().parsestr(archive.read(names[0]).decode("utf-8"))
        return {
            "Classifier": message.get_all("Classifier") or [],
            "License-Expression": message.get_all("License-Expression") or [],
            "Summary": message.get_all("Summary") or [],
            "Project-URL": message.get_all("Project-URL") or [],
            "Requires-Dist": message.get_all("Requires-Dist") or [],
        }


def expected_version(tag: str) -> str:
    if not tag.startswith("v") or len(tag) < 2:
        raise SelectionError(f"release tag {tag!r} must be v<version>, e.g. v0.3.0")
    return tag[1:]


def rust_build_version(stamp: Path) -> str:
    """The Cargo-form version ``sync-workspace-version`` stamped for the build.

    ``.cargo/build-version.toml`` is the assignment the runtime build script
    reads as ``EMPIROAR_BUILD_VERSION``. Reading it here is what makes the
    release gate check the version the binary embeds, rather than the
    workspace manifest, which the binary does not read.
    """
    try:
        text = stamp.read_text(encoding="utf-8")
    except OSError as error:
        raise SelectionError(
            f"{stamp}: cannot read the Rust build version ({error})"
        ) from error
    match = re.search(r'^EMPIROAR_BUILD_VERSION = "([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise SelectionError(
            f"{stamp}: EMPIROAR_BUILD_VERSION is missing; "
            "run sync-workspace-version before selecting wheels"
        )
    return match.group(1)


def cargo_to_pep440(version: str) -> str:
    """Spell a Cargo release version the way the wheels do (``0.3.0-rc.1`` -> ``0.3.0rc1``)."""
    match = CARGO_VERSION_RE.match(version)
    if not match:
        raise SelectionError(
            f"Cargo.toml version {version!r} is not a release version; "
            "use X.Y.Z or a pre-release such as X.Y.Z-rc.N"
        )
    if not match["label"]:
        return match["base"]
    return f"{match['base']}{PEP440_PRE_LABEL[match['label']]}{match['number']}"


def cargo_accepts(cargo_version: str, release: str) -> bool:
    """Whether the stamped version is the release being published.

    The stamp is the version the binary embeds. A ``v0.3.0rc1`` wheel must
    embed ``0.3.0-rc.1``, not the final base: the base would make that RC's
    results indistinguishable from the final release.
    """
    return cargo_to_pep440(cargo_version) == release


def select(
    source: Path,
    packages: list[str],
    required_platforms: list[str],
    release_tag: str = "",
    rust_version_stamp: Path | None = None,
) -> list[Wheel]:
    wanted = {normalize(p) for p in packages}
    if not wanted:
        raise SelectionError("no packages to publish")
    if not required_platforms:
        # Without this, every native wheel fails the "not a required platform"
        # check below with an empty list in the message, which hides the cause.
        raise SelectionError(
            "no required platforms given; pass --require-platform "
            "(linux-x86_64, linux-aarch64 or macos-arm64) for each build leg"
        )

    by_filename: dict[str, Wheel] = {}
    for path in sorted(source.rglob("*.whl")):
        wheel = Wheel.from_path(path)
        if wheel.name in wanted:
            # The x86 and arm64 legs can ship byte-identical pure wheels under the
            # same filename; one copy is enough.
            by_filename.setdefault(path.name, wheel)
    selected = list(by_filename.values())

    problems: list[str] = []
    found = {w.name for w in selected}
    for name in sorted(wanted - found):
        problems.append(f"{name}: no wheel found under {source}")

    versions = {w.version for w in selected}
    if len(versions) > 1:
        problems.append(f"selected wheels disagree on version: {sorted(versions)}")
    for version in sorted(versions):
        if "+" in version:
            problems.append(
                f"version {version} carries local metadata, which PyPI rejects; "
                "build from a release tag with full git history"
            )
    if release_tag and len(versions) == 1:
        try:
            tag_version = expected_version(release_tag)
        except SelectionError as error:
            problems.append(str(error))
        else:
            (version,) = versions
            if version != tag_version:
                problems.append(
                    f"built version {version} does not match release tag {release_tag}; "
                    "a shallow or tagless checkout falls back to a dev version"
                )

    if rust_version_stamp is not None and len(versions) == 1:
        (version,) = versions
        try:
            cargo_version = rust_build_version(rust_version_stamp)
            matches = cargo_accepts(cargo_version, version)
        except SelectionError as error:
            problems.append(str(error))
        else:
            if not matches:
                problems.append(
                    f"Rust build version is {cargo_version}, but the release is "
                    f"{version} (the build version must be {version}). "
                    "empiroar --version and result metadata read "
                    "EMPIROAR_BUILD_VERSION, which sync-workspace-version resolves "
                    "from the same git tag as the wheels"
                )

    for name in sorted(found):
        wheels = [w for w in selected if w.name == name]
        if any(w.is_pure for w in wheels):
            continue
        for platform in required_platforms:
            if not any(platform in w.platforms for w in wheels):
                problems.append(
                    f"{name}: no {platform} wheel; a build matrix leg is missing"
                )
        for wheel in wheels:
            if not wheel.platforms & set(required_platforms):
                problems.append(
                    f"{wheel.path.name}: platform {wheel.platform} is not one of the "
                    f"required platforms ({', '.join(required_platforms)})"
                )

    for wheel in selected:
        metadata = wheel.metadata()
        if DO_NOT_UPLOAD in metadata["Classifier"]:
            problems.append(
                f"{wheel.path.name}: carries the '{DO_NOT_UPLOAD}' classifier; "
                "remove it from the package's pyproject.toml before publishing"
            )
        if not any(v.strip() for v in metadata["License-Expression"]):
            problems.append(
                f"{wheel.path.name}: no License-Expression in METADATA; "
                'set `license = "<SPDX expression>"` in the package\'s pyproject.toml'
            )
        if not any(v.strip() for v in metadata["Summary"]):
            problems.append(
                f"{wheel.path.name}: no Summary in METADATA; "
                "set `description` in the package's pyproject.toml"
            )
        if not any(v.strip() for v in metadata["Project-URL"]):
            problems.append(
                f"{wheel.path.name}: no Project-URL in METADATA; "
                "add a [project.urls] table to the package's pyproject.toml"
            )
        for requirement in metadata["Requires-Dist"]:
            match = PIN_RE.match(requirement)
            if not match or normalize(match["name"]) not in wanted:
                continue
            if match["version"] != wheel.version:
                problems.append(
                    f"{wheel.path.name}: pins {match['name']}=={match['version']}, "
                    f"expected {wheel.version}"
                )

    if problems:
        raise SelectionError("\n".join(problems))
    return sorted(selected, key=lambda w: w.path.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select and verify the wheels to publish to PyPI."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="directory of built wheels (searched recursively)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory to copy the selected wheels into, one subdirectory per "
        "package named by its normalized distribution name",
    )
    parser.add_argument(
        "--packages",
        required=True,
        help="space-separated distribution names to publish",
    )
    parser.add_argument(
        "--require-platform",
        action="append",
        default=[],
        help=(
            "<os>-<arch> every native wheel must be built for (repeatable): "
            "linux-x86_64, linux-aarch64 or macos-arm64"
        ),
    )
    parser.add_argument(
        "--release-tag",
        default="",
        help="release tag the version must match; empty skips the check",
    )
    parser.add_argument(
        "--rust-version-stamp",
        type=Path,
        default=None,
        help=(
            ".cargo/build-version.toml whose EMPIROAR_BUILD_VERSION must equal "
            "the release; omit to skip the check"
        ),
    )
    args = parser.parse_args(argv)

    try:
        selected = select(
            args.source,
            args.packages.split(),
            args.require_platform,
            args.release_tag,
            args.rust_version_stamp,
        )
    except SelectionError as error:
        for line in str(error).splitlines():
            print(f"::error::{line}")
        return 1

    # One subdirectory per package: each publish matrix leg uploads its own
    # directory through its own environment (see release-pypi.yml).
    for wheel in selected:
        target = args.out / wheel.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wheel.path, target / wheel.path.name)
        print(f"selected {wheel.name}/{wheel.path.name}")
    if not args.release_tag:
        print("No release tag given; skipped the tag comparison (TestPyPI run).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
