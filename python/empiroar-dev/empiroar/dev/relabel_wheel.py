"""Create profile-labeled copies of immutable, commit-versioned wheels.

The publish pipeline builds wheels with a version containing the commit hash,
which changes on every push. Consumers testing a pull request need a stable
pin, but renaming the wheel alone leaves its metadata inconsistent: strict
installers reject it and permissive installers install the old version. This
module rewrites the archive metadata, directory names, and RECORD in a new
wheel while keeping the compiled payload and its archive attributes intact.

Two target shapes are derived, both carrying an explicit build-profile local
segment (`debug` or `release`) so debug and release builds of the same commit
or PR can never share a package version or wheel filename:

- commit-qualified: ``<version>.<profile>`` (e.g. ``0.1.3.dev3+545a99c0.debug``);
- stable PR alias: ``<base>.dev0+pr.<N>.<profile>`` optionally followed by an
  architecture segment (``<base>.dev0+pr.<N>.<profile>.<arch>``, e.g.
  ``0.1.3.dev0+pr.555.debug.aarch64``). The arch segment is only used for
  architectures whose alias must stay distinct from the default x86_64 alias:
  each alias shape is scoped to one leg of the arch matrix, so one leg's
  stale-alias cleanup cannot delete the other's version.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import io
import re
import sys
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

_PIN_REWRITE_DISTRIBUTIONS = (
    "empiroar",
    "empiroar-simulation",
    "empiroar-testkit",
    "empiroar-viz",
    "empiroar-workflows",
)

# The canonical published set; `verify_wheel_version` checks against the same list.
REQUIRED_DISTRIBUTIONS = (
    "empiroar",
    "empiroar-simulation",
    "empiroar-testkit",
    "empiroar-viz",
    "empiroar-workflows",
)


@dataclass(frozen=True)
class WheelInput:
    """A wheel whose archive and METADATA agree on one distribution and version."""

    path: Path
    version: str
    distribution: str


@dataclass(frozen=True)
class RelabeledWheels:
    """The relabeled wheel set and the single version they all now carry."""

    paths: tuple[Path, ...]
    version: str


class RelabelWheelError(Exception):
    """A wheel cannot be safely relabeled for a pull request."""


def _dist_info_directory(archive: zipfile.ZipFile, path: Path) -> str:
    dist_infos = {
        name.split("/", 1)[0]
        for name in archive.namelist()
        if name.split("/", 1)[0].endswith(".dist-info")
    }
    if len(dist_infos) != 1:
        msg = f"{path.name}: expected exactly one .dist-info directory, found {sorted(dist_infos)}"
        raise RelabelWheelError(msg)
    return dist_infos.pop()


def _metadata_header(metadata: bytes) -> tuple[bytes, bytes, bytes]:
    separators = [
        (metadata.find(b"\n\n"), b"\n\n"),
        (metadata.find(b"\r\n\r\n"), b"\r\n\r\n"),
    ]
    position, separator = min(
        ((position, separator) for position, separator in separators if position >= 0),
        default=(-1, b""),
        key=lambda item: item[0],
    )
    if position < 0:
        return metadata, b"", b""
    return metadata[:position], separator, metadata[position + len(separator) :]


def _metadata_version(metadata: bytes, path: Path) -> str:
    header, _, _ = _metadata_header(metadata)
    matches = re.findall(rb"(?m)^Version: ([^\r\n]+)(?=\r?$)", header)
    if len(matches) != 1:
        msg = f"{path.name}: METADATA must contain exactly one Version line, found {len(matches)}"
        raise RelabelWheelError(msg)
    try:
        return matches[0].decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"{path.name}: METADATA Version is not UTF-8"
        raise RelabelWheelError(msg) from exc


def inspect_wheel(path: Path) -> WheelInput:
    """Read a wheel's distribution and version, rejecting inconsistent metadata."""
    try:
        with zipfile.ZipFile(path) as archive:
            dist_info = _dist_info_directory(archive, path)
            metadata_name = f"{dist_info}/METADATA"
            try:
                metadata = archive.read(metadata_name)
            except KeyError as exc:
                msg = f"{path.name}: missing {metadata_name}"
                raise RelabelWheelError(msg) from exc
            record_name = f"{dist_info}/RECORD"
            if record_name not in archive.namelist():
                msg = f"{path.name}: missing {record_name}"
                raise RelabelWheelError(msg)
    except (OSError, zipfile.BadZipFile) as exc:
        msg = f"{path}: cannot read wheel archive: {exc}"
        raise RelabelWheelError(msg) from exc

    version = _metadata_version(metadata, path)
    distribution, dist_info_version = dist_info[: -len(".dist-info")].rsplit("-", 1)
    if dist_info_version != version:
        msg = (
            f"{path.name}: .dist-info version {dist_info_version!r} does not match "
            f"METADATA version {version!r}"
        )
        raise RelabelWheelError(msg)
    # Validate the filename against the metadata up front (the return value is
    # the unchanged name), so a mismatched set fails before any output is
    # cleared or written.
    _output_name(path.name, distribution, version, version)
    return WheelInput(path, version, distribution)


_SUPPORTED_PROFILES = ("debug", "release")


def _validate_profile(profile: str) -> str:
    """Return ``profile`` if it is a supported build-profile label."""
    if profile not in _SUPPORTED_PROFILES:
        msg = (
            f"Unsupported build profile {profile!r}; expected one of "
            f"{', '.join(_SUPPORTED_PROFILES)}"
        )
        raise RelabelWheelError(msg)
    return profile


def _validate_arch(arch: str | None) -> str | None:
    """Return ``arch`` if it is safe to embed as one PEP 440 local segment.

    A local segment splits on underscores (``x86_64`` would normalize into two
    segments), so only lowercase alphanumerics are accepted.
    """
    if arch is None:
        return None
    if not re.fullmatch(r"[a-z0-9]+", arch):
        msg = (
            f"Unsupported architecture segment {arch!r}; expected lowercase "
            "alphanumerics that form a single PEP 440 local segment "
            "(e.g. 'aarch64')"
        )
        raise RelabelWheelError(msg)
    return arch


def _single_source_version(versions: Iterable[str]) -> str:
    """Return the one shared version across a wheel set, rejecting mixed sets."""
    versions = list(versions)
    if not versions:
        raise RelabelWheelError("No wheels supplied to relabel")
    if len(set(versions)) != 1:
        msg = f"All input wheels must carry the same version; found {sorted(set(versions))}"
        raise RelabelWheelError(msg)
    return versions[0]


def is_placeholder_version(version: Version) -> bool:
    """Whether ``version`` descends from the all-zero placeholder (``0.0.0``).

    The committed ``[project].version`` and the ``fallback-version`` of
    ``uv-dynamic-versioning`` are both ``0.0.0``, so any wheel whose release
    segment is all zeros (including ``0.0.0.dev1+<hash>``) was built without a
    real version being resolved.
    """
    return all(part == 0 for part in version.release)


def _validate_source_version(old_version: str) -> Version:
    """Parse a source version and reject placeholder or already-relabeled versions."""
    try:
        parsed_version = Version(old_version)
    except InvalidVersion as exc:
        msg = f"Input wheel has an invalid version {old_version!r}"
        raise RelabelWheelError(msg) from exc
    if is_placeholder_version(parsed_version):
        msg = (
            f"Input wheel version {old_version!r} is the 0.0.0 placeholder; the "
            "version sync did not run, so the wheel cannot be relabeled"
        )
        raise RelabelWheelError(msg)
    local_segments = parsed_version.local.split(".") if parsed_version.local else []
    if "pr" in local_segments:
        msg = f"Input wheel version {old_version!r} already carries a pr. local segment"
        raise RelabelWheelError(msg)
    carried_profiles = [
        segment for segment in local_segments if segment in _SUPPORTED_PROFILES
    ]
    if carried_profiles:
        msg = (
            f"Input wheel version {old_version!r} already carries the build-profile "
            f"local segment {carried_profiles[0]!r}"
        )
        raise RelabelWheelError(msg)
    return parsed_version


def _validate_derived_version(new_version: str) -> str:
    try:
        normalized_version = str(Version(new_version))
    except InvalidVersion as exc:
        msg = f"Derived version {new_version!r} is invalid"
        raise RelabelWheelError(msg) from exc
    if normalized_version != new_version:
        msg = f"Derived version {new_version!r} normalizes to {normalized_version!r}"
        raise RelabelWheelError(msg)
    return new_version


def derive_version(
    versions: Iterable[str], pr_number: int, profile: str, arch: str | None = None
) -> str:
    """Derive and validate the one stable profile-labeled PR version for a wheel set.

    ``arch`` (e.g. ``aarch64``) appends a final local segment so a non-x86
    architecture's alias stays distinct from the default x86 alias.
    """
    old_version = _single_source_version(versions)
    parsed_version = _validate_source_version(old_version)
    _validate_profile(profile)
    _validate_arch(arch)

    new_version = f"{parsed_version.base_version}.dev0+pr.{pr_number}.{profile}"
    if arch is not None:
        new_version = f"{new_version}.{arch}"
    return _validate_derived_version(new_version)


def derive_commit_profile_version(versions: Iterable[str], profile: str) -> str:
    """Derive and validate the commit-qualified profile-labeled version for a wheel set.

    Preserves the source wheel's complete normalized public and local version
    and appends the build-profile local segment. Sources without a local segment
    are rejected: ``<release>.<profile>`` is not valid PEP 440, and ``<release>+<profile>``
    would sort above the final release and could shadow it.
    """
    old_version = _single_source_version(versions)
    parsed_version = _validate_source_version(old_version)
    _validate_profile(profile)

    if not parsed_version.local:
        msg = (
            f"Input wheel version {old_version!r} has no local version segment; "
            "profile-labeled wheels start from a .devN+<commit> dev version so they "
            "cannot shadow a final release"
        )
        raise RelabelWheelError(msg)

    new_version = f"{parsed_version}.{profile}"
    return _validate_derived_version(new_version)


def _record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _rewrite_metadata(
    metadata: bytes, old_version: str, new_version: str, path: Path
) -> bytes:
    header, separator, body = _metadata_header(metadata)
    version_pattern = re.compile(rb"(?m)^Version: [^\r\n]+(?=\r?$)")
    rewritten, count = version_pattern.subn(f"Version: {new_version}".encode(), header)
    if count != 1:
        msg = f"{path.name}: METADATA must contain exactly one Version line, found {count}"
        raise RelabelWheelError(msg)

    for name in _PIN_REWRITE_DISTRIBUTIONS:
        pattern = re.compile(
            rb"(?m)^(Requires-Dist: "
            + re.escape(name.encode())
            + rb"==)"
            + re.escape(old_version.encode())
            + rb"(?=\s*(?:;|$))"
        )
        rewritten = pattern.sub(rb"\g<1>" + new_version.encode(), rewritten)
    return rewritten + separator + body


def _output_name(
    source_name: str, distribution: str, old_version: str, new_version: str
) -> str:
    old_prefix = f"{distribution}-{old_version}-"
    if not source_name.startswith(old_prefix) or not source_name.endswith(".whl"):
        msg = f"{source_name}: wheel filename does not match its .dist-info version"
        raise RelabelWheelError(msg)
    return f"{distribution}-{new_version}-{source_name[len(old_prefix) :]}"


def relabel_wheel(
    source: Path, output_dir: Path, old_version: str, new_version: str
) -> Path:
    """Write one relabeled wheel to ``output_dir`` without mutating ``source``."""
    try:
        with zipfile.ZipFile(source) as archive:
            dist_info = _dist_info_directory(archive, source)
            distribution, dist_info_version = dist_info[: -len(".dist-info")].rsplit(
                "-", 1
            )
            if dist_info_version != old_version:
                msg = (
                    f"{source.name}: .dist-info version {dist_info_version!r} does not match "
                    f"METADATA version {old_version!r}"
                )
                raise RelabelWheelError(msg)
            new_dist_info = f"{distribution}-{new_version}.dist-info"
            old_data = f"{distribution}-{old_version}.data"
            new_data = f"{distribution}-{new_version}.data"
            record_name = f"{new_dist_info}/RECORD"
            old_record_name = f"{dist_info}/RECORD"
            if old_record_name not in archive.namelist():
                msg = f"{source.name}: missing {old_record_name}"
                raise RelabelWheelError(msg)
            entries: list[tuple[zipfile.ZipInfo, str, bytes]] = []

            for info in archive.infolist():
                name = info.filename
                if name.startswith(f"{dist_info}/"):
                    new_name = new_dist_info + name[len(dist_info) :]
                elif name.startswith(f"{old_data}/"):
                    new_name = new_data + name[len(old_data) :]
                else:
                    new_name = name
                data = b"" if info.is_dir() else archive.read(info)
                if new_name == f"{new_dist_info}/METADATA":
                    data = _rewrite_metadata(data, old_version, new_version, source)
                entries.append((info, new_name, data))
    except (OSError, zipfile.BadZipFile) as exc:
        msg = f"{source}: cannot read wheel archive: {exc}"
        raise RelabelWheelError(msg) from exc

    record_rows = [
        (name, _record_hash(data), str(len(data)))
        for _, name, data in entries
        if name != record_name and not name.endswith("/")
    ]
    record_rows.append((record_name, "", ""))
    record_buffer = io.StringIO()
    csv.writer(record_buffer, lineterminator="\n").writerows(record_rows)
    record_bytes = record_buffer.getvalue().encode("utf-8")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / _output_name(
        source.name, distribution, old_version, new_version
    )
    try:
        with zipfile.ZipFile(output, "w") as destination:
            for info, name, data in entries:
                copied_info = copy.copy(info)
                copied_info.filename = name
                copied_info.orig_filename = name
                if name == record_name:
                    data = record_bytes
                destination.writestr(copied_info, data)
    except OSError as exc:
        msg = f"{output}: cannot write relabeled wheel: {exc}"
        raise RelabelWheelError(msg) from exc
    return output


def _relabel_validated_set(
    wheels: list[WheelInput],
    output_dir: Path,
    new_version: str,
    *,
    allow_partial: bool,
) -> RelabeledWheels:
    """Rewrite a validated same-version wheel set to one fully validated target version."""
    distributions = [wheel.distribution.replace("_", "-") for wheel in wheels]
    unexpected = sorted(set(distributions) - set(REQUIRED_DISTRIBUTIONS))
    duplicates = sorted(
        distribution
        for distribution in set(distributions)
        if distributions.count(distribution) > 1
    )
    missing = sorted(set(REQUIRED_DISTRIBUTIONS) - set(distributions))
    if unexpected or duplicates or (missing and not allow_partial):
        problems = []
        if missing and not allow_partial:
            problems.append(f"missing distributions: {', '.join(missing)}")
        if duplicates:
            problems.append(f"duplicate distributions: {', '.join(duplicates)}")
        if unexpected:
            problems.append(f"unexpected distributions: {', '.join(unexpected)}")
        raise RelabelWheelError("Invalid wheel set: " + "; ".join(problems))

    output_dir.mkdir(parents=True, exist_ok=True)
    # Match py-release-wheel's --clear: never publish a previous base generation.
    for wheel in output_dir.glob("*.whl"):
        wheel.unlink()
    return RelabeledWheels(
        paths=tuple(
            relabel_wheel(wheel.path, output_dir, wheel.version, new_version)
            for wheel in wheels
        ),
        version=new_version,
    )


def relabel_wheels(
    paths: Iterable[Path],
    output_dir: Path,
    *,
    pr_number: int,
    profile: str,
    arch: str | None = None,
    allow_partial: bool = False,
) -> RelabeledWheels:
    """Relabel a complete same-version wheel set to the stable profile-labeled PR version."""
    wheels = [inspect_wheel(path) for path in paths]
    new_version = derive_version(
        [wheel.version for wheel in wheels], pr_number, profile, arch
    )
    return _relabel_validated_set(
        wheels, output_dir, new_version, allow_partial=allow_partial
    )


def relabel_commit_profile_wheels(
    paths: Iterable[Path],
    output_dir: Path,
    *,
    profile: str,
    allow_partial: bool = False,
) -> RelabeledWheels:
    """Relabel a complete same-version wheel set to the commit-qualified profile version."""
    wheels = [inspect_wheel(path) for path in paths]
    new_version = derive_commit_profile_version(
        [wheel.version for wheel in wheels], profile
    )
    return _relabel_validated_set(
        wheels, output_dir, new_version, allow_partial=allow_partial
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create profile-labeled copies of commit-versioned wheels.",
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=_SUPPORTED_PROFILES,
        help="Build profile of the source wheels; appended as a local version segment.",
    )
    parser.add_argument(
        "--pr-number",
        type=int,
        help=(
            "Pull request number. When set, derive the stable per-PR alias "
            "<base>.dev0+pr.<N>.<profile>; otherwise preserve the source version and "
            "append the profile only."
        ),
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for relabeled wheels."
    )
    parser.add_argument(
        "--arch",
        default=None,
        help=(
            "Optional architecture segment (e.g. 'aarch64') appended to the PR "
            "alias version so a non-x86 architecture's alias stays distinct "
            "from the default x86 alias. Only for --pr-number mode."
        ),
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow a subset of the published distributions.",
    )
    parser.add_argument("wheels", type=Path, nargs="+", help="Wheel files to relabel.")
    args = parser.parse_args()

    try:
        if args.pr_number is not None:
            outputs = relabel_wheels(
                args.wheels,
                args.output_dir,
                pr_number=args.pr_number,
                profile=args.profile,
                arch=args.arch,
                allow_partial=args.allow_partial,
            )
        elif args.arch is not None:
            print(
                "error: --arch only applies to --pr-number mode "
                "(the commit-qualified version is shared across architectures)",
                file=sys.stderr,
            )
            return 1
        else:
            outputs = relabel_commit_profile_wheels(
                args.wheels,
                args.output_dir,
                profile=args.profile,
                allow_partial=args.allow_partial,
            )
    except RelabelWheelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for source, output in zip(args.wheels, outputs.paths, strict=True):
        print(f"{source.name} -> {output.name}")
    print(f"Derived version: {outputs.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
