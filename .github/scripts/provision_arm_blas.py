#!/usr/bin/env python3
"""Provision pinned Debian arm64 static BLAS/LAPACK/Fortran archives.

Downloads the checksum-pinned Debian bookworm ``arm64`` packages listed in
``.github/actions/provision-arm-blas/pins.json`` from immutable
snapshot.debian.org URLs, verifies every byte against the pinned SHA256 and
size, extracts them with ``dpkg-deb --extract`` (plain data unpacking: no
``apt``, no root, no maintainer scripts), and atomically publishes a
normalized tree that the ARM cross-builds link statically:

    <dest>/
      lib/libopenblas.a      dereferenced real file (Debian ships this as a
                             symlink to libopenblasp-r0.3.21.a)
      lib/libgfortran.a
      lib/libgcc.a
      notices/<pkg>/copyright
      notices/THIRD_PARTY_NOTICES.md
      provisioned.json       digests + provenance, doubles as the cache marker

The output on stdout is a single machine-readable JSON object with absolute
``lib_dir`` and ``fingerprint``. The fingerprint covers the pin-manifest
bytes and the layout version, so downstream caches (the composite action's
archive cache and rust-cache via ``OPENBLAS_PROVISION_ID``) can key on it.
A warm run validates the existing tree against the recorded digests and
never touches the network; anything invalid is re-provisioned from scratch.

Usage:
    python3 .github/scripts/provision_arm_blas.py --dest /abs/dir
    python3 .github/scripts/provision_arm_blas.py --dest /abs/dir \
        --manifest /path/to/pins.json   # tests / local troubleshooting only

Security notes:
    - Every download is verified against the committed SHA256 *before*
      extraction; a mismatch aborts with nothing published.
    - Symlinks inside an extraction tree must resolve within that tree;
      anything escaping is rejected.
    - The retry budget constants are deliberately module-level and read at
      call time so offline unit tests can shrink them; the production
      helper has no test hooks.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid

SCHEMA = "arm-blas-pins-v1"
PROVISIONED_SCHEMA = "arm-blas-provisioned-v1"

# Bumped when the normalized layout or provisioning semantics change; it is
# hashed into the fingerprint so a layout change invalidates every cache.
LAYOUT_VERSION = "layout-v1"

# Debian architectures this provisioning supports. The static ARM set is
# arm64-only; anything else fails loudly rather than guessing.
SUPPORTED_ARCHITECTURES = ("arm64",)

# The normalized static archives this helper is allowed to publish. The pin
# manifest must provide each of these exactly once across its packages.
LIB_ROLES = ("libopenblas.a", "libgfortran.a", "libgcc.a")

NOTICE_ROLE_PREFIX = "notice:"
NOTICE_DOC_NAME = "THIRD_PARTY_NOTICES.md"

# Download retry budget, aligned with the repo's curl precedent in
# .github/actions/install-just (--retry 8 --retry-all-errors): bounded
# attempts, bounded per-request timeout, fixed backoff between attempts.
DOWNLOAD_ATTEMPTS = 8
DOWNLOAD_RETRY_DELAY_SECONDS = 5.0
DOWNLOAD_TIMEOUT_SECONDS = 60.0

_USER_AGENT = "empiroar-provision-arm-blas/1"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
# Debian policy versions of package names and upstream versions.
_PACKAGE_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9+.\-]+$")
_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+:~\-]*$")

_PACKAGE_KEYS = frozenset(
    {
        "name",
        "version",
        "architecture",
        "url",
        "size",
        "sha256",
        "source_package",
        "files",
        "provenance",
    }
)
_MANIFEST_KEYS = frozenset({"schema", "architecture", "packages"})


class ProvisioningError(RuntimeError):
    """A provisioning failure with an actionable, human-readable message."""


def _log(message: str) -> None:
    """Emit a progress/diagnostic line to stderr (stdout stays JSON-only)."""
    print(f"provision-arm-blas: {message}", file=sys.stderr)


@dataclasses.dataclass(frozen=True)
class PackagePin:
    """One pinned Debian package and the files extracted from it.

    Attributes:
        name: Debian binary package name, e.g. ``libopenblas-pthread-dev``.
        version: exact Debian version of the pinned .deb.
        architecture: Debian architecture of the pinned .deb (``arm64``).
        url: immutable HTTPS snapshot URL serving the pinned bytes.
        size: pinned byte length of the .deb.
        sha256: pinned SHA256 of the .deb bytes.
        source_package: Debian source package providing the binary.
        files: mapping of in-package absolute path to a provisioning role:
            a name from ``LIB_ROLES`` (normalized archive) or
            ``notice:<package>`` (license notice to preserve).
        provenance: free-form metadata recording where the pin came from
            (suite, archive timestamp, signed-index trail, cross-checks).
    """

    name: str
    version: str
    architecture: str
    url: str
    size: int
    sha256: str
    source_package: str
    files: dict[str, str]
    provenance: dict[str, str]


@dataclasses.dataclass(frozen=True)
class Pins:
    """A validated pin manifest.

    Attributes:
        architecture: the single supported Debian architecture of the set.
        packages: the pinned packages in manifest order.
        raw_bytes: the exact manifest bytes, hashed into the fingerprint.
        notice_path: the third-party notice document that must be carried
            next to the manifest into every provisioned tree.
    """

    architecture: str
    packages: tuple[PackagePin, ...]
    raw_bytes: bytes
    notice_path: pathlib.Path


def _validate_package_files(package_name: str, files: object) -> dict[str, str]:
    """Validate a package's path->role mapping.

    Args:
        package_name: used only for error messages.
        files: the parsed ``files`` value; must be a non-empty dict of
            absolute in-package paths to recognized roles.

    Returns:
        The validated mapping.

    Raises:
        ProvisioningError: on any malformed path or unrecognized role.
    """
    if not isinstance(files, dict) or not files:
        raise ProvisioningError(
            f"{package_name}: 'files' must be a non-empty object mapping "
            "extracted paths to provisioning roles"
        )
    validated: dict[str, str] = {}
    for path, role in files.items():
        if not isinstance(path, str) or not path.startswith("/"):
            raise ProvisioningError(
                f"{package_name}: extracted path must be absolute: {path!r}"
            )
        parts = pathlib.PurePosixPath(path).parts
        if ".." in parts or "." in parts:
            raise ProvisioningError(
                f"{package_name}: extracted path must be normalized: {path!r}"
            )
        if not isinstance(role, str):
            raise ProvisioningError(
                f"{package_name}: role must be a string, got {role!r}"
            )
        if role in LIB_ROLES:
            validated[path] = role
        elif role.startswith(NOTICE_ROLE_PREFIX):
            notice_package = role.removeprefix(NOTICE_ROLE_PREFIX)
            if not _PACKAGE_NAME_PATTERN.match(notice_package):
                raise ProvisioningError(
                    f"{package_name}: invalid notice role: {role!r}"
                )
            validated[path] = role
        else:
            raise ProvisioningError(
                f"{package_name}: unknown provisioning role {role!r}; "
                f"lib roles are {', '.join(LIB_ROLES)} and notices use "
                f"'{NOTICE_ROLE_PREFIX}<package>'"
            )
    return validated


def load_pins(manifest_path: pathlib.Path) -> Pins:
    """Load and strictly validate the pin manifest.

    Args:
        manifest_path: path to a ``pins.json`` manifest. The third-party
            notice document must exist next to it.

    Returns:
        The validated :class:`Pins`, including the raw manifest bytes for
        fingerprinting.

    Raises:
        ProvisioningError: if the manifest is missing, malformed, pins an
            unsupported architecture, uses a non-HTTPS or mismatched URL,
            or does not provide exactly the required static archives.
    """
    manifest_path = pathlib.Path(manifest_path)
    if not manifest_path.is_file():
        raise ProvisioningError(f"pins manifest not found: {manifest_path}")
    raw_bytes = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw_bytes)
    except json.JSONDecodeError as error:
        raise ProvisioningError(
            f"{manifest_path}: manifest is not valid JSON: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise ProvisioningError(f"{manifest_path}: manifest must be an object")

    unknown_keys = set(manifest) - _MANIFEST_KEYS
    if unknown_keys:
        raise ProvisioningError(
            f"{manifest_path}: unknown manifest keys: {sorted(unknown_keys)}"
        )
    if manifest.get("schema") != SCHEMA:
        raise ProvisioningError(
            f"{manifest_path}: unsupported schema {manifest.get('schema')!r}; "
            f"expected {SCHEMA!r}"
        )
    architecture = manifest.get("architecture")
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ProvisioningError(
            f"{manifest_path}: unsupported architecture {architecture!r}; "
            f"supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
        )

    packages_raw = manifest.get("packages")
    if not isinstance(packages_raw, list) or not packages_raw:
        raise ProvisioningError(f"{manifest_path}: 'packages' must be a non-empty list")

    packages: list[PackagePin] = []
    seen_names: set[str] = set()
    seen_lib_roles: dict[str, str] = {}
    for entry in packages_raw:
        if not isinstance(entry, dict):
            raise ProvisioningError(f"{manifest_path}: package entries must be objects")
        missing = _PACKAGE_KEYS - set(entry)
        unknown = set(entry) - _PACKAGE_KEYS
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing keys: {sorted(missing)}")
            if unknown:
                details.append(f"unknown keys: {sorted(unknown)}")
            raise ProvisioningError(
                f"{manifest_path}: bad package record: {'; '.join(details)}"
            )

        name = entry["name"]
        version = entry["version"]
        if not isinstance(name, str) or not _PACKAGE_NAME_PATTERN.match(name):
            raise ProvisioningError(f"{manifest_path}: invalid package name {name!r}")
        if name in seen_names:
            raise ProvisioningError(f"{manifest_path}: duplicate package {name}")
        seen_names.add(name)
        if not isinstance(version, str) or not _VERSION_PATTERN.match(version):
            raise ProvisioningError(f"{name}: invalid version {version!r}")
        if entry["architecture"] != architecture:
            raise ProvisioningError(
                f"{name}: package architecture {entry['architecture']!r} does not "
                f"match manifest architecture {architecture!r}"
            )

        url = entry["url"]
        if not isinstance(url, str):
            raise ProvisioningError(f"{name}: url must be a string")
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username:
            raise ProvisioningError(
                f"{name}: url must be plain https (no embedded credentials): {url}"
            )
        expected_filename = f"{name}_{version}_{architecture}.deb"
        if expected_filename not in parsed.path:
            raise ProvisioningError(
                f"{name}: url filename must reference the pinned package "
                f"exactly ({expected_filename}): {url}"
            )

        size = entry["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ProvisioningError(f"{name}: size must be a positive integer")
        sha256 = entry["sha256"]
        if not isinstance(sha256, str) or not _SHA256_PATTERN.match(sha256):
            raise ProvisioningError(
                f"{name}: sha256 must be 64 lowercase hex characters: {sha256!r}"
            )
        if not isinstance(entry["source_package"], str) or not entry["source_package"]:
            raise ProvisioningError(
                f"{name}: source_package must be a non-empty string"
            )
        provenance = entry["provenance"]
        if not isinstance(provenance, dict):
            raise ProvisioningError(f"{name}: provenance must be an object")

        files = _validate_package_files(name, entry["files"])
        for role in files.values():
            if role in LIB_ROLES:
                if role in seen_lib_roles:
                    raise ProvisioningError(
                        f"{name}: normalized archive {role} is already provided by "
                        f"{seen_lib_roles[role]}"
                    )
                seen_lib_roles[role] = name

        packages.append(
            PackagePin(
                name=name,
                version=version,
                architecture=architecture,
                url=url,
                size=size,
                sha256=sha256,
                source_package=entry["source_package"],
                files=files,
                provenance=dict(provenance),
            )
        )

    missing_roles = [role for role in LIB_ROLES if role not in seen_lib_roles]
    if missing_roles:
        raise ProvisioningError(
            f"{manifest_path}: manifest does not pin the required static "
            f"archives: {', '.join(missing_roles)}"
        )

    notice_path = manifest_path.parent / NOTICE_DOC_NAME
    if not notice_path.is_file():
        raise ProvisioningError(
            f"{manifest_path}: third-party notice document {NOTICE_DOC_NAME} "
            "is required next to the manifest"
        )

    return Pins(
        architecture=architecture,
        packages=tuple(packages),
        raw_bytes=raw_bytes,
        notice_path=notice_path,
    )


def compute_fingerprint(
    manifest_bytes: bytes, layout_version: str = LAYOUT_VERSION
) -> str:
    """Compute the provisioning fingerprint for a manifest.

    The fingerprint covers the exact manifest bytes and the layout version
    so that either a pin change or a provisioning-layout change yields a
    new identity even when the destination path stays the same.

    Args:
        manifest_bytes: the raw pin-manifest bytes.
        layout_version: the provisioning layout identity to include.

    Returns:
        A 64-character hex SHA256 digest.
    """
    digest = hashlib.sha256()
    digest.update(b"arm-blas-provision\x00")
    digest.update(layout_version.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(manifest_bytes)
    return digest.hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    """Stream a file and return its hex SHA256 (archives reach tens of MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_download(downloaded: pathlib.Path, pin: PackagePin) -> None:
    """Verify downloaded .deb bytes against a pin before any extraction.

    Args:
        downloaded: path to the file that was downloaded.
        pin: the pin the file must match.

    Raises:
        ProvisioningError: if the byte length or SHA256 does not match the
            pin, naming the package and both expected and actual values.
    """
    actual_size = downloaded.stat().st_size
    if actual_size != pin.size:
        raise ProvisioningError(
            f"{pin.name}: size mismatch: pinned {pin.size} bytes, "
            f"downloaded {actual_size} bytes"
        )
    actual_sha256 = _sha256_file(downloaded)
    if actual_sha256 != pin.sha256:
        raise ProvisioningError(
            f"{pin.name}: sha256 mismatch: pinned {pin.sha256}, "
            f"downloaded {actual_sha256}"
        )


def _open_https(url: str, timeout: float):
    """Open an HTTPS resource for streaming.

    This is the helper's single network boundary; offline tests replace it,
    which is why the retry constants are module-level and read at call time.
    urllib follows the snapshot.debian.org redirects within HTTPS.
    """
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout)


def _download_to_file(url: str, dest: pathlib.Path) -> None:
    """Download ``url`` to ``dest`` with bounded retries and diagnostics.

    Args:
        url: the HTTPS URL to fetch.
        dest: the destination file path.

    Raises:
        ProvisioningError: after the retry budget is exhausted, including
            the URL, the attempt count, and the last underlying error.
    """
    attempts = DOWNLOAD_ATTEMPTS
    delay = DOWNLOAD_RETRY_DELAY_SECONDS
    last_error: OSError | None = None
    for attempt in range(1, attempts + 1):
        try:
            with (
                _open_https(url, DOWNLOAD_TIMEOUT_SECONDS) as response,
                open(dest, "wb") as handle,
            ):
                shutil.copyfileobj(response, handle)
            return
        except OSError as error:
            last_error = error
            if attempt == attempts:
                break
            _log(
                f"download of {url} failed (attempt {attempt}/{attempts}: "
                f"{error}); retrying in {delay}s"
            )
            time.sleep(delay)
    dest.unlink(missing_ok=True)
    raise ProvisioningError(
        f"download of {url} failed after {attempts} attempts: {last_error}"
    )


def _resolve_dpkg_deb() -> str:
    """Locate ``dpkg-deb`` on PATH or fail with an actionable message."""
    resolved = shutil.which("dpkg-deb")
    if resolved is None:
        raise ProvisioningError(
            "dpkg-deb not found on PATH; install dpkg (present on Ubuntu "
            "runners and any Debian/Ubuntu host) - apt or root are not required"
        )
    return resolved


def _extract_deb(
    dpkg_deb: str, deb_path: pathlib.Path, extract_dir: pathlib.Path
) -> None:
    """Extract a .deb into ``extract_dir`` with ``dpkg-deb --extract``.

    ``--extract`` is plain data unpacking: maintainer scripts are never
    executed and nothing is installed system-wide.

    Raises:
        ProvisioningError: if dpkg-deb fails; the message includes the
            package file and dpkg-deb's own stderr for diagnosis.
    """
    result = subprocess.run(
        [dpkg_deb, "--extract", str(deb_path), str(extract_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ProvisioningError(
            f"dpkg-deb --extract failed for {deb_path} "
            f"(exit {result.returncode}): {result.stderr.strip()}"
        )


def _assert_no_symlink_escape(extract_root: pathlib.Path) -> None:
    """Reject any symlink in the extracted tree that resolves outside it.

    Debian packages legitimately contain in-tree symlinks (including
    dangling ones like the update-alternatives names); only escapes are
    fatal. Checked before any extracted byte is consumed.
    """
    root_real = extract_root.resolve()
    for dirpath, dirnames, filenames in os.walk(extract_root, followlinks=False):
        for name in dirnames + filenames:
            candidate = pathlib.Path(dirpath) / name
            if candidate.is_symlink():
                target = candidate.resolve(strict=False)
                if not target.is_relative_to(root_real):
                    raise ProvisioningError(
                        f"symlink escapes the extraction tree: {candidate} -> {target}"
                    )


def _in_package_path(extract_root: pathlib.Path, package_path: str) -> pathlib.Path:
    """Join an absolute in-package path under an extraction root."""
    parts = pathlib.PurePosixPath(package_path).parts[1:]
    return extract_root.joinpath(*parts)


def _expected_relative_files(pins: Pins) -> list[str]:
    """The exact set of relative file paths a published tree must contain."""
    expected = {f"lib/{role}" for role in LIB_ROLES}
    expected.add(f"notices/{NOTICE_DOC_NAME}")
    for pin in pins.packages:
        for path, role in pin.files.items():
            if role.startswith(NOTICE_ROLE_PREFIX):
                notice_package = role.removeprefix(NOTICE_ROLE_PREFIX)
                expected.add(
                    f"notices/{notice_package}/{pathlib.PurePosixPath(path).name}"
                )
    return sorted(expected)


def _validate_cache(
    dest: pathlib.Path, fingerprint: str, pins: Pins
) -> dict[str, object] | None:
    """Validate an existing destination as a warm cache hit.

    Args:
        dest: a previously provisioned destination directory.
        fingerprint: the fingerprint computed from the current manifest and
            layout; a mismatch means pins changed and the tree is stale.
        pins: the current pins, used to derive the required file set.

    Returns:
        The parsed ``provisioned.json`` record when the tree is complete
        and every recorded digest still matches, otherwise ``None`` (with
        the reason logged to stderr).
    """
    marker = dest / "provisioned.json"
    if not marker.is_file():
        _log(f"cache at {dest} has no {marker.name}; re-provisioning")
        return None
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        _log(f"cache marker {marker} is unreadable ({error}); re-provisioning")
        return None
    if not isinstance(record, dict) or record.get("schema") != PROVISIONED_SCHEMA:
        _log(f"cache marker {marker} has unexpected schema; re-provisioning")
        return None
    if record.get("fingerprint") != fingerprint:
        _log(
            f"cache at {dest} was provisioned with fingerprint "
            f"{record.get('fingerprint')} but the current pins fingerprint to "
            f"{fingerprint}; re-provisioning"
        )
        return None
    recorded_files = record.get("files")
    if not isinstance(recorded_files, dict):
        _log(f"cache marker {marker} has no file digest map; re-provisioning")
        return None
    for relative in _expected_relative_files(pins):
        published = dest / relative
        if not published.is_file():
            _log(f"cache at {dest} is missing {relative}; re-provisioning")
            return None
        actual = _sha256_file(published)
        expected = recorded_files.get(relative)
        if expected is None or expected != actual:
            _log(
                f"cache at {dest} failed validation: digest mismatch for "
                f"{relative} (recorded {expected}, found {actual}); "
                "re-provisioning"
            )
            return None
    return record


def provision(dest: pathlib.Path, manifest_path: pathlib.Path) -> dict[str, object]:
    """Provision (or revalidate) the pinned archive tree at ``dest``.

    Runs the warm path first: a valid existing tree is a cache hit and no
    network access happens. Otherwise any existing (invalid) tree is
    removed and the cold path rebuilds everything in a fresh staging
    sibling of ``dest`` — download, verify, extract, normalize — and
    publishes it atomically, so a failure never leaves a partial tree.

    Args:
        dest: absolute destination directory for the normalized tree.
        manifest_path: path to the pin manifest (and, next to it, the
            third-party notice document).

    Returns:
        The machine-readable output record: ``status``
        (``"provisioned"`` or ``"cache-hit"``), ``dest``, ``lib_dir``,
        ``fingerprint``, ``provenance_file``, ``files`` (digest map), and
        ``packages`` (the pinned set with digests).

    Raises:
        ProvisioningError: on any contract violation; nothing is published.
    """
    dest = pathlib.Path(dest)
    if not dest.is_absolute():
        raise ProvisioningError(f"dest must be an absolute path: {dest}")

    pins = load_pins(manifest_path)
    fingerprint = compute_fingerprint(pins.raw_bytes)

    existing = _validate_cache(dest, fingerprint, pins)
    if existing is not None:
        _log(f"cache-hit: validated normalized tree under {dest}")
        return {
            "status": "cache-hit",
            "dest": str(dest),
            "lib_dir": str(dest / "lib"),
            "fingerprint": fingerprint,
            "provenance_file": str(dest / "provisioned.json"),
            "files": existing["files"],
            "packages": existing["packages"],
        }

    if dest.exists() or dest.is_symlink():
        if not dest.is_dir() or dest.is_symlink():
            raise ProvisioningError(
                f"dest exists and is not a directory (or is a symlink): {dest}"
            )
        _log(f"removing invalid cache tree at {dest} before re-provisioning")
        shutil.rmtree(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / (
        f".{dest.name}.staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    dpkg_deb = _resolve_dpkg_deb()
    work = staging / "work"
    downloads_dir = work / "downloads"
    extracts_dir = work / "extracts"
    try:
        downloads_dir.mkdir(parents=True)
        files: dict[str, str] = {}

        for pin in pins.packages:
            deb_path = downloads_dir / (
                f"{pin.name}_{pin.version}_{pin.architecture}.deb"
            )
            _log(f"downloading {pin.name} {pin.version} from {pin.url}")
            _download_to_file(pin.url, deb_path)
            verify_download(deb_path, pin)

            extract_dir = extracts_dir / pin.name
            extract_dir.mkdir(parents=True)
            _extract_deb(dpkg_deb, deb_path, extract_dir)
            _assert_no_symlink_escape(extract_dir)

            for package_path, role in sorted(pin.files.items()):
                source = _in_package_path(extract_dir, package_path)
                if not source.exists():
                    raise ProvisioningError(
                        f"{pin.name}: expected file missing after extraction: "
                        f"{package_path}"
                    )
                if role in LIB_ROLES:
                    resolved = source.resolve(strict=True)
                    if not resolved.is_relative_to(extract_dir.resolve()):
                        raise ProvisioningError(
                            f"{pin.name}: {package_path} resolves outside the "
                            f"extraction tree: {resolved}"
                        )
                    if not resolved.is_file():
                        raise ProvisioningError(
                            f"{pin.name}: {package_path} does not resolve to a "
                            f"regular file: {resolved}"
                        )
                    normalized = staging / "lib" / role
                    normalized.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(resolved, normalized)
                    files[f"lib/{role}"] = _sha256_file(normalized)
                else:
                    notice_package = role.removeprefix(NOTICE_ROLE_PREFIX)
                    notice_dest = (
                        staging
                        / "notices"
                        / notice_package
                        / pathlib.PurePosixPath(package_path).name
                    )
                    notice_dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, notice_dest)
                    files[
                        f"notices/{notice_package}/"
                        f"{pathlib.PurePosixPath(package_path).name}"
                    ] = _sha256_file(notice_dest)

        notice_dest = staging / "notices" / NOTICE_DOC_NAME
        notice_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pins.notice_path, notice_dest)
        files[f"notices/{NOTICE_DOC_NAME}"] = _sha256_file(notice_dest)

        expected = set(_expected_relative_files(pins))
        if set(files) != expected:
            raise ProvisioningError(
                f"internal layout mismatch: published {sorted(files)} but "
                f"expected {sorted(expected)}"
            )

        provisioned = {
            "schema": PROVISIONED_SCHEMA,
            "layout_version": LAYOUT_VERSION,
            "fingerprint": fingerprint,
            "manifest_sha256": hashlib.sha256(pins.raw_bytes).hexdigest(),
            "packages": [
                {
                    "name": pin.name,
                    "version": pin.version,
                    "architecture": pin.architecture,
                    "sha256": pin.sha256,
                    "size": pin.size,
                }
                for pin in pins.packages
            ],
            "files": files,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        marker = staging / "provisioned.json"
        marker.write_text(
            json.dumps(provisioned, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Downloads and raw extraction trees must never be published.
        shutil.rmtree(work)
        os.replace(staging, dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    _log(f"provisioned {len(files)} files under {dest}")
    return {
        "status": "provisioned",
        "dest": str(dest),
        "lib_dir": str(dest / "lib"),
        "fingerprint": fingerprint,
        "provenance_file": str(dest / "provisioned.json"),
        "files": files,
        "packages": provisioned["packages"],
    }


def _default_manifest_path() -> pathlib.Path:
    """The in-repository pin manifest next to the action that owns it."""
    return pathlib.Path(__file__).resolve().parents[1] / (
        "actions/provision-arm-blas/pins.json"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: argument list, defaults to ``sys.argv[1:]``.

    Returns:
        0 on success (warm or cold), 1 on any provisioning failure.
    """
    parser = argparse.ArgumentParser(
        prog="provision_arm_blas.py",
        description=(
            "Provision pinned Debian arm64 static OpenBLAS/LAPACK, gfortran "
            "and gcc archives into a normalized, digest-validated tree."
        ),
    )
    parser.add_argument(
        "--dest",
        required=True,
        type=pathlib.Path,
        help="absolute destination directory for the normalized archive tree",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=_default_manifest_path(),
        help=(
            "pin manifest path; defaults to the repository manifest. Intended "
            "for tests and local troubleshooting only."
        ),
    )
    args = parser.parse_args(argv)
    try:
        record = provision(dest=args.dest, manifest_path=args.manifest)
    except ProvisioningError as error:
        print(f"provision-arm-blas: error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
