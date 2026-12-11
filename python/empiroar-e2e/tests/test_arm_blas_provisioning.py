"""Failure-first tests for the pinned ARM BLAS provisioning helper.

The helper (``.github/scripts/provision_arm_blas.py``) downloads
checksum-pinned Debian arm64 packages from immutable snapshot.debian.org
URLs, extracts them with ``dpkg-deb --extract`` (never ``apt`` or
maintainer scripts), and publishes a normalized tree of static archives
consumed through ``OPENBLAS_LIB_DIR``. These tests exercise the real
production module with zero network and no real debs:

- ``dpkg-deb`` is faked through PATH; the fake materializes fixture trees
  from a JSON spec so symlink shapes can be varied per test.
- The HTTPS boundary is the single private seam ``_open_https``; tests
  monkeypatch it in-process, which is why the retry budget constants are
  read at call time (see the helper docstring).

Retained regressions: malformed pins/architecture rejection, bounded
retry/exhaustion, checksum mismatch before extraction, extraction and
missing-archive failure, symlink containment, corrupt-cache re-provisioning
and cold/warm fingerprint behavior, plus the provisioning action's cache and
output contract. The real helper run on Linux hosts is recorded as session
evidence, not as part of ``just py-test``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import pathlib
import sys
from contextlib import redirect_stderr
from typing import Any

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _REPO_ROOT / ".github" / "scripts"
_ACTION_DIR = _REPO_ROOT / ".github" / "actions" / "provision-arm-blas"

# The production module lives outside any Python package (it is a CI helper
# script), so it is imported by path, the same approach sibling tests use
# for their local helper modules.
sys.path.insert(0, str(_SCRIPTS_DIR))

import provision_arm_blas  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture world: fake pins manifest, fake dpkg-deb, fake HTTPS downloads
# ---------------------------------------------------------------------------

_FAKE_PACKAGE_VERSIONS = {
    "libopenblas-pthread-dev": "0.3.21+ds-4",
    "libgfortran-12-dev": "12.2.0-14+deb12u1",
    "libgcc-12-dev": "12.2.0-14+deb12u1",
}

# URL host is deliberately unresolvable so an accidental cold run inside a
# test fails fast instead of touching the network.
_FAKE_URLS = {
    "libopenblas-pthread-dev": (
        "https://example.invalid/pool/main/o/openblas/"
        "libopenblas-pthread-dev_0.3.21+ds-4_arm64.deb"
    ),
    "libgfortran-12-dev": (
        "https://example.invalid/pool/main/g/gcc-12/"
        "libgfortran-12-dev_12.2.0-14+deb12u1_arm64.deb"
    ),
    "libgcc-12-dev": (
        "https://example.invalid/pool/main/g/gcc-12/"
        "libgcc-12-dev_12.2.0-14+deb12u1_arm64.deb"
    ),
}

_FAKE_DEB_BYTES = {
    "libopenblas-pthread-dev": b"fake-openblas-deb-bytes",
    "libgfortran-12-dev": b"fake-libgfortran-deb-bytes",
    "libgcc-12-dev": b"fake-libgcc-deb-bytes",
}

# Normalized archive names -> the bytes the fake dpkg-deb materializes as
# the real files inside each fake deb. The libopenblas shape mirrors the
# actual Debian package: `libopenblas.a` is a symlink to
# `libopenblasp-r0.3.21.a`, and the helper must dereference it.
_FAKE_ARCHIVE_BYTES = {
    "libopenblas.a": b"openblas-static-archive-bytes",
    "libgfortran.a": b"gfortran-static-archive-bytes",
    "libgcc.a": b"libgcc-static-archive-bytes",
}

_FAKE_PACKAGE_FILES = {
    "libopenblas-pthread-dev": {
        "/usr/lib/aarch64-linux-gnu/openblas-pthread/libopenblas.a": "libopenblas.a",
        "/usr/share/doc/libopenblas-pthread-dev/copyright": (
            "notice:libopenblas-pthread-dev"
        ),
    },
    "libgfortran-12-dev": {
        "/usr/lib/gcc/aarch64-linux-gnu/12/libgfortran.a": "libgfortran.a",
    },
    "libgcc-12-dev": {
        "/usr/lib/gcc/aarch64-linux-gnu/12/libgcc.a": "libgcc.a",
    },
}

_OPENBLAS_COPYRIGHT = "OpenBLAS BSD-3-Clause license notice\n"
_THIRD_PARTY_NOTICES = "Third-party notices for ARM BLAS provisioning\n"

# The default fake extraction spec, keyed by package name. Symlink targets
# may be relative (in-tree) or absolute (used by the escape test).
_DEFAULT_SPEC: dict[str, list[dict[str, str]]] = {
    "libopenblas-pthread-dev": [
        {
            "op": "file",
            "path": "/usr/lib/aarch64-linux-gnu/openblas-pthread/"
            "libopenblasp-r0.3.21.a",
            "content": "openblas-static-archive-bytes",
        },
        {
            "op": "symlink",
            "path": "/usr/lib/aarch64-linux-gnu/openblas-pthread/libopenblas.a",
            "target": "libopenblasp-r0.3.21.a",
        },
        {
            "op": "file",
            "path": "/usr/share/doc/libopenblas-pthread-dev/copyright",
            "content": _OPENBLAS_COPYRIGHT,
        },
    ],
    "libgfortran-12-dev": [
        {
            "op": "file",
            "path": "/usr/lib/gcc/aarch64-linux-gnu/12/libgfortran.a",
            "content": "gfortran-static-archive-bytes",
        },
    ],
    "libgcc-12-dev": [
        {
            "op": "file",
            "path": "/usr/lib/gcc/aarch64-linux-gnu/12/libgcc.a",
            "content": "libgcc-static-archive-bytes",
        },
    ],
}


@dataclasses.dataclass
class FakeWorld:
    """A self-contained offline provisioning fixture.

    ``manifest_path`` points at a pins.json matching the real schema, with
    the deb fixture bytes hashed in, so the download verification path is
    exercised against real digests. ``install_downloads`` swaps the HTTPS
    seam for an in-memory recorder.
    """

    root: pathlib.Path
    manifest_path: pathlib.Path
    bin_dir: pathlib.Path
    dpkg_log: pathlib.Path
    spec_path: pathlib.Path
    downloads: list[str]

    def install_downloads(
        self, monkeypatch: pytest.MonkeyPatch, *, fail_times: int = 0
    ) -> None:
        """Replace the helper's HTTPS seam with the fixture bytes.

        ``fail_times`` makes the first that many calls raise a transient
        OSError so the bounded retry loop is observable without sleeps.
        URLs are matched by package filename pattern rather than exact
        string so pin-bump variants of the manifest still resolve.
        """

        state = {"failures_left": fail_times}

        def fake_open_https(url: str, timeout: float) -> io.BytesIO:
            self.downloads.append(url)
            if state["failures_left"] > 0:
                state["failures_left"] -= 1
                raise OSError(f"simulated transient network failure for {url}")
            for package in _FAKE_PACKAGE_VERSIONS:
                if url == _FAKE_URLS[package] or (
                    f"/{package}_" in url and url.endswith("_arm64.deb")
                ):
                    return io.BytesIO(_FAKE_DEB_BYTES[package])
            raise OSError(f"no fixture bytes for url {url}")

        monkeypatch.setattr(provision_arm_blas, "_open_https", fake_open_https)

    def forbid_downloads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make any download attempt fail the test loudly."""

        def no_network(url: str, timeout: float) -> io.BytesIO:
            raise AssertionError(f"download attempted for {url}; path must be offline")

        monkeypatch.setattr(provision_arm_blas, "_open_https", no_network)

    def dpkg_calls(self) -> list[list[str]]:
        """Parsed argv of every fake dpkg-deb invocation so far."""
        if not self.dpkg_log.exists():
            return []
        return [json.loads(line) for line in self.dpkg_log.read_text().splitlines()]

    def set_dpkg_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Point the fake dpkg-deb at this world's spec, log, and PATH."""
        monkeypatch.setenv("FAKE_DPKG_LOG", str(self.dpkg_log))
        monkeypatch.setenv("FAKE_DPKG_SPEC", str(self.spec_path))
        # The fake dpkg-deb shadows the real binary through PATH, the same
        # trick the gcloud storage test uses.
        monkeypatch.setenv("PATH", f"{self.bin_dir}{os.pathsep}{os.environ['PATH']}")


def _fake_dpkg_deb_script() -> str:
    """The fake dpkg-deb: a spec-driven extractor with failure knobs.

    The failure knobs (``FAKE_DPKG_FAIL``, absolute symlink targets in the
    spec) belong to this test double, not to the production helper:
    production code must stay free of test hooks.
    """
    return '''#!/usr/bin/env python3
"""Test double for dpkg-deb; materializes a fixture tree from a JSON spec."""
import json
import os
import pathlib
import sys

with pathlib.Path(os.environ["FAKE_DPKG_LOG"]).open("a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")

if os.environ.get("FAKE_DPKG_FAIL"):
    print("fake dpkg-deb: extraction failed", file=sys.stderr)
    sys.exit(1)

if len(sys.argv) != 4 or sys.argv[1] != "--extract":
    print(f"fake dpkg-deb: unexpected argv {sys.argv}", file=sys.stderr)
    sys.exit(2)

deb_path, out_dir = sys.argv[2], sys.argv[3]
package = pathlib.Path(deb_path).name.split("_")[0]
spec = json.loads(pathlib.Path(os.environ["FAKE_DPKG_SPEC"]).read_text())
for entry in spec.get(package, []):
    target = pathlib.Path(out_dir + entry["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    if entry["op"] == "file":
        target.write_bytes(entry["content"].encode())
    else:
        target.symlink_to(entry["target"])
print(f"extracted {package}")
'''


def make_world(
    tmp_path: pathlib.Path,
    *,
    spec_packages: dict[str, list[dict[str, str]]] | None = None,
    include_notice_doc: bool = True,
) -> FakeWorld:
    """Build the offline world: manifest, fake dpkg-deb binary, spec file."""
    root = tmp_path / "world"
    action_dir = root / "provision-arm-blas"
    bin_dir = root / "bin"
    action_dir.mkdir(parents=True)
    bin_dir.mkdir()

    packages: list[dict[str, Any]] = []
    for name, version in _FAKE_PACKAGE_VERSIONS.items():
        deb_bytes = _FAKE_DEB_BYTES[name]
        packages.append(
            {
                "name": name,
                "version": version,
                "architecture": "arm64",
                "url": _FAKE_URLS[name],
                "size": len(deb_bytes),
                "sha256": hashlib.sha256(deb_bytes).hexdigest(),
                "source_package": "openblas" if "openblas" in name else "gcc-12",
                "files": dict(_FAKE_PACKAGE_FILES[name]),
                "provenance": {
                    "suite": "bookworm",
                    "archive_timestamp": "20990101T000000Z",
                },
            }
        )

    manifest_path = action_dir / "pins.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "arm-blas-pins-v1",
                "architecture": "arm64",
                "packages": packages,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if include_notice_doc:
        (action_dir / "THIRD_PARTY_NOTICES.md").write_text(
            _THIRD_PARTY_NOTICES, encoding="utf-8"
        )

    spec_path = root / "dpkg-spec.json"
    spec_path.write_text(
        json.dumps(spec_packages if spec_packages is not None else _DEFAULT_SPEC),
        encoding="utf-8",
    )
    dpkg_deb = bin_dir / "dpkg-deb"
    dpkg_deb.write_text(_fake_dpkg_deb_script(), encoding="utf-8")
    dpkg_deb.chmod(0o755)

    return FakeWorld(
        root=root,
        manifest_path=manifest_path,
        bin_dir=bin_dir,
        dpkg_log=root / "dpkg-calls.log",
        spec_path=spec_path,
        downloads=[],
    )


def write_manifest_from(
    world: FakeWorld,
    tmp_path: pathlib.Path,
    mutate: dict[str, Any],
) -> pathlib.Path:
    """Write a variant manifest next to a fresh notice doc and return it.

    ``mutate`` is merged into each package record keyed by package name, or
    into the top level under the reserved key ``__top__``.
    """
    manifest = json.loads(world.manifest_path.read_text(encoding="utf-8"))
    top_mutation = mutate.pop("__top__", {})
    for package in manifest["packages"]:
        if package["name"] in mutate:
            package.update(mutate.pop(package["name"]))
    manifest.update(top_mutation)
    variant_dir = tmp_path / "variant"
    variant_dir.mkdir(exist_ok=True)
    (variant_dir / "THIRD_PARTY_NOTICES.md").write_text(
        _THIRD_PARTY_NOTICES, encoding="utf-8"
    )
    variant = variant_dir / "pins.json"
    variant.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return variant


def provision_quietly(
    monkeypatch: pytest.MonkeyPatch,
    world: FakeWorld,
    dest: pathlib.Path,
    manifest: pathlib.Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Run the production orchestrator in-process, capturing stderr text."""
    world.set_dpkg_environment(monkeypatch)
    monkeypatch.setattr(provision_arm_blas, "DOWNLOAD_RETRY_DELAY_SECONDS", 0.0)
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        record = provision_arm_blas.provision(
            dest=dest, manifest_path=manifest or world.manifest_path
        )
    return record, stderr.getvalue()


def _expected_files_record() -> dict[str, str]:
    """The digest map the published tree must carry for the fake archives."""
    return {
        "lib/libopenblas.a": hashlib.sha256(
            _FAKE_ARCHIVE_BYTES["libopenblas.a"]
        ).hexdigest(),
        "lib/libgfortran.a": hashlib.sha256(
            _FAKE_ARCHIVE_BYTES["libgfortran.a"]
        ).hexdigest(),
        "lib/libgcc.a": hashlib.sha256(_FAKE_ARCHIVE_BYTES["libgcc.a"]).hexdigest(),
        "notices/libopenblas-pthread-dev/copyright": hashlib.sha256(
            _OPENBLAS_COPYRIGHT.encode()
        ).hexdigest(),
        "notices/THIRD_PARTY_NOTICES.md": hashlib.sha256(
            _THIRD_PARTY_NOTICES.encode()
        ).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ({"__top__": {"schema": "v0"}}, "schema"),
        ({"__top__": {"architecture": "amd64"}}, "architecture"),
        ({"libgcc-12-dev": {"architecture": "amd64"}}, "architecture"),
        ({"libgcc-12-dev": {"sha256": "not-a-sha256"}}, "sha256"),
        (
            {
                "libgcc-12-dev": {
                    "url": "http://example.invalid/pool/"
                    "libgcc-12-dev_12.2.0-14+deb12u1_arm64.deb"
                }
            },
            "https",
        ),
        (
            {
                # A URL naming a different version than the record's fields
                # would silently pin the wrong bytes.
                "libgcc-12-dev": {
                    "url": "https://example.invalid/pool/main/g/gcc-12/"
                    "libgcc-12-dev_12.2.0-14_arm64.deb"
                }
            },
            "filename",
        ),
    ],
)
def test_rejects_malformed_pin_fields(
    tmp_path: pathlib.Path, mutate: dict[str, Any], match: str
) -> None:
    world = make_world(tmp_path)
    variant = write_manifest_from(world, tmp_path, mutate)

    with pytest.raises(provision_arm_blas.ProvisioningError, match=match):
        provision_arm_blas.load_pins(variant)


def test_rejects_invalid_archive_notice_and_size_layouts(
    tmp_path: pathlib.Path,
) -> None:
    """Surgical manifest edits the merge helper cannot express: only the
    three agreed static archives may be normalized (once each, all
    required), the size field is mandatory, and the notice document must
    sit next to the manifest."""
    world = make_world(tmp_path)

    def surgical(mutate: Any) -> pathlib.Path:
        manifest = json.loads(world.manifest_path.read_text(encoding="utf-8"))
        mutate(manifest)
        variant_dir = tmp_path / "surgical"
        variant_dir.mkdir(exist_ok=True)
        variant = variant_dir / "pins.json"
        variant.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        (variant_dir / "THIRD_PARTY_NOTICES.md").write_text(
            _THIRD_PARTY_NOTICES, encoding="utf-8"
        )
        return variant

    def package(manifest: dict[str, Any], name: str) -> dict[str, Any]:
        return next(p for p in manifest["packages"] if p["name"] == name)

    def replace_libgcc_files(files: dict[str, str]) -> Any:
        return lambda manifest: package(manifest, "libgcc-12-dev").__setitem__(
            "files", files
        )

    def rename_gfortran_role_to_libgcc(manifest: dict[str, Any]) -> None:
        files = package(manifest, "libgfortran-12-dev")["files"]
        for path, role in files.items():
            if role == "libgfortran.a":
                files[path] = "libgcc.a"

    scenarios: list[tuple[Any, str]] = [
        # Only the three agreed static archives may be normalized.
        (
            replace_libgcc_files(
                {"/usr/lib/gcc/aarch64-linux-gnu/12/libgcc.a": "libquadmath.a"}
            ),
            "libquadmath.a",
        ),
        # Each archive exactly once across the whole manifest.
        (rename_gfortran_role_to_libgcc, "libgcc.a"),
        # All three static archives are required for the layout to be valid
        # (a notice-only mapping is well-formed but incomplete).
        (
            replace_libgcc_files(
                {"/usr/share/doc/libgcc-12-dev/copyright": "notice:libgcc-12-dev"}
            ),
            "libgcc.a",
        ),
        # The size field is mandatory.
        (lambda manifest: package(manifest, "libgcc-12-dev").pop("size"), "size"),
    ]
    for mutate, match in scenarios:
        with pytest.raises(provision_arm_blas.ProvisioningError, match=match):
            provision_arm_blas.load_pins(surgical(mutate))

    # The notice document is part of the provisioning contract, not optional.
    bare = make_world(tmp_path / "bare", include_notice_doc=False)
    with pytest.raises(
        provision_arm_blas.ProvisioningError, match="THIRD_PARTY_NOTICES"
    ):
        provision_arm_blas.load_pins(bare.manifest_path)


def test_committed_manifest_matches_contract() -> None:
    """The checked-in pins.json must stay valid and pinned to
    snapshot.debian.org."""
    pins = provision_arm_blas.load_pins(_ACTION_DIR / "pins.json")

    assert pins.architecture == "arm64"
    assert {pin.name for pin in pins.packages} == set(_FAKE_PACKAGE_VERSIONS)
    roles: list[str] = []
    for pin in pins.packages:
        assert pin.url.startswith("https://snapshot.debian.org/archive/debian/")
        assert "/pool/main/" in pin.url
        assert pin.size > 0
        roles.extend(
            role for role in pin.files.values() if not role.startswith("notice:")
        )
    assert sorted(roles) == ["libgcc.a", "libgfortran.a", "libopenblas.a"]


def test_fingerprint_keys_on_manifest_bytes_and_layout(
    tmp_path: pathlib.Path,
) -> None:
    """The cache fingerprint is a pure function of the manifest bytes plus
    the layout version: identical bytes are stable, and either input
    changing must change the key downstream caches use."""
    manifest_bytes = make_world(tmp_path).manifest_path.read_bytes()

    baseline = provision_arm_blas.compute_fingerprint(manifest_bytes)
    assert baseline == provision_arm_blas.compute_fingerprint(manifest_bytes)
    assert len(baseline) == 64
    assert provision_arm_blas.compute_fingerprint(manifest_bytes + b"\n") != baseline
    assert (
        provision_arm_blas.compute_fingerprint(
            manifest_bytes, layout_version="layout-v2"
        )
        != baseline
    )


# ---------------------------------------------------------------------------
# Download verification and bounded retry
# ---------------------------------------------------------------------------


def test_retries_transient_failures_then_exhausts_with_diagnostics(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The download loop is bounded: transient failures are retried a fixed
    number of times and then surface the attempt count with the underlying
    cause, instead of hanging or looping forever."""
    world = make_world(tmp_path)
    monkeypatch.setattr(provision_arm_blas, "DOWNLOAD_RETRY_DELAY_SECONDS", 0.0)

    target = tmp_path / "downloads" / "libgcc.deb"
    target.parent.mkdir()

    world.install_downloads(monkeypatch, fail_times=2)
    provision_arm_blas._download_to_file(_FAKE_URLS["libgcc-12-dev"], target)
    assert target.read_bytes() == _FAKE_DEB_BYTES["libgcc-12-dev"]

    world.downloads.clear()
    world.install_downloads(monkeypatch, fail_times=10**9)
    with pytest.raises(provision_arm_blas.ProvisioningError, match="libgcc") as excinfo:
        provision_arm_blas._download_to_file(_FAKE_URLS["libgcc-12-dev"], target)
    assert len(world.downloads) == provision_arm_blas.DOWNLOAD_ATTEMPTS
    assert str(provision_arm_blas.DOWNLOAD_ATTEMPTS) in str(excinfo.value)
    assert "simulated transient network failure" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Cold provisioning: staging, extraction, normalization, atomic publish
# ---------------------------------------------------------------------------


def _provision_dest(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "arm-blas"


def test_cold_provision_publishes_the_normalized_layout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end offline provisioning: fake download + fake extraction.

    Asserts the published contract: dereferenced real-file archives (the
    openblas symlink must be resolved), preserved notices, the provenance
    marker and record digests, the exactly-normalized tree layout, and one
    download + one extraction per pinned package.
    """
    world = make_world(tmp_path)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)

    record, _ = provision_quietly(monkeypatch, world, dest)

    assert record["status"] == "provisioned"
    assert record["lib_dir"] == str(dest / "lib")
    assert pathlib.Path(record["lib_dir"]).is_absolute()
    assert record["provenance_file"] == str(dest / "provisioned.json")

    for name, content in _FAKE_ARCHIVE_BYTES.items():
        archive = dest / "lib" / name
        assert archive.is_file() and not archive.is_symlink()
        assert archive.read_bytes() == content
    assert (
        dest / "notices" / "libopenblas-pthread-dev" / "copyright"
    ).read_text() == _OPENBLAS_COPYRIGHT
    assert (dest / "notices" / "THIRD_PARTY_NOTICES.md").read_text() == (
        _THIRD_PARTY_NOTICES
    )

    provisioned = json.loads((dest / "provisioned.json").read_text(encoding="utf-8"))
    assert provisioned["fingerprint"] == record["fingerprint"]
    assert record["files"] == _expected_files_record()

    # The published tree contains exactly the normalized layout: no staging
    # leftovers, downloads, or raw extraction directories.
    assert sorted(child.name for child in dest.iterdir()) == [
        "lib",
        "notices",
        "provisioned.json",
    ]
    assert world.downloads == [_FAKE_URLS[name] for name in _FAKE_PACKAGE_VERSIONS]
    assert len(world.dpkg_calls()) == 3


def test_cold_provision_rejects_checksum_mismatch_before_extraction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes that do not match the pin must fail before any extraction
    happens, and nothing may be published."""
    world = make_world(tmp_path)

    def wrong_bytes(url: str, timeout: float) -> io.BytesIO:
        world.downloads.append(url)
        return io.BytesIO(b"attacker-controlled bytes")

    monkeypatch.setattr(provision_arm_blas, "_open_https", wrong_bytes)
    dest = _provision_dest(tmp_path)

    with pytest.raises(
        provision_arm_blas.ProvisioningError, match="libopenblas-pthread-dev"
    ):
        provision_quietly(monkeypatch, world, dest)

    assert not dest.exists()
    assert world.dpkg_calls() == []


def test_cold_provision_surfaces_extraction_failure_and_cleans_staging(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing dpkg-deb must surface its stderr, publish nothing, and
    leave no staging directory behind."""
    world = make_world(tmp_path)
    world.install_downloads(monkeypatch)
    monkeypatch.setenv("FAKE_DPKG_FAIL", "1")
    dest = _provision_dest(tmp_path)

    with pytest.raises(
        provision_arm_blas.ProvisioningError, match="dpkg-deb"
    ) as excinfo:
        provision_quietly(monkeypatch, world, dest)

    assert "fake dpkg-deb: extraction failed" in str(excinfo.value)
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == [world.root]


def test_cold_provision_fails_on_missing_expected_archive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extraction that does not produce every pinned archive must fail
    naming the missing library and the package that should carry it."""
    spec = {
        name: [e for e in entries if "libgcc" not in e["path"]]
        for name, entries in _DEFAULT_SPEC.items()
    }
    world = make_world(tmp_path, spec_packages=spec)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)

    with pytest.raises(
        provision_arm_blas.ProvisioningError, match="libgcc.a"
    ) as excinfo:
        provision_quietly(monkeypatch, world, dest)

    assert "libgcc-12-dev" in str(excinfo.value)
    assert not dest.exists()


def test_cold_provision_rejects_symlink_escape_outside_extraction_tree(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package whose archive symlink points outside the extraction tree
    must be rejected (containment), with nothing published."""
    outside = tmp_path / "outside.a"
    outside.write_bytes(b"outside tree")
    spec = json.loads(json.dumps(_DEFAULT_SPEC))
    for entry in spec["libgfortran-12-dev"]:
        entry["target"] = str(outside)
        entry["op"] = "symlink"
    world = make_world(tmp_path, spec_packages=spec)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)

    with pytest.raises(provision_arm_blas.ProvisioningError, match="symlink"):
        provision_quietly(monkeypatch, world, dest)

    assert not dest.exists()


# ---------------------------------------------------------------------------
# Warm cache: digest validation and re-provisioning
# ---------------------------------------------------------------------------


def test_warm_hit_skips_download_and_extraction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree whose recorded digests still match is a cache hit: no
    download, no extraction, same published record."""
    world = make_world(tmp_path)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)
    first, _ = provision_quietly(monkeypatch, world, dest)

    world.forbid_downloads(monkeypatch)
    second, stderr = provision_quietly(monkeypatch, world, dest)

    assert second["status"] == "cache-hit"
    assert second["fingerprint"] == first["fingerprint"]
    assert second["files"] == first["files"]
    assert second["lib_dir"] == first["lib_dir"]
    assert len(world.dpkg_calls()) == 3
    assert "cache-hit" in stderr


def test_warm_corrupted_archive_reprovisions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupted normalized file must be rejected, never accepted, and
    the tree re-provisioned from scratch."""
    world = make_world(tmp_path)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)
    first, _ = provision_quietly(monkeypatch, world, dest)

    (dest / "lib" / "libgfortran.a").write_bytes(b"corrupted archive bytes")

    second, stderr = provision_quietly(monkeypatch, world, dest)

    assert "digest mismatch" in stderr
    assert second["status"] == "provisioned"
    assert second["fingerprint"] == first["fingerprint"]
    assert (dest / "lib" / "libgfortran.a").read_bytes() == _FAKE_ARCHIVE_BYTES[
        "libgfortran.a"
    ]


def test_warm_pin_change_reprovisions_with_new_fingerprint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pin change must invalidate an existing tree even at the same
    destination path: the fingerprint is what downstream caches key on."""
    world = make_world(tmp_path)
    world.install_downloads(monkeypatch)
    dest = _provision_dest(tmp_path)
    first, _ = provision_quietly(monkeypatch, world, dest)

    bumped = write_manifest_from(
        world,
        tmp_path,
        {
            "libopenblas-pthread-dev": {
                "version": "0.3.21+ds-5",
                "url": (
                    "https://example.invalid/pool/main/o/openblas/"
                    "libopenblas-pthread-dev_0.3.21+ds-5_arm64.deb"
                ),
            }
        },
    )
    second, _ = provision_quietly(monkeypatch, world, dest, manifest=bumped)

    assert second["status"] == "provisioned"
    assert second["fingerprint"] != first["fingerprint"]
    assert (dest / "lib" / "libopenblas.a").read_bytes() == _FAKE_ARCHIVE_BYTES[
        "libopenblas.a"
    ]


# ---------------------------------------------------------------------------
# Composite action contract
# ---------------------------------------------------------------------------


def test_provision_action_cache_and_outputs_contract() -> None:
    """The provisioning action's cache key must change when the pins
    manifest or the helper change (no restore-keys fallback that could
    restore a stale tree), and its declared outputs are the linkage
    contract downstream steps read."""
    import yaml

    action = yaml.safe_load((_ACTION_DIR / "action.yml").read_text(encoding="utf-8"))
    steps = {s["name"]: s for s in action["runs"]["steps"]}

    restore = steps["Restore provisioned ARM BLAS archives"]
    # The inline "# v6.1.0" comment is stripped by YAML parsing; the assertion
    # pins the exact commit SHA used by every other cache call site.
    assert restore["uses"] == "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
    key = restore["with"]["key"]
    assert "hashFiles(" in key
    assert "'.github/actions/provision-arm-blas/pins.json'" in key
    assert "'.github/scripts/provision_arm_blas.py'" in key
    assert "aarch64-unknown-linux-gnu" in key
    assert "restore-keys" not in restore["with"]
    assert restore["with"]["path"] == (
        "~/.cache/empiroar-arm-blas/aarch64-unknown-linux-gnu"
    )

    provision = steps["Provision ARM BLAS static archives"]
    assert "provision_arm_blas.py" in provision["run"]
    assert "OPENBLAS_LIB_DIR" in provision["run"]
    assert "OPENBLAS_PROVISION_ID" in provision["run"]
    assert set(action["outputs"]) == {"lib-dir", "fingerprint"}
