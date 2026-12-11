#!/usr/bin/env python3
"""Focused smoke check for built ARM release artifacts.

Given the *exact* CLI binary and wheel directory a native ARM Ubuntu 24.04
release build produced, this script verifies on a clean ARM Ubuntu 22.04
(glibc 2.35, no system BLAS) that the artifacts actually work:

1. Preflight the runtime: ``aarch64``, ``glibc 2.35`` exactly, zero system
   OpenBLAS/LAPACK/Fortran libraries *before* any Python dependency is
   installed (NumPy later bundles its own private, hashed BLAS inside
   site-packages -- deliberately outside ``ldconfig``'s view, which is why the
   preflight runs first).
2. Inspect ELF headers of the binary and of every native extension inside the
   selected wheels: machine ``AArch64``, ``DT_NEEDED`` limited to the OS
   runtime (no BLAS/LAPACK/Fortran/quadmath/compiler-runtime leak), GLIBC
   symbol requirements <= 2.35, no build-directory RPATH, every needed library
   resolved by ``ldd``.
3. Run the CLI's ``--version``.
4. Select exactly the two native wheels by distribution name and platform tag
   (never a ``empiroar-*.whl`` glob, which also matches the five sibling
   pure-Python distributions), install them with **normal dependency
   resolution** plus NumPy and the test-only msprime, and require ``pip check``
   to pass.
5. Exercise the installed wheels in fresh subprocesses: the planted-beta OLS
   fixture (mirrors ``python/empiroar-testkit/tests/pheno_assoc_inputs.py``
   through the public ``PhenoAssocConfig.run`` API) in both import
   orders -- NumPy first and extension first -- plus a NumPy matrix operation
   in both orders, and the seeded tiny simulation fixture/invariants from
   ``python/empiroar-simulation/tests/test_smoke_end_to_end.py``.
6. Verify the third-party notices ship inside the actual wheel as a PEP 639
   license file (a ``License-File`` in ``METADATA``, the member under
   ``.dist-info/licenses/``, and the installed distribution's copy), pinned to
   the component digests of the static ARM bundle.

This is a focused subprocess smoke check, not a verification framework: it
never builds anything, never downloads libraries, and does not silently
substitute checks. Output is a human-readable log on stdout plus a JSON
evidence record via ``--json``.

Usage (inside a clean ARM Ubuntu 22.04 runtime container with python3, venv
and binutils installed)::

    python3 .github/scripts/smoke_arm_artifacts.py \\
        --binary /path/empiroar \\
        --wheel-dir /path/dist/empiroar \\
        --venv /opt/venv \\
        --json smoke-report.json

The ``--phase`` arguments are internal: the parent process re-executes this
script under the freshly populated virtualenv's interpreter so each
import-order and simulation check runs in a pristine subprocess.
"""

from __future__ import annotations

import argparse
import dataclasses
import email.parser
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

# The runtime contract this smoke check enforces: artifacts built with the
# aarch64-unknown-linux-gnu.2.35 Zig target must run on glibc 2.35 with no
# system BLAS. The build host (Ubuntu 24.04) has glibc 2.39; the .2.35 Zig
# suffix, not the host, sets this floor.
EXPECTED_RUNTIME_GLIBC = "2.35"
EXPECTED_MACHINE = "aarch64"
EXPECTED_ELF_MACHINE = "AArch64"

# OS runtime shared libraries an ARM artifact may need. Anything else in
# DT_NEEDED is either a forbidden BLAS/Fortran leak or an unexpected entry a
# human must look at -- both fail the check rather than wave through.
_OS_RUNTIME_NEEDED = frozenset(
    {
        "libc.so.6",
        "libm.so.6",
        "librt.so.1",
        "libpthread.so.0",
        "libdl.so.2",
        "libresolv.so.2",
        "libutil.so.1",
        "libatomic.so.1",
        "ld-linux-aarch64.so.1",
        "ld-linux-aarch64.so.2",
    }
)

# The static ARM design must not depend on any of these as shared libraries:
# the provisioned OpenBLAS/LAPACK, gfortran and gcc archives are linked
# statically, so a dynamic entry here is a linkage defect, not a configuration.
_FORBIDDEN_NEEDED_PATTERN = re.compile(
    r"openblas|lapack|blas|gfortran|quadmath|gcc_s|libgomp|libmkl|intel"
)

# RPATH/RUNPATH entries referencing build machinery must never ship in an
# artifact; $ORIGIN-relative entries (the legitimate bundled-library shape)
# are allowed.
_BUILD_DIR_RPATH_MARKERS = (
    "/src",
    "/scratch",
    "/build",
    "/tmp",
    "/repo-git",
    "/opt/venv",
    "target/",
)

# ldconfig-listed libraries that must be absent from the runtime before the
# wheels are installed (the runtime proves the artifacts need no system BLAS).
_SYSTEM_BLAS_PATTERN = re.compile(r"lib(?:openblas|lapack|blas|gfortran|quadmath)")

# The two native distributions this smoke check installs and exercises. Wheel
# filenames normalize dashes to underscores, and every sibling distribution
# shares the ``empiroar`` prefix, so selection compares PEP 503-normalized
# distribution names instead of globbing.
CORE_DISTRIBUTION = "empiroar"
SIMULATION_DISTRIBUTION = "empiroar-simulation"

# Import orders exercised for the statically linked core wheel: symbols the
# extension exports are in place before (extension-first) or after (numpy-
# first) NumPy's own linear algebra loads.
_IMPORT_ORDERS = ("numpy-first", "extension-first")

# Bounded subprocess timeouts (seconds). Long enough for a 2-vCPU ARM runner
# with cold caches, short enough that a hang fails the check instead of the
# operator's patience.
VERSION_TIMEOUT = 60
VENV_CREATE_TIMEOUT = 300
PIP_INSTALL_TIMEOUT = 1800
PIP_CHECK_TIMEOUT = 300
PHASE_TIMEOUT = 900
TOOL_TIMEOUT = 60

# The planted signal in the OLS fixture: qt = 1 + 2*signal + 0.5*age + noise,
# mirroring python/empiroar-testkit/tests/pheno_assoc_inputs.py so the expected
# covariate-adjusted beta is 2.0 +/- 0.2 (the repository test's tolerance).
OLS_EXPECTED_BETA = 2.0
OLS_BETA_TOLERANCE = 0.2

# The third-party notice trail that must ship inside the distributed wheel,
# pinned to the static ARM bundle's component digests (see
# THIRD_PARTY_NOTICES.md at the repository root and
# .github/actions/provision-arm-blas/pins.json). It ships as a PEP 639 license
# file, so the wheel member sits under ``<dist-info>/licenses/``.
NOTICE_NAME = "THIRD_PARTY_NOTICES.md"
NOTICE_MEMBER = f"<dist-info>/licenses/{NOTICE_NAME}"
# The Cargo crates' license texts ship in both wheels, as a second PEP 639 license
# file; the marker is the heading of the generated THIRD_PARTY_LICENSES.md.
LICENSES_NAME = "THIRD_PARTY_LICENSES.md"
LICENSES_MARKER = "# Third-party licenses"
NOTICE_MARKERS = (
    "Third-party notices for empiroar",
    "Upstream-Name: OpenBLAS",
    "BSD-3-Clause",
    "GCC Runtime Library Exception 3.1",
    "0.3.21+ds-4",
    "c11a5e576b46322abdc0b3f199a622d28686637279db1d16ec1ba04ac22cec10",
    "2e1204a2c2345e6adb112b0395a6690159d13146722abfbe1a779ff405f3bd45",
    "c83d28b7c3397c25f15ae17783fce78716a3d7cd415940940cc2af8dc4db8d6d",
)

# The seeded simulation fixture (SAMPLES/SEQUENCE_LENGTH/POPULATION_SIZE and
# the seeds) mirrors python/empiroar-simulation/tests/test_smoke_end_to_end.py
# exactly so the invariants it asserts are the repository's own.
SIMULATION_SAMPLES = 6
SIMULATION_SEQUENCE_LENGTH = 20_000.0
SIMULATION_POPULATION_SIZE = 10_000


class SmokeError(RuntimeError):
    """A smoke-check failure with an actionable, human-readable message."""


# ---------------------------------------------------------------------------
# Pure parsing / validation logic (unit-tested offline)
# ---------------------------------------------------------------------------


def check_ols_beta(
    beta: float | None, *, tolerance: float = OLS_BETA_TOLERANCE
) -> None:
    """Assert the OLS run recovered the fixture's planted beta.

    The fixture plants ``qt = 1 + 2*prot_signal + 0.5*age + noise``; a beta
    outside the tolerance means the statically linked BLAS/LAPACK returned
    garbage rather than an error, which is exactly what this gate exists to
    catch.
    """
    if beta is None or not isinstance(beta, (int, float)) or not math.isfinite(beta):
        raise SmokeError(
            f"OLS produced no finite beta for the planted prot_signal signal: {beta!r}"
        )
    if abs(beta - OLS_EXPECTED_BETA) > tolerance:
        raise SmokeError(
            "OLS failed to recover the planted prot_signal beta: got "
            f"{beta}, expected {OLS_EXPECTED_BETA} +/- {tolerance}"
        )


def check_ols_result(payload: dict) -> None:
    """Validate one OLS phase payload: planted beta plus finite diagnostics."""
    check_ols_beta(payload.get("beta"))
    for key in ("r_adjusted", "predictor_sd", "response_sd"):
        if payload.get(key) is None:
            raise SmokeError(f"OLS diagnostics incomplete: {key} is missing")


def check_simulation_invariants(values: dict) -> None:
    """Validate the seeded simulation run's structural invariants.

    The reference pass, the ingest and the mask must agree on the plan
    (fingerprints), no rows may be lost between planning and writing, the
    reference must actually be used, and the rounded-position collisions the
    fixture plants must have been bumped (``bumped_sites >= 1``) rather than
    dropped. The exact bumped count is recorded as evidence but not pinned:
    it depends on msprime's RNG stream, and the collision itself is what the
    invariant is about.
    """
    required = (
        "individuals",
        "chrom",
        "rows",
        "plan_fingerprint",
        "reference_fingerprint",
        "ingest_fingerprint",
        "rows_written",
        "reference_used",
        "bumped_sites",
        "masked_rows_written",
    )
    missing = [key for key in required if key not in values]
    if missing:
        raise SmokeError(f"simulation result is missing fields: {missing}")
    if values["individuals"] != SIMULATION_SAMPLES:
        raise SmokeError(
            f"simulation individuals count {values['individuals']!r} != fixture "
            f"{SIMULATION_SAMPLES}"
        )
    if values["chrom"] != "chr1":
        raise SmokeError(f"simulation planned chromosome {values['chrom']!r} != chr1")
    if not values["rows"] > 0:
        raise SmokeError(
            "simulation planned zero rows; the seeded fixture must have rows"
        )
    fingerprints = {
        "plan": values["plan_fingerprint"],
        "reference": values["reference_fingerprint"],
        "ingest": values["ingest_fingerprint"],
    }
    if len(set(fingerprints.values())) != 1:
        raise SmokeError(
            f"simulation plan/reference/ingest fingerprints diverged: {fingerprints}"
        )
    if values["rows_written"] != values["rows"]:
        raise SmokeError(
            f"simulation wrote {values['rows_written']} rows but planned {values['rows']}"
        )
    if values["masked_rows_written"] != values["rows_written"]:
        raise SmokeError(
            f"simulation mask wrote {values['masked_rows_written']} rows but ingest "
            f"wrote {values['rows_written']}"
        )
    if values["reference_used"] is not True:
        raise SmokeError("simulation ingest did not use the reference pass")
    if not values["bumped_sites"] >= 1:
        raise SmokeError(
            "simulation reported no bumped collision sites; the seeded fractional-position "
            "fixture must collide and bump, not drop or reorder"
        )


@dataclasses.dataclass(frozen=True)
class WheelFilename:
    """The PEP 427 fields of a wheel filename.

    Attributes:
        distribution: PEP 503-normalized distribution name.
        version: version field.
        python_tag: python tag field (e.g. ``cp311`` or ``py3``).
        abi_tag: ABI tag field (e.g. ``abi3`` or ``none``).
        platform_tags: platform tag set (``.``-separated component expanded).
    """

    distribution: str
    version: str
    python_tag: str
    abi_tag: str
    platform_tags: tuple[str, ...]


def _normalize_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_wheel_filename(name: str) -> WheelFilename:
    """Parse a wheel filename into its PEP 427/503 fields."""
    stem = name.removesuffix(".whl")
    parts = stem.split("-")
    if len(parts) < 5:
        raise SmokeError(
            f"{name!r} is not a valid wheel filename (expected >= 5 '-' fields)"
        )
    return WheelFilename(
        distribution=_normalize_distribution(parts[0]),
        version="-".join(parts[1:-3]),
        python_tag=parts[-3],
        abi_tag=parts[-2],
        platform_tags=tuple(parts[-1].split(".")),
    )


def select_native_wheels(wheel_names: list[str]) -> tuple[str, str]:
    """Pick exactly the core and simulation native aarch64 wheels by name.

    Distribution names are compared after PEP 503 normalization, which is what
    keeps ``empiroar_viz``-style siblings from matching the core
    distribution. Both selections must be unambiguous, native (not ``any``)
    and ``aarch64``-tagged; anything else fails with the reason.
    """
    parsed = [(name, parse_wheel_filename(name)) for name in wheel_names]
    selected: dict[str, str] = {}
    for distribution in (CORE_DISTRIBUTION, SIMULATION_DISTRIBUTION):
        candidates = [
            (name, record)
            for name, record in parsed
            if record.distribution == distribution
        ]
        native = [
            (name, record)
            for name, record in candidates
            if any(tag != "any" for tag in record.platform_tags)
        ]
        aarch64 = [
            (name, record)
            for name, record in native
            if any(tag.endswith("aarch64") for tag in record.platform_tags)
        ]
        if not aarch64:
            if not native:
                raise SmokeError(
                    f"no native (non-'any') wheel for distribution {distribution!r} "
                    f"was found among {len(wheel_names)} wheel(s)"
                )
            tags_seen = ["/".join(record.platform_tags) for _, record in native]
            raise SmokeError(
                f"expected an aarch64 native wheel for {distribution!r}; found only "
                f"non-aarch64 native tags {tags_seen}"
            )
        if len(aarch64) > 1:
            raise SmokeError(
                f"ambiguous native wheel for distribution {distribution!r}: "
                f"{[name for name, _ in aarch64]}"
            )
        selected[distribution] = aarch64[0][0]
    return selected[CORE_DISTRIBUTION], selected[SIMULATION_DISTRIBUTION]


def parse_elf_machine(readelf_header_output: str) -> str:
    """Extract and validate the ELF machine from ``readelf -h`` output.

    Returns ``AArch64``; anything else (or a missing machine line) fails: a
    non-AArch64 artifact in this pipeline is a build-config defect.
    """
    match = re.search(r"^\s*Machine:\s*(.+?)\s*$", readelf_header_output, re.MULTILINE)
    if match is None:
        raise SmokeError("readelf header output is missing the 'Machine:' line")
    machine = match.group(1)
    if machine != EXPECTED_ELF_MACHINE:
        raise SmokeError(
            f"ELF machine is {machine!r}; expected {EXPECTED_ELF_MACHINE!r}"
        )
    return machine


def parse_dt_needed(readelf_dynamic_output: str) -> list[str]:
    """Extract ``DT_NEEDED`` shared-library names from ``readelf -d`` output."""
    return re.findall(
        r"\(NEEDED\)\s+Shared library:\s*\[([^\]]+)\]", readelf_dynamic_output
    )


def parse_rpath(readelf_dynamic_output: str) -> list[str]:
    """Extract RPATH/RUNPATH entries from ``readelf -d`` output.

    Entries are colon-separated lists, as in ``LD_LIBRARY_PATH``.
    """
    entries: list[str] = []
    for raw in re.findall(
        r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s*\[([^\]]+)\]",
        readelf_dynamic_output,
    ):
        entries.extend(entry.strip() for entry in raw.split(":") if entry.strip())
    return entries


def check_rpath_entries(entries: list[str]) -> None:
    """Reject RPATH/RUNPATH entries that reference build machinery.

    ``$ORIGIN``-relative entries are the one legitimate shape (a wheel
    bundling libraries next to the extension); absolute build-tree leakage
    breaks standalone execution on a clean runtime and is the defect this
    catches.
    """
    for entry in entries:
        if any(marker in entry for marker in _BUILD_DIR_RPATH_MARKERS):
            raise SmokeError(
                f"build-directory RPATH entry {entry!r} must not ship in an artifact"
            )


def check_dt_needed(needed: list[str]) -> None:
    """Validate the ``DT_NEEDED`` closure of an ARM artifact.

    Every entry must be part of the expected OS runtime set. Entries naming
    BLAS/LAPACK/Fortran/quadmath/compiler-runtime shared libraries fail with
    the static-design rationale; unknown non-OS entries fail too, so a new
    leak surfaces instead of passing silently.
    """
    for lib in needed:
        if _FORBIDDEN_NEEDED_PATTERN.search(lib):
            raise SmokeError(
                f"forbidden shared-library dependency {lib!r}: the ARM static design "
                "must not leak BLAS/LAPACK/Fortran/quadmath/compiler-runtime "
                "shared libraries"
            )
        if lib not in _OS_RUNTIME_NEEDED:
            raise SmokeError(
                f"unexpected DT_NEEDED entry {lib!r}: expected only the OS runtime "
                f"set {sorted(_OS_RUNTIME_NEEDED)}"
            )


def parse_glibc_needed_versions(readelf_version_info_output: str) -> list[str]:
    """Extract GLIBC version requirements from ``readelf -V`` output.

    Only the *version needs* section (``.gnu.version_r``) is consulted: that
    is where a binary declares which GLIBC_x.y symbol versions it requires.
    Version *definitions* also print ``Name:`` lines but carry the object's
    own identity, not its glibc floor.
    """
    versions: list[str] = []
    needs_chunks = readelf_version_info_output.split("Version needs section")
    for chunk in needs_chunks[1:]:
        versions.extend(re.findall(r"Name:\s*GLIBC_(\d+(?:\.\d+)?)", chunk))
    return versions


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def check_glibc_ceiling(
    versions: list[str], ceiling: str = EXPECTED_RUNTIME_GLIBC
) -> str | None:
    """Assert every GLIBC requirement is <= ``ceiling``; return the maximum.

    A requirement above the ceiling means the artifact cannot load on the
    glibc 2.35 runtime the manylinux_2_35 tag promises.
    """
    if not versions:
        return None
    ceiling_tuple = _version_tuple(ceiling)
    for version in versions:
        if _version_tuple(version) > ceiling_tuple:
            raise SmokeError(
                f"GLIBC symbol requirement {version} exceeds the {ceiling} ceiling"
            )
    return max(versions, key=_version_tuple)


def parse_glibc_version(getconf_output: str) -> str:
    """Extract the glibc version from ``getconf GNU_LIBC_VERSION`` output."""
    match = re.search(r"glibc\s+([0-9.]+)", getconf_output)
    if match is None:
        raise SmokeError(
            f"could not parse a glibc version from {getconf_output!r}; expected the "
            "'glibc X.Y' shape of getconf GNU_LIBC_VERSION"
        )
    return match.group(1)


def count_system_blas_libraries(ldconfig_output: str) -> int:
    """Count system BLAS/LAPACK/Fortran libraries in ``ldconfig -p`` output.

    Counted per *entry line*, not per pattern occurrence: an entry lists each
    library twice (the soname and its path), and the number that matters is
    how many distinct system libraries exist.
    """
    return sum(
        1 for line in ldconfig_output.splitlines() if _SYSTEM_BLAS_PATTERN.search(line)
    )


def ldd_resolved(ldd_output: str) -> bool:
    """Whether ``ldd`` resolved every needed library of an artifact."""
    return "not found" not in ldd_output and "cannot" not in ldd_output


def find_wheel_native_extensions(wheel_path: pathlib.Path) -> list[str]:
    """List the native extension members (``*.so``) inside a wheel."""
    with zipfile.ZipFile(wheel_path) as archive:
        members = sorted(name for name in archive.namelist() if name.endswith(".so"))
    if not members:
        raise SmokeError(
            f"{wheel_path.name}: no native extension (.so) found in the wheel"
        )
    return members


def verify_notice_text(text: str) -> None:
    """Assert the third-party notice carries the complete ARM bundle trail.

    ``NOTICE_MARKERS`` pins the notice to the static ARM bundle's component
    digest table, the verbatim OpenBLAS copyright header and the GCC runtime
    exception text, so a wheel shipping a stale or truncated notice fails.
    """
    for marker in NOTICE_MARKERS:
        if marker not in text:
            raise SmokeError(
                f"wheel notice {NOTICE_MEMBER} is incomplete: missing marker {marker!r}"
            )


def verify_wheel_notice(wheel_path: pathlib.Path) -> None:
    """Verify the third-party notice inside a wheel, member by markers.

    The notice must be named by a ``License-File`` header in ``METADATA`` and
    stored under ``.dist-info/licenses/``; the pre-PEP 639 ``empiroar/core``
    member does not satisfy the contract.
    """
    with zipfile.ZipFile(wheel_path) as archive:
        metadata = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata) != 1:
            raise SmokeError(f"{wheel_path.name}: expected one .dist-info/METADATA")
        dist_info = metadata[0].rsplit("/", 1)[0]
        declared = (
            email.parser.BytesParser()
            .parsebytes(archive.read(metadata[0]), headersonly=True)
            .get_all("License-File")
        )
        if NOTICE_NAME not in (declared or []):
            raise SmokeError(
                f"{wheel_path.name}: METADATA does not declare "
                f"`License-File: {NOTICE_NAME}`"
            )
        if "empiroar/core/THIRD_PARTY_NOTICES.md" in archive.namelist():
            raise SmokeError(
                f"{wheel_path.name}: empiroar/core/THIRD_PARTY_NOTICES.md is still "
                "packaged; the notice ships only as a PEP 639 license file"
            )
        member = f"{dist_info}/licenses/{NOTICE_NAME}"
        try:
            text = archive.read(member).decode("utf-8")
        except KeyError as exc:
            raise SmokeError(
                f"{wheel_path.name}: {member} is missing from the wheel; the "
                "distributed notice trail must ship inside the artifact"
            ) from exc
    verify_notice_text(text)


def verify_wheel_licenses(wheel_path: pathlib.Path) -> None:
    """Verify the generated Cargo license texts ship in a wheel as a license file.

    Both native wheels statically link Cargo crates, so each must declare
    ``License-File: THIRD_PARTY_LICENSES.md`` and hold a non-empty member under
    ``.dist-info/licenses/`` that starts with the generated file's heading.
    """
    with zipfile.ZipFile(wheel_path) as archive:
        metadata = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata) != 1:
            raise SmokeError(f"{wheel_path.name}: expected one .dist-info/METADATA")
        dist_info = metadata[0].rsplit("/", 1)[0]
        declared = (
            email.parser.BytesParser()
            .parsebytes(archive.read(metadata[0]), headersonly=True)
            .get_all("License-File")
        )
        if LICENSES_NAME not in (declared or []):
            raise SmokeError(
                f"{wheel_path.name}: METADATA does not declare "
                f"`License-File: {LICENSES_NAME}`"
            )
        member = f"{dist_info}/licenses/{LICENSES_NAME}"
        try:
            text = archive.read(member).decode("utf-8")
        except KeyError as exc:
            raise SmokeError(
                f"{wheel_path.name}: {member} is missing from the wheel"
            ) from exc
    if not text.startswith(LICENSES_MARKER):
        raise SmokeError(
            f"{wheel_path.name}: {member} does not start with {LICENSES_MARKER!r}"
        )


def sha256_file(path: pathlib.Path) -> str:
    """SHA256 of a file, streamed so multi-hundred-MB artifacts stay cheap."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ols_phase_command(
    venv_python: str | pathlib.Path,
    script_path: str | pathlib.Path,
    work_dir: pathlib.Path,
    order: str,
) -> list[str]:
    """Build the subprocess command for one import-order OLS phase run."""
    if order not in _IMPORT_ORDERS:
        raise SmokeError(
            f"unknown import order {order!r}; expected one of {_IMPORT_ORDERS}"
        )
    return [
        str(venv_python),
        str(script_path),
        "--phase",
        "ols",
        "--import-order",
        order,
        "--work-dir",
        str(work_dir),
    ]


def simulation_phase_command(
    venv_python: str | pathlib.Path,
    script_path: str | pathlib.Path,
    work_dir: pathlib.Path,
    trees_fixture: pathlib.Path | None = None,
) -> list[str]:
    """Build the subprocess command for the simulation fixture phase run.

    Args:
        venv_python: the populated venv's interpreter.
        script_path: this script's path.
        work_dir: scratch directory for run output.
        trees_fixture: optional pre-authored ``.trees`` file. When given, the
            phase consumes it instead of authoring with msprime -- the shape
            used on aarch64 Linux, where neither msprime nor tskit publishes
            wheels (a recorded ecosystem finding), so a clean runtime cannot
            install them and the fixture is authored where they are
            installable.
    Returns:
        The subprocess argument list.
    """
    command = [
        str(venv_python),
        str(script_path),
        "--phase",
        "simulation",
        "--work-dir",
        str(work_dir),
    ]
    if trees_fixture is not None:
        command += ["--trees-fixture", str(trees_fixture)]
    return command


def author_trees_phase_command(
    python: str | pathlib.Path,
    script_path: str | pathlib.Path,
    work_dir: pathlib.Path,
) -> list[str]:
    """Build the subprocess command that authors the seeded ``.trees`` fixture.

    Run where msprime is installable (its aarch64-Linux absence is the reason
    this split exists); the output file is portable -- the simulation wheel's
    own vendored tskit does the reading, so the runtime never needs msprime.
    """
    return [
        str(python),
        str(script_path),
        "--phase",
        "author-trees",
        "--work-dir",
        str(work_dir),
    ]


# ---------------------------------------------------------------------------
# Subprocess plumbing
# ---------------------------------------------------------------------------


def _child_env() -> dict[str, str]:
    """A child-process environment without Python-path interference.

    PYTHONPATH/PYTHONHOME from the caller could shadow the freshly installed
    wheels with a source tree; the runtime checks must exercise the installed
    artifacts only.
    """
    return {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }


def _run(
    argv: list[str], *, timeout: int, cwd: pathlib.Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd) if cwd else None,
        env=_child_env(),
        check=False,
    )


def _run_or_fail(
    argv: list[str], *, what: str, timeout: int, cwd: pathlib.Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess, failing with its captured output tail on error."""
    try:
        proc = _run(argv, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired as exc:
        raise SmokeError(
            f"{what} timed out after {timeout}s: {' '.join(argv)}"
        ) from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise SmokeError(
            f"{what} failed (exit {proc.returncode}): {' '.join(argv)}\n"
            + "\n".join(tail)
        )
    return proc


def _run_phase(argv: list[str], *, timeout: int = PHASE_TIMEOUT) -> dict:
    """Run one phase subprocess and parse its JSON result payload."""
    proc = _run_or_fail(argv, what=f"phase {' '.join(argv[2:4])}", timeout=timeout)
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not lines:
        raise SmokeError("phase subprocess produced no JSON result on stdout")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise SmokeError(
            f"phase subprocess stdout was not JSON: {lines[-1][:200]!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Fixture phases (run under the populated venv's interpreter)
# ---------------------------------------------------------------------------


def _numpy_matrix_check() -> dict:
    """A NumPy matrix operation against analytic values.

    Inversion and eigendecomposition of a small symmetric matrix with a fully
    analytic spectrum: this exercises NumPy's own linear algebra in the same
    process as the statically linked extension, which is the coexistence the
    import-order phases exist to prove. The matrix [[2,1,0],[1,3,1],[0,1,2]]
    has characteristic polynomial (2-l)(l-1)(l-4) -- trace 7, determinant 8 --
    so its eigenvalues are exactly 1, 2 and 4 (verified numerically at
    authoring time; the 2x2 form with the constant 2-sqrt(2)/2+sqrt(2) fails the
    real run, so it is not used).
    """
    import numpy as np

    matrix = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    if not np.allclose(matrix @ np.linalg.inv(matrix), np.eye(3), atol=1e-10):
        raise SmokeError("numpy matrix inversion check failed")
    if not np.allclose(sorted(np.linalg.eigvalsh(matrix)), (1.0, 2.0, 4.0), atol=1e-10):
        raise SmokeError("numpy eigendecomposition check failed")
    return {"numpy_version": np.__version__}


def _run_ols_fixture(work_dir: pathlib.Path, *, extension_first: bool) -> dict:
    """Run the planted-beta OLS fixture through the public config API.

    Mirrors ``python/empiroar-testkit/tests/pheno_assoc_inputs.py`` (80
    samples, ``qt = 1 + 2*prot_signal + 0.5*age + noise``) and drives it the
    way ``test_pheno_assoc_invoker.py`` does, through
    ``PhenoAssocConfig.run``. When ``extension_first`` is set the
    extension is imported before anything that pulls NumPy (pyarrow), which is
    the order that exposes a symbol-interposition defect in the statically
    linked extension.
    """
    if extension_first:
        # The extension must load before anything that pulls NumPy (pyarrow
        # imports it eagerly): that ordering is what exposes a symbol-
        # interposition defect in the statically linked extension.
        from empiroar.core import PhenoAssocConfig

        import pyarrow as pa
        import pyarrow.parquet as pq
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from empiroar.core import PhenoAssocConfig

    n = 80
    sample_ids = [f"s{i}" for i in range(n)]
    signal = [i / 10.0 for i in range(n)]
    noisy = [math.sin(i) for i in range(n)]
    qt = [
        1.0 + 2.0 * (i / 10.0) + 0.5 * float(i % 10) + 0.01 * float((i * 7) % 13 - 6)
        for i in range(n)
    ]
    age = [float(i % 10) for i in range(n)]

    predictor_dir = work_dir / "ols" / "predictors"
    response_dir = work_dir / "ols" / "responses"
    covariate_dir = work_dir / "ols" / "covariates"
    for directory in (predictor_dir, response_dir, covariate_dir):
        directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"person_id": sample_ids, "prot_signal": signal, "prot_noise": noisy}),
        predictor_dir / "predictors.parquet",
    )
    pq.write_table(
        pa.table({"person_id": sample_ids, "qt_response": qt}),
        response_dir / "responses.parquet",
    )
    pq.write_table(
        pa.table({"person_id": sample_ids, "age": age}),
        covariate_dir / "covariates.parquet",
    )

    output_dir = work_dir / "ols" / "pwas_out"
    config = PhenoAssocConfig(
        str(predictor_dir),
        str(response_dir),
        str(output_dir),
        covariate_data=str(covariate_dir),
        covariates=["age"],
        sample_id_column="person_id",
        block_size=2,
        min_samples=10,
        normalize_predictors=False,
        normalize_responses=False,
        threads=1,
        write_mode="overwrite",
    )
    handle = config.run()

    # Partition columns (sample_set_id, response_id) live in the Hive path,
    # not the file body, and the run also writes a non-parquet logs sidecar
    # under the output root. So the result files are taken from the explicit
    # partition layout (the same glob test_pheno_assoc_invoker.py uses) and
    # the partition columns are reconstructed from the path segments, rather
    # than pointing a dataset factory at the whole tree.
    partition_files = sorted(output_dir.glob("sample_set_id=*/response_id=*/*.parquet"))
    if not partition_files:
        raise SmokeError(
            "pheno-assoc emitted no result parquet under sample_set_id=*/response_id=*/"
        )
    tables = []
    for path in partition_files:
        response_id = path.parent.name.split("=", 1)[1]
        sample_set_id = path.parent.parent.name.split("=", 1)[1]
        file_table = pq.read_table(path)
        tables.append(
            file_table.append_column(
                "sample_set_id", pa.array([sample_set_id] * file_table.num_rows)
            ).append_column(
                "response_id", pa.array([response_id] * file_table.num_rows)
            )
        )
    table = pa.concat_tables(tables)
    rows = [
        row
        for row in table.to_pylist()
        if row.get("predictor_id") == "prot_signal"
        and row.get("response_id") == "qt_response"
    ]
    if len(rows) != 1:
        raise SmokeError(
            f"expected exactly one prot_signal x qt_response result row, got {len(rows)}"
        )
    row = rows[0]
    return {
        "run_id": handle.run_id,
        "output_path": handle.output_path,
        "total_rows": table.num_rows,
        "beta": row.get("beta"),
        "r_adjusted": row.get("r_adjusted"),
        "predictor_sd": row.get("predictor_sd"),
        "response_sd": row.get("response_sd"),
    }


def _phase_ols(work_dir: pathlib.Path, order: str) -> dict:
    """One import-order phase: NumPy matrix op plus the planted-beta OLS run.

    Args:
        work_dir: scratch directory for fixture parquet and run output.
        order: ``numpy-first`` (NumPy loads, then the extension) or
            ``extension-first`` (the extension loads before NumPy).
    Returns:
        A JSON-serializable payload with the numpy check result and the OLS
        estimates, validated by the parent process.
    """
    if order == "numpy-first":
        numpy_result = _numpy_matrix_check()
        ols_result = _run_ols_fixture(work_dir, extension_first=False)
    elif order == "extension-first":
        ols_result = _run_ols_fixture(work_dir, extension_first=True)
        numpy_result = _numpy_matrix_check()
    else:
        raise SmokeError(
            f"unknown import order {order!r}; expected one of {_IMPORT_ORDERS}"
        )
    return {"phase": "ols", "order": order, "numpy": numpy_result, "ols": ols_result}


def _author_trees_fixture(work_dir: pathlib.Path) -> pathlib.Path:
    """Author the seeded tiny tree sequence with msprime and return its path.

    Mirrors ``python/empiroar-simulation/tests/test_smoke_end_to_end.py``:
    6 diploid samples, 20kb sequence, human-scale Ne (a Ne of 1 would leave
    no mutations and the run is correctly refused), fixed seeds,
    ``discrete_genome=False`` so fractional positions collide once rounded.
    """
    import msprime

    ancestry = msprime.sim_ancestry(
        samples=SIMULATION_SAMPLES,
        ploidy=2,
        sequence_length=SIMULATION_SEQUENCE_LENGTH,
        recombination_rate=1e-8,
        population_size=SIMULATION_POPULATION_SIZE,
        random_seed=17,
    )
    mutated = msprime.sim_mutations(
        ancestry, rate=1e-7, random_seed=23, discrete_genome=False
    )
    trees_path = work_dir / "simulation" / "cohort.trees"
    trees_path.parent.mkdir(parents=True, exist_ok=True)
    mutated.dump(str(trees_path))
    return trees_path


def _phase_simulation(
    work_dir: pathlib.Path, trees_fixture: pathlib.Path | None
) -> dict:
    """The seeded tiny tree-sequence -> ROAR simulation fixture.

    Mirrors ``python/empiroar-simulation/tests/test_smoke_end_to_end.py``:
    the installed simulation extension turns the tree sequence into a
    reference-aligned, partly masked ROAR dataset, and the invariants
    (plan/reference/ingest fingerprints, row counts, bumping) are validated
    by the parent process.

    Args:
        work_dir: scratch directory for run output.
        trees_fixture: optional pre-authored ``.trees`` file (see
            ``author_trees_phase_command``); when absent the phase authors it
            itself with msprime.
    Returns:
        A JSON-serializable payload validated by ``check_simulation_invariants``.
    """
    from empiroar.simulation import (
        AlleleLabelling,
        MissingnessStep,
        PlanPolicy,
        SimulateCohortConfig,
        SingleChrom,
        WriteTuning,
        simulate_cohort_to_roar,
    )

    msprime_version = None
    if trees_fixture is not None:
        if not trees_fixture.is_file():
            raise SmokeError(f"--trees-fixture {trees_fixture} does not exist")
        trees_path = trees_fixture
    else:
        trees_path = _author_trees_fixture(work_dir)
        import msprime

        msprime_version = msprime.__version__

    output_dir = work_dir / "simulation" / "cohort.roar"
    masked_dir = work_dir / "simulation" / "masked.roar"
    config = SimulateCohortConfig(
        trees_path=str(trees_path),
        output_path=str(output_dir),
        chroms=SingleChrom("chr1"),
        policy=PlanPolicy(
            allele_labelling=AlleleLabelling.RELABEL_NON_NUCLEOTIDE,
            alt_major_fraction=0.5,
            alt_major_seed=42,
        ),
        reference_fasta=str(work_dir / "simulation" / "ref.fasta"),
        missingness=MissingnessStep(
            output_path=str(masked_dir), variant_rate=0.1, sample_rate=0.05, seed=99
        ),
        tuning=WriteTuning(threads=2),
        description="arm artifact smoke check",
    )
    result = simulate_cohort_to_roar(config)

    plan = result.plans[0]
    reference = result.reference
    ingest = result.ingest
    mask = result.missingness
    if reference is None or mask is None:
        raise SmokeError("simulation run skipped the reference or mask pass")
    return {
        "phase": "simulation",
        "individuals": result.individuals,
        "chrom": plan.chrom,
        "rows": plan.rows,
        "plan_fingerprint": plan.fingerprint,
        "reference_fingerprint": reference.chroms[0].fingerprint,
        "ingest_fingerprint": ingest.plans[0].fingerprint,
        "rows_written": ingest.rows_written,
        "reference_used": ingest.reference_used,
        "bumped_sites": result.irregularities.bumped_sites,
        "masked_rows_written": mask.rows_written,
        "dataset_path": result.dataset_path,
        "trees_path": str(trees_path),
        "trees_authored_here": trees_fixture is None,
        "msprime_version": msprime_version,
    }


# ---------------------------------------------------------------------------
# Runtime inspection orchestration
# ---------------------------------------------------------------------------


def _record_proc(
    report_entry: dict, key: str, proc: subprocess.CompletedProcess[str]
) -> None:
    """Store a bounded excerpt of a subprocess's output as evidence."""
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    report_entry[key] = {
        "returncode": proc.returncode,
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
    }


def inspect_elf(path: pathlib.Path) -> dict:
    """Run the full ELF inspection battery on one artifact.

    Returns the recorded evidence (machine, DT_NEEDED, RPATH, GLIBC ceiling,
    ldd output); raises ``SmokeError`` on any violation.
    """
    header = _run_or_fail(
        ["readelf", "-h", str(path)],
        what=f"readelf -h {path.name}",
        timeout=TOOL_TIMEOUT,
    )
    machine = parse_elf_machine(header.stdout)
    dynamic = _run_or_fail(
        ["readelf", "-d", str(path)],
        what=f"readelf -d {path.name}",
        timeout=TOOL_TIMEOUT,
    )
    needed = parse_dt_needed(dynamic.stdout)
    check_dt_needed(needed)
    rpath_entries = parse_rpath(dynamic.stdout)
    check_rpath_entries(rpath_entries)
    version_info = _run_or_fail(
        ["readelf", "-V", str(path)],
        what=f"readelf -V {path.name}",
        timeout=TOOL_TIMEOUT,
    )
    glibc_versions = parse_glibc_needed_versions(version_info.stdout)
    glibc_ceiling = check_glibc_ceiling(glibc_versions)
    ldd = _run_or_fail(
        ["ldd", str(path)], what=f"ldd {path.name}", timeout=TOOL_TIMEOUT
    )
    if not ldd_resolved(ldd.stdout):
        raise SmokeError(
            f"ldd could not resolve every dependency of {path.name}:\n{ldd.stdout}"
        )
    return {
        "machine": machine,
        "dt_needed": needed,
        "rpath": rpath_entries,
        "glibc_versions": sorted(set(glibc_versions)),
        "glibc_ceiling": glibc_ceiling,
        "ldd": ldd.stdout.strip(),
    }


def inspect_wheel(
    wheel_path: pathlib.Path, work_dir: pathlib.Path, *, expect_notice: bool
) -> dict:
    """Inspect one native wheel: license files, notice trail (when expected), ELF checks.

    ``expect_notice`` is true for the core wheel, which statically links the
    pinned ARM BLAS/Fortran bundle and therefore must ship its notice trail.
    The simulation wheel is BLAS-free by design and carries no such notice;
    only its Cargo license texts and its extension's ELF closure are checked.
    """
    verify_wheel_licenses(wheel_path)
    if expect_notice:
        verify_wheel_notice(wheel_path)
    members = find_wheel_native_extensions(wheel_path)
    extract_dir = work_dir / "wheels" / wheel_path.stem
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    with zipfile.ZipFile(wheel_path) as archive:
        archive.extractall(extract_dir)
    extensions = {member: inspect_elf(extract_dir / member) for member in members}
    notice_state = "verified" if expect_notice else "not-required"
    return {"notice": notice_state, "licenses": "verified", "extensions": extensions}


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------


def _preflight(report: dict) -> None:
    """Record the runtime environment and enforce the clean-glibc contract."""
    uname = _run_or_fail(["uname", "-m"], what="uname -m", timeout=TOOL_TIMEOUT)
    if uname.stdout.strip() != EXPECTED_MACHINE:
        raise SmokeError(
            f"runtime machine is {uname.stdout.strip()!r}; expected {EXPECTED_MACHINE!r} "
            "(the smoke check must run on a native ARM runtime)"
        )
    glibc = _run_or_fail(
        ["getconf", "GNU_LIBC_VERSION"],
        what="getconf GNU_LIBC_VERSION",
        timeout=TOOL_TIMEOUT,
    )
    glibc_version = parse_glibc_version(glibc.stdout)
    if glibc_version != EXPECTED_RUNTIME_GLIBC:
        raise SmokeError(
            f"runtime glibc is {glibc_version}; expected exactly {EXPECTED_RUNTIME_GLIBC} "
            "(the Ubuntu 22.04 runtime proves the manylinux_2_35 contract)"
        )
    ldconfig = _run_or_fail(
        ["ldconfig", "-p"], what="ldconfig -p", timeout=TOOL_TIMEOUT
    )
    system_blas = count_system_blas_libraries(ldconfig.stdout)
    if system_blas != 0:
        raise SmokeError(
            f"runtime has {system_blas} system BLAS/LAPACK/Fortran libraries; the "
            "artifacts must run without any"
        )
    os_release = ""
    release_path = pathlib.Path("/etc/os-release")
    if release_path.is_file():
        os_release = release_path.read_text(encoding="utf-8")
    report["preflight"] = {
        "machine": uname.stdout.strip(),
        "glibc": glibc_version,
        "system_blas_libraries": system_blas,
        "python": sys.version.split()[0],
        "os_release_pretty": next(
            (
                line.split("=", 1)[1].strip('"')
                for line in os_release.splitlines()
                if line.startswith("PRETTY_NAME=")
            ),
            "",
        ),
    }


def _install_wheels(
    venv_dir: pathlib.Path,
    core_wheel: pathlib.Path,
    simulation_wheel: pathlib.Path,
    report: dict,
    *,
    with_msprime: bool,
) -> None:
    """Create the venv and install both native wheels with normal resolution.

    No ``--no-deps``, no build isolation shortcuts: the wheels must resolve
    their declared dependencies from the package index exactly as a consumer's
    pip would, and ``pip check`` must agree afterwards. msprime joins the
    install only when the simulation phase will author its fixture at runtime;
    on aarch64 Linux neither msprime nor tskit publishes wheels (a recorded
    ecosystem finding -- every version builds from sdist there), so a
    pre-authored fixture is passed instead and msprime stays off the clean
    runtime entirely.
    """
    venv_python = venv_dir / "bin" / "python"
    if not venv_python.exists():
        _run_or_fail(
            [sys.executable, "-m", "venv", str(venv_dir)],
            what="python -m venv",
            timeout=VENV_CREATE_TIMEOUT,
        )
        # Ubuntu 22.04's venv ships pip 22.0.x, whose resolver spends >30
        # minutes backtracking through the s3fs/gcsfs -> aiobotocore ->
        # botocore pin tangle before finding the set uv.lock proves exists.
        # Upgrading pip inside this throwaway verification venv is standard
        # old-distro hygiene; dependency resolution stays fully normal (no
        # --no-deps, no constraint edits, ``pip check`` still runs).
        _run_or_fail(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            what="pip install --upgrade pip (venv hygiene on old distro pip)",
            timeout=PIP_CHECK_TIMEOUT,
        )
    requirements = [
        str(core_wheel),
        str(simulation_wheel),
        "numpy",
    ]
    if with_msprime:
        requirements.append("msprime")
    install = _run_or_fail(
        [str(venv_python), "-m", "pip", "install", *requirements],
        what=f"pip install (native wheels + normal dependencies + numpy{' + msprime' if with_msprime else ''})",
        timeout=PIP_INSTALL_TIMEOUT,
    )
    check = _run_or_fail(
        [str(venv_python), "-m", "pip", "check"],
        what="pip check",
        timeout=PIP_CHECK_TIMEOUT,
    )
    pip_version = _run_or_fail(
        [str(venv_python), "-m", "pip", "--version"],
        what="pip --version",
        timeout=TOOL_TIMEOUT,
    )
    report["install"] = {
        "pip_version": pip_version.stdout.strip(),
        "pip_install_tail": install.stdout[-4000:],
        "pip_check": check.stdout.strip(),
    }


def _installed_notice(venv_dir: pathlib.Path, report: dict) -> None:
    """Verify the notice also landed in the installed distribution's license files."""
    venv_python = venv_dir / "bin" / "python"
    proc = _run_or_fail(
        [
            str(venv_python),
            "-c",
            "import importlib.metadata as md; "
            "dist = md.distribution('empiroar'); "
            f"found = [f for f in dist.files or () if f.as_posix().endswith('licenses/{NOTICE_NAME}')]; "
            "assert len(found) == 1, found; "
            "print(dist.locate_file(found[0]).read_text(encoding='utf-8'), end='')",
        ],
        what=f"read installed {NOTICE_NAME}",
        timeout=TOOL_TIMEOUT,
    )
    verify_notice_text(proc.stdout)
    report["installed_notice"] = "verified"


def _installed_licenses(venv_dir: pathlib.Path, report: dict) -> None:
    """Verify both wheels' installed distributions carry the Cargo license texts."""
    venv_python = venv_dir / "bin" / "python"
    for distribution in ("empiroar", "empiroar-simulation"):
        proc = _run_or_fail(
            [
                str(venv_python),
                "-c",
                "import importlib.metadata as md; "
                f"dist = md.distribution('{distribution}'); "
                f"found = [f for f in dist.files or () if f.as_posix().endswith('licenses/{LICENSES_NAME}')]; "
                "assert len(found) == 1, found; "
                "print(dist.locate_file(found[0]).read_text(encoding='utf-8')[:200], end='')",
            ],
            what=f"read installed {distribution} {LICENSES_NAME}",
            timeout=TOOL_TIMEOUT,
        )
        if not proc.stdout.startswith(LICENSES_MARKER):
            raise SmokeError(
                f"installed {distribution} {LICENSES_NAME} does not start with "
                f"{LICENSES_MARKER!r}"
            )
    report["installed_licenses"] = "verified"


def run_smoke(args: argparse.Namespace, report: dict) -> None:
    """Execute the full smoke check, accumulating evidence into ``report``.

    Args:
        args: parsed CLI arguments (``--binary``, ``--wheel-dir``, ``--venv``,
            ``--work-dir``, ``--json``).
        report: the evidence record to fill in; passed in (rather than built
            and returned) so a failure mid-run still leaves every completed
            check's evidence in the record that gets written to ``--json``.
    """
    started = time.time()
    report["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["binary"] = str(args.binary)
    report["wheel_dir"] = str(args.wheel_dir)
    _preflight(report)

    binary = args.binary
    if not binary.is_file():
        raise SmokeError(f"--binary {binary} does not exist")
    wheel_dir = args.wheel_dir
    if not wheel_dir.is_dir():
        raise SmokeError(f"--wheel-dir {wheel_dir} does not exist")
    wheel_names = sorted(p.name for p in wheel_dir.glob("*.whl"))
    if not wheel_names:
        raise SmokeError(f"no wheels found in {wheel_dir}")
    core_name, simulation_name = select_native_wheels(wheel_names)
    core_wheel = wheel_dir / core_name
    simulation_wheel = wheel_dir / simulation_name
    report["artifacts"] = {
        "binary": {
            "path": str(binary),
            "sha256": sha256_file(binary),
            "size": binary.stat().st_size,
        },
        "wheels": {
            name: {
                "sha256": sha256_file(wheel_dir / name),
                "size": (wheel_dir / name).stat().st_size,
            }
            for name in wheel_names
        },
        "selected": {"core": core_name, "simulation": simulation_name},
    }

    # ELF inspection of the exact artifacts (binary first, then wheel
    # contents). Only the core wheel statically links the pinned ARM
    # BLAS/Fortran bundle, so only it is held to the notice-trail contract.
    report["elf"] = {"binary": inspect_elf(binary)}
    report["elf"]["core_wheel"] = inspect_wheel(
        core_wheel, args.work_dir, expect_notice=True
    )
    report["elf"]["simulation_wheel"] = inspect_wheel(
        simulation_wheel, args.work_dir, expect_notice=False
    )

    version = _run_or_fail(
        [str(binary), "--version"], what="empiroar --version", timeout=VERSION_TIMEOUT
    )
    report["cli"] = {"version": version.stdout.strip()}

    # Install the exact two native wheels with normal dependency resolution.
    # msprime is only pulled in when the simulation phase authors its fixture
    # here; a pre-authored --trees-fixture keeps it (and its sdist-only
    # aarch64 reality) off the clean runtime.
    _install_wheels(
        args.venv,
        core_wheel,
        simulation_wheel,
        report,
        with_msprime=args.trees_fixture is None,
    )

    # Wheel-provided CLI entry point.
    wheel_cli = args.venv / "bin" / "empiroar"
    wheel_version = _run_or_fail(
        [str(wheel_cli), "--version"],
        what="wheel-provided empiroar --version",
        timeout=VERSION_TIMEOUT,
    )
    report["cli"]["wheel_entry_version"] = wheel_version.stdout.strip()

    # Import-order phases: fresh subprocesses under the venv interpreter, run
    # with cwd outside any source tree so only installed wheels can import.
    script_path = pathlib.Path(__file__).resolve()
    venv_python = str(args.venv / "bin" / "python")
    phases: dict[str, dict] = {}
    for order in _IMPORT_ORDERS:
        command = ols_phase_command(venv_python, script_path, args.work_dir, order)
        payload = _run_phase(command)
        check_ols_result(payload["ols"])
        phases[f"ols:{order}"] = payload
    simulation_payload = _run_phase(
        simulation_phase_command(
            venv_python, script_path, args.work_dir, trees_fixture=args.trees_fixture
        )
    )
    check_simulation_invariants(simulation_payload)
    phases["simulation"] = simulation_payload
    report["phases"] = phases

    # The notice trail must also be present in the installed distribution.
    _installed_notice(args.venv, report)
    _installed_licenses(args.venv, report)

    report["status"] = "passed"
    report["elapsed_seconds"] = round(time.time() - started, 1)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: argument list (defaults to ``sys.argv[1:]``).
    Returns:
        Process exit code: 0 when every check passed, 1 otherwise (with the
        JSON evidence record still written when ``--json`` is given).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Focused smoke check for built ARM release artifacts: ELF closure, "
            "CLI numeric checks, native-wheel install and planted-fixture runs."
        )
    )
    parser.add_argument(
        "--binary", type=pathlib.Path, help="Path to the empiroar CLI binary."
    )
    parser.add_argument(
        "--wheel-dir", type=pathlib.Path, help="Directory with the built wheels."
    )
    parser.add_argument(
        "--venv", type=pathlib.Path, help="Virtualenv to install the wheels into."
    )
    parser.add_argument(
        "--work-dir",
        type=pathlib.Path,
        default=None,
        help="Scratch directory for fixture data and wheel extraction "
        "(default: a fresh directory under the system tempdir).",
    )
    parser.add_argument(
        "--json", type=pathlib.Path, help="Where to write the JSON evidence record."
    )
    parser.add_argument(
        "--trees-fixture",
        type=pathlib.Path,
        default=None,
        help="Pre-authored .trees fixture for the simulation phase. Needed on "
        "aarch64 Linux, where msprime/tskit publish no wheels; author it via "
        "'--phase author-trees' where they are installable.",
    )
    parser.add_argument(
        "--phase",
        choices=["ols", "simulation", "author-trees"],
        default=None,
        help=argparse.SUPPRESS,  # internal: set by the parent smoke process
    )
    parser.add_argument(
        "--import-order",
        choices=list(_IMPORT_ORDERS),
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.phase is None and (
        args.binary is None or args.wheel_dir is None or args.venv is None
    ):
        parser.error(
            "the following arguments are required: --binary, --wheel-dir, --venv"
        )
    if args.phase == "ols" and args.import_order is None:
        parser.error("--phase ols requires --import-order")

    if args.work_dir is None:
        args.work_dir = pathlib.Path(tempfile.mkdtemp(prefix="arm-artifact-smoke-"))
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "ols":
        print(json.dumps(_phase_ols(args.work_dir, args.import_order)))
        return 0
    if args.phase == "simulation":
        print(json.dumps(_phase_simulation(args.work_dir, args.trees_fixture)))
        return 0
    if args.phase == "author-trees":
        trees_path = _author_trees_fixture(args.work_dir)
        print(json.dumps({"phase": "author-trees", "trees_path": str(trees_path)}))
        return 0

    report: dict = {"schema": "arm-artifact-smoke-v1", "status": "failed"}
    try:
        run_smoke(args, report)
        print("smoke: ALL CHECKS PASSED")
        print(json.dumps(report, indent=2))
    except SmokeError as exc:
        print(f"smoke: FAILED: {exc}", file=sys.stderr)
        # The report is filled in incrementally, so evidence for every check
        # that already passed (preflight, ELF of earlier artifacts, ...) is
        # preserved in the record written to --json.
        report["status"] = "failed"
        report["error"] = str(exc)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"smoke: evidence written to {args.json}", file=sys.stderr)
    return 0 if report.get("status") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
