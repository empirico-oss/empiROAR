"""Regressions for the focused ARM artifact smoke check.

The script under test (``.github/scripts/smoke_arm_artifacts.py``) is the
repository-owned acceptance runner for ARM release artifacts: given the
exact CLI binary and the exact wheel directory a native ARM Ubuntu 24.04
build produced, it verifies on a clean ARM Ubuntu 22.04 (glibc 2.35, no
system BLAS) that the ELF artifacts are AArch64 with no BLAS/LAPACK/
Fortran/compiler-runtime shared-library leak, no build-dir RPATH and a
GLIBC 2.35 ceiling; that the CLI reports its version; that exactly the two
native wheels install with normal dependency resolution and do real numerical
work in both import orders plus the seeded simulation; and that the third-party
notices ship inside the wheel.

This module has two layers:

- **Fast offline regressions** (unmarked, part of every ``just py-test``
  run): representative numeric/ELF/dependency-failure checks against the
  script's parsing and validation functions, with synthetic tool output and
  in-memory wheel zips — no network, no Docker, no real artifacts.
- **One real artifact integration test** (``@pytest.mark.integration``,
  deselected by the default ``-m "not integration"`` selection): a
  subprocess invocation of the actual script against release artifacts the
  caller supplies through environment variables. It never falls back to
  fake artifacts — when the artifacts or the required clean aarch64 Linux
  runtime are unavailable it skips, naming exactly what is missing.
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import subprocess
import sys
import zipfile

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _REPO_ROOT / ".github" / "scripts"
_SCRIPT = _SCRIPTS_DIR / "smoke_arm_artifacts.py"

# The script lives outside any Python package (CI helper), so it is imported
# by path, the same approach the provisioning tests use.
sys.path.insert(0, str(_SCRIPTS_DIR))

import smoke_arm_artifacts as smoke  # noqa: E402

# Opt-in configuration for the integration run (see the module docstring):
# the release CLI binary, the release wheel
# directory, and optionally the pre-authored .trees fixture the simulation
# phase needs on aarch64 Linux, where msprime/tskit publish no wheels.
_BINARY_ENV = "EMPIROAR_ARM_SMOKE_BINARY"
_WHEEL_DIR_ENV = "EMPIROAR_ARM_SMOKE_WHEEL_DIR"
_TREES_FIXTURE_ENV = "EMPIROAR_ARM_SMOKE_TREES_FIXTURE"


# ---------------------------------------------------------------------------
# Fast offline regressions: OLS and simulation result validation
# ---------------------------------------------------------------------------


def test_planted_beta_and_ols_payload_validation() -> None:
    """The OLS gate: the fixture's planted beta must be recovered (or the
    run rejected), and a payload without finite diagnostics is incomplete."""
    smoke.check_ols_beta(2.0)
    smoke.check_ols_beta(1.85)
    with pytest.raises(smoke.SmokeError, match="prot_signal"):
        smoke.check_ols_beta(1.5)
    with pytest.raises(smoke.SmokeError):
        smoke.check_ols_beta(None)

    smoke.check_ols_result(
        {
            "beta": 2.05,
            "r_adjusted": 0.9,
            "predictor_sd": 0.29,
            "response_sd": 1.0,
        }
    )
    with pytest.raises(smoke.SmokeError, match="diagnostic"):
        smoke.check_ols_result(
            {
                "beta": 2.0,
                "r_adjusted": None,
                "predictor_sd": 0.29,
                "response_sd": 1.0,
            }
        )


def test_simulation_invariant_validation() -> None:
    """The simulation gate: a consistent reference/ingest/mask run passes;
    a divergent plan fingerprint (a silently misaligned dataset) fails."""
    reference = {
        "individuals": 6,
        "chrom": "chr1",
        "rows": 313,
        "plan_fingerprint": "fp",
        "reference_fingerprint": "fp",
        "ingest_fingerprint": "fp",
        "rows_written": 313,
        "reference_used": True,
        "bumped_sites": 3,
        "masked_rows_written": 313,
    }
    smoke.check_simulation_invariants(reference)
    with pytest.raises(smoke.SmokeError, match="fingerprint"):
        smoke.check_simulation_invariants({**reference, "reference_fingerprint": "fp2"})
    with pytest.raises(smoke.SmokeError, match="rows"):
        smoke.check_simulation_invariants(
            {**reference, "rows_written": 200, "masked_rows_written": 200}
        )


# ---------------------------------------------------------------------------
# Fast offline regressions: native-wheel selection (dependency checks)
# ---------------------------------------------------------------------------

_VERSION = "0.2.2.dev16+g15d09440"
_CORE_NATIVE = f"empiroar-{_VERSION}-cp311-abi3-manylinux_2_35_aarch64.whl"
_SIM_NATIVE = f"empiroar_simulation-{_VERSION}-cp311-abi3-manylinux_2_35_aarch64.whl"
_RELEASE_WHEELS = [
    _CORE_NATIVE,
    _SIM_NATIVE,
    f"empiroar_viz-{_VERSION}-py3-none-any.whl",
    f"empiroar_workflows-{_VERSION}-py3-none-any.whl",
    f"empiroar_testkit-{_VERSION}-py3-none-any.whl",
]


def test_selects_exactly_the_two_native_wheels() -> None:
    """Distribution-name matching (not an ``empiroar-*.whl`` glob) is what
    picks the core and simulation native wheels out of the full
    release set, disambiguating every ``empiroar_*`` sibling."""
    core, simulation = smoke.select_native_wheels(_RELEASE_WHEELS)

    assert core == _CORE_NATIVE
    assert simulation == _SIM_NATIVE


@pytest.mark.parametrize(
    "wheel_names",
    [
        pytest.param(
            [n for n in _RELEASE_WHEELS if n != _CORE_NATIVE], id="missing-core"
        ),
        pytest.param(
            [n for n in _RELEASE_WHEELS if n != _SIM_NATIVE], id="missing-simulation"
        ),
        pytest.param(
            [_CORE_NATIVE.replace("aarch64", "x86_64"), _SIM_NATIVE],
            id="wrong-architecture",
        ),
        pytest.param(
            [
                _CORE_NATIVE,
                _CORE_NATIVE.replace(_VERSION, "0.2.2.dev17+gdeadbee"),
                _SIM_NATIVE,
            ],
            id="ambiguous",
        ),
        pytest.param(
            [f"empiroar-{_VERSION}-py3-none-any.whl", _SIM_NATIVE],
            id="pure-python-core",
        ),
    ],
)
def test_native_wheel_selection_failures(wheel_names: list[str]) -> None:
    """A missing native wheel, a wrong-architecture one, an ambiguous pair
    or a pure-Python core wheel are all selection failures — the smoke check
    must never silently exercise the wrong artifact."""
    with pytest.raises(smoke.SmokeError):
        smoke.select_native_wheels(wheel_names)


# ---------------------------------------------------------------------------
# Fast offline regressions: ELF parsing and the dependency allowlist
# ---------------------------------------------------------------------------

_READ_ELF_HEADER_AARCH64 = """
ELF Header:
  Magic:   7f 45 4c 46 02 01 01 00 00 ...
  Class:                             ELF64
  Data:                              2's complement, little endian
  Machine:                           AArch64
  Type:                              EXEC (Executable file)
"""

_READ_ELF_DYNAMIC = """
Dynamic section at offset 0x123456 contains 25 entries:
  Tag        Type                         Name/Value
 0x000000000000001d (FLAGS_1)            Flags: PIE
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
 0x000000000000000f (RPATH)              Library rpath: [/src/target/aarch64-unknown-linux-gnu/release]
"""

_READ_ELF_VERSION_INFO = """
Version needs section '.gnu.version_r' contains 2 entries:
  Addr: 0x00000000000003d8  Offset: 0x0003d8  Link: 5
   000000: Version: 1  File: libc.so.6  Cnt: 1
   0x0014:   Name: GLIBC_2.17  Flags: none  Version: 4
   0x0028:   Name: GLIBC_2.34  Flags: none  Version: 3
Version definition section '.gnu.version_d' contains 1 entries:
   0000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: empiroar
"""


def test_elf_and_dependency_parsing() -> None:
    """The ELF parsing battery: machine, DT_NEEDED and RPATH extraction,
    glibc version extraction limited to the *needs* section, and unresolved
    ldd dependencies detected."""
    assert smoke.parse_elf_machine(_READ_ELF_HEADER_AARCH64) == "AArch64"
    with pytest.raises(smoke.SmokeError, match="AArch64"):
        smoke.parse_elf_machine(
            _READ_ELF_HEADER_AARCH64.replace("AArch64", "Advanced Micro Devices X86-64")
        )

    assert smoke.parse_dt_needed(_READ_ELF_DYNAMIC) == ["libc.so.6", "libm.so.6"]
    assert smoke.parse_rpath(_READ_ELF_DYNAMIC) == [
        "/src/target/aarch64-unknown-linux-gnu/release"
    ]
    assert smoke.parse_glibc_needed_versions(_READ_ELF_VERSION_INFO) == [
        "2.17",
        "2.34",
    ]

    assert not smoke.ldd_resolved(
        "\tlibc.so.6 => /lib/aarch64-linux-gnu/libc.so.6 (0x0000...)\n"
        "\tlibopenblas.so.0 => not found"
    )
    assert smoke.ldd_resolved(
        "\tlibc.so.6 => /lib/aarch64-linux-gnu/libc.so.6 (0x0000...)\n"
        "\tlibm.so.6 => /lib/aarch64-linux-gnu/libm.so.6 (0x0000...)"
    )


@pytest.mark.parametrize(
    ("needed", "expect_failure"),
    [
        (["libc.so.6", "libm.so.6"], False),
        # The static design must not leak any of these as shared libraries.
        (["libc.so.6", "libopenblas.so.0"], True),
        (["libc.so.6", "libgfortran.so.5"], True),
        (["libc.so.6", "libgcc_s.so.1"], True),
        (["libc.so.6", "liblapack.so.3"], True),
        # Not a known leak either: an unexpected entry must surface for a
        # human rather than be waved through.
        (["libc.so.6", "libweird.so.9"], True),
    ],
    ids=[
        "os-runtime",
        "openblas-leak",
        "gfortran-leak",
        "gcc_s-leak",
        "lapack-leak",
        "unknown-lib",
    ],
)
def test_dt_needed_allowlist(needed: list[str], expect_failure: bool) -> None:
    if expect_failure:
        with pytest.raises(smoke.SmokeError):
            smoke.check_dt_needed(needed)
    else:
        smoke.check_dt_needed(needed)


def test_glibc_ceiling_and_rpath_containment() -> None:
    """Requirements within the manylinux_2_35 ceiling pass and above it
    fail; build-directory RPATH must not ship, while ``$ORIGIN``-relative
    entries (the legitimate bundled-library shape) are allowed."""
    assert smoke.check_glibc_ceiling(["2.17", "2.34", "2.35"]) == "2.35"
    with pytest.raises(smoke.SmokeError, match="2.35"):
        smoke.check_glibc_ceiling(["2.17", "2.38"])

    with pytest.raises(smoke.SmokeError, match="[Rr][Pp][Aa][Tt][Hh]"):
        smoke.check_rpath_entries(["/src/target/release"])
    smoke.check_rpath_entries(["$ORIGIN/../empiroar.libs"])


# ---------------------------------------------------------------------------
# Fast offline regressions: wheel contents
# ---------------------------------------------------------------------------

# Carries every marker the script's verify_notice_text pins (the static ARM
# bundle's component digest table, the OpenBLAS copyright header, the GCC
# runtime exception), so "complete" matches the real acceptance contract.
_COMPLETE_NOTICE = """# Third-party notices for empiroar

Upstream-Name: OpenBLAS
License: BSD-3-Clause
OpenBLAS with bundled LAPACK (`libopenblas.a`) `libopenblas-pthread-dev` (`0.3.21+ds-4`) `c11a5e576b46322abdc0b3f199a622d28686637279db1d16ec1ba04ac22cec10`
GNU Fortran runtime `2e1204a2c2345e6adb112b0395a6690159d13146722abfbe1a779ff405f3bd45`
GCC Runtime Library Exception 3.1 `c83d28b7c3397c25f15ae17783fce78716a3d7cd415940940cc2af8dc4db8d6d`
"""


def test_repository_notice_carries_every_wheel_marker() -> None:
    notice = (_REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    smoke.verify_notice_text(notice)
    with pytest.raises(smoke.SmokeError, match="Third-party notices for empiroar"):
        smoke.verify_notice_text(notice.split("\n", 1)[1])


@pytest.mark.parametrize(
    ("notice", "extensions", "declared_in_metadata", "legacy_member", "expect_failure"),
    [
        # Complete PEP 639 notice + native extensions: the wheel-content contract.
        (_COMPLETE_NOTICE, None, True, False, False),
        # No notice member ships: the distributed trail is missing.
        (None, None, True, False, True),
        # A notice missing any pinned marker (here: a digest) is stale.
        (_COMPLETE_NOTICE.replace("c11a5e57", "XXXX"), None, True, False, True),
        # A wheel without a native extension is not a native artifact.
        (_COMPLETE_NOTICE, [], True, False, True),
        # The notice member exists but METADATA does not declare a License-File.
        (_COMPLETE_NOTICE, None, False, False, True),
        # The pre-PEP 639 package-data copy must not ship.
        (_COMPLETE_NOTICE, None, True, True, True),
    ],
    ids=[
        "complete",
        "missing-notice",
        "incomplete-notice",
        "no-extension",
        "undeclared-notice",
        "legacy-member",
    ],
)
def test_wheel_notice_and_extension_contents(
    tmp_path: pathlib.Path,
    notice: str | None,
    extensions: list[str] | None,
    declared_in_metadata: bool,
    legacy_member: bool,
    expect_failure: bool,
) -> None:
    """The wheel-content gates: the native extensions are discovered inside
    the zip, and the third-party notice must be a declared PEP 639 license
    file that is present and complete, pinned to the static ARM bundle's
    component digests."""
    wheel = tmp_path / "core.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        names = []
        if extensions is None:
            names += [
                "empiroar/core/_empiroar.abi3.so",
                "empiroar/simulation/_simulation.abi3.so",
            ]
        for name in names:
            archive.writestr(name, b"")
        declared = (
            "License-File: THIRD_PARTY_NOTICES.md\n" if declared_in_metadata else ""
        )
        archive.writestr(
            "empiroar-0.2.2.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: empiroar\n{declared}\n",
        )
        if notice is not None:
            archive.writestr(
                "empiroar-0.2.2.dist-info/licenses/THIRD_PARTY_NOTICES.md", notice
            )
        if legacy_member:
            archive.writestr("empiroar/core/THIRD_PARTY_NOTICES.md", _COMPLETE_NOTICE)

    if expect_failure:
        with pytest.raises(smoke.SmokeError):
            if extensions == []:
                smoke.find_wheel_native_extensions(wheel)
            else:
                smoke.verify_wheel_notice(wheel)
    else:
        assert smoke.find_wheel_native_extensions(wheel) == [
            "empiroar/core/_empiroar.abi3.so",
            "empiroar/simulation/_simulation.abi3.so",
        ]
        smoke.verify_wheel_notice(wheel)


def test_repository_licenses_file_carries_the_wheel_marker() -> None:
    licenses = (_REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert licenses.startswith(smoke.LICENSES_MARKER)


@pytest.mark.parametrize(
    ("declared", "member", "text", "expect_failure"),
    [
        (True, True, "# Third-party licenses\n", False),
        (False, True, "# Third-party licenses\n", True),
        (True, False, "", True),
        (True, True, "something else\n", True),
    ],
    ids=["complete", "undeclared", "missing-member", "wrong-content"],
)
def test_wheel_cargo_licenses_are_a_declared_license_file(
    tmp_path: pathlib.Path,
    declared: bool,
    member: bool,
    text: str,
    expect_failure: bool,
) -> None:
    """Both native wheels, simulation included, ship THIRD_PARTY_LICENSES.md as a
    declared PEP 639 license file."""
    wheel = tmp_path / "simulation.whl"
    header = "License-File: THIRD_PARTY_LICENSES.md\n" if declared else ""
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "empiroar_simulation-0.2.2.dist-info/METADATA",
            f"Metadata-Version: 2.4\nName: empiroar-simulation\n{header}\n",
        )
        if member:
            archive.writestr(
                "empiroar_simulation-0.2.2.dist-info/licenses/THIRD_PARTY_LICENSES.md",
                text,
            )
    if expect_failure:
        with pytest.raises(smoke.SmokeError):
            smoke.verify_wheel_licenses(wheel)
    else:
        smoke.verify_wheel_licenses(wheel)


# ---------------------------------------------------------------------------
# Fast offline regression: the script's own CLI contract
# ---------------------------------------------------------------------------


def test_cli_requires_binary_wheel_dir_and_venv() -> None:
    """The parent-level invocation contract: the three required arguments
    are enforced by argparse before any work runs."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "--binary" in result.stderr
    assert "--wheel-dir" in result.stderr
    assert "--venv" in result.stderr


# ---------------------------------------------------------------------------
# Real artifact integration: the actual smoke script on supplied artifacts
# ---------------------------------------------------------------------------

# The smoke run installs the wheels with normal dependency resolution into a
# fresh venv (the script's own PIP_INSTALL_TIMEOUT alone is 1800s), so the
# subprocess bound is generous while still failing a hang instead of the
# operator's patience.
_SMOKE_SUBPROCESS_TIMEOUT_SECONDS = 3600


@pytest.mark.integration
@pytest.mark.linux_aarch64
def test_real_release_artifacts_pass_the_smoke_script(
    tmp_path: pathlib.Path,
) -> None:
    """Invoke the real smoke script as a subprocess on supplied artifacts.

    Prerequisites (all must be supplied by the caller; there is no fallback
    to synthetic artifacts):

    - ``EMPIROAR_ARM_SMOKE_BINARY``: the release ``empiroar`` CLI binary
      built by the native ARM leg;
    - ``EMPIROAR_ARM_SMOKE_WHEEL_DIR``: the release wheel directory
      (``dist/empiroar`` of the same build);
    - ``EMPIROAR_ARM_SMOKE_TREES_FIXTURE``: a pre-authored
      ``.trees`` fixture for the simulation phase, required on aarch64
      Linux where msprime/tskit publish no wheels (author one with the
      script's ``--phase author-trees`` where they are installable; when
      unset on aarch64 the test skips with that instruction);
    - a clean aarch64 Linux runtime (ARM Ubuntu 22.04: glibc 2.35, no
      system BLAS, python3 + venv + binutils).

    Example::

        EMPIROAR_ARM_SMOKE_BINARY=/path/empiroar-aarch64 \\
        EMPIROAR_ARM_SMOKE_WHEEL_DIR=/path/dist/empiroar \\
        EMPIROAR_ARM_SMOKE_TREES_FIXTURE=/path/cohort.trees \\
        just py-test -m integration \\
            python/empiroar-e2e/tests/test_arm_artifact_smoke.py
    """
    binary = os.environ.get(_BINARY_ENV)
    wheel_dir = os.environ.get(_WHEEL_DIR_ENV)
    trees_fixture = os.environ.get(_TREES_FIXTURE_ENV)
    if not binary or not wheel_dir:
        pytest.skip(
            f"opt-in: set {_BINARY_ENV} and {_WHEEL_DIR_ENV} to the release "
            "CLI binary and wheel directory (optionally "
            f"{_TREES_FIXTURE_ENV})"
        )
    binary_path = pathlib.Path(binary)
    wheel_dir_path = pathlib.Path(wheel_dir)
    trees_fixture_path = (
        pathlib.Path(trees_fixture) if trees_fixture is not None else None
    )
    if (
        not binary_path.is_file()
        or not wheel_dir_path.is_dir()
        or (trees_fixture_path is not None and not trees_fixture_path.is_file())
    ):
        pytest.skip(
            f"artifacts unavailable: binary={binary!r} "
            f"(is_file={binary_path.is_file()}), "
            f"wheel_dir={wheel_dir!r} (is_dir={wheel_dir_path.is_dir()}), "
            f"trees_fixture={trees_fixture!r} "
            f"(is_file={trees_fixture_path.is_file() if trees_fixture_path else None})"
        )
    if sys.platform != "linux" or platform.machine() != "aarch64":
        pytest.skip(
            "the smoke contract requires a clean aarch64 Linux runtime "
            "(ARM Ubuntu 22.04: glibc 2.35, no system BLAS, python3+venv"
            "+binutils); this host cannot run it"
        )
    if trees_fixture_path is None:
        # On the aarch64 runtime itself, an unset fixture means the
        # simulation phase would have to author its tree sequence with
        # msprime, which publishes no aarch64 Linux wheels (nor does tskit);
        # the runbook authors the fixture elsewhere and hands it in. Skip
        # with that instruction instead of failing mid-run.
        pytest.skip(
            f"{_TREES_FIXTURE_ENV} is unset: on aarch64 Linux msprime/tskit "
            "publish no wheels, so the simulation phase cannot author the "
            "fixture here; author one with the script's '--phase author-trees' "
            "where they are installable and pass its path"
        )

    command = [
        sys.executable,
        str(_SCRIPT),
        "--binary",
        str(binary_path),
        "--wheel-dir",
        str(wheel_dir_path),
        "--venv",
        str(tmp_path / "venv"),
        "--work-dir",
        str(tmp_path / "work"),
        "--json",
        str(tmp_path / "smoke-report.json"),
    ]
    command += ["--trees-fixture", str(trees_fixture_path)]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=_SMOKE_SUBPROCESS_TIMEOUT_SECONDS,
    )

    report_path = tmp_path / "smoke-report.json"
    assert result.returncode == 0, (
        f"smoke script failed (report: {report_path}):\n{result.stderr[-4000:]}"
    )
    assert "smoke: ALL CHECKS PASSED" in result.stdout, result.stdout[-4000:]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["binary"] == str(binary_path)
