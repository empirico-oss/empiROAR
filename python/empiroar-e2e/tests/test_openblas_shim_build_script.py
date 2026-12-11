"""Real subprocess tests for the openblas-src-shim build script.

The shim's ``build.rs`` is the production OpenBLAS/LAPACK link provider for
every non-MKL target (the workspace patches ``openblas-src`` to this crate),
so its target/feature branching is release-critical. The retained
regressions:

- Linux ``aarch64`` with the ``static`` feature links the provisioned static
  archives in dependency order (openblas, then gfortran, then gcc), rejects
  an unset/empty ``OPENBLAS_LIB_DIR`` and an incomplete provisioned tree
  (missing archives or provenance marker) with the provisioning remedy;
- macOS links Apple Accelerate regardless of any feature combination;
- every other configuration keeps the historical dynamic ``openblas``
  fallback, so no other target's behavior changes;
- the rerun directives that make Cargo invalidate the build script when the
  provisioning environment or the provisioned tree changes.

Mechanism: ``cargo test`` cannot execute code inside ``build.rs``, so the
real production script is compiled once per module with
``rustc --edition=2021`` and executed as a subprocess under a fully
explicit environment (the ``env -i`` equivalent): no host ``CARGO_*``/
``OPENBLAS_*`` value can leak in, and the target branch is selected by the
explicit ``CARGO_CFG_*`` values rather than by the host OS. Nothing is ever
linked — the script only prints directives — so empty archive files are an
honest fixture: build scripts can probe existence, not archive content.
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_BUILD_SCRIPT = _REPO_ROOT / "crates" / "openblas-src-shim" / "build.rs"

# Without these directives Cargo never reruns the script on environment
# changes, so a changed OPENBLAS_LIB_DIR would silently keep the previously
# recorded link directives.
_GLOBAL_RERUN_DIRECTIVES = [
    "cargo:rerun-if-changed=build.rs",
    "cargo:rerun-if-env-changed=OPENBLAS_LIB_DIR",
    "cargo:rerun-if-env-changed=OPENBLAS_PROVISION_ID",
]

# The provisioning helper publishes its provenance marker one directory
# above the lib/ directory OPENBLAS_LIB_DIR names (actual normalized layout:
# <dest>/lib/{libopenblas,libgfortran,libgcc}.a + <dest>/provisioned.json).
_PROVISIONED_MARKER = "provisioned.json"
_STATIC_ARCHIVE_FILES = ("libopenblas.a", "libgfortran.a", "libgcc.a")

# The remedy every static-branch diagnostic must carry: it names the one
# supported source of the archives (the pinned provisioning helper / its
# composite action), not a vague "install OpenBLAS".
_PROVISIONING_REMEDY = "provision_arm_blas.py"


@pytest.fixture(scope="module")
def shim_script(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The production ``build.rs`` compiled once for this module.

    Compiling with ``rustc`` directly (edition 2021; rustc defaults to 2015)
    keeps the shim outside the workspace and out of any cargo invocation,
    which is what makes the test hermetic and host-safe.
    """
    destination = tmp_path_factory.mktemp("openblas-shim") / "shim_build_script"
    subprocess.run(
        ["rustc", "--edition=2021", str(_BUILD_SCRIPT), "-o", str(destination)],
        check=True,
        capture_output=True,
        text=True,
    )
    return destination


def _run_shim(
    shim_script: pathlib.Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Execute the compiled build script with ``env`` as its whole
    environment; stdout holds the cargo directives, stderr the diagnostics."""
    return subprocess.run(
        [str(shim_script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _cargo_env(
    target_os: str,
    target_arch: str,
    static_feature: bool,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the minimal cargo-provided environment for one shim execution.

    Args:
        target_os: value for ``CARGO_CFG_TARGET_OS``.
        target_arch: value for ``CARGO_CFG_TARGET_ARCH``.
        static_feature: whether ``CARGO_FEATURE_STATIC`` is set.
        extra: additional environment entries (``OPENBLAS_LIB_DIR``, ...).
    """
    env = {"CARGO_CFG_TARGET_OS": target_os, "CARGO_CFG_TARGET_ARCH": target_arch}
    if static_feature:
        env["CARGO_FEATURE_STATIC"] = "1"
    if extra:
        env.update(extra)
    return env


def _make_provisioned_tree(
    tmp_path: pathlib.Path,
    *,
    archives: tuple[str, ...] = _STATIC_ARCHIVE_FILES,
    provenance: bool = True,
) -> pathlib.Path:
    """Materialize a fake normalized provisioning tree; return its lib dir.

    The archive files are empty because the build script can only probe
    existence — the real link never happens in these tests.
    """
    lib_dir = tmp_path / "arm-blas" / "lib"
    lib_dir.mkdir(parents=True)
    for archive in archives:
        (lib_dir / archive).touch()
    if provenance:
        (lib_dir.parent / _PROVISIONED_MARKER).write_text(
            '{"fingerprint": "fake"}\n', encoding="utf-8"
        )
    return lib_dir


def test_static_feature_links_provisioned_archives_in_dependency_order(
    shim_script: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The full ordered contract: global rerun directives, the native
    search path, then static=openblas/gfortran/gcc. OpenBLAS's LAPACK is
    Fortran (needs gfortran), which itself needs the gcc runtime, and the
    linker resolves archives left to right, so a dependency must follow its
    dependent. The provenance watch closes rerun coverage for an in-place
    provisioning change that keeps the same lib dir."""
    lib_dir = _make_provisioned_tree(tmp_path)

    result = _run_shim(
        shim_script,
        _cargo_env(
            "linux",
            "aarch64",
            static_feature=True,
            extra={
                "OPENBLAS_LIB_DIR": str(lib_dir),
                "OPENBLAS_PROVISION_ID": "fingerprint-1",
            },
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        *_GLOBAL_RERUN_DIRECTIVES,
        f"cargo:rustc-link-search=native={lib_dir}",
        "cargo:rustc-link-lib=static=openblas",
        "cargo:rustc-link-lib=static=gfortran",
        "cargo:rustc-link-lib=static=gcc",
        f"cargo:rerun-if-changed={lib_dir / '..' / _PROVISIONED_MARKER}",
    ]


@pytest.mark.parametrize("lib_dir_env", [None, ""])
def test_static_feature_requires_a_usable_openblas_lib_dir(
    shim_script: pathlib.Path, tmp_path: pathlib.Path, lib_dir_env: str | None
) -> None:
    """An unset or empty ``OPENBLAS_LIB_DIR`` must fail with the linkage
    contract named, not fall back to a dynamic link the static feature was
    chosen to avoid."""
    extra = {} if lib_dir_env is None else {"OPENBLAS_LIB_DIR": lib_dir_env}
    result = _run_shim(
        shim_script, _cargo_env("linux", "aarch64", static_feature=True, extra=extra)
    )

    assert result.returncode != 0, result.stdout
    assert "OPENBLAS_LIB_DIR" in result.stderr
    assert _PROVISIONING_REMEDY in result.stderr


@pytest.mark.parametrize(
    ("archives", "provenance", "expected"),
    [
        # No archives at all: every missing library is named at once.
        ((), True, list(_STATIC_ARCHIVE_FILES)),
        # A lib dir without the provenance marker is not a provisioned tree
        # (and the watch directive would point at nothing).
        (_STATIC_ARCHIVE_FILES, False, [_PROVISIONED_MARKER]),
    ],
)
def test_static_feature_rejects_incomplete_provisioned_trees(
    shim_script: pathlib.Path,
    tmp_path: pathlib.Path,
    archives: tuple[str, ...],
    provenance: bool,
    expected: list[str],
) -> None:
    """Every static-branch failure must be actionable: name what is
    missing, name the lib dir, and point at the provisioning remedy."""
    lib_dir = _make_provisioned_tree(tmp_path, archives=archives, provenance=provenance)

    result = _run_shim(
        shim_script,
        _cargo_env(
            "linux",
            "aarch64",
            static_feature=True,
            extra={"OPENBLAS_LIB_DIR": str(lib_dir)},
        ),
    )

    assert result.returncode != 0, result.stdout
    for needle in (*expected, str(lib_dir), _PROVISIONING_REMEDY):
        assert needle in result.stderr


def test_macos_links_accelerate_regardless_of_features(
    shim_script: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The macOS branch must not consult the provisioning contract at all:
    the tree deliberately has no archives and no provenance marker, and
    ``OPENBLAS_LIB_DIR`` pointing at this non-tree must not matter —
    Accelerate needs no provisioning."""
    lib_dir = _make_provisioned_tree(tmp_path, archives=(), provenance=False)

    result = _run_shim(
        shim_script,
        _cargo_env(
            "macos",
            "aarch64",
            static_feature=True,
            extra={"OPENBLAS_LIB_DIR": str(lib_dir)},
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        *_GLOBAL_RERUN_DIRECTIVES,
        "cargo:rustc-link-lib=framework=Accelerate",
    ]


@pytest.mark.parametrize(
    ("target_os", "target_arch", "static_feature"),
    [
        # aarch64 without the `static` feature keeps the dynamic link.
        ("linux", "aarch64", False),
        # x86-64 builds enable the same ndarray-linalg features, so the
        # `static` feature being set must not change the x86-64 link.
        ("linux", "x86_64", True),
        # Unsupported targets gain no new support: the static branch is
        # scoped to linux+aarch64.
        ("freebsd", "aarch64", True),
    ],
)
def test_other_configurations_keep_the_dynamic_fallback(
    shim_script: pathlib.Path,
    tmp_path: pathlib.Path,
    target_os: str,
    target_arch: str,
    static_feature: bool,
) -> None:
    """Every non-ARM-static configuration keeps the dynamic
    ``openblas`` fallback byte-for-byte, so no other target's behavior
    changes."""
    lib_dir = _make_provisioned_tree(tmp_path)

    result = _run_shim(
        shim_script,
        _cargo_env(
            target_os,
            target_arch,
            static_feature=static_feature,
            extra={"OPENBLAS_LIB_DIR": str(lib_dir)},
        ),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        *_GLOBAL_RERUN_DIRECTIVES,
        f"cargo:rustc-link-search=native={lib_dir}",
        "cargo:rustc-link-lib=openblas",
    ]
