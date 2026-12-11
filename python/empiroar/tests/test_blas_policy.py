"""BLAS thread policy application through the Python preflight.

Covers the policy layer in the resource-owning
crate, exercised where Python can observe it: every typed run
(``config.run()``) applies the resolved ``blas.threads``
policy in its preflight **before** the cancellable work, so these tests
use fresh-subprocess children (which isolate
process-global state) driving typed runs against missing inputs — the run
fails *after* its preflight, which is exactly what makes the preflight's
application observable without a real analysis.

Every assertion observes a backend query (``BLASGetThreading``),
a post-preflight missing-input failure, or a named error — never an environment
write, and never a mere successful return. In particular, a
loaded-library-before-configure child must report **verified** success
(where the backend supports the request) or a **named** failure (where it
cannot), never an unverifiable application claimed as applied.

Target gating is by platform marker (``macos``, ``linux_x86_64``,
``linux_aarch64``; see the repository ``conftest.py``), mirroring the measured
support matrix:

- macOS (Accelerate): the preloaded single-thread application verified
  through the model query, the unsupported >1 count named with its remedy,
  the late conflicting policy named before work, and inspection/import
  applying nothing.
- Linux x86_64 (static sequential MKL): counts above the structural one
  are refused with the sequential-layer remedy; ``auto`` and ``1`` apply.
- Linux aarch64: the wheel's static OpenBLAS exposes no controls, so
  ``auto`` applies and a count is refused as unverifiable with the pre-start
  remedy.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

# Every environment input the resolver or a BLAS backend consults (the
# union of test_process_settings.py's resolver inputs and the BLAS backend
# inputs), so no ambient developer state can flip an assertion in a child.
POLICY_ENV_INPUTS = (
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
    "MKL_NUM_THREADS",
    "MKL_DYNAMIC",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_MAIN_FREE",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# The ctypes query prelude for the Accelerate children: attaches to the
# system framework (the one per-process instance the extension also links)
# and declares the model query plus a dgemm with the SDK's int-sized
# dimensions. Written at column zero so it interpolates at the start of each
# child script whose body is also column-zero (see run_child's dedent).
ACCELERATE_QUERY_PRELUDE = """\
import ctypes

MULTI = 0
SINGLE = 1

lib = ctypes.CDLL(
    "/System/Library/Frameworks/Accelerate.framework/Accelerate"
)
lib.BLASGetThreading.restype = ctypes.c_uint
lib.cblas_dgemm.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int,
    ctypes.c_double, ctypes.c_void_p, ctypes.c_int,
]

def model() -> int:
    return int(lib.BLASGetThreading())

def dgemm() -> float:
    import array

    a = array.array("d", [1.0] * 16)
    b = array.array("d", [2.0] * 16)
    c = array.array("d", [0.0] * 16)
    # CblasRowMajor=101, CblasNoTrans=111; dimensions are int-sized.
    lib.cblas_dgemm(
        101, 111, 111, 4, 4, 4, 1.0,
        a.buffer_info()[0], 4, b.buffer_info()[0], 4,
        0.0, c.buffer_info()[0], 4,
    )
    return c[0]
"""


def child_env(**overrides: str | None) -> dict[str, str]:
    """A deterministic child environment: policy inputs scrubbed, then set.

    Args:
        **overrides: environment variables the scenario applies after the
            scrub; ``None`` values are skipped.

    Returns:
        The child's environment mapping.
    """
    env = {k: v for k, v in os.environ.items() if k not in POLICY_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_child(
    tmp_path: Path, script: str, **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run one Python child script in a fresh interpreter.

    The child prints ``CHILD OK`` on success; assertion failures inside it
    surface as a nonzero exit with the traceback on stderr.

    Args:
        tmp_path: directory to write the child script into.
        script: the child's Python source (dedented before writing).
        **env_overrides: environment variables applied to the child.

    Returns:
        The completed child process.
    """
    child = tmp_path / "child_script.py"
    child.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


def assert_child_ok(result: subprocess.CompletedProcess[str], label: str) -> None:
    """Assert the child ran its assertions and printed its success marker.

    Args:
        result: the completed child process.
        label: scenario name for failure messages.
    """
    assert result.returncode == 0, f"{label} child failed:\n{result.stderr}"
    assert "CHILD OK" in result.stdout, (
        f"{label} child did not complete its assertions:\n{result.stdout}\n{result.stderr}"
    )


# ---------------------------------------------------------------------------
# Apple Accelerate (macOS)
# ---------------------------------------------------------------------------


@pytest.mark.macos
def test_preloaded_library_policy_applies_and_verifies(tmp_path: Path) -> None:
    """A BLAS already in use still receives, and proves, the policy.

    The embedded-Python risk case: the native extension links Accelerate,
    and a foreign library (here ctypes calling dgemm through the same
    framework instance) has already run BLAS before the first empiroar run.
    The macOS 15+ model API applies afterwards on
    the native worker and Rayon workers. Because the Python caller is not an
    analysis thread, its model must remain unchanged; the Rust lifecycle test
    queries every worker independently.
    """
    out = tmp_path / "out"
    script = f"""{ACCELERATE_QUERY_PRELUDE}
import empiroar.core  # the preloader: links Accelerate before any policy
from empiroar.core import EmpiroarError, GwasConfig
from empiroar.core.settings import configure_process_settings

assert model() == MULTI
assert dgemm() == 8.0  # BLAS is in use before the policy applies

configure_process_settings(blas_threads=1)
try:
    GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
except EmpiroarError:
    pass
else:
    raise AssertionError("the run must fail on missing inputs")

# The caller belongs to the embedding interpreter, not empiroar's analysis.
assert model() == MULTI, f"the caller model leaked: {{model()}}"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "preloaded policy application")


@pytest.mark.macos
def test_unsupported_count_fails_by_name_before_work(tmp_path: Path) -> None:
    """A count Accelerate cannot express is refused before the work starts.

    Apple exposes only single-threaded or automatic threading; requesting
    4 must fail as a named process error naming the backend and the
    supported values — through both the typed configure surface and the
    canonical environment input — and the run's own work (its output
    directory) must never start.
    """
    typed_out = tmp_path / "typed-out"
    env_out = tmp_path / "env-out"
    script = f"""
from pathlib import Path

from empiroar.core import GwasConfig
from empiroar.core.settings import ProcessSettingsError, configure_process_settings

# The canonical environment input first, resolved lazily by the run's
# preflight (no recorded selection exists yet, so the environment is what
# resolves): the same named refusal, with the env tier as the source.
import os

os.environ["EMPIROAR_BLAS_THREADS"] = "4"
try:
    GwasConfig("/missing/g", "/missing/p", {str(env_out)!r}).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "Accelerate" in message, message
    assert "4" in message and "env(EMPIROAR_BLAS_THREADS)" in message, message
else:
    raise AssertionError("the env-driven unsupported count must fail before work")
assert not Path({str(env_out)!r}).exists()

# The same request through the typed configure surface: the recorded
# selection's explicit tier is the named source instead.
configure_process_settings(blas_threads=4)
try:
    GwasConfig("/missing/g", "/missing/p", {str(typed_out)!r}).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "Accelerate" in message, message
    assert "1" in message and "auto" in message, message
    assert "4" in message and "explicit" in message, message
else:
    raise AssertionError("the unsupported count must fail before work")
assert not Path({str(typed_out)!r}).exists(), "the stopped run created output"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "unsupported count")


@pytest.mark.macos
def test_conflicting_policy_after_first_run_fails_before_work(tmp_path: Path) -> None:
    """A later explicit count that Accelerate cannot serve is refused.

    Default ``auto`` is one inner thread for both GWAS and WGR, so the
    quickstart order agrees. An explicit count of 4 is unsupported on
    Accelerate, so preflight names that remedy before it compares policies.
    """
    first_out = tmp_path / "first-out"
    conflict_out = tmp_path / "conflict-out"
    script = f"""
from pathlib import Path

from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

try:
    GwasConfig("/missing/g", "/missing/p", {str(first_out)!r}).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the GWAS default preflight must pass: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the first run must fail on missing inputs")

try:
    WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", {str(conflict_out)!r},
            phenotypes=["pheno1"],
        ).run()
except ProcessSettingsError as error:
    raise AssertionError(f"WGR under the same default must agree: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the WGR run must fail on missing inputs")

import os

os.environ["EMPIROAR_BLAS_THREADS"] = "4"
try:
    GwasConfig("/missing/g", "/missing/p", {str(conflict_out)!r}).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "Accelerate" in message, message
    assert "4" in message and "1" in message and "auto" in message, message
else:
    raise AssertionError("the unsupported count must fail before work")
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "conflicting policy")


@pytest.mark.macos
def test_inspection_and_import_apply_no_policy(tmp_path: Path) -> None:
    """Importing and inspecting never initialize the BLAS policy.

    Both the module import and the pure typed inspection (even with an
    explicit `blas_threads` value) must leave the backend at its default
    model: application belongs to the run preflight alone.
    """
    script = f"""{ACCELERATE_QUERY_PRELUDE}
import empiroar.core  # loads the extension; applies no policy
from empiroar.core.settings import inspect_process_settings

assert model() == MULTI

view = inspect_process_settings(blas_threads=1)
assert view.blas.threads.value == 1
assert view.blas.threads.source == "explicit"
assert model() == MULTI, "inspection must not apply the policy"

import sys

sys.argv = ["empiroar", "--show-effective-settings"]
from empiroar.core._empiroar import run_cli

assert run_cli() == 0  # the CLI inspection path applies no policy either
assert model() == MULTI
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "inspection applies nothing")


# ---------------------------------------------------------------------------
# Intel MKL static sequential (Linux x86_64)
# ---------------------------------------------------------------------------


@pytest.mark.linux_x86_64
def test_mkl_sequential_policy_support(tmp_path: Path) -> None:
    """The sequential layer serves `auto`/`1` and refuses counts by name.

    The linked MKL build has no threading layer at all, so `auto` ≡ 1 (both
    verified through `mkl_get_max_threads` where the extension exports it)
    and any larger count fails in the preflight with the sequential-layer
    remedy, before the run's work starts.
    """
    auto_out = tmp_path / "auto-out"
    count_out = tmp_path / "count-out"
    script = """
from pathlib import Path

from empiroar.core import EmpiroarError, GwasConfig
from empiroar.core.settings import ProcessSettingsError, configure_process_settings

# `auto` (≡ 1 on this layer) applies; the run then fails on its missing
# inputs, which proves the preflight passed.
try:
    GwasConfig("/missing/g", "/missing/p", OUT_AUTO).run()
except EmpiroarError:
    pass
else:
    raise AssertionError("the run must fail on missing inputs")

configure_process_settings(blas_threads=1)
try:
    GwasConfig("/missing/g", "/missing/p", OUT_COUNT).run()
except EmpiroarError:
    pass
else:
    raise AssertionError("the run must fail on missing inputs")

configure_process_settings(blas_threads=4)
try:
    GwasConfig("/missing/g", "/missing/p", OUT_COUNT).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "sequential" in message, message
    assert "1" in message and "auto" in message, message
    assert "4" in message, message
else:
    raise AssertionError("the unsupported count must fail before work")
print("CHILD OK")
""".replace("OUT_AUTO", repr(str(auto_out))).replace("OUT_COUNT", repr(str(count_out)))
    assert_child_ok(run_child(tmp_path, script), "MKL sequential policy")

    # Where the extension's dynamic symbol table exports the getter, the
    # applied capability is observable directly (a skip here is a symbol
    # export fact, not an unverified claim — same discipline as the
    # task-14 probes).
    verify = """
import ctypes
import empiroar.core

handle = ctypes.CDLL(None)
try:
    mkl_get_max_threads = handle.mkl_get_max_threads
except AttributeError:
    print("SYMBOL NOT EXPORTED")
    raise SystemExit(3)

mkl_get_max_threads.restype = ctypes.c_int
assert mkl_get_max_threads() == 1
print("CHILD OK")
"""
    result = run_child(tmp_path, verify)
    if result.returncode == 3:
        pytest.skip(
            "mkl_get_max_threads is not exported from the extension's "
            "dynamic symbol table on this build; the Rust probes "
            "(crates/empiroar-cli/tests/blas_backend_probes.rs and "
            "crates/empiroar/tests/blas_policy_lifecycle.rs) are the MKL "
            "verification of record"
        )
    assert_child_ok(result, "MKL capability through the extension")


# ---------------------------------------------------------------------------
# Static OpenBLAS release wheel (Linux aarch64)
# ---------------------------------------------------------------------------


@pytest.mark.linux_aarch64
def test_static_openblas_serves_auto_and_names_the_count_remedy(
    tmp_path: Path,
) -> None:
    """The statically linked OpenBLAS in the release wheel exposes no controls.

    The aarch64 wheel links OpenBLAS statically (see ``openblas-src-shim``), so its
    ``openblas_{get,set}_num_threads`` are not in the process's dynamic symbol table
    and the runtime cannot query or change the count. ``auto`` is the backend's own
    default and still applies; an explicit count cannot be verified, so it is refused
    in the preflight with the pre-start remedy instead of being claimed as applied.

    Args:
        tmp_path: Isolated output directory for the deliberately failing runs.
    """
    out = tmp_path / "out"
    script = """
from empiroar.core import EmpiroarError, GwasConfig
from empiroar.core.settings import ProcessSettingsError, configure_process_settings

# `auto` applies; the run then fails on its missing inputs, which proves the
# preflight passed.
try:
    GwasConfig("/missing/g", "/missing/p", OUT).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the auto preflight must pass: {error}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the run must fail on missing inputs")

configure_process_settings(blas_threads=2)
try:
    GwasConfig("/missing/g", "/missing/p", OUT).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "unverifiable" in message, message
    assert "OPENBLAS_NUM_THREADS" in message, message
    assert "restart" in message, message
else:
    raise AssertionError("the unverifiable count must fail before work")
print("CHILD OK")
""".replace("OUT", repr(str(out)))
    assert_child_ok(run_child(tmp_path, script), "static OpenBLAS policy")
