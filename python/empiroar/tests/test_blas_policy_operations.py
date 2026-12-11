"""Operation-level BLAS thread policy after the per-command writes.

GWAS, WGR, and genetic-utils (streaming and dense PCA) do not write per-command
BLAS thread environment variables, and WGR keeps no derived ``OnceLock``. The
owner in ``crates/empiroar/src/blas.rs``, wired into every run funnel, is the
**one** production application site. This module covers that from two angles:

- a **behavioral no-write probe**: a fresh-process child drives typed
  GWAS/WGR/PCA runs (``config.run()``) against missing
  inputs — far enough to execute the GWAS command setup, which must not write
  ``GWAS_THREADS`` / ``GWAS_BLOCK_SIZE`` — and asserts the live C
  environment (observed through ``ctypes`` ``getenv``, not Python's
  startup snapshot of ``os.environ``) never gained a threading variable;
- **mixed-order fresh-process lifecycle**: GWAS→WGR and WGR→GWAS in one
  interpreter. Default ``auto`` is one inner BLAS thread for every
  BLAS-capable operation, so the two preflights agree wherever the backend
  can apply a count. A later request for a different effective policy is
  still a named conflict, raised before work. Static OpenBLAS without
  visible controls keeps ``auto`` backend-managed for both operations and
  refuses every explicit count.
  Where the platform offers a backend query
  (macOS ``BLASGetThreading``), the applied state is verified through it,
  never inferred from an environment write.

Two facts of the Python surface shape these children: ``WgrConfig``
validates its phenotype selection *before* the run preflight (so the WGR
children pass ``phenotypes`` to reach the preflight and then fail on the
missing inputs), and ``ProcessSettingsError`` subclasses ``EmpiroarError``
(so every "the preflight must pass" attempt catches it first — an
``except EmpiroarError`` alone would swallow a policy refusal).

Target gating follows the measured backend capabilities: the model-verified
mixed-order children are macOS-only, while the Linux children assert the
MKL-sequential normalization (``auto`` ≡ ``1``) and static OpenBLAS's
backend-managed ``auto`` / unverifiable-count remedy respectively, for CI to run
natively.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from empiroar.dev.blas_policy import explicit_serial_blas_policy

# Every environment input the resolver or a BLAS backend consults (the same
# union as test_blas_policy.py), so no ambient developer state can flip an
# assertion in a child.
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

# The threading variables the removed per-command sites wrote (the GWAS and
# streaming-PCA serial pins, WGR's derived counts and its MKL/OpenBLAS
# tuning set, and GWAS's write-only GWAS_THREADS/GWAS_BLOCK_SIZE pair —
# research-blas.md §2 records each). The behavioral no-write probe uses
# this list.
THREAD_WRITE_VARS = (
    "MKL_NUM_THREADS",
    "MKL_DYNAMIC",
    "MKL_ENABLE_INSTRUCTIONS",
    "MKL_THREADING_LAYER",
    "MKL_INTERFACE_LAYER",
    "MKL_CBWR",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_MAIN_FREE",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GWAS_THREADS",
    "GWAS_BLOCK_SIZE",
)

# The child prelude shared by every scenario: the Accelerate model query
# (the only backend query macOS offers) and a live-C-environment ``getenv``
# (native ``set_var`` bypasses Python's ``os.environ`` startup snapshot).
# Written at column zero so it interpolates at the start of each
# column-zero child script (see run_child's dedent).
CTYPES_PRELUDE = """\
import ctypes

MULTI = 0
SINGLE = 1

def getenv(name: str) -> str | None:
    libc = ctypes.CDLL(None)
    libc.getenv.restype = ctypes.c_char_p
    libc.getenv.argtypes = [ctypes.c_char_p]
    value = libc.getenv(name.encode())
    return None if value is None else value.decode()

def model() -> int:
    lib = ctypes.CDLL(
        "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    )
    lib.BLASGetThreading.restype = ctypes.c_uint
    return int(lib.BLASGetThreading())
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
# Behavioral: a run writes no threading environment
# ---------------------------------------------------------------------------


def test_missing_input_runs_write_no_thread_environment(tmp_path: Path) -> None:
    """A run that reaches command setup leaves the C environment untouched.

    A typed GWAS run against missing inputs executes the GWAS command setup
    (``setup_gwas_environment``) before the genotype open fails — the exact
    place the ``GWAS_THREADS``/``GWAS_BLOCK_SIZE`` writes would have mutated
    the process, and on runs with data the runner-construction BLAS writes
    would too. The child observes the **live** C environment through ctypes
    ``getenv`` after each operation, because ``os.environ`` is a startup
    snapshot that native ``set_var`` would bypass.
    """
    out = tmp_path / "out"
    script = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, GwasConfig, PcaConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

THREAD_VARS = {THREAD_WRITE_VARS!r}

def assert_no_thread_env(stage: str) -> None:
    for name in THREAD_VARS:
        value = getenv(name)
        assert value is None, (
            f"{{stage}} wrote {{name}}={{value!r}}: a run must not set "
            "threading environment variables (the task-15 owner applies "
            "policy through backend APIs, never set_var)"
        )

for config, stage in (
    (GwasConfig("/missing/g", "/missing/p", {str(out)!r}), "gwas"),
    (
        WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", {str(out)!r},
            phenotypes=["pheno1"],
        ),
        "wgr",
    ),
    (PcaConfig("/missing/g", {str(out)!r}), "pca"),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"the {{stage}} preflight must pass: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError(f"{{stage}} must fail on missing inputs")
    assert_no_thread_env(stage)
print("CHILD OK")
"""
    assert_child_ok(
        run_child(
            tmp_path, script, EMPIROAR_BLAS_THREADS=explicit_serial_blas_policy()
        ),
        "no thread env writes",
    )


# ---------------------------------------------------------------------------
# Mixed-order lifecycle: GWAS→WGR and WGR→GWAS (Apple Accelerate)
# ---------------------------------------------------------------------------


def test_convert_then_gwas_default_policy_does_not_conflict(tmp_path: Path) -> None:
    """A non-BLAS convert preflight does not claim GWAS's later policy.

    Args:
        tmp_path: Isolated output directory for both deliberately failing runs.
    """
    script = f"""
from empiroar.core import ConvertConfig, EmpiroarError, GwasConfig
from empiroar.core.settings import ProcessSettingsError

for config, stage in (
    (
        ConvertConfig(
            {str(tmp_path / "convert-out")!r},
            bed="/missing/input.bed",
            bim="/missing/input.bim",
            fam="/missing/input.fam",
        ),
        "convert",
    ),
    (
        GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
        "gwas",
    ),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"the {{stage}} preflight must pass: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError(f"the {{stage}} run must fail on missing inputs")
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "convert then GWAS defaults")


def test_gwas_then_pheno_assoc_share_serial_inner_blas_preference(
    tmp_path: Path,
) -> None:
    """Rayon-parallel GWAS and pheno-assoc agree on serial inner BLAS.

    Args:
        tmp_path: Isolated output directory for both deliberately failing runs.
    """
    script = f"""
from empiroar.core import EmpiroarError, GwasConfig, PhenoAssocConfig
from empiroar.core.settings import ProcessSettingsError

for config, stage in (
    (
        GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
        "gwas",
    ),
    (
        PhenoAssocConfig(
            "/missing/predictors",
            "/missing/responses",
            {str(tmp_path / "pheno-out")!r},
        ),
        "pheno-assoc",
    ),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"the {{stage}} preflight must pass: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError(f"the {{stage}} run must fail on missing inputs")
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "GWAS then pheno-assoc defaults")


@pytest.mark.macos
def test_gwas_then_wgr_default_auto_agrees(tmp_path: Path) -> None:
    """Default auto is one inner thread for both operations.

    The Python quickstart runs both in one process. The caller thread stays
    on Accelerate's automatic model; analysis workers receive the serial
    policy.
    """
    script = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

for config, stage in (
    (
        GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
        "gwas",
    ),
    (
        WgrConfig(
            "/missing/g", "/missing/p", "/missing/c",
            {str(tmp_path / "wgr-out")!r},
            phenotypes=["pheno1"],
        ),
        "wgr",
    ),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"the {{stage}} default preflight must pass: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError(f"the {{stage}} run must fail on missing inputs")
    assert model() == MULTI, "the Python caller thread must remain unchanged"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "GWAS then WGR default auto")


@pytest.mark.macos
def test_wgr_then_gwas_default_auto_agrees(tmp_path: Path) -> None:
    """The quickstart order: WGR's default does not refuse the following GWAS.

    A later explicit count that Accelerate cannot express is still refused
    before work, and that refusal leaves the caller thread unchanged.
    """
    refused = tmp_path / "refused-out"
    script = f"""{CTYPES_PRELUDE}
from pathlib import Path

from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

import os

try:
    WgrConfig(
            "/missing/g", "/missing/p", "/missing/c",
            {str(tmp_path / "wgr-out")!r},
            phenotypes=["pheno1"],
        ).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the WGR preflight must pass: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the WGR run must fail on missing inputs")
assert model() == MULTI, "the Python caller thread must remain unchanged"

try:
    GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}).run()
except ProcessSettingsError as error:
    raise AssertionError(f"GWAS under the same default must agree: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the GWAS run must fail on missing inputs")

os.environ["EMPIROAR_BLAS_THREADS"] = "4"
try:
    GwasConfig("/missing/g", "/missing/p", {str(refused)!r}).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "4" in message, message
    assert "restart" in message or "Accelerate" in message, message
except EmpiroarError:
    raise AssertionError("the unservable count must be refused, not run")
else:
    raise AssertionError("the unservable count must be refused, not run")
assert not Path({str(refused)!r}).exists(), "the refused GWAS run started its work"
assert model() == MULTI, "the refused request must change no caller state"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "WGR then GWAS default auto")


@pytest.mark.macos
def test_gwas_then_wgr_identical_policy_repeats(tmp_path: Path) -> None:
    """An explicit count of 1 repeats the default serial policy.

    Default ``auto`` already applied one inner thread. The explicit spelling
    is the same effective policy, so the second preflight is idempotent.
    The caller thread stays on Accelerate's automatic model.
    """
    script = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

import os

os.environ["EMPIROAR_BLAS_THREADS"] = "1"
for config in (
    GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
    WgrConfig(
        "/missing/g", "/missing/p", "/missing/c", {str(tmp_path / "wgr-out")!r},
        phenotypes=["pheno1"],
    ),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"an identical policy must repeat: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError("each run must fail on missing inputs")
    # The re-applied policy is verified after every operation, not only
    # the first: the second command re-asserts rather than trusts.
    assert model() == MULTI, "the Python caller thread must remain unchanged"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "GWAS then WGR identical")


@pytest.mark.macos
def test_wgr_then_gwas_identical_policy_repeats(tmp_path: Path) -> None:
    """An explicit count of 1 repeats in the WGR-then-GWAS order.

    The explicit spelling agrees with the default of one inner thread, so
    neither preflight is a policy conflict.
    """
    script = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

import os

os.environ["EMPIROAR_BLAS_THREADS"] = "1"

for config in (
    WgrConfig(
        "/missing/g", "/missing/p", "/missing/c",
        {str(tmp_path / "wgr-out")!r},
        phenotypes=["pheno1"],
    ),
    GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"an identical policy must repeat: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError("each run must fail on missing inputs")
    assert model() == MULTI, "the Python caller thread must remain unchanged"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "WGR then GWAS identical")


@pytest.mark.macos
def test_pca_routes_through_the_policy_owner(tmp_path: Path) -> None:
    """Both PCA engines inherit the same serial default.

    Opening the dataset may still choose the dense or Gram-free engine, but
    that choice is not a second BLAS policy. WGR after streaming PCA agrees,
    and an explicit count of 1 repeats the default.
    """
    out = tmp_path / "pca-out"
    script = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, PcaConfig
from empiroar.core.settings import ProcessSettingsError

# Data-dependent/default PCA keeps the backend-default preflight because
# its engine cannot be known before the dataset is opened.
try:
    PcaConfig("/missing/g", {str(out)!r}).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the PCA preflight must pass: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the PCA run must fail on missing inputs")
assert model() == MULTI, "the Python caller thread must remain unchanged"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "PCA auto default")

    streaming = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, PcaConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

try:
    PcaConfig(
            "/missing/g", {str(out)!r}, solver="randomized", gram_free=True
        ).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the streaming PCA preflight must pass: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the PCA run must fail on missing inputs")
assert model() == MULTI, "the Python caller thread must remain unchanged"

try:
    WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", {str(tmp_path / "wgr-out")!r},
            phenotypes=["pheno1"],
        ).run()
except ProcessSettingsError as error:
    raise AssertionError(f"WGR must agree with streaming PCA auto: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the WGR run must fail on missing inputs")
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, streaming), "PCA streaming auto serial")

    serial = f"""{CTYPES_PRELUDE}
from empiroar.core import EmpiroarError, GwasConfig, PcaConfig
from empiroar.core.settings import ProcessSettingsError

import os

# GWAS under the explicit serial policy, then PCA: the same effective
# policy repeats across the GWAS→PCA pair, and the backend query confirms
# it after both operations.
os.environ["EMPIROAR_BLAS_THREADS"] = "1"
for config in (
    GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out")!r}),
    PcaConfig("/missing/g", {str(out)!r}),
):
    try:
        config.run()
    except ProcessSettingsError as error:
        raise AssertionError(f"an identical policy must repeat: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError("each run must fail on missing inputs")
    assert model() == MULTI, "the Python caller thread must remain unchanged"
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, serial), "PCA explicit serial override")


# ---------------------------------------------------------------------------
# Mixed-order lifecycle: sequential MKL (Linux x86_64, CI)
# ---------------------------------------------------------------------------


@pytest.mark.linux_x86_64
def test_mkl_sequential_mixed_order_normalized_idempotent(tmp_path: Path) -> None:
    """MKL's auto≡1 normalization spans operations; unsupported refuses.

    The linked sequential layer pins the capability at one thread, so a
    GWAS run under an explicit ``1`` and a later WGR run under ``auto`` are
    the *same* effective policy: the second preflight passes (the run then
    fails on its missing inputs), proving the normalization is the owner's
    and not per-command. A count above the structural one is refused with
    the sequential-layer remedy before work.
    """
    out = tmp_path / "out"
    script = f"""
from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

import os

os.environ["EMPIROAR_BLAS_THREADS"] = "1"
try:
    GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
except ProcessSettingsError as error:
    raise AssertionError(f"the GWAS preflight must pass: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the GWAS run must fail on missing inputs")

# auto ≡ 1 on the sequential layer: the WGR preflight is idempotent and its
# run proceeds to its own missing-input failure — not a policy error.
os.environ["EMPIROAR_BLAS_THREADS"] = "auto"
try:
    WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", {str(out)!r},
            phenotypes=["pheno1"],
        ).run()
except ProcessSettingsError as error:
    raise AssertionError(f"auto after 1 must be idempotent, got: {{error}}")
except EmpiroarError:
    pass
else:
    raise AssertionError("the WGR run must fail on missing inputs")

# A differing *and* unservable count fails by name with the remedy, before
# WGR's work.
os.environ["EMPIROAR_BLAS_THREADS"] = "4"
try:
    WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", {str(out)!r},
            phenotypes=["pheno1"],
        ).run()
except ProcessSettingsError as error:
    message = str(error)
    assert "sequential" in message, message
    assert "4" in message, message
except EmpiroarError:
    raise AssertionError("the unservable count must be refused by name")
else:
    raise AssertionError("the unservable count must fail before work")
print("CHILD OK")
"""
    assert_child_ok(run_child(tmp_path, script), "MKL sequential mixed order")


# ---------------------------------------------------------------------------
# Mixed-order lifecycle: static OpenBLAS release wheel (Linux aarch64, CI)
# ---------------------------------------------------------------------------


@pytest.mark.linux_aarch64
def test_static_openblas_mixed_order_auto_and_count_refusal(tmp_path: Path) -> None:
    """Backend-managed auto repeats; every explicit count is unverifiable.

    No dynamically visible controls means neither operation can promise a
    numeric preference, even with an eight-thread Rayon budget. Both orders
    must pass preflight under auto, including after a refused explicit count.

    Args:
        tmp_path: Isolated child-script and per-attempt output directories.
    """
    for order in (("gwas", "wgr"), ("wgr", "gwas")):
        out = tmp_path / "-".join(order)
        script = f"""
import os
from pathlib import Path

from empiroar.core import EmpiroarError, GwasConfig, WgrConfig
from empiroar.core.settings import ProcessSettingsError

root = Path({str(out)!r})
order = {order!r}

def run(stage: str, output: Path) -> None:
    if stage == "gwas":
        config = GwasConfig("/missing/g", "/missing/p", str(output))
    else:
        config = WgrConfig(
            "/missing/g", "/missing/p", "/missing/c", str(output),
            phenotypes=["pheno1"],
        )
    config.run()

def assert_auto_passes(stage: str, attempt: str) -> None:
    os.environ["EMPIROAR_BLAS_THREADS"] = "auto"
    try:
        run(stage, root / attempt)
    except ProcessSettingsError as error:
        raise AssertionError(f"{{stage}} auto preflight must pass: {{error}}")
    except EmpiroarError:
        pass
    else:
        raise AssertionError(f"{{stage}} must fail on missing inputs")

for repeat in range(2):
    for stage in order:
        assert_auto_passes(stage, f"auto-{{repeat}}-{{stage}}")

# Servability is checked before conflict bookkeeping: even 1 is unverifiable,
# not a conflict with the recorded auto policy. Either operation must refuse
# the same request with the same remedy, without creating its output.
for count in (1, 4):
    messages = []
    for stage in order:
        os.environ["EMPIROAR_BLAS_THREADS"] = str(count)
        output = root / f"refused-{{count}}-{{stage}}"
        try:
            run(stage, output)
        except ProcessSettingsError as error:
            message = str(error)
            assert "unverifiable BLAS thread policy" in message, message
            assert "OPENBLAS_NUM_THREADS" in message, message
            assert "restart" in message, message
            assert f"requested {{count}}" in message, message
            assert "env(EMPIROAR_BLAS_THREADS)" in message, message
            messages.append(message)
        except EmpiroarError as error:
            raise AssertionError(f"{{stage}} count reached work: {{error}}")
        else:
            raise AssertionError(f"{{stage}} count must fail before work")
        assert not output.exists(), f"{{stage}} refused run started work"
    assert messages[0] == messages[1], messages

# Refusal must not replace or poison the previously applied auto policy.
for stage in order:
    assert_auto_passes(stage, f"auto-after-refusal-{{stage}}")
print("CHILD OK")
"""
        assert_child_ok(
            run_child(tmp_path, script, EMPIROAR_THREADS="8"),
            f"static OpenBLAS {' then '.join(order)}",
        )
