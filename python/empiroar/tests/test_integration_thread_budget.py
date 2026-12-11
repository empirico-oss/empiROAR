"""The integration suite's one-process thread budget (CI regression).

CI's ``python-integration-tests`` job runs every ``integration``-marked test in
one ``pytest -m integration`` process, so every in-process native run in that
process must present a Rayon budget the checked pool owner accepts: the first
run installs the global pool at its resolved budget (effective count *and*
settings source), and every later in-process run re-requests a budget that
must equal it. An equal count from any source is idempotent; a differing count
is a named ``ProcessSettingsError`` before any work starts
(``configure_thread_pool_checked`` -- never rayon's silent first-wins).

The failure this module regresses: the live GCS round-trip
(``test_gcs_round_trip_integration.py``, first in collection order) ran its
in-process convert with no explicit ``threads``, installing the default
``num_cpus`` budget for the whole CI process; the session-scoped
``gwas_executor_fixture`` convert in
``python/empiroar-workflows/tests/conftest.py`` then re-requested its pinned
``threads=1`` and failed for every test requesting that fixture. The S3
round-trip and the unit suite's in-process runs (``test_convert_run_handle.py``,
``test_ld.py``) pin ``threads=1`` for exactly this reason; the GCS twin missed
the pin.

Both tests are hermetic and credential-free: no GCS bucket, no network, no
dependence on the parent pytest process's own pool state. Each scenario runs
in a fresh child interpreter (``sys.executable``) whose environment has every
resolver input scrubbed -- the same discipline as ``test_process_settings.py``
-- and the child imports the GCS test module by file path to run its *actual*
``build_convert_config`` construction against a local output root. Reverting
that builder's pinned budget therefore fails the agreement test here, as a
local failure, instead of resurfacing only in CI as a session-fixture setup
error that fails every workflows integration test requesting the fixture.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("empiroar.core._empiroar")

# Every environment input the resolver or a BLAS backend consults (mirrors
# test_process_lifecycle.py's superset), so no ambient developer state can
# flip an assertion in a child.
RESOLVER_ENV_INPUTS = (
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

# The live GCS round-trip module whose actual config construction the
# agreement child replays against a local output root. Loaded by file path
# because the integration test directories are not on the test pythonpath
# (pytest's importlib import mode keeps sibling test modules unimportable).
_GCS_MODULE_PATH = (
    Path(__file__).resolve().parent / "test_gcs_round_trip_integration.py"
)


def child_env(**overrides: str | None) -> dict[str, str]:
    """A deterministic child environment: resolver inputs scrubbed, then set.

    Args:
        **overrides: environment variables applied on top; ``None`` drops
            the variable entirely.

    Returns:
        The child's environment mapping.
    """
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_child(
    tmp_path: Path, script: str, *child_args: str, **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run one Python child script in a fresh interpreter.

    Args:
        tmp_path: directory to write the child script into.
        script: the child's Python source (dedented before writing).
        *child_args: extra argv handed to the child after its script path.
        **env_overrides: environment variables applied on top of the
            scrubbed base (see :func:`child_env`).

    Returns:
        The completed child process. The child prints ``CHILD OK`` on
        success; assertion failures inside it surface as a nonzero exit with
        the traceback on stderr.
    """
    child = tmp_path / "child_script.py"
    child.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(child), *child_args],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


# One fresh interpreter, CI's ordered in-process sequence: the GCS
# round-trip's actual construction first (collection order makes it the
# pool's first installer), then the workflows session fixture's convert
# shape. The fixture's 32-sample cohort is not rebuilt here -- the budget
# preflight is input-data independent, so the module's own mini triplet
# feeds both converts -- what must agree is the *requested budget*.
_AGREEMENT_CHILD = """
    import importlib.util
    import sys
    from pathlib import Path

    gcs_path, root = Path(sys.argv[1]), Path(sys.argv[2])

    spec = importlib.util.spec_from_file_location(
        "gcs_round_trip_integration", gcs_path
    )
    gcs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcs)

    plink_in = root / "plink_in"
    gcs._write_mini_plink(plink_in)
    config = gcs.build_convert_config(str(root / "gcs-shaped-out"), plink_in)
    # The pin itself, asserted on the built config: on a single-CPU host the
    # default budget also resolves to 1, so the ordered runs below would
    # agree even with the pin reverted. This assertion detects that revert
    # on every machine, not only where the conflict would fire.
    assert config.threads == 1, (
        f"the GCS builder lost its threads=1 pin: {config.threads!r}"
    )
    config.run()

    plink_fixture = root / "plink_fixture"
    gcs._write_mini_plink(plink_fixture)
    gcs.ConvertConfig(
            str(root / "fixture-shaped-out") + "/",
            bed=str(plink_fixture / "mini.bed"),
            bim=str(plink_fixture / "mini.bim"),
            fam=str(plink_fixture / "mini.fam"),
            write_mode="overwrite",
            rows_per_batch=250,
            batches_per_file=2,
            threads=1,
        ).run()
    print("CHILD OK")
"""


@pytest.mark.integration
def test_gcs_convert_budget_agrees_with_the_workflows_fixture_budget(
    tmp_path: Path,
) -> None:
    """The suite's ordered in-process runs agree on one budget in one process.

    With the GCS builder's budget pin in place both requests are equal and
    both converts succeed in a single interpreter -- the CI arrangement after
    the fix. With the pin reverted, the first convert installs the default
    ``num_cpus`` budget and the fixture-shaped request fails with the same
    ``ProcessSettingsError`` the CI job showed; the child also asserts the
    built config's ``threads == 1`` directly before running it, so the
    revert is caught even on a single-CPU host where the two budgets would
    agree and no conflict would fire.
    """
    result = run_child(tmp_path, _AGREEMENT_CHILD, str(_GCS_MODULE_PATH), str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


# The pre-fix shape, inlined because the fixed builder pins its own budget:
# a convert with no explicit threads installs the pool at the *default*
# ``num_cpus`` budget -- the exact record CI's conflict error named. The
# pure ``inspect_process_settings`` query supplies that count (and its
# ``default`` source) before the first run, so the second request can pick
# a budget guaranteed to differ on any machine (including single-CPU, where
# the default itself is 1) without racing the run log's async tee worker.
_CONFLICT_CHILD = """
    import importlib.util
    import sys
    from pathlib import Path

    from empiroar.core.settings import (
        ProcessSettingsError,
        inspect_process_settings,
    )

    gcs_path, root = Path(sys.argv[1]), Path(sys.argv[2])

    spec = importlib.util.spec_from_file_location(
        "gcs_round_trip_integration", gcs_path
    )
    gcs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcs)

    # What the first run below will install, from the pure resolver query:
    # it initializes no pool, logger, or policy, and the child env is
    # scrubbed of every resolver input, so the budget it shows is exactly
    # what the run resolves. The source assertion pins the first install
    # to the default tier -- no stray env or file budget.
    default_budget = inspect_process_settings().runtime.threads
    assert default_budget.source == "default", default_budget
    installed = default_budget.value
    mismatch = 1 if installed != 1 else 2

    plink = root / "plink"
    gcs._write_mini_plink(plink)
    gcs.ConvertConfig(
            str(root / "default-out"),
            chromosomes=None,
            bed=str(plink / "mini.bed"),
            bim=str(plink / "mini.bim"),
            fam=str(plink / "mini.fam"),
            write_mode="overwrite",
            optimize_layout=False,
        ).run()

    conflict_out = root / "conflict-out"
    try:
        gcs.ConvertConfig(
                str(conflict_out),
                chromosomes=None,
                bed=str(plink / "mini.bed"),
                bim=str(plink / "mini.bim"),
                fam=str(plink / "mini.fam"),
                write_mode="error-if-exists",
                optimize_layout=False,
                threads=mismatch,
            ).run()
    except ProcessSettingsError as error:
        message = str(error)
        assert f"already initialized with {installed} threads" in message, message
        assert "from default" in message, message
        assert f"refusing the requested {mismatch} threads" in message, message
        assert "from explicit" in message, message
    else:
        raise AssertionError(
            f"requesting {mismatch} threads against the installed "
            f"{installed} must fail before work"
        )
    assert not conflict_out.exists(), "the conflicting run must stop in its preflight"
    print("CHILD OK")
"""


@pytest.mark.integration
def test_mismatched_ordered_budgets_conflict_before_any_work(tmp_path: Path) -> None:
    """A default install followed by a differing request is refused by name.

    The guard the agreement test depends on: the checked pool owner must keep
    refusing a second, differing in-process budget -- naming both counts and
    both settings sources, before any work starts (the refused run's output
    root never comes into existence) -- rather than silently adopting rayon's
    first-wins semantics.
    """
    result = run_child(tmp_path, _CONFLICT_CHILD, str(_GCS_MODULE_PATH), str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout
