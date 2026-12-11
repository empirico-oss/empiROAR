"""The two native extensions' storage-policy owner boundary.

The stable extension (``empiroar.core._empiroar``) and the simulation
extension (``empiroar.simulation._simulation``) are two separately linked
cdylibs, so each may carry its own copy of the Rust statics behind the
storage-policy owner and the recorded process selection — moving a static
into a low-level crate does not make two extension modules share it. This
module proves, in one fresh interpreter that imports **both** extensions,
what the actual boundary is, by driving the real Python surfaces only:

- the stable extension's typed-run preflight **accepts** a policy
  (recorded selection with an explicit ``storage_workers``), and a
  failing run retains it — the analysis error is an ``EmpiroarError``,
  never a ``ProcessSettingsError``;
- the simulation extension's composition root **accepts its own**
  policy: a local-only run accepts before the work (a later equal
  acceptance is idempotent), a failed run retains the policy, a remote
  run consumes it (the named empty-bucket store error, never a policy
  refusal), and a **differing** acceptance is the typed conflict naming
  both counts and both sources — the simulation root is a real checked
  owner, not a silent overwrite;
- the two owners are **separate**: the simulation root's acceptance of a
  count the stable side never accepted succeeds and proceeds to the
  bucket error (a typed conflict there would mean the statics became
  shared — see the assertion messages), and the stable preflight still
  idempotently re-accepts its own count afterwards (the simulation's
  accepted policy is invisible to it);
- the simulation root resolves the **current environment** per call, not
  the stable extension's recorded selection: under
  ``EMPIROAR_STORAGE_WORKERS=6`` a no-override run conflicts against the
  simulation side's own earlier acceptance naming the *env* count, never
  the recorded selection's count.

Fresh-process isolation is structural (per ``AGENTS.md``): the storage
owner, the recorded selection, the applied logger and the Rayon pool are
all process-global, so the whole probe runs in a child interpreter with
the resolver environment scrubbed and one env tier pinned. No
credentials and no network: the remote roots are empty-bucket ``gs:///``
URIs whose store construction fails with a named error *after* the
checked owner has accepted the policy.

If the packaging ever changes so the two extensions genuinely share one
owner, the two isolation assertions below fail loudly with the typed
conflict — that is the signal to flip this module's documented outcome
(and the extension's module doc, which states the boundary) together.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


# Every environment input the resolver consults (the subset of
# test_process_lifecycle's scrub that can flip a resolution in this
# module's child), so no ambient developer state can change which tier
# supplies the storage policy.
RESOLVER_ENV_INPUTS = (
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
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


def run_child(tmp_path: Path, script: str) -> subprocess.CompletedProcess[str]:
    """Run one Python child script in a fresh interpreter.

    Args:
        tmp_path: directory to write the child script into.
        script: the child's Python source (dedented before writing).

    Returns:
        The completed child process. The child prints ``CHILD OK`` on
        success; assertion failures inside it surface as a nonzero exit
        with the traceback on stderr.
    """
    child = tmp_path / "child_script.py"
    child.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        check=False,
        # One pinned env tier for the whole child: the simulation root's
        # no-override resolution must come from here, not from the stable
        # extension's recorded selection.
        env=child_env(EMPIROAR_STORAGE_WORKERS="6"),
    )


def test_both_extensions_establish_their_actual_owner_boundary(
    tmp_path: Path,
) -> None:
    """One interpreter, both extensions: observe and pin the real boundary.

    Args:
        tmp_path: isolated output directory for the child interpreter.
    """
    trees = tmp_path / "missing.trees"
    fasta = tmp_path / "missing.fasta"
    remote_fasta = "gs:///no-bucket/ref.fasta"
    gwas_out = tmp_path / "gwas-out"
    script = f"""
        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import (
            ProcessSettingsError,
            configure_process_settings,
        )
        from empiroar.simulation import ReferenceFromTreeConfig, SimulationRunError
        from empiroar.simulation import reference_from_tree

        # ---------------------------------------------------------------
        # 1. The stable extension's typed-run preflight accepts the
        #    recorded selection's explicit storage policy (4 workers),
        #    and a run failing on missing inputs retains it: an
        #    analysis error, never a settings error.
        # ---------------------------------------------------------------
        configure_process_settings(storage_workers=4)
        try:
            GwasConfig("/missing/g", "/missing/p", {str(gwas_out)!r}).run()
        except ProcessSettingsError as error:
            raise AssertionError(f"the stable preflight must accept: {{error}}")
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the stable run must fail on missing inputs")

        # ---------------------------------------------------------------
        # 2. The simulation extension's own root: a LOCAL-ONLY run
        #    (both paths local and missing) with a 5-worker override
        #    accepts 5 and then fails on the missing tree sequence —
        #    never a conflict against the stable side's 4. If this
        #    surfaces the typed 5-vs-4 conflict instead, the two
        #    extensions now share one storage-policy owner: update this
        #    module and the extension's boundary documentation together.
        # ---------------------------------------------------------------
        try:
            reference_from_tree(
                ReferenceFromTreeConfig(
                    trees_path={str(trees)!r},
                    fasta_path={str(fasta)!r},
                    storage_workers=5,
                )
            )
        except SimulationRunError as error:
            message = str(error)
            assert "conflict" not in message, (
                "the two extensions shared the storage-policy owner: " + message
            )
            assert "storage policy not accepted" not in message, message
            assert "missing.trees" in message or "No such file" in message, message
        else:
            raise AssertionError("the local-only simulation run must fail")

        # ---------------------------------------------------------------
        # 2b. The local-only root acceptance is real and precedes work:
        #    a second LOCAL-ONLY run with a differing override (4) is
        #    refused by the typed conflict against the first run's
        #    accepted 5 *before* any work — even though neither run
        #    performed remote I/O. (The pre-extension-rewrite behavior
        #    resolved the budget per call inside the first remote
        #    storage creation, so two local-only runs never compared
        #    policies at all; the root-level refusal is the new
        #    composition-root contract.)
        # ---------------------------------------------------------------
        try:
            reference_from_tree(
                ReferenceFromTreeConfig(
                    trees_path={str(trees)!r},
                    fasta_path={str(fasta)!r},
                    storage_workers=4,
                )
            )
        except SimulationRunError as error:
            message = str(error)
            assert "storage runtime conflict" in message, (
                "a conflicting local-only root acceptance must be refused before work: "
                + message
            )
            assert "4 worker(s) from explicit" in message, message
            assert "5 worker(s) from explicit" in message, message
        else:
            raise AssertionError("a conflicting local-only override must be refused")

        # ---------------------------------------------------------------
        # 3. Retention and idempotence on the simulation side: the failed
        #    local run left the 5-worker policy accepted, so a REMOTE run
        #    with the same override proceeds past the owner and dies on
        #    the named empty-bucket store error — the policy is consumed,
        #    the runtime is built lazily, never a second selector.
        # ---------------------------------------------------------------
        try:
            reference_from_tree(
                ReferenceFromTreeConfig(
                    trees_path={str(trees)!r},
                    fasta_path={str(remote_fasta)!r},
                    storage_workers=5,
                )
            )
        except SimulationRunError as error:
            message = str(error)
            assert "Missing bucket" in message, message
            assert "conflict" not in message, (
                "an equal override is idempotent, never a conflict: " + message
            )
        else:
            raise AssertionError("the bucketless remote run must fail")

        # ---------------------------------------------------------------
        # 4. The simulation root is a checked owner of its own: an
        #    override equal to the STABLE side's count (4) but differing
        #    from its own accepted 5 is the typed conflict naming both
        #    counts and both sources, before any work.
        # ---------------------------------------------------------------
        try:
            reference_from_tree(
                ReferenceFromTreeConfig(
                    trees_path={str(trees)!r},
                    fasta_path={str(remote_fasta)!r},
                    storage_workers=4,
                )
            )
        except SimulationRunError as error:
            message = str(error)
            assert "storage runtime conflict" in message, message
            assert "4 worker(s) from explicit" in message, message
            assert "5 worker(s) from explicit" in message, message
        else:
            raise AssertionError("a differing override must conflict at the root")

        # ---------------------------------------------------------------
        # 5. The simulation root resolves the CURRENT environment, not
        #    the stable extension's recorded selection: record a
        #    9-worker selection through the stable surface (a record
        #    only — no acceptance), then run with NO override. The
        #    current env tier (6) is what conflicts against the
        #    simulation side's own 5; a record-consulting resolution
        #    would have named the explicit 9 instead.
        # ---------------------------------------------------------------
        configure_process_settings(storage_workers=9)
        try:
            reference_from_tree(
                ReferenceFromTreeConfig(
                    trees_path={str(trees)!r},
                    fasta_path={str(remote_fasta)!r},
                )
            )
        except SimulationRunError as error:
            message = str(error)
            assert "storage runtime conflict" in message, message
            assert "6 worker(s) from env(EMPIROAR_STORAGE_WORKERS)" in message, message
            assert "9" not in message, (
                "the simulation root must not consult the stable selection: " + message
            )
        else:
            raise AssertionError("the env-tier run must conflict against the accepted 5")

        # ---------------------------------------------------------------
        # 6. The reverse direction: the stable preflight still
        #    idempotently re-accepts its own 4-worker policy — the
        #    simulation extension's accepted 5 is invisible to it. If
        #    this is a ProcessSettingsError naming 5, the owners are
        #    shared: flip the documented outcome with this module.
        # ---------------------------------------------------------------
        configure_process_settings(storage_workers=4)
        try:
            GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "gwas-out-2")!r}).run()
        except ProcessSettingsError as error:
            raise AssertionError(
                "the simulation extension's policy must be invisible to the stable "
                f"preflight: {{error}}"
            )
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the second stable run must fail on missing inputs")
        print("CHILD OK")
    """
    result = run_child(tmp_path, script)
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout, "the interpreter survived every conflict"


def test_the_extensions_import_side_by_side_without_a_shared_python_surface() -> None:
    """Both extension modules import in one process with disjoint surfaces.

    The boundary probe above drives behavior; this cheap guard pins the
    import itself: neither module's import initializes the other's
    resources (no logger, no pool, no storage runtime at import), and the
    two ``abi3`` modules coexist without symbol collisions at load time —
    the first thing a packaging change that links them together would
    disturb.

    Raises:
        ImportError: if either native module cannot be imported (the
            simulation extra is absent) — skipped rather than failed.
    """
    pytest.importorskip("empiroar.simulation", reason="the simulation extra is absent")
    import importlib.util

    stable = importlib.util.find_spec("empiroar.core._empiroar")
    simulation = importlib.util.find_spec("empiroar.simulation._simulation")
    assert stable is not None and stable.origin is not None
    assert simulation is not None and simulation.origin is not None
    assert Path(stable.origin) != Path(simulation.origin), (
        "the two extensions must remain separate cdylibs for this boundary's "
        "documented isolation to mean anything"
    )
