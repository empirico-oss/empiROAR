"""Every config this package builds is one the extension accepts.

The Rust config structs carry ``#[serde(default, deny_unknown_fields)]``, so a
key this package renames, invents or drops is refused by name. That makes the
contract checkable without running a simulation: point an otherwise valid config
at an input that does not exist and the failure must be
:class:`SimulationRunError` (the config was understood, the run could not
proceed) rather than :class:`SimulationConfigError` (the two sides disagree about
the config's shape).

These tests are the reason the package can be edited without a tree sequence to
hand. The end-to-end test covers what a real run produces; this covers only
whether the two halves still speak the same language.

Every scenario that drives a run executes in a **fresh child interpreter**
with the resolver environment scrubbed: since the storage-policy owner
change, the extension's composition root *accepts* a policy before every
run, and that owner is process-global — in one shared pytest process the
runs' accepted policies would collide (an explicit ``storage_workers``
override beside a derived one) and the later scenarios would fail on the
typed conflict instead of on their deliberately absent inputs, silently
weakening exactly the assertion this file exists to make. The same
fresh-process discipline the storage-lifecycle suites apply, at the
granularity of one child per scenario.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from empiroar.simulation import (
    ReferenceFromTreeConfig,
    SimulationConfigError,
    SimulationRunError,
    TreesToRoarConfig,
    reference_from_tree,
)
from empiroar.simulation import _simulation

# Every environment input the resolver consults (the subset of
# test_process_lifecycle's scrub), so no ambient developer state can change
# which tier supplies the storage policy inside a scenario's child.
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

# The imports every scenario shares; the scenario bodies below build their
# own configs and assert on the outcome of one call.
_CHILD_PRELUDE = """
from empiroar.simulation import SimulationConfigError, SimulationRunError
from empiroar.simulation import _simulation
"""


def run_scenario(
    tmp_path: Path, scenario: str, **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run one contract scenario in a fresh interpreter.

    Args:
        tmp_path: directory to write the child script into.
        scenario: the scenario's Python source (dedented before writing,
            run after the shared imports).
        **env_overrides: environment variables applied on top of the
            scrubbed base.

    Returns:
        The completed child process. The scenario prints ``CHILD OK`` on
        success; assertion failures inside it surface as a nonzero exit
        with the traceback on stderr.
    """
    child = tmp_path / "child_script.py"
    # The prelude is written at zero indentation; only the scenario carries
    # the test's own indentation, so dedent it alone — dedenting the two
    # together would compute a zero common prefix (the prelude sets it) and
    # leave the scenario indented.
    child.write_text(_CHILD_PRELUDE + textwrap.dedent(scenario), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in env_overrides.items():
        if value is not None:
            env[key] = value
    return subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_a_fully_populated_reference_config_is_understood(tmp_path: Path) -> None:
    """Every field of the reference config reaches the extension verbatim.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        from empiroar.simulation import ReferenceFromTreeConfig, SingleChrom, PlanPolicy, AlleleLabelling, reference_from_tree

        config = ReferenceFromTreeConfig(
            trees_path={str(tmp_path / "absent.trees")!r},
            fasta_path={str(tmp_path / "ref.fasta")!r},
            chroms=SingleChrom("chr7"),
            policy=PlanPolicy(
                allele_labelling=AlleleLabelling.REQUIRE_NUCLEOTIDE,
                alt_major_fraction=0.25,
                alt_major_seed=11,
            ),
            storage_workers=4,
        )
        try:
            reference_from_tree(config)
        except SimulationConfigError:
            raise AssertionError("the reference config must be understood")
        except SimulationRunError as error:
            assert "absent.trees" in str(error), str(error)
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_an_old_payload_with_storage_workers_is_understood(tmp_path: Path) -> None:
    """``storage_workers`` predates the storage-budget work and must stay valid.

    The extension resolves it as the explicit tier of the same settings
    layering the stable extension uses, so a payload carrying it passes the
    shape check (no :class:`SimulationConfigError`) and proceeds into the
    run — which then fails for the *input's* absence, exactly as the test
    above does for a config without the field. Sent directly to the
    extension, so the assertion is on the extension's own ``RunError``
    (the package wrapper translates it into
    :class:`SimulationRunError`).

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    payload = {
        "trees_path": str(tmp_path / "absent.trees"),
        "fasta_path": str(tmp_path / "ref.fasta"),
        "storage_workers": 4,
    }
    result = run_scenario(
        tmp_path,
        f"""
        import json

        payload = {payload!r}
        try:
            _simulation.reference_from_tree(json.dumps(payload))
        except _simulation.ConfigError:
            raise AssertionError("the pre-storage-budget payload must be understood")
        except _simulation.RunError as error:
            assert "absent.trees" in str(error), str(error)
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_a_legacy_zero_storage_workers_override_uses_the_selected_budget(
    tmp_path: Path,
) -> None:
    """The old zero sentinel still means to use the selected/default budget.

    The run therefore reaches the deliberately absent tree path instead of
    failing settings resolution on ``runtime.storage_workers`` — and the
    root acceptance that precedes it resolves cleanly under the scrubbed
    child environment, so the observed error is the input's absence, not a
    policy conflict from a sibling scenario.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        from empiroar.simulation import ReferenceFromTreeConfig, reference_from_tree

        config = ReferenceFromTreeConfig(
            trees_path={str(tmp_path / "absent.trees")!r},
            fasta_path={str(tmp_path / "ref.fasta")!r},
            storage_workers=0,
        )
        try:
            reference_from_tree(config)
        except SimulationRunError as error:
            message = str(error)
            assert "runtime.storage_workers" not in message, message
            assert "conflict" not in message, message
            assert "absent.trees" in message, message
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_a_fully_populated_ingest_config_is_understood(tmp_path: Path) -> None:
    """Includes ``ChromSpec``, the other arm of the internally tagged layout enum.

    ``SingleChrom`` and ``ChromSpec`` serialise to different key sets under
    the same ``kind`` discriminator, so one arm being right says nothing
    about the other.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        from empiroar.simulation import (
            ChromSpec, PlanPolicy, ReferenceUnalignedVariants,
            TreesToRoarConfig, WriteTuning, trees_to_roar,
        )

        config = TreesToRoarConfig(
            trees_path={str(tmp_path / "absent.trees")!r},
            output_path={str(tmp_path / "out.roar")!r},
            chroms=ChromSpec("chr1:0-1000,chr2:1000-2000"),
            policy=PlanPolicy(alt_major_fraction=0.0),
            reference_fasta={str(tmp_path / "ref.fasta")!r},
            unaligned_variants=ReferenceUnalignedVariants.DROP,
            memory_ceiling_bytes=1 << 30,
            tuning=WriteTuning(threads=2, rows_per_batch=128, batches_per_file=4),
            description="config contract",
        )
        try:
            trees_to_roar(config)
        except SimulationConfigError:
            raise AssertionError("the ingest config must be understood")
        except SimulationRunError as error:
            assert "absent.trees" in str(error), str(error)
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_a_fully_populated_missingness_config_is_understood(tmp_path: Path) -> None:
    """A missingness config round-trips through the extension.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        from empiroar.simulation import AddMissingnessConfig, WriteTuning, add_missingness

        config = AddMissingnessConfig(
            input_path={str(tmp_path / "absent.roar")!r},
            output_path={str(tmp_path / "masked.roar")!r},
            variant_rate=0.1,
            sample_rate=0.05,
            seed=99,
            tuning=WriteTuning(threads=1),
            description="config contract",
        )
        try:
            add_missingness(config)
        except SimulationConfigError:
            raise AssertionError("the missingness config must be understood")
        except SimulationRunError as error:
            assert "absent.roar" in str(error), str(error)
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_a_fully_populated_cohort_config_is_understood(tmp_path: Path) -> None:
    """The orchestrator config, with every optional step populated, is understood.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        from empiroar.simulation import (
            MissingnessStep, PlanPolicy, ReferenceUnalignedVariants,
            SimulateCohortConfig, SingleChrom, WriteTuning, simulate_cohort_to_roar,
        )

        config = SimulateCohortConfig(
            trees_path={str(tmp_path / "absent.trees")!r},
            output_path={str(tmp_path / "out.roar")!r},
            chroms=SingleChrom("chr21"),
            policy=PlanPolicy(alt_major_fraction=0.5, alt_major_seed=3),
            reference_fasta={str(tmp_path / "ref.fasta")!r},
            unaligned_variants=ReferenceUnalignedVariants.KEEP,
            missingness=MissingnessStep(
                output_path={str(tmp_path / "masked.roar")!r},
                variant_rate=0.02,
                sample_rate=0.01,
                seed=7,
            ),
            memory_ceiling_bytes=1 << 28,
            tuning=WriteTuning(threads=2),
            description="config contract",
        )
        try:
            simulate_cohort_to_roar(config)
        except SimulationConfigError:
            raise AssertionError("the cohort config must be understood")
        except SimulationRunError as error:
            assert "absent.trees" in str(error), str(error)
        else:
            raise AssertionError("the absent input must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_a_key_the_extension_does_not_know_is_refused_rather_than_ignored(
    tmp_path: Path,
) -> None:
    """The property the other tests in this file rest on.

    Without ``deny_unknown_fields`` every assertion above would pass for a package
    whose keys had drifted entirely, because an ignored key and an honoured one
    fail identically once the input is missing. Sent directly to the extension
    rather than through :mod:`empiroar.simulation.runner`, since the typed
    configs cannot express a key that does not exist. The refusal happens in
    deserialisation, before the composition root accepts anything, so this
    stays safe inside the shared pytest process.
    """
    payload = TreesToRoarConfig(
        trees_path=str(tmp_path / "absent.trees"),
        output_path=str(tmp_path / "out.roar"),
    ).to_json_dict()
    payload["rows_per_batch"] = 1024  # a real field, but of `tuning`, not the config

    with pytest.raises(_simulation.ConfigError) as refused:
        _simulation.trees_to_roar(json.dumps(payload))
    assert "rows_per_batch" in str(refused.value)


def test_a_rejected_config_carries_the_document_that_was_rejected(
    tmp_path: Path,
) -> None:
    """A config error is a version skew, and the document is the evidence.

    ``add_missingness`` validates its rates before it reads anything, so a
    vacuous pair is refused without needing an input dataset to exist. The
    root acceptance that precedes the run makes the scenario a child of
    this process (see the module docstring), and the child performs the
    exact attribute assertion: the raised error carries the document the
    operation was given.

    Args:
        tmp_path: isolated directory for the child interpreter.
    """
    result = run_scenario(
        tmp_path,
        f"""
        import json

        from empiroar.simulation import AddMissingnessConfig, add_missingness

        config = AddMissingnessConfig(
            input_path={str(tmp_path / "in.roar")!r},
            output_path={str(tmp_path / "out.roar")!r},
            variant_rate=0.0,
        )
        try:
            add_missingness(config)
        except SimulationRunError as failed:
            assert json.loads(failed.config_json) == config.to_json_dict(), (
                str(failed)
            )
        else:
            raise AssertionError("the vacuous rates must fail the run")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_the_two_config_failures_are_distinguishable() -> None:
    """``SimulationConfigError`` and ``SimulationRunError`` are siblings, not a
    hierarchy: a caller reacts to "your package and your extension disagree" by
    upgrading one of them, and to "the run failed" by fixing the inputs.
    """
    assert not issubclass(SimulationConfigError, SimulationRunError)
    assert not issubclass(SimulationRunError, SimulationConfigError)


def test_in_process_runs_share_one_owner_and_conflict_by_name() -> None:
    """The composition-root acceptance is observable from this process too.

    The child scenarios above isolate each run's owner; this pins the
    in-process consequence the children exist to avoid: one in-process
    operation whose root accepted a policy makes a *differing* acceptance
    in the same interpreter the typed conflict, naming the requested
    count with its explicit source. Whichever count the first call
    accepted (the process's selected tier), the differing request is
    refused against it — the same one-consistent-policy-per-process
    discipline the storage lifecycle suites apply, observed rather than
    assumed here.
    """
    # First: a no-override run accepts the process's selected policy and
    # fails on its absent input (whatever error that is, the owner now
    # holds a policy).
    with pytest.raises(SimulationRunError):
        reference_from_tree(
            ReferenceFromTreeConfig(
                trees_path="/absent/cohort.trees",
                fasta_path="/absent/ref.fasta",
            )
        )
    # Then: a differing explicit override is the typed conflict, before
    # any work.
    with pytest.raises(SimulationRunError) as failed:
        reference_from_tree(
            ReferenceFromTreeConfig(
                trees_path="/absent/cohort.trees",
                fasta_path="/absent/ref.fasta",
                storage_workers=10_000,
            )
        )
    message = str(failed.value)
    assert "storage runtime conflict" in message, message
    assert "10000 worker(s) from explicit" in message, message
