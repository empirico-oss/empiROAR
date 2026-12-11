"""Run-metadata ambiguity must survive the Dagster seams, not be absorbed by them.

Three call sites derive an ``EnvironmentClass`` from an output directory without
naming a run: ``dagster/checks.py::_env_class_from_reader``,
``dagster/component.py`` (blessed-baseline annotation), and
``dagster/promote.py::promote_baseline``. Two of them wrapped the call in
``except (TypeError, ValueError)`` and substituted a default, which caught the
run-metadata errors because those subclassed ``ValueError`` -- turning a hard
failure back into a wrong-but-plausible answer one layer above the module that
exists to prevent exactly that.

These tests drive a *multi-sidecar* directory through each seam. A single-sidecar
fixture is unambiguous by construction and cannot detect this class of bug.
"""

from __future__ import annotations

import json
import pathlib
import shutil
from dataclasses import dataclass
from typing import cast

import dagster as dg
import pytest
from dagster import AssetCheckExecutionContext
from empiroar.results import GwasResults, RoarDataset

from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.primitives import OutputSpec, TestCase, ToolExecution
from empiroar.testkit.core.run_metadata import (
    AmbiguousRunMetadataError,
    RunMetadataError,
    write_tool_runs_marker,
)
from empiroar.testkit.core.value_objects import CodeVersion
from empiroar.testkit.dagster.baseline import baseline_record_from_handle
from empiroar.testkit.dagster.checks import BLESSED_PERFORMANCE_BASELINE_KEY
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from empiroar.testkit.dagster.runtime_config import TestkitRuntime
from fixture_run_metadata import (
    DIVERGENT_MACHINES,
    FAST_DURATION,
    FAST_RUN,
    GWAS_RUN_PREFIX,
    SLOW_RUN,
    metadata_payload,
    write_multi_run_sidecars,
)

GWAS_OUTPUT_TYPE = "gwas_results"


class _FakeCheckContext:
    """Minimal stand-in for the Dagster check context ``_execute_assessment`` reads."""

    class _Run:
        run_id = "check-run"

    run = _Run()


def _divergent_output(root: pathlib.Path, fixture: pathlib.Path) -> pathlib.Path:
    """A GWAS output holding two runs' sidecars recorded on different machines."""
    shutil.copytree(fixture, root, dirs_exist_ok=False)
    write_multi_run_sidecars(root, divergent_machines=True)
    return root


def _marked_output_with_foreign_sidecar(
    root: pathlib.Path,
    fixture: pathlib.Path,
) -> pathlib.Path:
    """Write two divergent sidecars but mark only the materialization-owned run."""
    _divergent_output(root, fixture)
    write_tool_runs_marker(root, (FAST_RUN,))
    return root


def test_run_metadata_errors_are_not_value_errors() -> None:
    """The base class is the mechanism that keeps the seams from swallowing these.

    ``except ValueError`` clauses predate this module; making run-metadata
    failures a ``ValueError`` subclass silently opted them into every one of
    those handlers.
    """
    assert issubclass(RunMetadataError, Exception)
    assert not issubclass(RunMetadataError, ValueError)
    assert issubclass(AmbiguousRunMetadataError, RunMetadataError)


def test_checks_seam_propagates_ambiguity(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Check execution must not silently fall back to ``local``.

    ``env_class`` selects which baseline row a check compares against, so a
    default here scopes the comparison to the wrong machine.
    """
    from empiroar.testkit.dagster.checks import _env_class_from_reader

    root = _divergent_output(tmp_path / "checks", iter1_gwas_fixture)
    reader = GwasResults.from_path(str(root))

    with pytest.raises(AmbiguousRunMetadataError) as excinfo:
        _env_class_from_reader(reader)

    assert "run-metadata sidecars" in str(excinfo.value)


def test_checks_seam_uses_marker_to_exclude_foreign_sidecar(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Checks derive their environment from the materialization's marked run."""
    from empiroar.testkit.dagster.checks import _env_class_from_reader

    root = _marked_output_with_foreign_sidecar(
        tmp_path / "checks-marked", iter1_gwas_fixture
    )
    reader = GwasResults.from_path(str(root))

    assert _env_class_from_reader(reader) == EnvironmentClass.from_machine_info(
        DIVERGENT_MACHINES[FAST_RUN]
    )


def test_checks_seam_propagates_ambiguity_among_marked_sidecars(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """A marker selects scope; it does not permit disagreeing owned records."""
    from empiroar.testkit.dagster.checks import _env_class_from_reader

    root = _divergent_output(tmp_path / "checks-marked-ambiguous", iter1_gwas_fixture)
    write_tool_runs_marker(root, (FAST_RUN, SLOW_RUN))

    with pytest.raises(AmbiguousRunMetadataError):
        _env_class_from_reader(GwasResults.from_path(str(root)))


def test_check_execution_propagates_ambiguity(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """The whole check-execution path, not just the helper, must refuse.

    Exercises ``_execute_assessment``, which is what CI actually runs; the
    swallowed error otherwise reached the check as ``env_class="local"`` and the
    check ran to a green result against a baseline for another machine.
    """
    from empiroar.testkit.core.checks.correctness import PValueConcordance
    from empiroar.testkit.core.interfaces import OutputHandle
    from empiroar.testkit.core.primitives import CheckSpec
    from empiroar.testkit.dagster.baseline import DeltaBaselineRegistry
    from empiroar.testkit.dagster.checks import _execute_assessment
    from empiroar.testkit.dagster.history import DeltaHistoryStore

    root = _divergent_output(tmp_path / "execute", iter1_gwas_fixture)
    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))

    with pytest.raises(AmbiguousRunMetadataError):
        _execute_assessment(
            cast(AssetCheckExecutionContext, _FakeCheckContext()),
            EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
            baseline_registry=DeltaBaselineRegistry(history_store=history_store),
            history_store=history_store,
            primary=OutputHandle(
                root_dir=str(root),
                output_type=GWAS_OUTPUT_TYPE,
                run_id="current-run",
                tool="gwas",
            ),
            spec=CheckSpec(
                name="pvalues_align",
                check=PValueConcordance(),
                kind="assessment",
                primary_output=GWAS_OUTPUT_TYPE,
                compare_to_baseline=True,
            ),
            asset_key=dg.AssetKey(["gwas"]),
            primary_output_type=GWAS_OUTPUT_TYPE,
        )


def test_checks_seam_still_defaults_when_no_sidecar_exists(
    tmp_path: pathlib.Path,
) -> None:
    """A directory with no sidecar has nothing to misattribute, so it defaults.

    Guards the narrowed handler against over-correcting: outputs that carry no
    run metadata must stay runnable for their non-perf checks.
    """
    from empiroar.testkit.dagster.checks import _env_class_from_reader

    root = tmp_path / "empty"
    (root / "metadata").mkdir(parents=True)

    assert _env_class_from_reader(GwasResults.from_path(str(root))).name == "local"


@pytest.fixture
def roar_with_summary(tmp_path: pathlib.Path) -> RoarDataset:
    (tmp_path / "metadata.json").write_text(
        json.dumps({"total_sample_count": 1, "sample_ids": ["s1"]}),
        encoding="utf-8",
    )
    return RoarDataset.from_path(str(tmp_path))


def test_component_skips_baseline_annotation_for_roar(
    roar_with_summary: RoarDataset,
) -> None:
    from empiroar.testkit.dagster.component import _env_class_for_tool_runs

    assert (
        _env_class_for_tool_runs(
            roar_with_summary,
            tool_run_ids=("convert-run",),
            output_path=roar_with_summary.output_path,
        )
        is None
    )


def test_checks_use_local_environment_for_roar(
    roar_with_summary: RoarDataset,
) -> None:
    from empiroar.testkit.dagster.checks import _env_class_from_reader

    assert _env_class_from_reader(roar_with_summary).name == "local"


@dataclass
class _ConsolidatedTileTool:
    """A tool whose output tree holds this run's sidecar plus a merged neighbour.

    This is what a consolidated output tile looks like: the sidecar the run just
    wrote, alongside one collected from another run on another machine. Both the
    IO manager and the asset body can name this run, so neither has to guess --
    which is the point of threading ``run_id`` through.
    """

    fixture_root: pathlib.Path
    base: EmpiroarToolResource

    def code_version(self) -> CodeVersion:
        return self.base.code_version()

    def run(
        self,
        exe: ToolExecution,
        out_dir: str,
        strategy: object,
        context: dg.AssetExecutionContext | None = None,
        config_builders: object = None,
    ) -> RunRef:
        del exe, strategy, config_builders
        dest = pathlib.Path(out_dir)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(self.fixture_root, dest, dirs_exist_ok=False)
        run_id = context.run.run_id if context is not None else dest.name
        write_multi_run_sidecars(dest, divergent_machines=True)
        # Rename the "fast" sidecar to this run so the tree contains one owned
        # record and one foreign one, rather than two foreign ones.
        meta_dir = dest / "metadata"
        payload = metadata_payload(
            run_id,
            duration_seconds=FAST_DURATION,
            machine_info=DIVERGENT_MACHINES[FAST_RUN],
        )
        (meta_dir / f"{GWAS_RUN_PREFIX}{FAST_RUN}.jsonl").unlink()
        (meta_dir / f"{GWAS_RUN_PREFIX}{run_id}.jsonl").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        return RunRef(
            run_id=run_id,
            output_path=str(dest),
            code_version=self.code_version(),
            tool="gwas",
        )


def test_component_seam_reads_the_run_it_produced(
    iter1_gwas_fixture: pathlib.Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    """The asset body must materialize by naming the run it just performed.

    Before the fix it derived an environment from every sidecar and swallowed the
    resulting ambiguity via ``except (TypeError, ValueError)``, annotating the
    output with a baseline resolved for a default ``env_class``. Naming the run
    makes ambiguity unreachable here rather than merely tolerated.
    """
    from empiroar.testkit.dagster.component import TestkitComponent
    from empiroar.testkit.dagster.runner import materializable_assets

    resources = dict(testkit_runtime.resources)
    resources["empiroar_tool"] = _ConsolidatedTileTool(
        fixture_root=iter1_gwas_fixture,
        base=EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
    )
    case = TestCase(
        name="seam-gwas",
        labels={"suite": "seam"},
        tool_executions=(
            ToolExecution(
                tool="gwas",
                inputs={},
                emits=(OutputSpec(GWAS_OUTPUT_TYPE, GWAS_OUTPUT_TYPE),),
            ),
        ),
        checks=(),
    )
    component = TestkitComponent.from_test_cases([case], testkit_runtime)
    built = component.build()
    asset_key = dg.AssetKey(["seam_gwas", "gwas"])

    # A baseline blessed for the machine *this* run reports. The seam only finds
    # it if it derives the env class from this run's sidecar; the swallowed-error
    # path yielded no env class at all and attached no annotation.
    testkit_runtime.baseline_registry.promote(
        baseline_record_from_handle(
            asset_key="/".join(asset_key.path),
            env_class=EnvironmentClass.from_machine_info(
                DIVERGENT_MACHINES[FAST_RUN]
            ).name,
            build_profile="dev",
            kind="performance",
            blessed_run_id="blessed",
            output_handle=str(iter1_gwas_fixture),
        )
    )

    result = dg.materialize(
        materializable_assets(list(built.assets or [])), resources=resources
    )

    assert result.success
    metadata = result.asset_materializations_for_node("seam_gwas__gwas")[0].metadata
    assert BLESSED_PERFORMANCE_BASELINE_KEY in metadata, sorted(metadata)


def test_promote_seam_propagates_ambiguity(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    """Promotion must refuse rather than stamp a guessed ``env_class``.

    The baseline row's ``env_class`` scopes every future perf comparison, so a
    wrong-but-plausible value outlives the promote that produced it.
    """
    from empiroar.testkit.dagster.promote import PromoteRequest, promote_baseline

    run_id = "promote-run"
    addressing = testkit_runtime.addressing
    registry = testkit_runtime.baseline_registry

    asset_key = "promote_ambiguous"
    output_dir = pathlib.Path(addressing.locate(asset_key, run_id))
    _divergent_output(output_dir, iter1_gwas_fixture)

    with pytest.raises(AmbiguousRunMetadataError):
        promote_baseline(
            PromoteRequest(
                asset_key=asset_key,
                kind="performance",
                run_id=run_id,
                output_type=GWAS_OUTPUT_TYPE,
            ),
            baseline_registry=registry,
            output_addressing=addressing,
        )


def test_promote_seam_uses_marker_to_exclude_foreign_sidecar(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    """Promotion stamps the environment from its marked sidecar only."""
    from empiroar.testkit.dagster.promote import PromoteRequest, promote_baseline

    run_id = "promote-marked-run"
    addressing = testkit_runtime.addressing
    asset_key = "promote_marked"
    output_dir = pathlib.Path(addressing.locate(asset_key, run_id))
    _marked_output_with_foreign_sidecar(output_dir, iter1_gwas_fixture)

    result = promote_baseline(
        PromoteRequest(
            asset_key=asset_key,
            kind="performance",
            run_id=run_id,
            output_type=GWAS_OUTPUT_TYPE,
        ),
        baseline_registry=testkit_runtime.baseline_registry,
        output_addressing=addressing,
    )

    assert (
        result.baseline.env_class
        == EnvironmentClass.from_machine_info(DIVERGENT_MACHINES[FAST_RUN]).name
    )
