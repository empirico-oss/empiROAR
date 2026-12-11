"""GWAS fit-batch placement through the coordinator.

The invoker ranks a fixed machine order and submits the first candidate.
Submitted argv carries the planned phenotype list verbatim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from empiroar.workflows.tools.gwas.gwas import GwasBatching
from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
from empiroar.workflows.invokers.gcp.placement import PlacementCandidate
from empiroar.workflows.model import InvocationContext, ToolCommand, ToolRunStatus
from .support import (
    BackendProbe,
    FakeHandle,
    FakeInvoker,
    ScriptedStep,
    gwas_config,
    handle_for,
    session_for,
    step_scripts,
)


class PlacementCoordinatorInvoker(FakeInvoker):
    """FakeInvoker exposing ``rank_pool``/``submit_placement``.

    Ranks a fixed machine order, records every candidate's argv per step,
    and submits the first candidate through the scripted base class.
    """

    def __init__(
        self,
        scripts: Mapping[str, ScriptedStep],
        *,
        ranked: Sequence[ResolvedInstance],
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        super().__init__(scripts, empiroar_binary=empiroar_binary)
        self.ranked = tuple(ranked)
        self.ranked_commands: list[ToolCommand] = []
        self.candidate_commands: dict[str, list[ToolCommand]] = {}

    def rank_pool(
        self, command: ToolCommand, context: InvocationContext
    ) -> tuple[ResolvedInstance, ...]:
        self.ranked_commands.append(command)
        return self.ranked

    def submit_placement(
        self, candidates: Sequence[PlacementCandidate], context: InvocationContext
    ) -> FakeHandle:
        first = candidates[0]
        self.candidate_commands[first.command.step_key] = [
            candidate.command for candidate in candidates
        ]
        return super().submit(first.command, context)


def test_gwas_fit_batch_placement_submits_the_planned_phenotype_lists_verbatim(
    tmp_path: Path,
) -> None:
    """A below-floor draw is skipped in-strategy; submits carry the planned list."""
    config = gwas_config(
        phenotypes=[f"p{index}" for index in range(1, 12)],
        target_chromosomes=["chr1", "chr22"],
    )
    batching = GwasBatching(fit_batch_to_instance=True)
    steps = batching.split(config)
    assert len(steps) > 1, "the fixture must emit several chunked steps"

    invoker = PlacementCoordinatorInvoker(
        step_scripts(**{key: True for key in steps.step_keys}),
        ranked=(ResolvedInstance("c4-highcpu-4", "pd-balanced", 1),),
    )
    context = session_for(invoker, BackendProbe())
    run = handle_for(steps, context).run(steps, max_concurrency=2)

    assert run.status is ToolRunStatus.SUCCEEDED
    planned = {
        key: ",".join(config_.phenotypes)
        for config_, key in zip(steps.configs, steps.step_keys, strict=True)
    }
    assert [command.step_key for command in invoker.submissions] == list(
        steps.step_keys
    )
    for command in invoker.submissions:
        argv = command.argv
        assert argv[argv.index("--phenotypes") + 1] == planned[command.step_key]
    # Every candidate per step carries the full list, including the first.
    assert sorted(invoker.candidate_commands) == sorted(planned)
    for step_key, candidates in invoker.candidate_commands.items():
        assert candidates
        for candidate in candidates:
            argv = candidate.argv
            assert argv[argv.index("--phenotypes") + 1] == planned[step_key]
