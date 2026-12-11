#!/usr/bin/env python3
"""Run one GWAS through a JSON-backed session's typed GWAS handle.

This is a local integration-test harness for the same argument set used by
the small-run end-to-end GWAS invocation. Fill in the constants in
:func:`run_with_local_constants` and execute this file.
"""

from __future__ import annotations

from typing import Literal

from empiroar.results import GwasResults

from empiroar.workflows import JsonRunStateBackend, SessionContext
from empiroar.workflows.runs import ToolRun


def run_gwas_executor(
    *,
    tags: list[str],
    sample_id_column: str,
    variant_list: str,
    phenotype_list: str,
    genetic_data: str,
    phenotype_data: str,
    covariate_data: str,
    output: str,
    sample_set: dict[str, str],
    loco_root: str,
    trait_type: Literal["binary", "quantitative"],
    firth_threshold: float,
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"],
    threads: int,
    state_dir: str,
) -> ToolRun[GwasResults]:
    """Execute one singleton GWAS command through the session's GWAS handle.

    Parameters match the CLI flags from the small-run GWAS invocation, plus
    ``state_dir`` for the durable JSON run state. No invoker is configured
    anywhere: the local subprocess fallback is constructed only when the
    execution actually starts, so composing the session and the spec stays
    usable on a machine without the ``empiroar`` binary.

    Args:
        tags: Values for ``--tags``.
        sample_id_column: Value for ``--sample-id-column``.
        variant_list: Path for ``--variant-list``.
        phenotype_list: Path for ``--phenotype-list``.
        genetic_data: Path for ``--genetic-data``.
        phenotype_data: Path for ``--phenotype-data``.
        covariate_data: Path for ``--covariate-data``.
        output: Path for ``--output``.
        sample_set: Mapping of sample-set id to sample-list path, matching
            repeated ``--sample-set id=path`` flags.
        loco_root: Path for ``--loco-root``.
        trait_type: Value for ``--trait-type``.
        firth_threshold: Value for ``--firth-threshold``.
        write_mode: Value for ``--write-mode``.
        threads: Value for ``--threads``.
        state_dir: Local directory dedicated to this run's JSON state.

    Returns:
        The completed :class:`~empiroar.workflows.runs.ToolRun`.
    """
    ctx = SessionContext(state_backend=JsonRunStateBackend(state_dir))
    spec = ctx.tools.gwas(
        genetic_data,
        phenotype_data,
        output,
        covariate_data=covariate_data,
        phenotype_list=phenotype_list,
        loco_root=loco_root,
        firth_threshold=firth_threshold,
        sample_set=sample_set,
        write_mode=write_mode,
        variant_list=variant_list,
        trait_type=trait_type,
        tags=tags,
        sample_id_column=sample_id_column,
        covariates=[
            "EstimatedAge",
            "EstimatedAge2",
            "Sex",
            "GenotypingBatch_Hash1",
            "GenotypingBatch_Hash2",
            "GenotypingBatch_Hash3",
            "GenotypingBatch_Hash4",
            "AssessmentCentre_Hash1",
            "AssessmentCentre_Hash2",
            "AssessmentCentre_Hash3",
            "AssessmentCentre_Hash4",
            "AssessmentCentre_Hash5",
            "AssessmentCentre_Hash6",
            "AssessmentCentre_Hash7",
            "AssessmentCentre_Hash8",
            "PC1",
            "PC2",
            "PC3",
            "PC4",
            "PC5",
            "PC6",
            "PC7",
            "PC8",
            "PC9",
            "PC10",
        ],
        threads=threads,
    )
    # The spec is a typed frozen value over this session's JSON backend; the
    # JSON state root owns one run subdirectory per execution under
    # ``state_dir``, and ``spec.run()`` blocks until the run is terminal.
    return spec.run()


def run_with_local_constants() -> ToolRun[GwasResults]:
    """Wire dataset paths into :func:`run_gwas_executor`.

    Replace the empty path constants before running.
    """
    tags = ["small_integration_test"]
    sample_id_column = "person_id"
    variant_list = ""
    phenotype_list = ""
    genetic_data = ""
    phenotype_data = ""
    covariate_data = ""
    output = "tmp/empiroar-workflows/testing/gwas_executor"
    sample_set: dict[str, str] = {"eur": ""}
    loco_root = ""
    trait_type = "binary"
    firth_threshold = 0.05
    write_mode = "overwrite"
    threads = 4

    import os
    from uuid import uuid4

    state_dir = f"tmp/empiroar-workflows/testing/state-dirs/{str(uuid4())}"

    os.makedirs(output, exist_ok=True)

    return run_gwas_executor(
        tags=tags,
        sample_id_column=sample_id_column,
        variant_list=variant_list,
        phenotype_list=phenotype_list,
        genetic_data=genetic_data,
        phenotype_data=phenotype_data,
        covariate_data=covariate_data,
        output=output,
        sample_set=sample_set,
        loco_root=loco_root,
        trait_type=trait_type,
        firth_threshold=firth_threshold,
        write_mode=write_mode,
        threads=threads,
        state_dir=state_dir,
    )


if __name__ == "__main__":
    run = run_with_local_constants()
    print(run.status.value)
    for step in run.steps:
        print(step.step_key, step.status.value)
