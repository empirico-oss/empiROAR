"""Run one batched GWAS on GCP Cloud Batch from a local machine.

This is the All of Us workspace smoke-and-example script: it opens one
session over a durable JSON state root, installs a
:class:`~empiroar.workflows.invokers.gcp.batch.GcpBatchInvoker` as the GWAS
tool's default invoker, and runs one generated
:class:`~empiroar.core.GwasConfig` through the fluent call-first chain
``ctx.tools.gwas(...).batched(...).run(...)`` -- every step runs as
one Cloud Batch job against the workspace's own project. Fill in the
dataset constants in :func:`run_local` before executing this file.

Usage::

    python run_local.py --project YOUR_PROJECT_ID [PROFILE]

The Google Cloud project comes from ``--project``, else the ``GCP_PROJECT``
variable an All of Us workspace sets, else ``GOOGLE_CLOUD_PROJECT``; there is
no built-in default.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping


from empiroar.workflows import JsonRunStateBackend, SessionContext
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchOverrides,
)

#: Environment variables consulted for the project, in priority order.
PROJECT_ENV_VARS = ("GCP_PROJECT", "GOOGLE_CLOUD_PROJECT")

#: Fill these in with the dataset you want to run.
GENETIC_DATA = ""
PHENOTYPE_DATA = ""
COVARIATE_DATA = ""
SAMPLE_SETS: dict[str, str] = {}
PHENOTYPES: list[str] = []
CHROMOSOMES: list[str] = []
OUTPUT = ""


def resolve_project_id(project: str | None, env: Mapping[str, str]) -> str:
    """Pick the Google Cloud project to create Batch jobs in.

    Inside an All of Us workspace the caller sits inside the VPC Service
    Controls perimeter, so Batch jobs must be created in the workspace's own
    project (``$GCP_PROJECT``); any other project is refused with
    SECURITY_POLICY_VIOLATED.

    Args:
        project: Value of ``--project``, if given.
        env: Environment to read the fallback variables from.

    Returns:
        The project ID.

    Raises:
        ValueError: If neither ``--project`` nor a fallback variable is set.
    """
    candidates = [project, *(env.get(name) for name in PROJECT_ENV_VARS)]
    project_id = next((value for value in candidates if value), None)
    if project_id is None:
        raise ValueError(
            "No Google Cloud project configured: pass --project or set "
            + " or ".join(PROJECT_ENV_VARS)
        )
    return project_id


def run_local(project_id: str, profile: str | None = None) -> None:
    batch_invoker = GcpBatchInvoker(
        region="us-central1",
        overrides=GcpBatchOverrides(
            project_id=project_id,
            docker_image="empirico/empiroar:latest",
        ),
        machine_type="e2-standard-2",
        job_profile=profile,
    )
    ctx = SessionContext(state_backend=JsonRunStateBackend("./test-runs"))
    # A per-tool default: every GWAS execution on this session resolves to
    # the GCP backend while the other tools stay on the lazy local
    # fallback; an explicit ``invoker=`` argument would win per call.
    ctx.tools.gwas.set_default_invoker(batch_invoker)
    # One step per (sample set, phenotype chunk, chromosome): the fluent
    # chain validates batching options through the real GwasBatching model
    # and executes the model's own split as one run, each step becoming one
    # independently scheduled Cloud Batch job sharing the one output root.
    run = (
        ctx.tools.gwas(
            genetic_data=GENETIC_DATA,
            phenotype_data=PHENOTYPE_DATA,
            covariate_data=COVARIATE_DATA,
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
            sample_set=SAMPLE_SETS,
            phenotypes=PHENOTYPES,
            target_chromosomes=CHROMOSOMES,
            output=OUTPUT,
            write_mode="error-if-exists",
        )
        .batched()
        .run(max_concurrency=2)
    )
    print(run.status.value)
    for step in run.steps:
        print(step.step_key, step.status.value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("profile", nargs="?", default=None)
    parser.add_argument("--project", default=None)
    args = parser.parse_args(sys.argv[1:])
    try:
        resolved_project = resolve_project_id(args.project, os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    run_local(resolved_project, profile=args.profile)
