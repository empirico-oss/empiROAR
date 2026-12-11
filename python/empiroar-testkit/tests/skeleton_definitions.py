"""Walking-skeleton Dagster definitions for integration tests."""

from __future__ import annotations

import dagster as dg

from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from gwas_raw_asset import gwas, gwas_job, gwas_pvalues_check
from skeleton_paths import SkeletonPathsResource

SKELETON_MODULE = "skeleton_definitions"

testkit_runtime = build_testkit_runtime()
resources = {
    **testkit_runtime.resources,
    "skeleton_paths": SkeletonPathsResource(),
}

defs = dg.Definitions(
    assets=[gwas],
    asset_checks=[gwas_pvalues_check],
    jobs=[gwas_job],
    resources=resources,
)
