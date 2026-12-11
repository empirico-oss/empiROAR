from pathlib import Path

import dagster as dg
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.invokers import GwasDefaultInvocationStrategy
from empiroar.testkit.core.primitives import CheckSpec, OutputSpec, ToolExecution
from empiroar.testkit.core.readers import DEFAULT_READERS, get_reader
from empiroar.testkit.core.run_metadata import (
    MissingRunMetadataError,
    select_run_metadata_records,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.capture import failure_hook_placeholder
from empiroar.testkit.dagster.checks import assessment_check
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from gwas_inputs import build_minimal_gwas_config
from empiroar.dev.fixtures import ensure_parquet_results
from skeleton_paths import SkeletonPathsResource

GWAS_ASSET_KEY = dg.AssetKey("gwas")
GWAS_OUTPUT_TYPE = "gwas_results"
# Run ids of the packaged iter1 sidecars that ``ensure_parquet_results`` writes.
_FIXTURE_RUN_IDS = ("run001", "run002")


def _ensure_parquet_results_without_foreign_metadata(output_root: Path) -> None:
    """Backfill fixture parquet results without their run-metadata sidecars.

    The fixture describes a run on a different machine than the one that just
    executed. Leaving its sidecars next to the real one would make the directory
    disagree with itself about environment class, so only the parquet payload is
    kept and the real run remains the sole metadata record.
    """
    ensure_parquet_results(output_root)
    for run_id in _FIXTURE_RUN_IDS:
        (output_root / "metadata" / f"gwas_run__{run_id}.jsonl").unlink(missing_ok=True)


PVALUE_CHECK_SPEC = CheckSpec(
    name="pvalues_align",
    check=PValueConcordance(),
    kind="assessment",
    primary_output="gwas_results",
    compare_to_baseline=True,
)


@dg.asset(
    key=GWAS_ASSET_KEY,
    group_name="skeleton",
    compute_kind="empiroar",
    io_manager_key="output_io",
)
def gwas(
    context: dg.AssetExecutionContext,
    empiroar_tool: EmpiroarToolResource,
    skeleton_paths: SkeletonPathsResource,
    output_addressing: OutputAddressing,
    baseline_registry: DeltaBaselineRegistry,
) -> OutputHandle:
    asset_key = "/".join(context.asset_key.path)
    output_dir = output_addressing.allocate(asset_key, context.run.run_id)

    input_root = Path(skeleton_paths.scratch_root) / "inputs"
    config = build_minimal_gwas_config(input_root)
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": config},
    )
    run_ref = empiroar_tool.run(
        exe, output_dir, GwasDefaultInvocationStrategy(), context
    )
    _ensure_parquet_results_without_foreign_metadata(Path(run_ref.output_path))

    code_version = run_ref.code_version
    reader = get_reader(GWAS_OUTPUT_TYPE, run_ref.output_path, DEFAULT_READERS)
    try:
        env_class_name = EnvironmentClass.from_agreed_records(
            select_run_metadata_records(
                reader.metadata,
                run_ids=run_ref.tool_run_ids,
                output_path=reader.output_path,
            ),
            output_path=reader.output_path,
        ).name
    except (TypeError, FileNotFoundError, MissingRunMetadataError):
        env_class_name = "local"
    handle = OutputHandle(
        root_dir=run_ref.output_path,
        output_type=GWAS_OUTPUT_TYPE,
        run_id=context.run.run_id,
        tool=run_ref.tool,
        case_id="skeleton",
        commit=code_version.commit,
        tool_version=code_version.tool_version,
        build_profile=code_version.build_profile,
        feature_flags=code_version.feature_flags,
        target_arch=code_version.target_arch,
        invocation_mechanism=code_version.invocation_mechanism,
    )
    baseline_registry.promote(
        baseline_record_from_handle(
            asset_key=asset_key,
            env_class=env_class_name,
            build_profile=code_version.build_profile,
            kind="correctness",
            blessed_run_id=context.run.run_id,
            output_handle=run_ref.output_path,
            commit=code_version.commit,
            invocation_mechanism=code_version.invocation_mechanism,
        )
    )
    return handle


gwas_pvalues_check = assessment_check(
    PVALUE_CHECK_SPEC,
    GWAS_ASSET_KEY,
    primary_output_type=GWAS_OUTPUT_TYPE,
    readers=DEFAULT_READERS,
)

gwas_job = dg.define_asset_job(
    "gwas_job",
    selection=[gwas],
    hooks={failure_hook_placeholder},
)
