from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from dagster import AssetsDefinition, DagsterInstance, Definitions
from pydantic import BaseModel

from empiroar.testkit.core.interfaces import CohortFilter
from empiroar.testkit.core.invokers import PROCESS_THREAD_BUDGET_METADATA_KEY
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import DatasetRegistry
from empiroar.testkit.core.primitives import DatasetRef, TestCase, is_input_dataset_ref
from empiroar.testkit.core.paths import local_path, to_upath
from empiroar.testkit.adapters.catalog import catalog_entries_from_settings
from empiroar.testkit.dagster.definitions import _merged_test_cases
from empiroar.testkit.dagster.component import asset_key_from_string
from empiroar.testkit.dagster.capture import backfill_history_store
from empiroar.testkit.dagster.cohort_viz import (
    cohort_metric_frame,
    write_cohort_metric_svg,
)
from empiroar.testkit.dagster.promote import (
    PromoteRequest,
    PromoteResult,
    promote_baseline,
    promote_run_tool_executions,
)
from empiroar.testkit.cli import present
from empiroar.testkit.dagster.reporting import (
    build_run_report,
    list_cases_from_defs,
    list_selected_cases_from_defs,
    query_history,
)
from empiroar.testkit.dagster.reporting_models import (
    CatalogCase,
    CatalogCaseJson,
    CatalogListJson,
    HistoryListJson,
    PromotedBaselineJson,
    RunCommandResultJson,
    RunReport,
)
from empiroar.testkit.dagster.runner import (
    RunRequest,
    extract_failure_from_run,
    reconcile_run,
    run_selected_assets,
)
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.dagster.selection import dagster_select_from_cases
from empiroar.testkit.dagster.sync import (
    sync_history_store,
    verify_history_store_readable,
)
from empiroar.testkit.dagster.workspace import (
    materialize_dagster_config,
    materialize_workspace,
)
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import (
    DAGSTER_HOME,
    get_settings,
    project_root,
    settings_as_env,
)

if TYPE_CHECKING:
    from empiroar.testkit.cli.app import (
        BackfillCommand,
        CacheWarmCommand,
        CohortPlotCommand,
        DevCommand,
        HistoryCommand,
        ListCommand,
        PromoteCommand,
        PromoteRunCommand,
        RunCommand,
        SyncCommand,
    )


def _load_definitions(module_name: str) -> object:
    module = importlib.import_module(module_name)
    definitions = getattr(module, "defs", None)
    if definitions is None:
        msg = f"module {module_name!r} has no defs export"
        raise ValueError(msg)
    return definitions


def _emit_json(payload: object, *, output_path: str | None, as_json_flag: bool) -> None:
    if isinstance(payload, BaseModel):
        data = payload.model_dump()
    else:
        data = payload
    text = json.dumps(data, sort_keys=True, indent=2)
    if output_path:
        to_upath(output_path).write_text(f"{text}\n", encoding="utf-8")
    if as_json_flag or output_path is None:
        print(text)


def cmd_list(args: ListCommand) -> int:
    definitions = cast(Definitions, _load_definitions(args.module))
    cases = list_cases_from_defs(definitions)
    if args.emit_json:
        _emit_json(
            CatalogListJson(
                cases=[CatalogCaseJson.from_catalog_case(case) for case in cases]
            ),
            output_path=None,
            as_json_flag=True,
        )
    else:
        present.show_case_catalog(cases)
    return 0


def cmd_cache_warm(args: CacheWarmCommand) -> int:
    """Resolve the catalog entries referenced by the selected case assets."""
    settings = get_settings()
    plugins = resolve_plugins(settings)
    default_input_mapping = (
        settings.catalog.default_input_mapping if settings.catalog is not None else {}
    )
    cases = _merged_test_cases(
        default_input_mapping,
        strategies=plugins.strategies,
        checks=plugins.checks,
        provider_cases=plugins.test_cases,
        provider_case_configs=plugins.case_configs,
    )
    definitions = cast(Definitions, _load_definitions(args.module))
    selected_keys = {
        item.asset_key
        for item in list_selected_cases_from_defs(definitions, args.select)
    }
    if args.select is not None and not selected_keys:
        raise SystemExit(f"no catalog cases matched selection {args.select!r}")

    refs = _selected_dataset_refs(cases, selected_keys)

    catalog = DatasetCatalogRegistry()
    if settings.catalog is not None:
        catalog.register_many(
            catalog_entries_from_settings(settings.catalog, settings_dir=project_root())
        )
    registry = DatasetRegistry(
        catalog,
        repo_root=project_root(),
        cache_root=settings.paths.reference_cache_dir,
        reference_settings=settings.reference,
    )
    records: list[dict[str, object]] = []
    for ref in sorted(refs.values(), key=lambda item: (item.alias, item.version or "")):
        resolution = registry.resolve_with_cache_status(ref)
        records.append(
            {
                "alias": resolution.resolved.dataset_id,
                "version": resolution.resolved.version,
                "path": str(resolution.resolved.path),
                "cache_hit": resolution.cache_hit,
            }
        )
    _emit_json({"datasets": records}, output_path=args.json_output, as_json_flag=False)
    return 0


def _selected_dataset_refs(
    cases: Sequence[TestCase], selected_keys: set[str]
) -> dict[tuple[str, str | None], DatasetRef]:
    """Collect only catalog slots consumed by the selected expanded assets."""
    refs: dict[tuple[str, str | None], DatasetRef] = {}
    mapped_keys: set[str] = set()
    for case in cases:
        for asset in case.expand_test_case().assets:
            dagster_key = "/".join(asset_key_from_string(asset.asset_key).path)
            if dagster_key not in selected_keys:
                continue
            mapped_keys.add(dagster_key)
            for input_ref in asset.tool_execution.inputs.values():
                if not is_input_dataset_ref(input_ref):
                    continue
                ref = case.datasets[input_ref[1:]]
                refs[(ref.alias, ref.version)] = ref
    if missing := sorted(selected_keys - mapped_keys):
        raise ValueError(
            f"could not map selected assets to configured cases: {missing}"
        )
    return refs


def _validate_in_process_thread_budgets(
    definitions: Definitions, selected_cases: Sequence[CatalogCase]
) -> None:
    """Validate the process-global Rayon budgets requested by selected assets.

    Args:
        definitions: Dagster definitions containing the selected tool assets.
        selected_cases: Catalog entries selected for this in-process run.

    Raises:
        SystemExit: If selected assets request more than one known Rayon budget.
    """
    selected_keys = {case.asset_key for case in selected_cases}
    requests: dict[str, int] = {}
    for asset in definitions.assets or ():
        if not isinstance(asset, AssetsDefinition):
            continue
        for asset_key in asset.keys:
            path = "/".join(asset_key.path)
            if path not in selected_keys:
                continue
            metadata = asset.metadata_by_key.get(asset_key, {})
            budget = metadata.get(PROCESS_THREAD_BUDGET_METADATA_KEY)
            if budget is None:
                continue
            if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
                raise SystemExit(
                    f"asset {path!r} published invalid process thread budget {budget!r}"
                )
            requests[path] = budget

    if len(set(requests.values())) <= 1:
        return

    details = ", ".join(
        f"{asset_key}={budget}" for asset_key, budget in sorted(requests.items())
    )
    raise SystemExit(
        "testkit run --in-process requires a single process-global Rayon budget; "
        f"selected assets request incompatible budgets ({details}). Run this case "
        "with the default subprocess executor so each budget owns a separate process."
    )


def _resolve_dagster_home(*, dagster_home: str, use_persisted_instance: bool) -> str:
    materialize_dagster_config(dagster_home=dagster_home)
    if use_persisted_instance:
        return dagster_home
    dagster_home = tempfile.mkdtemp(
        prefix="empiroar_testkit_dagster_", dir=dagster_home
    )
    materialize_dagster_config(dagster_home=dagster_home)
    return dagster_home


def cmd_run(args: RunCommand) -> int:
    definitions = cast(Definitions, _load_definitions(args.module))
    selected_cases = list_selected_cases_from_defs(definitions, args.select)
    if args.in_process:
        _validate_in_process_thread_budgets(definitions, selected_cases)
    emit_json = bool(args.emit_json or args.json_output)

    if not emit_json:
        present.show_run_plan(
            module=args.module,
            select=args.select,
            cases=selected_cases,
            in_process=args.in_process,
        )

    runtime = build_testkit_runtime(
        storage_root=args.storage_root,
        history_root=args.history_store_root,
    )
    resources = dict(runtime.resources) if args.in_process else None
    dagster_home = _resolve_dagster_home(
        dagster_home=DAGSTER_HOME, use_persisted_instance=args.instance
    )
    if dagster_home is not None and os.environ.get("DAGSTER_HOME") is None:
        os.environ["DAGSTER_HOME"] = dagster_home

    run_select = args.select
    if not args.in_process and args.select is not None:
        if not selected_cases:
            msg = f"no catalog cases matched selection {args.select!r}"
            raise SystemExit(msg)
        run_select = dagster_select_from_cases(selected_cases)

    with present.task_spinner("Materializing assets...", enabled=not emit_json):
        outcome = run_selected_assets(
            RunRequest(
                module=args.module,
                select=run_select if not args.in_process else args.select,
                resources=resources,
                instance=DagsterInstance.get() if args.instance else None,
                runtime_config=runtime.config,
                dagster_home=dagster_home,
                settings_env=settings_as_env() if not args.in_process else None,
                include_traceback=args.traceback,
            )
        )

    if args.instance or dagster_home is not None:
        instance = DagsterInstance.get()
    else:
        instance = DagsterInstance.ephemeral()
    if outcome.run_id is not None:
        with present.task_spinner("Reconciling run history...", enabled=not emit_json):
            reconcile_run(
                instance=instance,
                history_store=runtime.history,
                run_id=outcome.run_id,
                since=args.since,
            )

    report_overall: str | None = None
    report: RunReport | None = None
    failure_message = outcome.failure_message
    if (
        failure_message is None
        and not outcome.success
        and outcome.run_id is not None
        and dagster_home is not None
    ):
        with present.task_spinner("Loading failure details...", enabled=not emit_json):
            failure_message = extract_failure_from_run(
                instance,
                outcome.run_id,
                include_traceback=args.traceback,
            )

    if outcome.run_id is not None:
        with present.task_spinner("Building run report...", enabled=not emit_json):
            report = build_run_report(
                runtime.history,
                run_id=outcome.run_id,
                output_addressing=runtime.addressing,
            )
            report_overall = report.overall

    promoted_results: list[PromoteResult] = []
    promote_warning: str | None = None
    if args.promote and outcome.success and outcome.run_id is not None:
        if report_overall == "FAIL":
            promote_warning = (
                "skipped baseline promotion because run overall status is FAIL; "
                "use testkit promote to bless outputs from a failing run"
            )
        else:
            with present.task_spinner(
                "Promoting run outputs to baselines...",
                enabled=not emit_json,
            ):
                promotion_outcome = promote_run_tool_executions(
                    outcome.run_id,
                    definitions=definitions,
                    baseline_registry=runtime.baseline_registry,
                    output_addressing=runtime.addressing,
                    history_store=runtime.history,
                )
                promoted_results = list(promotion_outcome.promoted)
            if promotion_outcome.tool_execution_count == 0:
                promote_warning = (
                    f"--promote requested but no tool executions were found for run "
                    f"{outcome.run_id!r}"
                )
            elif promotion_outcome.skipped:
                skipped = ", ".join(
                    f"{item.asset_key} ({item.output_type})"
                    for item in promotion_outcome.skipped
                )
                promote_warning = (
                    f"skipped tool executions with no default baseline kinds: {skipped}"
                )

    promoted_json = [
        PromotedBaselineJson(
            asset_key=str(result.baseline.asset_key),
            kind=str(result.baseline.kind),
            blessed_run_id=str(result.baseline.blessed_run_id),
            output_handle=str(result.output_handle),
            env_class=str(result.baseline.env_class),
            build_profile=str(result.baseline.build_profile),
            retained_marker=result.retained_marker or None,
        )
        for result in promoted_results
    ]

    if emit_json:
        if outcome.run_id is None:
            payload = RunCommandResultJson(
                success=outcome.success,
                command=outcome.command,
                cases=[],
                overall="SKIP",
                failure_message=failure_message,
                promoted=promoted_json,
                promote_warning=promote_warning,
            )
        else:
            assert report is not None
            payload = RunCommandResultJson(
                success=outcome.success,
                command=outcome.command,
                run_id=report.run_id,
                overall=report.overall,
                cases=report.cases,
                failure_message=failure_message,
                promoted=promoted_json,
                promote_warning=promote_warning,
            )
        _emit_json(
            payload, output_path=args.json_output, as_json_flag=bool(args.emit_json)
        )
    else:
        # In traceback mode the failure text is printed verbatim below instead of
        # inside the boxed error panel, which would wrap and prefix stack frames.
        panel_failure = None if args.traceback else failure_message
        if report is not None:
            present.show_run_report(
                report,
                dagster_success=outcome.success,
                failure_message=panel_failure,
            )
            if promoted_results:
                present.show_promote_run_results(promoted_results)
            if promote_warning:
                present.print_warning(promote_warning)
        else:
            present.show_run_outcome_without_report(
                dagster_success=outcome.success,
                run_id=outcome.run_id,
                command=outcome.command,
                failure_message=panel_failure,
            )
        if args.traceback and failure_message:
            present.print_traceback(failure_message)

    if not outcome.success:
        return 1
    if args.dagster_success_only:
        return 0
    if report_overall == "FAIL":
        return 1
    return 0


def cmd_history(args: HistoryCommand) -> int:
    runtime = build_testkit_runtime(
        history_root=args.history_store_root,
    )
    with present.task_spinner("Loading history...", enabled=not args.emit_json):
        entries = query_history(
            runtime.history,
            case_id=args.case,
            asset_key=args.asset,
            latest=args.latest,
            limit=args.limit,
        )
    if args.emit_json:
        _emit_json(
            HistoryListJson(history=entries),
            output_path=None,
            as_json_flag=True,
        )
    else:
        present.show_history(entries)
    return 0


def cmd_sync(args: SyncCommand) -> int:
    if not args.force:
        present.print_error(
            "--force is required because sync replaces destination tables"
        )
        return 2
    with present.task_spinner("Syncing history store...", enabled=not args.emit_json):
        copied = sync_history_store(
            source_root=args.source, destination_root=args.destination
        )
        readable = verify_history_store_readable(args.destination)
    payload = {
        "source": str(args.source),
        "destination": str(args.destination),
        "copied_tables": copied,
        "readable_tables": readable,
    }
    if args.emit_json:
        _emit_json(payload, output_path=None, as_json_flag=True)
    else:
        present.show_sync_result(copied=copied, destination=args.destination)
    return 0


def cmd_backfill(args: BackfillCommand) -> int:
    runtime = build_testkit_runtime(
        history_root=args.history_store_root,
    )
    instance = DagsterInstance.get() if args.instance else DagsterInstance.ephemeral()
    with present.task_spinner("Backfilling run history...", enabled=not args.emit_json):
        count = backfill_history_store(instance, runtime.history, since=args.since)
    payload = {"upserted_runs": count, "since": args.since}
    if args.emit_json:
        _emit_json(payload, output_path=None, as_json_flag=True)
    else:
        print(f"backfilled {count} runs")
    return 0


def cmd_cohort_plot(args: CohortPlotCommand) -> int:
    runtime = build_testkit_runtime(
        history_root=args.history_store_root,
    )
    cohort_filter = CohortFilter(
        case_ids=tuple(args.case_id) if args.case_id else None,
        env_classes=tuple(args.env_class) if args.env_class else None,
        build_profiles=tuple(args.build_profile) if args.build_profile else None,
    )
    with present.task_spinner("Building cohort plot...", enabled=not args.emit_json):
        frame = cohort_metric_frame(
            runtime.history, metric=args.metric, cohort_filter=cohort_filter
        )
        output = write_cohort_metric_svg(
            frame,
            args.output,
            title=f"{args.metric} cohort",
        )
    payload = {
        "metric": args.metric,
        "points": frame.height,
        "output": str(output),
    }
    if args.emit_json:
        _emit_json(payload, output_path=None, as_json_flag=True)
    else:
        print(f"wrote cohort plot to {output}")
    return 0


def cmd_dev(args: DevCommand) -> int:
    settings = get_settings()
    cache_dir = settings.paths.root
    workspace = (
        args.workspace if args.workspace else materialize_workspace(cache_dir=cache_dir)
    )

    command = [sys.executable, "-m", "dagster", "dev", "-w", str(workspace)]
    if args.host:
        command.extend(["--host", args.host])
    if args.port:
        command.extend(["--port", str(args.port)])

    dagster_home = args.dagster_home or DAGSTER_HOME
    env = os.environ.copy()
    env["DAGSTER_HOME"] = _resolve_dagster_home(
        dagster_home=dagster_home, use_persisted_instance=(not args.ephemeral)
    )
    print(f"DAGSTER_HOME: {env['DAGSTER_HOME']}")
    completed = subprocess.run(
        command,
        cwd=local_path(project_root(), purpose="dagster dev working directory"),
        env=env,
        check=False,
    )
    return int(completed.returncode)


def cmd_promote(args: PromoteCommand) -> int:
    runtime = build_testkit_runtime(
        storage_root=args.storage_root,
        history_root=args.history_store_root,
    )
    result = present.run_with_spinner(
        "Promoting baseline...",
        lambda: promote_baseline(
            PromoteRequest(
                asset_key=args.asset,
                kind=args.kind,
                run_id=args.run,
                output_type=args.output_type,
                build_profile=args.build_profile,
                env_class=args.env_class,
                commit=args.commit,
                invocation_mechanism=args.invocation_mechanism,
            ),
            baseline_registry=runtime.baseline_registry,
            output_addressing=runtime.addressing,
            history_store=runtime.history,
        ),
        enabled=not args.emit_json,
    )
    if args.emit_json:
        payload = {
            "asset_key": result.baseline.asset_key,
            "kind": result.baseline.kind,
            "blessed_run_id": result.baseline.blessed_run_id,
            "output_handle": result.output_handle,
            "env_class": result.baseline.env_class,
            "build_profile": result.baseline.build_profile,
            "commit": result.baseline.commit,
            "invocation_mechanism": result.baseline.invocation_mechanism,
            "promoted_at": result.baseline.promoted_at,
            "retained_marker": result.retained_marker,
        }
        print(json.dumps(payload, sort_keys=True))
    else:
        present.show_promote_result(result)
    return 0


def cmd_promote_run(args: PromoteRunCommand) -> int:
    definitions = cast(Definitions, _load_definitions(args.module))
    runtime = build_testkit_runtime(
        storage_root=args.storage_root,
        history_root=args.history_store_root,
    )
    outcome = present.run_with_spinner(
        "Promoting run outputs to baselines...",
        lambda: promote_run_tool_executions(
            args.run,
            definitions=definitions,
            baseline_registry=runtime.baseline_registry,
            output_addressing=runtime.addressing,
            history_store=runtime.history,
        ),
        enabled=not args.emit_json,
    )
    warning = None
    if outcome.tool_execution_count == 0:
        warning = f"no tool executions were found for run {args.run!r}"
    promoted = [
        PromotedBaselineJson(
            asset_key=str(result.baseline.asset_key),
            kind=str(result.baseline.kind),
            blessed_run_id=str(result.baseline.blessed_run_id),
            output_handle=str(result.output_handle),
            env_class=str(result.baseline.env_class),
            build_profile=str(result.baseline.build_profile),
            retained_marker=result.retained_marker or None,
        )
        for result in outcome.promoted
    ]
    skipped = [
        {
            "asset_key": item.asset_key,
            "output_type": item.output_type,
            "reason": item.reason,
        }
        for item in outcome.skipped
    ]
    if args.emit_json:
        _emit_json(
            {
                "run_id": args.run,
                "tool_execution_count": outcome.tool_execution_count,
                "promoted_count": len(promoted),
                "promoted": [item.model_dump() for item in promoted],
                "skipped_count": len(skipped),
                "skipped": skipped,
                "warning": warning,
            },
            output_path=None,
            as_json_flag=True,
        )
    elif outcome.tool_execution_count > 0:
        present.show_promote_run_results(outcome.promoted)
        for item in outcome.skipped:
            present.print_warning(
                f"skipped {item.asset_key} ({item.output_type}): {item.reason}"
            )
    else:
        assert warning is not None
        present.print_warning(warning)
    return 0 if outcome.tool_execution_count > 0 else 1
