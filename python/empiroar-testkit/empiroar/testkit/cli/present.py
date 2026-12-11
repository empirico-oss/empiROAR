"""Rich terminal presentation for testkit CLI human-readable output."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from empiroar.testkit.cli.present_styles import status_markup
from empiroar.testkit.core.paths import PathLike
from empiroar.testkit.dagster.reporting_models import (
    CatalogCase,
    CheckReportJson,
    HistoryEntryJson,
    RunCaseReportJson,
    RunReport,
)

console = Console()
err_console = Console(stderr=True)

T = TypeVar("T")


def spinners_enabled() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return console.is_terminal


@contextmanager
def task_spinner(description: str, *, enabled: bool = True) -> Iterator[None]:
    """Show a transient spinner while a long CLI operation runs."""
    if not enabled or not spinners_enabled():
        yield
        return
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(description, total=None)
        yield


def run_with_spinner(
    description: str,
    operation: Callable[[], T],
    *,
    enabled: bool = True,
) -> T:
    with task_spinner(description, enabled=enabled):
        return operation()


def print_success(message: str) -> None:
    console.print(f"[green]{message}[/green]")


def print_error(message: str) -> None:
    err_console.print(f"[bold red]{message}[/bold red]")


def print_warning(message: str) -> None:
    err_console.print(f"[yellow]{message}[/yellow]")


def print_traceback(message: str) -> None:
    """Print a failure traceback verbatim, outside the boxed error panel.

    Panel rendering wraps long lines and prefixes them with border characters,
    which mangles `File "...", line N` frames. Soft-wrapped plain output keeps
    each frame on one logical line so paths stay copy-pasteable.
    """
    console.print("[bold red]error (full traceback)[/bold red]")
    console.print(Text(message, style="red"), soft_wrap=True)


def print_error_lines(lines: Iterable[str]) -> None:
    for line in lines:
        err_console.print(f"[bold red]{line}[/bold red]")


def show_settings_reference(reference: Mapping[str, Mapping[str, Any]]) -> None:
    """Print settings-file arguments and their environment overrides."""
    tree = Tree("testkit settings reference")
    for argument in sorted(reference):
        item = reference[argument]
        branch = tree.add(Text(argument, style="cyan"))
        branch.add(f"description: {item['description']}")
        branch.add(f"default: {json.dumps(item['default'], sort_keys=True)}")
        branch.add(Text(f"environment: {item['environment_variable']}", style="green"))
    console.print(tree)


def _check_counts(checks: Sequence[CheckReportJson]) -> tuple[int, int, int, int]:
    n_pass = sum(1 for check in checks if check.status == "PASS")
    n_fail = sum(1 for check in checks if check.status == "FAIL")
    n_skip = sum(1 for check in checks if check.status == "SKIP")
    return len(checks), n_pass, n_fail, n_skip


def _checks_summary(checks: Sequence[CheckReportJson]) -> str:
    total, n_pass, n_fail, n_skip = _check_counts(checks)
    if total == 0:
        return "0 checks"
    parts = [f"{n_pass} pass"]
    if n_fail:
        parts.append(f"{n_fail} fail")
    if n_skip:
        parts.append(f"{n_skip} skip")
    return " / ".join(parts)


def render_kv_panel(
    title: str,
    fields: Sequence[tuple[str, str]],
    *,
    border_style: str = "none",
) -> Panel:
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("key", style="dim")
    table.add_column("value")
    for key, value in fields:
        table.add_row(f"{key}:", value)
    return Panel(table, title=title, expand=False, border_style=border_style)


def render_failure_block(message: str) -> Panel:
    lines = message.splitlines() or [message]
    body = Text("\n".join(lines), style="bold red")
    return Panel(body, title="error", border_style="bold red", expand=False)


def render_case_tree(cases: Sequence[RunCaseReportJson]) -> Tree:
    root = Tree("cases")
    for case in cases:
        check_items = case.checks
        total, n_pass, n_fail, n_skip = _check_counts(check_items)
        case_id_part = f"  case_id={case.case_id}" if case.case_id else ""
        label = (
            f"{case.asset_key}  {status_markup(case.status)}{case_id_part}"
            f"  (checks={total} pass={n_pass} fail={n_fail} skip={n_skip})"
        )
        branch = root.add(label)
        for check in check_items:
            check_key = check.check_key or "?"
            branch.add(f"{check_key}: {status_markup(check.status)}")
    return root


def render_run_report(
    report: RunReport,
    *,
    dagster_success: bool,
    failure_message: str | None = None,
) -> RenderableType:
    overall = report.overall
    if not dagster_success and overall == "PASS":
        overall = "FAIL"

    header = render_kv_panel(
        "testkit run result",
        [
            ("run_id", report.run_id),
            ("dagster", str(dagster_success)),
            ("overall", status_markup(overall)),
        ],
    )

    if not report.cases:
        no_cases = Text("cases: (none recorded in history store)", style="dim")
        parts: list[RenderableType] = [header, no_cases]
        if failure_message:
            parts.append(render_failure_block(failure_message))
        return Group(*parts)

    tree = render_case_tree(report.cases)
    parts = [header, tree]
    if failure_message:
        parts.append(render_failure_block(failure_message))
    return Group(*parts)


def render_run_outcome_without_report(
    *,
    dagster_success: bool,
    run_id: str | None,
    command: list[str],
    failure_message: str | None = None,
) -> RenderableType:
    fields: list[tuple[str, str]] = [
        ("dagster", str(dagster_success)),
        ("run_id", str(run_id)),
        ("command", " ".join(command)),
    ]
    border_style = "none"
    if dagster_success and run_id is None:
        fields.append(
            (
                "overall",
                "unknown (run completed but run_id was not captured from Dagster output)",
            )
        )
        border_style = "yellow"
    elif not dagster_success:
        fields.append(
            ("overall", status_markup("FAIL (dagster materialization failed)"))
        )
        border_style = "bold red"

    header = render_kv_panel(
        "testkit run result",
        fields,
        border_style=border_style,
    )
    if failure_message:
        return Group(header, render_failure_block(failure_message))
    return header


def render_run_plan(
    *,
    module: str,
    select: str | None,
    cases: Sequence[CatalogCase],
    in_process: bool,
) -> RenderableType:
    mode = "in-process" if in_process else "dagster-cli"
    summary = render_kv_panel(
        "testkit run",
        [
            ("module", module),
            ("select", repr(select)),
            ("mode", mode),
            ("matched_cases", str(len(cases))),
        ],
    )

    if not cases:
        if select is not None:
            note = Text("(no catalog cases matched this selection)", style="dim")
            return Group(summary, note)
        return summary

    table = Table(show_header=True, header_style="bold")
    table.add_column("asset_key")
    table.add_column("case_id")
    table.add_column("suite")
    table.add_column("group")

    for case in cases:
        case_id = case.case_id or case.labels.get("case", "")
        suite = case.labels.get("suite", "")
        table.add_row(
            case.asset_key,
            case_id,
            suite,
            case.group or "",
        )
    return Group(summary, table)


def render_history(entries: Sequence[HistoryEntryJson]) -> Table:
    table = Table(show_header=True, header_style="bold")
    table.add_column("run_id")
    table.add_column("overall")
    table.add_column("started_at")
    table.add_column("case_id")
    table.add_column("checks")

    for entry in entries:
        table.add_row(
            entry.run_id,
            status_markup(entry.overall),
            entry.started_at or "",
            entry.case_id or "",
            _checks_summary(entry.checks),
        )
    return table


def render_case_catalog(cases: Sequence[CatalogCase]) -> Table:
    table = Table(show_header=True, header_style="bold")
    table.add_column("test")
    table.add_column("case_id")
    table.add_column("group")
    table.add_column("labels")

    for case in cases:
        table.add_row(
            case.asset_key,
            case.case_id or case.labels.get("case", ""),
            case.group or "",
            str(case.labels),
        )
    return table


def render_promote_result(result: Any) -> Panel:
    baseline = result.baseline
    fields = [
        ("asset_key", str(baseline.asset_key)),
        ("kind", str(baseline.kind)),
        ("blessed_run_id", str(baseline.blessed_run_id)),
        ("env_class", str(baseline.env_class)),
        ("build_profile", str(baseline.build_profile)),
        ("output_handle", str(result.output_handle)),
    ]
    if result.retained_marker:
        fields.append(("retained_marker", str(result.retained_marker)))
    return render_kv_panel("promoted baseline", fields, border_style="green")


def render_promote_run_results(results: Sequence[Any]) -> Group:
    header = Text(
        f"promoted {len(results)} baseline(s) from run",
        style="green",
    )
    if not results:
        return Group(header)
    table = Table(show_header=True, header_style="bold")
    table.add_column("asset_key")
    table.add_column("kind")
    table.add_column("env_class")
    table.add_column("build_profile")
    for result in results:
        baseline = result.baseline
        table.add_row(
            str(baseline.asset_key),
            str(baseline.kind),
            str(baseline.env_class),
            str(baseline.build_profile),
        )
    return Group(header, table)


def render_sync_result(*, copied: Sequence[str], destination: PathLike) -> Group:
    header = Text(
        f"synced {len(copied)} tables to {destination}",
        style="green",
    )
    if not copied:
        return Group(header)
    table = Table(show_header=True, header_style="bold")
    table.add_column("table")
    for name in copied:
        table.add_row(name)
    return Group(header, table)


def render_settings_yaml(text: str) -> Syntax:
    return Syntax(text, "yaml", theme="ansi_dark", line_numbers=False)


def render_provenance_table(
    provenance: Mapping[str, Mapping[str, object]],
) -> Table:
    table = Table(show_header=True, header_style="bold")
    table.add_column("field")
    table.add_column("value")
    table.add_column("source")
    for field in sorted(provenance):
        item = provenance[field]
        table.add_row(field, str(item.get("value", "")), str(item.get("source", "")))
    return table


def show_run_plan(
    *,
    module: str,
    select: str | None,
    cases: Sequence[CatalogCase],
    in_process: bool,
) -> None:
    console.print(
        render_run_plan(
            module=module,
            select=select,
            cases=cases,
            in_process=in_process,
        )
    )


def show_run_report(
    report: RunReport,
    *,
    dagster_success: bool,
    failure_message: str | None = None,
) -> None:
    console.print(
        render_run_report(
            report,
            dagster_success=dagster_success,
            failure_message=failure_message,
        )
    )


def show_run_outcome_without_report(
    *,
    dagster_success: bool,
    run_id: str | None,
    command: list[str],
    failure_message: str | None = None,
) -> None:
    console.print(
        render_run_outcome_without_report(
            dagster_success=dagster_success,
            run_id=run_id,
            command=command,
            failure_message=failure_message,
        )
    )


def show_history(entries: Sequence[HistoryEntryJson]) -> None:
    if not entries:
        console.print("[dim]no history entries[/dim]")
        return
    console.print(render_history(entries))


def show_case_catalog(cases: Sequence[CatalogCase]) -> None:
    console.print(render_case_catalog(cases))


def show_validation_result(*, errors: list[str]) -> None:
    if errors:
        print_error_lines(errors)
        return
    print_success("settings valid")


def show_promote_result(result: Any) -> None:
    console.print(render_promote_result(result))


def show_promote_run_results(results: Sequence[Any]) -> None:
    console.print(render_promote_run_results(results))


def show_sync_result(*, copied: Sequence[str], destination: PathLike) -> None:
    console.print(render_sync_result(copied=copied, destination=destination))


def show_settings(
    *,
    provenance: Mapping[str, Mapping[str, object]] | None,
    as_yaml: bool,
    yaml_text: str | None = None,
) -> None:
    if provenance is not None:
        console.print(render_provenance_table(provenance))
        return
    if as_yaml and yaml_text is not None:
        console.print(render_settings_yaml(yaml_text))
        return
    console.print(yaml_text or "")
