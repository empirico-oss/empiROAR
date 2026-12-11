"""CLI parsing tests for dataset-cache warming."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from empiroar.testkit.cli import app
from empiroar.testkit.cli import commands
from empiroar.testkit.cli.app import CacheWarmCommand
from empiroar.testkit.core.primitives import (
    DatasetRef,
    OutputSpec,
    TestCase,
    ToolExecution,
)
from empiroar.testkit.dagster.reporting_models import CatalogCase
from empiroar.testkit.dagster.component import asset_key_from_string


def test_cache_warm_accepts_selection_and_json_output(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    received = []
    monkeypatch.setattr(app, "cmd_cache_warm", lambda args: received.append(args) or 0)

    assert (
        app.run_cli(
            [
                "cache",
                "warm",
                "--select",
                "ci:small_e2e",
                "--json-output",
                "cache-warm.json",
            ]
        )
        == 0
    )
    assert received[0].select == "ci:small_e2e"
    assert received[0].all is False
    assert received[0].json_output == "cache-warm.json"


def test_cache_warm_all_is_mutually_exclusive_with_select(  # type: ignore[no-untyped-def]
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(app, "cmd_cache_warm", lambda _: 0)

    assert app.run_cli(["cache", "warm", "--all", "--select", "case:example"]) != 0
    assert "--all and --select cannot be used together" in capsys.readouterr().err


def test_cache_warm_unmatched_selection_writes_system_exit_message_to_stderr(  # type: ignore[no-untyped-def]
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        app,
        "cmd_cache_warm",
        lambda _: (_ for _ in ()).throw(
            SystemExit("no catalog cases matched selection")
        ),
    )

    assert app.run_cli(["cache", "warm", "--select", "case:missing"]) == 1
    assert "no catalog cases matched selection" in capsys.readouterr().err


def _case() -> TestCase:
    return TestCase(
        name="example",
        tool_executions=(
            ToolExecution(
                tool="convert",
                inputs={"used_input": "$used"},
                emits=(OutputSpec("output"),),
            ),
        ),
        datasets={
            "used": DatasetRef.parse("used@v1"),
            "unused": DatasetRef.parse("unused@v1"),
        },
    )


def test_cache_warm_maps_only_consumed_slots_for_selected_assets() -> None:
    refs = commands._selected_dataset_refs((_case(),), {"example/convert"})

    assert refs == {("used", "v1"): DatasetRef.parse("used@v1")}


def test_cache_warm_maps_sanitized_dagster_asset_key_to_parameterized_case() -> None:
    case = TestCase(
        name="example[parameter]",
        tool_executions=(
            ToolExecution(
                tool="convert[parameter]",
                inputs={"used_input": "$used"},
                emits=(OutputSpec("output"),),
            ),
        ),
        datasets={
            "used": DatasetRef.parse("used@v1"),
            "unused": DatasetRef.parse("unused@v1"),
        },
    )
    logical_key = case.expand_test_case().assets[0].asset_key
    selected_key = "/".join(asset_key_from_string(logical_key).path)

    refs = commands._selected_dataset_refs((case,), {selected_key})

    assert refs == {("used", "v1"): DatasetRef.parse("used@v1")}


def test_cache_warm_rejects_selected_asset_missing_from_case_model() -> None:
    with pytest.raises(ValueError, match="could not map selected assets"):
        commands._selected_dataset_refs((_case(),), {"unknown/asset"})


def test_cache_warm_writes_first_and_second_cache_status_json(  # type: ignore[no-untyped-def]
    monkeypatch, tmp_path
) -> None:
    statuses = iter((False, True))

    class Registry:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def resolve_with_cache_status(self, ref: DatasetRef) -> object:
            return SimpleNamespace(
                resolved=SimpleNamespace(
                    dataset_id=ref.alias,
                    version=ref.version,
                    path=tmp_path / f"{ref.alias}.parquet",
                ),
                cache_hit=next(statuses),
            )

    settings = SimpleNamespace(
        catalog=None,
        paths=SimpleNamespace(reference_cache_dir=tmp_path / "cache"),
        reference=SimpleNamespace(force_download=False),
    )
    plugins = SimpleNamespace(
        strategies=object(), checks=None, test_cases=(), case_configs=()
    )
    case = TestCase(
        name="example[parameter]",
        tool_executions=(
            ToolExecution(
                tool="convert[parameter]",
                inputs={"used_input": "$used"},
                emits=(OutputSpec("output"),),
            ),
        ),
        datasets={"used": DatasetRef.parse("used@v1")},
    )
    selected_key = "/".join(
        asset_key_from_string(case.expand_test_case().assets[0].asset_key).path
    )
    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(commands, "resolve_plugins", lambda _: plugins)
    monkeypatch.setattr(commands, "_merged_test_cases", lambda *_, **__: [case])
    monkeypatch.setattr(commands, "_load_definitions", lambda _: object())
    monkeypatch.setattr(
        commands,
        "list_selected_cases_from_defs",
        lambda *_: [CatalogCase(selected_key, None, {}, "example")],
    )
    monkeypatch.setattr(commands, "DatasetRegistry", Registry)

    first_output = tmp_path / "first.json"
    second_output = tmp_path / "second.json"
    args = CacheWarmCommand(
        module="test", select="case:example", json_output=str(first_output)
    )
    assert commands.cmd_cache_warm(args) == 0
    args.json_output = str(second_output)
    assert commands.cmd_cache_warm(args) == 0

    assert '"cache_hit": false' in first_output.read_text(encoding="utf-8")
    assert '"cache_hit": true' in second_output.read_text(encoding="utf-8")


def test_cache_warm_command_rejects_unmapped_selected_asset(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    settings = SimpleNamespace(catalog=None)
    plugins = SimpleNamespace(
        strategies=object(), checks=None, test_cases=(), case_configs=()
    )
    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(commands, "resolve_plugins", lambda _: plugins)
    monkeypatch.setattr(commands, "_merged_test_cases", lambda *_, **__: [_case()])
    monkeypatch.setattr(commands, "_load_definitions", lambda _: object())
    monkeypatch.setattr(
        commands,
        "list_selected_cases_from_defs",
        lambda *_: [CatalogCase("unknown/asset", None, {}, None)],
    )

    with pytest.raises(ValueError, match="could not map selected assets"):
        commands.cmd_cache_warm(CacheWarmCommand(module="test", select="unknown/asset"))
