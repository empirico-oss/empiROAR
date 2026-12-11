"""Integration tests for ToolInvoker and EmpiroarToolResource GWAS path."""

from __future__ import annotations

import pathlib
import sys
from collections.abc import Mapping
from typing import Any, cast
from unittest.mock import MagicMock

import pytest


from empiroar.core import GwasConfig
from empiroar.results import GwasResults

from empiroar.testkit.core.checks._gwas_partition_compare import compare_gwas_results
from empiroar.testkit.core.cli_argv import CliInvocationNotConfiguredError
from empiroar.testkit.core.invokers import (
    EmpiroarInvoker,
    GwasDefaultInvocationStrategy,
    code_version_from_settings,
)
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import (
    EmpiroarSettings,
    TestkitSettings,
    configure_settings,
    reset_settings,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from gwas_inputs import build_minimal_gwas_config

_GWAS_TOOL_OUTPUT = OutputSpec(name="results", output_type="gwas_results")


def _default_gwas_strategy() -> GwasDefaultInvocationStrategy:
    """Resolve the built-in default gwas strategy for direct invoker tests."""
    return cast(
        GwasDefaultInvocationStrategy,
        resolve_plugins(TestkitSettings()).strategies.resolve("gwas", "default"),
    )


_WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[3]
_EMPIROAR_BIN = _WORKSPACE_ROOT / "target" / "debug" / "empiroar"


@pytest.fixture
def empiroar_bin() -> pathlib.Path:
    if not _EMPIROAR_BIN.is_file():
        pytest.skip(f"empiroar binary not built at {_EMPIROAR_BIN}")
    return _EMPIROAR_BIN


@pytest.fixture
def minimal_gwas_config(tmp_path: pathlib.Path) -> GwasConfig:
    return build_minimal_gwas_config(tmp_path)


def test_empiroar_invoker_pyo3_materializes_gwas(
    minimal_gwas_config: GwasConfig,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    settings = TestkitSettings(
        empiroar=EmpiroarSettings(
            build_profile="debug",
            feature_flags="default",
            target="x86_64-unknown-linux-gnu",
        )
    )
    configure_settings(settings=settings)

    out_dir = tmp_path / "gwas_output"
    code_version = code_version_from_settings(empiroar_defaults=settings.empiroar)
    invoker = EmpiroarInvoker(code_version=code_version, mechanism="pyo3")
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": minimal_gwas_config},
    )

    run_ref = invoker.invoke(exe, str(out_dir), _default_gwas_strategy())

    assert run_ref.run_id
    assert run_ref.output_path == str(out_dir)
    assert run_ref.tool == "gwas"
    assert run_ref.code_version.invocation_mechanism == "pyo3"
    assert run_ref.code_version.build_profile == "debug"
    assert run_ref.code_version.feature_flags == "default"
    assert run_ref.code_version.target_arch == "x86_64-unknown-linux-gnu"
    assert out_dir.is_dir()
    assert GwasResults.from_path(str(out_dir)).metadata is not None


def test_empiroar_tool_resource_delegates_to_invoker(
    minimal_gwas_config: GwasConfig,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    configure_settings(
        settings=TestkitSettings(empiroar=EmpiroarSettings(build_profile="dev"))
    )

    out_dir = tmp_path / "resource_gwas_output"
    resource = EmpiroarToolResource(
        mechanism="pyo3",
        build_profile="dev",
        feature_flags="mkl",
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": minimal_gwas_config},
    )

    run_ref = resource.run(exe, str(out_dir), _default_gwas_strategy(), context=None)

    assert run_ref.run_id
    assert run_ref.output_path == str(out_dir)
    assert run_ref.code_version.invocation_mechanism == "pyo3"
    assert run_ref.code_version.build_profile == "dev"
    assert run_ref.code_version.feature_flags == "mkl"
    assert out_dir.is_dir()


def test_cli_mechanism_fails_fast_when_bin_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()

    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(mechanism="cli"),
        mechanism="cli",
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": GwasConfig("/g", "/p", "/out", phenotypes=["y"])},
    )
    with pytest.raises(CliInvocationNotConfiguredError, match="empiroar bin"):
        invoker.invoke(exe, "/tmp/out", _default_gwas_strategy())

    resource = EmpiroarToolResource(mechanism="cli")
    with pytest.raises(CliInvocationNotConfiguredError, match="empiroar bin"):
        resource.run(exe, "/tmp/out", _default_gwas_strategy(), context=None)


def test_cli_mechanism_materializes_gwas(
    minimal_gwas_config: GwasConfig,
    empiroar_bin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    configure_settings(
        settings=TestkitSettings(
            empiroar=EmpiroarSettings(bin=str(empiroar_bin), build_profile="debug")
        )
    )

    out_dir = tmp_path / "cli_gwas_output"
    code_version = code_version_from_settings(
        mechanism="cli",
        empiroar_bin=str(empiroar_bin),
        build_profile="debug",
    )
    invoker = EmpiroarInvoker(
        code_version=code_version,
        mechanism="cli",
        empiroar_bin=str(empiroar_bin),
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(_GWAS_TOOL_OUTPUT,),
        config=cast(Mapping[str, Any], minimal_gwas_config),
    )

    run_ref = invoker.invoke(exe, str(out_dir), _default_gwas_strategy())

    assert run_ref.run_id
    assert run_ref.output_path == str(out_dir)
    assert run_ref.code_version.invocation_mechanism == f"cli:{empiroar_bin.resolve()}"
    assert out_dir.is_dir()
    assert GwasResults.from_path(str(out_dir)).metadata is not None


def test_pyo3_and_cli_produce_equivalent_gwas_outputs(
    minimal_gwas_config: GwasConfig,
    empiroar_bin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings()
    configure_settings(
        settings=TestkitSettings(empiroar=EmpiroarSettings(bin=str(empiroar_bin)))
    )

    pyo3_out = tmp_path / "pyo3_gwas"
    cli_out = tmp_path / "cli_gwas"
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(_GWAS_TOOL_OUTPUT,),
        config=cast(Mapping[str, Any], minimal_gwas_config),
    )

    gwas_strategy = _default_gwas_strategy()
    pyo3_ref = EmpiroarInvoker(
        code_version=code_version_from_settings(mechanism="pyo3"),
        mechanism="pyo3",
    ).invoke(exe, str(pyo3_out), gwas_strategy)
    cli_ref = EmpiroarInvoker(
        code_version=code_version_from_settings(
            mechanism="cli",
            empiroar_bin=str(empiroar_bin),
        ),
        mechanism="cli",
        empiroar_bin=str(empiroar_bin),
    ).invoke(exe, str(cli_out), gwas_strategy)

    assert pyo3_ref.run_id
    assert cli_ref.run_id

    pyo3_results = GwasResults.from_path(pyo3_ref.output_path)
    cli_results = GwasResults.from_path(cli_ref.output_path)
    pyo3_meta = pyo3_results.metadata.get(pyo3_ref.run_id)
    cli_meta = cli_results.metadata.get(cli_ref.run_id)
    pyo3_analysis = pyo3_meta.analysis_specific
    cli_analysis = cli_meta.analysis_specific

    assert (
        pyo3_analysis.variants_processed_count == cli_analysis.variants_processed_count
    )
    assert pyo3_analysis.total_results_count == cli_analysis.total_results_count
    assert pyo3_analysis.results_file_count == cli_analysis.results_file_count
    assert pyo3_analysis.parameters.to_dict() == cli_analysis.parameters.to_dict()
    assert pyo3_analysis.sample_set_ids == cli_analysis.sample_set_ids

    if pyo3_analysis.total_results_count > 0:
        summary = compare_gwas_results(
            baseline=pyo3_results,
            current=cli_results,
            rtol=1e-3,
            atol=1e-6,
        )
        assert summary.passed is True


def test_resource_cli_streams_real_subprocess_when_context_provided(
    minimal_gwas_config: GwasConfig,
    empiroar_bin: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """The CLI mechanism really runs the binary and logs into the Dagster context.

    Nothing is stubbed on purpose. The previous version of this test patched
    ``PipesSubprocessClient.run``, which hid that the pipes session sets
    ``requires_typed_event_stream`` on an asset context -- so every real
    CLI-mechanism materialization died with ``DagsterInvariantViolationError``
    while this test kept passing.
    """
    import dagster as dg

    reset_settings()
    configure_settings(
        settings=TestkitSettings(empiroar=EmpiroarSettings(bin=str(empiroar_bin)))
    )

    out_dir = tmp_path / "cli_gwas_output"
    resource = EmpiroarToolResource(
        mechanism="cli",
        empiroar_bin=str(empiroar_bin),
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(_GWAS_TOOL_OUTPUT,),
        config=cast(Mapping[str, Any], minimal_gwas_config),
    )
    context = MagicMock(spec=dg.AssetExecutionContext)

    run_ref = resource.run(exe, str(out_dir), _default_gwas_strategy(), context=context)

    assert run_ref.run_id
    assert run_ref.code_version.invocation_mechanism == f"cli:{empiroar_bin.resolve()}"
    assert GwasResults.from_path(str(out_dir)).metadata is not None
    logged = [str(call.args[0]) for call in context.log.info.call_args_list]
    assert any(line.startswith("[empiroar gwas] ") for line in logged)


def test_stream_cli_command_raises_with_output_tail_on_failure() -> None:
    """A non-zero exit fails the asset and quotes the tool's own output back."""
    import dagster as dg

    from empiroar.testkit.dagster.resources import stream_cli_command

    context = MagicMock(spec=dg.AssetExecutionContext)

    with pytest.raises(RuntimeError, match=r"empiroar gwas CLI failed \(exit 3\)"):
        stream_cli_command(
            [sys.executable, "-c", "print('boom detail'); raise SystemExit(3)"],
            tool="gwas",
            context=context,
        )

    logged = [str(call.args[0]) for call in context.log.info.call_args_list]
    assert "[empiroar gwas] boom detail" in logged
