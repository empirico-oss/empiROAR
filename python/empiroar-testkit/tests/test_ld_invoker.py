"""CLI mechanism coverage for window-LD (mechanism=cli)."""

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import pytest

from empiroar.core import LdClumpConfig, LdConfig
from empiroar.testkit.core.cli_argv import (
    CliInvocationNotConfiguredError,
    argv,
    ld_clump_run_id_added_since,
    ld_clump_run_ids_in_output,
    ld_run_id_from_output,
)
from empiroar.testkit.core.invokers import (
    BaseLdClumpInvocationStrategy,
    BaseLdInvocationStrategy,
    BuildContext,
    EmpiroarInvoker,
    ToolSpec,
    code_version_from_settings,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.settings import reset_settings

_LD_TOOL_OUTPUT = OutputSpec(name="ld_pairs", output_type="ld_pairs")
_LD_CLUMP_TOOL_OUTPUT = OutputSpec(name="ld_clump", output_type="ld_clump")


@dataclass(frozen=True, slots=True)
class _LdCliStrategy(BaseLdInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="ld",
        variant="cli_test",
        inputs={},
        emits=(_LD_TOOL_OUTPUT,),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[LdConfig]:
        yield LdConfig("/genetic.roar", ctx.out_dir, window_kb=50, r2=0.5, threads=1)


@dataclass(frozen=True, slots=True)
class _LdClumpCliStrategy(BaseLdClumpInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="ld-clump",
        variant="cli_test",
        inputs={},
        emits=(_LD_CLUMP_TOOL_OUTPUT,),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[LdClumpConfig]:
        yield LdClumpConfig(
            "/genetic.roar", ctx.out_dir, gwas_results="/gwas", threads=1
        )


def _dummy_bin(tmp_path: pathlib.Path) -> pathlib.Path:
    binary = tmp_path / "empiroar"
    binary.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "prev=''\n"
        'for arg in "$@"; do\n'
        '  if [ "$prev" = \'--output\' ] || [ "$prev" = \'-o\' ]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        "# A single parquet file keeps metadata beside it. A directory\n"
        "# (this strategy passes out_dir with no suffix) owns metadata/.\n"
        'case "$out" in\n'
        '  *.parquet) root=$(dirname "$out"); mkdir -p "$root/metadata" ;;\n'
        '  *) root="$out"; mkdir -p "$root/metadata" ;;\n'
        "esac\n"
        "printf '{}\\n' > \"$root/metadata/ld_run__dummy.jsonl\"\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary


def test_ld_binding_delegates_to_generated_tokens() -> None:
    config = LdConfig("/g", "/out", window_kb=50, r2=0.5, threads=4)
    assert argv("/bin/empiroar", config) == [
        "/bin/empiroar",
        *config.to_cli_tokens(),
    ]
    assert "ld" in config.to_cli_tokens()


def test_ld_run_id_from_output_reads_the_sidecar(
    tmp_path: pathlib.Path,
) -> None:
    pairs = tmp_path / "pairs.parquet"
    pairs.write_bytes(b"")
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ld_run__cohort-1.jsonl").write_text("{}\n")
    assert ld_run_id_from_output(str(pairs)) == "cohort-1"
    assert ld_run_id_from_output(str(tmp_path)) == "cohort-1"

    shard_dir = tmp_path / "sharded.parquet"
    shard_dir.mkdir()
    (shard_dir / "part-0000.parquet").write_bytes(b"")
    shard_meta = shard_dir / "metadata"
    shard_meta.mkdir()
    (shard_meta / "ld_run__sharded-1.jsonl").write_text("{}\n")
    assert ld_run_id_from_output(str(shard_dir)) == "sharded-1"


def test_ld_cli_mechanism_fails_fast_when_bin_unset() -> None:
    reset_settings()
    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(mechanism="cli"),
        mechanism="cli",
    )
    exe = ToolExecution(
        tool="ld",
        inputs={},
        emits=(_LD_TOOL_OUTPUT,),
        config={},
    )
    with pytest.raises(CliInvocationNotConfiguredError, match="empiroar bin"):
        invoker.invoke(exe, "/tmp/out", _LdCliStrategy())


def test_cli_mechanism_executes_ld_config(tmp_path: pathlib.Path) -> None:
    reset_settings()
    binary = _dummy_bin(tmp_path)
    recorded: list[list[str]] = []
    out_dir = tmp_path / "ld_out"

    def record_and_write_sidecar(command: list[str]) -> None:
        # cli_run_command replaces the subprocess. Stamp the sidecar the
        # lookup expects, the same file the dummy binary writes.
        recorded.append(command)
        out = ""
        prev = ""
        for arg in command:
            if prev in {"--output", "-o"}:
                out = arg
            prev = arg
        root = (
            pathlib.Path(out).parent if out.endswith(".parquet") else pathlib.Path(out)
        )
        (root / "metadata").mkdir(parents=True, exist_ok=True)
        (root / "metadata" / "ld_run__dummy.jsonl").write_text("{}\n", encoding="utf-8")

    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(
            mechanism="cli", empiroar_bin=str(binary)
        ),
        mechanism="cli",
        empiroar_bin=str(binary),
    )
    exe = ToolExecution(
        tool="ld",
        inputs={},
        emits=(_LD_TOOL_OUTPUT,),
        config={},
    )

    run_ref = invoker.invoke(
        exe,
        str(out_dir),
        _LdCliStrategy(),
        cli_run_command=record_and_write_sidecar,
    )

    assert len(recorded) == 1
    assert recorded[0][0] == str(binary.resolve())
    assert "ld" in recorded[0]
    assert str(out_dir) in recorded[0]
    assert run_ref.tool == "ld"
    assert run_ref.output_path == str(out_dir)
    assert run_ref.run_id == ld_run_id_from_output(str(out_dir))


def _clump_dummy_bin(tmp_path: pathlib.Path, *, run_id: str = "dummy") -> pathlib.Path:
    binary = tmp_path / "empiroar"
    binary.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "prev=''\n"
        'for arg in "$@"; do\n'
        '  if [ "$prev" = \'--output\' ] || [ "$prev" = \'-o\' ]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'mkdir -p "$out/metadata"\n'
        f"printf '{{}}\\n' > \"$out/metadata/ld_clump_run__{run_id}.jsonl\"\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary


def test_ld_clump_binding_delegates_to_generated_tokens() -> None:
    config = LdClumpConfig("/genetic.roar", "/out", gwas_results="/gwas", threads=1)
    assert argv("/bin/empiroar", config) == [
        "/bin/empiroar",
        *config.to_cli_tokens(),
    ]
    assert "ld-clump" in config.to_cli_tokens()


def test_ld_clump_run_id_added_since_disambiguates_shared_output(
    tmp_path: pathlib.Path,
) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ld_clump_run__old.jsonl").write_text("{}\n", encoding="utf-8")
    before = ld_clump_run_ids_in_output(str(tmp_path))
    (meta / "ld_clump_run__new.jsonl").write_text("{}\n", encoding="utf-8")
    assert ld_clump_run_id_added_since(str(tmp_path), before) == "new"


def test_cli_mechanism_executes_ld_clump_config(tmp_path: pathlib.Path) -> None:
    reset_settings()
    binary = _clump_dummy_bin(tmp_path)
    recorded: list[list[str]] = []
    out_dir = tmp_path / "clump_out"

    def record_and_write_sidecar(command: list[str]) -> None:
        recorded.append(command)
        out = ""
        prev = ""
        for arg in command:
            if prev in {"--output", "-o"}:
                out = arg
            prev = arg
        root = pathlib.Path(out)
        (root / "metadata").mkdir(parents=True, exist_ok=True)
        (root / "metadata" / "ld_clump_run__dummy.jsonl").write_text(
            "{}\n", encoding="utf-8"
        )

    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(
            mechanism="cli", empiroar_bin=str(binary)
        ),
        mechanism="cli",
        empiroar_bin=str(binary),
    )
    exe = ToolExecution(
        tool="ld-clump",
        inputs={},
        emits=(_LD_CLUMP_TOOL_OUTPUT,),
        config={},
    )

    run_ref = invoker.invoke(
        exe,
        str(out_dir),
        _LdClumpCliStrategy(),
        cli_run_command=record_and_write_sidecar,
    )

    assert len(recorded) == 1
    assert recorded[0][0] == str(binary.resolve())
    assert "ld-clump" in recorded[0]
    assert str(out_dir) in recorded[0]
    assert run_ref.tool == "ld-clump"
    assert run_ref.output_path == str(out_dir)
    assert run_ref.run_id == "dummy"


def test_cli_mechanism_recovers_new_ld_clump_run_id(tmp_path: pathlib.Path) -> None:
    reset_settings()
    binary = _clump_dummy_bin(tmp_path, run_id="new")
    out_dir = tmp_path / "shared_clump_out"
    (out_dir / "metadata").mkdir(parents=True)
    (out_dir / "metadata" / "ld_clump_run__old.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )

    def write_new_sidecar(command: list[str]) -> None:
        out = ""
        prev = ""
        for arg in command:
            if prev in {"--output", "-o"}:
                out = arg
            prev = arg
        root = pathlib.Path(out)
        (root / "metadata").mkdir(parents=True, exist_ok=True)
        (root / "metadata" / "ld_clump_run__new.jsonl").write_text(
            "{}\n", encoding="utf-8"
        )

    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(
            mechanism="cli", empiroar_bin=str(binary)
        ),
        mechanism="cli",
        empiroar_bin=str(binary),
    )
    exe = ToolExecution(
        tool="ld-clump",
        inputs={},
        emits=(_LD_CLUMP_TOOL_OUTPUT,),
        config={},
    )

    run_ref = invoker.invoke(
        exe,
        str(out_dir),
        _LdClumpCliStrategy(),
        cli_run_command=write_new_sidecar,
    )

    assert run_ref.tool == "ld-clump"
    assert run_ref.run_id == "new"
