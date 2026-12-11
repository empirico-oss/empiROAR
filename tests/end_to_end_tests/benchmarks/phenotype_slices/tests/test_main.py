import hashlib
import json
import platform
import subprocess
from collections.abc import Callable
from pathlib import Path

import psutil
import pytest

from phenotype_slices_bench import __main__ as harness
from phenotype_slices_bench.__main__ import (
    RECORD_VERSION,
    child_env,
    main,
    memory_limit_bytes,
    parse_args,
    recorded_run,
    run_key,
    tuning_env,
)

ENV = tuning_env({"EMPIROAR_LOG_LEVEL": "INFO", "HOME": "/home/a"})


def test_a_stored_record_is_reused_only_for_the_same_run(tmp_path: Path) -> None:
    calls: list[int] = []

    def measuring(value: int):
        def measure() -> dict:
            calls.append(value)
            return {"value": value}

        return measure

    key = run_key("sha-a", ["gwas"], ENV)
    assert recorded_run(key, tmp_path, measuring(1)) == {"value": 1}
    assert recorded_run(key, tmp_path, measuring(2)) == {"value": 1}
    assert tuning_env({**ENV, "HOME": "/home/b"}) == ENV
    changed = (
        run_key("sha-b", ["gwas"], ENV),
        run_key("sha-a", ["gwas", "--low-mem"], ENV),
        run_key("sha-a", ["gwas"], tuning_env({**ENV, "MALLOC_ARENA_MAX": "2"})),
        run_key("sha-a", ["gwas"], ENV, version=0),
    )
    assert len({key, *changed}) == len(changed) + 1
    for value, other in enumerate(changed, start=3):
        assert recorded_run(other, tmp_path, measuring(value)) == {"value": value}
    assert calls == [1, 3, 4, 5, 6]


def test_a_run_whose_output_is_wanted_is_measured_again(tmp_path: Path) -> None:
    key = run_key("sha-a", ["gwas"], ENV)
    recorded_run(key, tmp_path, lambda: {"value": 1})
    measured = recorded_run(key, tmp_path, lambda: {"value": 2}, reusable=False)
    assert measured == {"value": 2}
    assert recorded_run(key, tmp_path, lambda: {"value": 3}) == {"value": 2}


def _argv(tmp_path: Path, workdir: Path, json: Path, *extra: str) -> list[str]:
    binary = tmp_path / "empiroar"
    args_file = tmp_path / "real.args"
    binary.touch()
    args_file.touch()
    return [
        "--binary",
        f"base={binary}",
        "--external",
        f"real={args_file}",
        "--workdir",
        str(workdir),
        "--json",
        str(json),
        "--host-label",
        "test-host",
        *extra,
    ]


def _refusal(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit):
        parse_args(argv)
    return capsys.readouterr().err


def test_real_data_outputs_are_refused_inside_a_git_worktree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    outside = tmp_path / "scratch"
    inside_workdir = _argv(tmp_path, repo / "runs", outside / "results.json")
    assert "--workdir" in _refusal(inside_workdir, capsys)
    inside_json = _argv(tmp_path, outside, repo / "results.json")
    assert "--json" in _refusal(inside_json, capsys)
    args = parse_args(_argv(tmp_path, outside, outside / "new" / "results.json"))
    assert args.workdir == outside
    assert (outside / "new").is_dir()


def test_duplicate_binary_labels_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _argv(tmp_path, tmp_path / "w", tmp_path / "w" / "r.json")
    duplicate = [*argv, "--binary", f"base={tmp_path / 'empiroar'}"]
    assert "distinct" in _refusal(duplicate, capsys)


def test_a_credential_reaches_the_child_but_not_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMPIROAR_GCS_BEARER_TOKEN", "secret-token")
    monkeypatch.setenv("EMPIROAR_THREADS", "8")
    child_envs: list[dict[str, str]] = []
    record = dict.fromkeys(
        ("wall_s", "scan_s", "kernel_peak_mib", "polled_peak_mib"), 1.0
    )

    def measure_once(
        argv: list[str], env: dict[str, str], run_dir: Path, keep_output: bool
    ) -> dict:
        child_envs.append(env)
        run_dir.mkdir(parents=True)
        return {**record, "scan_cpu_percent": None, "test_timing": None}

    monkeypatch.setattr(harness, "measure_once", measure_once)
    monkeypatch.setattr(harness.report, "binary", lambda label, _: {"sha256": label})
    results = tmp_path / "w" / "results.json"
    assert main([*_argv(tmp_path, tmp_path / "w", results), "--repeats", "1"]) == 0
    assert child_envs[0]["EMPIROAR_GCS_BEARER_TOKEN"] == "secret-token"
    assert "EMPIROAR_GCS_BEARER_TOKEN" not in tuning_env(dict(child_envs[0]))
    assert "secret-token" not in results.read_text()
    assert '"EMPIROAR_THREADS": "8"' in results.read_text()
    assert platform.node() not in results.read_text()


def test_the_child_env_disables_otel_and_drops_log_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("EMPIROAR_LOG_FILE", "/tmp/elsewhere.log")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=secret")
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "4")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    env = child_env()
    assert "EMPIROAR_LOG_FILE" not in env
    assert env["EMPIROAR_LOG_LEVEL"] == "DEBUG"
    assert env["OTEL_SDK_DISABLED"] == "true"
    tuning = tuning_env(env)
    assert tuning["EMPIROAR_LOG_LEVEL"] == "DEBUG"
    assert not [key for key in tuning if key.startswith("OTEL_")]
    assert tuning["VECLIB_MAXIMUM_THREADS"] == "4"
    assert tuning["OPENBLAS_NUM_THREADS"] == "2"


def test_a_settings_file_is_keyed_and_recorded_by_its_contents(tmp_path: Path) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text("threads: 4\n")
    before = tuning_env({"EMPIROAR_SETTINGS_FILE": str(settings)})
    settings.write_text("threads: 8\n")
    after = tuning_env({"EMPIROAR_SETTINGS_FILE": str(settings)})
    assert str(tmp_path) not in str(before)
    assert before["EMPIROAR_SETTINGS_FILE"].startswith("sha256:")
    assert run_key("sha", ["gwas"], before) != run_key("sha", ["gwas"], after)


def _unmarked_key(argv: list[str]) -> str:
    payload = json.dumps([RECORD_VERSION, "sha", argv, ENV])
    return hashlib.sha256(payload.encode()).hexdigest()


def _unread() -> int:
    raise AssertionError("a run without an auto budget reads no memory limit")


def test_only_an_auto_budget_run_is_keyed_on_the_memory_limit() -> None:
    def limit(gib: int) -> Callable[[], int]:
        return lambda: gib << 30

    for auto in (["--memory-budget", "auto"], ["--memory-budget=AUTO"]):
        argv = ["gwas", *auto]
        assert run_key("sha", argv, ENV, memory_limit=limit(16)) != run_key(
            "sha", argv, ENV, memory_limit=limit(32)
        )
    argv = ["gwas", "--memory-budget", "48"]
    assert run_key("sha", argv, ENV, memory_limit=limit(16)) == run_key(
        "sha", argv, ENV, memory_limit=_unread
    )


def test_every_budget_run_is_marked_and_no_other_run_key_moves() -> None:
    for budget in (["--memory-budget", "48"], ["--memory-budget=48"]):
        argv = ["gwas", *budget]
        assert run_key("sha", argv, ENV, memory_limit=_unread) != _unmarked_key(argv)
    for argv in (["gwas"], ["gwas", "--low-mem"]):
        assert run_key("sha", argv, ENV, memory_limit=_unread) == _unmarked_key(argv)


def test_the_memory_limit_is_the_tightest_cgroup_max_under_physical_memory(
    tmp_path: Path,
) -> None:
    total = psutil.virtual_memory().total
    root, proc = tmp_path / "cgroup", tmp_path / "proc_self_cgroup"
    leaf = root / "user.slice" / "bench.scope"
    leaf.mkdir(parents=True)
    assert memory_limit_bytes(root, proc) == total
    proc.write_text("0::/user.slice/bench.scope\n")
    (leaf / "memory.max").write_text("max\n")
    assert memory_limit_bytes(root, proc) == total
    (leaf.parent / "memory.max").write_text(f"{total // 2}\n")
    assert memory_limit_bytes(root, proc) == total // 2
    (leaf / "memory.max").write_text(f"{total // 4}\n")
    assert memory_limit_bytes(root, proc) == total // 4
    (leaf / "memory.max").write_text(f"{total * 2}\n")
    assert memory_limit_bytes(root, proc) == total // 2


def _limit_under(tmp_path: Path, proc_cgroup: str, files: dict[str, int]) -> int:
    """The memory limit with ``v2/...`` and ``v1/...`` files under ``tmp_path``."""
    for relative, value in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(f"{value}\n")
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text(proc_cgroup)
    return memory_limit_bytes(tmp_path / "v2", proc, tmp_path / "v1")


V1_LIMIT = "memory.limit_in_bytes"


@pytest.mark.parametrize("controllers", ["memory", "cpuset,memory,pids"])
def test_a_v1_only_host_takes_the_tightest_memory_limit_in_bytes(
    tmp_path: Path, controllers: str
) -> None:
    total = psutil.virtual_memory().total
    proc = f"3:cpu,cpuacct:/docker/other\n7:{controllers}:/docker/abc\n"
    files = {f"v1/docker/abc/{V1_LIMIT}": total // 2, f"v1/{V1_LIMIT}": total // 4}
    assert _limit_under(tmp_path, proc, files) == total // 4


def test_the_v1_unlimited_sentinel_is_no_limit(tmp_path: Path) -> None:
    total = psutil.virtual_memory().total
    proc = "0::/bench\n7:memory:/bench\n"
    files = {"v2/bench/memory.max": 1 << 60, f"v1/bench/{V1_LIMIT}": total // 2}
    assert _limit_under(tmp_path, proc, files) == total // 2


def test_without_a_v2_line_or_a_v1_memory_line_the_limit_is_physical(
    tmp_path: Path,
) -> None:
    files = {f"v1/bench/{V1_LIMIT}": 1 << 30, f"v1/{V1_LIMIT}": 1 << 30}
    limit = _limit_under(tmp_path, "3:cpu,cpuacct:/bench\n", files)
    assert limit == psutil.virtual_memory().total


@pytest.mark.parametrize("proc", ["0::/a/b\n", "3:cpu:/a/b\n"])
def test_a_v2_limit_at_the_root_counts(tmp_path: Path, proc: str) -> None:
    total = psutil.virtual_memory().total
    assert _limit_under(tmp_path, proc, {"v2/memory.max": total // 2}) == total // 2


def test_a_hybrid_host_falls_back_to_the_v1_memory_limit(tmp_path: Path) -> None:
    total = psutil.virtual_memory().total
    proc = "0::/user.slice\n5:memory:/user.slice\n"
    files = {f"v1/user.slice/{V1_LIMIT}": total // 2}
    assert _limit_under(tmp_path, proc, files) == total // 2


def test_a_finite_v2_limit_wins_over_a_tighter_v1_limit(tmp_path: Path) -> None:
    total = psutil.virtual_memory().total
    proc = "0::/user.slice\n5:memory:/user.slice\n"
    files = {
        "v2/user.slice/memory.max": total // 2,
        f"v1/user.slice/{V1_LIMIT}": total // 4,
    }
    assert _limit_under(tmp_path, proc, files) == total // 2


def test_the_kernel_v1_unlimited_value_at_the_root_is_no_limit(
    tmp_path: Path,
) -> None:
    total = psutil.virtual_memory().total
    proc = "7:memory:/docker/abc\n"
    files = {
        f"v1/{V1_LIMIT}": 9223372036854771712,
        f"v1/docker/abc/{V1_LIMIT}": total // 2,
    }
    assert _limit_under(tmp_path, proc, files) == total // 2


def test_crates_trees_must_be_well_formed_distinct_and_name_a_binary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _argv(tmp_path, tmp_path / "w", tmp_path / "w" / "r.json")
    tree = "67b9f6a87e0806b64abaf5bf050043096f7794bf"
    for extra, reason in (
        (["--crates-tree", f"base{tree}"], "LABEL=TREE"),
        (["--crates-tree", f"head={tree}"], "not in --binary labels"),
        (
            ["--crates-tree", f"base={tree}", "--crates-tree", f"base={tree}"],
            "distinct",
        ),
    ):
        assert reason in _refusal([*argv, *extra], capsys)
    assert parse_args([*argv, "--crates-tree", f"base={tree}"]).crates_tree == {
        "base": tree
    }
