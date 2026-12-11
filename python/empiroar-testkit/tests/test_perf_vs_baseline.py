"""Unit tests for PerfVsBaseline."""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest


from empiroar.results import GwasResults
from empiroar.results.records.metadata import MachineInfo
from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.performance import (
    MetricCriterion,
    PerfVsBaseline,
)
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CodeVersion
from fixture_run_metadata import metadata_payload


def _context(
    *,
    current: GwasResults,
    baseline: GwasResults | None,
    build_profile: str = "release",
    env_class: EnvironmentClass | None = None,
    invocation_mechanism: str = "pyo3",
) -> CheckContext:
    machine = MachineInfo(
        os="linux",
        arch="x86_64",
        num_cpus=4,
        cpu_info="Intel(R) Xeon(R)",
        blas_backend="mkl",
        total_ram_gb=32.0,
    )
    resolved_env = env_class or EnvironmentClass.from_machine_info(machine)
    return CheckContext(
        outputs={"gwas_results": current},
        baseline=baseline,
        code_version=CodeVersion(
            build_profile=build_profile,
            invocation_mechanism=invocation_mechanism,
        ),
        env_class=resolved_env,
    )


def _write_metadata(
    root: pathlib.Path,
    *,
    run_id: str,
    duration_seconds: float,
    mem_resident_max_gib: float | None = None,
    machine_info: dict | None = None,
) -> None:
    meta_dir = root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    payload = _minimal_metadata(
        run_id,
        duration_seconds=duration_seconds,
        mem_resident_max_gib=mem_resident_max_gib,
        machine_info=machine_info,
    )
    (meta_dir / f"gwas_run__{run_id}.jsonl").write_text(json.dumps(payload) + "\n")


def _minimal_metadata(
    run_id: str,
    *,
    duration_seconds: float,
    mem_resident_max_gib: float | None,
    machine_info: dict | None,
) -> dict:
    base = metadata_payload(
        run_id, duration_seconds=duration_seconds, machine_info=machine_info
    )
    base["analysis_specific"]["sample_sets"] = [
        {
            "sample_set_id": "EUR",
            "sample_count": 100,
            "intersected_sample_count": 90,
            "phenotype_sample_counts": [
                {"phenotype_id": "phen1", "non_null_count": 90}
            ],
            "results_count": 1,
            "results_file_count": 1,
            "output_partition_root": "results",
            "loco_used": False,
        }
    ]
    if mem_resident_max_gib is None:
        del base["resource_profile"]
    else:
        base["resource_profile"]["mem_resident_max_gib"] = mem_resident_max_gib
        base["resource_profile"]["mem_resident_mean_gib"] = mem_resident_max_gib / 2
    return base


def _gwas_fixture(
    tmp_path: pathlib.Path,
    iter1_gwas_fixture: pathlib.Path,
    *,
    run_id: str,
    duration_seconds: float,
    mem_resident_max_gib: float | None = 1.0,
    machine_info: dict | None = None,
) -> GwasResults:
    root = tmp_path / f"gwas_{run_id}"
    shutil.copytree(iter1_gwas_fixture, root, dirs_exist_ok=False)
    meta_dir = root / "metadata"
    for old_file in meta_dir.glob("*.jsonl"):
        old_file.unlink()
    _write_metadata(
        root,
        run_id=run_id,
        duration_seconds=duration_seconds,
        mem_resident_max_gib=mem_resident_max_gib,
        machine_info=machine_info,
    )
    return GwasResults.from_path(str(root))


def test_faster_run_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=80.0,
    )
    result = PerfVsBaseline().evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"
    assert result.skip_reason is None


def test_slower_release_fails(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=130.0,
    )
    result = PerfVsBaseline().evaluate(
        _context(current=current, baseline=baseline, build_profile="release")
    )

    assert result.assessment == "fail"
    assert result.details.get("perf_regressions")


def test_slower_dev_warn_only_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=130.0,
    )
    result = PerfVsBaseline().evaluate(
        _context(current=current, baseline=baseline, build_profile="dev")
    )

    assert result.assessment == "success"
    assert result.details.get("perf_warnings")


def test_small_duration_floor_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=5.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=7.0,
    )
    result = PerfVsBaseline().evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"


def test_small_memory_floor_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
        mem_resident_max_gib=2.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=100.0,
        mem_resident_max_gib=2.8,
    )
    result = PerfVsBaseline().evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"


def test_no_baseline_skips() -> None:
    result = PerfVsBaseline().evaluate(
        CheckContext(
            outputs={},
            baseline=None,
            code_version=CodeVersion(),
            env_class=EnvironmentClass(),
        )
    )

    assert result.assessment == "skip"
    assert result.skip_reason == "no baseline"


def test_dev_tier_excludes_memory(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
        mem_resident_max_gib=2.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=100.0,
        mem_resident_max_gib=10.0,
    )
    result = PerfVsBaseline().evaluate(
        _context(current=current, baseline=baseline, build_profile="debug")
    )

    assert result.assessment == "success"
    metric_names = {metric.name for metric in result.metrics}
    assert "mem_resident_max_gib" not in metric_names
    assert "mem_resident_max_gib_ratio" not in metric_names


def test_env_class_mismatch_skips(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
        machine_info={
            "os": "darwin",
            "arch": "aarch64",
            "num_cpus": 8,
            "cpu_info": "Apple M1",
            "blas_backend": "accelerate",
            "total_ram_gb": 16.0,
        },
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=130.0,
    )
    result = PerfVsBaseline().evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "skip"
    assert result.skip_reason is not None
    assert "env_class mismatch" in result.skip_reason


def test_build_profile_mismatch_skips(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=130.0,
    )
    check = PerfVsBaseline(baseline_build_profile="debug")
    result = check.evaluate(
        _context(current=current, baseline=baseline, build_profile="release")
    )

    assert result.assessment == "skip"
    assert result.skip_reason is not None
    assert "build_profile mismatch" in result.skip_reason


def test_invocation_mechanism_mismatch_skips(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = _gwas_fixture(
        tmp_path / "a",
        iter1_gwas_fixture,
        run_id="base",
        duration_seconds=100.0,
    )
    current = _gwas_fixture(
        tmp_path / "b",
        iter1_gwas_fixture,
        run_id="cur",
        duration_seconds=130.0,
    )
    check = PerfVsBaseline(baseline_invocation_mechanism="cli")
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "skip"
    assert result.skip_reason is not None
    assert "invocation_mechanism mismatch" in result.skip_reason


def test_metric_criterion_effective_max_ratio_floors() -> None:
    duration = MetricCriterion(max_ratio=1.15)
    memory = MetricCriterion(max_ratio=1.15)

    assert duration.effective_max_ratio(
        metric_name="duration_seconds",
        baseline_value=5.0,
    ) == pytest.approx(1.50)
    assert duration.effective_max_ratio(
        metric_name="duration_seconds",
        baseline_value=20.0,
    ) == pytest.approx(1.15)
    assert memory.effective_max_ratio(
        metric_name="mem_resident_max_gib",
        baseline_value=2.0,
    ) == pytest.approx(1.50)
