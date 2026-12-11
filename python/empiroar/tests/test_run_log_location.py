"""`_ext.resolve_run_log_location` follows the Rust writer's naming rules.

The resolver is the single source for where a generated config's run log
lives. Python never builds log paths itself: these tests pin the cases that
have historically drifted (meta method prefixes, convert export parenting,
trailing-slash cloud roots) so the native resolver and the writer stay in
parity.
"""

from __future__ import annotations

import pytest

import empiroar.core._empiroar as _ext
from empiroar.core import ConvertConfig, GwasConfig, MetaConfig
from empiroar.results import RunLogLocation


def test_cloud_root_trailing_slash_gives_one_join() -> None:
    located = _ext.resolve_run_log_location(
        GwasConfig("g.roar", "p.parquet", "gs://b/root/", run_id="x")
    )
    assert located == {
        "run_id": "x",
        "disabled": False,
        "output_root": "gs://b/root/",
        "final_uri": "gs://b/root/logs/gwas_run__x.log",
        "parts_prefix": "gs://b/root/logs/gwas_run__x.log.d/",
        "is_cloud": True,
    }


def test_meta_resolves_the_method_metadata_prefix() -> None:
    located = _ext.resolve_run_log_location(MetaConfig("gwas-out", "out", run_id="m1"))
    assert located["final_uri"] == "out/logs/meta_ivw_fe_run__m1.log"
    assert located["parts_prefix"] == "out/logs/meta_ivw_fe_run__m1.log.d/"
    assert located["is_cloud"] is False


def test_convert_export_parents_the_log_beside_the_output_file() -> None:
    located = _ext.resolve_run_log_location(
        ConvertConfig(
            "out/b.vcf",
            to="vcf",
            input="in.roar",
            run_id="wf-3",
            **{"from": "roar"},
        )
    )
    assert located["final_uri"] == "out/logs/convert_run__wf-3.log"
    assert located["parts_prefix"] == "out/logs/convert_run__wf-3.log.d/"


def test_a_config_without_a_run_id_has_no_uri_fields() -> None:
    located = _ext.resolve_run_log_location(
        GwasConfig("g.roar", "p.parquet", "out", run_id="  ")
    )
    assert located["run_id"] is None
    assert located["final_uri"] is None
    assert located["parts_prefix"] is None
    assert located["output_root"] == "out"


def test_no_log_flags_the_location_disabled() -> None:
    located = _ext.resolve_run_log_location(
        GwasConfig("g.roar", "p.parquet", "out", no_log=True, run_id="wf-5")
    )
    assert located["disabled"] is True
    assert located["final_uri"] == "out/logs/gwas_run__wf-5.log"


def test_an_invalid_explicit_id_raises_value_error() -> None:
    try:
        _ext.resolve_run_log_location(
            GwasConfig("g.roar", "p.parquet", "out", run_id="../x")
        )
    except ValueError as error:
        assert "run id" in str(error).lower()
    else:  # pragma: no cover - the assert documents the contract
        raise AssertionError("an invalid run id must raise ValueError")


def test_from_uri_rejects_non_log_suffixes() -> None:
    with pytest.raises(ValueError, match=r"\.log"):
        RunLogLocation.from_uri("x.txt")


def test_from_uri_splits_logs_dir_and_object_name_for_cloud() -> None:
    located = RunLogLocation.from_uri("gs://b/root/logs/gwas_run__x.log")
    assert located.final_uri == "gs://b/root/logs/gwas_run__x.log"
    assert located.parts_prefix == "gs://b/root/logs/gwas_run__x.log.d/"
    assert located.logs_dir == "gs://b/root/logs"
    assert located.object_name == "gwas_run__x.log"
    assert located.is_cloud is True
    assert located.run_id is None
    assert located.disabled is False


def test_from_uri_splits_logs_dir_and_object_name_for_local() -> None:
    located = RunLogLocation.from_uri("/tmp/out/logs/gwas_run__x.log")
    assert located.logs_dir == "/tmp/out/logs"
    assert located.object_name == "gwas_run__x.log"
    assert located.is_cloud is False


def test_from_config_produces_the_same_split() -> None:
    located = RunLogLocation.from_config(
        GwasConfig("g.roar", "p.parquet", "out", run_id="x")
    )
    assert located.run_id == "x"
    assert located.logs_dir == "out/logs"
    assert located.object_name == "gwas_run__x.log"
