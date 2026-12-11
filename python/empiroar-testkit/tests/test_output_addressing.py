"""Tests for OutputAddressing allocate/locate round-trip."""

from __future__ import annotations

import pathlib

from empiroar.testkit.dagster.addressing import OutputAddressing


def test_allocate_locate_round_trip(tmp_path: pathlib.Path) -> None:
    addressing = OutputAddressing(storage_root=str(tmp_path / "outputs"))
    asset_key = "gwas"
    run_id = "run-abc"

    allocated = addressing.allocate(asset_key, run_id)
    located = addressing.locate(asset_key, run_id)

    assert allocated == located
    assert pathlib.Path(allocated).is_dir()


def test_different_runs_do_not_collide(tmp_path: pathlib.Path) -> None:
    addressing = OutputAddressing(storage_root=str(tmp_path / "outputs"))

    first = addressing.allocate("gwas", "run-1")
    second = addressing.allocate("gwas", "run-2")

    assert first != second
