"""End-to-end tests for the ``empiroar experimental sample`` CLI subcommand.

Builds a small ROAR via the in-process convert binding, then drives the shipped
``empiroar`` console script (subprocess, per AGENTS.md) to sample it. Asserts
seed reproducibility, exact-count semantics, the recorded ``SampleProvenance``,
and genome-wide chromosome coverage.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import polars as pl
import pytest
from empiroar.core import ConvertConfig, SampleConfig

from empiroar.dev.fixtures import write_mini_plink

pytest.importorskip("empiroar.core._empiroar")


def _build_roar(tmp_path: Path) -> Path:
    """Convert the mini PLINK triplet (chr1 x2, chr2 x1) into a ROAR dataset."""
    bed_path, bim_path, fam_path = write_mini_plink(tmp_path / "plink")
    roar_path = tmp_path / "input.roar"
    ConvertConfig(
        str(roar_path) + "/",
        bed=str(bed_path),
        bim=str(bim_path),
        fam=str(fam_path),
        threads=1,
        write_mode="overwrite",
        rows_per_batch=5,
        batches_per_file=1,
        optimize_layout=False,
    ).run()
    return roar_path


def _run_sample(
    roar: Path, output: Path, *args: str
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            "empiroar",
            "--threads",
            "1",
            "experimental",
            "sample",
            "--input",
            str(roar),
            "--output",
            str(output),
            "--write-mode",
            "overwrite",
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result


def _variant_ids(roar: Path) -> set[str]:
    """Read every ``genetic_entity_id`` from a ROAR's hive-partitioned shards."""
    frame = pl.read_parquet(str(roar / "**" / "*.parquet"))
    return set(frame.get_column("genetic_entity_id").to_list())


def _sample_provenance(roar: Path) -> dict[str, object]:
    metadata = json.loads((roar / "metadata.json").read_text(encoding="utf-8"))
    provenance = metadata.get("sample_provenance")
    assert provenance is not None, "sample_provenance missing from metadata.json"
    return provenance


@pytest.mark.parametrize("command", ["burden", "sample"])
def test_experimental_dataset_command_help(command: str) -> None:
    """The shipped CLI lists dataset prototypes within the experimental group."""
    top = subprocess.run(
        ["empiroar", "--help"], check=True, capture_output=True, text=True
    )
    experimental = subprocess.run(
        ["empiroar", "experimental", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    top_entries = {line.split()[0] for line in top.stdout.splitlines() if line.strip()}
    experimental_entries = {
        line.split()[0] for line in experimental.stdout.splitlines() if line.strip()
    }
    assert command in experimental_entries
    assert command not in top_entries
    assert "sample-qc" in top_entries


def test_sample_count_is_seed_reproducible(tmp_path: Path) -> None:
    roar = _build_roar(tmp_path)
    out_a = tmp_path / "a.roar"
    out_b = tmp_path / "b.roar"

    _run_sample(roar, out_a, "--count", "2", "--seed", "5")
    _run_sample(roar, out_b, "--count", "2", "--seed", "5")

    ids_a = _variant_ids(out_a)
    ids_b = _variant_ids(out_b)
    assert len(ids_a) == 2, "exact count honored"
    assert ids_a == ids_b, "same seed must reproduce the same variant set"


def test_sample_count_records_provenance_and_chromosome_coverage(
    tmp_path: Path,
) -> None:
    roar = _build_roar(tmp_path)
    out = tmp_path / "cov.roar"

    _run_sample(roar, out, "--count", "3", "--seed", "9")

    provenance = _sample_provenance(out)
    assert provenance["mode"] == "count"
    assert provenance["seed"] == 9
    assert provenance["requested_count"] == 3
    assert provenance["selected_count"] == 3
    assert provenance["total_variants"] == 3
    # Selecting all three variants must represent both chromosomes.
    by_chrom = provenance["selected_by_chrom"]
    assert by_chrom == {"chr1": 2, "chr2": 1}


def test_sample_fraction_keeps_all_at_probability_one(tmp_path: Path) -> None:
    roar = _build_roar(tmp_path)
    out = tmp_path / "frac.roar"

    _run_sample(roar, out, "--fraction", "1.0", "--seed", "5")

    assert _variant_ids(out) == _variant_ids(roar)
    provenance = _sample_provenance(out)
    assert provenance["mode"] == "fraction"
    assert provenance["requested_fraction"] == 1.0
    assert provenance["selected_count"] == 3


def test_run_sample_in_process_matches_cli(tmp_path: Path) -> None:
    """The in-process ``SampleConfig.run`` produces the same subset as the CLI."""
    roar = _build_roar(tmp_path)
    cli_out = tmp_path / "cli.roar"
    api_out = tmp_path / "api.roar"

    _run_sample(roar, cli_out, "--count", "2", "--seed", "5")
    SampleConfig(
        input=str(roar),
        output=str(api_out),
        count=2,
        seed=5,
        threads=1,
        write_mode="overwrite",
    ).run()

    assert _variant_ids(api_out) == _variant_ids(cli_out), (
        "the sample tool must match the CLI for the same seed"
    )
    provenance = _sample_provenance(api_out)
    assert provenance["mode"] == "count"
    assert provenance["seed"] == 5
    assert provenance["selected_count"] == 2


def test_sample_requires_exactly_one_selection_mode(tmp_path: Path) -> None:
    roar = _build_roar(tmp_path)
    out = tmp_path / "bad.roar"

    both = subprocess.run(
        [
            "empiroar",
            "experimental",
            "sample",
            "--input",
            str(roar),
            "--output",
            str(out),
            "--count",
            "2",
            "--fraction",
            "0.5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert both.returncode != 0, "count and fraction are mutually exclusive"

    neither = subprocess.run(
        [
            "empiroar",
            "experimental",
            "sample",
            "--input",
            str(roar),
            "--output",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert neither.returncode != 0, "a selection mode is required"
