"""The write-mode matrix against the ``empiroar`` console script.

``fixtures/write_mode_matrix.json`` is rendered by ``cargo xtask codegen`` from
``WRITE_MODE_MATRIX`` (``xtask/src/write_mode_matrix.rs``). Every row runs with
inputs that do not exist:

- each mode the row does not support is refused at admission with the
  refusal text, and a seeded output keeps every result and run-metadata byte,
  ``logs/`` aside;
- each mode the row supports passes admission.

Collisions under supported modes run on the mini PLINK fixture for a
representative subset: ``convert --from plink``, ``convert --from roar``,
``convert --to plink``, ``sample-qc``, and ``wgr`` refusing a partition of a
planned sample set that the run would not write.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from empiroar.dev.fixtures import write_mini_plink

pytestmark = pytest.mark.integration

ROWS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "write_mode_matrix.json").read_text(
        encoding="utf-8"
    )
)["rows"]
OPTIONAL_MODES = ("overwrite", "append-skip-existing")
MINI_PLINK_ROWS = {"chr1": 2, "chr2": 1}
CLAP_USAGE_ERROR = 2
LOG_PREFIX = re.compile(r"^\[[^\]]*\]\[[A-Z]+\] ")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _command(row: dict[str, Any]) -> str:
    return " ".join(row["command"])


def _supports(row: dict[str, Any], mode: str) -> bool:
    return row[mode.replace("-", "_")]


def _refusal(row: dict[str, Any], mode: str) -> str:
    allowed = ["error-if-exists", *(m for m in OPTIONAL_MODES if _supports(row, m))]
    return (
        f"{_command(row)}: --write-mode {mode} is not supported for {row['scope']}; "
        f"supported: {', '.join(allowed)}"
    )


def _case_id(row: dict[str, Any], mode: str) -> str:
    case = f"[{row['case']}]" if row["case"] else ""
    return f"{_command(row)}{case}-{mode}"


def _cases(supported: bool) -> list[Any]:
    return [
        pytest.param(row, mode, id=_case_id(row, mode))
        for row in ROWS
        for mode in OPTIONAL_MODES
        if _supports(row, mode) == supported
    ]


def _empiroar(*argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["empiroar", "--threads", "1", *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _run_row(
    row: dict[str, Any], mode: str, output: Path, missing: Path
) -> subprocess.CompletedProcess[str]:
    argv = [arg.replace("{missing}", str(missing)) for arg in row["argv"]]
    return _empiroar(
        *row["command"], *argv, "--output", str(output), "--write-mode", mode
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` by relative path, ``logs/`` excluded."""
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and "logs" not in path.relative_to(root).parts
    }


def _seed(output: Path) -> None:
    (output / "metadata").mkdir(parents=True)
    (output / "part-0.parquet").write_bytes(b"an earlier run's result")
    (output / "metadata" / "earlier_run__seed.jsonl").write_text(
        '{"status": "ok"}\n', encoding="utf-8"
    )


@pytest.mark.parametrize(("row", "mode"), _cases(supported=False))
def test_an_unsupported_mode_is_refused_before_anything_changes(
    row: dict[str, Any], mode: str, tmp_path: Path
) -> None:
    output = tmp_path / "output"
    _seed(output)
    before = _snapshot(tmp_path)

    result = _run_row(row, mode, output, tmp_path / "missing")

    assert result.returncode != 0
    assert _refusal(row, mode) in result.stderr.splitlines(), result.stderr
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(("row", "mode"), _cases(supported=True))
def test_a_supported_mode_passes_admission(
    row: dict[str, Any], mode: str, tmp_path: Path
) -> None:
    """The mode reaches the same input failure as ``error-if-exists``, which
    every row admits, and that failure names the missing input."""
    runs = {
        admitted: _run_row(
            row,
            admitted,
            tmp_path / admitted / "output",
            tmp_path / admitted / "missing",
        )
        for admitted in ("error-if-exists", mode)
    }
    result = runs[mode]
    if "is not available in this build" in result.stderr:
        pytest.skip(result.stderr.strip().splitlines()[-1])

    assert result.returncode != CLAP_USAGE_ERROR, result.stderr
    assert str(tmp_path / mode / "missing") in result.stderr, result.stderr
    assert _outcome(result, tmp_path / mode) == _outcome(
        runs["error-if-exists"], tmp_path / "error-if-exists"
    )


def _outcome(result: subprocess.CompletedProcess[str], root: Path) -> tuple[int, str]:
    """Exit code and last stderr line, without the log prefix, the run's
    directory or generated ids."""
    last = [line for line in result.stderr.splitlines() if line.strip()][-1]
    last = LOG_PREFIX.sub("", last)
    for path in (str(root.resolve()), str(root)):
        last = last.replace(path, "<root>")
    return result.returncode, UUID.sub("<id>", last)


# ---- supported collisions on the mini PLINK fixture ----


@pytest.fixture
def plink_args(tmp_path: Path) -> list[str]:
    bed, bim, fam = write_mini_plink(tmp_path / "plink")
    return ["--from", "plink", "--bed", str(bed), "--bim", str(bim), "--fam", str(fam)]


@pytest.fixture
def roar(tmp_path: Path, plink_args: list[str]) -> Path:
    path = tmp_path / "input.roar"
    _succeeds(_empiroar("convert", *plink_args, "--output", str(path)))
    return path


def _succeeds(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, result.stderr


def _names_refusal(run: subprocess.CompletedProcess[str], refusal: str) -> None:
    """``refusal`` is on an unindented stderr line: the indented parameter
    banner echoes ``write_mode: error-if-exists`` on every run."""
    lines = [line for line in run.stderr.splitlines() if not line[:1].isspace()]
    assert any(refusal in line for line in lines), run.stderr


def _refused(
    root: Path,
    run: subprocess.CompletedProcess[str],
    before: dict[str, bytes],
    refusal: str,
) -> None:
    assert run.returncode != 0
    _names_refusal(run, refusal)
    assert _snapshot(root) == before


def _catalog_rows(dataset: Path) -> dict[str, int]:
    """Rows per chromosome as ``metadata.json`` records them, checked against
    the parquet parts it references."""
    catalog = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    rows: dict[str, int] = {}
    for mapping in catalog["file_mappings"]:
        part = pl.read_parquet(dataset / mapping["file_path"])
        assert part.height == mapping["row_count"], mapping
        rows[mapping["chrom"]] = rows.get(mapping["chrom"], 0) + part.height
    return rows


def _parts(snapshot: dict[str, bytes]) -> dict[str, bytes]:
    return {path: data for path, data in snapshot.items() if path.endswith(".parquet")}


@pytest.mark.parametrize("source", ["plink", "roar"])
def test_a_roar_dataset_rerun_follows_each_mode(
    source: str, tmp_path: Path, plink_args: list[str], request: pytest.FixtureRequest
) -> None:
    source_args = (
        plink_args
        if source == "plink"
        else ["--from", "roar", "--input", str(request.getfixturevalue("roar"))]
    )
    output = tmp_path / "output.roar"

    def convert(run_id: str, mode: str) -> subprocess.CompletedProcess[str]:
        return _empiroar(
            "convert",
            *source_args,
            "--output",
            str(output),
            "--run-id",
            run_id,
            "--write-mode",
            mode,
        )

    _succeeds(convert("first", "error-if-exists"))
    written = _snapshot(output)

    _refused(
        output,
        convert("second", "error-if-exists"),
        written,
        "in error-if-exists mode: output already contains parquet files",
    )

    _succeeds(convert("third", "append-skip-existing"))
    assert _parts(_snapshot(output)) == _parts(written)
    assert _catalog_rows(output) == MINI_PLINK_ROWS

    _succeeds(convert("fourth", "overwrite"))
    assert _catalog_rows(output) == MINI_PLINK_ROWS


def test_an_export_refuses_an_existing_fileset_then_replaces_it(
    tmp_path: Path, roar: Path
) -> None:
    prefix = tmp_path / "export" / "cohort"
    prefix.parent.mkdir()

    def export(run_id: str, mode: str) -> subprocess.CompletedProcess[str]:
        return _empiroar(
            "convert",
            "--from",
            "roar",
            "--input",
            str(roar),
            "--to",
            "plink",
            "--output",
            str(prefix),
            "--run-id",
            run_id,
            "--write-mode",
            mode,
        )

    _succeeds(export("first", "error-if-exists"))
    written = _snapshot(prefix.parent)
    assert {"cohort.bed", "cohort.bim", "cohort.fam"} <= written.keys()

    _refused(
        prefix.parent,
        export("second", "error-if-exists"),
        written,
        "convert --to plink: refusing to write over an existing fileset",
    )

    _succeeds(export("third", "overwrite"))
    bim = (prefix.parent / "cohort.bim").read_text(encoding="utf-8").splitlines()
    assert len(bim) == sum(MINI_PLINK_ROWS.values())


def _sidecar_status(output: Path, run_id: str) -> str:
    sidecar = output / "metadata" / f"sample_qc_run__{run_id}.jsonl"
    return json.loads(sidecar.read_text(encoding="utf-8").splitlines()[-1])["status"]


def test_sample_qc_rerun_follows_each_mode(tmp_path: Path, roar: Path) -> None:
    output = tmp_path / "sample_qc"
    partition = output / "sample_set_id=all_samples" / "part-0.parquet"

    def sample_qc(run_id: str, mode: str) -> subprocess.CompletedProcess[str]:
        return _empiroar(
            "sample-qc",
            "--genetic-data",
            str(roar),
            "--output",
            str(output),
            "--run-id",
            run_id,
            "--write-mode",
            mode,
        )

    _succeeds(sample_qc("first", "error-if-exists"))
    result = partition.read_bytes()
    assert pl.read_parquet(partition).height == 2

    refused = sample_qc("second", "error-if-exists")
    assert refused.returncode != 0
    _names_refusal(refused, "partition already exists (error-if-exists mode)")
    assert partition.read_bytes() == result
    assert _sidecar_status(output, "first") == "ok"
    assert _sidecar_status(output, "second") == "failed"

    _succeeds(sample_qc("third", "append-skip-existing"))
    assert partition.read_bytes() == result
    assert _sidecar_status(output, "third") == "ok"

    _succeeds(sample_qc("fourth", "overwrite"))
    assert pl.read_parquet(partition).height == 2
    assert _sidecar_status(output, "fourth") == "ok"


def test_wgr_refuses_a_disjoint_partition_of_a_planned_sample_set(
    tmp_path: Path, roar: Path
) -> None:
    output = tmp_path / "wgr"
    leaf = output / "sample_set_id=all_samples" / "chrom=chr1" / "phenotype_id=p1"
    leaf.mkdir(parents=True)
    (leaf / "offsets-earlier.parquet").write_bytes(b"an earlier run's offsets")
    before = _snapshot(output)
    missing = str(tmp_path / "missing")

    result = _empiroar(
        "wgr",
        "--genetic-data",
        str(roar),
        "--phenotype-data",
        missing,
        "--covariate-data",
        missing,
        "--phenotypes",
        "p2",
        "--target-chromosomes",
        "chr2",
        "--output",
        str(output),
        "--run-id",
        "second",
    )

    assert result.returncode != 0
    conflict = (
        "Partitions already exist (error-if-exists mode). "
        "1 conflicting partition(s) found."
    )
    _names_refusal(result, conflict)
    after = _snapshot(output)
    sidecar = json.loads(after.pop("metadata/wgr_run__second.jsonl").splitlines()[-1])
    assert sidecar["status"] == "failed"
    assert after == before
