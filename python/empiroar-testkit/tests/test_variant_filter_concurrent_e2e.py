"""Multi-process concurrent variant-filter e2e.

Proves the cross-process guarantees the CAS metadata commit + per-chromosome
``.claim`` guard give ``variant-filter``, by driving the real ``empiroar
variant-filter`` binary as separate OS processes against a shared output prefix.

Unlike ``convert``, ``variant-filter`` has **no** ``--chromosomes`` subset (fan-
out is deliberately deferred — see the concurrent variant-filter docs). So two
writers pointed at one output prefix both process the *same* chromosomes and
race on every chromosome's ``.claim`` marker. With a single-chromosome fixture
that race is deterministic: exactly one writer wins the chromosome and any other
fails loud *before* writing a colliding ``part-*.parquet``. The winner's part
files are byte-identical to a single-process (sequential) filter of the same
input, and ``metadata.json`` is semantically identical once volatile fields are
stripped.

These need genuine OS processes: in-process filter shares one global rayon pool
and never contends on ``metadata.json`` (same reason as the convert e2e).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from empiroar.core import ConvertConfig, VariantFilterConfig

from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.parquet import ParquetBytesIdentical
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.invokers import (
    CliProcessResult,
    run_convert_processes_concurrently,
    run_variant_filter_processes_concurrently,
)
from empiroar.testkit.core.value_objects import CodeVersion

_WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[3]
_EMPIROAR_BIN = _WORKSPACE_ROOT / "target" / "debug" / "empiroar"

# Volatile metadata.json fields that differ between any two runs; stripped
# before comparing metadata semantically. ``filtered_at_utc`` is nested under
# ``filter_provenance`` (variant-filter-specific); the other two are top-level.
_VOLATILE_TOP_LEVEL = ("last_updated_utc", "duration_seconds")
_VOLATILE_PROVENANCE = ("filtered_at_utc",)

# Minimal single-chromosome PLINK triplet: 2 variants on chr1, 2 samples.
# One chromosome makes the concurrent claim race deterministic (exactly one
# winner). Inlined (rather than imported from tests/empiroar) so this module
# stays self-contained under the testkit pyright execution environment.
_PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])


def _write_mini_plink(dir_path: pathlib.Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    bim_lines = [f"1\tchr1:{pos}:A:T\t0\t{pos}\tA\tT" for pos in (1000, 1100)]
    (dir_path / "mini.bim").write_text("\n".join(bim_lines) + "\n", encoding="utf-8")
    (dir_path / "mini.fam").write_text(
        "FAM1\tIND1\t0\t0\t1\t-9\nFAM1\tIND2\t0\t0\t2\t-9\n", encoding="utf-8"
    )
    # 2 samples -> 1 byte per variant (2 bits/sample); 2 variants -> 2 bytes.
    (dir_path / "mini.bed").write_bytes(
        _PLINK_BED_MAGIC + bytes([0b00_01_10_11, 0b00_00_01_11])
    )


@pytest.fixture
def empiroar_bin() -> str:
    if not _EMPIROAR_BIN.is_file():
        pytest.skip(f"empiroar binary not built at {_EMPIROAR_BIN}")
    return str(_EMPIROAR_BIN)


@pytest.fixture
def roar_input(empiroar_bin: str, tmp_path: pathlib.Path) -> pathlib.Path:
    """Convert the mini PLINK triplet to a Roar dataset (variant-filter's input)."""
    plink_dir = tmp_path / "plink_in"
    _write_mini_plink(plink_dir)
    roar_dir = tmp_path / "roar_in"
    results = run_convert_processes_concurrently(
        [
            ConvertConfig(
                str(roar_dir),
                bed=str(plink_dir / "mini.bed"),
                bim=str(plink_dir / "mini.bim"),
                fam=str(plink_dir / "mini.fam"),
                write_mode="error-if-exists",
                optimize_layout=False,
            )
        ],
        empiroar_bin=empiroar_bin,
    )
    assert results[0].ok, results[0].stderr
    return roar_dir


def _filter_config(
    roar_input: pathlib.Path,
    output: pathlib.Path,
    *,
    write_mode: str,
) -> VariantFilterConfig:
    # No filters: a structural pass-through copy still exercises the full sink,
    # per-chromosome ``.claim``, and CAS metadata commit path, and keeps the
    # sequential-vs-concurrent comparison a pure determinism check.
    return VariantFilterConfig(
        str(roar_input),
        str(output),
        write_mode=write_mode,
    )


class _Reader:
    """Minimal OutputReader: only ``output_path`` is consulted by the check."""

    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self.metadata: Any | None = None


def _bytes_identical(baseline: pathlib.Path, current: pathlib.Path) -> bool:
    ctx = CheckContext(
        outputs={"roar": _Reader(str(current))},
        baseline=_Reader(str(baseline)),
        code_version=CodeVersion(),
        env_class=EnvironmentClass(),
    )
    result = ParquetBytesIdentical(output_key="roar").evaluate(ctx)
    return result.assessment == "success"


def _semantic_metadata(root: pathlib.Path) -> dict:
    data = json.loads((root / "metadata.json").read_text())
    for field in _VOLATILE_TOP_LEVEL:
        data.pop(field, None)
    provenance = data.get("filter_provenance")
    if isinstance(provenance, dict):
        for field in _VOLATILE_PROVENANCE:
            provenance.pop(field, None)
    data["file_mappings"] = sorted(data["file_mappings"], key=lambda m: m["chrom"])
    return data


def test_same_chromosome_writers_collide_on_claim(
    empiroar_bin: str,
    roar_input: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    # Two append-skip-existing writers race on the one chromosome's .claim.
    shared = tmp_path / "shared"
    results = run_variant_filter_processes_concurrently(
        [
            _filter_config(roar_input, shared, write_mode="append-skip-existing"),
            _filter_config(roar_input, shared, write_mode="append-skip-existing"),
        ],
        empiroar_bin=empiroar_bin,
    )
    winners = [r for r in results if r.ok]
    losers = [r for r in results if not r.ok]
    assert len(winners) == 1, _describe(results)
    assert len(losers) == 1, _describe(results)
    assert "already being written by another process" in losers[0].stderr


def test_concurrent_filter_winner_matches_sequential(
    empiroar_bin: str,
    roar_input: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    # Baseline: one process filters the whole dataset.
    sequential = tmp_path / "sequential"
    seq_results = run_variant_filter_processes_concurrently(
        [_filter_config(roar_input, sequential, write_mode="error-if-exists")],
        empiroar_bin=empiroar_bin,
    )
    assert seq_results[0].ok, seq_results[0].stderr

    # Concurrent: two append-skip-existing writers race on the one chromosome;
    # exactly one wins (the collision itself is asserted by the dedicated test
    # above — here we only need the winner's output to compare).
    concurrent = tmp_path / "concurrent"
    results = run_variant_filter_processes_concurrently(
        [
            _filter_config(roar_input, concurrent, write_mode="append-skip-existing"),
            _filter_config(roar_input, concurrent, write_mode="append-skip-existing"),
        ],
        empiroar_bin=empiroar_bin,
    )
    assert sum(r.ok for r in results) == 1, _describe(results)

    # The single winner's part files match a sequential filter byte-for-byte,
    # and metadata.json is semantically identical (volatile fields stripped).
    assert _bytes_identical(sequential, concurrent)
    assert _semantic_metadata(sequential) == _semantic_metadata(concurrent)


def _describe(results: list[CliProcessResult]) -> str:
    return "\n".join(f"rc={r.returncode} stderr={r.stderr!r}" for r in results)
