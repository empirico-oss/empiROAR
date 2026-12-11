"""Multi-process concurrent convert e2e.

Proves the cross-process guarantees the CAS metadata commit + per-chromosome
``.claim`` guard provide, by driving the real ``empiroar convert`` binary as
separate OS processes against a shared output prefix:

- Disjoint chromosome subsets converted concurrently produce **byte-identical**
  parquet part files versus a single-process convert of the same input.
- Two ``append-skip-existing`` writers claiming the **same** chromosome collide:
  exactly one wins and the loser fails with the claim-marker error.

These need genuine OS processes: in-process convert shares one global rayon pool
and never contends on ``metadata.json`` (see the concurrent-convert docs).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from empiroar.core import ConvertConfig

from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.parquet import ParquetBytesIdentical
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.invokers import (
    ConvertProcessResult,
    run_convert_processes_concurrently,
)
from empiroar.testkit.core.value_objects import CodeVersion

_WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[3]
_EMPIROAR_BIN = _WORKSPACE_ROOT / "target" / "debug" / "empiroar"

# Volatile metadata.json fields that differ between any two runs; stripped
# before comparing metadata semantically.
_VOLATILE_METADATA_FIELDS = ("last_updated_utc", "duration_seconds")

# Minimal PLINK triplet: 3 variants across two chromosomes (chr1 x2, chr2 x1),
# 2 samples. Inlined (rather than imported from tests/empiroar) so this module
# stays self-contained under the testkit pyright execution environment.
_PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])


def _write_mini_plink(dir_path: pathlib.Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    bim_lines = [
        f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT"
        for chrom, pos in (("1", 1000), ("1", 1100), ("2", 2000))
    ]
    (dir_path / "mini.bim").write_text("\n".join(bim_lines) + "\n")
    (dir_path / "mini.fam").write_text(
        "FAM1\tIND1\t0\t0\t1\t-9\nFAM1\tIND2\t0\t0\t2\t-9\n", encoding="utf-8"
    )
    (dir_path / "mini.bed").write_bytes(
        _PLINK_BED_MAGIC
        + bytes([0b00_01_10_11, 0b00_00_00_00, 0b01_01_01_01, 0b10_10_10_10])
    )


@pytest.fixture
def empiroar_bin() -> str:
    if not _EMPIROAR_BIN.is_file():
        pytest.skip(f"empiroar binary not built at {_EMPIROAR_BIN}")
    return str(_EMPIROAR_BIN)


@pytest.fixture
def mini_plink(tmp_path: pathlib.Path) -> pathlib.Path:
    input_dir = tmp_path / "plink_in"
    _write_mini_plink(input_dir)
    return input_dir


def _plink_convert_config(
    mini_plink: pathlib.Path,
    output: pathlib.Path,
    *,
    chromosomes: list[str] | None,
    write_mode: str,
) -> ConvertConfig:
    return ConvertConfig(
        str(output),
        chromosomes=chromosomes,
        bed=str(mini_plink / "mini.bed"),
        bim=str(mini_plink / "mini.bim"),
        fam=str(mini_plink / "mini.fam"),
        write_mode=write_mode,
        # Layout optimization is off so output depends only on the input, making
        # the sequential-vs-concurrent comparison a pure determinism check.
        optimize_layout=False,
    )


def _bytes_identical(baseline: pathlib.Path, current: pathlib.Path) -> bool:
    ctx = CheckContext(
        outputs={"roar": _Reader(str(current))},
        baseline=_Reader(str(baseline)),
        code_version=CodeVersion(),
        env_class=EnvironmentClass(),
    )
    result = ParquetBytesIdentical(output_key="roar").evaluate(ctx)
    return result.assessment == "success"


class _Reader:
    """Minimal OutputReader: only ``output_path`` is consulted by the check."""

    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self.metadata: Any | None = None


def _semantic_metadata(root: pathlib.Path) -> dict:
    data = json.loads((root / "metadata.json").read_text())
    for field in _VOLATILE_METADATA_FIELDS:
        data.pop(field, None)
    data["file_mappings"] = sorted(data["file_mappings"], key=lambda m: m["chrom"])
    return data


def test_concurrent_disjoint_subsets_match_sequential(
    empiroar_bin: str,
    mini_plink: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    # Baseline: one process converts every chromosome.
    sequential = tmp_path / "sequential"
    seq_results = run_convert_processes_concurrently(
        [
            _plink_convert_config(
                mini_plink, sequential, chromosomes=None, write_mode="error-if-exists"
            )
        ],
        empiroar_bin=empiroar_bin,
    )
    assert seq_results[0].ok, seq_results[0].stderr

    # Concurrent: two processes own disjoint chromosome subsets of one prefix.
    concurrent = tmp_path / "concurrent"
    results = run_convert_processes_concurrently(
        [
            _plink_convert_config(
                mini_plink,
                concurrent,
                chromosomes=["chr1"],
                write_mode="append-skip-existing",
            ),
            _plink_convert_config(
                mini_plink,
                concurrent,
                chromosomes=["chr2"],
                write_mode="append-skip-existing",
            ),
        ],
        empiroar_bin=empiroar_bin,
    )
    assert all(r.ok for r in results), [r.stderr for r in results if not r.ok]

    assert _bytes_identical(sequential, concurrent)
    # metadata.json is union-merged by CAS: same semantic content as sequential.
    assert _semantic_metadata(sequential) == _semantic_metadata(concurrent)


def test_same_chromosome_writers_collide_on_claim(
    empiroar_bin: str,
    mini_plink: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    shared = tmp_path / "shared"
    results = run_convert_processes_concurrently(
        [
            _plink_convert_config(
                mini_plink,
                shared,
                chromosomes=["chr1"],
                write_mode="append-skip-existing",
            ),
            _plink_convert_config(
                mini_plink,
                shared,
                chromosomes=["chr1"],
                write_mode="append-skip-existing",
            ),
        ],
        empiroar_bin=empiroar_bin,
    )

    winners = [r for r in results if r.ok]
    losers = [r for r in results if not r.ok]
    assert len(winners) == 1, _describe(results)
    assert len(losers) == 1, _describe(results)
    assert "already being written by another process" in losers[0].stderr


def _describe(results: list[ConvertProcessResult]) -> str:
    return "\n".join(f"rc={r.returncode} stderr={r.stderr!r}" for r in results)
