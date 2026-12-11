"""Locate the tools, convert the fixture, and run both samplers.

The comparison is intentionally *not* an identical-set comparison: PLINK's
``--thin-count`` draws from its own Mersenne-Twister stream keyed on marker
order, while empiroar keys a stateless per-variant hash on
``(seed, genetic_entity_id)``. Two independent uniform draws of the same size
are expected to overlap only at the chance rate. What must agree is the
*distribution* of the kept variants, which ``stats.py`` checks.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[5]


def find_plink2() -> str:
    """Locate a PLINK 2.0 binary: ``$PLINK2``, then ``tools/bin/plink2``, then PATH."""
    env = os.environ.get("PLINK2")
    if env and Path(env).is_file():
        return env
    bundled = _REPO_ROOT / "tools" / "bin" / "plink2"
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("plink2")
    if found:
        return found
    raise RuntimeError(
        "PLINK 2.0 not found. Set $PLINK2, place it at tools/bin/plink2, "
        "or add it to PATH (e.g. `brew install plink-ng`)."
    )


def find_empiroar() -> str:
    """Locate the empiroar CLI: ``$EMPIROAR_BIN``, then ``target/debug/empiroar``."""
    env = os.environ.get("EMPIROAR_BIN")
    if env and Path(env).is_file():
        return env
    debug = _REPO_ROOT / "target" / "debug" / "empiroar"
    if debug.is_file():
        return str(debug)
    raise RuntimeError(
        "empiroar CLI not found. Build it "
        "(cargo build -p empiroar-cli --bin empiroar) or set $EMPIROAR_BIN."
    )


def convert_plink_to_roar(empiroar_bin: str, fixture_prefix: Path, roar_out: Path) -> None:
    """Ingest the PLINK trio into a roar dataset, orienting REF/ALT from the id."""
    cmd = [
        empiroar_bin,
        "convert",
        "--from",
        "plink",
        "--bed",
        str(fixture_prefix.with_suffix(".bed")),
        "--bim",
        str(fixture_prefix.with_suffix(".bim")),
        "--fam",
        str(fixture_prefix.with_suffix(".fam")),
        "--output",
        str(roar_out),
        "--ref-from-id",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def plink_thin_count(plink2_bin: str, fixture_prefix: Path, work: Path, *, count: int, seed: int) -> set[str]:
    """PLINK ``--thin-count`` -> set of retained variant ids."""
    out = work / f"plink_count_{count}_{seed}"
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--thin-count",
        str(count),
        "--seed",
        str(seed),
        "--write-snplist",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _read_snplist(Path(f"{out}.snplist"))


def plink_thin_fraction(plink2_bin: str, fixture_prefix: Path, work: Path, *, prob: float, seed: int) -> set[str]:
    """PLINK ``--thin p`` -> set of retained variant ids."""
    out = work / f"plink_frac_{prob}_{seed}"
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--thin",
        str(prob),
        "--seed",
        str(seed),
        "--write-snplist",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _read_snplist(Path(f"{out}.snplist"))


def empiroar_sample_count(empiroar_bin: str, roar_in: Path, work: Path, *, count: int, seed: int) -> set[str]:
    """empiroar ``sample --count`` -> set of retained variant ids."""
    out = work / f"emp_count_{count}_{seed}.roar"
    cmd = [
        empiroar_bin,
        "experimental",
        "sample",
        "--input",
        str(roar_in),
        "--output",
        str(out),
        "--count",
        str(count),
        "--seed",
        str(seed),
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _read_roar_variant_ids(out)


def empiroar_sample_fraction(empiroar_bin: str, roar_in: Path, work: Path, *, prob: float, seed: int) -> set[str]:
    """empiroar ``sample --fraction`` -> set of retained variant ids."""
    out = work / f"emp_frac_{prob}_{seed}.roar"
    cmd = [
        empiroar_bin,
        "experimental",
        "sample",
        "--input",
        str(roar_in),
        "--output",
        str(out),
        "--fraction",
        str(prob),
        "--seed",
        str(seed),
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _read_roar_variant_ids(out)


def _read_snplist(path: Path) -> set[str]:
    with path.open() as fh:
        return {line.strip() for line in fh if line.strip()}


def _read_roar_variant_ids(roar_dir: Path) -> set[str]:
    """Read ``genetic_entity_id`` from every parquet shard in a roar dataset.

    Only the id column is decoded, so the roaring-bitmap genotype payload is
    never materialised.
    """
    ids: set[str] = set()
    shards = sorted(roar_dir.rglob("*.parquet"))
    if not shards:
        raise RuntimeError(f"no parquet shards under {roar_dir}")
    for shard in shards:
        table = pq.read_table(shard, columns=["genetic_entity_id"])
        ids.update(table.column("genetic_entity_id").to_pylist())
    return ids
