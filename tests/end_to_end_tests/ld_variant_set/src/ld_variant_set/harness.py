"""Build a synthetic roar dataset and run every empiroar `ld` mode via the CLI.

The fixture is a small missing-free biallelic PLINK trio converted to roar with
the empiroar CLI (no PLINK binary required). Variants are laid out so the
sliding-window modes and the window-bypassing variant-set mode give visibly
different pair sets:

  chr1:1000  chr1:1100  chr1:1200   <- three variants 100 bp apart (in-window)
  chr1:5001000                      <- one variant ~5 Mb away (out-of-window)

With a 1 kb window the far variant never pairs with the near cluster, but a
``--variant-set`` that names it still emits its pairs (the set kernel bypasses
the window entirely). Every helper here shells out to the empiroar CLI with
``subprocess`` so this doubles as a CLI contract check.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[5]

Pair = tuple[str, str]

CHROM = "chr1"
# Three near variants (100 bp apart) plus one 5 Mb away. Positions are the only
# thing the window vs set-bypass distinction hinges on.
POSITIONS = [1000, 1100, 1200, 5_001_000]
VARIANT_IDS = [f"{CHROM}:{pos}:A:T" for pos in POSITIONS]


def canon(a: str, b: str) -> Pair:
    """Order a pair by variant id so comparisons are orientation-free."""
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class Fixture:
    prefix: Path
    roar: Path
    variant_ids: list[str]


# Inter-chromosomal fixture: two variants on chr1 (perfect intra-chromosomal LD)
# and one variant on chr2 in perfect LD with both across the chromosome boundary.
# All three share MAF 0.5 so the prune keep-higher-MAF rule falls to the earlier
# genome-wide sequence (chr1 first).
IC_VARIANT_IDS = ["chr1:1000:A:T", "chr1:1100:A:T", "chr2:2000:A:T"]


@dataclass(frozen=True)
class InterChromFixture:
    prefix: Path
    roar: Path
    variant_ids: list[str]


def find_empiroar() -> str:
    """Locate the empiroar CLI: $EMPIROAR_BIN, then target/debug/empiroar."""
    env = os.environ.get("EMPIROAR_BIN")
    if env and Path(env).is_file():
        return env
    debug = _REPO_ROOT / "target" / "debug" / "empiroar"
    if debug.is_file():
        return str(debug)
    raise RuntimeError(
        "empiroar CLI not found. Build it (cargo build -p empiroar) or set $EMPIROAR_BIN."
    )


def _dosage_to_bed_bytes(dosages: list[int]) -> bytes:
    """Pack one variant's ALT dosages into a PLINK1 variant-major .bed block."""
    # 2 -> hom A1/ALT (0b00), 1 -> het (0b10), 0 -> hom A2/REF (0b11).
    code_for = {2: 0b00, 1: 0b10, 0: 0b11}
    out = bytearray()
    for base in range(0, len(dosages), 4):
        byte = 0
        for k in range(4):
            idx = base + k
            if idx >= len(dosages):
                break
            byte |= code_for[dosages[idx]] << (2 * k)
        out.append(byte)
    return bytes(out)


def _variant_dosages() -> list[list[int]]:
    """ALT dosages per variant over 8 samples, giving non-degenerate LD.

    The near cluster (1000/1100/1200) is strongly but not perfectly correlated
    so an r2 gate has something to filter; the far variant (5001000) matches the
    anchor so the set kernel produces a clear cross-window pair.
    """
    anchor = [2, 2, 1, 0, 0, 1, 2, 0]
    near_strong = [2, 2, 1, 0, 1, 1, 2, 0]  # one flip vs anchor -> high r2, <1
    near_weak = [1, 2, 0, 0, 1, 2, 1, 0]  # partial correlation
    far = list(anchor)  # 5 Mb away, identical dosages -> perfect LD if paired
    return [anchor, near_strong, near_weak, far]


def write_fixture(work: Path) -> Fixture:
    """Write the PLINK trio and convert it to a roar dataset via the CLI."""
    plink_dir = work / "plink"
    plink_dir.mkdir(parents=True, exist_ok=True)
    prefix = plink_dir / "vset"

    dosages = _variant_dosages()
    n_samples = len(dosages[0])
    ref, alt = "A", "T"

    with prefix.with_suffix(".bim").open("w") as bim:
        for pos in POSITIONS:
            vid = f"{CHROM}:{pos}:{ref}:{alt}"
            bim.write(f"1\t{vid}\t0\t{pos}\t{alt}\t{ref}\n")

    with prefix.with_suffix(".fam").open("w") as fam:
        for s in range(n_samples):
            iid = f"s{s:05d}"
            fam.write(f"{iid} {iid} 0 0 0 -9\n")

    with prefix.with_suffix(".bed").open("wb") as bed:
        bed.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))  # magic + variant-major
        for col in dosages:
            bed.write(_dosage_to_bed_bytes(col))

    roar = work / "vset.roar"
    _convert_to_roar(prefix, roar)
    return Fixture(prefix=prefix, roar=roar, variant_ids=list(VARIANT_IDS))


def write_inter_chrom_fixture(work: Path) -> InterChromFixture:
    """Write a two-chromosome PLINK trio and convert it to a roar dataset.

    chr1 carries two variants and chr2 one; all three share the same dosage
    vector so every cross-chromosome pair is in perfect LD while the single
    intra-chromosomal chr1 pair is also perfectly correlated (never emitted in
    inter-chrom mode).
    """
    plink_dir = work / "plink_ic"
    plink_dir.mkdir(parents=True, exist_ok=True)
    prefix = plink_dir / "icld"

    dosages = [2, 2, 2, 0, 0, 0, 1, 1]
    rows = [
        ("1", "chr1:1000:A:T", 1000),
        ("1", "chr1:1100:A:T", 1100),
        ("2", "chr2:2000:A:T", 2000),
    ]
    n_samples = len(dosages)
    ref, alt = "A", "T"

    with prefix.with_suffix(".bim").open("w") as bim:
        for chrom, vid, pos in rows:
            bim.write(f"{chrom}\t{vid}\t0\t{pos}\t{alt}\t{ref}\n")

    with prefix.with_suffix(".fam").open("w") as fam:
        for s in range(n_samples):
            iid = f"s{s:05d}"
            fam.write(f"{iid} {iid} 0 0 0 -9\n")

    with prefix.with_suffix(".bed").open("wb") as bed:
        bed.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))  # magic + variant-major
        for _ in rows:
            bed.write(_dosage_to_bed_bytes(dosages))

    roar = work / "icld.roar"
    _convert_to_roar(prefix, roar)
    return InterChromFixture(prefix=prefix, roar=roar, variant_ids=list(IC_VARIANT_IDS))


def _convert_to_roar(prefix: Path, roar_out: Path) -> None:
    cmd = [
        find_empiroar(),
        "convert",
        "--from",
        "plink",
        "--bed",
        str(prefix.with_suffix(".bed")),
        "--bim",
        str(prefix.with_suffix(".bim")),
        "--fam",
        str(prefix.with_suffix(".fam")),
        "--output",
        str(roar_out),
        "--ref-from-id",
        "--optimize-layout=false",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def run_ld(
    roar: Path,
    out_parquet: Path,
    *,
    window_kb: int = 1000,
    window_variants: int = 1000,
    all_by_all: bool = False,
    window_r2: float | None = None,
    window_dprime: float | None = None,
    index_variant: list[str] | None = None,
    variant_set: list[str] | None = None,
    metrics: str = "r2,dprime",
    inter_chrom: bool = False,
    target_chromosomes: list[str] | None = None,
) -> set[Pair]:
    """Run `empiroar ld` with the given flags; return the emitted pair set.

    Cleans a stale output first so re-runs never hit error-if-exists semantics.
    ``inter_chrom`` enables the cross-chromosome pair report (``--inter-chrom``);
    leave ``target_chromosomes`` unset there so every chromosome in the fixture
    is scanned.
    """
    if out_parquet.exists():
        if out_parquet.is_dir():
            shutil.rmtree(out_parquet)
        else:
            out_parquet.unlink()

    cmd = [
        find_empiroar(),
        "ld",
        "--genetic-data",
        str(roar),
        "--output",
        str(out_parquet),
        "--window-kb",
        str(window_kb),
        "--window-variants",
        str(window_variants),
        "--metrics",
        metrics,
    ]
    # The single-chrom modes restrict to chr1; inter-chrom scans every
    # chromosome, so default to no restriction there.
    if target_chromosomes is not None:
        targets: list[str] = target_chromosomes
    elif inter_chrom:
        targets = []
    else:
        targets = [CHROM]
    if targets:
        cmd += ["--target-chromosomes", ",".join(targets)]
    if all_by_all:
        cmd.append("--all-by-all")
    if inter_chrom:
        cmd.append("--inter-chrom")
    if window_r2 is not None:
        cmd += ["--r2", str(window_r2)]
    if window_dprime is not None:
        cmd += ["--window-dprime", str(window_dprime)]
    for vid in index_variant or []:
        cmd += ["--index-variant", vid]
    for vid in variant_set or []:
        cmd += ["--variant-set", vid]

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return load_pairs(out_parquet)


def load_pairs(path: Path) -> set[Pair]:
    """Load canonical (variant1, variant2) pair keys from the ld parquet."""
    table = pq.read_table(path, columns=["variant1", "variant2"]).to_pydict()
    return {canon(a, b) for a, b in zip(table["variant1"], table["variant2"])}
