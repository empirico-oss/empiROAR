#!/usr/bin/env python3
"""Compare empiroar round-tripped PLINK output against original input via PLINK 1.9."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrqRow:
    chrom: str
    bp: int
    a1: str
    a2: str
    maf: float
    nchrobs: int


def run_plink(plink: Path, work: Path, prefix: Path, args: list[str]) -> None:
    cmd = [str(plink), "--bfile", str(prefix), *args, "--out", str(work / prefix.name)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"PLINK failed ({result.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


def parse_frq(path: Path) -> dict[int, FrqRow]:
    rows: dict[int, FrqRow] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith(" CHR"):
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        chrom, _snp, bp, a1, a2, maf, nchrobs = (
            parts[0],
            parts[1],
            int(parts[2]),
            parts[3],
            parts[4],
            float(parts[5]),
            int(parts[6]),
        )
        rows[bp] = FrqRow(chrom, bp, a1, a2, maf, nchrobs)
    return rows



def subset_plink(
    plink: Path, work: Path, src_prefix: Path, positions: list[int], out_name: str
) -> Path:
    bim = src_prefix.with_suffix(".bim")
    ids = []
    for line in bim.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 4 and int(parts[3]) in positions:
            ids.append(parts[1])
    snplist_ids = work / f"{out_name}.ids"
    snplist_ids.write_text("\n".join(ids) + "\n")
    out_prefix = work / out_name
    cmd = [
        str(plink),
        "--bfile",
        str(src_prefix),
        "--extract",
        str(snplist_ids),
        "--make-bed",
        "--out",
        str(out_prefix),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"PLINK subset failed: {' '.join(cmd)}\n{result.stderr}"
        )
    return out_prefix


def compare_bim_alleles(original: Path, exported: Path) -> list[str]:
    errors: list[str] = []

    def load(path: Path) -> dict[int, tuple[str, str, str]]:
        out: dict[int, tuple[str, str, str]] = {}
        for line in path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            pos = int(parts[3])
            out[pos] = (parts[1], parts[4], parts[5])
        return out

    orig = load(original)
    exp = load(exported)
    if set(orig) != set(exp):
        errors.append(f"BIM position sets differ: orig={sorted(orig)} exported={sorted(exp)}")
    for pos in sorted(orig):
        if pos not in exp:
            continue
        o_id, o_a1, o_a2 = orig[pos]
        e_id, e_a1, e_a2 = exp[pos]
        if (o_a1, o_a2) != (e_a1, e_a2):
            errors.append(
                f"pos {pos} allele labels differ: orig A1/A2={o_a1}/{o_a2} exported={e_a1}/{e_a2}"
            )
    return errors


def compare_bed(original: Path, exported: Path) -> list[str]:
    ob = original.read_bytes()
    eb = exported.read_bytes()
    if ob[:3] != eb[:3]:
        return [f"BED magic differs: {ob[:3]!r} vs {eb[:3]!r}"]
    if len(ob) != len(eb):
        return [f"BED payload length differs: {len(ob)} vs {len(eb)}"]
    if ob != eb:
        # Find first differing variant block
        for i in range(3, len(ob)):
            if ob[i] != eb[i]:
                variant_idx = (i - 3) // ((len(ob) - 3) // max(1, (len(ob) - 3)))
                return [f"BED bytes differ starting at offset {i} (payload index {i-3})"]
        return ["BED bytes differ"]
    return []


def compare_freq(plink: Path, work: Path, a: Path, b: Path, label: str) -> list[str]:
    errors: list[str] = []
    run_plink(plink, work, a, ["--freq"])
    run_plink(plink, work, b, ["--freq"])
    fa = parse_frq(work / f"{a.name}.frq")
    fb = parse_frq(work / f"{b.name}.frq")
    if set(fa) != set(fb):
        errors.append(
            f"{label}: freq position sets differ orig={sorted(fa)} other={sorted(fb)}"
        )
    for pos in sorted(set(fa) & set(fb)):
        ra, rb = fa[pos], fb[pos]
        if (ra.a1, ra.a2) != (rb.a1, rb.a2):
            errors.append(
                f"{label} pos {pos}: A1/A2 freq rows differ {ra.a1}/{ra.a2} vs {rb.a1}/{rb.a2}"
            )
        if abs(ra.maf - rb.maf) > 1e-9:
            errors.append(
                f"{label} pos {pos}: MAF differs {ra.maf} vs {rb.maf}"
            )
        if ra.nchrobs != rb.nchrobs:
            errors.append(
                f"{label} pos {pos}: NCHROBS differs {ra.nchrobs} vs {rb.nchrobs}"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plink", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--original-prefix", type=Path, required=True)
    parser.add_argument("--exported-prefix", type=Path, required=True)
    parser.add_argument(
        "--kept-positions",
        type=int,
        nargs="+",
        required=True,
        help="Positions expected to survive reference alignment",
    )
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    errors.extend(
        compare_bim_alleles(
            args.original_prefix.with_suffix(".bim"),
            args.exported_prefix.with_suffix(".bim"),
        )
    )
    errors.extend(
        compare_bed(
            args.original_prefix.with_suffix(".bed"),
            args.exported_prefix.with_suffix(".bed"),
        )
    )

    orig_kept = subset_plink(
        args.plink,
        args.work,
        args.original_prefix,
        args.kept_positions,
        "original_kept",
    )
    errors.extend(
        compare_freq(
            args.plink,
            args.work,
            orig_kept,
            args.exported_prefix,
            "original_kept_vs_exported",
        )
    )

    if errors:
        print("PLINK oracle comparison FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("PLINK oracle comparison OK")
    for pos in sorted(args.kept_positions):
        print(f"  pos {pos}: BIM/BED/freq match original")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
