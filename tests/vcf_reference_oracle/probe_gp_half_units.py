#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Which way plink2 rounds a `GP` dosage that lies on a half 1/16384th.

`dosage_parity.py` keeps its `GP` fixture off half units, because plink2's
rounding there depends on how the probabilities are split rather than on the
dosage alone. This probe re-observes that. It writes one VCF whose `GP`
vectors state dosages of exactly `(k + 1/2) / 16384`, imports it with
`plink2 --vcf dosage=GP`, keeps the dosages, and reads back the stored
1/16384th count with `--export vcf vcf-dosage=DS-force`.

Expected on plink2 v2.0.0-a.7.4 (`EXPECTED` below): with the mass on het and
the nearer homozygote, some half units round up and some down, including the
ones next to the 0.1, 0.9 and 1.9 window edges. With no het mass, every one
rounds up. Any other direction fails the probe, which then exits 1. A missing
plink2 exits 1 unless `--allow-missing-tools`.

    uv run tests/vcf_reference_oracle/probe_gp_half_units.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dosage_parity import (  # noqa: E402
    ALT,
    CHROM,
    FORMAT_HEADERS,
    PLINK2_UNITS,
    POS,
    REF,
    VARIANT_ID,
    gp_text,
    het_split,
    hom_split,
    is_executable,
)
from empiroar_oracle.tools import Toolchain, require_success, run  # noqa: E402

#: `(split, k, direction)`: the dosage `(k + 1/2) / 16384` is stored as `k + 1`
#: 1/16384ths when the direction is up, `k` when down. Observed on v2.0.0-a.7.4.
EXPECTED = (
    (het_split, 0, "up"),
    (het_split, 3, "down"),
    (het_split, 4, "up"),
    (het_split, 6, "down"),
    (het_split, 1638, "down"),
    (het_split, 14745, "down"),
    (het_split, 18022, "up"),
    (het_split, 31129, "down"),
    (hom_split, 3, "up"),
    (hom_split, 6, "up"),
    (hom_split, 1638, "up"),
    (hom_split, 14745, "up"),
    (hom_split, 18022, "up"),
    (hom_split, 31129, "up"),
)


def sample_ids(count: int) -> list[str]:
    return [f"S{index:03d}" for index in range(count)]


def write_vcf(path: str, cells: list[str]) -> None:
    samples = sample_ids(len(cells))
    lines = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID={CHROM},length=1000>",
        FORMAT_HEADERS["GP"],
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
        "\t".join([CHROM, str(POS), VARIANT_ID, REF, ALT, ".", "PASS", ".", "GP"])
        + "\t"
        + "\t".join(cells),
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def stored_units(plink2: str, vcf: str, workdir: str, samples: list[str]) -> list[int]:
    """Each sample's stored dosage, in 1/16384ths, in `samples` order."""
    prefix = os.path.join(workdir, "imported")
    for command, what in (
        (
            [plink2, "--vcf", vcf, "dosage=GP", "--import-dosage-certainty", "0"]
            + ["--threads", "1", "--make-pgen", "--out", prefix],
            "plink2 --vcf dosage=GP",
        ),
        (
            [plink2, "--pfile", prefix, "--export", "vcf", "vcf-dosage=DS-force"]
            + ["--threads", "1", "--out", prefix],
            "plink2 --export vcf vcf-dosage=DS-force",
        ),
    ):
        problem = require_success(run(command), what)
        if problem:
            raise SystemExit(problem)
    with open(f"{prefix}.vcf", encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if not line.startswith("##")]
    header, records = lines[0].split("\t"), [line.split("\t") for line in lines[1:]]
    if header[9:] != samples:
        raise SystemExit("plink2's exported VCF sample order differs from the input's")
    loci = [(fields[0], int(fields[1])) for fields in records]
    if loci != [(CHROM, POS)]:
        raise SystemExit(f"plink2's exported VCF has loci {loci}, not {CHROM}:{POS}")
    fields = records[0]
    ds = fields[8].split(":").index("DS")
    return [round(Fraction(cell.split(":")[ds]) * PLINK2_UNITS) for cell in fields[9:]]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", help="keep the workspace here")
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit zero when plink2 is missing",
    )
    args = parser.parse_args()

    plink2 = Toolchain.discover([("plink2", "PLINK2")]).get("plink2")
    if plink2 is None:
        print("plink2 not found (set PLINK2 or put it on PATH); nothing observed")
        return 0 if args.allow_missing_tools else 1
    if not is_executable(plink2):
        where = "PLINK2" if os.environ.get("PLINK2") else "plink2 on PATH"
        raise SystemExit(f"{where} is {plink2}, which is not an executable file")

    workdir = args.workdir or tempfile.mkdtemp(prefix="empiroar-gp-half-units.")
    os.makedirs(workdir, exist_ok=True)
    cells = [
        gp_text(split(Fraction(2 * k + 1, 2 * PLINK2_UNITS)))
        for split, k, _ in EXPECTED
    ]
    vcf = os.path.join(workdir, "gp_half_units.vcf")
    write_vcf(vcf, cells)
    stored = stored_units(plink2, vcf, workdir, sample_ids(len(cells)))

    print(f"plink2: {plink2}\nworkspace: {workdir}\n")
    wrong = 0
    for (split, k, expected), cell, units in zip(EXPECTED, cells, stored):
        observed = {k + 1: "up", k: "down"}.get(units, f"to {units}")
        status = "OK" if observed == expected else "FAIL"
        wrong += status == "FAIL"
        print(
            f"  [{status:4}] {split.__name__:9} {k}.5/16384  GP {cell}: stored "
            f"{units}/16384, rounded {observed} (expected {expected})"
        )
    print(f"\n{len(EXPECTED) - wrong} of {len(EXPECTED)} as expected")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
