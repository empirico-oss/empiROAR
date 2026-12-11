"""The port's panel LD against plink2's, on a missing-free cohort.

The algorithm gates feed the reference the port's own LD, so they cannot see
an LD bug. This closes that gap: each exported `pop{k}.ld.bin` is compared
with `plink2 --r-unphased square ref-based` over the same samples and
variants. `ref-based` signs r by ALT dosage, the orientation the port's
signed LD uses. plink2 prints six significant digits and |r| <= 1, so the
gate is an absolute 1e-5.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np

from susiex_oracle.cohort import Cohort

LD_TOL = 1e-5


def compare_ld(
    plink2: str, cohort: Cohort, region_dir: str, sample_set: str, k: int
) -> float:
    """Max |r_port - r_plink2| for sample set `sample_set` (`pop{k}`)."""
    stem = os.path.join(region_dir, f"pop{k}")
    with open(stem + "_ref.bim") as fh:
        ids = [line.split("\t")[1] for line in fh]
    work = stem + "_plink2"
    # `convert` prefixes the chromosome; the source fileset does not.
    with open(work + ".extract", "w") as fh:
        fh.writelines(f"{vid.removeprefix('chr')}\n" for vid in ids)
    with open(cohort.sample_files[sample_set]) as src, open(work + ".keep", "w") as fh:
        fh.writelines(f"{iid.strip()}\t{iid.strip()}\n" for iid in src if iid.strip())
    done = subprocess.run(
        [
            plink2,
            "--bfile",
            cohort.prefix,
            "--keep",
            work + ".keep",
            "--extract",
            work + ".extract",
            "--r-unphased",
            "square",
            "ref-based",
            "--out",
            work,
        ],  # fmt: skip
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(
            f"plink2 exited {done.returncode}: {tail[-1] if tail else ''}"
        )
    with open(work + ".unphased.vcor1.vars") as fh:
        order = [line.strip() for line in fh if line.strip()]
    if order != [vid.removeprefix("chr") for vid in ids]:
        raise RuntimeError("plink2 variant order differs from the exported panel")
    theirs = np.loadtxt(work + ".unphased.vcor1", ndmin=2)
    # Little-endian f32, the host endian on every platform the reference binary runs on.
    mine = np.fromfile(stem + ".ld.bin", dtype=np.dtype("<f4")).reshape(
        len(ids), len(ids)
    )
    return float(np.max(np.abs(mine.astype(np.float64) - theirs)))
