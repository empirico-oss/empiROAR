"""The ``empiroar meta`` invocations the oracle checks, and reading their output."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

# Mirrors the `--min-cohorts` default in crates/empiroar/src/cli/args.rs.
DEFAULT_MIN_COHORTS = 2

RowKey = tuple[str, str, str]


@dataclass(frozen=True)
class MetaCase:
    name: str
    method: str
    cohorts: tuple[str, ...] | None = None
    min_cohorts: int | None = None

    @property
    def random_effects(self) -> bool:
        return self.method == "IVW_RE_DL"

    @property
    def gate(self) -> int:
        return self.min_cohorts or DEFAULT_MIN_COHORTS

    def resolved_cohorts(self, declared: tuple[str, ...]) -> tuple[str, ...]:
        """Resolver order: ``--cohorts`` as given, else alphabetical."""
        return self.cohorts or tuple(sorted(declared))

    def flags(self) -> list[str]:
        out = ["--meta-method", self.method]
        if self.cohorts:
            out += ["--cohorts", ",".join(self.cohorts)]
        if self.min_cohorts is not None:
            out += ["--min-cohorts", str(self.min_cohorts)]
        # The fixture draws MAC from 40. The oracle compares the aggregator,
        # so the MAC gate stays off. The production default would drop rows
        # the 50-digit reference still expects.
        out += ["--min-mac", "0"]
        return out


# The subset is listed out of declaration order: direction strings follow it.
SUBSET = ("AMR", "SAS", "EUR", "AFR")
CASES = {
    c.name: c
    for c in (
        MetaCase("fe", "IVW_FE"),
        MetaCase("re_dl", "IVW_RE_DL"),
        MetaCase("fe_subset_min3", "IVW_FE", SUBSET, 3),
        MetaCase("re_dl_subset_min3", "IVW_RE_DL", SUBSET, 3),
    )
}


@dataclass(frozen=True)
class MetaOutput:
    rows: dict[RowKey, dict]
    sidecar: dict


def run_meta(
    empiroar: str, gwas_root: Path, case: MetaCase, workdir: Path
) -> MetaOutput:
    """Run one case into ``workdir``, which is cleared first: the CLI refuses an
    existing run id, and a stale partition would be read as output."""
    shutil.rmtree(workdir, ignore_errors=True)
    out = workdir / "meta"
    command = [
        empiroar,
        "meta",
        "--gwas-output",
        str(gwas_root),
        "--output",
        str(out),
        "--working-dir",
        str(workdir / "staging"),
        "--run-id",
        f"meta-oracle-{case.name}",
        "--no-log",
        *case.flags(),
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=600, check=False
    )
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-5:]
        raise RuntimeError(
            f"{' '.join(command)} exited {done.returncode}:\n" + "\n".join(tail)
        )
    rows: dict[RowKey, dict] = {}
    for path in sorted(out.glob("phenotype_id=*/chrom=*/*.parquet")):
        phenotype = path.parent.parent.name.split("=", 1)[1]
        chrom = path.parent.name.split("=", 1)[1]
        for row in pq.read_table(path).to_pylist():
            key = (phenotype, chrom, row["genetic_entity_id"])
            if key in rows:
                raise RuntimeError(f"{key}: written twice")
            rows[key] = row
    sidecars = sorted((out / "metadata").glob("meta_*__*.jsonl"))
    if len(sidecars) != 1:
        raise RuntimeError(
            f"expected one meta sidecar under {out}/metadata, found {sidecars}"
        )
    sidecar = json.loads(sidecars[0].read_text().splitlines()[0])
    return MetaOutput(rows=rows, sidecar=sidecar)
