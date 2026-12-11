"""Drive the empiroar side through the CLI and read back what it wrote.

Everything goes through the binary, the interface a user crosses: `convert`
then `gwas` then `experimental finemap-susiex --export-susiex-inputs`. The
tables are read with pyarrow, so no empiroar Python package is needed.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
from dataclasses import dataclass

import pyarrow.dataset as ds

from susiex_oracle.cohort import COVARIATE, Cohort


def _run(command: list[str], what: str) -> None:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(
            f"{what} exited {done.returncode}: {tail[-1] if tail else 'no output'}"
        )


def convert_and_gwas(binary: str, cohort: Cohort, work: str) -> tuple[str, str]:
    """`(roar, gwas_root)` for both traits over every sample set."""
    roar = convert(binary, cohort, work)
    return roar, gwas(binary, cohort, roar, os.path.join(work, "gwas"))


def convert(binary: str, cohort: Cohort, work: str) -> str:
    roar = os.path.join(work, "cohort.roar")
    _run(
        [
            binary,
            "convert",
            "--from",
            "plink",
            "--bed",
            cohort.prefix + ".bed",
            "--bim",
            cohort.prefix + ".bim",
            "--fam",
            cohort.prefix + ".fam",
            "--output",
            roar,
            "--write-mode",
            "overwrite",
            "--quiet",
        ],
        "empiroar convert",
    )
    return roar


def gwas(
    binary: str, cohort: Cohort, roar: str, out: str, extra: tuple[str, ...] = ()
) -> str:
    """Both traits over every sample set; `extra` adds GWAS flags."""
    command = [
        binary,
        "gwas",
        "--genetic-data",
        roar,
        "--phenotype-data",
        cohort.phenotype_file,
        "--covariate-data",
        cohort.covariate_file,
        "-c",
        COVARIATE,
        "-p",
        "quant,binary",
        "--sample-id-column",
        "IID",
        "--write-mode",
        "overwrite",
        "-o",
        out,
        "--quiet",
        *extra,
    ]
    for name, path in cohort.sample_files.items():
        command += ["--sample-set", f"{name}={path}"]
    _run(command, "empiroar gwas")
    return out


@dataclass
class PortRun:
    output: str
    export: str
    regions: dict[str, dict]
    """Region ID to its sidecar report."""
    sidecar: dict
    """The run's `analysis_specific` block."""

    def table(self, name: str) -> list[dict]:
        root = os.path.join(self.output, name)
        if not os.path.isdir(root):
            return []
        return (
            ds.dataset(root, format="parquet", partitioning="hive")
            .to_table()
            .to_pylist()
        )

    def region_dir(self, region_id: str) -> str:
        chrom, span = region_id.split(":")
        start, end = span.split("-")
        return os.path.join(self.export, f"{chrom}_{start}_{end}")


def finemap(
    binary: str,
    cohort: Cohort,
    roar: str,
    gwas: str,
    work: str,
    phenotype: str,
    regions: list[str],
    flags: list[str],
) -> PortRun:
    output = os.path.join(work, "finemap")
    export = os.path.join(work, "export")
    command = [
        binary,
        "experimental",
        "finemap-susiex",
        "--gwas-output",
        gwas,
        "--phenotype",
        phenotype,
        "--genetic-data",
        roar,
        "--output",
        output,
        "--export-susiex-inputs",
        export,
        "--write-mode",
        "overwrite",
        *flags,
    ]
    for name, path in cohort.sample_files.items():
        command += ["--sample-set", f"{name}={path}"]
    for region in regions:
        command += ["--region", region]
    _run(command, "empiroar experimental finemap-susiex")

    (sidecar_path,) = glob.glob(os.path.join(output, "metadata", "*.jsonl"))
    analysis: dict = {}
    with open(sidecar_path) as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("analysis_specific"):
                analysis = record["analysis_specific"]
    return PortRun(
        output=output,
        export=export,
        regions={r["region_id"]: r for r in analysis.get("regions", [])},
        sidecar=analysis,
    )
