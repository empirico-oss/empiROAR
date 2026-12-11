"""The reference: `hl.sample_qc` run on the same input files empiroar reads."""

from __future__ import annotations

import os
from dataclasses import dataclass

from sample_qc_oracle.compare import FIELDS, Rows

_STARTED = False


@dataclass(frozen=True)
class HailInput:
    """One fileset as Hail imports it.

    `path` is a `.vcf` or a PLINK prefix. `split` runs `split_multi_hts`, which
    is what makes Hail's rows the biallelic rows `convert` writes.
    """

    path: str
    reference_genome: str
    split: bool = False


def start(workdir: str) -> None:
    import hail as hl

    global _STARTED
    if _STARTED:
        return
    os.makedirs(workdir, exist_ok=True)
    hl.init(
        log=os.path.join(workdir, "hail.log"),
        tmp_dir=os.path.join(workdir, "hail-tmp"),
        quiet=True,
        spark_conf={"spark.driver.memory": "2g", "spark.ui.enabled": "false"},
    )
    _STARTED = True


def sample_qc(
    source: HailInput,
    subset: list[str] | None,
    chromosomes: list[str] | None,
) -> Rows:
    """`sample_id -> {field: value}` for every sample Hail kept."""
    import hail as hl

    if source.path.endswith(".vcf"):
        mt = hl.import_vcf(source.path, reference_genome=source.reference_genome)
    else:
        mt = hl.import_plink(
            bed=source.path + ".bed",
            bim=source.path + ".bim",
            fam=source.path + ".fam",
            reference_genome=source.reference_genome,
            quant_pheno=True,
            missing="-9",
        )
    if source.split:
        mt = hl.split_multi_hts(mt)
    if chromosomes is not None:
        mt = mt.filter_rows(hl.literal(set(chromosomes)).contains(mt.locus.contig))
    if subset is not None:
        mt = mt.filter_cols(hl.literal(set(subset)).contains(mt.s))
    mt = hl.sample_qc(mt)
    cols = mt.cols()
    rows = cols.select(**{name: cols.sample_qc[name] for name in FIELDS}).collect()
    return {row.s: {name: row[name] for name in FIELDS} for row in rows}


def version() -> str:
    import hail as hl

    return f"hail {hl.version()}"
