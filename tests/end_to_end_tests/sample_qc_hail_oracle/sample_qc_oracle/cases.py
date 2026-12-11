"""The cases, and the convert -> sample-qc -> compare-with-Hail driver."""

from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass, field
from enum import Enum

from empiroar_oracle.tools import CheckResult, failed, ok, require_success, run

from sample_qc_oracle import hail_side
from sample_qc_oracle.compare import FIELDS, Rows, disagreements
from sample_qc_oracle.fixtures import (
    CohortSpec,
    generate,
    sample_ids,
    write_plink,
    write_sample_file,
    write_vcf,
)

ALL_SAMPLES = "all_samples"


class Family(Enum):
    VCF = "VCF"
    PLINK = "PLINK"


@dataclass(frozen=True)
class Case:
    name: str
    family: Family
    description: str
    spec: CohortSpec
    #: Sizes of the random `--sample-set` subsets run next to `--all-samples`.
    subset_sizes: tuple[int, ...] = ()
    #: `--chromosomes` for sample-qc, applied to Hail as a row filter.
    chromosomes: tuple[str, ...] | None = None
    #: A small `--sample-qc-memory-mib` forces several accumulator slots to be
    #: merged; unset keeps the automatic budget.
    memory_mib: int | None = None
    threads: int = 4
    extra_convert_args: tuple[str, ...] = field(default=())


VCF_CHROMS = ("chr1", "chr2", "chr3")

CASES = (
    Case(
        "vcf_mixed",
        Family.VCF,
        "every allele class, rare/common/high-ALT sites, two subsets",
        CohortSpec(n_samples=120, n_variants=1500, chromosomes=VCF_CHROMS, seed=11),
        subset_sizes=(37, 5),
    ),
    Case(
        "vcf_missing_heavy",
        Family.VCF,
        "30-60% missing sites next to complete ones, mostly singletons",
        CohortSpec(
            n_samples=80,
            n_variants=900,
            chromosomes=VCF_CHROMS,
            seed=23,
            missing_rates=(0.0, 0.3, 0.6),
            rare_fraction=0.6,
        ),
        subset_sizes=(20,),
    ),
    Case(
        "vcf_multiallelic",
        Family.VCF,
        "up to three ALTs per record, split by convert and by split_multi_hts",
        CohortSpec(
            n_samples=90, n_variants=800, chromosomes=VCF_CHROMS, seed=37, max_alts=3
        ),
        subset_sizes=(30,),
    ),
    Case(
        "vcf_chromosome_restricted",
        Family.VCF,
        "--chromosomes against a Hail contig filter, one thread",
        CohortSpec(n_samples=64, n_variants=900, chromosomes=VCF_CHROMS, seed=41),
        subset_sizes=(16,),
        chromosomes=("chr2", "chr3"),
        threads=1,
    ),
    Case(
        "vcf_sparse",
        Family.VCF,
        "40 rare sites, so most ratios divide by zero and come back null",
        CohortSpec(
            n_samples=50,
            n_variants=40,
            chromosomes=VCF_CHROMS,
            seed=47,
            rare_fraction=1.0,
            high_alt_fraction=0.0,
        ),
        subset_sizes=(10,),
    ),
    Case(
        "vcf_many_slots",
        Family.VCF,
        "4000 samples under a 1 MiB budget, so partials from many slots merge",
        CohortSpec(n_samples=4000, n_variants=600, chromosomes=VCF_CHROMS, seed=53),
        subset_sizes=(1500, 3),
        memory_mib=1,
        threads=8,
    ),
    Case(
        "plink_mixed",
        Family.PLINK,
        "the same allele classes through a PLINK 1 fileset",
        CohortSpec(n_samples=100, n_variants=1200, chromosomes=("1", "2"), seed=67),
        subset_sizes=(25,),
    ),
)


def run_case(case: Case, empiroar: str, workdir: str) -> list[CheckResult]:
    os.makedirs(workdir, exist_ok=True)
    samples = sample_ids(case.spec.n_samples)
    sites = generate(case.spec)

    if case.family is Family.VCF:
        vcf = os.path.join(workdir, "cohort.vcf")
        write_vcf(vcf, sites, samples)
        convert_input = ["--from", "vcf", "--vcf", vcf]
        source = hail_side.HailInput(
            vcf, reference_genome="GRCh38", split=case.spec.max_alts > 1
        )
    else:
        prefix = os.path.join(workdir, "cohort")
        write_plink(prefix, sites, samples)
        convert_input = [
            "--from",
            "plink",
            "--bed",
            prefix + ".bed",
            "--bim",
            prefix + ".bim",
            "--fam",
            prefix + ".fam",
        ]
        source = hail_side.HailInput(prefix, reference_genome="GRCh37")

    roar = os.path.join(workdir, "roar")
    converted = run(
        [
            empiroar,
            "--threads",
            "4",
            "convert",
            *convert_input,
            "--output",
            roar,
            "--working-dir",
            os.path.join(workdir, "convert-work"),
            "--write-mode",
            "overwrite",
            *case.extra_convert_args,
        ]
    )
    problem = require_success(converted, "empiroar convert")
    if problem:
        return [failed(f"{case.name}: convert", problem)]

    rng = random.Random(case.spec.seed + 1)
    subsets = [sorted(rng.sample(samples, size)) for size in case.subset_sizes]
    sets: dict[str, list[str] | None] = {ALL_SAMPLES: None}
    sample_file_args: list[str] = []
    for index, subset in enumerate(subsets, start=2):
        path = os.path.join(workdir, "sets", f"set_{index}.txt")
        write_sample_file(path, subset)
        set_id = f"sample_set_{index}"
        sample_file_args += ["--sample-set", f"{set_id}={path}"]
        sets[set_id] = subset

    out = os.path.join(workdir, "sample_qc")
    qc_args = [
        empiroar,
        "--threads",
        str(case.threads),
        "sample-qc",
        "--genetic-data",
        roar,
        "--output",
        out,
        "--all-samples",
        *sample_file_args,
        "--write-mode",
        "overwrite",
        "--run-id",
        case.name,
    ]
    if case.chromosomes is not None:
        qc_args += ["--chromosomes", ",".join(case.chromosomes)]
    if case.memory_mib is not None:
        qc_args += ["--sample-qc-memory-mib", str(case.memory_mib)]
    problem = require_success(run(qc_args), "empiroar sample-qc")
    if problem:
        return [failed(f"{case.name}: sample-qc", problem)]

    results: list[CheckResult] = []
    chromosomes = list(case.chromosomes) if case.chromosomes is not None else None
    for set_name, subset in sets.items():
        check = f"{case.name}: {set_name} ({len(subset) if subset else len(samples)} samples)"
        ours = _read_partition(out, set_name)
        if isinstance(ours, str):
            results.append(failed(check, ours))
            continue
        theirs = hail_side.sample_qc(source, subset, chromosomes)
        problems = disagreements(ours, theirs)
        results.append(failed(check, "; ".join(problems)) if problems else ok(check))
    return results


def _read_partition(out: str, set_name: str) -> Rows | str:
    import pyarrow.parquet as pq

    files = sorted(
        glob.glob(os.path.join(out, f"sample_set_id={set_name}", "*.parquet"))
    )
    if not files:
        return f"no parquet under {out}/sample_set_id={set_name}"
    rows: Rows = {}
    for path in files:
        for record in pq.read_table(path).to_pylist():
            rows[record["sample_id"]] = {name: record[name] for name in FIELDS}
    return rows
