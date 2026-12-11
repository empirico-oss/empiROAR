"""Phenotype, covariate and sample-set inputs for the planted LOCO cohort.

``tests/loco_oracle/fixtures/planted_cohort.json`` carries the 5,200 sample
ids, the planted quantitative phenotype and its covariate for the checked-in
``cohort.roar``. WGR and GWAS read them as parquet keyed on ``person_id``, and
GWAS loads ``--loco-root`` only for a named sample set, so the sample ids are
also written as a one-column sample-set file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from upath import UPath

from empiroar.testkit.core.paths import PathLike, to_upath

PHENOTYPE = "qt"
COVARIATE = "cov"
SAMPLE_ID_COLUMN = "person_id"
SAMPLE_SET = "all_samples"
# The oracle's block size: smaller than either chromosome's variant count.
WGR_BLOCK_SIZE = 10

COMBOS_FILE = Path(__file__).with_name("combos.jsonl")


@dataclass(frozen=True, slots=True)
class CohortInputs:
    phenotype_dir: UPath
    covariate_dir: UPath
    sample_set_file: UPath


def inputs_root(out_dir: PathLike) -> UPath:
    """A sibling of the tool's output root, so ``overwrite`` cannot clear it."""
    root = to_upath(out_dir)
    return root.parent / f"{root.name}__inputs"


def write_cohort_inputs(planted: PathLike, root: PathLike) -> CohortInputs:
    cohort = json.loads(to_upath(planted).read_text(encoding="utf-8"))
    ids = cohort["sample_ids"]
    base = to_upath(root)
    inputs = CohortInputs(
        phenotype_dir=base / "phenotypes",
        covariate_dir=base / "covariates",
        sample_set_file=base / f"{SAMPLE_SET}.txt",
    )
    for directory, column, values in (
        (inputs.phenotype_dir, PHENOTYPE, cohort["quantitative"]),
        (inputs.covariate_dir, COVARIATE, cohort["covariate"]),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        table = pa.table({SAMPLE_ID_COLUMN: ids, column: values})
        pq.write_table(table, str(directory / f"{column}.parquet"))
    inputs.sample_set_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return inputs
