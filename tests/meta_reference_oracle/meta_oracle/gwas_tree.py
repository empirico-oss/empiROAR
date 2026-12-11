"""Write a GWAS results tree the way ``empiroar gwas`` lays one out.

Files go under ``sample_set_id=*/phenotype_id=*/chrom=*/`` (the writer's
``GWAS_PARTITION_COLUMNS`` order; the replay reader accepts any segment
order), with the physical schema: ``gwas_physical_schema()`` in
``crates/empiroar-gwas/src/results_repo.rs``, i.e. ``GwasColumn::ALL`` in
``results_repo/columns.rs`` minus the three partition columns, in declaration
order. ``PHYSICAL_SCHEMA`` transcribes it; :func:`check_physical_schema`
compares the transcription (names, order, types, nullability) to
``crates/empiroar-gwas/tests/golden/gwas_physical_schema.json``, which
a Rust test keeps equal to ``gwas_physical_schema()``.

One ``metadata/gwas_run__<run_id>.jsonl`` sidecar per trait type, as two GWAS
runs into one output root would leave. Each is the checked-in Rust-written
fixture ``python/empiroar/tests/fixtures/run_metadata/gwas/`` (written through
a real ``RunSession`` and checked against
``crates/empiroar/schemas/gwas_run_metadata.schema.json`` by its golden test)
with the run-specific fields replaced. Replay does not read the sidecar.
Cohort order is ``--cohorts`` or the sorted partition names. Firth rows
recompute the LRT width. The sidecar remains so the tree matches a GWAS
output root.
"""

from __future__ import annotations

import copy
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from meta_oracle import REPO_ROOT
from meta_oracle.fixture import CohortRow, Fixture

SCHEMA_GOLDEN = (
    REPO_ROOT / "crates/empiroar-gwas/tests/golden/gwas_physical_schema.json"
)
SIDECAR_TEMPLATE = (
    REPO_ROOT
    / "python/empiroar/tests/fixtures/run_metadata/gwas/metadata/gwas_run__fixture-completed.jsonl"
)

U32, F32, F64, STR, BOOL = (
    pa.uint32(),
    pa.float32(),
    pa.float64(),
    pa.string(),
    pa.bool_(),
)

PHYSICAL_SCHEMA = pa.schema(
    [
        pa.field("genetic_entity_id", STR, nullable=False),
        pa.field("position", U32, nullable=False),
        pa.field("effect_allele", STR),
        pa.field("other_allele", STR),
        pa.field("p_value", F64),
        pa.field("score_p_value", F64),
        pa.field("firth_p_value", F64),
        pa.field("spa_p_value", F64),
        pa.field("fe_p_value", F64),
        pa.field("chi_square", F64),
        pa.field("neg_log10_p_value", F64),
        pa.field("error_details", STR),
        pa.field("error_kind", STR),
        pa.field("score_beta", F32),
        pa.field("firth_beta", F32),
        pa.field("score_odds_ratio", F32),
        pa.field("firth_odds_ratio", F32),
        pa.field("contingency_odds_ratio", F32),
        pa.field("standard_error", F32),
        pa.field("regression_type", STR, nullable=False),
        pa.field("n_alt_cases", U32, nullable=False),
        pa.field("n_alt_controls", U32, nullable=False),
        pa.field("n_ref_cases", U32, nullable=False),
        pa.field("n_ref_controls", U32, nullable=False),
        pa.field("n_samples", U32, nullable=False),
        pa.field("n_cases", U32, nullable=False),
        pa.field("n_controls", U32, nullable=False),
        pa.field("n_alt_alleles", U32, nullable=False),
        pa.field("n_ref_alleles", U32, nullable=False),
        pa.field("aaf", F32),
        pa.field("aaf_cases", F32),
        pa.field("aaf_controls", F32),
        pa.field("min_cell_count", U32, nullable=False),
        pa.field("n_gt_missing", U32, nullable=False),
        pa.field("forced_firth", BOOL),
        pa.field("forced_firth_attempted", BOOL),
        pa.field("odds_ratio", F32),
        pa.field("beta", F32),
    ]
)
# pyarrow type -> the arrow-rs `DataType` display name the golden file records.
ARROW_RS_NAMES = {
    U32: "UInt32",
    F32: "Float32",
    F64: "Float64",
    STR: "Utf8",
    BOOL: "Boolean",
}


def check_physical_schema() -> None:
    """Raise if ``PHYSICAL_SCHEMA`` differs from the Rust-written golden file."""
    golden = json.loads(SCHEMA_GOLDEN.read_text())["fields"]
    ours = [
        {
            "name": f.name,
            "type": ARROW_RS_NAMES.get(f.type, str(f.type)),
            "nullable": f.nullable,
        }
        for f in PHYSICAL_SCHEMA
    ]
    if ours != golden:
        diff = [
            f"  {i}: ours {a}, Rust {b}"
            for i, (a, b) in enumerate(zip(ours, golden))
            if a != b
        ]
        if len(ours) != len(golden):
            diff.append(f"  ours has {len(ours)} fields, Rust {len(golden)}")
        raise RuntimeError(
            f"PHYSICAL_SCHEMA in {Path(__file__).name} differs from {SCHEMA_GOLDEN}:\n"
            + "\n".join(diff)
        )


def _record(variant_id: str, position: int, a1: str, a2: str, row: CohortRow) -> dict:
    beta = None if row.beta is None else float(row.beta)
    se = None if row.se is None else float(row.se)
    p = row.p_value
    stat = beta / se if beta is not None and se and p is not None else None
    binary = row.n_cases > 0
    score = row.regression_type == "ScoreTest"
    return {
        "genetic_entity_id": variant_id,
        "position": position,
        "effect_allele": a1,
        "other_allele": a2,
        "p_value": p,
        "score_p_value": p if score else None,
        "firth_p_value": None,
        "spa_p_value": None,
        "fe_p_value": None,
        "chi_square": None if stat is None else stat * stat,
        "neg_log10_p_value": -math.log10(p) if p else None,
        "error_details": row.error_kind,
        "error_kind": row.error_kind,
        "score_beta": beta if score else None,
        "firth_beta": None,
        "score_odds_ratio": math.exp(beta) if score and beta is not None else None,
        "firth_odds_ratio": None,
        "contingency_odds_ratio": None,
        "standard_error": se,
        "regression_type": row.regression_type,
        "n_alt_cases": row.n_alt_cases,
        "n_alt_controls": row.n_alt_controls,
        "n_ref_cases": row.n_ref_cases,
        "n_ref_controls": row.n_ref_controls,
        "n_samples": row.n_samples,
        "n_cases": row.n_cases,
        "n_controls": row.n_controls,
        "n_alt_alleles": row.n_alt_alleles,
        "n_ref_alleles": row.n_ref_alleles,
        "aaf": row.n_alt_alleles / (2 * row.n_samples),
        "aaf_cases": row.n_alt_cases / (2 * row.n_cases) if binary else None,
        "aaf_controls": row.n_alt_controls / (2 * row.n_controls) if binary else None,
        "min_cell_count": row.min_cell_count,
        "n_gt_missing": 0,
        "forced_firth": None,
        "forced_firth_attempted": None,
        "odds_ratio": math.exp(beta) if binary and beta is not None else None,
        "beta": beta,
    }


def leaf_dir(root: Path, cohort: str, phenotype: str, chrom: str) -> Path:
    """The directory one cohort's rows for one phenotype and chromosome go in."""
    return (
        root
        / f"sample_set_id={cohort}"
        / f"phenotype_id={phenotype}"
        / f"chrom={chrom}"
    )


@dataclass(frozen=True)
class RunSummary:
    """What a GWAS run's sidecar records about the tree it wrote."""

    trait: str
    cohorts: tuple[str, ...]
    phenotypes: tuple[str, ...]
    chromosomes: tuple[str, ...]
    total_rows: int
    n_variants: int
    n_files: int


def _sidecar(template: dict, run_id: str, root: Path, run: RunSummary) -> dict:
    doc = copy.deepcopy(template)
    doc.update(
        run_id=run_id,
        created_at="2026-10-16T00:00:00Z",
        output_root=str(root),
        tags=["meta-reference-oracle"],
    )
    spec = doc["analysis_specific"]
    for optional in ("error_summary", "covariate_preflight", "dropped_covariates"):
        spec.pop(optional, None)
    spec["variant_filtering"] = None
    spec["inputs"]["output_path"] = str(root)
    spec["parameters"].update(
        trait_type="binary" if run.trait == "binary" else "quantitative",
        chromosomes=list(run.chromosomes),
        partition_columns=["sample_set_id", "phenotype_id", "chrom"],
    )
    spec.update(
        sample_set_ids=list(run.cohorts),
        phenotype_ids_processed=list(run.phenotypes),
        effect_allele_orientation="alt",
        total_results_count=run.total_rows,
        variants_processed_count=run.n_variants,
        results_file_count=run.n_files,
    )
    sample_template = spec["sample_sets"][0]
    sample_sets = []
    for cohort in run.cohorts:
        entry = copy.deepcopy(sample_template)
        entry.update(
            sample_set_id=cohort,
            output_partition_root=str(root / f"sample_set_id={cohort}"),
            sample_set_source_path=f"/data/{cohort}.txt",
            loco_root_resolved_path=None,
            loco_used=False,
        )
        counts = entry["phenotype_sample_counts"][0]
        entry["phenotype_sample_counts"] = [
            {**counts, "phenotype_id": phenotype} for phenotype in run.phenotypes
        ]
        sample_sets.append(entry)
    spec["sample_sets"] = sample_sets
    return doc


def write_sidecar(root: Path, run_id: str, run: RunSummary) -> None:
    """Write ``metadata/gwas_run__<run_id>.jsonl`` under ``root``."""
    template = json.loads(SIDECAR_TEMPLATE.read_text())
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata / f"gwas_run__{run_id}.jsonl").write_text(
        json.dumps(_sidecar(template, run_id, root, run), sort_keys=True) + "\n"
    )


def write_tree(root: Path, fixture: Fixture) -> int:
    """Write the cohort files and sidecars under ``root``; returns the file count."""
    check_physical_schema()
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for v in fixture.variants:
        for row in v.rows:
            groups[(row.cohort, v.phenotype, v.chrom)].append(
                _record(v.variant_id, v.position, v.a1, v.a2, row)
            )
    for (cohort, phenotype, chrom), records in sorted(groups.items()):
        leaf = leaf_dir(root, cohort, phenotype, chrom)
        leaf.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(records, schema=PHYSICAL_SCHEMA)
        pq.write_table(table, leaf / "data.parquet", compression="zstd")
    for trait in sorted({v.trait for v in fixture.variants}):
        variants = [v for v in fixture.variants if v.trait == trait]
        run = RunSummary(
            trait=trait,
            cohorts=fixture.cohorts,
            phenotypes=tuple(sorted({v.phenotype for v in variants})),
            chromosomes=tuple(sorted({v.chrom for v in fixture.variants})),
            total_rows=sum(len(v.rows) for v in variants),
            n_variants=len({v.variant_id for v in fixture.variants}),
            n_files=len({(r.cohort, v.chrom) for v in variants for r in v.rows}),
        )
        write_sidecar(root, f"meta-oracle-{trait}", run)
    return len(groups)
