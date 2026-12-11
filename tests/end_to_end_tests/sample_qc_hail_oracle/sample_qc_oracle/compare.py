"""Field-by-field agreement between two sample-qc tables."""

from __future__ import annotations

import math
from typing import Any

#: Every `hl.sample_qc` field empiroar writes, in the output schema's order.
FIELDS = (
    "call_rate",
    "n_called",
    "n_not_called",
    "n_hom_ref",
    "n_het",
    "n_hom_var",
    "n_non_ref",
    "n_singleton",
    "n_snp",
    "n_insertion",
    "n_deletion",
    "n_transition",
    "n_transversion",
    "n_star",
    "r_ti_tv",
    "r_het_hom_var",
    "r_insertion_deletion",
)

#: Both sides divide the same two integers; the tolerance only absorbs a
#: difference in the order of the float operations.
REL_TOL = 1e-12

Rows = dict[str, dict[str, Any]]


def _same(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, float) or isinstance(right, float):
        if math.isnan(left) or math.isnan(right):
            return math.isnan(left) and math.isnan(right)
        return math.isclose(left, right, rel_tol=REL_TOL, abs_tol=0.0)
    return left == right


def disagreements(empiroar: Rows, hail: Rows, limit: int = 6) -> list[str]:
    """Human-readable differences, at most `limit` of them; empty when the tables agree."""
    problems: list[str] = []
    only_empiroar = sorted(set(empiroar) - set(hail))
    only_hail = sorted(set(hail) - set(empiroar))
    if only_empiroar:
        problems.append(f"samples only in empiroar: {only_empiroar[:5]}")
    if only_hail:
        problems.append(f"samples only in hail: {only_hail[:5]}")
    for sample in sorted(set(empiroar) & set(hail)):
        for name in FIELDS:
            ours, theirs = empiroar[sample][name], hail[sample][name]
            if not _same(ours, theirs):
                problems.append(f"{sample}.{name}: empiroar={ours!r} hail={theirs!r}")
                if len(problems) >= limit:
                    return problems
    return problems
