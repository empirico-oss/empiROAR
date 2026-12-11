"""Markdown summary of a run: one row per case and tier, then per-column detail."""

from __future__ import annotations

from collections.abc import Sequence

from meta_oracle.tier1 import Tier1Result
from meta_oracle.tier2 import DIVERGENCES, Tier2Result


def table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def summary(
    tier1: Sequence[Tier1Result],
    tier2: dict[str, Tier2Result | str],
) -> str:
    rows: list[list[object]] = []
    for r in tier1:
        checks = sum(c.rows for c in r.columns.values())
        passed = sum(c.passed for c in r.columns.values())
        floored = sum(c.floored for c in r.columns.values())
        max_ulps = max(
            r.columns[c].max_ulps for c in ("meta_beta", "meta_se", "meta_z")
        )
        max_rel = max(
            r.columns[c].max_rel for c in ("meta_p_value", "meta_q", "meta_i2")
        )
        max_ratio = max(c.max_ratio for c in r.columns.values())
        rows.append(
            [
                r.case.name,
                r.case.method,
                "1 (50-digit)",
                f"{r.written}/{r.expected}",
                f"{passed}/{checks} within bound; {r.exact_fields} exact",
                max_ulps,
                f"{max_rel:.2e}",
                f"{max_ratio:.3f}",
                f"{floored} at P_FLOOR",
                status(r.ok),
            ]
        )
        t2 = tier2.get(r.case.name)
        if isinstance(t2, Tier2Result):
            fields = sum(f.rows for f in t2.fields.values())
            exact = sum(f.exact for f in t2.fields.values())
            div = (
                ", ".join(f"{n} {name}" for name, n in t2.divergences().items() if n)
                or "none"
            )
            rows.append(
                [
                    r.case.name,
                    r.case.method,
                    "2 (PLINK 1.9)",
                    f"{t2.compared} (+{t2.absent_below_gate} absent < min)",
                    f"{exact}/{fields} print-exact",
                    "-",
                    "-",
                    "-",
                    div,
                    status(t2.ok),
                ]
            )
        else:
            rows.append(
                [
                    r.case.name,
                    r.case.method,
                    "2 (PLINK 1.9)",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    f"SKIP ({t2})",
                ]
            )
    return table(
        [
            "case",
            "method",
            "tier",
            "rows compared",
            "checks",
            "max f32 ulp (beta/se/z)",
            "max rel err (p/q/i2)",
            "max err/bound",
            "divergences",
            "status",
        ],
        rows,
    )


def tier1_detail(results: Sequence[Tier1Result]) -> str:
    rows = [
        [
            r.case.name,
            name,
            f"{c.passed}/{c.rows}",
            c.floored,
            c.max_ulps,
            f"{c.max_rel:.2e}",
            f"{c.max_ratio:.3f}",
        ]
        for r in results
        for name, c in r.columns.items()
    ]
    return table(
        [
            "case",
            "column",
            "within bound",
            "at P_FLOOR",
            "max f32 ulp",
            "max rel err",
            "max err/bound",
        ],
        rows,
    )


def tier2_detail(results: dict[str, Tier2Result | str]) -> str:
    rows = [
        [name, field, f"{f.exact}/{f.rows}", *(f.divergences[d] for d in DIVERGENCES)]
        for name, r in results.items()
        if isinstance(r, Tier2Result)
        for field, f in r.fields.items()
    ]
    return table(["case", "field", "print-exact", *DIVERGENCES], rows)
