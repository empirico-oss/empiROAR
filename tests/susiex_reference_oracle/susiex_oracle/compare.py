"""Gates between one region's port output and the reference's.

Tolerances follow from how the reference prints: C++ stream defaults, six
significant digits. Probabilities live in [0, 1], where six significant
digits bound the absolute print error by 5e-7, so they gate at an absolute
1e-5. Log Bayes factors are unbounded and gate at 1e-5 relative to
max(1, |value|). Discrete outcomes (status, L, iteration count, credible-set
count and membership, lead variant) gate exactly.
"""

from __future__ import annotations

from collections import defaultdict

from empiroar_oracle.tools import CheckResult, failed, ok

from susiex_oracle.port import PortRun
from susiex_oracle.reference import ReferenceResult

PROB_TOL = 1e-5
LBF_REL_TOL = 1e-5


def _worst(pairs: list[tuple[str, float, float]], relative: bool) -> tuple[float, str]:
    worst, where = 0.0, ""
    for label, port, ref in pairs:
        scale = max(1.0, abs(ref)) if relative else 1.0
        err = abs(port - ref) / scale
        if err > worst:
            worst, where = err, f"{label}: port {port!r} vs reference {ref!r}"
    return worst, where


def _gate(
    name: str, pairs: list[tuple[str, float, float]], tol: float, relative: bool = False
) -> CheckResult:
    worst, where = _worst(pairs, relative)
    if worst > tol:
        return failed(name, f"max error {worst:.3g} > {tol:g} at {where}")
    result = ok(name)
    result.detail = f"{len(pairs)} values, max error {worst:.2g}"
    return result


def compare_region(
    label: str,
    region_id: str,
    port: PortRun,
    ref: ReferenceResult,
    sample_sets: list[str],
) -> list[CheckResult]:
    checks: list[CheckResult] = []
    report = port.regions[region_id]
    name = f"{label} {region_id}"

    port_converged = report["status"] == "converged"
    ref_converged = ref.status != "FAIL"
    if port_converged != ref_converged:
        return [
            failed(
                f"{name} status",
                f"port {report['status']}, reference {ref.status}",
            )
        ]
    checks.append(ok(f"{name} status ({report['status']} / {ref.status})"))

    for field, port_value, ref_value in (
        ("L of the final fit", report["n_sig"], ref.n_sig),
        ("iterations of the final fit", report["iterations"], ref.iterations),
        ("credible sets", report["n_credible_sets"], len(ref.credible_sets)),
    ):
        if port_value != ref_value:
            checks.append(
                failed(f"{name} {field}", f"port {port_value}, reference {ref_value}")
            )
        else:
            checks.append(ok(f"{name} {field} = {ref_value}"))
    if not port_converged:
        return checks

    in_region = lambda rows: [r for r in rows if r["region_id"] == region_id]  # noqa: E731
    sets = {r["cs_id"]: r for r in in_region(port.table("credible_sets"))}
    members: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in in_region(port.table("cs_variants")):
        members[r["cs_id"]][r["variant_id"]] = r
    posthoc = {
        cs_id: dict(zip(r["sample_set_ids"], r["posthoc_prob"]))
        for cs_id, r in sets.items()
    }
    lbf: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for r in in_region(port.table("variant_ancestry_lbf")):
        lbf[(r["cs_id"], r["variant_id"])][r["sample_set_id"]] = r

    membership_ok = True
    purity, max_pip, cs_pip, overall, post = [], [], [], [], []
    for cs in ref.credible_sets:
        mine = sets.get(cs.cs_id)
        if mine is None:
            checks.append(failed(f"{name} CS{cs.cs_id}", "missing from the port"))
            membership_ok = False
            continue
        if set(members[cs.cs_id]) != set(cs.members):
            only_port = sorted(set(members[cs.cs_id]) - set(cs.members))
            only_ref = sorted(set(cs.members) - set(members[cs.cs_id]))
            checks.append(
                failed(
                    f"{name} CS{cs.cs_id} membership",
                    f"port-only {only_port[:5]}, reference-only {only_ref[:5]}",
                )
            )
            membership_ok = False
            continue
        if (
            mine["cs_length"] != cs.length
            or mine["max_pip_variant_id"] != cs.max_pip_snp
        ):
            checks.append(
                failed(
                    f"{name} CS{cs.cs_id} lead",
                    f"port {mine['cs_length']} variants led by {mine['max_pip_variant_id']}, "
                    f"reference {cs.length} led by {cs.max_pip_snp}",
                )
            )
            membership_ok = False
        tag = f"CS{cs.cs_id}"
        purity.append((tag, mine["purity"], cs.purity))
        max_pip.append((tag, mine["max_pip"], cs.max_pip))
        for vid, (ref_cs_pip, ref_overall) in cs.members.items():
            cs_pip.append(
                (f"{tag} {vid}", members[cs.cs_id][vid]["cs_pip"], ref_cs_pip)
            )
            overall.append(
                (f"{tag} {vid}", members[cs.cs_id][vid]["overall_pip"], ref_overall)
            )
        if cs.posthoc is not None:
            for k, sample_set in enumerate(sample_sets):
                value = posthoc[cs.cs_id].get(sample_set)
                if value is None:
                    checks.append(
                        failed(f"{name} {tag} post-hoc", f"no value for {sample_set}")
                    )
                    membership_ok = False
                    continue
                post.append((f"{tag} {sample_set}", value, cs.posthoc[k]))
    if membership_ok and ref.credible_sets:
        checks.append(ok(f"{name} credible-set membership and leads"))

    alpha, log_bf = [], []
    port_variants = {vid for (_, vid) in lbf}
    if ref.credible_sets and port_variants != set(ref.snp):
        checks.append(
            failed(
                f"{name} .snp variants",
                f"port {len(port_variants)} variants, reference {len(ref.snp)}; "
                f"port-only {sorted(port_variants - set(ref.snp))[:5]}, "
                f"reference-only {sorted(set(ref.snp) - port_variants)[:5]}",
            )
        )
    for vid, entries in ref.snp.items():
        for c, (ref_alpha, ref_lbf) in enumerate(entries, start=1):
            by_set = lbf.get((c, vid))
            if not by_set:
                continue
            first = by_set[sample_sets[0]]
            alpha.append((f"CS{c} {vid}", first["cs_pip"], ref_alpha))
            for k, sample_set in enumerate(sample_sets):
                log_bf.append(
                    (
                        f"CS{c} {vid} {sample_set}",
                        by_set[sample_set]["log_bf"],
                        ref_lbf[k],
                    )
                )

    for title, pairs in (
        ("purity", purity),
        ("max PIP", max_pip),
        ("CS_PIP", cs_pip),
        ("overall PIP", overall),
        ("post-hoc probability", post),
        ("per-effect PIP (.snp)", alpha),
    ):
        if pairs:
            checks.append(_gate(f"{name} {title}", pairs, PROB_TOL))
    if log_bf:
        checks.append(
            _gate(f"{name} log Bayes factor", log_bf, LBF_REL_TOL, relative=True)
        )
    return checks
