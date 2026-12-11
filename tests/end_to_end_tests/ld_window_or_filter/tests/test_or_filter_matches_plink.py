"""Validate empiroar `ld` OR-combined r2/D' filtering against a PLINK oracle.

Strategy (orthogonal, like-for-like method):
  1. Build a small missing-free biallelic PLINK dataset whose window spans the
     r2/D' plane (including a rare-variant nested pair with low r2 but D'=1).
  2. Build a composite (r2, D') reference for every in-window pair:
       - r²  from PLINK 2.0 ``--r2-unphased`` (external, orthogonal; the composite
         estimator that matches empiroar's kernel).
       - D'  from an independent NumPy composite (Weir) reproduction, because PLINK
         has no composite D' output (D/D' are "phased only", a different statistic).
  3. Convert the same PLINK dataset to roar and run `empiroar ld` under three
     threshold configs.
  4. Assert the emitted pair set equals the OR predicate applied to the composite
     reference metrics, with each gate independent and optional: emit iff any active
     gate passes — (r2 >= window_r2) when window_r2 is set OR (|D'| >= window_dprime)
     when window_dprime is set. A "dprime_only" config passes window_r2=None so the
     r² gate is disabled (no fragile --r2 1.0 sentinel).
  5. Additionally assert empiroar's per-pair r²/D' agree numerically with the
     compatible references (r² vs --r2-unphased, D' vs composite reproduction).

Skips (rather than fails) when the PLINK 2.0 binary or the empiroar CLI is not
available, so the suite stays runnable on machines without both tools.

Note: PLINK 1.9 ``--r2 dprime`` is not the oracle. That is the *phased/EM*
estimator, a different statistic from empiroar's composite LD, so it diverges by
up to ~0.1 in r² and ~0.8 in D'. This suite uses the composite references, which match empiroar to ~1e-6 (r²) / exactly (D').
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ld_window_or_filter import fixture as F
from ld_window_or_filter import oracle as O

WINDOW_KB = 1000
WINDOW_VARIANTS = 100
# Composite r2/D' agree between the compatible references and empiroar to ~1e-6
# on missing-free data. Guard against any pair sitting within this band of a
# threshold, which would make pair-set membership fragile to that drift.
BOUNDARY_EPS = 1e-3

# empiroar-vs-reference numeric agreement tolerance. r² vs PLINK 2.0
# --r2-unphased is ~1e-6 (independent FP paths); D' vs the NumPy composite
# reproduction is exact up to FP noise.
R2_MATCH_TOL = 1e-4
DPRIME_MATCH_TOL = 1e-6

# (label, window_r2, window_dprime). window_r2=None disables the r² gate so
# the D' gate alone decides emission (independent modes, no r²=1.0 sentinel).
CONFIGS = [
    ("r2_only", 0.2, None),
    ("r2_OR_dprime", 0.2, 0.5),
    ("dprime_only", None, 0.5),
]


@pytest.fixture(scope="module")
def oracle_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Build the fixture, build the composite reference, convert to roar."""
    try:
        plink2_bin = O.find_plink2()
        empiroar_bin = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    work = tmp_path_factory.mktemp("ld_or")
    fx = F.write_plink_fixture(work / "plink")
    oracle_pairs = O.build_oracle_pairs(
        plink2_bin,
        fx.prefix,
        work,
        fx.genotype_matrix,
        fx.variant_ids,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
    )
    roar = work / "data.roar"
    O.convert_plink_to_roar(empiroar_bin, fx.prefix, roar)
    return {
        "empiroar_bin": empiroar_bin,
        "work": work,
        "roar": roar,
        "oracle_pairs": oracle_pairs,
    }


def test_plink_window_spans_r2_dprime_plane(oracle_run: dict[str, object]) -> None:
    """Sanity: the fixture actually exercises the OR logic (low-r2/high-D')."""
    oracle_pairs: list[O.OraclePair] = oracle_run["oracle_pairs"]  # type: ignore[assignment]
    assert len(oracle_pairs) >= 10, "expected a non-trivial window"
    # At least one pair with low r2 but high |D'| (the rescue case) must exist.
    rescue = [p for p in oracle_pairs if p.r2 < 0.2 and abs(p.dprime) >= 0.5]
    assert rescue, "fixture must contain a low-r2/high-D' pair to exercise OR filtering"


def test_empiroar_metrics_match_composite_references(
    oracle_run: dict[str, object],
) -> None:
    """empiroar's per-pair r²/D' agree with the compatible composite references.

    This is the numeric backbone: it proves we are comparing like-for-like
    statistics (composite vs composite), not the phased/EM ones.
    """
    empiroar_bin: str = oracle_run["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = oracle_run["roar"]  # type: ignore[assignment]
    work: Path = oracle_run["work"]  # type: ignore[assignment]
    oracle_pairs: list[O.OraclePair] = oracle_run["oracle_pairs"]  # type: ignore[assignment]

    out_parquet = work / "empiroar_metrics.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out_parquet,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_r2=0.0,  # emit every in-window pair so all references are covered
        window_dprime=None,
        metrics="r2,dprime",
    )
    emitted = O.load_empiroar_metrics(out_parquet)
    ref = {p.key: (p.r2, abs(p.dprime)) for p in oracle_pairs}

    max_dr2 = 0.0
    max_ddp = 0.0
    for key, (ref_r2, ref_dp) in ref.items():
        assert key in emitted, f"empiroar did not emit reference pair {key}"
        emp_r2, emp_dp = emitted[key]
        max_dr2 = max(max_dr2, abs(emp_r2 - ref_r2))
        max_ddp = max(max_ddp, abs(abs(emp_dp) - ref_dp))

    assert max_dr2 < R2_MATCH_TOL, (
        f"empiroar r² vs PLINK2 --r2-unphased drifted by {max_dr2:.3e} "
        f"(tol {R2_MATCH_TOL:.0e}); not the same estimator?"
    )
    assert max_ddp < DPRIME_MATCH_TOL, (
        f"empiroar D' vs composite reproduction drifted by {max_ddp:.3e} "
        f"(tol {DPRIME_MATCH_TOL:.0e})"
    )


@pytest.mark.parametrize(("label", "window_r2", "window_dprime"), CONFIGS)
def test_no_pair_sits_on_a_threshold_boundary(
    oracle_run: dict[str, object],
    label: str,
    window_r2: float | None,
    window_dprime: float | None,
) -> None:
    """Guard the exactness comparison against sub-tolerance metric drift."""
    oracle_pairs: list[O.OraclePair] = oracle_run["oracle_pairs"]  # type: ignore[assignment]
    for p in oracle_pairs:
        if window_r2 is not None:
            assert abs(p.r2 - window_r2) > BOUNDARY_EPS, (
                f"[{label}] pair {p.key} r2={p.r2} within {BOUNDARY_EPS} of "
                f"window_r2={window_r2}; adjust the fixture or threshold to keep "
                "the set comparison robust"
            )
        if window_dprime is not None:
            assert abs(abs(p.dprime) - window_dprime) > BOUNDARY_EPS, (
                f"[{label}] pair {p.key} |D'|={abs(p.dprime)} within {BOUNDARY_EPS} of "
                f"window_dprime={window_dprime}"
            )


@pytest.mark.parametrize(("label", "window_r2", "window_dprime"), CONFIGS)
def test_emitted_pairs_match_plink_or_predicate(
    oracle_run: dict[str, object],
    label: str,
    window_r2: float | None,
    window_dprime: float | None,
) -> None:
    """empiroar's emitted pair set equals the OR predicate over composite metrics."""
    empiroar_bin: str = oracle_run["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = oracle_run["roar"]  # type: ignore[assignment]
    work: Path = oracle_run["work"]  # type: ignore[assignment]
    oracle_pairs: list[O.OraclePair] = oracle_run["oracle_pairs"]  # type: ignore[assignment]

    out_parquet = work / f"empiroar_{label}.parquet"
    emitted = set(
        O.run_empiroar_ld(
            empiroar_bin,
            roar,
            out_parquet,
            window_kb=WINDOW_KB,
            window_variants=WINDOW_VARIANTS,
            window_r2=window_r2,
            window_dprime=window_dprime,
            metrics="r2,dprime",
        )
    )
    expected = O.expected_pairs(
        oracle_pairs, window_r2=window_r2, window_dprime=window_dprime
    )

    missing = expected - emitted
    extra = emitted - expected
    assert not missing and not extra, (
        f"[{label}] pair-set mismatch vs composite oracle: "
        f"missing_from_empiroar={sorted(missing)} extra_in_empiroar={sorted(extra)}"
    )


def test_or_gate_is_a_strict_superset_of_r2_only(oracle_run: dict[str, object]) -> None:
    """The OR config emits every r2-only pair plus the D'-rescued ones."""
    empiroar_bin: str = oracle_run["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = oracle_run["roar"]  # type: ignore[assignment]
    work: Path = oracle_run["work"]  # type: ignore[assignment]

    r2_only = set(
        O.run_empiroar_ld(
            empiroar_bin,
            roar,
            work / "superset_r2_only.parquet",
            window_kb=WINDOW_KB,
            window_variants=WINDOW_VARIANTS,
            window_r2=0.2,
            window_dprime=None,
            metrics="r2,dprime",
        )
    )
    r2_or_dprime = set(
        O.run_empiroar_ld(
            empiroar_bin,
            roar,
            work / "superset_r2_or_dprime.parquet",
            window_kb=WINDOW_KB,
            window_variants=WINDOW_VARIANTS,
            window_r2=0.2,
            window_dprime=0.5,
            metrics="r2,dprime",
        )
    )
    assert r2_only < r2_or_dprime, "OR gate must strictly add the D'-rescued pairs"
