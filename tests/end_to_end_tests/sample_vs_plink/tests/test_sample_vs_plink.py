"""Validate `empiroar experimental sample` against PLINK 2.0 --thin/--thin-count.

The two tools use different RNGs, so they do *not* pick the same variants; the
expected overlap of two independent uniform draws is only the chance rate. This
suite therefore validates *distributional* equivalence, which is the property
that actually matters for downstream genetics:

  1. count mode keeps exactly N (both tools);
  2. per-chromosome counts are proportional to panel size (chi-square GOF) for
     both tools -- no contig bias;
  3. the kept-variant MAF spectrum is statistically indistinguishable from the
     full panel (two-sample KS) for both tools -- no allele-frequency bias, the
     genetics-critical property;
  4. empiroar's kept MAF spectrum is indistinguishable from PLINK's;
  5. the empiroar/PLINK overlap sits at the hypergeometric chance level -- proof
     both draws are uniform and genuinely independent, not one a biased subset of
     the other;
  6. fraction mode keeps ~p of the panel for both tools.

Everything is deterministic (fixture seed, PLINK --seed, empiroar --seed all
fixed), so a passing seed stays passing -- there is no run-to-run flakiness.
The suite skips (not fails) when PLINK 2.0 or the empiroar CLI is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sample_vs_plink import fixture as F
from sample_vs_plink import oracle as O
from sample_vs_plink import stats as S

COUNT = 2000
FRACTION = 0.25
SEED = 7
# Goodness-of-fit acceptance threshold for the true-null checks. A biased
# sampler drives these p-values to ~0; 0.01 leaves comfortable margin while
# still catching gross bias. Results are deterministic for the fixed seeds.
ALPHA = 0.01


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    try:
        plink2 = O.find_plink2()
        empiroar = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    work = tmp_path_factory.mktemp("sample_vs_plink")
    fx = F.write_fixture(work / "fixture")
    roar = work / "panel.roar"
    O.convert_plink_to_roar(empiroar, fx.prefix, roar)

    return {
        "plink2": plink2,
        "empiroar": empiroar,
        "work": work,
        "roar": roar,
        "fx": fx,
        "panel": set(fx.variant_ids),
        "plink_count": O.plink_thin_count(plink2, fx.prefix, work, count=COUNT, seed=SEED),
        "emp_count": O.empiroar_sample_count(empiroar, roar, work, count=COUNT, seed=SEED),
    }


def test_count_mode_exact_counts(run: dict[str, object]) -> None:
    """Both tools retain exactly N and only real panel variants."""
    panel: set[str] = run["panel"]  # type: ignore[assignment]
    plink_ids: set[str] = run["plink_count"]  # type: ignore[assignment]
    emp_ids: set[str] = run["emp_count"]  # type: ignore[assignment]

    assert len(plink_ids) == COUNT, "PLINK --thin-count must keep exactly N"
    assert len(emp_ids) == COUNT, "empiroar --count must keep exactly N"
    assert plink_ids <= panel and emp_ids <= panel, "kept ids must be panel variants"


@pytest.mark.parametrize("method", ["plink", "empiroar"])
def test_count_mode_per_chrom_proportional(run: dict[str, object], method: str) -> None:
    """Per-chromosome counts are proportional to panel size (no contig bias)."""
    fx: F.Fixture = run["fx"]  # type: ignore[assignment]
    ids: set[str] = run["plink_count" if method == "plink" else "emp_count"]  # type: ignore[assignment]
    chi = S.chrom_proportionality(ids, fx.chrom_sizes, fx.chrom_of)
    assert chi.pvalue > ALPHA, (
        f"[{method}] per-chrom counts not proportional to panel "
        f"(chi2={chi.chi2:.2f}, p={chi.pvalue:.4f}); observed={chi.observed} "
        f"expected={ {k: round(v, 1) for k, v in chi.expected.items()} }"
    )


@pytest.mark.parametrize("method", ["plink", "empiroar"])
def test_count_mode_maf_unbiased(run: dict[str, object], method: str) -> None:
    """Kept-variant MAF spectrum matches the full panel (no allele-freq bias)."""
    fx: F.Fixture = run["fx"]  # type: ignore[assignment]
    ids: set[str] = run["plink_count" if method == "plink" else "emp_count"]  # type: ignore[assignment]
    ks = S.maf_ks(ids, fx.maf_of)
    assert ks.pvalue > ALPHA, (
        f"[{method}] kept-MAF distribution differs from panel "
        f"(KS D={ks.statistic:.4f}, p={ks.pvalue:.4f})"
    )


def test_count_mode_empiroar_maf_matches_plink(run: dict[str, object]) -> None:
    """empiroar's kept-MAF spectrum is indistinguishable from PLINK's."""
    fx: F.Fixture = run["fx"]  # type: ignore[assignment]
    plink_ids: set[str] = run["plink_count"]  # type: ignore[assignment]
    emp_ids: set[str] = run["emp_count"]  # type: ignore[assignment]
    ks = S.maf_ks(emp_ids, fx.maf_of, reference=plink_ids)
    assert ks.pvalue > ALPHA, (
        f"empiroar vs PLINK kept-MAF distributions differ "
        f"(KS D={ks.statistic:.4f}, p={ks.pvalue:.4f})"
    )


def test_count_mode_overlap_is_chance_level(run: dict[str, object]) -> None:
    """The overlap sits at the hypergeometric chance level for independent draws."""
    panel: set[str] = run["panel"]  # type: ignore[assignment]
    plink_ids: set[str] = run["plink_count"]  # type: ignore[assignment]
    emp_ids: set[str] = run["emp_count"]  # type: ignore[assignment]
    ov = S.overlap_vs_chance(plink_ids, emp_ids, len(panel))
    # Not identical (different RNGs) and not disjoint (both uniform over the panel).
    assert 0 < ov.observed < COUNT, f"degenerate overlap {ov.observed}"
    assert abs(ov.zscore) <= 4.0, (
        f"overlap {ov.observed} is {ov.zscore:+.2f} sd from the independent-draw "
        f"mean {ov.expected:.1f}; the draws are not independent-uniform"
    )


def test_count_mode_reproducible(run: dict[str, object]) -> None:
    """Re-running each tool with the same seed reproduces the same set."""
    plink2: str = run["plink2"]  # type: ignore[assignment]
    empiroar: str = run["empiroar"]  # type: ignore[assignment]
    work: Path = run["work"]  # type: ignore[assignment]
    fx: F.Fixture = run["fx"]  # type: ignore[assignment]
    roar: Path = run["roar"]  # type: ignore[assignment]

    plink_again = O.plink_thin_count(plink2, fx.prefix, work, count=COUNT, seed=SEED)
    emp_again = O.empiroar_sample_count(empiroar, roar, work, count=COUNT, seed=SEED)
    assert plink_again == run["plink_count"], "PLINK not reproducible for fixed seed"
    assert emp_again == run["emp_count"], "empiroar not reproducible for fixed seed"


def test_fraction_mode_rate_and_shape(run: dict[str, object]) -> None:
    """Fraction mode keeps ~p of the panel with an unbiased chrom/MAF profile."""
    plink2: str = run["plink2"]  # type: ignore[assignment]
    empiroar: str = run["empiroar"]  # type: ignore[assignment]
    work: Path = run["work"]  # type: ignore[assignment]
    fx: F.Fixture = run["fx"]  # type: ignore[assignment]
    roar: Path = run["roar"]  # type: ignore[assignment]
    panel: set[str] = run["panel"]  # type: ignore[assignment]

    plink_ids = O.plink_thin_fraction(plink2, fx.prefix, work, prob=FRACTION, seed=SEED)
    emp_ids = O.empiroar_sample_fraction(empiroar, roar, work, prob=FRACTION, seed=SEED)

    for method, ids in (("plink", plink_ids), ("empiroar", emp_ids)):
        rate = len(ids) / len(panel)
        assert abs(rate - FRACTION) < 0.02, (
            f"[{method}] keep rate {rate:.4f} far from p={FRACTION}"
        )
        chi = S.chrom_proportionality(ids, fx.chrom_sizes, fx.chrom_of)
        assert chi.pvalue > ALPHA, f"[{method}] fraction-mode chrom bias p={chi.pvalue:.4f}"
        ks = S.maf_ks(ids, fx.maf_of)
        assert ks.pvalue > ALPHA, f"[{method}] fraction-mode MAF bias p={ks.pvalue:.4f}"
