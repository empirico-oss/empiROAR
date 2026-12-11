"""The cohorts and fine-mapping configurations the oracle runs.

A cohort is simulated, converted and GWAS'd once; each case then fine-maps
one of its traits with one parameter set. Every case states a precondition
on the port's sidecar, so a case that stopped exercising what it is named
for (no MAF-filtered variant, no non-converged region) fails instead of
passing vacuously.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from susiex_oracle.cohort import CohortSpec, Locus, Population

EUR = Population("EUR", 1500, switch_rate=0.02)
AFR = Population("AFR", 1000, switch_rate=0.08)
EAS = Population("EAS", 800, switch_rate=0.03)

COHORTS: dict[str, CohortSpec] = {
    "k2": CohortSpec(
        populations=(EUR, AFR),
        loci=(
            Locus(1_000_000, 300, causal=(60, 190)),
            Locus(2_000_000, 150),
            Locus(3_000_000, 200, causal=(100,)),
        ),
        seed=20261116,
        effect_sd=0.2,
        tags_per_causal=3,
    ),
    "k3": CohortSpec(
        populations=(EUR, AFR, EAS),
        loci=(
            Locus(1_000_000, 250, causal=(40, 120, 200)),
            Locus(2_000_000, 200, causal=(90,)),
        ),
        seed=20261117,
        effect_sd=0.2,
        tags_per_causal=3,
    ),
    # More independent signals than mult-step's first L = 5 fit can hold, so
    # it takes the refit-at-L = 10 branch.
    "dense": CohortSpec(
        populations=(EUR, AFR),
        loci=(Locus(1_000_000, 420, causal=tuple(range(20, 420, 40))),),
        seed=20261119,
        effect_sd=0.4,
    ),
    # Small regions, so the exports can be checked into the Rust crate.
    "fixture": CohortSpec(
        populations=(EUR, AFR, EAS),
        loci=(
            Locus(1_000_000, 60, causal=(12, 45)),
            Locus(2_000_000, 60, causal=(30,)),
            Locus(3_000_000, 40),
        ),
        seed=1,
        effect_sd=0.15,
        tags_per_causal=3,
        tag_noise=0.01,
    ),
}


@dataclass(frozen=True)
class Params:
    """The tuning parameters, rendered for both implementations."""

    n_sig: int = 5
    mult_step: bool = False
    maf: float = 0.005
    level: float = 0.95
    min_purity: float = 0.5
    pval_thresh: float = 1e-5
    max_iter: int = 100
    tol: float = 1e-4

    def port_flags(self) -> list[str]:
        flags = [
            "--n-sig", str(self.n_sig),
            "--maf", repr(self.maf),
            "--level", repr(self.level),
            "--min-purity", repr(self.min_purity),
            "--pval-thresh", repr(self.pval_thresh),
            "--max-iter", str(self.max_iter),
            "--tol", repr(self.tol),
        ]  # fmt: skip
        if self.mult_step:
            flags.append("--mult-step")
        return flags

    def reference_flags(self) -> dict[str, str]:
        return {
            "--n_sig": str(self.n_sig),
            "--mult-step": "True" if self.mult_step else "False",
            "--maf": repr(self.maf),
            "--level": repr(self.level),
            "--min_purity": repr(self.min_purity),
            "--pval_thresh": repr(self.pval_thresh),
            "--max_iter": str(self.max_iter),
            "--tol": repr(self.tol),
        }


def _any_region(predicate: Callable[[dict], bool]) -> Callable[[dict], bool]:
    return lambda regions: any(predicate(r) for r in regions.values())


def _some_variant_missing(region: dict) -> bool:
    return any(a["n_present"] < region["n_variants"] for a in region["ancestries"])


def _some_maf_filtered(region: dict) -> bool:
    return any(a["n_maf_filtered"] > 0 for a in region["ancestries"])


def _found_credible_set(region: dict) -> bool:
    return region["n_credible_sets"] > 0


def _refit_above_five(region: dict) -> bool:
    return (region["n_sig"] or 0) > 5


def _not_converged(region: dict) -> bool:
    return region["status"] != "converged"


@dataclass(frozen=True)
class Case:
    name: str
    cohort: str
    phenotype: str
    params: Params = field(default_factory=Params)
    requires: tuple[tuple[str, Callable[[dict], bool]], ...] = ()
    """(description, predicate over the region reports) pairs."""
    check_ld: bool = False
    """Also compare each exported panel LD with `plink2 --r-unphased`."""
    fixture: bool = False
    """Export its regions and reference outputs under `--save-fixtures`."""


CASES: tuple[Case, ...] = (
    Case(
        "k2-quant",
        "k2",
        "quant",
        requires=(
            ("a credible set is found", _any_region(_found_credible_set)),
            (
                "a variant is missing from one ancestry",
                _any_region(_some_variant_missing),
            ),
        ),
        check_ld=True,
    ),
    Case(
        "k2-binary",
        "k2",
        "binary",
        requires=(("a credible set is found", _any_region(_found_credible_set)),),
    ),
    Case(
        "k2-quant-iteration-cap",
        "k2",
        "quant",
        Params(max_iter=2, tol=1e-8),
        requires=(("a region does not converge", _any_region(_not_converged)),),
    ),
    Case(
        "k3-quant-mult-step",
        "k3",
        "quant",
        Params(mult_step=True),
        requires=(("a credible set is found", _any_region(_found_credible_set)),),
        check_ld=True,
    ),
    Case(
        "k3-quant-fixed-L10",
        "k3",
        "quant",
        Params(n_sig=10),
        requires=(("a credible set is found", _any_region(_found_credible_set)),),
    ),
    Case(
        "k3-binary-maf-filter",
        "k3",
        "binary",
        Params(maf=0.1),
        requires=(("a variant is MAF-filtered", _any_region(_some_maf_filtered)),),
    ),
    Case(
        "dense-quant-mult-step",
        "dense",
        "quant",
        Params(mult_step=True),
        requires=(("mult-step settles on L > 5", _any_region(_refit_above_five)),),
    ),
    Case(
        "fixture-k3-quant",
        "fixture",
        "quant",
        requires=(("a credible set is found", _any_region(_found_credible_set)),),
        fixture=True,
    ),
    Case(
        "fixture-k3-binary-mult-step",
        "fixture",
        "binary",
        Params(mult_step=True, maf=0.05),
        requires=(("a credible set is found", _any_region(_found_credible_set)),),
        fixture=True,
    ),
    Case(
        "fixture-k3-quant-iteration-cap",
        "fixture",
        "quant",
        Params(max_iter=3, tol=1e-8),
        requires=(("a region does not converge", _any_region(_not_converged)),),
        fixture=True,
    ),
)
