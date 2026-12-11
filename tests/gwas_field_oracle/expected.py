"""Checked-in expected file for the PLINK field oracle.

The scipy underflow table is a pin, not a PLINK row. PLINK sections are written
only from a completed PLINK run.
"""

from __future__ import annotations

import json
from pathlib import Path

from gwas_field_oracle.cohort import MIN_QT_SAMPLES, N_SAMPLES, Cohort, Site

# origin/main:crates/empiroar-regression/src/fisher_exact.rs:406-418
SCIPY_UNDERFLOW = {
    "role": "underflow_fisher",
    "source": "scipy.stats.hypergeom.logpmf",
    "n_alt_cases": 500,
    "n_alt_controls": 19_500,
    "n_ref_cases": 0,
    "n_ref_controls": 400_000,
    "neg_log10_p": 663.7123498248532,
    "note": (
        "Not a genotype row. The 64-sample site routes to Fisher because its "
        "case/control table has a zero cell; this table is the log-space pin."
    ),
}


def _called_counts(
    site: Site, phenotype: tuple[int | None, ...] | tuple[float | None, ...]
) -> dict[str, int]:
    called = 0
    missing = 0
    for dosage, value in zip(site.dosages, phenotype, strict=True):
        if value is None:
            continue
        if dosage is None:
            missing += 1
        else:
            called += 1
    return {"called": called, "genotype_missing": missing}


def _number(text: str | None) -> float | None:
    if text is None or text in {"NA", "nan", ""}:
        return None
    return float(text)


def _glm_effect(row: dict[str, str] | None) -> dict[str, float | str | None] | None:
    """BETA, SE, and the test statistic on PLINK's A1.

    Logistic rows also carry Z_STAT. Quantitative rows carry T_STAT and a
    null Z_STAT. The flag is the FIRTH? column; this refresh does not treat
    a Y as a covered Firth comparison.
    """
    if row is None:
        return None
    return {
        "beta": _number(row.get("BETA")),
        "se": _number(row.get("SE") or row.get("LOG(OR)_SE")),
        "t_stat": _number(row.get("T_STAT")),
        "z_stat": _number(row.get("Z_STAT")),
        "firth": row.get("FIRTH?", "N"),
    }


def _row(rows: tuple[dict[str, str], ...], site: Site) -> dict[str, str] | None:
    for row in rows:
        if row.get("ID") == site.bim_id:
            return row
    return None


def _fisher_p(rows: tuple[dict[str, str], ...], site: Site) -> float | None:
    """Representable 2x2 only. A site with an empty case arm is not that table."""
    if site.role != "gt_missing_cases":
        return None
    for row in rows:
        if row.get("SNP") == site.bim_id:
            return _number(row.get("P"))
    return None


def build(cohort: Cohort, outputs) -> dict:
    sites = []
    for site in cohort.sites:
        binary = _row(outputs.binary_rows, site) if outputs is not None else None
        quantitative = (
            _row(outputs.quantitative_rows, site) if outputs is not None else None
        )
        plink = None
        if binary is not None and quantitative is not None:
            # Phenotype NA still drops that sample from OBS_CT. Effect columns
            # are stored for every site; the Rust test hard-fails only the
            # complete-call quantitative row.
            quantitative_effect = _glm_effect(quantitative)
            plink = {
                "a1": binary["A1"],
                "quantitative_a1": quantitative["A1"],
                "obs_ct": {
                    "binary": int(float(binary["OBS_CT"])),
                    "quantitative": int(float(quantitative["OBS_CT"])),
                },
                "a1_freq": {
                    "binary": float(binary["A1_FREQ"]),
                    "quantitative": float(quantitative["A1_FREQ"]),
                },
                "quantitative_t_stat": (
                    None
                    if quantitative_effect is None
                    else quantitative_effect["t_stat"]
                ),
                "quantitative_glm": quantitative_effect,
                "binary_glm": _glm_effect(binary),
                "fisher_p": _fisher_p(outputs.fisher_rows, site),
            }
        sites.append(
            {
                "role": site.role,
                "variant_id": site.variant_id,
                "bim_id": site.bim_id,
                "ref": site.ref,
                "alt": site.alt,
                "bim_a1": site.bim_a1,
                "bim_a2": site.bim_a2,
                "true_beta": site.true_beta,
                "dosages": list(site.dosages),
                "masks": {
                    "binary": _called_counts(site, cohort.binary),
                    "quantitative": _called_counts(site, cohort.quantitative),
                },
                "plink": plink,
            }
        )
    return {
        "contract": {
            "n_samples": N_SAMPLES,
            "min_qt_samples": MIN_QT_SAMPLES,
            "aaf": "called-only ALT frequency; not the mean-imputed dosage frequency",
            "plink2": (
                "plink2 --glm cols=+a1freq,+a1freqcc,+beta,+tz "
                "allow-no-covars firth-fallback"
            ),
            "firth_fallback": (
                "left on the PLINK command; the Rust comparison forces "
                "firth_threshold 0 and spa off, so Firth is not covered"
            ),
            "fisher": "plink1.9 --assoc fisher when PLINK19 or plink is resolvable; else null",
        },
        "phenotypes": {
            "sample_ids": list(cohort.sample_ids),
            "binary": list(cohort.binary),
            "quantitative": list(cohort.quantitative),
        },
        "sites": sites,
        "scipy_pin": SCIPY_UNDERFLOW,
    }


def write(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
