"""External step-2 field oracle for the hand-planted cohort.

Provenance: the association binary is REGENIE v4.1. Refresh the checked-in
file with ``tests/gwas_field_oracle/refresh_expected_effects.py``.

Three ``--step 2 --ignore-pred`` modes, matching the flag style of
``crates/empiroar-gwas/tests/fixtures/firth_oracle/generate_firth_oracle.py``:

- score: no ``--firth``, no ``--spa``
- Firth: ``--firth --approx --pThresh 0.999999``
- SPA: ``--spa --pThresh 0.999999`` plus a planted covariate

``cohort.py`` is not edited. Mode-specific dosage masks are planted here from
the s1 return value. ``A1FREQ_CONTROLS`` is never read; the control frequency
is rebuilt from ``A1FREQ``, ``A1FREQ_CASES``, ``N``, ``N_CASES``, and
``N_CONTROLS``.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from gwas_field_oracle.cohort import (
    BOTH_MISSING,
    N_SAMPLES,
    PHENO_MISSING,
    Cohort,
    Site,
    plant,
)

# Default min_cell_count_threshold is 25. A site below it is Fisher, not score.
MIN_CELL = 25
# The external binary rejects pThresh == 1. The Firth and SPA runs use the
# same ceiling the committed Firth fixture uses, so a finite score p still
# enters the test.
P_THRESH = "0.999999"
# SE-versus-external-effects tolerance recorded from the sparse-carrier oracle.
# Recorded, not tightened. That identifier lives under crates/empiroar-gwas/src.
FIRTH_ABS = 2e-2
FIRTH_REL = 1e-1
MODES = ("score", "firth", "spa")
# External-tool columns this oracle is allowed to read. A1FREQ_CONTROLS is
# absent on purpose: the add-mcc script records that column as corrupt.
EXTERNAL_COLUMNS = (
    "ID",
    "ALLELE0",
    "ALLELE1",
    "A1FREQ",
    "A1FREQ_CASES",
    "N",
    "N_CASES",
    "N_CONTROLS",
    "TEST",
    "BETA",
    "SE",
    "CHISQ",
    "LOG10P",
)


class ExternalToolUnavailable(RuntimeError):
    """The external association binary could not be resolved. Distinct from a PLINK failure."""


@dataclass(frozen=True)
class ModeCohort:
    mode: str
    cohort: Cohort
    # Same sample order as cohort.sample_ids. None is a missing cell.
    # Present on every mode: without it the external tool drops a
    # genotype-missing sample from N, and A1FREQ collapses to the called-only
    # frequency.
    covariate: tuple[float | None, ...] | None


def resolve_external_effects(binary: Path) -> Path:
    """Return ``binary`` when it is executable.

    The refresh script resolves the path (``REGENIE_BIN``, then the binary on
    ``PATH``). This function does not look the name up.
    """
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary
    raise ExternalToolUnavailable(f"{binary} is not an executable")


def _case_indices(cohort: Cohort) -> list[int]:
    return [index for index, value in enumerate(cohort.binary) if value == 1]


def _control_indices(cohort: Cohort) -> list[int]:
    return [index for index, value in enumerate(cohort.binary) if value == 0]


def _cell_counts(dosages: tuple[int | None, ...], indices: list[int]) -> dict[str, int]:
    alt = 0
    called = 0
    for index in indices:
        dosage = dosages[index]
        if dosage is None:
            continue
        called += 1
        alt += dosage
    copies = called * 2
    return {
        "called": called,
        "alt": alt,
        "ref": copies - alt,
        "min_arm": min(alt, copies - alt) if called else 0,
    }


def _min_cell(dosages: tuple[int | None, ...], cohort: Cohort) -> int:
    cases = _cell_counts(dosages, _case_indices(cohort))
    controls = _cell_counts(dosages, _control_indices(cohort))
    if cases["called"] == 0 or controls["called"] == 0:
        return 0
    return min(cases["min_arm"], controls["min_arm"])


def _balanced(
    pattern: tuple[int, ...], *, drop: frozenset[int] = frozenset()
) -> tuple[int | None, ...]:
    """Repeat a dosage pattern. ``drop`` is genotype-missing and not the called mean."""
    values: list[int | None] = []
    for index in range(N_SAMPLES):
        if index in drop:
            values.append(None)
        else:
            values.append(pattern[index % len(pattern)])
    return tuple(values)


def _assert_route(cohort: Cohort, site: Site, *, fisher: bool) -> None:
    cell = _min_cell(site.dosages, cohort)
    if fisher:
        if cell >= MIN_CELL:
            raise ValueError(f"{site.role} min cell {cell} is not below {MIN_CELL}")
        return
    if cell < MIN_CELL:
        raise ValueError(f"{site.role} min cell {cell} would route to Fisher")
    present = [
        index
        for index, value in enumerate(cohort.binary)
        if value is not None and site.dosages[index] is not None
    ]
    if len(present) < 10:
        raise ValueError(f"{site.role} has {len(present)} regression samples")


def _retarget(
    site: Site, dosages: tuple[int | None, ...], *, beta: float | None = None
) -> Site:
    return replace(
        site, dosages=dosages, true_beta=site.true_beta if beta is None else beta
    )


def _with_sites(cohort: Cohort, sites: tuple[Site, ...]) -> Cohort:
    return replace(cohort, sites=sites)


def _covariate() -> tuple[float | None, ...]:
    """Complete covariate. A NA cell is dropped by both tools, which collapses
    the two frequency denominators onto the same called samples.

    The external step 2 still drops a genotype-missing sample from ``N``
    (probed on REGENIE v4.1: missing dosage 2, with and without a covariate,
    ``N`` equals the called count). The remaining disagreement is a called
    sample that empiroar keeps and the external tool drops. That sample is
    the phenotype-present case whose
    dosage is 0 at the signal site and whose covariate is planted off the
    called mean of the other called samples.
    """
    values = [round((index % 9) * 0.1, 1) for index in range(N_SAMPLES)]
    values[32] = 0.05
    return tuple(values)


def plant_score(base: Cohort) -> ModeCohort:
    """Score sites stay ScoreTest when firth_threshold is 0.

    ``null`` and ``complete_call`` already clear the cell threshold. The
    planted site is a common balanced signal with one genotype missing in a
    case, so n_gt_missing > 0 and the missing dosage is not the called mean.
    ``gt_missing_cases`` and ``underflow_fisher`` keep a cell below 25.
    """
    by_role = {site.role: site for site in base.sites}
    # One missing case dosage of 0 against a pattern whose called mean is 1.
    # A missing dosage equal to the called mean makes aaf equal the
    # mean-imputed frequency, and the disagreement check is then vacuous.
    drop = frozenset({32})
    signal = _balanced((0, 1, 2), drop=drop)
    sites = []
    for site in base.sites:
        if site.role == "ref_major":
            sites.append(_retarget(site, signal, beta=1.2))
        else:
            sites.append(site)
    cohort = _with_sites(base, tuple(sites))
    for site in cohort.sites:
        fisher = site.role in {
            "gt_missing_cases",
            "underflow_fisher",
            "cases_all_missing",
        }
        if site.role in {"ref_major", "null", "complete_call"} or fisher:
            _assert_route(cohort, site, fisher=fisher)
    # The missing call must not equal the called mean, or aaf equals the
    # mean-imputed frequency and the disagreement check is vacuous.
    called = [
        value
        for index, value in enumerate(signal)
        if value is not None and base.binary[index] is not None
    ]
    mean = sum(called) / len(called)
    if abs(0 - mean) < 1e-9:
        raise ValueError("score missing dosage equals the called mean")
    underflow = next(site for site in cohort.sites if site.role == "underflow_fisher")
    if by_role["underflow_fisher"].dosages != underflow.dosages:
        raise ValueError("underflow site dosages drifted")
    return ModeCohort("score", cohort, _covariate())


def plant_firth(base: Cohort) -> ModeCohort:
    """Firth sites clear the cell threshold so --pThresh 0.999999 can run.

    The representable Fisher site and the underflow site keep a zero cell.
    The score-path row is a common variant whose association is real but not
    the comparison row; the comparison row is ``ref_major``.
    """
    drop = frozenset({BOTH_MISSING})
    signal = _balanced((0, 1, 2, 1), drop=drop)
    sites = []
    for site in base.sites:
        if site.role == "ref_major":
            sites.append(_retarget(site, signal, beta=0.9))
        elif site.role == "null":
            sites.append(_retarget(site, _balanced((0, 1, 2, 1, 0, 2), drop=drop)))
        elif site.role == "complete_call":
            sites.append(_retarget(site, _balanced((0, 2, 1, 1), drop=drop)))
        else:
            sites.append(site)
    cohort = _with_sites(base, tuple(sites))
    for site in cohort.sites:
        fisher = site.role in {
            "gt_missing_cases",
            "underflow_fisher",
            "cases_all_missing",
        }
        if site.role in {"ref_major", "null", "complete_call"} or fisher:
            _assert_route(cohort, site, fisher=fisher)
    return ModeCohort("firth", cohort, _covariate())


def plant_spa(base: Cohort) -> ModeCohort:
    """SPA needs a covariate. ``--spa`` refuses an intercept-only design.

    The covariate is complete and independent of the dosage pattern. A missing
    covariate cell is dropped by both tools, so it cannot split the frequency
    denominators. The signal site keeps one genotype missing.
    """
    drop = frozenset({32})
    signal = _balanced((0, 1, 2), drop=drop)
    sites = []
    for site in base.sites:
        if site.role == "ref_major":
            sites.append(_retarget(site, signal, beta=1.1))
        elif site.role in {"null", "complete_call"}:
            sites.append(
                _retarget(site, _balanced((0, 1, 2, 1), drop=frozenset({BOTH_MISSING})))
            )
        else:
            sites.append(site)
    cohort = _with_sites(base, tuple(sites))
    covariate = _covariate()
    if any(value is None for value in covariate):
        raise ValueError("a missing covariate cell is dropped by both tools")
    for site in cohort.sites:
        fisher = site.role in {
            "gt_missing_cases",
            "underflow_fisher",
            "cases_all_missing",
        }
        if site.role in {"ref_major", "null", "complete_call"} or fisher:
            _assert_route(cohort, site, fisher=fisher)
    return ModeCohort("spa", cohort, covariate)


def plant_modes(base: Cohort | None = None) -> dict[str, ModeCohort]:
    source = base if base is not None else plant()
    return {
        "score": plant_score(source),
        "firth": plant_firth(source),
        "spa": plant_spa(source),
    }


def write_external_phenotype(path: Path, cohort: Cohort) -> None:
    """FID IID header. Same planted binary values as the parquet writer."""
    lines = ["FID\tIID\tbt"]
    for index, sample_id in enumerate(cohort.sample_ids):
        value = "NA" if cohort.binary[index] is None else str(cohort.binary[index])
        lines.append(f"0\t{sample_id}\t{value}")
    path.write_text("\n".join(lines) + "\n")


def write_external_covariate(
    path: Path, sample_ids: tuple[str, ...], values: tuple[float | None, ...]
) -> None:
    lines = ["FID\tIID\tspa_cov"]
    for sample_id, value in zip(sample_ids, values, strict=True):
        cell = "NA" if value is None else f"{value:.8g}"
        lines.append(f"0\t{sample_id}\t{cell}")
    path.write_text("\n".join(lines) + "\n")


def mode_flags(mode: str) -> tuple[str, ...]:
    if mode == "score":
        return ("--bt", "--ignore-pred")
    if mode == "firth":
        return ("--bt", "--firth", "--approx", "--pThresh", P_THRESH, "--ignore-pred")
    if mode == "spa":
        return ("--bt", "--spa", "--pThresh", P_THRESH, "--ignore-pred")
    raise ValueError(f"unknown mode {mode}")


def command(
    binary: Path,
    bed_prefix: Path,
    pheno: Path,
    out: Path,
    mode: str,
    covariate: Path | None,
) -> list[str]:
    cmd = [
        str(binary),
        "--step",
        "2",
        "--bed",
        str(bed_prefix),
        "--phenoFile",
        str(pheno),
        "--phenoCol",
        "bt",
        *mode_flags(mode),
        "--bsize",
        "100",
        "--minMAC",
        "0.5",
        "--threads",
        "1",
        "--af-cc",
        "--out",
        str(out),
    ]
    if covariate is not None:
        cmd.extend(["--covarFile", str(covariate), "--covarCol", "spa_cov"])
    return cmd


def _run(cmd: list[str], work: Path) -> None:
    completed = subprocess.run(
        cmd, cwd=work, check=False, text=True, capture_output=True
    )
    if completed.returncode != 0:
        log = work / "out.log"
        extra = log.read_text()[-2000:] if log.is_file() else ""
        tail = (completed.stderr or completed.stdout)[-2000:]
        raise RuntimeError(
            f"{' '.join(cmd)} failed ({completed.returncode}): {tail}\n{extra}"
        )


def _read_external(path: Path) -> tuple[dict[str, str], ...]:
    with path.open(newline="") as handle:
        rows = tuple(csv.DictReader(handle, delimiter=" ", skipinitialspace=True))
    if not rows:
        # The association binary writes space-separated columns. DictReader
        # on spaces can collapse repeated separators; fall back to split().
        text = path.read_text().strip().splitlines()
        header = text[0].split()
        rows = tuple(dict(zip(header, line.split(), strict=True)) for line in text[1:])
    cleaned = []
    for row in rows:
        if not row or row.get("CHROM", "").startswith("#"):
            continue
        if "A1FREQ_CONTROLS" in row:
            row = {key: value for key, value in row.items() if key != "A1FREQ_CONTROLS"}
        missing = [name for name in EXTERNAL_COLUMNS if name not in row]
        if missing:
            raise RuntimeError(f"{path} row missing {missing}; columns={sorted(row)}")
        cleaned.append({name: row[name] for name in EXTERNAL_COLUMNS})
    return tuple(cleaned)


def control_frequency(row: dict[str, str]) -> float | None:
    """Rebuild the control allele frequency. Never reads A1FREQ_CONTROLS.

    ``(N * A1FREQ - N_CASES * A1FREQ_CASES) / N_CONTROLS``. A row that only
    has ``A1FREQ_CONTROLS`` cannot satisfy this and must fail.
    """
    required = ("A1FREQ", "A1FREQ_CASES", "N", "N_CASES", "N_CONTROLS")
    if any(name not in row or row[name] in {"", "NA", "nan"} for name in required):
        return None
    n_controls = float(row["N_CONTROLS"])
    if n_controls == 0.0:
        return None
    total = float(row["N"]) * float(row["A1FREQ"])
    cases = float(row["N_CASES"]) * float(row["A1FREQ_CASES"])
    return (total - cases) / n_controls


def _number(text: str | None) -> float | None:
    if text is None or text in {"NA", "nan", ""}:
        return None
    return float(text)


def _site_row(rows: tuple[dict[str, str], ...], site: Site) -> dict[str, str] | None:
    for row in rows:
        if row.get("ID") == site.bim_id:
            return row
    return None


def _called_mean(site: Site, phenotype: tuple[int | None, ...]) -> float | None:
    called = [
        dosage
        for dosage, value in zip(site.dosages, phenotype, strict=True)
        if value is not None and dosage is not None
    ]
    if not called:
        return None
    return sum(called) / len(called)


def _n_gt_missing(site: Site, phenotype: tuple[int | None, ...]) -> int:
    return sum(
        1
        for dosage, value in zip(site.dosages, phenotype, strict=True)
        if value is not None and dosage is None
    )


def run_mode(
    binary: Path, mode: ModeCohort, inputs: dict[str, Path], work: Path
) -> tuple[dict[str, str], ...]:
    mode_dir = work / mode.mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    prefix = mode_dir / "geno"
    for suffix in ("bed", "bim", "fam"):
        shutil.copyfile(inputs[suffix], prefix.with_suffix(f".{suffix}"))
    pheno = mode_dir / "pheno.txt"
    write_external_phenotype(pheno, mode.cohort)
    covariate = None
    if mode.covariate is not None:
        covariate = mode_dir / "covar.txt"
        write_external_covariate(covariate, mode.cohort.sample_ids, mode.covariate)
    out = mode_dir / "out"
    _run(command(binary, prefix, pheno, out, mode.mode, covariate), mode_dir)
    # Provenance: REGENIE writes ``out_<phenoCol>.regenie``.
    matches = sorted(mode_dir.glob("out_bt.regenie"))
    if len(matches) != 1:
        raise RuntimeError(
            f"{mode.mode}: expected one association output, found {matches}"
        )
    return _read_external(matches[0])


def build_mode(mode: ModeCohort, rows: tuple[dict[str, str], ...] | None) -> dict:
    sites = []
    for site in mode.cohort.sites:
        row = _site_row(rows, site) if rows is not None else None
        expected = None
        if row is not None:
            rebuilt = control_frequency(row)
            # N_CONTROLS == 0, or a NA case frequency with an empty case arm,
            # has no control frequency to rebuild. Any other miss is a writer
            # that dropped the columns the rebuild needs.
            empty_arm = float(row["N_CONTROLS"]) == 0.0 or row["A1FREQ_CASES"] in {
                "NA",
                "nan",
                "",
            }
            if rebuilt is None and not empty_arm:
                raise RuntimeError(f"{site.role}: control frequency rebuild failed")
            expected = {
                "allele0": row["ALLELE0"],
                "allele1": row["ALLELE1"],
                "a1freq": float(row["A1FREQ"]),
                "a1freq_cases": _number(row["A1FREQ_CASES"]),
                "n": int(float(row["N"])),
                "n_cases": int(float(row["N_CASES"])),
                "n_controls": int(float(row["N_CONTROLS"])),
                "test": row["TEST"],
                "beta": _number(row["BETA"]),
                "se": _number(row["SE"]),
                "chisq": _number(row["CHISQ"]),
                "log10p": _number(row["LOG10P"]),
                "control_frequency": rebuilt,
            }
        sites.append(
            {
                "role": site.role,
                "variant_id": site.variant_id,
                "bim_id": site.bim_id,
                "ref": site.ref,
                "alt": site.alt,
                "dosages": list(site.dosages),
                "true_beta": site.true_beta,
                "min_cell": _min_cell(site.dosages, mode.cohort),
                "n_gt_missing": _n_gt_missing(site, mode.cohort.binary),
                "called_mean_dosage": _called_mean(site, mode.cohort.binary),
                "expected": expected,
            }
        )
    document = {
        "flags": " ".join(mode_flags(mode.mode)),
        "firth_threshold": 0.0 if mode.mode != "firth" else float(P_THRESH),
        "spa": mode.mode == "spa",
        "sites": sites,
    }
    if mode.covariate is not None:
        document["covariate"] = {
            "name": "spa_cov",
            "values": list(mode.covariate),
        }
    return document


def phenotype_document(modes: dict[str, ModeCohort]) -> dict:
    cohort = modes["score"].cohort
    covariate = modes["score"].covariate
    if covariate is None:
        raise ValueError("score mode must plant the covariate the SPA design uses")
    return {
        "sample_ids": list(cohort.sample_ids),
        "binary": list(cohort.binary),
        "quantitative": list(cohort.quantitative),
        "covariate": list(covariate),
    }


def build(
    modes: dict[str, ModeCohort], outputs: dict[str, tuple[dict[str, str], ...]]
) -> dict:
    spa_delta = None
    spa_rows = outputs.get("spa")
    if spa_rows is not None:
        signal = next(
            site for site in modes["spa"].cohort.sites if site.role == "ref_major"
        )
        row = _site_row(spa_rows, signal)
        if row is not None and row.get("CHISQ") not in {None, "NA", "nan", ""}:
            spa_delta = {
                "role": "ref_major",
                "expected_chisq": float(row["CHISQ"]),
                "note": (
                    "SPA chi_square is the 1-df chi-square whose tail is p, from "
                    "ln p. The external-tool CHISQ "
                    "delta is recorded and is not required to be zero. "
                    "Provenance: REGENIE v4.1."
                ),
            }
    return {
        "contract": {
            "n_samples": N_SAMPLES,
            "min_cell_count_threshold": MIN_CELL,
            "pheno_missing": sorted(PHENO_MISSING),
            "aaf": (
                "called-only ALT frequency over phenotype-present called "
                "samples. On this REGENIE v4.1 --bt --ignore-pred run A1FREQ "
                "equals that called-only frequency; it is not mean-imputed. "
                "Filling each missing call with the called-mean dosage and "
                "dividing by the phenotype-present cohort equals the same "
                "called-only frequency, because the fill cancels. The column's "
                "allele total is twice the called count, not twice the "
                "phenotype-present cohort."
            ),
            "control_frequency": "(N * A1FREQ - N_CASES * A1FREQ_CASES) / N_CONTROLS",
            "never_read": "A1FREQ_CONTROLS",
            "firth_tolerance": {"abs": FIRTH_ABS, "rel": FIRTH_REL},
            "spa_chi_square": "chi2_1df_isf(p), from ln p",
            "source": "expected" if outputs else "structure-only",
        },
        "phenotypes": phenotype_document(modes),
        "modes": {name: build_mode(modes[name], outputs.get(name)) for name in MODES},
        "spa_chisq_delta": spa_delta,
    }


def write(path: Path, document: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
