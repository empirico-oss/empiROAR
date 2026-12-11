#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate the expected-effects field-oracle file.

Provenance: the association binary is REGENIE v4.1. This script is
``tests/gwas_field_oracle/refresh_expected_effects.py``. Binary lookup uses
``REGENIE_BIN``, then ``regenie`` on ``PATH``, then ``/usr/local/bin/regenie``.

Imports ``gwas_field_oracle.external_effects`` and ``gwas_field_oracle.trees``,
and calls the s1 library (``cohort``, ``plink``). Does not edit those modules
or ``expected.json``.

A missing association binary or PLINK 2 is a non-zero exit unless
``--allow-missing-tools``. That flag does not hide a failure of a tool that
was found. Missing ``msprime`` skips the trees case only and prints
``skipped``. An all-skipped run is not a pass.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from gwas_field_oracle.cohort import plant  # noqa: E402
from gwas_field_oracle.plink import (  # noqa: E402
    PlinkUnavailable,
    resolve_plink2,
    write_inputs,
)
from gwas_field_oracle.external_effects import (  # noqa: E402
    ExternalToolUnavailable,
    ModeCohort,
    plant_modes,
    resolve_external_effects,
    run_mode,
    write as write_expected,
    build,
)


def _resolve_binary() -> Path:
    """Binary lookup. ``REGENIE_BIN`` is the conventional name of the executable.

    Falls back to ``regenie`` on ``PATH``, then ``/usr/local/bin/regenie``.
    """
    configured = os.environ.get("REGENIE_BIN")
    if configured:
        return resolve_external_effects(Path(configured))
    found = shutil.which("regenie")
    if found:
        return resolve_external_effects(Path(found))
    return resolve_external_effects(Path("/usr/local/bin/regenie"))
from gwas_field_oracle.trees import (  # noqa: E402
    TreesSkipped,
    apply_add_missingness,
    masked_cohort,
    simulate,
    write_plink_inputs,
)

FIXTURE = ROOT / "crates" / "empiroar-gwas" / "tests" / "fixtures" / "gwas_field_oracle"
EXPECTED = FIXTURE / "expected_effects.json"


def _trees_case(work: Path, binary: Path | None) -> int:
    """Second case. A missing msprime prints skipped and does not hide a tool failure.

    ``add_missingness`` is applied to the exported calls before the association
    binary, with a seed independent of the phenotype NA. The binary is invoked
    with the same step-2 score flags as the hand-planted block. A missing
    binary is the caller's problem; this function is only reached when that
    binary resolved, or when the caller is recording a trees skip beside a
    missing-tool exit.
    """
    try:
        case = simulate(work / "trees")
    except TreesSkipped as exc:
        print(f"trees case skipped: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"ERROR: trees case failed: {exc}", file=sys.stderr)
        return 1
    # add_missingness rewrites a roar dataset. The trees ingest that would
    # produce one is feature-gated; the call is still made, and a missing
    # extra or a missing dataset prints skipped. It does not skip the binary.
    mask_status = apply_add_missingness(
        case, work / "trees" / "roar", work / "trees" / "masked"
    )
    if mask_status != "applied":
        print(f"trees {mask_status}", file=sys.stderr)
    else:
        print(f"trees add_missingness wrote {work / 'trees' / 'masked'}")
    masked = masked_cohort(case)
    causal = next(site for site in masked.sites if site.role == case.causal_role)
    print(
        f"trees case: {case.n_sites} JC69 sites, causal {causal.variant_id}, "
        f"missingness seed {case.missingness_seed}, phenotype seed {case.phenotype_seed}"
    )
    if binary is None:
        print("trees association binary skipped: binary was not resolved", file=sys.stderr)
        return 0
    inputs = write_plink_inputs(work / "trees" / "plink", masked)
    mode = ModeCohort("score", masked, None)
    try:
        rows = run_mode(binary, mode, inputs, work / "trees")
    except RuntimeError as exc:
        print(f"ERROR: trees association run failed: {exc}", file=sys.stderr)
        return 1
    matched = [row for row in rows if row.get("ID") == causal.bim_id]
    if len(matched) != 1:
        print(
            f"ERROR: trees causal site missing from association output ({causal.bim_id})",
            file=sys.stderr,
        )
        return 1
    print(f"trees association binary scored {causal.bim_id} CHISQ={matched[0].get('CHISQ')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit 0 when the association binary or PLINK 2 cannot be resolved; do not write expected_effects.json",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="directory for the live association run",
    )
    args = parser.parse_args()

    work = args.work or (FIXTURE / ".external-effects-work")
    ran_hand_planted = False

    try:
        plink2 = resolve_plink2()
        binary = _resolve_binary()
    except (PlinkUnavailable, ExternalToolUnavailable) as exc:
        # The trees case still runs far enough to print skipped when msprime
        # is absent. It does not hide this tool failure: without the flag the
        # exit is already non-zero, and with the flag a trees error still is.
        trees_status = _trees_case(work, None)
        if args.allow_missing_tools:
            print(
                f"tool unavailable ({exc}); leaving {EXPECTED} unchanged",
                file=sys.stderr,
            )
            return trees_status
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    base = plant()
    modes = plant_modes(base)
    outputs = {}
    for name, mode in modes.items():
        inputs = write_inputs(work / name / "plink", mode.cohort)
        print(
            f"{name}: running {binary.name} on {inputs['bed'].name} (plink2={plink2})"
        )
        try:
            outputs[name] = run_mode(binary, mode, inputs, work)
        except RuntimeError as exc:
            print(f"ERROR: {name} association run failed: {exc}", file=sys.stderr)
            return 1
        ran_hand_planted = True
    document = build(modes, outputs)
    if document["contract"]["source"] != "expected":
        print(
            "ERROR: hand-planted block did not record an expected source",
            file=sys.stderr,
        )
        return 1
    if document.get("spa_chisq_delta") is None:
        print("ERROR: SPA CHISQ delta was not recorded", file=sys.stderr)
        return 1
    write_expected(EXPECTED, document)
    print(f"wrote {EXPECTED} with {binary}")

    trees_status = _trees_case(work, binary)
    if not ran_hand_planted:
        print("ERROR: all-skipped run is not a pass", file=sys.stderr)
        return 1
    return trees_status


if __name__ == "__main__":
    raise SystemExit(main())
