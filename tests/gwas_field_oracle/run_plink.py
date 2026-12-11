#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate the PLINK field-oracle inputs and expected.json.

Imports ``gwas_field_oracle.plink`` only. A missing PLINK 2 is a non-zero exit
unless ``--allow-missing-tools``, and that flag does not write expected.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from gwas_field_oracle.plink import PlinkUnavailable, regenerate, resolve_plink2  # noqa: E402

FIXTURE = ROOT / "crates" / "empiroar-gwas" / "tests" / "fixtures" / "gwas_field_oracle"
EXPECTED = FIXTURE / "expected.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit 0 when PLINK 2 cannot be resolved; do not write expected.json",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="directory for the live PLINK run (default: a temp dir next to the fixture)",
    )
    args = parser.parse_args()

    try:
        plink2 = resolve_plink2()
    except PlinkUnavailable as exc:
        if args.allow_missing_tools:
            print(
                f"PLINK 2 unavailable ({exc}); leaving {EXPECTED} unchanged",
                file=sys.stderr,
            )
            return 0
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    work = args.work or (FIXTURE / ".plink-work")
    regenerate(FIXTURE, EXPECTED, work)
    print(f"wrote {EXPECTED} with {plink2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
