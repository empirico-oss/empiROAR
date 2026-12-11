"""End-to-end meta oracle: ``empiroar meta`` on a synthetic GWAS Parquet tree.

The formulas come from ``refresh_mp_reference.py`` and the PLINK plumbing from
``plink_meta.py``. Both stay stand-alone scripts beside this package: their
paths are recorded in checked-in fixtures and they run under ``uv run`` with
their own inline metadata, so this package imports them rather than owning
them. ``run_oracle.py`` puts their directory on ``sys.path``.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
