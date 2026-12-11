"""Run PLINK and empiroar, load their pair sets, and derive expected sets.

The orthogonal oracle must compare *like-for-like* statistics. empiroar computes
**composite** (genotype-covariance) LD, so:

  - r²  is validated against PLINK 2.0 ``--r2-unphased`` — the composite dosage-
    correlation r², which is the estimator that corresponds to empiroar's kernel
    (and to PLINK 1.x ``--r2`` without a D'-related modifier). On missing-free
    biallelic data these agree to ~1e-6.
  - D'  has *no* composite counterpart in PLINK: ``--r2-unphased`` does not emit
    D at all, and ``--r2-phased`` emits the haplotype-frequency (EM) D', which is
    a *different* statistic. We therefore validate empiroar's composite D' against
    an independent NumPy reproduction of the composite (Weir) D' computed straight
    from the fixture's genotype matrix.

We then apply the OR predicate in Python from these composite numbers and compare
against what the empiroar engine emits when the same thresholds are configured on
its side.

Using PLINK 1.9 ``--r2 dprime`` (the phased/EM path) here would compare empiroar
against the wrong statistic; that is why this oracle uses ``--r2-unphased`` plus an
independent composite-D' reference instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[5]

Pair = tuple[str, str]


def _canon(a: str, b: str) -> Pair:
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class OraclePair:
    """A single in-window pair with its composite (r2, D') reference values.

    ``r2`` comes from PLINK 2.0 ``--r2-unphased`` (external orthogonal source);
    ``dprime`` comes from the independent NumPy composite reproduction, since
    PLINK has no composite D'.
    """

    left: str
    right: str
    r2: float
    dprime: float

    @property
    def key(self) -> Pair:
        return _canon(self.left, self.right)


def find_plink2() -> str:
    """Locate a PLINK 2.0 binary: $PLINK2, then tools/bin/plink2, then PATH."""
    env = os.environ.get("PLINK2")
    if env and Path(env).is_file():
        return env
    bundled = _REPO_ROOT / "tools" / "bin" / "plink2"
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("plink2")
    if found:
        return found
    raise RuntimeError(
        "PLINK 2.0 not found. Set $PLINK2, or place it at tools/bin/plink2, or add it to PATH."
    )


def find_empiroar() -> str:
    """Locate the empiroar CLI: $EMPIROAR_BIN, then target/debug/empiroar."""
    env = os.environ.get("EMPIROAR_BIN")
    if env and Path(env).is_file():
        return env
    debug = _REPO_ROOT / "target" / "debug" / "empiroar"
    if debug.is_file():
        return str(debug)
    raise RuntimeError(
        "empiroar CLI not found. Build it (cargo build -p empiroar-cli) "
        "or set $EMPIROAR_BIN."
    )


def composite_r2_dprime(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Composite (genotype-covariance) r² and |D'| on ALT dosages ``{0,1,2}``.

    This is the same estimator empiroar implements: Pearson r² of the dosage
    columns for r², and Weir's composite D = cov/(2n²) normalised by the
    sign-dependent D_max for D'. Returned D' is the absolute value in ``[0, 1]``.
    """
    n = x.size
    sx = float(x.sum())
    sy = float(y.sum())
    sxy = float((x * y).sum())
    cov_n = n * sxy - sx * sy
    var_x = n * float((x * x).sum()) - sx * sx
    var_y = n * float((y * y).sum()) - sy * sy
    denom = var_x * var_y
    r2 = min((cov_n * cov_n) / denom, 1.0) if denom > 0.0 else 0.0

    pa = sx / (2.0 * n)
    pb = sy / (2.0 * n)
    d = cov_n / (2.0 * n * n)
    if d < 0.0:
        d_max = min(pa * pb, (1.0 - pa) * (1.0 - pb))
    else:
        d_max = min(pa * (1.0 - pb), (1.0 - pa) * pb)
    dprime = min(abs(d) / d_max, 1.0) if d_max > 1e-32 else 0.0
    return r2, dprime


def build_oracle_pairs(
    plink2_bin: str,
    fixture_prefix: Path,
    out_dir: Path,
    genotype_matrix: np.ndarray,
    variant_ids: list[str],
    *,
    window_kb: int,
    window_variants: int,
) -> list[OraclePair]:
    """Build the composite (r2, D') reference for every in-window pair.

    r² is taken from PLINK 2.0 ``--r2-unphased`` (external orthogonal check);
    D' is the independent NumPy composite reproduction. The two are joined by
    canonical variant-id pair key. Only pairs PLINK reports (i.e. in-window) are
    returned.
    """
    unphased_r2 = _run_plink2_unphased_r2(
        plink2_bin,
        fixture_prefix,
        out_dir,
        window_kb=window_kb,
        window_variants=window_variants,
    )

    id_of = {i: variant_ids[i] for i in range(len(variant_ids))}
    composite: dict[Pair, tuple[float, float]] = {}
    n_variants = genotype_matrix.shape[0]
    for i in range(n_variants):
        for j in range(i + 1, n_variants):
            composite[_canon(id_of[i], id_of[j])] = composite_r2_dprime(
                genotype_matrix[i], genotype_matrix[j]
            )

    pairs: list[OraclePair] = []
    for key, r2 in unphased_r2.items():
        comp = composite.get(key)
        if comp is None:
            continue
        _, dprime = comp
        pairs.append(OraclePair(left=key[0], right=key[1], r2=r2, dprime=dprime))
    return pairs


def _run_plink2_unphased_r2(
    plink2_bin: str,
    fixture_prefix: Path,
    out_dir: Path,
    *,
    window_kb: int,
    window_variants: int,
) -> dict[Pair, float]:
    """Run PLINK 2.0 ``--r2-unphased`` with no r² floor; return {pair: r2}."""
    out_prefix = out_dir / "plink2_unphased"
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--r2-unphased",
        "cols=id",
        "--ld-window-kb",
        str(window_kb),
        "--ld-window",
        str(window_variants),
        "--ld-window-r2",
        "0",
        "--chr",
        "1",
        "--out",
        str(out_prefix),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    vcor = _find_vcor(out_prefix)
    return _parse_vcor_r2(vcor)


def _find_vcor(out_prefix: Path) -> Path:
    """PLINK 2.0 encodes phased/unphased in the extension; locate the file."""
    for cand in (".unphased.vcor", ".vcor", ".unphased.vcor1", ".vcor1"):
        p = out_prefix.with_suffix(cand)
        if p.exists():
            return p
    matches = sorted(out_prefix.parent.glob(f"{out_prefix.name}*.vcor*"))
    if matches:
        return matches[0]
    raise RuntimeError(f"no .vcor output found for prefix {out_prefix}")


def _parse_vcor_r2(path: Path) -> dict[Pair, float]:
    """Parse a PLINK 2.0 ``.vcor`` table: needs ID_A/ID_B and an r² column."""
    lines = path.read_text().splitlines()
    header = lines[0].lstrip("#").split()
    idx = {name: i for i, name in enumerate(header)}
    id_a = idx.get("ID_A", idx.get("ID1"))
    id_b = idx.get("ID_B", idx.get("ID2"))
    r2_col = idx.get("UNPHASED_R2", idx.get("R2"))
    if id_a is None or id_b is None or r2_col is None:
        raise RuntimeError(f"PLINK2 .vcor missing ID/r2 columns; header={header}")
    out: dict[Pair, float] = {}
    for raw in lines[1:]:
        if not raw.strip():
            continue
        f = raw.split()
        out[_canon(f[id_a], f[id_b])] = float(f[r2_col])
    return out


def convert_plink_to_roar(
    empiroar_bin: str,
    fixture_prefix: Path,
    roar_out: Path,
) -> None:
    """Ingest the PLINK trio into a roar dataset, orienting REF/ALT from the id."""
    cmd = [
        empiroar_bin,
        "convert",
        "--from",
        "plink",
        "--bed",
        str(fixture_prefix.with_suffix(".bed")),
        "--bim",
        str(fixture_prefix.with_suffix(".bim")),
        "--fam",
        str(fixture_prefix.with_suffix(".fam")),
        "--output",
        str(roar_out),
        # Ids are chr:pos:ref:alt; orient by them so ALT coding matches the BIM
        # A1=ALT convention used when writing the .bed.
        "--ref-from-id",
        "--optimize-layout=false",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def run_empiroar_ld(
    empiroar_bin: str,
    roar_in: Path,
    out_parquet: Path,
    *,
    window_kb: int,
    window_variants: int,
    window_r2: float | None,
    window_dprime: float | None = None,
    metrics: str = "r2,dprime",
) -> list[Pair]:
    """Run `empiroar ld` with the given thresholds; return canonical pair keys.

    ``window_r2=None`` omits ``--r2`` entirely so the r² gate is
    disabled and emission is decided by ``--window-dprime`` alone (the modes are
    independent; no fragile ``--r2 1.0`` sentinel).
    """
    cmd = [
        empiroar_bin,
        "ld",
        "--genetic-data",
        str(roar_in),
        "--output",
        str(out_parquet),
        "--window-kb",
        str(window_kb),
        "--window-variants",
        str(window_variants),
        "--metrics",
        metrics,
        "--target-chromosomes",
        "chr1",
    ]
    if window_r2 is not None:
        cmd += ["--r2", str(window_r2)]
    if window_dprime is not None:
        cmd += ["--window-dprime", str(window_dprime)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return load_empiroar_pairs(out_parquet)


def load_empiroar_metrics(path: Path) -> dict[Pair, tuple[float, float]]:
    """Load {pair: (r2, dprime)} from the empiroar ld parquet."""
    table = pq.read_table(
        path, columns=["variant1", "variant2", "r2", "dprime"]
    ).to_pydict()
    out: dict[Pair, tuple[float, float]] = {}
    for a, b, r2, dp in zip(
        table["variant1"], table["variant2"], table["r2"], table["dprime"]
    ):
        out[_canon(a, b)] = (float(r2), float(dp))
    return out


def load_empiroar_pairs(path: Path) -> list[Pair]:
    """Load emitted (variant1, variant2) canonical pair keys from the ld parquet."""
    table = pq.read_table(path, columns=["variant1", "variant2"]).to_pydict()
    return [_canon(a, b) for a, b in zip(table["variant1"], table["variant2"])]


def expected_pairs(
    oracle_pairs: list[OraclePair],
    *,
    window_r2: float | None,
    window_dprime: float | None,
) -> set[Pair]:
    """OR predicate over the composite reference metrics; each gate independent.

    A pair is kept iff it passes any active gate: ``r2 >= window_r2`` (when
    ``window_r2`` is set) OR ``|D'| >= window_dprime`` (when set). A ``None``
    gate does not contribute to the OR.
    """
    keep: set[Pair] = set()
    for p in oracle_pairs:
        r2_pass = window_r2 is not None and p.r2 >= window_r2
        dp_pass = window_dprime is not None and abs(p.dprime) >= window_dprime
        if r2_pass or dp_pass:
            keep.add(p.key)
    return keep
