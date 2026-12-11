"""Locate tools, run PLINK 2.0 / empiroar KING tables, and parse pairs.

PLINK 2 is invoked as a released binary. The estimator checked here is the
between-family KING-robust statistic as printed in that binary's ``.kin0``
under ``--make-king-table counts`` (Manichaikul et al., *Bioinformatics*
2010, plus the observed table). Autosomes only; pedigree is ignored.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import polars as pl

from king_oracle.fixture import Fixture

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEFAULT_PLINK2 = _REPO_ROOT / "tests" / "end_to_end_tests" / "external_bins" / "plink2"

_IID1_NAMES = ("IID1", "iid1", "id1", "sample1", "sample_id_1")
_IID2_NAMES = ("IID2", "iid2", "id2", "sample2", "sample_id_2")
_KINSHIP_NAMES = ("KINSHIP", "kinship", "king", "king_robust")
_NSNP_NAMES = ("NSNP", "nsnp", "n_snp", "nsnps")
_IBS0_NAMES = ("IBS0", "ibs0")
_HETHET_NAMES = ("HETHET", "hethet", "het_het")
_HET1_NAMES = ("HET1_HOM2", "het1_hom2", "het1hom2")
_HET2_NAMES = ("HET2_HOM1", "het2_hom1", "het2hom1")


@dataclass(frozen=True)
class KingPair:
    """One off-diagonal KING-table row."""

    iid1: str
    iid2: str
    kinship: float
    nsnp: int
    ibs0: int
    hethet: int
    het1_hom2: int
    het2_hom1: int

    def oriented(self) -> KingPair:
        """Bind mixed counts to the lexical IID order, not to table row order."""
        if self.iid1 <= self.iid2:
            return self
        return KingPair(
            self.iid2,
            self.iid1,
            self.kinship,
            self.nsnp,
            self.ibs0,
            self.hethet,
            self.het2_hom1,
            self.het1_hom2,
        )


@dataclass(frozen=True)
class KingTable:
    """Parsed pairwise KING table."""

    pairs: tuple[KingPair, ...]

    def pair(self, a: str, b: str) -> KingPair:
        """Return the row whose IIDs are ``{a, b}`` (either orientation)."""
        want = {a, b}
        for p in self.pairs:
            if {p.iid1, p.iid2} == want:
                return p
        raise KeyError(f"pair {a},{b} not in KING table")


def find_plink2() -> str:
    """Locate PLINK 2.0: ``$PLINK2``, default external_bins path, then PATH."""
    env = os.environ.get("PLINK2")
    if env and Path(env).is_file():
        return env
    if _DEFAULT_PLINK2.is_file():
        return str(_DEFAULT_PLINK2)
    found = shutil.which("plink2")
    if found:
        return found
    raise RuntimeError(
        f"PLINK 2.0 not found. Place it at {_DEFAULT_PLINK2}, "
        "set $PLINK2, or add plink2 to PATH."
    )


def find_empiroar() -> str:
    """Locate the empiroar CLI: ``$EMPIROAR_BIN``, then ``target/debug/empiroar``."""
    env = os.environ.get("EMPIROAR_BIN")
    if env and Path(env).is_file():
        return env
    debug = _REPO_ROOT / "target" / "debug" / "empiroar"
    if debug.is_file():
        return str(debug)
    raise RuntimeError(
        "empiroar CLI not found. Build it "
        "(cargo build -p empiroar-cli --bin empiroar) or set $EMPIROAR_BIN."
    )


def king_subcommand_available(empiroar_bin: str) -> bool:
    """True if ``empiroar --help`` lists a ``king`` subcommand."""
    proc = subprocess.run([empiroar_bin, "--help"], capture_output=True, text=True)
    text = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or not text.strip():
        proc = subprocess.run([empiroar_bin], capture_output=True, text=True)
        text = f"{proc.stdout}\n{proc.stderr}"
    for line in text.splitlines():
        token = line.strip().split()
        if token and token[0] == "king":
            return True
    return False


def convert_plink_to_roar(
    empiroar_bin: str, fixture_prefix: Path, roar_out: Path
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
        "--ref-from-id",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def kinship_from_counts(
    ibs0: float,
    hethet: float,
    het1_hom2: float,
    het2_hom1: float,
) -> float:
    """Between-family KING-robust kinship from jointly-called class counts.

    Observed on PLINK 2.0 ``.kin0`` with the ``counts`` modifier:

    ``0.5 - (4*IBS0 + HET1_HOM2 + HET2_HOM1) / (4 * (HETHET + min(HET1_HOM2, HET2_HOM1)))``

    A zero denominator gives NaN for 0/0, and -inf otherwise.
    """
    denom = hethet + min(het1_hom2, het2_hom1)
    numerator = 4 * ibs0 + het1_hom2 + het2_hom1
    if denom == 0:
        return math.nan if numerator == 0 else -math.inf
    return 0.5 - numerator / (4 * denom)


def genotype_table(fx: Fixture) -> KingTable:
    """Count from original autosomal calls, independently of BED and both tables."""
    pairs = []
    for i, j in combinations(range(len(fx.sample_ids)), 2):
        nsnp = ibs0 = hh = h1 = h2 = 0
        for calls in fx.autosomal_calls:
            a, b = calls[i], calls[j]
            if a is None or b is None:
                continue
            nsnp += 1
            ibs0 += abs(a - b) == 2
            hh += a == b == 1
            h1 += a == 1 and b != 1
            h2 += b == 1 and a != 1
        kin = kinship_from_counts(ibs0, hh, h1, h2)
        pairs.append(
            KingPair(fx.sample_ids[i], fx.sample_ids[j], kin, nsnp, ibs0, hh, h1, h2)
        )
    return KingTable(tuple(pairs))


def assert_king_table(
    actual: KingTable, expected: KingTable, *, printed: bool = False
) -> None:
    """Compare every pair once, with all counts required and oriented by IID."""

    def by_key(table: KingTable) -> dict[tuple[str, str], KingPair]:
        rows = {}
        for row in table.pairs:
            row = row.oriented()
            key = row.iid1, row.iid2
            assert row.iid1 != row.iid2 and key not in rows, (
                f"self/duplicate pair {key}"
            )
            rows[key] = row
        return rows

    observed, wanted = by_key(actual), by_key(expected)
    assert observed.keys() == wanted.keys(), (
        f"missing pairs={sorted(wanted.keys() - observed.keys())[:8]}, "
        f"unexpected pairs={sorted(observed.keys() - wanted.keys())[:8]}"
    )
    for key, w in wanted.items():
        a = observed[key]
        assert (a.nsnp, a.ibs0, a.hethet, a.het1_hom2, a.het2_hom1) == (
            w.nsnp,
            w.ibs0,
            w.hethet,
            w.het1_hom2,
            w.het2_hom1,
        ), f"counts for {key}: {a} != {w}"
        assert kinship_close(a.kinship, w.kinship, printed=printed), (
            f"kinship for {key}: {a.kinship} != {w.kinship}"
        )


def compare_king_tables_polars(
    kin0: Path,
    empiroar_output: Path,
    *,
    filtered: bool,
) -> dict[str, object]:
    """Compare complete one-to-one tables, except PLINK's NaN rows at a floor."""
    plink = _canonical_frame(_plink_frame(kin0))
    emp = _canonical_frame(_empiroar_frame(empiroar_output))
    joined = plink.join(
        emp,
        on=["lo", "hi"],
        how="full",
        coalesce=False,
        suffix="_e",
        validate="1:1",
    )
    # A finite floor excludes NaN in empiroar; PLINK may still print it.
    # Keep these keys in the uniqueness check, and reject any empiroar counterpart.
    ignore = pl.col("kinship").is_nan().fill_null(False) & pl.lit(filtered)
    plink_only = joined.filter(pl.col("lo_e").is_null() & ~ignore).height
    emp_only = joined.filter(
        pl.col("lo_e").is_not_null() & (pl.col("lo").is_null() | ignore)
    ).height
    both = joined.filter(
        pl.col("lo").is_not_null() & pl.col("lo_e").is_not_null() & ~ignore
    )
    printed, precise = pl.col("kinship"), pl.col("kinship_e")
    # PLINK prints six significant digits, not six decimal places.
    slack = 0.5 * pl.lit(10.0).pow(precise.abs().log10().floor() - 5) + 1e-12
    kin_ok = (printed == precise) | (
        printed.is_finite() & precise.is_finite() & ((printed - precise).abs() <= slack)
    )
    bad = both.filter(
        ~kin_ok
        | pl.any_horizontal(pl.col(c) != pl.col(c + "_e") for c in _COUNT_COLUMNS)
    )
    return {
        "plink_expected": plink.filter(~ignore).height,
        "empiroar": emp.height,
        "emp_only": emp_only,
        "plink_only": plink_only,
        "n_mismatch": bad.height,
        "examples": [str(row) for row in bad.head(8).iter_rows(named=True)],
    }


_COUNT_COLUMNS = ("nsnp", "ibs0", "hethet", "het1_hom2", "het2_hom1")
_COLUMN_NAMES = {
    "iid1": _IID1_NAMES,
    "iid2": _IID2_NAMES,
    "kinship": _KINSHIP_NAMES,
    "nsnp": _NSNP_NAMES,
    "ibs0": _IBS0_NAMES,
    "hethet": _HETHET_NAMES,
    "het1_hom2": _HET1_NAMES,
    "het2_hom1": _HET2_NAMES,
}


def _counts_frame(df: pl.DataFrame) -> pl.DataFrame:
    columns = {n.lstrip("#").lower(): n for n in df.columns}
    projection = []
    for name, aliases in _COLUMN_NAMES.items():
        src = next((columns[a.lower()] for a in aliases if a.lower() in columns), None)
        if src is None:
            raise ValueError(f"missing required KING column {name}: {df.columns}")
        projection.append(pl.col(src).alias(name))
    df = df.select(projection)
    if any(df.null_count().row(0)):
        raise ValueError("null in required KING column")
    if any(not df.schema[c].is_integer() for c in _COUNT_COLUMNS):
        raise ValueError(f"expected integer KING counts: {df.schema}")
    return df


def _canonical_frame(df: pl.DataFrame) -> pl.DataFrame:
    if df.filter(pl.col("iid1") == pl.col("iid2")).height:
        raise ValueError("self pair in KING table")
    first = pl.col("iid1") < pl.col("iid2")

    def ordered(a: str, b: str, name: str) -> pl.Expr:
        return pl.when(first).then(pl.col(a)).otherwise(pl.col(b)).alias(name)

    return df.select(
        ordered("iid1", "iid2", "lo"),
        ordered("iid2", "iid1", "hi"),
        "kinship",
        "nsnp",
        "ibs0",
        "hethet",
        ordered("het1_hom2", "het2_hom1", "het1_hom2"),
        ordered("het2_hom1", "het1_hom2", "het2_hom1"),
    )


def _plink_frame(path: Path) -> pl.DataFrame:
    with path.open() as stream:
        header = stream.readline().rstrip().split("\t")
    # Force IID strings (leading zeros matter) even on an all-numeric panel.
    types = {c: pl.Int64 for name in _COUNT_COLUMNS for c in _COLUMN_NAMES[name]}
    types.update(dict.fromkeys(_KINSHIP_NAMES, pl.Float64))
    schema = {c: types.get(c.lstrip("#"), pl.String) for c in header}
    return _counts_frame(pl.read_csv(path, separator="\t", schema=schema))


def _empiroar_frame(output: Path) -> pl.DataFrame:
    shards = sorted(output.rglob("*.parquet")) if output.is_dir() else [output]
    if not shards:
        raise RuntimeError(f"no KING parquet under {output}")
    return _counts_frame(pl.read_parquet(shards))


def kinship_close(a: float, b: float, *, printed: bool = False) -> bool:
    """Match NaN only to NaN; allow text rounding only when comparing .kin0."""
    if not math.isfinite(a) or not math.isfinite(b):
        return a == b or (math.isnan(a) and math.isnan(b))
    tol = 1e-12
    if printed and b:
        tol += 0.5 * 10 ** (math.floor(math.log10(abs(b))) - 5)
    return abs(a - b) <= tol


def run_plink2_king_table(
    plink2_bin: str,
    fixture_prefix: Path,
    work: Path,
    *,
    table_filter: float | None = None,
    out_name: str = "plink2_king",
) -> Path:
    """``plink2 --bfile --make-king-table counts cols=+ibs1 --out``.

    Default ``.kin0`` columns omit ``ibs1`` (``HET1_HOM2`` / ``HET2_HOM1``).
    ``cols=+ibs1`` adds those count columns so the printed kinship can be
    checked against the observed estimator.
    """
    out = work / out_name
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--make-king-table",
        "counts",
        "cols=+ibs1",
        "--out",
        str(out),
    ]
    if table_filter is not None:
        cmd.extend(["--king-table-filter", str(table_filter)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    kin0 = Path(f"{out}.kin0")
    if not kin0.is_file():
        raise RuntimeError(f"plink2 did not write {kin0}")
    return kin0


def run_plink2_king_table_timed(
    plink2_bin: str,
    fixture_prefix: Path,
    work: Path,
    *,
    table_filter: float | None = None,
    out_name: str = "plink2_king",
) -> tuple[Path, float]:
    """Like :func:`run_plink2_king_table`, plus wall seconds for the binary."""
    t0 = time.perf_counter()
    kin0 = run_plink2_king_table(
        plink2_bin,
        fixture_prefix,
        work,
        table_filter=table_filter,
        out_name=out_name,
    )
    return kin0, time.perf_counter() - t0


def parse_kin0(path: Path) -> KingTable:
    """Parse a tab-delimited ``.kin0`` (header may start with ``#``)."""
    return _small_table(_plink_frame(path))


def _small_table(df: pl.DataFrame) -> KingTable:
    return KingTable(tuple(KingPair(**row) for row in df.iter_rows(named=True)))


def run_empiroar_king(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float | None = None,
) -> KingTable:
    """Run ``empiroar king --make-king-table --counts`` and parse the table.

    ``--counts`` matches PLINK's ``counts`` modifier. If the CLI help exposes
    ``--king-table-counts`` instead, that flag is used. ``--write-mode
    overwrite`` is added when help lists it.
    """
    cmd = _empiroar_king_cmd(empiroar_bin, roar_in, output, table_filter=table_filter)
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return load_empiroar_king_table(output)


def run_empiroar_king_seconds(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float | None = None,
) -> float:
    """Wall seconds for ``empiroar king``. The caller parses the parquet itself."""
    cmd = _empiroar_king_cmd(empiroar_bin, roar_in, output, table_filter=table_filter)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return time.perf_counter() - t0


def run_empiroar_king_timed(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float | None = None,
) -> tuple[KingTable, float]:
    """Like :func:`run_empiroar_king`, plus wall seconds for the CLI (not parse)."""
    cmd = _empiroar_king_cmd(empiroar_bin, roar_in, output, table_filter=table_filter)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    return load_empiroar_king_table(output), seconds


def _empiroar_king_cmd(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float | None,
) -> list[str]:
    help_proc = subprocess.run(
        [empiroar_bin, "king", "--help"], capture_output=True, text=True
    )
    help_text = f"{help_proc.stdout}\n{help_proc.stderr}"
    counts_flag = "--counts"
    if re.search(r"--king-table-counts\b", help_text) and not re.search(
        r"--counts\b", help_text
    ):
        counts_flag = "--king-table-counts"
    cmd = [
        empiroar_bin,
        "king",
        "--genetic-data",
        str(roar_in),
        "--output",
        str(output),
        "--make-king-table",
        counts_flag,
    ]
    if re.search(r"--write-mode\b", help_text):
        cmd.extend(["--write-mode", "overwrite"])
    if table_filter is not None:
        if not re.search(r"--king-table-filter\b", help_text):
            raise RuntimeError("empiroar king --help has no --king-table-filter")
        cmd.extend(["--king-table-filter", str(table_filter)])
    return cmd


def load_empiroar_king_table(output: Path) -> KingTable:
    """Load an empiroar KING table from parquet under ``output``, or a ``.kin0``."""
    kin0_candidates = [
        output if output.suffix == ".kin0" else None,
        Path(f"{output}.kin0"),
        output / "king.kin0" if output.is_dir() else None,
    ]
    if output.is_dir():
        kin0_candidates.extend(sorted(output.rglob("*.kin0")))
    for cand in kin0_candidates:
        if cand is not None and cand.is_file():
            return parse_kin0(cand)

    return _small_table(_empiroar_frame(output))
