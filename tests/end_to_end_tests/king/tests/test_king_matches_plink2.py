"""Compare every KING pair to raw calls (small panels) and a released PLINK 2 binary."""

from __future__ import annotations

import math
import os
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from king_oracle import coalescent as C
from king_oracle import fixture as F
from king_oracle import oracle as O

# Scale series. Excluded by addopts (`not slow and not scale`). Not CI.
# KING_SCALE_LENGTH empty means the documented 2 Mb starting length; pass a
# calibrated length so unrelated kinship sits near zero before a 400k run.
_SCALE_N_DEFAULT = "25000,50000,100000,200000"
_SCALE_SNVS_DEFAULT = 4000
_SCALE_FLOOR_DEFAULT = 0.0442
_SCALE_N400_DEFAULT = 400_000
_SCALE_FLOOR400_DEFAULT = 0.177
_SCALE_TSV_HEADER = (
    "n\tn_variants\tfloor\tempiroar_s\tplink2_s\t"
    "empiroar_rss\tplink2_rss\tretained\tstripes"
)
_GNU_TIME = "/usr/bin/time"
_STRIPES_RE = re.compile(r"stripes=(\d+)")
_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


@pytest.fixture(params=["original", "sparse"], scope="module")
def panel(request, tmp_path_factory: pytest.TempPathFactory) -> F.Fixture:
    work = tmp_path_factory.mktemp(request.param)
    if request.param == "original":
        return F.write_fixture(work)
    return F.write_sparse_fixture(work)


@pytest.fixture(scope="module")
def plink2() -> str:
    try:
        return O.find_plink2()
    except RuntimeError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def empiroar() -> str:
    try:
        binary = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not O.king_subcommand_available(binary):
        pytest.skip("empiroar `king` subcommand is not in --help yet")
    return binary


@pytest.fixture(scope="module")
def roar(panel: F.Fixture, empiroar: str) -> Path:
    out = panel.prefix.with_suffix(".roar")
    O.convert_plink_to_roar(empiroar, panel.prefix, out)
    return out


@pytest.fixture(params=[False, True], ids=["unfiltered", "filtered"], scope="module")
def floor(request, panel: F.Fixture) -> float | None:
    if not request.param:
        return None
    return 0.0442 if panel.sample_ids == F.SAMPLE_IDS else 0.25


@pytest.fixture(scope="module")
def kin0(panel: F.Fixture, plink2: str, floor: float | None) -> Path:
    return O.run_plink2_king_table(
        plink2,
        panel.prefix,
        panel.prefix.parent,
        table_filter=floor,
        out_name=f"ref_{floor}",
    )


@pytest.fixture(scope="module")
def emp_dir(roar: Path, empiroar: str, floor: float | None) -> Path:
    out = roar.parent / f"emp_{floor}"
    O.run_empiroar_king_seconds(empiroar, roar, out, table_filter=floor)
    return out


@pytest.fixture(scope="module")
def truth(panel: F.Fixture) -> O.KingTable:
    return O.genotype_table(panel)


def test_fixture_landmarks(panel: F.Fixture, truth: O.KingTable) -> None:
    if panel.sample_ids == F.SAMPLE_IDS:
        pair = truth.pair(F.IDENT_A, F.IDENT_B)
        assert pair.kinship == 0.5 and pair.nsnp == panel.n_autosomal == 7
        hom = truth.pair(F.HOM_A, F.HOM_B)
        assert hom.hethet == hom.het1_hom2 == hom.het2_hom1 == 0
        assert hom.kinship == -math.inf
        return
    assert len(truth.pairs) == 2145
    assert truth.pair("S00", "S65") == O.KingPair("S00", "S65", 0.25, 58, 6, 31, 7, 6)
    assert truth.pair("S01", "S64") == O.KingPair("S01", "S64", 0.5, 62, 0, 1, 0, 0)
    assert math.isnan(truth.pair("S02", "S03").kinship)
    assert truth.pair("S00", "S02").kinship == -math.inf
    assert truth.pair("S60", "S61").kinship == -0.5


def test_plink2_matches_genotypes(
    kin0: Path, truth: O.KingTable, floor: float | None
) -> None:
    # b.1.5 also prints 0/0 rows at a finite floor.
    expected = O.KingTable(
        tuple(
            p
            for p in truth.pairs
            if floor is None or math.isnan(p.kinship) or p.kinship >= floor
        )
    )
    O.assert_king_table(O.parse_kin0(kin0), expected, printed=True)


def test_empiroar_matches_genotypes(
    emp_dir: Path, truth: O.KingTable, floor: float | None
) -> None:
    expected = O.KingTable(
        tuple(p for p in truth.pairs if floor is None or p.kinship >= floor)
    )
    O.assert_king_table(O.load_empiroar_king_table(emp_dir), expected)


def test_polars_comparison(kin0: Path, emp_dir: Path, floor: float | None) -> None:
    result = O.compare_king_tables_polars(kin0, emp_dir, filtered=floor is not None)
    assert result["emp_only"] == result["plink_only"] == result["n_mismatch"] == 0, (
        result
    )


@pytest.mark.parametrize("n_variants", [8191, 8192, 8193])
def test_filtered_dense_counts_across_lane_boundary(
    tmp_path: Path, n_variants: int, plink2: str, empiroar: str
) -> None:
    panel = F.write_dense_fixture(tmp_path, n_variants)
    floor = 0.25
    expected = O.KingTable(
        tuple(p for p in O.genotype_table(panel).pairs if p.kinship >= floor)
    )
    assert expected.pair("A", "B") == O.KingPair(
        "A", "B", 0.5, n_variants, 0, n_variants, 0, 0
    )
    ref = O.run_plink2_king_table(plink2, panel.prefix, tmp_path, table_filter=floor)
    O.assert_king_table(O.parse_kin0(ref), expected, printed=True)

    roar = tmp_path / "cohort.roar"
    O.convert_plink_to_roar(empiroar, panel.prefix, roar)
    actual = O.run_empiroar_king(empiroar, roar, tmp_path / "out", table_filter=floor)
    O.assert_king_table(actual, expected)


def test_oracles_reject_corrupt_pairs(tmp_path: Path) -> None:
    """Reordering IIDs is valid only when their mixed counts travel with them."""
    ref = tmp_path / "ref.kin0"
    ref.write_text(
        "#IID1\tIID2\tNSNP\tHETHET\tIBS0\tHET1_HOM2\tHET2_HOM1\tKINSHIP\n"
        "B\tA\t6\t3\t0\t1\t2\t0.3125\nC\tA\t6\t3\t0\t0\t0\t0.5\n"
    )
    expected = O.parse_kin0(ref)
    first, second = [p.oriented() for p in expected.pairs]
    flipped = replace(first, het1_hom2=first.het2_hom1, het2_hom1=first.het1_hom2)
    for rows, reason, metric in (
        ((first,), "missing pairs", "plink_only"),
        ((flipped, second), "counts", "n_mismatch"),
    ):
        with pytest.raises(AssertionError, match=reason):
            O.assert_king_table(O.KingTable(rows), expected)
        out = tmp_path / "bad.parquet"
        pl.DataFrame(rows).write_parquet(out)
        for filtered in (False, True):
            assert (
                O.compare_king_tables_polars(ref, out, filtered=filtered)[metric] == 1
            )
    duplicate = (first, second, expected.pairs[0])
    with pytest.raises(AssertionError, match="duplicate"):
        O.assert_king_table(O.KingTable(duplicate), expected)
    pl.DataFrame(duplicate).write_parquet(out)
    with pytest.raises(pl.exceptions.ComputeError, match="1:1"):
        O.compare_king_tables_polars(ref, out, filtered=False)
    pl.DataFrame([first, second]).drop("ibs0").write_parquet(out)
    with pytest.raises(ValueError, match="missing required KING column ibs0"):
        O.load_empiroar_king_table(out)


@pytest.mark.slow
def test_empiroar_coalescent_king_matches_plink2(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Same BED, two KING implementations, floor 0.0442, non-NaN pair set.

    Genotypes come from tskit ``write_vcf`` (msprime draw). plink2 writes the
    BED; both KING runs read that matrix. Skips if msprime cannot be imported.
    A skip is not a pass.
    """
    skip_reason = C.msprime_import_error()
    if skip_reason is not None:
        print(skip_reason)
        pytest.skip(skip_reason)

    try:
        plink2 = O.find_plink2()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    try:
        empiroar = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not O.king_subcommand_available(empiroar):
        pytest.skip("empiroar `king` subcommand is not in --help yet")

    work = tmp_path_factory.mktemp("king_coalescent")
    fx = C.generate_bed(work / "fixture", plink2)
    floor = 0.0442

    kin0, plink2_s = O.run_plink2_king_table_timed(
        plink2,
        fx.prefix,
        work,
        table_filter=floor,
        out_name="plink2_king_coalescent",
    )

    roar = work / "cohort.roar"
    O.convert_plink_to_roar(empiroar, fx.prefix, roar)
    emp_dir = work / "empiroar_king_coalescent"
    empiroar_s = O.run_empiroar_king_seconds(
        empiroar, roar, emp_dir, table_filter=floor
    )
    compared = O.compare_king_tables_polars(kin0, emp_dir, filtered=True)

    n_possible = fx.n_samples * (fx.n_samples - 1) // 2
    n_retained = int(compared["plink_expected"])
    assert n_retained >= 1, (
        f"coalescent fixture kept zero pairs at floor {floor}; "
        "increase relatedness (smaller Ne or more families), do not lower the floor."
    )
    assert n_retained < n_possible, (
        f"every pair was retained at floor {floor}; the floor was not exercised."
    )
    assert compared["emp_only"] == 0 and compared["plink_only"] == 0, (
        f"non-NaN pair sets differ at floor {floor}: "
        f"empiroar-only={compared['emp_only']} "
        f"plink2-non-NaN-only={compared['plink_only']}"
    )
    print(
        f"n={fx.n_samples} n_variants={fx.n_variants} retained_pairs={n_retained} "
        f"mismatched_pairs={compared['n_mismatch']} empiroar_s={empiroar_s:.4f} "
        f"plink2_s={plink2_s:.4f} seed={fx.seed}"
    )
    assert compared["n_mismatch"] == 0, (
        f"{compared['n_mismatch']} mismatched pairs of {n_retained}: "
        + "; ".join(compared["examples"])
    )


@pytest.mark.scale
def test_scale_series_matches_plink2(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Same BED, two KING implementations, across a sample-size series.

    Env: ``KING_SCALE_N`` (default ``25000,50000,100000,200000``),
    ``KING_SCALE_SNVS`` (default 4000), ``KING_SCALE_LENGTH`` (empty = 2 Mb
    starting length; pass a calibrated length), ``KING_SCALE_FLOOR`` (default
    0.0442), ``KING_MEMORY_MIB`` (optional ``--king-memory-mib``),
    ``KING_SCALE_TSV`` (optional TSV path; otherwise the line is printed).

    Not part of a default or CI run. A 400k VCF is tens of GB; point pytest
    tmp at a volume with space.
    """
    ns = _parse_scale_ns(os.environ.get("KING_SCALE_N", _SCALE_N_DEFAULT))
    target_snvs = _parse_positive_int(
        os.environ.get("KING_SCALE_SNVS", str(_SCALE_SNVS_DEFAULT)), "KING_SCALE_SNVS"
    )
    sequence_length = _parse_optional_length(os.environ.get("KING_SCALE_LENGTH", ""))
    floor = _parse_positive_float(
        os.environ.get("KING_SCALE_FLOOR", str(_SCALE_FLOOR_DEFAULT)),
        "KING_SCALE_FLOOR",
    )
    memory_mib = _parse_optional_mib(os.environ.get("KING_MEMORY_MIB"))
    _run_scale_points(
        tmp_path_factory,
        "king_scale",
        ns,
        target_snvs=target_snvs,
        sequence_length=sequence_length,
        floor=floor,
        memory_mib=memory_mib,
    )


@pytest.mark.scale
def test_scale_400k_first_degree(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """400k samples at a first-degree floor, small variant count.

    The floor does not change compute; it limits output so a 400k run can be
    compared exactly without emitting billions of rows. Env:
    ``KING_SCALE_N400`` (default 400000), ``KING_SCALE_SNVS`` (default 4000),
    ``KING_SCALE_LENGTH`` (empty = 2 Mb starting length), ``KING_SCALE_FLOOR400``
    (default 0.177), ``KING_MEMORY_MIB``, ``KING_SCALE_TSV``.
    """
    n = _parse_positive_int(
        os.environ.get("KING_SCALE_N400", str(_SCALE_N400_DEFAULT)), "KING_SCALE_N400"
    )
    target_snvs = _parse_positive_int(
        os.environ.get("KING_SCALE_SNVS", str(_SCALE_SNVS_DEFAULT)), "KING_SCALE_SNVS"
    )
    sequence_length = _parse_optional_length(os.environ.get("KING_SCALE_LENGTH", ""))
    floor = _parse_positive_float(
        os.environ.get("KING_SCALE_FLOOR400", str(_SCALE_FLOOR400_DEFAULT)),
        "KING_SCALE_FLOOR400",
    )
    memory_mib = _parse_optional_mib(os.environ.get("KING_MEMORY_MIB"))
    _run_scale_points(
        tmp_path_factory,
        "king_scale_400k",
        [n],
        target_snvs=target_snvs,
        sequence_length=sequence_length,
        floor=floor,
        memory_mib=memory_mib,
    )


def _run_scale_points(
    tmp_path_factory: pytest.TempPathFactory,
    work_prefix: str,
    ns: list[int],
    *,
    target_snvs: int,
    sequence_length: int,
    floor: float,
    memory_mib: int | None,
) -> None:
    skip_reason = C.msprime_import_error()
    if skip_reason is not None:
        print(skip_reason)
        pytest.skip(skip_reason)
    try:
        plink2 = O.find_plink2()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    try:
        empiroar = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if not O.king_subcommand_available(empiroar):
        pytest.skip("empiroar `king` subcommand is not in --help yet")

    tsv_path = os.environ.get("KING_SCALE_TSV", "").strip()
    wrote_header = bool(tsv_path) and _tsv_has_header(Path(tsv_path))
    for n in ns:
        work = tmp_path_factory.mktemp(f"{work_prefix}_{n}")
        spec = C.CoalescentSpec(
            n_samples=n,
            sequence_length=sequence_length,
            target_snvs=target_snvs,
            n_families=C.families_for_scale(n),
        )
        fx = C.generate_bed(work / "fixture", plink2, spec)
        kin0, plink_timing = _run_plink2_king_timed_rss(
            plink2,
            fx.prefix,
            work,
            table_filter=floor,
            out_name=f"plink2_king_scale_{n}",
        )
        roar = work / "cohort.roar"
        O.convert_plink_to_roar(empiroar, fx.prefix, roar)
        emp_dir = work / f"empiroar_king_scale_{n}"
        emp_timing = _run_empiroar_king_timed_rss(
            empiroar,
            roar,
            emp_dir,
            table_filter=floor,
            memory_mib=memory_mib,
        )
        compared = O.compare_king_tables_polars(kin0, emp_dir, filtered=True)
        n_possible = fx.n_samples * (fx.n_samples - 1) // 2
        n_retained = int(compared["plink_expected"])
        assert n_retained >= 1, (
            f"n={n} kept zero pairs at floor {floor}; "
            "increase relatedness, do not lower the floor."
        )
        assert n_retained < n_possible, (
            f"n={n} retained every pair at floor {floor}; the floor was not exercised."
        )
        assert compared["emp_only"] == 0 and compared["plink_only"] == 0, (
            f"non-NaN pair sets differ at n={n} floor {floor}: "
            f"empiroar-only={compared['emp_only']} "
            f"plink2-non-NaN-only={compared['plink_only']}"
        )
        assert compared["n_mismatch"] == 0, (
            f"n={n}: {compared['n_mismatch']} mismatched pairs of {n_retained}: "
            + "; ".join(compared["examples"])  # type: ignore[arg-type]
        )
        line = _scale_tsv_line(
            n=fx.n_samples,
            n_variants=fx.n_variants,
            floor=floor,
            empiroar_s=emp_timing.seconds,
            plink2_s=plink_timing.seconds,
            empiroar_rss=emp_timing.rss_kib,
            plink2_rss=plink_timing.rss_kib,
            retained=n_retained,
            stripes=emp_timing.stripes,
        )
        print(line)
        if tsv_path:
            wrote_header = _append_scale_tsv(Path(tsv_path), line, wrote_header)


class _TimedRun:
    """Wall seconds plus optional GNU time RSS (KiB) and captured streams."""

    def __init__(
        self,
        seconds: float,
        rss_kib: int | None,
        stripes: int | None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.seconds = seconds
        self.rss_kib = rss_kib
        self.stripes = stripes
        self.stdout = stdout
        self.stderr = stderr

    def with_stripes(self, stripes: int | None) -> _TimedRun:
        return _TimedRun(self.seconds, self.rss_kib, stripes, self.stdout, self.stderr)


def _run_plink2_king_timed_rss(
    plink2_bin: str,
    fixture_prefix: Path,
    work: Path,
    *,
    table_filter: float,
    out_name: str,
) -> tuple[Path, _TimedRun]:
    out = work / out_name
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--make-king-table",
        "counts",
        "cols=+ibs1",
        "--king-table-filter",
        str(table_filter),
        "--out",
        str(out),
    ]
    timing = _run_timed(cmd)
    kin0 = Path(f"{out}.kin0")
    if not kin0.is_file():
        raise RuntimeError(f"plink2 did not write {kin0}")
    return kin0, timing


def _run_empiroar_king_timed_rss(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float,
    memory_mib: int | None,
) -> _TimedRun:
    help_text = _king_help(empiroar_bin)
    cmd = _empiroar_king_cmd(
        empiroar_bin, roar_in, output, table_filter=table_filter, help_text=help_text
    )
    if memory_mib is not None:
        cmd.extend(["--king-memory-mib", str(memory_mib)])
    env = os.environ.copy()
    # Pin INFO so the caller's process log level cannot hide the stripes= line.
    env["EMPIROAR_LOG_LEVEL"] = "INFO"
    timing = _run_timed(cmd, env=env)
    text = f"{timing.stdout}\n{timing.stderr}"
    found = _STRIPES_RE.findall(text)
    stripes = int(found[-1]) if found else None
    return timing.with_stripes(stripes)


def _king_help(empiroar_bin: str) -> str:
    proc = subprocess.run(
        [empiroar_bin, "king", "--help"], capture_output=True, text=True
    )
    return f"{proc.stdout}\n{proc.stderr}"


def _empiroar_king_cmd(
    empiroar_bin: str,
    roar_in: Path,
    output: Path,
    *,
    table_filter: float,
    help_text: str,
) -> list[str]:
    """Same invocation as the slow test, built here so RSS can wrap the process."""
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
    if not re.search(r"--king-table-filter\b", help_text):
        raise RuntimeError("empiroar king --help has no --king-table-filter")
    cmd.extend(["--king-table-filter", str(table_filter)])
    return cmd


def _run_timed(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
) -> _TimedRun:
    """Wall time, plus GNU ``/usr/bin/time -v`` RSS when that binary exists.

    Missing ``time -v`` is not a failure: RSS stays blank and wall time is
    still recorded. The wrapped command's own failure still fails the test.
    """
    if _gnu_time_verbose_available():
        wrapped = [_GNU_TIME, "-v", *cmd]
        t0 = time.perf_counter()
        proc = subprocess.run(
            wrapped, capture_output=True, text=True, env=env, check=False
        )
        seconds = time.perf_counter() - t0
        rss = _parse_rss_kib(proc.stderr)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        return _TimedRun(seconds, rss, None, proc.stdout, proc.stderr)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    return _TimedRun(time.perf_counter() - t0, None, None, proc.stdout, proc.stderr)


def _gnu_time_verbose_available() -> bool:
    time_bin = Path(_GNU_TIME)
    return time_bin.is_file() and os.access(time_bin, os.X_OK)


def _parse_rss_kib(stderr: str) -> int | None:
    match = _RSS_RE.search(stderr)
    if match is None:
        return None
    return int(match.group(1))


def _scale_tsv_line(
    *,
    n: int,
    n_variants: int,
    floor: float,
    empiroar_s: float,
    plink2_s: float,
    empiroar_rss: int | None,
    plink2_rss: int | None,
    retained: int,
    stripes: int | None,
) -> str:
    return (
        f"{n}\t{n_variants}\t{floor}\t{empiroar_s:.4f}\t{plink2_s:.4f}\t"
        f"{_blank_int(empiroar_rss)}\t{_blank_int(plink2_rss)}\t{retained}\t"
        f"{_blank_int(stripes)}"
    )


def _tsv_has_header(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open(encoding="utf-8") as handle:
        return handle.readline().startswith("n\t")


def _append_scale_tsv(path: Path, line: str, wrote_header: bool) -> bool:
    """Append one point. A new file gets the header; an existing file does not."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        if not wrote_header:
            handle.write(_SCALE_TSV_HEADER + "\n")
        handle.write(line + "\n")
    return True


def _blank_int(value: int | None) -> str:
    return "" if value is None else str(value)


def _parse_scale_ns(raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("KING_SCALE_N is empty")
    return [_parse_positive_int(part, "KING_SCALE_N") for part in parts]


def _parse_optional_length(raw: str) -> int:
    text = raw.strip()
    if not text:
        return C.SEQUENCE_LENGTH
    return _parse_positive_int(text, "KING_SCALE_LENGTH")


def _parse_optional_mib(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return _parse_positive_int(raw.strip(), "KING_MEMORY_MIB")


def _parse_positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _parse_positive_float(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return value


def _unordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _id_mapping_message(
    sample_ids: tuple[str, ...], plink: O.KingTable, emp: O.KingTable
) -> str:
    """Describe how each tool's IID relates to the VCF/FAM sample id."""
    plink_ids = {p.iid1 for p in plink.pairs} | {p.iid2 for p in plink.pairs}
    emp_ids = {p.iid1 for p in emp.pairs} | {p.iid2 for p in emp.pairs}
    fam = set(sample_ids)
    if plink_ids <= fam and emp_ids <= fam and plink_ids == emp_ids:
        return (
            "IID mapping: identity; plink2 --double-id and empiroar both wrote "
            "the tskit individual / FAM IID (fid=iid=sample id)"
        )
    return (
        f"IID mapping: fixture sample ids are tskit individual names "
        f"(e.g. {sample_ids[:3]}); plink2 IID set example={sorted(plink_ids)[:3]}; "
        f"empiroar IID set example={sorted(emp_ids)[:3]}. "
        f"plink2 .fam FID/IID may be those names; empiroar uses the FAM IID for "
        f"both fid and iid when the roar sample id has no space/tab."
    )
