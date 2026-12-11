"""PLINK -> ROAR -> VCF -> ROAR round trip through the real ``empiroar`` binary.

Drives the three legs as genuine OS processes so the ``--to vcf`` / ``--from vcf``
CLI surface is covered end to end -- argument parsing, the mode matrix, and the
generated argv included -- not just the library entry points.

Why the assertions look the way they do
---------------------------------------
The obvious round-trip checks cannot catch the failure that matters. Minor-allele
encoding recomputes ``encoded_allele_flip`` from allele counts on every ingest, so
if the export half stopped undoing the storage orientation, re-ingesting the
inverted VCF re-derives a self-consistent dataset: the serialized genotype blobs
come back byte-identical and ``VCF_1 == VCF_2`` holds too, while every call in an
ALT-major row is ``2 - truth``. That was confirmed by experiment.

So the load-bearing assertion is the **literal GT table** below, hand-computed
from the ``.bed`` bytes, plus a literal ``encoded_allele_flip`` per row. Variant
``chr1:1100`` is the only ALT-major site and therefore the only row an orientation
bug can invert -- a fixture without one passes while completely broken, which is
why ``_write_mini_plink`` from the concurrent-convert module is not reused here
(2 samples, no ALT-major row).

Per-leg wall-clock is printed rather than asserted: at 3 variants a threshold
would measure process startup, not throughput. Run with ``-s`` to see it.

The second test in this file covers the other half of the ingest surface: a
multi-shard ``--vcf-glob`` over the committed cohort in
``tests/end_to_end_tests/data/inputs/vcf_fixtures``. The round trip above only
ever ingests a single shard, so shard concatenation, cross-shard ordinal
assignment, and the multiallelic split reach the CLI nowhere else. The tests
after it pin how that cohort's hard calls are made: every header declares
``DS`` and ``GP``, so ``--hard-calls`` is required, and a rule whose field some
record lacks is refused before anything is written.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time
from typing import Any

import pytest

from empiroar.core import ConvertConfig

from empiroar.testkit.core.cli_argv import argv
from empiroar.testkit.core.invokers import (
    CliProcessResult,
    run_convert_processes_concurrently,
)


def _from(input_format: str) -> dict[str, Any]:
    """``{"from": input_format}``, typed so pyright stays quiet.

    ``from`` is a Python keyword, so the generated ``ConvertConfig`` cannot expose it
    as a named parameter and it is reachable only by dict unpacking. The ``Any`` value
    type is load-bearing: unpacking a ``dict[str, str]`` makes pyright assume *every*
    parameter the call does not pass explicitly might receive that ``str``, which it
    reports once per parameter — 50 errors for a five-argument call.
    """
    return {"from": input_format}


_WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parents[3]
_EMPIROAR_BIN = _WORKSPACE_ROOT / "target" / "debug" / "empiroar"

# Volatile metadata.json fields that differ between any two runs.
_VOLATILE_METADATA_FIELDS = ("last_updated_utc", "duration_seconds")

_PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])

# 4 samples x 3 variants. ``.bed`` packs 2 bits per sample, sample ``i`` in bits
# ``2i..2i+1``; PLINK codes are 0b00 hom-A1, 0b01 missing, 0b10 het, 0b11 hom-A2.
# With the default no-reference orientation (A1=ALT, A2=REF):
#
#   pos 1000 = 0xFB -> 11 10 11 11 -> hom-REF het hom-REF hom-REF (1 ALT of 8)
#   pos 1100 = 0xE0 -> 00 00 10 11 -> hom-ALT hom-ALT het hom-REF (5 ALT of 8)
#   pos 1200 = 0xE4 -> 00 01 10 11 -> hom-ALT missing het hom-REF (3 ALT of 6)
#
# Only 1100 is ALT-major, so only 1100 is stored flipped. 1200 is an exact 3-vs-3
# tie, pinning the tie-break to "not flipped".
_MINI_BED_VARIANT_BYTES = bytes([0xFB, 0xE0, 0xE4])

# The exported records, hand-computed from the bytes above. Dropping the export's
# orientation undo turns row 1100 into ``0/0 0/0 0/1 1/1``.
_EXPECTED_VCF_RECORDS = [
    "chr1\t1000\tchr1:1000:G:A\tG\tA\t.\t.\t.\tGT\t0/0\t0/1\t0/0\t0/0",
    "chr1\t1100\tchr1:1100:T:C\tT\tC\t.\t.\t.\tGT\t1/1\t1/1\t0/1\t0/0",
    "chr1\t1200\tchr1:1200:A:G\tA\tG\t.\t.\t.\tGT\t1/1\t./.\t0/1\t0/0",
]

_EXPECTED_FLIPS = [False, True, False]

_EXPECTED_SAMPLES = ["IND1", "IND2", "IND3", "IND4"]

# ---------------------------------------------------------------------------
# The committed three-shard cohort (see its README for what each shard covers).
# ---------------------------------------------------------------------------

_VCF_COHORT_DIR = (
    _WORKSPACE_ROOT / "tests" / "end_to_end_tests" / "data" / "inputs" / "vcf_fixtures"
)

_COHORT_SAMPLES = ["NA0001", "NA0002", "NA0003", "NA0004"]

_IMPUTED_SHARD = _VCF_COHORT_DIR / "cohort.chr21.part2.vcf"

# ``(chrom, pos, ref, alt)`` for every ROAR row the glob must produce, in the order
# the dataset must store them: chromosome partitions, position ascending across the
# two chr21 shards, and ALT index ascending within a split site.
#
# Read straight off the three fixture files. The count is the load-bearing part:
# 12 VCF records become 15 rows because ``chr21:10003`` has 2 ALTs and
# ``chr22:30003`` has 3, so a regression in the splitter or in the row-anchor
# arithmetic shows up as a length mismatch rather than as silently wrong genotypes.
_EXPECTED_COHORT_ROWS = [
    ("chr21", 10001, "A", "G"),
    ("chr21", 10002, "C", "T"),
    ("chr21", 10003, "G", "A"),
    ("chr21", 10003, "G", "T"),
    ("chr21", 10004, "T", "TAC"),
    ("chr21", 10005, "AGG", "A"),
    ("chr21", 20001, "A", "G"),
    ("chr21", 20002, "C", "G"),
    ("chr21", 20003, "G", "C"),
    ("chr21", 20004, "T", "A"),
    ("chr22", 30001, "A", "C"),
    ("chr22", 30002, "G", "T"),
    ("chr22", 30003, "C", "A"),
    ("chr22", 30003, "C", "G"),
    ("chr22", 30003, "C", "T"),
]


def _write_mini_plink(dir_path: pathlib.Path) -> None:
    """Write the 4-sample/3-variant triplet described above.

    The BIM ids are spelled ``chrom:pos:A2:A1`` (= ``chrom:pos:REF:ALT``) on
    purpose: VCF ingest always rewrites ``genetic_entity_id`` to that canonical
    form, so spelling it that way up front is what lets leg 1 and leg 3 ids
    compare equal instead of forcing the test to special-case the id column.
    """
    dir_path.mkdir(parents=True, exist_ok=True)
    bim_lines = [
        f"chr1\tchr1:{pos}:{a2}:{a1}\t0\t{pos}\t{a1}\t{a2}"
        for pos, a1, a2 in ((1000, "A", "G"), (1100, "C", "T"), (1200, "G", "A"))
    ]
    (dir_path / "mini.bim").write_text("\n".join(bim_lines) + "\n", encoding="utf-8")
    (dir_path / "mini.fam").write_text(
        "".join(f"FAM1\t{sample}\t0\t0\t0\t-9\n" for sample in _EXPECTED_SAMPLES),
        encoding="utf-8",
    )
    (dir_path / "mini.bed").write_bytes(_PLINK_BED_MAGIC + _MINI_BED_VARIANT_BYTES)


@pytest.fixture
def empiroar_bin() -> str:
    if not _EMPIROAR_BIN.is_file():
        pytest.skip(f"empiroar binary not built at {_EMPIROAR_BIN}")
    return str(_EMPIROAR_BIN)


@pytest.fixture
def mini_plink(tmp_path: pathlib.Path) -> pathlib.Path:
    input_dir = tmp_path / "plink_in"
    _write_mini_plink(input_dir)
    return input_dir


@pytest.fixture
def vcf_cohort_glob() -> str:
    """The glob pattern over the committed three-shard cohort.

    Pointed at the checked-in directory rather than at the ``e2e-vcf-cohort@v1``
    testkit alias on purpose: the alias exists so a future *testkit case* can stage
    the same directory through the catalog, and reaching for the staging machinery
    from a unit test would buy nothing but a dependency on a configured store.
    """
    shards = sorted(_VCF_COHORT_DIR.glob("cohort.*.vcf"))
    if len(shards) != 3:
        pytest.skip(
            f"expected 3 committed VCF shards in {_VCF_COHORT_DIR}, found {shards}"
        )
    return str(_VCF_COHORT_DIR / "cohort.*.vcf")


def _identity_rows(root: pathlib.Path) -> list[tuple]:
    """``(chrom, pos, ref, alt)`` for every row, in ``file_mappings`` order."""
    pl = pytest.importorskip("polars")
    metadata = json.loads((root / "metadata.json").read_text())
    rows: list[tuple] = []
    for mapping in metadata["file_mappings"]:
        frame = pl.read_parquet(root / mapping["file_path"]).select(
            ["chrom", "pos", "ref", "alt"]
        )
        rows.extend((c, int(p), r, a) for c, p, r, a in frame.iter_rows())
    return rows


def _entity_ids(root: pathlib.Path) -> list[str]:
    pl = pytest.importorskip("polars")
    metadata = json.loads((root / "metadata.json").read_text())
    ids: list[str] = []
    for mapping in metadata["file_mappings"]:
        frame = pl.read_parquet(root / mapping["file_path"]).select("genetic_entity_id")
        ids.extend(str(value) for (value,) in frame.iter_rows())
    return ids


def _run_vcf_ingest(config: ConvertConfig, empiroar_bin: str) -> CliProcessResult:
    command = argv(empiroar_bin, config)
    completed = subprocess.run(  # noqa: S603 - argv rendered from a typed config
        command, capture_output=True, text=True, check=False
    )
    return CliProcessResult(
        argv=command,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _run_vcf_leg(label: str, config: ConvertConfig, empiroar_bin: str) -> float:
    """Run one ``--from vcf`` convert, assert it succeeded, return its wall-clock."""
    started = time.perf_counter()
    result = _run_vcf_ingest(config, empiroar_bin)
    elapsed = time.perf_counter() - started
    assert result.ok, f"{label} failed:\n{result.stderr}"
    return elapsed


def _part_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(root.rglob("*.parquet")) if root.exists() else []


def _run_leg(label: str, config: ConvertConfig, empiroar_bin: str) -> float:
    """Run one convert process, assert it succeeded, and return its wall-clock.

    A one-element list is the existing idiom for driving a single convert
    subprocess through the concurrent runner.
    """
    started = time.perf_counter()
    results = run_convert_processes_concurrently([config], empiroar_bin=empiroar_bin)
    elapsed = time.perf_counter() - started
    assert results[0].ok, f"{label} failed:\n{results[0].stderr}"
    return elapsed


def _semantic_metadata(root: pathlib.Path) -> dict:
    data = json.loads((root / "metadata.json").read_text())
    for field in _VOLATILE_METADATA_FIELDS:
        data.pop(field, None)
    return data


def _flip_column(root: pathlib.Path) -> list[bool]:
    """``encoded_allele_flip`` for the whole dataset, in ``file_mappings`` order."""
    pl = pytest.importorskip("polars")
    metadata = json.loads((root / "metadata.json").read_text())
    flips: list[bool] = []
    for mapping in metadata["file_mappings"]:
        frame = pl.read_parquet(root / mapping["file_path"])
        flips.extend(bool(value) for value in frame["encoded_allele_flip"])
    return flips


def _comparable_rows(root: pathlib.Path) -> list[tuple]:
    """Identity plus orientation columns and the genotype blob, in row order."""
    pl = pytest.importorskip("polars")
    metadata = json.loads((root / "metadata.json").read_text())
    columns = [
        "chrom",
        "pos",
        "genetic_entity_id",
        "ref",
        "alt",
        "encoded_allele_is_alt",
        "encoded_allele_flip",
        "genotypes",
    ]
    rows: list[tuple] = []
    for mapping in metadata["file_mappings"]:
        frame = pl.read_parquet(root / mapping["file_path"]).select(columns)
        rows.extend(frame.iter_rows())
    return rows


def test_plink_roar_vcf_roar_round_trip_preserves_every_genotype(
    empiroar_bin: str,
    mini_plink: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    roar_a = tmp_path / "a.roar"
    exported_vcf = tmp_path / "round_trip.vcf"
    roar_b = tmp_path / "b.roar"

    leg1 = _run_leg(
        "leg 1 (plink -> roar)",
        ConvertConfig(
            str(roar_a),
            bed=str(mini_plink / "mini.bed"),
            bim=str(mini_plink / "mini.bim"),
            fam=str(mini_plink / "mini.fam"),
            # Off so the row order is a pure function of the input, which is what
            # lets the two datasets be compared row for row.
            optimize_layout=False,
            working_dir=str(tmp_path / "work1"),
        ),
        empiroar_bin,
    )

    # Every ``--vcf-*`` knob is left at its default here: the generated argv emits
    # them unconditionally, and the export mode refuses any *non-default* one.
    leg2 = _run_leg(
        "leg 2 (roar -> vcf)",
        ConvertConfig(
            str(exported_vcf),
            to="vcf",
            input=str(roar_a),
            optimize_layout=False,
            working_dir=str(tmp_path / "work2"),
            **_from("roar"),
        ),
        empiroar_bin,
    )

    leg3 = _run_vcf_leg(
        "leg 3 (vcf -> roar)",
        ConvertConfig(
            str(roar_b),
            vcf=str(exported_vcf),
            optimize_layout=False,
            working_dir=str(tmp_path / "work3"),
            **_from("vcf"),
        ),
        empiroar_bin,
    )

    print(
        f"\n[vcf round-trip timings] plink->roar {leg1:.3f}s | "
        f"roar->vcf {leg2:.3f}s | vcf->roar {leg3:.3f}s | "
        f"total {leg1 + leg2 + leg3:.3f}s"
    )

    # ---- The exported VCF: the assertion with teeth. ----
    text = exported_vcf.read_text(encoding="utf-8")
    assert "##fileformat=VCFv4.2" in text, text
    assert "##contig=<ID=chr1>" in text, text
    assert '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">' in text, (
        f"GT must be declared with a real description:\n{text}"
    )

    chrom_line = next(line for line in text.splitlines() if line.startswith("#CHROM"))
    assert chrom_line.split("\t")[9:] == _EXPECTED_SAMPLES, (
        f"FAM order must reach the VCF sample columns unpermuted: {chrom_line}"
    )

    records = [line for line in text.splitlines() if not line.startswith("#")]
    assert records == _EXPECTED_VCF_RECORDS, "exported VCF records"

    # ---- The two datasets. ----
    rows_a = _comparable_rows(roar_a)
    rows_b = _comparable_rows(roar_b)
    assert len(rows_a) == 3, f"leg 1 wrote 3 rows, got {len(rows_a)}"
    assert rows_a == rows_b, "round-tripped dataset must match the original row for row"

    # Literal, not merely cross-dataset: a wrong-but-consistent pair satisfies the
    # equality above. ``True`` at 1100 is what says the ALT-major site really was
    # stored flipped and really was unflipped again on export.
    assert _flip_column(roar_a) == _EXPECTED_FLIPS, "leg 1 flip column"
    assert _flip_column(roar_b) == _EXPECTED_FLIPS, "leg 3 flip column"

    # ---- Dataset metadata. ----
    meta_a = _semantic_metadata(roar_a)
    meta_b = _semantic_metadata(roar_b)
    assert meta_a["sample_ids"] == _EXPECTED_SAMPLES
    assert meta_b["sample_ids"] == _EXPECTED_SAMPLES
    assert meta_a["total_entity_count"] == 3
    assert meta_b["total_entity_count"] == 3
    assert meta_a["total_sample_count"] == 4
    assert meta_b["total_sample_count"] == 4
    assert meta_a["roar_format_version"] == meta_b["roar_format_version"]
    # Both sides minor-encoded: that is what makes the storage tier mean the same
    # thing whatever the input format was.
    assert meta_a["minor_allele_encoded"] is True
    assert meta_b["minor_allele_encoded"] is True
    # No ``--reference`` on any leg, so no FASTA informed either dataset.
    assert meta_a["reference_used"] is False
    assert meta_b["reference_used"] is False

    # The fields that legitimately differ, asserted rather than skipped so a
    # future change to either default is a failure and not a surprise. The VCF
    # declares only GT, so it needs no choice and is read as written.
    assert meta_a["description"] == "Converted from PLINK files"
    assert meta_b["description"] == "Converted from VCF/BCF input"
    assert meta_a["hard_calls"] == {"rule": "file", "field": "genotypes"}
    assert meta_b["hard_calls"] == {"rule": "file", "field": "GT"}
    differing = {
        key for key in set(meta_a) | set(meta_b) if meta_a.get(key) != meta_b.get(key)
    }
    assert differing == {"description", "hard_calls"}, (
        "only the description and the hard-call field may differ between the two "
        f"datasets, got {differing}"
    )


def test_vcf_glob_concatenates_a_sharded_cohort_into_one_dataset(
    empiroar_bin: str,
    vcf_cohort_glob: str,
    tmp_path: pathlib.Path,
) -> None:
    """A three-shard glob becomes one dataset with 15 rows across two chromosomes.

    This is the CLI-level proof of the sharded-cohort contract. ``empiroar-vcf``'s
    own tests cover planning and cross-shard batching against generated fixtures;
    what they cannot cover is that the plan reaches the *writer* intact, so the
    assertions here are on the committed dataset: row identity and order, the
    chromosome partitioning, and ``total_entity_count`` as the summed row count.

    Every header declares ``DS`` and ``GP``, so the glob is read under
    ``--hard-calls file``: every record of every shard carries ``GT``.
    Genotype-level semantics (the ``GP`` floor at ``chr21:20003``, the dosage
    windows at ``chr21:20002``) are deliberately *not* re-asserted here: they are
    pinned by the decode table in ``crates/empiroar-vcf/tests/`` against the bitmaps
    directly, and the genotype column is an opaque blob from Python.
    """
    dataset = tmp_path / "cohort.roar"

    elapsed = _run_vcf_leg(
        "vcf glob -> roar",
        ConvertConfig(
            str(dataset),
            vcf_glob=vcf_cohort_glob,
            hard_calls="file",
            # Off so row order stays a pure function of the input, which is what
            # makes the literal row list below meaningful.
            optimize_layout=False,
            working_dir=str(tmp_path / "work"),
            **_from("vcf"),
        ),
        empiroar_bin,
    )
    print(f"\n[vcf glob ingest] 3 shards -> roar in {elapsed:.3f}s")

    assert _identity_rows(dataset) == _EXPECTED_COHORT_ROWS

    # rsIDs do not survive ingest: the multiallelic split makes one VCF ID cover
    # several rows, so the id is always rewritten to ``chrom:pos:REF:ALT``. Asserted
    # rather than left to discovery, because it is a real information loss.
    assert _entity_ids(dataset) == [
        f"{chrom}:{pos}:{ref}:{alt}" for chrom, pos, ref, alt in _EXPECTED_COHORT_ROWS
    ]

    metadata = json.loads((dataset / "metadata.json").read_text())
    assert metadata["sample_ids"] == _COHORT_SAMPLES, (
        "all three shards declare the same four samples in the same order"
    )
    assert metadata["total_sample_count"] == 4
    assert metadata["total_entity_count"] == len(_EXPECTED_COHORT_ROWS) == 15
    assert metadata["hard_calls"] == {"rule": "file", "field": "GT"}

    # Two shards of chr21 concatenate into one partition; chr22 is its own.
    per_chrom: dict[str, int] = {}
    for mapping in metadata["file_mappings"]:
        per_chrom[mapping["chrom"]] = per_chrom.get(mapping["chrom"], 0) + int(
            mapping["row_count"]
        )
    assert per_chrom == {"chr21": 10, "chr22": 5}, per_chrom

    # No part file claimed twice and none skipped: a duplicate or a gap is how the
    # part-index arithmetic fails when several shards feed one chromosome.
    paths = [mapping["file_path"] for mapping in metadata["file_mappings"]]
    assert len(paths) == len(set(paths)), paths
    assert sum(int(m["row_count"]) for m in metadata["file_mappings"]) == 15

    # A second identical run must be a clean no-op, not a rewrite.
    _run_vcf_leg(
        "vcf glob -> roar (skip-existing rerun)",
        ConvertConfig(
            str(dataset),
            vcf_glob=vcf_cohort_glob,
            hard_calls="file",
            optimize_layout=False,
            write_mode="append-skip-existing",
            working_dir=str(tmp_path / "work_rerun"),
            **_from("vcf"),
        ),
        empiroar_bin,
    )
    rerun = json.loads((dataset / "metadata.json").read_text())
    assert rerun["total_entity_count"] == 15, "the rerun must not duplicate any row"
    assert _identity_rows(dataset) == _EXPECTED_COHORT_ROWS


def test_vcf_glob_with_dosages_declared_requires_a_hard_call_rule(
    empiroar_bin: str,
    vcf_cohort_glob: str,
    tmp_path: pathlib.Path,
) -> None:
    """No default when a header declares ``DS`` or ``GP``: the refusal names the
    shard, lists the rules it can supply, and comes before any part file."""
    dataset = tmp_path / "cohort.roar"
    result = _run_vcf_ingest(
        ConvertConfig(
            str(dataset),
            vcf_glob=vcf_cohort_glob,
            optimize_layout=False,
            working_dir=str(tmp_path / "work"),
            **_from("vcf"),
        ),
        empiroar_bin,
    )

    assert not result.ok, "an imputed header without --hard-calls must be refused"
    assert "stores genotype dosages and probabilities as well as hard calls" in (
        result.stderr
    ), result.stderr
    for rule in ("file", "probability", "dosage"):
        assert f"--hard-calls {rule}" in result.stderr, result.stderr
    assert _part_files(dataset) == []


def test_a_rule_some_record_cannot_supply_is_refused_before_any_write(
    empiroar_bin: str,
    vcf_cohort_glob: str,
    tmp_path: pathlib.Path,
) -> None:
    """``probability`` reads ``GP``, which the ``GT``-only shards' records lack.
    The index pass refuses the first such record by shard and record number."""
    dataset = tmp_path / "cohort.roar"
    result = _run_vcf_ingest(
        ConvertConfig(
            str(dataset),
            vcf_glob=vcf_cohort_glob,
            hard_calls="probability",
            optimize_layout=False,
            working_dir=str(tmp_path / "work"),
            **_from("vcf"),
        ),
        empiroar_bin,
    )

    assert not result.ok, "GT-only records cannot supply probability"
    assert "record 1: FORMAT carries [GT] but not GP" in result.stderr, result.stderr
    assert "part2" not in result.stderr, "only a GT-only shard can be refused"
    assert _part_files(dataset) == []


@pytest.mark.parametrize(
    ("hard_calls", "threshold", "recorded"),
    [
        ("file", {}, {"rule": "file", "field": "GT"}),
        (
            "probability",
            {},
            {"rule": "probability", "min_probability": 0.9, "field": "GP"},
        ),
        (
            "dosage",
            {"hard_call_max_dosage_distance": 0.5},
            {"rule": "dosage", "max_dosage_distance": 0.5, "field": "DS"},
        ),
    ],
)
def test_the_imputed_shard_converts_under_every_rule_and_records_it(
    empiroar_bin: str,
    tmp_path: pathlib.Path,
    hard_calls: str,
    threshold: dict[str, Any],
    recorded: dict[str, Any],
) -> None:
    """Every record of the imputed shard carries ``GT``, ``DS`` and ``GP``, so each
    rule reads one field throughout, and the dataset and the ingest report both
    record which."""
    if not _IMPUTED_SHARD.is_file():
        pytest.skip(f"committed VCF shard missing: {_IMPUTED_SHARD}")
    dataset = tmp_path / "imputed.roar"
    _run_vcf_leg(
        f"imputed shard under {hard_calls}",
        ConvertConfig(
            str(dataset),
            vcf=str(_IMPUTED_SHARD),
            hard_calls=hard_calls,
            optimize_layout=False,
            working_dir=str(tmp_path / "work"),
            **threshold,
            **_from("vcf"),
        ),
        empiroar_bin,
    )

    metadata = json.loads((dataset / "metadata.json").read_text())
    assert metadata["total_entity_count"] == 4
    assert metadata["hard_calls"] == recorded
    report = json.loads((dataset / "vcf_ingest_report.json").read_text())
    assert report["hard_calls"] == recorded
    assert report["rows"] == 4
