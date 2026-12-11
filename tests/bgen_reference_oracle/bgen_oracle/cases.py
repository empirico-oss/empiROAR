"""The fixture cases, and the checks each one runs.

Every fixture puts its four samples in **four different call classes**. Both
known orientation traps swap hom-ref with hom-alt, so a fixture where two samples
shared a class, or where nobody was hom-ref, would pass with either bug present.
"""

from __future__ import annotations

import math
import os
import shutil
import sqlite3
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import partial

from .tools import (
    CheckResult,
    Status,
    Toolchain,
    combined_output,
    require_success,
    run,
    skipped,
)
from . import roar
from .fixture_writer import (
    BgenFixture,
    FixtureVariant,
    SampleProbabilities,
    fixture_from_vcf_rows,
)


def case_rows(case: Case) -> list[tuple[str, int, str, str, list[str]]]:
    """The variant rows that define a fixture's genotypes."""
    if case.missing_heavy:
        return [
            ("chr1", 100, "A", "G", ["./.", "0/1", "./.", "./."]),
            ("chr1", 200, "C", "T", ["./.", "./.", "./.", "./."]),
            ("chr1", 300, "G", "A", ["0/0", "./.", "1/1", "0/1"]),
        ]
    if case.multiallelic:
        return [
            ("chr1", 100, "A", "G,T", ["0/0", "0/1", "2/2", "./."]),
            ("chr1", 200, "C", "T", ["0/0", "0/1", "1/1", "./."]),
        ]
    return [
        ("chr1", 100, "A", "G", ["0/0", "0/1", "1/1", "./."]),
        ("chr1", 200, "C", "T", ["./.", "0/0", "0/1", "1/1"]),
        ("chr1", 300, "GG", "A", ["1/1", "./.", "0/0", "0/1"]),
    ]


def fixture_bits(case: Case) -> int:
    for modifier in case.modifiers:
        if modifier.startswith("bits="):
            return int(modifier.split("=", 1)[1])
    return 8


def uses_hand_built_fixture(case: Case) -> bool:
    """Cases that must not rely on plink2's broken `bgen-1.2` export."""
    return case.export == "bgen-1.2" or case.multiallelic or case.external_sample


def write_oxford_sample(path: str, samples: list[str]) -> None:
    lines = ["ID_1 ID_2 missing", "0 0 0"]
    for sample in samples:
        lines.append(f"{sample} {sample} 0")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_hand_built_bgen(case: Case, workdir: str) -> str:
    samples = ["S0", "S1", "S2", "S3"]
    bits = fixture_bits(case)
    fixture = fixture_from_vcf_rows(
        samples,
        case_rows(case),
        bits=bits,
        compression=1,
        embed_samples=not case.external_sample,
    )
    bgen = os.path.join(workdir, f"{case.name}.bgen")
    with open(bgen, "wb") as handle:
        handle.write(fixture.build())
    if case.external_sample:
        write_oxford_sample(f"{os.path.splitext(bgen)[0]}.sample", samples)
    return bgen


@dataclass
class Case:
    """One synthetic cohort and the shape it is written in."""

    name: str
    #: `plink2 --export` argument, e.g. `bgen-1.2`.
    export: str
    #: Extra `--export` modifiers, e.g. `bits=16`.
    modifiers: tuple[str, ...] = ()
    #: Emit a `.sample` and strip the embedded identifiers.
    external_sample: bool = False
    #: Include a two-ALT site.
    multiallelic: bool = False
    #: Make most calls missing, including one all-missing variant.
    missing_heavy: bool = False
    #: Round-trip through `--to bgen` and re-read the result.
    export_round_trip: bool = False


CASES: list[Case] = [
    Case("layout2_zlib_8bit", "bgen-1.2", ("bits=8",)),
    Case("layout2_zstd_8bit", "bgen-1.3", ("bits=8",)),
    Case("layout2_zlib_16bit", "bgen-1.2", ("bits=16",)),
    Case("layout1", "bgen-1.1"),
    Case("multiallelic", "bgen-1.2", ("bits=8",), multiallelic=True),
    Case("missing_heavy", "bgen-1.2", ("bits=8",), missing_heavy=True),
    Case("external_sample", "bgen-1.2", ("bits=8",), external_sample=True),
    Case("export_round_trip", "bgen-1.2", ("bits=8",), export_round_trip=True),
]


def write_source_vcf(path: str, case: Case) -> None:
    """A small VCF that `plink2` converts into the case's BGEN.

    A VCF rather than a PLINK triplet because it is the only input format that
    lets a fixture state REF and ALT unambiguously, which is what makes the
    orientation assertion downstream meaningful.
    """
    samples = ["S0", "S1", "S2", "S3"]
    header = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=1000000>",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]

    lines = list(header)
    for chrom, pos, ref, alt, calls in case_rows(case):
        lines.append(
            "\t".join([chrom, str(pos), ".", ref, alt, ".", "PASS", ".", "GT", *calls])
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_fixture(case: Case, workdir: str, tools: Toolchain) -> tuple[str | None, str]:
    """Produce the case's `.bgen`. Returns `(path, detail)`; path is `None` on skip."""
    if uses_hand_built_fixture(case):
        return build_hand_built_bgen(case, workdir), ""

    if not tools.plink2:
        return None, "plink2 not found"

    source = os.path.join(workdir, "source.vcf")
    write_source_vcf(source, case)
    prefix = os.path.join(workdir, case.name)

    command = [
        tools.plink2,
        "--vcf",
        source,
        "--export",
        case.export,
        *case.modifiers,
        "--out",
        prefix,
    ]
    done = run(command)
    problem = require_success(done, "plink2 --export")
    if problem:
        return None, problem

    bgen = f"{prefix}.bgen"
    if not os.path.exists(bgen):
        return None, f"plink2 reported success but wrote no {bgen}"
    return bgen, ""


def check_bgenix_offsets(bgen: str, dataset: str, tools: Toolchain) -> CheckResult:
    """`bgenix`'s own index must agree about where each variant block starts.

    This is the check that catches an off-by-four in the layout-2 `C`/`D`
    framing: a reader that mis-sized one block still produces plausible calls,
    and only an independently computed offset table disagrees.
    """
    name = "bgenix block offsets"
    if not tools.bgenix:
        return skipped(name, "bgenix")

    done = run([tools.bgenix, "-g", bgen, "-index", "-clobber"])
    problem = require_success(done, "bgenix -index")
    if problem:
        return CheckResult(name, Status.FAIL, problem)

    index_path = f"{bgen}.bgi"
    if not os.path.exists(index_path):
        return CheckResult(name, Status.FAIL, "bgenix wrote no .bgi")

    with sqlite3.connect(index_path) as connection:
        rows = connection.execute(
            "SELECT chromosome, position, file_start_position FROM Variant ORDER BY file_start_position"
        ).fetchall()
    if not rows:
        return CheckResult(name, Status.FAIL, "bgenix's index lists no variants")

    # empiroar's sidecar records the byte offset of each anchored variant block.
    sidecar = f"{bgen}.roaridx"
    if not os.path.exists(sidecar):
        return CheckResult(
            name,
            Status.SKIPPED,
            "no .roaridx sidecar was written, so there are no offsets to compare",
        )
    import json

    with open(sidecar, encoding="utf-8") as handle:
        index = json.load(handle)
    anchored = sorted(
        anchor["byte_offset"]
        for chrom in index.get("chroms", {}).values()
        for anchor in chrom.get("anchors", [])
    )
    bgenix_offsets = {int(row[2]) for row in rows}
    stray = [offset for offset in anchored if offset not in bgenix_offsets]
    if stray:
        return CheckResult(
            name,
            Status.FAIL,
            f"empiroar anchored at byte {stray[0]}, which bgenix does not list as a "
            f"variant block start (it lists {sorted(bgenix_offsets)[:4]}…)",
        )
    return CheckResult(name, Status.OK, f"{len(anchored)} anchor(s) agree")


def check_plink2_genotypes(
    bgen: str,
    dataset: str,
    workdir: str,
    case: Case,
    tools: Toolchain,
    empiroar: str,
) -> CheckResult:
    """plink2's own reading of the same BGEN must produce the same calls."""
    name = "plink2 genotype parity"
    if not tools.plink2:
        return skipped(name, "plink2")

    prefix = os.path.join(workdir, f"{case.name}_plink")
    command = [tools.plink2, "--bgen", bgen, "ref-first"]
    sample = f"{os.path.splitext(bgen)[0]}.sample"
    if os.path.exists(sample):
        command += ["--sample", sample]
    command += ["--make-bed", "--out", prefix]
    done = run(command)
    problem = require_success(done, "plink2 --bgen --make-bed")
    if problem:
        return CheckResult(name, Status.FAIL, problem)

    try:
        theirs = roar.calls_from_plink_text(prefix)
    except (OSError, ValueError) as error:
        return CheckResult(name, Status.FAIL, str(error))

    if not theirs:
        return CheckResult(name, Status.FAIL, "plink2 produced no variants")

    ours_prefix = os.path.join(workdir, f"{case.name}_roar")
    problem = roar.export_to_plink(empiroar, dataset, ours_prefix)
    if problem:
        return CheckResult(name, Status.FAIL, problem)
    try:
        ours = roar.calls_from_plink_text(ours_prefix)
    except (OSError, ValueError) as error:
        return CheckResult(name, Status.FAIL, str(error))

    if case.multiallelic:
        return compare_where_plink2_can(name, ours, theirs, case, combined_output(done))

    if len(ours) != len(theirs):
        return CheckResult(
            name,
            Status.FAIL,
            f"empiroar exported {len(ours)} variant(s), plink2 read {len(theirs)}",
        )
    mismatch = roar.first_call_mismatch(ours, theirs)
    if mismatch:
        return CheckResult(name, Status.FAIL, mismatch)
    return CheckResult(name, Status.OK, f"{len(theirs)} variant(s) compared")


def expected_row_counts(case: Case) -> tuple[int, int]:
    """`(roar rows, biallelic sites)` the case's genotypes define.

    A `K`-allele site becomes `K - 1` roar rows. The second number is what
    plink2 can express in a `.bed`, and therefore all this check can compare.
    """
    rows = sum(len(alt.split(",")) for _, _, _, alt, _ in case_rows(case))
    biallelic = sum(1 for _, _, _, alt, _ in case_rows(case) if "," not in alt)
    return rows, biallelic


def compare_where_plink2_can(
    name: str,
    ours: dict[roar.VariantKey, list[str]],
    theirs: dict[roar.VariantKey, list[str]],
    case: Case,
    plink2_output: str,
) -> CheckResult:
    """Compare a multiallelic case against the subset plink2 will load.

    plink2 cannot import a multiallelic BGEN variant at all: as of
    v2.0.0-a.7.4 it prints "multiallelic variant skipped (not yet supported)"
    and the site never reaches the pgen, so `--make-bed` emits only the case's
    biallelic rows and the split rows have nothing to be compared against.

    That is a real limitation, but a loosely worded tolerance for it is how a
    green check comes to prove nothing. So the tolerance is pinned twice over --
    to the plink2 message that justifies it, and to the exact number of rows that
    *are* comparable -- and it expires by failing the day plink2 learns to read
    them. An empty comparison is a failure here, never a pass.
    """
    expected_rows, comparable = expected_row_counts(case)

    if "multiallelic variant skipped" not in plink2_output:
        return CheckResult(
            name,
            Status.FAIL,
            "plink2 output has no 'multiallelic variant skipped' notice, so the "
            "split rows are comparable: drop this special case and compare "
            "them like every other case",
        )

    mismatch = roar.first_call_mismatch(ours, theirs)
    if mismatch:
        return CheckResult(name, Status.FAIL, mismatch)

    if len(theirs) != comparable:
        return CheckResult(
            name,
            Status.FAIL,
            f"plink2 loaded {len(theirs)} variant(s); the case has {comparable} "
            "biallelic site(s) it should be able to read",
        )
    if len(ours) != expected_rows:
        return CheckResult(
            name,
            Status.FAIL,
            f"empiroar exported {len(ours)} row(s); the case's alleles split into "
            f"{expected_rows}",
        )

    split = expected_rows - comparable
    return CheckResult(
        name,
        Status.OK,
        f"{comparable} biallelic locus(es) compared; empiroar split the "
        f"multiallelic site into {split} row(s), which plink2 skips on import "
        "and `empiroar-bgen`'s own multiallelic tests cover instead",
    )


def check_qctool_reads(bgen: str, tools: Toolchain) -> CheckResult:
    """A third implementation must be able to parse the file at all."""
    name = "qctool parse"
    if not tools.qctool:
        return skipped(name, "qctool")
    done = run([tools.qctool, "-g", bgen, "-snp-stats", "-osnp", os.devnull])
    problem = require_success(done, "qctool -snp-stats")
    if problem:
        return CheckResult(name, Status.FAIL, problem)
    return CheckResult(name, Status.OK, "qctool parsed the file")


# ---------------------------------------------------------------------------
# Hard-call edges
# ---------------------------------------------------------------------------
#
# The cases above store certain probabilities, so every rule calls them alike.
# These fixtures store the probabilities where the rules decide: on both sides
# of every window edge, at the probability floor, and where the most probable
# genotype is not the whole genotype nearest the dosage. Each tool's calls are
# held to a model of its rule, so a disagreement between the tools is either
# explained by the models or is a failure.

#: `--hard-call-max-dosage-distance` 0.1, and the window edges it puts at
#: 0.1, 0.9, 1.1 and 1.9.
MAX_DOSAGE_DISTANCE = Fraction(1, 10)
#: plink2 holds a dosage as a whole number of 1/16384ths before its hard-call
#: test, rounding half to even.
PLINK2_DOSAGE_UNITS = 16384
#: A layout-1 probability is a `u16` over this.
LAYOUT1_SCALE = 32768

Probabilities = tuple[Fraction, Fraction, Fraction]
#: ALT copies, or `None` for a missing call.
Call = int | None


@dataclass(frozen=True)
class EdgeSample:
    label: str
    #: Stored (hom-ref, het, hom-alt) numerators over the fixture's
    #: denominator, or `None` for a sample the file flags missing.
    stored: tuple[int, int, int] | None


@dataclass(frozen=True)
class EdgeFixture:
    name: str
    #: 1 for BGEN v1.1, which PLINK 1.9 requires; else layout 2.
    layout: int
    #: Layout-2 bit depth. Layout 1 is always 16-bit over 32768.
    bits: int
    samples: tuple[EdgeSample, ...]
    #: How many calls plink2's dosage rule is expected to make differently. Any
    #: other count fails, so a fixture cannot lose its edge samples unnoticed.
    plink2_disagreements: int
    #: PLINK 1.9 runs as `(empiroar --hard-call-min-probability, PLINK 1.9
    #: --hard-call-threshold)`, the second being one minus the first.
    plink19_floors: tuple[tuple[str, str], ...] = ()

    @property
    def denominator(self) -> int:
        return LAYOUT1_SCALE if self.layout == 1 else (1 << self.bits) - 1

    def probabilities(self, sample: EdgeSample) -> Probabilities | None:
        if sample.stored is None:
            return None
        hom_ref, het, hom_alt = (Fraction(v, self.denominator) for v in sample.stored)
        return hom_ref, het, hom_alt

    @property
    def sample_ids(self) -> list[str]:
        return [f"E{index}" for index in range(len(self.samples))]


def probability_call(probabilities: Probabilities | None, floor: Fraction) -> Call:
    """The most probable genotype if it reaches `floor`; ties keep the lower."""
    if probabilities is None:
        return None
    best = max(range(3), key=lambda genotype: (probabilities[genotype], -genotype))
    return best if probabilities[best] >= floor else None


def dosage(probabilities: Probabilities) -> Fraction:
    return probabilities[1] + 2 * probabilities[2]


def nearest_dosage_call(value: Fraction, distance: Fraction) -> Call:
    """Het when `1 - t <= d <= 1 + t`, else hom-ref when `d <= t`, else hom-alt
    when `d >= 2 - t`; missing between the windows."""
    if 1 - distance <= value <= 1 + distance:
        return 1
    if value <= distance:
        return 0
    if value >= 2 - distance:
        return 2
    return None


def empiroar_dosage_call(probabilities: Probabilities | None) -> Call:
    if probabilities is None:
        return None
    return nearest_dosage_call(dosage(probabilities), MAX_DOSAGE_DISTANCE)


def plink2_dosage_call(probabilities: Probabilities | None) -> Call:
    if probabilities is None:
        return None
    units = round(dosage(probabilities) * PLINK2_DOSAGE_UNITS)
    return nearest_dosage_call(
        Fraction(units, PLINK2_DOSAGE_UNITS), MAX_DOSAGE_DISTANCE
    )


def by_dosage(total: int, denominator: int) -> EdgeSample:
    """A sample whose ALT dosage is exactly `total / denominator`."""
    if total <= denominator:
        het, hom_alt = total, 0
    else:
        hom_alt = total - denominator
        het = denominator - hom_alt
    hom_ref = denominator - het - hom_alt
    return EdgeSample(f"dosage {total}/{denominator}", (hom_ref, het, hom_alt))


def window_edges() -> tuple[Fraction, ...]:
    t = MAX_DOSAGE_DISTANCE
    return (t, 1 - t, 1 + t, 2 - t)


def window_edge_samples(denominator: int) -> list[EdgeSample]:
    """The two storable dosages on each side of every window edge."""
    out = []
    for edge in window_edges():
        below = math.floor(edge * denominator)
        if below == edge * denominator:
            below -= 1
        out.extend(
            by_dosage(total, denominator) for total in range(below - 1, below + 3)
        )
    return out


def quantization_gap_samples(denominator: int) -> list[EdgeSample]:
    """Dosages a few millionths from each edge, on both sides.

    Closer than half a 1/16384th, so on the side away from the window plink2's
    rounding carries the dosage across the edge: those calls are expected to
    differ, and the models say by how much.
    """
    offset = Fraction(3, 1_000_000)
    out = []
    for edge in window_edges():
        for value in (edge - offset, edge + offset):
            out.append(by_dosage(round(value * denominator), denominator))
    return out


def probability_floor_samples(denominator: int, floor: Fraction) -> list[EdgeSample]:
    """For each genotype, the two storable maxima on each side of `floor`."""
    out = []
    below = math.floor(floor * denominator)
    for winner in range(3):
        for top in range(below - 1, below + 3):
            stored = [0, 0, 0]
            stored[winner] = top
            stored[1 if winner != 1 else 0] = denominator - top
            out.append(
                EdgeSample(f"genotype {winner} at {top}/{denominator}", tuple(stored))
            )
    return out


#: Where the most probable genotype is not the whole genotype nearest the
#: dosage, as hundredths of (hom-ref, het, hom-alt).
DIVERGENT_HUNDREDTHS = (
    (52, 0, 48),
    (47, 10, 43),
    (55, 5, 40),
    (40, 5, 55),
)


def divergent_samples(denominator: int) -> list[EdgeSample]:
    out = []
    for hom_ref, het, _ in DIVERGENT_HUNDREDTHS:
        stored_ref = round(Fraction(hom_ref, 100) * denominator)
        stored_het = round(Fraction(het, 100) * denominator)
        out.append(
            EdgeSample(
                f"argmax/nearest split {hom_ref}/{het}",
                (stored_ref, stored_het, denominator - stored_ref - stored_het),
            )
        )
    return out


def distinct(samples: list[EdgeSample]) -> tuple[EdgeSample, ...]:
    """`samples` with each stored vector once, so a call is not counted twice."""
    seen = set()
    out = []
    for sample in samples:
        if sample.stored not in seen:
            seen.add(sample.stored)
            out.append(sample)
    return tuple(out)


def certain_samples(denominator: int) -> list[EdgeSample]:
    return [
        EdgeSample("certain hom-ref", (denominator, 0, 0)),
        EdgeSample("certain het", (0, denominator, 0)),
        EdgeSample("certain hom-alt", (0, 0, denominator)),
        EdgeSample("flagged missing", None),
    ]


EDGE_FIXTURES: list[EdgeFixture] = [
    EdgeFixture(
        "edges_bgen_v11",
        layout=1,
        bits=16,
        samples=distinct(
            certain_samples(LAYOUT1_SCALE)
            + probability_floor_samples(LAYOUT1_SCALE, Fraction(9, 10))
            + divergent_samples(LAYOUT1_SCALE)
            + window_edge_samples(LAYOUT1_SCALE)
        ),
        # The four dosages exactly half a 1/16384th past an edge.
        plink2_disagreements=4,
        plink19_floors=(("0.9", "0.1"), ("0.51", "0.49")),
    ),
    EdgeFixture(
        "edges_layout2_16bit",
        layout=2,
        bits=16,
        samples=distinct(
            certain_samples(65535)
            + divergent_samples(65535)
            + window_edge_samples(65535)
        ),
        plink2_disagreements=0,
    ),
    EdgeFixture(
        "edges_layout2_24bit_quantization_gap",
        layout=2,
        bits=24,
        samples=distinct(
            certain_samples((1 << 24) - 1) + quantization_gap_samples((1 << 24) - 1)
        ),
        # One per edge, on the side plink2's rounding carries across.
        plink2_disagreements=4,
    ),
]

EDGE_LOCUS = ("1", 100)
EDGE_REF, EDGE_ALT = "A", "G"


def build_layout1_bgen(fixture: EdgeFixture) -> bytes:
    """BGEN v1.1, zlib, with no embedded identifiers: what PLINK 1.9 reads."""
    n = len(fixture.samples)
    out = bytearray(struct.pack("<IIII", 20, 20, 1, n))
    out += b"bgen" + struct.pack("<I", 1 | (1 << 2))
    out += struct.pack("<I", n)
    for text in (f"{EDGE_LOCUS[0]}:{EDGE_LOCUS[1]}", "rs_edge", EDGE_LOCUS[0]):
        out += struct.pack("<H", len(text)) + text.encode()
    out += struct.pack("<I", EDGE_LOCUS[1])
    for allele in (EDGE_REF, EDGE_ALT):
        out += struct.pack("<I", len(allele)) + allele.encode()
    payload = b"".join(
        struct.pack("<HHH", *(sample.stored or (0, 0, 0))) for sample in fixture.samples
    )
    compressed = zlib.compress(payload)
    return bytes(out + struct.pack("<I", len(compressed)) + compressed)


def build_layout2_bgen(fixture: EdgeFixture) -> bytes:
    samples = [
        SampleProbabilities.diploid_missing()
        if sample.stored is None
        else SampleProbabilities.diploid((sample.stored[0], sample.stored[1]))
        for sample in fixture.samples
    ]
    bgen = BgenFixture(samples=fixture.sample_ids, compression=1)
    bgen.variants.append(
        FixtureVariant(
            chrom=EDGE_LOCUS[0],
            pos=EDGE_LOCUS[1],
            variant_id="edge",
            rsid="rs_edge",
            alleles=[EDGE_REF, EDGE_ALT],
            bits=fixture.bits,
            samples=samples,
        )
    )
    return bgen.build()


def write_edge_fixture(fixture: EdgeFixture, workdir: str) -> tuple[str, str | None]:
    """Write the fixture; returns `(bgen, .sample or None)`."""
    bgen = os.path.join(workdir, f"{fixture.name}.bgen")
    if fixture.layout == 1:
        with open(bgen, "wb") as handle:
            handle.write(build_layout1_bgen(fixture))
        sample = os.path.join(workdir, f"{fixture.name}.sample")
        write_oxford_sample(sample, fixture.sample_ids)
        return bgen, sample
    with open(bgen, "wb") as handle:
        handle.write(build_layout2_bgen(fixture))
    return bgen, None


#: Where `tests/end_to_end_tests/scripts/install_plink1.9.sh` puts PLINK 1.9.
INSTALLED_PLINK19 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "end_to_end_tests",
    "external_bins",
    "plink1.9",
    "plink",
)


def plink19() -> tuple[str | None, str]:
    """PLINK 1.9 and where it was looked for.

    `PLINK_BIN` when set, and only there; else the repository's installed copy,
    then `plink` on `PATH`. A binary that does not report v1.9 is not used.
    """
    explicit = os.environ.get("PLINK_BIN")
    candidates = (
        [explicit] if explicit else [INSTALLED_PLINK19, shutil.which("plink") or ""]
    )
    looked = (
        f"PLINK_BIN={explicit}"
        if explicit
        else f"{INSTALLED_PLINK19}, then plink on PATH"
    )
    for path in candidates:
        if path and os.path.exists(path):
            if "v1.9" in combined_output(run([path, "--version"])):
                return path, looked
    return None, looked


def empiroar_calls(
    empiroar: str,
    bgen: str,
    sample: str | None,
    hard_calls: list[str],
    workdir: str,
    tag: str,
) -> tuple[list[Call] | None, dict | None, str | None]:
    """Ingest under `hard_calls`, export to PLINK, and read the ALT copies."""
    dataset = os.path.join(workdir, f"{tag}.roar")
    command = [
        empiroar,
        "convert",
        "--from",
        "bgen",
        "--bgen",
        bgen,
        *hard_calls,
        "--output",
        dataset,
        "--working-dir",
        os.path.join(workdir, f"{tag}-work"),
        "--optimize-layout",
        "false",
        "--bgen-index-cache",
        "off",
    ]
    if sample:
        command += ["--bgen-sample", sample]
    problem = require_success(run(command), f"empiroar convert {' '.join(hard_calls)}")
    if problem:
        return None, None, problem
    prefix = os.path.join(workdir, f"{tag}_plink")
    problem = roar.export_to_plink(empiroar, dataset, prefix)
    if problem:
        return None, None, problem
    calls = roar.alt_copies_from_plink(prefix, EDGE_ALT).get(EDGE_LOCUS)
    if calls is None:
        return None, None, f"empiroar's export has no {EDGE_LOCUS} row"
    return calls, roar.ingest_report(dataset), None


def tool_calls(
    command: list[str], prefix: str, what: str
) -> tuple[list[Call] | None, str | None]:
    problem = require_success(run([*command, "--make-bed", "--out", prefix]), what)
    if problem:
        return None, problem
    calls = roar.alt_copies_from_plink(prefix, EDGE_ALT).get(EDGE_LOCUS)
    return calls, None if calls is not None else f"{what} wrote no {EDGE_LOCUS} row"


def judge_edges(
    name: str,
    fixture: EdgeFixture,
    ours: list[Call],
    theirs: list[Call],
    our_rule: Callable[[Probabilities | None], Call],
    their_rule: Callable[[Probabilities | None], Call],
    tool: str,
    why: str,
    expected_disagreements: int,
) -> CheckResult:
    """Each tool against its own rule, sample by sample; then the two tools.

    A disagreement between the tools passes only where the two rules disagree,
    and only in the number the fixture expects; every one is listed with its
    stored dosage.
    """
    if len(ours) != len(fixture.samples) or len(theirs) != len(fixture.samples):
        return CheckResult(
            name,
            Status.FAIL,
            f"{len(fixture.samples)} samples, empiroar {len(ours)} calls, {tool} {len(theirs)}",
        )
    listed = []
    for index, sample in enumerate(fixture.samples):
        probabilities = fixture.probabilities(sample)
        ours_expected = our_rule(probabilities)
        theirs_expected = their_rule(probabilities)
        if ours[index] != ours_expected:
            return CheckResult(
                name,
                Status.FAIL,
                f"{sample.label}: empiroar called {ours[index]}, its rule says {ours_expected}",
            )
        if theirs[index] != theirs_expected:
            return CheckResult(
                name,
                Status.FAIL,
                f"{sample.label}: {tool} called {theirs[index]}, its rule as modelled "
                f"says {theirs_expected}; investigate before trusting this check",
            )
        if ours_expected != theirs_expected:
            described = (
                f"dosage {float(dosage(probabilities)):.7f}"
                if probabilities
                else "missing"
            )
            listed.append(
                f"{sample.label} ({described}): empiroar {ours[index]}, {tool} {theirs[index]}"
            )
    agreed = len(fixture.samples) - len(listed)
    detail = f"{agreed} of {len(fixture.samples)} calls agree"
    if listed:
        detail += f"; {len(listed)} differ, each {why}: " + "; ".join(listed)
    if len(listed) != expected_disagreements:
        return CheckResult(
            name,
            Status.FAIL,
            f"expected {expected_disagreements} disagreement(s) with {tool}, found "
            f"{len(listed)}: the fixture does not exercise the edges it was built "
            f"for. {detail}",
        )
    return CheckResult(name, Status.OK, detail)


def check_hard_call_report(
    name: str, report: dict | None, expected: dict
) -> CheckResult | None:
    if report is None or report.get("hard_calls") != expected:
        return CheckResult(
            name,
            Status.FAIL,
            f"bgen_ingest_report.json hard_calls is "
            f"{None if report is None else report.get('hard_calls')}, expected {expected}",
        )
    return None


def compared(
    name: str,
    problems: tuple[str | None, ...],
    report: dict | None,
    expected_report: dict,
    judge: Callable[[], CheckResult],
) -> CheckResult:
    for problem in problems:
        if problem:
            return CheckResult(name, Status.FAIL, problem)
    return check_hard_call_report(name, report, expected_report) or judge()


def check_plink2_dosage(
    fixture: EdgeFixture,
    bgen: str,
    sample: str | None,
    empiroar: str,
    workdir: str,
    tools: Toolchain,
) -> CheckResult:
    """`--hard-calls dosage` against `plink2 --hard-call-threshold 0.1`."""
    name = "plink2 dosage 0.1 parity"
    if not tools.plink2:
        return skipped(name, "plink2")
    ours, report, problem = empiroar_calls(
        empiroar, bgen, sample, ["--hard-calls", "dosage"], workdir, "dosage"
    )
    theirs, their_problem = tool_calls(
        [tools.plink2, "--bgen", bgen, "ref-first"]
        + (["--sample", sample] if sample else [])
        + ["--hard-call-threshold", "0.1"],
        os.path.join(workdir, "plink2_dosage"),
        "plink2 --bgen --hard-call-threshold 0.1",
    )
    return compared(
        name,
        (problem, their_problem),
        report,
        {"rule": "dosage", "max_dosage_distance": 0.1, "field": "probabilities"},
        lambda: judge_edges(
            name,
            fixture,
            ours,
            theirs,
            empiroar_dosage_call,
            plink2_dosage_call,
            "plink2",
            "where plink2's dosage rounded to 1/16384 crosses the edge the exact "
            "dosage does not",
            fixture.plink2_disagreements,
        ),
    )


def check_plink19_probability(
    fixture: EdgeFixture,
    bgen: str,
    sample: str | None,
    empiroar: str,
    workdir: str,
    plink: tuple[str | None, str],
    floor: str,
    threshold: str,
) -> CheckResult:
    """`--hard-calls probability` against PLINK 1.9 `--hard-call-threshold`."""
    name = f"PLINK 1.9 probability {floor} parity"
    path, looked = plink
    if path is None:
        return CheckResult(name, Status.SKIPPED, f"PLINK 1.9 not found ({looked})")
    plink = path
    ours, report, problem = empiroar_calls(
        empiroar,
        bgen,
        sample,
        ["--hard-calls", "probability", "--hard-call-min-probability", floor],
        workdir,
        f"probability_{floor}",
    )
    theirs, their_problem = tool_calls(
        [plink, "--bgen", bgen]
        + (["--sample", sample] if sample else [])
        + ["--hard-call-threshold", threshold],
        os.path.join(workdir, f"plink19_{floor}"),
        f"PLINK 1.9 --bgen --hard-call-threshold {threshold}",
    )
    rule = partial(probability_call, floor=Fraction(floor))
    return compared(
        name,
        (problem, their_problem),
        report,
        {
            "rule": "probability",
            "min_probability": float(floor),
            "field": "probabilities",
        },
        lambda: judge_edges(
            name, fixture, ours, theirs, rule, rule, "PLINK 1.9", "", 0
        ),
    )


def run_edge_fixture(
    fixture: EdgeFixture, empiroar: str, root: str, tools: Toolchain
) -> list[CheckResult]:
    workdir = os.path.join(root, fixture.name)
    os.makedirs(workdir, exist_ok=True)
    bgen, sample = write_edge_fixture(fixture, workdir)
    results = [check_plink2_dosage(fixture, bgen, sample, empiroar, workdir, tools)]
    plink = plink19() if fixture.plink19_floors else (None, "")
    results.extend(
        check_plink19_probability(
            fixture, bgen, sample, empiroar, workdir, plink, floor, threshold
        )
        for floor, threshold in fixture.plink19_floors
    )
    return results
