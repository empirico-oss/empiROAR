#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""VCF dosage hard calls: `--hard-calls dosage` at 0.1 against plink2's import.

Writes synthetic biallelic VCFs whose samples sit on, inside and just past
every window edge of `--hard-call-max-dosage-distance 0.1` (0.1, 0.9, 1.1 and
1.9). One stores `DS`, one `GP`, and one `GT:DS:GP` whose `GT` and `GP` call
every sample differently from its `DS`. empiroar converts each fixture, and
plink2 imports it with `dosage=DS` or `dosage=GP` at `--hard-call-threshold
0.1`. Each tool's calls are held to a model of its own rule:

* empiroar: the closed windows `[0, t]`, `[1 - t, 1 + t]` and `[2 - t, 2]`,
  het first, missing otherwise. The dosage, the four bounds and the `GP` sum
  are f32, so a bound is `f32(0.1)` and so on, not the decimal edge.
* plink2: the same windows, exactly, on the dosage rounded to a whole number
  of 1/16384ths. A `DS` dosage on a half unit rounds up. A `GP` dosage on a
  half unit rounds either way depending on how the probabilities are split, so
  no rule describes it and the model refuses a fixture that has one. A sample
  whose dosage field is `.` keeps its `GT` call, where empiroar, reading one
  field, calls it missing.

A call off its tool's model fails the run. The tools must then disagree on
exactly the samples where the models do, which each fixture pins by label.
A missing plink2 fails the run unless `--allow-missing-tools`.

    uv run tests/vcf_reference_oracle/dosage_parity.py

`probe_gp_half_units.py` re-observes the `GP` half-unit rounding.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "bgen_reference_oracle"))

from bgen_oracle import roar  # noqa: E402
from empiroar_oracle.tools import (  # noqa: E402
    CheckResult,
    Status,
    Toolchain,
    build_empiroar,
    failed,
    ok,
    require_success,
    run,
    skipped,
)

#: ALT copies, or `None` for a missing call.
Call = int | None

MAX_DOSAGE_DISTANCE = "0.1"
T = Fraction(MAX_DOSAGE_DISTANCE)
EDGES = (T, 1 - T, 1 + T, 2 - T)
PLINK2_UNITS = 16384
HALF_UNIT = Fraction(1, 2 * PLINK2_UNITS)

CHROM, POS, VARIANT_ID, REF, ALT = "1", 100, "edge", "A", "G"
CALL_NAMES = {0: "hom-ref", 1: "het", 2: "hom-alt", None: "missing"}
FORMAT_HEADERS = {
    "GT": '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    "DS": '##FORMAT=<ID=DS,Number=A,Type=Float,Description="ALT dosage">',
    "GP": '##FORMAT=<ID=GP,Number=G,Type=Float,Description="Genotype probabilities">',
}


# ---------------------------------------------------------------------------
# The two rules
# ---------------------------------------------------------------------------


def f32_step(value: Fraction) -> Fraction:
    """The binary32 spacing at a positive normal `value`."""
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** exponent > value:
        exponent -= 1
    return Fraction(2) ** (exponent - 23)


def f32(value: Fraction) -> Fraction:
    """`value` rounded to the nearest binary32, ties to even."""
    if value == 0:
        return value
    step = f32_step(value)
    return round(value / step) * step


@dataclass(frozen=True)
class Windows:
    hom_ref_max: Fraction
    het_min: Fraction
    het_max: Fraction
    hom_alt_min: Fraction

    def call(self, dosage: Fraction | None) -> Call:
        if dosage is None or not 0 <= dosage <= 2:
            return None
        if self.het_min <= dosage <= self.het_max:
            return 1
        if dosage <= self.hom_ref_max:
            return 0
        if self.hom_alt_min <= dosage:
            return 2
        return None

    def bounds(self) -> tuple[Fraction, ...]:
        """In `EDGES` order."""
        return (self.hom_ref_max, self.het_min, self.het_max, self.hom_alt_min)


EXACT_WINDOWS = Windows(T, 1 - T, 1 + T, 2 - T)
_T32 = f32(T)
EMPIROAR_WINDOWS = Windows(_T32, f32(1 - _T32), f32(1 + _T32), f32(2 - _T32))


def stated_dosage(field: str, text: str) -> Fraction | None:
    """The ALT dosage a `DS` or `GP` value states, in exact arithmetic."""
    if text == ".":
        return None
    if field == "DS":
        return Fraction(text)
    _, het, hom_alt = (Fraction(p) for p in text.split(","))
    return het + 2 * hom_alt


def empiroar_dosage(field: str, text: str) -> Fraction | None:
    """`DS` parsed to f32, or the f32 sum of `GP[i] * i` in index order.

    Diploid, so the `2 / ploidy` rescale is exact and omitted.
    """
    if text == ".":
        return None
    if field == "DS":
        return f32(Fraction(text))
    total = Fraction(0)
    for copies, probability in enumerate(text.split(",")):
        total = f32(total + f32(Fraction(probability)) * copies)
    return total


def plink2_dosage(field: str, text: str) -> Fraction | None:
    """The stated dosage as a whole number of 1/16384ths."""
    stated = stated_dosage(field, text)
    if stated is None:
        return None
    units = stated * PLINK2_UNITS
    if field == "DS":
        return Fraction(math.floor(units + Fraction(1, 2)), PLINK2_UNITS)
    if units.denominator == 2:
        raise ValueError(
            f"GP {text} states a dosage on a half 1/16384th, which plink2 rounds "
            "either way depending on the split; keep GP fixtures off half units"
        )
    return Fraction(round(units), PLINK2_UNITS)


GT_CALLS = {"0/0": 0, "0/1": 1, "1/1": 2, "./.": None}


def empiroar_call(field: str, values: dict[str, str]) -> Call:
    """One field per run: a missing value is a missing call."""
    return EMPIROAR_WINDOWS.call(empiroar_dosage(field, values[field]))


def plink2_call(field: str, values: dict[str, str]) -> Call:
    """A sample whose dosage field is `.` keeps its `GT` call."""
    if values[field] == "." and "GT" in values:
        return GT_CALLS[values["GT"]]
    return EXACT_WINDOWS.call(plink2_dosage(field, values[field]))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    label: str
    #: FORMAT key to the value written for this sample.
    values: dict[str, str]


@dataclass(frozen=True)
class Fixture:
    name: str
    #: The FORMAT keys written, in order.
    keys: tuple[str, ...]
    #: The field both tools read: `DS`, or `GP` when no `DS` is declared.
    field: str
    samples: tuple[Sample, ...]
    #: The labels of the samples plink2 is expected to call differently. Any
    #: other set fails, so a fixture cannot lose or trade its edge samples
    #: unnoticed.
    disagreements: frozenset[str]
    #: How many `GP` samples have a most probable genotype other than the
    #: whole genotype nearest their dosage.
    argmax_divergent: int = 0

    def __post_init__(self) -> None:
        labels = [sample.label for sample in self.samples]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{self.name}: sample labels are not unique")

    @property
    def sample_ids(self) -> list[str]:
        return [f"S{index:03d}" for index in range(len(self.samples))]

    def texts(self) -> list[str]:
        return [sample.values[self.field] for sample in self.samples]


def decimal(value: Fraction) -> str:
    """The exact decimal expansion of a value whose denominator is 2^a 5^b."""
    with localcontext() as context:
        context.prec = 80
        text = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    if Fraction(text) != value:
        raise ValueError(f"{value} has no short exact decimal expansion")
    return text.rstrip("0").rstrip(".") if "." in text else text


def edge_offsets(edge: Fraction, bound: Fraction) -> list[tuple[str, Fraction]]:
    """The dosages around `edge` where either rule can turn, with near misses.

    `bound` is empiroar's f32 bound for `edge`. plink2's rounding moves a
    dosage up to half a 1/16384th, so a millionth past the edge is called by
    plink2 as if inside. The f32 bound and its neighbours are where empiroar's
    window ends; the point between the edge and the bound is inside it but
    past the decimal edge. The half units are where plink2's rounding turns.
    """
    millionth, ten_thousandth = Fraction(1, 10**6), Fraction(1, 10**4)
    step = f32_step(bound)
    below = math.floor(edge * PLINK2_UNITS)
    points = [
        ("on the edge", edge),
        ("a ten-thousandth below", edge - ten_thousandth),
        ("a ten-thousandth above", edge + ten_thousandth),
        ("a millionth below", edge - millionth),
        ("a millionth above", edge + millionth),
        ("empiroar's f32 bound", bound),
        ("one f32 step below the bound", bound - step),
        ("one f32 step above the bound", bound + step),
        ("between the edge and the f32 bound", (edge + bound) / 2),
    ]
    for units in (below, below + 1):
        points.append((f"{units}/16384", Fraction(units, PLINK2_UNITS)))
    for units in (below - 1, below, below + 1):
        points.append((f"{units}.5/16384", Fraction(2 * units + 1, 2 * PLINK2_UNITS)))
    return points


def unique(samples: list[Sample], field: str) -> tuple[Sample, ...]:
    """`samples` with each written value once, so no call is counted twice."""
    seen, out = set(), []
    for sample in samples:
        key = sample.values[field]
        if key not in seen:
            seen.add(key)
            out.append(sample)
    return tuple(out)


ANCHOR_DOSAGES = ("0", "1", "2", "0.5", "1.5")


def ds_samples() -> tuple[Sample, ...]:
    out = [Sample(f"DS {text}", {"DS": text}) for text in ANCHOR_DOSAGES]
    out.append(Sample("DS missing", {"DS": "."}))
    for edge, bound in zip(EDGES, EMPIROAR_WINDOWS.bounds()):
        for where, value in edge_offsets(edge, bound):
            out.append(Sample(f"edge {decimal(edge)}, {where}", {"DS": decimal(value)}))
    return unique(out, "DS")


def gp_text(probabilities: tuple[Fraction, Fraction, Fraction]) -> str:
    if sum(probabilities) != 1 or min(probabilities) < 0:
        raise ValueError(f"{probabilities} is not a probability vector")
    return ",".join(decimal(p) for p in probabilities)


def het_split(dosage: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    """All the mass on het and the nearer homozygote."""
    if dosage <= 1:
        return 1 - dosage, dosage, Fraction(0)
    return Fraction(0), 2 - dosage, dosage - 1


def hom_split(dosage: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    """No het mass, so at 0.9 and 1.1 the most probable genotype is a
    homozygote while the nearest whole dosage is het."""
    return 1 - dosage / 2, Fraction(0), dosage / 2


#: The most probable genotype is not the whole genotype nearest the dosage.
DIVERGENT_GP = ("0.52,0,0.48", "0.47,0.1,0.43", "0.55,0.05,0.4", "0.4,0.05,0.55")


def gp_samples() -> tuple[Sample, ...]:
    out = [Sample(f"GP {text}", {"GP": text}) for text in DIVERGENT_GP]
    out += [
        Sample(f"GP {text}", {"GP": text})
        for text in ("1,0,0", "0,1,0", "0,0,1", "0.5,0,0.5")
    ]
    out.append(Sample("GP missing", {"GP": "."}))
    for edge, bound in zip(EDGES, EMPIROAR_WINDOWS.bounds()):
        for where, value in edge_offsets(edge, bound):
            if (value * PLINK2_UNITS).denominator == 2:
                continue
            for split in (het_split, hom_split):
                out.append(
                    Sample(
                        f"edge {decimal(edge)}, {where}, {split.__name__.replace('_', ' ')}",
                        {"GP": gp_text(split(value))},
                    )
                )
    return unique(out, "GP")


def with_decoys(samples: tuple[Sample, ...]) -> tuple[Sample, ...]:
    """Each `DS` sample with a `GT` and a certain `GP` that both call it as
    neither tool's `DS` rule does, so reading either field instead fails."""
    out = []
    for sample in samples:
        text = sample.values["DS"]
        calls = {empiroar_call("DS", sample.values), plink2_call("DS", sample.values)}
        decoy = 2 if 2 not in calls else 0
        values = {
            "GT": "1/1" if decoy == 2 else "0/0",
            "DS": text,
            "GP": "0,0,1" if decoy == 2 else "1,0,0",
        }
        out.append(Sample(sample.label, values))
    return tuple(out)


#: Per edge, a millionth past it and one f32 step past empiroar's bound:
#: empiroar calls them missing, and plink2 rounds them back onto the window.
PAST_THE_EDGE = frozenset(
    {
        "edge 0.1, a millionth above",
        "edge 0.1, one f32 step above the bound",
        "edge 0.9, a millionth below",
        "edge 0.9, one f32 step below the bound",
        "edge 1.1, a millionth above",
        "edge 1.1, one f32 step above the bound",
        "edge 1.9, a millionth below",
        "edge 1.9, one f32 step below the bound",
    }
)
#: The half units past 0.9 and 1.9, which plink2 rounds up onto the window.
#: Those past 0.1 and 1.1 round up away from it, and agree.
DS_HALF_UNITS_ROUNDED_ON = frozenset(
    {"edge 0.9, 14745.5/16384", "edge 1.9, 31129.5/16384"}
)

FIXTURES: list[Fixture] = [
    Fixture(
        "ds_only",
        ("DS",),
        "DS",
        ds_samples(),
        disagreements=PAST_THE_EDGE | DS_HALF_UNITS_ROUNDED_ON,
    ),
    Fixture(
        "gp_only",
        ("GP",),
        "GP",
        gp_samples(),
        disagreements=frozenset(
            f"{label}, {split}"
            for label in PAST_THE_EDGE
            for split in ("het split", "hom split")
        ),
        # The four `DIVERGENT_GP` vectors, and the no-het split of each of
        # the 11 dosages around 0.9 and around 1.1, whose argmax is a
        # homozygote; 16 of the 26 are called het.
        argmax_divergent=26,
    ),
    # The `ds_only` disagreements, and the sample with no `DS`, which plink2
    # calls from its decoy `GT`.
    Fixture(
        "gt_ds_gp",
        ("GT", "DS", "GP"),
        "DS",
        with_decoys(ds_samples()),
        disagreements=PAST_THE_EDGE | DS_HALF_UNITS_ROUNDED_ON | {"DS missing"},
    ),
]


def write_vcf(fixture: Fixture, path: str) -> None:
    header = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID={CHROM},length=1000>",
        *(FORMAT_HEADERS[key] for key in fixture.keys),
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(fixture.sample_ids),
    ]
    cells = [":".join(s.values[key] for key in fixture.keys) for s in fixture.samples]
    record = [CHROM, str(POS), VARIANT_ID, REF, ALT, ".", "PASS", "."]
    record += [":".join(fixture.keys), *cells]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join([*header, "\t".join(record)]) + "\n")


# ---------------------------------------------------------------------------
# Running the tools
# ---------------------------------------------------------------------------


def expected_hard_calls(fixture: Fixture) -> dict:
    return {
        "rule": "dosage",
        "max_dosage_distance": float(MAX_DOSAGE_DISTANCE),
        "field": fixture.field,
    }


def empiroar_calls(
    empiroar: str, vcf: str, fixture: Fixture, workdir: str
) -> tuple[list[Call] | None, str | None]:
    """Convert under `--hard-calls dosage`, export to PLINK, read ALT copies."""
    dataset = os.path.join(workdir, "out.roar")
    done = run(
        [
            empiroar,
            "--threads",
            "1",
            "convert",
            "--from",
            "vcf",
            "--vcf",
            vcf,
            "--output",
            dataset,
            "--working-dir",
            os.path.join(workdir, "convert-work"),
            "--write-mode",
            "overwrite",
            "--optimize-layout=false",
            "--vcf-index-cache",
            "off",
            "--hard-calls",
            "dosage",
            "--hard-call-max-dosage-distance",
            MAX_DOSAGE_DISTANCE,
        ]
    )
    problem = require_success(done, "empiroar convert --hard-calls dosage")
    if problem:
        return None, problem
    with open(os.path.join(dataset, "vcf_ingest_report.json"), encoding="utf-8") as f:
        recorded = {
            "vcf_ingest_report.json": json.load(f).get("hard_calls"),
            "metadata.json": roar.dataset_metadata(dataset).get("hard_calls"),
        }
    for where, hard_calls in recorded.items():
        if hard_calls != expected_hard_calls(fixture):
            return None, f"{where} records hard_calls {hard_calls}"
    if roar.sample_ids(dataset) != fixture.sample_ids:
        return None, "the dataset's sample order differs from the VCF's"

    prefix = os.path.join(workdir, "empiroar_plink")
    problem = roar.export_to_plink(empiroar, dataset, prefix)
    if problem:
        return None, problem
    if fam_sample_ids(prefix) != fixture.sample_ids:
        return None, "empiroar's exported .fam sample order differs from the VCF's"
    copies = roar.alt_copies_from_plink(prefix, ALT)
    if set(copies) != {(CHROM, POS)}:
        return None, f"empiroar's export has loci {sorted(copies)}, not {CHROM}:{POS}"
    return copies[(CHROM, POS)], None


def fam_sample_ids(prefix: str) -> list[str]:
    """The IIDs of a `.fam`, in row order: the order `.bed` calls are read in."""
    with open(f"{prefix}.fam", encoding="utf-8") as handle:
        return [line.split()[1] for line in handle if line.strip()]


def plink2_calls(
    plink2: str, vcf: str, fixture: Fixture, workdir: str
) -> tuple[list[Call] | None, str | None]:
    """Import with `dosage=<field>`, keep only the hard calls, count ALT."""
    prefix = os.path.join(workdir, "plink2")
    imported = run(
        [
            plink2,
            "--vcf",
            vcf,
            f"dosage={fixture.field}",
            "--double-id",
            "--hard-call-threshold",
            MAX_DOSAGE_DISTANCE,
            "--import-dosage-certainty",
            "0",
            "--threads",
            "1",
            "--make-pgen",
            "erase-dosage",
            "--out",
            prefix,
        ]
    )
    problem = require_success(imported, f"plink2 --vcf dosage={fixture.field}")
    if problem:
        return None, problem
    counted = os.path.join(workdir, "counted_allele.txt")
    with open(counted, "w", encoding="utf-8") as handle:
        handle.write(f"{VARIANT_ID}\t{ALT}\n")
    exported = run(
        [
            plink2,
            "--pfile",
            prefix,
            "--export",
            "A",
            "--export-allele",
            counted,
            "--threads",
            "1",
            "--out",
            prefix,
        ]
    )
    problem = require_success(exported, "plink2 --export A")
    if problem:
        return None, problem

    with open(f"{prefix}.raw", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in handle]
    if [row[header.index("IID")] for row in rows] != fixture.sample_ids:
        return None, "plink2's --export A sample order differs from the VCF's"
    column = header.index(f"{VARIANT_ID}_{ALT}")
    return [None if row[column] == "NA" else int(row[column]) for row in rows], None


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


def argmax_differs(text: str) -> bool:
    """`GP` whose unique most probable genotype is not the whole genotype
    uniquely nearest its dosage."""
    if text == ".":
        return False
    probabilities = [Fraction(p) for p in text.split(",")]
    best = max(probabilities)
    dosage = probabilities[1] + 2 * probabilities[2]
    if probabilities.count(best) != 1 or dosage % 1 == Fraction(1, 2):
        return False
    return probabilities.index(best) != round(dosage)


def check_coverage(fixture: Fixture) -> CheckResult:
    """Samples on every edge and within half a 1/16384th of it on both sides,
    and the pinned number of `GP` samples whose argmax is not the nearest
    whole dosage."""
    name = "fixture covers its edge cases"
    stated = [stated_dosage(fixture.field, text) for text in fixture.texts()]
    stated = [value for value in stated if value is not None]
    missing = []
    for edge in EDGES:
        for side, test in (
            ("on", lambda d, e=edge: d == e),
            ("just below", lambda d, e=edge: e - HALF_UNIT < d < e),
            ("just above", lambda d, e=edge: e < d < e + HALF_UNIT),
        ):
            if not any(test(value) for value in stated):
                missing.append(f"no sample {side} {decimal(edge)}")
    if fixture.field == "GP":
        divergent = sum(argmax_differs(text) for text in fixture.texts())
        if divergent != fixture.argmax_divergent:
            missing.append(
                f"{divergent} GP sample(s) whose argmax is not the nearest whole "
                f"dosage, expected {fixture.argmax_divergent}"
            )
    if missing:
        return failed(name, "; ".join(missing))
    return ok(name)


def off_model(
    fixture: Fixture,
    calls: list[Call],
    rule: Callable[[str, dict[str, str]], Call],
    tool: str,
) -> str | None:
    """The first sample `tool` called other than its rule, described."""
    if len(calls) != len(fixture.samples):
        return f"{len(fixture.samples)} samples, {tool} returned {len(calls)} calls"
    for sample, call in zip(fixture.samples, calls):
        expected = rule(fixture.field, sample.values)
        if call != expected:
            return (
                f"{sample.label} ({fixture.field} {sample.values[fixture.field]}): "
                f"{tool} called {CALL_NAMES[call]}, its rule as modelled says "
                f"{CALL_NAMES[expected]}"
            )
    return None


def check_empiroar(fixture: Fixture, ours: list[Call]) -> CheckResult:
    name = "empiroar follows its dosage rule"
    problem = off_model(fixture, ours, empiroar_call, "empiroar")
    if problem:
        return failed(name, problem)
    return CheckResult(name, Status.OK, f"{len(ours)} calls")


def explain(fixture: Fixture, sample: Sample, ours: Call, theirs: Call) -> str:
    text = sample.values[fixture.field]
    stated = stated_dosage(fixture.field, text)
    if stated is None:
        return (
            f"{sample.label}: {fixture.field} . and GT {sample.values.get('GT')}; "
            f"empiroar {CALL_NAMES[ours]}, plink2 {CALL_NAMES[theirs]} from GT"
        )
    units = plink2_dosage(fixture.field, text) * PLINK2_UNITS
    return (
        f"{sample.label}: {fixture.field} {text} (dosage {decimal(stated)}); "
        f"empiroar {CALL_NAMES[ours]} at f32 "
        f"{float(empiroar_dosage(fixture.field, text)):.9g}, plink2 "
        f"{CALL_NAMES[theirs]} at {units}/16384"
    )


def check_plink2(fixture: Fixture, ours: list[Call], theirs: list[Call]) -> CheckResult:
    """plink2 against its modelled rule, then the two tools sample by sample."""
    name = "plink2 dosage parity"
    problem = off_model(fixture, theirs, plink2_call, "plink2")
    if problem:
        return failed(name, f"{problem}; investigate before trusting this check")
    differ = [
        (sample.label, explain(fixture, sample, mine, plink))
        for sample, mine, plink in zip(fixture.samples, ours, theirs)
        if mine != plink
    ]
    detail = (
        f"{len(fixture.samples) - len(differ)} of {len(fixture.samples)} calls agree; "
        f"{len(differ)} differ, each where the two modelled rules do"
    )
    detail += "".join(f"\n        {line}" for _, line in differ)
    found = {label for label, _ in differ}
    if found != fixture.disagreements:
        unexpected = sorted(found - fixture.disagreements)
        absent = sorted(fixture.disagreements - found)
        return failed(
            name,
            f"the disagreements are not the pinned set (unexpected: {unexpected}; "
            f"pinned but absent: {absent}): the fixture no longer exercises the "
            f"edges it was built for. {detail}",
        )
    return CheckResult(name, Status.OK, detail)


def run_fixture(
    fixture: Fixture, empiroar: str, plink2: str | None, root: str
) -> list[CheckResult]:
    workdir = os.path.join(root, fixture.name)
    os.makedirs(workdir, exist_ok=True)
    vcf = os.path.join(workdir, f"{fixture.name}.vcf")
    write_vcf(fixture, vcf)

    results = [check_coverage(fixture)]
    ours, problem = empiroar_calls(empiroar, vcf, fixture, workdir)
    results.append(
        failed("empiroar follows its dosage rule", problem)
        if problem
        else check_empiroar(fixture, ours)
    )
    if plink2 is None:
        return [*results, skipped("plink2 dosage parity", "plink2")]
    theirs, problem = plink2_calls(plink2, vcf, fixture, workdir)
    if problem or ours is None:
        detail = problem or "no empiroar calls to compare against"
        return [*results, failed("plink2 dosage parity", detail)]
    return [*results, check_plink2(fixture, ours, theirs)]


def is_executable(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--empiroar",
        default=os.environ.get("EMPIROAR"),
        help="use this binary (default: $EMPIROAR, else build the debug CLI)",
    )
    parser.add_argument("--workdir", help="keep the workspace here")
    parser.add_argument("--fixture", action="append", help="run only these fixtures")
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit zero when the plink2 checks skip because plink2 is missing",
    )
    args = parser.parse_args()

    tools = Toolchain.discover([("plink2", "PLINK2")])
    print(f"External tools: {tools.summary()}")
    unknown = sorted(set(args.fixture or ()) - {f.name for f in FIXTURES})
    if unknown:
        raise SystemExit(
            f"unknown fixture(s) {unknown}; the fixtures are "
            f"{[f.name for f in FIXTURES]}"
        )
    selected = [f for f in FIXTURES if not args.fixture or f.name in args.fixture]

    plink2 = tools.get("plink2")
    if plink2 and not is_executable(plink2):
        where = "PLINK2" if os.environ.get("PLINK2") else "plink2 on PATH"
        raise SystemExit(f"{where} is {plink2}, which is not an executable file")
    if args.empiroar and not is_executable(args.empiroar):
        raise SystemExit(
            f"--empiroar (or $EMPIROAR) is {args.empiroar}, which is not an "
            "executable file"
        )
    empiroar = args.empiroar or build_empiroar(REPO_ROOT)
    if not is_executable(empiroar):
        raise SystemExit(f"cargo build left no empiroar binary at {empiroar}")
    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-vcf-dosage-parity.")
    os.makedirs(root, exist_ok=True)
    print(f"Oracle workspace: {root}\n")

    tally = {status: 0 for status in Status}
    for fixture in selected:
        print(
            f"  {fixture.name} ({len(fixture.samples)} samples, reads {fixture.field})"
        )
        for result in run_fixture(fixture, empiroar, plink2, root):
            tally[result.status] += 1
            print(result.line())
        print()

    print(
        f"Summary: {tally[Status.OK]} OK, {tally[Status.SKIPPED]} SKIPPED, "
        f"{tally[Status.FAIL]} FAIL"
    )
    if tally[Status.FAIL]:
        return 1
    if tally[Status.SKIPPED]:
        if not args.allow_missing_tools:
            print(
                "\nThe plink2 parity checks did not run: plink2 was not found (set "
                "PLINK2 or put it on PATH), or pass --allow-missing-tools if a "
                "partial run is expected here.",
                file=sys.stderr,
            )
            return 1
        print(
            "\n--allow-missing-tools: the plink2 parity checks did not run and are "
            "not counted as a pass."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
