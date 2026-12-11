"""What each case asserts, and against which external tool."""

from __future__ import annotations

import hashlib
import json
import os

from empiroar_oracle.tools import (
    CheckResult,
    Status,
    combined_output,
    failed,
    ok,
    require_success,
    run,
    skipped,
)

from .fixtures import Cohort

#: `--pgen-diff` compares only the *overlap* of two filesets, so counts and ids
#: are compared separately or a dropped variant would go unnoticed.
DIFF_CHECK = "plink2 --pgen-diff reports no discordance"


def make_fixture(cohort: Cohort, workdir: str, plink2: str | None) -> tuple[str | None, str]:
    """Write the cohort as a VCF and let plink2 turn it into a PGEN.

    plink2 chooses the record encodings, which is the point: this harness must
    read what plink2 actually writes, not what we would have written.
    """
    if not plink2:
        return None, "plink2 not found"
    vcf = os.path.join(workdir, f"{cohort.name}.vcf")
    cohort.write_vcf(vcf)
    prefix = os.path.join(workdir, "source")
    done = run([plink2, "--vcf", vcf, "--make-pgen", "--out", prefix, "--silent"])
    problem = require_success(done, "plink2 --make-pgen")
    if problem:
        return None, problem
    return prefix, ""


def read_pvar_loci(prefix: str) -> list[tuple[str, int]]:
    loci = []
    with open(f"{prefix}.pvar", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.split()
            loci.append((fields[0], int(fields[1])))
    return loci


def read_vcf_calls(path: str) -> dict[tuple[str, int], str]:
    table = {"0/0": "0", "0/1": "1", "1/0": "1", "1/1": "2", "./.": "."}
    out = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            calls = "".join(
                table[gt.split(":")[0].replace("|", "/")] for gt in fields[9:]
            )
            out[(fields[0], int(fields[1]))] = calls
    return out


def normalise(loci: dict[tuple[str, int], str]) -> dict[tuple[str, int], str]:
    """Compare by locus with the chromosome prefix stripped.

    empiroar canonicalises chromosome names, so a `.pvar` saying `1` becomes
    `chr1` in a ROAR id and in anything exported from it. That is deliberate and
    shared with the VCF and BGEN paths, so the oracle compares loci rather than
    id strings.
    """
    return {(chrom.removeprefix("chr"), pos): calls for (chrom, pos), calls in loci.items()}


def check_ingest_matches_plink2(
    empiroar: str,
    source_prefix: str,
    cohort: Cohort,
    workdir: str,
    plink2: str | None,
) -> list[CheckResult]:
    """`--from pgen` must agree with plink2 about every genotype."""
    name = "empiroar --from pgen matches plink2 --export vcf"
    if not plink2:
        return [skipped(name, "plink2")]

    exported = os.path.join(workdir, "plink2_view")
    done = run(
        [plink2, "--pfile", source_prefix, "--export", "vcf", "--out", exported, "--silent"]
    )
    problem = require_success(done, "plink2 --export vcf")
    if problem:
        return [failed(name, problem)]

    dataset = os.path.join(workdir, "ingested.roar")
    done = run(
        [
            empiroar,
            "convert",
            "--from",
            "pgen",
            "--pgen",
            f"{source_prefix}.pgen",
            "--output",
            dataset,
            "--working-dir",
            os.path.join(workdir, "convert-work"),
            "--optimize-layout",
            "false",
        ]
    )
    problem = require_success(done, "empiroar convert --from pgen")
    if problem:
        return [failed("empiroar ingest", problem)]

    # Round-tripping out to a fileset again is how the ingested calls are read
    # back without going through empiroar's own reader twice.
    round_tripped = os.path.join(workdir, "reexported")
    done = run(
        [
            empiroar,
            "convert",
            "--to",
            "pgen",
            "--input",
            dataset,
            "--output",
            round_tripped,
            "--working-dir",
            os.path.join(workdir, "export-work"),
        ]
    )
    problem = require_success(done, "empiroar convert --to pgen")
    if problem:
        return [failed("empiroar export", problem)]

    ours = os.path.join(workdir, "ours_view")
    done = run([plink2, "--pfile", round_tripped, "--export", "vcf", "--out", ours, "--silent"])
    problem = require_success(done, "plink2 reading our export")
    if problem:
        return [failed("plink2 reads our export", problem)]

    theirs = normalise(read_vcf_calls(f"{exported}.vcf"))
    mine = normalise(read_vcf_calls(f"{ours}.vcf"))
    truth = normalise(
        {(chrom, pos): calls for (chrom, pos), calls in cohort.expected_calls().items()}
    )

    results = [ok("empiroar ingest"), ok("plink2 reads our export")]

    if set(theirs) != set(mine):
        only_theirs = sorted(set(theirs) - set(mine))[:3]
        only_mine = sorted(set(mine) - set(theirs))[:3]
        return results + [
            failed(
                name,
                f"variant sets differ: missing {only_theirs}, extra {only_mine}",
            )
        ]

    mismatches = [locus for locus in theirs if theirs[locus] != mine[locus]]
    if mismatches:
        locus = mismatches[0]
        return results + [
            failed(
                name,
                f"{len(mismatches)} variant(s) differ; first {locus}: "
                f"plink2 {theirs[locus][:40]} vs empiroar {mine[locus][:40]}",
            )
        ]
    results.append(ok(name))

    # And both must match the data the cohort was generated from, which catches
    # the case where empiroar and plink2 agree on the same wrong answer.
    against_truth = [
        locus for locus in truth if locus in mine and truth[locus] != mine[locus]
    ]
    truth_name = "the round trip matches the generated genotypes"
    if against_truth:
        locus = against_truth[0]
        results.append(
            failed(
                truth_name,
                f"{len(against_truth)} variant(s) differ; first {locus}: "
                f"expected {truth[locus][:40]} got {mine[locus][:40]}",
            )
        )
    else:
        results.append(ok(truth_name))

    return results


def check_pgen_diff(
    round_tripped_prefix: str, source_prefix: str, workdir: str, plink2: str | None
) -> list[CheckResult]:
    """plink2's own two-fileset comparison, including missing-versus-called.

    `include-missing` is load-bearing. Without it plink2 does *not* count a
    genotype that is missing on one side and called on the other, which is
    exactly the discrepancy a hard-call pipeline is most likely to introduce.
    """
    if not plink2:
        return [skipped(DIFF_CHECK, "plink2")]

    out = os.path.join(workdir, "diff")
    done = run(
        [
            plink2,
            "--pfile",
            round_tripped_prefix,
            "--pgen-diff",
            source_prefix,
            "include-missing",
            "--out",
            out,
            "--silent",
        ]
    )
    problem = require_success(done, "plink2 --pgen-diff")
    if problem:
        return [failed(DIFF_CHECK, f"{problem}\n{combined_output(done)[-400:]}")]

    report = f"{out}.pdiff"
    if not os.path.exists(report):
        return [failed(DIFF_CHECK, "plink2 wrote no .pdiff report")]
    with open(report, encoding="utf-8") as handle:
        rows = [line for line in handle if not line.startswith("#")]
    if rows:
        return [
            failed(
                DIFF_CHECK,
                f"{len(rows)} discordant genotype(s); first: {rows[0].strip()}",
            )
        ]
    return [ok(DIFF_CHECK)]


def check_counts_match(
    round_tripped_prefix: str, source_prefix: str
) -> list[CheckResult]:
    """`--pgen-diff` compares the overlap only, so the extents are checked here.

    A round trip that silently dropped every variant on chromosome 2 would
    produce an empty `.pdiff` and pass the check above.
    """
    name = "the round trip keeps every sample and variant"
    source_loci = read_pvar_loci(source_prefix)
    ours_loci = read_pvar_loci(round_tripped_prefix)

    if len(source_loci) != len(ours_loci):
        return [
            failed(
                name,
                f"{len(source_loci)} variant(s) in, {len(ours_loci)} out",
            )
        ]
    if normalise({k: "" for k in source_loci}).keys() != normalise(
        {k: "" for k in ours_loci}
    ).keys():
        return [failed(name, "the same number of variants, but not the same loci")]

    def samples(prefix: str) -> list[str]:
        out = []
        with open(f"{prefix}.psam", encoding="utf-8") as handle:
            header = None
            for line in handle:
                if line.startswith("#"):
                    header = line.lstrip("#").split()
                    continue
                fields = line.split()
                column = header.index("IID") if header and "IID" in header else 1
                out.append(fields[column])
        return out

    source_samples = samples(source_prefix)
    our_samples = samples(round_tripped_prefix)
    if source_samples != our_samples:
        return [
            failed(
                name,
                f"{len(source_samples)} sample(s) in, {len(our_samples)} out"
                if len(source_samples) != len(our_samples)
                else "the same samples in a different order",
            )
        ]
    return [ok(name)]


#: Below this the header and the companions dominate the total, so a ratio says
#: nothing about the record encoder and the check reports without enforcing.
SIZE_FLOOR_BYTES = 64 * 1024

#: How much larger than plink2's our `.pgen` may be. Our chooser takes the exact
#: minimum over the complete set of record encodings the specification defines
#: for biallelic hard calls, so per record it cannot lose; the slack covers
#: header index widths and the sequence-level LD base choices, where plink2's
#: greedy assignment and ours can legitimately differ.
PGEN_SIZE_TOLERANCE = 1.10


def check_sizes(round_tripped_prefix: str, source_prefix: str) -> list[CheckResult]:
    """Compare bytes per fileset member against the one plink2 wrote.

    Per member rather than per fileset, deliberately. Our `.pvar` rebuilds the
    `ID` column as `chrom:pos:REF:ALT`, which is longer than an rsID, and drops
    `QUAL`/`FILTER`/`INFO`/`CM`; our `.psam` drops `FID`/`SID`/`SEX`. The
    companions therefore differ in both directions for reasons that have nothing
    to do with record compression, and one combined number would let a `.pvar`
    difference mask whether the `.pgen` itself reached parity.
    """
    results: list[CheckResult] = []
    sizes: dict[str, tuple[int, int]] = {}
    for member in ("pgen", "pvar", "psam"):
        theirs = f"{source_prefix}.{member}"
        ours = f"{round_tripped_prefix}.{member}"
        if not (os.path.exists(theirs) and os.path.exists(ours)):
            return [failed(f".{member} size vs plink2", "a fileset member is missing")]
        sizes[member] = (os.path.getsize(ours), os.path.getsize(theirs))

    for member in ("pvar", "psam"):
        ours, theirs = sizes[member]
        results.append(
            CheckResult(
                f".{member} size vs plink2",
                Status.OK,
                f"{ours:,} B ours vs {theirs:,} B plink2 ({_ratio(ours, theirs)}); "
                "informational -- the columns differ by design",
            )
        )

    ours, theirs = sizes["pgen"]
    name = ".pgen size is at or below plink2"
    detail = f"{ours:,} B ours vs {theirs:,} B plink2 ({_ratio(ours, theirs)})"
    if theirs < SIZE_FLOOR_BYTES:
        results.append(
            CheckResult(
                name,
                Status.OK,
                f"{detail}; not enforced, plink2's file is under "
                f"{SIZE_FLOOR_BYTES // 1024} KiB so overhead dominates",
            )
        )
    elif ours > theirs * PGEN_SIZE_TOLERANCE:
        results.append(
            failed(name, f"{detail}, over the {PGEN_SIZE_TOLERANCE:.2f}x tolerance")
        )
    else:
        results.append(CheckResult(name, Status.OK, detail))
    return results


def _ratio(ours: int, theirs: int) -> str:
    return f"{ours / theirs:.2f}x" if theirs else "n/a"


def check_validate(prefix: str, plink2: str | None) -> list[CheckResult]:
    """plink2 must accept what we wrote.

    Our export uses mode ``0x10`` with compressed records; this is the check
    that catches difflist-over-cap encodings that decode correctly but fail
    ``--validate``.
    """
    name = "plink2 --validate accepts our fileset"
    if not plink2:
        return [skipped(name, "plink2")]
    done = run([plink2, "--pfile", prefix, "--validate", "--silent"])
    problem = require_success(done, "plink2 --validate")
    return [failed(name, problem) if problem else ok(name)]


def check_refusal(
    empiroar: str,
    workdir: str,
    plink2: str | None,
    vcf_text: str,
    import_flags: list[str],
    expect: str,
    convert_flags: list[str] | None = None,
) -> CheckResult:
    """A fileset carrying a track roar cannot hold, or a rule it cannot supply,
    must be refused by name.

    The fixture is built by plink2 from a VCF that really does carry the track,
    rather than by hand: what has to be refused is what plink2 actually writes.
    """
    name = f"refuses: {expect}"
    if not plink2:
        return skipped(name, "plink2")

    os.makedirs(workdir, exist_ok=True)
    vcf = os.path.join(workdir, "refusal.vcf")
    with open(vcf, "w", encoding="utf-8") as handle:
        handle.write(vcf_text)
    prefix = os.path.join(workdir, "refusal")
    done = run([plink2, "--vcf", vcf, *import_flags, "--make-pgen", "--out", prefix, "--silent"])
    problem = require_success(done, "plink2 --make-pgen for the refusal fixture")
    if problem:
        return CheckResult(name, Status.SKIPPED, f"could not build the fixture: {problem}")

    done = run(
        [
            empiroar,
            "convert",
            "--from",
            "pgen",
            "--pgen",
            f"{prefix}.pgen",
            "--output",
            os.path.join(workdir, "refused.roar"),
            "--working-dir",
            os.path.join(workdir, "refusal-work"),
            *(convert_flags or []),
        ]
    )
    if done.returncode == 0:
        return failed(name, "the ingest succeeded, but this file cannot be represented")
    output = combined_output(done)
    if expect not in output:
        return failed(name, f"refused for the wrong reason: {output.strip()[-300:]}")
    if "plink2" not in output:
        return failed(name, "the refusal does not name the re-export that avoids it")
    refused = os.path.join(workdir, "refused.roar")
    if os.path.exists(os.path.join(refused, "metadata.json")) or _part_digests(refused):
        return failed(name, "the refused run left a dataset behind")
    return ok(name)


#: What `metadata.json` and the ingest report record for a PGEN read under `file`.
HARD_CALL_TRACK = {"rule": "file", "field": "hard-call track"}


def record_types(pgen: str) -> list[int]:
    """Every record's type byte, read from a variable-width (`0x10`/`0x11`) header.

    Layout per the PGEN specification: magic, mode, variant count, sample count,
    the formatting byte, one 8-byte offset per 2^16-variant block, then per
    block its type array and its length array.
    """
    with open(pgen, "rb") as handle:
        data = handle.read()
    if data[:2] != b"\x6c\x1b" or data[2] not in (0x10, 0x11):
        raise ValueError(f"{pgen} is not a variable-width PGEN")
    variants = int.from_bytes(data[3:7], "little")
    formatting = data[11]
    eight_bit = bool(formatting & 0b100)
    length_bytes = (formatting & 0b11) + 1
    blocks = -(-variants // 65536)
    cursor = 12 + 8 * blocks
    types: list[int] = []
    for block in range(blocks):
        count = min(65536, variants - block * 65536)
        width = count if eight_bit else -(-count // 2)
        packed = data[cursor : cursor + width]
        cursor += width + count * length_bytes
        if eight_bit:
            types.extend(packed)
        else:
            types.extend((packed[i // 2] >> (4 * (i % 2))) & 0x0F for i in range(count))
    return types


def dosage_shape(types: list[int]) -> tuple[int, int, int]:
    """Records with a dosage track, LD-compressed records whose base carries one,
    and records with hard-call phase.

    An LD-compressed record (main track 2 or 3) patches the most recent record
    that is not, whatever tracks follow either main track.
    """
    with_dosage = sum(1 for t in types if t & 0xE0)
    phased = sum(1 for t in types if t & 0x10)
    on_dosage_base = 0
    base: int | None = None
    for t in types:
        if t & 0b111 in (2, 3):
            on_dosage_base += base is not None and bool(base & 0xE0)
        else:
            base = t
    return with_dosage, on_dosage_base, phased


def _convert_pgen(
    empiroar: str, pgen: str, output: str, workdir: str, flags: list[str]
) -> str | None:
    done = run(
        [
            empiroar,
            "convert",
            "--from",
            "pgen",
            "--pgen",
            pgen,
            "--output",
            output,
            "--working-dir",
            os.path.join(workdir, "convert-work"),
            "--optimize-layout",
            "false",
            *flags,
        ]
    )
    return require_success(
        done, f"empiroar convert --from pgen {' '.join(flags)}".strip()
    )


def _part_digests(dataset: str) -> dict[str, str]:
    digests = {}
    for root, _, files in os.walk(dataset):
        for file in files:
            if file.endswith(".parquet"):
                path = os.path.join(root, file)
                with open(path, "rb") as handle:
                    digests[os.path.relpath(path, dataset)] = hashlib.sha256(
                        handle.read()
                    ).hexdigest()
    return digests


def _recorded_hard_calls(dataset: str) -> tuple[object, object]:
    with open(os.path.join(dataset, "metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    with open(
        os.path.join(dataset, "pgen_ingest_report.json"), encoding="utf-8"
    ) as handle:
        report = json.load(handle)
    return metadata.get("hard_calls"), report.get("hard_calls")


def check_erase_dosage_equality(
    empiroar: str, workdir: str, plink2: str | None, vcf_text: str
) -> list[CheckResult]:
    """`--hard-calls file` over dosage tracks equals the dataset of the same
    fileset with its dosages erased.

    plink2 imports the dosages and derives the hard-call track from them, then
    `erase-dosage` writes a twin holding the same hard-call track and no dosage
    track. Reading the first under `file` decodes each main track and skips the
    dosage bytes behind it; the second has none to skip. Every part file must
    therefore be byte-identical, and both datasets must record the same rule.
    """
    shape_name = "plink2 wrote dosage tracks, including behind LD-compressed records"
    name = "--hard-calls file equals the plink2 erase-dosage dataset"
    if not plink2:
        return [skipped(shape_name, "plink2"), skipped(name, "plink2")]

    os.makedirs(workdir, exist_ok=True)
    vcf = os.path.join(workdir, "dosage.vcf")
    with open(vcf, "w", encoding="utf-8") as handle:
        handle.write(vcf_text)

    imputed = os.path.join(workdir, "imputed")
    done = run(
        [
            plink2,
            "--vcf",
            vcf,
            "dosage=DS",
            "--hard-call-threshold",
            "0.1",
            "--dosage-erase-threshold",
            "0",
            "--import-dosage-certainty",
            "0",
            "--threads",
            "1",
            "--make-pgen",
            "--out",
            imputed,
            "--silent",
        ]
    )
    problem = require_success(done, "plink2 --make-pgen from DS")
    if problem:
        return [failed(shape_name, problem)]
    erased = os.path.join(workdir, "erased")
    done = run(
        [
            plink2,
            "--pfile",
            imputed,
            "--threads",
            "1",
            "--make-pgen",
            "erase-dosage",
            "--out",
            erased,
            "--silent",
        ]
    )
    problem = require_success(done, "plink2 --make-pgen erase-dosage")
    if problem:
        return [failed(shape_name, problem)]

    with_dosage, on_dosage_base, phased = dosage_shape(record_types(f"{imputed}.pgen"))
    erased_dosage, _, _ = dosage_shape(record_types(f"{erased}.pgen"))
    shape = (
        f"{with_dosage} record(s) with dosages, {on_dosage_base} LD-compressed on a "
        f"dosage-carrying base; {erased_dosage} after erase-dosage"
    )
    if not with_dosage or not on_dosage_base or phased or erased_dosage:
        return [failed(shape_name, f"the fixture does not exercise the case: {shape}")]
    results = [CheckResult(shape_name, Status.OK, shape)]

    chosen = os.path.join(workdir, "file.roar")
    reference = os.path.join(workdir, "erased.roar")
    for problem in (
        _convert_pgen(
            empiroar, f"{imputed}.pgen", chosen, workdir, ["--hard-calls", "file"]
        ),
        _convert_pgen(empiroar, f"{erased}.pgen", reference, workdir, []),
    ):
        if problem:
            return results + [failed(name, problem)]

    ours, theirs = _part_digests(chosen), _part_digests(reference)
    if not ours:
        return results + [failed(name, "the --hard-calls file run wrote no part files")]
    if ours != theirs:
        differing = sorted(set(ours) ^ set(theirs)) or sorted(
            path for path in ours if ours[path] != theirs[path]
        )
        return results + [failed(name, f"part files differ, first {differing[0]}")]
    for dataset in (chosen, reference):
        recorded = _recorded_hard_calls(dataset)
        if recorded != (HARD_CALL_TRACK, HARD_CALL_TRACK):
            return results + [
                failed(
                    name, f"{os.path.basename(dataset)} records hard_calls {recorded}"
                )
            ]
    results.append(
        CheckResult(name, Status.OK, f"{len(ours)} part file(s) byte-identical")
    )
    return results
