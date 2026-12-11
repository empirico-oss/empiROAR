#!/usr/bin/env python3
"""Measure the difflist length limits `plink2 --validate` enforces.

## Why this exists

A PGEN difflist may not be arbitrarily long, and the limit is invisible to every
check except `plink2 --validate`. A record over it decodes correctly through
plink2's own reader, through `--export vcf`, and through `--pgen-diff`; only
`--validate` refuses the file. So an encoder that merely picks the smallest
record will write filesets that every other tool accepts and plink2 rejects.

`crates/empiroar-pgen/src/encode.rs::max_difflist_entries` encodes the limits.
This is the script the numbers in its doc comment came from, checked in so they
are re-derivable rather than taken on trust -- and so they can be re-measured if
a future plink2 changes them. It is **not** part of `run_oracle.py`: it takes
longer than a check should and answers a question about plink2 rather than about
this repository.

## Why measured rather than read

plink-ng's encoder is GPL and this repository must not derive from it. The limit is therefore established
the way any other black-box property is: construct inputs that vary one thing,
and observe which the tool refuses.

## Method

`plink2 --validate` names the first offending variant, so a fileset whose
difflists grow by one entry per variant turns "which is refused first" into the
cap. Two shapes are needed because the two limits differ:

- **Standalone** (record types 2, 3, 4, 6, 7): variants near-identical to the
  first, differing in `k` samples. Every one becomes an LD record against
  variant 0 -- an LD record never becomes a base -- so variant `k` carries `k`
  difflist entries.
- **Inside a 1-bit record** (type 1): each variant gets an independent
  pseudo-random hom-REF/het split so no variant resembles its neighbour and no
  LD record is possible, plus `k` samples in a third category, which is exactly
  what the 1-bit record's trailing difflist carries.

The refused record's actual difflist length is then read back out of the bytes
rather than assumed from `k`, by a parser written here rather than in Rust.

## Usage

    cargo build -p empiroar-cli --bin empiroar
    python3 tests/pgen_reference_oracle/measure_difflist_caps.py

Last run against PLINK v2.0.0-a.7.4:

    samples   standalone   inside a 1-bit record
        160           20                       9
        320           40                      19
        400           50                      24
        640           80                      39
        999          124                      61
       1000          125                      61
       1001          125                      61
       1005          125                      61
       1600          200                      99

which is `N/8` standalone and `N/16 - 1` inside a 1-bit record, both truncating.
Three rows carry that claim on their own. 1000 says the `- 1` is real rather
than a rounding artefact: `N/16` is 62.5 there and the longest accepted is 61,
not 62. 999 and 1005 say both divisions floor rather than round: 124.875 gives
124 and 125.625 gives 125, so neither reaches the value rounding would.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import debug_empiroar  # noqa: E402

#: Cohort sizes to probe. Deliberately not all multiples of 16: a set that was
#: would leave `N/16` and `N/16 - 1` indistinguishable. 999, 1001 and 1005 are
#: not multiples of 8 either, so they are the only rows that say anything about
#: which way the two divisions round.
DEFAULT_SAMPLE_COUNTS = (160, 320, 400, 640, 999, 1000, 1001, 1005, 1600)


# --------------------------------------------------------------------------
# A PGEN reader, written here rather than reused from the Rust crate: this is
# measuring what plink2 does, and going through the code under test would let a
# shared misunderstanding hide in both.
# --------------------------------------------------------------------------


def parse_pgen(path: str) -> tuple[bytes, int, list[tuple[int, int, int]]]:
    """Return the file bytes, the sample count, and (type, offset, length) per record."""
    with open(path, "rb") as handle:
        blob = handle.read()
    assert blob[0:2] == b"\x6c\x1b", "not a PGEN"
    assert blob[2] == 0x10, f"expected storage mode 0x10, got 0x{blob[2]:02x}"
    variant_count, sample_count = struct.unpack_from("<II", blob, 3)
    formatting = blob[11]
    type_bits = 8 if formatting & 0b100 else 4
    length_bytes = (formatting & 0b11) + 1

    at = 12
    blocks = (variant_count + 65535) // 65536
    block_offsets = list(struct.unpack_from(f"<{blocks}Q", blob, at))
    at += blocks * 8

    types: list[int] = []
    lengths: list[int] = []
    remaining = variant_count
    for _ in range(blocks):
        in_block = min(remaining, 65536)
        remaining -= in_block
        n_type_bytes = (in_block + 1) // 2 if type_bits == 4 else in_block
        raw = blob[at : at + n_type_bytes]
        at += n_type_bytes
        for i in range(in_block):
            types.append(
                (raw[i // 2] >> ((i % 2) * 4)) & 0x0F if type_bits == 4 else raw[i]
            )
        for _i in range(in_block):
            lengths.append(int.from_bytes(blob[at : at + length_bytes], "little"))
            at += length_bytes

    records = []
    offset = block_offsets[0] if block_offsets else at
    for index in range(variant_count):
        if index % 65536 == 0:
            offset = block_offsets[index // 65536]
        records.append((types[index], offset, lengths[index]))
        offset += lengths[index]
    return blob, sample_count, records


def read_varint(body: bytes, at: int) -> tuple[int, int]:
    value, shift, used = 0, 0, 0
    while True:
        byte = body[at + used]
        value |= (byte & 0x7F) << shift
        used += 1
        if not byte & 0x80:
            return value, used
        shift += 7


def difflist_length(record_type: int, body: bytes, sample_count: int) -> int | None:
    """The entry count a record's difflist declares, or None for a raw record."""
    if record_type == 0:
        return None
    # A 1-bit record's difflist follows the selector byte and the bitarray.
    at = 1 + (sample_count + 7) // 8 if record_type == 1 else 0
    return read_varint(body, at)[0]


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def write_vcf(path: str, samples: int, variants: list[list[str]]) -> None:
    ids = [f"S{i:05d}" for i in range(samples)]
    lines = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "##contig=<ID=1,length=250000000>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids),
    ]
    for index, gts in enumerate(variants):
        lines.append(
            f"1\t{1000 + index * 10}\tv{index}\tA\tG\t.\t.\t.\tGT\t" + "\t".join(gts)
        )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def standalone_variants(samples: int, max_k: int) -> list[list[str]]:
    """Variant k differs from variant 0 in k samples, so its LD difflist holds k."""
    out = []
    for k in range(max_k):
        gts = ["0/0" if i % 2 == 0 else "0/1" for i in range(samples)]
        for i in range(k):
            gts[i] = "1/1" if i % 2 == 0 else "./."
        out.append(gts)
    return out


def one_bit_variants(samples: int, max_k: int) -> list[list[str]]:
    """Each variant independently split, plus k samples in a third category."""
    out = []
    for k in range(max_k):
        state = (k + 1) * 2654435761 % (2**32)
        gts = []
        for _ in range(samples):
            state = (state * 1103515245 + 12345) % (2**31)
            gts.append("0/0" if state % 2 == 0 else "0/1")
        for i in range(k):
            gts[i * 3 % samples] = "1/1" if i % 2 == 0 else "./."
        out.append(gts)
    return out


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------


def export_fileset(empiroar: str, workdir: str, vcf: str) -> str:
    os.makedirs(workdir, exist_ok=True)
    roar = os.path.join(workdir, "in.roar")
    subprocess.run(
        [
            empiroar,
            "convert",
            "--from",
            "vcf",
            "--vcf",
            vcf,
            "--output",
            roar,
            "--working-dir",
            os.path.join(workdir, "ingest"),
            "--optimize-layout",
            "false",
        ],
        check=True,
        capture_output=True,
    )
    out = os.path.join(workdir, "out")
    subprocess.run(
        [
            empiroar,
            "convert",
            "--to",
            "pgen",
            "--input",
            roar,
            "--output",
            out,
            "--working-dir",
            os.path.join(workdir, "export"),
        ],
        check=True,
        capture_output=True,
    )
    return out


def longest_accepted(
    plink2: str, empiroar: str, workdir: str, samples: int, variants: list[list[str]]
) -> tuple[int | None, int | None]:
    """(longest accepted difflist, first refused), reading both from the bytes."""
    os.makedirs(workdir, exist_ok=True)
    vcf = os.path.join(workdir, "in.vcf")
    write_vcf(vcf, samples, variants)
    prefix = export_fileset(empiroar, workdir, vcf)

    done = subprocess.run(
        [plink2, "--pfile", prefix, "--validate", "--silent"],
        capture_output=True,
        text=True,
        check=False,
    )
    text = (done.stdout + done.stderr).strip()
    blob, n, records = parse_pgen(f"{prefix}.pgen")

    refused_index = None
    if "variant #" in text:
        at = text.index("variant #") + len("variant #")
        refused_index = int(text[at:].split(".")[0])

    accepted = []
    refused = None
    for index, (rtype, off, length) in enumerate(records):
        entries = difflist_length(rtype, blob[off : off + length], n)
        if entries is None:
            continue
        if refused_index is not None and index >= refused_index:
            if index == refused_index:
                refused = entries
            break
        accepted.append(entries)
    return (max(accepted) if accepted else None), refused


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empiroar", help="use this binary instead of the debug build")
    parser.add_argument("--workdir", help="keep the workspace here")
    parser.add_argument(
        "--samples",
        type=int,
        nargs="*",
        default=list(DEFAULT_SAMPLE_COUNTS),
        help="cohort sizes to probe",
    )
    args = parser.parse_args()

    plink2 = os.environ.get("PLINK2") or "plink2"
    empiroar = args.empiroar or debug_empiroar(REPO_ROOT)
    if not os.path.exists(empiroar):
        raise SystemExit(
            f"no empiroar binary at {empiroar}; run `cargo build -p empiroar-cli`"
        )

    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-pgen-caps.")
    os.makedirs(root, exist_ok=True)
    print(f"workspace: {root}\n")
    print(
        f"{'samples':>8}  {'standalone':>10}  {'vs N/8':>8}  {'1-bit':>6}  {'vs N/16-1':>10}"
    )

    ok = True
    for samples in args.samples:
        standalone, _ = longest_accepted(
            plink2,
            empiroar,
            os.path.join(root, f"standalone-{samples}"),
            samples,
            standalone_variants(samples, samples // 4 + 8),
        )
        one_bit, _ = longest_accepted(
            plink2,
            empiroar,
            os.path.join(root, f"onebit-{samples}"),
            samples,
            one_bit_variants(samples, samples // 8 + 4),
        )
        expected_standalone = samples // 8
        expected_one_bit = max(samples // 16 - 1, 0)
        # The probe only reaches a cap if the encoder was willing to go there,
        # so a value under the expectation means the sweep was too short rather
        # than that the cap is lower.
        standalone_ok = standalone == expected_standalone
        one_bit_ok = one_bit == expected_one_bit
        ok = ok and standalone_ok and one_bit_ok
        print(
            f"{samples:>8}  {str(standalone):>10}  "
            f"{('ok' if standalone_ok else f'!= {expected_standalone}'):>8}  "
            f"{str(one_bit):>6}  "
            f"{('ok' if one_bit_ok else f'!= {expected_one_bit}'):>10}"
        )

    print(
        "\nAll observed caps match `max_difflist_entries`."
        if ok
        else "\nMISMATCH: `max_difflist_entries` in crates/empiroar-pgen/src/encode.rs is stale."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
