"""Build real ``ld-prune`` output roots covering every variant-source resolution case.

Each case lands under ``<out>/<case>/`` with deterministic run ids:

- ``single``: one run (``run-a``) over every sample (``all_samples``).
- ``multi_set``: one run with sample sets ``afr`` and ``eur`` (the fixture's
  sample ids split in half).
- ``resumed``: ``run-a`` writes chr1 under ``append-skip-existing``; ``run-b``
  then resumes the whole dataset, skips chr1 before the sweep, and writes chr2.
- ``overwrite_stale``: ``run-a``, then ``run-b`` under ``overwrite``; both
  envelopes remain, so run-a's receipts are stale.
- ``failed``: ``resumed`` with run-b's envelope ``status`` set to ``failed``,
  so no successful run owns chr2.
- ``claimed``: ``resumed`` with run-b's envelope deleted and chr2's ``.claim``
  owned by ``run:crashed-run`` (a crashed run).
- ``empty_chrom``: ``single`` with chr2's ``prune.in`` emptied (its ids moved to
  ``prune.out``) while the receipt stays, i.e. a chromosome with nothing kept.

Also writes ``<out>/single/concat_prune.in`` and ``<out>/inputs/chr1_only.txt``,
then prints a JSON summary read back from the envelopes. A case whose
``ld-prune`` call or expectation fails is listed under ``errors``, its
dependents are skipped, the other cases are still built, and the exit code is 1.

Usage::

    python variant_source_fixtures.py --empiroar target/debug/empiroar --out /tmp/vsf
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from concat_prune_partitions import concatenate, partition_files

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GENETIC_DATA = REPO_ROOT / "tests/loco_oracle/fixtures/cohort.roar"
ALL_SAMPLES = "all_samples"
CHROMS = ("chr1", "chr2")
CRASHED_CLAIM = {
    "chrom": "chr2",
    "owner": "run:crashed-run",
    "claimed_at_utc": "2026-11-11T00:00:00+00:00",
}


class FixtureError(RuntimeError):
    pass


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise FixtureError(message)


class Builder:
    def __init__(self, empiroar: Path, genetic_data: Path, out: Path) -> None:
        self.empiroar = empiroar
        self.genetic_data = genetic_data
        self.out = out
        self.inputs = out / "inputs"

    def ld_prune(self, root: Path, run_id: str, *extra: str) -> None:
        cmd = [
            str(self.empiroar),
            "ld-prune",
            "--genetic-data",
            str(self.genetic_data),
            "-o",
            str(root),
            "--run-id",
            run_id,
            "--no-log",
            "--quiet",
            *extra,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as err:
            raise FixtureError(
                f"ld-prune failed (exit {err.returncode}): {' '.join(cmd)}\n{err.stderr}"
            ) from err

    def write_inputs(self) -> dict[str, Path]:
        self.inputs.mkdir(parents=True, exist_ok=True)
        metadata = json.loads((self.genetic_data / "metadata.json").read_text())
        sample_ids = metadata["sample_ids"]
        expect(len(sample_ids) >= 2, f"need >= 2 samples, found {len(sample_ids)}")
        half = len(sample_ids) // 2
        files = {"afr": self.inputs / "afr.txt", "eur": self.inputs / "eur.txt"}
        write_lines(files["afr"], sample_ids[:half])
        write_lines(files["eur"], sample_ids[half:])
        return files

    def single(self) -> Path:
        root = self.out / "single"
        self.ld_prune(root, "run-a")
        expect_rows(root, "run-a", {ALL_SAMPLES: CHROMS})
        files = partition_files(root, ALL_SAMPLES, "prune.in")
        (root / "concat_prune.in").write_text(concatenate(files, "prune.in"))
        chr1_ids = read_lines(root / f"sample_set_id={ALL_SAMPLES}/chrom=chr1/prune.in")
        expect(bool(chr1_ids), "single: chr1 prune.in is empty")
        write_lines(self.inputs / "chr1_only.txt", chr1_ids)
        return root

    def multi_set(self, sample_files: dict[str, Path]) -> Path:
        root = self.out / "multi_set"
        sets = [
            arg
            for name, path in sample_files.items()
            for arg in ("--sample-set", f"{name}={path}")
        ]
        self.ld_prune(root, "run-a", *sets)
        expect_rows(root, "run-a", {name: CHROMS for name in sample_files})
        return root

    def resumed(self) -> Path:
        root = self.out / "resumed"
        self.ld_prune(
            root,
            "run-a",
            "--write-mode",
            "append-skip-existing",
            "--target-chromosomes",
            "chr1",
        )
        self.ld_prune(root, "run-b", "--write-mode", "append-skip-existing")
        expect_rows(root, "run-a", {ALL_SAMPLES: ("chr1",)})
        expect_rows(root, "run-b", {ALL_SAMPLES: ("chr2",)})
        skipped = envelope(root, "run-b")["analysis_specific"]["skipped_partitions"]
        expect(skipped == 1, f"resumed: run-b skipped_partitions={skipped}, expected 1")
        return root

    def overwrite_stale(self) -> Path:
        root = self.out / "overwrite_stale"
        self.ld_prune(root, "run-a")
        self.ld_prune(root, "run-b", "--write-mode", "overwrite")
        expect_rows(root, "run-a", {ALL_SAMPLES: CHROMS})
        expect_rows(root, "run-b", {ALL_SAMPLES: CHROMS})
        return root

    def failed(self, resumed: Path) -> Path:
        root = copy_case(resumed, self.out / "failed")
        doc = envelope(root, "run-b")
        doc["status"] = "failed"
        write_envelope(root, "run-b", doc)
        return root

    def claimed(self, resumed: Path) -> Path:
        root = copy_case(resumed, self.out / "claimed")
        envelope_path(root, "run-b").unlink()
        claim = root / f"sample_set_id={ALL_SAMPLES}/chrom=chr2/.claim"
        claim.write_text(json.dumps(CRASHED_CLAIM, indent=2) + "\n")
        return root

    def empty_chrom(self, single: Path) -> Path:
        root = copy_case(single, self.out / "empty_chrom")
        (root / "concat_prune.in").unlink()
        part = root / f"sample_set_id={ALL_SAMPLES}/chrom=chr2"
        kept = read_lines(part / "prune.in")
        write_lines(part / "prune.out", read_lines(part / "prune.out") + kept)
        (part / "prune.in").write_text("")

        doc = envelope(root, "run-a")
        (sample_set,) = doc["analysis_specific"]["sample_sets"]
        row = dict(sample_set["per_chromosome"])["chr2"]
        expect(bool(row["prune_in_path"]), "empty_chrom: chr2 has no prune.in receipt")
        row["pruned"] += row["kept"]
        sample_set["total_pruned"] += row["kept"]
        sample_set["total_kept"] -= row["kept"]
        row["kept"] = 0
        write_envelope(root, "run-a", doc)
        return root


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines))


def read_lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line]


def copy_case(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def envelope_path(root: Path, run_id: str) -> Path:
    return root / "metadata" / f"ld_prune_run__{run_id}.jsonl"


def envelope(root: Path, run_id: str) -> dict:
    return json.loads(envelope_path(root, run_id).read_text())


def write_envelope(root: Path, run_id: str, doc: dict) -> None:
    """Rewrite an envelope in the writer's one-line JSONL form."""
    envelope_path(root, run_id).write_text(
        json.dumps(doc, separators=(",", ":")) + "\n"
    )


def per_chromosome(doc: dict) -> dict[str, dict[str, dict]]:
    return {
        sample_set["sample_set_id"]: dict(sample_set["per_chromosome"])
        for sample_set in doc["analysis_specific"]["sample_sets"]
    }


def expect_rows(root: Path, run_id: str, expected: dict[str, tuple[str, ...]]) -> None:
    doc = envelope(root, run_id)
    expect(doc["status"] == "ok", f"{root.name}/{run_id}: status {doc['status']!r}")
    rows = per_chromosome(doc)
    actual = {set_id: tuple(chroms) for set_id, chroms in rows.items()}
    expect(
        actual == expected,
        f"{root.name}/{run_id}: chromosome rows {actual}, expected {expected}",
    )
    for set_id, chroms in rows.items():
        for chrom, row in chroms.items():
            receipt = root / row["prune_in_path"]
            expect(
                receipt.is_file(),
                f"{root.name}/{run_id}: {set_id}/{chrom} receipt {receipt} missing",
            )


def receipt_status(root: Path, row: dict) -> dict:
    path = row["prune_in_path"]
    if not path:
        return {"receipt": None, "status": "no_receipt"}
    receipt = root / path
    if not receipt.is_file():
        return {"receipt": path, "status": "missing"}
    lines = len(read_lines(receipt))
    return {
        "receipt": path,
        "status": "ok" if lines else "empty",
        "prune_in_lines": lines,
        "kept": row["kept"],
    }


def summarize(root: Path) -> dict:
    runs = {}
    for path in sorted((root / "metadata").glob("ld_prune_run__*.jsonl")):
        doc = json.loads(path.read_text())
        runs[doc["run_id"]] = {
            "status": doc["status"],
            "skipped_partitions": doc["analysis_specific"]["skipped_partitions"],
            "sample_sets": {
                set_id: {
                    chrom: receipt_status(root, row) for chrom, row in chroms.items()
                }
                for set_id, chroms in per_chromosome(doc).items()
            },
        }
    claims = {
        str(claim.parent.relative_to(root)): json.loads(claim.read_text())["owner"]
        for claim in sorted(root.glob("sample_set_id=*/chrom=*/.claim"))
    }
    sample_sets = sorted(
        p.name.removeprefix("sample_set_id=") for p in root.glob("sample_set_id=*")
    )
    return {
        "root": str(root),
        "run_ids": list(runs),
        "sample_sets": sample_sets,
        "runs": runs,
        "claims": claims,
    }


def build(builder: Builder) -> tuple[dict, dict[str, str]]:
    """Build every case; a failed case is reported and skips its dependents."""
    sample_files = builder.write_inputs()
    roots: dict[str, Path] = {}
    steps = {
        "single": (None, builder.single),
        "multi_set": (None, lambda: builder.multi_set(sample_files)),
        "resumed": (None, builder.resumed),
        "overwrite_stale": (None, builder.overwrite_stale),
        "failed": ("resumed", lambda: builder.failed(roots["resumed"])),
        "claimed": ("resumed", lambda: builder.claimed(roots["resumed"])),
        "empty_chrom": ("single", lambda: builder.empty_chrom(roots["single"])),
    }
    errors: dict[str, str] = {}
    for name, (dependency, step) in steps.items():
        if dependency in errors:
            errors[name] = f"skipped: depends on failed case {dependency!r}"
            continue
        try:
            roots[name] = step()
        except FixtureError as err:
            errors[name] = str(err)
    summary = {
        "inputs": {p.stem: str(p) for p in sorted(builder.inputs.iterdir())},
        "concat_prune_in": str(builder.out / "single" / "concat_prune.in"),
        "cases": {name: summarize(root) for name, root in roots.items()},
        "errors": errors,
    }
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--empiroar", type=Path, required=True, help="empiroar binary")
    parser.add_argument(
        "--genetic-data",
        type=Path,
        default=DEFAULT_GENETIC_DATA,
        help="input Roar dataset",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="fixture output directory"
    )
    parser.add_argument(
        "--force", action="store_true", help="delete --out first if it exists"
    )
    args = parser.parse_args()

    if args.out.exists():
        if not args.force:
            print(f"error: {args.out} exists; pass --force to rebuild", file=sys.stderr)
            return 2
        shutil.rmtree(args.out)
    builder = Builder(
        args.empiroar.resolve(), args.genetic_data.resolve(), args.out.resolve()
    )
    try:
        summary, errors = build(builder)
    except FixtureError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    for name, message in errors.items():
        print(f"error: case {name}: {message}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
