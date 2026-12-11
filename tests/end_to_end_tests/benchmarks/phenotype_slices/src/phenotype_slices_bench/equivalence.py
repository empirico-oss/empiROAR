"""Analytical equivalence of two ``empiroar gwas`` outputs; see README.md.

Results are hive partitions, ``sample_set_id=/phenotype_id=/chrom=``, whose files
carry ``genetic_entity_id`` (the variant) and the statistics. Partitions are
compared one at a time on variant-sorted Arrow columns, so memory is bounded by
the largest partition and no row becomes a Python object.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from phenotype_slices_bench.arms import width_pairs
from phenotype_slices_bench.resume import result_files

VARIANT_COLUMN = "genetic_entity_id"
NEG_LOG10_P_COLUMN = "neg_log10_p_value"
SE_COLUMN = "standard_error"
# Maximum relative error per statistic. Beta is measured against
# max(|beta|, standard_error): a beta near zero is judged on the scale of its
# uncertainty. Chi-square is measured against max(chi_square, 1): below 1 (a
# p-value above 0.32) it is a difference of two accumulations that cancel, so
# the threshold applies as an absolute error.
THRESHOLDS = {
    "chi_square": 1e-9,
    "p_value": 1e-8,
    "beta": 1e-6,
    SE_COLUMN: 1e-6,
}
_STATISTICS = (*THRESHOLDS, NEG_LOG10_P_COLUMN)


@dataclass
class EquivalenceReport:
    """What differs between two outputs. Every other column is compared exactly;
    floats outside ``THRESHOLDS`` and ``neg_log10_p_value`` are not compared.
    """

    partitions: int = 0
    rows_base: int = 0
    rows_head: int = 0
    keys_only_in_base: int = 0
    keys_only_in_head: int = 0
    duplicate_keys: int = 0
    column_mismatches: int = 0
    # Rows that differ, per column; for a statistic, rows null in one output only.
    exact_mismatches: dict[str, int] = field(default_factory=dict)
    max_relative_error: dict[str, float] = field(default_factory=dict)
    # Informational: `max |delta neg_log10_p_value|` has no threshold.
    max_delta_neg_log10_p: float = 0.0
    thresholds: dict[str, float] = field(default_factory=lambda: dict(THRESHOLDS))

    @property
    def failures(self) -> list[str]:
        counts = {
            "keys only in base": self.keys_only_in_base,
            "keys only in head": self.keys_only_in_head,
            "duplicate keys": self.duplicate_keys,
            "partitions with different columns": self.column_mismatches,
        }
        failures = [f"{n} {what}" for what, n in counts.items() if n]
        failures += [
            f"{n} rows differ in {c}" for c, n in self.exact_mismatches.items() if n
        ]
        failures += [
            f"{column} relative error {error:.3e} > {self.thresholds[column]:.0e}"
            for column, error in self.max_relative_error.items()
            if not error <= self.thresholds[column]
        ]
        return failures or ([] if self.rows_base else ["no result rows"])

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "passed": self.passed, "failures": self.failures}

    def _merge(self, other: EquivalenceReport) -> None:
        for name in (
            "partitions rows_base rows_head keys_only_in_base keys_only_in_head "
            "duplicate_keys column_mismatches"
        ).split():
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for column, count in other.exact_mismatches.items():
            self.exact_mismatches[column] = self.exact_mismatches.get(column, 0) + count
        for column, error in other.max_relative_error.items():
            previous = self.max_relative_error.get(column, 0.0)
            self.max_relative_error[column] = max(previous, error)
        self.max_delta_neg_log10_p = max(
            self.max_delta_neg_log10_p, other.max_delta_neg_log10_p
        )


def compare(base_root: Path, head_root: Path) -> EquivalenceReport:
    """Compare every partition under ``base_root`` with its twin under ``head_root``."""
    base, head = _partition_files(base_root), _partition_files(head_root)
    total = EquivalenceReport()
    for partition in sorted(base.keys() | head.keys()):
        base_files, head_files = base.get(partition, []), head.get(partition, [])
        if base_files and head_files:
            part = _compare_tables(_read(base_files), _read(head_files))
        else:
            rows_base, rows_head = _row_count(base_files), _row_count(head_files)
            part = EquivalenceReport(
                partitions=1,
                rows_base=rows_base,
                rows_head=rows_head,
                keys_only_in_base=rows_base,
                keys_only_in_head=rows_head,
            )
        total._merge(part)
    return total


def compare_workdir(
    workdir: Path, base_label: str, head_label: str, repeat: int = 0
) -> dict[str, EquivalenceReport]:
    """Per arm, ``base_label``'s output against ``head_label``'s at ``repeat``.

    The harness keeps outputs only under ``--keep-output``.
    """
    return {
        arm: compare(
            _kept_output(workdir, arm, base_label, repeat),
            _kept_output(workdir, arm, head_label, repeat),
        )
        for arm in _run_arms(workdir)
    }


def compare_widths(
    workdir: Path, label: str, repeat: int = 0
) -> dict[str, EquivalenceReport]:
    """Per pair of ``workdir``'s arms that differ only in width or memory budget, ``label``'s outputs.

    A trait's rows may depend on which traits share its phenotype slice, so this
    holds one binary to the same thresholds across slice widths.
    """
    return {
        f"{narrow.name} vs {wide.name}": compare(
            _kept_output(workdir, narrow.name, label, repeat),
            _kept_output(workdir, wide.name, label, repeat),
        )
        for narrow, wide in width_pairs(_run_arms(workdir))
    }


def _run_arms(workdir: Path) -> list[str]:
    return sorted(p.name for p in (workdir / "runs").iterdir() if p.is_dir())


def _kept_output(workdir: Path, arm: str, label: str, repeat: int) -> Path:
    output = workdir / "runs" / arm / label / str(repeat) / "out"
    if not output.is_dir():
        raise FileNotFoundError(f"{output}: run the harness with --keep-output")
    return output


def _partition_files(root: Path) -> dict[str, list[Path]]:
    partitions: dict[str, list[Path]] = {}
    for path in result_files(root):
        partitions.setdefault(path.parent.relative_to(root).as_posix(), []).append(path)
    return partitions


def _read(files: list[Path]) -> pa.Table:
    return pa.concat_tables([pq.ParquetFile(path).read() for path in files])


def _row_count(files: list[Path]) -> int:
    return sum(pq.ParquetFile(path).metadata.num_rows for path in files)


def _compare_tables(base: pa.Table, head: pa.Table) -> EquivalenceReport:
    result = EquivalenceReport(
        partitions=1, rows_base=base.num_rows, rows_head=head.num_rows
    )
    names = base.column_names
    if names != head.column_names or not {VARIANT_COLUMN, *_STATISTICS} <= set(names):
        result.column_mismatches = 1
        return result
    base, head = _by_variant(base), _by_variant(head)
    base_keys, head_keys = base[VARIANT_COLUMN], head[VARIANT_COLUMN]
    result.duplicate_keys = _count_repeated(base_keys) + _count_repeated(head_keys)
    if not base_keys.equals(head_keys):
        result.keys_only_in_base = _count_missing_from(base_keys, head_keys)
        result.keys_only_in_head = _count_missing_from(head_keys, base_keys)
        return result
    for name in names:
        if name in _STATISTICS:
            _compare_statistic(name, base, head, result)
        elif name != VARIANT_COLUMN and not pa.types.is_floating(base[name].type):
            result.exact_mismatches[name] = _count_different(base[name], head[name])
    return result


def _compare_statistic(
    name: str, base: pa.Table, head: pa.Table, result: EquivalenceReport
) -> None:
    before, after = _floats(base[name]), _floats(head[name])
    result.exact_mismatches[name] = int(np.sum(np.isnan(before) != np.isnan(after)))
    both = ~(np.isnan(before) | np.isnan(after))
    before, after = before[both], after[both]
    if name == NEG_LOG10_P_COLUMN:
        result.max_delta_neg_log10_p = _max_ratio(before, after, 1.0)
        return
    scale = np.abs(before)
    if name == "beta":
        scale = np.fmax(scale, _floats(base[SE_COLUMN])[both])
    elif name == "chi_square":
        scale = np.fmax(scale, 1.0)
    result.max_relative_error[name] = _max_ratio(before, after, scale)


def _max_ratio(
    before: np.ndarray, after: np.ndarray, scale: np.ndarray | float
) -> float:
    """Largest ``|after - before| / scale``; equal values, infinities included, give 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(after == before, 0.0, np.abs(after - before) / scale)
    return float(ratio.max(initial=0.0))


def _by_variant(table: pa.Table) -> pa.Table:
    order = pc.sort_indices(table, sort_keys=[(VARIANT_COLUMN, "ascending")])
    return table.take(order)


def _floats(column: pa.ChunkedArray) -> np.ndarray:
    """Float64 values, nulls as NaN."""
    return column.cast(pa.float64()).to_numpy()


def _count_missing_from(keys: pa.ChunkedArray, other: pa.ChunkedArray) -> int:
    return int(
        pc.sum(pc.invert(pc.is_in(keys, value_set=other.combine_chunks()))).as_py() or 0
    )


def _count_repeated(sorted_keys: pa.ChunkedArray) -> int:
    keys = sorted_keys.combine_chunks()
    return int(pc.sum(pc.equal(keys[1:], keys[:-1])).as_py() or 0)


def _count_different(base: pa.ChunkedArray, head: pa.ChunkedArray) -> int:
    """Rows that differ, a null equal to a null."""
    same = pc.fill_null(pc.equal(base, head), False)
    same = pc.or_(same, pc.and_(pc.is_null(base), pc.is_null(head)))
    return len(base) - int(pc.sum(same).as_py() or 0)


_MODE_ARGS = ("base", "head", "workdir", "base_label", "head_label", "cross_width")
_MODES = (
    {"base", "head"},
    {"workdir", "base_label", "head_label"},
    {"workdir", "cross_width"},
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, help="base output root")
    parser.add_argument("--head", type=Path, help="head output root")
    parser.add_argument(
        "--workdir",
        type=Path,
        help="a harness --workdir kept with --keep-output: compare every arm "
        "at repeat 0 instead of --base and --head",
    )
    parser.add_argument(
        "--base-label", help="--binary label of the base, with --workdir"
    )
    parser.add_argument(
        "--head-label", help="--binary label of the head, with --workdir"
    )
    parser.add_argument(
        "--cross-width",
        metavar="LABEL",
        help="with --workdir: compare this binary's arms that differ only in width or memory budget",
    )
    parser.add_argument("--json", type=Path, help="write the reports here")
    args = parser.parse_args(argv)
    given = {name for name in _MODE_ARGS if getattr(args, name) is not None}
    if given not in _MODES:
        parser.error(
            "give --base and --head, --workdir with --base-label and --head-label, "
            "or --workdir with --cross-width"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cross_width is not None:
        reports = compare_widths(args.workdir, args.cross_width)
    elif args.workdir is not None:
        reports = compare_workdir(args.workdir, args.base_label, args.head_label)
    else:
        reports = {"base-vs-head": compare(args.base, args.head)}
    for name, report in reports.items():
        print(f"{name}: {'PASS' if report.passed else 'FAIL'}")
        print(
            f"  rows {report.rows_base} / {report.rows_head}, {report.partitions} partitions"
        )
        errors = {
            **report.max_relative_error,
            "max |delta -log10 p|": report.max_delta_neg_log10_p,
        }
        print("  " + ", ".join(f"{k} {v:.3e}" for k, v in errors.items()))
        for failure in report.failures:
            print(f"  {failure}")
    if not reports:
        print("FAIL: no arms to compare")
    passed = bool(reports) and all(report.passed for report in reports.values())
    if args.json:
        payload = {
            "passed": passed,
            "comparisons": {name: report.to_dict() for name, report in reports.items()},
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
