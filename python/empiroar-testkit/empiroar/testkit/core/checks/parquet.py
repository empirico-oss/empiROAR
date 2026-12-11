"""Generic parquet output comparison for empiroar read-side results."""

from __future__ import annotations

import hashlib

import polars as pl
from upath import UPath

from empiroar.testkit.core.checks._gwas_partition_compare import EXCLUDED_PARQUET
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.value_objects import CheckResult

_HASH_CHUNK = 1 << 20  # 1 MiB streaming read; part files can be large.

PARQUET_OUTPUT_TYPES = frozenset(
    {
        "gwas_results",
        "loco_offsets",
        "meta_results",
        "roar_dataset",
        "pheno_assoc_results",
    }
)


def is_parquet_type(output_type: str) -> bool:
    """Return whether an output type is backed by parquet table directories."""
    return output_type in PARQUET_OUTPUT_TYPES


def _parquet_files(root: UPath) -> dict[str, int]:
    files: dict[str, int] = {}
    for path in sorted(root.rglob("*.parquet")):
        if path.name in EXCLUDED_PARQUET:
            continue
        rel = str(path.relative_to(root))
        files[rel] = pl.scan_parquet(str(path)).select(pl.len()).collect().item()
    return files


class ParquetTableCompare(CheckModel):
    output_key: str = ""
    name: str = "parquet_tables_match"

    def applies_to(self, output_type: str) -> bool:
        return is_parquet_type(output_type)

    def params_for_config(self) -> dict[str, str]:
        return {"output_key": self.output_key, "name": self.name}

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        if ctx.baseline is None:
            return CheckResult.skip(skip_reason="no baseline")

        current = ctx.outputs.get(self.output_key)
        if current is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )

        baseline_files = _parquet_files(to_upath(ctx.baseline.output_path))
        current_files = _parquet_files(to_upath(current.output_path))
        baseline_ref = str(to_upath(ctx.baseline.output_path))

        if baseline_files == current_files:
            return CheckResult.success(
                consumed=(self.output_key,),
                baseline_ref=baseline_ref,
            )

        baseline_only = sorted(set(baseline_files) - set(current_files))
        current_only = sorted(set(current_files) - set(baseline_files))
        row_count_diffs = {
            rel: {"baseline": baseline_files[rel], "current": current_files[rel]}
            for rel in sorted(set(baseline_files) & set(current_files))
            if baseline_files[rel] != current_files[rel]
        }
        return CheckResult.fail(
            consumed=(self.output_key,),
            baseline_ref=baseline_ref,
            details={
                "baseline_only_files": baseline_only,
                "current_only_files": current_only,
                "row_count_diffs": row_count_diffs,
            },
        )


def _sha256(path: UPath) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_hashes(root: UPath) -> dict[str, str]:
    """Map each relative ``*.parquet`` part file to its sha256 hex digest.

    Same walk and exclusions as :func:`_parquet_files`. Deliberately excludes
    ``metadata.json``: it carries per-run volatile fields (``last_updated_utc``,
    ``duration_seconds``) that differ between any two runs, so it is never
    byte-identical and must be compared semantically instead (see the
    concurrent-convert e2e, which strips those fields).
    """
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*.parquet")):
        if path.name in EXCLUDED_PARQUET:
            continue
        hashes[str(path.relative_to(root))] = _sha256(path)
    return hashes


class ParquetBytesIdentical(CheckModel):
    """Assert two datasets' parquet part files are byte-for-byte identical.

    Stronger than :class:`ParquetTableCompare` (which compares the set of
    relative paths and per-file row counts): this hashes every non-excluded
    part file and requires the digests to match exactly. Used to prove that
    concurrent disjoint-chromosome convert produces part files identical to a
    single-process convert of the same input. ``metadata.json`` is not
    hashed here because it is never byte-identical across runs; compare it
    semantically (volatile-field-stripped) where that guarantee is needed.
    """

    output_key: str = ""
    name: str = "parquet_bytes_identical"

    def applies_to(self, output_type: str) -> bool:
        return is_parquet_type(output_type)

    def params_for_config(self) -> dict[str, str]:
        return {"output_key": self.output_key, "name": self.name}

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        if ctx.baseline is None:
            return CheckResult.skip(skip_reason="no baseline")

        current = ctx.outputs.get(self.output_key)
        if current is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )

        baseline_hashes = _content_hashes(to_upath(ctx.baseline.output_path))
        current_hashes = _content_hashes(to_upath(current.output_path))
        baseline_ref = str(to_upath(ctx.baseline.output_path))

        if baseline_hashes == current_hashes:
            return CheckResult.success(
                consumed=(self.output_key,),
                baseline_ref=baseline_ref,
            )

        baseline_only = sorted(set(baseline_hashes) - set(current_hashes))
        current_only = sorted(set(current_hashes) - set(baseline_hashes))
        hash_diffs = sorted(
            rel
            for rel in set(baseline_hashes) & set(current_hashes)
            if baseline_hashes[rel] != current_hashes[rel]
        )
        return CheckResult.fail(
            consumed=(self.output_key,),
            baseline_ref=baseline_ref,
            details={
                "baseline_only_files": baseline_only,
                "current_only_files": current_only,
                "content_hash_diffs": hash_diffs,
            },
        )
