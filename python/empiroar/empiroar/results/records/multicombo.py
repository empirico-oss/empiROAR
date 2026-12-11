"""Typed rows of the ``experimental multicombo`` manifest.

One :class:`MulticomboManifestRecord` per combo in the JSONL, in input order,
read from ``{output}/_empiroar/multicombo_manifest.parquet``. The field names
and order are the Rust ``ComboManifest`` schema's; the alignment test checks
them against ``multicombo_manifest_schema_ipc``.

**A prototype record.** Fields may change with no deprecation cycle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class MulticomboTermRecord:
    """How one variant a combo references resolved against the input dataset.

    ``variant`` is the id as the combo wrote it, canonicalized. ``dataset_id``
    is the row that was read (``None`` when ``term_match`` is ``absent``).
    ``term_match`` is ``exact``, ``swapped`` (calls mirrored, ``k -> 2 - k``),
    ``absent``, or ``multiallelic_swap`` (stored only swapped at a split
    multiallelic site, so the combo is skipped).
    """

    variant: str
    dataset_id: str | None
    term_match: str
    swap_ambiguous: bool
    palindromic_swap: bool


@dataclass(frozen=True, slots=True)
class MulticomboDroppedCondition:
    """A shadowed condition removed before evaluation (1-based indexes)."""

    condition: int
    shadowed_by: int


@dataclass(frozen=True, slots=True)
class MulticomboManifestRecord:
    """One combo's status, value counts, placement and term resolution.

    ``status`` is ``ok`` or ``skipped``; a skipped combo has a
    ``skip_reason`` (``absent_variant`` or ``multiallelic_swap``), no output
    row, and ``None`` counts. ``cohort_carrier_freq`` is
    ``(n_value_1 + n_value_2)`` over the non-null samples, ``None`` when every
    sample is null. ``partition`` is the input's stored name of the anchor
    chromosome. ``run_id``, ``missing_policy`` and ``allele_swap_remap`` name
    the run that wrote the row; a ``run_id`` other than the latest sidecar's
    marks a stale manifest left by a run that failed before writing one.
    """

    name: str
    entity_id: str
    status: str
    skip_reason: str | None
    n_value_0: int | None
    n_value_1: int | None
    n_value_2: int | None
    n_null: int | None
    cohort_carrier_freq: float | None
    anchor_chrom: str
    anchor_position: int
    partition: str | None
    chromosomes: tuple[str, ...]
    dropped_conditions: tuple[MulticomboDroppedCondition, ...]
    terms: tuple[MulticomboTermRecord, ...]
    run_id: str
    missing_policy: str
    allele_swap_remap: bool

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> MulticomboManifestRecord:
        """Build a record from one ``pyarrow`` ``to_pylist`` row."""
        return cls(
            name=row["name"],
            entity_id=row["entity_id"],
            status=row["status"],
            skip_reason=row["skip_reason"],
            n_value_0=row["n_value_0"],
            n_value_1=row["n_value_1"],
            n_value_2=row["n_value_2"],
            n_null=row["n_null"],
            cohort_carrier_freq=row["cohort_carrier_freq"],
            anchor_chrom=row["anchor_chrom"],
            anchor_position=row["anchor_position"],
            partition=row["partition"],
            chromosomes=tuple(row["chromosomes"]),
            dropped_conditions=tuple(
                MulticomboDroppedCondition(**dropped)
                for dropped in row["dropped_conditions"]
            ),
            terms=tuple(MulticomboTermRecord(**term) for term in row["terms"]),
            run_id=row["run_id"],
            missing_policy=row["missing_policy"],
            allele_swap_remap=row["allele_swap_remap"],
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
