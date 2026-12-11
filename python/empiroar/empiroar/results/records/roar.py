"""Typed roar dataset metadata (hand-written from ParquetDatasetMetadata)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from empiroar.results.records.metadata import ResourceProfileSummary, from_dict


@dataclass(frozen=True, slots=True)
class RoarVariantRecord:
    """The public identity and alleles of a single ROAR variant.

    Example:
        >>> record = next(dataset.variants.to_records())
        >>> record.genetic_entity_id
    """

    chrom: str
    pos: int
    genetic_entity_id: str
    ref: str
    alt: str

    def to_dict(self) -> dict[str, object]:
        """Return the five default variant columns as a mapping."""
        return {
            "chrom": self.chrom,
            "pos": self.pos,
            "genetic_entity_id": self.genetic_entity_id,
            "ref": self.ref,
            "alt": self.alt,
        }


@dataclass(frozen=True, slots=True)
class ChromosomeFileMapping:
    """A summary's file range; zero rows means an unknown legacy count."""

    chrom: str
    min_pos: int
    max_pos: int
    file_path: str
    row_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """Return the summary JSON shape; takes no arguments."""
        return {
            "chrom": self.chrom,
            "min_pos": self.min_pos,
            "max_pos": self.max_pos,
            "file_path": self.file_path,
            "row_count": self.row_count,
        }


@dataclass(frozen=True, slots=True)
class HardCallRule:
    """How a dataset's hard calls were made (`metadata.json` key `hard_calls`).

    Mirrors empiroar_core::hard_call_rule::HardCallRule. `rule` is `file`,
    `probability` or `dosage`; `field` names what the rule read (`GT`, `DS`,
    `GP`, `probabilities`, `hard-call track` or `genotypes`), or is `mixed`
    when partitions were made by the same rule from different source fields.
    Only the threshold the rule uses is set. As the Rust reader does, a
    recorded threshold outside its range (min_probability in [0, 1],
    max_dosage_distance in [0, 0.5]) is refused as written, and an accepted one
    is held at six decimals with -0.0 as 0.0.
    """

    rule: str
    field: str
    min_probability: float | None = None
    max_dosage_distance: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the native hard-call JSON shape; takes no arguments."""
        out: dict[str, object] = {"rule": self.rule}
        if self.min_probability is not None:
            out["min_probability"] = self.min_probability
        if self.max_dosage_distance is not None:
            out["max_dosage_distance"] = self.max_dosage_distance
        out["field"] = self.field
        return out


# The serde names of empiroar_core::hard_call_rule::SourceField, plus the
# merged value.
_HARD_CALL_FIELDS = (
    "GT",
    "DS",
    "GP",
    "probabilities",
    "hard-call track",
    "genotypes",
    "mixed",
)


# The upper bound of each threshold's range; the lower bound is 0.
_THRESHOLD_MAX = {"min_probability": 1.0, "max_dosage_distance": 0.5}


def _threshold(raw: dict[str, object], rule: str, key: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"hard_calls rule {rule!r} needs a numeric {key}, got {value!r}"
        )
    maximum = _THRESHOLD_MAX[key]
    if not 0.0 <= value <= maximum:
        raise ValueError(
            f"hard_calls {key} must be between 0 and {maximum:g}, got {value!r}"
        )
    rounded = float(f"{value:.6f}")
    return 0.0 if rounded == 0 else rounded


def _hard_call_rule_from_dict(raw: object) -> HardCallRule | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"hard_calls must be an object or null, got {raw!r}")
    fields = cast(dict[str, object], raw)
    rule = fields.get("rule")
    if not isinstance(rule, str) or rule not in ("file", "probability", "dosage"):
        raise ValueError(
            f"hard_calls has unknown rule {rule!r}; expected file, probability or dosage"
        )
    field = fields.get("field")
    if not isinstance(field, str) or field not in _HARD_CALL_FIELDS:
        raise ValueError(
            f"hard_calls has unknown field {field!r}; expected one of "
            + ", ".join(_HARD_CALL_FIELDS)
        )
    return HardCallRule(
        rule=rule,
        field=field,
        min_probability=(
            _threshold(fields, rule, "min_probability")
            if rule == "probability"
            else None
        ),
        max_dosage_distance=(
            _threshold(fields, rule, "max_dosage_distance")
            if rule == "dosage"
            else None
        ),
    )


# Format version stamped when the field is absent (pre-versioning datasets).
# Mirrors empiroar_core::LEGACY_ROAR_FORMAT_VERSION.
LEGACY_ROAR_FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class RoarDatasetSummary:
    """Dataset summary (``metadata.json``), not a per-run envelope.

    Read with ``dataset.summary``. A missing entity count signals that
    readers must inspect Parquet footers rather than assume an empty dataset.
    """

    total_sample_count: int
    total_entity_count: int | None
    sample_ids: list[str]
    description: str
    file_mappings: list[ChromosomeFileMapping]
    package_version: str
    last_updated_utc: str
    duration_seconds: float | None = None
    resource_profile: ResourceProfileSummary | None = None
    roar_format_version: int = LEGACY_ROAR_FORMAT_VERSION
    reference_used: bool = False
    minor_allele_encoded: bool = False
    reference_unaligned_variants: str | None = None
    # Absent when no single rule is known for every partition: a dataset written
    # before the key existed, a writer that states no rule (such as burden
    # output), or a merge with such data.
    hard_calls: HardCallRule | None = None
    genetic_entity_type: str = "variant"

    def to_dict(self) -> dict[str, object]:
        """Return the summary JSON shape; takes no arguments."""
        return {
            "total_sample_count": self.total_sample_count,
            "total_entity_count": self.total_entity_count,
            "sample_ids": self.sample_ids,
            "description": self.description,
            "file_mappings": [mapping.to_dict() for mapping in self.file_mappings],
            "roar_format_version": self.roar_format_version,
            "package_version": self.package_version,
            "last_updated_utc": self.last_updated_utc,
            "duration_seconds": self.duration_seconds,
            "resource_profile": (
                self.resource_profile.to_dict()
                if self.resource_profile is not None
                else None
            ),
            "reference_used": self.reference_used,
            "minor_allele_encoded": self.minor_allele_encoded,
            "reference_unaligned_variants": self.reference_unaligned_variants,
            "hard_calls": (
                self.hard_calls.to_dict() if self.hard_calls is not None else None
            ),
            "genetic_entity_type": self.genetic_entity_type,
        }


def _chromosome_file_mapping_from_dict(raw: dict[str, object]) -> ChromosomeFileMapping:
    return ChromosomeFileMapping(
        chrom=str(raw["chrom"]),
        min_pos=int(raw["min_pos"]),  # type: ignore[arg-type]
        max_pos=int(raw["max_pos"]),  # type: ignore[arg-type]
        file_path=str(raw["file_path"]),
        row_count=int(raw.get("row_count", 0)),  # type: ignore[arg-type]
    )


def roar_dataset_summary_from_dict(raw: dict[str, object]) -> RoarDatasetSummary:
    """Parse a dataset summary, applying the native reader's legacy defaults.

    Args:
        raw: Decoded ``metadata.json`` object.
    """
    mappings_raw = raw.get("file_mappings", [])
    if not isinstance(mappings_raw, list):
        raise ValueError("file_mappings must be a list")
    file_mappings = [
        _chromosome_file_mapping_from_dict(item)
        for item in mappings_raw
        if isinstance(item, dict)
    ]
    sample_ids_raw = raw.get("sample_ids", [])
    if not isinstance(sample_ids_raw, list):
        raise ValueError("sample_ids must be a list")
    resource_profile: ResourceProfileSummary | None = None
    resource_profile_raw = raw.get("resource_profile")
    if isinstance(resource_profile_raw, dict):
        resource_profile = cast(
            ResourceProfileSummary,
            from_dict(ResourceProfileSummary, resource_profile_raw),
        )
    duration_raw = raw.get("duration_seconds")
    duration_seconds: float | None = None
    if isinstance(duration_raw, (int, float, str)):
        duration_seconds = float(duration_raw)
    unaligned_raw = raw.get("reference_unaligned_variants")
    reference_unaligned_variants = (
        str(unaligned_raw) if isinstance(unaligned_raw, str) else None
    )
    return RoarDatasetSummary(
        total_sample_count=int(raw["total_sample_count"]),  # type: ignore[arg-type]
        total_entity_count=(
            int(raw["total_entity_count"])  # type: ignore[arg-type]
            if raw.get("total_entity_count") is not None
            else None
        ),
        sample_ids=[str(sample_id) for sample_id in sample_ids_raw],
        description=str(raw.get("description", "")),
        file_mappings=file_mappings,
        package_version=str(raw.get("package_version", "")),
        last_updated_utc=str(raw.get("last_updated_utc", "")),
        duration_seconds=duration_seconds,
        resource_profile=resource_profile,
        roar_format_version=int(
            raw.get("roar_format_version", LEGACY_ROAR_FORMAT_VERSION)  # type: ignore[arg-type]
        ),
        reference_used=bool(raw.get("reference_used", False)),
        minor_allele_encoded=bool(raw.get("minor_allele_encoded", False)),
        reference_unaligned_variants=reference_unaligned_variants,
        hard_calls=_hard_call_rule_from_dict(raw.get("hard_calls")),
        genetic_entity_type=str(raw.get("genetic_entity_type", "variant")),
    )
