"""JSON dict to typed metadata translators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

from empiroar.results.records.metadata import (
    GrmRunMetadata,
    GwasConditionalRunMetadata,
    SusiexRunMetadata,
    GwasFilterRunMetadata,
    GwasRunMetadata,
    LdClumpRunMetadata,
    LdPruneRunMetadata,
    LdReportRunMetadata,
    MetaRunMetadata,
    MulticomboRunMetadata,
    PairwiseMrRunMetadata,
    PcaProjectRunMetadata,
    PcaRunMetadata,
    PhenoAssocRunMetadata,
    SampleQcRunMetadata,
    VariantQcRunMetadata,
    WgrRunMetadata,
    _validate_parameter_resolution,
    from_dict,
)

_V3_ENVELOPE_VERSION = 3


def _require_v3_envelope(raw: Mapping[str, object], *, analysis: str) -> None:
    """Reject documents that are not a v3 envelope.

    A v3 document carries ``analysis_specific``, ``parameter_resolution``, and
    ``metadata_schema_version`` as Python ``int`` 3. ``True``, ``3.0``, and
    ``"3"`` are rejected. Version 1 (the flat documents) and version 2 do not
    load; regenerate them.
    """
    if (
        "analysis_specific" not in raw
        or "parameter_resolution" not in raw
        or not (
            "metadata_schema_version" in raw
            and isinstance(raw["metadata_schema_version"], int)
            and not isinstance(raw["metadata_schema_version"], bool)
            and raw["metadata_schema_version"] == _V3_ENVELOPE_VERSION
        )
    ):
        run_id = raw.get("run_id")
        source = f" for run_id {run_id!r}" if isinstance(run_id, str) else ""
        version_label = (
            str(raw["metadata_schema_version"])
            if "metadata_schema_version" in raw
            else "missing"
        )
        raise ValueError(
            f"{analysis} run metadata{source} has metadata_schema_version={version_label}; "
            "a v3 envelope ('analysis_specific', 'parameter_resolution') is required"
        )
    _validate_parameter_resolution(raw["parameter_resolution"])


def _translate_v3_envelope(
    metadata_type: type,
    field_keys: tuple[str, ...],
    raw: Mapping[str, object],
    *,
    analysis: str,
) -> object:
    _require_v3_envelope(raw, analysis=analysis)
    filtered = {key: raw[key] for key in field_keys if key in raw}
    return from_dict(metadata_type, filtered)


@dataclass(frozen=True, slots=True)
class GwasMetadataTranslator:
    _metadata_type: type[GwasRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(self, metadata_type: type[GwasRunMetadata] = GwasRunMetadata) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> GwasRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="GWAS"
        )


@dataclass(frozen=True, slots=True)
class MetaMetadataTranslator:
    _metadata_type: type[MetaRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(self, metadata_type: type[MetaRunMetadata] = MetaRunMetadata) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> MetaRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="meta-analysis"
        )


_NORMALIZE_AXIS_KEYS = ("normalize_predictors", "normalize_responses")
# The run-wide flag that per-axis keys superseded. Every sidecar written before
# the per-axis split records it, so this is not a rarely-taken legacy branch: it
# is the shape of all production metadata predating the split.
_LEGACY_NORMALIZE_KEY = "normalize"


def _resolve_normalize_axes(parameters: object) -> object:
    """Fill absent per-axis normalize flags from the run-wide ``normalize``.

    That flag z-scored quantitative columns on *both* axes, so applying it to
    both is a faithful reading rather than a guess. A per-axis key present in the
    document always wins; when neither the per-axis keys nor the legacy one is
    recorded the axes stay absent (and so ``None``, not ``False``), keeping "no
    information" distinguishable from "explicitly off".

    Resolved here, before the dataclass is constructed, so
    ``PhenoAssocParameters`` receives final values and can stay genuinely frozen
    — back-filling these in ``__post_init__`` via ``object.__setattr__`` would
    defeat the frozen guarantee for every reader.
    A consumer can still tell a synthesized value from a recorded one: the
    ``normalize`` field is carried through, and is non-``None`` exactly when the
    per-axis values may have come from it.
    """
    if not isinstance(parameters, dict):
        return parameters
    legacy = parameters.get(_LEGACY_NORMALIZE_KEY)
    if legacy is None:
        return parameters
    resolved = dict(parameters)
    for axis in _NORMALIZE_AXIS_KEYS:
        if resolved.get(axis) is None:
            resolved[axis] = legacy
    return resolved


def _resolve_pheno_assoc_compatibility(raw: dict[str, object]) -> dict[str, object]:
    """Apply pheno-assoc read-compatibility rules to a raw envelope.

    Confined to the ``analysis_specific.parameters`` sub-document and returns
    copies, so the caller's dict is never mutated.
    """
    analysis = raw.get("analysis_specific")
    if not isinstance(analysis, dict) or "parameters" not in analysis:
        return raw
    patched_analysis = dict(analysis)
    patched_analysis["parameters"] = _resolve_normalize_axes(analysis["parameters"])
    patched = dict(raw)
    patched["analysis_specific"] = patched_analysis
    return patched


@dataclass(frozen=True, slots=True)
class PhenoAssocMetadataTranslator:
    _metadata_type: type[PhenoAssocRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[PhenoAssocRunMetadata] = PhenoAssocRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> PhenoAssocRunMetadata:
        resolved = _resolve_pheno_assoc_compatibility(raw)
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, resolved, analysis="pheno-assoc"
        )


@dataclass(frozen=True, slots=True)
class PairwiseMrMetadataTranslator:
    """Translate a `causal_pairwise_mr__*.jsonl` envelope.

    No compatibility shim, unlike pheno-assoc's: this payload family has never
    shipped a released schema, so there is no older spelling to resolve. When one
    appears, it belongs here rather than in the record type.
    """

    _metadata_type: type[PairwiseMrRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[PairwiseMrRunMetadata] = PairwiseMrRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> PairwiseMrRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="pairwise-MR"
        )


@dataclass(frozen=True, slots=True)
class LdReportMetadataTranslator:
    _metadata_type: type[LdReportRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[LdReportRunMetadata] = LdReportRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> LdReportRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="LD"
        )


@dataclass(frozen=True, slots=True)
class LdPruneMetadataTranslator:
    _metadata_type: type[LdPruneRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[LdPruneRunMetadata] = LdPruneRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> LdPruneRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="LD prune"
        )


@dataclass(frozen=True, slots=True)
class GwasFilterMetadataTranslator:
    _metadata_type: type[GwasFilterRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[GwasFilterRunMetadata] = GwasFilterRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> GwasFilterRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="gwas-filter"
        )


@dataclass(frozen=True, slots=True)
class SusiexMetadataTranslator:
    _metadata_type: type[SusiexRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[SusiexRunMetadata] = SusiexRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> SusiexRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="finemap_susiex"
        )


@dataclass(frozen=True, slots=True)
class MulticomboMetadataTranslator:
    _metadata_type: type[MulticomboRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[MulticomboRunMetadata] = MulticomboRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> MulticomboRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="multicombo"
        )


@dataclass(frozen=True, slots=True)
class PcaMetadataTranslator:
    _metadata_type: type[PcaRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(self, metadata_type: type[PcaRunMetadata] = PcaRunMetadata) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> PcaRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="PCA"
        )


@dataclass(frozen=True, slots=True)
class PcaProjectMetadataTranslator:
    _metadata_type: type[PcaProjectRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[PcaProjectRunMetadata] = PcaProjectRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> PcaProjectRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="PCA project"
        )


@dataclass(frozen=True, slots=True)
class GrmMetadataTranslator:
    _metadata_type: type[GrmRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(self, metadata_type: type[GrmRunMetadata] = GrmRunMetadata) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> GrmRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="GRM"
        )


@dataclass(frozen=True, slots=True)
class VariantQcMetadataTranslator:
    _metadata_type: type[VariantQcRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[VariantQcRunMetadata] = VariantQcRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> VariantQcRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="variant QC"
        )


@dataclass(frozen=True, slots=True)
class SampleQcMetadataTranslator:
    _metadata_type: type[SampleQcRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[SampleQcRunMetadata] = SampleQcRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> SampleQcRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="sample QC"
        )


@dataclass(frozen=True, slots=True)
class GwasConditionalMetadataTranslator:
    _metadata_type: type[GwasConditionalRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self,
        metadata_type: type[GwasConditionalRunMetadata] = GwasConditionalRunMetadata,
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> GwasConditionalRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type,
            self._field_keys,
            raw,
            analysis="gwas-conditional",
        )


@dataclass(frozen=True, slots=True)
class LdClumpMetadataTranslator:
    _metadata_type: type[LdClumpRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(
        self, metadata_type: type[LdClumpRunMetadata] = LdClumpRunMetadata
    ) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> LdClumpRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="LD clump"
        )


@dataclass(frozen=True, slots=True)
class WgrMetadataTranslator:
    _metadata_type: type[WgrRunMetadata]
    _field_keys: tuple[str, ...]

    def __init__(self, metadata_type: type[WgrRunMetadata] = WgrRunMetadata) -> None:
        object.__setattr__(self, "_metadata_type", metadata_type)
        object.__setattr__(
            self,
            "_field_keys",
            tuple(f.name for f in fields(metadata_type)),
        )

    def translate(self, raw: dict[str, object]) -> WgrRunMetadata:
        return _translate_v3_envelope(  # type: ignore[return-value]
            self._metadata_type, self._field_keys, raw, analysis="WGR"
        )
