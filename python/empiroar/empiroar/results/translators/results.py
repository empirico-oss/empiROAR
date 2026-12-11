"""Arrow batch to typed result record translators."""

from __future__ import annotations

from collections.abc import Iterator

import empiroar.core._empiroar as _ext
import pyarrow
from empiroar.results.records.results import (
    GwasResultRecord,
    LdClumpRecord,
    LdPairRecord,
    MetaResultRecord,
    MrInstrumentRecord,
    MrResultRecord,
    PhenoAssocResultRecord,
    SampleQcResultRecord,
    VariantQcResultRecord,
    WgrResultRecord,
)


def _optional_string_list(value: object) -> list[str] | None:
    if value is None:
        return None
    return [str(item) for item in value]  # type: ignore[union-attr]


class VariantQcRecordTranslator:
    """Hive path columns plus the in-file QC scalars.

    List columns are null when the run did not request that sample-id list.
    """

    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(
        self, batch: pyarrow.RecordBatch
    ) -> Iterator[VariantQcResultRecord]:
        rows = batch.to_pylist()
        for row in rows:
            yield VariantQcResultRecord(
                sample_set_id=row["sample_set_id"],
                genetic_entity_id=row["genetic_entity_id"],
                chrom=row["chrom"],
                n_het=row["n_het"],
                n_hom_alt=row["n_hom_alt"],
                n_hom_ref=row["n_hom_ref"],
                n_missing=row["n_missing"],
                n_not_missing=row["n_not_missing"],
                ac=row["ac"],
                aaf=row["aaf"],
                maf=row["maf"],
                mac=row["mac"],
                hwe_pvalue=row["hwe_pvalue"],
                het_sample_ids=_optional_string_list(row["het_sample_ids"]),
                hom_alt_sample_ids=_optional_string_list(row["hom_alt_sample_ids"]),
                missing_sample_ids=_optional_string_list(row["missing_sample_ids"]),
                hom_ref_sample_ids=_optional_string_list(row["hom_ref_sample_ids"]),
            )


class SampleQcRecordTranslator:
    """The Hive ``sample_set_id`` column plus the in-file per-sample metrics."""

    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(
        self, batch: pyarrow.RecordBatch
    ) -> Iterator[SampleQcResultRecord]:
        for row in batch.to_pylist():
            yield SampleQcResultRecord(
                **{
                    name: row[name]
                    for name in SampleQcResultRecord.__dataclass_fields__
                }
            )


class GwasRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[GwasResultRecord]:
        for record in _ext.translate_gwas_batch(batch):
            yield record  # type: ignore[misc]


class MetaRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[MetaResultRecord]:
        for record in _ext.translate_meta_batch(batch):
            yield record  # type: ignore[misc]


class WgrRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[WgrResultRecord]:
        for record in _ext.translate_wgr_batch(batch):
            yield record  # type: ignore[misc]


class PhenoAssocRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(
        self, batch: pyarrow.RecordBatch
    ) -> Iterator[PhenoAssocResultRecord]:
        for record in _ext.translate_pheno_assoc_batch(batch):
            yield record  # type: ignore[misc]


class MrRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[MrResultRecord]:
        for record in _ext.translate_mr_batch(batch):
            yield record  # type: ignore[misc]


class MrInstrumentRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(
        self, batch: pyarrow.RecordBatch
    ) -> Iterator[MrInstrumentRecord]:
        for record in _ext.translate_mr_instruments_batch(batch):
            yield record  # type: ignore[misc]


class LdPairRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[LdPairRecord]:
        for record in _ext.translate_ld_pair_batch(batch):
            yield record  # type: ignore[misc]


class LdClumpRecordTranslator:
    def __init__(self, _schema: pyarrow.Schema) -> None:
        pass

    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[LdClumpRecord]:
        for record in _ext.translate_ld_clump_batch(batch):
            yield record  # type: ignore[misc]
