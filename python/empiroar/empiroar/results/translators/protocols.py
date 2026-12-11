"""Translator protocols."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, TypeVar

import pyarrow

TRecord_co = TypeVar("TRecord_co", covariant=True)
TMetadata_co = TypeVar("TMetadata_co", covariant=True)


class RecordTranslator(Protocol[TRecord_co]):
    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[TRecord_co]: ...


class MetadataTranslator(Protocol[TMetadata_co]):
    def translate(self, raw: dict[str, object]) -> TMetadata_co: ...
