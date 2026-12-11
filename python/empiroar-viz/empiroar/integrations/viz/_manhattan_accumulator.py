"""Streaming reduction of association rows to the points a Manhattan plot draws."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from empiroar.integrations.viz._source import PlotBatch

_COMPACT_EVERY_ROWS = 2_000_000
_MAX_POSITION = 2**32 - 1


@dataclass(frozen=True, slots=True)
class ChromPoints:
    """Points keyed by an id into ``ManhattanPoints.chrom_labels``."""

    chrom_ids: np.ndarray
    positions: np.ndarray
    neg_log10_p: np.ndarray


@dataclass(frozen=True, slots=True)
class ManhattanPoints:
    """Everything a Manhattan plot draws, independent of the input row count.

    ``kept`` holds every row at or above the keep-all threshold at full
    resolution, with its variant id. ``background`` holds one representative
    per occupied (chromosome, position bin, -log10 p bin) cell below it.
    """

    chrom_labels: list[str]
    max_positions: dict[str, int]
    kept: ChromPoints
    kept_variant_ids: list[str]
    background: ChromPoints


class ManhattanAccumulator:
    """Reduces batches to ``ManhattanPoints`` with memory bounded by cell count."""

    def __init__(
        self, *, keep_all_above: float, position_bin_bp: int, y_resolution: float
    ) -> None:
        if position_bin_bp < 1:
            raise ValueError(f"position_bin_bp must be >= 1, got {position_bin_bp}")
        if y_resolution <= 0:
            raise ValueError(f"y_resolution must be positive, got {y_resolution}")
        self._keep_all_above = keep_all_above
        self._position_bin_bp = position_bin_bp
        self._y_resolution = y_resolution
        self._codec = _CellCodec.for_grid(
            position_bin_bp=position_bin_bp,
            max_y_bin=math.ceil(keep_all_above / y_resolution),
        )
        self._labels: list[str] = []
        self._ids: dict[str, int] = {}
        self._max_positions = np.zeros(0, dtype=np.int64)
        self._kept_ids: list[np.ndarray] = []
        self._kept_positions: list[np.ndarray] = []
        self._kept_nlp: list[np.ndarray] = []
        self._kept_variant_ids: list[pa.Array] = []
        self._cells: list[np.ndarray] = []
        self._pending_cell_rows = 0
        self._compacted_cell_rows = 0

    def add(self, batch: PlotBatch) -> None:
        assert batch.chrom is not None
        assert batch.position is not None
        assert batch.variant_id is not None
        chrom_ids = self._chrom_ids(batch.chrom)
        positions = batch.position.astype(np.int64)
        np.maximum.at(self._max_positions, chrom_ids, positions)

        nlp = batch.neg_log10_p
        keep = nlp >= self._keep_all_above
        if keep.any():
            self._kept_ids.append(chrom_ids[keep])
            self._kept_positions.append(positions[keep])
            self._kept_nlp.append(nlp[keep])
            self._kept_variant_ids.append(batch.variant_id.filter(pa.array(keep)))

        rest = ~keep
        cells = self._codec.encode(
            chrom_ids[rest],
            positions[rest] // self._position_bin_bp,
            np.maximum(np.floor(nlp[rest] / self._y_resolution), 0).astype(np.int64),
        )
        self._cells.append(np.unique(cells))
        self._pending_cell_rows += self._cells[-1].size
        if self._pending_cell_rows > max(
            _COMPACT_EVERY_ROWS, 2 * self._compacted_cell_rows
        ):
            self._compact()

    def finish(self) -> ManhattanPoints:
        self._compact()
        cells = self._cells[0] if self._cells else np.empty(0, dtype=np.int64)
        chrom_ids, position_bins, y_bins = self._codec.decode(cells)
        bin_centers = position_bins * self._position_bin_bp + self._position_bin_bp // 2
        background = ChromPoints(
            chrom_ids=chrom_ids,
            positions=np.minimum(bin_centers, self._max_positions[chrom_ids]),
            neg_log10_p=np.minimum(
                (y_bins + 0.5) * self._y_resolution, self._keep_all_above
            ),
        )
        kept = ChromPoints(
            chrom_ids=_concat(self._kept_ids, np.int64),
            positions=_concat(self._kept_positions, np.int64),
            neg_log10_p=_concat(self._kept_nlp, np.float64),
        )
        variant_ids = [
            str(value)
            for chunk in self._kept_variant_ids
            for value in chunk.to_pylist()
        ]
        return ManhattanPoints(
            chrom_labels=list(self._labels),
            max_positions={
                label: int(self._max_positions[index])
                for index, label in enumerate(self._labels)
            },
            kept=kept,
            kept_variant_ids=variant_ids,
            background=background,
        )

    def _chrom_ids(self, chrom: pa.DictionaryArray) -> np.ndarray:
        mapping = np.array(
            [self._id_for(str(label)) for label in chrom.dictionary.to_pylist()],
            dtype=np.int64,
        )
        return mapping[chrom.indices.to_numpy(zero_copy_only=False).astype(np.int64)]

    def _id_for(self, label: str) -> int:
        existing = self._ids.get(label)
        if existing is not None:
            return existing
        self._ids[label] = len(self._labels)
        self._labels.append(label)
        self._max_positions = np.append(self._max_positions, 0)
        return self._ids[label]

    def _compact(self) -> None:
        if len(self._cells) > 1:
            self._cells = [np.unique(np.concatenate(self._cells))]
        self._compacted_cell_rows = self._cells[0].size if self._cells else 0
        self._pending_cell_rows = self._compacted_cell_rows


@dataclass(frozen=True, slots=True)
class _CellCodec:
    """Packs (chromosome id, position bin, y bin) into one int64 sort key.

    One 1-D ``np.unique`` over packed keys is an order of magnitude faster
    than a row-wise ``np.unique(axis=0)`` over the three columns.
    """

    position_bits: int
    y_bits: int

    @classmethod
    def for_grid(cls, *, position_bin_bp: int, max_y_bin: int) -> _CellCodec:
        return cls(
            position_bits=(_MAX_POSITION // position_bin_bp).bit_length(),
            y_bits=max(max_y_bin, 1).bit_length(),
        )

    def encode(
        self, chrom_ids: np.ndarray, position_bins: np.ndarray, y_bins: np.ndarray
    ) -> np.ndarray:
        if position_bins.size and int(position_bins.max()) >> self.position_bits:
            raise ValueError(
                f"positions above {_MAX_POSITION:,} are not supported by the "
                "Manhattan thinning grid"
            )
        chrom_bits = 63 - self.position_bits - self.y_bits
        if chrom_ids.size and int(chrom_ids.max()) >> chrom_bits:
            raise ValueError(
                "too many distinct chromosomes for this Manhattan thinning grid; "
                "increase position_bin_bp or y_resolution"
            )
        return (
            (chrom_ids << (self.position_bits + self.y_bits))
            | (position_bins << self.y_bits)
            | y_bins
        )

    def decode(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_mask = (1 << self.y_bits) - 1
        position_mask = (1 << self.position_bits) - 1
        return (
            keys >> (self.position_bits + self.y_bits),
            (keys >> self.y_bits) & position_mask,
            keys & y_mask,
        )


def _concat(chunks: list[np.ndarray], dtype: type) -> np.ndarray:
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)
