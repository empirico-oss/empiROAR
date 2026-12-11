"""Chromosome ordering and the concatenated genome x-axis of a Manhattan plot."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

_SEX_AND_MITO = {"X": 0, "Y": 1, "XY": 2, "M": 3, "MT": 3}


def chrom_sort_key(label: str) -> tuple[int, int, str]:
    """Autosomes numerically, then X, Y, XY, MT, then any other contig lexically.

    A ``chr`` prefix (any case) is ignored for ordering.
    """
    bare = display_name(label)
    if bare.isdigit():
        return (0, int(bare), "")
    special = _SEX_AND_MITO.get(bare.upper())
    if special is not None:
        return (1, special, "")
    return (2, 0, bare)


def display_name(label: str) -> str:
    return label[3:] if label[:3].lower() == "chr" else label


@dataclass(frozen=True, slots=True)
class GenomeLayout:
    """Chromosomes laid end to end in canonical order, separated by a gap."""

    chroms: tuple[str, ...]
    offsets: Mapping[str, float]
    lengths: Mapping[str, int]
    total: float

    @classmethod
    def from_extents(
        cls, max_positions: Mapping[str, int], gap_fraction: float = 0.008
    ) -> GenomeLayout:
        """Lay out chromosomes using the largest observed position of each."""
        chroms = tuple(sorted(max_positions, key=chrom_sort_key))
        gap = gap_fraction * sum(max_positions.values())
        offsets: dict[str, float] = {}
        cursor = 0.0
        for chrom in chroms:
            offsets[chrom] = cursor
            cursor += max_positions[chrom] + gap
        return cls(
            chroms=chroms,
            offsets=offsets,
            lengths=dict(max_positions),
            total=max(cursor - gap, 1.0),
        )

    @property
    def midpoints(self) -> list[float]:
        return [self.offsets[c] + self.lengths[c] / 2.0 for c in self.chroms]

    def offsets_for(self, labels: Sequence[str]) -> np.ndarray:
        """Offset of each label, indexable by an id into ``labels``."""
        return np.array([self.offsets[label] for label in labels], dtype=np.float64)

    def ranks_for(self, labels: Sequence[str]) -> np.ndarray:
        """Canonical rank of each label, indexable by an id into ``labels``."""
        rank = {chrom: index for index, chrom in enumerate(self.chroms)}
        return np.array([rank[label] for label in labels], dtype=np.int64)
