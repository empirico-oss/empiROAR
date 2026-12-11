"""Collect -log10 p-values per MAF stratum from a streaming plot scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from empiroar.integrations.viz._source import PlotBatch, PlotScan
from empiroar.integrations.viz._stats import MafStrata

ALL_VARIANTS = "all"


@dataclass(frozen=True, slots=True)
class Stratum:
    """The -log10 p-values (float32) of one named stratum."""

    label: str
    neg_log10_p: np.ndarray


class StratifiedNegLog10P:
    """Accumulates -log10 p-values as float32 with an int8 stratum code.

    That is about five bytes per variant, the whole memory cost of a QQ plot
    or lambda estimate; everything else a scan reads is dropped per batch.
    """

    def __init__(self, strata: MafStrata | None) -> None:
        self._strata = strata
        self._values: list[np.ndarray] = []
        self._codes: list[np.ndarray] = []

    def add(self, batch: PlotBatch) -> None:
        self._values.append(batch.neg_log10_p.astype(np.float32))
        if self._strata is not None:
            assert batch.aaf is not None
            self._codes.append(self._strata.assign(batch.aaf))

    def finish(self) -> list[Stratum]:
        """``all`` first, then each MAF stratum in ascending frequency order."""
        values = (
            np.concatenate(self._values) if self._values else np.empty(0, np.float32)
        )
        result = [Stratum(ALL_VARIANTS, values)]
        if self._strata is not None:
            codes = np.concatenate(self._codes)
            result += [
                Stratum(label, values[codes == index])
                for index, label in enumerate(self._strata.labels)
            ]
        return result


def collect_strata(scan: PlotScan, strata: MafStrata | None) -> list[Stratum]:
    accumulator = StratifiedNegLog10P(strata)
    for batch in scan.batches(with_aaf=strata is not None):
        accumulator.add(batch)
    return accumulator.finish()
