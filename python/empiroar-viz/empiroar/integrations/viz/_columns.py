"""Which result columns a plot reads, resolved from the source schema."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pyarrow as pa


@dataclass(frozen=True, slots=True)
class PlotColumns:
    """Column names a plot reads from an empiroar result table.

    ``neg_log10_p`` is only set when it is the same test as ``p_value``; it is
    preferred for plotting because it survives p-values that underflow to zero.
    ``group_keys`` are the columns one plot must hold constant (one phenotype in
    one sample set).
    """

    p_value: str
    chrom: str = "chrom"
    position: str = "position"
    variant_id: str = "genetic_entity_id"
    neg_log10_p: str | None = None
    aaf: str | None = None
    group_keys: tuple[str, ...] = ()

    @classmethod
    def infer(cls, schema: pa.Schema, p_column: str | None = None) -> PlotColumns:
        """Pick the GWAS or meta-analysis preset for ``schema``.

        Args:
            schema: Arrow schema of the result source.
            p_column: Optional p-value column overriding the preset headline,
                for example ``"spa_p_value"``.

        Raises:
            ValueError: If the schema matches no preset or ``p_column`` is absent.
        """
        names = set(schema.names)
        if "meta_p_value" in names:
            preset = _META
        elif "p_value" in names:
            preset = _GWAS
        else:
            raise ValueError(
                "cannot infer plot columns: the source has neither a 'p_value' "
                "(GWAS) nor a 'meta_p_value' (meta-analysis) column; pass p_column="
            )
        if p_column is not None and p_column != preset.p_value:
            preset = replace(preset, p_value=p_column, neg_log10_p=None)
        resolved = replace(
            preset,
            neg_log10_p=preset.neg_log10_p if preset.neg_log10_p in names else None,
            aaf=preset.aaf if preset.aaf in names else None,
            group_keys=tuple(key for key in preset.group_keys if key in names),
        )
        missing = [
            column
            for column in (
                resolved.p_value,
                resolved.chrom,
                resolved.position,
                resolved.variant_id,
            )
            if column not in names
        ]
        if missing:
            raise ValueError(f"source is missing required plot columns: {missing}")
        return resolved

    def qq_columns(self, *, with_aaf: bool) -> list[str]:
        """Columns a QQ plot or lambda estimate reads."""
        columns = [self.p_value]
        if self.neg_log10_p is not None:
            columns.append(self.neg_log10_p)
        if with_aaf:
            if self.aaf is None:
                raise ValueError(
                    "maf_bins requires an allele-frequency column ('aaf'), which "
                    "this source does not have"
                )
            columns.append(self.aaf)
        return columns

    def manhattan_columns(self) -> list[str]:
        """Columns a Manhattan plot reads."""
        columns = [self.p_value, self.chrom, self.position, self.variant_id]
        if self.neg_log10_p is not None:
            columns.append(self.neg_log10_p)
        return columns


_GWAS = PlotColumns(
    p_value="p_value",
    neg_log10_p="neg_log10_p_value",
    aaf="aaf",
    group_keys=("phenotype_id", "sample_set_id"),
)
_META = PlotColumns(p_value="meta_p_value", group_keys=("phenotype_id",))
