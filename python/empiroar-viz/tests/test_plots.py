"""qq_plot, manhattan_plot and gc_lambda over real empiroar result sources."""

from __future__ import annotations

import base64
import math
import pathlib

import matplotlib.pyplot as plt
import pyarrow as pa
import pytest

from empiroar.integrations.viz._columns import PlotColumns
from empiroar.integrations.viz.lambdas import gc_lambda
from empiroar.integrations.viz.manhattan import manhattan_plot
from empiroar.integrations.viz.qq import qq_plot
from empiroar.results import GwasResults, phenotypes, sample_sets

PHEN1_ROWS = 60_000 + 2 * 21 + 21
PHEN1_MISSING = 250


def _phen1(dataset: pathlib.Path):
    gwas = GwasResults.from_path(str(dataset))
    return gwas.results.filter(phenotypes("phen1") & sample_sets("EUR"))


class _MaterializedSource:
    """A non-accessor source: only the Arrow materialization hook."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None
    ) -> pa.Table:
        return self._table if limit is None else self._table.slice(0, limit)


def test_qq_plot_from_accessor_counts_variants_and_missing_p(
    gwas_dataset: pathlib.Path,
) -> None:
    plot = qq_plot(_phen1(gwas_dataset))
    assert plot.n_variants == PHEN1_ROWS - PHEN1_MISSING
    assert plot.n_missing_p == PHEN1_MISSING
    assert plot.n_points_drawn < 5_000
    assert plot.lambdas.lambda_gc() == pytest.approx(1.0, abs=0.05)
    assert plot.ax.get_title() == "phen1 / EUR"


def test_qq_plot_strata_draw_one_series_each_with_their_own_lambdas(
    gwas_dataset: pathlib.Path,
) -> None:
    plot = qq_plot(
        _phen1(gwas_dataset), maf_bins=(0.01, 0.05), lambda_quantiles=(0.5, 0.1)
    )
    assert plot.lambdas.strata == ["all", "MAF < 1%", "MAF 1%-5%", "MAF >= 5%"]
    assert len(plot.lambdas) == 8
    strata_total = sum(
        estimate.n_variants
        for estimate in plot.lambdas
        if estimate.stratum != "all" and estimate.quantile == 0.5
    )
    assert strata_total == plot.n_variants
    assert len(plot.ax.collections) == 1 + 3  # confidence band + one per stratum


def test_resultset_fallback_matches_accessor_path(gwas_dataset: pathlib.Path) -> None:
    accessor = _phen1(gwas_dataset)
    from_accessor = gc_lambda(accessor, quantiles=(0.5, 0.01))
    from_resultset = gc_lambda(accessor.take(), quantiles=(0.5, 0.01))
    assert from_resultset.to_dicts() == from_accessor.to_dicts()


def test_source_spanning_several_phenotypes_is_refused(
    gwas_dataset: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(gwas_dataset))
    with pytest.raises(ValueError, match="phenotype_id.*phen1.*phen2"):
        qq_plot(gwas.results)
    with pytest.raises(ValueError, match="narrow it first"):
        manhattan_plot(gwas.results)


def test_p_column_override_drops_stored_neg_log10(gwas_dataset: pathlib.Path) -> None:
    schema = GwasResults.get_schema()
    columns = PlotColumns.infer(schema, p_column="spa_p_value")
    assert columns.p_value == "spa_p_value"
    assert columns.neg_log10_p is None
    assert columns.group_keys == ("phenotype_id", "sample_set_id")
    # The fixture files never wrote spa_p_value, so the resolved schema lacks it.
    with pytest.raises(ValueError, match="missing required plot columns"):
        gc_lambda(_phen1(gwas_dataset), p_column="spa_p_value")


def test_p_column_override_reads_the_named_column() -> None:
    n = 1_000
    table = pa.table(
        {
            "genetic_entity_id": ["v"] * n,
            "phenotype_id": ["p"] * n,
            "sample_set_id": ["s"] * n,
            "chrom": ["1"] * n,
            "position": list(range(n)),
            "p_value": [0.999] * n,
            "neg_log10_p_value": [0.0] * n,
            "spa_p_value": [(i + 0.5) / n for i in range(n)],
        }
    )
    source = _MaterializedSource(table)
    assert gc_lambda(source, p_column="spa_p_value").lambda_gc() == pytest.approx(
        1.0, abs=0.02
    )
    assert gc_lambda(source).lambda_gc() < 0.01


def test_meta_schema_is_inferred_and_refuses_maf_strata() -> None:
    table = pa.table(
        {
            "genetic_entity_id": ["chr1:1:A:G"] * 200,
            "phenotype_id": ["phen1"] * 200,
            "chrom": ["chr1"] * 200,
            "position": list(range(1, 201)),
            "meta_p_value": [(i + 0.5) / 200 for i in range(200)],
        }
    )
    columns = PlotColumns.infer(table.schema)
    assert (columns.p_value, columns.aaf, columns.group_keys) == (
        "meta_p_value",
        None,
        ("phenotype_id",),
    )
    source = _MaterializedSource(table)
    assert gc_lambda(source).lambda_gc() == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="maf_bins requires"):
        gc_lambda(source, maf_bins=(0.01,))


def test_unrecognized_schema_names_the_override() -> None:
    with pytest.raises(ValueError, match="p_column="):
        PlotColumns.infer(pa.schema([("pval", pa.float64())]))


def test_manhattan_plot_keeps_peaks_and_annotates_one_lead_per_window(
    gwas_dataset: pathlib.Path,
) -> None:
    plot = manhattan_plot(_phen1(gwas_dataset), annotate_top=5)
    leads = [(hit.chrom, hit.position) for hit in plot.top_hits]
    assert leads[:3] == [
        ("chr2", 20_000_000),
        ("chr2", 20_400_000),
        ("chr7", 30_000_000),
    ] or leads[:2] == [("chr2", 20_000_000), ("chr7", 30_000_000)]
    for i, first in enumerate(plot.top_hits):
        for second in plot.top_hits[i + 1 :]:
            assert not (
                first.chrom == second.chrom
                and abs(first.position - second.position) < 1_000_000
            )
    assert plot.n_variants == PHEN1_ROWS - PHEN1_MISSING
    assert plot.n_points_drawn <= plot.n_variants
    assert [label.get_text() for label in plot.ax.get_xticklabels()][:3] == [
        "1",
        "2",
        "3",
    ]


def test_annotations_are_restricted_to_suggestive_loci(
    gwas_dataset: pathlib.Path,
) -> None:
    plot = manhattan_plot(
        _phen1(gwas_dataset), annotate_top=50, suggestive=None, significance=1e-8
    )
    assert plot.top_hits
    assert all(hit.neg_log10_p >= 8.0 for hit in plot.top_hits)


@pytest.mark.parametrize("bad", [0.0, -1e-3, 1.5])
def test_thresholds_outside_unit_interval_are_rejected(
    gwas_dataset: pathlib.Path, bad: float
) -> None:
    with pytest.raises(ValueError, match="significance"):
        manhattan_plot(_phen1(gwas_dataset), significance=bad)
    with pytest.raises(ValueError, match="keep_all_below"):
        qq_plot(_phen1(gwas_dataset), keep_all_below=bad)


def test_mimebundle_embeds_figure_in_html_with_summary(
    gwas_dataset: pathlib.Path,
) -> None:
    for plot in (
        qq_plot(_phen1(gwas_dataset)),
        manhattan_plot(_phen1(gwas_dataset), annotate_top=2),
    ):
        bundle = plot._repr_mimebundle_()
        png = bundle["image/png"]
        assert isinstance(png, bytes) and png.startswith(b"\x89PNG")
        html = bundle["text/html"]
        assert isinstance(html, str)
        assert base64.b64encode(png).decode("ascii") in html
        assert f"{plot.n_variants:,} variants" in html
    assert (
        "&lambda;<sub>0.5</sub>"
        in qq_plot(_phen1(gwas_dataset))._repr_mimebundle_()["text/html"]
    )


def test_plots_without_ax_do_not_touch_pyplot_state(
    gwas_dataset: pathlib.Path,
) -> None:
    plt.close("all")
    qq_plot(_phen1(gwas_dataset))
    manhattan_plot(_phen1(gwas_dataset))
    assert plt.get_fignums() == []


def test_plots_draw_into_caller_axes(gwas_dataset: pathlib.Path) -> None:
    figure, (left, right) = plt.subplots(1, 2)
    try:
        qq = qq_plot(_phen1(gwas_dataset), ax=left, title="custom")
        manhattan = manhattan_plot(_phen1(gwas_dataset), ax=right)
        assert qq.figure is figure and qq.ax is left
        assert manhattan.figure is figure and manhattan.ax is right
        assert left.get_title() == "custom"
        assert plt.get_fignums() == [figure.number]
    finally:
        plt.close(figure)


def test_lambda_table_lookup_and_html() -> None:
    table = gc_lambda(
        _MaterializedSource(
            pa.table(
                {
                    "genetic_entity_id": ["v"] * 50,
                    "phenotype_id": ["p"] * 50,
                    "chrom": ["1"] * 50,
                    "position": list(range(50)),
                    "meta_p_value": [0.5] * 50,
                }
            )
        )
    )
    assert math.isnan(table.lambda_gc())
    assert "n/a" in table._repr_html_()
    with pytest.raises(KeyError, match="stratum='MAF < 1%'"):
        table.lambda_gc(0.5, "MAF < 1%")
