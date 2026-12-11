"""``SampleQcConfig.run`` through ``SampleQcResults``: typed records and run metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from empiroar.core import ConvertConfig, SampleQcConfig
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import SampleQcResults

pytest.importorskip("empiroar.core._empiroar")


def _build_roar(tmp_path: Path) -> Path:
    # Two samples. chr1:1000 IND1 hom-REF / IND2 het; chr1:1100 both hom-ALT;
    # chr2:2000 both missing. Every variant is A>T, a transversion.
    bed_path, bim_path, fam_path = write_mini_plink(tmp_path / "plink")
    roar_path = tmp_path / "input.roar"
    ConvertConfig(
        str(roar_path) + "/",
        bed=str(bed_path),
        bim=str(bim_path),
        fam=str(fam_path),
        threads=1,
        write_mode="overwrite",
        optimize_layout=False,
    ).run()
    return roar_path


@pytest.mark.parametrize("sample_set_id", [None, "cohort"])
def test_run_writes_hail_sample_qc_metrics_per_sample(
    tmp_path: Path, sample_set_id: str | None
) -> None:
    roar = _build_roar(tmp_path)
    sample_sets = None
    if sample_set_id is not None:
        sample_file = tmp_path / "samples=cohort.txt"
        sample_file.write_text("IND1\nIND2\n", encoding="utf-8")
        sample_sets = {sample_set_id: str(sample_file)}

    handle = SampleQcConfig(
        str(roar),
        str(tmp_path / "qc"),
        sample_set=sample_sets,
        threads=1,
        sample_qc_memory_mib=64,
        run_id="sqc-python",
    ).run()
    assert handle.run_id == "sqc-python"

    results = SampleQcResults.from_run(handle)
    records = sorted(results.results.to_records(), key=lambda r: r.sample_id)
    assert [r.sample_set_id for r in records] == [sample_set_id or "all_samples"] * 2

    first, second = records
    assert (first.n_called, first.n_not_called, first.call_rate) == (2, 1, 2 / 3)
    assert (first.n_hom_ref, first.n_het, first.n_hom_var) == (1, 0, 1)
    assert (first.n_transversion, first.n_singleton) == (2, 0)
    assert first.r_het_hom_var == 0.0

    assert (second.n_hom_ref, second.n_het, second.n_hom_var) == (0, 1, 1)
    assert (second.n_transversion, second.n_snp) == (3, 3)
    assert second.n_singleton == 1
    assert second.r_ti_tv == 0.0
    assert second.r_insertion_deletion is None

    metadata = results.metadata.get("sqc-python")
    assert metadata.analysis_type == "sample-qc"
    assert metadata.status == "ok"
    summary = metadata.analysis_specific.summary
    assert summary is not None
    assert summary.n_variants_processed == 3
    assert summary.variants_by_allele_type.transversion == 3
    assert summary.rows_written == 2
    assert summary.memory_budget_source == "explicit"
