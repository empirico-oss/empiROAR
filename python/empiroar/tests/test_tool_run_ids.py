"""Native run-id plumbing through ``Tool.run`` for the tools that write no run record.

The shared drive binds one id per dispatch — the config's explicit ``run_id``,
or a generated one — on the config's run annotations before the run log
opens, so the on-disk log carries exactly the id the handle reports. Most
tests drive the real native engines with missing inputs so the handler fails
fast; the log session already exists by then, which is what the on-disk name
assertions prove. The handle tests run variant-filter and sample to
completion over a mini roar.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any

import pytest

from empiroar.core import (
    BurdenConfig,
    ConvertConfig,
    EmpiroarError,
    GwasConfig,
    KingConfig,
    LdConfig,
    SampleConfig,
    VariantFilterConfig,
    VariantQcConfig,
)
from empiroar.dev.fixtures import write_mini_plink


@pytest.fixture(scope="module")
def mini_roar(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    work = tmp_path_factory.mktemp("run_ids")
    bed, bim, fam = write_mini_plink(work / "plink")
    roar = work / "mini.roar"
    ConvertConfig(
        str(roar),
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()
    return roar


def test_variant_filter_handle_reports_the_explicit_run_id(
    mini_roar: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "filtered.roar"
    keep = tmp_path / "keep.txt"
    keep.write_text("chr1:1000:A:T\nchr1:1100:A:T\n")
    handle = VariantFilterConfig(
        str(mini_roar),
        str(out),
        variant_list=str(keep),
        threads=1,
        run_id="wf-1",
    ).run()
    assert handle.run_id == "wf-1"
    assert (out / "logs" / "variant_filter_run__wf-1.log").is_file()


def test_sample_handle_reports_the_generated_run_id(
    mini_roar: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "sampled.roar"
    handle = SampleConfig(str(mini_roar), str(out), count=2, seed=5, threads=1).run()
    assert isinstance(handle.run_id, str)
    assert (out / "logs" / f"sample_run__{handle.run_id}.log").is_file()


def test_variant_filter_explicit_run_id_names_the_log(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "out.roar"
    with pytest.raises(EmpiroarError):
        VariantFilterConfig(
            "/nonexistent/in.roar", str(out), threads=1, run_id="wf-1"
        ).run()
    assert (out / "logs" / "variant_filter_run__wf-1.log").is_file()


def test_sample_explicit_run_id_names_the_log(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "out.roar"
    with pytest.raises(EmpiroarError):
        SampleConfig(
            "/nonexistent/in.roar",
            str(out),
            count=1,
            threads=1,
            run_id="wf-1",
        ).run()
    assert (out / "logs" / "sample_run__wf-1.log").is_file()


def test_burden_explicit_run_id_names_the_log(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "out.roar"
    with pytest.raises(EmpiroarError):
        BurdenConfig(
            "/nonexistent/in.roar",
            "/nonexistent/burden.parquet",
            str(out),
            threads=1,
            run_id="wf-1",
        ).run()
    assert (out / "logs" / "burden_run__wf-1.log").is_file()


def test_king_explicit_run_id_names_the_log(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "king-out"
    with pytest.raises(EmpiroarError):
        KingConfig("/nonexistent/g.roar", str(out), threads=1, run_id="wf-1").run()
    assert (out / "logs" / "king_run__wf-1.log").is_file()


def test_variant_qc_explicit_run_id_names_the_log(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "qc-out"
    with pytest.raises(EmpiroarError):
        VariantQcConfig("/nonexistent/g.roar", str(out), threads=1, run_id="wf-1").run()
    assert (out / "logs" / "variant_qc_run__wf-1.log").is_file()


def test_convert_export_log_lives_in_the_parent(tmp_path: pathlib.Path) -> None:
    """A file-valued convert output parents its log directory."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    vcf = out_dir / "b.vcf"
    with pytest.raises(EmpiroarError):
        ConvertConfig(
            str(vcf),
            to="vcf",
            input="/nonexistent/a.roar",
            threads=1,
            run_id="wf-1",
            **{"from": "roar"},
        ).run()
    assert (out_dir / "logs" / "convert_run__wf-1.log").is_file()
    assert not (vcf / "logs").exists()


INVALID = "../x"


@pytest.mark.parametrize(
    "build",
    [
        lambda out: ConvertConfig(
            out, bed_glob="/nonexistent/*.bed", threads=1, run_id=INVALID
        ),
        lambda out: KingConfig("/nonexistent/g.roar", out, threads=1, run_id=INVALID),
        lambda out: VariantFilterConfig(
            "/nonexistent/in.roar", out, threads=1, run_id=INVALID
        ),
        lambda out: SampleConfig(
            "/nonexistent/in.roar", out, count=1, threads=1, run_id=INVALID
        ),
        lambda out: BurdenConfig(
            "/nonexistent/in.roar",
            "/nonexistent/b.parquet",
            out,
            threads=1,
            run_id=INVALID,
        ),
        lambda out: LdConfig(
            "/nonexistent/g.roar",
            f"{out}.parquet",
            r2=0.0,
            threads=1,
            run_id=INVALID,
        ),
        lambda out: GwasConfig(
            "/nonexistent/g.roar",
            "/nonexistent/p.parquet",
            out,
            threads=1,
            run_id=INVALID,
        ),
    ],
    ids=["convert", "king", "variant-filter", "sample", "burden", "ld", "gwas"],
)
def test_invalid_run_id_fails_before_any_log_path_is_created(
    build: Callable[[str], Any], tmp_path: pathlib.Path
) -> None:
    """An invalid explicit id errors before the session opens.

    Nothing is created under `tmp_path`: not the output, and not the
    `logs/` or `metadata/` a single-file ld report would put in its parent.
    """
    with pytest.raises(EmpiroarError, match="run id"):
        build(str(tmp_path / "out")).run()
    assert list(tmp_path.iterdir()) == []


def test_ld_handle_reports_the_explicit_id_that_names_its_run_record(
    mini_roar: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    pairs = tmp_path / "pairs.parquet"
    handle = LdConfig(
        str(mini_roar),
        str(pairs),
        r2=0.0,
        window_kb=100_000,
        threads=1,
        run_id="ld-1",
    ).run()
    assert handle.run_id == "ld-1"
    assert (tmp_path / "metadata" / "ld_run__ld-1.jsonl").is_file()


def test_no_log_binds_the_run_id_without_creating_a_log_dir(
    tmp_path: pathlib.Path,
) -> None:
    """`no_log` still binds the explicit id, but writes no log files."""
    out = tmp_path / "out.roar"
    with pytest.raises(EmpiroarError):
        SampleConfig(
            "/nonexistent/in.roar",
            str(out),
            count=1,
            threads=1,
            run_id="wf-1",
            no_log=True,
        ).run()
    assert not (out / "logs").exists()
