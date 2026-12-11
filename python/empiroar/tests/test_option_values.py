"""Canonical spellings at the CLI and Python configuration boundaries."""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from empiroar.core import (
    ConvertConfig,
    GrmConfig,
    GwasConditionalConfig,
    GwasConditionalLociConfig,
    GwasConfig,
    LdConfig,
    MrConfig,
    PcaConfig,
    SampleConfig,
    VariantFilterConfig,
    WgrConfig,
)

GENOTYPES = ("--genetic-data", "missing-genotypes")
GWAS = (*GENOTYPES, "--phenotype-data", "missing-phenotypes")
CONDITIONAL_LOCI = ("gwas-conditional-loci", *GWAS, "--gwas-output", "missing-gwas")
WGR = ("wgr", *GWAS, "--covariate-data", "missing-covariates", "--phenotypes", "y")
REWRITE = ("--input", "missing-genotypes")
GATHER = ("grm-gather", *GENOTYPES, "--grm-input", "missing-grm")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["empiroar", "--threads", "1", "--no-log", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("commands", "option", "choices", "retired"),
    [
        (
            (("convert", "--from", "vcf", "--vcf", "missing.vcf"),),
            "vcf-multiallelic",
            ("split", "first-alt-only", "error"),
            ("split-to-biallelic",),
        ),
        (
            (("ld", *GENOTYPES, "--all-by-all"),),
            "metrics",
            ("r2", "r2,dprime"),
            ("r2-dprime", "dprime"),
        ),
        (
            (
                ("gwas", *GWAS),
                ("gwas-conditional", *GWAS, "--region", "1:1-2"),
                CONDITIONAL_LOCI,
                WGR,
            ),
            "trait-type",
            ("binary", "quantitative"),
            ("bt", "qt"),
        ),
        (
            (CONDITIONAL_LOCI,),
            "locus-strategy",
            ("fixed-merge", "adaptive"),
            ("fixed_merge", "fixedmerge", "fixed"),
        ),
        (
            (WGR,),
            "gram-strategy",
            ("independent", "shared-corrected"),
            ("shared_corrected", "sharedcorrected"),
        ),
        (
            (("pca", *GENOTYPES),),
            "solver",
            ("exact", "randomized"),
            ("approx", "random"),
        ),
        (
            (("pca", *GENOTYPES),),
            "missingness",
            ("mean-impute", "per-pair"),
            ("mean_impute", "meanimpute", "per_pair", "perpair"),
        ),
        (
            (("pca", *GENOTYPES),),
            "score-scaling",
            ("scaled", "raw"),
            ("scores", "raw-eigenvectors", "eigenvectors"),
        ),
        (
            (("grm", *GENOTYPES),),
            "compute-mode",
            ("screen-refine", "dense"),
            ("screen_refine", "screenrefine", "sparse", "full"),
        ),
        (
            (("grm", *GENOTYPES),),
            "output-formats",
            ("parquet", "saige-mtx", "gcta-sp", "gcta-bin"),
            tuple(
                f"parquet,{value}"
                for value in (
                    "native",
                    "gcta-binary",
                    "bin",
                    "saige",
                    "mtx",
                    "gcta-sparse",
                    "sp",
                )
            ),
        ),
        (
            (GATHER,),
            "output-formats",
            ("gcta-sp", "saige-mtx"),
            ("gcta-sp,saige", "gcta-sp,mtx", "saige-mtx,gcta-sparse", "saige-mtx,sp"),
        ),
        (
            (
                ("convert",),
                ("variant-filter", *REWRITE),
                ("experimental", "sample", *REWRITE, "--count", "1"),
            ),
            "genotype-compression",
            ("zstd", "uncompressed", "snappy"),
            ("none",),
        ),
        (
            (("experimental", "mr", "--gwas-results", "missing-gwas"),),
            "decline-recording",
            ("counts", "per-pair"),
            ("per_pair",),
        ),
    ],
)
def test_cli_option_values(
    commands: tuple[tuple[str, ...], ...],
    option: str,
    choices: tuple[str, ...],
    retired: tuple[str, ...],
    tmp_path: Path,
) -> None:
    flag = f"--{option}"
    for command in commands:
        for value in retired:
            result = _cli(*command, "--output", str(tmp_path / "out"), flag, value)
            assert result.returncode == 2, (command, value, result.stderr)
            assert flag in result.stderr, result.stderr
            for choice in choices:
                assert choice in result.stderr, result.stderr
        accepted = (
            (*choices, ",".join(choices[:2])) if option == "output-formats" else choices
        )
        for choice in accepted:
            result = _cli(*command, "--output", str(tmp_path / "out"), flag, choice)
            assert result.returncode != 2, (command, choice, result.stderr)


@pytest.mark.integration
def test_all_cli_write_mode_options_reject_retired_values(tmp_path: Path) -> None:
    rows = json.loads(
        (Path(__file__).parent / "fixtures" / "write_mode_matrix.json").read_text(
            encoding="utf-8"
        )
    )["rows"]
    commands = {tuple(row["command"]): row["argv"] for row in rows}
    for command, args in sorted(commands.items()):
        argv = [arg.replace("{missing}", str(tmp_path / "missing")) for arg in args]
        for value in ("errorifexists", "appendskipexisting"):
            result = _cli(
                *command,
                *argv,
                "--output",
                str(tmp_path / "out"),
                "--write-mode",
                value,
            )
            assert result.returncode == 2, (command, value, result.stderr)
            assert "--write-mode" in result.stderr, result.stderr
            assert "error-if-exists, overwrite, append-skip-existing" in result.stderr


@pytest.mark.parametrize(
    ("config", "args", "kwargs", "option", "canonical", "retired"),
    [
        (
            ConvertConfig,
            ("out",),
            {},
            "vcf_multiallelic",
            "split",
            "split-to-biallelic",
        ),
        (
            LdConfig,
            ("geno", "out"),
            {"all_by_all": True},
            "metrics",
            "r2,dprime",
            "dprime",
        ),
        (GwasConfig, ("geno", "pheno", "out"), {}, "trait_type", "binary", "bt"),
        (
            WgrConfig,
            ("geno", "pheno", "covar", "out"),
            {"phenotypes": ["y"]},
            "trait_type",
            "quantitative",
            "qt",
        ),
        (
            GwasConditionalLociConfig,
            (GwasConfig("geno", "pheno", "out"), "gwas"),
            {},
            "locus_strategy",
            "fixed-merge",
            "fixed_merge",
        ),
        (
            WgrConfig,
            ("geno", "pheno", "covar", "out"),
            {"phenotypes": ["y"]},
            "gram_strategy",
            "shared-corrected",
            "sharedcorrected",
        ),
        (PcaConfig, ("geno", "out"), {}, "solver", "randomized", "approx"),
        (PcaConfig, ("geno", "out"), {}, "missingness", "mean-impute", "mean_impute"),
        (PcaConfig, ("geno", "out"), {}, "score_scaling", "raw", "eigenvectors"),
        (GrmConfig, ("geno", "out"), {}, "compute_mode", "screen-refine", "sparse"),
        (
            GrmConfig,
            ("geno", "out"),
            {},
            "output_formats",
            "parquet,saige-mtx",
            "parquet,mtx",
        ),
        (ConvertConfig, ("out",), {}, "genotype_compression", "uncompressed", "none"),
        (
            VariantFilterConfig,
            ("geno", "out"),
            {},
            "genotype_compression",
            "uncompressed",
            "none",
        ),
        (
            SampleConfig,
            ("geno", "out"),
            {"count": 1},
            "genotype_compression",
            "uncompressed",
            "none",
        ),
        (
            GwasConfig,
            ("geno", "pheno", "out"),
            {},
            "write_mode",
            "append-skip-existing",
            "appendskipexisting",
        ),
        (MrConfig, ("gwas", "out"), {}, "decline_recording", "per-pair", "per_pair"),
    ],
)
def test_python_config_uses_canonical_option_values(
    config: Callable[..., Any],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    option: str,
    canonical: str,
    retired: str,
) -> None:
    with pytest.raises(ValueError) as refused:
        config(*args, **kwargs, **{option: retired})
    assert canonical.split(",")[-1] in str(refused.value)

    argv = config(*args, **kwargs, **{option: canonical}).to_cli_tokens()
    flag = f"--{option.replace('_', '-')}"
    assert argv[argv.index(flag) + 1] == canonical


def test_conditional_python_configs_render_the_base_trait_type() -> None:
    base = GwasConfig("geno", "pheno", "out", trait_type="quantitative")
    for config in (
        GwasConditionalConfig(base, regions=["1:1-2"]),
        GwasConditionalLociConfig(base, "gwas"),
    ):
        argv = config.to_cli_tokens()
        assert argv[argv.index("--trait-type") + 1] == "quantitative"
