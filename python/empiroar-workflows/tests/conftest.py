"""Local fixtures for the workflow executor integration tests.

The prototype's public-path integration tests exercise real concurrent GWAS
execution against the installed Empiroar CLI. This conftest builds one small
deterministic dataset per test session through the existing public
`ConvertConfig(...).run()` typed run surface: a
two-chromosome PLINK fixture with 32
samples, two explicit sample-set sample lists, a parquet phenotype table with
two quantitative traits, and a parquet covariate table. The fixture is
session-scoped (built once, reused by every integration test), and each test
still receives its own output/state directories from `tmp_path`.

The installed ``empiroar`` executable is discovered from PATH; tests skip
when no binary is available, matching the repository convention that
native-binary integration only runs when the binary genuinely exists.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from empiroar.core import ConvertConfig, GwasConfig, WgrConfig

from empiroar.workflows.model import ToolExecutionPlan
from empiroar.workflows.runs import ToolRun
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import (
    JsonRunStateBackend,
    JsonRunStateRepository,
)

N_SAMPLES = 32
N_VARIANTS_PER_CHROM = 8

# 2-bit PLINK codes cycling so consecutive samples share polymorphism within
# each 16-sample set (enough minor-allele carriers for GWAS to emit rows).
_GENOTYPE_CYCLE = (
    0b00,
    0b00,
    0b01,
    0b01,
    0b10,
    0b10,
    0b11,
    0b00,
    0b00,
    0b01,
    0b01,
    0b10,
    0b10,
    0b00,
    0b01,
    0b11,
)


@dataclass(frozen=True)
class GwasIntegrationFixture:
    """Built dataset paths handed to every integration test."""

    genetic_data: str
    phenotype_dir: str
    covariate_dir: str
    sample_sets: dict[str, str]
    phenotypes: tuple[str, ...]
    chromosomes: tuple[str, ...]


def _write_plink(prefix: Path) -> None:
    bim = prefix.with_suffix(".bim")
    fam = prefix.with_suffix(".fam")
    bed = prefix.with_suffix(".bed")
    bim_lines = []
    for chrom in (1, 2):
        for index in range(N_VARIANTS_PER_CHROM):
            pos = 1000 * chrom + (index + 1) * 100
            bim_lines.append(f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT")
    bim.write_text("\n".join(bim_lines) + "\n", encoding="utf-8")
    fam.write_text(
        "\n".join(
            f"FAM{i % 2}\tIND{i}\t0\t0\t{(i % 2) + 1}\t-9"
            for i in range(1, N_SAMPLES + 1)
        )
        + "\n",
        encoding="utf-8",
    )
    body = bytearray()
    for variant in range(N_VARIANTS_PER_CHROM * 2):
        for byte_index in range(N_SAMPLES // 4):
            value = 0
            for shift in reversed(range(4)):
                sample_index = byte_index * 4 + shift
                code = _GENOTYPE_CYCLE[
                    (variant * 7 + sample_index * 3) % len(_GENOTYPE_CYCLE)
                ]
                value = (value << 2) | code
            body.append(value)
    bed.write_bytes(bytes([0x6C, 0x1B, 0x01]) + bytes(body))


def _write_phenotypes(directory: Path) -> None:
    ids = [f"IND{i}" for i in range(1, N_SAMPLES + 1)]
    table = pa.table(
        {
            "person_id": ids,
            "trait_q": [round(0.5 + ((i * 7) % 13) / 6.0, 3) for i in range(N_SAMPLES)],
            "trait_q2": [
                round(1.0 + ((i * 5) % 11) / 4.0, 3) for i in range(N_SAMPLES)
            ],
        }
    )
    pq.write_table(table, directory / "phenotypes.parquet")


def _write_covariates(directory: Path) -> None:
    ids = [f"IND{i}" for i in range(1, N_SAMPLES + 1)]
    table = pa.table({"person_id": ids, "sex": [i % 2 for i in range(N_SAMPLES)]})
    pq.write_table(table, directory / "covariates.parquet")


@pytest.fixture(scope="session")
def empiroar_binary() -> str | None:
    """The installed ``empiroar`` executable, or ``None`` when unavailable."""
    return shutil.which("empiroar")


@pytest.fixture(scope="session")
def gwas_executor_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> GwasIntegrationFixture:
    """One converted two-chromosome dataset with two sample sets and traits."""
    root = tmp_path_factory.mktemp("gwas-executor-fixture")
    plink = root / "plink"
    plink.mkdir()
    _write_plink(plink / "cohort")

    roar = root / "genetic.roar"
    ConvertConfig(
        output=f"{roar}/",
        bed=str(plink / "cohort.bed"),
        bim=str(plink / "cohort.bim"),
        fam=str(plink / "cohort.fam"),
        threads=1,
        write_mode="overwrite",
        rows_per_batch=250,
        batches_per_file=2,
    ).run()

    phenotypes_dir = root / "phenotypes"
    phenotypes_dir.mkdir()
    _write_phenotypes(phenotypes_dir)

    covariates_dir = root / "covariates"
    covariates_dir.mkdir()
    _write_covariates(covariates_dir)

    set_european = root / "samples_european.txt"
    set_european.write_text(
        "\n".join(f"IND{i}" for i in range(1, 17)) + "\n", encoding="utf-8"
    )
    set_african = root / "samples_african.txt"
    set_african.write_text(
        "\n".join(f"IND{i}" for i in range(17, 33)) + "\n", encoding="utf-8"
    )

    return GwasIntegrationFixture(
        genetic_data=str(roar),
        phenotype_dir=str(phenotypes_dir),
        covariate_dir=str(covariates_dir),
        sample_sets={
            "EUR": str(set_european),
            "AFR": str(set_african),
        },
        phenotypes=("trait_q", "trait_q2"),
        chromosomes=("chr1", "chr2"),
    )


@pytest.fixture()
def gwas_executor_config(
    gwas_executor_fixture: GwasIntegrationFixture,
    tmp_path: Path,
) -> Iterator[Any]:
    """One function-scoped GwasConfig builder targeting a fresh output root.

    The returned callable accepts keyword overrides so each test selects its
    own phenotypes, sample sets, chromosomes, and write mode while the
    generated fixture paths stay shared.

    Returns:
        A callable ``build(**overrides) -> GwasConfig``.
    """

    def build(**overrides: Any) -> GwasConfig:
        settings: dict[str, Any] = {
            "genetic_data": gwas_executor_fixture.genetic_data,
            "phenotype_data": gwas_executor_fixture.phenotype_dir,
            "covariate_data": gwas_executor_fixture.covariate_dir,
            "output": str(tmp_path / "gwas-output"),
            "sample_set": dict(gwas_executor_fixture.sample_sets),
            "phenotypes": list(gwas_executor_fixture.phenotypes),
            "target_chromosomes": list(gwas_executor_fixture.chromosomes),
            "covariates": ["sex"],
            "write_mode": "error-if-exists",
            "threads": 1,
        }
        settings.update(overrides)
        return GwasConfig(**settings)

    yield build


@pytest.fixture()
def wgr_executor_config(
    gwas_executor_fixture: GwasIntegrationFixture,
    tmp_path: Path,
) -> Iterator[Callable[..., WgrConfig]]:
    """One function-scoped WgrConfig builder targeting a fresh output root.

    WGR has no sample-list mapping: ``sample_set_id`` is a single output
    label, so the GWAS ``sample_set`` fixture mapping is deliberately not
    reused. The builder selects explicit phenotypes, chromosomes,
    covariates, ``gram_strategy="independent"``, ``write_mode=
    "error-if-exists"``, and one thread over the shared converted fixture.

    Returns:
        A callable ``build(**overrides) -> WgrConfig``.
    """

    def build(**overrides: Any) -> WgrConfig:
        settings: dict[str, Any] = {
            "genetic_data": gwas_executor_fixture.genetic_data,
            "phenotype_data": gwas_executor_fixture.phenotype_dir,
            "covariate_data": gwas_executor_fixture.covariate_dir,
            "output": str(tmp_path / "wgr-output"),
            "phenotypes": [gwas_executor_fixture.phenotypes[0]],
            "target_chromosomes": list(gwas_executor_fixture.chromosomes),
            "covariates": ["sex"],
            "sample_set_id": "all_samples",
            "write_mode": "error-if-exists",
            "gram_strategy": "independent",
            "threads": 1,
        }
        settings.update(overrides)
        return WgrConfig(**settings)

    yield build


class PublishedRunHarness:
    """Publish one run through a JSON backend root and reopen it read-only.

    One publish/reopen helper pair promoted from ``test_runs.py`` so the
    publish-then-load flow over the durable JSON backend has one definition
    shared by every suite that needs submitted-and-reopened equivalence:
    ``publish(plan)`` reserves ``<root>/<run_id>`` and initializes a
    repository there, and ``open(run_id)`` loads that run back through a
    fresh :class:`~empiroar.workflows.session.SessionContext` over the same
    backend -- exactly the path session discovery uses.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.backend = JsonRunStateBackend(str(root))

    def publish(self, plan: ToolExecutionPlan) -> JsonRunStateRepository:
        """Reserve the plan's run id under the root and initialize it there."""
        return self.backend.initialize(plan)

    def open(self, run_id: str) -> ToolRun[Any]:
        """Load the published run through a fresh session over the same root."""
        return SessionContext(state_backend=self.backend).get_run(run_id)


@pytest.fixture()
def published_run_factory(tmp_path: Path) -> Callable[[Path], PublishedRunHarness]:
    """One publish/reopen harness factory over a caller-chosen backend root.

    The promoted ``make_published_json_repo``/``open_published_run`` pair:
    each test picks its own backend root (distinct per scenario where a test
    loop needs one), and receives a harness that publishes plans into, and
    reopens runs from, that one root.
    """

    def factory(root: Path | None = None) -> PublishedRunHarness:
        return PublishedRunHarness(root if root is not None else tmp_path)

    return factory
