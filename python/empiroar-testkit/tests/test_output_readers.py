"""Tests for typed output reader registry."""

from __future__ import annotations

import pathlib

import pytest


from empiroar.results import GwasResults, MetaResults, WgrResults

from empiroar.testkit.core.checks.base import OutputReader
from empiroar.testkit.core.readers import (
    DEFAULT_READERS,
    get_reader,
    known_output_types,
)


def test_known_output_types() -> None:
    assert known_output_types(DEFAULT_READERS) == (
        "gwas_results",
        "ld_clump",
        "ld_pairs",
        "loco_offsets",
        "meta_results",
        "mr_instruments",
        "mr_results",
        "pheno_assoc_results",
        "roar_dataset",
    )


def test_gwas_results_reader(iter1_gwas_fixture: pathlib.Path) -> None:
    reader = get_reader("gwas_results", str(iter1_gwas_fixture), DEFAULT_READERS)
    assert isinstance(reader, GwasResults)
    assert reader.output_path == str(iter1_gwas_fixture)


def test_loco_offsets_reader_uses_wgr_results(iter1_gwas_fixture: pathlib.Path) -> None:
    reader = get_reader("loco_offsets", str(iter1_gwas_fixture), DEFAULT_READERS)
    assert isinstance(reader, WgrResults)


def test_meta_results_reader_uses_meta_results(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    reader = get_reader("meta_results", str(iter1_gwas_fixture), DEFAULT_READERS)
    assert isinstance(reader, MetaResults)


def test_unknown_output_type_raises() -> None:
    with pytest.raises(ValueError, match="unknown output type"):
        get_reader("missing_output_type", "/tmp/out", DEFAULT_READERS)


def test_check_context_receives_reader_not_path(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    reader = get_reader("gwas_results", str(iter1_gwas_fixture), DEFAULT_READERS)
    assert isinstance(reader, OutputReader)
    assert not isinstance(reader, str)
