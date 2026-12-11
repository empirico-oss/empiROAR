"""Tests for GenotypeColumnCompression and ConvertConfig wiring."""

from __future__ import annotations

import pickle
from pathlib import Path

import empiroar.core
import pytest
from empiroar.core import (
    ConvertConfig,
    GenotypeColumnCompression,
    VariantFilterConfig,
)

from empiroar.dev.fixtures import (
    FOOTER_COMPRESSION,
    column_compression,
    column_encodings,
    first_genotype_shard,
    write_mini_plink,
)

pytest.importorskip("empiroar.core._empiroar")


def test_genotype_column_compression_constants() -> None:
    assert str(GenotypeColumnCompression.ZSTD) == "zstd"
    assert str(GenotypeColumnCompression.UNCOMPRESSED) == "uncompressed"
    assert str(GenotypeColumnCompression.SNAPPY) == "snappy"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("zstd", GenotypeColumnCompression.ZSTD),
        ("uncompressed", GenotypeColumnCompression.UNCOMPRESSED),
        ("snappy", GenotypeColumnCompression.SNAPPY),
    ],
)
def test_genotype_column_compression_from_str(value: str, expected: object) -> None:
    assert GenotypeColumnCompression.from_str(value) == expected


@pytest.mark.parametrize("invalid", ["gzip", "", "lz4", "none", "ZSTD"])
def test_genotype_column_compression_from_str_rejects_invalid(invalid: str) -> None:
    with pytest.raises(ValueError, match="Invalid genotype compression"):
        GenotypeColumnCompression.from_str(invalid)


@pytest.mark.parametrize(
    "variant",
    [
        GenotypeColumnCompression.ZSTD,
        GenotypeColumnCompression.UNCOMPRESSED,
        GenotypeColumnCompression.SNAPPY,
    ],
    ids=str,
)
def test_genotype_column_compression_pickles_back_to_the_same_variant(
    variant: GenotypeColumnCompression,
) -> None:
    """The enum has no constructor, so `__reduce__` rebuilds it off the class attribute.

    ConvertConfig and VariantFilterConfig expose compression values, so neither can be
    pickled unless this type can be.
    """
    assert pickle.loads(pickle.dumps(variant)) == variant


def test_genotype_column_compression_stub_declares_the_pickle_hook() -> None:
    """`__reduce__` lives on the pyclass, so the hand-written stub must declare it.

    The generated config classes get their pickle protocol from the xtask stub block;
    this class is hand-written in `_empiroar.pyi`, so nothing else catches the drift
    that leaves pyright users without the hook.
    """
    stub = Path(empiroar.core.__file__).with_name("_empiroar.pyi").read_text()
    class_body = stub.split("class GenotypeColumnCompression:", 1)[1].split("\nclass ")[
        0
    ]
    assert "def __reduce__(" in class_body


def test_convert_config_default_genotype_compression() -> None:
    cfg = ConvertConfig(
        output="/out",
        bed="/in.bed",
        bim="/in.bim",
        fam="/in.fam",
    )
    assert cfg.genotype_compression == GenotypeColumnCompression.ZSTD


def test_convert_config_accepts_enum_genotype_compression() -> None:
    cfg = ConvertConfig(
        output="/out",
        bed="/in.bed",
        bim="/in.bim",
        fam="/in.fam",
        genotype_compression=GenotypeColumnCompression.SNAPPY,
    )
    assert cfg.genotype_compression == GenotypeColumnCompression.SNAPPY


def test_convert_config_accepts_string_genotype_compression() -> None:
    cfg = ConvertConfig(
        output="/out",
        bed="/in.bed",
        bim="/in.bim",
        fam="/in.fam",
        genotype_compression="uncompressed",
    )
    assert cfg.genotype_compression == GenotypeColumnCompression.UNCOMPRESSED


def test_convert_config_rejects_invalid_genotype_compression_type() -> None:
    with pytest.raises(
        ValueError,
        match="genotype_compression must be GenotypeColumnCompression or str",
    ):
        ConvertConfig(
            output="/out",
            bed="/in.bed",
            bim="/in.bim",
            fam="/in.fam",
            genotype_compression=42,  # type: ignore[arg-type]
        )


def test_convert_config_rejects_invalid_genotype_compression_string() -> None:
    with pytest.raises(ValueError, match="Invalid genotype compression"):
        ConvertConfig(
            output="/out",
            bed="/in.bed",
            bim="/in.bim",
            fam="/in.fam",
            genotype_compression="gzip",
        )


def test_variant_filter_config_default_genotype_compression() -> None:
    cfg = VariantFilterConfig(input="/in.roar", output="/out.roar")
    assert cfg.genotype_compression == GenotypeColumnCompression.ZSTD


def test_variant_filter_config_accepts_string_genotype_compression() -> None:
    cfg = VariantFilterConfig(
        input="/in.roar",
        output="/out.roar",
        genotype_compression="snappy",
    )
    assert cfg.genotype_compression == GenotypeColumnCompression.SNAPPY


@pytest.fixture
def mini_plink(tmp_path: Path) -> tuple[Path, Path, Path]:
    return write_mini_plink(tmp_path / "plink")


def _convert_config(
    output_path: Path,
    plink: tuple[Path, Path, Path],
    *,
    genotype_compression: GenotypeColumnCompression | str,
) -> ConvertConfig:
    bed_path, bim_path, fam_path = plink
    return ConvertConfig(
        str(output_path) + "/",
        bed=str(bed_path),
        bim=str(bim_path),
        fam=str(fam_path),
        threads=1,
        write_mode="overwrite",
        rows_per_batch=5,
        batches_per_file=1,
        optimize_layout=False,
        genotype_compression=genotype_compression,
    )


@pytest.mark.parametrize(
    ("genotype_compression", "footer_codec"),
    [
        (GenotypeColumnCompression.ZSTD, "ZSTD"),
        (GenotypeColumnCompression.UNCOMPRESSED, "UNCOMPRESSED"),
        (GenotypeColumnCompression.SNAPPY, "SNAPPY"),
        ("zstd", "ZSTD"),
        ("uncompressed", "UNCOMPRESSED"),
    ],
)
def test_run_convert_footer_genotypes_compression(
    tmp_path: Path,
    mini_plink: tuple[Path, Path, Path],
    genotype_compression: GenotypeColumnCompression | str,
    footer_codec: str,
) -> None:
    output_path = tmp_path / "roar"
    _convert_config(
        output_path, mini_plink, genotype_compression=genotype_compression
    ).run()

    shard = first_genotype_shard(output_path)
    assert column_compression(shard, "genotypes") == footer_codec
    for metadata_column in ("chrom", "pos", "genetic_entity_id", "ref", "alt"):
        assert column_compression(shard, metadata_column) == "ZSTD"


def test_run_convert_footer_metadata_column_encodings(
    tmp_path: Path,
    mini_plink: tuple[Path, Path, Path],
) -> None:
    output_path = tmp_path / "roar"
    _convert_config(
        output_path,
        mini_plink,
        genotype_compression=GenotypeColumnCompression.SNAPPY,
    ).run()

    shard = first_genotype_shard(output_path)
    assert "DELTA_BINARY_PACKED" in column_encodings(shard, "pos")
    for dictionary_column in ("chrom", "ref", "alt"):
        assert "RLE_DICTIONARY" in column_encodings(shard, dictionary_column)


@pytest.mark.parametrize(
    ("genotype_compression", "footer_key"),
    [
        (GenotypeColumnCompression.ZSTD, "zstd"),
        (GenotypeColumnCompression.UNCOMPRESSED, "uncompressed"),
        (GenotypeColumnCompression.SNAPPY, "snappy"),
    ],
)
def test_run_variant_filter_footer_genotypes_compression(
    tmp_path: Path,
    mini_plink: tuple[Path, Path, Path],
    genotype_compression: GenotypeColumnCompression,
    footer_key: str,
) -> None:
    source_roar = tmp_path / "source.roar"
    _convert_config(
        source_roar, mini_plink, genotype_compression=GenotypeColumnCompression.ZSTD
    ).run()

    filtered_roar = tmp_path / "filtered.roar"
    VariantFilterConfig(
        str(source_roar),
        str(filtered_roar),
        threads=1,
        write_mode="overwrite",
        rows_per_batch=5,
        batches_per_file=1,
        genotype_compression=genotype_compression,
    ).run()

    shard = first_genotype_shard(filtered_roar)
    assert column_compression(shard, "genotypes") == FOOTER_COMPRESSION[footer_key]
    for metadata_column in ("chrom", "pos", "genetic_entity_id", "ref", "alt"):
        assert column_compression(shard, metadata_column) == "ZSTD"
