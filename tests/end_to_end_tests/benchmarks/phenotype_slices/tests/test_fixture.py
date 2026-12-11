from dataclasses import replace
from pathlib import Path

import hashlib

import numpy as np
import pyarrow.parquet as pq
import pytest

from phenotype_slices_bench.digest import tree_sha256
from phenotype_slices_bench.fixture import (
    GENERATOR_VERSION,
    Fixture,
    FixtureSpec,
    cache_key,
    pack_bed_rows,
    phenotype_ids,
    write_inputs,
    write_plink,
)

TINY = FixtureSpec(
    n_samples=40, n_chromosomes=2, variants_per_chromosome=8, n_covariates=2
)


def _generate(spec: FixtureSpec, root: Path) -> str:
    root.mkdir()
    write_inputs(spec, root)
    Fixture(root, spec).phenotype_data("bt", 3)
    return tree_sha256(root)


def test_the_same_seed_and_version_generate_identical_bytes(tmp_path: Path) -> None:
    first = _generate(TINY, tmp_path / "a")
    assert _generate(TINY, tmp_path / "b") == first
    assert _generate(replace(TINY, seed=TINY.seed + 1), tmp_path / "c") != first


def test_the_cache_key_covers_version_converter_and_spec() -> None:
    key = cache_key(TINY, "sha-a")
    assert key != cache_key(TINY, "sha-a", generator_version=GENERATOR_VERSION + 1)
    assert key != cache_key(TINY, "sha-b")
    assert key != cache_key(replace(TINY, n_covariates=3), "sha-a")


def test_bed_bytes_follow_the_plink1_snp_major_layout() -> None:
    # ALT counts 2, 1, 0, 2 | 0 with A1 = ALT: codes 00, 10, 11, 00 | 11, then
    # zero padding. The first sample sits in the low two bits.
    packed = pack_bed_rows(np.array([[2, 1, 0, 2, 0]], dtype=np.uint8))
    assert packed.tolist() == [[0b00_11_10_00, 0b00_00_00_11]]


def _unpack_bed(path: Path, n_samples: int) -> np.ndarray:
    """ALT counts of a BED written by ``write_plink``, -1 for a missing call."""
    packed = np.frombuffer(path.read_bytes()[3:], dtype=np.uint8)
    packed = packed.reshape(-1, -(-n_samples // 4))
    codes = (packed[..., None] >> (2 * np.arange(4, dtype=np.uint8))) & 0b11
    return np.array([2, -1, 1, 0])[codes.reshape(len(packed), -1)[:, :n_samples]]


def _contents_sha256(spec: FixtureSpec, root: Path) -> str:
    """Bytes of the BED, BIM and FAM and the values of every table column; not the
    parquet files, whose footers name the writer's version."""
    root.mkdir()
    write_inputs(spec, root)
    fixture = Fixture(root, spec)
    digest = hashlib.sha256()
    for suffix in (".bed", ".bim", ".fam"):
        digest.update((root / "cohort").with_suffix(suffix).read_bytes())
    tables = (
        root / "covariates.parquet",
        fixture.phenotype_data("qt", 3),
        fixture.phenotype_data("bt", 3),
    )
    for path in tables:
        for column in pq.read_table(path).columns:
            values = column.combine_chunks()
            digest.update(str(values.type).encode())
            digest.update(repr(values.to_pylist()).encode())
    return digest.hexdigest()


def test_default_fields_keep_the_cache_key_and_the_generated_contents(
    tmp_path: Path,
) -> None:
    # Both pinned from the generator before the missingness fields existed.
    assert cache_key(TINY, "sha-a") == "43f6f14d02f148d5"
    assert _contents_sha256(TINY, tmp_path / "a") == (
        "246d2cb2e9f78c5a1332f6b3d6624c75e6399f12e18a8b4af577d932af555bc1"
    )
    for field in ("genotype_missing_rate", "random_missing_fraction"):
        assert cache_key(replace(TINY, **{field: 0.1}), "sha-a") != cache_key(
            TINY, "sha-a"
        )


def test_a_mixed_file_holds_the_qt_and_bt_columns_of_the_same_indices(
    tmp_path: Path,
) -> None:
    write_inputs(TINY, tmp_path)
    fixture = Fixture(tmp_path, TINY)
    mixed = pq.read_table(fixture.phenotype_data("mixed", 4))
    assert mixed.column_names == [
        "person_id",
        *phenotype_ids("qt", 2),
        *phenotype_ids("bt", 2),
    ]
    for trait in ("qt", "bt"):
        single = pq.read_table(fixture.phenotype_data(trait, 3))
        for name in phenotype_ids(trait, 2):
            assert mixed.column(name).equals(single.column(name))


def test_a_mixed_file_holds_as_many_binary_as_quantitative_traits() -> None:
    with pytest.raises(ValueError, match="binary"):
        phenotype_ids("mixed", 3)


def test_random_missing_draws_that_fraction_per_trait_independently_and_repeatably(
    tmp_path: Path,
) -> None:
    spec = replace(TINY, n_samples=1_000, random_missing_fraction=0.3)
    absent = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        write_inputs(spec, root)
        qt = pq.read_table(Fixture(root, spec).phenotype_data("qt", 2))
        absent.append([qt.column(i + 1).is_null().to_numpy() for i in range(2)])
        bt = pq.read_table(Fixture(root, spec).phenotype_data("bt", 2))
        assert bt.column(1).null_count == 0
    assert np.array_equal(absent[0], absent[1])
    first, second = absent[0]
    assert first.sum() == second.sum() == 300
    # Independent draws overlap on about 0.3 * 0.3 of the samples.
    assert abs((first & second).mean() - 0.09) < 0.03


def test_trait_missing_blocks_are_disjoint_and_heavy_traits_half_missing(
    tmp_path: Path,
) -> None:
    spec = replace(
        TINY, n_samples=200, trait_missing_fraction=0.1, heavy_missing_traits=1
    )
    write_inputs(spec, tmp_path)
    fixture = Fixture(tmp_path, spec)
    qt = pq.read_table(fixture.phenotype_data("qt", 3))
    absent = [qt.column(f"qt_{i:04d}").is_null().to_numpy() for i in range(3)]
    assert [int(a.sum()) for a in absent] == [100, 20, 20]
    assert not (absent[1] & absent[2]).any()
    bt = pq.read_table(fixture.phenotype_data("bt", 3))
    assert all(bt.column(i + 1).null_count == 0 for i in range(3))


@pytest.mark.parametrize("field", ["trait_missing_fraction", "random_missing_fraction"])
def test_enabling_missingness_leaves_the_present_values_unchanged(
    tmp_path: Path, field: str
) -> None:
    present = []
    for name, variant in (
        ("a", replace(TINY, n_samples=200)),
        ("b", replace(TINY, n_samples=200, **{field: 0.1})),
    ):
        root = tmp_path / name
        root.mkdir()
        write_inputs(variant, root)
        table = pq.read_table(Fixture(root, variant).phenotype_data("qt", 2))
        present.append(table.column("qt_0001").to_numpy(zero_copy_only=False))
    mask = ~np.isnan(present[1])
    assert 0 < mask.sum() < 200
    assert np.array_equal(present[0][mask], present[1][mask])


def test_genotype_missing_rate_writes_that_fraction_of_calls_as_missing(
    tmp_path: Path,
) -> None:
    spec = replace(TINY, n_samples=400, genotype_missing_rate=0.1)
    write_plink(spec, tmp_path / "cohort")
    counts = _unpack_bed(tmp_path / "cohort.bed", spec.n_samples)
    assert counts.shape == (16, 400)
    assert abs((counts == -1).mean() - 0.1) < 0.02


def test_rare_variants_are_the_requested_fraction_and_clear_the_mac_filter(
    tmp_path: Path,
) -> None:
    # The tool's effective MAC filter is 2 (GWAS_MIN_EFFECTIVE_MAC_FILTER); the
    # arms run at 50,000 samples.
    spec = FixtureSpec(
        n_samples=50_000,
        n_chromosomes=2,
        variants_per_chromosome=20,
        rare_variant_fraction=0.25,
    )
    write_plink(spec, tmp_path / "cohort")
    counts = _unpack_bed(tmp_path / "cohort.bed", spec.n_samples)
    alt_alleles = counts.sum(axis=1)
    rare = alt_alleles < 0.02 * 2 * spec.n_samples
    assert rare.sum() == 10
    assert alt_alleles[rare].min() > 2
