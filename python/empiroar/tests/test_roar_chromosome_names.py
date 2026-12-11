"""ROAR chromosome handling defers to the Rust alias table and ordering."""

from __future__ import annotations

import pytest

import empiroar.core._empiroar as _ext
from empiroar.results.accessors import roar

ALIASES = [
    *(str(n) for n in range(1, 23)),
    "X",
    "Y",
    "M",
    "MT",
    "XY",
    "23",
    "24",
    "25",
    "26",
]
SPELLINGS = [spelling for alias in ALIASES for spelling in (alias, f"chr{alias}")]
CANONICAL_ORDER = [*(f"chr{n}" for n in range(1, 23)), "chrX", "chrY", "chrM"]


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_wrapper_agrees_with_rust_canonical(spelling: str) -> None:
    expected = _ext.canonical_chromosome(spelling)
    assert expected is not None
    assert roar._canonical_chrom(spelling) == expected


@pytest.mark.parametrize(
    ("spelling", "expected"),
    [("01", "chr1"), ("chr01", "chr1"), (" 1 ", "chr1"), ("chr09", "chr9")],
)
def test_wrapper_keeps_lenient_spellings_rust_rejects(
    spelling: str, expected: str
) -> None:
    assert _ext.canonical_chromosome(spelling) is None
    assert roar._canonical_chrom(spelling) == expected


@pytest.mark.parametrize("spelling", ["0", "00", "", "chr", "27", "chrchr1", "foo"])
def test_wrapper_rejects_unknown_spellings(spelling: str) -> None:
    assert roar._canonical_chrom(spelling) is None


def test_wrapper_cache_is_bounded_and_consistent() -> None:
    roar._canonical_chrom.cache_clear()
    first = [roar._canonical_chrom(spelling) for spelling in SPELLINGS]
    assert [roar._canonical_chrom(spelling) for spelling in SPELLINGS] == first
    for n in range(1000):
        assert roar._canonical_chrom(f"scaffold{n}") is None
    info = roar._canonical_chrom.cache_info()
    assert info.maxsize is not None
    assert info.currsize <= info.maxsize


def test_sort_key_binding_orders_naturally_with_unknown_last() -> None:
    keys = [_ext.chromosome_sort_key(chrom) for chrom in CANONICAL_ORDER]
    assert keys == sorted(set(keys))
    assert _ext.chromosome_sort_key("chrUn") > keys[-1]


def test_discovered_paths_sort_canonically_with_legacy_names_last() -> None:
    names = [
        "chrUn",
        "chr23",
        "chrM",
        "chr10",
        "chrY",
        "chr2",
        "chrX",
        "chr1",
        "01",
        "chr22",
    ]
    ordered = sorted(
        (f"chrom={name}/part-0.parquet" for name in names),
        key=roar._discovered_path_key,
    )
    chroms = [path.partition("/")[0][6:] for path in ordered]
    # The Rust key ranks "chr23" as X (23); ties break by name, and names Rust
    # does not recognise ("01", "chrUn") sort last, by name.
    assert chroms == [
        "chr1",
        "chr2",
        "chr10",
        "chr22",
        "chr23",
        "chrX",
        "chrY",
        "chrM",
        "01",
        "chrUn",
    ]


def test_reject_noncanonical_only_flags_spellings_that_collapse_to_a_selection() -> (
    None
):
    selected = {"chr1": [roar.GenomicInterval("1")]}
    roar._reject_noncanonical("chr1", selected)
    roar._reject_noncanonical("chr2", selected)
    roar._reject_noncanonical("chrUn", selected)
    for legacy in ("1", "01", "chr01"):
        with pytest.raises(ValueError, match="non-canonical"):
            roar._reject_noncanonical(legacy, selected)
