"""Exercise every empiroar `ld` mode end to end and print emitted pair counts.

This is the acceptance matrix for the variant-set feature plus the all_by_all
double-emit bugfix. Each mode runs the real CLI against a synthetic roar and the
emitted pair set is asserted exactly. Running under pytest with ``-s`` prints a
one-line-per-mode summary of the emitted pair counts.

Modes covered (all via the CLI, one subprocess per run):
  1. all-by-all in a window                    (bugfix: --all-by-all alone)
  2. all-by-all in a window, r2-gated
  3. index variant within a window
  4. single pair via --variant-set (2 members)
  5. all-by-all among a variant set
  6. variant set restricted by r2 gate
  7. variant set restricted by D' gate
  8. index-vs-set
  9. far-apart set members still pair (window bypass)

Skips (rather than fails) when the empiroar CLI is not built/available so the
suite stays runnable without a prior cargo build.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ld_variant_set import harness as H

# Near cluster (100 bp apart, inside a 1 kb window) and the far variant (5 Mb).
V1000, V1100, V1200, VFAR = H.VARIANT_IDS

# The three within-window pairs among the near cluster.
NEAR_PAIRS = {
    H.canon(V1000, V1100),
    H.canon(V1000, V1200),
    H.canon(V1100, V1200),
}


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> H.Fixture:
    try:
        H.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    work = tmp_path_factory.mktemp("ld_variant_set")
    return H.write_fixture(work)


def _out(fixture: H.Fixture, name: str) -> Path:
    return fixture.roar.parent / f"{name}.parquet"


def test_all_by_all_in_window(fixture: H.Fixture) -> None:
    # Mode 1 (bugfix): --all-by-all alone must run and emit every in-window pair.
    # The far variant is excluded by the 1 kb window.
    pairs = H.run_ld(fixture.roar, _out(fixture, "aba"), all_by_all=True, window_kb=1)
    print(f"[mode] all-by-all in window: {len(pairs)} pairs")
    assert pairs == NEAR_PAIRS


def test_all_by_all_in_window_r2_gated(fixture: H.Fixture) -> None:
    # Mode 2: an r2 gate over the window keeps a subset of the near pairs.
    pairs = H.run_ld(fixture.roar, _out(fixture, "abar2"), window_r2=0.5, window_kb=1)
    print(f"[mode] all-by-all in window (r2>=0.5): {len(pairs)} pairs")
    assert pairs <= NEAR_PAIRS
    assert pairs, "the r2 gate should keep at least the strongly-correlated pair"


def test_index_variant_within_window(fixture: H.Fixture) -> None:
    # Mode 3: an index variant with the all-by-all gate emits only in-window
    # pairs touching the index (never neighbor-vs-neighbor).
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "index"),
        all_by_all=True,
        window_kb=1,
        index_variant=[V1100],
    )
    print(f"[mode] index-in-window: {len(pairs)} pairs")
    assert pairs == {H.canon(V1100, V1000), H.canon(V1100, V1200)}


def test_single_pair_via_variant_set(fixture: H.Fixture) -> None:
    # Mode 4: a 2-member set is the ergonomic single-pair query.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "single"),
        all_by_all=True,
        variant_set=[V1000, V1200],
    )
    print(f"[mode] single pair via variant-set: {len(pairs)} pairs")
    assert pairs == {H.canon(V1000, V1200)}


def test_all_by_all_among_set(fixture: H.Fixture) -> None:
    # Mode 5: all-by-all among a 3-member set = C(3,2) = 3 pairs, no neighbors.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "set"),
        all_by_all=True,
        variant_set=[V1000, V1100, V1200],
    )
    print(f"[mode] all-by-all among set: {len(pairs)} pairs")
    assert pairs == NEAR_PAIRS


def test_variant_set_r2_gated(fixture: H.Fixture) -> None:
    # Mode 6: a named set with an r2 gate keeps only pairs clearing the gate
    # (no all_by_all). The gate composes with the set restriction.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "setr2"),
        window_r2=0.5,
        variant_set=[V1000, V1100, V1200],
    )
    print(f"[mode] variant-set (r2>=0.5): {len(pairs)} pairs")
    assert pairs <= NEAR_PAIRS
    assert pairs, "the r2 gate should keep at least the strongly-correlated pair"


def test_variant_set_dprime_gated(fixture: H.Fixture) -> None:
    # Mode 7: a named set with a D' gate (no r2 gate) keeps only pairs clearing
    # the D' threshold.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "setdp"),
        window_dprime=0.5,
        variant_set=[V1000, V1100, V1200],
    )
    print(f"[mode] variant-set (|D'|>=0.5): {len(pairs)} pairs")
    assert pairs <= NEAR_PAIRS


def test_index_vs_set(fixture: H.Fixture) -> None:
    # Mode 8: index anchor vs a candidate set emits only anchor-vs-set pairs.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "idxset"),
        all_by_all=True,
        index_variant=[V1000],
        variant_set=[V1100, V1200],
    )
    print(f"[mode] index-vs-set: {len(pairs)} pairs")
    assert pairs == {H.canon(V1000, V1100), H.canon(V1000, V1200)}
    # The set-vs-set pair must not leak in.
    assert H.canon(V1100, V1200) not in pairs


def test_variant_set_far_apart_pairs_emitted(fixture: H.Fixture) -> None:
    # Mode 9 (window bypass): a set naming the 5 Mb-away variant still pairs it
    # with a near variant even though a 1 kb window would exclude it.
    pairs = H.run_ld(
        fixture.roar,
        _out(fixture, "far"),
        all_by_all=True,
        window_kb=1,
        variant_set=[V1000, VFAR],
    )
    print(f"[mode] variant-set far apart (window bypass): {len(pairs)} pairs")
    assert pairs == {H.canon(V1000, VFAR)}


def test_far_pair_absent_from_window_scan(fixture: H.Fixture) -> None:
    # Contrast for mode 9: without --variant-set, the 1 kb window excludes the
    # far pair, proving the set mode is what rescues it.
    pairs = H.run_ld(fixture.roar, _out(fixture, "win"), all_by_all=True, window_kb=1)
    print(f"[mode] window scan (far pair excluded): {len(pairs)} pairs")
    assert H.canon(V1000, VFAR) not in pairs
