"""Inter-chromosomal LD (ICLD) acceptance via the empiroar CLI.

``ld --inter-chrom`` emits only cross-chromosome pairs that clear the gate.
The intra-chromosomal chr1 pair must never be emitted, which is the property
that distinguishes ICLD from the window scan.

Skips (rather than fails) when the empiroar CLI is not built/available so the
suite stays runnable without a prior cargo build.
"""

from __future__ import annotations

import pytest

from ld_variant_set import harness as H

# chr1 carries A and B; chr2 carries Z. Every cross-chromosome pair is in
# perfect LD, while A-B is the lone intra-chromosomal pair.
A, B, Z = H.IC_VARIANT_IDS


@pytest.fixture(scope="module")
def ic_fixture(tmp_path_factory: pytest.TempPathFactory) -> H.InterChromFixture:
    try:
        H.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    work = tmp_path_factory.mktemp("ld_inter_chrom")
    return H.write_inter_chrom_fixture(work)


def test_inter_chrom_report_emits_only_cross_chrom_pairs(
    ic_fixture: H.InterChromFixture,
) -> None:
    out = ic_fixture.roar.parent / "icld_report.parquet"
    pairs = H.run_ld(ic_fixture.roar, out, window_r2=0.5, inter_chrom=True)
    print(f"[icld] report cross-chrom pairs: {len(pairs)} pairs")
    # Only the two cross-chromosome pairs (A-Z, B-Z); the intra-chrom A-B pair
    # is never emitted in inter-chrom mode.
    assert pairs == {H.canon(A, Z), H.canon(B, Z)}
    assert H.canon(A, B) not in pairs
    for v1, v2 in pairs:
        assert v1.split(":")[0] != v2.split(":")[0], (v1, v2)
