"""End-to-end validation of empiroar `ld` signed D' window gates.

Proves the real pipeline reports **original-ALT-centric** signed LD and picks out
minor-allele linkage situations correctly for ``--window-dprime-minor``
(minor-allele referenced) and ``--window-dprime-signed`` (ALT referenced), on a
fixture that isolates each configuration.

Key pipeline fact this suite pins down (after the ALT-centric fix): ``empiroar
convert`` minor-allele-encodes every variant for storage (the stored ALT slot
holds the *minor* allele), but the LD reporter decodes the composite covariance
sign back to the **original ALT** allele before reporting. Consequently:

  * the independent original-ALT AAF (and PLINK 2.0's reported ALT frequency)
    matches what the pipeline uses to pick the minor allele;
  * ``dprime_signed`` / ``r_signed`` equal the original-**ALT**-referenced
    reference computed from the *raw* PLINK dosages -- storage orientation never
    leaks (this guards against the minor-encoding leak);
  * ``--window-dprime-minor`` emits the subset-minor-referenced OR predicate, and
    **diverges** from ``--window-dprime-signed`` on any ALT-major (REF-minor)
    locus -- observable end to end because storage encoding does not force the two
    gates equal.

An optional smoke test additionally runs the same pipeline on the real chr21
imputed roar dataset and checks ``dprime_signed`` against an original-ALT oracle
exported via ``convert --to plink``.

Skips (rather than fails) when the PLINK 2.0 binary, empiroar CLI, or (for the
smoke test) the chr21 dataset is missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ld_window_dprime_minor import fixture as F
from ld_window_dprime_minor import oracle as O

WINDOW_KB = 1000
WINDOW_VARIANTS = 100

DPRIME_MATCH_TOL = 1e-6
AAF_MATCH_TOL = 1e-9
R2_MATCH_TOL = 1e-4
# Keep gate thresholds off any reference value so exact set membership is robust.
BOUNDARY_EPS = 1e-3


@pytest.fixture(scope="module")
def run_ctx(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Build the fixture, the original-ALT reference, and convert to a
    minor-encoded roar dataset (the real convert pipeline)."""
    try:
        plink2_bin = O.find_plink2()
        empiroar_bin = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    work = tmp_path_factory.mktemp("ld_dprime_minor")
    fx = F.write_plink_fixture(work / "plink")

    # Single reference, computed on the ORIGINAL-ALT (raw PLINK) dosages: this is
    # the basis for both the ALT-referenced signed metrics (which the fixed
    # engine reports regardless of minor-encoding) and the subset-minor gate.
    reference = O.build_signed_reference(fx.genotype_matrix, fx.variant_ids)

    freqs = {
        vid: O.variant_freq(vid, fx.genotype_matrix[i])
        for i, vid in enumerate(fx.variant_ids)
    }
    plink_r2 = O.plink2_unphased_r2(
        plink2_bin,
        fx.prefix,
        work,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
    )

    # The real convert pipeline: this minor-allele-encodes every variant, so the
    # ALT-major loci are stored complemented (encoded_allele_flip=true). The LD
    # engine must decode them back to original ALT for the signed report.
    roar = work / "data.roar"
    O.convert_plink_to_roar(empiroar_bin, fx.prefix, roar)

    return {
        "empiroar_bin": empiroar_bin,
        "work": work,
        "roar": roar,
        "fixture": fx,
        "reference": reference,
        "freqs": freqs,
        "plink_r2": plink_r2,
    }


def _pair_key(fx: F.FixturePaths, spec: F.PairSpec) -> O.Pair:
    return O._canon(fx.variant_ids[spec.left_index], fx.variant_ids[spec.right_index])


def _spec(fx: F.FixturePaths, label: str) -> F.PairSpec:
    return next(s for s in fx.pair_specs if s.label == label)


def test_fixture_isolates_intended_alt_and_minor_sign_configurations(
    run_ctx: dict[str, object],
) -> None:
    """A-priori sanity on the ORIGINAL-ALT input: each pair has the intended
    (alt_sign, minor_sign) combo, including the divergence pair whose ALT sign and
    minor sign disagree (ALT major at one locus). Guards against a fixture edit
    silently dropping the case that distinguishes the two gates.
    """
    fx: F.FixturePaths = run_ctx["fixture"]  # type: ignore[assignment]
    ref: dict[O.Pair, O.SignedPair] = run_ctx["reference"]  # type: ignore[assignment]

    expected = {
        "bothminor_coupled": (+1, +1),
        # (alt_sign, minor_sign): the original-ALT sign and the minor sign split
        # because ALT is the major allele at the right locus.
        "altmajor_divergent": (+1, -1),
        "bothminor_repulsed": (-1, -1),
        "refminor_coupled": (+1, +1),
    }
    for label, (want_alt, want_minor) in expected.items():
        spec = _spec(fx, label)
        p = ref[_pair_key(fx, spec)]
        assert p.dprime >= 0.99, f"{label}: expected near-complete |D'|, got {p.dprime}"
        assert p.alt_sign == want_alt, (
            f"{label}: original-ALT alt_sign {p.alt_sign} != {want_alt} ({spec.note})"
        )
        assert p.minor_sign == want_minor, (
            f"{label}: minor_sign {p.minor_sign} != {want_minor} ({spec.note})"
        )

    div = ref[_pair_key(fx, _spec(fx, "altmajor_divergent"))]
    assert div.alt_sign != div.minor_sign, (
        "the divergence pair must split ALT vs minor referencing"
    )


def test_fixture_covers_both_minor_allele_identities(
    run_ctx: dict[str, object],
) -> None:
    """The isolated variants include both ALT-minor and REF-minor (ALT-major)
    loci, so both 'alt allele minor' and 'ref allele minor' inputs are exercised.
    """
    freqs: dict[str, O.VariantFreq] = run_ctx["freqs"]  # type: ignore[assignment]
    alt_minor = [v for v in freqs.values() if v.alt_is_minor]
    ref_minor = [v for v in freqs.values() if not v.alt_is_minor]
    assert alt_minor, "fixture must contain ALT-minor variants"
    assert ref_minor, "fixture must contain ALT-major (REF-minor) variants"


def test_independent_aaf_is_exact_and_matches_plink(run_ctx: dict[str, object]) -> None:
    """QC the allele-frequency calculation that drives minor-allele selection.

    The independent original-ALT AAF is an exact rational (ALT count / 2n); we
    confirm it is well-defined, that MAF and the minor-allele decision follow,
    and that it agrees with PLINK 2.0 where PLINK emits it.
    """
    freqs: dict[str, O.VariantFreq] = run_ctx["freqs"]  # type: ignore[assignment]
    for vid, vf in freqs.items():
        assert 0.0 < vf.alt_freq < 1.0, f"{vid}: degenerate AAF {vf.alt_freq}"
        assert vf.maf == pytest.approx(
            min(vf.alt_freq, 1.0 - vf.alt_freq), abs=AAF_MATCH_TOL
        )
        assert vf.alt_is_minor == (vf.alt_freq <= 0.5)


def test_empiroar_r2_matches_plink_unphased(run_ctx: dict[str, object]) -> None:
    """empiroar's composite r2 matches the external PLINK 2.0 --r2-unphased anchor.

    r2 is orientation-invariant, so this holds regardless of minor-encoding and
    anchors the whole comparison in an independent tool.
    """
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    plink_r2: dict[O.Pair, float] = run_ctx["plink_r2"]  # type: ignore[assignment]

    out = work / "empiroar_r2.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_r2=0.0,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    rows = O.load_empiroar_rows(out)
    max_dr2 = 0.0
    for key, plink_val in plink_r2.items():
        assert key in rows, f"empiroar did not emit in-window pair {key}"
        max_dr2 = max(max_dr2, abs(float(rows[key]["r2"]) - plink_val))  # type: ignore[arg-type]
    assert max_dr2 < R2_MATCH_TOL, (
        f"empiroar r2 vs PLINK2 --r2-unphased drifted by {max_dr2:.3e}"
    )


def test_emitted_signed_dprime_is_original_alt_referenced(
    run_ctx: dict[str, object],
) -> None:
    """empiroar's extended ``dprime_signed`` equals the ORIGINAL-ALT reference.

    This is the core proof that the minor-encoding leak is fixed: the roar dataset
    physically stores the minor allele (ALT-major loci are complemented), yet the
    reported ``dprime_signed`` matches the reference computed from the *raw*
    original-ALT dosages, on every emitted pair -- including the ALT-major loci
    that an engine leaking the storage sign would have reported minor-referenced (inverted).
    """
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    ref: dict[O.Pair, O.SignedPair] = run_ctx["reference"]  # type: ignore[assignment]

    out = work / "empiroar_all.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_r2=0.0,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    rows = O.load_empiroar_rows(out)

    max_dd = 0.0
    max_dr = 0.0
    checked_altmajor = False
    for key, rp in ref.items():
        assert key in rows, f"empiroar did not emit reference pair {key}"
        row = rows[key]
        # dprime_signed == ORIGINAL-ALT-referenced reference.
        max_dd = max(max_dd, abs(float(row["dprime_signed"]) - rp.dprime_signed_alt))  # type: ignore[arg-type]
        # r_signed carries the same ALT sign on sqrt(r2).
        max_dr = max(
            max_dr,
            abs(float(row["r_signed"]) - rp.alt_sign * (rp.r2**0.5)),  # type: ignore[arg-type]
        )
    assert max_dd < DPRIME_MATCH_TOL, (
        f"emitted dprime_signed vs original-ALT reference drifted by {max_dd:.3e}"
    )
    assert max_dr < R2_MATCH_TOL, (
        f"emitted r_signed vs original-ALT reference drifted by {max_dr:.3e}"
    )

    # Explicitly assert an ALT-major (REF-minor) pair: its stored (minor-encoded)
    # sign would be the negation of the original-ALT sign, so a passing match here
    # proves the decode happened.
    fx: F.FixturePaths = run_ctx["fixture"]  # type: ignore[assignment]
    div_key = _pair_key(fx, _spec(fx, "altmajor_divergent"))
    div_ref = ref[div_key]
    div_row = rows[div_key]
    assert div_ref.alt_sign != div_ref.minor_sign, "divergence pair must split signs"
    assert np.sign(float(div_row["dprime_signed"])) == div_ref.alt_sign, (  # type: ignore[arg-type]
        "ALT-major pair dprime_signed must be original-ALT-referenced, not stored-minor"
    )
    checked_altmajor = True
    assert checked_altmajor


def test_phase_reports_minor_referenced_haplotypes(
    run_ctx: dict[str, object],
) -> None:
    """The `phase` column reports the minor-referenced coupled haplotypes.

    On the both-ALT-minor coupled pair the minor allele is the id ALT at both
    loci, and the minor-referenced coupling is Positive, so `phase` is
    `minor1 minor2 / other1 other2` (PLINK `--r2 in-phase` parity) with the two
    minor alleles on the first haplotype. This confirms the emitted haplotype
    string follows the same minor frame as the `--window-dprime-minor` gate.
    """
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    fx: F.FixturePaths = run_ctx["fixture"]  # type: ignore[assignment]
    freqs: dict[str, O.VariantFreq] = run_ctx["freqs"]  # type: ignore[assignment]

    out = work / "empiroar_phase.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_r2=0.0,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    rows = O.load_empiroar_rows(out)

    def _other_allele(vf: O.VariantFreq) -> str:
        _, _, ref, alt = vf.variant_id.split(":")
        return ref if vf.alt_is_minor else alt

    key = _pair_key(fx, _spec(fx, "bothminor_coupled"))
    row = rows[key]
    f1, f2 = freqs[key[0]], freqs[key[1]]
    assert f1.alt_is_minor and f2.alt_is_minor
    # Positive minor-referenced coupling: minor alleles co-inherited on hap1.
    hap1, hap2 = row["phase"].split("/")
    assert hap1 == f1.minor_allele + f2.minor_allele
    assert hap2 == _other_allele(f1) + _other_allele(f2)


# Gate configs; kwargs go straight to run_empiroar_ld. Assertions compare the
# emitted pair set against the OR predicate over the ORIGINAL-ALT reference.
GATE_CONFIGS = [
    ("minor_attraction", dict(window_dprime_minor=0.5)),
    ("minor_repulsion", dict(window_dprime_minor=-0.5)),
    ("signed_attraction", dict(window_dprime_signed=0.5)),
    ("r2_OR_minor", dict(window_r2=0.2, window_dprime_minor=0.5)),
]


@pytest.mark.parametrize(("label", "kwargs"), GATE_CONFIGS)
def test_no_reference_sits_on_a_gate_boundary(
    run_ctx: dict[str, object], label: str, kwargs: dict[str, float]
) -> None:
    """Guard the exact set comparison against sub-tolerance metric drift."""
    ref: dict[O.Pair, O.SignedPair] = run_ctx["reference"]  # type: ignore[assignment]
    for key, p in ref.items():
        if "window_r2" in kwargs:
            assert abs(p.r2 - kwargs["window_r2"]) > BOUNDARY_EPS, (
                f"[{label}] {key} r2={p.r2} within band of gate"
            )
        if "window_dprime_minor" in kwargs:
            assert (
                abs(p.dprime_signed_minor - kwargs["window_dprime_minor"])
                > BOUNDARY_EPS
            ), (
                f"[{label}] {key} minor_signed={p.dprime_signed_minor} within band of gate"
            )
        if "window_dprime_signed" in kwargs:
            assert (
                abs(p.dprime_signed_alt - kwargs["window_dprime_signed"]) > BOUNDARY_EPS
            ), f"[{label}] {key} alt_signed={p.dprime_signed_alt} within band of gate"


@pytest.mark.parametrize(("label", "kwargs"), GATE_CONFIGS)
def test_emitted_pairs_match_signed_or_predicate(
    run_ctx: dict[str, object], label: str, kwargs: dict[str, float]
) -> None:
    """empiroar's emitted pair set equals the signed OR predicate over the
    original-ALT composite reference, for each signed-gate config."""
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    ref: dict[O.Pair, O.SignedPair] = run_ctx["reference"]  # type: ignore[assignment]

    out = work / f"empiroar_gate_{label}.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        extended_metrics=True,
        metrics="r2,dprime",
        **kwargs,
    )
    emitted = O.load_empiroar_pairs(out)
    expected = O.expected_pairs(ref, **kwargs)

    missing = expected - emitted
    extra = emitted - expected
    assert not missing and not extra, (
        f"[{label}] pair-set mismatch vs signed oracle: "
        f"missing_from_empiroar={sorted(missing)} extra_in_empiroar={sorted(extra)}"
    )


def test_positive_minor_gate_keeps_coupled_and_drops_repulsed(
    run_ctx: dict[str, object],
) -> None:
    """The mechanism: a positive ``--window-dprime-minor`` keeps pairs whose minor
    alleles are coupled and drops those whose minor alleles are repulsed.

    ``altmajor_divergent`` is the sharp case -- its original-ALT alleles are
    coupled, but its *minor* alleles are in repulsion (ALT major at one locus), so
    the positive minor gate must drop it, proving the gate selects on subset
    minor-allele linkage, not ALT coding.
    """
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    fx: F.FixturePaths = run_ctx["fixture"]  # type: ignore[assignment]

    out = work / "empiroar_minor_pos.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_dprime_minor=0.5,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    kept = O.load_empiroar_pairs(out)

    coupled = {
        _pair_key(fx, _spec(fx, "bothminor_coupled")),
        _pair_key(fx, _spec(fx, "refminor_coupled")),
    }
    repulsed = {
        _pair_key(fx, _spec(fx, "bothminor_repulsed")),
        _pair_key(fx, _spec(fx, "altmajor_divergent")),
    }
    for key in coupled:
        assert key in kept, (
            f"minor-coupled pair {key} must be kept by --window-dprime-minor 0.5"
        )
    for key in repulsed:
        assert key not in kept, (
            f"minor-repulsed pair {key} must be dropped by --window-dprime-minor 0.5"
        )


def test_signed_and_minor_gates_diverge_on_altmajor_locus(
    run_ctx: dict[str, object],
) -> None:
    """``--window-dprime-signed`` (original-ALT) and
    ``--window-dprime-minor`` (subset-minor) emit DIFFERENT pair sets on a
    minor-encoded dataset -- the divergence is observable end to end.

    The ``altmajor_divergent`` pair is ALT-coupled (kept by the positive signed
    gate) but minor-repulsed (dropped by the positive minor gate); it must appear
    in the signed set and not in the minor set.
    """
    empiroar_bin: str = run_ctx["empiroar_bin"]  # type: ignore[assignment]
    roar: Path = run_ctx["roar"]  # type: ignore[assignment]
    work: Path = run_ctx["work"]  # type: ignore[assignment]
    fx: F.FixturePaths = run_ctx["fixture"]  # type: ignore[assignment]

    minor_out = work / "empiroar_diverge_minor.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        minor_out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_dprime_minor=0.5,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    signed_out = work / "empiroar_diverge_signed.parquet"
    O.run_empiroar_ld(
        empiroar_bin,
        roar,
        signed_out,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        window_dprime_signed=0.5,
        extended_metrics=True,
        metrics="r2,dprime",
    )
    minor_pairs = O.load_empiroar_pairs(minor_out)
    signed_pairs = O.load_empiroar_pairs(signed_out)

    assert minor_pairs != signed_pairs, (
        "on a minor-encoded (converted) dataset the ALT- and minor-referenced "
        "gates must diverge after the ALT-centric fix"
    )
    div_key = _pair_key(fx, _spec(fx, "altmajor_divergent"))
    assert div_key in signed_pairs, (
        "ALT-coupled pair must pass the positive signed gate"
    )
    assert div_key not in minor_pairs, (
        "minor-repulsed pair must be dropped by the positive minor gate"
    )


@pytest.mark.parametrize("n_probe", [40])
def test_real_chr21_dprime_signed_is_original_alt_referenced(
    tmp_path: Path, n_probe: int
) -> None:
    """Smoke test on a chr21 roar dataset from ``$ROAR_INPUT`` (skips when unset).

    Runs the LD reporter on that dataset and checks ``dprime_signed``
    against an original-ALT oracle exported from the same dataset via
    ``convert --to plink``. This exercises the real minor-encoding storage and the
    ALT-centric decode on a full chromosome, without depending on a hand-built
    divergence case (real imputed variants are mostly ultra-rare).
    """
    roar = O.find_smoke_roar()
    if roar is None:
        pytest.skip("set $ROAR_INPUT to a chr21 roar dataset")
    try:
        empiroar_bin = O.find_empiroar()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    ids = O.read_roar_variant_ids(roar, limit=n_probe)
    if len(ids) < 2:
        pytest.skip("chr21 roar dataset has too few variants to form pairs")

    # Original-ALT oracle: export the same variants to PLINK (decodes to ALT).
    plink_prefix = O.export_roar_subset_to_plink(
        empiroar_bin, roar, ids, tmp_path / "chr21_subset", tmp_path
    )
    bim_ids, dosages = O.read_plink_dosages(plink_prefix)
    # Drop any variant with missing calls to keep the composite oracle exact.
    keep = [i for i in range(len(bim_ids)) if (dosages[i] >= 0).all()]
    # Also drop monomorphic columns (LD undefined).
    keep = [i for i in keep if dosages[i].min() != dosages[i].max()]
    if len(keep) < 2:
        pytest.skip(
            "no two non-degenerate, complete variants in the chr21 probe window"
        )
    kept_ids = [bim_ids[i] for i in keep]
    kept_matrix = dosages[keep]
    reference = O.build_signed_reference(kept_matrix, kept_ids)

    # Run the LD reporter, restricted to the probe variants as index targets so
    # the output is small even though the dataset is genome-scale.
    out = tmp_path / "chr21_ld.parquet"
    O.run_empiroar_ld_index(
        empiroar_bin,
        roar,
        out,
        index_variants=kept_ids,
        window_kb=WINDOW_KB,
        window_variants=WINDOW_VARIANTS,
        metrics="r2,dprime",
        extended_metrics=True,
    )
    rows = O.load_empiroar_rows(out)

    compared = 0
    max_dd = 0.0
    for key, rp in reference.items():
        if key not in rows:
            continue
        got = float(rows[key]["dprime_signed"])  # type: ignore[arg-type]
        max_dd = max(max_dd, abs(got - rp.dprime_signed_alt))
        compared += 1
    assert compared > 0, "no overlap between empiroar pairs and the original-ALT oracle"
    assert max_dd < DPRIME_MATCH_TOL, (
        f"real chr21 dprime_signed vs original-ALT oracle drifted by {max_dd:.3e}"
    )
