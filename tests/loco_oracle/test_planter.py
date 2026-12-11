"""Noiseless quantitative draw recovers the planted slope by OLS.

Does not import empiroar GWAS or WGR. Does not call ``execute_gwas_analysis``.
Does not require msprime, the simulation extension, PLINK, or REGENIE.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from constants import BLOCK_SIZE, COVARIATE_EFFECT, INTERCEPT, N_SAMPLES, PLANTED_BETA
from plant import hand_matrix, plant, quantitative_phenotype
import pytest
from roar_missingness import (
    RoarMissingnessError,
    _decode_blob,
    _dosages,
    apply_missing_mask,
    decoded_rows,
    dosage_sha256,
    publish_retained_missingness,
    write_retained_missingness,
)


def _ols_beta(
    dosages: tuple[int | None, ...], covariate: tuple[float, ...], y: tuple[float, ...]
) -> float:
    """Slope on ALT dosage in ``y ~ 1 + g + covariate``. Missing dosage is dropped."""
    rows = [
        (1.0, float(dosage), cov, value)
        for dosage, cov, value in zip(dosages, covariate, y, strict=True)
        if dosage is not None
    ]
    design = np.asarray([[row[0], row[1], row[2]] for row in rows], dtype=np.float64)
    response = np.asarray([row[3] for row in rows], dtype=np.float64)
    coefficients, *_rest = np.linalg.lstsq(design, response, rcond=None)
    return float(coefficients[1])


def test_noiseless_quantitative_draw_recovers_planted_slope() -> None:
    n = 40
    pattern = (0, 1, 2, 1, 0, 2, None, 1)
    dosages = tuple(pattern[index % len(pattern)] for index in range(n))
    genotypes = hand_matrix(n_samples=n, dosages=dosages)
    cohort = plant(genotypes, noise_scale=0.0)

    assert cohort.noise == tuple(0.0 for _ in range(n))
    assert cohort.planted_beta == PLANTED_BETA
    assert cohort.block_size == BLOCK_SIZE
    assert cohort.block_size == 10

    recovered = _ols_beta(dosages, cohort.covariate, cohort.quantitative)
    assert abs(recovered - PLANTED_BETA) < 1e-8

    # The same OLS on the closed form, so a bug that zeros the covariate
    # column cannot hide inside the planter and the test together.
    phenotype, noise = quantitative_phenotype(
        dosages, cohort.covariate, noise_scale=0.0
    )
    assert noise == cohort.noise
    assert phenotype == cohort.quantitative
    direct = _ols_beta(dosages, cohort.covariate, phenotype)
    assert abs(direct - PLANTED_BETA) < 1e-8
    assert abs(cohort.intercept - INTERCEPT) < 1e-12
    assert abs(cohort.covariate_effect - COVARIATE_EFFECT) < 1e-12


_FIXTURE_ROAR = Path(__file__).resolve().parent / "fixtures" / "cohort.roar"
_MASKED_VARIANT = "chr1:14692:C:A"
_ADDED_MISSING = {0, 1, 2}


def _stored_bitmaps(blob: bytes) -> tuple[set[int], set[int], set[int]]:
    return _decode_blob(blob)


def _assert_disjoint(blob: bytes, variant_id: str) -> None:
    hets, encoded_homs, missings = _stored_bitmaps(blob)
    assert not (hets & encoded_homs), f"{variant_id} hets overlap encoded_homs"
    assert not (hets & missings), f"{variant_id} hets overlap missings"
    assert not (encoded_homs & missings), f"{variant_id} encoded_homs overlap missings"


def _genotype_blobs(dataset: Path) -> dict[str, bytes]:
    blobs: dict[str, bytes] = {}
    for part in dataset.rglob("*.parquet"):
        table = pq.ParquetFile(part).read()
        for variant_id, blob in zip(
            table.column("genetic_entity_id").to_pylist(),
            table.column("genotypes").to_pylist(),
            strict=True,
        ):
            blobs[str(variant_id)] = bytes(blob)
    return blobs


def test_flipped_mask_keeps_decoded_hom_alt_out_of_the_complement() -> None:
    n = 8
    # A flipped row stores hom-alt as the complement of the three bitmaps.
    # Sample 1 decodes as hom-alt. Masking it sets the missing bit, which is
    # what removes it from that complement. It must not also stay in hets.
    hets, alts, missing = apply_missing_mask(
        {0},
        set(),
        {1},
        flip=True,
        n_samples=n,
    )
    assert hets == {0}
    assert alts == set()
    assert missing == {1}
    assert not (hets & alts or hets & missing or alts & missing)
    dosages = _dosages(n, hets, alts, missing, flip=True)
    assert dosages[1] is None
    assert dosages[0] == 1
    assert dosages[2] == 2


def test_mask_removes_a_sample_already_stored_as_het() -> None:
    hets, alts, missing = apply_missing_mask(
        {2, 4},
        {6},
        {2},
        flip=False,
        n_samples=8,
    )
    assert hets == {4}
    assert alts == {6}
    assert missing == {2}


def test_writer_removes_masked_samples_from_carrier_bitmaps(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "cohort.roar"
    shutil.copytree(_FIXTURE_ROAR, dataset)
    before = _genotype_blobs(dataset)
    assert _MASKED_VARIANT in before

    before_hets, before_alts, before_missing = _stored_bitmaps(before[_MASKED_VARIANT])
    retained_missing = before_missing | _ADDED_MISSING
    write_retained_missingness(
        dataset, {_MASKED_VARIANT: retained_missing}, n_samples=N_SAMPLES
    )

    after = _genotype_blobs(dataset)
    assert set(after) == set(before)
    after_hets, after_alts, after_missing = _stored_bitmaps(after[_MASKED_VARIANT])
    assert after_missing == retained_missing
    assert after_hets == before_hets - retained_missing
    assert after_alts == before_alts - retained_missing
    _assert_disjoint(after[_MASKED_VARIANT], _MASKED_VARIANT)
    for variant_id, blob in before.items():
        if variant_id != _MASKED_VARIANT:
            assert after[variant_id] == blob

    rows = decoded_rows(dataset, N_SAMPLES)
    masked = next(row for row in rows if row["variant_id"] == _MASKED_VARIANT)
    dosages = masked["dosages"]
    assert isinstance(dosages, tuple)
    assert {index for index, dosage in enumerate(dosages) if dosage is None} == (
        retained_missing
    )
    unchanged = {
        str(row["variant_id"]): row["dosages"]
        for row in decoded_rows(_FIXTURE_ROAR, N_SAMPLES)
        if row["variant_id"] != _MASKED_VARIANT
    }
    written = {
        str(row["variant_id"]): row["dosages"]
        for row in rows
        if row["variant_id"] != _MASKED_VARIANT
    }
    assert written == unchanged
    assert dosage_sha256(rows) != dosage_sha256(decoded_rows(_FIXTURE_ROAR, N_SAMPLES))


def test_publish_installs_only_when_the_dosage_hash_matches(tmp_path: Path) -> None:
    dataset = tmp_path / "cohort.roar"
    shutil.copytree(_FIXTURE_ROAR, dataset)
    before = _genotype_blobs(dataset)
    _before_hets, _before_alts, before_missing = _stored_bitmaps(
        before[_MASKED_VARIANT]
    )
    retained = {_MASKED_VARIANT: before_missing | _ADDED_MISSING}
    staged = tmp_path / "staged"
    shutil.copytree(dataset, staged)
    write_retained_missingness(staged, retained, n_samples=N_SAMPLES)
    expected = dosage_sha256(decoded_rows(staged, N_SAMPLES))

    publish_retained_missingness(dataset, retained, expected, N_SAMPLES)

    rows = decoded_rows(dataset, N_SAMPLES)
    assert dosage_sha256(rows) == expected
    masked = next(row for row in rows if row["variant_id"] == _MASKED_VARIANT)
    dosages = masked["dosages"]
    assert isinstance(dosages, tuple)
    assert {index for index, dosage in enumerate(dosages) if dosage is None} == (
        before_missing | _ADDED_MISSING
    )
    after = _genotype_blobs(dataset)
    _assert_disjoint(after[_MASKED_VARIANT], _MASKED_VARIANT)
    published_hets, published_alts, published_missing = _stored_bitmaps(
        after[_MASKED_VARIANT]
    )
    original_hets, original_alts, original_missing = _stored_bitmaps(
        before[_MASKED_VARIANT]
    )
    assert published_missing == original_missing | _ADDED_MISSING
    assert published_hets == original_hets - published_missing
    assert published_alts == original_alts - published_missing

    rejected = tmp_path / "rejected"
    shutil.copytree(_FIXTURE_ROAR, rejected)
    rejected_before = _genotype_blobs(rejected)
    with pytest.raises(RoarMissingnessError):
        publish_retained_missingness(rejected, retained, "0" * 64, N_SAMPLES)
    assert _genotype_blobs(rejected) == rejected_before


def test_binary_draw_records_case_count_and_is_not_an_mle() -> None:
    n = 80
    dosages = tuple(index % 3 for index in range(n))
    cohort = plant(hand_matrix(n_samples=n, dosages=dosages), noise_scale=0.0)
    assert cohort.case_count == sum(cohort.binary)
    assert 0 < cohort.case_count < n
    fraction = cohort.case_count / n
    assert 0.05 < fraction < 0.35
    # The planted log-OR is the draw coefficient. The test does not fit a
    # logistic MLE and does not treat the coefficient as one.
    assert cohort.planted_log_or != 0.0
