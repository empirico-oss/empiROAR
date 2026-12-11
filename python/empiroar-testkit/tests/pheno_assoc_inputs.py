"""Minimal pheno-assoc input fixture (predictor/response/covariate parquet).

pheno-assoc consumes wide-format phenotype parquet directly (no convert/roar
step), so the fixture is three small parquet directories sharing a sample-id
column, with a planted linear signal so the run produces finite estimate rows.
"""

from __future__ import annotations

import math
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq

from empiroar.core import PhenoAssocConfig

_N = 80


def _sample_ids() -> list[str]:
    return [f"s{i}" for i in range(_N)]


def write_predictors(path: pathlib.Path) -> pathlib.Path:
    signal = [i / 10.0 for i in range(_N)]
    noisy = [math.sin(i) for i in range(_N)]
    table = pa.table(
        {
            "person_id": _sample_ids(),
            "prot_signal": signal,
            "prot_noise": noisy,
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "predictors.parquet"
    pq.write_table(table, out)
    return out


def write_responses(path: pathlib.Path) -> pathlib.Path:
    # qt = 1 + 2*signal + 0.5*age + small deterministic noise.
    qt = [
        1.0 + 2.0 * (i / 10.0) + 0.5 * float(i % 10) + 0.01 * float((i * 7) % 13 - 6)
        for i in range(_N)
    ]
    table = pa.table(
        {
            "person_id": _sample_ids(),
            "qt_response": qt,
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "responses.parquet"
    pq.write_table(table, out)
    return out


def write_covariates(path: pathlib.Path) -> pathlib.Path:
    age = [float(i % 10) for i in range(_N)]
    table = pa.table(
        {
            "person_id": _sample_ids(),
            "age": age,
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "covariates.parquet"
    pq.write_table(table, out)
    return out


def build_minimal_pheno_assoc_config(root: pathlib.Path) -> PhenoAssocConfig:
    predictor_dir = root / "predictors"
    response_dir = root / "responses"
    covariate_dir = root / "covariates"

    write_predictors(predictor_dir)
    write_responses(response_dir)
    write_covariates(covariate_dir)

    return PhenoAssocConfig(
        str(predictor_dir),
        str(response_dir),
        str(root / "pwas_out"),
        covariate_data=str(covariate_dir),
        covariates=["age"],
        sample_id_column="person_id",
        block_size=2,
        min_samples=10,
        normalize_predictors=False,
        normalize_responses=False,
        threads=1,
        write_mode="overwrite",
    )
