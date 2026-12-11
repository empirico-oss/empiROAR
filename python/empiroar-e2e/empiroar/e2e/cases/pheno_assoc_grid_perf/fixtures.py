"""Synthetic predictor/response/covariate grid fixtures for pheno-assoc perf.

pheno-assoc consumes wide-format phenotype parquet directly (no convert/roar
step), so a case generates its own trio: ``n_predictors`` continuous predictors,
``n_responses`` responses (a mix of quantitative and binary so both the linear and
logistic paths fire), and a shared covariate matrix. A known subset of
(predictor, response) pairs carries a planted linear signal so a correctness
check can assert finite recovered betas, and one predictor carries missingness
that spans block boundaries so the complete-case cohort path is exercised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from upath import UPath

from empiroar.testkit.core.paths import PathLike, to_upath

# Every k-th response column is binary (logistic); the rest are quantitative
# (linear). k=3 keeps a ~2:1 linear:logistic mix at any grid size.
_BINARY_EVERY = 3
# The predictor at this index carries block-spanning missingness.
_MISSING_PREDICTOR_INDEX = 1
# Fraction of leading samples set missing for the missing predictor.
_MISSING_FRACTION = 0.1


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Shape of a generated pheno-assoc grid."""

    n_predictors: int
    n_responses: int
    n_samples: int

    @property
    def n_binary_responses(self) -> int:
        return sum(1 for j in range(self.n_responses) if _is_binary_response(j))

    @property
    def n_quantitative_responses(self) -> int:
        return self.n_responses - self.n_binary_responses


def _is_binary_response(response_index: int) -> bool:
    return response_index % _BINARY_EVERY == 0


def predictor_name(index: int) -> str:
    return f"pred_{index:04d}"


def response_name(index: int) -> str:
    return f"resp_{index:04d}"


def _sample_ids(n_samples: int) -> list[str]:
    return [f"s{i}" for i in range(n_samples)]


def write_predictors(path: PathLike, spec: GridSpec) -> UPath:
    """One continuous column per predictor; predictor at
    ``_MISSING_PREDICTOR_INDEX`` is missing for the leading fraction of samples
    so its missingness spans the first several blocks."""
    n = spec.n_samples
    columns: dict[str, pa.Array] = {"person_id": pa.array(_sample_ids(n))}
    missing_cutoff = int(n * _MISSING_FRACTION)
    for p in range(spec.n_predictors):
        base = [math.sin(0.01 * i + p) + 0.001 * i for i in range(n)]
        values: list[float | None]
        if p == _MISSING_PREDICTOR_INDEX:
            values = [None if i < missing_cutoff else base[i] for i in range(n)]
        else:
            values = list(base)
        columns[predictor_name(p)] = pa.array(values, type=pa.float64())
    out_dir = to_upath(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "predictors.parquet"
    # ``pq.write_table`` resolves a URI string to its filesystem itself; a
    # remote UPath is not ``os.PathLike``, so hand it the ``str()`` form.
    pq.write_table(pa.table(columns), str(out))
    return out


def write_responses(path: PathLike, spec: GridSpec) -> UPath:
    """Quantitative responses linear in a planted signal + covariate; binary
    responses thresholded (with deterministic flips so IRLS is not perfectly
    separated)."""
    n = spec.n_samples
    columns: dict[str, pa.Array] = {"person_id": pa.array(_sample_ids(n))}
    for j in range(spec.n_responses):
        # Planted signal shared with pred_0000 so (pred_0000, resp_j) recovers a
        # finite beta; age is the covariate.
        signal = [math.sin(0.01 * i) + 0.001 * i for i in range(n)]
        age = [float(i % 50) for i in range(n)]
        if _is_binary_response(j):
            binary = [
                int((signal[i] + 0.02 * age[i] > 0.5) ^ ((i * 37 + j) % 5 == 0))
                for i in range(n)
            ]
            columns[response_name(j)] = pa.array(binary, type=pa.int64())
        else:
            qt = [
                1.0
                + 2.0 * signal[i]
                + 0.5 * age[i]
                + 0.01 * float((i * 7 + j) % 13 - 6)
                for i in range(n)
            ]
            columns[response_name(j)] = pa.array(qt, type=pa.float64())
    out_dir = to_upath(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "responses.parquet"
    pq.write_table(pa.table(columns), str(out))
    return out


def write_covariates(path: PathLike, spec: GridSpec) -> UPath:
    n = spec.n_samples
    table = pa.table(
        {"person_id": _sample_ids(n), "age": [float(i % 50) for i in range(n)]}
    )
    out_dir = to_upath(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "covariates.parquet"
    pq.write_table(table, str(out))
    return out


@dataclass(frozen=True, slots=True)
class GridInputs:
    """Filesystem locations of a generated grid trio."""

    predictor_dir: UPath
    response_dir: UPath
    covariate_dir: UPath
    spec: GridSpec


def write_grid_trio(root: PathLike, spec: GridSpec) -> GridInputs:
    """Materialize the predictor/response/covariate trio under ``root``."""
    root_path = to_upath(root)
    predictor_dir = root_path / "predictors"
    response_dir = root_path / "responses"
    covariate_dir = root_path / "covariates"
    write_predictors(predictor_dir, spec)
    write_responses(response_dir, spec)
    write_covariates(covariate_dir, spec)
    return GridInputs(
        predictor_dir=predictor_dir,
        response_dir=response_dir,
        covariate_dir=covariate_dir,
        spec=spec,
    )
