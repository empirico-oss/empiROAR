"""A seeded synthetic cohort whose phenotypes carry no genetic signal: the arms measure cost."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phenotype_slices_bench.digest import tree_sha256

GENERATOR_VERSION = 1
SAMPLE_ID_COLUMN = "person_id"
TRAIT_TYPES = {"qt": "quantitative", "bt": "binary"}
TRAITS = tuple(TRAIT_TYPES)
MIXED = "mixed"
BT_PREVALENCE = 0.2
MANIFEST = "fixture.json"

# PLINK 1 SNP-major codes by ALT count, with A1 = ALT: 00 hom A1, 10 het, 11 hom A2;
# the sentinel count 3 is code 01, a missing call.
_MISSING_CALL = 3
_BED_CODE_BY_ALT_COUNT = np.array([0b11, 0b10, 0b00, 0b01], dtype=np.uint8)
_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])
_GENOTYPE_STREAM = 1
_COVARIATE_STREAM = 2
_PHENOTYPE_STREAM = 3
_LOCO_STREAM = 4
# Streams of the missingness fields, separate from the ones above so a spec
# that leaves them at their defaults generates the bytes it always did.
_RARE_STREAM = 5
_GENOTYPE_MISSING_STREAM = 6
_TRAIT_MISSING_STREAM = 7
_RANDOM_MISSING_STREAM = 8
RARE_FREQUENCY_RANGE = (0.001, 0.01)
HEAVY_MISSING_FRACTION = 0.5


@dataclass(frozen=True)
class FixtureSpec:
    n_samples: int = 50_000
    n_chromosomes: int = 16
    variants_per_chromosome: int = 500
    n_covariates: int = 20
    seed: int = 20261123
    # QT only. Trait ``i`` loses its own block of samples; the blocks are
    # disjoint while ``P * trait_missing_fraction <= 1`` and wrap beyond that.
    trait_missing_fraction: float = 0.0
    # The first traits are instead HEAVY_MISSING_FRACTION missing, at random.
    heavy_missing_traits: int = 0
    # QT only. Every other trait also loses this fraction of the samples, at random
    # and independently per trait.
    random_missing_fraction: float = 0.0
    # Fraction of all genotype calls written as missing.
    genotype_missing_rate: float = 0.0
    # Fraction of variants with a frequency in RARE_FREQUENCY_RANGE.
    rare_variant_fraction: float = 0.0

    @property
    def sample_ids(self) -> list[str]:
        return [f"S{i:07d}" for i in range(self.n_samples)]

    @property
    def covariate_names(self) -> list[str]:
        return [f"cov_{i:02d}" for i in range(self.n_covariates)]


# The fields that predate the missingness options. They stay in every cache key
# and `fixture.json`, so existing fixtures keep their keys; a field added to
# `FixtureSpec` later joins only when set, and must not be listed here.
_ORIGINAL_FIELDS = frozenset(
    "n_samples n_chromosomes variants_per_chromosome n_covariates seed".split()
)


def spec_payload(spec: FixtureSpec) -> dict[str, object]:
    """``spec`` as a dict that omits missingness fields left at their defaults.

    Fields added after the first cache keys were issued stay out of the key and
    the manifest until they are set, so earlier fixtures keep their keys.
    """
    return {
        field.name: value
        for field in fields(spec)
        if (value := getattr(spec, field.name)) != field.default
        or field.name in _ORIGINAL_FIELDS
    }


def cache_key(
    spec: FixtureSpec,
    converter_sha256: str,
    generator_version: int = GENERATOR_VERSION,
) -> str:
    payload = json.dumps(
        {
            "generator_version": generator_version,
            "converter_sha256": converter_sha256,
            **spec_payload(spec),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def check_trait(trait: str, count: int) -> None:
    if trait not in (*TRAITS, MIXED):
        raise ValueError(f"unknown trait {trait!r}; traits: {[*TRAITS, MIXED]}")
    if trait == MIXED and count % 2:
        raise ValueError("a mixed file holds as many binary as quantitative traits")


def _trait_columns(trait: str, count: int) -> list[tuple[str, str, int]]:
    """``(id, trait, index)`` of each column; ``MIXED`` is half QT, then half BT."""
    check_trait(trait, count)
    if trait == MIXED:
        columns = [(single, index) for single in TRAITS for index in range(count // 2)]
    else:
        columns = [(trait, index) for index in range(count)]
    return [(f"{single}_{index:04d}", single, index) for single, index in columns]


def phenotype_ids(trait: str, count: int) -> list[str]:
    return [phenotype for phenotype, _, _ in _trait_columns(trait, count)]


def chromosome_names(count: int) -> list[str]:
    return [f"chr{c}" for c in range(1, count + 1)]


@dataclass(frozen=True)
class Fixture:
    """A built cohort. Derived tables are written on first request."""

    root: Path
    spec: FixtureSpec

    @property
    def genetic_data(self) -> Path:
        return self.root / "cohort.roar"

    @property
    def covariate_data(self) -> Path:
        return self.root / "covariates.parquet"

    def phenotype_data(self, trait: str, phenotypes: int) -> Path:
        return _publish(
            self.root / f"phenotypes_{trait}_p{phenotypes}.parquet",
            lambda path: write_phenotypes(
                self.spec, trait, phenotypes, self.covariate_data, path
            ),
        )

    def sample_sets(self, count: int) -> list[tuple[str, Path]]:
        """``count`` disjoint sets that partition the cohort round-robin."""
        ids = np.array(self.spec.sample_ids)
        sets = []
        for index in range(count):
            path = _publish(
                self.root / f"sample_set_{index}_of_{count}.txt",
                lambda staging: staging.write_text("\n".join(ids[index::count]) + "\n"),
            )
            sets.append((f"pop{index}", path))
        return sets

    def loco_root(
        self, trait: str, phenotypes: int, chromosomes: int, sets: int
    ) -> Path:
        return _publish(
            self.root / f"loco_{trait}_p{phenotypes}_c{chromosomes}_a{sets}",
            lambda root: write_loco(self, trait, phenotypes, chromosomes, sets, root),
        )


def _publish(path: Path, write: Callable[[Path], None]) -> Path:
    """Write ``path`` once, through a ``.partial`` sibling renamed into place."""
    if path.exists():
        return path
    staging = path.with_name(path.name + ".partial")
    if staging.is_dir():
        shutil.rmtree(staging)
    staging.unlink(missing_ok=True)
    write(staging)
    staging.rename(path)
    return path


def pack_bed_rows(alt_counts: np.ndarray) -> np.ndarray:
    """SNP-major BED bytes for a ``(variants, samples)`` ALT-count matrix."""
    n_variants, n_samples = alt_counts.shape
    padded = -(-n_samples // 4) * 4
    codes = np.zeros((n_variants, padded), dtype=np.uint8)
    codes[:, :n_samples] = _BED_CODE_BY_ALT_COUNT[alt_counts]
    quads = codes.reshape(n_variants, padded // 4, 4)
    return (
        quads[..., 0]
        | (quads[..., 1] << 2)
        | (quads[..., 2] << 4)
        | (quads[..., 3] << 6)
    )


def draw_alt_counts(
    rng: np.random.Generator,
    n_variants: int,
    n_samples: int,
    rare_frequency: np.ndarray | None = None,
) -> np.ndarray:
    """ALT counts per variant; a non-NaN ``rare_frequency`` entry replaces the draw.

    ``rng`` is consumed identically with or without ``rare_frequency``.
    """
    frequency = rng.uniform(0.05, 0.5, size=(n_variants, 1)).astype(np.float32)
    if rare_frequency is not None:
        frequency = np.where(np.isnan(rare_frequency), frequency, rare_frequency)
    hom_alt = frequency * frequency
    carrier = hom_alt + 2.0 * frequency * (1.0 - frequency)
    draw = rng.random((n_variants, n_samples), dtype=np.float32)
    return (draw < carrier).astype(np.uint8) + (draw < hom_alt).astype(np.uint8)


def draw_rare_frequencies(
    rng: np.random.Generator, n_variants: int, fraction: float
) -> np.ndarray:
    """``(variants, 1)`` float32: NaN, or a log-uniform frequency for ``fraction`` of them."""
    frequency = np.full((n_variants, 1), np.nan, dtype=np.float32)
    rare = rng.choice(n_variants, size=round(fraction * n_variants), replace=False)
    low, high = np.log(RARE_FREQUENCY_RANGE)
    frequency[rare, 0] = np.exp(rng.uniform(low, high, size=rare.size))
    return frequency


def mask_genotypes(
    rng: np.random.Generator, alt_counts: np.ndarray, rate: float
) -> np.ndarray:
    """``alt_counts`` with each call missing independently at ``rate``."""
    missing = rng.random(alt_counts.shape, dtype=np.float32) < rate
    return np.where(missing, np.uint8(_MISSING_CALL), alt_counts)


def write_plink(spec: FixtureSpec, prefix: Path) -> None:
    rng = np.random.default_rng([spec.seed, _GENOTYPE_STREAM])
    rare_rng = np.random.default_rng([spec.seed, _RARE_STREAM])
    missing_rng = np.random.default_rng([spec.seed, _GENOTYPE_MISSING_STREAM])
    prefix.with_suffix(".fam").write_text(
        "".join(f"{sid} {sid} 0 0 0 -9\n" for sid in spec.sample_ids)
    )
    positions = 1_000 + 100 * np.arange(spec.variants_per_chromosome)
    with (
        prefix.with_suffix(".bim").open("w") as bim,
        prefix.with_suffix(".bed").open("wb") as bed,
    ):
        bed.write(_BED_MAGIC)
        for chromosome in range(1, spec.n_chromosomes + 1):
            bim.writelines(
                f"{chromosome}\tchr{chromosome}:{p}:A:G\t0\t{p}\tG\tA\n"
                for p in positions
            )
            rare = (
                draw_rare_frequencies(
                    rare_rng, spec.variants_per_chromosome, spec.rare_variant_fraction
                )
                if spec.rare_variant_fraction
                else None
            )
            alt_counts = draw_alt_counts(
                rng, spec.variants_per_chromosome, spec.n_samples, rare
            )
            if spec.genotype_missing_rate:
                alt_counts = mask_genotypes(
                    missing_rng, alt_counts, spec.genotype_missing_rate
                )
            bed.write(pack_bed_rows(alt_counts).tobytes())


def write_covariates(spec: FixtureSpec, path: Path) -> None:
    rng = np.random.default_rng([spec.seed, _COVARIATE_STREAM])
    columns: dict[str, object] = {SAMPLE_ID_COLUMN: spec.sample_ids}
    for name in spec.covariate_names:
        columns[name] = rng.standard_normal(spec.n_samples)
    pq.write_table(pa.table(columns), path)


def missing_samples(spec: FixtureSpec, index: int) -> np.ndarray:
    """Sample indices missing from quantitative trait ``index``."""
    if index < spec.heavy_missing_traits:
        return _random_samples(
            spec, _TRAIT_MISSING_STREAM, index, HEAVY_MISSING_FRACTION
        )
    block = round(spec.trait_missing_fraction * spec.n_samples)
    blocked = (index * block + np.arange(block)) % spec.n_samples
    if not spec.random_missing_fraction:
        return blocked
    drawn = _random_samples(
        spec, _RANDOM_MISSING_STREAM, index, spec.random_missing_fraction
    )
    return np.union1d(blocked, drawn)


def _random_samples(
    spec: FixtureSpec, stream: int, index: int, fraction: float
) -> np.ndarray:
    rng = np.random.default_rng([spec.seed, stream, index])
    count = round(fraction * spec.n_samples)
    return rng.choice(spec.n_samples, size=count, replace=False)


def write_phenotypes(
    spec: FixtureSpec, trait: str, phenotypes: int, covariates: Path, path: Path
) -> None:
    design = pq.read_table(covariates, columns=spec.covariate_names[:2])
    shift = 0.3 * design.column(0).to_numpy() - 0.2 * design.column(1).to_numpy()
    columns: dict[str, object] = {SAMPLE_ID_COLUMN: spec.sample_ids}
    for phenotype, single, index in _trait_columns(trait, phenotypes):
        columns[phenotype] = _phenotype_column(spec, single, index, shift)
    pq.write_table(pa.table(columns), path)


def _phenotype_column(
    spec: FixtureSpec, trait: str, index: int, shift: np.ndarray
) -> np.ndarray | pa.Array:
    rng = np.random.default_rng(
        [spec.seed, _PHENOTYPE_STREAM, TRAITS.index(trait), index]
    )
    value = shift + rng.standard_normal(spec.n_samples)
    if trait == "bt":
        return (value > np.quantile(value, 1.0 - BT_PREVALENCE)).astype(np.float64)
    if (absent := missing_samples(spec, index)).size:
        mask = np.zeros(spec.n_samples, dtype=bool)
        mask[absent] = True
        return pa.array(value, mask=mask)
    return value


def write_loco(
    fixture: Fixture,
    trait: str,
    phenotypes: int,
    chromosomes: int,
    sets: int,
    root: Path,
) -> None:
    """Offsets laid out as a ``wgr`` LOCO root: set, chromosome, phenotype."""
    rng = np.random.default_rng([fixture.spec.seed, _LOCO_STREAM])
    for set_id, path in fixture.sample_sets(sets):
        ids = pa.array(path.read_text().split())
        for chromosome in chromosome_names(chromosomes):
            for phenotype in phenotype_ids(trait, phenotypes):
                leaf = (
                    root
                    / f"sample_set_id={set_id}"
                    / f"chrom={chromosome}"
                    / f"phenotype_id={phenotype}"
                )
                leaf.mkdir(parents=True)
                offsets = rng.normal(0.0, 0.05, len(ids))
                pq.write_table(
                    pa.table({"sample_id": ids, "loco_offset": offsets}),
                    leaf / "offsets.parquet",
                )


def write_inputs(spec: FixtureSpec, root: Path) -> None:
    write_plink(spec, root / "cohort")
    write_covariates(spec, root / "covariates.parquet")


def convert_to_roar(empiroar: Path, prefix: Path, output: Path) -> None:
    trio = (f"--{s}={prefix.with_suffix('.' + s)}" for s in ("bed", "bim", "fam"))
    subprocess.run(
        [
            *(str(empiroar), "convert", "--from", "plink", *trio),
            *(f"--output={output}", "--ref-from-id", "--write-mode", "overwrite"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def build_fixture(
    spec: FixtureSpec, workdir: Path, empiroar: Path, empiroar_sha256: str
) -> Fixture:
    """Build the cohort once per cache key; a complete build is reused."""
    fixture = Fixture(root=workdir / cache_key(spec, empiroar_sha256), spec=spec)
    workdir.mkdir(parents=True, exist_ok=True)
    _publish(fixture.root, lambda root: _build(spec, root, empiroar, empiroar_sha256))
    return fixture


def _build(spec: FixtureSpec, root: Path, empiroar: Path, empiroar_sha256: str) -> None:
    root.mkdir()
    write_inputs(spec, root)
    inputs_hash = tree_sha256(root)
    prefix = root / "cohort"
    convert_to_roar(empiroar, prefix, root / "cohort.roar")
    for suffix in (".bed", ".bim", ".fam"):
        prefix.with_suffix(suffix).unlink()
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "converter_sha256": empiroar_sha256,
        "spec": spec_payload(spec),
        "inputs_sha256": inputs_hash,
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


def read_manifest(fixture: Fixture) -> dict[str, object]:
    return json.loads((fixture.root / MANIFEST).read_text())
