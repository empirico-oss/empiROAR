"""msprime/tskit fixture for a realistic KING table comparison.

msprime (GPLv3) is imported only inside :func:`generate_bed`. It is not a
package dependency and must not be added to ``uv.lock``. If the import fails,
the caller skips; this module does not install anything.

Pipeline (genotypes are tskit's VCF calls; they are not hand-edited):

    msprime pedigree + Hudson recapitation + JC69
        -> .trees
        -> tskit write_vcf
        -> ID column rewritten to chr1:POS:REF:ALT (GT untouched)
        -> plink2 --vcf --make-bed

``generate_bed`` without a spec is the 25000-sample draw used by the slow
test. A :class:`CoalescentSpec` changes cohort size, sequence length, site
target, family count, and seed. The scale series uses
:func:`families_for_scale` (``max(4, n_samples // 625)``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Fixed draw. Documented in README.md. Defaults of CoalescentSpec.
SEED = 20260925
N_SAMPLES = 25_000
SEQUENCE_LENGTH = 2_000_000
N_FAMILIES = 40
SIBS_PER_FAMILY = 4
PARENT_TIME = 1.0
POPULATION_SIZE = 10_000
RECOMBINATION_RATE = 1e-8
MUTATION_RATE = 2e-8
TARGET_SITES = 4000
MIN_SITES = 2000
MAX_SITES = 8000
CONTIG_ID = "1"
NUCLEOTIDES = frozenset("ACGT")
_BIM_ID = re.compile(r"^chr1:[1-9][0-9]*:[ACGT]:[ACGT]$")
# VCF sample-id width. 5 digits covers the 25k slow test; 7 covers 400k.
_ID_WIDTH_NARROW = 5
_ID_WIDTH_WIDE = 7
_ID_NARROW_MAX = 99_999


@dataclass(frozen=True)
class CoalescentSpec:
    """One coalescent draw. Defaults match the 25000-sample slow test."""

    n_samples: int = N_SAMPLES
    sequence_length: int = SEQUENCE_LENGTH
    target_snvs: int = TARGET_SITES
    min_snvs: int | None = None
    max_snvs: int | None = None
    n_families: int = N_FAMILIES
    sibs_per_family: int = SIBS_PER_FAMILY
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.n_samples < 2:
            raise ValueError(f"n_samples must be >= 2, got {self.n_samples}")
        if self.sequence_length < 1:
            raise ValueError(
                f"sequence_length must be >= 1, got {self.sequence_length}"
            )
        if self.target_snvs < 1:
            raise ValueError(f"target_snvs must be >= 1, got {self.target_snvs}")
        if self.n_families < 0:
            raise ValueError(f"n_families must be >= 0, got {self.n_families}")
        if self.sibs_per_family < 1:
            raise ValueError(
                f"sibs_per_family must be >= 1, got {self.sibs_per_family}"
            )
        if self.min_snvs is not None and self.min_snvs > self.target_snvs:
            raise ValueError(
                f"min_snvs {self.min_snvs} exceeds target_snvs {self.target_snvs}"
            )
        if self.max_snvs is not None and self.max_snvs < self.target_snvs:
            raise ValueError(
                f"max_snvs {self.max_snvs} is below target_snvs {self.target_snvs}"
            )

    def resolved_min_snvs(self) -> int:
        """Lower bound of the post-thin site band. Default is half the target."""
        if self.min_snvs is not None:
            return self.min_snvs
        return max(1, self.target_snvs // 2)

    def resolved_max_snvs(self) -> int:
        """Upper bound of the post-thin site band. Default is twice the target."""
        if self.max_snvs is not None:
            return self.max_snvs
        return self.target_snvs * 2


def default_spec() -> CoalescentSpec:
    """The draw the existing 25000-sample slow test depends on."""
    return CoalescentSpec()


def families_for_scale(n_samples: int) -> int:
    """Family count for the scale series: ``max(4, n_samples // 625)``.

    25000 samples keeps 40 families, the same block the slow test uses.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    return max(4, n_samples // 625)


def sample_id_width(n_samples: int) -> int:
    """Zero-pad width. ``S{i:05d}`` at or below 99999; ``S{i:07d}`` above."""
    if n_samples <= _ID_NARROW_MAX:
        return _ID_WIDTH_NARROW
    return _ID_WIDTH_WIDE


def sample_ids_for(n_samples: int) -> tuple[str, ...]:
    """Zero-padded unique sample ids, one per individual."""
    width = sample_id_width(n_samples)
    ids = tuple(f"S{i:0{width}d}" for i in range(n_samples))
    if len(ids) != len(set(ids)):
        raise RuntimeError("sample ids are not unique")
    return ids


@dataclass(frozen=True)
class CoalescentFixture:
    """PLINK1 trio produced from a tskit VCF, plus the draw that authored it."""

    prefix: Path
    vcf_path: Path
    trees_path: Path
    sample_ids: tuple[str, ...]
    n_samples: int
    n_variants: int
    n_biallelic_before_thin: int
    seed: int
    sequence_length: int
    n_families: int
    sibs_per_family: int
    population_size: int


def msprime_import_error() -> str | None:
    """Reason to skip, or ``None`` if msprime and tskit import."""
    try:
        import msprime  # noqa: F401
        import tskit  # noqa: F401
    except ImportError as exc:
        return (
            f"msprime is not importable ({exc}); GPLv3 fixture generator is not "
            "a king-oracle dependency. Install it only in the process that runs "
            "this generator (uv pip install msprime), not via uv.lock."
        )
    return None


def generate_bed(
    out_dir: Path,
    plink2_bin: str,
    spec: CoalescentSpec | None = None,
) -> CoalescentFixture:
    """Simulate, write tskit VCF, convert with plink2, cache BED under ``out_dir``.

    ``spec`` defaults to the 25000-sample draw. Genotypes come only from
    ``tskit.write_vcf``; the ID column rewrite does not touch GT.
    """
    err = msprime_import_error()
    if err is not None:
        raise ModuleNotFoundError(err)

    import msprime
    import tskit

    draw = default_spec() if spec is None else spec
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = sample_ids_for(draw.n_samples)

    ts = _simulate(msprime, draw)
    n_biallelic = _count_biallelic(ts)
    ts = _thin_biallelic_snvs(ts, draw, seed=draw.seed + 3)
    min_sites = draw.resolved_min_snvs()
    max_sites = draw.resolved_max_snvs()
    if ts.num_sites < min_sites or ts.num_sites > max_sites:
        raise RuntimeError(
            f"after thinning expected {min_sites}-{max_sites} biallelic SNVs, "
            f"got {ts.num_sites} (biallelic before thin {n_biallelic}, "
            f"sequence_length={draw.sequence_length}, target={draw.target_snvs})"
        )
    _assert_unique_integer_positions(ts)

    trees_path = out_dir / "cohort.trees"
    ts.dump(trees_path)
    ts = tskit.load(str(trees_path))

    raw_vcf = out_dir / "cohort.raw.vcf"
    vcf_path = out_dir / "cohort.vcf"
    _write_tskit_vcf(ts, raw_vcf, sample_ids)
    _rewrite_vcf_ids(raw_vcf, vcf_path)

    prefix = out_dir / "cohort"
    _plink2_vcf_to_bed(plink2_bin, vcf_path, prefix)
    # The BED is the shared matrix. The VCF is GT text and is tens of GB at
    # 400k samples; drop it once plink2 has read it. The trees file stays.
    raw_vcf.unlink(missing_ok=True)
    vcf_path.unlink(missing_ok=True)
    _assert_bim_ids(prefix)
    n_variants = _count_lines(prefix.with_suffix(".bim"))
    n_fam = _count_lines(prefix.with_suffix(".fam"))
    if n_fam != draw.n_samples or n_variants != ts.num_sites:
        raise RuntimeError(
            f"plink2 bed has {n_fam} samples / {n_variants} variants; "
            f"expected {draw.n_samples} / {ts.num_sites}"
        )

    return CoalescentFixture(
        prefix=prefix,
        vcf_path=vcf_path,
        trees_path=trees_path,
        sample_ids=sample_ids,
        n_samples=draw.n_samples,
        n_variants=n_variants,
        n_biallelic_before_thin=n_biallelic,
        seed=draw.seed,
        sequence_length=draw.sequence_length,
        n_families=draw.n_families,
        sibs_per_family=draw.sibs_per_family,
        population_size=POPULATION_SIZE,
    )


def _simulate(msprime: object, spec: CoalescentSpec):
    n_family = spec.n_families * (2 + spec.sibs_per_family)
    # Equality leaves no unrelated remainder. The 25k draw uses the same check.
    if n_family >= spec.n_samples:
        raise RuntimeError(
            f"family block ({spec.n_families} families × "
            f"{2 + spec.sibs_per_family} = {n_family}) leaves no unrelated "
            f"samples in n_samples {spec.n_samples}"
        )

    pb = msprime.PedigreeBuilder()  # type: ignore[attr-defined]
    for _ in range(spec.n_families):
        mother = pb.add_individual(time=PARENT_TIME, is_sample=True)
        father = pb.add_individual(time=PARENT_TIME, is_sample=True)
        for _ in range(spec.sibs_per_family):
            pb.add_individual(time=0.0, parents=[mother, father], is_sample=True)
    for _ in range(spec.n_samples - n_family):
        pb.add_individual(time=0.0, is_sample=True)
    tables = pb.finalise(sequence_length=spec.sequence_length)

    ts = msprime.sim_ancestry(  # type: ignore[attr-defined]
        initial_state=tables,
        model="fixed_pedigree",
        recombination_rate=RECOMBINATION_RATE,
        random_seed=spec.seed,
    )
    ts = msprime.sim_ancestry(  # type: ignore[attr-defined]
        initial_state=ts,
        population_size=POPULATION_SIZE,
        recombination_rate=RECOMBINATION_RATE,
        random_seed=spec.seed + 1,
    )
    return msprime.sim_mutations(  # type: ignore[attr-defined]
        ts,
        rate=MUTATION_RATE,
        model=msprime.JC69(),  # type: ignore[attr-defined]
        random_seed=spec.seed + 2,
        discrete_genome=True,
    )


def _count_biallelic(ts) -> int:
    return len(_biallelic_snv_site_ids(ts))


def _thin_biallelic_snvs(ts, spec: CoalescentSpec, *, seed: int):
    keep = _biallelic_snv_site_ids(ts)
    min_sites = spec.resolved_min_snvs()
    max_sites = spec.resolved_max_snvs()
    if len(keep) < min_sites:
        raise RuntimeError(
            f"only {len(keep)} biallelic SNVs with unique integer positions; "
            f"need at least {min_sites} (target {spec.target_snvs}). "
            "increase sequence length, mutation rate, or relatedness, not the floor"
        )
    if len(keep) > max_sites:
        rng = np.random.default_rng(seed)
        keep = sorted(
            int(i) for i in rng.choice(keep, size=spec.target_snvs, replace=False)
        )
    keep_set = set(keep)
    drop = [sid for sid in range(ts.num_sites) if sid not in keep_set]
    return ts.delete_sites(drop)


def _biallelic_snv_site_ids(ts) -> list[int]:
    keep: list[int] = []
    seen_pos: set[int] = set()
    for site in ts.sites():
        pos = int(round(site.position))
        if pos < 1 or pos in seen_pos:
            continue
        alleles = site.alleles
        if len(alleles) != 2:
            continue
        ref = site.ancestral_state
        alt_set = alleles - {ref}
        if len(alt_set) != 1:
            continue
        alt = next(iter(alt_set))
        if ref not in NUCLEOTIDES or alt not in NUCLEOTIDES:
            continue
        keep.append(site.id)
        seen_pos.add(pos)
    return keep


def _assert_unique_integer_positions(ts) -> None:
    rounded = [int(round(site.position)) for site in ts.sites()]
    if any(p < 1 for p in rounded):
        raise RuntimeError("tskit site rounded below bp 1; write_vcf would refuse 0")
    if len(rounded) != len(set(rounded)):
        raise RuntimeError("rounded tskit positions are not unique integers")


def _write_tskit_vcf(ts, path: Path, sample_ids: tuple[str, ...]) -> None:
    if ts.num_individuals != len(sample_ids):
        raise RuntimeError(
            f"individual_names {len(sample_ids)} != {ts.num_individuals} individuals"
        )
    with path.open("w", encoding="utf-8") as handle:
        ts.write_vcf(
            handle,
            contig_id=CONTIG_ID,
            individual_names=list(sample_ids),
            position_transform=np.round,
            isolated_as_missing=True,
        )


def _rewrite_vcf_ids(src: Path, dst: Path) -> None:
    """Set ID to ``chr1:POS:REF:ALT``. Does not touch FORMAT/GT columns."""
    with src.open(encoding="utf-8") as inf, dst.open("w", encoding="utf-8") as out:
        for line in inf:
            if line.startswith("#"):
                out.write(line)
                continue
            fields = line.split("\t")
            if len(fields) < 5:
                raise RuntimeError(f"malformed VCF record: {line[:80]!r}")
            pos, ref, alt = fields[1], fields[3], fields[4]
            if alt in {".", ""} or "," in alt:
                raise RuntimeError(f"non-biallelic VCF ALT {alt!r} at POS {pos}")
            fields[2] = f"chr1:{pos}:{ref}:{alt}"
            out.write("\t".join(fields))


def _plink2_vcf_to_bed(plink2_bin: str, vcf: Path, prefix: Path) -> None:
    import subprocess

    cmd = [
        plink2_bin,
        "--vcf",
        str(vcf),
        "--double-id",
        "--make-bed",
        "--out",
        str(prefix),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _assert_bim_ids(prefix: Path) -> None:
    bim = prefix.with_suffix(".bim")
    with bim.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 2 or _BIM_ID.match(fields[1]) is None:
                raise RuntimeError(
                    f"BIM id must be chr1:POS:REF:ALT for --ref-from-id; got {line!r}"
                )


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)
