"""Turn the checked-in ``.trees`` file into a dosage matrix.

Calls ``empiroar.simulation.simulate_cohort_to_roar`` when the extension
imports. A missing extension fails the refresh. It does not skip. The planter
unit test does not import this module.

The simulation extra writes genotypes, an optional synthetic reference, and an
optional seeded missingness mask. It does not plant phenotypes. This module
reads the dosages back and labels a reference-swapped row when the alignment
report names one. If the reference pass produced no swap, the label stays
false and the projector records that fact; dosages are not rewritten to invent
a swap.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from author_trees import causal_position
from constants import (
    ALT_MAJOR_FRACTION,
    ALT_MAJOR_SEED,
    BLOCK_SIZE,
    CAUSAL_ROLE,
    CHROMS,
    FIXTURE_TREES_NAME,
    MANIFEST_NAME,
    MISSINGNESS_SAMPLE_RATE,
    MISSINGNESS_SEED,
    MISSINGNESS_VARIANT_RATE,
    N_SAMPLES,
    REFERENCE_SWAPPED_ROLE,
)
from plant import GenotypeMatrix

HERE = Path(__file__).resolve().parent
DEFAULT_TREES = HERE / "fixtures" / FIXTURE_TREES_NAME
# chr1 occupies [0, 50000), chr2 occupies [50000, 100000). Matches author_trees.
CHROM_SPAN = 50_000
CHROM_SPEC = "chr1:0-50000,chr2:50000-100000"


class GenotypeSourceFailed(RuntimeError):
    """The ROAR refresh could not run. The caller exits non-zero."""


@dataclass(frozen=True)
class CohortGenotypes:
    matrix: GenotypeMatrix
    dataset_path: str
    reference_fasta: str | None
    swapped_variant_ids: tuple[str, ...]
    missing_site_index: int | None
    manifest: dict[str, object]


def _require_simulation():
    """Import the simulation extra.

    ``EMPIROAR_SIMULATION`` names a checkout whose extension is already built.
    A worktree of the same commit has the package directory and no compiled
    module, and that directory wins a normal import even when the built
    checkout is earlier on ``sys.path``. Loading the built package by path
    avoids that shadow.
    """
    import importlib.util
    import os

    override = os.environ.get("EMPIROAR_SIMULATION")
    if override:
        init = Path(override) / "empiroar" / "simulation" / "__init__.py"
        if not init.is_file():
            raise GenotypeSourceFailed(
                f"EMPIROAR_SIMULATION={override} has no empiroar/simulation/__init__.py"
            )
        spec = importlib.util.spec_from_file_location("empiroar.simulation", init)
        if spec is None or spec.loader is None:
            raise GenotypeSourceFailed(f"could not load simulation package from {init}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["empiroar.simulation"] = module
        try:
            spec.loader.exec_module(module)
        except ImportError as exc:
            raise GenotypeSourceFailed(
                "empiroar.simulation is not importable. Build the simulation extra "
                "(the trees-enabled extension) before refreshing genotypes. "
                "This refresh does not skip a missing extension. "
                f"Import error: {exc}"
            ) from exc
        names = (
            "AlleleLabelling",
            "ChromSpec",
            "MissingnessStep",
            "PlanPolicy",
            "SimulateCohortConfig",
            "simulate_cohort_to_roar",
        )
        return {name: getattr(module, name) for name in names}
    try:
        from empiroar.simulation import (
            AlleleLabelling,
            ChromSpec,
            MissingnessStep,
            PlanPolicy,
            SimulateCohortConfig,
            simulate_cohort_to_roar,
        )
    except ImportError as exc:
        raise GenotypeSourceFailed(
            "empiroar.simulation is not importable. Build the simulation extra "
            "(the trees-enabled extension) before refreshing genotypes. "
            "This refresh does not skip a missing extension. "
            f"Import error: {exc}"
        ) from exc
    return {
        "AlleleLabelling": AlleleLabelling,
        "ChromSpec": ChromSpec,
        "MissingnessStep": MissingnessStep,
        "PlanPolicy": PlanPolicy,
        "SimulateCohortConfig": SimulateCohortConfig,
        "simulate_cohort_to_roar": simulate_cohort_to_roar,
    }


def _read_roar_rows(dataset_path: Path) -> list[dict[str, object]]:
    """Decode stored ROAR rows into ALT dosages. Local copy of the bitmap walk.

    Not an import of ``tests/trees_reference_oracle``: that package is a
    different oracle, and this refresh must run without it on ``sys.path``.
    """
    import os
    import struct

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise GenotypeSourceFailed(
            "pyarrow is required to read the ROAR dataset the simulation extra "
            f"just wrote. Import error: {exc}"
        ) from exc

    cookie_no_run = 12346
    cookie = 12347
    no_offset = 4
    array_max = 4096

    def roaring(data: bytes) -> frozenset[int]:
        if len(data) < 8:
            raise GenotypeSourceFailed(f"roaring bitmap is {len(data)} bytes")
        (header,) = struct.unpack_from("<I", data, 0)
        offset = 4
        if header == cookie_no_run:
            (count,) = struct.unpack_from("<I", data, offset)
            offset += 4
            run_flags = b""
        elif header & 0xFFFF == cookie:
            count = (header >> 16) + 1
            flag_bytes = (count + 7) // 8
            run_flags = data[offset : offset + flag_bytes]
            offset += flag_bytes
        else:
            raise GenotypeSourceFailed(f"unrecognised roaring cookie {header}")
        keys: list[int] = []
        cards: list[int] = []
        for _ in range(count):
            key, card_minus = struct.unpack_from("<HH", data, offset)
            offset += 4
            keys.append(key)
            cards.append(card_minus + 1)
        if not run_flags or count >= no_offset:
            offset += 4 * count
        values: set[int] = set()
        for index in range(count):
            high = keys[index] << 16
            is_run = bool(run_flags and run_flags[index // 8] >> (index % 8) & 1)
            if is_run:
                (run_count,) = struct.unpack_from("<H", data, offset)
                offset += 2
                for _ in range(run_count):
                    start, length = struct.unpack_from("<HH", data, offset)
                    offset += 4
                    values.update(
                        high | value for value in range(start, start + length + 1)
                    )
            elif cards[index] <= array_max:
                taken = cards[index]
                for low in struct.unpack_from(f"<{taken}H", data, offset):
                    values.add(high | low)
                offset += 2 * taken
            else:
                for word_index in range(1024):
                    (word,) = struct.unpack_from("<Q", data, offset)
                    offset += 8
                    while word:
                        bit = (word & -word).bit_length() - 1
                        values.add(high | (word_index * 64 + bit))
                        word &= word - 1
        return frozenset(values)

    def blob(raw: bytes) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
        if len(raw) < 12:
            raise GenotypeSourceFailed(f"genotype blob is {len(raw)} bytes")
        hets_len, alts_len, miss_len = struct.unpack_from("<III", raw, 0)
        cuts = [12, 12 + hets_len, 12 + hets_len + alts_len]
        end = cuts[2] + miss_len
        if len(raw) < end:
            raise GenotypeSourceFailed("genotype blob shorter than its header declares")
        return (
            roaring(raw[cuts[0] : cuts[1]]),
            roaring(raw[cuts[1] : cuts[2]]),
            roaring(raw[cuts[2] : end]),
        )

    metadata_path = dataset_path / "metadata.json"
    if not metadata_path.is_file():
        raise GenotypeSourceFailed(
            f"ROAR dataset has no metadata.json at {dataset_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sample_ids = [str(item) for item in metadata.get("sample_ids", [])]
    n = len(sample_ids)
    rows: list[dict[str, object]] = []
    for chrom_dir in sorted(os.listdir(dataset_path)):
        if not chrom_dir.startswith("chrom="):
            continue
        chrom = chrom_dir.removeprefix("chrom=")
        directory = dataset_path / chrom_dir
        parts = sorted(
            (name for name in os.listdir(directory) if name.endswith(".parquet")),
            key=_part_index,
        )
        for part in parts:
            # Read one file. A dataset scan merges the Hive partition key
            # (`chrom=<name>`, plain string) with a dictionary `chrom` column
            # and raises ArrowTypeError. The partition name is the chromosome.
            table = pq.ParquetFile(directory / part).read()
            columns = {
                name: table.column(name).to_pylist() for name in table.schema.names
            }
            for index in range(table.num_rows):
                hets, encoded_homs, missings = blob(columns["genotypes"][index])
                flip = bool(columns["encoded_allele_flip"][index])
                is_alt = bool(columns["encoded_allele_is_alt"][index])
                called = hets | encoded_homs | missings
                if flip:
                    hom_alt = frozenset(range(n)) - called
                else:
                    hom_alt = encoded_homs
                dosages: list[int | None] = []
                for sample in range(n):
                    if sample in missings:
                        dosages.append(None)
                    elif sample in hets:
                        dosages.append(1)
                    elif sample in hom_alt:
                        dosages.append(2)
                    else:
                        dosages.append(0)
                rows.append(
                    {
                        "chrom": str(
                            columns.get("chrom", [chrom] * table.num_rows)[index]
                        ),
                        "pos": int(columns["pos"][index]),
                        "ref": str(columns["ref"][index]),
                        "alt": str(columns["alt"][index]),
                        "variant_id": str(columns["genetic_entity_id"][index]),
                        "encoded_allele_is_alt": is_alt,
                        "encoded_allele_flip": flip,
                        "dosages": tuple(dosages),
                        "sample_ids": tuple(sample_ids),
                    }
                )
    if not rows:
        raise GenotypeSourceFailed(f"ROAR dataset {dataset_path} has no variant rows")
    return rows


def _part_index(name: str) -> int:
    stem = name.removesuffix(".parquet")
    _, _, index = stem.rpartition("-")
    if not index.isdigit():
        raise GenotypeSourceFailed(f"part file {name!r} does not carry an index")
    return int(index)


def _swapped_ids(rows: list[dict[str, object]]) -> tuple[str, ...]:
    """Rows the reference alignment stored swapped.

    ``encoded_allele_is_alt`` is false exactly when the synthetic FASTA base
    is the derived allele (``kept_by_status['Swapped']``). The stored REF is
    already that base, so a FASTA-versus-ALT comparison does not see the swap.
    The label is this flag. Dosages are not rewritten.
    """
    return tuple(
        str(row["variant_id"]) for row in rows if not bool(row["encoded_allele_is_alt"])
    )


def load(
    trees: Path, work: Path, *, expected_samples: int = N_SAMPLES
) -> CohortGenotypes:
    """Run the three simulation passes and return the dosage matrix."""
    symbols = _require_simulation()
    if not trees.is_file():
        raise GenotypeSourceFailed(
            f"checked-in tree is missing: {trees}. Run author_trees.py first. "
            "A missing tree is not a skip."
        )
    work.mkdir(parents=True, exist_ok=True)
    output = work / "cohort.roar"
    masked = work / "masked.roar"
    fasta = work / "ref.fasta"
    config = symbols["SimulateCohortConfig"](
        trees_path=str(trees),
        output_path=str(output),
        chroms=symbols["ChromSpec"](CHROM_SPEC),
        policy=symbols["PlanPolicy"](
            allele_labelling=symbols["AlleleLabelling"].REQUIRE_NUCLEOTIDE,
            alt_major_fraction=ALT_MAJOR_FRACTION,
            alt_major_seed=ALT_MAJOR_SEED,
        ),
        reference_fasta=str(fasta),
        missingness=symbols["MissingnessStep"](
            output_path=str(masked),
            variant_rate=MISSINGNESS_VARIANT_RATE,
            sample_rate=MISSINGNESS_SAMPLE_RATE,
            seed=MISSINGNESS_SEED,
        ),
    )
    result = symbols["simulate_cohort_to_roar"](config)
    if result.individuals != expected_samples:
        raise GenotypeSourceFailed(
            f"simulation reported {result.individuals} individuals, expected {expected_samples}"
        )
    dataset = Path(result.dataset_path)
    unmasked_path = Path(result.ingest.output_path)
    rows = _read_roar_rows(dataset)
    unmasked_rows = _read_roar_rows(unmasked_path)
    if not rows:
        raise GenotypeSourceFailed("simulation wrote no rows")
    if len(unmasked_rows) != len(rows):
        raise GenotypeSourceFailed(
            f"masked dataset has {len(rows)} rows, unmasked ingest has {len(unmasked_rows)}"
        )
    for index, row in enumerate(rows):
        unmasked = unmasked_rows[index]
        if (
            row["variant_id"] != unmasked["variant_id"]
            or row["chrom"] != unmasked["chrom"]
            or row["pos"] != unmasked["pos"]
        ):
            raise GenotypeSourceFailed(
                f"masked row {index} {row['variant_id']} does not match unmasked "
                f"{unmasked['variant_id']}"
            )
        row["unmasked_dosages"] = unmasked["dosages"]
    sample_ids = rows[0]["sample_ids"]
    if not isinstance(sample_ids, tuple) or len(sample_ids) != expected_samples:
        raise GenotypeSourceFailed(f"sample id count is not {expected_samples}")

    named = _swapped_ids(rows)
    alignment = result.ingest.alignment
    reported = (
        0 if alignment is None else int(alignment.kept_by_status.get("Swapped", 0))
    )
    if reported != len(named):
        raise GenotypeSourceFailed(
            f"alignment report says {reported} swapped rows, "
            f"encoded_allele_is_alt marks {len(named)}"
        )
    swapped_ids = set(named)

    causal_index = _find_causal(rows, causal_position(trees))
    rows, missing_index = _retain_one_missing_site(rows, causal_index)
    missing_counts = [
        sum(dosage is None for dosage in row["dosages"])
        if isinstance(row["dosages"], tuple)
        else 0
        for row in rows
    ]
    roles = ["background"] * len(rows)
    roles[causal_index] = CAUSAL_ROLE
    if missing_index is not None and missing_index != causal_index:
        roles[missing_index] = "missing"
    elif missing_index == causal_index:
        roles[causal_index] = CAUSAL_ROLE
    reference_swapped = tuple(str(row["variant_id"]) in swapped_ids for row in rows)
    if any(reference_swapped):
        first = reference_swapped.index(True)
        if roles[first] == "background":
            roles[first] = REFERENCE_SWAPPED_ROLE

    chroms = tuple(str(row["chrom"]) for row in rows)
    per_chrom: dict[str, int] = {}
    for chrom in chroms:
        per_chrom[chrom] = per_chrom.get(chrom, 0) + 1
    for chrom in CHROMS:
        count = per_chrom.get(chrom, 0)
        if count <= BLOCK_SIZE:
            raise GenotypeSourceFailed(
                f"{chrom} has {count} variants, which is not greater than "
                f"block size {BLOCK_SIZE}; a block boundary would not exist"
            )

    matrix = GenotypeMatrix(
        sample_ids=sample_ids,
        chroms=chroms,
        positions=tuple(int(row["pos"]) for row in rows),
        refs=tuple(str(row["ref"]) for row in rows),
        alts=tuple(str(row["alt"]) for row in rows),
        dosages=tuple(
            row["dosages"] for row in rows if isinstance(row["dosages"], tuple)
        ),
        roles=tuple(roles),
        reference_swapped=reference_swapped,
        causal_index=causal_index,
    )
    manifest = {
        "n_samples": matrix.n_samples,
        "n_sites": matrix.n_sites,
        "per_chrom": per_chrom,
        "block_size": BLOCK_SIZE,
        "causal_variant_id": matrix.variant_id(causal_index),
        "missing_variant_id": (
            None if missing_index is None else matrix.variant_id(missing_index)
        ),
        "missing_call_count": 0
        if missing_index is None
        else missing_counts[missing_index],
        "reference_swapped_variant_ids": list(named),
        "reference_swap_produced": bool(named),
        "dataset_path": str(dataset),
        "reference_fasta": str(fasta) if fasta.is_file() else None,
        "trees_path": str(trees),
        "alt_major_fraction": ALT_MAJOR_FRACTION,
        "alt_major_seed": ALT_MAJOR_SEED,
        "missingness_seed": MISSINGNESS_SEED,
        "missingness_variant_rate": MISSINGNESS_VARIANT_RATE,
        "missingness_sample_rate": MISSINGNESS_SAMPLE_RATE,
        "missingness_note": (
            "add_missingness masks per genotype, so the rate touches every site. "
            "The matrix keeps the mask on one non-causal site (the row with the "
            "most masked calls) and restores every other row from the unmasked "
            "ingest. The kept mask is the simulation seed, not a hand edit."
        ),
        "individuals_reported": result.individuals,
        "reference_used": result.ingest.reference_used,
        "realised_alt_major_fraction": (
            None
            if result.reference is None
            else result.reference.realised_alt_major_fraction
        ),
        "alt_major_positions": (
            None
            if result.reference is None
            else result.reference.tally.alt_major_positions
        ),
    }
    return CohortGenotypes(
        matrix=matrix,
        dataset_path=str(dataset),
        reference_fasta=str(fasta) if fasta.is_file() else None,
        swapped_variant_ids=tuple(named),
        missing_site_index=missing_index,
        manifest=manifest,
    )


def _find_causal(rows: list[dict[str, object]], position: int) -> int:
    matches = [
        index
        for index, row in enumerate(rows)
        if int(row["pos"]) == position and str(row["chrom"]) in {"chr1", "1"}
    ]
    if len(matches) != 1:
        raise GenotypeSourceFailed(
            f"expected one chr1 site at the planted causal position {position}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _retain_one_missing_site(
    rows: list[dict[str, object]], causal_index: int
) -> tuple[list[dict[str, object]], int]:
    """Keep injected missingness on one non-causal site. Restore the rest.

    ``add_missingness`` draws per genotype, so a positive rate touches every
    site. The cohort contract is one site with seeded missingness. The kept
    site is the non-causal row with the most masked calls; ties take the
    earliest row. Every other row, including the causal site, is restored
    from ``unmasked_dosages``, which ``load`` copies off the ingest dataset
    before the mask pass. Dosages are not otherwise rewritten.
    """
    counts = [
        sum(dosage is None for dosage in row["dosages"])
        if isinstance(row["dosages"], tuple)
        else 0
        for row in rows
    ]
    candidates = [
        index
        for index in range(len(rows))
        if index != causal_index and counts[index] > 0
    ]
    if not candidates:
        raise GenotypeSourceFailed(
            "seeded missingness produced no masked call on a non-causal site. "
            "The refresh does not invent a mask."
        )
    kept = max(candidates, key=lambda index: (counts[index], -index))
    restored: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        if index == kept:
            restored.append(row)
            continue
        unmasked = row.get("unmasked_dosages")
        if not isinstance(unmasked, tuple):
            raise GenotypeSourceFailed(
                "cannot restore masked calls without the unmasked dosage row"
            )
        current = row["dosages"]
        if not isinstance(current, tuple) or len(current) != len(unmasked):
            raise GenotypeSourceFailed("masked and unmasked dosage lengths differ")
        rewritten = dict(row)
        rewritten["dosages"] = unmasked
        restored.append(rewritten)
    return restored, kept


def write_manifest(path: Path, cohort: CohortGenotypes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cohort.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=Path, default=DEFAULT_TREES)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="where to write the genotype manifest (default: work/cohort_manifest.json)",
    )
    args = parser.parse_args(argv)
    try:
        cohort = load(args.trees, args.work)
    except GenotypeSourceFailed as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    manifest = args.manifest or (args.work / MANIFEST_NAME)
    write_manifest(manifest, cohort)
    print(
        f"genotypes: {cohort.matrix.n_sites} sites, "
        f"swap={cohort.swapped_variant_ids or 'none'}, "
        f"missing_site={cohort.missing_site_index}, manifest={manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
