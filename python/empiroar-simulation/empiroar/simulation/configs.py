"""Typed configurations, mirroring the Rust config structs field for field.

Each Rust config carries ``#[serde(default, deny_unknown_fields)]``, so these
dataclasses' field *names* are the wire format and a name that drifts is
rejected by the binary with the offending key and its line number rather than
being silently ignored. That is the whole reason the wrapper sends a JSON
document instead of flags: a flag the binary does not know is a usage error a
caller can see, but a flag it renamed is a run configured differently from what
was asked for.

Defaults are restated here rather than left out of the document. Sending the
full object means the JSON a caller can print with
:meth:`ReferenceFromTreeConfig.to_json_dict` is exactly what the binary ran, so
a run reproduced by hand from that file is the same run; omitting a field and
relying on the Rust default would make the two agree only as long as the two
defaults agree.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Union

# `chr1` when no layout is given, matching `empiroar_trees::plan::DEFAULT_CHROM`.
DEFAULT_CHROM = "chr1"
# `plan::policy::DEFAULT_ALT_MAJOR_FRACTION` / `DEFAULT_ALT_MAJOR_SEED`.
DEFAULT_ALT_MAJOR_FRACTION = 0.01
DEFAULT_ALT_MAJOR_SEED = 0x5A17_4D41_4A4F_5200
# `pipeline::missingness::DEFAULT_MISSINGNESS_SEED`.
DEFAULT_MISSINGNESS_SEED = 0x4D49_5353_494E_4700


class AlleleLabelling(str, enum.Enum):
    """What to do with allele states that are not single nucleotides.

    No state is one under a binary mutation model (``0``/``1``), which is why
    this is a policy and not an internal fixup.
    ``REQUIRE_NUCLEOTIDE`` is the default: relabelling invents REF and ALT —
    deterministic but positional rather than biological, and indistinguishable
    from real labels once they are in a dataset — so a cohort that cannot be
    labelled honestly is refused rather than quietly rewritten.
    ``RELABEL_NON_NUCLEOTIDE`` is for a caller who knowingly ran a binary model
    and wants labels anyway.

    The values are the serde spellings, and the Rust CLI's
    ``--trees-allele-labelling`` parser accepts exactly the same two strings.
    """

    REQUIRE_NUCLEOTIDE = "require-nucleotide"
    RELABEL_NON_NUCLEOTIDE = "relabel-non-nucleotide"


class ReferenceUnalignedVariants(str, enum.Enum):
    """What to do with a row the reference matches neither allele of.

    ``empiroar-core``'s policy, not this package's; the values are its serde
    spellings.
    """

    KEEP = "keep"
    DROP = "drop"


@dataclass(frozen=True, slots=True)
class SingleChrom:
    """One chromosome spanning the whole tree-sequence coordinate space.

    ``name`` is canonicalised by the binary (``1`` becomes ``chr1``), because the
    generated ``.fai`` is rejected by the reference reader if the contig is not
    named like a real chromosome.
    """

    name: str = DEFAULT_CHROM

    def to_json_dict(self) -> dict[str, object]:
        return {"kind": "single", "name": self.name}


@dataclass(frozen=True, slots=True)
class ChromSpec:
    """Explicit breakpoints, ``NAME:START-END[,...]``, in tree-sequence coordinates.

    Labels must already be canonical. The binary does not rewrite them: finding
    the labels inside a spec means parsing it, and a second spec parser that
    disagreed with the real one about where a name ends is a worse failure than
    an uncanonical label, which the real parser already rejects by name.
    """

    spec: str

    def to_json_dict(self) -> dict[str, object]:
        return {"kind": "spec", "spec": self.spec}


# The two forms of `empiroar_trees::plan::ChromLayout`, which is an internally tagged serde
# enum. Modelled as a union of two dataclasses rather than one dataclass with a
# `kind` discriminator and two optional payloads, so a layout that names neither
# a chromosome nor a spec -- or both -- cannot be constructed.
ChromLayout = Union[SingleChrom, ChromSpec]


@dataclass(frozen=True, slots=True)
class PlanPolicy:
    """The values that decide a plan, and therefore the plan fingerprint.

    Both passes of the reference workflow must be given the same policy: the
    binary compares fingerprints and treats a mismatch as an error, never as a
    warning, because a reference written under one policy and a dataset written
    under another are silently misaligned rather than visibly broken.
    """

    # Refuses a site whose states are not single nucleotides. A tree sequence
    # authored with a binary mutation model needs ``RELABEL_NON_NUCLEOTIDE`` set
    # explicitly; see :class:`AlleleLabelling`.
    allele_labelling: AlleleLabelling = AlleleLabelling.REQUIRE_NUCLEOTIDE
    # Target fraction of positions written alt-major in the synthetic reference,
    # so the alignment path produces genuinely swapped rows. 0.0 disables it.
    alt_major_fraction: float = DEFAULT_ALT_MAJOR_FRACTION
    # Fixed by default, so an unseeded run is still reproducible.
    alt_major_seed: int = DEFAULT_ALT_MAJOR_SEED

    def to_json_dict(self) -> dict[str, object]:
        return {
            "allele_labelling": self.allele_labelling.value,
            "alt_major_fraction": self.alt_major_fraction,
            "alt_major_seed": self.alt_major_seed,
        }


@dataclass(frozen=True, slots=True)
class WriteTuning:
    """Knobs that shape the written files rather than the data in them.

    ``None`` means "let the binary decide", and the binary's decision is not a
    constant: ``threads`` defaults to rayon's own default and also fixes the
    divisor the decode memory ceiling is split by, so pinning it changes reader
    memory as well as writer concurrency.
    """

    threads: int | None = None
    # Ignored by `trees_to_roar`, whose batch width is dictated by the decode
    # memory budget rather than by a row count.
    rows_per_batch: int | None = None
    batches_per_file: int | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "threads": self.threads,
            "rows_per_batch": self.rows_per_batch,
            "batches_per_file": self.batches_per_file,
        }


@dataclass(frozen=True, slots=True)
class ReferenceFromTreeConfig:
    """Pass one: a synthetic reference FASTA covering a tree sequence's sites."""

    trees_path: str
    # The `.fai` and the JSON plan report are derived from this path rather
    # than named separately, so a reader cannot be pointed at an index
    # describing a different FASTA.
    fasta_path: str
    chroms: ChromLayout = field(default_factory=SingleChrom)
    policy: PlanPolicy = field(default_factory=PlanPolicy)
    # Explicit ``runtime.storage_workers`` override, consumed by the extension
    # as the explicit tier of the same settings layering the stable extension
    # uses (``explicit > env > YAML > derived``). ``None`` and legacy zero run
    # under the process's selected budget. A positive override is honored and
    # an overflowing count is refused by name before work.
    storage_workers: int | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "trees_path": self.trees_path,
            "fasta_path": self.fasta_path,
            "chroms": self.chroms.to_json_dict(),
            "policy": self.policy.to_json_dict(),
            "storage_workers": self.storage_workers,
        }


@dataclass(frozen=True, slots=True)
class TreesToRoarConfig:
    """Pass two: the tree sequence written as a ROAR dataset."""

    trees_path: str
    output_path: str
    chroms: ChromLayout = field(default_factory=SingleChrom)
    policy: PlanPolicy = field(default_factory=PlanPolicy)
    # A FASTA written by `reference_from_tree`, under the same `policy`. Omitting
    # it writes a Tier C dataset whose REF/ALT labels are the decoder's
    # provisional ones.
    reference_fasta: str | None = None
    unaligned_variants: ReferenceUnalignedVariants = ReferenceUnalignedVariants.KEEP
    # Decode memory ceiling in bytes, divided across the readers to size a batch.
    memory_ceiling_bytes: int | None = None
    tuning: WriteTuning = field(default_factory=WriteTuning)
    description: str | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "trees_path": self.trees_path,
            "output_path": self.output_path,
            "chroms": self.chroms.to_json_dict(),
            "policy": self.policy.to_json_dict(),
            "reference_fasta": self.reference_fasta,
            "unaligned_variants": self.unaligned_variants.value,
            "memory_ceiling_bytes": self.memory_ceiling_bytes,
            "tuning": self.tuning.to_json_dict(),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class AddMissingnessConfig:
    """Pass three: a ROAR dataset rewritten with a seeded missingness mask."""

    input_path: str
    # Must differ from `input_path`: the output is cleared before it is written,
    # so masking in place would delete the input.
    output_path: str
    variant_rate: float
    # The two rates combine as `1 - (1 - variant_rate)(1 - sample_rate)`; leaving
    # this at 0 gives exactly the uniform per-variant model.
    sample_rate: float = 0.0
    seed: int = DEFAULT_MISSINGNESS_SEED
    tuning: WriteTuning = field(default_factory=WriteTuning)
    description: str | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "variant_rate": self.variant_rate,
            "sample_rate": self.sample_rate,
            "seed": self.seed,
            "tuning": self.tuning.to_json_dict(),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class MissingnessStep:
    """The mask pass as the orchestrator configures it.

    Separate from :class:`AddMissingnessConfig` because the orchestrator supplies
    the input path itself -- it is the dataset pass two just wrote -- and a
    caller who could also name it could name a different one, which would make
    ``SimulateCohortResult.dataset_path`` a guess.
    """

    output_path: str
    variant_rate: float
    sample_rate: float = 0.0
    seed: int = DEFAULT_MISSINGNESS_SEED

    def to_json_dict(self) -> dict[str, object]:
        return {
            "output_path": self.output_path,
            "variant_rate": self.variant_rate,
            "sample_rate": self.sample_rate,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class SimulateCohortConfig:
    """All three passes over one shared plan.

    The reason to prefer this over calling the passes in sequence: the binary
    builds the plan once and hands the same one to the reference pass and the
    ingest, so the two cannot disagree about positions or REF/ALT labelling. Run
    separately, the ingest re-derives the plan and the fingerprint check becomes
    load-bearing.
    """

    trees_path: str
    output_path: str
    chroms: ChromLayout = field(default_factory=SingleChrom)
    policy: PlanPolicy = field(default_factory=PlanPolicy)
    # Setting this runs pass one and aligns pass two against what it wrote.
    reference_fasta: str | None = None
    unaligned_variants: ReferenceUnalignedVariants = ReferenceUnalignedVariants.KEEP
    # Setting this runs pass three.
    missingness: MissingnessStep | None = None
    memory_ceiling_bytes: int | None = None
    tuning: WriteTuning = field(default_factory=WriteTuning)
    description: str | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "trees_path": self.trees_path,
            "output_path": self.output_path,
            "chroms": self.chroms.to_json_dict(),
            "policy": self.policy.to_json_dict(),
            "reference_fasta": self.reference_fasta,
            "unaligned_variants": self.unaligned_variants.value,
            "missingness": (
                None if self.missingness is None else self.missingness.to_json_dict()
            ),
            "memory_ceiling_bytes": self.memory_ceiling_bytes,
            "tuning": self.tuning.to_json_dict(),
            "description": self.description,
        }
