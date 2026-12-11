"""Run-scoped ld-prune partition records.

One :class:`LdPrunePartition` names the three files a pruning run wrote for
one ``(sample set, chromosome)`` partition — or, on the cumulative reader,
the three files one partition holds for one part index. The paths are in the
existing PyArrow filesystem representation (absolute local paths; ``{bucket}/
{key}`` for remote), so they can be opened directly or scheme-qualified
through the reader that produced them.

Import the record from this module directly: it deliberately has no package
re-export, mirroring the other ``results.records`` modules' focused records.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LdPrunePartition:
    """The complete file set one ld-prune partition wrote.

    ``prune_in``/``prune_out``/``clusters`` are the ``prune.in``/``prune.out``/
    ``clusters.tsv`` members of one partition, in the PyArrow filesystem
    representation of the reader that produced the record. The partition
    values (``sample_set_id``, ``chrom``) are preserved verbatim — the
    project's Hive contract does not percent-encode them.

    Example:
        >>> from empiroar.results.records.ld_prune import LdPrunePartition
        >>> record = LdPrunePartition(
        ...     "all_samples", "chr1",
        ...     "/out/sample_set_id=all_samples/chrom=chr1/prune.in",
        ...     "/out/sample_set_id=all_samples/chrom=chr1/prune.out",
        ...     "/out/sample_set_id=all_samples/chrom=chr1/clusters.tsv",
        ... )
        >>> record.sample_set_id
        'all_samples'
    """

    sample_set_id: str
    chrom: str
    prune_in: str
    prune_out: str
    clusters: str
