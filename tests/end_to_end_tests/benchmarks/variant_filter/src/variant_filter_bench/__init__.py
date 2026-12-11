"""Synthetic throughput benchmark for ``empiroar variant-filter``.

Generates a synthetic PLINK fixture whose minor-allele-frequency spectrum mirrors
the UKB imputed panel (an overwhelming majority of rare variants that a MAF
threshold rejects), converts it to a ``.roar`` dataset once, then runs
``variant-filter`` across a sweep of thread counts with resource profiling. The
driver reports wall time, throughput (variants/s), and CPU utilisation so the
decode-ahead pipeline's multi-core scaling can be measured against a
single-thread baseline.
"""

from variant_filter_bench.plink_fixture import PlinkFixtureSpec, write_plink_fixture

__all__ = ["PlinkFixtureSpec", "write_plink_fixture"]
