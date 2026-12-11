# Hail fixtures

All files here are synthetic. None of them come from a real dataset.

- `table.json.gz`, `rows.json.gz`, `globals.json.gz`: Hail 0.2 table metadata in
  the SAIGE exome-results layout. The schema and codec specs match what Hail
  writes. The 198 partition bounds are made-up loci (1 Mb apart, 8-9 partitions
  per contig on chr1-22 and chrX) with placeholder alleles. Each partition count
  is 1000.
- `hail-pin/`: a two-row table written by Hail, with rows at chr1:100 and chr2:200.

The phenotype id `1740555` is a test label used throughout the crate's tests.
