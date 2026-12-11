# VCF ingest fixtures

A three-shard synthetic cohort for `empiroar convert --from vcf`, small enough to
read by eye and kept as **plain uncompressed VCF** so a diff is reviewable. The
bgzipped and BCF paths are covered by `crates/empiroar-vcf/tests/`, which
generates its own fixtures at runtime; these exist for the CLI and testkit
surfaces, where a committed file is easier to point a catalog alias at.

All three shards declare the same four samples in the same order — that is the
sharded-cohort contract, and the planner refuses the set outright if it is
broken. Their `(chrom, pos)` spans are disjoint, which is the other invariant.

| Shard | What it exercises |
|---|---|
| `cohort.chr21.part1.vcf` | `GT` only: hom-ref, het, hom-alt, fully missing, phased (`0\|1`), a 2-ALT site, an insertion, a deletion |
| `cohort.chr21.part2.vcf` | A second shard of the *same* chromosome, so ordinals concatenate across shards. An imputed shard: every record carries `GT:DS:GP`, with `DS` the expected dosage under `GP`. Includes `DS` exactly on the shared window edges at distance 0.5 (0.5, 1.5) and just past them, and a flat `GP` posterior below the 0.9 floor |
| `cohort.chr22.part1.vcf` | A second chromosome, plus a 3-ALT site that splits into three rows |

Every header declares `GT`, `DS` and `GP`, so the glob needs `--hard-calls`.
`--hard-calls file` reads `GT` from every record of every shard. `probability`
and `dosage` are refused for the glob before anything is written, because the
records of `part1` and `chr22` carry only `GT`. `part2` alone converts under
any of the three rules.

Two deliberate properties of `part2` worth not "fixing":

- `chr21:20003` sample `NA0004` carries `GP=0.34,0.33,0.33`. Its argmax is
  hom-ref, but no posterior reaches 0.9, so under `--hard-calls probability`
  the call is **missing**. Raising those numbers would delete the only coverage
  of the floor here.
- `chr21:20002` carries `DS` at 0.50 and 1.50, which under
  `--hard-calls dosage --hard-call-max-dosage-distance 0.5` sit on two windows
  each and are called het, and 0.49 and 1.51, just past them.

Emitted rows are not lines: the 2-ALT and 3-ALT sites split, so the cohort's 12
VCF records become 15 ROAR rows — 6 from `chr21` part 1, 4 from part 2, 5 from
`chr22` — which is also the `total_entity_count` a convert of this glob writes.
