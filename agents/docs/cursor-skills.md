# Cursor agent skills (empiroar)

Project skills live in `.cursor/skills/`. Cursor loads them automatically for anyone working in this repository.

## empiroar-pr

**Path:** `.cursor/skills/empiroar-pr/`

Prepares a merge-ready PR for **empiroar**:

1. Link GitHub issues (`Closes #NNN`)
2. Rebase/scope check against `main`
3. `cargo fmt --all`, `cargo test` (+ `pyo3-empiroar` when relevant)
4. `just py-format` / `just py-format-check`, targeted `pytest tests/empiroar`
5. pyo3 stub/schema alignment when CLI or Python API changed
6. Rich PR body: problem, solution, before/after (mermaid when a boundary moves, a snippet otherwise), a worked behavior example, benchmarks, test plan
7. `gh pr create` for one PR; `gh stack` when a later slice depends on earlier unmerged work

**Template:** `.cursor/skills/empiroar-pr/pr-template.md`

### Related skills (PR workflow)

| Phase | Skill | Notes |
|-------|-------|-------|
| Before open | **split-to-prs** | Split unrelated work into digestible PRs a subagent can own alone |
| Before open (reference convert) | **plink-reference-oracle** | PLINK 1.9 oracle on synthetic alignment fixtures |
| Before open (trees convert) | **trees-reference-oracle** | tskit oracle on synthetic msprime fixtures; needs a `--features trees` binary |
| Before open (meta) | **meta-reference-oracle** | 50-digit reference and PLINK 1.9 `--meta-analysis` oracle, in-crate and end to end through the CLI |
| Open PR | **empiroar-pr** | This repo's skill |
| After open | **babysit** | CI, comments, conflicts until merge-ready |
| Not for PR opens | **automate**, **create-skill**, **migrate-to-skills** | Automations, skill authoring, rule migration |

Typical flow: `split-to-prs` → **empiroar-pr** → `babysit`. Dependent slices register with `gh stack` inside empiroar-pr; independent slices each open off `main`.

## plink-reference-oracle

**Path:** `.cursor/skills/plink-reference-oracle/`

Runs [`tests/plink_reference_oracle/run_oracle.sh`](../../tests/plink_reference_oracle/run_oracle.sh) against **PLINK 1.9**:

- Synthetic SNV/indels/multiallelic fixtures + indexed FASTA
- empiroar convert (with/without `--reference`) → roar → `--to plink`
- Validates `conversion_report.json`, BIM/BED round-trip, PLINK `--freq`

Use when the branch touches reference alignment or PLINK export and the user wants PLINK cross-check.

```bash
export PLINK=/path/to/plink
bash tests/plink_reference_oracle/run_oracle.sh
```

## trees-reference-oracle

**Path:** `.cursor/skills/trees-reference-oracle/`

Runs [`tests/trees_reference_oracle/run_oracle.py`](../../tests/trees_reference_oracle/run_oracle.py) against **tskit**:

- Synthetic msprime fixtures, written out with tskit's own `write_vcf`
- `convert --from vcf` on that VCF vs. empiroar's tree-sequence reader on the same `.trees` file
- Compares sample order, variant rows, storage orientation and genotype bitmaps

Use when the branch touches `crates/empiroar-trees/`, `trees_ingest`, or `--from trees`.

`--from trees` is behind a non-default cargo feature, and a default build refuses it
at dispatch rather than failing to parse. Build the binary yourself:

```bash
uv pip install msprime   # GPLv3 fixture generator, deliberately not in uv.lock
cargo build -p empiroar-cli --bin empiroar --features trees
uv run --no-project python tests/trees_reference_oracle/run_oracle.py \
  --empiroar target/debug/empiroar
```

The reference implementation is a Python library rather than a binary on `PATH`, so the
run reports `SKIPPED` when `msprime` is unimportable. A skip is not a pass: an
all-skipped run exits non-zero unless `--allow-all-skipped` is passed.

## meta-reference-oracle

**Path:** `.cursor/skills/meta-reference-oracle/`

Runs the meta-analysis oracle in three layers:

- In-crate Tier 1/2/3 gates (`cargo test -p empiroar-gwas --lib -- meta::plink_oracle mp_reference`), which CI runs
- The PLINK `--meta-analysis` probe and the fixture generators' `--check` under `tests/meta_reference_oracle/`
- [`tests/meta_reference_oracle/run_oracle.py`](../../tests/meta_reference_oracle/run_oracle.py): `empiroar meta` on a synthetic GWAS Parquet tree, every written row vs a 50-digit reference and vs PLINK 1.9 print-exact

Use when the branch touches `crates/empiroar-gwas/src/meta/**`, `stats.rs`, or the meta CLI args.

```bash
cd tests/meta_reference_oracle
uv run run_oracle.py --empiroar ../../target/debug/empiroar
```

No PLINK on `PATH` skips Tier 2 of the end-to-end run; Tier 1 still runs, and
the run exits non-zero unless `--allow-skip` is passed. An explicit `--plink` /
`PLINK_BIN` that does not resolve, or a PLINK that is not 1.9, is a hard error.

## Adding another empiroar skill

1. Create `.cursor/skills/<kebab-name>/SKILL.md` with `name` and `description` frontmatter.
2. Keep `SKILL.md` under ~500 lines; use sibling files for templates.
3. List it in this file; survey built-in skills in the new skill's description if scope overlaps.
4. Do not write to `~/.cursor/skills-cursor/` (Cursor-managed).

## Built-in Cursor skills

Under `~/.cursor/skills-cursor/`. PR-adjacent: **split-to-prs**, **babysit**. Meta: **create-skill**, **migrate-to-skills**, **create-rule**. Other: **automate**, **canvas**, **loop**, **shell**, **sdk**, etc.
