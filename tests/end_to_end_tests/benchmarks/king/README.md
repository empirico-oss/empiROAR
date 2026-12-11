# KING pair microbench (dense vs hybrid)

In-memory timing of the KING-robust pair accumulators
(`DenseAccumulator` and `HybridAccumulator` via `PairCountAccumulator` in
`crates/empiroar-genetic-utils`). This compares the dense O(n²) loop to
the results-neutral hybrid (sparse inclusion-exclusion when a variant's
dominant hom or missing class leaves at most `n/20` non-common samples).
It does not run the CLI, does not read Roar on disk, and does not change
the estimator.

For each grid cell both paths run on the same in-memory variants. Packed
`KingCounts` are asserted equal; `notes` includes `equal=yes` when they
match. `accumulate_ms` is the `accumulate_variant` loop; `fold_ms` is
`finish()` (dense finish is nearly 0; hybrid fold merges signed counts).

Numbers are machine-specific. Do not treat a row in
`baselines/empiroar_history.tsv` as a portable SLA.

## Grid

| Parameter | Values |
|---|---|
| `n_samples` | 500, 1000, 2000, and 4000 only at `rare_fraction=0.9` |
| `n_variants` | 8192 |
| `rare_fraction` | 0.0 (all dense-ish), 0.9 (90% of variants have 1–5 non-ref carriers) |
| `path` | `dense` or `hybrid` |
| `threads` | 1 (both accumulators are serial) |

`n_samples=4000` × `rare_fraction=0.0` is skipped: that cell is almost
entirely dense residual (~5 minutes on the first host) and would not
exercise the sparse route. The original dense baseline for that cell is
kept in `baselines/empiroar_history.tsv` (`git_sha=1460bc408f18`,
`accumulate_ms≈288860`).

`rare_fraction` only changes how genotypes are generated. The dense path
still runs the n×n pair loop for every variant. The hybrid path routes
qualifying hom-common / missing-common variants through O(k²)
inclusion-exclusion; others use the dense pair loop.

## Re-run

From the repo root, release profile (LTO, single codegen unit):

```bash
cargo run --release -p empiroar-genetic-utils --example king_pair_microbench --features king-bench
```

On memory-constrained hosts, pass `-j 2` to the cargo invocation.

Stdout is one TSV header plus two rows per grid cell (`dense` then
`hybrid`). The same rows are **appended** to
`baselines/empiroar_history.tsv`. Existing rows, including the original
eight dense baseline rows, are kept. Do not overwrite that file.

Columns: `git_sha`, `path`, `n_samples`, `n_variants`, `rare_fraction`,
`accumulate_ms`, `fold_ms`, `total_ms`, `threads`, `notes`
(`rustc=… target=… equal=yes`).

On the host that wrote the first dense rows (rustc 1.89.0,
x86_64-unknown-linux-gnu, `--release`), n=2000 was ~22–24 s and n=4000
dense was ~4–5 minutes per `rare_fraction`. The n=4000 jump is worse
than n², consistent with cache pressure on the packed pair buffer.
