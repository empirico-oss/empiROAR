# ld_variant_set

End-to-end exercise of every `empiroar ld` emission mode against a synthetic
roar dataset, driven through the CLI with `subprocess`. It is both a runnable
demonstration (prints emitted pair counts per mode) and a regression suite.

## What it covers

The fixture is four chr1 variants: a near cluster at 1000/1100/1200 bp and one
variant 5 Mb away at 5001000 bp. That layout makes the sliding-window modes and
the window-bypassing `--variant-set` mode produce visibly different pair sets.

| Mode | Flags | Expected |
|------|-------|----------|
| all-by-all in window | `--all-by-all --window-kb 1` | 3 near pairs (bugfix: `--all-by-all` alone) |
| all-by-all in window, r2-gated | `--r2 0.5 --window-kb 1` | subset of near pairs |
| index variant in window | `--all-by-all --index-variant V1100 --window-kb 1` | 2 pairs touching V1100 |
| single pair | `--all-by-all --variant-set V1000,V1200` | exactly 1 pair |
| all-by-all among set | `--all-by-all --variant-set V1000,V1100,V1200` | 3 within-set pairs |
| set restricted by r2 | `--r2 0.5 --variant-set ...` | subset of near pairs |
| set restricted by D' | `--window-dprime 0.5 --variant-set ...` | subset of near pairs |
| index-vs-set | `--all-by-all --index-variant V1000 --variant-set V1100,V1200` | 2 anchor-vs-set pairs |
| far-apart set (window bypass) | `--all-by-all --window-kb 1 --variant-set V1000,VFAR` | the 5 Mb pair still emitted |

The last mode is contrasted with a plain window scan that (correctly) omits the
far pair, proving the set mode is what rescues it.

## Running

Build the CLI first, then run the suite. Pass `-s` to see the per-mode pair
counts printed:

```bash
cargo build -p empiroar
uv run --project tests/end_to_end_tests/ld_variant_set pytest -s \
    tests/end_to_end_tests/ld_variant_set
```

The suite locates the CLI via `$EMPIROAR_BIN` or `target/debug/empiroar`, and
skips (does not fail) when neither is available.
