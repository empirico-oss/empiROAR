# PLINK 1.9 IVW reference fixture (quantitative)

Inputs and observed output of PLINK 1.9 `--meta-analysis + qt report-all`
for the fixed-effect and DerSimonian-Laird aggregators. Consumed by
`src/meta/plink_oracle_tests.rs`:

```bash
cargo test -p empiroar-gwas --lib meta::plink_oracle -- --nocapture
```

The binary (`OR`) fixture is under [`binary/`](binary/README.md), and the
50-digit reference is under [`mp/`](mp/README.md).

## Files

| File | Contents |
| --- | --- |
| `cohort1.assoc` .. `cohort6.assoc` | `CHR SNP BP A1 A2 TEST NMISS BETA SE L95 U95 STAT P`; `BETA` and `SE` are exact decimals of `f32`-exact dyadic rationals |
| `plink.meta` | PLINK's report on those six files (Tier 2) |
| `plink_readback.json` | per variant: PLINK's fixed- and random-effects doubles, the probe run, the probe-recovered fixed-effect SE, and the exact rational values (Tier 3) |
| `manifest.json` | PLINK version, seed, case classes and the PLINK command for every run |

There are 204 variants. `N` runs from 1 to 6 with varied cohort presence.
The case classes are:

- homogeneous and heterogeneous;
- SE spreads up to `1e4`;
- `|z|` large enough that PLINK prints `P` as subnormal or `0`;
- a zero pooled beta and identical betas;
- an exact 5th-decimal tie;
- two pooled betas `4e-14` from a 5th-decimal midpoint, which PLINK prints
  half-even (`0.0312`, `-0.0000`) instead of correctly rounded;
- `|BETA|` above `1e5`.

## How the doubles are read back

PLINK prints `BETA` with four decimals. Scaling every input beta and SE by
`2^60` scales the pooled beta by exactly `2^60`, because power-of-two
scaling commutes with every rounding. From `1e5` PLINK prints the scaled
value as correctly rounded `%.4f`, so the text determines the double whenever
its spacing exceeds `1e-4`. The generator checks the readback against a second run at
`2^64`.

A seventh probe cohort `(b_p, s_p)` (powers of two) moves the pooled beta to
`beta'`. Then `sum(w) = w_p (b_p - beta') / (beta' - beta)` recovers the
weight sum, hence the fixed-effect SE PLINK pooled with. The random-effects
SE has no such probe, because the probe changes `tau2`. It is gated from
`P(R)` instead.

## Regeneration

Do **not** edit these files by hand. Regenerate everything with:

```bash
uv run tests/meta_reference_oracle/refresh_plink_reference.py [--plink PATH]
uv run tests/meta_reference_oracle/refresh_plink_reference.py --check
```

The output is deterministic. Before trusting a new PLINK build, run
`tests/meta_reference_oracle/measure_plink_meta_precision.py`: it re-asserts
the printer and parsing behaviour the gates rely on. See
[`tests/meta_reference_oracle/README.md`](../../../../tests/meta_reference_oracle/README.md).

## Contract for the consumer

The oracle re-parses the `.assoc` text into `MetaContribution`s and asserts
that each value is exact in `f32`. It does not read betas from a sidecar.
PLINK parsed the same strings as correctly rounded doubles, so both tools
pool identical numbers. `plink_readback.json` supplies only PLINK's outputs
and the exact references.
