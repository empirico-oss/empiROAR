# Multiprecision IVW meta reference

`expected.json` holds 50-digit reference values for the fixed-effect and
DerSimonian-Laird random-effects aggregators. Each value is written to 30
significant digits. The values cover 62 synthetic cases whose per-cohort
inputs are exact dyadic rationals. The file is consumed by
`src/meta/mp_reference_tests.rs`.

The file comes from
[`tests/meta_reference_oracle/refresh_mp_reference.py`](../../../../../tests/meta_reference_oracle/README.md),
which uses exact rationals plus mpmath. It uses only published formulas and
does not read PLINK source. The header records the generator, the seed, the
mpmath version and the formulas.

Do **not** edit the file by hand. Regenerate it with
`uv run tests/meta_reference_oracle/refresh_mp_reference.py`, and confirm it
is current with `--check`.
