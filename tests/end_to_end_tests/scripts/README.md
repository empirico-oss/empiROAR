# Tool installers

This directory holds installers for the external binaries that the in-repo
oracle and benchmark suites compare against. The real-data end-to-end suite and
the full-population benchmark scripts run outside this repository.

| Script | Installs |
|---|---|
| [install_plink1.9.sh](install_plink1.9.sh) | PLINK 1.9 into `tests/end_to_end_tests/external_bins/plink1.9/plink` |
| [install_remeta.sh](install_remeta.sh) | REMETA into `tests/end_to_end_tests/external_bins/remeta/remeta` |
| [install_plink.sh](install_plink.sh) | PLINK 2.0 into `tools/bin` |
| [install_gcta.sh](install_gcta.sh) | GCTA into `tools/bin` (library tree under `tools/gcta`) |
| [install_saige.sh](install_saige.sh) | SAIGE (`createSparseGRM.R`) into `tools/saige` |

Each script prints its resulting paths on completion.

[variant_source_fixtures.py](variant_source_fixtures.py) is not an installer: it builds
synthetic `ld-prune` output roots that cover every variant-source resolution case
(see its module docstring for usage).

## PLINK 1.9 binary (`install_plink1.9.sh`)

Resolution order for the PLINK 1.9 binary used by the in-repo suites:

1. `$PLINK_BIN` (must point to an executable file).
2. The checked-in binary at `tests/end_to_end_tests/external_bins/plink1.9/plink`.
3. `plink` on `$PATH` (legacy fallback).

[install_plink1.9.sh](install_plink1.9.sh) populates the checked-in binary:

```
tests/end_to_end_tests/scripts/install_plink1.9.sh           # idempotent (no-op if present)
tests/end_to_end_tests/scripts/install_plink1.9.sh --force   # re-download to upgrade
PLINK_URL=<custom-zip-url> tests/end_to_end_tests/scripts/install_plink1.9.sh
```

Default URLs target the August 2025 PLINK 1.9 build for macOS / Linux x86_64;
override via `PLINK_URL` to pin a different release.

## REMETA installer (`install_remeta.sh`)

Install REMETA into `tests/end_to_end_tests/external_bins/remeta/remeta`:

```bash
tests/end_to_end_tests/scripts/install_remeta.sh
tests/end_to_end_tests/scripts/install_remeta.sh --force
REMETA_URL=<binary-or-archive-url> tests/end_to_end_tests/scripts/install_remeta.sh
```

Installer behavior:

- Uses `REMETA_URL` when set.
- Otherwise constructs a platform URL from `REMETA_BASE_URL` +
  `REMETA_VERSION` (`v1.0.0` by default).
- Accepts `.tar.gz`, `.zip`, or direct binary URLs.
