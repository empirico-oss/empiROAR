## Cursor Cloud specific instructions

### Environment overview

Empiroar is a Rust workspace (3 crates) with Python bindings. On x86_64 Linux it requires Intel MKL for BLAS.

### Where the install script lives

Cloud agent environment setup is defined in the repo:

| File | Role |
|------|------|
| `.cursor/environment.json` | Cursor config; `install` runs on each agent start (idempotent) |
| `scripts/cursor-cloud-install.sh` | System deps, MKL, uv, `uv sync`, `cargo fetch` |

Cursor resolves config in this order: **repo `.cursor/environment.json`** → personal saved environment → team saved environment. A repo-level `environment.json` overrides dashboard-only scripts such as `/tmp/cursor/async-install/install-user.sh`.

In Cursor docs, the dashboard **update command** is the `install` field in `environment.json`. There is no separate update script file in this repo; dependency refresh is the tail of `cursor-cloud-install.sh` (`uv sync`, `cargo fetch`).

To change cloud setup, edit `scripts/cursor-cloud-install.sh` and/or `.cursor/environment.json`, then commit. Clear or disable conflicting install commands in the Cloud Agents dashboard if a personal environment still overrides the repo config.

`cursor-cloud-install.sh` validates the Intel apt GPG keyring (non-empty and importable), retries downloads with `curl`, and continues with `uv sync` / `cargo fetch` when MKL install fails. Pass `--skip-mkl` to skip Intel apt MKL entirely. If a prior MKL step left a corrupt keyring, remove it before retrying: `sudo rm -f /usr/share/keyrings/oneapi-archive-keyring.gpg`.

### Before building or running

Source the Intel oneAPI environment so MKL libraries are on the linker search path:

```bash
source /opt/intel/oneapi/setvars.sh 2>/dev/null
```

This must be done in every new shell session before `cargo build`, `cargo test`, or running the binary.

### Key commands

All standard dev commands are in `.justfile`. The important ones:

| Task | Command |
|------|---------|
| Build (debug) | `cargo build` or `just build` |
| Test | `cargo test` or `just test` |
| Lint | `cargo clippy` and `cargo fmt --check` |
| Python bindings dev build | `just py-dev` |
| Python tests | `just py-test` |
| Run binary | `cargo run -- <subcommand>` or `just run -- <subcommand>` |

### Build caveats

- Use `-j 2` for `cargo build`/`cargo test` if you encounter OOM during linking. MKL static linking is memory-intensive. With 15 GB RAM and 4 cores, `-j 2` is safe.
- Never use `--release` for local dev; the workspace has `lto = "thin"` and `codegen-units = 1` in the release profile, making release builds very slow and memory-hungry.
- `just py-pyright` uses a dev-profile maturin build when the extension must be rebuilt; prefer `just py-dev` first so pyright does not trigger a compile during type-checking.

### Network / install fallbacks

`uv` is installed from PyPI (`pip3 install --user uv`), not the astral.sh script. The astral.sh installer redirects to `releases.astral.sh`, which is not on the cloud-agent egress allowlist, so it fails the TLS handshake with `SSL_ERROR_SYSCALL` on every build. PyPI serves the same Astral-published binaries. The script still falls back to astral.sh when `pip3` or PyPI is unavailable, and retries with `--break-system-packages` on images that ship a PEP 668 `EXTERNALLY-MANAGED` marker.

To make the astral.sh path usable again, add `releases.astral.sh` (or `*.astral.sh`) to the environment's egress allowlist; `astral.sh` alone is not sufficient because the download is served from the subdomain.

If `apt.repos.intel.com` is unreachable (TLS/`SSL_ERROR_SYSCALL`), MKL install is skipped with a warning. Rust builds still work without system MKL: Linux x86_64 links `intel-mkl-static` from crates.

Ensure `export PATH="$HOME/.local/bin:$PATH"` in shells that need `uv` directly.

### Pre-existing test failure

The test `genetic_entity_repo::tests::row_filter_pushdown_skips_non_matching_row_decodes` fails on `main`. This is a known pre-existing issue, not caused by environment setup.

### E2E integration tests

The real-data E2E suite runs outside this repository; no in-repo test needs S3 credentials.

### Optional tools (install on demand)

Bun is not part of the core dev environment and is not required for build, test, or lint in this repo. Install it only when a task explicitly needs it:

```bash
curl -fsSL https://bun.sh/install | bash
export PATH="$HOME/.bun/bin:$PATH"
```

Do not add bun to the VM install script; use the commands above in the session where it is needed.
