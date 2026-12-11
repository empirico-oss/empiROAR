# empiroar – just recipes
# Default: build and test without --release (see .cursor/rules).

# --- Setup ---

# One-time per clone: point git at the checked-in hooks in .githooks/
# (currently just a pre-commit guard against a stale Cargo.lock).
install-hooks:
    git config core.hooksPath .githooks
    @echo "git hooks installed from .githooks/"

# --- Builds ---

# Debug build (fast compile, default for dev). The sync writes the git
# version the binary embeds. A plain `cargo build` leaves the manifest version.
build *args: _sync-workspace-version
    #!/usr/bin/env bash
    set -euo pipefail
    trap 'just _reset-pyproject-version' EXIT
    cargo build {{args}}

# Release build (optimized, LTO, single codegen unit)
release *args: _sync-workspace-version
    #!/usr/bin/env bash
    set -euo pipefail
    trap 'just _reset-pyproject-version' EXIT
    cargo build --release {{args}}

# Quick compile check only (no codegen; good for syntax/type checking)
check:
    cargo check --workspace

# Build with OpenTelemetry tracing/metrics
build-otel:
    cargo build -p empiroar-cli --features otel

# Release build with OpenTelemetry
release-otel:
    cargo build -p empiroar-cli --release --features otel

# --- Tests ---

# Run all tests (debug, no --release)
test:
    cargo test --workspace

# Run tests with long-running tests enabled
test-long:
    cargo test --workspace --features long_running_tests

# --- Coverage (llvm-cov) ---
# Collection matches .github/actions/rust-coverage/action.yml (--workspace, exclude
# pyo3-empiroar). CI pull requests emit the JSON summary only; this recipe still emits
# HTML + lcov + JSON for a local reader. pyo3-empiroar is excluded (its test binary
# needs libpython). Collect once with --no-report, then emit each report from the
# shared profile data (the report subcommand rejects --workspace).

# Coverage ignore regex: single source of truth shared with CI so local == CI numbers.
# The per-path rationale lives in .github/actions/rust-coverage/action.yml. Backtick
# command substitution (not the shell() function) is used because Ubuntu's packaged
# `just` in python-ci predates shell(); backticks parse on every supported version and
# strip the trailing newline.
_coverage_ignore_re := `cat .config/coverage-ignore-regex`

# Full workspace coverage: HTML + lcov + JSON summary. Open coverage-html/html/index.html.
coverage:
    cargo llvm-cov --no-report --workspace --exclude pyo3-empiroar
    cargo llvm-cov report --ignore-filename-regex '{{_coverage_ignore_re}}' --lcov --output-path coverage.lcov
    cargo llvm-cov report --ignore-filename-regex '{{_coverage_ignore_re}}' --json --summary-only --output-path coverage-summary.json
    cargo llvm-cov report --ignore-filename-regex '{{_coverage_ignore_re}}' --html --output-dir coverage-html
    @echo "HTML report: coverage-html/html/index.html"

# Fast per-crate loop for local iteration (usage: just coverage-crate empiroar-gwas).
# Runs only that crate's tests; use `just coverage` for the gated workspace number.
# Pass extra cargo flags as the second arg, e.g.:
#   just coverage-crate empiroar-gwas "--all-features"
# NOTE: `report` reads whatever profile data is already in the target dir, so the
# HTML/TOTAL reflect the whole workspace, not just {{crate}} — open the report and
# navigate to this crate's files for its fresh numbers. Kept deliberately (no
# `llvm-cov clean`) so re-runs stay incremental and fast. Applies the same
# --ignore-filename-regex as `coverage` so the workspace TOTAL matches the CI gate.
coverage-crate crate flags="":
    cargo llvm-cov --no-report -p {{crate}} {{flags}}
    cargo llvm-cov report --ignore-filename-regex '{{_coverage_ignore_re}}' --html --output-dir coverage-html
    @echo "HTML report: coverage-html/html/index.html"

# Workspace root .venv; dev/types groups live in repo-root pyproject.toml.
# --refresh ensures uv rebuilds the empiroar-dev tool from source so edits to
# sync_workspace_version.py are picked up (uv's path cache key for `--with`
# does not hash file contents, so a stale build can otherwise mask changes).
#
# When EMPIROAR_BUILD_VERSION is set and non-empty (e.g. a Docker build with no .git),
# that one resolved version is written instead of one derived from git; unset, the
# command is unchanged. The same variable is read by crates/empiroar-runtime/build.rs
# for the CLI's `--version`. Pure-Python (hatch) packages are versioned by
# uv-dynamic-versioning instead, so a caller passing an explicit version must also
# set UV_DYNAMIC_VERSIONING_BYPASS to the same value; this file does not set it.
_build_version := trim(env_var_or_default("EMPIROAR_BUILD_VERSION", ""))
_sync_version_args := if _build_version == "" { "" } else { "--version " + quote(_build_version) }

# Copy the stamp where the release job uploads it. `uv build --clear` empties
# `dist/empiroar`, so the copy lives beside that directory, and the recipe
# line runs after the clear. The reset then deletes the source stamp.
_keep-rust-build-version:
    mkdir -p dist/rust-version
    cp .cargo/build-version.toml dist/rust-version/build-version.toml
    test -s dist/rust-version/build-version.toml

# `--with` installs a copy and does not see this checkout, so the module
# runs from the tree.
_sync-workspace-version:
    uv run --no-project --refresh --with ./python/empiroar-dev env PYTHONPATH={{justfile_directory()}}/python/empiroar-dev python -m empiroar.dev.sync_workspace_version {{_sync_version_args}} {{justfile_directory()}}

# Puts the committed `version = "0.0.0"` placeholder back in
# crates/pyo3-empiroar/pyproject.toml after a build, so the per-commit dev version
# written by `_sync-workspace-version` never gets committed. This rewrites only the
# `version` key (tomlkit round-trip) rather than `git checkout`-ing the file, so
# unrelated in-flight edits to that pyproject.toml survive a build.
_reset-pyproject-version:
    uv run --no-project --refresh --with ./python/empiroar-dev env PYTHONPATH={{justfile_directory()}}/python/empiroar-dev python -m empiroar.dev.sync_workspace_version --reset {{justfile_directory()}}

py-shell:
    uv run --frozen --no-sync python

# Python bindings (run `just py-dev` first for editable maturin install).
# Syncs the git-derived dev version into crates/pyo3-empiroar/pyproject.toml before
# building and resets it to the 0.0.0 placeholder afterward; Cargo.toml/Cargo.lock are
# never touched. If a build is interrupted before the reset runs, that pyproject.toml
# is left holding a dev version — `just _reset-pyproject-version` cleans it up (the
# pre-commit hook and test_sync_workspace_version.py also catch it).
py-dev: (py-dev-profile "dev")

# `py-dev` with an explicit cargo profile for the native extension.
#
# CI's testkit e2e job passes the same profile it built the CLI with, so the
# extension links against those dependency artifacts instead of compiling the
# workspace a second time under `dev`. Local use should stay on `py-dev`.
py-dev-profile profile: _sync-workspace-version
    uv sync --frozen --all-packages --all-groups --config-setting 'build-args=--profile={{profile}}'
    uv run --frozen --no-sync --directory crates/pyo3-empiroar maturin develop --profile {{profile}}
    uv run --frozen --no-sync --directory crates/pyo3-empiroar-simulation maturin develop --profile {{profile}}
    just _reset-pyproject-version

# Set MATURIN_TARGET and/or MATURIN_COMPATIBILITY to build the native wheel with Zig:
# MATURIN_TARGET=x86_64-unknown-linux-gnu MATURIN_COMPATIBILITY=manylinux_2_35 just py-dev-wheel
maturin_target := env_var_or_default("MATURIN_TARGET", "")
maturin_compat := env_var_or_default("MATURIN_COMPATIBILITY", "")
maturin_target_args := if maturin_target == "" { "" } else { " --target " + maturin_target }
maturin_compat_args := if maturin_compat == "" { "" } else { " --compatibility " + maturin_compat }
maturin_cross_args := if maturin_target == "" { if maturin_compat == "" { "" } else { " --zig" + maturin_compat_args } } else { " --zig" + maturin_target_args + maturin_compat_args }

# Output: dist/empiroar/*.whl — install with: pip install dist/empiroar/*.whl
#
# The two native wheels (empiroar, empiroar-simulation) build with
# --no-build-isolation-package, so maturin runs from the project venv at a
# fixed path instead of a fresh ~/.cache/uv/builds-v0/.tmpXXXXXX per build.
# This allows the cache key for the underlying crates to be reused across builds.
# Requires maturin in the project venv first: `just py-dev`, or `uv sync --frozen --only-group build`.
_require-maturin:
    @uv run --frozen --no-sync python -c "import maturin" \
      || { echo "error: maturin is not installed in the project venv; run 'just py-dev' or 'uv sync --frozen --only-group build'" >&2; exit 1; }

# Output: dist/empiroar/*.whl — install with: pip install dist/empiroar/*.whl
py-dev-wheel: _require-maturin _sync-workspace-version
    uv build --package empiroar --wheel --no-build-isolation-package empiroar --config-setting 'build-args=--profile dev{{maturin_cross_args}}' --clear -o dist/empiroar
    just _keep-rust-build-version
    uv build --package empiroar-viz --wheel -o dist/empiroar
    uv build --package empiroar-workflows --wheel -o dist/empiroar
    uv build --package empiroar-simulation --wheel --no-build-isolation-package empiroar-simulation --config-setting 'build-args=--profile=dev{{maturin_cross_args}}' -o dist/empiroar
    uv build --package empiroar-testkit --wheel -o dist/empiroar
    just _reset-pyproject-version

py-release-wheel: _require-maturin _sync-workspace-version
    uv build --package empiroar --wheel --no-build-isolation-package empiroar --config-setting 'build-args=--profile release{{maturin_cross_args}}' --clear -o dist/empiroar
    just _keep-rust-build-version
    uv build --package empiroar-viz --wheel -o dist/empiroar
    uv build --package empiroar-workflows --wheel -o dist/empiroar
    uv build --package empiroar-simulation --wheel --no-build-isolation-package empiroar-simulation --config-setting 'build-args=--profile=release{{maturin_cross_args}}' -o dist/empiroar
    uv build --package empiroar-testkit --wheel -o dist/empiroar
    just _reset-pyproject-version

# Publish gate: a wheel directory must hold all five distributions at one real
# version (never the 0.0.0 placeholder), with workspace-sibling pins equal to it.
# build-wheels runs it on every set it uploads, so CI cannot publish a
# placeholder or mixed-version set (empiroar.dev.verify_wheel_version).
py-verify-wheel-version dir="dist/empiroar":
    uv run --no-project --refresh --with ./python/empiroar-dev verify-wheel-version {{dir}}

# PEP 420 layout gate (CI runs this right after `py-dev-wheel`): fail on a wheel
# that ships a namespace-root __init__.py, drops a py.typed marker, or places a
# file under a subtree it does not own. The ownership map lives in
# empiroar.dev.verify_wheel_layout and is the single source of truth shared with
# python/empiroar/tests/test_pep420_layout.py.
#
# Uses the synced workspace venv (not `--no-project --with`, as the other
# verify recipes do) because empiroar-dev pulls in pyarrow: resolving a throwaway env for a
# zip-index check is far more expensive than the check itself. Run `just py-dev`
# first. Invoked as a module rather than a console script so it needs no entry
# point registration — it works the moment the source file is present in the
# editable workspace install.
py-verify-wheel-layout:
    uv run --frozen --no-sync python -m empiroar.dev.verify_wheel_layout dist/empiroar/*.whl

# Profile-label the per-commit wheels (dist/empiroar -> dist/empiroar-profile/).
# The relabeled copies carry <version>.<profile>, preserving the commit-qualified
# version while recording which Cargo profile compiled the payload, so debug and
# release builds of the same commit can never share a version or filename.
py-profile-label-wheels profile:
    uv run --no-project --refresh --with ./python/empiroar-dev relabel-wheel --profile {{profile}} --output-dir dist/empiroar-profile dist/empiroar/*.whl

# Build stable per-PR wheels alongside the per-commit dev wheels. The relabeled
# copies carry <base>.dev0+pr.<N>.<profile>, a version that is constant for the
# PR's lifetime within one build profile so consumers can hold one pin across
# pushes while debug and release builds remain distinct versions. An optional
# `arch` (e.g. aarch64) appends a final local segment so a non-x86 architecture's
# alias stays distinct from the default x86 alias.
py-pr-label-wheels pr_number profile arch="":
    uv run --no-project --refresh --with ./python/empiroar-dev relabel-wheel --pr-number {{pr_number}} --profile {{profile}} {{ if arch != "" { "--arch " + arch } else { "" } }} --output-dir dist/empiroar-pr dist/empiroar/*.whl

py-lock:
    uv lock --exclude-newer "5 days"

# Run Python tests (usage: just py-test [pytest selection...])
#
# Long-running `integration`-marked tests (real-binary e2e runs) are
# deselected by default. Override by passing `-m integration` as an
# argument: pytest's last `-m` wins. CI splits by the same marker: python-wheel-tests
# runs `-m "not integration"`, and python-integration-tests runs `-m integration`.
py-test *args:
    uv run --frozen --no-sync pytest -m "not integration" {{args}}

py-pyright:
    uv run --frozen --no-sync pyright

_py-format-paths := "python tests/end_to_end_tests/benchmarks/meta tests/end_to_end_tests/benchmarks/multicombo tests/end_to_end_tests/benchmarks/phenotype_slices tests/end_to_end_tests/sample_qc_hail_oracle tests/bgen_reference_oracle tests/trees_reference_oracle tests/meta_reference_oracle tests/susiex_reference_oracle tests/ld_prune_scan_probe"

py-format:
    uv run --frozen --no-sync ruff format {{_py-format-paths}}
    uv run --frozen --no-sync ruff check --fix {{_py-format-paths}}

py-format-check:
    uv run --frozen --no-sync ruff check {{_py-format-paths}}
    uv run --frozen --no-sync ruff format --check {{_py-format-paths}}

testkit-start:
    uv run --frozen --config-setting 'build-args=--profile=dev' testkit dev

# Regenerate THIRD_PARTY_LICENSES.md (cargo-about + cargo tree; needs cargo-about 0.9.3
# installed with `cargo install cargo-about --version 0.9.3 --locked --features cli`).
# Pass --check to verify the committed file instead of writing it.
third-party-licenses *args:
    python3 .github/scripts/third_party_licenses.py {{args}}

# --- Run binary ---

# Run the main binary (usage: just run -- gwas --help)
run *args:
    cargo run -p empiroar-cli -- {{args}}

# Run release binary (usage: just run-release -- gwas --help)
run-release *args:
    cargo run -p empiroar-cli --release -- {{args}}

# --- Clean ---

clean:
    cargo clean

# Prune stale artifacts in this checkout's target directory to reclaim space.
sweep days="7":
    @command -v cargo-sweep >/dev/null || (echo "cargo-sweep not found; install with: cargo install cargo-sweep" && exit 1)
    cargo sweep --time {{days}} .

# --- Cross-compile (for e2e / deployment) ---

# Build for current host (alias; use 'release' for optimized)
build-native:
    cargo build --release

# Build for aarch64 macOS (e.g. e2e scripts)
build-mac-arm:
    cargo build --release --target aarch64-apple-darwin

# Build for x86_64 Linux (e.g. CI or Linux servers)
build-linux-x64:
    cargo build --release --target x86_64-unknown-linux-gnu

# MkDocs rejects `docs_dir: .` on live-reload rebuilds (reopening the closed `-f`
# descriptor normalizes `config_file_path` to an absolute path matching `docs_dir`),
# and Click >=8.3 sets `livereload=False` unless `--livereload` is explicit. A temp
# `INHERIT` config outside `docs/` keeps `docs/mkdocs.yml` in place for `mike` CI.
serve-docs *args:
    #!/usr/bin/env bash
    set -euo pipefail
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT
    cfg="$tmpdir/mkdocs.yml"
    printf "INHERIT: '%s/docs/mkdocs.yml'\ndocs_dir: '%s/docs'\n" "{{justfile_directory()}}" "{{justfile_directory()}}" > "$cfg"
    uv sync --project docs --group docs
    uv run --project docs --group docs mkdocs serve --livereload -f "$cfg" -w docs/mkdocs.yml {{args}}

# The image build has no .git, so the stamp has to be passed in. An empty
# build-arg embeds the manifest version. The recipe fails when the sync
# step did not write a stamp.
docker-build: _sync-workspace-version
    #!/usr/bin/env bash
    set -euo pipefail
    # Sync rewrites the pyproject versions. Reset them even when the build fails.
    trap 'just _reset-pyproject-version' EXIT
    stamp=.cargo/build-version.toml
    version="$(python3 -c 'import pathlib,re,sys; text=pathlib.Path(sys.argv[1]).read_text(); match=re.search(r"^EMPIROAR_BUILD_VERSION = \"([^\"]+)\"", text, re.M); sys.exit("missing stamp assignment") if match is None else print(match.group(1))' "$stamp")"
    docker build -f docker/Dockerfile --build-arg "EMPIROAR_BUILD_VERSION=${version}" -t empiroar:${version} .

# --- All of Us workbench (AoU) ---
# For building on a Researcher Workbench Jupyter workspace: no sudo, conda-managed python,
# and an image whose empty BROWSER breaks every maturin build.

# Bootstrap an All of Us Jupyter workspace. Idempotent, no sudo needed.
#
# Works around three traits of that image:
#  1. BROWSER is exported empty. maturin reads it as the `doc.browser` fallback
#     (a program-plus-args value), and "" splits to zero elements, so every wheel
#     build dies with `invalid length 0, expected at least one element`. Plain
#     `cargo build` reads that key lazily and is unaffected.
#  2. The channel in rust-toolchain.toml is missing, and uv's parallel builds each
#     trigger its install, racing over ~/.rustup/downloads (`could not rename
#     'downloaded' file ... .partial`). If already hit: rm -rf ~/.rustup/downloads/*
#  3. `empiroar-simulation` needs libclang plus its headers via conda-forge
#
# Installs the pinned rust, neutralizes BROWSER, syncs without the simulation extra.
setup-aou-python: _aou-browser-guard setup-aou-rust
    #!/usr/bin/env bash
    set -euo pipefail
    export PATH="$HOME/.cargo/bin:$PATH"
    unset BROWSER
    if ! command -v conda >/dev/null 2>&1; then
        echo "conda not found; install libclang-dev + clang resource headers another way" >&2
        exit 1
    fi
    conda install -y -c conda-forge clangdev=18
    # Let conda's libclang.so find its own resource headers.
    unset LIBCLANG_PATH
    uv sync

# Installs the pinned toolchain first and puts ~/.cargo/bin on PATH, so it works in a
# shell that predates the rustup install. Nothing else in that image obstructs cargo --
# the empty BROWSER only breaks maturin, so there is no guard here.
#
# `build` on an AoU workspace (usage: just build-aou [--release] [-p crate])
build-aou *args: setup-aou-rust
    #!/usr/bin/env bash
    set -euo pipefail
    export PATH="$HOME/.cargo/bin:$PATH"
    cargo build {{ args }}

# Serial install dodges the download race in setup-aou (2); sets it as the default
# toolchain only if the box has none, since rust-toolchain.toml governs in-tree.
#
# Install the rust version pinned by rust-toolchain.toml (no sync, no build)
setup-aou-rust:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! command -v rustup >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/rustup" ]; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
            | sh -s -- -y --profile minimal --default-toolchain none
    fi
    export PATH="$HOME/.cargo/bin:$PATH"
    channel="$(sed -n 's/^ *channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"
    if [ -z "$channel" ]; then
        echo "could not read channel from rust-toolchain.toml" >&2
        exit 1
    fi
    rustup toolchain install "$channel" --profile minimal --component rustfmt
    # rust-toolchain.toml governs in-tree; give a bare box a default too.
    if ! rustup default >/dev/null 2>&1; then
        rustup default "$channel"
    fi
    echo "rust $channel ready: $(rustup run "$channel" rustc --version)"

# Appends a guard to ~/.bashrc so interactive `uv sync` / `just py-dev` also work,
# not just the recipes here (which unset it themselves). See setup-aou (1).
_aou-browser-guard:
    #!/usr/bin/env bash
    set -euo pipefail
    marker="empiroar: an empty BROWSER breaks maturin's cargo config parse"
    if grep -qF "$marker" "$HOME/.bashrc" 2>/dev/null; then
        exit 0
    fi
    printf '\n# %s\nif [ -z "${BROWSER:-}" ]; then unset BROWSER; fi\n' "$marker" >> "$HOME/.bashrc"
    echo "added BROWSER guard to ~/.bashrc (applies to new shells)"
