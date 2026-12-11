#!/usr/bin/env bash
# Setup script for a Claude Code Web cloud environment for empiroar
# (Rust workspace + Python bindings, x86_64 Linux). Safe to re-run.
#
# Installs: system build deps, mold linker, Intel MKL (needed by
# ndarray-linalg's intel-mkl-static feature), rustup (pinned via
# rust-toolchain.toml), and uv, then fetches Rust/Python dependencies.
#
# Deliberately excludes AWS CLI / cloud credentials — those aren't needed
# for building or running unit tests. See agents/docs/cursor-cloud.md for
# more background on this project's Linux build requirements.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ONEAPI_KEYRING=/usr/share/keyrings/oneapi-archive-keyring.gpg
ONEAPI_SOURCES_LIST=/etc/apt/sources.list.d/oneAPI.list
INTEL_GPG_URL=https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB

echo "==> Installing system build dependencies"
sudo apt-get update -y -qq
sudo apt-get install -y -qq --no-install-recommends \
  build-essential pkg-config libssl-dev cmake gfortran \
  gnupg curl wget git mold

echo "==> Installing Intel MKL (required for BLAS/LAPACK on Linux x86_64)"
if ! dpkg -l intel-oneapi-mkl-devel >/dev/null 2>&1; then
  wget -O- "$INTEL_GPG_URL" | gpg --dearmor | sudo tee "$ONEAPI_KEYRING" >/dev/null
  echo "deb [signed-by=${ONEAPI_KEYRING}] https://apt.repos.intel.com/oneapi all main" \
    | sudo tee "$ONEAPI_SOURCES_LIST" >/dev/null
  sudo apt-get update -y -qq
  sudo apt-get install -y -qq intel-oneapi-mkl-devel
fi

echo "==> Installing rustup / cargo"
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none
fi
# shellcheck disable=SC1091
source "$HOME/.cargo/env"
# Installs the toolchain and components pinned in rust-toolchain.toml.
rustup show
rustup component add clippy

echo "==> Installing uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -fsSL https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Fetching Rust and Python dependencies"
export MKLROOT=/opt/intel/oneapi/mkl/latest
export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="/opt/intel/oneapi/mkl/latest/lib/pkgconfig:${PKG_CONFIG_PATH:-}"

cargo fetch
uv sync --frozen --all-packages --all-groups

cat <<'EOF'

==> Setup complete.

Before building/testing in a new shell, source the Intel oneAPI env and cargo env:
  source /opt/intel/oneapi/setvars.sh 2>/dev/null
  source "$HOME/.cargo/env"

Common commands:
  cargo build         # debug build
  cargo test          # run Rust tests
  just py-dev          # build Python bindings (maturin develop)
  uv run --no-sync pytest   # run Python tests
EOF
