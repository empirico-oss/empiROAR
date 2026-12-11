FROM mcr.microsoft.com/devcontainers/rust:2.1-bookworm

USER root

# System OpenBLAS for Linux (openblas-src-shim / ndarray-linalg); see Cargo.toml.
# mold is the fast linker every CI job uses (RUSTFLAGS=-C link-arg=-fuse-ld=mold,
# set in devcontainer.json). clang/libclang-dev are for bindgen: `empiroar-trees`
# depends on `tskit`, whose build script dlopens `libclang.so` at build time —
# without it `cargo test --workspace` and `just py-dev` (which builds the
# `empiroar-simulation` wheel) fail with "Unable to find libclang".
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    unzip \
    libopenblas-dev \
    mold \
    clang \
    libclang-dev \
    && rm -rf /var/lib/apt/lists/*

# uv manages the Python workspace (root pyproject.toml, .python-version, uv.lock).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# `just` drives builds/tests/formatting across the repo (.justfile). Pinned to the
# release CI uses and verified against its published SHA256SUMS, mirroring
# .github/actions/install-just.
RUN set -eux; \
    ARCH="$(uname -m)"; \
    case "$ARCH" in \
      x86_64|amd64) TARGET=x86_64-unknown-linux-musl ;; \
      aarch64|arm64) TARGET=aarch64-unknown-linux-musl ;; \
      *) echo "no just release target for arch $ARCH" >&2; exit 1 ;; \
    esac; \
    JUST_VERSION=1.51.0; \
    BASE="https://github.com/casey/just/releases/download/${JUST_VERSION}"; \
    TARBALL="just-${JUST_VERSION}-${TARGET}.tar.gz"; \
    curl --proto '=https' --tlsv1.2 -fsSL --retry 8 --retry-all-errors --retry-delay 5 \
      -o "/tmp/${TARBALL}" "${BASE}/${TARBALL}"; \
    curl --proto '=https' --tlsv1.2 -fsSL --retry 8 --retry-all-errors --retry-delay 5 \
      -o /tmp/SHA256SUMS "${BASE}/SHA256SUMS"; \
    (cd /tmp && grep " ${TARBALL}\$" SHA256SUMS | sha256sum -c -); \
    tar -xzf "/tmp/${TARBALL}" -C /usr/local/bin just; \
    chmod +x /usr/local/bin/just; \
    rm -f "/tmp/${TARBALL}" /tmp/SHA256SUMS

USER vscode
