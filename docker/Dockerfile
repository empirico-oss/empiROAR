# syntax=docker/dockerfile:1
# 4-stage cargo-chef build for fast cached CI builds.
# Usage (repo root as context):
#   just docker-build
# A plain `docker build` has no .git in the context. Pass the resolved
# version or the image embeds the manifest version:
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg EMPIROAR_BUILD_VERSION=0.2.4 -t empiroar .
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg BUILD_PROFILE=debug -t empiroar .
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg FEATURES=otel -t empiroar .
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --build-arg BUILD_PROFILE=debug --build-arg FEATURES=otel -t empiroar .

# ── Stage 1: planner ─────────────────────────────────────
# Extracts a dependency recipe (recipe.json) that only changes when
# Cargo.toml / Cargo.lock / patch crates change.
FROM --platform=linux/amd64 rust:1.95-bookworm AS planner
RUN cargo install cargo-chef --version 0.1.77 --locked
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY xtask/ xtask/
# Stub source so the manifest parses (cargo chef only needs the dep graph)
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && touch src/lib.rs
RUN cargo chef prepare --recipe-path recipe.json

# ── Stage 2: cook ────────────────────────────────────────
# Compiles all dependencies. This layer is cached when recipe.json is unchanged,
# which means source-only changes skip the expensive dep compilation entirely.
FROM --platform=linux/amd64 rust:1.95-bookworm AS cook

# Build tools + mold linker
#
# `libclang-dev` is for bindgen, not for the C compiler: `empiroar-trees`
# depends on `tskit`, whose build script runs bindgen over vendored C headers, and
# bindgen dlopens `libclang.so` at build time. The `clang` package alone does not
# provide it on bookworm. The final binary does not contain tskit -- `cargo build`
# below has no `-p`, so it builds `default-members` (`empiroar-cli`, `empiroar`)
# and neither reaches the reader -- but the cook layer resolves the *workspace
# skeleton*, which does carry that manifest, so the package is what keeps this
# image's build independent of how cargo-chef selects members.
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config libssl-dev clang llvm libclang-dev cmake make git \
    gnupg wget mold \
  && rm -rf /var/lib/apt/lists/*

# Intel MKL (build-time headers + libs)
RUN wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
    | gpg --dearmor | tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null \
  && echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
    | tee /etc/apt/sources.list.d/oneAPI.list \
  && apt-get update \
  && apt-get install -y --no-install-recommends intel-oneapi-mkl-devel \
  && rm -rf /var/lib/apt/lists/*

ENV LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/latest/lib/intel64:${LD_LIBRARY_PATH} \
    PKG_CONFIG_PATH=/opt/intel/oneapi/mkl/latest/lib/pkgconfig:${PKG_CONFIG_PATH} \
    MKLROOT=/opt/intel/oneapi/mkl/latest

RUN cargo install cargo-chef --version 0.1.77 --locked
WORKDIR /app

ARG BUILD_PROFILE=release
ARG FEATURES=
ARG RUSTFLAGS="-C target-cpu=x86-64-v3 -C link-arg=-fuse-ld=mold"
ENV RUSTFLAGS=$RUSTFLAGS

COPY --from=planner /app/recipe.json recipe.json
COPY --from=planner /app/Cargo.lock Cargo.lock
COPY --from=planner /app/Cargo.toml Cargo.toml
COPY --from=planner /app/crates/ crates/
COPY --from=planner /app/xtask/ xtask/
COPY --from=planner /app/src/ src/

# Cook: compile dependencies only. Cached as a Docker layer.
RUN cargo chef cook \
    $(if [ "$BUILD_PROFILE" = "release" ]; then echo "--release"; fi) \
    $(if [ -n "$FEATURES" ]; then echo "--features $FEATURES"; fi) \
    --recipe-path recipe.json \
    --locked

# ── Stage 3: builder ─────────────────────────────────────
# Compiles the application source (deps are already built in the cook layer).
FROM cook AS builder
WORKDIR /app

COPY . .

ARG BUILD_PROFILE=release
ARG FEATURES=
ARG GIT_COMMIT_HASH=unknown
ENV GIT_COMMIT_HASH=$GIT_COMMIT_HASH
# The image build has no .git, so the caller resolves the version once and
# passes it in. The runtime build script reads this variable before the
# stamp file, so the binary embeds the same version the wheels built from
# this commit carry. An empty value leaves the manifest fallback.
ARG EMPIROAR_BUILD_VERSION=
ENV EMPIROAR_BUILD_VERSION=$EMPIROAR_BUILD_VERSION

RUN cargo build \
    $(if [ "$BUILD_PROFILE" = "release" ]; then echo "--release"; fi) \
    $(if [ -n "$FEATURES" ]; then echo "--features $FEATURES"; fi) \
    --locked \
  && cp /app/target/${BUILD_PROFILE}/empiroar /app/empiroar-bin

# ── Stage 4: runtime ─────────────────────────────────────
FROM --platform=linux/amd64 debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates gnupg wget \
  && rm -rf /var/lib/apt/lists/*

# Intel MKL runtime libraries
RUN wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
    | gpg --dearmor | tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null \
  && echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
    | tee /etc/apt/sources.list.d/oneAPI.list \
  && apt-get update \
  && apt-get install -y --no-install-recommends intel-oneapi-mkl procps \
  && rm -rf /var/lib/apt/lists/*

# revision and version are set at build time by .github/actions/docker-build.
LABEL org.opencontainers.image.licenses="MIT"
LABEL org.opencontainers.image.source="https://github.com/empirico-oss/empiroar" \
      org.opencontainers.image.title="empiROAR" \
      org.opencontainers.image.description="Fast, compressed genotype storage and genetic analysis (GWAS, whole-genome regression, LD) built on the ROAR format." \
      org.opencontainers.image.url="https://docs.empiroar.io"

COPY --from=builder /app/empiroar-bin /usr/local/bin/empiroar
COPY THIRD_PARTY_NOTICES.md THIRD_PARTY_LICENSES.md LICENSE /usr/share/doc/empiroar/

COPY docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

RUN useradd -m -u 10001 appuser
USER appuser

WORKDIR /work

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh", "empiroar"]
