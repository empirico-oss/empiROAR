#!/bin/bash
#
# Install SAIGE (specifically its sparse-GRM builder `createSparseGRM.R`) for
# the GRM benchmark suite, which compares empiroar's sparse GRM against SAIGE's
# sparse GRM.
#
# SAIGE publishes NO standalone macOS binary. The most reliable NATIVE path
# (no Linux VM, so timing/memory numbers are comparable to the other tools) is
# the bioconda `r-saige` package, which does ship an osx-arm64 build. We create
# a dedicated env `empiroar-saige` and record the resolved path to
# `createSparseGRM.R` in <repo>/tools/saige/saige_env.sh so the benchmark can
# source it.
#
# Runtimes (auto-selected in this order):
#   micromamba : a self-contained static binary this script bootstraps into
#                <repo>/tools/saige/micromamba if no fast solver is present.
#                Uses the libsolv/libmamba solver, so the SAIGE env resolves in
#                seconds instead of the many minutes the classic `conda` solver
#                takes (conda < 23.10 has no libmamba solver). PREFERRED.
#   mamba      : if already on PATH (fast solver).
#   conda      : falls back to the classic solver — correct but SLOW (can take
#                20+ min to solve the r-saige graph). Used only if bootstrapping
#                micromamba fails and no mamba is present.
#   docker     : last resort when no conda-family tool works. Docker runs a
#                Linux VM on macOS, so its wall/RSS are NOT comparable to the
#                native tools — the benchmark labels SAIGE `docker` accordingly.
#
# Usage:
#   tests/end_to_end_tests/scripts/install_saige.sh [options]
#
# Rosetta fallback (macOS arm64): pass --x86 (or set SAIGE_FORCE_X86=1) to build
# the env for the Intel `osx-64` subdir and run it under Rosetta 2 instead of the
# native osx-arm64 r-saige build. Useful if the arm64 conda package is broken for
# a given release (e.g. an ABI mismatch the tbb pin doesn't cover). The script
# installs Rosetta 2 automatically when the x86 path is selected on arm64.
#
# Options:
#   --env-name NAME    env name (default: empiroar-saige)
#   --runtime R        force a runtime: micromamba | mamba | conda | docker
#                      (default: auto, preferring micromamba)
#   --x86              on macOS arm64, build the Intel (osx-64) env under Rosetta 2
#   --docker-image IMG SAIGE docker image (default: wzhou88/saige:1.3.0)
#   --force            recreate the env / re-pull the image
#   -h, --help         show this help

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SAIGE_HOME="${SAIGE_HOME:-$REPO_ROOT/tools/saige}"
ENV_FILE="$SAIGE_HOME/saige_env.sh"
ENV_NAME="${SAIGE_ENV_NAME:-empiroar-saige}"
RUNTIME="auto"
DOCKER_IMAGE="${SAIGE_DOCKER_IMAGE:-wzhou88/saige:1.3.0}"
FORCE=0
FORCE_X86="${SAIGE_FORCE_X86:-0}"

usage() { grep '^#' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name) ENV_NAME="$2"; shift 2 ;;
        --runtime) RUNTIME="$2"; shift 2 ;;
        --x86) FORCE_X86=1; shift ;;
        --docker-image) DOCKER_IMAGE="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option '$1'" >&2; usage; exit 2 ;;
    esac
done

mkdir -p "$SAIGE_HOME"

have() { command -v "$1" >/dev/null 2>&1; }

# When --x86 is set on an arm64 Mac, resolve the env for the Intel osx-64 subdir
# (run under Rosetta 2). Empty otherwise; passed to create as `--platform`.
PLATFORM_ARGS=()
if [[ "$FORCE_X86" -eq 1 ]]; then
    if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
        PLATFORM_ARGS=(--platform osx-64)
        if ! /usr/bin/pgrep oahd >/dev/null 2>&1; then
            echo ">>> Rosetta 2 not detected; installing (may prompt for password)..."
            softwareupdate --install-rosetta --agree-to-license || \
                echo "WARN: Rosetta install failed; the Intel SAIGE env may not run." >&2
        fi
    else
        echo ">>> --x86 requested but host is not macOS arm64; using the native platform."
    fi
fi

MICROMAMBA_BIN="${MICROMAMBA_BIN:-$SAIGE_HOME/micromamba/bin/micromamba}"
MICROMAMBA_ROOT="$SAIGE_HOME/micromamba"

# Download a self-contained micromamba static binary (no conda required). It
# ships the libsolv solver, so it resolves the r-saige graph in seconds.
bootstrap_micromamba() {
    if [[ -x "$MICROMAMBA_BIN" ]]; then return 0; fi
    local os arch url
    os="$(uname -s)"; arch="$(uname -m)"
    case "$os-$arch" in
        Darwin-arm64)  url="https://micro.mamba.pm/api/micromamba/osx-arm64/latest" ;;
        Darwin-x86_64) url="https://micro.mamba.pm/api/micromamba/osx-64/latest" ;;
        Linux-x86_64|Linux-amd64) url="https://micro.mamba.pm/api/micromamba/linux-64/latest" ;;
        Linux-aarch64|Linux-arm64) url="https://micro.mamba.pm/api/micromamba/linux-aarch64/latest" ;;
        *) echo "WARN: no micromamba build for $os-$arch" >&2; return 1 ;;
    esac
    echo ">>> bootstrapping micromamba -> $MICROMAMBA_BIN"
    mkdir -p "$MICROMAMBA_ROOT/bin"
    # The endpoint returns a tarball with bin/micromamba.
    if ! curl -fsSL "$url" | tar -xj -C "$MICROMAMBA_ROOT" bin/micromamba 2>/dev/null; then
        echo "WARN: micromamba download/extract failed" >&2
        return 1
    fi
    chmod +x "$MICROMAMBA_BIN"
    [[ "$os" == "Darwin" ]] && xattr -dr com.apple.quarantine "$MICROMAMBA_BIN" 2>/dev/null || true
    return 0
}

# Pick a runtime front-end.
if [[ "$RUNTIME" == "auto" ]]; then
    if have mamba; then RUNTIME="mamba";
    elif bootstrap_micromamba; then RUNTIME="micromamba";
    elif have conda; then RUNTIME="conda";
    elif have docker; then RUNTIME="docker";
    else
        echo "ERROR: could not bootstrap micromamba and no mamba/conda/docker found." >&2
        echo "       Install miniforge (conda-forge) or Docker, then re-run." >&2
        exit 1
    fi
fi

# Install r-saige into a dedicated env using a conda-family front-end
# ($1 = micromamba | mamba | conda) and write a runtime-appropriate env file.
install_conda_family() {
    local front="$1"
    local mm_root_args=()
    local bin="$front"
    if [[ "$front" == "micromamba" ]]; then
        bin="$MICROMAMBA_BIN"
        mm_root_args=(-r "$MICROMAMBA_ROOT")
    fi
    echo ">>> Installing SAIGE via bioconda ($front, env '$ENV_NAME')"

    # Prefix under which the env lives (front-end specific but predictable).
    local prefix
    if [[ "$front" == "micromamba" ]]; then
        prefix="$MICROMAMBA_ROOT/envs/$ENV_NAME"
    else
        prefix="$("$bin" env list 2>/dev/null | awk -v n="$ENV_NAME" '$1==n {print $NF}')"
    fi

    if [[ -n "$prefix" && -d "$prefix" && "$FORCE" -eq 1 ]]; then
        echo ">>> removing existing env '$ENV_NAME' (--force)"
        if [[ "$front" == "micromamba" ]]; then
            "$bin" ${mm_root_args[@]+"${mm_root_args[@]}"} env remove -n "$ENV_NAME" -y >/dev/null 2>&1 || rm -rf "$prefix"
        else
            "$bin" env remove -n "$ENV_NAME" -y >/dev/null 2>&1 || true
        fi
        prefix=""
    fi

    if [[ -z "$prefix" || ! -d "$prefix" ]]; then
        # r-saige pulls a matching R; conda-forge + bioconda channels required.
        #
        # tbb pin: the bioconda r-saige 1.3.x osx-arm64 build is linked against
        # the CLASSIC TBB ABI (uses tbb::task::note_affinity, removed in oneTBB
        # 2021+). The default `tbb` the solver picks is oneTBB, so SAIGE.so fails
        # to dlopen ("Symbol not found: __ZN3tbb4task13note_affinityEt"). Pinning
        # tbb 2020.2 (the last classic-API release, available on osx-arm64)
        # restores the expected ABI. Harmless on Linux where the linkage differs.
        "$bin" ${mm_root_args[@]+"${mm_root_args[@]}"} create -n "$ENV_NAME" -y \
            ${PLATFORM_ARGS[@]+"${PLATFORM_ARGS[@]}"} \
            -c conda-forge -c bioconda r-saige "tbb=2020.2"
        if [[ "$front" == "micromamba" ]]; then
            prefix="$MICROMAMBA_ROOT/envs/$ENV_NAME"
        else
            prefix="$("$bin" env list 2>/dev/null | awk -v n="$ENV_NAME" '$1==n {print $NF}')"
        fi
    else
        echo ">>> env '$ENV_NAME' already present (use --force to recreate)"
    fi

    [[ -n "$prefix" && -d "$prefix" ]] || { echo "ERROR: could not resolve env prefix for '$ENV_NAME'" >&2; exit 1; }

    # createSparseGRM.R installs under the r-saige package's extdata/.
    local script
    script="$(find "$prefix" -name 'createSparseGRM.R' 2>/dev/null | head -1)"
    [[ -n "$script" ]] || { echo "ERROR: createSparseGRM.R not found under $prefix" >&2; exit 1; }

    # The env file runs Rscript from the env's own bin/ (no activation needed),
    # which is uniform across all three front-ends.
    cat > "$ENV_FILE" <<EOF
# Auto-generated by install_saige.sh — source to expose SAIGE.
export SAIGE_RUNTIME="$front"
export SAIGE_ENV_NAME="$ENV_NAME"
export SAIGE_ENV_PREFIX="$prefix"
export SAIGE_CREATE_SPARSE_GRM_R="$script"
# Run createSparseGRM.R from the env's own Rscript. Args forwarded verbatim.
saige_create_sparse_grm() {
    "$prefix/bin/Rscript" "$script" "\$@"
}
EOF
    echo "Installed SAIGE ($front) -> $script"
    echo "  env prefix : $prefix"
    echo "  env file   : $ENV_FILE"
}

install_docker() {
    have docker || { echo "ERROR: --runtime docker but docker not on PATH" >&2; exit 1; }
    echo ">>> Installing SAIGE via Docker ($DOCKER_IMAGE)"
    echo "    NOTE: Docker runs a Linux VM on macOS; SAIGE timing/memory are not"
    echo "          directly comparable to the native empiroar/GCTA numbers."
    if [[ "$FORCE" -eq 1 ]] || ! docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
        docker pull "$DOCKER_IMAGE"
    fi
    cat > "$ENV_FILE" <<EOF
# Auto-generated by install_saige.sh — source to expose SAIGE (docker).
export SAIGE_RUNTIME="docker"
export SAIGE_DOCKER_IMAGE="$DOCKER_IMAGE"
# Bind the current working directory to /work inside the container. Callers
# must pass container-relative (/work/...) paths for inputs and outputs.
saige_create_sparse_grm() {
    docker run --rm -v "\$PWD:/work" -w /work "$DOCKER_IMAGE" \
        createSparseGRM.R "\$@"
}
EOF
    echo "Installed SAIGE (docker) -> image $DOCKER_IMAGE"
    echo "  env file : $ENV_FILE"
}

case "$RUNTIME" in
    micromamba)
        bootstrap_micromamba || { echo "ERROR: micromamba bootstrap failed" >&2; exit 1; }
        install_conda_family micromamba
        ;;
    mamba) install_conda_family mamba ;;
    conda) install_conda_family conda ;;
    docker) install_docker ;;
    *) echo "ERROR: --runtime must be micromamba | mamba | conda | docker (got '$RUNTIME')" >&2; exit 1 ;;
esac

echo ""
echo "Source the env file before running the GRM benchmark:"
echo "  source $ENV_FILE"
