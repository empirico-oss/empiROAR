#!/usr/bin/env bash
# Idempotent cloud-agent environment setup for empiroar (x86_64 Linux).
# Referenced from .cursor/environment.json. Safe to re-run on cached VMs.
set -eo pipefail

ONEAPI_KEYRING=/usr/share/keyrings/oneapi-archive-keyring.gpg
ONEAPI_SOURCES_LIST=/etc/apt/sources.list.d/oneAPI.list
INTEL_GPG_URL=https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB

SKIP_MKL=false

usage() {
  cat <<'EOF'
Usage: cursor-cloud-install.sh [--skip-mkl]

  --skip-mkl  Skip Intel apt MKL (Rust builds may still use intel-mkl-src)
EOF
}

parse_args() {
  for arg in "$@"; do
    case "$arg" in
      --skip-mkl)
        SKIP_MKL=true
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *)
        echo "Unknown argument: $arg" >&2
        usage >&2
        exit 1
        ;;
    esac
  done
}

export_path() {
  export PATH="/usr/local/cargo/bin:${HOME}/.local/bin:${PATH}"
}

export_mkl_env() {
  # Prefer explicit exports over setvars.sh (setvars breaks under bash nounset).
  export MKLROOT=/opt/intel/oneapi/mkl/latest
  export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LD_LIBRARY_PATH:-}"
  export LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LIBRARY_PATH:-}"
  export PKG_CONFIG_PATH="/opt/intel/oneapi/mkl/latest/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
}

mkl_installed() {
  dpkg -l intel-oneapi-mkl-devel >/dev/null 2>&1
}

keyring_valid() {
  [[ -s "$ONEAPI_KEYRING" ]] &&
    gpg --no-default-keyring --keyring "$ONEAPI_KEYRING" --list-keys >/dev/null 2>&1
}

write_oneapi_sources_list() {
  echo "deb [signed-by=${ONEAPI_KEYRING}] https://apt.repos.intel.com/oneapi all main" |
    sudo tee "$ONEAPI_SOURCES_LIST" >/dev/null
}

download_intel_gpg_key() {
  local tmp
  tmp="$(mktemp)"
  trap 'rm -f "$tmp"' RETURN

  if ! curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 30 \
    -o "$tmp" "$INTEL_GPG_URL"; then
    echo "ERROR: Could not download Intel oneAPI GPG key from ${INTEL_GPG_URL}" >&2
    echo "       Network or TLS failure reaching apt.repos.intel.com." >&2
    return 1
  fi

  if ! gpg --dearmor <"$tmp" | sudo tee "$ONEAPI_KEYRING" >/dev/null; then
    echo "ERROR: Failed to import Intel oneAPI GPG key into ${ONEAPI_KEYRING}" >&2
    sudo rm -f "$ONEAPI_KEYRING"
    return 1
  fi
}

ensure_oneapi_apt_repo() {
  if keyring_valid; then
    if [[ -f "$ONEAPI_SOURCES_LIST" ]]; then
      return 0
    fi
    write_oneapi_sources_list
    sudo apt-get update -y -qq
    return 0
  fi

  sudo rm -f "$ONEAPI_KEYRING"

  if ! download_intel_gpg_key; then
    return 1
  fi

  if ! keyring_valid; then
    echo "ERROR: Intel GPG keyring at ${ONEAPI_KEYRING} is invalid after import." >&2
    sudo rm -f "$ONEAPI_KEYRING"
    return 1
  fi

  write_oneapi_sources_list
  sudo apt-get update -y -qq
}

install_system_packages() {
  sudo apt-get update -y -qq
  sudo apt-get install -y -qq --no-install-recommends \
    build-essential pkg-config libssl-dev cmake gfortran gnupg curl just
}

install_mkl() {
  if [[ "$SKIP_MKL" == true ]]; then
    echo "Skipping Intel MKL install (--skip-mkl)."
    return 0
  fi

  if mkl_installed; then
    return 0
  fi

  if ! ensure_oneapi_apt_repo; then
    echo "ERROR: Intel oneAPI apt repository is not configured." >&2
    echo "       If a previous run failed, remove stale keyring:" >&2
    echo "         sudo rm -f ${ONEAPI_KEYRING}" >&2
    return 1
  fi

  sudo apt-get install -y -qq intel-oneapi-mkl-devel
}

uv_on_path() {
  export_path
  command -v uv >/dev/null 2>&1
}

install_uv_from_astral() {
  curl -fsSL --retry 3 --retry-delay 2 https://astral.sh/uv/install.sh | sh
}

install_uv_from_pypi() {
  if ! command -v pip3 >/dev/null 2>&1; then
    echo "WARN: pip3 is unavailable, cannot install uv from PyPI." >&2
    return 1
  fi

  if pip3 install --user uv; then
    return 0
  fi

  # Images that ship a PEP 668 EXTERNALLY-MANAGED marker reject --user installs.
  # A --user install cannot corrupt apt-managed site-packages, so the override is safe here.
  pip3 install --user --break-system-packages uv
}

# PyPI is the primary source: the astral.sh installer redirects to
# releases.astral.sh, which is not on the cloud-agent egress allowlist, so it
# fails the TLS handshake on every build. PyPI serves the same Astral-published
# binaries and is reachable, so try it first and keep astral.sh as the fallback
# for hosts where PyPI or pip3 is unavailable instead.
install_uv() {
  if uv_on_path; then
    return 0
  fi

  if install_uv_from_pypi && uv_on_path; then
    return 0
  fi

  echo "WARN: installing uv from PyPI failed; trying the astral.sh installer." >&2

  if install_uv_from_astral && uv_on_path; then
    return 0
  fi

  echo "ERROR: uv install failed and uv is not on PATH." >&2
  echo "       Neither PyPI nor astral.sh could provide uv." >&2
  return 1
}

sync_repo_dependencies() {
  export_path
  if [[ -d /opt/intel/oneapi/mkl/latest ]]; then
    export_mkl_env
  else
    echo "WARN: System MKL not installed; Rust builds use intel-mkl-src crate." >&2
  fi
  uv sync --frozen --all-packages --all-groups
  cargo fetch
}

main() {
  parse_args "$@"

  install_system_packages

  if ! install_mkl; then
    echo "WARN: Intel MKL install failed; continuing without system MKL." >&2
    echo "      Re-run when apt.repos.intel.com is reachable, or pass --skip-mkl." >&2
  fi

  install_uv
  rustup component add clippy 2>/dev/null || true
  sync_repo_dependencies
}

main "$@"
