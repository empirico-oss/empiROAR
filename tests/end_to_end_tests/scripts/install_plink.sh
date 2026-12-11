#!/bin/bash
#
# Download fresh PLINK 1.9 and PLINK 2.0 binaries for the LD-prune
# concordance + benchmark E2E tests.
#
# PLINK 1.9: published on the cog-genomics `plink1-assets` S3 bucket.
# There is NO native Apple Silicon build — the Intel macOS binary runs on
# arm64 Macs via Rosetta 2 (this script installs Rosetta if needed).
#
# PLINK 2.0: published on the `plink2-assets` S3 bucket. The alpha-6 line
# has a native Apple Silicon build (`plink2_mac_arm64_<date>.zip`) which
# runs without Rosetta and is much faster on M-series chips than the
# Intel/AVX2 build under Rosetta.
#
# Installs to <repo>/tools/bin/ by default (one or both of `plink` and
# `plink2`). Print the resulting paths and a PATH export line so tools that
# look up `plink` and `plink2` on PATH can find them.
#
# Usage:
#   tests/end_to_end_tests/scripts/install_plink.sh [options]
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Default PLINK 1.9 build datestamp. Override with --date if a newer build is
# published. The script falls back through a list of known-good datestamps if
# the requested one 404s.
PLINK_DATE="${PLINK_DATE:-20250819}"
FALLBACK_DATES=(20250819 20250615 20241022)

# Default PLINK 2.0 alpha datestamp. Same fallback semantics.
PLINK2_DATE="${PLINK2_DATE:-20250819}"
PLINK2_FALLBACK_DATES=(20250819)
# Alpha release line on the S3 bucket. Update when a new line is published
# (e.g. alpha7, beta1).
PLINK2_RELEASE="${PLINK2_RELEASE:-alpha6}"

PREFIX="${PREFIX:-$REPO_ROOT/tools/bin}"
FORCE=0
WHICH="${WHICH:-both}"  # both | plink1 | plink2

usage() {
    cat <<EOF
Usage:
  $(basename "$0") [options]

Options:
  --prefix DIR        Install directory (default: $PREFIX)
  --which <both|plink1|plink2>
                      Which binary to install (default: $WHICH)
  --date YYYYMMDD     PLINK 1.9 build datestamp (default: $PLINK_DATE)
  --plink2-date YYYYMMDD
                      PLINK 2.0 build datestamp (default: $PLINK2_DATE)
  --plink2-release X  PLINK 2.0 release line (default: $PLINK2_RELEASE)
  --force             Re-download even if a binary already exists
  -h, --help          Show this help

After install, add the prefix to PATH:
  export PATH="$PREFIX:\$PATH"
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --which) WHICH="$2"; shift 2 ;;
        --date) PLINK_DATE="$2"; shift 2 ;;
        --plink2-date) PLINK2_DATE="$2"; shift 2 ;;
        --plink2-release) PLINK2_RELEASE="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: Unknown option '$1'" >&2; usage; exit 2 ;;
    esac
done

case "$WHICH" in
    both|plink1|plink2) ;;
    *) echo "ERROR: --which must be both, plink1, or plink2 (got '$WHICH')" >&2; exit 1 ;;
esac

OS="$(uname -s)"
ARCH="$(uname -m)"

mkdir -p "$PREFIX"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Try every URL in $1..$N, downloading the first 200-OK one to $output.
# Args: <output_zip> <url1> [url2 ...]
try_download() {
    local out="$1"
    shift
    for url in "$@"; do
        echo "Trying $url ..."
        local code
        code="$(curl -s -o /dev/null -w "%{http_code}" -I "$url")"
        if [ "$code" != "200" ]; then
            echo "  HTTP $code — skipping"
            continue
        fi
        echo "  HTTP 200 — downloading"
        if curl -fsSL "$url" -o "$out"; then
            return 0
        fi
    done
    return 1
}

# Build the candidate datestamp list: requested first, then fallbacks.
plink1_dates=("$PLINK_DATE")
for d in "${FALLBACK_DATES[@]}"; do
    if [ "$d" != "$PLINK_DATE" ]; then plink1_dates+=("$d"); fi
done
plink2_dates=("$PLINK2_DATE")
for d in "${PLINK2_FALLBACK_DATES[@]}"; do
    if [ "$d" != "$PLINK2_DATE" ]; then plink2_dates+=("$d"); fi
done

install_plink1() {
    local bin_path="$PREFIX/plink"
    if [ "$FORCE" -eq 0 ] && [ -x "$bin_path" ]; then
        echo "PLINK 1.9 already installed: $bin_path"
        "$bin_path" --version | head -1 || true
        return 0
    fi

    # Resolve the asset filename for this platform.
    local asset_base
    case "$OS" in
        Darwin)
            # Only an Intel build is published; runs under Rosetta 2 on arm64.
            asset_base="plink_mac"
            if [ "$ARCH" = "arm64" ]; then
                if ! /usr/bin/pgrep oahd >/dev/null 2>&1; then
                    echo "Rosetta 2 not detected; installing (may prompt for password)..."
                    softwareupdate --install-rosetta --agree-to-license || {
                        echo "WARN: Rosetta install failed; the Intel plink binary may not run." >&2
                    }
                fi
            fi
            ;;
        Linux)
            case "$ARCH" in
                x86_64|amd64) asset_base="plink_linux_x86_64" ;;
                aarch64|arm64) asset_base="plink_linux_arm64" ;;
                *) echo "ERROR: unsupported Linux arch '$ARCH'" >&2; exit 1 ;;
            esac
            ;;
        *) echo "ERROR: unsupported OS '$OS'" >&2; exit 1 ;;
    esac

    local urls=()
    for d in "${plink1_dates[@]}"; do
        urls+=("https://s3.amazonaws.com/plink1-assets/${asset_base}_${d}.zip")
    done
    if ! try_download "$TMP_DIR/plink1.zip" "${urls[@]}"; then
        echo "ERROR: could not download a PLINK 1.9 build for ${asset_base} (tried: ${plink1_dates[*]})." >&2
        echo "       Check https://www.cog-genomics.org/plink/1.9/ for the current datestamp and pass --date." >&2
        exit 1
    fi
    rm -rf "$TMP_DIR/plink1_extract" && mkdir -p "$TMP_DIR/plink1_extract"
    unzip -o -q "$TMP_DIR/plink1.zip" -d "$TMP_DIR/plink1_extract"
    if [ ! -f "$TMP_DIR/plink1_extract/plink" ]; then
        echo "ERROR: 'plink' binary not found in PLINK 1.9 archive." >&2
        ls -la "$TMP_DIR/plink1_extract" >&2
        exit 1
    fi
    mv "$TMP_DIR/plink1_extract/plink" "$bin_path"
    chmod +x "$bin_path"
    [ "$OS" = "Darwin" ] && xattr -dr com.apple.quarantine "$bin_path" 2>/dev/null || true
    echo "Installed PLINK 1.9 -> $bin_path"
    "$bin_path" --version | head -1 || true
}

install_plink2() {
    local bin_path="$PREFIX/plink2"
    if [ "$FORCE" -eq 0 ] && [ -x "$bin_path" ]; then
        echo "PLINK 2.0 already installed: $bin_path"
        "$bin_path" --version | head -1 || true
        return 0
    fi

    # PLINK 2.0 alpha has a native arm64 macOS build; prefer it. On Intel
    # macs use the AVX2 build (newer Macs) and fall back to the generic mac
    # build. Linux x86_64 has both AVX2 and generic builds.
    local asset_bases=()
    case "$OS" in
        Darwin)
            if [ "$ARCH" = "arm64" ]; then
                asset_bases=("plink2_mac_arm64")
            else
                asset_bases=("plink2_mac_avx2" "plink2_mac")
            fi
            ;;
        Linux)
            case "$ARCH" in
                x86_64|amd64) asset_bases=("plink2_linux_x86_64_avx2" "plink2_linux_x86_64") ;;
                aarch64|arm64) asset_bases=("plink2_linux_arm64") ;;
                *) echo "ERROR: unsupported Linux arch '$ARCH'" >&2; exit 1 ;;
            esac
            ;;
        *) echo "ERROR: unsupported OS '$OS'" >&2; exit 1 ;;
    esac

    local urls=()
    for base in "${asset_bases[@]}"; do
        for d in "${plink2_dates[@]}"; do
            urls+=("https://s3.amazonaws.com/plink2-assets/${PLINK2_RELEASE}/${base}_${d}.zip")
        done
    done
    if ! try_download "$TMP_DIR/plink2.zip" "${urls[@]}"; then
        echo "ERROR: could not download a PLINK 2.0 build (release=$PLINK2_RELEASE, asset_bases=${asset_bases[*]}, dates=${plink2_dates[*]})." >&2
        echo "       Check https://www.cog-genomics.org/plink/2.0/ for the current datestamp / release and pass --plink2-date / --plink2-release." >&2
        exit 1
    fi
    rm -rf "$TMP_DIR/plink2_extract" && mkdir -p "$TMP_DIR/plink2_extract"
    unzip -o -q "$TMP_DIR/plink2.zip" -d "$TMP_DIR/plink2_extract"
    if [ ! -f "$TMP_DIR/plink2_extract/plink2" ]; then
        echo "ERROR: 'plink2' binary not found in PLINK 2.0 archive." >&2
        ls -la "$TMP_DIR/plink2_extract" >&2
        exit 1
    fi
    mv "$TMP_DIR/plink2_extract/plink2" "$bin_path"
    chmod +x "$bin_path"
    [ "$OS" = "Darwin" ] && xattr -dr com.apple.quarantine "$bin_path" 2>/dev/null || true
    echo "Installed PLINK 2.0 -> $bin_path"
    "$bin_path" --version | head -1 || true
}

case "$WHICH" in
    plink1) install_plink1 ;;
    plink2) install_plink2 ;;
    both)
        install_plink1
        echo ""
        install_plink2
        ;;
esac

echo ""
echo "Add to PATH for the E2E tests:"
echo "  export PATH=\"$PREFIX:\$PATH\""
