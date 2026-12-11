#!/usr/bin/env bash
# Install REMETA into tests/end_to_end_tests/external_bins/remeta/.
#
# Usage:
#   tests/end_to_end_tests/scripts/install_remeta.sh
#   tests/end_to_end_tests/scripts/install_remeta.sh --force
#   REMETA_URL=<binary-or-archive-url> tests/end_to_end_tests/scripts/install_remeta.sh
#
# If REMETA_URL is unset, the installer uses REMETA_VERSION and platform
# defaults. Override REMETA_BASE_URL when mirroring artifacts.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_ROOT="$(cd "$HERE/.." && pwd)"
REMETA_DIR="$TEST_ROOT/external_bins/remeta"
REMETA_BIN="$REMETA_DIR/remeta"
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            exit 2
            ;;
    esac
done

if [[ "$FORCE" -eq 0 && -x "$REMETA_BIN" ]]; then
    version="$("$REMETA_BIN" --version 2>/dev/null | head -1 || echo unknown)"
    echo "REMETA already installed at $REMETA_BIN ($version)"
    echo "Pass --force to re-download."
    exit 0
fi

uname_s="$(uname -s)"
uname_m="$(uname -m)"
case "$uname_s" in
    Darwin) os="macos" ;;
    Linux) os="linux" ;;
    *)
        echo "ERROR: unsupported platform '$uname_s'" >&2
        echo "Set REMETA_URL to a direct binary/archive URL to continue." >&2
        exit 1
        ;;
esac
case "$uname_m" in
    x86_64|amd64) arch="x86_64" ;;
    arm64|aarch64) arch="arm64" ;;
    *)
        echo "ERROR: unsupported architecture '$uname_m'" >&2
        echo "Set REMETA_URL to a direct binary/archive URL to continue." >&2
        exit 1
        ;;
esac

remeta_version="${REMETA_VERSION:-v1.0.0}"
remeta_base_url="${REMETA_BASE_URL:-https://github.com/statgen/remeta/releases/download}"
default_url="${remeta_base_url}/${remeta_version}/remeta-${os}-${arch}.tar.gz"
url="${REMETA_URL:-$default_url}"

mkdir -p "$REMETA_DIR"
download_path="$REMETA_DIR/remeta_download"

echo "Downloading REMETA from $url"
if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$download_path"
elif command -v wget >/dev/null 2>&1; then
    wget -q "$url" -O "$download_path"
else
    echo "ERROR: neither curl nor wget is available on PATH" >&2
    exit 1
fi

extract_tmp="$REMETA_DIR/.extract_tmp"
rm -rf "$extract_tmp"
mkdir -p "$extract_tmp"

extract_ok=0
if tar -xzf "$download_path" -C "$extract_tmp" 2>/dev/null; then
    extract_ok=1
elif unzip -q "$download_path" -d "$extract_tmp" 2>/dev/null; then
    extract_ok=1
fi

if [[ "$extract_ok" -eq 1 ]]; then
    candidate="$(find "$extract_tmp" -type f -perm -111 -name 'remeta*' | head -1 || true)"
    if [[ -z "$candidate" ]]; then
        echo "ERROR: archive extracted but no executable remeta binary found" >&2
        find "$extract_tmp" -maxdepth 3 -type f | sed 's/^/  - /' >&2 || true
        exit 1
    fi
    cp "$candidate" "$REMETA_BIN"
else
    # URL may point directly to a binary.
    cp "$download_path" "$REMETA_BIN"
fi

chmod +x "$REMETA_BIN" 2>/dev/null || true
rm -f "$download_path"
rm -rf "$extract_tmp"

if [[ ! -x "$REMETA_BIN" ]]; then
    echo "ERROR: installation completed but $REMETA_BIN is not executable" >&2
    exit 1
fi

version="$("$REMETA_BIN" --version 2>/dev/null | head -1 || echo unknown)"
echo "Installed: $REMETA_BIN"
echo "Version:   $version"
