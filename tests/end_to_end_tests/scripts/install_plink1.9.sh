#!/usr/bin/env bash
# Install PLINK 1.9 into tests/end_to_end_tests/external_bins/plink1.9/.
#
# Callers (the reference oracles and the ld-prune scan probe) expect a stable
# binary under external_bins/ so they work without relying on whatever is on
# $PATH.
#
# Usage:
#   tests/end_to_end_tests/scripts/install_plink1.9.sh          # auto-detect platform
#   tests/end_to_end_tests/scripts/install_plink1.9.sh --force  # re-download even if cached
#   PLINK_URL=<custom-zip-url> tests/end_to_end_tests/scripts/install_plink1.9.sh
#
# The default PLINK 1.9 download URLs for stable Aug 2025 builds:
#   macOS x86_64 / arm64 (Rosetta): https://s3.amazonaws.com/plink1-assets/plink_mac_20250819.zip
#   linux x86_64:                   https://s3.amazonaws.com/plink1-assets/plink_linux_x86_64_20250819.zip
#
# Override with PLINK_URL if you need a different build (different date, AVX2
# variant, etc.). After install, `tests/end_to_end_tests/external_bins/plink1.9/plink`
# is executable and `--version` works.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_ROOT="$(cd "$HERE/.." && pwd)"
PLINK_DIR="$TEST_ROOT/external_bins/plink1.9"
PLINK_BIN="$PLINK_DIR/plink"
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --force) FORCE=1; shift ;;
        -h|--help)
            sed -n '2,25p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            exit 2
            ;;
    esac
done

if [[ "$FORCE" -eq 0 && -x "$PLINK_BIN" ]]; then
    version="$("$PLINK_BIN" --version 2>/dev/null | head -1 || echo unknown)"
    echo "PLINK 1.9 already installed at $PLINK_BIN ($version)"
    echo "Pass --force to re-download."
    exit 0
fi

uname_s="$(uname -s)"
case "$uname_s" in
    Darwin) default_url="https://s3.amazonaws.com/plink1-assets/plink_mac_20250819.zip" ;;
    Linux)  default_url="https://s3.amazonaws.com/plink1-assets/plink_linux_x86_64_20250819.zip" ;;
    *)      echo "ERROR: unsupported platform '$uname_s'; set PLINK_URL to override" >&2; exit 1 ;;
esac
url="${PLINK_URL:-$default_url}"

mkdir -p "$PLINK_DIR"
zip_path="$PLINK_DIR/plink_download.zip"

echo "Downloading PLINK 1.9 from $url"
if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$zip_path"
elif command -v wget >/dev/null 2>&1; then
    wget -q "$url" -O "$zip_path"
else
    echo "ERROR: neither curl nor wget is available on PATH" >&2
    exit 1
fi

echo "Extracting into $PLINK_DIR"
(cd "$PLINK_DIR" && unzip -o -q "$zip_path")
rm -f "$zip_path"

if [[ ! -x "$PLINK_BIN" ]]; then
    chmod +x "$PLINK_BIN" 2>/dev/null || true
fi

if [[ ! -x "$PLINK_BIN" ]]; then
    echo "ERROR: extraction completed but $PLINK_BIN is not executable" >&2
    ls -la "$PLINK_DIR" >&2
    exit 1
fi

version="$("$PLINK_BIN" --version 2>/dev/null | head -1 || echo unknown)"
echo "Installed: $PLINK_BIN"
echo "Version:   $version"
