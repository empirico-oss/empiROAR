#!/bin/bash
#
# Download a prebuilt GCTA (Genome-wide Complex Trait Analysis) binary for the
# GRM benchmark suite, which compares empiroar's GRM against GCTA's sparse
# (`--make-bK-sparse`) and dense (`--make-grm`) relationship matrices.
#
# Platforms:
#   - macOS arm64 : native build gcta-1.95.1-macOS-arm64  (bundled dylibs)
#   - macOS x86_64: gcta-1.94.1-macOS-x86_64
#   - Linux x86_64: gcta-1.95.1-linux-x86_64
#   - Linux arm64 : not published upstream -> error with guidance
#
# Rosetta fallback (macOS arm64): pass --x86 (or set GCTA_FORCE_X86=1) to install
# the Intel macOS build and run it under Rosetta 2 instead of the native arm64
# build. Useful if the native arm64 port misbehaves on a given module — the
# arm64 GCTA port has historically been less battle-tested than the Intel build.
# The script installs Rosetta 2 automatically (mirrors install_plink.sh) when an
# x86_64 macOS binary is selected on an arm64 host.
#
# The macOS arm64 archive ships `bin/gcta64` plus a sibling `lib/` of bundled
# dylibs referenced via `@executable_path/../lib`. We therefore install the
# WHOLE extracted tree under <prefix>/../gcta/<release>/ and expose a tiny
# wrapper `<prefix>/gcta64` that execs the real binary, so the relative
# `../lib` lookup keeps working regardless of how the wrapper is invoked.
#
# Installs to <repo>/tools/bin/gcta64 by default (matching install_plink.sh),
# so the benchmark's default GCTA_BIN=<repo>/tools/bin/gcta64 resolves.
#
# Usage:
#   tests/end_to_end_tests/scripts/install_gcta.sh [options]
#
# Options:
#   --prefix DIR   bin dir for the gcta64 wrapper (default: <repo>/tools/bin)
#   --x86          on macOS arm64, install the Intel build to run under Rosetta 2
#   --force        re-download even if already installed
#   -h, --help     show this help

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

PREFIX="${PREFIX:-$REPO_ROOT/tools/bin}"
# The full extracted tree lives here (sibling of the bin/ wrapper dir).
LIBROOT="${GCTA_LIBROOT:-$REPO_ROOT/tools/gcta}"
FORCE=0
FORCE_X86="${GCTA_FORCE_X86:-0}"

usage() { grep '^#' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --x86) FORCE_X86=1; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option '$1'" >&2; usage; exit 2 ;;
    esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
BASE_URL="https://yanglab.westlake.edu.cn/software/gcta/bin"

# Ensure Rosetta 2 is present so an Intel binary can run on an arm64 Mac.
# Mirrors install_plink.sh; a no-op on Intel Macs / non-macOS.
ensure_rosetta() {
    [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]] || return 0
    if ! /usr/bin/pgrep oahd >/dev/null 2>&1; then
        echo ">>> Rosetta 2 not detected; installing (may prompt for password)..."
        softwareupdate --install-rosetta --agree-to-license || {
            echo "WARN: Rosetta install failed; the Intel gcta64 binary may not run." >&2
        }
    fi
}

# Resolve (release_name, archive_url) for this platform.
case "$OS" in
    Darwin)
        case "$ARCH" in
            arm64)
                if [[ "$FORCE_X86" -eq 1 ]]; then
                    # Intel build under Rosetta 2 (explicit fallback).
                    RELEASE="gcta-1.94.1-macOS-x86_64"
                    ensure_rosetta
                else
                    RELEASE="gcta-1.95.1-macOS-arm64"
                fi
                ;;
            x86_64) RELEASE="gcta-1.94.1-macOS-x86_64" ;;
            *) echo "ERROR: unsupported macOS arch '$ARCH'" >&2; exit 1 ;;
        esac
        ;;
    Linux)
        case "$ARCH" in
            x86_64|amd64) RELEASE="gcta-1.95.1-linux-x86_64" ;;
            aarch64|arm64)
                echo "ERROR: GCTA does not publish a Linux arm64 build." >&2
                echo "       Build from source (https://github.com/jianyangqt/gcta) or run x86_64 under emulation." >&2
                exit 1
                ;;
            *) echo "ERROR: unsupported Linux arch '$ARCH'" >&2; exit 1 ;;
        esac
        ;;
    *) echo "ERROR: unsupported OS '$OS'" >&2; exit 1 ;;
esac

WRAPPER="$PREFIX/gcta64"
INSTALL_DIR="$LIBROOT/$RELEASE"
REAL_BIN="$INSTALL_DIR/gcta64"

if [[ "$FORCE" -eq 0 && -x "$WRAPPER" && -x "$REAL_BIN" ]]; then
    echo "GCTA already installed: $WRAPPER -> $REAL_BIN"
    "$WRAPPER" 2>&1 | head -2 || true
    exit 0
fi

mkdir -p "$PREFIX" "$LIBROOT"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

URL="$BASE_URL/$RELEASE.zip"
echo ">>> Downloading GCTA: $URL"
code="$(curl -s -o /dev/null -w '%{http_code}' -I "$URL")"
if [[ "$code" != "200" ]]; then
    echo "ERROR: GCTA archive not reachable (HTTP $code): $URL" >&2
    echo "       Check https://yanglab.westlake.edu.cn/software/gcta for the current release." >&2
    exit 1
fi
curl -fsSL "$URL" -o "$TMP_DIR/gcta.zip"
unzip -q -o "$TMP_DIR/gcta.zip" -d "$TMP_DIR/extract"

# The archive extracts to a top-level <RELEASE>/ dir. gcta64 lives either at
# the root (older builds) or under bin/ (macOS arm64). Normalize to a flat tree
# where gcta64 sits next to a lib/ dir (if bundled).
SRC="$TMP_DIR/extract/$RELEASE"
[[ -d "$SRC" ]] || SRC="$(find "$TMP_DIR/extract" -maxdepth 1 -mindepth 1 -type d | head -1)"
[[ -d "$SRC" ]] || { echo "ERROR: unexpected archive layout" >&2; ls -la "$TMP_DIR/extract" >&2; exit 1; }

rm -rf "$INSTALL_DIR"
mkdir -p "$INSTALL_DIR"

# Locate the GCTA executable. Layouts vary by release:
#   - macOS arm64  : bin/gcta64  (+ lib/*.dylib via @executable_path/../lib)
#   - macOS x86_64 : gcta-<version>  (flat, no bin/, no bundled lib/)
#   - Linux x86_64 : gcta64 or gcta-<version>  (may bundle gcclib/)
GCTA_SRC=""
for cand in "$SRC/bin/gcta64" "$SRC/gcta64"; do
    [[ -f "$cand" ]] && { GCTA_SRC="$cand"; break; }
done
if [[ -z "$GCTA_SRC" ]]; then
    # Fall back to any executable file named gcta* at the archive root.
    GCTA_SRC="$(find "$SRC" -maxdepth 2 -type f -name 'gcta*' -perm -u+x 2>/dev/null \
                | grep -vE '\.(zip|txt|log|md)$' | head -1)"
fi
[[ -n "$GCTA_SRC" && -f "$GCTA_SRC" ]] || {
    echo "ERROR: gcta executable not found in archive" >&2
    ls -la "$SRC" >&2
    exit 1
}

# Install the executable as gcta64 and preserve any bundled runtime libs.
cp "$GCTA_SRC" "$INSTALL_DIR/gcta64"
[[ -d "$SRC/lib" ]] && cp -R "$SRC/lib" "$INSTALL_DIR/lib"
[[ -d "$SRC/gcclib" ]] && cp -R "$SRC/gcclib" "$INSTALL_DIR/gcclib"

chmod +x "$INSTALL_DIR/gcta64"
if [[ "$OS" == "Darwin" ]]; then
    xattr -dr com.apple.quarantine "$INSTALL_DIR" 2>/dev/null || true
fi

# Wrapper: exec the real binary, exporting the bundled lib dir for the flat
# (non-@executable_path) fallback used by some builds (e.g. gcclib on x86_64).
cat > "$WRAPPER" <<EOF
#!/bin/bash
# Auto-generated by install_gcta.sh. Runs the bundled GCTA binary.
GCTA_HOME="$INSTALL_DIR"
if [[ -d "\$GCTA_HOME/lib" ]]; then
    export DYLD_LIBRARY_PATH="\$GCTA_HOME/lib:\${DYLD_LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="\$GCTA_HOME/lib:\${LD_LIBRARY_PATH:-}"
fi
if [[ -d "\$GCTA_HOME/gcclib" ]]; then
    export DYLD_LIBRARY_PATH="\$GCTA_HOME/gcclib:\${DYLD_LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="\$GCTA_HOME/gcclib:\${LD_LIBRARY_PATH:-}"
fi
exec "\$GCTA_HOME/gcta64" "\$@"
EOF
chmod +x "$WRAPPER"

echo "Installed GCTA -> $WRAPPER"
echo "  binary tree : $INSTALL_DIR"
"$WRAPPER" 2>&1 | head -3 || true

echo ""
echo "Add to PATH for the benchmarks:"
echo "  export PATH=\"$PREFIX:\$PATH\""
