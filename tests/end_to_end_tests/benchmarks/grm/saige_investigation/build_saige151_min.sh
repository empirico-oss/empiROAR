#!/usr/bin/env bash
#
# Build the CURRENT SAIGE source's sparse-GRM path (SAIGE_fitGLMM_fast.cpp) as a
# minimal, self-contained R package `SAIGEmin`, to confirm the createSparseGRM
# leading-sample corruption is present in the LATEST SAIGE code (not just the
# bioconda 1.3.1 package).
#
# Rationale: the full SAIGE build needs pixi + a bundled plink-ng + savvy. But
# the entire createSparseGRM / setgeno / get_DiagofKin path lives in
# SAIGE_fitGLMM_fast.cpp and only depends on Armadillo + TBB + SuperLU (all in
# the bioconda env). We compile that ONE file verbatim (no edits) plus getMem,
# generate RcppExports, and link against the bioconda env's libs using the
# system Apple clang. A tbb include shim maps the source's
# <oneapi/tbb/concurrent_vector.h> to the classic <tbb/concurrent_vector.h>.
#
# Usage:
#   SAIGE_SRC=/path/to/SAIGE tests/end_to_end_tests/benchmarks/grm/saige_investigation/build_saige151_min.sh [WORKDIR]
# Then run the repro driver it prints.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
SAIGE_SRC="${SAIGE_SRC:-$HOME/repos/SAIGE}"
WORK="${1:-$REPO_ROOT/agents/.tmp/saige151src}"
SAIGE_ENV_FILE="${SAIGE_ENV_FILE:-$REPO_ROOT/tools/saige/saige_env.sh}"

[[ -f "$SAIGE_SRC/src/SAIGE_fitGLMM_fast.cpp" ]] || {
    echo "ERROR: SAIGE source not found at $SAIGE_SRC (set SAIGE_SRC)" >&2; exit 1; }
# shellcheck disable=SC1090
source "$SAIGE_ENV_FILE"
PREFIX="$SAIGE_ENV_PREFIX"
RBIN="$PREFIX/bin/R"

PKG="$WORK/SAIGEmin"
rm -rf "$WORK" && mkdir -p "$PKG/src/oneapi/tbb" "$PKG/R" "$WORK/bin" "$WORK/rlib"

cp "$SAIGE_SRC/src/SAIGE_fitGLMM_fast.cpp" "$PKG/src/"
cp "$SAIGE_SRC/src/getMem.cpp" "$PKG/src/"
cp "$SAIGE_SRC/src/getMem.hpp" "$PKG/src/"
# include shim: source uses <oneapi/tbb/...>; env ships classic tbb
echo '#include <tbb/concurrent_vector.h>' > "$PKG/src/oneapi/tbb/concurrent_vector.h"

cat > "$PKG/DESCRIPTION" <<EOF
Package: SAIGEmin
Type: Package
Title: Minimal verbatim SAIGE sparse-GRM path for bug repro
Version: 0.0.1
Author: repro
Maintainer: repro <repro@example.com>
Description: Compiles the unmodified SAIGE SAIGE_fitGLMM_fast.cpp in isolation.
License: GPL-3
Imports: Rcpp, RcppParallel
LinkingTo: Rcpp, RcppArmadillo, RcppParallel
SystemRequirements: C++14
EOF
cat > "$PKG/NAMESPACE" <<EOF
useDynLib(SAIGEmin, .registration=TRUE)
importFrom(Rcpp, evalCpp)
import(RcppParallel)
exportPattern("^[[:alpha:]]+")
EOF
cat > "$PKG/src/Makevars" <<EOF
PKG_CPPFLAGS = -DARMA_64BIT_WORD=1 -D__STDC_FORMAT_MACROS -w -I. -I$PREFIX/include
CXX_STD = CXX14
PKG_LIBS = -L$PREFIX/lib -lsuperlu -ltbb \$(shell \$(R_HOME)/bin/Rscript -e "RcppParallel::RcppParallelLibs()")
EOF

"$PREFIX/bin/Rscript" -e "Rcpp::compileAttributes('$PKG')"

# System clang wrappers named as the env's R Makeconf expects.
SDK="$(xcrun --show-sdk-path)"
for name in clang clang++; do
    tgt="arm64-apple-darwin20.0.0-$name"
    cat > "$WORK/bin/$tgt" <<EOF
#!/bin/sh
exec "$(xcrun -f $name)" -isysroot "$SDK" "\$@"
EOF
    chmod +x "$WORK/bin/$tgt"
done
# blank the env's FLIBS/BLAS (point at a missing gfortran path; unused here)
printf 'FLIBS=\nBLAS_LIBS=\nLAPACK_LIBS=\n' > "$WORK/Makevars.user"

PATH="$WORK/bin:$PATH" R_LIBS_USER="$WORK/rlib" R_MAKEVARS_USER="$WORK/Makevars.user" \
    "$RBIN" CMD INSTALL --library="$WORK/rlib" "$PKG"

echo ""
echo "Built SAIGEmin (verbatim SAIGE sparse-GRM path) into $WORK/rlib"
echo "Run the repro driver, e.g.:"
echo "  R_LIBS_USER=$WORK/rlib $PREFIX/bin/Rscript $SCRIPT_DIR/saige151_repro_driver.R <plink_prefix>"
