#!/usr/bin/env bash
#
# Self-contained, SHAREABLE reproducer for the SAIGE createSparseGRM leading-sample
# corruption. Uses ONLY synthetic data (no proprietary samples) and SAIGE's own
# official createSparseGRM.R CLI.
#
# What it shows: on a plain synthetic PLINK1 fileset, SAIGE's sparse GRM assigns
# physically-impossible self-relatedness (diagonal) to the first one-to-a-few
# samples in the .fam (e.g. 3.4, 6.7, 8.2 where the correct value is ~1.0) and
# emits hundreds of spurious "related" pairs involving those samples. The
# affected rows are FILE POSITIONS, not particular samples: shuffling the .fam
# moves the corruption to whoever sits at the front.
#
# Requirements:
#   - a SAIGE install exposing createSparseGRM.R. Point to it via SAIGE_ENV_FILE
#     (an env file defining saige_create_sparse_grm(); see install_saige.sh) OR
#     ensure `createSparseGRM.R` is on PATH.
#   - python3 with numpy (uses the repo .venv by default).
#
# Usage:
#   tests/end_to_end_tests/benchmarks/grm/saige_investigation/saige_bug_repro.sh [N] [M] [OUTDIR]
#     N       samples   (default 200)
#     M       markers   (default 500)
#     OUTDIR  work dir   (default: mktemp)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"

N="${1:-200}"
M="${2:-500}"
OUTDIR="${3:-$(mktemp -d)}"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
SAIGE_ENV_FILE="${SAIGE_ENV_FILE:-$REPO_ROOT/tools/saige/saige_env.sh}"

mkdir -p "$OUTDIR"
echo ">>> work dir: $OUTDIR   (N=$N samples, M=$M markers)"

# 1. synthetic PLINK (deterministic; related pairs + no missing for clarity)
"$PYTHON" "$SCRIPT_DIR/make_synth_plink.py" \
    --out "$OUTDIR/synth" --samples "$N" --markers "$M" \
    --min-maf 0.1 --missing 0.0 --related-pairs 2 --seed 42

# 2. run SAIGE's OFFICIAL createSparseGRM.R
if [[ -f "$SAIGE_ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$SAIGE_ENV_FILE"
    RUN() { saige_create_sparse_grm "$@"; }
elif command -v createSparseGRM.R >/dev/null 2>&1; then
    RUN() { createSparseGRM.R "$@"; }
else
    echo "ERROR: no SAIGE env file ($SAIGE_ENV_FILE) and createSparseGRM.R not on PATH" >&2
    exit 1
fi

RUN --plinkFile="$OUTDIR/synth" \
    --nThreads=1 \
    --outputPrefix="$OUTDIR/saige" \
    --numRandomMarkerforSparseKin="$M" \
    --relatednessCutoff=0.05 > "$OUTDIR/saige.log" 2>&1 || {
        echo "SAIGE run failed; see $OUTDIR/saige.log" >&2; exit 1; }

MTX="$(ls "$OUTDIR"/saige*.sparseGRM.mtx 2>/dev/null | head -1)"
IDS="$MTX.sampleIDs.txt"

# 3. compare SAIGE's diagonal to the correct value (SAIGE's own standardization
#    recipe: round-impute missing, recompute freq, standardize). No missing here,
#    so this equals the exact VanRaden diagonal.
"$PYTHON" - "$OUTDIR/synth" "$MTX" "$IDS" <<'PY'
import sys
import numpy as np

pref, mtx, idsf = sys.argv[1], sys.argv[2], sys.argv[3]
fam = [ln.split()[0] for ln in open(pref + ".fam")]
n = len(fam)
m = sum(1 for _ in open(pref + ".bim"))
raw = open(pref + ".bed", "rb").read()
data = np.frombuffer(raw[3:], dtype=np.uint8)
nbyte = (n + 3) // 4
lut = {0: 0.0, 1: np.nan, 2: 1.0, 3: 2.0}
d = np.zeros((m, n))
for j in range(m):
    b = data[j * nbyte:(j + 1) * nbyte]
    codes = np.zeros(nbyte * 4, dtype=np.uint8)
    for k in range(4):
        codes[k::4] = (b >> (2 * k)) & 3
    d[j] = [lut[c] for c in codes[:n]]

miss = np.isnan(d)
p = np.nansum(d, 1) / (2 * (~miss).sum(1))
fill = np.round(2 * p)
df = d.copy()
for i in range(m):
    df[i, miss[i]] = fill[i]
p2 = df.sum(1) / (2 * n)
sd = np.sqrt(2 * p2 * (1 - p2))
invsd = np.where(sd > 0, 1 / sd, 0.0)
Z = (df - 2 * p2[:, None]) * invsd[:, None]
oracle = (Z * Z).sum(0) / m

sid = [ln.strip() for ln in open(idsf)]
diag = np.full(n, np.nan)
pairs = []
for ln in open(mtx):
    if ln.startswith("%"):
        continue
    q = ln.split()
    if len(q) != 3:
        continue
    i, j, v = int(q[0]), int(q[1]), float(q[2])
    if i == j:
        diag[i - 1] = v
    else:
        pairs.append((i - 1, j - 1, v))

bad = np.where(np.abs(diag - oracle) > 0.2)[0]
print(f"\nsamples={n} markers={m}")
print(f"corrupted diagonals (|SAIGE - correct| > 0.2): {len(bad)}")
for b in bad:
    print(f"  file row {b + 1:>4} id {sid[b]:>8}  SAIGE diag = {diag[b]:.3f}   "
          f"correct = {oracle[b]:.3f}")
badset = set(int(x) for x in bad)
spur = [(sid[i], sid[j], v, float(Z[:, i] @ Z[:, j]) / m)
        for i, j, v in pairs if (i in badset or j in badset)
        and abs(float(Z[:, i] @ Z[:, j]) / m) < 0.02]
print(f"spurious related pairs involving corrupted samples: {len(spur)}")
for a, b, v, t in spur[:5]:
    print(f"  ({a},{b})  SAIGE = {v:.3f}   correct ~= {t:.3f}")
if len(bad):
    print("\nRESULT: REPRODUCED - SAIGE assigns impossible self-relatedness to "
          "leading file samples.")
else:
    print("\nRESULT: not reproduced in this run (corruption is heap-layout "
          "dependent; try a different N/M or re-run).")
PY

echo ""
echo ">>> artifacts in $OUTDIR (synth.{bed,bim,fam}, saige*.mtx, saige.log)"
