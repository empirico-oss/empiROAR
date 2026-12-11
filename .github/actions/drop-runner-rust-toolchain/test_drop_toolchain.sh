#!/usr/bin/env bash
# The rust-ci and rust-coverage actions drop the runner image's preinstalled
# stable toolchain before rust-cache hashes installed toolchains into its key.
#
# Seams:
# - each caller invokes the shared drop action before its rust-cache step
# - the shared step uninstalls stable and prints the active compiler
# - a toolchain list with no stable line does not call uninstall
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
action="${here}/action.yml"
actions_dir=$(cd "${here}/.." && pwd)
bash -n "$0"

if ! grep -q 'rustup toolchain uninstall stable' "$action"; then
  echo "action.yml does not uninstall the preinstalled stable toolchain" >&2
  exit 1
fi
for caller in rust-ci rust-coverage; do
  file="${actions_dir}/${caller}/action.yml"
  drop_line=$(grep -n 'uses: ./.github/actions/drop-runner-rust-toolchain' "$file" | head -1 | cut -d: -f1)
  cache_line=$(grep -n 'uses: Swatinem/rust-cache' "$file" | head -1 | cut -d: -f1)
  if [[ -z "$drop_line" || -z "$cache_line" || "$drop_line" -ge "$cache_line" ]]; then
    echo "${caller}: drop step (line ${drop_line:-missing}) is not before the cache step (line ${cache_line:-missing})" >&2
    exit 1
  fi
done

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

# A rustup that records its argv and dies if the list consumer closes early.
cat >"${tmpdir}/rustup" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >>"${RUSTUP_LOG}"
if [[ "${1:-}" == "toolchain" && "${2:-}" == "list" ]]; then
  printf '%s\n' "stable-x86_64-unknown-linux-gnu (active, default)"
  printf '%s\n' "1.89-x86_64-unknown-linux-gnu"
fi
EOF
chmod +x "${tmpdir}/rustup"

cat >"${tmpdir}/rustc" <<'EOF'
#!/usr/bin/env bash
echo "rustc 1.89.0 (test)"
EOF
chmod +x "${tmpdir}/rustc"

export RUSTUP_LOG="${tmpdir}/rustup.log"
export PATH="${tmpdir}:${PATH}"

step=$(mktemp)
# The step is the indented run block of "Drop the runner's preinstalled Rust toolchain".
awk '
  $0 ~ /name: Drop the runner/ { grab=1; next }
  grab && $0 ~ /^        set -euo pipefail/ { printing=1 }
  printing && $0 !~ /^        / { exit }
  printing { sub(/^        /, ""); print }
' "$action" >"$step"

echo "=== extracted step ==="
cat "$step"
bash -n "$step"
bash "$step"

if ! grep -qx 'toolchain uninstall stable' "$RUSTUP_LOG"; then
  echo "step did not uninstall stable; log:" >&2
  cat "$RUSTUP_LOG" >&2
  exit 1
fi
step_out=$(bash "$step")
if ! grep -q 'rustc 1.89.0 (test)' <<<"$step_out"; then
  echo "step did not print the active compiler; output:" >&2
  printf '%s\n' "$step_out" >&2
  exit 1
fi

# No preinstalled stable: the step must leave the pinned toolchain alone.
: >"$RUSTUP_LOG"
cat >"${tmpdir}/rustup" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >>"${RUSTUP_LOG}"
if [[ "${1:-}" == "toolchain" && "${2:-}" == "list" ]]; then
  printf '%s\n' "1.89-x86_64-unknown-linux-gnu (active, default)"
fi
if [[ "${1:-}" == "toolchain" && "${2:-}" == "uninstall" ]]; then
  echo "uninstalled ${3:-} with no stable present" >&2
  exit 1
fi
EOF
chmod +x "${tmpdir}/rustup"
bash "$step" >/dev/null
if grep -q 'toolchain uninstall' "$RUSTUP_LOG"; then
  echo "step uninstalled a toolchain when stable was absent; log:" >&2
  cat "$RUSTUP_LOG" >&2
  exit 1
fi

echo "host toolchain step ok"
