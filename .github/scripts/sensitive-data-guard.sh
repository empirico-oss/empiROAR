#!/usr/bin/env bash
# Flag files a pull request adds or modifies that could carry real genetic data:
# genotype/sequence formats by extension, and any file over a size threshold. This
# is a best-effort backstop based on file names and sizes only; it cannot tell
# synthetic data from real data.
#
# Usage: sensitive-data-guard.sh <base-sha> <head-sha>
#
# The working tree must be a checkout of <head-sha>: sizes are read from it, so only
# the head side's blobs need to be present (a `blob:none` partial clone is enough).
# Exits 1 when anything is flagged, unless SENSITIVE_DATA_REVIEWED=true, in which
# case findings are reported as warnings and the script exits 0. That override is how
# a maintainer signs off on synthetic fixtures.
# SENSITIVE_DATA_LABEL_STALE=true means the label is on the PR but was applied before
# the latest push; it only changes the failure message.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <base-sha> <head-sha>" >&2
    exit 2
fi
base_sha="$1"
head_sha="$2"
max_bytes="${SENSITIVE_DATA_MAX_BYTES:-1048576}"
reviewed="${SENSITIVE_DATA_REVIEWED:-false}"
label_stale="${SENSITIVE_DATA_LABEL_STALE:-false}"

# `git diff --name-only` prints repo-root-relative paths.
cd "$(git rev-parse --show-toplevel)"

# Genotype, sequence and tree-sequence formats and their indexes, optionally
# compressed. `.bed` also matches UCSC interval files and `.sample` matches config
# templates such as `.env.sample`; BGEN `.sample` files hold sample IDs, so both stay
# in and a reviewed label clears the false positives.
data_ext_re='\.(bed|bim|fam|bgen|bgi|pgen|pvar|psam|vcf|bcf|tbi|csi|bam|bai|cram|crai|sam|fastq|fq|gen|sample|trees)(\.(gz|bgz|zst|xz|bz2))?$'

# Generated lockfiles are exempt from the size limit only; uv.lock alone is over 1 MiB.
size_exempt_re='(^|/)(uv\.lock|Cargo\.lock|poetry\.lock|yarn\.lock|pnpm-lock\.yaml|package-lock\.json)$'

if ! merge_base="$(git merge-base "$base_sha" "$head_sha")"; then
    echo "error: no merge base between $base_sha and $head_sha; is the history fetched?" >&2
    exit 2
fi

# Written to a file rather than read through process substitution, whose exit status
# `set -e` never sees: a failing diff must fail the check, not pass it as "no changes".
# Added, copied, modified and type-changed paths; deletions can't leak data.
changed="$(mktemp "${TMPDIR:-/tmp}/sensitive-data-guard.XXXXXX")"
trap 'rm -f "$changed"' EXIT
git diff --name-only --no-renames --diff-filter=ACMT -z "$merge_base" "$head_sha" >"$changed"

level=error
[[ "$reviewed" == "true" ]] && level=warning

# Workflow-command property values must not carry `%`, CR, LF, `:` or `,` raw, or a
# crafted file name could end the annotation and start a new command.
escape_property() {
    local s="$1"
    s="${s//'%'/%25}"
    s="${s//$'\r'/%0D}"
    s="${s//$'\n'/%0A}"
    s="${s//:/%3A}"
    s="${s//,/%2C}"
    printf '%s' "$s"
}

findings=0
flag() {
    local path="$1" reason="$2"
    echo "::${level} file=$(escape_property "$path")::${reason}"
    # shellcheck disable=SC2016 # literal backticks: Markdown code span in the summary
    printf -- '- `%s`: %s\n' "$(printf '%s' "$path" | tr '\r\n`' '???')" "$reason" \
        >>"${GITHUB_STEP_SUMMARY:-/dev/null}"
    findings=$((findings + 1))
}

while IFS= read -r -d '' path; do
    shopt -s nocasematch
    if [[ "$path" =~ $data_ext_re ]]; then
        flag "$path" "genotype/sequence data format"
    fi
    shopt -u nocasematch
    if [[ -f "$path" && ! -L "$path" && ! "$path" =~ $size_exempt_re ]]; then
        size="$(wc -c <"$path" | tr -d ' ')"
        if ((size > max_bytes)); then
            flag "$path" "file is ${size} bytes (limit ${max_bytes})"
        fi
    fi
done <"$changed"

if ((findings == 0)); then
    echo "No genotype-format or oversized files added or modified."
    exit 0
fi

if [[ "$reviewed" == "true" ]]; then
    echo "${findings} finding(s) cleared by the synthetic-data-reviewed label." |
        tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
    exit 0
fi

{
    echo
    echo "Personal data, including real genetic or health data, must never be committed"
    echo "(see CONTRIBUTING.md). If these files are synthetic, a maintainer can review them"
    echo "and apply the \`synthetic-data-reviewed\` label to clear this check."
    if [[ "$label_stale" == "true" ]]; then
        echo
        echo "The label is on this pull request, but it was applied before the latest push."
        echo "A maintainer must review the new commits, then remove and re-apply the label."
    fi
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
exit 1
