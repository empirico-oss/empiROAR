"""Summarize how much a job's restored Rust cache actually saved.

Standard library only. ``Swatinem/rust-cache`` saves on a job's first run for a
key and, on an exact key match, never saves again ("Cache up-to-date"). A cache
written by a partial run (an early test failure with ``cache-on-failure``, or a
step set that gained steps after the cache was written) therefore stays incomplete until the lockfile
changes, and every later run silently recompiles the missing dependencies.

This reads the cargo output the job already captured. Registry crates print
``Compiling name vX.Y.Z`` with no ``(path)`` suffix; workspace crates print the
path, so counting the former measures dependency compilation. It prints a
Markdown summary (for ``$GITHUB_STEP_SUMMARY``) and, when the cache restored on an
exact key yet many dependencies compiled anyway, a ``::warning`` annotation that
names the remedy.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

# A healthy exact hit still recompiles a few crates whose build scripts are keyed
# on something other than the cache (intel-mkl-src, lax and ndarray-linalg on every
# run). The limit sits well above that and well below the
# dozens of crates a stale cache costs.
EXACT_HIT_DEPENDENCY_LIMIT = 10

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_COMPILING = re.compile(r"^\s*Compiling (?P<name>\S+) v(?P<version>\S+)(?P<rest>.*)$")


def count_dependency_compiles(log_text: str) -> Counter[str]:
    """Count registry-crate compilations per crate name in one cargo log.

    Args:
        log_text: Human-format cargo output, with or without ANSI colour.

    Returns:
        A counter keyed by crate name. Workspace crates (the ``Compiling`` line
        ends in a ``(path)``) are excluded because they are rebuilt by design.
    """
    counts: Counter[str] = Counter()
    for raw_line in log_text.splitlines():
        match = _COMPILING.match(_ANSI.sub("", raw_line))
        if match and "(" not in match["rest"]:
            counts[match["name"]] += 1
    return counts


def render_report(cache_hit: str, per_log: dict[str, Counter[str]]) -> tuple[str, str | None]:
    """Build the Markdown summary and the optional warning annotation.

    Args:
        cache_hit: The rust-cache ``cache-hit`` output: ``"true"`` for an exact key
            match, ``"false"`` for a fallback or miss, anything else when unknown.
        per_log: Dependency compile counts keyed by log file name.

    Returns:
        ``(markdown, warning)``; ``warning`` is ``None`` unless an exact hit still
        compiled more than ``EXACT_HIT_DEPENDENCY_LIMIT`` dependencies.
    """
    total = sum(sum(counts.values()) for counts in per_log.values())
    state = {"true": "exact key match", "false": "miss or fallback restore"}.get(cache_hit, "unknown")
    lines = [
        "### Rust cache effectiveness",
        "",
        f"- rust-cache restore: {state}",
        f"- registry crates compiled this run: {total}",
        "",
        "| Log | Registry crates compiled |",
        "|---|---|",
    ]
    lines += [f"| `{name}` | {sum(counts.values())} |" for name, counts in sorted(per_log.items())]
    warning = None
    if cache_hit == "true" and total > EXACT_HIT_DEPENDENCY_LIMIT:
        warning = (
            f"The Rust cache restored on an exact key match but {total} registry crates were "
            "compiled anyway, so the saved cache is missing artifacts this job builds. "
            "rust-cache does not re-save on an exact match; change Cargo.lock or the "
            "rust-cache prefix-key in .github/actions/rust-ci/action.yml to write a fresh cache."
        )
    return "\n".join(lines) + "\n", warning


def main(argv: list[str]) -> int:
    """Print the report for the given logs; always exits 0 so it never fails a job.

    Args:
        argv: ``--cache-hit VALUE``, optional ``--summary-file PATH``, then the cargo log paths. Missing logs are
            skipped because the step runs even when an earlier step failed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-hit", default="", help="rust-cache `cache-hit` output")
    parser.add_argument(
        "--summary-file",
        type=Path,
        help="append the Markdown here (the job's $GITHUB_STEP_SUMMARY); the warning goes to stdout only",
    )
    parser.add_argument("logs", nargs="*", type=Path)
    args = parser.parse_args(argv)
    per_log = {
        path.name: count_dependency_compiles(path.read_text(errors="replace"))
        for path in args.logs
        if path.is_file()
    }
    markdown, warning = render_report(args.cache_hit, per_log)
    sys.stdout.write(markdown)
    if args.summary_file:
        with args.summary_file.open("a") as summary:
            summary.write(markdown)
    if warning:
        print(f"::warning title=Rust cache is stale::{warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
