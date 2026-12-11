"""Locating external tools, and recording exactly which ones ran.

Shared by every reference oracle in this repository. A skip is a *result*, not
an absence: each check reports which tool it needed and whether one was found,
and the versions go into the run summary, so a green run on a machine with
nothing installed cannot be mistaken for a green run that actually compared
something.

What is deliberately **not** here: fixtures, expected values, or per-format
checks. Those stay next to the format they describe, because a shared catalogue
of expected genotypes would hide the traps each format has — VCF's multiallelic
normalisation, PLINK 1's A1/A2, BGEN's C/D framing, PGEN's two-bit table.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    OK = "OK"
    SKIPPED = "SKIPPED"
    FAIL = "FAIL"


@dataclass
class CheckResult:
    """One assertion against one external tool."""

    name: str
    status: Status
    detail: str = ""

    def line(self) -> str:
        suffix = f" — {self.detail}" if self.detail else ""
        return f"    [{self.status.value:7}] {self.name}{suffix}"


def skipped(name: str, tool: str) -> CheckResult:
    return CheckResult(name, Status.SKIPPED, f"{tool} not found")


def ok(name: str) -> CheckResult:
    return CheckResult(name, Status.OK, "")


def failed(name: str, detail: str) -> CheckResult:
    return CheckResult(name, Status.FAIL, detail)


@dataclass
class Toolchain:
    """The external binaries this run was able to find.

    `discover` takes `(binary name, environment override)` pairs so a caller can
    point at a build that is not on `PATH` — which matters in practice, since
    the Homebrew `plink2` differs from the official one in ways that show up in
    exported files.
    """

    paths: dict[str, str] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)

    @classmethod
    def discover(cls, tools: Sequence[tuple[str, str]]) -> "Toolchain":
        chain = cls()
        for binary, env in tools:
            path = os.environ.get(env) or shutil.which(binary)
            if path and os.path.exists(path):
                chain.paths[binary] = path
                chain.versions[binary] = version_of(path)
        return chain

    def get(self, binary: str) -> str | None:
        return self.paths.get(binary)

    def summary(self) -> str:
        if not self.versions:
            return "no external tools found; every external check will be SKIPPED"
        return "; ".join(
            f"{name}: {version}" for name, version in sorted(self.versions.items())
        )


def version_of(path: str) -> str:
    """Best-effort version string. Tools disagree about how to be asked."""
    for args in (["--version"], ["-version"], []):
        try:
            done = subprocess.run(
                [path, *args], capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = (done.stdout or done.stderr).strip().splitlines()
        if text:
            return text[0].strip()
    return "unknown version"


def run(command: list[str], cwd: str | None = None) -> subprocess.CompletedProcess:
    """Run a command, capturing both streams for the failure message."""
    return subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, timeout=600, check=False
    )


def combined_output(done: subprocess.CompletedProcess) -> str:
    """Both streams as one string.

    plink2 prints its progress to stdout and its *warnings* to stderr, so a
    check that reads only one of them silently misses the line saying a variant
    was dropped.
    """
    return f"{done.stdout or ''}\n{done.stderr or ''}"


def require_success(done: subprocess.CompletedProcess, what: str) -> str | None:
    """`None` when the command succeeded, else a one-line explanation."""
    if done.returncode == 0:
        return None
    tail = (done.stderr or done.stdout or "").strip().splitlines()
    return f"{what} exited {done.returncode}: {tail[-1] if tail else 'no output'}"


def debug_empiroar(repo_root: str) -> str:
    """Where `cargo build` puts the debug CLI: under `$CARGO_TARGET_DIR` when set
    (relative to the working directory, as cargo reads it), else `<repo>/target`."""
    target = os.environ.get("CARGO_TARGET_DIR") or os.path.join(repo_root, "target")
    return os.path.join(target, "debug", "empiroar")


def build_empiroar(repo_root: str) -> str:
    """Build the debug CLI and return its path."""
    print("Building empiroar (debug)...")
    done = run(
        [
            "cargo",
            "build",
            "--manifest-path",
            os.path.join(repo_root, "Cargo.toml"),
            "-p",
            "empiroar-cli",
            "--bin",
            "empiroar",
        ]
    )
    problem = require_success(done, "cargo build")
    if problem:
        raise SystemExit(problem)
    return debug_empiroar(repo_root)


def report(tally: dict[Status, int], allow_all_skipped: bool) -> int:
    """Print the summary and return the process exit code.

    A run where everything skipped exits non-zero unless that was asked for: a
    silent all-skip is indistinguishable from a pass.
    """
    print(
        f"Summary: {tally[Status.OK]} OK, {tally[Status.SKIPPED]} SKIPPED, "
        f"{tally[Status.FAIL]} FAIL"
    )
    if tally[Status.FAIL]:
        return 1
    if tally[Status.OK] == 0 and not allow_all_skipped:
        print(
            "\nNothing was actually compared: every external check skipped. Install "
            "the tools this oracle needs, or pass --allow-all-skipped if that is "
            "expected here.",
        )
        return 2
    return 0
