#!/usr/bin/env python3
"""Exit codes of `run_oracle.py` when the hard-call edge tools are or are not there.

Runs the oracle on the one edge fixture that needs both plink2 and PLINK 1.9,
with each tool made unreachable through its environment override, and checks
the exit code a CI job or an acceptance run would read:

* both tools present: 0;
* a tool missing, no override: 1;
* both missing with `--allow-missing-tools`: 0, the skips named in the output.

The first case needs plink2 and PLINK 1.9 installed and is skipped without
them. Uses the debug binary at `$CARGO_TARGET_DIR` or `<repo>/target` when it
exists; otherwise the oracle builds one.

    python3 tests/bgen_reference_oracle/test_run_oracle_exit_codes.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bgen_oracle.cases import plink19  # noqa: E402
from bgen_oracle.tools import Toolchain  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ORACLE = os.path.join(HERE, "run_oracle.py")
EDGE_CASE = "edges_bgen_v11"
UNREACHABLE = "/nonexistent/tool"


def empiroar_args() -> list[str]:
    target = os.environ.get("CARGO_TARGET_DIR") or os.path.join(REPO_ROOT, "target")
    binary = os.path.join(target, "debug", "empiroar")
    return ["--empiroar", binary] if os.path.exists(binary) else []


def run_oracle(env: dict[str, str], *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, ORACLE, "--case", EDGE_CASE, *empiroar_args(), *flags],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )


class EdgeToolExitCodes(unittest.TestCase):
    def assert_exit(self, done: subprocess.CompletedProcess, code: int) -> None:
        self.assertEqual(
            done.returncode, code, f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}"
        )

    def test_both_tools_present_exits_zero(self) -> None:
        if not Toolchain.discover().plink2 or plink19()[0] is None:
            self.skipTest("needs plink2 and PLINK 1.9 installed")
        self.assert_exit(run_oracle({}), 0)

    def test_a_missing_tool_without_the_override_exits_one(self) -> None:
        for env in ({"PLINK_BIN": UNREACHABLE}, {"PLINK2": UNREACHABLE}):
            with self.subTest(env=env):
                done = run_oracle(env)
                self.assert_exit(done, 1)
                self.assertIn("did not run", done.stderr)

    def test_both_missing_with_the_override_exits_zero(self) -> None:
        done = run_oracle(
            {"PLINK_BIN": UNREACHABLE, "PLINK2": UNREACHABLE}, "--allow-missing-tools"
        )
        self.assert_exit(done, 0)
        self.assertIn("--allow-missing-tools", done.stdout)
        self.assertIn("plink2 not found", done.stdout)
        self.assertIn("PLINK 1.9 not found", done.stdout)


if __name__ == "__main__":
    unittest.main()
