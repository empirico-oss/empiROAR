#!/usr/bin/env python3
"""Exit codes of `dosage_parity.py` and `probe_gp_half_units.py`.

Runs the oracle on the `ds_only` fixture, and the probe, with plink2 found,
made unreachable through `PLINK2`, or pointed at an existing file that is not
executable, and checks the exit code a CI job or an acceptance run would read:

* plink2 present: 0;
* plink2 missing, no override: 1;
* plink2 missing with `--allow-missing-tools`: 0, the skip named in the output;
* `PLINK2`, or the oracle's `--empiroar`, naming a non-executable file: 1,
  with a message naming the override;
* an unknown `--fixture` name, even next to a valid one: 1.

The plink2-present cases are skipped without plink2. Uses the debug binary
at `$CARGO_TARGET_DIR` or `<repo>/target` when it exists; otherwise the oracle
builds one.

    python3 tests/vcf_reference_oracle/test_dosage_parity_exit_codes.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import Toolchain, debug_empiroar  # noqa: E402

ORACLE = os.path.join(HERE, "dosage_parity.py")
PROBE = os.path.join(HERE, "probe_gp_half_units.py")
UNREACHABLE = "/nonexistent/tool"


def empiroar_args() -> list[str]:
    binary = debug_empiroar(REPO_ROOT)
    return ["--empiroar", binary] if os.path.exists(binary) else []


def run_script(
    script: str, env: dict[str, str], *flags: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, script, *flags],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )


def run_oracle(env: dict[str, str], *flags: str) -> subprocess.CompletedProcess:
    return run_script(ORACLE, env, "--fixture", "ds_only", *empiroar_args(), *flags)


def plink2_found() -> bool:
    return Toolchain.discover([("plink2", "PLINK2")]).get("plink2") is not None


class ExitCodes(unittest.TestCase):
    def setUp(self) -> None:
        handle = tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False)
        handle.write("#!/bin/sh\n")
        handle.close()
        os.chmod(handle.name, 0o644)
        self.not_executable = handle.name
        self.addCleanup(os.remove, handle.name)

    def assert_exit(self, done: subprocess.CompletedProcess, code: int) -> None:
        self.assertEqual(
            done.returncode, code, f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}"
        )

    def test_plink2_present_exits_zero(self) -> None:
        if not plink2_found():
            self.skipTest("needs plink2 installed")
        for done in (run_oracle({}), run_script(PROBE, {})):
            with self.subTest(command=done.args[1]):
                self.assert_exit(done, 0)

    def test_plink2_missing_without_the_override_exits_one(self) -> None:
        done = run_oracle({"PLINK2": UNREACHABLE})
        self.assert_exit(done, 1)
        self.assertIn("did not run", done.stderr)
        done = run_script(PROBE, {"PLINK2": UNREACHABLE})
        self.assert_exit(done, 1)
        self.assertIn("plink2 not found", done.stdout)

    def test_plink2_missing_with_the_override_exits_zero(self) -> None:
        done = run_oracle({"PLINK2": UNREACHABLE}, "--allow-missing-tools")
        self.assert_exit(done, 0)
        self.assertIn("--allow-missing-tools", done.stdout)
        self.assertIn("plink2 not found", done.stdout)
        done = run_script(PROBE, {"PLINK2": UNREACHABLE}, "--allow-missing-tools")
        self.assert_exit(done, 0)
        self.assertIn("plink2 not found", done.stdout)

    def test_a_non_executable_plink2_exits_one_naming_the_override(self) -> None:
        env = {"PLINK2": self.not_executable}
        for done in (run_oracle(env), run_script(PROBE, env)):
            with self.subTest(command=done.args[1]):
                self.assert_exit(done, 1)
                self.assertIn(f"PLINK2 is {self.not_executable}", done.stderr)
                self.assertIn("not an executable file", done.stderr)

    def test_a_non_executable_empiroar_exits_one_naming_the_override(self) -> None:
        done = run_script(ORACLE, {}, "--empiroar", self.not_executable)
        self.assert_exit(done, 1)
        self.assertIn(
            f"--empiroar (or $EMPIROAR) is {self.not_executable}", done.stderr
        )

    def test_an_unknown_fixture_exits_one_next_to_a_valid_one(self) -> None:
        done = run_script(ORACLE, {}, "--fixture", "ds_only", "--fixture", "nope")
        self.assert_exit(done, 1)
        self.assertIn("unknown fixture(s) ['nope']", done.stderr)


if __name__ == "__main__":
    unittest.main()
