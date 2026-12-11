"""The rust-ci cache report separates registry crates from workspace crates and
warns only when an exact cache hit still compiled many dependencies."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import report_rust_cache as report

COLOURED = "\x1b[1m\x1b[92m   Compiling\x1b[0m serde v1.0.228"
WORKSPACE = "   Compiling empiroar-core v0.3.0 (/home/runner/work/empiroar/empiroar/crates/empiroar-core)"


class CountDependencyCompilesTest(unittest.TestCase):
    def test_registry_crates_count_and_workspace_crates_do_not(self) -> None:
        log = "\n".join([COLOURED, "   Compiling serde v1.0.228", WORKSPACE, "   Compiling syn v2.0.1"])
        self.assertEqual(report.count_dependency_compiles(log), Counter({"serde": 2, "syn": 1}))

    def test_non_compiling_lines_are_ignored(self) -> None:
        log = "    Finished `test` profile in 1.0s\n     Running unittests src/lib.rs\ntest a ... ok\n"
        self.assertEqual(report.count_dependency_compiles(log), Counter())


class RenderReportTest(unittest.TestCase):
    def test_exact_hit_with_many_compiles_warns(self) -> None:
        markdown, warning = report.render_report("true", {"a.log": Counter({"x": 11})})
        self.assertIn("exact key match", markdown)
        self.assertIn("11", markdown)
        assert warning is not None
        self.assertIn("prefix-key", warning)

    def test_exact_hit_at_the_limit_does_not_warn(self) -> None:
        _, warning = report.render_report("true", {"a.log": Counter({"x": report.EXACT_HIT_DEPENDENCY_LIMIT})})
        self.assertIsNone(warning)

    def test_miss_never_warns(self) -> None:
        markdown, warning = report.render_report("false", {"a.log": Counter({"x": 400})})
        self.assertIn("miss or fallback restore", markdown)
        self.assertIsNone(warning)


class MainTest(unittest.TestCase):
    def test_missing_logs_are_skipped_and_exit_is_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            present = Path(tmp, "present.log")
            present.write_text("   Compiling serde v1.0.228\n")
            self.assertEqual(report.main(["--cache-hit", "true", str(present), str(Path(tmp, "absent.log"))]), 0)

    def test_summary_file_gets_markdown_without_the_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp, "a.log")
            log.write_text("   Compiling serde v1.0.228\n" * 11)
            summary = Path(tmp, "summary.md")
            report.main(["--cache-hit", "true", "--summary-file", str(summary), str(log)])
            text = summary.read_text()
            self.assertIn("registry crates compiled this run: 11", text)
            self.assertNotIn("::warning", text)


if __name__ == "__main__":
    unittest.main()
