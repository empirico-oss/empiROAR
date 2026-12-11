"""Run sensitive-data-guard.sh against throwaway git repositories."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("sensitive-data-guard.sh")


class SensitiveDataGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q", "-b", "main")
        (self.repo / "README.md").write_text("base\n")
        (self.repo / "existing.vcf").write_text("##fileformat=VCFv4.2\n")
        self.git("add", "-A")
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True, text=True
        ).stdout

    def commit(self, message: str) -> None:
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            message,
        )

    def change(self, files: dict[str, bytes | None]) -> str:
        """Commit the given files (None deletes) and return the new head sha."""
        for name, content in files.items():
            path = self.repo / name
            if content is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        self.git("add", "-A")
        self.commit("change")
        return self.git("rev-parse", "HEAD").strip()

    def run_guard(self, head: str, **env: str) -> subprocess.CompletedProcess[str]:
        summary = self.repo.parent / f"{self.repo.name}-summary.md"
        full_env = {
            k: v for k, v in os.environ.items() if not k.startswith("SENSITIVE_DATA_")
        }
        full_env.update(
            GITHUB_STEP_SUMMARY=str(summary), SENSITIVE_DATA_MAX_BYTES="1000", **env
        )
        return subprocess.run(
            ["bash", str(SCRIPT), self.base, head],
            cwd=self.repo,
            env=full_env,
            capture_output=True,
            text=True,
        )

    def test_ordinary_change_passes(self) -> None:
        result = self.run_guard(self.change({"src/lib.rs": b"fn main() {}\n"}))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("No genotype-format or oversized files", result.stdout)

    def test_genotype_formats_are_flagged(self) -> None:
        for name in [
            "data/cohort.bed",
            "x.BIM",
            "calls.vcf.gz",
            "reads.cram",
            "s.fastq.bz2",
            "t.trees",
        ]:
            with self.subTest(name=name):
                result = self.run_guard(self.change({name: b"x"}))
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("::error file=", result.stdout)
                self.assertIn("genotype/sequence data format", result.stdout)
                self.assertIn(
                    "Personal data, including real genetic or health data",
                    result.stdout,
                )

    def test_oversized_file_is_flagged(self) -> None:
        result = self.run_guard(self.change({"big.csv": b"0" * 1001}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("file is 1001 bytes (limit 1000)", result.stdout)

    def test_file_at_limit_passes(self) -> None:
        self.assertEqual(
            self.run_guard(self.change({"ok.csv": b"0" * 1000})).returncode, 0
        )

    def test_lockfiles_are_exempt_from_size_only(self) -> None:
        self.assertEqual(
            self.run_guard(self.change({"uv.lock": b"0" * 5000})).returncode, 0
        )

    def test_modifying_an_existing_genotype_file_is_flagged(self) -> None:
        result = self.run_guard(self.change({"existing.vcf": b"##changed\n"}))
        self.assertEqual(result.returncode, 1)

    def test_deleting_a_genotype_file_passes(self) -> None:
        self.assertEqual(
            self.run_guard(self.change({"existing.vcf": None})).returncode, 0
        )

    def test_untouched_existing_files_are_not_checked(self) -> None:
        self.assertEqual(
            self.run_guard(self.change({"notes.txt": b"hi\n"})).returncode, 0
        )

    def test_reviewed_label_downgrades_to_warnings(self) -> None:
        head = self.change({"cohort.bed": b"x"})
        result = self.run_guard(head, SENSITIVE_DATA_REVIEWED="true")
        self.assertEqual(result.returncode, 0)
        self.assertIn("::warning file=", result.stdout)
        self.assertIn("cleared by the synthetic-data-reviewed label", result.stdout)

    def test_stale_label_fails_and_explains(self) -> None:
        head = self.change({"cohort.bed": b"x"})
        result = self.run_guard(
            head, SENSITIVE_DATA_REVIEWED="false", SENSITIVE_DATA_LABEL_STALE="true"
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("applied before the latest push", result.stdout)

    def test_crafted_file_name_cannot_inject_a_workflow_command(self) -> None:
        result = self.run_guard(self.change({"a,b:c%.bed": b"x"}))
        self.assertEqual(result.returncode, 1)
        self.assertIn("file=a%2Cb%3Ac%25.bed::", result.stdout)

    def test_missing_merge_base_is_an_error(self) -> None:
        self.git("checkout", "-q", "--orphan", "other")
        self.git("rm", "-rqf", ".")
        head = self.change({"x.txt": b"x"})
        result = self.run_guard(head)
        self.assertEqual(result.returncode, 2)
        self.assertIn("no merge base", result.stderr)


if __name__ == "__main__":
    unittest.main()
