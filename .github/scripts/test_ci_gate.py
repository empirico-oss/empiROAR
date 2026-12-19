"""Unit tests for ci_gate.py, plus drift checks against the real workflow files."""

import json
import re
import unittest
from pathlib import Path

import ci_gate

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / "workflows"
UPLOAD_GATE = (
    "github.event.repository.private && (github.event_name != "
    "'pull_request' || github.event.pull_request.head.repo.full_name == "
    "github.repository)"
)


def _needs(**results: str) -> dict[str, dict[str, object]]:
    return {job: {"result": result, "outputs": {}} for job, result in results.items()}


def _failing(rows: list[ci_gate.Row]) -> dict[str, str]:
    return {row.job: row.problem or "" for row in rows if not row.ok}


class EvaluateTests(unittest.TestCase):
    def test_all_expected_outcomes_pass(self) -> None:
        rows = ci_gate.evaluate(
            _needs(changes="success", unit="success", heavy="skipped", other="success"),
            {
                "changes": "required",
                "unit": "required",
                "heavy": "conditional:false",
                "other": "conditional:true",
            },
        )
        self.assertEqual(_failing(rows), {})

    def test_unexpected_skip_of_required_job_fails(self) -> None:
        rows = ci_gate.evaluate(_needs(unit="skipped"), {"unit": "required"})
        self.assertIn("unit", _failing(rows))

    def test_conditional_job_expected_to_run_but_skipped_fails(self) -> None:
        rows = ci_gate.evaluate(_needs(heavy="skipped"), {"heavy": "conditional:true"})
        self.assertIn("heavy", _failing(rows))

    def test_conditional_job_expected_skipped_but_ran_fails(self) -> None:
        rows = ci_gate.evaluate(_needs(heavy="success"), {"heavy": "conditional:false"})
        self.assertIn("heavy", _failing(rows))

    def test_failed_changes_job_fails(self) -> None:
        rows = ci_gate.evaluate(
            _needs(changes="failure", heavy="skipped"),
            {"changes": "required", "heavy": "conditional:false"},
        )
        self.assertEqual(set(_failing(rows)), {"changes"})

    def test_cancelled_job_fails_even_when_conditional_false(self) -> None:
        rows = ci_gate.evaluate(
            _needs(heavy="cancelled"), {"heavy": "conditional:false"}
        )
        self.assertIn("heavy", _failing(rows))

    def test_matrix_failure_aggregated_result_fails(self) -> None:
        rows = ci_gate.evaluate(_needs(build="failure"), {"build": "conditional:true"})
        self.assertIn("build", _failing(rows))

    def test_job_in_needs_without_expectation_fails(self) -> None:
        rows = ci_gate.evaluate(_needs(new_job="success"), {})
        self.assertIn("new_job", _failing(rows))

    def test_expected_job_missing_from_needs_fails(self) -> None:
        rows = ci_gate.evaluate({}, {"unit": "required"})
        self.assertIn("unit", _failing(rows))

    def test_empty_predicate_after_failed_changes_adds_only_the_changes_row(
        self,
    ) -> None:
        rows = ci_gate.evaluate(
            _needs(changes="failure", heavy="skipped"),
            {"changes": "required", "heavy": "conditional:"},
        )
        self.assertEqual(set(_failing(rows)), {"changes"})
        self.assertEqual([row.job for row in rows], ["changes"])

    def test_empty_predicate_with_successful_changes_still_fails(self) -> None:
        rows = ci_gate.evaluate(
            _needs(changes="success", heavy="skipped"),
            {"changes": "required", "heavy": "conditional:"},
        )
        self.assertIn("heavy", _failing(rows))

    def test_malformed_expectation_fails_rather_than_raising(self) -> None:
        rows = ci_gate.evaluate(_needs(heavy="success"), {"heavy": "conditional:"})
        self.assertIn("heavy", _failing(rows))


class DriftTests(unittest.TestCase):
    def test_job_ids_ignore_nested_keys_and_comments(self) -> None:
        text = "name: x\njobs:\n  # note\n  a:\n    name: A\n    needs: [b]\n  b: # c\n    runs-on: x\nenv:\n  c: 1\n"
        self.assertEqual(ci_gate.workflow_job_ids(text), ["a", "b"])

    def test_no_jobs_section_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            ci_gate.workflow_job_ids("name: x\n")

    def test_four_space_indent_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            ci_gate.workflow_job_ids("jobs:\n    a:\n        runs-on: x\n")

    def test_quoted_job_id_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            ci_gate.workflow_job_ids('jobs:\n  "a":\n    runs-on: x\n')

    def test_similar_top_level_key_is_not_jobs(self) -> None:
        with self.assertRaises(ValueError):
            ci_gate.workflow_job_ids("jobs_x:\n  a:\n    runs-on: x\n")

    def test_unknown_workflow_job_is_flagged_and_gate_is_exempt(self) -> None:
        rows = ci_gate.check_drift(["a", "new", "ci-gate"], {"a"})
        self.assertEqual([row.job for row in rows], ["new"])


def _job_block(text: str, job: str) -> str:
    match = re.search(rf"^  {job}:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
    assert match, f"workflow defines no {job} job"
    return match.group(1)


def _gate_block(text: str) -> str:
    match = re.search(r"^  ci-gate:\n((?:    .*\n|\n)+)", text, re.MULTILINE)
    assert match, "workflow defines no ci-gate job"
    return match.group(1)


def _gate_needs(text: str) -> set[str]:
    match = re.search(r"needs:\s*\[([^\]]*)\]", _gate_block(text))
    assert match, "ci-gate needs must be a flow list"
    return {item.strip() for item in match.group(1).split(",") if item.strip()}


def _gate_expectations(text: str) -> dict[str, str]:
    match = re.search(r"EXPECT_JSON: \|\n((?:          .*\n)+)", _gate_block(text))
    assert match, "ci-gate defines no EXPECT_JSON block"
    # Replace each ${{ ... }} with a concrete boolean so the block is plain JSON.
    return json.loads(re.sub(r"\$\{\{.*?\}\}", "true", match.group(1)))


class RealWorkflowTests(unittest.TestCase):
    def _check(self, name: str) -> None:
        text = (WORKFLOWS / name).read_text()
        jobs = set(ci_gate.workflow_job_ids(text)) - {ci_gate.GATE_JOB_ID}
        self.assertIn(ci_gate.GATE_JOB_ID, ci_gate.workflow_job_ids(text))
        self.assertEqual(
            _gate_needs(text), jobs, "ci-gate needs must list every other job"
        )
        self.assertEqual(
            set(_gate_expectations(text)),
            jobs,
            "EXPECT_JSON must cover every other job",
        )

    def test_ci_pr_gate_covers_every_job(self) -> None:
        self._check("ci-pr.yml")

    def test_ci_main_gate_covers_every_job(self) -> None:
        self._check("ci-main.yml")

    def test_ci_gates_require_the_shared_change_detector_to_succeed(self) -> None:
        for name in ("ci-pr.yml", "ci-main.yml"):
            with self.subTest(workflow=name):
                text = (WORKFLOWS / name).read_text()
                self.assertIn(
                    "uses: ./.github/workflows/ci-changes.yml", _job_block(text, "changes")
                )
                self.assertEqual(_gate_expectations(text)["changes"], "required")

    def test_ci_pr_gate_enforces_strict_docs_build_on_docs_changes(self) -> None:
        text = (WORKFLOWS / "ci-pr.yml").read_text()
        block = _job_block(text, "docs-build")
        self.assertEqual(_job_if(block), "needs.changes.outputs.run_docs == 'true'")
        self.assertIn("mkdocs build --strict -f mkdocs.yml", block)
        self.assertIn(
            '"docs-build": "conditional:${{ needs.changes.outputs.run_docs }}"',
            _gate_block(text),
        )

    def test_docker_job_is_named_docker_build_in_both_workflows(self) -> None:
        for name in ("ci-pr.yml", "ci-main.yml"):
            with self.subTest(workflow=name):
                block = _job_block((WORKFLOWS / name).read_text(), "docker")
                self.assertIn("    name: Docker Build\n", block)

    def test_ci_pr_builds_docker_for_ready_source_changes(self) -> None:
        block = _job_block((WORKFLOWS / "ci-pr.yml").read_text(), "docker")
        self.assertEqual(_job_if(block), "needs.changes.outputs.run_full == 'true'")

    def test_upload_gate_is_exact_in_both_workflows(self) -> None:
        for name in ("ci-pr.yml", "ci-main.yml"):
            with self.subTest(workflow=name):
                block = _job_block((WORKFLOWS / name).read_text(), "docker")
                self.assertEqual(block.count(UPLOAD_GATE), 2, "meta + upload steps")
                upload = block.split("name: Upload image artifact", 1)[1]
                self.assertIn(f"if: {UPLOAD_GATE}", upload)
                self.assertIn("name: docker-image-amd64", upload)
                self.assertIn("compression-level: 0", upload)
                self.assertIn("if-no-files-found: error", upload)
                self.assertIn("retention-days: 1", upload)

    def test_image_jobs_hold_no_id_token_or_docker_hub_credentials(self) -> None:
        for name in ("ci-pr.yml", "ci-main.yml"):
            with self.subTest(workflow=name):
                block = _job_block((WORKFLOWS / name).read_text(), "docker")
                self.assertNotIn("id-token", block)
                self.assertNotIn("DOCKER_HUB", block)
                self.assertNotIn("docker.io", block)

    def test_only_release_pushes_images(self) -> None:
        for path in sorted(ROOT.glob("workflows/*.yml")):
            text = path.read_text()
            if path.name == "release.yml":
                self.assertIn("output: registry", text)
                continue
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertNotIn("registry: docker.io", text)
                self.assertNotIn("output: registry", text)
                self.assertNotIn("push: true", text)
                self.assertNotIn("dockerhub", text.lower())

    def test_ci_main_ghcr_cache_is_its_only_registry_write(self) -> None:
        text = (WORKFLOWS / "ci-main.yml").read_text()
        self.assertEqual(text.count("cache_to:"), 1)
        cache_to = next(
            line for line in text.splitlines() if line.strip().startswith("cache_to:")
        )
        self.assertIn("github.ref == 'refs/heads/main'", cache_to)
        self.assertIn("mode=max", cache_to)
        self.assertIn("ignore-error=true", cache_to)
        self.assertTrue(cache_to.rstrip().endswith("|| '' }}"))
        self.assertEqual(text.count("output: oci"), 1)
        self.assertEqual(text.count("docker/login-action"), 1)
        self.assertIn("registry: ghcr.io", text)
        pr = (WORKFLOWS / "ci-pr.yml").read_text()
        self.assertNotIn("cache_to", pr)
        self.assertNotIn("packages: write", pr)

    def test_docker_build_action_is_credential_free(self) -> None:
        text = (ROOT / "actions/docker-build/action.yml").read_text()
        for needle in ("login-action", "google-github-actions", "id-token", "secrets."):
            self.assertNotIn(needle, text)
        self.assertEqual(text.count("provenance: false"), 1)
        self.assertEqual(text.count("sbom: false"), 1)

    def test_release_build_uses_no_cache(self) -> None:
        text = (WORKFLOWS / "release.yml").read_text()
        self.assertNotIn("cache_from", text)
        self.assertNotIn("cache_to", text)


# Every job that publishes must run only in the public repo: other copies of these
# workflow files must never publish.
PUBLISH_GUARD = "github.repository == 'empirico-oss/empiroar'"
PYPI_GUARD = "github.repository == 'empirico-oss/empiroar' && "
PUBLISHING_JOBS = {
    ("docs.yml", "deploy"): PUBLISH_GUARD + (
        " && (github.event_name == 'release' || "
        "(github.ref == 'refs/heads/main' && "
        "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')))"
    ),
    ("release.yml", "docker-release"): PUBLISH_GUARD,
    ("release-pypi.yml", "build"): PYPI_GUARD,
    ("release-pypi.yml", "select"): PYPI_GUARD,
    ("release-pypi.yml", "pypi"): PYPI_GUARD,
    ("release-pypi.yml", "testpypi"): PYPI_GUARD,
}


def _job_if(block: str) -> str:
    match = re.match(r"(?:    (?!if:).*\n|\n)*    if: (.*)\n", block)
    assert match, "job has no if:"
    return match.group(1)


class RepositoryGuardTests(unittest.TestCase):
    def test_publishing_jobs_start_with_a_repository_guard(self) -> None:
        for (name, job), guard in PUBLISHING_JOBS.items():
            with self.subTest(workflow=name, job=job):
                block = _job_block((WORKFLOWS / name).read_text(), job)
                self.assertTrue(_job_if(block).startswith(guard))

    def test_every_job_that_can_publish_is_listed(self) -> None:
        # contents: write pushes gh-pages, packages: write with a registry push
        # publishes images, and id-token: write in an environment uploads to PyPI.
        markers = ("contents: write", "id-token: write", "output: registry")
        for path in sorted(WORKFLOWS.glob("*.yml")):
            text = path.read_text()
            for job in ci_gate.workflow_job_ids(text):
                block = _job_block(text, job)
                if any(marker in block for marker in markers):
                    with self.subTest(workflow=path.name, job=job):
                        self.assertIn((path.name, job), PUBLISHING_JOBS)


if __name__ == "__main__":
    unittest.main()
