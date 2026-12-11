"""Decide whether a CI workflow run passed, treating unexpected skips as failures.

GitHub reports a skipped job as passing for branch-protection purposes, so a required
check that is skipped by mistake (a broken ``if:``, a failed upstream job, a bad path
filter) lets a change merge unverified. The ``CI Gate`` job needs every other job in the
workflow and runs this script, which compares each job's result with what the workflow
*expected* of it:

* ``required``          -- the job must have succeeded.
* ``conditional:true``  -- the job was meant to run, so it must have succeeded.
* ``conditional:false`` -- the job was meant to be skipped, so it must have been skipped.

``failure`` and ``cancelled`` always fail. A job that appears in the workflow but not in
the gate's ``needs`` or expectations also fails, so new jobs cannot bypass the gate.

Inputs (environment):
    NEEDS_JSON        ``toJSON(needs)`` of the gate job.
    EXPECT_JSON       JSON object mapping job id to an expectation string.
    WORKFLOW_FILE     Path of the workflow file, for the job-drift check.
    GITHUB_STEP_SUMMARY  Optional; receives a markdown results table.

Standard library only: it runs on the runner's system ``python3``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

GATE_JOB_ID = "ci-gate"
_UNKNOWN_CONDITIONAL = "conditional:"
FAILED_RESULTS = frozenset({"failure", "cancelled"})
_JOBS_KEY_PATTERN = re.compile(r"^jobs:\s*(?:#.*)?$")
_JOB_ID_PATTERN = re.compile(r"^  ([A-Za-z_][\w-]*):\s*(?:#.*)?$")


@dataclass(frozen=True)
class Row:
    """One job's outcome compared with its expectation.

    Attributes:
        job: Job id as written in the workflow.
        result: ``needs.<job>.result``, or ``-`` when the job is not in ``needs``.
        expected: Human-readable expectation, e.g. ``success`` or ``skipped``.
        problem: Why the row fails, or ``None`` when it passes.
    """

    job: str
    result: str
    expected: str
    problem: str | None = None

    @property
    def ok(self) -> bool:
        """Whether this job satisfied its expectation."""
        return self.problem is None


def _expected_result(expectation: str) -> str | None:
    """Map an expectation string to the result it demands, or None if malformed."""
    outcomes = {
        "required": "success",
        "conditional:true": "success",
        "conditional:false": "skipped",
    }
    return outcomes.get(expectation)


def _judge(job: str, result: str | None, expectation: str | None) -> Row:
    """Compare a single job's result with its expectation."""
    shown_result = result if result is not None else "-"
    wanted = _expected_result(expectation) if expectation is not None else None
    shown_expected = wanted if wanted is not None else "?"

    problem: str | None = None
    if expectation == _UNKNOWN_CONDITIONAL:
        problem = "expectation unknown: the predicate output was empty"
    elif expectation is None:
        problem = "job has no expectation in the gate; add it to EXPECT_JSON"
    elif wanted is None:
        problem = f"malformed expectation {expectation!r}"
    elif result is None:
        problem = "job is missing from the gate's needs"
    elif result in FAILED_RESULTS:
        problem = f"job {result}"
    elif result != wanted:
        problem = f"expected {wanted} but job was {result}"
    return Row(job, shown_result, shown_expected, problem)


def evaluate(
    needs: Mapping[str, Mapping[str, object]], expectations: Mapping[str, str]
) -> list[Row]:
    """Judge every job named in ``needs`` or ``expectations``.

    Args:
        needs: Parsed ``toJSON(needs)``; each value carries a ``result`` key.
        expectations: Job id to ``required`` / ``conditional:true`` / ``conditional:false``.

    Returns:
        One row per job, sorted by job id. Rows with ``ok == False`` are violations.
    """
    # An empty predicate output means the job producing it (`changes`) did not succeed.
    # That failure is already reported on its own row, so the dependent "unknown" rows
    # are noise and are dropped.
    changes_ok = str(needs.get("changes", {}).get("result", "success")) == "success"
    jobs = sorted(
        job
        for job in set(needs) | set(expectations)
        if changes_ok or expectations.get(job) != _UNKNOWN_CONDITIONAL
    )
    return [
        _judge(
            job,
            str(needs[job]["result"]) if job in needs else None,
            expectations.get(job),
        )
        for job in jobs
    ]


def workflow_job_ids(workflow_text: str) -> list[str]:
    """List the job ids under the top-level ``jobs:`` key of a workflow file.

    A line scan rather than a YAML parse so the gate needs nothing beyond the standard
    library. Job ids must be unquoted keys indented two spaces directly under ``jobs:``.

    Raises:
        ValueError: If no ``jobs:`` section or no job ids are found, or a line at the
            job-id level has a shape the scan does not understand. Failing loudly keeps
            the drift guard from passing vacuously on a reformatted workflow.
    """
    ids: list[str] = []
    in_jobs = False
    saw_jobs = False
    for line in workflow_text.splitlines():
        stripped = line.strip()
        if _JOBS_KEY_PATTERN.match(line):
            in_jobs = saw_jobs = True
        elif in_jobs and stripped and not stripped.startswith("#"):
            if not line[0].isspace():
                in_jobs = False
            elif match := _JOB_ID_PATTERN.match(line):
                ids.append(match.group(1))
            elif not ids or len(line) - len(line.lstrip()) <= 2:
                raise ValueError(f"unrecognised line at the job-id level: {line!r}")
    if not saw_jobs or not ids:
        raise ValueError("no job ids found under a top-level 'jobs:' key")
    return ids


def check_drift(
    workflow_jobs: Collection[str], known_jobs: Collection[str]
) -> list[Row]:
    """Flag workflow jobs the gate does not know about.

    Args:
        workflow_jobs: Job ids defined in the workflow file.
        known_jobs: Job ids present in the gate's ``needs`` and expectations.

    Returns:
        A failing row per workflow job (other than the gate itself) the gate ignores.
    """
    return [
        Row(job, "-", "?", "job is defined in the workflow but not covered by the gate")
        for job in sorted(set(workflow_jobs) - set(known_jobs) - {GATE_JOB_ID})
    ]


def render_summary(rows: list[Row]) -> str:
    """Render rows as a markdown table for ``$GITHUB_STEP_SUMMARY``."""
    lines = [
        "## CI Gate",
        "",
        "| Job | Result | Expected | Verdict |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        verdict = "ok" if row.ok else f"FAIL: {row.problem}"
        lines.append(f"| `{row.job}` | {row.result} | {row.expected} | {verdict} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run the gate from environment inputs; return the process exit code."""
    needs = json.loads(os.environ["NEEDS_JSON"])
    expectations = json.loads(os.environ["EXPECT_JSON"])
    workflow_text = Path(os.environ["WORKFLOW_FILE"]).read_text()

    rows = evaluate(needs, expectations)
    try:
        rows += check_drift(
            workflow_job_ids(workflow_text), set(needs) | set(expectations)
        )
    except ValueError as error:
        rows.append(Row("(workflow)", "-", "-", f"cannot read job ids: {error}"))
    summary = render_summary(rows)

    print(summary)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(summary)

    violations = [row for row in rows if not row.ok]
    for row in violations:
        print(f"::error title=CI Gate::{row.job}: {row.problem}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
