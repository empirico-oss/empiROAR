---
name: fix-ci
description: Find failing CI jobs for a branch or PR, read their logs, and apply focused fixes until checks pass. Use when branch or PR checks are failing and need an iterative path to green.
---

# Fix CI

## Trigger

Checks on the current branch or PR are failing and need a fast, iterative path to green.

## Workflow

1. Identify the run for the current head commit: `gh pr checks <PR>` for a PR, or `gh run list --branch <branch> --limit 5` and `gh run view <run-id>` otherwise. Make sure the failure is at the current head, not a stale commit.
2. Read the first actionable error in each failed job: `gh run view <run-id> --log-failed` (add `--job <id>` for one job). Separate a real failure from infrastructure noise (a runner outage, a transient network error, a flaky test). Reproduce locally with the same command CI runs when you can.
3. Apply the smallest safe fix and run the relevant check locally before pushing.
4. Push and wait for the new run. `gh run rerun <run-id> --failed` reruns only failed jobs and is appropriate for a transient failure only. A rerun that passes without a code change is a note to record, not a fix.
5. Repeat until checks pass, one actionable failure at a time.

## Guardrails

- Fix one failure at a time; prefer minimal, low-risk changes before broader refactors.
- Fix the cause rather than weakening the check. Do not skip, delete or loosen a test, lint rule or required check to get green, and do not mark a failing test as expected to fail without saying so and why.
- A failure unrelated to your change (an existing failure at the base commit) is reported with evidence, not fixed in this task unless the task covers it.
- Changing CI workflow code that the task's accepted scope requires is a normal code change and gets review proportional to its risk. Changing branch protection, required checks, acceptance gates or release policy is a project governance decision for the user.
- Which of these operations you may perform (push, rerun, edit workflow files) comes from the project's role contract and your assignment, not from this skill. If a needed action is blocked by a permission, report the denial once.

## Output

- The failing job and its root error, with the run link
- Fixes applied, in order, with the commits that carry them
- Current check status at the head commit and the next action (waiting on a rerun, or a blocker that needs a decision)
