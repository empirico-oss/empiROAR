---
name: implementation-planning
description: Break a feature, fix or issue into implementable tasks with acceptance criteria, dependencies, required context and risks. Use when developing a solution or implementation plan for a problem or issue, or when an existing plan needs sizing, ordering or sharper acceptance criteria.
---

# Implementation planning

A plan is a proposal that lets someone else (or you, later) execute without reconstructing the conversation that produced it. It is not a status document and it grants no authority.

## Where plans live

Follow the repository's own planning policy (its AGENTS.md and workflow docs) before applying anything below.

- Use the tracker the repository chose (GitHub issues for empiroar). Do not create tracker items in a second tracker, and do not create items outside the project's creation rules or the user's authorization.
- Adopted, durable planning (design, requirements, accepted decisions, acceptance contracts) goes to the project's Git-tracked docs. Link to it from the task instead of pasting competing copies. A small self-contained task needs no new spec file.
- Per-task execution state (position, blockers, readiness) belongs in the tracker issue where the project says so, not in local status files or duplicated progress tables.
- Draft plans and research are scratch until approved: keep them in the resolved scratch location, mark them proposed, and never present a draft as an effective requirement.

## Process

1. **State the objective.** One sentence for what changes and for whom, why it is needed, and how you will know it works. If the objective is unclear, stop and ask the owner of scope (the user, directly) instead of planning around the gap.
2. **Investigate before decomposing.** Read the code and docs the change touches, existing tests, and constraints such as generated code and cross-language interfaces. Cite what you found (file paths, symbols). Answer codebase questions by investigation; escalate genuine product or design choices with options and a recommendation.
3. **Split into tasks** along real seams (data model, logic, interface, integration, tests, docs). Each task is completable in one focused session, has one deliverable and a clear boundary, and leaves the build working.
4. **Order them.** Mark what blocks what, what can run in parallel, and the critical path. Independent tasks that touch the same files are not parallel in practice; say so.
5. **Write the plan** with the format below and record unresolved questions rather than guessing.

## Sizing

| Size | Rough effort | Typical shape |
|---|---|---|
| XS | under 1 hour | config value, typo, missing import |
| S | 1-4 hours | one file, clear scope; new utility, added validation |
| M | 4-8 hours | several files, some decisions; new endpoint with tests |
| L | 1-2 days | cross-cutting, design needed; new feature module |
| XL | more than 2 days | decompose further |

Split a task that has more than 5 acceptance criteria, touches more than 3 unrelated areas, has internal "phases", has several deliverables, or needs "and" in its title.

## Acceptance criteria

Each criterion is specific, independently testable (pass or fail), and together they define done. Prefer observable behavior over implementation steps. Include the verification command or test that proves it, and the error and boundary cases that matter.

Good: "`validate_user('USR-000001')` returns `True`; a malformed id returns `False`; a well-formed unknown id raises `UserNotFoundError`; `None` returns `False`."
Weak: "Validation works."

## Required context per task

Give each task what an executor needs so the planning conversation is not required: the issue and docs to read, the files and symbols involved, interface or generated-code constraints, the commands that verify it, and the tests to extend. Reference durable locations by path or link. Local scratch paths are acceptable supplements, never the only copy.

## Dependencies and risks

- Write dependencies as plain statements ("Task 3 needs Task 1's schema"), with a soft dependency (should precede) distinguished from a hard one (must precede).
- For each material risk give what could go wrong, the early signal, a mitigation and a fallback. Name the categories that apply: technical (unknown behavior, performance), integration (external services, versions), scope (unclear requirements), resource, timeline. Do not skip risk assessment for a "simple" change that touches a public interface or data format.

## Plan format

```markdown
# Plan: <name>   (proposed)

Objective / approach / critical path

## Tasks
### 1. <title> (Size: M)
Description; files and symbols; required context.
Acceptance criteria: [ ] ... [ ] ...
Verification: <commands or tests>
Depends on: none | Task N (hard|soft)

## Risks
## Open questions
```

Keep it as short as the work allows. A one-line fix needs the objective and a verification, not this structure.
