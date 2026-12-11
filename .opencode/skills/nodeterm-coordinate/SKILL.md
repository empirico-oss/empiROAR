---
name: nodeterm-coordinate
description: Launch and logistics procedure for nodeterm canvas sessions - starting a role-labelled session on an issue or task, reusing or replacing stations, ordering stages with dependency gates when asked, and reporting launch state honestly. Load when asked to start, resume, replace or sequence sessions through nodeterm, or when the nodeterm-coordinator agent or /nodeterm-coordinate command needs the procedure. It carries no scope, review or approval duties.
---

# Nodeterm coordination: launch and logistics

This skill covers the mechanics of putting sessions on the nodeterm canvas and keeping an honest account of them. It grants no authority. What a launched role may do is defined by the project's role contract (in empiroar, `.opencode/docs/agent-roles.md`) and by the user's assignment, never by a launch tool or by this skill.

1. Read `references/workflow.md` from this skill's base directory (the folder holding this SKILL.md). It is short and is the whole procedure.
2. Run canvas operations with the `manage-nodeterm-canvas` skill (CLI verbs). Read a linked session with `get-linked-context`. No `nodeterm_*` tools exist in this setup; never call or wait for them.
3. Read the project's AGENTS.md before launching into a repository. Ask the user only for what the request and the repository cannot answer.

Notes:

- Per-session data lives in the session itself, the issue, or the project's scratch location, never in these skill files.
- This skill does not review plans, accept results, relay outcomes or approve work. Sessions deliver to the issue and PR; the user decides scope, design, merge and closure.
