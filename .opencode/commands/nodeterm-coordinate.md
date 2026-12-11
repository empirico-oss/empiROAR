---
description: Launch the requested agent session(s) through nodeterm (role, issue or task, project, workspace) and stop; the launched owner delivers.
agent: nodeterm-coordinator
---

Launch request: $ARGUMENTS

If the request above is empty, or names neither a role nor an issue or task, ask the user once for what is missing and stop.

You are the launcher, not the owner of this work. Use the `nodeterm-coordinate` skill for launch and session mechanics.

1. Resolve what to launch: the role (for example `implementer`, `project-manager`, `plan`, `code-review`), the issue URL or task, the project and the absolute workspace path the project's instructions resolve.
2. Build the launch from the role contract's launch format: the role, the issue or task, the project, the policy path (`.opencode/docs/agent-roles.md`) and the workspace. Add task-specific constraints only when the user gave ones that narrow the role's grant. Do not restate or widen permissions. An issue is the assignment; write a brief file only when the user's request carries context the issue does not.
3. Launch through managed `open-agent` as the canvas skill documents it. Validate with `--dry-run` first, then launch with a fresh unique `--request-id`; reuse that id only to recover a lost reply. Add `--model` only if the user named a model, and treat it as requested, not guaranteed.
4. If the launcher adds its own limits on comments or pull requests that conflict with the role contract, report that conflict to the user instead of adding an authorization paragraph to the launch.
5. Report the node id, the role requested, the model caveat if any and the node's observed state (created, queued or started). Do not claim a session is running without evidence. Then stop: you do not follow, approve or relay the work.
