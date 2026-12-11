---
description: Inspect launched sessions for an issue or task and recover a lost or failed one; replacement only when explicitly requested.
agent: nodeterm-coordinator
---

Issue or task to recover (optional; names a session workspace or issue): $ARGUMENTS

You are doing launch logistics, not reconstructing a project. Task state lives in the GitHub issue and its latest checkpoint and in Git; they are the portable source. Do not rebuild state from local session folders, and do not infer an assignment from a transcript.

1. If the argument names no issue or task, list the canvas with the CLI `list` verb exactly as the `manage-nodeterm-canvas` skill documents it and ask the user which session to look at. Stop if nothing matches.
2. Establish observed session state: the node's state from `list`, its issue binding, and, only when it is needed to tell whether the session has stopped, a summary from the `get-linked-context` skill. A `queued` node is not running; do not trust stale metadata over what you observe.
3. Report one of: alive and working (nothing to do), finished (say so; do not read or certify its result), failed or lost (say what was observed).
4. Replace or relaunch a session only when the user has asked for it. First confirm the previous owner has stopped. Then launch a fresh session for the same role from the issue and its latest checkpoint under a new launch (role, issue, project, policy path `.opencode/docs/agent-roles.md`, workspace), with a fresh unique `--request-id`. The new launch runs under the current role contract; it does not reinterpret an older assignment that carried explicit restrictions. If the old assignment restricted commits, pushes or PRs, tell the user those restrictions stay until they reauthorize.
5. Report what you launched (node id, observed state) and any open logistics problem. Do not continue to coordinate the work after the launch.
