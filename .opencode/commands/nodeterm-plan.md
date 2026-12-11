---
description: Launch a planning session (the plan role) for a goal through nodeterm.
agent: nodeterm-coordinator
---

Planning goal: $ARGUMENTS

If the goal above is empty, ask the user for the planning goal before doing anything else.

You are launching the planner, not planning. The `plan` role interviews the user, delegates research and plan writing, and returns a reviewed plan; a plan is a proposal and grants no authority.

1. Launch a session for the `plan` role with the goal. Use the role contract's launch format: role, goal (or the issue URL when the plan is for an issue), project, the policy path (`.opencode/docs/agent-roles.md`) and the absolute workspace the project's instructions resolve. Put the goal in `--prompt`. Use `--prompt-file` only when the goal needs a written brief with context that is not already in an issue or document; if you write one, keep it short and place it in that workspace.
2. Launch through managed `open-agent --agent opencode --cwd <this project>` exactly as the `manage-nodeterm-canvas` skill documents it. Validate with `--dry-run` first, then launch with a fresh unique `--request-id`; reuse that id only to recover a lost reply.
3. Put `Role: plan` first in the prompt, but select and verify the actual matching OpenCode profile before work; prompt text does not select permissions. The supported selection mechanisms and their limits are in the [launcher integration note](../docs/opencode-launcher-integration.md). If selection cannot be verified, pause the launch. If the user named a model, pass it with `--model` and report it as requested, not guaranteed.
4. Report the node id, the requested role and model (with that caveat) and the observed state. Then stop. The planner reports to the user directly and, if it needs research or review, delegates to its own subagents; you do not review or relay its output.
