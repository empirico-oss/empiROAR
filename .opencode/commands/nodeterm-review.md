---
description: Launch an independent review session (the code-review role) for a PR, commit range or plan through nodeterm.
agent: nodeterm-coordinator
---

Review target (PR, commit range, branch or plan): $ARGUMENTS

If the target above is empty, ask the user for it before launching. Do not scan the repository to guess one.

You are launching the reviewer, not reviewing. Findings are evidence for the requester; a completed review is not an approval and does not decide merge readiness.

1. Launch a session for the `code-review` role. Use the role contract's launch format: role, the target (PR URL, base and head commits, or plan path), project, the policy path (`.opencode/docs/agent-roles.md`) and the absolute workspace the project's instructions resolve. Name who receives the findings: the issue owner's session when the target belongs to an assigned issue, otherwise the user. Name the acceptance source (usually the issue) when one exists. Put this in `--prompt`; use `--prompt-file` only when the review needs more context than a short prompt carries.
2. Launch through managed `open-agent --agent opencode --cwd <this project>` exactly as the `manage-nodeterm-canvas` skill documents it. Validate with `--dry-run` first, then launch with a fresh unique `--request-id`; reuse that id only to recover a lost reply. Put `Role: code-review` first in the prompt, but select and verify the actual matching OpenCode profile before work: prompt text is not a read-only permission boundary. The supported selection mechanisms and their limits are in the [launcher integration note](../docs/opencode-launcher-integration.md); pause if selection cannot be verified. Pass `--model` only if the user named one, as requested not guaranteed.
3. Report the node id and the observed state. Then stop: the reviewer returns findings directly to the named recipient, and you do not read, route or relay them.
