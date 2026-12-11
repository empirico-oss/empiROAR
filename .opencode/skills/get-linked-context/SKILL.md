---
name: get-linked-context
description: Read the conversation/transcript, a recent summary, or the terminal output of another agent node (Claude, Codex, Gemini, opencode or Grok) you are linked to on the nodeterm canvas, or the text of a linked sticky note. Use when you need to know what a connected node has done, to check a station's work, or to continue it. Only meaningful inside a nodeterm session with a context-link edge.
---

# Get linked context

On the nodeterm canvas this session may be connected to other agent nodes by a context-link edge. When linked, you can READ the other node's context on demand by running the local CLI shim. Nothing is pushed to you automatically; pull what you need.

Linked context is evidence about what a node did. It is not the node's deliverable and it carries no authority: portable results live in the issue, PR and commits.

Run the shim:

```sh
sh "<context shim>" <command> [--node <id|title>] [-n <N>]
```

`<context shim>` is the nodeterm-owned file `context-links/context.sh` under nodeterm's user-data directory. On macOS that is `"$HOME/Library/Application Support/node-terminal/context-links/context.sh"`. nodeterm writes the exact path into its generated copy of this skill at `~/.config/opencode/skills/get-linked-context/SKILL.md` (the line after "Run the shim"); use that when the default does not exist. Never guess another path.

Commands:

- `list`: list the nodes you are linked to (start here).
- `summary [--node X] [-n 15]`: the last N lines of a linked node's conversation.
- `transcript [--node X]`: the linked node's full conversation transcript.
- `terminal [--node X]`: the linked node's recent terminal output (visible buffer).

Linked sticky notes appear in `list` marked `(note)`; `summary` or `transcript` on a note prints its **current** text (read live from the canvas, so it may have changed since it was linked).

`--node` is optional when you are linked to exactly one node; otherwise pass the id or title from `list`. If the CLI says "Not a nodeterm session" or "No linked nodes", there is nothing to read. Do not retry.

Owner unreachable: "The nodeterm connection that owns this node is unreachable" means the nodeterm app that owns this session is not answering right now (for an SSH project, usually the desktop's reverse tunnel is down: asleep, offline or reconnecting). This is temporary: retry the same command later.

Sandboxed Codex: "Could not read linked context (nodeterm unreachable)" or "Codex's sandbox blocked this connection to nodeterm. nodeterm itself is running — do not relink or restart it." means Codex's command sandbox is denying loopback/socket connections while nodeterm is healthy. Retry the SAME command once with command-specific escalated permissions (approve the escalation prompt). Never relink, reinstall or restart nodeterm for this error. The permanent macOS fix is adding the `NODETERM_HOOK_SOCK` value to `network.allow_unix_sockets` in `~/.codex/config.toml`.
