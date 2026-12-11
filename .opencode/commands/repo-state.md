---
description: Read-only Git repository-state snapshot (root, branch, upstream, changes, diffstat) for this session directory or a given path.
---

Target path (optional; defaults to the session directory): $ARGUMENTS

Call the `repo_state` tool exactly once: pass the target path as `cwd` if one was given above, otherwise call it with no arguments so it defaults to the session directory. Do not run any git command yourself and do not spawn subagents for this.

Then report the ACTUAL snapshot honestly, in a few lines:

- Repository root, whether it is a linked worktree, branch or detached/unborn HEAD, and the head sha.
- Upstream with ahead/behind when available — these come from locally available refs only; the tool never fetches.
- Dirty state, change count, and the staged/unstaged/untracked/conflict breakdown of the listed changes (renames shown with their original path). The list is bounded (first 100 paths); say so when it was truncated.
- Staged and unstaged diffstat with binary-file counts.

Interpret nulls as unavailable — never as zero or "clean". If `isRepository` is false, say it is not a repository and stop. If `errors` or `warnings` are present, report them verbatim and describe the result as a partial snapshot; do not fill gaps with guesses or with information from other sources. If the output includes a HEAD-moved warning, note that fields may be internally inconsistent.

Stop after reporting. Do not commit, stage, checkout, fetch, repair, or infer follow-up actions on the repository — this command is a read-only snapshot.
