---
name: using-git-worktrees
description: Create an isolated git worktree for a task, choosing its location from the repository's own conventions, running project setup and recording a baseline test result. Use when starting feature or fix work that needs isolation from the current checkout, before executing an implementation plan in parallel with other work, or when the user mentions a worktree.
---

# Using git worktrees

A worktree gives a task its own checkout and branch while sharing one repository, so several tasks proceed without switching branches or colliding on files. Setup creates a directory and a branch; it never commits.

## 1. Discover the repository

```bash
git rev-parse --show-toplevel          # this checkout
git worktree list --porcelain          # every worktree; the first entry is the main checkout
git rev-parse --git-common-dir         # shared git dir (identifies the repository from any worktree)
```

Use the main checkout's directory name as the repository name. Do not assume the current directory is the main checkout: you may already be inside a worktree.

## 2. Choose the location (first match wins)

1. **An explicit instruction or project convention.** Check the project's AGENTS.md (and any worktree guidance it links, plus CLAUDE.md if the repository still carries one) for a worktree directory, and honor a path the user gave. If the session runs on a nodeterm canvas, `open-worktree` (see `manage-nodeterm-canvas`) creates the worktree and binds it to a group frame in one step; use it when the user wants the worktree visible on the canvas.
2. **Where the repository's existing worktrees live.** If `git worktree list` shows other worktrees under a common parent directory, create the new one beside them. This follows the convention already in use without hardcoding any one machine's layout.
3. **Nested worktrees for sub-tasks of a feature that already has its own worktree.** Put these in a `.worktrees/` directory inside that base worktree, so they merge into the base branch before the base merges to trunk.
4. **Default.** A sibling of the main checkout: `<parent-of-main-checkout>/<repo-name>-worktrees/<worktree-name>`. It is outside the repository, so nothing needs ignoring. Report the path you chose.

Ask the user only when the instructions conflict or point at a location you cannot create; do not stop merely because several defaults were possible.

## 3. Keep project-local worktrees out of version control

Only worktrees placed inside the repository (case 3, or any `worktrees/` directory in the tree) need this.

```bash
git check-ignore -q .worktrees || git check-ignore -q worktrees
```

If the directory is not ignored, add it to `.git/info/exclude` (local to this clone, never committed) rather than editing `.gitignore`. Changing a tracked ignore file is a repository change, not worktree setup: if the project wants one, make it as part of the task's own change under the project's commit rules. Never commit as a side effect of creating a worktree.

## 4. Create it

```bash
git worktree add -b <branch> <path> <base>    # new branch off <base> (the default branch unless the task says otherwise)
```

- Branch names follow the project's convention (for GitHub issue work, typically `issue-<N>-<short-title>`). `git worktree add` refuses a branch already checked out elsewhere; pick a distinct name rather than forcing it.
- Branch off the default branch for new work. Branch off an existing development branch when the task is a sub-task of that branch's work (case 3). When the base is another station's in-progress branch, create the worktree after that station has committed: a base is captured when the worktree is created.

## 5. Run project setup

Detect the project's own setup rather than assuming one. If a `justfile` exists, read it for setup recipes first. Otherwise use what the repository declares: `uv sync` for `pyproject.toml`, `cargo build` for `Cargo.toml`, the package manager for `package.json`. Skip steps for files that do not exist. For a repository with its own AGENTS.md (empiroar has Rust, Python and generated-code constraints), follow the commands it names.

## 6. Record a baseline

Run the project's test command (check the `justfile`, then the toolchain default such as `cargo test`, `pytest`, `npm test`) so later failures can be attributed.

- Pass: report it as the baseline.
- Failures: record them (names, count, the base commit) and continue. A failure that exists before your change is not yours to fix inside this task unless the task's scope says so. Stop and ask only when the planned change depends on the failing area or the failures make verification impossible.
- If the full suite is too slow or needs unavailable services, run the targeted subset relevant to the task and say what you did not run.

## 7. Report

```text
Worktree ready at <full path> on branch <branch> (base <ref>)
Setup: <what ran>
Baseline: <result; pre-existing failures listed>
```

## Notes

- Remove only worktrees you created, with `git worktree remove <path>`; never delete a directory that holds uncommitted work you did not make.
- Concurrent code-changing tasks get separate worktrees. In one shared worktree, serialize commits so one task's changes do not land in another's commit.
- A worktree does not move your session. Run commands with an explicit working directory, or start the session in the new path.
- Which operations you may perform after creating the worktree (commit, push, open a PR) comes from the project's role contract and your assignment, not from this skill.
