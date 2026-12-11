---
name: empiroar-pr
description: >-
  Prepare and open a merge-ready empiroar GitHub pull request: branch hygiene,
  cargo fmt, just py-format, targeted Rust/Python tests, commit/push, and rich
  PR description with linked issues, problem/solution, before/after (mermaid
  when a boundary moves, snippets otherwise), a worked behavior example,
  benchmarks, and test plan. Use when creating or updating a PR for
  the empiroar repository, including a stack of related PRs (`gh stack`) whose
  later slices depend on earlier unmerged work. Default is one digestible PR
  a subagent can own alone; stack only a dependent chain. Similar skills —
  split-to-prs (split unrelated work before opening), babysit (CI/comments
  after open). Prefer split-to-prs first and babysit after the PR exists; do
  not substitute automate or create-skill for routine PR opens.
---

# empiroar PR

End-to-end workflow from finished implementation to an opened PR that passes empiroar CI.

## Related skills

Survey of available skills with overlapping scope. Use the right one for the phase.

| Skill | Location | Relationship to empiroar-pr |
|-------|----------|---------------------------|
| **split-to-prs** | built-in | **Before.** Branch mixes unrelated concerns or owners — plan and split into digestible PRs first. Independent slices each get their own PR off `main`. A dependent chain is a `gh stack`, not one mega-PR. |
| **empiroar-pr** | `.cursor/skills/empiroar-pr/` | **During.** empiroar-specific fmt, tests, pyo3 alignment, and rich GitHub PR body. |
| **babysit** | built-in | **After.** PR is open — triage CI failures, review comments, merge conflicts until merge-ready. |
| **automate** | built-in | **Adjacent.** Cursor Automations (scheduled/event-driven agents). Not for one-off manual PR opens. |
| **create-skill** | built-in | **Meta.** Author or edit skills (e.g. extending empiroar-pr). Not for opening PRs. |
| **migrate-to-skills** | built-in | **Meta.** Convert `.cursor/rules` or slash commands to skills. Unrelated to PR workflow. |

**Typical sequence:** `split-to-prs` (if needed) → **empiroar-pr** → `babysit` (if CI/comments block merge).

**CI diagnosis:** babysit handles fix loops; the **ci-investigator** subagent (not a skill) can summarize a single failing check when the root cause is unclear.

## Phase 1 — Scope and issues

1. Default shape is one digestible PR based on **`main`**. A later slice that can build, test, and be reviewed without earlier unmerged work is its own PR off `main`, so a subagent can own it in parallel.
2. Stack only a dependent chain: a later slice cannot compile or be reviewed until an earlier slice lands. Register that chain with `gh stack` (see below). A git `--base` alone is not a GitHub stack.
3. Find related issues: `gh issue list`, user links, branch name, commits.
4. If an issue should close on merge: **`Closes #NNN`** on line 1 of the PR body.
5. Pull **TLDR** and measured numbers from the issue — do not invent benchmarks.
6. Non-trivial change with no issue: ask whether to file one first.

## Phase 2 — Branch hygiene

```bash
git fetch origin
git status
git log origin/main..HEAD --oneline
git diff origin/main...HEAD --stat
```

- Only commits for this PR; rebase onto `origin/main` if history is polluted.
- Never force-push `main`/`master`.
- Commit only when the user asks (explicit "create PR" / "commit" implies permission).

## Phase 3 — Pre-push quality gates

Match [`.github/workflows/ci-pr.yml`](../../../.github/workflows/ci-pr.yml) and [AGENTS.md`](../../../AGENTS.md).

### Rust

```bash
cargo fmt --all -- --check   # fix: cargo fmt --all
cargo test                   # never --release for local dev (see agents/docs/cursor-cloud.md)
```

When `crates/pyo3-empiroar/` or CLI/config surfaces changed:

```bash
cargo test --locked -p pyo3-empiroar
```

### Python bindings and tests

**ALWAYS** before push when `python/` or pyo3 changed:

```bash
just py-test
just py-format
just py-format-check
```

Fallback if `just` is missing (mirrors `_py-format-paths` in `.justfile`):

```bash
uv run --frozen --no-sync ruff format python
uv run --frozen --no-sync ruff check --fix python
uv run --frozen --no-sync ruff check python
uv run --frozen --no-sync ruff format --check python
```

Targeted pytest when Python tests changed (unit tests now live under `python/<pkg>/tests`):

```bash
uv run --frozen --no-sync pytest python/empiroar/tests
```

### pyo3 / Python API alignment

When CLI or config changed, verify pyo3 `bridge.rs` / `config.rs`, `python/empiroar/_empiroar.pyi`, and schema alignment per AGENTS.md (GWAS/WGR record ↔ Arrow schema tests).

### Docs

Update `docs/user-guide/` when CLI flags, defaults, or public Python APIs change.

## Phase 4 — Commit and push

Follow recent commit style (`git log -3`). Push:

```bash
git push -u origin HEAD
```

## Phase 5 — PR description

Use [pr-template.md](pr-template.md). Before, After, and Behavior are on every PR. The other sections follow the table.

| Section | Include when |
|---------|----------------|
| TLDR / linked issue | Issue exists or user provided summary |
| Problem | Bug, perf debt, duplicated architecture |
| Solution | Always for non-trivial changes |
| Before / After | Always. Mermaid when a module boundary, read or write path, or public entry point moves. Otherwise a fenced snippet of the old call, flag, or output and the new one, copied from the diff. Each diagram or snippet describes this PR's diff against its base. |
| Behavior | Always. One worked example: invocation, input, old result, new result. Outputs come from a test or a command that ran. A behavior-neutral change says so and names the test that locks it. |
| Benchmarks | chr21/GCS/local timings, size tables from issue or re-run |
| Test plan | Always — checklist mirroring what ran |

A later commit that changes what the body describes updates the body in the same push. A claim that does not trace to the diff, a test, or a command output is rewritten before the PR is opened or the body is patched.

**Benchmarks:** distinguish local warm page cache vs GCS/object-store IO when relevant .

## Phase 6 — Open or update PR

Single PR (the default):

```bash
gh pr create --base main --title "..." --body "$(cat <<'EOF'
...
EOF
)"
```

Update existing body (reliable when `gh pr edit` fails on token scope):

```bash
jq -n --rawfile body /path/to/body.md '{body: $body}' \
  | gh api repos/{owner}/{repo}/pulls/NNN -X PATCH --input -
```

Return the **PR URL**. For a stack, also return the stack URL (`<repository URL>/stacks/<n>`).

### Stacked related PRs

Use this branch when Phase 1 decided the slices are a dependent chain. Command flags live in `gh stack <cmd> --help`; this section is the repo convention those flags do not state.

**Shape.** Bottom-to-top, each layer a seam one subagent can own:

- Own worktree under `.worktrees/<name>` (gitignored). Parallel subagents share a checkout only when they edit disjoint files; a stack layer gets its own worktree.
- Own branch, based on the previous layer. The bottom branch bases `origin/main`.
- Own files and tests. A parent edit forces every child to rebase, so keep each layer's file set stable once the child exists.
- Own PR. The child's diff is against its parent base, so it stays reviewable without the layers above it. Later-layer commits stay off the parent branch.

Independent work (docs, an unrelated feature, a slice that already builds on `main`) stays off the stack as its own PR. Subagents work those in parallel without rebasing through each other.

**Register the chain.** Requires the GitHub CLI extension: `gh extension install github/gh-stack` (see [github/gh-stack](https://github.com/github/gh-stack)). Pick the path that matches what already exists:

| Starting point | Command |
|----------------|---------|
| New branches, and the user has asked to push and open | `gh stack init branch1 branch2` then `gh stack submit --auto --open` (`submit` pushes every branch in the stack) |
| Open PRs already exist (a `--base` chain with no stack object yet) | `gh stack link <bottom-pr> <next-pr> ...` (numbers or PR URLs, bottom to top) |
| Add a layer to a stack whose PRs are already linked on GitHub | `gh stack link <bottom-pr> ... <top-pr> <new-branch-or-pr>` — pass the existing chain bottom-to-top, then the new branch or PR; updates are additive (see `gh stack link --help`) |

`gh stack submit` without `--auto` opens an editor. This environment is non-interactive: pass `--auto`, and `--open` so the PRs are ready for review (without it, `--auto` creates drafts). `gh stack link` registers the stack on GitHub and leaves this checkout untracked. A following `gh stack view` that cannot see it means the stack is remote-only: `gh stack checkout <stack-number|pr-number|pr-url>` adopts it before `view`, `rebase`, or `submit`.

**CI.** CI follows each PR's draft/ready state, not its base: every layer that is ready for review runs the full suite, and drafts run the cheap subset. Each layer still gets its own review.

**Merge.** Order is bottom-up. `gh stack merge` is atomic and rewrites child bases itself. After a parent merges outside that command, rebase the children onto the new trunk with `gh stack rebase`. That rewrites child history: state that and wait for an explicit ask before pushing the rewrite. Leave `main` unforced.

**Done when** GitHub shows one stack, bottom-to-top, every dependent PR in it, each PR's base is the previous layer (the bottom bases `main`), and each layer's diff reviews without the layers above it.

## Phase 7 — Hand off

Offer **babysit** if CI is running; do not run it unless asked.

## empiroar CI checklist

| Job | Gates |
|-----|-------|
| **Rust Test** | `cargo fmt --all --check`, `cargo test` |
| **Code coverage (llvm-cov)** | LLVM coverage report (artifact on workflow run) |
| **Python Unit Tests** | `cargo test -p pyo3-empiroar`, `just py-format-check`, pytest + coverage |
| **Docker Build** | image build |

## Anti-patterns

- Push without `cargo fmt` or `just py-format` (common CI failures).
- PR with title only — no test plan or issue link.
- PR body with no Before, no After, or no Behavior section.
- A mermaid diagram on a change that moves no boundary. That change gets a snippet.
- A behavior example whose output was not produced by a test or a command.
- Invented benchmark numbers.
- pyo3/Python schema drift after CLI changes.
- `git add -A` when splitting work (use **split-to-prs**).
- A dependent chain opened with `gh pr create --base <parent>` and never registered (`gh stack link` or `gh stack submit`). Reviewers then have a base chain and no stack.
- Stacking a slice that already stands on `main`. That slice is its own PR so another subagent can take it without waiting on the chain.
- Later-layer commits on the parent branch. The parent diff then contains work that belongs in the child.

See [agents/docs/cursor-skills.md](../../../agents/docs/cursor-skills.md) for skill index in this repo.
