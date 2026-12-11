import { tool } from "@opencode-ai/plugin"
import { collectRepoState, CHANGE_LIST_LIMIT } from "../workspace/repo-state/index.js"

// repo_state — a single read-only Git repository-state snapshot. The implementation lives
// in src/workspace/repo-state/ so this file stays a thin tool definition (OpenCode loads
// .opencode/tools/*.js; helper modules must not live under tools/ where their exports
// could be mistaken for tools).
//
// The default export is deliberate: OpenCode registers the default export of
// .opencode/tools/<file>.js as a tool named after the file, i.e. `repo_state`.

const OUTPUT_LIMIT = 16384

function argError(title, message) {
  return {
    title,
    output: `${message}\nNo Git command was run.`,
    metadata: {
      ok: false,
      isRepository: null,
      requestedCwd: null,
      errors: [{ operation: "validate-arguments", exitCode: null, code: "invalid-arguments", message }],
      warnings: [],
    },
  }
}

function shortSha(sha) {
  return typeof sha === "string" ? sha.slice(0, 10) : String(sha)
}

function diffstatLine(label, stat) {
  if (stat === null) return `${label}: unavailable`
  return `${label}: ${stat.files} file(s) +${stat.insertions}/-${stat.deletions}${stat.binaryFiles > 0 ? `, ${stat.binaryFiles} binary` : ""}`
}

function summaryLines(s) {
  const lines = []
  if (s.isRepository === false) {
    lines.push(`Not a Git repository (proven by git): ${s.requestedCwd}`)
    if (s.errors.length > 0) lines.push(`Additional errors: ${s.errors.length}`)
    return lines
  }
  if (s.isRepository === null) {
    lines.push(`Repository state unavailable: ${s.requestedCwd}`)
    for (const e of s.errors) lines.push(`- error (${e.operation}): [${e.code}] ${e.message}`)
    return lines
  }
  const where = s.root ?? "(root unavailable)"
  const branchPart =
    s.bare === true
      ? "bare repository (no worktree)"
      : s.detached === true
        ? `detached HEAD ${shortSha(s.head)}`
        : s.unborn === true
          ? `unborn branch ${s.branch ?? "?"}`
          : `${s.branch ?? "?"} @ ${shortSha(s.head)}`
  lines.push(`${where} — ${branchPart}${s.isLinkedWorktree === true ? " (linked worktree)" : ""}`)
  if (s.upstream !== null || s.ahead !== null || s.behind !== null) {
    if (s.upstream === null) lines.push("upstream: none configured")
    else if (s.ahead === null || s.behind === null) lines.push(`upstream: ${s.upstream} (ahead/behind unavailable — tracking ref not locally readable; no fetch performed)`)
    else lines.push(`upstream: ${s.upstream} (+${s.ahead}/-${s.behind} ahead/behind, local refs only — no fetch performed)`)
  }
  if (s.dirty === null) lines.push("working tree: unavailable")
  else if (s.dirty === false) lines.push("working tree: clean")
  else lines.push(`working tree: dirty — ${s.changeCount} change(s)${s.truncated ? ` (list truncated at ${CHANGE_LIST_LIMIT}; rerun git status for the full list)` : ""}`)
  if (s.diffstat !== null) {
    lines.push(diffstatLine("staged diff", s.diffstat.staged))
    lines.push(diffstatLine("unstaged diff", s.diffstat.unstaged))
  }
  for (const w of s.warnings) lines.push(`warning: ${w}`)
  for (const e of s.errors) lines.push(`error (${e.operation}): [${e.code}] ${e.message}`)
  if (s.errors.length > 0) lines.push("Partial snapshot: only the fields above were verified; nulls mean unavailable, not zero.")
  return lines
}

/**
 * Render the snapshot for the conversation: a compact human summary followed by the full
 * snapshot as machine-readable JSON (the brief requires the JSON be consumable from the
 * output as well as metadata). The changes array is the one bounded payload, so the whole
 * render is bounded; if extreme path lengths still exceed the output limit, the JSON copy
 * embedded here shrinks the changes list (with an explicit note) while metadata keeps the
 * complete bounded list.
 */
function renderOutput(s) {
  const header = summaryLines(s)
  const render = (changes, note) => {
    const body = { ...s, ...(changes !== undefined ? { changes } : {}), ...(note ? { outputNote: note } : {}) }
    return `${header.join("\n")}\n\n\`\`\`json\n${JSON.stringify(body, null, 2)}\n\`\`\``
  }
  let text = render()
  if (text.length <= OUTPUT_LIMIT) return text
  const shown = Array.isArray(s.changes) ? s.changes : []
  text = render(shown.slice(0, 20), `changes list reduced to 20 of ${shown.length} entries in this output copy; the full bounded list (${s.changeCount} total, truncated=${s.truncated}) is in metadata`)
  if (text.length <= OUTPUT_LIMIT) return text
  return render([], `changes list omitted from this output copy to stay bounded; the full bounded list (${s.changeCount} total, truncated=${s.truncated}) is in metadata`)
}

function titleFor(s) {
  if (s.isRepository === false) return `repo_state: not a repository (${s.requestedCwd})`
  if (s.isRepository === null) return `repo_state: unavailable (${s.requestedCwd})`
  if (s.bare === true) return `repo_state: bare repository (${s.requestedCwd})`
  if (!s.ok) return `repo_state: partial snapshot (${s.branch ?? "?"} at ${s.root})`
  const state = s.dirty ? `${s.changeCount} change(s)` : "clean"
  return `repo_state: ${s.branch ?? "HEAD"} at ${s.root} — ${state}`
}

export default tool({
  description:
    "Read-only Git repository-state snapshot in one call: repository root, git dir (supports linked worktrees and subdirectory cwds), branch/detached/unborn HEAD with sha, upstream with LOCAL ahead/behind counts (no fetch, no network), dirty flag, a bounded staged/unstaged/untracked/conflict change list (first 100 paths with rename originals, NUL-safe for spaces/unicode/newlines), and staged/unstaged diffstats with explicit binary counts. Null means unavailable, never zero; errors and partial states are reported honestly. Never mutates: no staging, commits, fetches or config changes (GIT_OPTIONAL_LOCKS=0).",
  args: {
    cwd: tool.schema
      .string()
      .optional()
      .describe(
        "Directory to inspect; defaults to the session directory. May be any subdirectory of a worktree — the snapshot always covers the whole worktree with root-relative paths",
      ),
  },
  async execute(args, context) {
    const provided = args && typeof args.cwd === "string" ? args.cwd.trim() : ""
    if (args && args.cwd !== undefined && args.cwd !== null && typeof args.cwd !== "string") {
      return argError("repo_state: invalid arguments", `cwd must be a string path, got ${JSON.stringify(args.cwd)}`)
    }
    const cwd = provided !== "" ? provided : context?.directory || process.cwd()
    const snapshot = await collectRepoState({ cwd, env: process.env })
    return {
      title: titleFor(snapshot),
      output: renderOutput(snapshot),
      metadata: snapshot,
    }
  },
})
