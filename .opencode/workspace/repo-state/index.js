import fs from "node:fs"
import path from "node:path"
import { runGit, DEFAULT_GIT_TIMEOUT_MS } from "./git-runner.js"
import { parseStatusV2Z, parseNumstatZ } from "./parse.js"

// Orchestrator for the read-only repository-state snapshot. The public entry is
// collectRepoState(); src/tools/repo_state.js wraps it and the tests drive it directly.
//
// Semantics the assignment brief makes binding:
// - null means "unavailable / does not apply", never zero. isRepository:false is only ever
//   set when Git itself proved it (exit 128 with its "not a git repository" fatal under
//   LC_ALL=C); every other failure leaves isRepository null.
// - The snapshot is NOT atomic: it is collected across several subprocesses. HEAD is
//   captured before and after collection and a warning is surfaced when it moved; we never
//   claim concurrent working-tree consistency.
// - ahead/behind reflect locally available refs only — nothing fetches, nothing writes.
//
// Commands (all argv arrays, explicit cwd; status/diffs run at the discovered toplevel so
// paths are root-relative regardless of the caller's subdirectory):
//   1. rev-parse --git-dir --is-bare-repository          (at requestedCwd: repo probe)
//   2. rev-parse --show-toplevel --git-common-dir        (at requestedCwd: root + git dirs)
//   3. rev-parse HEAD                                     (head start marker)
//   4. status --porcelain=v2 -z --branch --untracked-files=normal --find-renames --ahead-behind
//   5. diff --cached --numstat -z --find-renames         (staged diffstat)
//   6. diff --numstat -z --find-renames                  (unstaged diffstat)
//   7. rev-parse HEAD                                     (head end marker)
// The explicit flags make the output deterministic against user config
// (status.showUntrackedFiles, status.renames, status.aheadBehind) — verified against Git
// 2.54 in development probes.

export const CHANGE_LIST_LIMIT = 100

const NOT_A_REPO_RE = /not a git repository/i
const WORK_TREE_RE = /must be run in a work tree/i
const UNBORN_HEAD_RE = /ambiguous argument 'HEAD'|unknown revision or path not in the working tree/i
const MESSAGE_LIMIT = 300

function emptySnapshot() {
  return {
    ok: false,
    isRepository: null,
    requestedCwd: null,
    root: null,
    gitDir: null,
    commonGitDir: null,
    isLinkedWorktree: null,
    bare: null,
    branch: null,
    detached: null,
    head: null,
    unborn: null,
    upstream: null,
    ahead: null,
    behind: null,
    dirty: null,
    changes: null,
    changeCount: null,
    truncated: false,
    diffstat: null,
    warnings: [],
    errors: [],
  }
}

function boundedMessage(text) {
  const flat = String(text ?? "").replace(/\s+/g, " ").trim()
  if (flat.length <= MESSAGE_LIMIT) return flat
  return `${flat.slice(0, MESSAGE_LIMIT)}…`
}

function opError(operation, res, code, fallbackMessage) {
  const error = {
    operation,
    exitCode: res.exitCode,
    code,
    message: boundedMessage(res.stderr || res.stdout || fallbackMessage),
  }
  if (res.signal) error.signal = res.signal
  return error
}

function gitUnavailableError(operation, res) {
  return {
    operation,
    exitCode: null,
    code: "git-unavailable",
    message: boundedMessage(res.spawnError || "git could not be spawned"),
  }
}

function limitError(operation) {
  return {
    operation,
    exitCode: null,
    code: "output-limit",
    message: `output exceeded the capture limit; refusing to parse a partial stream as truth`,
  }
}

function isUnbornCandidate(res) {
  return res.exitCode === 128 && UNBORN_HEAD_RE.test(res.stderr)
}

function firstLine(res) {
  return res.stdout.split("\n", 1)[0].trim()
}

function validSha(value) {
  return /^[0-9a-f]{40}$|^[0-9a-f]{64}$/.test(value)
}

/** Resolve a possibly relative git-dir/git-common-dir value against the cwd used for the probe. */
function resolveGitPath(value, cwd) {
  if (typeof value !== "string" || value.length === 0) return null
  if (path.isAbsolute(value)) return value
  return path.resolve(cwd, value)
}

/**
 * Collect a read-only repository-state snapshot.
 *
 * @param {object} opts
 * @param {string} opts.cwd directory to inspect (may be any subdirectory of a worktree)
 * @param {string} [opts.gitPath="git"] Git executable (tests inject fake scripts)
 * @param {number} [opts.timeoutMs=15000] per-subprocess timeout
 * @param {NodeJS.ProcessEnv} [opts.env=process.env] base environment for Git
 * @returns {Promise<object>} the snapshot object documented in docs/repo-state.md; never throws
 */
export async function collectRepoState({
  cwd,
  gitPath = "git",
  timeoutMs = DEFAULT_GIT_TIMEOUT_MS,
  env = process.env,
}) {
  const snapshot = emptySnapshot()
  snapshot.requestedCwd = typeof cwd === "string" ? cwd : null

  // Pre-flight: resolve the target directory before touching Git so a missing or
  // non-directory cwd is reported precisely instead of as an opaque spawn failure.
  let stat
  try {
    stat = fs.statSync(cwd)
  } catch (err) {
    snapshot.errors.push({
      operation: "resolve-cwd",
      exitCode: null,
      code: err && err.code === "ENOENT" ? "cwd-missing" : "cwd-unreachable",
      message: boundedMessage((err && err.message) || String(err)),
    })
    return snapshot
  }
  if (!stat.isDirectory()) {
    snapshot.errors.push({
      operation: "resolve-cwd",
      exitCode: null,
      code: "cwd-not-directory",
      message: `requested cwd is not a directory: ${cwd}`,
    })
    return snapshot
  }

  const run = (args, runCwd) =>
    runGit({ gitPath, args, cwd: runCwd, timeoutMs, env })

  // Probe 1: does a repository exist here at all, and is it bare?
  const probe = await run(["rev-parse", "--git-dir", "--is-bare-repository"], cwd)
  if (probe.spawnError) {
    snapshot.errors.push(gitUnavailableError("rev-parse --git-dir --is-bare-repository", probe))
    return snapshot
  }
  if (probe.timedOut) {
    snapshot.errors.push(opError("rev-parse --git-dir --is-bare-repository", probe, "timeout", "timed out"))
    return snapshot
  }
  if (probe.truncated) {
    snapshot.errors.push(limitError("rev-parse --git-dir --is-bare-repository"))
    return snapshot
  }
  if (probe.exitCode === 128 && NOT_A_REPO_RE.test(probe.stderr)) {
    // Only here is isRepository:false justified: Git itself proved it. Nothing else was
    // collected, so every collected-field stays null ("unavailable"), not zero/[].
    snapshot.isRepository = false
    snapshot.ok = false
    return snapshot
  }
  if (probe.exitCode !== 0) {
    snapshot.isRepository = null
    snapshot.errors.push(opError("rev-parse --git-dir --is-bare-repository", probe, "git-exit", "git failed"))
    return snapshot
  }
  const probeLines = probe.stdout.split("\n").map((l) => l.trim()).filter((l) => l.length > 0)
  if (probeLines.length < 2) {
    snapshot.isRepository = null
    snapshot.errors.push({
      operation: "rev-parse --git-dir --is-bare-repository",
      exitCode: probe.exitCode,
      code: "parse",
      message: "unexpected probe output; refusing to guess repository state",
    })
    return snapshot
  }
  snapshot.isRepository = true
  snapshot.gitDir = resolveGitPath(probeLines[0], cwd)

  // Probe 2: worktree root and common git dir (also separates bare repositories).
  const toplevelProbe = await run(["rev-parse", "--show-toplevel", "--git-common-dir"], cwd)
  const isBare = probeLines[1] === "true"
  if (toplevelProbe.spawnError) {
    snapshot.errors.push(gitUnavailableError("rev-parse --show-toplevel --git-common-dir", toplevelProbe))
    return snapshot
  }
  if (toplevelProbe.exitCode !== 0 || toplevelProbe.timedOut || toplevelProbe.truncated) {
    if (isBare && toplevelProbe.exitCode === 128 && WORK_TREE_RE.test(toplevelProbe.stderr)) {
      // Bare repository: genuinely a repository, but there is no worktree to snapshot.
      snapshot.bare = true
      snapshot.isLinkedWorktree = false
      snapshot.commonGitDir = snapshot.gitDir
      snapshot.errors.push({
        operation: "rev-parse --show-toplevel --git-common-dir",
        exitCode: toplevelProbe.exitCode,
        code: "bare-repository",
        message: boundedMessage(toplevelProbe.stderr || "bare repository: no worktree"),
      })
      return snapshot
    }
    snapshot.errors.push(
      opError(
        "rev-parse --show-toplevel --git-common-dir",
        toplevelProbe,
        toplevelProbe.timedOut ? "timeout" : toplevelProbe.truncated ? "output-limit" : "git-exit",
        "git failed",
      ),
    )
    return snapshot
  }
  snapshot.bare = false
  const toplevelLines = toplevelProbe.stdout.split("\n").map((l) => l.trim()).filter((l) => l.length > 0)
  if (toplevelLines.length < 2) {
    snapshot.errors.push({
      operation: "rev-parse --show-toplevel --git-common-dir",
      exitCode: toplevelProbe.exitCode,
      code: "parse",
      message: "unexpected rev-parse output; refusing to guess the worktree root",
    })
    return snapshot
  }
  snapshot.root = toplevelLines[0]
  snapshot.commonGitDir = resolveGitPath(toplevelLines[1], cwd)
  snapshot.isLinkedWorktree =
    snapshot.gitDir !== null && snapshot.commonGitDir !== null && snapshot.gitDir !== snapshot.commonGitDir

  // HEAD marker before any collection (for the non-atomicity warning).
  const headStartRes = await run(["rev-parse", "HEAD"], snapshot.root)
  let headStart = null
  if (headStartRes.spawnError) {
    snapshot.errors.push(gitUnavailableError("rev-parse HEAD", headStartRes))
  } else if (headStartRes.exitCode === 0 && !headStartRes.timedOut && !headStartRes.truncated) {
    const value = firstLine(headStartRes)
    if (validSha(value)) headStart = value
    else {
      snapshot.errors.push({
        operation: "rev-parse HEAD",
        exitCode: headStartRes.exitCode,
        code: "parse",
        message: `unexpected HEAD value: ${boundedMessage(value)}`,
      })
    }
  } else if (!isUnbornCandidate(headStartRes)) {
    // exit 128 with the unborn message is expected on an initial branch (see below); the
    // status header confirms or refutes it. Anything else is a real failure.
    snapshot.errors.push(
      opError("rev-parse HEAD", headStartRes, headStartRes.timedOut ? "timeout" : headStartRes.truncated ? "output-limit" : "git-exit", "git failed"),
    )
  }

  // Main status snapshot (branch + full change list, run at the toplevel).
  const statusRes = await run(
    [
      "status",
      "--porcelain=v2",
      "-z",
      "--branch",
      "--untracked-files=normal",
      "--find-renames",
      "--ahead-behind",
    ],
    snapshot.root,
  )
  let statusParsed = null
  if (statusRes.spawnError) {
    snapshot.errors.push(gitUnavailableError("status --porcelain=v2 -z --branch", statusRes))
  } else if (statusRes.timedOut) {
    snapshot.errors.push(opError("status --porcelain=v2 -z --branch", statusRes, "timeout", "timed out"))
  } else if (statusRes.truncated) {
    snapshot.errors.push(limitError("status --porcelain=v2 -z --branch"))
  } else if (statusRes.exitCode !== 0) {
    snapshot.errors.push(opError("status --porcelain=v2 -z --branch", statusRes, "git-exit", "git status failed"))
  } else {
    statusParsed = parseStatusV2Z(statusRes.stdout)
    if (statusParsed.unparseable.length > 0) {
      snapshot.errors.push({
        operation: "status --porcelain=v2 -z --branch",
        exitCode: statusRes.exitCode,
        code: "parse",
        message: `${statusParsed.unparseable.length} unparseable status record(s); first: ${boundedMessage(statusParsed.unparseable[0])}`,
      })
      statusParsed = null
    }
  }

  if (statusParsed) {
    const info = statusParsed.branch
    snapshot.branch = info.branch
    snapshot.detached = info.detached
    snapshot.head = info.head
    snapshot.unborn = info.unborn
    snapshot.upstream = info.upstream
    snapshot.ahead = info.ahead
    snapshot.behind = info.behind
    const total = statusParsed.changes.length
    snapshot.changeCount = total
    snapshot.dirty = total > 0
    snapshot.changes = statusParsed.changes.slice(0, CHANGE_LIST_LIMIT)
    snapshot.truncated = total > CHANGE_LIST_LIMIT
    if (snapshot.unborn === null && snapshot.head === null && snapshot.detached === null) {
      // Exit 0 but no branch header at all: do not invent branch state.
      snapshot.warnings.push("branch header lines were missing from the status output; branch state is unavailable")
    }
    if (info.upstream !== null && info.ahead === null && snapshot.detached !== true) {
      // Upstream configured but no branch.ab line: the tracking ref is not available
      // locally (e.g. the remote-tracking ref was never fetched or was deleted).
      snapshot.warnings.push(
        `upstream ${info.upstream} is configured but its tracking ref is not locally available; ahead/behind are null (no fetch was performed)`,
      )
    }
  } else {
    // Status failed or was unparseable: keep every branch/dirty field honestly null.
    snapshot.branch = null
    snapshot.detached = null
    snapshot.head = null
    snapshot.unborn = null
    snapshot.upstream = null
    snapshot.ahead = null
    snapshot.behind = null
    snapshot.dirty = null
    snapshot.changes = null
    snapshot.changeCount = null
    snapshot.truncated = false
  }

  // Diffstats: independent of status, so collect both even after a status failure.
  const stagedRes = await run(["diff", "--cached", "--numstat", "-z", "--find-renames"], snapshot.root)
  const unstagedRes = await run(["diff", "--numstat", "-z", "--find-renames"], snapshot.root)
  snapshot.diffstat = { staged: null, unstaged: null }
  const numstatOp = (label, res) => {
    if (res.spawnError) {
      snapshot.errors.push(gitUnavailableError(label, res))
      return null
    }
    if (res.timedOut) {
      snapshot.errors.push(opError(label, res, "timeout", "timed out"))
      return null
    }
    if (res.truncated) {
      snapshot.errors.push(limitError(label))
      return null
    }
    if (res.exitCode !== 0) {
      if (isUnbornCandidate(res) || (res.exitCode === 128 && /unknown revision/i.test(res.stderr))) {
        // On an unborn HEAD a HEAD-vs-index diff is structurally impossible on old Git
        // (Git >= 2.54 actually diffs against the empty tree and succeeds); report the
        // unavailability as a warning, not an error, so unborn repos stay ok:true.
        snapshot.warnings.push(`${label} unavailable: ${boundedMessage(res.stderr || "HEAD is unborn")}`)
        return null
      }
      snapshot.errors.push(opError(label, res, "git-exit", "git diff failed"))
      return null
    }
    const totals = parseNumstatZ(res.stdout)
    if (totals.unparseable.length > 0) {
      snapshot.errors.push({
        operation: label,
        exitCode: res.exitCode,
        code: "parse",
        message: `${totals.unparseable.length} unparseable numstat record(s); first: ${boundedMessage(totals.unparseable[0])}`,
      })
      return null
    }
    return { files: totals.files, insertions: totals.insertions, deletions: totals.deletions, binaryFiles: totals.binaryFiles }
  }
  snapshot.diffstat.staged = numstatOp("diff --cached --numstat -z", stagedRes)
  snapshot.diffstat.unstaged = numstatOp("diff --numstat -z", unstagedRes)

  // HEAD marker after all collection: surface the non-atomicity honestly.
  const headEndRes = await run(["rev-parse", "HEAD"], snapshot.root)
  let headEnd = null
  if (headEndRes.spawnError) {
    snapshot.errors.push(gitUnavailableError("rev-parse HEAD", headEndRes))
  } else if (headEndRes.exitCode === 0 && !headEndRes.timedOut && !headEndRes.truncated) {
    const value = firstLine(headEndRes)
    if (validSha(value)) headEnd = value
    else {
      snapshot.errors.push({
        operation: "rev-parse HEAD",
        exitCode: headEndRes.exitCode,
        code: "parse",
        message: `unexpected HEAD value: ${boundedMessage(value)}`,
      })
    }
  } else if (!isUnbornCandidate(headEndRes)) {
    snapshot.errors.push(
      opError("rev-parse HEAD", headEndRes, headEndRes.timedOut ? "timeout" : headEndRes.truncated ? "output-limit" : "git-exit", "git failed"),
    )
  }
  if (headStart !== headEnd) {
    snapshot.warnings.push(
      `HEAD moved during the snapshot (from ${headStart ?? "unborn"} to ${headEnd ?? "unborn"}); ` +
        "fields were collected across multiple subprocesses and may be internally inconsistent",
    )
  }
  if (snapshot.head === null && headStart === null && headEnd === null && snapshot.unborn !== true && statusParsed) {
    // status succeeded, both HEAD probes said unborn-shaped, but the header did not confirm
    // (initial) — surface instead of guessing.
    snapshot.warnings.push("HEAD could not be resolved and the status output did not confirm an unborn branch; head/unborn stay null")
  }

  // ok only for a complete, error-free snapshot of a real (non-bare) repository worktree.
  snapshot.ok = snapshot.isRepository === true && snapshot.bare === false && snapshot.errors.length === 0
  return snapshot
}
