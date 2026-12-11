// Pure, NUL-safe parsers for the two machine formats repo_state consumes:
// `git status --porcelain=v2 -z --branch` and `git diff --numstat -z`.
//
// Everything here is a pure function over the decoded output string so the formats can be
// unit-tested without spawning Git. NUL-safety comes from decoding the whole output once as
// UTF-8 and then splitting on "\0": a UTF-8 multi-byte sequence never contains 0x00, so a
// NUL can only be a real record delimiter, and embedded whitespace/control bytes in paths
// (spaces, tabs, newlines, leading dashes, literal arrows, invalid bytes decoded to U+FFFD)
// survive intact. We never split path data on whitespace and never parse the human
// `old -> new` rename text; field boundaries inside a record come from its fixed
// single-space-separated prefix fields, which Git guarantees to contain no spaces.

/** Split NUL-terminated records; trailing/empty tokens are dropped (a real path is never empty). */
export function splitNulRecords(text) {
  const raw = typeof text === "string" ? text : ""
  const out = []
  for (const token of raw.split("\0")) {
    if (token.length > 0) out.push(token)
  }
  return out
}

/**
 * Extract the path from a fixed-prefix record without corrupting embedded spaces.
 * Fixed fields in v2/numstat records never contain spaces, so split(" ") is exact for them
 * and everything past fieldCount is the path, spaces included.
 */
function pathAfterFields(rest, fieldCount) {
  const parts = rest.split(" ")
  return parts.slice(fieldCount).join(" ")
}

const HEX_SHA_RE = /^[0-9a-f]{40}$|^[0-9a-f]{64}$/

/**
 * Classify a v2 status record into one coarse `kind` label. The raw indexStatus /
 * worktreeStatus letters are preserved verbatim in the result, so this is only a summary.
 * Priority (first match wins): conflict, untracked, deleted (X or Y carries D — the path
 * is gone from that side), renamed, copied, added, typechange, modified.
 */
function classifyKind(recordType, x, y) {
  if (recordType === "u") return "conflict"
  if (recordType === "?") return "untracked"
  if (x === "D" || y === "D") return "deleted"
  if (x === "R") return "renamed"
  if (x === "C") return "copied"
  if (x === "A") return "added"
  if (x === "T" || y === "T") return "typechange"
  return "modified"
}

function changeFromV2Record(recordType, x, y, pathName, originalPath) {
  const change = {
    path: pathName,
    ...(originalPath !== undefined ? { originalPath } : {}),
    // For untracked records v2 has a single "?" status with no index/worktree split, so
    // both fields are null ("does not apply"), not a fabricated "?" letter.
    indexStatus: recordType === "?" ? null : x,
    worktreeStatus: recordType === "?" ? null : y,
    kind: classifyKind(recordType, x, y),
  }
  return change
}

/**
 * Parse `git status --porcelain=v2 -z --branch` output.
 *
 * @param {string} text decoded stdout of the status command
 * @returns {{branch: {head: string|null, unborn: boolean|null, detached: boolean|null,
 *   branch: string|null, upstream: string|null, ahead: number|null, behind: number|null},
 *   changes: Array<{path: string, originalPath?: string, indexStatus: string|null,
 *   worktreeStatus: string|null, kind: string}>, unparseable: string[]}}
 *   `unparseable` lists records that did not match any known shape — never fabricated.
 */
export function parseStatusV2Z(text) {
  const tokens = splitNulRecords(text)
  const branch = {
    head: null,
    unborn: null,
    detached: null,
    branch: null,
    upstream: null,
    ahead: null,
    behind: null,
  }
  const changes = []
  const unparseable = []
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]
    if (token.startsWith("# branch.oid ")) {
      const value = token.slice("# branch.oid ".length)
      if (value === "(initial)") {
        branch.unborn = true
        branch.head = null
      } else if (HEX_SHA_RE.test(value)) {
        branch.head = value
        branch.unborn = false
      } else {
        unparseable.push(token)
      }
      continue
    }
    if (token.startsWith("# branch.head ")) {
      const value = token.slice("# branch.head ".length)
      if (value === "(detached)") {
        branch.detached = true
        branch.branch = null
      } else if (value.length > 0) {
        branch.detached = false
        branch.branch = value
      } else {
        unparseable.push(token)
      }
      continue
    }
    if (token.startsWith("# branch.upstream ")) {
      branch.upstream = token.slice("# branch.upstream ".length) || null
      continue
    }
    if (token.startsWith("# branch.ab ")) {
      const match = token.match(/^# branch\.ab \+(\d+) -(\d+)$/)
      if (match) {
        branch.ahead = Number(match[1])
        branch.behind = Number(match[2])
      } else {
        unparseable.push(token)
      }
      continue
    }
    if (token.startsWith("# ")) continue // any other header line (e.g. stash.count) is not consumed
    if (token.startsWith("? ") || token.startsWith("! ")) {
      // Ignored ("!") records only appear when --ignored is requested, which we never pass;
      // handle both anyway so a future flag change cannot silently corrupt the list.
      if (token.startsWith("? ")) {
        changes.push(changeFromV2Record("?", null, null, token.slice(2), undefined))
      }
      continue
    }
    if (token.startsWith("1 ")) {
      const rest = token.slice(2)
      const xy = rest.slice(0, 2)
      const pathName = pathAfterFields(rest, 7)
      if (xy.length === 2 && pathName.length > 0) {
        changes.push(changeFromV2Record("1", xy[0], xy[1], pathName, undefined))
      } else {
        unparseable.push(token)
      }
      continue
    }
    if (token.startsWith("2 ")) {
      const rest = token.slice(2)
      const xy = rest.slice(0, 2)
      const pathName = pathAfterFields(rest, 8)
      const originalPath = tokens[i + 1]
      if (xy.length === 2 && pathName.length > 0 && typeof originalPath === "string" && originalPath.length > 0) {
        changes.push(changeFromV2Record("2", xy[0], xy[1], pathName, originalPath))
        i += 1 // consume the origPath token that belongs to this record
      } else {
        unparseable.push(token)
      }
      continue
    }
    if (token.startsWith("u ")) {
      const rest = token.slice(2)
      const xy = rest.slice(0, 2)
      const pathName = pathAfterFields(rest, 9)
      if (xy.length === 2 && pathName.length > 0) {
        changes.push(changeFromV2Record("u", xy[0], xy[1], pathName, undefined))
      } else {
        unparseable.push(token)
      }
      continue
    }
    unparseable.push(token)
  }
  return { branch, changes, unparseable }
}

/**
 * Parse `git diff --numstat -z` output (used for both the staged `--cached` and the
 * unstaged diff).
 *
 * Record shapes observed on Git 2.54 (see docs/repo-state.md):
 * - regular:   `<ins>\t<del>\t<path>\0`
 * - rename:    `<ins>\t<del>\t\0<origPath>\0<newPath>\0` (the path field is EMPTY and the
 *   original path follows before the new one)
 * `-` stands for "binary or otherwise uncountable": such files are counted in binaryFiles
 * and deliberately contribute NOTHING to insertions/deletions — Git's "-" must never
 * become NaN or a fabricated zero.
 *
 * @param {string} text decoded stdout of the numstat command
 * @returns {{files: number, insertions: number, deletions: number, binaryFiles: number,
 *   unparseable: string[]}}
 */
export function parseNumstatZ(text) {
  const tokens = splitNulRecords(text)
  const totals = { files: 0, insertions: 0, deletions: 0, binaryFiles: 0, unparseable: [] }
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]
    const match = token.match(/^(\d+|-)\t(\d+|-)\t(.*)$/s)
    if (!match) {
      unparseablePush(totals, token)
      continue
    }
    const insRaw = match[1]
    const delRaw = match[2]
    let pathPart = match[3]
    if (pathPart === "") {
      // Rename record: path is split across the next two NUL tokens (origPath, then newPath).
      const origPath = tokens[i + 1]
      const newPath = tokens[i + 2]
      if (typeof origPath === "string" && origPath.length > 0 && typeof newPath === "string" && newPath.length > 0) {
        i += 2
        pathPart = newPath
      } else {
        unparseablePush(totals, token)
        continue
      }
    }
    if (insRaw === "-" || delRaw === "-") {
      totals.files += 1
      totals.binaryFiles += 1
      continue
    }
    const ins = Number(insRaw)
    const del = Number(delRaw)
    if (!Number.isFinite(ins) || !Number.isFinite(del)) {
      unparseablePush(totals, token)
      continue
    }
    totals.files += 1
    totals.insertions += ins
    totals.deletions += del
  }
  return totals
}

function unparseablePush(totals, token) {
  // Keep only a bounded prefix of each unparseable record for diagnostics.
  totals.unparseable.push(token.length > 160 ? `${token.slice(0, 160)}…` : token)
}
