/**
 * Output adapters for the check runner.
 *
 * Exactly two adapters ship on purpose: the process adapter (raw exit status
 * only, no fabricated counts) and a pytest adapter verified against
 * pytest 8.x-style terminal summaries. Anything else — Rust/JS/lint output,
 * JUnit XML, pytest --json-report — is deliberately unsupported: an
 * unrecognized format yields `null` counts and raw logs rather than invented
 * numbers. Exit status is always authoritative process data; parsed counts are
 * separate, supplementary evidence.
 */

/** Outcome vocabulary shared by both adapters. */
export const OUTCOMES = ["passed", "failed", "no_tests", "unknown"]

const PYTEST_COUNT_WORDS = new Set([
  "passed",
  "failed",
  "error",
  "errors",
  "skipped",
  "deselected",
  "xfailed",
  "xpassed",
  "warnings",
  "warning",
])

const SUMMARY_COUNT_WORDS = new Set(["passed", "failed", "error", "errors", "skipped"])

/**
 * Parse one candidate pytest terminal summary line.
 *
 * Accepted forms (pytest 8.x terminal and quiet output):
 *   ============ 1 failed, 2 passed, 1 skipped in 0.03s ============
 *   1 failed, 2 passed in 0.03s
 *   ============ no tests ran in 0.01s ============
 *   ============ 5 deselected in 0.02s ============
 *
 * @param {string} line One line of output.
 * @returns {{kind: "counts", counts: object, deselected: number}|{kind: "no_tests"}|null}
 *   null when the line is not a summary line.
 */
export function parsePytestSummaryLine(line) {
  const core = line.replace(/^[=\-\s]+/, "").replace(/[=\-\s]+$/, "")
  if (!/\bin\s+\d+(?:\.\d+)?s\b/.test(core)) return null
  if (/no tests ran/i.test(core)) return { kind: "no_tests" }
  const tokens = [...core.matchAll(/(\d+)\s+([a-zA-Z]+)/g)]
  if (tokens.length === 0) return null
  for (const token of tokens) {
    if (!PYTEST_COUNT_WORDS.has(token[2])) return null
  }
  const counts = { passed: 0, failed: 0, errors: 0, skipped: 0 }
  let deselected = 0
  for (const token of tokens) {
    const n = Number(token[1])
    const word = token[2]
    if (word === "passed") counts.passed = n
    else if (word === "failed") counts.failed = n
    else if (word === "error" || word === "errors") counts.errors += n
    else if (word === "skipped") counts.skipped = n
    else if (word === "deselected") deselected = n
  }
  return { kind: "counts", counts, deselected }
}

function escapeRe(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
}

/**
 * Extract failure entries from a pytest "short test summary info" section.
 *
 * Entries look like:
 *   FAILED tests/unit/test_a.py::test_foo - AssertionError: expected 1
 *   ERROR tests/unit/test_b.py - ImportError: cannot import name "x"
 *
 * @param {string[]} lines Output lines (already split).
 * @returns {Array<{test: string, file: string|null, line: number|null, summary: string}>}
 */
export function parseShortSummaryFailures(lines) {
  const failures = []
  let inSection = false
  for (const raw of lines) {
    const line = raw.trimEnd()
    if (/^[=\-\s]*short test summary info[=\-\s]*$/.test(line.trim())) {
      inSection = true
      continue
    }
    if (!inSection) continue
    const trimmed = line.trim()
    if (trimmed === "") continue
    const match = trimmed.match(/^(FAILED|ERROR)\s+(.+)$/)
    if (!match) {
      // A border/summary line ends the entry list.
      if (/^[=\-]+$/.test(trimmed) || /\bin\s+\d+(?:\.\d+)?s\b/.test(trimmed)) break
      continue
    }
    const test = match[2].split(/\s+-\s+/)[0].trim()
    const dashIndex = match[2].indexOf(" - ")
    const summary = dashIndex >= 0 ? match[2].slice(dashIndex + 3).trim() : ""
    // A FAILED id is "file::test[::params]"; an ERROR id is either that or a
    // bare file path (collection error), which then is the file itself.
    let file = null
    if (test.includes("::")) file = test.split("::")[0]
    else if (test.includes("/") && /\.\w+$/.test(test)) file = test
    failures.push({
      test,
      file,
      line: null,
      summary,
    })
  }
  return failures
}

/**
 * Best-effort file:line lookup for parsed failure entries.
 *
 * pytest tracebacks end with a location line like
 * `tests/unit/test_a.py:12: AssertionError`. The last such line matching the
 * failure's file is used; nothing is invented when no line is found.
 *
 * @param {Array<object>} failures Failure entries (mutated with line/summary).
 * @param {string} text Combined stdout+stderr text.
 */
function attachLocations(failures, text) {
  for (const failure of failures) {
    if (!failure.file) continue
    const re = new RegExp(`^${escapeRe(failure.file)}:(\\d+): (.+)$`, "gm")
    let last = null
    let match
    while ((match = re.exec(text)) !== null) {
      last = { line: Number(match[1]), summary: match[2] }
    }
    if (last) {
      failure.line = last.line
      if (!failure.summary) failure.summary = last.summary
    }
  }
}

/**
 * Full pytest terminal-output parse.
 *
 * @param {string} text Combined stdout and stderr tails.
 * @returns {{foundSummary: boolean, counts: object|null, deselected: number,
 *   noTestsRan: boolean, failures: Array<object>}}
 */
export function parsePytestOutput(text) {
  const lines = text.split(/\r?\n/)
  let foundSummary = false
  let counts = null
  let deselected = 0
  let noTestsRan = false
  for (const line of lines) {
    const parsed = parsePytestSummaryLine(line)
    if (!parsed) continue
    if (parsed.kind === "no_tests") {
      noTestsRan = true
      foundSummary = true
      continue
    }
    // The last summary-looking line wins (the final verdict line).
    counts = parsed.counts
    deselected = parsed.deselected
    foundSummary = true
  }
  const failures = parseShortSummaryFailures(lines)
  attachLocations(failures, text)
  return { foundSummary, counts, deselected, noTestsRan, failures }
}

/**
 * Process adapter: outcome from the real child status only.
 *
 * A clean exit may mean "passed" for build/typecheck-style recipes, but it
 * never justifies fabricated test counts, so counts stay null. `no_tests` is
 * never produced here — there is no supported evidence for it in generic
 * subprocess output.
 *
 * @param {object} raw Execution facts from the runner.
 * @returns {{outcome: string, counts: null, failures: Array, failureCount: null,
 *   truncated: boolean, notes: string[]}}
 */
export function parseProcessResult(raw) {
  const notes = []
  if (raw.spawnError) {
    notes.push(`process could not run: ${raw.spawnError.code}`)
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.timedOut) {
    notes.push("timed out: the child was terminated before it finished; its partial status is not a check verdict")
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.cancelled) {
    notes.push("cancelled before the child finished")
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.exitCode === null || raw.exitCode === undefined) {
    if (raw.signal) notes.push(`child terminated by signal ${raw.signal}`)
    return { outcome: "failed", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.exitCode === 0) {
    return { outcome: "passed", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  notes.push(`child exited with code ${raw.exitCode}: the process exit status is the verdict`)
  return { outcome: "failed", counts: null, failures: [], failureCount: null, truncated: false, notes }
}

/**
 * Pytest adapter, verified against pytest 8.x terminal summaries.
 *
 * Supported evidence: the final summary line (`N failed, N passed, … in X.XXs`,
 * `no tests ran in X.XXs`, `N deselected in X.XXs`) and the "short test
 * summary info" FAILED/ERROR entries, plus `path/file.py:LINE:` traceback
 * locations. Exit-code mapping follows pytest's documented codes: 0 ok,
 * 1 tests failed, 2 interrupted/collection errors, 3 internal error,
 * 4 usage error, 5 no tests collected. Contradictions (e.g. exit 0 with a
 * failed count parsed) surface as `unknown` instead of a green run.
 *
 * @param {object} raw Execution facts from the runner.
 * @returns {{outcome: string, counts: object|null, failures: Array, failureCount:
 *   number|null, truncated: boolean, notes: string[]}}
 */
export function parsePytestResult(raw) {
  const notes = []
  if (raw.spawnError) {
    notes.push(`process could not run: ${raw.spawnError.code} — pytest never started, so this is not a test verdict`)
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.timedOut) {
    notes.push("timed out: pytest was terminated before it finished; partial counts would be fabricated, so none are reported")
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (raw.cancelled) {
    notes.push("cancelled before pytest finished")
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }

  const text = `${raw.stdoutTail ?? ""}\n${raw.stderrTail ?? ""}`
  const parsed = parsePytestOutput(text)
  if (/earlier output dropped from the in-memory tail/.test(text)) {
    notes.push("the in-memory tail was bounded; the full log file retains every byte")
  }

  const exit = raw.exitCode
  if (parsed.noTestsRan && exit === 0) {
    notes.push('contradiction: exit code 0 with "no tests ran" output')
    return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (exit === 0) {
    if (!parsed.foundSummary) {
      notes.push("exit code 0 but no pytest summary line was parsed; a clean exit alone is not test evidence")
      return { outcome: "unknown", counts: null, failures: [], failureCount: null, truncated: false, notes }
    }
    if (parsed.counts && (parsed.counts.failed > 0 || parsed.counts.errors > 0)) {
      notes.push(`contradiction: exit code 0 with parsed failed=${parsed.counts.failed} errors=${parsed.counts.errors}`)
      return {
        outcome: "unknown",
        counts: parsed.counts,
        failures: parsed.failures,
        failureCount: failureTally(parsed),
        truncated: false,
        notes,
      }
    }
    if (
      parsed.deselected > 0 &&
      parsed.counts &&
      parsed.counts.passed + parsed.counts.failed + parsed.counts.errors + parsed.counts.skipped === 0
    ) {
      notes.push(`exit code 0 with only deselected=${parsed.deselected} and no tests run — treating as no_tests`)
      return { outcome: "no_tests", counts: null, failures: [], failureCount: null, truncated: false, notes }
    }
    notes.push(`summary parsed: ${describeCounts(parsed.counts)}`)
    return { outcome: "passed", counts: parsed.counts, failures: [], failureCount: null, truncated: false, notes }
  }
  if (exit === 5) {
    if (parsed.counts && parsed.counts.passed > 0) {
      notes.push(`contradiction: pytest exit 5 (no tests collected) with parsed passed=${parsed.counts.passed}`)
      return {
        outcome: "unknown",
        counts: parsed.counts,
        failures: parsed.failures,
        failureCount: failureTally(parsed),
        truncated: false,
        notes,
      }
    }
    notes.push("pytest exit 5: no tests were collected/selected (supported no_tests evidence)")
    return { outcome: "no_tests", counts: null, failures: [], failureCount: null, truncated: false, notes }
  }
  if (exit === 1 || exit === 2) {
    if (exit === 2) notes.push("pytest exit 2: interrupted or collection error")
    if (!parsed.foundSummary) {
      notes.push("no pytest summary line was parsed; the exit status is the verdict and counts stay null")
      return { outcome: "failed", counts: null, failures: parsed.failures, failureCount: null, truncated: false, notes }
    }
    return {
      outcome: "failed",
      counts: parsed.counts,
      failures: parsed.failures,
      failureCount: failureTally(parsed),
      truncated: (parsed.failures.length ?? 0) < failureTally(parsed),
      notes,
    }
  }
  if (exit === 3 || exit === 4) {
    notes.push(exit === 3 ? "pytest exit 3: internal error — not a test verdict" : "pytest exit 4: usage error (check the recipe argv)")
    return {
      outcome: "unknown",
      counts: parsed.counts ?? null,
      failures: parsed.failures,
      failureCount: parsed.foundSummary ? parsed.failures.length : null,
      truncated: false,
      notes,
    }
  }
  if (exit === null || exit === undefined) {
    notes.push(`child terminated by signal ${raw.signal ?? "unknown"} before finishing`)
    return { outcome: "failed", counts: null, failures: parsed.failures, failureCount: null, truncated: false, notes }
  }
  notes.push(`unrecognized pytest exit code ${exit}; no verdict is claimed`)
  return { outcome: "unknown", counts: parsed.counts ?? null, failures: parsed.failures, failureCount: null, truncated: false, notes }
}

function describeCounts(counts) {
  if (!counts) return "no counts"
  return `passed=${counts.passed} failed=${counts.failed} errors=${counts.errors} skipped=${counts.skipped}`
}

/**
 * Honest failure tally for the pytest adapter.
 *
 * Prefers the parsed summary's failed+errors total (the summary line lists
 * every failure); falls back to the parsed entry count; stays null when the
 * tail carried no usable evidence. Never mixes in guessed numbers.
 */
function failureTally(parsed) {
  if (parsed.counts) return parsed.counts.failed + parsed.counts.errors
  if (parsed.failures.length > 0) return parsed.failures.length
  return null
}
