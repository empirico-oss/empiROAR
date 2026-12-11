/**
 * Conversation-visible rendering for the check tool.
 *
 * Lives in the workspace core (not the tools file) so the digest format and
 * the log-integrity honesty lines are testable without adding named exports
 * to `src/tools/check.js` — in an installed `.opencode/tools/` file, every
 * named export would become a phantom OpenCode tool.
 *
 * Bounded by design: tails are clipped to `TAIL_EXCERPT_BYTES`, failure
 * summaries to ~200 chars, the whole output to `OUTPUT_LIMIT_BYTES`; the full
 * logs live only in the log files.
 */

/** Bounded bytes of each stream tail shown in the conversation output. */
export const TAIL_EXCERPT_BYTES = 2048
/** Bounded bytes for the whole rendered output (defensive hard cap). */
export const OUTPUT_LIMIT_BYTES = 32768

export function clampTail(text, limit = TAIL_EXCERPT_BYTES) {
  const value = String(text ?? "")
  if (Buffer.byteLength(value, "utf8") <= limit) return value
  const marker = "…[tail excerpt truncated; see the log file for everything]"
  const sliced = value.slice(-(limit - Buffer.byteLength(marker, "utf8")))
  return marker + sliced
}

function failureLine(failure, index) {
  const place = failure.file ? ` (${failure.file}${failure.line ? `:${failure.line}` : ""})` : ""
  const test = failure.test ? `${failure.test}${place} — ` : place ? `${place} — ` : ""
  const summary = failure.summary ? String(failure.summary).replace(/\s+/g, " ").slice(0, 200) : "(no summary parsed)"
  return `  ${index + 1}. ${test || ""}${summary}`
}

/**
 * Render the one-line title for a check result.
 *
 * @param {object} result Structured result from `runCheck`.
 * @returns {string} Bounded title, e.g. `check tests: failed (exit 1)`.
 */
export function renderCheckTitle(result) {
  const statusBits = []
  if (result.exitCode !== null && result.exitCode !== undefined) statusBits.push(`exit ${result.exitCode}`)
  if (result.timedOut) statusBits.push("timed out")
  if (result.cancelled) statusBits.push("cancelled")
  return `check ${result.recipe}: ${result.outcome}${statusBits.length > 0 ? ` (${statusBits.join(", ")})` : ""}`
}

/**
 * Render the bounded conversation output for a check result, including the
 * machine-readable JSON digest (identical facts as metadata, never log
 * contents) and explicit log-integrity statements.
 *
 * @param {object} result Structured result from `runCheck`.
 * @returns {string} Bounded output text.
 */
export function renderCheckOutput(result) {
  const lines = []
  const statusBits = []
  if (result.exitCode !== null && result.exitCode !== undefined) statusBits.push(`exit ${result.exitCode}`)
  if (result.signal) statusBits.push(`signal ${result.signal}`)
  if (result.timedOut) statusBits.push("timed out")
  if (result.cancelled) statusBits.push("cancelled")
  lines.push(`check "${result.recipe}" — ${result.outcome}${statusBits.length > 0 ? ` (${statusBits.join(", ")})` : ""}`)
  lines.push(`argv: ${JSON.stringify(result.argv)}`)
  lines.push(`cwd: ${result.cwd} (resolved against the registry's project root: ${result.projectRoot})`)
  lines.push(`registry: ${result.configPath}`)
  if (result.counts) {
    lines.push(
      `counts: passed=${result.counts.passed} failed=${result.counts.failed} errors=${result.counts.errors} skipped=${result.counts.skipped}`,
    )
  } else {
    lines.push("counts: null (no verified parser evidence — nothing fabricated)")
  }
  if (result.failures?.length > 0) {
    const shown = result.failures.map(failureLine).join("\n")
    lines.push(
      `failures (showing ${result.failures.length}${result.failureCount !== null && result.failureCount !== result.failures.length ? ` of ${result.failureCount}` : ""}${result.truncated ? ", truncated" : ""}):`,
    )
    lines.push(shown)
  } else if (result.failureCount !== null && result.failureCount > 0) {
    lines.push(`failures: none parsed into entries, but parsed counts report ${result.failureCount} (see the log files)`)
  }
  if (result.heldStreams) {
    lines.push("note: descendants held the output streams open after the child exited; they were cleaned up (see warnings)")
  }
  if (result.error) {
    lines.push(`error: ${result.error.code}: ${result.error.message}`)
  }
  for (const warning of result.warnings ?? []) {
    lines.push(`warning: ${warning}`)
  }
  if (result.logs) {
    lines.push(
      `logs: stdout ${result.logs.stdout ?? "—"} (${result.stdoutBytes ?? 0} B), stderr ${result.logs.stderr ?? "—"} (${result.stderrBytes ?? 0} B), record ${result.logs.executionRecord ?? "—"}`,
    )
    // Log-integrity honesty: never imply the persisted logs are a complete
    // record when a write failed mid-run, and never present dangling paths
    // as evidence when the logs could not be opened at all.
    if (result.logsIntegrity === "degraded") {
      lines.push(
        "logs integrity: DEGRADED — a log write failed mid-run; the log files above are only a PARTIAL record, not complete evidence (the child's exit status itself remains honest)",
      )
    } else if (result.logsIntegrity === "failed") {
      lines.push("logs integrity: FAILED — the log files could not be opened; no persisted output exists for this run")
    }
  } else if (result.logsIntegrity === "failed" || result.error?.code === "log_setup_failed") {
    lines.push("logs integrity: FAILED — the log files could not be opened; no persisted output exists for this run")
  }
  if (result.stdoutTail && result.stdoutTail.trim() !== "") {
    lines.push(`--- stdout tail (last ${TAIL_EXCERPT_BYTES} B of ${result.stdoutBytes ?? 0} B) ---`)
    lines.push(clampTail(result.stdoutTail))
  }
  if (result.stderrTail && result.stderrTail.trim() !== "") {
    lines.push(`--- stderr tail (last ${TAIL_EXCERPT_BYTES} B of ${result.stderrBytes ?? 0} B) ---`)
    lines.push(clampTail(result.stderrTail))
  }
  // Machine-readable digest: identical facts as metadata, no log contents.
  const digest = {
    recipe: result.recipe,
    outcome: result.outcome,
    exitCode: result.exitCode,
    signal: result.signal,
    timedOut: result.timedOut,
    cancelled: result.cancelled,
    durationMs: result.durationMs,
    counts: result.counts,
    failures: result.failures,
    failureCount: result.failureCount,
    truncated: result.truncated,
    argv: result.argv,
    cwd: result.cwd,
    logs: result.logs,
    logsIntegrity: result.logsIntegrity ?? null,
    error: result.error,
  }
  lines.push("```json")
  lines.push(JSON.stringify(digest, null, 2))
  lines.push("```")
  let output = lines.join("\n")
  if (Buffer.byteLength(output, "utf8") > OUTPUT_LIMIT_BYTES) {
    output = `${output.slice(0, OUTPUT_LIMIT_BYTES)}\n…[rendered output truncated at the hard cap; the log files hold everything]`
  }
  return output
}
