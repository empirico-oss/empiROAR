import { randomBytes } from "node:crypto"
import fs from "node:fs"
import path from "node:path"

import {
  DEFAULT_TIMEOUT_MS,
  buildInvocation,
  defaultConfigPath,
  findRepositoryRoot,
  loadConfigFile,
} from "./config.js"
import { parseProcessResult, parsePytestResult } from "./parsers.js"
import { preflightExecutable, runChild } from "./runner.js"

/**
 * Check-runner orchestration: registry → validated argv → logged child run →
 * parsed result.
 *
 * The layered contract:
 * - the registry is explicit and validated before anything executes;
 * - the child is spawned once with an argv array, `shell` disabled, and its
 *   real exit code/signal preserved (no `| tail`, no retries);
 * - full stdout/stderr stream to unique files under
 *   `.agents/<session-or-request-specific>/check/<runId>/` and the
 *   conversation-visible result stays bounded;
 * - operational failures (missing config/recipe/executable, bad input,
 *   timeout, cancellation, unwritable logs) are normal structured results,
 *   never exceptions, and never masquerade as assertion failures.
 */

/** Default cap on failure entries returned in the bounded digest. */
export const MAX_FAILURES = 20
/** Longest single failure summary kept verbatim in the bounded digest. */
export const FAILURE_SUMMARY_LIMIT = 240

const EXECUTION_RECORD_NAME = "execution-record.json"

function utcStamp(date) {
  const iso = date.toISOString()
  return `${iso.slice(0, 10).replace(/-/g, "")}-${iso.slice(11, 19).replace(/:/g, "")}-${iso.slice(20, 23)}`
}

function sanitizeName(name, fallback) {
  const cleaned = String(name ?? "")
    .replace(/[^A-Za-z0-9._-]/g, "-")
    .replace(/^[-.]+/, "")
    .slice(0, 48)
  return cleaned.length > 0 ? cleaned : fallback
}

/**
 * Create a unique run directory that never overwrites a previous run.
 *
 * @param {string} logsBase `<projectRoot>/.agents/<scope>/check` directory.
 * @param {string} recipeName Recipe name (sanitized into the id).
 * @returns {string} Absolute unique run directory path.
 */
function createRunDir(logsBase, recipeName) {
  fs.mkdirSync(logsBase, { recursive: true })
  const base = `check-${sanitizeName(recipeName, "recipe")}-${utcStamp(new Date())}`
  for (let attempt = 0; attempt < 50; attempt++) {
    const suffix = attempt === 0 ? randomBytes(3).toString("hex") : `${randomBytes(3).toString("hex")}-${attempt}`
    const candidate = path.join(logsBase, `${base}-${suffix}`)
    try {
      fs.mkdirSync(candidate, { recursive: false })
      return candidate
    } catch (err) {
      if (err?.code !== "EEXIST") throw err
    }
  }
  throw new Error(`could not create a unique run directory under ${logsBase}`)
}

function operationalResult(fields) {
  return {
    recipe: fields.recipe ?? null,
    cwd: fields.cwd ?? null,
    argv: fields.argv ?? null,
    outcome: "unknown",
    exitCode: null,
    signal: null,
    timedOut: false,
    cancelled: false,
    durationMs: 0,
    counts: null,
    failures: [],
    failureCount: null,
    truncated: false,
    logs: null,
    logsIntegrity: "none",
    logWriteErrors: [],
    error: fields.error ?? null,
    ...fields.extra,
  }
}

function capFailures(failures) {
  const truncated = failures.length > MAX_FAILURES
  const capped = failures.slice(0, MAX_FAILURES).map((failure) => {
    const entry = { ...failure }
    if (typeof entry.summary === "string" && entry.summary.length > FAILURE_SUMMARY_LIMIT) {
      entry.summary = `${entry.summary.slice(0, FAILURE_SUMMARY_LIMIT)}…`
    }
    return entry
  })
  return { capped, truncated }
}

function parseWith(raw, parser) {
  if (parser === "pytest") return parsePytestResult(raw)
  return parseProcessResult(raw)
}

/**
 * Write the per-run execution record after the child has finished.
 *
 * The record is diagnostics: the real argv, cwd, config path, timing and
 * status, so a result can always be explained from disk. A write failure is
 * surfaced as a warning, never as a fabricated status.
 */
function writeExecutionRecord(recordPath, record) {
  try {
    fs.writeFileSync(recordPath, `${JSON.stringify(record, null, 2)}\n`, "utf8")
    return null
  } catch (err) {
    return `execution record could not be written to ${recordPath}: ${err?.message ?? err}`
  }
}

/**
 * Run one configured check recipe and return the full structured result.
 *
 * @param {object} options
 * @param {string} options.recipe Configured recipe name (required).
 * @param {string[]|undefined} [options.targets] Optional literal targets;
 *   requires `allowTargets` on the recipe.
 * @param {string|undefined} [options.filter] Optional filter value; requires
 *   `filterFlag` on the recipe.
 * @param {string|undefined} [options.configFile] Explicit config path
 *   (absolute, or resolved against the session directory). Default:
 *   `<repo-root>/.opencode/check-recipes.json` discovered with a read-only
 *   Git probe, falling back to the session directory for non-Git workspaces.
 * @param {{directory?: string, sessionID?: string, abort?: AbortSignal}} [options.context]
 *   OpenCode tool context (or a test double): `directory` is the session
 *   directory used to resolve relative paths, `sessionID` scopes the log
 *   folder, `abort` cancels the run.
 * @param {string} [options.logRoot] Explicit logs base directory (tests).
 * @param {Function} [options.logStreamFactory] Injectable `(path, opts) =>
 *   Writable` factory for deterministic mid-run log-write-failure tests;
 *   defaults to `fs.createWriteStream` (never exposed on the OpenCode tool).
 * @returns {Promise<object>} Result per the documented shape: recipe, cwd,
 *   argv, outcome, exitCode, signal, timedOut, cancelled, durationMs, counts,
 *   failures, failureCount, truncated, logs, error (plus additive diagnostic
 *   fields).
 */
export async function runCheck(options) {
  const { recipe: recipeName, targets, filter, configFile, context, logRoot, logStreamFactory } = options
  const directory = typeof context?.directory === "string" && context.directory !== "" ? context.directory : process.cwd()

  if (typeof recipeName !== "string" || recipeName.trim() === "") {
    return operationalResult({
      error: { code: "input_invalid", message: "recipe is required: the name of a recipe configured in the check-recipes registry" },
      extra: { configPath: null, availableRecipes: null, warnings: [] },
    })
  }

  // Repository root via a read-only Git probe; non-Git workspaces fall back
  // to the session directory (no searching beyond it, no guessed roots).
  const repoRoot = await findRepositoryRoot(directory)
  const projectRoot = repoRoot ?? directory
  const configPath = configFile ? path.resolve(directory, configFile) : defaultConfigPath(projectRoot)

  const loaded = loadConfigFile(configPath)
  if (!loaded.ok) {
    return operationalResult({
      error: loaded.error,
      extra: { configPath, projectRoot, availableRecipes: null, warnings: [] },
    })
  }

  const recipes = loaded.config.recipes ?? {}
  const recipe = recipes[recipeName]
  if (recipe === undefined) {
    const available = Object.keys(recipes).sort()
    return operationalResult({
      recipe: recipeName,
      error: {
        code: "unknown_recipe",
        message: `recipe ${JSON.stringify(recipeName)} is not configured in ${configPath}; nothing was guessed or run`,
      },
      extra: {
        configPath,
        projectRoot,
        availableRecipes: available.length > 50 ? [...available.slice(0, 50), `… ${available.length - 50} more`] : available,
        warnings: [],
      },
    })
  }

  const invocation = buildInvocation({ name: recipeName, recipe }, { targets, filter })
  if (!invocation.ok) {
    return operationalResult({
      recipe: recipeName,
      error: invocation.error,
      extra: { configPath, projectRoot, availableRecipes: Object.keys(recipes).sort(), warnings: [] },
    })
  }

  const cwd = path.resolve(projectRoot, recipe.cwd ?? ".")
  const timeoutMs = typeof recipe.timeoutMs === "number" ? recipe.timeoutMs : DEFAULT_TIMEOUT_MS
  const parser = typeof recipe.parser === "string" ? recipe.parser : "process"

  // Preflight before creating any run directory: a bad executable/cwd must
  // not leave empty artifacts behind, and Node's ENOENT ambiguity is resolved
  // into a precise error code here.
  const preflight = preflightExecutable(recipe.executable, cwd)
  if (preflight) {
    return operationalResult({
      recipe: recipeName,
      cwd,
      argv: null,
      error: preflight,
      extra: {
        configPath,
        projectRoot,
        availableRecipes: Object.keys(recipes).sort(),
        warnings: ["the recipe did not execute: the executable/cwd failed preflight"],
      },
    })
  }

  const scope = logRoot ?? path.join(projectRoot, ".agents", sanitizeName(context?.sessionID ?? "", `runs-${utcStamp(new Date())}`), "check")
  let runDir
  try {
    runDir = createRunDir(scope, recipeName)
  } catch (err) {
    return operationalResult({
      recipe: recipeName,
      cwd,
      argv: null,
      error: { code: "log_setup_failed", message: `could not create the run directory: ${err?.message ?? err}` },
      extra: { configPath, projectRoot, availableRecipes: Object.keys(recipes).sort(), warnings: [] },
    })
  }

  const raw = await runChild({
    executable: recipe.executable,
    argv: invocation.argv,
    cwd,
    logDir: runDir,
    timeoutMs,
    signal: context?.abort,
    logStreamFactory,
  })

  const parsed = parseWith(raw, parser)
  const failuresCapped = capFailures(parsed.failures ?? [])
  const truncated = (parsed.truncated ?? false) || failuresCapped.truncated || (parsed.failures?.length ?? 0) > MAX_FAILURES

  // Log-integrity policy (documented choice from review): when a log write
  // fails mid-run, the child is ALLOWED TO FINISH (its real exit status is the
  // tool's core product — killing a healthy child over OUR disk problem would
  // destroy that evidence), the partial logs are preserved on disk and never
  // unlinked, but the run can no longer be fully audited from disk. A green
  // verdict therefore becomes `unknown` — never a false "passed" over
  // incomplete evidence. A real check failure stays `failed` (the exit status
  // is honest and conservative), and `no_tests` keeps its parsed evidence.
  const logWriteErrors = raw.logWriteErrors ?? []
  const logDegraded = Array.isArray(logWriteErrors) && logWriteErrors.length > 0
  let outcome = parsed.outcome
  if (logDegraded && outcome === "passed") {
    outcome = "unknown"
  }

  const recordPath = path.join(runDir, EXECUTION_RECORD_NAME)
  const error = raw.spawnError
    ? { code: raw.spawnError.code, message: raw.spawnError.message }
    : raw.timedOut
      ? { code: "timeout", message: `recipe ${JSON.stringify(recipeName)} exceeded its ${timeoutMs} ms timeout and was terminated (sequence: ${raw.killSequence.join(" → ") || "none"})` }
      : raw.cancelled
        ? { code: "cancelled", message: `the run was cancelled before the child finished (sequence: ${raw.killSequence.join(" → ") || "none"})` }
        : logDegraded
          ? {
              code: "log_write_failed",
              message: `a log write failed mid-run (${logWriteErrors.map((e) => `${e.stream}: ${e.message}`).join("; ")}); the child was allowed to finish and its exit status is honest, but the log files are only a PARTIAL record — re-run before relying on them as complete evidence`,
            }
          : null

  const record = {
    schemaVersion: 1,
    runId: path.basename(runDir),
    recipe: recipeName,
    configPath,
    projectRoot,
    executable: recipe.executable,
    argv: invocation.argv,
    cwd,
    parser,
    startedAt: raw.startedAt,
    endedAt: raw.endedAt,
    durationMs: raw.durationMs,
    exitCode: raw.exitCode,
    signal: raw.signal,
    timedOut: raw.timedOut,
    cancelled: raw.cancelled,
    killSequence: raw.killSequence,
    heldStreams: raw.heldStreams,
    stdoutBytes: raw.stdoutBytes,
    stderrBytes: raw.stderrBytes,
    stdoutLog: raw.stdoutPath,
    stderrLog: raw.stderrPath,
    outcome,
    counts: parsed.counts ?? null,
    failureCount: parsed.failureCount ?? null,
    truncated,
    logsIntegrity: raw.logsIntegrity ?? "complete",
    logWriteErrors,
    error,
    warnings: [...(raw.warnings ?? []), ...(parsed.notes ?? [])],
  }
  const recordError = writeExecutionRecord(recordPath, record)

  const warnings = [...(raw.warnings ?? []), ...(parsed.notes ?? [])]
  if (recordError) warnings.push(recordError)

  return {
    recipe: recipeName,
    cwd,
    argv: invocation.argv,
    outcome,
    exitCode: raw.exitCode,
    signal: raw.signal,
    timedOut: raw.timedOut,
    cancelled: raw.cancelled,
    durationMs: raw.durationMs,
    counts: parsed.counts ?? null,
    failures: failuresCapped.capped,
    failureCount: parsed.failureCount ?? null,
    truncated,
    logs: {
      stdout: raw.stdoutPath,
      stderr: raw.stderrPath,
      executionRecord: recordPath,
    },
    stdoutBytes: raw.stdoutBytes,
    stderrBytes: raw.stderrBytes,
    heldStreams: raw.heldStreams,
    killSequence: raw.killSequence,
    logsIntegrity: raw.logsIntegrity ?? "complete",
    logWriteErrors,
    runId: record.runId,
    configPath,
    projectRoot,
    executable: recipe.executable,
    parser,
    error,
    warnings,
    stdoutTail: raw.stdoutTail,
    stderrTail: raw.stderrTail,
  }
}
