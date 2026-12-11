import fs from "node:fs"
import path from "node:path"
import { randomBytes } from "node:crypto"
import { runCheck } from "./index.js"

/**
 * Resolve this repository's external logs without changing the generic runner's legacy default.
 * The root must already exist: creating an unapproved replacement would hide a policy error.
 * An explicitly empty EMPIROAR override is invalid, not unset; fail closed rather than use XDG/HOME.
 *
 * @param {object} options Resolution inputs, separate from process state for migration tests.
 * @param {object} [options.env] Environment containing an absolute EMPIROAR override, XDG or HOME.
 * @param {string} [options.sessionID] Untrusted session identifier, sanitized to one path segment.
 * @returns {object} An explicit logRoot or a structured scratch error; never a fallback path.
 */
export function resolveCheckLogRoot({ env = process.env, sessionID } = {}) {
  const override = env.EMPIROAR_AGENT_STATE_DIR
  const state = env.XDG_STATE_HOME || (env.HOME && path.join(env.HOME, ".local/state"))
  const selected = override !== undefined ? override : state
  if (typeof selected !== "string" || !path.isAbsolute(selected)) {
    return { ok: false, error: { code: "scratch_root_invalid", message: "Scratch requires an absolute EMPIROAR_AGENT_STATE_DIR or XDG/HOME state path. Ask the user; no recipe executed and no .agents fallback." } }
  }
  const root = override !== undefined ? path.resolve(selected) : path.join(selected, "agent-workspaces/empiroar")
  try {
    if (!fs.statSync(root).isDirectory()) throw new Error("scratch root is not a directory")
    fs.accessSync(root, fs.constants.W_OK | fs.constants.X_OK)
    const canonicalRoot = fs.realpathSync(root)
    const safe = String(sessionID ?? "").replace(/[^A-Za-z0-9._-]/g, "-").replace(/^[-.]+/, "").slice(0, 48)
    const session = safe || `runs-${Date.now()}-${randomBytes(3).toString("hex")}`
    const logRoot = path.join(root, "sessions/opencode", session, "check")
    // Existing symlinks must not redirect logs out of the approved root. This is a
    // preflight accident guard, not protection against concurrent hostile filesystem changes.
    let ancestor = logRoot
    while (true) {
      try {
        fs.lstatSync(ancestor)
        break
      } catch (error) {
        if (error.code !== "ENOENT") throw error
        ancestor = path.dirname(ancestor)
      }
    }
    const relative = path.relative(canonicalRoot, fs.realpathSync(ancestor))
    if (relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
      throw new Error("existing session path escapes scratch root")
    }
    return { ok: true, logRoot }
  } catch (error) {
    return { ok: false, error: { code: "scratch_root_unavailable", message: `Scratch root ${root} is unavailable: ${error.message}. Ask the user; no recipe executed and no .agents fallback.` } }
  }
}

/**
 * Run a configured recipe only after resolving approved external scratch.
 *
 * @param {object} options Generic runCheck options, including recipe and OpenCode context.
 * @param {object} [env] Environment for scratch policy; defaults to the actual tool process.
 * @returns {Promise<object>} Real runner result or a compatible operational scratch error.
 */
export async function runProjectCheck(options, env = process.env) {
  const resolved = resolveCheckLogRoot({ env, sessionID: options.context?.sessionID })
  if (!resolved.ok) {
    return {
      recipe: options.recipe ?? null, outcome: "unknown", exitCode: null, signal: null,
      cwd: null, argv: null, projectRoot: null, configPath: null, availableRecipes: null,
      timedOut: false, cancelled: false, durationMs: 0, counts: null, failures: [],
      failureCount: null, truncated: false, logs: null, logsIntegrity: "none",
      logWriteErrors: [], warnings: [], error: resolved.error,
    }
  }
  return runCheck({ ...options, logRoot: resolved.logRoot })
}
