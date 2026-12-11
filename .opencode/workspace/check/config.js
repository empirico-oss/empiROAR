import { spawn } from "node:child_process"
import fs from "node:fs"
import path from "node:path"

/**
 * Versioned recipe registry for the check runner.
 *
 * The registry is a JSON file the repository owns explicitly (by default
 * `<repo-root>/.opencode/check-recipes.json`). Nothing here ever invents a
 * command, creates the file, or falls back to a guessed runner: a missing or
 * invalid registry is a structured operational failure, not something to
 * repair silently. Keeping the format versioned (`version: 1`) lets future
 * revisions evolve without misreading old files.
 */

export const CONFIG_VERSION = 1
export const CONFIG_FILENAME = "check-recipes.json"
export const SUPPORTED_PARSERS = ["process", "pytest"]

/** Default per-recipe timeout when the recipe does not declare one. */
export const DEFAULT_TIMEOUT_MS = 600000
/** Hard ceiling for a recipe timeout: bounds every run even with a bad config. */
export const MAX_TIMEOUT_MS = 3600000
/** Timeout for the read-only `git rev-parse` repository-root probe. */
export const ROOT_PROBE_TIMEOUT_MS = 5000

const RECIPE_FIELDS = {
  executable: "non-empty string (absolute path or PATH-resolved command name)",
  args: "array of literal string arguments",
  cwd: "optional string; resolved against the config's project root (default \".\")",
  timeoutMs: "optional integer 1..3600000 milliseconds",
  parser: `optional one of ${SUPPORTED_PARSERS.map((p) => JSON.stringify(p)).join(", ")} (default "process")`,
  allowTargets: "optional boolean; recipe must opt in before targets are forwarded",
  filterFlag: "optional non-empty string; the flag a filter value is appended to",
}

/**
 * Default registry location for a project root.
 *
 * @param {string} root Absolute project/repository root directory.
 * @returns {string} Absolute default config path under `.opencode/`.
 */
export function defaultConfigPath(root) {
  return path.join(root, ".opencode", CONFIG_FILENAME)
}

/**
 * Discover the repository root above `directory` with a read-only Git probe.
 *
 * `git rev-parse --show-toplevel` is spawned with an argv array (never a
 * shell); a non-Git workspace simply resolves to `null` and callers fall back
 * to the session directory. This probe never writes anything.
 *
 * @param {string} directory Session directory (usually `context.directory`).
 * @param {{spawnFn?: Function}} [opts] Test seam for the spawn implementation.
 * @returns {Promise<string|null>} Absolute repository root, or null when not a
 *   Git workspace or Git is unavailable.
 */
export async function findRepositoryRoot(directory, opts = {}) {
  const spawnFn = opts.spawnFn ?? spawn
  return await new Promise((resolve) => {
    let child
    try {
      child = spawnFn("git", ["rev-parse", "--show-toplevel"], {
        cwd: directory,
        stdio: ["ignore", "pipe", "pipe"],
        shell: false,
      })
    } catch {
      resolve(null)
      return
    }
    let out = ""
    let settled = false
    const done = (value) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve(value)
    }
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL")
      } catch {}
      done(null)
    }, ROOT_PROBE_TIMEOUT_MS)
    child.stdout?.on("data", (chunk) => {
      out += String(chunk)
      if (out.length > 4096) out = out.slice(0, 4096)
    })
    child.on("error", () => done(null))
    child.on("close", (code) => {
      const trimmed = out.trim()
      done(code === 0 && trimmed.startsWith("/") ? trimmed : null)
    })
  })
}

function isPlainObject(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function recipeError(errors, p, code, message) {
  errors.push({ path: p, code, message })
}

/**
 * Keys starting with `_` are annotations (JSON has no comment syntax) and are
 * deliberately ignored; every other unknown key is rejected so a typo like
 * `timeout_ms` can never silently disable a recipe's timeout.
 */
function isAnnotationKey(key) {
  return typeof key === "string" && key.startsWith("_")
}

function validateRecipe(name, recipe, errors) {
  const base = `$.recipes.${JSON.stringify(name)}`
  if (!isPlainObject(recipe)) {
    recipeError(errors, base, "not_object", "recipe must be a JSON object")
    return
  }
  for (const key of Object.keys(recipe)) {
    if (isAnnotationKey(key)) continue
    if (!(key in RECIPE_FIELDS)) {
      recipeError(
        errors,
        `${base}.${JSON.stringify(key)}`,
        "unknown_recipe_field",
        `unknown recipe field; allowed fields: ${Object.keys(RECIPE_FIELDS).join(", ")}`,
      )
    }
  }
  if (typeof recipe.executable !== "string" || recipe.executable.trim() === "") {
    recipeError(errors, `${base}.executable`, "invalid_executable", "executable must be a non-empty string")
  }
  if (!Array.isArray(recipe.args)) {
    recipeError(errors, `${base}.args`, "invalid_args", "args must be an array of strings")
  } else {
    recipe.args.forEach((arg, index) => {
      if (typeof arg !== "string") {
        recipeError(errors, `${base}.args[${index}]`, "invalid_arg", "every arg must be a literal string")
      }
    })
  }
  if (recipe.cwd !== undefined && typeof recipe.cwd !== "string") {
    recipeError(errors, `${base}.cwd`, "invalid_cwd", "cwd must be a string resolved against the config's project root")
  }
  if (recipe.timeoutMs !== undefined) {
    const t = recipe.timeoutMs
    if (typeof t !== "number" || !Number.isInteger(t) || t <= 0) {
      recipeError(errors, `${base}.timeoutMs`, "invalid_timeoutMs", "timeoutMs must be a positive integer of milliseconds")
    } else if (t > MAX_TIMEOUT_MS) {
      recipeError(
        errors,
        `${base}.timeoutMs`,
        "invalid_timeoutMs",
        `timeoutMs must not exceed ${MAX_TIMEOUT_MS} ms (hard ceiling so a bad config cannot create an unbounded run)`,
      )
    }
  }
  if (recipe.parser !== undefined) {
    if (typeof recipe.parser !== "string" || !SUPPORTED_PARSERS.includes(recipe.parser)) {
      recipeError(
        errors,
        `${base}.parser`,
        "unsupported_parser",
        `parser must be one of ${SUPPORTED_PARSERS.map((p) => JSON.stringify(p)).join(", ")} — unverified formats are deliberately not guessed`,
      )
    }
  }
  if (recipe.allowTargets !== undefined && typeof recipe.allowTargets !== "boolean") {
    recipeError(errors, `${base}.allowTargets`, "invalid_allowTargets", "allowTargets must be a boolean")
  }
  if (recipe.filterFlag !== undefined) {
    if (typeof recipe.filterFlag !== "string" || recipe.filterFlag.trim() === "") {
      recipeError(errors, `${base}.filterFlag`, "invalid_filterFlag", "filterFlag must be a non-empty string flag")
    }
  }
}

/**
 * Validate a parsed check-recipes registry document.
 *
 * Strict by design: unknown fields are rejected rather than ignored, so a
 * typo such as `timeout_ms` can never silently disable a recipe's timeout.
 *
 * @param {unknown} raw Parsed JSON value from the registry file.
 * @param {string} sourcePath Config file path (used in error messages).
 * @returns {{ok: boolean, config: object|null, errors: Array<{path: string, code: string, message: string}>}}
 *   Validation outcome; `errors` is empty iff `ok` is true.
 */
export function validateConfig(raw, sourcePath) {
  const errors = []
  if (!isPlainObject(raw)) {
    recipeError(errors, "$", "not_object", `${sourcePath}: the registry must be a JSON object`)
    return { ok: false, config: null, errors }
  }
  for (const key of Object.keys(raw)) {
    if (key === "version" || key === "recipes" || isAnnotationKey(key)) continue
    recipeError(
      errors,
      `$.${JSON.stringify(key)}`,
      "unknown_config_field",
      `${sourcePath}: unknown top-level field; expected exactly "version" and "recipes" (keys starting with "_" are ignored annotations)`,
    )
  }
  if (raw.version === undefined) {
    recipeError(errors, "$.version", "missing_version", `${sourcePath}: "version" is required`)
  } else if (raw.version !== CONFIG_VERSION) {
    recipeError(
      errors,
      "$.version",
      "unsupported_version",
      `${sourcePath}: registry version must be exactly ${CONFIG_VERSION}, got ${JSON.stringify(raw.version)}`,
    )
  }
  if (!isPlainObject(raw.recipes)) {
    recipeError(
      errors,
      "$.recipes",
      "invalid_recipes",
      `${sourcePath}: "recipes" must be an object keyed by recipe name`,
    )
    return { ok: false, config: null, errors }
  }
  for (const [name, recipe] of Object.entries(raw.recipes)) {
    if (typeof name !== "string" || name.trim() === "") {
      recipeError(errors, "$.recipes", "invalid_recipe_name", "recipe names must be non-empty strings")
      continue
    }
    validateRecipe(name, recipe, errors)
  }
  if (errors.length > 0) return { ok: false, config: null, errors }
  return { ok: true, config: raw, errors: [] }
}

/**
 * Read and validate a registry file from disk.
 *
 * @param {string} configPath Absolute path to the registry JSON.
 * @returns {{ok: boolean, config: object|null, error: {code: string, message: string, details?: Array} | null}}
 *   `ok` false carries a structured error: configuration_missing,
 *   configuration_invalid (with per-field details), or configuration_unreadable.
 */
export function loadConfigFile(configPath) {
  let text
  try {
    text = fs.readFileSync(configPath, "utf8")
  } catch (err) {
    if (err && (err.code === "ENOENT" || err.code === "ENOTDIR")) {
      return {
        ok: false,
        config: null,
        error: {
          code: "configuration_missing",
          message: `no check-recipe registry at ${configPath}: create it there (see the bundle's docs/check.md) — no commands are guessed or created automatically`,
        },
      }
    }
    return {
      ok: false,
      config: null,
      error: {
        code: "configuration_unreadable",
        message: `could not read ${configPath}: ${err?.message ?? err}`,
      },
    }
  }
  let raw
  try {
    raw = JSON.parse(text)
  } catch (err) {
    return {
      ok: false,
      config: null,
      error: {
        code: "configuration_invalid",
        message: `${configPath} is not valid JSON: ${err?.message ?? err}`,
      },
    }
  }
  const validated = validateConfig(raw, configPath)
  if (!validated.ok) {
    // Field paths go into the message (bounded) so a caller reading only the
    // tool output still sees exactly which fields are wrong; the full details
    // stay on `details` for machine consumption.
    const shown = validated.errors.slice(0, 5).map((e) => `${e.path} (${e.code})`)
    const more = validated.errors.length > 5 ? `; +${validated.errors.length - 5} more` : ""
    return {
      ok: false,
      config: null,
      error: {
        code: "configuration_invalid",
        message: `${configPath} failed registry validation: ${shown.join("; ")}${more}`,
        details: validated.errors,
      },
    }
  }
  return { ok: true, config: validated.config, error: null }
}

/**
 * Validate caller inputs against a recipe and build the literal child argv.
 *
 * Forwarding rules (all input errors, never silently ignored):
 * - `targets` requires the recipe to declare `"allowTargets": true`.
 * - a target or filter starting with `-` is rejected: passing it could make
 *   the child read it as a brand-new CLI option, so a recipe that genuinely
 *   needs such a value must encode it in `args` or wrap it in a script.
 * - `filter` requires the recipe to declare `filterFlag`.
 *
 * argv order is defined as: `executable, ...recipe.args, [filterFlag, filter],
 * ...targets` — every element is a literal argument, never shell-interpreted.
 *
 * @param {{name: string, recipe: object}} registryEntry Recipe name + config.
 * @param {{targets?: unknown, filter?: unknown}} inputs Caller-provided inputs.
 * @returns {{ok: boolean, argv?: string[], error?: {code: string, message: string}, notes?: string[]}}
 */
export function buildInvocation(registryEntry, inputs) {
  const { name, recipe } = registryEntry
  const notes = []
  let targets = inputs.targets
  if (targets === undefined || targets === null) targets = []
  if (!Array.isArray(targets)) {
    return { ok: false, error: { code: "input_invalid", message: `targets must be an array of strings, got ${typeof targets}` } }
  }
  for (let i = 0; i < targets.length; i++) {
    const target = targets[i]
    if (typeof target !== "string") {
      return {
        ok: false,
        error: { code: "input_invalid", message: `targets[${i}] must be a string, got ${typeof target}` },
      }
    }
    if (target === "") {
      return {
        ok: false,
        error: { code: "input_invalid", message: `targets[${i}] is an empty string: pass a meaningful target or omit targets` },
      }
    }
    if (target.startsWith("-")) {
      return {
        ok: false,
        error: {
          code: "leading_dash_target",
          message: `targets[${i}] starts with "-": forwarding it could let the child read it as a new CLI option instead of a literal target; encode such values in the recipe's args or wrap them in a script`,
        },
      }
    }
  }
  let filter = inputs.filter
  if (filter !== undefined && filter !== null && filter === "") filter = undefined
  if (filter !== undefined && filter !== null && typeof filter !== "string") {
    return { ok: false, error: { code: "input_invalid", message: `filter must be a string, got ${typeof filter}` } }
  }
  if (targets.length > 0 && recipe.allowTargets !== true) {
    return {
      ok: false,
      error: {
        code: "targets_not_allowed",
        message: `recipe ${JSON.stringify(name)} does not declare "allowTargets": true, so targets are not forwarded; enable allowTargets in the registry or re-invoke without targets`,
      },
    }
  }
  if (filter !== undefined && filter !== null) {
    if (typeof recipe.filterFlag !== "string" || recipe.filterFlag === "") {
      return {
        ok: false,
        error: {
          code: "filter_not_allowed",
          message: `recipe ${JSON.stringify(name)} does not declare a filterFlag, so a filter is not forwarded; add "filterFlag" to the registry or re-invoke without filter`,
        },
      }
    }
    if (filter.startsWith("-")) {
      return {
        ok: false,
        error: {
          code: "leading_dash_filter",
          message: `filter starts with "-": forwarding it could let the child read it as a new CLI option instead of a literal filter value`,
        },
      }
    }
  }
  const argv = [recipe.executable, ...(Array.isArray(recipe.args) ? recipe.args : [])]
  if (filter !== undefined && filter !== null) argv.push(recipe.filterFlag, filter)
  for (const target of targets) argv.push(target)
  return { ok: true, argv, notes }
}
