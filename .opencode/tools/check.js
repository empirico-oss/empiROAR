import { tool } from "@opencode-ai/plugin"
import { runProjectCheck } from "../workspace/check/project-check.js"
import { renderCheckOutput, renderCheckTitle } from "../workspace/check/render.js"

/**
 * OpenCode tool: repository-configured check runner.
 *
 * Thin on purpose: every subprocess, parsing, validation and rendering
 * decision lives in `src/workspace/check/` so it is testable without the
 * OpenCode plugin stub (and so this file keeps ONLY a default export — every
 * named export in an installed tools file would become a phantom OpenCode
 * tool). The tool layer validates the argument shapes the local stub cannot,
 * runs the check, and returns the bounded, honest digest: the real child exit
 * status, parsed counts only where the configured parser verified them, the
 * log-integrity state, and absolute log paths instead of dumped output.
 */

function argError(message) {
  return {
    title: "check: invalid arguments",
    output: `${message}\nNo recipe was executed.`,
    metadata: { recipe: null, outcome: "unknown", error: { code: "input_invalid", message } },
  }
}

const check = tool({
  description:
    "Runs one recipe from this repository's own check registry (.opencode/check-recipes.json) — tests, typecheck, lint or build exactly as the repo actually runs them — and reports the REAL child exit code/signal, parsed test counts only where a verified parser supports them, and bounded diagnostics. Full stdout/stderr go to unique files in the resolved external repository scratch root under sessions/opencode/<safe-session>/check/; an unavailable root returns an explicit error, never a worktree .agents fallback. Nothing is piped through tail/head, no commands are guessed, and no registry is created or activated automatically. Recipes that accept targets/filter must opt in via allowTargets/filterFlag; values are forwarded as literal arguments, never shell-interpreted.",
  args: {
    recipe: tool.schema
      .string()
      .describe(
        'Configured recipe name from .opencode/check-recipes.json (e.g. "tests" or "typecheck" — only names the registry actually defines)',
      ),
    targets: tool.schema
      .array(tool.schema.string())
      .optional()
      .describe(
        "Optional literal target arguments forwarded verbatim as separate argv elements; rejected unless the recipe declares allowTargets, and values starting with '-' are rejected (encode such flags in the recipe itself)",
      ),
    filter: tool.schema
      .string()
      .optional()
      .describe(
        "Optional filter value forwarded as <filterFlag> <value>; rejected unless the recipe declares filterFlag (e.g. pytest -k)",
      ),
    configFile: tool.schema
      .string()
      .optional()
      .describe(
        "Explicit registry path (absolute, or relative to the session directory); default: <repo-root>/.opencode/check-recipes.json found via a read-only Git probe",
      ),
  },
  async execute(args, context) {
    if (typeof args?.recipe !== "string" || args.recipe.trim() === "") {
      return argError("recipe is required: the name of a recipe configured in this repository's check-recipes registry")
    }
    if (args.targets !== undefined && args.targets !== null) {
      if (!Array.isArray(args.targets)) {
        return argError(`targets must be an array of strings, got ${typeof args.targets}`)
      }
      for (const target of args.targets) {
        if (typeof target !== "string") {
          return argError(`every target must be a string, got ${typeof target}`)
        }
      }
    }
    if (args.filter !== undefined && args.filter !== null && typeof args.filter !== "string") {
      return argError(`filter must be a string, got ${typeof args.filter}`)
    }
    if (args.configFile !== undefined && args.configFile !== null && typeof args.configFile !== "string") {
      return argError(`configFile must be a string path, got ${typeof args.configFile}`)
    }

    const result = await runProjectCheck({
      recipe: args.recipe,
      targets: args.targets,
      filter: args.filter,
      configFile: args.configFile,
      context,
    })

    // metadata carries the same machine-readable facts as the output digest
    // (never the full logs — those live only in the log files), minus the
    // in-memory tails to keep the conversation payload bounded.
    const { stdoutTail, stderrTail, ...metadata } = result
    void stdoutTail
    void stderrTail
    return {
      title: renderCheckTitle(result),
      output: renderCheckOutput(result),
      metadata,
    }
  },
})

export default check
