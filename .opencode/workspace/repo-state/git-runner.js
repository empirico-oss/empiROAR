import { spawn } from "node:child_process"

// Internal argv-array Git runner for the repo_state snapshot. It is deliberately NOT a
// generic public Git API (the assignment brief says none is needed): it only exists so
// src/tools/repo_state.js and the tests can drive the fixed set of read-only probes.
//
// Design points that matter for the read-only contract:
// - Every invocation is an argv array with an explicit cwd; there is no shell, no
//   interpolation and no pipeline anywhere.
// - The environment forces GIT_OPTIONAL_LOCKS=0 so `git status` cannot take the optional
//   index lock and refresh/write .git/index, GIT_TERMINAL_PROMPT=0 so nothing can ever sit
//   on a credential prompt, and LC_ALL=C so the stderr text we match ("not a git
//   repository") is locale-independent.
// - Output is captured as raw Buffers and decoded once at the end, capped at
//   MAX_OUTPUT_BYTES so a pathological repository cannot exhaust memory; a capped stream is
//   reported as a failure (code "output-limit") instead of being parsed as truth.

export const DEFAULT_GIT_TIMEOUT_MS = 15000
export const MAX_OUTPUT_BYTES = 10 * 1024 * 1024

const SIGKILL_GRACE_MS = 5000

/**
 * Build the environment for every Git subprocess.
 *
 * @param {NodeJS.ProcessEnv} [env] base environment (usually process.env); tests pass an
 *   isolated copy that may also set GIT_CONFIG_GLOBAL/GIT_CONFIG_SYSTEM.
 * @returns {NodeJS.ProcessEnv} env with read-only/noninteractive Git overrides applied.
 */
export function gitEnv(env = process.env) {
  return {
    ...env,
    GIT_OPTIONAL_LOCKS: "0",
    GIT_TERMINAL_PROMPT: "0",
    LC_ALL: "C",
  }
}

/**
 * Run one Git command and never throw: all failures are returned in the result so the
 * snapshot can record them as structured errors.
 *
 * @param {object} opts
 * @param {string} [opts.gitPath="git"] executable to run (tests point this at fake scripts)
 * @param {string[]} opts.args argv tail after the executable, e.g. ["status", "--porcelain=v2"]
 * @param {string} opts.cwd explicit working directory for the subprocess
 * @param {number} [opts.timeoutMs=15000] timeout; on expiry the child gets SIGTERM, then
 *   SIGKILL after a grace period
 * @param {NodeJS.ProcessEnv} [opts.env=process.env] base environment passed through gitEnv()
 * @param {number} [opts.maxOutputBytes=MAX_OUTPUT_BYTES] combined stdout+stderr cap
 * @returns {Promise<{ok: boolean, exitCode: number|null, signal: string|null, stdout: string,
 *   stderr: string, timedOut: boolean, truncated: boolean, spawnError: string|null}>}
 */
export async function runGit({
  gitPath = "git",
  args,
  cwd,
  timeoutMs = DEFAULT_GIT_TIMEOUT_MS,
  env = process.env,
  maxOutputBytes = MAX_OUTPUT_BYTES,
}) {
  const argv = [gitPath, ...args]
  return await new Promise((resolve) => {
    let child
    try {
      child = spawn(argv[0], argv.slice(1), {
        cwd,
        env: gitEnv(env),
        stdio: ["ignore", "pipe", "pipe"],
      })
    } catch (err) {
      resolve({
        ok: false,
        exitCode: null,
        signal: null,
        stdout: "",
        stderr: "",
        timedOut: false,
        truncated: false,
        spawnError: String((err && err.message) || err),
      })
      return
    }
    const outChunks = []
    const errChunks = []
    let outBytes = 0
    let errBytes = 0
    let truncated = false
    let timedOut = false
    let settled = false
    child.stdout.on("data", (chunk) => {
      if (outBytes + chunk.length > maxOutputBytes) {
        truncated = true
        child.stdout.destroy()
        return
      }
      outBytes += chunk.length
      outChunks.push(chunk)
    })
    child.stderr.on("data", (chunk) => {
      if (errBytes + chunk.length > maxOutputBytes) {
        truncated = true
        child.stderr.destroy()
        return
      }
      errBytes += chunk.length
      errChunks.push(chunk)
    })
    let killTimer = null
    const timer = setTimeout(() => {
      timedOut = true
      try {
        child.kill("SIGTERM")
      } catch {}
      // Escalate in case a wedged child ignores SIGTERM so the promise can never hang.
      killTimer = setTimeout(() => {
        try {
          child.kill("SIGKILL")
        } catch {}
      }, SIGKILL_GRACE_MS)
    }, timeoutMs)
    const decode = (chunks) => Buffer.concat(chunks).toString("utf8")
    const finish = (exitCode, signal) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      if (killTimer) clearTimeout(killTimer)
      resolve({
        ok: exitCode === 0 && !timedOut && !truncated,
        exitCode,
        signal: signal ?? null,
        stdout: decode(outChunks),
        stderr: decode(errChunks),
        timedOut,
        truncated,
        spawnError: null,
      })
    }
    child.on("error", (err) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      if (killTimer) clearTimeout(killTimer)
      resolve({
        ok: false,
        exitCode: null,
        signal: null,
        stdout: decode(outChunks),
        stderr: decode(errChunks),
        timedOut: false,
        truncated: false,
        spawnError: String((err && err.message) || err),
      })
    })
    child.on("close", (code, signal) => finish(code, signal))
  })
}
