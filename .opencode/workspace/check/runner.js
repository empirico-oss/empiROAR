import { spawn } from "node:child_process"
import fs from "node:fs"
import path from "node:path"

/**
 * Subprocess execution for the check runner.
 *
 * Design points (all deliberate, from the assignment brief):
 * - argv arrays and an explicit cwd with `shell` disabled: the exit status is
 *   the real child status, never a pipeline's last-command status, and
 *   argument values stay literal however many spaces/quotes/metacharacters
 *   they contain.
 * - stdout/stderr stream straight into per-run log files: conversation output
 *   stays bounded, full logs never get truncated for memory reasons, and no
 *   healthy child is killed merely for producing lots of output. Only a small
 *   tail is kept in memory for parsers (pytest prints its summary last).
 * - the child is spawned detached on POSIX so it leads its own process group;
 *   timeout/cancellation terminate the whole group (SIGTERM, then SIGKILL) so
 *   descendants cannot outlive the run. On Windows process groups are not
 *   available and only the direct child is signalled (documented platform
 *   limitation).
 * - completion is bounded even when a descendant keeps an inherited stream
 *   open: after the child exits, streams get a short grace period, then the
 *   holders are killed and the pipes are torn down.
 */

/** In-memory tail cap per stream (bytes); parsing and excerpts only need the end. */
export const TAIL_BYTES = 256 * 1024
/** Grace period after SIGTERM before escalating to SIGKILL. */
export const KILL_GRACE_MS = 2000
/** Grace period after the child exits before force-closing held streams. */
export const CLOSE_GRACE_MS = 5000
/** Upper bound for how long an open log file is given to flush at the end. */
export const STREAM_END_GRACE_MS = 2000

const SPAWN_ERROR_CODES = {
  ENOENT: "executable_missing",
  EACCES: "executable_not_accessible",
  EPERM: "executable_not_accessible",
  ENOTDIR: "invalid_executable",
  EISDIR: "invalid_executable",
  EINVAL: "invalid_executable",
}

function mapSpawnError(err) {
  const code =
    err?.code && Object.prototype.hasOwnProperty.call(SPAWN_ERROR_CODES, err.code)
      ? SPAWN_ERROR_CODES[err.code]
      : "spawn_failed"
  return { code, message: `${code}: ${err?.message ?? String(err)}` }
}

/**
 * Signal the child and, on POSIX, its whole process group.
 *
 * @param {import("node:child_process").ChildProcess} child Spawned child.
 * @param {string} sig Signal name, e.g. "SIGTERM" or "SIGKILL".
 * @returns {boolean} true when something was signalled.
 */
function killTree(child, sig) {
  if (!child || !child.pid) return false
  if (process.platform === "win32") {
    try {
      child.kill(sig)
      return true
    } catch {
      return false
    }
  }
  try {
    process.kill(-child.pid, sig)
    return true
  } catch {
    try {
      process.kill(child.pid, sig)
      return true
    } catch {
      return false
    }
  }
}

/**
 * Open both log write streams before the child is spawned.
 *
 * Opening first means an unwritable log location fails the run up front with a
 * structured error instead of producing a run whose logs silently captured
 * nothing. `createWriteStream` defers the actual open, so both streams are
 * awaited here before the caller proceeds.
 *
 * Setup and mid-run failures are deliberately different paths: the setup error
 * listeners are removed once BOTH streams have opened (a write error later in
 * the run is handled by runChild's mid-run handlers — partial logs preserved,
 * child allowed to finish), and unlink/destroy happens only for a failed
 * SETUP, never for a started run.
 *
 * @param {string} logDir Unique run directory.
 * @param {Function} [createLogStream] Injectable stream factory
 *   `(path, opts) => Writable` for deterministic log-failure tests; defaults
 *   to `fs.createWriteStream`.
 * @returns {Promise<{ok: true, stdoutStream: object, stderrStream: object, stdoutPath: string, stderrPath: string}
 *   | {ok: false, error: {code: string, message: string}}>}
 */
function openLogStreams(logDir, createLogStream = fs.createWriteStream) {
  const stdoutPath = path.join(logDir, "stdout.log")
  const stderrPath = path.join(logDir, "stderr.log")
  let stdoutStream
  let stderrStream
  try {
    stdoutStream = createLogStream(stdoutPath, { flags: "w" })
    stderrStream = createLogStream(stderrPath, { flags: "w" })
  } catch (err) {
    return { ok: false, error: { code: "log_setup_failed", message: `cannot open log streams in ${logDir}: ${err?.message ?? err}` } }
  }
  return new Promise((resolve) => {
    let pending = 2
    let setupFailed = null
    const waitForClose = (stream) =>
      new Promise((resolveClose) => {
        if (stream.destroyed || stream.closed) {
          resolveClose()
          return
        }
        // Bounded: a stream stuck mid-open cannot hang the setup failure path.
        const timer = setTimeout(resolveClose, 500)
        stream.once("error", () => {})
        stream.once("close", () => {
          clearTimeout(timer)
          resolveClose()
        })
        try {
          stream.destroy()
        } catch {
          clearTimeout(timer)
          resolveClose()
        }
      })
    const cleanupSetup = async () => {
      // SETUP-time cleanup only: a partially-opened pair must not leave stray
      // empty log files behind — a failed setup means "no run", not "a run
      // with holes". The close is AWAITED before unlinking: fs streams open
      // asynchronously, so destroying and immediately unlinking can race the
      // sibling's open into re-creating the file after the unlink (a flake
      // found under load). Once setup has settled, log files are NEVER
      // unlinked: a mid-run write failure preserves the partial logs (see
      // the mid-run handlers wired in runChild).
      await waitForClose(stdoutStream)
      await waitForClose(stderrStream)
      try {
        fs.unlinkSync(stdoutPath)
      } catch {}
      try {
        fs.unlinkSync(stderrPath)
      } catch {}
    }
    const settle = () => {
      if (setupFailed !== null) {
        void cleanupSetup().then(() => {
          resolve({ ok: false, error: { code: "log_setup_failed", message: `cannot open log files in ${logDir}: ${setupFailed}` } })
        })
        return
      }
      if (pending === 0) {
        // Setup complete: DETACH the setup error listeners. Keeping them
        // attached was a reviewed bug — a mid-run write error (ENOSPC) would
        // re-enter this closure, destroy BOTH streams and UNLINK the partial
        // logs while the run continued, surfacing nothing. A write error
        // after this point is a different failure mode: runChild wires its
        // own mid-run handlers that record it, keep the partial logs on disk
        // and let the child finish (its real exit status is the product).
        stdoutStream.removeListener("error", onSetupError)
        stderrStream.removeListener("error", onSetupError)
        resolve({ ok: true, stdoutStream, stderrStream, stdoutPath, stderrPath })
      }
    }
    const onOpen = () => {
      pending -= 1
      if (pending === 0) settle()
    }
    const onSetupError = (err) => {
      if (setupFailed === null) setupFailed = err?.message ?? String(err)
      settle()
    }
    stdoutStream.once("open", onOpen)
    stdoutStream.on("error", onSetupError)
    stderrStream.once("open", onOpen)
    stderrStream.on("error", onSetupError)
  })
}

function endStreamGracefully(stream) {
  return new Promise((resolve) => {
    if (!stream || stream.destroyed || stream.closed) {
      resolve(null)
      return
    }
    let done = false
    const finish = (err) => {
      if (done) return
      done = true
      clearTimeout(timer)
      resolve(err ? err.message ?? String(err) : null)
    }
    const timer = setTimeout(() => {
      try {
        stream.destroy()
      } catch {}
      finish("log stream did not flush within the grace period; it was destroyed")
    }, STREAM_END_GRACE_MS)
    stream.end(() => finish(null))
    stream.once("error", finish)
  })
}

/**
 * Run one child process to completion with full logging, timeout and
 * cancellation handling.
 *
 * @param {object} options
 * @param {string} options.executable Executable path or PATH-resolved name.
 * @param {string[]} options.argv Literal argument array; argv[0] is the
 *   executable (kept for diagnostics) and argv.slice(1) is what is spawned.
 * @param {string} options.cwd Absolute working directory for the child.
 * @param {string} options.logDir Unique directory for stdout.log/stderr.log.
 * @param {number} [options.timeoutMs=600000] Timeout in ms; SIGTERM, then SIGKILL.
 * @param {AbortSignal} [options.signal] Cancellation signal; same escalation.
 * @param {object} [options.env] Child environment (default process.env; the
 *   repository's recipe owns environment configuration, not this runner).
 * @param {number} [options.killGraceMs=2000] SIGTERM→SIGKILL escalation window.
 * @param {number} [options.closeGraceMs=5000] Post-exit stream-hold grace window.
 * @param {number} [options.tailBytes] Hard cap for the in-memory tail per
 *   stream (sliced to the last tailBytes characters, so coalesced pipe
 *   chunks cannot overshoot it).
 * @param {Function} [options.logStreamFactory] Injectable `(path, opts) =>
 *   Writable` factory for deterministic log-failure tests; defaults to
 *   `fs.createWriteStream`.
 * @returns {Promise<object>} Execution facts: exitCode, signal, timedOut,
 *   cancelled, spawnError, byte counts, bounded tails, log paths, timing,
 *   heldStreams (set whenever the promise settled without the child's stdio
 *   closing first — timeout/abort/stream-holder forced paths), killSequence,
 *   warnings, logWriteErrors and logsIntegrity ("complete" when every write
 *   succeeded, "degraded" after any mid-run write failure, "failed" when the
 *   logs could not even be opened). No output parsing happens here.
 */
export async function runChild(options) {
  const {
    executable,
    argv,
    cwd,
    logDir,
    timeoutMs = 600000,
    signal,
    env = process.env,
    killGraceMs = KILL_GRACE_MS,
    closeGraceMs = CLOSE_GRACE_MS,
    tailBytes = TAIL_BYTES,
    logStreamFactory,
  } = options

  const startedAt = new Date()

  const streams = await openLogStreams(logDir, logStreamFactory)
  if (!streams.ok) {
    return {
      exitCode: null,
      signal: null,
      timedOut: false,
      cancelled: false,
      spawnError: streams.error,
      stdoutBytes: 0,
      stderrBytes: 0,
      stdoutTail: "",
      stderrTail: "",
      stdoutPath: null,
      stderrPath: null,
      heldStreams: false,
      killSequence: [],
      warnings: [streams.error.message],
      logWriteErrors: [],
      logsIntegrity: "failed",
      startedAt: startedAt.toISOString(),
      endedAt: new Date().toISOString(),
      durationMs: 0,
    }
  }

  // MID-RUN log-write failures (ENOSPC, EIO, …): recorded and surfaced, never
  // silent and never destructive. The child is NOT killed for our logging
  // problem — its real exit status is the tool's core product — and the
  // partial log files stay on disk untouched (unlinking them was the reviewed
  // bug). The sibling stream keeps capturing whatever it still can, and the
  // in-memory tail continues to receive output even after the file stream is
  // dead, so parsing evidence is preserved.
  const logWriteErrors = []
  const wireMidRunLogError = (kind, stream) => {
    stream.on("error", (err) => {
      logWriteErrors.push({
        stream: kind,
        message: err?.message ?? String(err),
        at: new Date().toISOString(),
      })
    })
  }
  wireMidRunLogError("stdout", streams.stdoutStream)
  wireMidRunLogError("stderr", streams.stderrStream)

  let stdoutBytes = 0
  let stderrBytes = 0
  let stdoutTailStr = ""
  let stderrTailStr = ""
  let stdoutDropped = false
  let stderrDropped = false

  const makeAttacher = (kind) => {
    const isOut = kind === "stdout"
    return (chunk) => {
      const bytes = Buffer.byteLength(chunk, "utf8")
      if (isOut) {
        stdoutBytes += bytes
        // Hard-bounded tail: a string sliced to the last `tailBytes`
        // characters — deliberately NOT a chunk-granular ring, because a
        // coalesced pipe can deliver one huge data event and a ring that
        // only drops whole chunks would overshoot the cap by that chunk's
        // size (found as a flaky bound under load). The log file still
        // receives every byte; only the in-memory tail is trimmed, and the
        // parser evidence (summaries print last) survives.
        stdoutTailStr += chunk
        if (stdoutTailStr.length > tailBytes) {
          stdoutTailStr = stdoutTailStr.slice(-tailBytes)
          stdoutDropped = true
        }
      } else {
        stderrBytes += bytes
        stderrTailStr += chunk
        if (stderrTailStr.length > tailBytes) {
          stderrTailStr = stderrTailStr.slice(-tailBytes)
          stderrDropped = true
        }
      }
      const ws = isOut ? streams.stdoutStream : streams.stderrStream
      if (!ws.destroyed && !ws.closed && !ws.writableEnded) {
        ws.write(chunk)
      }
    }
  }

  let child
  let timedOut = false
  let cancelled = false
  let exitCode = null
  let exitSignal = null
  let exited = false
  let spawnError = null
  let heldStreams = false
  const killSequence = []
  const warnings = []

  const tailText = (text, dropped) =>
    (dropped
      ? `…[earlier output dropped from the in-memory tail; ${
          logWriteErrors.length > 0
            ? "the log file itself is only a PARTIAL record because a log write failed mid-run"
            : "the full log file retains every byte"
        }]\n`
      : "") + text

  return await new Promise((resolve) => {
    let settled = false
    let closedNaturally = false
    const timers = new Set()
    const arm = (fn, ms) => {
      const t = setTimeout(() => {
        timers.delete(t)
        fn()
      }, ms)
      timers.add(t)
      return t
    }
    const disarm = () => {
      for (const t of timers) clearTimeout(t)
      timers.clear()
    }

    const finish = async () => {
      if (settled) return
      settled = true
      disarm()
      if (signal && typeof signal.removeEventListener === "function") {
        signal.removeEventListener("abort", onAbort)
      }
      if (!closedNaturally) {
        // The promise settled without the child's stdio closing first — the
        // child or a descendant still held the pipes. Every forced path
        // (timeout-final, abort deadline, post-exit stream-holder grace)
        // lands here uniformly, so heldStreams can never be missed.
        heldStreams = true
      }
      // Let pending stream 'error' emissions land before the result freezes:
      // a write failure surfacing during the final flush must not race the
      // resolution and silently vanish from logWriteErrors.
      await new Promise((resolve) => setImmediate(resolve))
      for (const writeError of logWriteErrors) {
        warnings.push(`log write failure on ${writeError.stream}: ${writeError.message}`)
      }
      const stdoutEndError = await endStreamGracefully(streams.stdoutStream)
      const stderrEndError = await endStreamGracefully(streams.stderrStream)
      // endStreamGracefully can re-report the very write error already
      // recorded above; only genuinely NEW end problems become warnings.
      const alreadyRecorded = (message) => logWriteErrors.some((e) => e.message === message)
      if (stdoutEndError && !alreadyRecorded(stdoutEndError)) warnings.push(`stdout log end problem: ${stdoutEndError}`)
      if (stderrEndError && !alreadyRecorded(stderrEndError)) warnings.push(`stderr log end problem: ${stderrEndError}`)
      const endedAt = new Date()
      resolve({
        exitCode,
        signal: exitSignal,
        timedOut,
        cancelled,
        spawnError,
        stdoutBytes,
        stderrBytes,
        stdoutTail: tailText(stdoutTailStr, stdoutDropped),
        stderrTail: tailText(stderrTailStr, stderrDropped),
        stdoutPath: streams.stdoutPath,
        stderrPath: streams.stderrPath,
        heldStreams,
        killSequence,
        warnings,
        logWriteErrors,
        logsIntegrity: logWriteErrors.length === 0 ? "complete" : "degraded",
        startedAt: startedAt.toISOString(),
        endedAt: endedAt.toISOString(),
        durationMs: endedAt.getTime() - startedAt.getTime(),
      })
    }

    /** SIGTERM now, SIGKILL after the grace window, unless the child exits. */
    const escalate = (reason) => {
      killSequence.push(`SIGTERM(${reason})`)
      killTree(child, "SIGTERM")
      arm(() => {
        if (exited || settled) return
        killSequence.push(`SIGKILL(${reason})`)
        killTree(child, "SIGKILL")
      }, killGraceMs)
    }

    const onAbort = () => {
      if (settled) return
      if (exited) {
        // Abort arrived after the child itself finished; still clean up any
        // descendants holding the streams so nothing is left behind.
        killSequence.push("SIGKILL(cleanup-after-abort)")
        killTree(child, "SIGKILL")
        warnings.push("abort arrived after the child had already exited; it was used only to clean up stream holders")
        arm(() => void finish(), 100)
        return
      }
      cancelled = true
      escalate("cancel")
      arm(() => void finish(), killGraceMs + 1000)
    }

    try {
      child = spawn(executable, argv.slice(1), {
        cwd,
        env,
        stdio: ["ignore", "pipe", "pipe"],
        detached: process.platform !== "win32",
      })
    } catch (err) {
      spawnError = mapSpawnError(err)
      warnings.push(`synchronous spawn failure: ${spawnError.message}`)
      void finish()
      return
    }

    if (signal) {
      if (signal.aborted) {
        cancelled = true
        killSequence.push("SIGKILL(pre-spawn-abort)")
        killTree(child, "SIGKILL")
        warnings.push("abort was already set before spawn; the child was killed immediately")
        void finish()
        return
      }
      if (typeof signal.addEventListener === "function") {
        signal.addEventListener("abort", onAbort, { once: true })
      }
    }

    child.stdout.setEncoding("utf8")
    child.stderr.setEncoding("utf8")
    child.stdout.on("data", makeAttacher("stdout"))
    child.stderr.on("data", makeAttacher("stderr"))

    arm(() => {
      if (exited || settled) return
      timedOut = true
      escalate("timeout")
      // Absolute bound: even SIGKILL-resistant or stream-held runs settle here.
      // heldStreams is set by finish() itself when the stdio never closed.
      arm(() => {
        if (settled) return
        killSequence.push("SIGKILL(timeout-final)")
        killTree(child, "SIGKILL")
        try {
          child.stdout?.destroy()
          child.stderr?.destroy()
        } catch {}
        void finish()
      }, killGraceMs + 1000)
    }, timeoutMs)

    child.on("error", (err) => {
      if (settled) return
      spawnError = mapSpawnError(err)
      void finish()
    })

    child.on("exit", (code, sig) => {
      exited = true
      exitCode = code
      exitSignal = sig
      // The child is done; give inherited-stream holders a short grace, then
      // reclaim the pipes so a lingering grandchild cannot pend the promise
      // (heldStreams is set by finish() when close never arrives).
      arm(() => {
        if (settled) return
        killSequence.push("SIGKILL(stream-holders)")
        killTree(child, "SIGKILL")
        warnings.push(
          "descendants held the output streams open after the child exited; they were killed and the pipes torn down after the grace period",
        )
        void finish()
      }, closeGraceMs)
    })

    child.on("close", () => {
      closedNaturally = true
      void finish()
    })
  })
}

/**
 * Pre-spawn sanity checks that map ambiguous spawn errors to precise codes.
 *
 * Node reports ENOENT both for a missing executable and a missing cwd;
 * checking the cwd (and a path-like executable when given) first lets the
 * result say which one is actually wrong.
 *
 * @param {object} options
 * @param {string} options.executable Executable from the recipe.
 * @param {string} options.cwd Resolved absolute cwd for the child.
 * @returns {{code: string, message: string} | null} Structured error or null.
 */
export function preflightExecutable(executable, cwd) {
  let stat
  try {
    stat = fs.statSync(cwd)
  } catch {
    return { code: "cwd_not_directory", message: `recipe cwd does not exist or is not readable: ${cwd}` }
  }
  if (!stat.isDirectory()) {
    return { code: "cwd_not_directory", message: `recipe cwd is not a directory: ${cwd}` }
  }
  const looksLikePath = executable.includes("/") || path.isAbsolute(executable)
  if (looksLikePath) {
    // Match the child's own resolution: absolute used as-is, relative resolved
    // against the recipe cwd (spawn/PATH semantics), never process.cwd().
    const exePath = path.isAbsolute(executable) ? executable : path.resolve(cwd, executable)
    try {
      const est = fs.statSync(exePath)
      if (!est.isFile()) {
        return { code: "invalid_executable", message: `configured executable is not a file: ${exePath}` }
      }
      if (process.platform !== "win32" && (est.mode & 0o111) === 0) {
        return {
          code: "executable_not_accessible",
          message: `configured executable is not marked executable: ${exePath} (chmod +x it, or point the recipe at an executable)`,
        }
      }
    } catch (err) {
      if (err?.code === "ENOENT") {
        return { code: "executable_missing", message: `configured executable does not exist: ${exePath}` }
      }
      return {
        code: "executable_not_accessible",
        message: `cannot inspect configured executable ${exePath}: ${err?.message ?? err}`,
      }
    }
  }
  return null
}
