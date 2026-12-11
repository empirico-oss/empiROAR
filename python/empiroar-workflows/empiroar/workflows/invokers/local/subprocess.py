"""The local subprocess execution backend.

:class:`SubprocessInvoker` is the local execution backend: it resolves and
validates one executable, owns an independent local workspace root, launches
command ``argv`` verbatim with ``shell=False`` in the step working directory,
overlays explicit command environment variables on the ambient environment
only at launch time, opens per-step stdout/stderr log files before the child
starts, owns each child's POSIX session/process group, and maps native return
codes to exactly one cached terminal result.

Per submission it derives ``<workspace_dir>/<run_id>/<encode_step_key(step_key)>``
and exclusively reserves that encoded step directory -- the workspace
ownership boundary -- before creating ``stdout.log`` and ``stderr.log``
exclusively inside it. The run directory is a shared parent for a run's
sibling steps; only the step directory is owned. Every collision or unsafe
path component is an infrastructure invariant failure (:class:`InternalError`
from :mod:`empiroar.workflows.exceptions`) so the coordinator can run its
cancellation/cleanup paths, while an ordinary ``Popen`` ``OSError`` stays an
ordinary per-step failure.

It never reads or writes workflow run state, and it imports nothing beyond
stdlib, the shared model values, the state layer's step-key encoding helper,
and the backend-neutral :mod:`empiroar.workflows.invokers.interfaces`
protocols -- never the ``gc_batch`` package or GCP SDK modules.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final

from empiroar.workflows.constants import DEFAULT_ROOT_DIR
from empiroar.workflows.exceptions import InternalError, InvalidConfigurationError
from empiroar.workflows.invokers.interfaces import (
    InvocationHandle,
    Invoker,
    _strict_invoker_config,
)
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    ToolCommand,
    validate_run_id,
    validate_tool_command,
)
from empiroar.workflows.utils import encode_step_key

if TYPE_CHECKING:
    from typing import Self

#: Seconds between a graceful SIGTERM and the SIGKILL escalation.
DEFAULT_GRACE_SECONDS: Final[float] = 10.0

#: The stable ``type`` discriminator every persisted config carries: the
#: exact class name, so a standalone invoker config names its own decoder
#: and the closed registry in :mod:`empiroar.workflows.invokers` can route
#: it without importing anything recorded by the user.
SUBPROCESS_INVOKER_TYPE: Final[str] = "SubprocessInvoker"

#: The exact non-discriminator fields :meth:`SubprocessInvoker.to_config`
#: emits; ``from_config`` accepts this set and nothing else.
_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {"empiroar_binary", "grace_seconds", "workspace_dir"}
)

#: Seconds SIGKILL gets to visibly clear the owned group after delivery.
#: SIGKILL cannot be ignored, so survivors past this window are stuck in an
#: uninterruptible state and the reaped direct child remains the evidence.
_KILL_CONFIRM_SECONDS: Final[float] = 2.0

#: POSIX hosts own each child via its session; other platforms get
#: direct-child signalling only and claim no process-group semantics.
_IS_POSIX: Final[bool] = os.name == "posix"

#: Default local root beneath which per-step workspaces are reserved. It
#: names a different subtree from ``state.py``'s ``DEFAULT_STATE_DIR`` so
#: process evidence and durable run state never share a root by accident;
#: each execution chooses its own roots explicitly at construction.
#:
#: Stored in symlink-resolved physical form because the workspace walk opens
#: every component no-follow: on macOS ``/tmp`` is itself a symlink to
#: ``/private/tmp``, so the unresolved spelling would make every default
#: submission fail. Resolving only this trusted default keeps the default
#: usable while user-supplied roots retain fail-closed no-follow handling and
#: are never canonicalized behind the caller's back.
DEFAULT_WORKSPACE_DIR: Final[str] = f"{DEFAULT_ROOT_DIR}/subprocess-workspaces"

#: Descriptor flags shared by every workspace walk: directories are opened
#: no-follow (a symlink raced into a component is rejected, never followed)
#: and close-on-exec, so no descriptor leaks into a launched child.
_O_DIRECTORY: Final[int] = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW: Final[int] = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC: Final[int] = getattr(os, "O_CLOEXEC", 0)


def _normalize_workspace_dir(workspace_dir: str | os.PathLike[str]) -> str:
    """Normalize one configured workspace root to a local absolute path.

    Normalization is pure path arithmetic performed once at construction: the
    root is expanded and resolved against the current directory, but never
    created here, so constructing an invoker performs no filesystem effect.
    Symlinks and non-directory components are only judged later, during the
    first submission's descriptor-relative walk, which fails closed.
    """
    if not isinstance(workspace_dir, (str, os.PathLike)):
        raise InvalidConfigurationError(
            f"workspace_dir must be a local filesystem path, got {workspace_dir!r}"
        )
    raw = os.fspath(workspace_dir)
    if not isinstance(raw, str) or not raw:
        raise InvalidConfigurationError(
            f"workspace_dir must be a non-empty local filesystem path, "
            f"got {workspace_dir!r}"
        )
    return os.path.abspath(os.path.expanduser(raw))


def _open_or_create_workspace_directory(parent_fd: int, name: str, path: str) -> int:
    """Open one workspace directory component, creating it when absent.

    A missing component is created relative to its verified parent
    descriptor; a ``FileExistsError`` from that creation means a concurrent
    sibling won the race, so the component is reopened instead of claimed --
    this is what lets sibling steps safely share the run-level parent. Any
    symlink, regular file, or other non-directory component fails closed
    with :class:`InternalError`, so the shared workspace root and run parent
    can only ever be real directories.
    """
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
    try:
        return os.open(name, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        try:
            os.mkdir(name, dir_fd=parent_fd)
        except FileExistsError:
            pass  # sibling creator won; fall through to the no-follow reopen
        except OSError as exc:
            raise InternalError(
                f"unable to create workspace directory component {path!r}"
            ) from exc
        try:
            return os.open(name, flags, dir_fd=parent_fd)
        except OSError as exc:
            raise InternalError(
                f"new workspace directory component is unsafe: {path!r}"
            ) from exc
    except OSError as exc:
        raise InternalError(
            f"workspace directory component must be a real directory, "
            f"not a symlink: {path!r}"
        ) from exc


def _open_workspace_root(root: str) -> int:
    """Create/open one workspace root chain, descriptor-relative and no-follow.

    Every component of the normalized absolute root is opened relative to its
    verified parent with ``O_NOFOLLOW``, so a symlink at or below the root --
    including one raced in between a check and an open -- is rejected rather
    than followed. Missing components are created for shared roots; because
    they are workspace infrastructure, failures are surfaced as
    :class:`InternalError`.
    """
    try:
        descriptor = os.open(
            os.sep, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC
        )
    except OSError as exc:
        raise InternalError(
            "unable to open the filesystem root while walking the workspace root"
        ) from exc
    absolute = os.path.abspath(root)
    current = os.sep
    try:
        for component in (c for c in absolute.split(os.sep) if c):
            next_path = os.path.join(current, component)
            next_descriptor = _open_or_create_workspace_directory(
                descriptor, component, next_path
            )
            os.close(descriptor)
            descriptor = next_descriptor
            current = next_path
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_exclusive_log_file(step_fd: int, name: str, step_path: str) -> BinaryIO:
    """Create one log file exclusively inside the just-reserved step directory.

    ``O_EXCL`` makes creation exclusive and ``O_NOFOLLOW`` refuses a symlink
    raced into the reserved directory: an existing log file is evidence from
    a prior owner that must never be truncated, so encountering one is a
    workspace invariant failure rather than an overwrite.
    """
    try:
        descriptor = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o666,
            dir_fd=step_fd,
        )
    except BaseException as exc:
        raise InternalError(
            f"log file {name!r} already exists or cannot be created "
            f"exclusively in step workspace {step_path!r}"
        ) from exc
    try:
        return os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)
        raise


def _resolve_empiroar_binary(
    empiroar_binary: os.PathLike[str] | str | None,
) -> str:
    """Resolve and validate the one executable this invoker launches with.

    An explicit value must name a local executable file; otherwise
    ``shutil.which("empiroar")`` searches PATH. Both forms validate existence
    and executable permission eagerly so configuration errors surface at
    construction rather than from the first submission.
    """
    if empiroar_binary is None:
        discovered = shutil.which("empiroar")
        if discovered is None:
            raise InvalidConfigurationError(
                "no 'empiroar' executable found on PATH; construct "
                "SubprocessInvoker with an explicit empiroar_binary"
            )
        candidate = Path(discovered)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise InvalidConfigurationError(
                f"the executable discovered on PATH is not an executable "
                f"file: {discovered}"
            )
        return str(candidate.resolve())

    candidate = Path(os.path.expanduser(os.fspath(empiroar_binary)))
    if not candidate.is_file():
        raise InvalidConfigurationError(
            f"empiroar_binary does not name a local file: {candidate}"
        )
    if not os.access(candidate, os.X_OK):
        raise InvalidConfigurationError(
            f"empiroar_binary is not executable: {candidate}"
        )
    return str(candidate.resolve())


class _SubprocessHandle:
    """Owned record for one launched child.

    The coordinator-facing surface is exactly the :class:`InvocationHandle`
    identity properties. The live :class:`subprocess.Popen` object, the log
    file objects, the retained process group id, and the cached terminal
    evidence are underscore-private fields reachable only through the private
    accessors below; they are request internals, never part of the invoker
    contract.

    Each handle carries its own :class:`threading.RLock`, so lifecycle
    operations (poll/result/cancel) and the one-time terminal-evidence
    construction serialize per invocation. One handle's grace wait on
    ``cancel`` therefore never stalls another handle's poll, result, or
    forced cancellation.
    """

    __slots__ = (
        "_invoker",
        "_lock",
        "_process",
        "_stdout_file",
        "_stderr_file",
        "_stdout_path",
        "_stderr_path",
        "_started_at",
        "_pgid",
        "_cancel_signals",
        "_result",
    )

    def __init__(
        self,
        invoker: SubprocessInvoker,
        process: subprocess.Popen[bytes],
        stdout_file: BinaryIO,
        stderr_file: BinaryIO,
        stdout_path: Path,
        stderr_path: Path,
        started_at: datetime,
        pgid: int | None,
    ) -> None:
        self._invoker = invoker
        self._lock = threading.RLock()
        self._process = process
        self._stdout_file = stdout_file
        self._stderr_file = stderr_file
        self._stdout_path = stdout_path
        self._stderr_path = stderr_path
        self._started_at = started_at
        self._pgid = pgid
        self._cancel_signals: set[int] = set()
        self._result: InvocationResult | None = None

    @property
    def backend_id(self) -> str | None:
        """Local subprocess runs expose no backend-assigned job id."""
        return None

    @property
    def process_id(self) -> int | None:
        """The direct child's OS process id."""
        return self._process.pid

    # -- private accessors used by SubprocessInvoker and the lifecycle tests --

    def _is_owned_by(self, invoker: SubprocessInvoker) -> bool:
        return self._invoker is invoker

    def _direct_pid(self) -> int:
        return self._process.pid

    def _poll_child(self) -> int | None:
        """Poll the child; polling reaps it once exited (sets returncode)."""
        return self._process.poll()

    def _wait_child(self) -> int:
        """Wait for and reap the direct child."""
        return self._process.wait()

    def _reaped_returncode(self) -> int | None:
        """The recorded return code without any polling side effect."""
        return self._process.returncode

    def _cached_result(self) -> InvocationResult | None:
        return self._result

    def _cache_result(self, result: InvocationResult) -> None:
        self._result = result

    def _owned_group_id(self) -> int | None:
        """The process group id retained from the running child.

        The child leads its own POSIX session, so the group id equals the
        child pid; retaining it at launch keeps the group -- which may still
        hold live descendants -- signalable after the direct child exits.
        """
        return self._pgid

    def _record_cancel_signal(self, signum: int) -> None:
        """Remember one cancellation signal successfully sent to this tree."""
        self._cancel_signals.add(signum)

    def _was_cancel_signal(self, signum: int) -> bool:
        """Whether this invoker delivered ``signum`` while cancelling."""
        return signum in self._cancel_signals

    def _stdout_stream(self) -> BinaryIO:
        """The retained (closed) parent stdout file object."""
        return self._stdout_file

    def _stderr_stream(self) -> BinaryIO:
        """The retained (closed) parent stderr file object."""
        return self._stderr_file


class SubprocessInvoker(Invoker):
    """Run Empiroar commands as local subprocesses.

    The executable is resolved when the invoker is created. Output and error
    are written to ``stdout.log`` and ``stderr.log`` inside each step's
    exclusively reserved workspace beneath the configured ``workspace_dir``;
    per-command environment values are added to the subprocess environment.
    Use this backend by default for local workflows, set an instance as a
    session or tool default invoker, or rely on the lazily constructed
    fallback every unconfigured execution resolves to.

    Usage:
        >>> from empiroar.workflows import get_session_context
        >>> from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
        >>> invoker = SubprocessInvoker("/usr/local/bin/empiroar")
        >>> ctx = get_session_context()
        >>> ctx.set_default_invoker(invoker)

    Args:
        empiroar_binary: Executable file to run. If omitted, ``empiroar`` is
            resolved from ``PATH``.
        grace_seconds: Time to allow a process to exit after a graceful
            cancellation before forcing it to stop; defaults to 10 seconds.
        workspace_dir: Local absolute root beneath which step workspaces are
            reserved; normalized (but not created) at construction and
            defaulting to :data:`DEFAULT_WORKSPACE_DIR`. Keyword-only.

    Raises:
        InvalidConfigurationError: If the executable is missing or not executable, if
            ``grace_seconds`` is not finite and positive, or if
            ``workspace_dir`` is not a non-empty path.
    """

    def __init__(
        self,
        empiroar_binary: os.PathLike[str] | str | None = None,
        *,
        grace_seconds: float = DEFAULT_GRACE_SECONDS,
        workspace_dir: str | os.PathLike[str] = DEFAULT_WORKSPACE_DIR,
    ) -> None:
        """Configure the local executable, cancellation grace, and workspace root.

        Usage:
            >>> invoker = SubprocessInvoker("/usr/local/bin/empiroar", grace_seconds=5)

        Args:
            empiroar_binary: Executable file to run, or ``None`` to find
                ``empiroar`` on ``PATH``.
            grace_seconds: Seconds to wait after graceful cancellation before
                escalating to a forceful stop.
            workspace_dir: Local root for step workspaces; the root is
                normalized once here and first touched on ``submit``.

        Returns:
            None. The invoker is initialized in place.

        Raises:
            InvalidConfigurationError: If the executable cannot be validated, the grace
                period is not finite and positive, or the workspace root is
                not a non-empty path.
        """
        self._binary = _resolve_empiroar_binary(empiroar_binary)
        if (
            isinstance(grace_seconds, bool)
            or not isinstance(grace_seconds, (int, float))
            or not math.isfinite(grace_seconds)
            or grace_seconds <= 0
        ):
            raise InvalidConfigurationError(
                "grace_seconds must be a finite positive number of seconds, "
                f"got {grace_seconds!r}"
            )
        self._grace_seconds = float(grace_seconds)
        self._workspace_dir = _normalize_workspace_dir(workspace_dir)

    @property
    def executable(self) -> str:
        """Return the local executable path selected at construction.

        Returns:
            The absolute, validated path used for submitted commands.
        """
        return self._binary

    @property
    def workspace_dir(self) -> str:
        """Return the normalized local workspace root selected at construction.

        Returns:
            The absolute root beneath which each submitted step owns
            ``<workspace_dir>/<run_id>/<encoded-step-key>``.
        """
        return self._workspace_dir

    def submit(
        self, command: ToolCommand, context: InvocationContext
    ) -> _SubprocessHandle:
        """Start one command in its exclusively reserved step workspace.

        Usage:
            The coordinator calls this method for each planned step;
            callers normally configure the invoker as a session or tool
            default.

        Args:
            command: Validated argv, environment overrides, and step identity.
            context: The owning run's identity; workspace derivation uses the
                configured ``workspace_dir``, never the context.

        Returns:
            A handle to the running subprocess. Use it with this invoker's
            ``poll``, ``result``, or ``cancel`` methods.

        Raises:
            InvalidConfigurationError: If the command or run identity is invalid.
            InternalError: If the step workspace cannot be exclusively
                reserved or a log file cannot be created -- an infrastructure
                invariant failure, never an overwrite.
            OSError: If the child process cannot be launched; this remains an
                ordinary per-step failure observed by the coordinator.

        Timing:
            ``started_at`` is taken just before ``Popen``, so local setup costs
            are excluded from derived durations.
        """
        validate_tool_command(command)
        run_id = validate_run_id(getattr(context, "run_id", None))
        encoded_step = encode_step_key(command.step_key)
        argv: list[str] = list(command.argv)
        step_path = os.path.join(self._workspace_dir, run_id, encoded_step)

        # Workspace ownership: open/create the shared root and run-parent
        # components descriptor-relative, then atomically reserve the encoded
        # step directory -- the single ownership boundary. Validation ran
        # before this point, so a rejected call has no filesystem effect.
        step_fd = self._reserve_step_workspace(run_id, encoded_step)
        stdout_path = Path(step_path) / "stdout.log"
        stderr_path = Path(step_path) / "stderr.log"

        # Logs are opened before launch so the child can be pointed at owned
        # files directly (never pipes, which could deadlock an unattended
        # wait). They are created exclusively inside the newly owned
        # directory, so pre-existing evidence can never be truncated. The
        # parent copies close afterwards on every path.
        stdout_file = _open_exclusive_log_file(step_fd, "stdout.log", step_path)
        try:
            stderr_file = _open_exclusive_log_file(step_fd, "stderr.log", step_path)
        except BaseException:
            stdout_file.close()
            os.close(step_fd)
            raise
        os.close(step_fd)

        # The ambient environment is overlaid only at launch: the child must
        # see the submitting process's runtime, but no ambient value enters
        # the persisted command, config, or result surfaces.
        env = os.environ.copy()
        env.update(command.env)

        started_at = datetime.now(timezone.utc)
        try:
            process = subprocess.Popen(
                argv,
                shell=False,
                cwd=step_path,
                env=env,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=_IS_POSIX,
            )
        except BaseException:
            stdout_file.close()
            stderr_file.close()
            raise

        # The POSIX child leads its own session, so its pid is its process
        # group id. Retain that group id now, while the child is running:
        # after the child exits the id still names the group, which may hold
        # live descendants, and no later inspection could recover it.
        pgid: int | None = None
        if _IS_POSIX:
            pgid = process.pid
            try:
                pgid = os.getpgid(process.pid)
            except OSError:
                pass  # child raced to exit; its pid is the group id anyway

        stdout_file.close()
        stderr_file.close()
        return _SubprocessHandle(
            self,
            process,
            stdout_file,
            stderr_file,
            stdout_path,
            stderr_path,
            started_at,
            pgid,
        )

    def _reserve_step_workspace(self, run_id: str, encoded_step: str) -> int:
        """Own ``<workspace>/<run_id>/<encoded-step>`` before any log or launch.

        Opens (creating if absent) the shared workspace root and the shared
        run parent, then reserves the encoded step directory with one atomic,
        exclusive ``mkdir`` -- the ownership boundary. The run directory is
        deliberately a shared parent so sibling steps may coexist; only the
        step directory may have one owner. Returns an open descriptor for the
        reserved directory (closes-on-exec, no-follow); the caller must close
        it. Every collision or unsafe component raises :class:`InternalError`.
        """
        root_fd = _open_workspace_root(self._workspace_dir)
        try:
            run_fd = _open_or_create_workspace_directory(
                root_fd, run_id, os.path.join(self._workspace_dir, run_id)
            )
        except BaseException:
            os.close(root_fd)
            raise
        os.close(root_fd)
        step_path = os.path.join(self._workspace_dir, run_id, encoded_step)
        try:
            try:
                os.mkdir(encoded_step, dir_fd=run_fd)
            except FileExistsError as exc:
                raise InternalError(
                    f"step workspace {step_path!r} is already reserved; "
                    "duplicate submission refuses to reuse or overwrite it"
                ) from exc
            except OSError as exc:
                raise InternalError(
                    f"unable to reserve step workspace {step_path!r}"
                ) from exc
            try:
                step_fd = os.open(
                    encoded_step,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=run_fd,
                )
            except OSError as exc:
                raise InternalError(
                    f"newly reserved step workspace is unsafe: {step_path!r}"
                ) from exc
        finally:
            # The run-parent descriptor only serves this reservation; close it
            # on success and failure alike so repeated submissions cannot leak
            # one descriptor per reserved step and exhaust the process limit.
            os.close(run_fd)
        return step_fd

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        """Check whether a submitted subprocess is still running.

        Args:
            handle: A handle returned by ``submit`` on this invoker.

        Returns:
            ``RUNNING`` while active, or the terminal status after exit.

        Raises:
            ValueError: If the handle belongs to another invoker.
        """
        owned = self._require_handle(handle)
        with owned._lock:
            result = self._terminal_result(owned)
            if result is not None:
                return result.status
        return InvocationStatus.RUNNING

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        """Get terminal details for a subprocess, if it has exited.

        Args:
            handle: A handle returned by ``submit`` on this invoker.

        Returns:
            Exit status and log locations once the process exits; otherwise
            ``None``.

        Raises:
            ValueError: If the handle belongs to another invoker.
        """
        owned = self._require_handle(handle)
        with owned._lock:
            return self._terminal_result(owned)

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        """Stop a running subprocess and wait for it to exit.

        A normal cancellation allows ``grace_seconds`` for shutdown before
        forcing termination. Set ``force=True`` to skip the grace period.

        Args:
            handle: A handle returned by ``submit`` on this invoker.
            force: Whether to skip the graceful shutdown period.

        Returns:
            None. Terminal details can be read with ``result``.

        Raises:
            ValueError: If the handle belongs to another invoker.
        """
        owned = self._require_handle(handle)
        with owned._lock:
            # Look for real terminal evidence first so a completed child is
            # never recorded as killed by a later signal -- but only return
            # when the owned tree is fully gone; live descendants in the
            # retained group still need the escalation below.
            if self._terminal_result(owned) is not None and not self._owned_tree_alive(
                owned
            ):
                return
            if force:
                self._deliver_cancel_signal(owned, signal.SIGKILL)
            else:
                self._deliver_cancel_signal(owned, signal.SIGTERM)
                deadline = time.monotonic() + self._grace_seconds
                while self._owned_tree_alive(owned):
                    # Reap the leader the moment it exits so its zombie can
                    # never masquerade as surviving group membership.
                    owned._poll_child()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.01, remaining))
                if self._owned_tree_alive(owned):
                    self._deliver_cancel_signal(owned, signal.SIGKILL)
            # Always reap the direct child, then give a delivered SIGKILL a
            # bounded window to visibly clear the group before returning.
            owned._wait_child()
            confirm_deadline = time.monotonic() + _KILL_CONFIRM_SECONDS
            while self._owned_tree_alive(owned) and time.monotonic() < confirm_deadline:
                owned._poll_child()
                time.sleep(0.01)
            self._terminal_result(owned)

    def to_config(self) -> Mapping[str, JSONValue]:
        """Describe this invoker's non-secret settings for run metadata.

        Returns:
            A mapping containing the stable ``"SubprocessInvoker"`` type
            discriminator, the resolved executable, the cancellation grace
            period, and the normalized workspace root.
        """
        return {
            "type": SUBPROCESS_INVOKER_TYPE,
            "empiroar_binary": self._binary,
            "grace_seconds": self._grace_seconds,
            "workspace_dir": self._workspace_dir,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, JSONValue]) -> Self:
        """Reconstruct this invoker from its persisted ``to_config()`` mapping.

        The strict inverse of :meth:`to_config`: the mapping must carry the
        ``"SubprocessInvoker"`` discriminator and exactly the emitted
        fields, and reconstruction goes through the public constructor --
        which intentionally revalidates that the recorded machine-local
        executable still exists and is executable, because a config
        recorded on one host may be replayed on another where the binary
        moved or vanished. The constructor also renormalizes the recorded
        workspace root, so the replayed config reserves the same subtree
        without depending on the original spelling.

        Usage:
            ``invoker = SubprocessInvoker.from_config(recorded_config)``

        Args:
            config: The mapping a previous ``to_config()`` call recorded;
                copied, never mutated.

        Returns:
            One newly constructed invoker whose own ``to_config()`` emits
            the input mapping exactly.

        Raises:
            InvalidConfigurationError: If the discriminator names another
                invoker, a field is missing or unknown, a value has the
                wrong type, or the constructor cannot revalidate the
                recorded executable.
        """
        stored = _strict_invoker_config(
            config,
            invoker_type=SUBPROCESS_INVOKER_TYPE,
            fields=_CONFIG_FIELDS,
        )
        binary = stored["empiroar_binary"]
        if not isinstance(binary, str) or not binary:
            raise InvalidConfigurationError(
                f"empiroar_binary must be a non-empty string, got {binary!r}"
            )
        grace_seconds = stored["grace_seconds"]
        if isinstance(grace_seconds, bool) or not isinstance(
            grace_seconds, (int, float)
        ):
            raise InvalidConfigurationError(
                f"grace_seconds must be a JSON number of seconds, got {grace_seconds!r}"
            )
        workspace_dir = stored["workspace_dir"]
        if not isinstance(workspace_dir, str) or not workspace_dir:
            raise InvalidConfigurationError(
                f"workspace_dir must be a non-empty string, got {workspace_dir!r}"
            )
        return cls(
            binary,
            grace_seconds=grace_seconds,
            workspace_dir=workspace_dir,
        )

    def _require_handle(self, handle: InvocationHandle) -> _SubprocessHandle:
        if not isinstance(handle, _SubprocessHandle) or not handle._is_owned_by(self):
            raise ValueError(
                "handle is not a private subprocess handle owned by this "
                "SubprocessInvoker instance"
            )
        return handle

    def _terminal_result(self, handle: _SubprocessHandle) -> InvocationResult | None:
        """Construct and cache terminal evidence exactly once, or ``None``.

        ``finished_at`` is the first poll observation of the exit, not the exact
        OS exit instant.
        """
        cached = handle._cached_result()
        if cached is not None:
            return cached
        returncode = handle._poll_child()
        if returncode is None:
            return None
        if returncode == 0:
            status = InvocationStatus.SUCCEEDED
            exit_code: int | None = 0
            termination_signal: int | None = None
        elif returncode > 0:
            status = InvocationStatus.FAILED
            exit_code = returncode
            termination_signal = None
        else:
            # Negative waitpid return codes record death by signal; preserve
            # the signal number (positive) as the terminal evidence.
            termination_signal = -returncode
            status = (
                InvocationStatus.CANCELLED
                if handle._was_cancel_signal(termination_signal)
                else InvocationStatus.FAILED
            )
            exit_code = None
        result = InvocationResult(
            status=status,
            backend_id=None,
            exit_code=exit_code,
            termination_signal=termination_signal,
            started_at=handle._started_at,
            finished_at=datetime.now(timezone.utc),
            stdout_location=str(handle._stdout_path),
            stderr_location=str(handle._stderr_path),
            error=None,
        )
        handle._cache_result(result)
        return result

    def _deliver_cancel_signal(self, handle: _SubprocessHandle, signum: int) -> None:
        """Signal an owned tree and retain attribution only after delivery."""
        if self._signal_owned_tree(handle, signum):
            handle._record_cancel_signal(signum)

    def _signal_owned_tree(self, handle: _SubprocessHandle, signum: int) -> bool:
        """Signal every process in the invocation's owned tree, tolerating races.

        On POSIX the retained process group id reaches the whole tree even
        after the direct child has exited; a group that vanished between the
        liveness probe and this send is tolerated and the fallback targets
        only the direct child. Non-POSIX hosts get direct-child signalling.
        """
        pgid = handle._owned_group_id()
        if _IS_POSIX and pgid is not None:
            try:
                os.killpg(pgid, signum)
                return True
            except OSError:
                pass  # group vanished between probe and signal; try the child
        try:
            handle._process.send_signal(signum)
        except OSError:
            return False  # child exited between probe and signal; evidence wins
        return True

    def _owned_tree_alive(self, handle: _SubprocessHandle) -> bool:
        """True while any member of the invocation's owned tree remains.

        On POSIX this probes the retained process group directly with
        ``killpg(..., 0)``; no direct-child poll substitutes for that,
        because a leader that died on ``SIGTERM`` leaves its descendants
        behind in the group. Other platforms can only observe the direct
        child, whose poll doubles as the probe.
        """
        pgid = handle._owned_group_id()
        if _IS_POSIX and pgid is not None:
            try:
                os.killpg(pgid, 0)
                return True
            except OSError:
                return False  # the group is gone, or cannot be inspected
        return handle._poll_child() is None
