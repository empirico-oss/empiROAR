"""Real-process lifecycle tests for ``SubprocessInvoker``.

Every test drives actual ``sys.executable`` children through the exact public
surface the executor will use: ``submit``, ``poll``, ``result``, ``cancel``,
``to_config``, and the strict ``from_config`` config inverse (which must
revalidate the recorded machine-local executable rather than trust the
persisted mapping). Children that would otherwise sleep forever are always
cancelled in a ``finally`` block through an independent OS-level teardown
fallback (group signals plus Popen-based reaping), so a failing assertion --
even one caused by a broken ``SubprocessInvoker.cancel`` -- can never leak a
live process tree. The private accessors reachable through the
double-underscore mangling are exercised deliberately where the acceptance
criteria require observing handle hygiene (closed log files, reaped direct
children, the retained process group id) that has no public API.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import psutil
import pytest
from typing import Any, cast

from empiroar.workflows.exceptions import InternalError, InvalidConfigurationError
from empiroar.workflows.invokers import invoker_from_config
from empiroar.workflows.invokers.local.subprocess import (
    DEFAULT_WORKSPACE_DIR,
    SubprocessInvoker,
)
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    ToolCommand,
)
from empiroar.workflows.utils import encode_step_key

#: One valid executor-shaped run id shared by the workspace fixtures below.
TEST_RUN_ID = "0123456789abcdef0123456789abcdef"

IS_POSIX = os.name == "posix"
requires_posix = pytest.mark.skipif(
    not IS_POSIX, reason="process-group cancellation is macOS/Linux-only"
)

# --- child code snippets (all real, run under sys.executable -c) ---

_CHILD_ECHO_ARGV = "import sys; print('|'.join(sys.argv[1:]))"
_CHILD_SESSION_FACTS = (
    "import os, sys, time; print(os.getsid(0) == os.getpid()); "
    "print(os.getpgid(0) == os.getpid()); sys.stdout.flush(); time.sleep(0.8)"
)
_CHILD_CWD_ENV = (
    "import os; print(os.getcwd()); "
    "print(os.environ.get('WORKFLOWS_CMD_MARKER', 'missing')); "
    "print(os.environ.get('WORKFLOWS_AMBIENT_MARKER', 'missing'))"
)
_CHILD_SUCCESS = "import os, sys; print('stdout payload'); print('stderr payload', file=sys.stderr); print(os.getpid())"
_CHILD_EXIT_7 = "import sys; sys.exit(7)"
_CHILD_SIGKILL = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
_CHILD_SLEEP_THEN_EXIT = "import time; time.sleep(2.0)"
_CHILD_SPAWN_GRANDCHILD = (
    "import subprocess, sys, time; "
    "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
    "open(sys.argv[1], 'w').write(str(grand.pid)); time.sleep(120)"
)
_CHILD_SPAWN_GRANDCHILD_IGNORING_TERM = (
    "import signal, subprocess, sys, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
    "open(sys.argv[1], 'w').write(str(grand.pid)); time.sleep(120)"
)
_CHILD_PARENT_DIES_ON_TERM_GRANDCHILD_IGNORES = (
    "import os, subprocess, sys, time\n"
    "grand = subprocess.Popen([sys.executable, '-c', "
    "'import signal, sys, time\\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
    'open(sys.argv[1], "w").write("ready"); sys.stdout.flush()\\n'
    "time.sleep(120)', sys.argv[2]])\n"
    "while not os.path.exists(sys.argv[2]):\n"
    "    time.sleep(0.02)\n"
    "open(sys.argv[1], 'w').write(str(grand.pid))\n"
    "time.sleep(120)"
)
_CHILD_MARKER_THEN_EXIT = (
    "import sys, time; open(sys.argv[1], 'w').write('ready'); time.sleep(0.6)"
)


# --- helpers ---


def _command(
    step_key: str, code: str, *args: str, env: Mapping[str, str] | None = None
) -> ToolCommand:
    """One real child argv running ``code`` under this interpreter."""
    return ToolCommand(
        step_key=step_key, argv=(sys.executable, "-c", code, *args), env=env or {}
    )


def _context(run_id: str = TEST_RUN_ID) -> InvocationContext:
    """One identity-only invocation context."""
    return InvocationContext(run_id=run_id)


def _invoker(
    grace_seconds: float = 10.0,
    workspace_dir: os.PathLike[str] | str | None = None,
) -> SubprocessInvoker:
    return SubprocessInvoker(
        empiroar_binary=sys.executable,
        grace_seconds=grace_seconds,
        workspace_dir=DEFAULT_WORKSPACE_DIR
        if workspace_dir is None
        else os.fspath(workspace_dir),
    )


def _step_workspace(
    tmp_path: Path, step_key: str = "step", run_id: str = TEST_RUN_ID
) -> Path:
    """The configured root's derived workspace for one submitted step."""
    return tmp_path / run_id / encode_step_key(step_key)


def _await_terminal(
    invoker: SubprocessInvoker,
    handle: Any,
    timeout_s: float = 20.0,
) -> InvocationResult:
    """Poll-result a handle until terminal evidence exists."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = invoker.result(handle)
        if result is not None:
            return result
        time.sleep(0.05)
    raise AssertionError("invocation never reached a terminal result")


def _wait_for(predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _wait_pid_gone(pid: int, timeout_s: float = 15.0) -> bool:
    """Wait until a pid fully vanishes (zombies reparented to init clear too)."""
    return _wait_for(lambda: not psutil.pid_exists(pid), timeout_s)


def _wait_zombie(pid: int, timeout_s: float = 15.0) -> bool:
    """True once ``pid`` has exited — as an unreaped zombie or fully gone."""

    def exited() -> bool:
        if not psutil.pid_exists(pid):
            return True
        try:
            return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        except psutil.Error:
            return True

    return _wait_for(exited, timeout_s)


def _is_alive(pid: int) -> bool:
    """True while ``pid`` names a live, non-zombie process."""
    if not psutil.pid_exists(pid):
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _read_pid_file(path: Path, timeout_s: float = 15.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            time.sleep(0.05)
    raise AssertionError(f"pid file never became readable: {path}")


def _force_cancel(
    invoker: SubprocessInvoker,
    *handles: Any,
    extra_pids: tuple[int, ...] = (),
) -> None:
    """Best-effort teardown so a failing assertion leaks no child tree.

    Each handle gets the invoker's own cancellation first, but the teardown
    does not depend on it: an independent OS-level fallback then kills the
    tracked process group and pid and attempts reaping through the handle's
    own machinery, so cleanup still completes if ``SubprocessInvoker.cancel``
    itself is broken or raises. Extra pids (grandchildren the tests tracked
    directly) are killed individually as well.
    """
    for handle in handles:
        try:
            invoker.cancel(handle, force=True)
        except Exception:
            pass  # the OS-level fallback below must still run
        _os_teardown(handle)
    for pid in extra_pids:
        _kill_pid(pid)


def _os_teardown(handle: Any) -> None:
    """Independent OS-level teardown for one handle.

    Kills the tracked process group (the session leader's pid) and the
    tracked direct pid outright, then reaps the direct child through the
    handle's own poll/wait machinery, which cannot be shadowed by whatever
    failure ``SubprocessInvoker.cancel`` just exhibited.
    """
    pid: int | None = None
    try:
        pid = handle._direct_pid()
    except Exception:
        return
    if pid is None:
        return
    if IS_POSIX:
        # Retained-inspected group id: the child leads its own session, so
        # its pid is the group id while it lives; retain the group even when
        # getpgid races the child's death.
        pgid = pid
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
        _kill_pid(pid)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if handle._poll_child() is not None:
                return
        except Exception:
            return
        if not psutil.pid_exists(pid):
            # The pid is gone but possibly unreaped (reparented zombie);
            # reclaim it directly as a last resort only, since Popen could
            # no longer observe it and evidence is already moot here.
            try:
                os.waitpid(pid, os.WNOHANG)
            except OSError:
                pass
            return
        time.sleep(0.05)


def _kill_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass  # already gone between the check and the kill


def _log_files_closed(handle: Any) -> bool:
    """Both retained parent log handles are closed (no fileno survives)."""
    for stream in (handle._stdout_stream(), handle._stderr_stream()):
        if not stream.closed:
            return False
        try:
            stream.fileno()
            return False
        except ValueError:
            continue
    return True


def _open_fds_under(root: Path) -> list[str]:
    """Targets of every still-open descriptor pointing beneath ``root``.

    Only used to prove descriptor closure where the failing call never
    produced a handle to inspect (launch failures), by reading the live
    ``/dev/fd`` symlink table.
    """
    fd_dir = Path("/dev/fd")
    if not fd_dir.is_dir():
        return []
    leaked: list[str] = []
    root_text = str(root)
    for entry in fd_dir.iterdir():
        try:
            target = os.readlink(entry)
        except OSError:
            continue
        if root_text in target:
            leaked.append(target)
    return leaked


# --- constructor and config ---


def test_constructor_validates_the_explicit_executable(tmp_path: Path) -> None:
    invoker = _invoker()
    assert (
        Path(str(invoker.to_config()["empiroar_binary"]))
        == Path(sys.executable).resolve()
    )
    # the read-only protocol property exposes the same eagerly resolved value
    assert invoker.executable == invoker.to_config()["empiroar_binary"]
    assert Path(invoker.executable) == Path(sys.executable).resolve()

    with pytest.raises(InvalidConfigurationError, match="does not name a local file"):
        SubprocessInvoker(empiroar_binary=str(tmp_path / "missing-executable"))

    with pytest.raises(InvalidConfigurationError, match="does not name a local file"):
        SubprocessInvoker(empiroar_binary=str(tmp_path))  # a directory, not a file

    not_executable = tmp_path / "plain-file"
    not_executable.write_text("not a program", encoding="utf-8")
    with pytest.raises(InvalidConfigurationError, match="is not executable"):
        SubprocessInvoker(empiroar_binary=str(not_executable))


def test_default_executable_comes_from_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = str(Path(sys.executable).resolve())
    monkeypatch.setattr(
        shutil, "which", lambda name: resolved if name == "empiroar" else None
    )
    invoker = SubprocessInvoker()
    assert invoker.to_config()["empiroar_binary"] == resolved

    # a PATH-discovered regular file without the execute bit is rejected too
    not_executable = tmp_path / "discovered-plain-file"
    not_executable.write_text("not a program", encoding="utf-8")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(not_executable) if name == "empiroar" else None,
    )
    with pytest.raises(InvalidConfigurationError, match="not an executable file"):
        SubprocessInvoker()

    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(InvalidConfigurationError, match="PATH"):
        SubprocessInvoker()


def test_grace_seconds_must_be_a_finite_positive_number() -> None:
    invalid: list[Any] = [0, -1, 0.0, True, "10", float("inf"), None]
    for value in invalid:
        with pytest.raises(InvalidConfigurationError, match="grace_seconds"):
            SubprocessInvoker(empiroar_binary=sys.executable, grace_seconds=value)
    assert _invoker(grace_seconds=0.5).to_config()["grace_seconds"] == 0.5


def test_default_workspace_dir_is_a_distinct_invoker_owned_subtree() -> None:
    # The advertised default is /tmp/.empiroar/workflows/subprocess-workspaces, but the
    # constant stores its symlink-resolved physical form: on macOS /tmp itself
    # is a symlink (to /private/tmp) that the no-follow workspace walk refuses,
    # so only a resolved spelling keeps the default usable there. The distinct
    # subtree and invoker ownership properties are unchanged.
    assert DEFAULT_WORKSPACE_DIR == os.path.realpath(
        "/tmp/.empiroar/workflows/subprocess-workspaces"
    )
    invoker = _invoker()
    assert invoker.workspace_dir == DEFAULT_WORKSPACE_DIR


@requires_posix
def test_real_submission_through_the_default_workspace_succeeds() -> None:
    """The default workspace must hold a real child on supported hosts,
    including macOS where /tmp is itself a symlink; only the resolved default
    makes the no-follow walk succeed. The test removes its own run subtree
    afterwards — test hygiene, not invoker behavior, since the invoker by
    design never deletes workspaces."""
    invoker = SubprocessInvoker(empiroar_binary=sys.executable)
    run_id = uuid.uuid4().hex
    handle = invoker.submit(
        _command("default-workspace-step", _CHILD_SUCCESS), _context(run_id=run_id)
    )
    run_root = Path(DEFAULT_WORKSPACE_DIR) / run_id
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        step_dir = run_root / encode_step_key("default-workspace-step")
        stdout = (step_dir / "stdout.log").read_text(encoding="utf-8")
        assert stdout.splitlines()[0] == "stdout payload"
    finally:
        _force_cancel(invoker, handle)
        shutil.rmtree(run_root, ignore_errors=True)


def test_workspace_dir_is_keyword_only_normalized_and_never_created(
    tmp_path: Path,
) -> None:
    invoker = SubprocessInvoker(
        empiroar_binary=sys.executable, workspace_dir="relative-workspaces"
    )
    assert Path(invoker.workspace_dir).is_absolute()
    assert invoker.workspace_dir == os.path.abspath(
        os.path.expanduser("relative-workspaces")
    )
    # normalization is pure path arithmetic: construction never touches disk
    assert not Path(invoker.workspace_dir).exists()
    assert list(tmp_path.iterdir()) == []

    # workspace_dir is keyword-only, like the existing grace_seconds
    with pytest.raises(TypeError):
        SubprocessInvoker(  # type: ignore[call-arg]
            sys.executable, str(tmp_path / "positional")
        )


@pytest.mark.parametrize(
    "value",
    ["", None, 42, object()],
    ids=["empty", "none", "int", "object"],
)
def test_workspace_dir_rejects_invalid_values(tmp_path: Path, value: Any) -> None:
    with pytest.raises(InvalidConfigurationError, match="workspace_dir"):
        SubprocessInvoker(empiroar_binary=sys.executable, workspace_dir=value)
    assert list(tmp_path.iterdir()) == []


def test_to_config_is_non_secret_resolved_and_isolated(tmp_path: Path) -> None:
    invoker = _invoker(grace_seconds=2.5)
    config = invoker.to_config()
    assert set(config) == {
        "type",
        "empiroar_binary",
        "grace_seconds",
        "workspace_dir",
    }
    assert config["type"] == "SubprocessInvoker"
    json.dumps(config)  # every value must be a plain JSON scalar, not a secret blob
    assert str(tmp_path) not in json.dumps(config)

    mutated = dict(config)
    mutated["empiroar_binary"] = "tampered"
    assert invoker.to_config()["empiroar_binary"] == config["empiroar_binary"]


def test_config_round_trips_through_from_config_and_the_registry_decoder(
    tmp_path: Path,
) -> None:
    """A persisted config reconstructs exactly, by class and by registry.

    ``to_config()`` emits the stable ``"SubprocessInvoker"`` discriminator
    and the normalized workspace root, so the mapping is self-describing:
    both the concrete ``from_config`` classmethod and the closed registry
    decoder rebuild an invoker whose own ``to_config()`` reproduces the
    recorded mapping exactly.
    """
    invoker = SubprocessInvoker(
        empiroar_binary=sys.executable,
        grace_seconds=0.25,
        workspace_dir=tmp_path / "recorded-workspaces",
    )
    config = invoker.to_config()
    assert config["type"] == "SubprocessInvoker"
    json.dumps(config)  # the reconstructed form stays plain JSON

    restored = SubprocessInvoker.from_config(config)
    assert restored.to_config() == config
    assert restored.executable == invoker.executable
    assert restored.workspace_dir == invoker.workspace_dir

    via_registry = invoker_from_config(dict(config))
    assert isinstance(via_registry, SubprocessInvoker)
    assert via_registry.to_config() == config


def test_from_config_fails_clearly_when_the_recorded_executable_is_gone(
    tmp_path: Path,
) -> None:
    """A recorded machine-local executable that disappeared fails loudly.

    ``from_config`` reconstructs through the public constructor, which
    revalidates the executable eagerly, so a config recorded before the
    binary was removed (or on another host) is rejected with the
    constructor's own clear configuration error -- never silently, and
    never deferred to the first submission.
    """
    binary = tmp_path / "recorded-empiroar"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    config = dict(SubprocessInvoker(empiroar_binary=str(binary)).to_config())
    binary.unlink()

    with pytest.raises(InvalidConfigurationError, match="does not name a local file"):
        SubprocessInvoker.from_config(config)
    with pytest.raises(InvalidConfigurationError, match="does not name a local file"):
        invoker_from_config(config)


# --- launch, evidence, and logs ---


def test_argv_is_literal_without_shell_interpolation(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    tokens = ("echo $(launchd)", "a;b;c", "*.txt", "$HOME", 'quoted "value"')
    handle = invoker.submit(_command("step", _CHILD_ECHO_ARGV, *tokens), _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        stdout = (_step_workspace(tmp_path) / "stdout.log").read_text(encoding="utf-8")
        assert stdout.strip() == "|".join(tokens)
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_child_owns_its_session_and_process_group(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(_command("step", _CHILD_SESSION_FACTS), _context())
    try:
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert os.getpgid(child_pid) == child_pid  # observed while alive
        # the invoker retains that group id from the running child, before a
        # later cancellation could ever inspect it post-exit
        assert handle._owned_group_id() == child_pid
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        lines = (
            (_step_workspace(tmp_path) / "stdout.log")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        assert lines == ["True", "True"]
    finally:
        _force_cancel(invoker, handle)


def test_explicit_cwd_and_env_are_overlaid_on_ambient_at_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORKFLOWS_CMD_MARKER", "from-ambient")
    monkeypatch.setenv("WORKFLOWS_AMBIENT_MARKER", "from-ambient")
    command = _command(
        "step", _CHILD_CWD_ENV, env={"WORKFLOWS_CMD_MARKER": "from-command"}
    )
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(command, _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        lines = (
            (_step_workspace(tmp_path) / "stdout.log")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        assert lines[0] == str(_step_workspace(tmp_path))  # explicit cwd wins
        # explicit command value shadows the same-named ambient value, while
        # an ambient-only name still inherits
        assert lines[1:] == ["from-command", "from-ambient"]
        # the invoker never mutates or folds ambient state into the command
        assert command.env == {"WORKFLOWS_CMD_MARKER": "from-command"}
        assert "WORKFLOWS_AMBIENT_MARKER" not in command.env
    finally:
        _force_cancel(invoker, handle)


def test_success_records_pid_log_locations_timestamps_and_closed_handles(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(_command("step", _CHILD_SUCCESS), _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.exit_code == 0
        assert result.termination_signal is None
        assert result.error is None
        assert result.backend_id is None

        stdout_path = _step_workspace(tmp_path) / "stdout.log"
        stderr_path = _step_workspace(tmp_path) / "stderr.log"
        assert result.stdout_location == str(stdout_path)
        assert result.stderr_location == str(stderr_path)
        lines = stdout_path.read_text(encoding="utf-8").splitlines()
        assert lines[:2] == ["stdout payload", str(handle.process_id)]
        assert "stderr payload" in stderr_path.read_text(encoding="utf-8")

        assert result.started_at is not None and result.started_at.tzinfo is not None
        assert result.finished_at is not None and result.finished_at.tzinfo is not None
        assert result.finished_at >= result.started_at

        # executor-facing identity only; no request internals or Popen visible
        assert [n for n in dir(handle) if not n.startswith("_")] == [
            "backend_id",
            "process_id",
        ]
        assert handle.backend_id is None

        # parent log handles are closed along the success path
        assert _log_files_closed(handle)

        # the invoker wrote only its encoded run/step tree under the
        # configured workspace root; no workflow state material exists
        written = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
        assert written == {
            Path(TEST_RUN_ID),
            Path(TEST_RUN_ID) / "step",
            Path(TEST_RUN_ID) / "step" / "stdout.log",
            Path(TEST_RUN_ID) / "step" / "stderr.log",
        }
        assert not (tmp_path / "run.json").exists()
    finally:
        _force_cancel(invoker, handle)


def test_positive_exit_code_is_a_failed_result(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(_command("step", _CHILD_EXIT_7), _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.FAILED
        assert result.exit_code == 7
        assert result.termination_signal is None
        assert result.stdout_location == str(_step_workspace(tmp_path) / "stdout.log")
        assert result.stderr_location == str(_step_workspace(tmp_path) / "stderr.log")
        assert _log_files_closed(handle)  # closure holds on the nonzero path
    finally:
        _force_cancel(invoker, handle)


def test_signal_death_maps_a_negative_returncode_to_the_signal(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(_command("step", _CHILD_SIGKILL), _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.FAILED
        assert result.exit_code is None
        assert result.termination_signal == signal.SIGKILL
        assert _log_files_closed(handle)  # closure holds on the signal path
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_startup_failure_closes_the_parent_log_descriptors(tmp_path: Path) -> None:
    if not Path("/dev/fd").is_dir():
        pytest.skip("/dev/fd is unavailable for descriptor inspection")
    invoker = _invoker(workspace_dir=tmp_path)
    # A failed launch never yields a handle to inspect, so the descriptor
    # table itself is the evidence: no open fd may still point at the step
    # logs after OSError propagates. Each attempt reserves a fresh step
    # workspace under the shared run parent; repeating the failure across
    # distinct steps multiplies any leak, making a regression obvious
    # instead of borderline.
    for index in range(5):
        command = ToolCommand(
            step_key=f"step-{index}",
            argv=(str(tmp_path / "no-such-executable"),),
            env={},
        )
        with pytest.raises(OSError):
            invoker.submit(command, _context())
    assert _open_fds_under(tmp_path) == []


def test_startup_failure_raises_after_opening_and_closing_empty_logs(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    command = ToolCommand(
        step_key="step",
        argv=(str(tmp_path / "no-such-executable"),),
        env={},
    )
    with pytest.raises(OSError):
        invoker.submit(command, _context())

    # logs were opened before launch and remain as empty evidence locations
    stdout_path = _step_workspace(tmp_path) / "stdout.log"
    stderr_path = _step_workspace(tmp_path) / "stderr.log"
    assert stdout_path.is_file() and stdout_path.stat().st_size == 0
    assert stderr_path.is_file() and stderr_path.stat().st_size == 0
    written = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
    assert written == {
        Path(TEST_RUN_ID),
        Path(TEST_RUN_ID) / "step",
        Path(TEST_RUN_ID) / "step" / "stdout.log",
        Path(TEST_RUN_ID) / "step" / "stderr.log",
    }


@requires_posix
def test_popen_value_error_closes_parent_log_descriptors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not Path("/dev/fd").is_dir():
        pytest.skip("/dev/fd is unavailable for descriptor inspection")
    invoker = _invoker(workspace_dir=tmp_path)

    def reject_launch(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("injected Popen validation failure")

    monkeypatch.setattr(subprocess, "Popen", reject_launch)
    for index in range(5):
        with pytest.raises(ValueError, match="injected"):
            invoker.submit(_command(f"step-{index}", _CHILD_SUCCESS), _context())
    assert _open_fds_under(tmp_path) == []


@requires_posix
def test_repeated_successful_reservations_close_the_run_parent_descriptor(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    # Every reservation returns exactly one open step descriptor; the shared
    # root and run-parent descriptors it opened internally must all be closed
    # again before returning. The live descriptor count is the evidence
    # (macOS /dev/fd readlink cannot resolve directory fds), so the held count
    # may only grow by the number of returned descriptors, and closing them
    # must restore the baseline. Repeating across distinct steps multiplies a
    # leak so a regression is obvious instead of borderline.
    process = psutil.Process(os.getpid())
    baseline = process.num_fds()
    descriptors = [
        invoker._reserve_step_workspace(TEST_RUN_ID, encode_step_key(f"step-{index}"))
        for index in range(10)
    ]
    assert process.num_fds() - baseline == len(descriptors)
    for descriptor in descriptors:
        os.close(descriptor)
    assert process.num_fds() == baseline


@requires_posix
def test_repeated_successful_submissions_close_every_workspace_descriptor(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    process = psutil.Process(os.getpid())
    # One warm-up submission absorbs the one-time root/run-parent creation;
    # the baseline then reflects a fully initialized workspace, so subsequent
    # successful submissions must not move the descriptor count at all.
    handle = invoker.submit(_command("warm-up", _CHILD_SUCCESS), _context())
    try:
        assert _await_terminal(invoker, handle).status is InvocationStatus.SUCCEEDED
    finally:
        _force_cancel(invoker, handle)
    baseline = process.num_fds()
    for index in range(8):
        handle = invoker.submit(_command(f"step-{index}", _CHILD_SUCCESS), _context())
        try:
            result = _await_terminal(invoker, handle)
            assert result.status is InvocationStatus.SUCCEEDED
        finally:
            _force_cancel(invoker, handle)
    assert process.num_fds() == baseline
    assert _open_fds_under(tmp_path) == []


@pytest.mark.parametrize(
    "command",
    [
        ToolCommand(step_key="step", argv=(sys.executable, "bad\x00token"), env={}),
        ToolCommand(step_key="step", argv=(sys.executable,), env={"BAD\x00NAME": "x"}),
        ToolCommand(
            step_key="step", argv=(sys.executable,), env={"NAME": "bad\x00value"}
        ),
    ],
    ids=["argv", "env-name", "env-value"],
)
def test_embedded_nul_is_rejected_before_log_creation(
    tmp_path: Path, command: ToolCommand
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    with pytest.raises(InvalidConfigurationError, match="NUL"):
        invoker.submit(command, _context())
    # validation precedes filesystem effects: the configured workspace root
    # was never even opened, so nothing exists beneath it
    assert list(tmp_path.iterdir()) == []


def test_empty_argv_is_rejected_before_creating_logs(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    with pytest.raises(InvalidConfigurationError, match="argv"):
        invoker.submit(ToolCommand(step_key="step", argv=(), env={}), _context())
    assert list(tmp_path.iterdir()) == []


def test_submit_rejects_a_malformed_or_missing_run_id_before_filesystem_effects(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    for bad_run_id in ("run-1", "A" * 32, "a" * 31, "a" * 33, "", 42, None):
        with pytest.raises(InvalidConfigurationError, match="32 lowercase hexadecimal"):
            invoker.submit(_command("step", _CHILD_SUCCESS), _context(bad_run_id))  # type: ignore[arg-type]
    # a context that is not an InvocationContext at all fails the same way,
    # before the workspace root is touched
    with pytest.raises(InvalidConfigurationError, match="32 lowercase hexadecimal"):
        invoker.submit(_command("step", _CHILD_SUCCESS), object())  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


# --- workspace ownership, layout, and collisions ---


def test_encoded_step_keys_share_the_run_parent_with_distinct_workspaces(
    tmp_path: Path,
) -> None:
    """Separate steps produce `<root>/<run>/<encoded-step-key>/{stdout,stderr}.log`.

    Step keys needing encoding (a space and a slash) are derived through the
    same ``encode_step_key`` the state layer uses, and sibling steps safely
    share one run parent without touching each other's evidence.
    """
    invoker = _invoker(workspace_dir=tmp_path)
    keys = ("k-with-space", "k/with-slash")
    handle_a = invoker.submit(_command(keys[0], _CHILD_SUCCESS), _context())
    handle_b = invoker.submit(_command(keys[1], _CHILD_EXIT_7), _context())
    try:
        assert _await_terminal(invoker, handle_a).status is InvocationStatus.SUCCEEDED
        assert _await_terminal(invoker, handle_b).status is InvocationStatus.FAILED

        run_dir = tmp_path / TEST_RUN_ID
        assert run_dir.is_dir()
        assert {entry.name for entry in run_dir.iterdir()} == {
            encode_step_key(keys[0]),
            encode_step_key(keys[1]),
        }
        for key in keys:
            workspace = run_dir / encode_step_key(key)
            assert workspace.is_dir()
            assert (workspace / "stdout.log").is_file()
            assert (workspace / "stderr.log").is_file()
        # encoded names never carry the raw separator characters
        assert "/" not in encode_step_key(keys[1])
        assert " " not in encode_step_key(keys[0])
    finally:
        _force_cancel(invoker, handle_a, handle_b)


def test_distinct_run_ids_share_only_the_configured_root(tmp_path: Path) -> None:
    """Two runs under one root get two run parents with isolated evidence."""
    invoker = _invoker(workspace_dir=tmp_path)
    run_a = "a" * 32
    run_b = "b" * 32
    handle_a = invoker.submit(_command("step", _CHILD_SUCCESS), _context(run_a))
    handle_b = invoker.submit(_command("step", _CHILD_SUCCESS), _context(run_b))
    try:
        assert _await_terminal(invoker, handle_a).status is InvocationStatus.SUCCEEDED
        assert _await_terminal(invoker, handle_b).status is InvocationStatus.SUCCEEDED
        assert (tmp_path / run_a / "step" / "stdout.log").is_file()
        assert (tmp_path / run_b / "step" / "stdout.log").is_file()
        written = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
        assert written == {
            Path(run_a),
            Path(run_a) / "step",
            Path(run_a) / "step" / "stdout.log",
            Path(run_a) / "step" / "stderr.log",
            Path(run_b),
            Path(run_b) / "step",
            Path(run_b) / "step" / "stdout.log",
            Path(run_b) / "step" / "stderr.log",
        }
    finally:
        _force_cancel(invoker, handle_a, handle_b)


def test_duplicate_step_submission_has_exactly_one_workspace_owner(
    tmp_path: Path,
) -> None:
    """The reserved step directory is an ownership boundary, never overwrite."""
    invoker = _invoker(workspace_dir=tmp_path / "workspaces")
    marker = tmp_path / "winner.marker"
    command = _command("dup", _CHILD_MARKER_THEN_EXIT, str(marker))
    handle = invoker.submit(command, _context())
    try:
        assert _wait_for(marker.is_file)  # the owner really launched its child
        with pytest.raises(InternalError, match="duplicate submission"):
            invoker.submit(command, _context())
        # the winner completes normally; the loser changed no evidence
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        workspace = tmp_path / "workspaces" / TEST_RUN_ID / encode_step_key("dup")
        assert (workspace / "stdout.log").is_file()
        assert (workspace / "stderr.log").is_file()
    finally:
        _force_cancel(invoker, handle)


def test_concurrent_duplicate_submission_yields_one_owner_and_one_internal_error(
    tmp_path: Path,
) -> None:
    """Concurrent reservation of one step directory races to a single owner.

    The atomic ``mkdir`` is the reservation point: exactly one submitter
    receives a running handle, and the loser raises ``InternalError`` without
    launching a second child or touching the winner's logs.
    """
    invoker = _invoker(workspace_dir=tmp_path)
    command = _command("dup", _CHILD_SUCCESS)
    handles: list[Any] = []
    errors: list[BaseException] = []
    gate = threading.Barrier(2)

    def submit_once() -> None:
        gate.wait()
        try:
            handles.append(invoker.submit(command, _context()))
        except BaseException as exc:  # surfaced by the assertions below
            errors.append(exc)

    threads = [threading.Thread(target=submit_once) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert all(not thread.is_alive() for thread in threads)
    assert len(handles) + len(errors) == 2
    assert len(handles) == 1  # exactly one owner
    assert len(errors) == 1
    assert isinstance(errors[0], InternalError)
    handle = handles[0]
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        # only the winner's two logs exist; the loser created no evidence
        workspace = _step_workspace(tmp_path, "dup")
        assert sorted(entry.name for entry in workspace.iterdir()) == [
            "stderr.log",
            "stdout.log",
        ]
    finally:
        _force_cancel(invoker, handle)


def test_existing_step_workspace_is_never_reused_or_truncated(
    tmp_path: Path,
) -> None:
    """Foreign evidence in an already-owned step directory stays untouched."""
    invoker = _invoker(workspace_dir=tmp_path)
    workspace = _step_workspace(tmp_path, "step")
    workspace.mkdir(parents=True)
    (workspace / "stdout.log").write_text("foreign stdout", encoding="utf-8")
    (workspace / "stderr.log").write_text("foreign stderr", encoding="utf-8")
    (workspace / "marker.txt").write_text("foreign marker", encoding="utf-8")

    with pytest.raises(InternalError):
        invoker.submit(_command("step", _CHILD_SUCCESS), _context())

    assert (workspace / "stdout.log").read_text(encoding="utf-8") == "foreign stdout"
    assert (workspace / "stderr.log").read_text(encoding="utf-8") == "foreign stderr"
    assert (workspace / "marker.txt").read_text(encoding="utf-8") == "foreign marker"


def test_run_component_must_be_a_real_directory(tmp_path: Path) -> None:
    """A file squatting on the run-parent component fails closed."""
    root = tmp_path / "workspaces"
    run_component = root / TEST_RUN_ID
    run_component.parent.mkdir(parents=True)
    run_component.write_text("not a directory", encoding="utf-8")
    invoker = _invoker(workspace_dir=root)
    with pytest.raises(InternalError):
        invoker.submit(_command("step", _CHILD_SUCCESS), _context())
    assert run_component.read_text(encoding="utf-8") == "not a directory"


def test_symlinked_workspace_components_fail_closed(tmp_path: Path) -> None:
    """The descriptor walk refuses symlink components rather than following."""
    real_root = tmp_path / "real-workspaces"
    real_root.mkdir()
    link = tmp_path / "workspaces-link"
    link.symlink_to(real_root, target_is_directory=True)
    invoker = _invoker(workspace_dir=link)
    with pytest.raises(InternalError):
        invoker.submit(_command("step", _CHILD_SUCCESS), _context())
    assert list(real_root.iterdir()) == []  # nothing was created through the link


def test_workspace_evidence_never_lands_inside_a_state_directory(
    tmp_path: Path,
) -> None:
    """Local workspace paths derive only from the configured workspace root.

    The invoker has no state-directory input: every produced path lives
    under its own root's encoded run/step tree, and no run.json, steps/, or
    state-root structure is ever authored.
    """
    from empiroar.workflows.state import DEFAULT_STATE_DIR

    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(_command("step", _CHILD_SUCCESS), _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.stdout_location is not None
        assert result.stderr_location is not None
        assert DEFAULT_STATE_DIR not in result.stdout_location
        assert DEFAULT_STATE_DIR not in result.stderr_location
        written = {p.relative_to(tmp_path) for p in tmp_path.rglob("*")}
        workspace = Path(TEST_RUN_ID) / "step"
        assert written == {
            Path(TEST_RUN_ID),
            workspace,
            workspace / "stdout.log",
            workspace / "stderr.log",
        }
        assert not (tmp_path / "run.json").exists()
        assert not (tmp_path / "steps").exists()
    finally:
        _force_cancel(invoker, handle)


# --- polling, results, and idempotency ---


def test_poll_and_result_are_idempotent_across_the_terminal_boundary(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    release = tmp_path / "release"
    child = (
        "import pathlib, sys, time\n"
        "while not pathlib.Path(sys.argv[1]).exists():\n"
        "    time.sleep(0.01)\n"
    )
    handle = invoker.submit(_command("step", child, str(release)), _context())
    try:
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        assert invoker.result(handle) is None

        release.touch()
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        assert invoker.result(handle) is result  # one cached evidence object
        invoker.cancel(handle)  # cancelling a completed child changes nothing
        assert invoker.result(handle) is result
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
    finally:
        _force_cancel(invoker, handle)


def test_foreign_and_unknown_handles_are_rejected(tmp_path: Path) -> None:
    invoker_a = _invoker(workspace_dir=tmp_path)
    invoker_b = _invoker(workspace_dir=tmp_path)
    handle = invoker_a.submit(_command("step", _CHILD_SLEEP_THEN_EXIT), _context())
    try:
        for caller in (
            lambda: invoker_b.poll(handle),
            lambda: invoker_b.result(handle),
            lambda: invoker_b.cancel(handle),
        ):
            with pytest.raises(ValueError, match="owned by"):
                caller()
        with pytest.raises(ValueError, match="owned by"):
            invoker_a.poll(cast(Any, object()))
    finally:
        _force_cancel(invoker_a, handle)


# --- cancellation and cleanup (POSIX process groups) ---


@requires_posix
def test_graceful_cancel_terminates_the_child_process_group(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    pid_file = tmp_path / "grandchild.pid"
    handle = invoker.submit(
        _command("step", _CHILD_SPAWN_GRANDCHILD, str(pid_file)), _context()
    )
    try:
        grand_pid = _read_pid_file(pid_file)
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _is_alive(child_pid)
        assert _is_alive(grand_pid)
        assert os.getpgid(child_pid) == child_pid  # the owned group is led by the child

        invoker.cancel(handle)
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert result.termination_signal == signal.SIGTERM
        assert result.exit_code is None
        # neither the tested child nor its grandchild survives; the direct
        # child is reaped (evidence recorded) rather than parked as a zombie
        assert _wait_pid_gone(child_pid)
        assert _wait_pid_gone(grand_pid)
        assert handle._reaped_returncode() == -signal.SIGTERM
        assert _log_files_closed(handle)

        reaped = handle._reaped_returncode()
        invoker.cancel(handle, force=True)  # repeated cancellation changes nothing
        assert invoker.result(handle) is result
        assert handle._reaped_returncode() == reaped
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_grace_escalates_to_sigkill_when_the_child_ignores_sigterm(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path, grace_seconds=0.4)
    pid_file = tmp_path / "grandchild.pid"
    handle = invoker.submit(
        _command("step", _CHILD_SPAWN_GRANDCHILD_IGNORING_TERM, str(pid_file)),
        _context(),
    )
    try:
        grand_pid = _read_pid_file(pid_file)
        assert _is_alive(grand_pid)
        started = time.monotonic()
        invoker.cancel(handle)
        elapsed = time.monotonic() - started

        result = invoker.result(handle)
        assert result is not None
        assert result.termination_signal == signal.SIGKILL
        assert elapsed >= 0.3  # the bounded grace period elapsed before SIGKILL
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _wait_pid_gone(child_pid)
        assert _wait_pid_gone(grand_pid)
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_forced_cancel_skips_the_grace_period(tmp_path: Path) -> None:
    invoker = _invoker(workspace_dir=tmp_path, grace_seconds=5.0)
    pid_file = tmp_path / "grandchild.pid"
    handle = invoker.submit(
        _command("step", _CHILD_SPAWN_GRANDCHILD_IGNORING_TERM, str(pid_file)),
        _context(),
    )
    try:
        grand_pid = _read_pid_file(pid_file)
        assert _is_alive(grand_pid)
        started = time.monotonic()
        invoker.cancel(handle, force=True)
        elapsed = time.monotonic() - started

        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert result.termination_signal == signal.SIGKILL
        assert elapsed < 2.0  # no grace wait despite grace_seconds=5.0
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _wait_pid_gone(child_pid)
        assert _wait_pid_gone(grand_pid)
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_cancel_keeps_waiting_when_the_parent_dies_but_descendants_survive(
    tmp_path: Path,
) -> None:
    """Regression: SIGTERM kills the parent while its grandchild ignores it.

    ``cancel`` must not return merely because the direct child exited and was
    reaped; the retained process group is monitored independently through the
    grace period, and the surviving group is SIGKILL'ed. The direct child's
    actual terminal evidence -- death by SIGTERM -- is preserved even though
    the later SIGKILL cleared its descendants.
    """
    invoker = _invoker(workspace_dir=tmp_path, grace_seconds=0.4)
    pid_file = tmp_path / "grandchild.pid"
    ready_marker = tmp_path / "grandchild-ready"
    grand_pid: int | None = None
    handle = invoker.submit(
        _command(
            "step",
            _CHILD_PARENT_DIES_ON_TERM_GRANDCHILD_IGNORES,
            str(pid_file),
            str(ready_marker),
        ),
        _context(),
    )
    try:
        grand_pid = _read_pid_file(pid_file)
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _is_alive(child_pid)
        assert _is_alive(grand_pid)
        assert os.getpgid(child_pid) == child_pid  # group inspected while running
        assert handle._owned_group_id() == child_pid  # retained, not re-derived

        started = time.monotonic()
        invoker.cancel(handle)
        elapsed = time.monotonic() - started

        # the group outlived the parent's SIGTERM death, so the grace period
        # elapsed before SIGKILL cleared the ignoring grandchild
        assert elapsed >= 0.3
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        # actual direct-child evidence wins over the escalation signal
        assert result.termination_signal == signal.SIGTERM
        assert result.exit_code is None
        assert handle._reaped_returncode() == -signal.SIGTERM
        assert _wait_pid_gone(child_pid)
        assert _wait_pid_gone(grand_pid)  # the ignoring descendant is gone too
        assert _log_files_closed(handle)

        reaped = handle._reaped_returncode()
        invoker.cancel(handle, force=True)  # repeated cancellation changes nothing
        assert invoker.result(handle) is result
        assert handle._reaped_returncode() == reaped
    finally:
        _force_cancel(
            invoker, handle, extra_pids=(grand_pid,) if grand_pid is not None else ()
        )


@requires_posix
def test_cancel_preserves_a_terminal_result_won_before_signal_delivery(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    marker = tmp_path / "ready"
    handle = invoker.submit(
        _command("step", _CHILD_MARKER_THEN_EXIT, str(marker)), _context()
    )
    original_signal_tree = invoker._signal_owned_tree

    def finish_before_signal(handle_: Any, signum: int) -> bool:
        handle_._wait_child()
        return original_signal_tree(handle_, signum)

    setattr(invoker, "_signal_owned_tree", finish_before_signal)
    try:
        assert _wait_for(marker.is_file)
        invoker.cancel(handle)
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.exit_code == 0
        assert result.termination_signal is None
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_grace_wait_of_one_handle_never_blocks_another_handle(
    tmp_path: Path,
) -> None:
    """Regression: one handle's grace wait must not serialize the invoker.

    Gracefully cancelling a SIGTERM-ignoring tree holds the grace period
    before SIGKILL, but that wait belongs to the one invocation: poll/result
    and a concurrent force cancel on a different handle must return promptly,
    well below the first grace, rather than queueing behind it on a single
    invoker-wide lifecycle lock.
    """
    invoker = _invoker(workspace_dir=tmp_path, grace_seconds=1.0)
    pid_file_a = tmp_path / "grandchild-a.pid"
    handle_a = invoker.submit(
        _command("a", _CHILD_SPAWN_GRANDCHILD_IGNORING_TERM, str(pid_file_a)),
        _context(),
    )
    pid_file_b = tmp_path / "grandchild-b.pid"
    handle_b = invoker.submit(
        _command("b", _CHILD_SPAWN_GRANDCHILD_IGNORING_TERM, str(pid_file_b)),
        _context(),
    )
    grand_a: int | None = None
    grand_b: int | None = None
    try:
        grand_a = _read_pid_file(pid_file_a)
        grand_b = _read_pid_file(pid_file_b)
        assert _is_alive(grand_a)
        assert _is_alive(grand_b)

        # Record every signal the invoker delivers per direct child so the
        # test can deterministically wait until handle A's graceful cancel
        # has actually signalled and entered its grace wait.
        delivered: dict[int, list[int]] = {}
        original_signal_tree = invoker._signal_owned_tree

        def record_and_signal(handle_: Any, signum: int) -> bool:
            delivered.setdefault(handle_._direct_pid(), []).append(signum)
            return original_signal_tree(handle_, signum)

        setattr(invoker, "_signal_owned_tree", record_and_signal)

        errors: list[BaseException] = []

        def cancel_a_gracefully() -> None:
            try:
                invoker.cancel(handle_a)
            except BaseException as exc:  # surfaced by the errors assertion
                errors.append(exc)

        thread = threading.Thread(target=cancel_a_gracefully)
        thread.start()
        pid_a = handle_a.process_id
        assert isinstance(pid_a, int) and pid_a > 0
        assert _wait_for(lambda: signal.SIGTERM in delivered.get(pid_a, ()))

        # poll/result on the other handle must not wait out handle A's grace
        started = time.monotonic()
        status = invoker.poll(handle_b)
        poll_elapsed = time.monotonic() - started
        assert status is InvocationStatus.RUNNING
        assert poll_elapsed < 0.5  # well below the 1.0s grace A is waiting out
        assert invoker.result(handle_b) is None

        # a concurrent force cancel on the other handle skips its own wait
        # and must not queue behind handle A's grace wait either
        started = time.monotonic()
        invoker.cancel(handle_b, force=True)
        force_elapsed = time.monotonic() - started
        assert force_elapsed < 0.5
        assert thread.is_alive()  # A's graceful wait genuinely still runs

        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert errors == []

        result_a = invoker.result(handle_a)
        assert result_a is not None
        assert result_a.termination_signal == signal.SIGKILL
        result_b = invoker.result(handle_b)
        assert result_b is not None
        assert result_b.termination_signal == signal.SIGKILL
        for pid in (handle_a.process_id, handle_b.process_id, grand_a, grand_b):
            assert isinstance(pid, int) and pid > 0
            assert _wait_pid_gone(pid)
    finally:
        grand_pids = tuple(p for p in (grand_a, grand_b) if p is not None)
        _force_cancel(invoker, handle_a, handle_b, extra_pids=grand_pids)


@requires_posix
def test_concurrent_cancels_of_one_handle_stay_serialized_and_idempotent(
    tmp_path: Path,
) -> None:
    """Per-handle locking keeps same-handle operations serialized.

    Moving lifecycle synchronization from the invoker to each handle must
    not let two concurrent cancellations of the same handle race each other:
    both return, both observe the one cached terminal evidence object, and a
    later cancellation still changes nothing.
    """
    invoker = _invoker(workspace_dir=tmp_path, grace_seconds=5.0)
    pid_file = tmp_path / "grandchild.pid"
    handle = invoker.submit(
        _command("step", _CHILD_SPAWN_GRANDCHILD_IGNORING_TERM, str(pid_file)),
        _context(),
    )
    try:
        grand_pid = _read_pid_file(pid_file)
        assert _is_alive(grand_pid)

        errors: list[BaseException] = []

        def cancel_it() -> None:
            try:
                invoker.cancel(handle, force=True)
            except BaseException as exc:  # surfaced by the errors assertion
                errors.append(exc)

        threads = [threading.Thread(target=cancel_it) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        assert all(not thread.is_alive() for thread in threads)
        assert errors == []

        result = invoker.result(handle)
        assert result is not None
        assert result.termination_signal == signal.SIGKILL
        assert handle._reaped_returncode() == -signal.SIGKILL
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _wait_pid_gone(child_pid)
        assert _wait_pid_gone(grand_pid)

        reaped = handle._reaped_returncode()
        invoker.cancel(handle, force=True)  # repeated cancellation changes nothing
        assert invoker.result(handle) is result  # one cached evidence object
        assert handle._reaped_returncode() == reaped
    finally:
        _force_cancel(invoker, handle)


@requires_posix
def test_cancel_tolerates_the_child_exiting_between_poll_and_signal(
    tmp_path: Path,
) -> None:
    invoker = _invoker(workspace_dir=tmp_path)
    marker = tmp_path / "ready"
    handle = invoker.submit(
        _command("step", _CHILD_MARKER_THEN_EXIT, str(marker)), _context()
    )
    try:
        assert invoker.poll(handle) is InvocationStatus.RUNNING  # observed alive
        assert _wait_for(marker.exists)
        child_pid = handle.process_id
        assert isinstance(child_pid, int) and child_pid > 0
        assert _wait_zombie(child_pid)  # exited (unreaped) between poll and cancel

        invoker.cancel(handle)  # the vanished group must be tolerated
        result = invoker.result(handle)
        assert result is not None
        # successful evidence wins the race; cancellation does not overrule it
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.exit_code == 0
        assert result.termination_signal is None
        assert not psutil.pid_exists(child_pid)  # direct child was reaped
    finally:
        _force_cancel(invoker, handle)


# --- secrets ---


def test_ambient_secrets_are_not_persisted_by_commands_config_or_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORKFLOWS_SENTINEL_SECRET", "sentinel-0xsecret9f21")
    command = _command(
        "step",
        "import os; print(os.environ.get('WORKFLOWS_SENTINEL_SECRET', 'missing'))",
    )
    invoker = _invoker(workspace_dir=tmp_path)
    handle = invoker.submit(command, _context())
    try:
        result = _await_terminal(invoker, handle)
        assert result.status is InvocationStatus.SUCCEEDED
        # the ambient value only reaches the child at launch time ...
        stdout = (_step_workspace(tmp_path) / "stdout.log").read_text(encoding="utf-8")
        assert "sentinel-0xsecret9f21" in stdout
        # ... and is absent from every persisted-style surface
        assert "sentinel-0xsecret9f21" not in json.dumps(command.env)
        assert "sentinel-0xsecret9f21" not in json.dumps(dict(invoker.to_config()))
        assert "sentinel-0xsecret9f21" not in json.dumps(asdict(result), default=str)
        assert not (tmp_path / "run.json").exists()
    finally:
        _force_cancel(invoker, handle)
