"""Tests for the empiroar console script entrypoint."""

import signal
import subprocess
import sys
from collections.abc import Iterator
from importlib.metadata import version as dist_version
from unittest.mock import patch

import pytest

from empiroar.core import _cli
from empiroar.core._empiroar import run_cli


def test_run_cli_no_subcommand_returns_zero() -> None:
    old_argv = sys.argv
    try:
        sys.argv = ["empiroar"]
        assert run_cli() == 0
    finally:
        sys.argv = old_argv


def test_run_cli_unknown_subcommand_exits_nonzero() -> None:
    old_argv = sys.argv
    try:
        sys.argv = ["empiroar", "not-a-real-command"]
        assert run_cli() != 0
    finally:
        sys.argv = old_argv


def test_main_propagates_nonzero_exit_code() -> None:
    with patch.object(sys, "argv", ["empiroar", "gwas"]):
        with patch.object(_cli, "run_cli", return_value=2):
            with pytest.raises(SystemExit) as exc_info:
                _cli.main()
    assert exc_info.value.code == 2


@pytest.fixture
def restore_sigterm() -> Iterator[None]:
    original = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, original)


def test_sigterm_during_run_cli_exits_143_through_main(
    restore_sigterm: None,
) -> None:
    def fake_run_cli() -> int:
        signal.raise_signal(signal.SIGTERM)
        return 0

    with patch.object(sys, "argv", ["empiroar", "gwas"]):
        with patch.object(_cli, "run_cli", side_effect=fake_run_cli):
            with pytest.raises(SystemExit) as exc_info:
                _cli.main()
    assert exc_info.value.code == 143


def test_main_restores_previous_sigterm_handler_on_success(
    restore_sigterm: None,
) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with patch.object(sys, "argv", ["empiroar", "gwas"]):
        with patch.object(_cli, "run_cli", return_value=0):
            with pytest.raises(SystemExit):
                _cli.main()
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN


def test_main_restores_previous_sigterm_handler_when_run_cli_raises(
    restore_sigterm: None,
) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with patch.object(sys, "argv", ["empiroar", "gwas"]):
        with patch.object(_cli, "run_cli", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                _cli.main()
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN


def test_main_leaves_sigint_handler_untouched(restore_sigterm: None) -> None:
    before = signal.getsignal(signal.SIGINT)
    seen: list[object] = []

    def fake_run_cli() -> int:
        seen.append(signal.getsignal(signal.SIGINT))
        return 0

    with patch.object(sys, "argv", ["empiroar", "gwas"]):
        with patch.object(_cli, "run_cli", side_effect=fake_run_cli):
            with pytest.raises(SystemExit):
                _cli.main()
    assert seen == [before]
    assert signal.getsignal(signal.SIGINT) == before


def test_importing_the_cli_module_does_not_install_a_sigterm_handler() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import signal; before = signal.getsignal(signal.SIGTERM); "
            "import empiroar.core._cli; "
            "assert signal.getsignal(signal.SIGTERM) == before",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_main_handles_version_flag_without_invoking_run_cli() -> None:
    """`--version` / `-V` report the installed wheel version, not the Cargo one.

    The Rust binary embeds the Cargo spelling of the git-derived version
    (`0.2.4-dev.3+<hash>`). The installed command prints the wheel's PEP 440
    spelling (`0.2.4.dev3+<hash>`), which is the version a paper cites from
    `importlib.metadata`. On a tag both are the bare release. The entry point
    must answer version requests itself, including a flag that trails a
    subcommand.
    """
    with patch.object(_cli, "run_cli") as mock_run_cli:
        for argv in (
            ["empiroar", "--version"],
            ["empiroar", "-V"],
            ["empiroar", "gwas", "--version"],
        ):
            with patch.object(sys, "argv", argv):
                with pytest.raises(SystemExit) as exc_info:
                    _cli.main()
            assert exc_info.value.code == 0
    mock_run_cli.assert_not_called()


def test_version_flag_after_separator_is_not_a_version_request() -> None:
    """After `--`, clap reads values — a literal `--version` there must pass through."""
    assert _cli._is_version_request(["gwas", "--", "--version"]) is False
    assert _cli._is_version_request(["--", "-V"]) is False


def test_is_version_request_scan() -> None:
    assert _cli._is_version_request(["--version"]) is True
    assert _cli._is_version_request(["-V"]) is True
    assert _cli._is_version_request(["gwas", "--threads", "4"]) is False
    assert _cli._is_version_request([]) is False


def test_main_version_output_matches_distribution_metadata(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch.object(sys, "argv", ["empiroar", "--version"]):
        with pytest.raises(SystemExit) as exc_info:
            _cli.main()
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"empiroar {dist_version('empiroar')}"


def test_installed_console_script_version_matches_distribution_metadata() -> None:
    """The installed `empiroar` command must report the wheel's own version.

    This is the regression test for the shipped artifact: the console script
    delegates to the Rust CLI, whose version comes from the static Cargo
    workspace version rather than the installed wheel's metadata.
    """
    for flag in ("--version", "-V"):
        result = subprocess.run(
            ["empiroar", flag],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert result.stdout.strip() == f"empiroar {dist_version('empiroar')}"


def test_empiroar_console_script_is_installed() -> None:
    result = subprocess.run(
        ["empiroar", "help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("empiROAR")
    assert "Bit Counting" not in result.stdout


@pytest.mark.parametrize("argv", [["empiroar"], ["empiroar", "help"]])
def test_usage_names_empiroar_not_the_interpreter(argv: list[str]) -> None:
    """Bare and `help` invocations name `empiroar`, not the process image.

    The console script is Python. Process argv0 is the interpreter, and a
    banner built from that path tells a Jupyter user to type
    ``.../bin/python3 <COMMAND>``. Help also must not size the rayon pool:
    that logs a thread-pool line into the banner.
    """
    result = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    usage = [line for line in result.stdout.splitlines() if "Usage:" in line]
    assert usage, result.stdout
    assert all(line.strip().startswith("Usage: empiroar") for line in usage)
    assert "python" not in "\n".join(usage)
    combined = result.stdout + result.stderr
    assert "Configured global thread pool" not in combined


def test_help_banner_lists_the_experimental_group() -> None:
    """`empiroar help` must not hide the prototype group.

    Top-level help is clap's command list. `experimental` is a real
    subcommand and its help text says the group is unstable.
    """
    result = subprocess.run(
        ["empiroar", "help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "experimental" in result.stdout
    assert "unstable" in result.stdout.lower()


def test_experimental_group_is_nested_and_advertises_its_instability() -> None:
    """The nested group is the CLI's gate: you cannot reach `mr` without typing it."""
    result = subprocess.run(
        ["empiroar", "experimental", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "mr" in result.stdout
    assert "mr" not in _top_level_command_names()


def _top_level_command_names() -> set[str]:
    """Top-level subcommand names as clap advertises them."""
    result = subprocess.run(
        ["empiroar", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    names: set[str] = set()
    in_commands = False
    for line in result.stdout.splitlines():
        if line.rstrip().endswith(":") and "ommand" in line:
            in_commands = True
            continue
        if in_commands:
            if not line.startswith(("  ", "\t")):
                if line.strip():
                    break
                continue
            head = line.strip().split()
            if head:
                names.add(head[0].rstrip(","))
    return names
