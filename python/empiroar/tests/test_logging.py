"""Tests for empiroar.core.logs.get_logger.

Covers the per-logger contract (explicit ``log_level`` override,
``ValueError`` for an invalid level, handler dedup, stderr emission, no
propagation) and the process-level integration: without a
per-logger override, ``get_logger`` resolves ``logging.level`` from
the process settings snapshot through the Rust resolver — explicit process
selection > ``EMPIROAR_LOG_LEVEL`` > the selected YAML document > ``INFO`` —
per call, without initializing any native resource.

Env/YAML-driven tests run in this process (monkeypatched ``os.environ`` is
the process environment the resolver captures); anything recording the
process-global selection (``configure_process_settings``) runs as a fresh
subprocess child, mirroring ``test_process_settings.py``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from empiroar.core.logs import get_logger
from empiroar.core.settings import ProcessSettingsError, inspect_process_settings

# Every environment input the resolver consults (mirrors
# test_process_settings.py) so in-process resolution is deterministic on any
# developer machine.
RESOLVER_ENV_INPUTS = (
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def scrub_resolver_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every resolver input so in-process resolution is deterministic."""
    for name in RESOLVER_ENV_INPUTS:
        monkeypatch.delenv(name, raising=False)


def write_settings(path: Path, body: str) -> str:
    """Write one settings document and return its string path."""
    path.write_text(body, encoding="utf-8")
    return str(path)


def child_env(**overrides: str | None) -> dict[str, str]:
    """A deterministic child environment: resolver inputs scrubbed, then set."""
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_child(
    tmp_path: Path, script: str, **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run one Python child script in a fresh interpreter.

    The child prints ``CHILD OK`` on success; assertion failures inside it
    surface as a nonzero exit with the traceback on stderr.
    """
    child = tmp_path / "child_script.py"
    child.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


# ---------------------------------------------------------------------------
# Historic per-logger contract (unchanged by the settings integration)
# ---------------------------------------------------------------------------


def test_get_logger_default_name() -> None:
    logger = get_logger()
    assert logger.name == "empiroar"


def test_get_logger_custom_name() -> None:
    logger = get_logger("empiroar.results.arrow")
    assert logger.name == "empiroar.results.arrow"


def test_get_logger_default_level_is_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMPIROAR_LOG_LEVEL", raising=False)
    logger = get_logger("empiroar.test.default_level")
    assert logger.level == logging.INFO


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("TRACE", logging.DEBUG),
        ("info", logging.INFO),
        ("WARNING", logging.WARNING),
        ("error", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("FaTaL", logging.CRITICAL),
    ],
)
def test_get_logger_respects_env_level(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    expected: int,
) -> None:
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", env_value)
    logger = get_logger("empiroar.test.env_level")
    assert logger.level == expected
    assert logger.handlers[0].level == expected


def test_get_logger_invalid_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "verbose")
    with pytest.raises(ValueError, match="EMPIROAR_LOG_LEVEL"):
        get_logger("empiroar.test.invalid_env")


def test_get_logger_empty_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # An empty EMPIROAR_LOG_LEVEL is a rejected value, not "unset" — the same
    # ValueError contract as an invalid spelling.
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "")
    with pytest.raises(ValueError, match="EMPIROAR_LOG_LEVEL"):
        get_logger("empiroar.test.empty_env")


def test_get_logger_invalid_explicit_override_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "DEBUG")
    with pytest.raises(ValueError, match="EMPIROAR_LOG_LEVEL"):
        get_logger("empiroar.test.invalid_override", log_level="verbose")


def test_get_logger_does_not_duplicate_handlers() -> None:
    name = "empiroar.test.dedup_handlers"
    first = get_logger(name)
    second = get_logger(name)
    assert first is second
    assert len(first.handlers) == 1


def test_get_logger_emits_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "INFO")
    logger = get_logger("empiroar.test.emit")
    logger.info("empiroar logging smoke")
    captured = capsys.readouterr()
    assert "empiroar logging smoke" in captured.err
    assert "[INFO]" in captured.err
    assert captured.out == ""


def test_get_logger_does_not_propagate() -> None:
    logger = get_logger("empiroar.test.no_propagate")
    assert logger.propagate is False


# ---------------------------------------------------------------------------
# Process snapshot resolution
# ---------------------------------------------------------------------------


def test_get_logger_reads_python_level_from_selected_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A settings document selected through the environment contributes
    # logging.level, shared with Rust logging.
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nlogging:\n  level: DEBUG\n",
    )
    monkeypatch.setenv("EMPIROAR_SETTINGS_FILE", settings)
    logger = get_logger("empiroar.test.yaml_level")
    assert logger.level == logging.DEBUG
    assert logger.handlers[0].level == logging.DEBUG


def test_get_logger_env_level_beats_yaml_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Layering per field: env(EMPIROAR_LOG_LEVEL) > YAML > INFO default.
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nlogging:\n  level: DEBUG\n",
    )
    monkeypatch.setenv("EMPIROAR_SETTINGS_FILE", settings)
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "WARNING")
    logger = get_logger("empiroar.test.env_beats_yaml")
    assert logger.level == logging.WARNING


def test_get_logger_notset_is_only_a_per_logger_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "NOTSET")
    with pytest.raises(ValueError, match="EMPIROAR_LOG_LEVEL"):
        get_logger("empiroar.test.notset.invalid")
    logger = get_logger("empiroar.test.notset", log_level="NOTSET")
    assert logger.level == logging.NOTSET
    assert logger.handlers[0].level == logging.NOTSET


def test_get_logger_ignores_removed_level_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Removed logging inputs are ignored by both output paths.
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("EMPIROAR_RUST_LOG", "debug")
    monkeypatch.setenv("RUST_LOG", "debug")
    logger = get_logger("empiroar.test.rust_separation")
    assert logger.level == logging.INFO


def test_get_logger_sees_env_changes_on_later_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nothing is frozen at import: each call re-resolves, and an existing
    # logger object is re-leveled in place.
    scrub_resolver_env(monkeypatch)
    name = "empiroar.test.later_calls"
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "INFO")
    first = get_logger(name)
    assert first.level == logging.INFO
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "ERROR")
    second = get_logger(name)
    assert second is first
    assert second.level == logging.ERROR
    assert second.handlers[0].level == logging.ERROR


def test_get_logger_explicit_override_beats_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "DEBUG")
    logger = get_logger("empiroar.test.override", log_level="CRITICAL")
    assert logger.level == logging.CRITICAL


def test_get_logger_defers_a_missing_selected_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A parent may select a file intended only for a future child process.
    # Logger-only resolution therefore defers the missing path; full inspect,
    # configure, and run preflight still reject it by name.
    scrub_resolver_env(monkeypatch)
    missing = str(tmp_path / "does-not-exist.yaml")
    monkeypatch.setenv("EMPIROAR_SETTINGS_FILE", missing)
    logger = get_logger("empiroar.test.missing_file")
    assert logger.level == logging.INFO


def test_get_logger_names_an_invalid_yaml_python_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nlogging:\n  level: LOUD\n",
    )
    monkeypatch.setenv("EMPIROAR_SETTINGS_FILE", settings)
    with pytest.raises(ProcessSettingsError, match="level"):
        get_logger("empiroar.test.bad_yaml_level")


def test_get_logger_does_not_initialize_native_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The snapshot query is pure: a log file requested through the
    # environment is resolved (it would appear in an inspection) but never
    # created by get_logger — only the run preflight installs native logging.
    scrub_resolver_env(monkeypatch)
    log = tmp_path / "never-created.log"
    monkeypatch.setenv("EMPIROAR_LOG_FILE", str(log))
    logger = get_logger("empiroar.test.no_native_init")
    assert logger.level == logging.INFO
    assert not log.exists()


def test_get_logger_resolves_without_printing_warnings(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # An invalid removed alias is ignored silently, including at import time.
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("RUST_LOG", "empiroar=notalevel")
    logger = get_logger("empiroar.test.quiet_resolution")
    assert logger.level == logging.INFO
    captured = capfd.readouterr()
    assert captured.err == ""
    assert captured.out == ""


@pytest.mark.parametrize(
    ("unrelated_name", "unrelated_value"),
    [
        ("EMPIROAR_THREADS", "0"),
        ("EMPIROAR_LOG_FORMAT", "xml"),
        ("EMPIROAR_SETTINGS_FILE", "{missing_settings}"),
    ],
)
def test_unrelated_invalid_process_settings_do_not_break_import_time_loggers(
    tmp_path: Path,
    unrelated_name: str,
    unrelated_value: str,
) -> None:
    """Import-time loggers resolve only the applicable Python level.

    Args:
        tmp_path: Temporary directory used for the child script and missing
            settings-file path.
        unrelated_name: Process setting that a logger-only query must defer.
        unrelated_value: Invalid value for the unrelated process setting.
    """
    missing_settings = tmp_path / "child-process-settings.yaml"
    result = run_child(
        tmp_path,
        """
        import logging

        import empiroar.results
        import empiroar.workflows.context
        from empiroar.core.logs import get_logger

        logger = get_logger("empiroar.test.import_with_unrelated_invalid_setting")
        assert logger.level == logging.DEBUG
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL="DEBUG",
        **{
            unrelated_name: unrelated_value.format(
                missing_settings=str(missing_settings)
            )
        },
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


# ---------------------------------------------------------------------------
# The recorded process selection drives get_logger (fresh subprocess)
# ---------------------------------------------------------------------------


def test_get_logger_uses_the_configured_process_level(tmp_path: Path) -> None:
    # An explicit process selection drives get_logger: a logger
    # created before the configure keeps its identity, later calls see the
    # configured level (same object re-leveled, one handler, no propagation),
    # and the per-call override still wins over the recorded selection.
    result = run_child(
        tmp_path,
        """
        import logging

        from empiroar.core.logs import get_logger
        from empiroar.core.settings import configure_process_settings

        name = "empiroar.test.pre_configure"
        early = get_logger(name)
        assert early.level == logging.INFO

        configure_process_settings(log_level="DEBUG")
        later = get_logger(name)
        assert later is early
        assert later.level == logging.DEBUG
        assert later.handlers[0].level == logging.DEBUG
        assert len(later.handlers) == 1
        assert later.propagate is False

        override = get_logger(name, log_level="CRITICAL")
        assert override is early
        assert override.level == logging.CRITICAL
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_get_logger_selection_freezes_configure_time_env(tmp_path: Path) -> None:
    # The recorded selection carries the environment captured at configure
    # time: a later os.environ change does not leak into get_logger, matching
    # the run preflight's semantics for the same selection.
    result = run_child(
        tmp_path,
        """
        import logging
        import os

        from empiroar.core.logs import get_logger
        from empiroar.core.settings import configure_process_settings

        os.environ["EMPIROAR_LOG_LEVEL"] = "WARNING"
        configure_process_settings()
        os.environ["EMPIROAR_LOG_LEVEL"] = "ERROR"
        logger = get_logger("empiroar.test.frozen_env")
        assert logger.level == logging.WARNING
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout


def test_configure_relevels_existing_loggers_without_erasing_overrides(
    tmp_path: Path,
) -> None:
    result = run_child(
        tmp_path,
        """
        import logging
        from empiroar.core.logs import get_logger
        from empiroar.core.settings import configure_process_settings

        early = get_logger("empiroar.test.early")
        override = get_logger("empiroar.test.explicit", log_level="WARNING")
        manual = get_logger("empiroar.test.manual")
        manual.setLevel(logging.ERROR)
        configure_process_settings(log_level=" trace ")
        assert early.level == logging.DEBUG
        assert early.handlers[0].level == logging.DEBUG
        assert override.level == logging.WARNING
        assert manual.level == logging.ERROR
        # A later call without an override returns to process-managed logging.
        assert get_logger(override.name).level == logging.DEBUG
        assert get_logger(manual.name).level == logging.DEBUG
        assert get_logger("empiroar.test.new").level == logging.DEBUG
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr


def test_process_off_suppresses_existing_and_new_loggers_only(tmp_path: Path) -> None:
    result = run_child(
        tmp_path,
        """
        import logging
        from empiroar.core.logs import get_logger
        from empiroar.core.settings import configure_process_settings

        early = get_logger("empiroar.test.off.early")
        override = get_logger("empiroar.test.off.override", log_level="NOTSET")
        configure_process_settings(log_level="OFF")
        early.log(100, "MUST NOT APPEAR")
        get_logger("empiroar.test.off.new").critical("MUST NOT APPEAR")
        assert early.disabled
        assert not override.disabled
        assert override.level == logging.NOTSET
        assert logging.root.manager.disable == logging.NOTSET
        override.critical("OVERRIDE STILL WORKS")
        application = logging.getLogger("application.not.empiroar")
        application.addHandler(logging.StreamHandler())
        application.setLevel(logging.INFO)
        application.info("APPLICATION STILL WORKS")
        configure_process_settings(log_level="INFO")
        assert not early.disabled
        early.info("RESTORED")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "MUST NOT APPEAR" not in result.stderr
    assert "RESTORED" in result.stderr
    assert "OVERRIDE STILL WORKS" in result.stderr
    assert "APPLICATION STILL WORKS" in result.stderr


def test_failed_python_logger_refresh_keeps_prior_process_selection(
    tmp_path: Path,
) -> None:
    result = run_child(
        tmp_path,
        """
        import logging
        from empiroar.core.logs import get_logger
        from empiroar.core.settings import (
            configure_process_settings,
            effective_python_log_level,
        )

        class ApplicationLogger(logging.Logger):
            def setLevel(self, level):
                if level == logging.DEBUG:
                    raise ValueError("application logger refuses debug")
                super().setLevel(level)

        configure_process_settings(log_level="INFO")
        logging.setLoggerClass(ApplicationLogger)
        logger = get_logger("empiroar.test.failed_refresh")
        try:
            configure_process_settings(log_level="DEBUG")
        except ValueError as error:
            assert str(error) == "application logger refuses debug"
        else:
            raise AssertionError("expected the refresh to fail")
        assert effective_python_log_level() == "INFO"
        assert logger.level == logging.INFO
        configure_process_settings(log_level="WARNING")
        assert effective_python_log_level() == "WARNING"
        assert logger.level == logging.WARNING
        """,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("spelling", ["TRACE", " trace ", "OFF", "fatal", "wArN"])
def test_inspect_accepts_shared_log_level(spelling: str) -> None:
    snapshot = inspect_process_settings(log_level=spelling)
    assert snapshot.logging.level.source == "explicit"
    assert not hasattr(snapshot.logging, "rust_level")
    assert not hasattr(snapshot.logging, "python_level")
    assert not hasattr(snapshot, "warnings")


def test_logger_query_defers_unrelated_selected_yaml_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  threads: invalid\n"
        "logging:\n  level: TRACE\n  format: xml\n",
    )
    monkeypatch.setenv("EMPIROAR_SETTINGS_FILE", settings)
    logger = get_logger("empiroar.test.field_local")
    assert logger.level == logging.DEBUG
    with pytest.raises(ProcessSettingsError):
        inspect_process_settings()
