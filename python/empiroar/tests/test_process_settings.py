"""Typed process settings: inspect, configure, and the run preflight.

Covers the PyO3 settings view and its Python ``empiroar.core.settings`` wrapper:

- ``inspect_process_settings`` resolves a selected path plus typed explicit
  process fields against the captured environment through the Rust resolver
  only, with every effective value and source exposed -- including ``auto`` and
  an unset log file -- and initializes no resource.
- ``configure_process_settings`` records the explicit process selection for the
  first native run; a first run without it resolves the process env/file lazily.
- Every typed run (``config.run()``) preflights the settings before
  launching cancellable work: equivalent requests from different sources are
  idempotent, late conflicts fail by name before work, and ``run_cli``
  followed by a typed run shares the preflight.
- The global thread budget is checked, not first-wins: the
  first native run installs the pool at the resolved ``runtime.threads`` budget
  and remembers its source; an equal budget from any other source is
  idempotent, and a differing budget fails by name with both counts and both
  sources before any work.
- Python errors are named exceptions, never a process exit.

Inspect-only tests run in this process: ``inspect`` is pure, so it cannot
perturb the process-global resources other suites use. Anything that *applies*
settings (a run, a configure) is process-global, so those tests run as fresh
subprocess children, which isolates process-global state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from empiroar.dev.blas_policy import explicit_serial_blas_policy
from empiroar.core.settings import (
    ProcessSettings,
    ProcessSettingsError,
    inspect_process_settings,
)

# Every environment input the resolver consults (mirrors
# test_settings_inspection.py; the backend BLAS inputs are scrubbed too so the
# blas conflict check is inert on every developer machine).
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
    """Remove every resolver input so in-process inspection is deterministic."""
    for name in RESOLVER_ENV_INPUTS:
        monkeypatch.delenv(name, raising=False)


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


def write_settings(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Inspect: the pure typed view
# ---------------------------------------------------------------------------


def test_inspect_exposes_every_field_with_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    snapshot = inspect_process_settings()

    assert isinstance(snapshot, ProcessSettings)
    assert snapshot.quiet is False
    assert not hasattr(snapshot, "warnings")

    threads = snapshot.runtime.threads
    assert isinstance(threads.value, int) and threads.value >= 1
    assert threads.source == "default"
    storage = snapshot.runtime.storage_workers
    assert storage.value == threads.value
    assert storage.source == "derived"

    assert snapshot.blas.threads.value == "auto"
    assert snapshot.blas.threads.source == "default"

    assert snapshot.logging.level.value == "INFO"
    assert snapshot.logging.level.source == "default"
    assert snapshot.logging.format.value == "plain"
    assert snapshot.logging.format.source == "default"
    assert snapshot.logging.target.value == "stderr"
    assert snapshot.logging.target.source == "default"
    # An unset optional field is a value with a source, not an omission.
    assert snapshot.logging.file.value is None
    assert snapshot.logging.file.source == "default"


def test_inspect_to_dict_matches_the_cli_snapshot_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The typed view and `empiroar --show-effective-settings` render the same
    # resolution, so the Python surface cannot drift from the CLI contract.
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  threads: 3\nlogging:\n  level: warn\n",
    )
    snapshot = inspect_process_settings(settings_file=settings)
    cli = subprocess.run(
        ["empiroar", "--show-effective-settings", "--settings", settings],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(),
    )
    assert cli.returncode == 0, cli.stderr
    assert snapshot.to_dict() == json.loads(cli.stdout)


def test_inspect_layers_explicit_over_env_and_selected_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  storage_workers: 5\nblas:\n  threads: 4\n"
        "logging:\n  level: DEBUG\n",
    )
    monkeypatch.setenv("EMPIROAR_THREADS", "9")
    snapshot = inspect_process_settings(settings_file=settings, threads=7)

    # Explicit > env > YAML, per field.
    assert snapshot.runtime.threads.value == 7
    assert snapshot.runtime.threads.source == "explicit"
    assert snapshot.runtime.storage_workers.value == 5
    assert (
        snapshot.runtime.storage_workers.source
        == f"yaml({settings}, runtime.storage_workers)"
    )
    assert snapshot.blas.threads.value == 4
    assert snapshot.blas.threads.source == f"yaml({settings}, blas.threads)"
    assert snapshot.logging.level.value == "DEBUG"
    assert snapshot.logging.level.source == f"yaml({settings}, logging.level)"


def test_inspect_rejects_notset_as_a_process_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("EMPIROAR_LOG_LEVEL", "NOTSET")
    with pytest.raises(ProcessSettingsError, match="EMPIROAR_LOG_LEVEL"):
        inspect_process_settings()


def test_inspect_ignores_invalid_removed_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("RUST_LOG", "empiroar=notalevel")
    monkeypatch.setenv("EMPIROAR_RUST_LOG", "loud")
    monkeypatch.setenv("LOG_FORMAT", "xml")
    monkeypatch.setenv("LOG_TARGET", "invalid")
    snapshot = inspect_process_settings()
    assert snapshot.logging.level.value == "INFO"
    assert snapshot.logging.level.source == "default"
    assert snapshot.logging.format.value == "plain"
    assert snapshot.logging.target.value == "stderr"
    assert not hasattr(snapshot, "warnings")


def test_inspect_ignores_valid_legacy_directives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scrub_resolver_env(monkeypatch)
    monkeypatch.setenv("RUST_LOG", "info,empiroar_ld=debug")
    snapshot = inspect_process_settings()
    assert snapshot.logging.level.value == "INFO"
    assert snapshot.logging.level.source == "default"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"threads": 0}, r"runtime\.threads"),
        ({"threads": 2**33}, r"runtime\.threads"),
        ({"storage_workers": 0}, r"runtime\.storage_workers"),
        ({"blas_threads": 0}, r"blas\.threads"),
        ({"blas_threads": "many"}, r"blas\.threads"),
        ({"log_level": "loud"}, r"logging\.level"),
        ({"log_level": "NOTSET"}, r"logging\.level"),
        ({"log_format": "xml"}, r"logging\.format"),
        ({"log_target": "both"}, r"logging\.target"),
        ({"log_file": "  "}, r"logging\.file"),
    ],
)
def test_inspect_names_invalid_explicit_inputs(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, object], match: str
) -> None:
    scrub_resolver_env(monkeypatch)
    with pytest.raises(ProcessSettingsError, match=match):
        inspect_process_settings(**kwargs)


def test_inspect_names_a_missing_selected_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scrub_resolver_env(monkeypatch)
    missing = str(tmp_path / "does-not-exist.yaml")
    with pytest.raises(ProcessSettingsError) as excinfo:
        inspect_process_settings(settings_file=missing)
    assert missing in str(excinfo.value)
    assert "does not exist" in str(excinfo.value)


@pytest.mark.parametrize("old_kwarg", ["rust_level", "python_level"])
def test_removed_per_language_kwargs_are_rejected(old_kwarg: str) -> None:
    with pytest.raises(TypeError, match=old_kwarg):
        inspect_process_settings(**{old_kwarg: "INFO"})


@pytest.mark.parametrize("old_key", ["rust_level", "python_level"])
def test_removed_per_language_yaml_keys_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, old_key: str
) -> None:
    scrub_resolver_env(monkeypatch)
    settings = write_settings(
        tmp_path / "settings.yaml",
        f"version: 1\nlogging:\n  {old_key}: INFO\n",
    )
    with pytest.raises(ProcessSettingsError, match=old_key):
        inspect_process_settings(settings_file=settings)


@pytest.mark.parametrize(
    ("env_level", "explicit", "emits_info"),
    [
        ("INFO", None, True),
        ("ERROR", None, False),
        ("ERROR", "INFO", True),
        ("INFO", "ERROR", False),
        ("OFF", None, False),
        ("trace", None, True),
        ("critical", None, False),
    ],
)
def test_shared_level_controls_real_python_and_rust_output(
    tmp_path: Path, env_level: str, explicit: str | None, emits_info: bool
) -> None:
    log = tmp_path / "native.log"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path
        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.logs import get_logger
        from empiroar.core.settings import configure_process_settings

        early = get_logger("empiroar.test.shared_output")
        if {explicit!r} is not None:
            configure_process_settings(log_level={explicit!r})
        early.info("PYTHON INFO MARKER")
        try:
            GwasConfig("/missing/g", "/missing/p", {str(tmp_path / "out")!r}).run()
        except EmpiroarError as error:
            assert type(error).__name__ == "EmpiroarError", str(error)
        else:
            raise AssertionError("missing input must fail")
        native = Path({str(log)!r}).read_text(encoding="utf-8")
        assert ("Configured global thread pool" in native) is {emits_info!r}, native
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL=env_level,
        EMPIROAR_LOG_FILE=str(log),
        EMPIROAR_RUST_LOG="invalid",
        RUST_LOG="trace,empiroar=invalid",
        LOG_FORMAT="invalid",
        LOG_TARGET="invalid",
    )
    assert result.returncode == 0, result.stderr
    assert ("PYTHON INFO MARKER" in result.stderr) is emits_info


# ---------------------------------------------------------------------------
# Fresh-process lifecycle: import laziness, preflight, conflicts
# ---------------------------------------------------------------------------


def test_import_and_inspect_initialize_no_logging(tmp_path: Path) -> None:
    # Import-time laziness: importing empiroar (extension included) and
    # inspecting the snapshot installs no logger -- an EMPIROAR_LOG_FILE set in
    # the environment would be created by the logging preflight at init.
    log = tmp_path / "never-created.log"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        import empiroar
        import empiroar.core.settings

        snapshot = empiroar.core.settings.inspect_process_settings()
        assert snapshot.logging.file.value == {str(log)!r}
        assert snapshot.logging.file.source == "env(EMPIROAR_LOG_FILE)"
        assert not Path({str(log)!r}).exists()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout
    assert not log.exists()


def test_first_run_without_configure_resolves_env_lazily(
    tmp_path: Path,
) -> None:
    # The first typed run resolves the process env lazily and applies it before
    # the work: the inspected log file/format values are the applied ones.
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import inspect_process_settings

        log_path = Path({str(log)!r})
        snapshot = inspect_process_settings()
        assert snapshot.logging.file.value == {str(log)!r}
        assert snapshot.logging.format.value == "json"
        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the run must fail on missing inputs")
        assert log_path.exists(), "the preflight applied logging before the work"
        lines = log_path.read_text(encoding="utf-8").splitlines()
        assert lines and lines[0].startswith("{{"), f"json format not applied: {{lines[:1]}}"
        assert any("Configured global thread pool" in line for line in lines)
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
        EMPIROAR_LOG_FORMAT="json",
    )
    assert result.returncode == 0, result.stderr
    assert log.exists()


def test_configure_selection_drives_first_run_and_freezes_env(
    tmp_path: Path,
) -> None:
    # configure stores the pending selection (and the environment captured with
    # it) before the first run; the first run applies the recorded selection,
    # so a later os.environ change cannot leak into it.
    captured = tmp_path / "captured.log"
    changed = tmp_path / "changed.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        import os
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import configure_process_settings

        # No explicit log_file: the recorded view carries the environment
        # captured at configure time.
        recorded = configure_process_settings(threads=4)
        assert recorded.runtime.threads.value == 4
        assert recorded.runtime.threads.source == "explicit"
        assert recorded.logging.file.value == {str(captured)!r}
        assert recorded.logging.file.source == "env(EMPIROAR_LOG_FILE)"

        # A later env change must not leak into the recorded selection.
        os.environ["EMPIROAR_LOG_FILE"] = {str(changed)!r}
        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the run must fail on missing inputs")
        assert Path({str(captured)!r}).exists(), "the run applied the recorded selection"
        assert not Path({str(changed)!r}).exists()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(captured),
    )
    assert result.returncode == 0, result.stderr
    assert captured.exists()
    assert not changed.exists()


def test_first_run_resolves_a_selected_file_from_the_environment(
    tmp_path: Path,
) -> None:
    # The lazy first run resolves the environment-selected document too: the
    # YAML's resolved logging.file is what the run applies.
    yaml_log = tmp_path / "from-yaml.log"
    out = tmp_path / "out"
    settings = write_settings(
        tmp_path / "settings.yaml",
        f"version: 1\nlogging:\n  file: {yaml_log}\n",
    )
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import GwasConfig
        from empiroar.core.settings import inspect_process_settings

        snapshot = inspect_process_settings()
        assert snapshot.logging.file.value == {str(yaml_log)!r}
        assert snapshot.logging.file.source.startswith("yaml(")
        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except Exception as error:
            assert type(error).__name__ == "EmpiroarError", str(error)
        assert Path({str(yaml_log)!r}).exists(), "the lazy run applied the file"
        print("CHILD OK")
        """,
        EMPIROAR_SETTINGS_FILE=settings,
    )
    assert result.returncode == 0, result.stderr
    assert yaml_log.exists()


def test_equivalent_request_from_another_source_is_idempotent(
    tmp_path: Path,
) -> None:
    # Equal effective values from different tiers re-apply idempotently: env
    # EMPIROAR_LOG_LEVEL=debug first, then explicit with the same level.
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import ProcessSettingsError, configure_process_settings

        def one_run() -> None:
            try:
                GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
            except EmpiroarError:
                pass
            else:
                raise AssertionError("the run must fail on missing inputs")

        one_run()
        # Same effective level, different source: must be idempotent.
        recorded = configure_process_settings(log_level="debug")
        assert recorded.logging.level.source == "explicit"
        one_run()
        one_run()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL="debug",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr


def test_conflicting_request_after_first_run_fails_before_work(
    tmp_path: Path,
) -> None:
    # A later request whose effective logging differs from the applied one is
    # a named error raised before the work starts.
    log = tmp_path / "run.log"
    first_out = tmp_path / "first-out"
    conflict_out = tmp_path / "conflict-out"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import ProcessSettingsError, configure_process_settings

        try:
            GwasConfig("/missing/g", "/missing/p", {str(first_out)!r}).run()
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the run must fail on missing inputs")

        configure_process_settings(log_level="error")
        try:
            GwasConfig("/missing/g", "/missing/p", {str(conflict_out)!r}).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert type(error).__name__ == "ProcessSettingsError", message
            assert "process logging is already initialized" in message, message
            assert "debug" in message and "error" in message, message
        else:
            raise AssertionError("the conflicting request must fail before work")
        # The conflicting run stopped in its preflight: its own work never
        # started, so its output directory never came into existence.
        assert not Path({str(conflict_out)!r}).exists()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL="debug",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    assert not conflict_out.exists()


def test_run_cli_then_typed_run_is_preflighted(tmp_path: Path) -> None:
    # run_cli resolves through the CLI funnel (no pre-marked pool flag); a
    # following typed run preflights against what the CLI applied and is
    # idempotent for an unchanged environment.
    #
    # Pin BLAS while checking shared logger/pool preflight across the CLI
    # missing-input probe and the typed GWAS run. The pin is platform-aware: the
    # static aarch64 OpenBLAS refuses an explicit count as unverifiable.
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        import sys

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core._empiroar import run_cli

        sys.argv = ["empiroar", "--no-log", "variant-filter", "--input", "/nonexistent/g", "--output", "/nonexistent/o"]
        assert run_cli() == 1

        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except EmpiroarError as error:
            assert type(error).__name__ == "EmpiroarError", (
                f"the typed run after run_cli must stay preflight-idempotent: {{error}}"
            )
        else:
            raise AssertionError("the run must fail on missing inputs")
        print("CHILD OK")
        """,
        EMPIROAR_BLAS_THREADS=explicit_serial_blas_policy(),
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    # The CLI funnel applied logging; the typed run reused it.
    assert log.exists()


def test_parameter_report_resolves_selected_threads_without_initializing_resources(
    tmp_path: Path,
) -> None:
    log = tmp_path / "not-initialized.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import configure_process_settings

        from pathlib import Path

        configure_process_settings(threads=3, log_file={str(log)!r})
        config = GwasConfig("/missing/g", "/missing/p", {str(out)!r})
        report = {{entry["name"]: entry for entry in config.parameter_report()}}
        assert report["num_threads"]["value"] == 3, report
        assert not Path({str(log)!r}).exists()

        # A different run budget would conflict if reporting installed a pool.
        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}, threads=4).run()
        except EmpiroarError as error:
            assert type(error).__name__ == "EmpiroarError", str(error)
        else:
            raise AssertionError("the run must fail on missing inputs")
        print("CHILD OK")
        """,
        EMPIROAR_BLAS_THREADS=explicit_serial_blas_policy(),
    )
    assert result.returncode == 0, result.stderr


def test_run_cli_then_changed_env_conflicts_before_work(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        import os
        import sys

        from empiroar.core import GwasConfig
        from empiroar.core._empiroar import run_cli
        from empiroar.core.settings import ProcessSettingsError

        sys.argv = ["empiroar", "--no-log", "variant-filter", "--input", "/nonexistent/g", "--output", "/nonexistent/o"]
        assert run_cli() == 1

        os.environ["EMPIROAR_LOG_LEVEL"] = "error"
        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert "process logging is already initialized" in message, message
            assert "debug" in message and "error" in message, message
        else:
            raise AssertionError("the conflicting typed run must fail before work")
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL="debug",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr


def test_invalid_notset_is_a_named_exception_not_process_exit(
    tmp_path: Path,
) -> None:
    # A rejected process level is a named exception, never process::exit.
    log = tmp_path / "never-created.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from empiroar.core import GwasConfig
        from empiroar.core.settings import ProcessSettingsError

        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert "NOTSET" in message, message
            assert "EMPIROAR_LOG_LEVEL" in message, message
        else:
            raise AssertionError("the invalid level must fail before work")
        print("CHILD OK")
        """,
        EMPIROAR_LOG_LEVEL="NOTSET",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    # The interpreter survived: the child completed its script.
    assert "CHILD OK" in result.stdout


def test_zero_threads_is_a_named_error_before_work(tmp_path: Path) -> None:
    # A zero thread count is named by the preflight, matching the CLI's
    # `--threads 0` diagnosis, and stops the run before the work starts.
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from empiroar.core import GwasConfig
        from empiroar.core.settings import ProcessSettingsError

        try:
            GwasConfig("/missing/g", "/missing/p", {str(out)!r}, threads=0).run()
        except ProcessSettingsError as error:
            assert "runtime.threads" in str(error), str(error)
        else:
            raise AssertionError("zero threads must fail before work")
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Thread budget lifecycle: checked, not first-wins
# ---------------------------------------------------------------------------


def _pool_log_lines(log: Path) -> list[str]:
    """The global-pool install lines the child wrote to its run log."""
    return [
        line
        for line in log.read_text(encoding="utf-8").splitlines()
        if "Configured global thread pool" in line
    ]


def test_first_pool_install_records_its_source(tmp_path: Path) -> None:
    # The first native run installs the global pool at the resolved budget and
    # names the source in the log line; a second, equal run does not install
    # again (one install line, the first provenance kept).
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig

        def one_run() -> None:
            try:
                GwasConfig("/missing/g", "/missing/p", {str(out)!r}, threads=4).run()
            except EmpiroarError:
                pass
            else:
                raise AssertionError("the run must fail on missing inputs")

        one_run()
        one_run()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    lines = _pool_log_lines(log)
    assert lines, "no pool install log line in the run log"
    assert "4" in lines[0], lines[0]
    assert "explicit" in lines[0], lines[0]
    assert len(lines) == 1, f"an equal budget must not re-install: {lines}"


def test_equal_budget_from_another_source_is_idempotent(tmp_path: Path) -> None:
    # Equal effective budget from a different tier re-applies idempotently:
    # explicit 4 first, then the env tier supplying the same 4.
    log = tmp_path / "run.log"
    out = tmp_path / "out"
    result = run_child(
        tmp_path,
        f"""
        import os
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import ProcessSettingsError

        def one_run(threads=None) -> None:
            try:
                GwasConfig("/missing/g", "/missing/p", {str(out)!r}, threads=threads).run()
            except ProcessSettingsError as error:
                raise AssertionError(f"a budget request must not conflict: {{error}}")
            except EmpiroarError:
                pass
            else:
                raise AssertionError("the run must fail on missing inputs")

        one_run(threads=4)
        os.environ["EMPIROAR_THREADS"] = "4"
        one_run()
        one_run()
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    lines = _pool_log_lines(log)
    assert lines, "no pool install log line in the run log"
    assert len(lines) == 1, (
        f"an equal budget from another source must not re-install: {lines}"
    )


def test_conflicting_budget_fails_with_both_counts_and_sources_before_work(
    tmp_path: Path,
) -> None:
    # A later run whose effective budget differs from the installed one fails
    # by name, reporting both counts and both sources, before its work starts
    # (its own output directory never comes into existence) -- and the
    # interpreter survives, with an equal follow-up run still succeeding.
    log = tmp_path / "run.log"
    first_out = tmp_path / "first-out"
    conflict_out = tmp_path / "conflict-out"
    result = run_child(
        tmp_path,
        f"""
        import os
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import ProcessSettingsError

        def one_run(out, threads=None) -> None:
            try:
                GwasConfig("/missing/g", "/missing/p", out, threads=threads).run()
            except ProcessSettingsError:
                raise
            except EmpiroarError:
                pass
            else:
                raise AssertionError("the run must fail on missing inputs")

        one_run({str(first_out)!r}, threads=4)

        os.environ["EMPIROAR_THREADS"] = "8"
        try:
            one_run({str(conflict_out)!r})
        except ProcessSettingsError as error:
            message = str(error)
            assert "4" in message and "8" in message, message
            assert "explicit" in message, message
            assert "env(EMPIROAR_THREADS)" in message, message
            assert "runtime.threads" in message or "thread pool" in message, message
        else:
            raise AssertionError("the conflicting budget must fail before work")
        assert not Path({str(conflict_out)!r}).exists(), (
            "the conflicting run stopped in its preflight"
        )

        # The refused request changed nothing: an equal budget still runs.
        os.environ.pop("EMPIROAR_THREADS", None)
        one_run({str(first_out)!r}, threads=4)
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout
    assert not conflict_out.exists()


def test_run_cli_then_typed_run_checks_the_budget(tmp_path: Path) -> None:
    # run_cli installs the budget through the CLI funnel; a following typed
    # run with a different budget is refused by name before its work, and
    # an equal one stays idempotent. The BLAS tier is pinned explicitly for
    # the same operation-context reason as the sibling test above: `help`
    # (backend-default auto) and GWAS (serial auto) conflict by design on
    # Apple Accelerate, and the pool is checked before BLAS in the
    # preflight, so the pin keeps the budget the observable under test.
    log = tmp_path / "run.log"
    equal_out = tmp_path / "equal-out"
    conflict_out = tmp_path / "conflict-out"
    result = run_child(
        tmp_path,
        f"""
        import sys
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core._empiroar import run_cli
        from empiroar.core.settings import ProcessSettingsError

        sys.argv = ["empiroar", "--threads", "4", "--no-log", "variant-filter", "--input", "/nonexistent/g", "--output", "/nonexistent/o"]
        assert run_cli() == 1

        # Equal budget: the typed run preflights idempotently.
        try:
            GwasConfig("/missing/g", "/missing/p", {str(equal_out)!r}, threads=4).run()
        except ProcessSettingsError as error:
            raise AssertionError(f"an equal budget must not conflict: {{error}}")
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the run must fail on missing inputs")

        # Differing budget: refused by name before work.
        try:
            GwasConfig("/missing/g", "/missing/p", {str(conflict_out)!r}, threads=8).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert "4" in message and "8" in message, message
            assert "explicit" in message, message
        else:
            raise AssertionError("the conflicting budget must fail before work")
        assert not Path({str(conflict_out)!r}).exists()
        print("CHILD OK")
        """,
        EMPIROAR_BLAS_THREADS=explicit_serial_blas_policy(),
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout
    assert not conflict_out.exists()
