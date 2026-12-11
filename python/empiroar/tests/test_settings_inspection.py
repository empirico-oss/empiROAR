"""CLI subprocess tests for the settings-aware entry order.

Covers the settings-aware entry order as reached through
the Python console entry (``empiroar`` → pyo3 ``run_cli`` → the facade
``run_from_argv``): the full clap parse runs first, then the
``--show-effective-settings`` inspection, then snapshot resolution and typed
logging. Selecting an optional YAML settings document, resolving it against
a captured environment and the ``--threads`` flag, and printing the effective
snapshot with per-field provenance -- without initializing the logger, the
Rayon pool, storage, or BLAS. Errors for missing files, empty selectors,
unknown YAML keys, and invalid explicit values must name the offending input
on stderr, and help/version/parse-error/no-arg exits must never resolve
settings or initialize logging.
"""

import json
import os
import subprocess

# Every environment input the resolver consults. Tests scrub these from the
# inherited environment so assertions are deterministic on any developer
# machine (a stray EMPIROAR_THREADS must not change what a test observes).
RESOLVER_ENV_INPUTS = (
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
)


def inspect_env(**overrides):
    """A deterministic child environment: resolver inputs scrubbed, then overridden.

    ``None`` values are dropped, so ``inspect_env(EMPIROAR_THREADS=None)``
    is the same as not setting the variable at all.
    """
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_inspection(argv, **env_overrides):
    """Run the empiroar CLI with scrubbed resolver inputs and the given overrides."""
    return subprocess.run(
        ["empiroar", *argv],
        capture_output=True,
        text=True,
        check=False,
        env=inspect_env(**env_overrides),
    )


def write_settings(path, body):
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_no_file_inspection_shows_every_field_with_defaults():
    result = run_inspection(["--show-effective-settings"])
    assert result.returncode == 0, result.stderr
    # Side-effect-free success: no log lines or warnings on stderr.
    assert result.stderr == ""
    snapshot = json.loads(result.stdout)

    assert snapshot["quiet"] is False
    threads = snapshot["runtime"]["threads"]
    assert threads["source"] == "default"
    assert isinstance(threads["value"], int) and threads["value"] >= 1
    storage = snapshot["runtime"]["storage_workers"]
    assert storage["source"] == "derived"
    assert storage["value"] == threads["value"]

    assert snapshot["blas"]["threads"] == {"source": "default", "value": "auto"}
    assert snapshot["logging"]["level"] == {"source": "default", "value": "INFO"}
    assert snapshot["logging"]["format"] == {"source": "default", "value": "plain"}
    assert snapshot["logging"]["target"] == {"source": "default", "value": "stderr"}
    # An unset optional field is a value, not an omission.
    assert snapshot["logging"]["file"] == {"source": "default", "value": None}


def test_env_threads_win_over_default_and_derive_storage_workers():
    result = run_inspection(["--show-effective-settings"], EMPIROAR_THREADS="4")
    assert result.returncode == 0, result.stderr
    snapshot = json.loads(result.stdout)
    assert snapshot["runtime"]["threads"] == {
        "source": "env(EMPIROAR_THREADS)",
        "value": 4,
    }
    assert snapshot["runtime"]["storage_workers"] == {"source": "derived", "value": 4}


def test_explicit_threads_flag_beats_env_and_selected_file(tmp_path):
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  threads: 3\n  storage_workers: 5\n",
    )
    result = run_inspection(
        ["--show-effective-settings", "--settings", settings, "--threads", "9"],
        EMPIROAR_THREADS="4",
    )
    assert result.returncode == 0, result.stderr
    snapshot = json.loads(result.stdout)
    # Explicit > env > YAML.
    assert snapshot["runtime"]["threads"] == {"source": "explicit", "value": 9}
    assert snapshot["runtime"]["storage_workers"] == {
        "source": f"yaml({settings}, runtime.storage_workers)",
        "value": 5,
    }


def test_selected_file_via_env_supplies_yaml_provenance(tmp_path):
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nlogging:\n  level: DEBUG\n",
    )
    result = run_inspection(
        ["--show-effective-settings"], EMPIROAR_SETTINGS_FILE=settings
    )
    assert result.returncode == 0, result.stderr
    snapshot = json.loads(result.stdout)
    assert snapshot["logging"]["level"] == {
        "source": f"yaml({settings}, logging.level)",
        "value": "DEBUG",
    }


def test_settings_flag_takes_precedence_over_env_selector(tmp_path):
    selected = write_settings(
        tmp_path / "selected.yaml", "version: 1\nruntime:\n  threads: 2\n"
    )
    ignored = write_settings(
        tmp_path / "ignored.yaml", "version: 1\nruntime:\n  threads: 7\n"
    )
    result = run_inspection(
        ["--show-effective-settings", "--settings", selected],
        EMPIROAR_SETTINGS_FILE=ignored,
    )
    assert result.returncode == 0, result.stderr
    snapshot = json.loads(result.stdout)
    assert snapshot["runtime"]["threads"] == {
        "source": f"yaml({selected}, runtime.threads)",
        "value": 2,
    }


def test_inspection_succeeds_with_flags_and_subcommand_in_both_placements(tmp_path):
    settings = write_settings(tmp_path / "settings.yaml", "version: 1\n")
    # A complete subcommand line parses with the root globals in either
    # placement (they are clap-globals); inspection then exits successfully
    # without validating the analysis inputs, which are only read at dispatch.
    complete_gwas = [
        "--genetic-data",
        "g",
        "--phenotype-data",
        "p",
        "--output",
        "o",
    ]
    before = run_inspection(
        [
            "--settings",
            settings,
            "--show-effective-settings",
            "gwas",
            *complete_gwas,
            "--threads",
            "2",
        ]
    )
    after = run_inspection(
        [
            "gwas",
            *complete_gwas,
            "--settings",
            settings,
            "--show-effective-settings",
            "--threads",
            "2",
        ]
    )
    for result in (before, after):
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        snapshot = json.loads(result.stdout)
        assert snapshot["runtime"]["threads"] == {"source": "explicit", "value": 2}


def test_an_incomplete_subcommand_line_is_claps_error_even_for_inspection():
    # With the full parse running first, an incomplete subcommand line is
    # clap's usage error: exit 2 and no initialization. The parse itself is
    # the single grammar, so no separate pre-scan tolerates incomplete
    # subcommand lines.
    result = run_inspection(["--show-effective-settings", "gwas"])
    assert result.returncode == 2
    assert result.stdout == ""
    assert "gwas" in result.stderr


def test_missing_selected_file_is_a_named_stderr_error():
    missing = "/nonexistent/empiroar-settings-missing.yaml"
    result = run_inspection(["--settings", missing, "--show-effective-settings"])
    assert result.returncode != 0
    assert result.stdout == ""
    assert missing in result.stderr
    assert "does not exist" in result.stderr


def test_empty_selector_is_a_named_error_not_silent_no_file():
    flag = run_inspection(["--settings", "", "--show-effective-settings"])
    assert flag.returncode != 0
    assert "--settings" in flag.stderr

    env_selected = run_inspection(
        ["--show-effective-settings"], EMPIROAR_SETTINGS_FILE=""
    )
    assert env_selected.returncode != 0
    assert "EMPIROAR_SETTINGS_FILE" in env_selected.stderr


def test_unknown_yaml_key_is_a_named_stderr_error(tmp_path):
    root_level = write_settings(
        tmp_path / "tools.yaml", "version: 1\ntools:\n  gdb: {}\n"
    )
    result = run_inspection(["--settings", root_level, "--show-effective-settings"])
    assert result.returncode != 0
    assert result.stdout == ""
    assert "tools" in result.stderr

    nested = write_settings(
        tmp_path / "nested.yaml", "version: 1\nlogging:\n  bogus_key: info\n"
    )
    nested_result = run_inspection(["--settings", nested, "--show-effective-settings"])
    assert nested_result.returncode != 0
    assert "bogus_key" in nested_result.stderr


def test_inspection_initializes_no_logger_or_log_file(tmp_path):
    log_file = tmp_path / "empiroar-inspection.log"
    result = run_inspection(
        [
            "--show-effective-settings",
            "gwas",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "o",
        ],
        EMPIROAR_LOG_FILE=str(log_file),
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    # If the logger had been initialized, the engine's file tee would have
    # created the configured file.
    assert not log_file.exists()


def test_notset_is_rejected_as_a_process_level():
    result = run_inspection(["--show-effective-settings"], EMPIROAR_LOG_LEVEL="NOTSET")
    assert result.returncode == 2, result.stderr
    assert "EMPIROAR_LOG_LEVEL" in result.stderr
    assert "NOTSET" in result.stderr
    assert result.stdout == ""


def test_invalid_legacy_rust_log_is_ignored_silently():
    result = run_inspection(
        ["--show-effective-settings"], RUST_LOG="empiroar=notalevel"
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    snapshot = json.loads(result.stdout)
    assert snapshot["logging"]["level"] == {
        "source": "default",
        "value": "INFO",
    }


def test_legacy_rust_log_directive_is_ignored():
    result = run_inspection(
        ["--show-effective-settings"], RUST_LOG="info,empiroar_ld=debug"
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    snapshot = json.loads(result.stdout)
    assert snapshot["logging"]["level"] == {
        "source": "default",
        "value": "INFO",
    }


def test_invalid_explicit_threads_value_is_a_named_error():
    unparseable = run_inspection(["--threads", "abc", "--show-effective-settings"])
    assert unparseable.returncode != 0
    assert "--threads" in unparseable.stderr

    zero = run_inspection(["--threads", "0", "--show-effective-settings"])
    assert zero.returncode != 0
    assert "runtime.threads" in zero.stderr


def test_duplicate_selector_is_a_named_error():
    result = run_inspection(
        ["--settings", "a.yaml", "--settings", "b.yaml", "--show-effective-settings"]
    )
    assert result.returncode != 0
    assert "--settings" in result.stderr


# ---------------------------------------------------------------------------
# The full parse precedes every initialization
# ---------------------------------------------------------------------------


def test_help_version_and_parse_errors_never_resolve_settings(tmp_path):
    # An invalid process level would fail if resolution ran; these exits
    # happen before it. A configured log file proves no logger was
    # installed either: the engine's file tee creates the file on init.
    log_file = tmp_path / "never-created.log"
    env = {"EMPIROAR_LOG_LEVEL": "invalid", "EMPIROAR_LOG_FILE": str(log_file)}
    shapes = [
        (["--help"], 0),
        (["--version"], 0),
        (["--definitely-invalid"], 2),
        (["--show-effective-settings", "gwas"], 2),  # incomplete subcommand
    ]
    for argv, expected in shapes:
        result = run_inspection(argv, **env)
        assert result.returncode == expected, result.stderr
        assert "invalid environment value" not in result.stderr
        assert not log_file.exists()


def test_no_args_prints_usage_without_resolving_settings(tmp_path):
    # The no-arg exit is pinned alongside help/version: usage prints, exit
    # 0, and nothing -- not even an invalid process level -- resolves.
    log_file = tmp_path / "never-created.log"
    result = run_inspection(
        [], EMPIROAR_LOG_LEVEL="invalid", EMPIROAR_LOG_FILE=str(log_file)
    )
    assert result.returncode == 0, result.stderr
    assert "Usage: empiroar" in result.stdout
    assert "invalid environment value" not in result.stderr
    assert not log_file.exists()


def test_a_settings_error_on_a_run_line_precedes_analysis(tmp_path):
    # A settings input error must surface before any analysis runs: exit 2,
    # the named error on stderr, and nothing analysis-side after it.
    missing = "/nonexistent/empiroar-settings-missing.yaml"
    result = run_inspection(
        [
            "gwas",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "o",
            "--settings",
            missing,
        ]
    )
    assert result.returncode == 2, result.stderr
    assert missing in result.stderr
    assert "does not exist" in result.stderr
    # Exactly the settings diagnosis, prefixed the way every named
    # settings error is: the run never started, so no analysis message
    # (a gwas input error, a thread-pool line, a run-log line) follows it.
    assert result.stderr.startswith("empiroar:")
    assert result.stderr.count("\n") <= 1


def test_a_zero_thread_count_on_a_run_line_is_a_named_error():
    # `--threads 0` parses as a usize; the resolver rejects it by name
    # before the pool is created.
    result = run_inspection(
        [
            "gwas",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "o",
            "--threads",
            "0",
        ]
    )
    assert result.returncode == 2, result.stderr
    assert "runtime.threads" in result.stderr


def test_a_parsed_run_ignores_removed_aliases_before_dispatch():
    result = run_inspection(
        [
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        RUST_LOG="empiroar=notalevel",
    )
    assert result.returncode == 1, result.stderr
    assert "is not a valid filter directive" not in result.stderr


def _unopenable_log_path(tmp_path):
    """A log path the engine cannot open: the parent exists as a regular file.

    The engine creates missing parent *directories*, so a missing directory
    would silently succeed -- the unopenable shape needs a parent component
    that is a regular file.
    """
    parent = tmp_path / "parent-is-a-regular-file"
    parent.write_text("not a directory", encoding="utf-8")
    return str(parent / "run.log")


def test_a_typed_logging_init_failure_stops_the_run_before_work(tmp_path):
    # A typed logging-init failure is a named error
    # BEFORE work. A complete analysis command with an unopenable log
    # file must exit 2 with the named error -- and no output, because
    # dispatch never ran. Analysis must not start without the logger the
    # resolved settings requested.
    bad = _unopenable_log_path(tmp_path)
    result = run_inspection(
        [
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        EMPIROAR_LOG_FILE=bad,
    )
    assert result.returncode == 2, result.stderr
    assert "logging initialization failed" in result.stderr
    assert "run.log" in result.stderr
    assert result.stdout == ""


def test_an_invalid_process_level_stops_the_run_before_work():
    result = run_inspection(
        [
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        EMPIROAR_LOG_LEVEL="NOTSET",
    )
    assert result.returncode == 2, result.stderr
    assert "EMPIROAR_LOG_LEVEL" in result.stderr
    assert "NOTSET" in result.stderr
    assert result.stdout == ""
