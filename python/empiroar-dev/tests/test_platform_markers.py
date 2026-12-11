"""The repository ``conftest.py`` labels and gates platform-specific tests.

Runs the real conftest in a throwaway pytest project, once per simulated platform,
so the gating is checked from any host: a platform-marked test must run on its own
platform and be reported as skipped on every other, and ``-m <platform>`` must
select exactly the tests marked for it.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CONFTEST = REPO_ROOT / "conftest.py"

PROJECT_TESTS = """\
import pytest

@pytest.mark.macos
def test_accelerate(): pass

@pytest.mark.linux_x86_64
def test_mkl(): pass

@pytest.mark.linux_aarch64
def test_openblas(): pass

@pytest.mark.macos
@pytest.mark.linux_aarch64
def test_arm_family(): pass

def test_everywhere(): pass
"""

# Which tests may run (not skip) on each platform.
RUNS_ON = {
    "macos": {"test_accelerate", "test_arm_family", "test_everywhere"},
    "linux_x86_64": {"test_mkl", "test_everywhere"},
    "linux_aarch64": {"test_openblas", "test_arm_family", "test_everywhere"},
}
ALL_TESTS = {
    "test_accelerate",
    "test_mkl",
    "test_openblas",
    "test_arm_family",
    "test_everywhere",
}


def run_pytest(
    project: pathlib.Path, platform: str, *args: str
) -> subprocess.CompletedProcess[str]:
    """Run the project's tests as if on ``platform``; return the finished process."""
    env = {"EMPIROAR_TEST_PLATFORM": platform, "PATH": "/usr/bin:/bin"}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", "-v", *args],
        cwd=project,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def outcomes(output: str, word: str) -> set[str]:
    """Names of the tests whose verbose line ends in ``word`` (PASSED, SKIPPED)."""
    return set(re.findall(rf"::(\w+) {word}", output))


@pytest.fixture
def project(tmp_path: pathlib.Path) -> pathlib.Path:
    """A pytest project holding the real conftest and the marked tests above."""
    (tmp_path / "conftest.py").write_text(CONFTEST.read_text(encoding="utf-8"))
    (tmp_path / "test_platforms.py").write_text(PROJECT_TESTS)
    return tmp_path


@pytest.mark.parametrize("platform", sorted(RUNS_ON))
def test_each_platform_runs_only_its_own_tests(
    project: pathlib.Path, platform: str
) -> None:
    result = run_pytest(project, platform)

    assert result.returncode == 0, result.stdout + result.stderr
    assert outcomes(result.stdout, "PASSED") == RUNS_ON[platform]
    assert outcomes(result.stdout, "SKIPPED") == ALL_TESTS - RUNS_ON[platform]


@pytest.mark.parametrize("platform", sorted(RUNS_ON))
def test_marker_expression_selects_the_platform_specific_tests(
    project: pathlib.Path, platform: str
) -> None:
    result = run_pytest(project, platform, "-m", platform)

    assert result.returncode == 0, result.stdout + result.stderr
    assert outcomes(result.stdout, "PASSED") == RUNS_ON[platform] - {"test_everywhere"}
    assert "test_everywhere" not in result.stdout


def test_an_unsupported_platform_skips_every_marked_test(
    project: pathlib.Path,
) -> None:
    result = run_pytest(project, "win_amd64")

    assert outcomes(result.stdout, "PASSED") == {"test_everywhere"}
    assert "this platform is win_amd64" in result.stdout


def test_markers_are_registered(project: pathlib.Path) -> None:
    result = run_pytest(project, "macos", "--markers")

    for name in ("macos", "linux_x86_64", "linux_aarch64"):
        assert f"@pytest.mark.{name}:" in result.stdout
