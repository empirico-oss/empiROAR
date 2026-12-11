"""Publish-gate coverage for empiroar.dev.verify_wheel_version.

The gate exists so a wheel set carrying the 0.0.0 placeholder, a mixed version,
or a missing distribution cannot reach an index.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from empiroar.dev.relabel_wheel import REQUIRED_DISTRIBUTIONS
from empiroar.dev.verify_wheel_version import WheelVersionError, main, verify_wheel_set

VERSION = "0.1.2.dev3+gabc1234"


def _write_wheel(
    directory: Path,
    name: str,
    version: str = VERSION,
    *,
    requires: tuple[str, ...] = (),
) -> Path:
    underscored = name.replace("-", "_")
    wheel = directory / f"{underscored}-{version}-py3-none-any.whl"
    dist_info = f"{underscored}-{version}.dist-info"
    metadata = "".join(
        [
            "Metadata-Version: 2.1\n",
            f"Name: {name}\n",
            f"Version: {version}\n",
            *(f"Requires-Dist: {requirement}\n" for requirement in requires),
        ]
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\n")
        archive.writestr(f"{dist_info}/RECORD", "")
    return wheel


def _write_set(
    directory: Path, version: str = VERSION, *, skip: str | None = None
) -> None:
    for name in REQUIRED_DISTRIBUTIONS:
        if name == skip:
            continue
        requires = (f"empiroar=={version}",) if name != "empiroar" else ()
        _write_wheel(directory, name, version, requires=requires)


def test_complete_consistent_set_returns_its_version(tmp_path: Path) -> None:
    _write_set(tmp_path)
    assert verify_wheel_set(sorted(tmp_path.glob("*.whl"))) == VERSION


def test_expected_version_match_passes(tmp_path: Path) -> None:
    _write_set(tmp_path)
    assert verify_wheel_set(sorted(tmp_path.glob("*.whl")), expect=VERSION) == VERSION


def test_expected_version_is_compared_after_normalization(tmp_path: Path) -> None:
    _write_set(tmp_path)
    wheels = sorted(tmp_path.glob("*.whl"))
    assert verify_wheel_set(wheels, expect="0.1.2.dev3+GABC1234") == VERSION


def test_expected_version_mismatch_is_rejected(tmp_path: Path) -> None:
    _write_set(tmp_path)
    with pytest.raises(WheelVersionError, match="expected '0.1.2'"):
        verify_wheel_set(sorted(tmp_path.glob("*.whl")), expect="0.1.2")


@pytest.mark.parametrize("version", ["0.0.0", "0.0.0.dev1+abc1234"])
def test_placeholder_version_is_rejected(tmp_path: Path, version: str) -> None:
    _write_set(tmp_path, version)
    with pytest.raises(WheelVersionError, match="placeholder"):
        verify_wheel_set(sorted(tmp_path.glob("*.whl")))


def test_missing_distribution_is_rejected(tmp_path: Path) -> None:
    _write_set(tmp_path, skip="empiroar-simulation")
    with pytest.raises(WheelVersionError, match="missing.*empiroar-simulation"):
        verify_wheel_set(sorted(tmp_path.glob("*.whl")))


def test_unexpected_and_duplicate_distributions_are_rejected(tmp_path: Path) -> None:
    _write_set(tmp_path)
    _write_wheel(tmp_path, "something-else")
    _write_wheel(tmp_path, "empiroar-viz", "0.1.2.dev4+gdef5678")
    with pytest.raises(WheelVersionError) as raised:
        verify_wheel_set(sorted(tmp_path.glob("*.whl")))
    message = str(raised.value)
    assert "unexpected distributions: something-else" in message
    assert "duplicate distributions: empiroar-viz" in message


def test_mixed_versions_are_rejected(tmp_path: Path) -> None:
    _write_set(tmp_path)
    (tmp_path / f"empiroar_viz-{VERSION}-py3-none-any.whl").unlink()
    _write_wheel(tmp_path, "empiroar-viz", "0.1.2.dev4+gdef5678")
    with pytest.raises(WheelVersionError, match="one version"):
        verify_wheel_set(sorted(tmp_path.glob("*.whl")))


def test_stale_sibling_pin_is_rejected(tmp_path: Path) -> None:
    """A wheel pinning a sibling at another version installs nowhere."""
    _write_set(tmp_path)
    (tmp_path / f"empiroar_simulation-{VERSION}-py3-none-any.whl").unlink()
    _write_wheel(
        tmp_path, "empiroar-simulation", requires=("empiroar==0.0.0", "msprime>=1.3")
    )
    with pytest.raises(
        WheelVersionError, match="empiroar_simulation.*pins empiroar==0.0.0"
    ):
        verify_wheel_set(sorted(tmp_path.glob("*.whl")))


def test_non_exact_sibling_requirement_is_not_a_pin(tmp_path: Path) -> None:
    _write_set(tmp_path)
    (tmp_path / f"empiroar_simulation-{VERSION}-py3-none-any.whl").unlink()
    _write_wheel(tmp_path, "empiroar-simulation", requires=("empiroar>=0.1",))
    assert verify_wheel_set(sorted(tmp_path.glob("*.whl"))) == VERSION


def test_all_problems_are_reported_together(tmp_path: Path) -> None:
    _write_set(tmp_path, "0.0.0", skip="empiroar-testkit")
    with pytest.raises(WheelVersionError) as raised:
        verify_wheel_set(sorted(tmp_path.glob("*.whl")), expect=VERSION)
    message = str(raised.value)
    assert "placeholder" in message
    assert "missing" in message
    assert "expected" in message


def test_no_wheels_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(WheelVersionError, match="No wheels"):
        verify_wheel_set([])


def test_unreadable_wheel_is_reported_as_a_version_error(tmp_path: Path) -> None:
    broken = tmp_path / "empiroar-0.1.2-py3-none-any.whl"
    broken.write_bytes(b"not a zip")
    with pytest.raises(WheelVersionError, match="cannot read wheel archive"):
        verify_wheel_set([broken])


def test_cli_success_prints_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_set(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["verify-wheel-version", str(tmp_path), "--expect", VERSION]
    )
    assert main() == 0
    assert (
        capsys.readouterr().out.strip()
        == f"OK   {len(REQUIRED_DISTRIBUTIONS)} wheels at {VERSION}"
    )


def test_cli_failure_exits_nonzero_with_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_set(tmp_path, "0.0.0")
    monkeypatch.setattr("sys.argv", ["verify-wheel-version", str(tmp_path)])
    assert main() == 1
    assert "placeholder" in capsys.readouterr().err


def test_cli_directory_without_wheels_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["verify-wheel-version", str(tmp_path)])
    assert main() == 1
    assert "No wheels" in capsys.readouterr().err
