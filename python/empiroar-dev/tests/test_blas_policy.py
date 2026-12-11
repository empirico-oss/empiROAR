"""The per-platform explicit BLAS request used by the process-settings tests."""

from __future__ import annotations

import pytest

from empiroar.dev.blas_policy import explicit_serial_blas_policy


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("darwin", "arm64", "1"),
        ("linux", "x86_64", "1"),
        ("linux", "AMD64", "1"),
        ("linux", "aarch64", None),
        ("linux", "arm64", None),
    ],
)
def test_only_the_control_less_static_openblas_target_drops_the_count(
    system: str, machine: str, expected: str | None
) -> None:
    """Only Linux aarch64 (static OpenBLAS, no controls) leaves the variable unset."""
    assert explicit_serial_blas_policy(system, machine) == expected
