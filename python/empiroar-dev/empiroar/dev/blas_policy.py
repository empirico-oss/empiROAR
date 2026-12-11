"""Test support: the BLAS thread request each platform's backend can verify.

Several process-settings tests set ``EMPIROAR_BLAS_THREADS=1`` only to keep the
BLAS policy deterministic while they check something else (the thread pool, the
logger, preflight idempotence). That is valid wherever the linked backend can
apply and verify an explicit count, but not on the static aarch64 wheel: its
OpenBLAS exposes no thread controls, so the policy owner refuses every explicit
count as unverifiable before work starts (``Controls::Absent`` in
``crates/empiroar/src/blas.rs``), and a test that expects its run to reach the
missing-input failure instead hits that refusal. Those tests take the value from
here so the platform rule lives in one place.
"""

from __future__ import annotations

import platform
import sys


def explicit_serial_blas_policy(
    system: str | None = None, machine: str | None = None
) -> str | None:
    """Return the ``EMPIROAR_BLAS_THREADS`` value a platform can apply and verify.

    ``1`` serves on Apple Accelerate (the SINGLE model) and on sequential MKL.
    Linux aarch64 links a static OpenBLAS with no thread controls, where only the
    backend-managed ``auto`` is served, so the variable must stay unset there.
    The count refusal itself is covered by the ``linux_aarch64`` policy tests.

    Args:
        system: ``sys.platform`` value to evaluate; defaults to the running host.
        machine: ``platform.machine()`` value to evaluate; defaults to the host.

    Returns:
        ``"1"``, or ``None`` (leave the variable unset) on Linux aarch64.
    """
    system = sys.platform if system is None else system
    machine = platform.machine() if machine is None else machine
    if system == "linux" and machine.lower() in ("aarch64", "arm64"):
        return None
    return "1"
