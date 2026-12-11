"""Reject system MKL on Linux x86_64 wheel builders."""

import os
import shutil
import subprocess
from pathlib import Path


def system_mkl_source(intel_root: Path) -> str | None:
    """Return the first system MKL discovery route that could affect the build."""
    if mklroot := os.environ.get("MKLROOT"):
        return f"MKLROOT={mklroot}"

    if pkg_config := shutil.which("pkg-config"):
        pkg = subprocess.run(
            [pkg_config, "--variable=prefix", "mkl-static-lp64-seq"],
            capture_output=True,
            text=True,
            check=False,
        )
        if pkg.returncode == 0:
            prefix = pkg.stdout.strip()
            return f"pkg-config found mkl-static-lp64-seq (prefix: {prefix!r})"

    # intel-mkl-tool requires mkl.h to select an MKL installation under /opt/intel.
    # Reject a header even if the installation is incomplete.
    for header in intel_root.rglob("mkl.h"):
        if header.is_file():
            return f"found {header}"
    return None


if __name__ == "__main__":
    if source := system_mkl_source(Path("/opt/intel")):
        raise SystemExit(
            f"::error::System MKL may override the MKL 2020.1 wheel fallback: {source}. "
            "Use a Linux x86_64 wheel runner without system MKL or MKLROOT."
        )
    print("No system MKL detected; the wheel build can use the MKL 2020.1 fallback.")
