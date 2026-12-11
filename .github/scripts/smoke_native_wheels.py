"""Install this host's native release wheels into a clean venv and import them.

release-pypi.yml runs this on every build leg (Linux x86_64, Linux aarch64 and
macOS arm64) right after the wheels are built, on the runner that built them.
It proves the two things a tag-only check cannot: that ``empiroar`` and
``empiroar-simulation`` install together (the simulation wheel pins
``empiroar==<version>``), and that each native extension loads from the
installed package rather than from the source checkout.

The platform is detected from the host and decides which wheels are selected,
so one invocation works on every leg and a leg whose runner does not match the
wheels it built fails here instead of passing by accident.

Each wheel must also ship the repository's canonical license files named in
``REQUIRED_LICENSE_FILES`` as PEP 639 license files: listed as a ``License-File``
in ``METADATA``, byte-identical under ``.dist-info/licenses/`` (in the wheel archive
and in the installed distribution). The ``empiroar`` wheel carries
``THIRD_PARTY_NOTICES.md`` (statically linked BLAS/LAPACK, ported source) and
``THIRD_PARTY_LICENSES.md`` (the Cargo crates); ``empiroar-simulation`` carries
``THIRD_PARTY_LICENSES.md``. The ``empiroar`` notice must be absent from the
``empiroar/core/`` package location. Intel's MKL 2020.1 notices stay as supplemental
package data (two are not valid UTF-8, which PEP 639 requires). This is the check
that gates the license-file layout in the PR, main and release wheel workflows.

The venv is fresh, the interpreter runs from an empty working directory in
isolated mode, and each imported module's file must sit inside the venv, so a
module that resolved to the checkout fails the run instead of passing by
accident.

Usage::

    python3 .github/scripts/smoke_native_wheels.py dist/empiroar

Standard library only (plus ``pip`` inside the venv it creates), so it runs
before anything else is installed and unit-tests under a bare ``python3``.
"""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

# Distribution -> the native extension module it ships.
NATIVE_MODULES = {
    "empiroar": "empiroar.core._empiroar",
    "empiroar-simulation": "empiroar.simulation._simulation",
}

# Host platform -> the wheel platform tags that install on it. A tag component
# may be one of a ``.``-separated compressed set (PEP 425), so each component
# is matched on its own. Linux accepts the legacy ``manylinux2014`` spelling
# as well as PEP 600 ``manylinux_X_Y``, as select_pypi_wheels.py does.
PLATFORM_TAGS = {
    "macos-arm64": re.compile(r"^macosx_\d+_\d+_arm64$"),
    "linux-x86_64": re.compile(r"^(?:manylinux_\d+_\d+|manylinux\d+)_x86_64$"),
    "linux-aarch64": re.compile(r"^(?:manylinux_\d+_\d+|manylinux\d+)_aarch64$"),
}


# Distribution -> the canonical files at the repository root it must ship as PEP 639
# license files (beside the project LICENSE, which is checked separately).
REQUIRED_LICENSE_FILES = {
    "empiroar": ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.md"),
    "empiroar-simulation": ("THIRD_PARTY_LICENSES.md",),
}
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
# The notice packaged as package data at the old location would mean the wheel still
# builds through that layout.
LEGACY_NOTICE_MEMBER = "empiroar/core/THIRD_PARTY_NOTICES.md"
# Intel's MKL 2020.1 notices ship verbatim as supplemental package data: two of
# the files are not valid UTF-8, which PEP 639 license files must be.
INTEL_NOTICE_MEMBERS = tuple(
    f"empiroar/core/intel-mkl-2020.1/{name}"
    for name in (
        "license.txt",
        "third-party-programs.txt",
        "third-party-programs-openmp.txt",
        "third-party-programs-safestring.txt",
    )
)


class SmokeError(Exception):
    """The wheels cannot be installed or imported on this runner."""


def host_platform() -> str:
    """Name the platform this interpreter runs on, as a ``PLATFORM_TAGS`` key.

    Raises:
        SmokeError: The host is not one of the platforms the release builds.
    """
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "macos-arm64"
    if sys.platform == "linux" and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if sys.platform == "linux" and machine in ("aarch64", "arm64"):
        return "linux-aarch64"
    raise SmokeError(
        f"must run on macOS arm64, Linux x86_64 or Linux aarch64, not "
        f"{sys.platform}/{platform.machine()}"
    )


def find_native_wheels(wheel_dir: Path, host: str) -> dict[str, Path]:
    """Return the one wheel of each native distribution for ``host``.

    Selection is by distribution name and platform tag, never an
    ``empiroar-*.whl`` glob, which also matches the pure-Python siblings.

    Args:
        wheel_dir: Directory holding the built wheels.
        host: A ``PLATFORM_TAGS`` key naming the platform whose wheels to pick.

    Raises:
        SmokeError: A native distribution has no wheel for the platform, or has
            several, which would make the install ambiguous.
    """
    tag = PLATFORM_TAGS[host]
    found: dict[str, list[Path]] = {name: [] for name in NATIVE_MODULES}
    for path in sorted(wheel_dir.glob("*.whl")):
        parts = path.name[: -len(".whl")].split("-")
        if len(parts) not in (5, 6):
            continue
        name = re.sub(r"[-_.]+", "-", parts[0]).lower()
        if name in found and any(tag.match(part) for part in parts[-1].split(".")):
            found[name].append(path)
    problems = [
        f"{name}: expected one {host} wheel in {wheel_dir}, found {len(paths)}"
        for name, paths in found.items()
        if len(paths) != 1
    ]
    if problems:
        raise SmokeError("\n".join(problems))
    return {name: paths[0] for name, paths in found.items()}


def verify_wheel_license_files(
    wheel: Path, distribution: str, canonical: dict[str, bytes]
) -> None:
    """Check how a built wheel carries its license files.

    Each canonical file must be named by a ``License-File`` header in ``METADATA``
    next to the project ``LICENSE``, and the wheel must hold it as a byte-identical
    regular file under ``.dist-info/licenses/``. For ``empiroar`` the legacy
    ``empiroar/core`` member must also be gone and Intel's supplemental notices
    present.

    Args:
        wheel: The built wheel.
        distribution: Its distribution name, a ``REQUIRED_LICENSE_FILES`` key.
        canonical: Bytes of each repository-root license file the wheel must carry,
            keyed by file name.

    Raises:
        SmokeError: The metadata, a license member or the layout deviates.
    """
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        metadata_members = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(metadata_members) != 1:
            raise SmokeError(f"{wheel.name}: expected one .dist-info/METADATA")
        dist_info = metadata_members[0].rsplit("/", 1)[0]
        headers = email.parser.BytesParser().parsebytes(
            archive.read(metadata_members[0]), headersonly=True
        )
        declared = headers.get_all("License-File") or []
        problems = [
            f"METADATA lacks `License-File: {name}` (has {declared})"
            for name in ("LICENSE", *canonical)
            if name not in declared
        ]
        for name, expected in canonical.items():
            member = f"{dist_info}/licenses/{name}"
            if member not in names:
                problems.append(f"{member} is missing from the wheel")
            elif archive.read(member) != expected:
                problems.append(f"{member} differs from the repository {name}")
        if distribution == "empiroar":
            if LEGACY_NOTICE_MEMBER in names:
                problems.append(f"{LEGACY_NOTICE_MEMBER} is still packaged")
            problems.extend(
                f"{name} is missing from the wheel"
                for name in INTEL_NOTICE_MEMBERS
                if name not in names
            )
    if problems:
        raise SmokeError(f"{wheel.name}: " + "; ".join(problems))


def _installed_license_check(distribution: str, names: tuple[str, ...]) -> str:
    """Source of the snippet that hashes installed license files and finds a legacy copy."""
    legacy = (
        "import empiroar.core\n"
        "legacy = (pathlib.Path(empiroar.core.__file__).parent"
        " / 'THIRD_PARTY_NOTICES.md').exists()\n"
        if distribution == "empiroar"
        else "legacy = False\n"
    )
    return (
        "import hashlib, importlib.metadata as md, json, pathlib\n"
        f"dist = md.distribution({distribution!r})\n"
        "digests = {}\n"
        f"for name in {list(names)!r}:\n"
        "    found = [f for f in dist.files or () "
        "if f.as_posix().endswith('licenses/' + name)]\n"
        "    digests[name] = hashlib.sha256("
        "dist.locate_file(found[0]).read_bytes()).hexdigest() "
        "if len(found) == 1 else None\n"
        + legacy
        + "print(json.dumps({'sha256': digests, 'legacy': legacy}))\n"
    )


def verify_installed_license_files(
    python: Path, cwd: Path, distribution: str, canonical: dict[str, bytes]
) -> None:
    """Check an installed distribution's license files from its own venv.

    Args:
        python: The venv interpreter the wheels were installed into.
        cwd: An empty working directory, so nothing resolves from the checkout.
        distribution: The installed distribution to inspect.
        canonical: Bytes of each repository-root license file it must carry.

    Raises:
        SmokeError: A file is not installed byte-identically under
            ``.dist-info/licenses/`` or a legacy package copy exists.
    """
    result = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            _installed_license_check(distribution, tuple(canonical)),
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SmokeError(
            f"installed license check failed for {distribution}:\n{result.stderr}"
        )
    state = json.loads(result.stdout)
    for name, data in canonical.items():
        if state["sha256"].get(name) != hashlib.sha256(data).hexdigest():
            raise SmokeError(
                f"installed {distribution} {name} under .dist-info/licenses/ is missing "
                f"or differs from the repository file (sha256 {state['sha256'].get(name)})"
            )
    if state["legacy"]:
        raise SmokeError(f"{LEGACY_NOTICE_MEMBER} is installed")


def _import_check(modules: list[str]) -> str:
    """Source of the interpreter snippet that imports each module and reports it."""
    return (
        "import importlib, json\n"
        f"print(json.dumps({{m: importlib.import_module(m).__file__ for m in {modules!r}}}))\n"
    )


def smoke(wheel_dir: Path, repo_root: Path = DEFAULT_REPO_ROOT) -> None:
    """Install the native wheels into a fresh venv and import their extensions.

    Args:
        wheel_dir: Directory holding the built wheels.
        repo_root: Repository root holding the canonical license files each wheel
            must carry as PEP 639 license files.

    Raises:
        SmokeError: Unsupported host, a missing wheel, a failed install or
            import, or a module that did not load from the venv.
    """
    wheels = find_native_wheels(wheel_dir, host_platform())
    canonical = {
        distribution: {name: (repo_root / name).read_bytes() for name in names}
        for distribution, names in REQUIRED_LICENSE_FILES.items()
    }
    for distribution, wheel in wheels.items():
        verify_wheel_license_files(wheel, distribution, canonical[distribution])
    with tempfile.TemporaryDirectory() as tmp:
        env_dir = Path(tmp) / "venv"
        empty_cwd = Path(tmp) / "cwd"
        empty_cwd.mkdir()
        venv.create(env_dir, with_pip=True)
        python = env_dir / "bin" / "python"
        # One install command, so the simulation wheel's `empiroar==<version>`
        # pin resolves to the wheel under test and not to an index release.
        subprocess.run(
            [str(python), "-m", "pip", "install", *map(str, wheels.values())],
            check=True,
        )
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
        modules = list(NATIVE_MODULES.values())
        result = subprocess.run(
            [str(python), "-I", "-c", _import_check(modules)],
            cwd=empty_cwd,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SmokeError(f"native module import failed:\n{result.stderr}")
        for module, file in json.loads(result.stdout).items():
            if not Path(file).resolve().is_relative_to(env_dir.resolve()):
                raise SmokeError(f"{module} loaded from {file}, outside the clean venv")
            print(f"imported {module} from {file}")
        for distribution in wheels:
            verify_installed_license_files(
                python, empty_cwd, distribution, canonical[distribution]
            )
            print(
                f"verified {', '.join(REQUIRED_LICENSE_FILES[distribution])} "
                f"as PEP 639 license files of {distribution}"
            )
        # The console script is the distributed CLI.
        subprocess.run([str(env_dir / "bin" / "empiroar"), "--version"], check=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheel_dir", type=Path, help="directory of built wheels")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="repository root holding the canonical license files the wheels must carry",
    )
    args = parser.parse_args(argv)
    try:
        smoke(args.wheel_dir, args.repo_root)
    except (SmokeError, subprocess.CalledProcessError) as error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
