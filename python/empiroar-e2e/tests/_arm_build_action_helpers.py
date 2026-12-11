"""Shared test machinery for the ``build-wheels`` composite action contracts.

The contracts -- the singular unsuffixed toolchain target, the
ARM-guarded shared provisioning step, and the host-architecture Zig download --
live here as mixins, together with the YAML loaders, fake-host step runners and
pinned constants. Only the ``build-wheels`` action uses them. Pytest collects the mixin
test methods through the ``Test*`` subclasses in ``test_build_wheels_action.py``;
this file itself is never collected (it does not match ``test_*.py``).

The Zig SHA256 pins below match the published tarballs. The x86_64 pin is
unchanged; the aarch64 pin is taken from the upstream ziglang.org download index.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import typing

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

# setup-rust-toolchain takes one unsuffixed ``target`` input, and the Zig
# ``.2.35`` glibc suffix must never leak into it (it is a cargo-zigbuild
# concern only).
TOOLCHAIN_PIN = (
    "actions-rust-lang/setup-rust-toolchain@a188e68d0fd2bd36ad51dccb2b07ba6e75105f30"
)
ARM_GUARD = "inputs.build_target == 'aarch64-unknown-linux-gnu'"
PROVISION_ACTION_REF = "./.github/actions/provision-arm-blas"

ZIG_X86_64_SHA256 = "70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00"
ZIG_AARCH64_SHA256 = "ea4b09bfb22ec6f6c6ceac57ab63efb6b46e17ab08d21f69f3a48b38e1534f17"
ZIG_DEFAULT_VERSION = "0.16.0"

# The per-leg native runner matrix: build inputs and flags are byte-identical
# to the cross-compile matrix; only ``runner`` routes each leg to hardware of
# its own architecture.
EXPECTED_WHEELS_MATRIX = [
    {
        "arch": "x86",
        "runner": "ubuntu-latest-m",
        "build_target": "x86_64-unknown-linux-gnu",
        "build_compatibility": "manylinux_2_35",
        "rustflags": "-C target-cpu=x86-64-v3",
    },
    {
        "arch": "arm64",
        "runner": "ubuntu-24.04-arm",
        "build_target": "aarch64-unknown-linux-gnu",
        "build_compatibility": "manylinux_2_35",
        "rustflags": "",
    },
]


def load_action(action_path: pathlib.Path) -> dict[str, typing.Any]:
    """Parse one composite action's ``action.yml``."""
    return yaml.safe_load(action_path.read_text(encoding="utf-8"))


def load_workflow(path: pathlib.Path) -> dict[str, typing.Any]:
    """Parse one calling workflow's YAML."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def step(action: dict[str, typing.Any], name: str) -> dict[str, typing.Any]:
    """Return the step named ``name`` (fails loudly when it is missing)."""
    return next(s for s in action["runs"]["steps"] if s["name"] == name)


def step_names(action: dict[str, typing.Any]) -> list[str]:
    """The action's step names, in order (for ordering contracts)."""
    return [s["name"] for s in action["runs"]["steps"]]


def write_script(directory: pathlib.Path, name: str, body: str) -> None:
    """Write an executable fake tool for the step-script tests.

    Args:
        directory: scratch bin directory to place the tool in.
        name: file name of the tool (e.g. ``uname``).
        body: full bash script content.
    """
    path = directory / name
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


# A fake ``uname`` reporting the host identity the test wants the step to see;
# shared by the Zig and AWS-CLI host-selection step runners.
UNAME_FAKE = (
    "#!/usr/bin/env bash\n"
    'case "$1" in\n'
    "  -s) printf '%s\\n' \"${FAKE_HOST_OS:?}\" ;;\n"
    "  -m) printf '%s\\n' \"${FAKE_HOST_ARCH:?}\" ;;\n"
    "  *)  printf '%s\\n' \"${FAKE_HOST_OS:?}\" ;;\n"
    "esac\n"
)

# A fake ``curl`` that records its argv and creates each ``-o`` target, so the
# checksum and extraction stages see the file a real download would produce.
RECORDING_CURL = (
    "#!/usr/bin/env bash\n"
    'printf \'%s\\n\' "$*" >>"${FAKE_LOG_DIR:?}/curl.log"\n'
    'prev=""\n'
    'for arg in "$@"; do\n'
    '  if [ "$prev" = "-o" ]; then : >"$arg"; fi\n'
    '  prev="$arg"\n'
    "done\n"
)


def assert_per_leg_runner_matrix(job: dict[str, typing.Any]) -> None:
    """Assert a calling workflow's wheel build job routes each leg to its own runner.

    Args:
        job: the parsed ``wheels-build`` job mapping.
    """
    assert job["runs-on"] == "${{ matrix.runner }}"
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"]["include"] == EXPECTED_WHEELS_MATRIX


class BuildWheelsActionContractMixin:
    """Contracts both build actions must satisfy identically.

    Subclasses set ``action_path`` to their action's ``action.yml``; pytest
    collects these methods through the ``Test*`` subclass in each module.
    """

    action_path: pathlib.Path

    def test_toolchain_installs_the_singular_unsuffixed_target(self) -> None:
        """The toolchain step installs the raw target triple.

        Omitting the singular ``target`` input left the aarch64 stdlib
        uninstalled (rustc E0463, the root cause of the ARM build breakage),
        and the Zig ``.2.35`` suffix leaking in would request a nonexistent
        stdlib target.
        """
        setup = step(load_action(self.action_path), "Setup Rust toolchain")
        assert setup["uses"].startswith(TOOLCHAIN_PIN)
        assert setup["with"]["target"] == "${{ inputs.build_target }}"
        assert ".2." not in setup["with"]["target"]
        assert setup["with"]["toolchain"] == "${{ inputs.rust_toolchain }}"
        assert setup["with"]["cache"] is False

    def test_provisioning_is_guarded_to_arm_and_shares_one_implementation(
        self,
    ) -> None:
        """The ARM BLAS provisioning runs on the aarch64 leg only, via the
        single repository-owned composite action (no per-action copies),
        forwarding the build target so the provisioning action's own target
        validation stays authoritative; the cache keys read its outputs."""
        provision = step(
            load_action(self.action_path), "Provision ARM BLAS static archives"
        )
        assert provision["if"] == ARM_GUARD
        assert provision["uses"] == PROVISION_ACTION_REF
        assert provision["with"]["build_target"] == "${{ inputs.build_target }}"
        assert provision["id"] == "arm-blas"


class ZigHostSelectionMixin:
    """The Zig download step must match the *runner's* host architecture.

    Each matrix leg builds natively on a runner of its own target's
    architecture, so the tarball and its checksum pin are selected by the
    host's ``uname``, never by the build target; the glibc 2.35 floor comes
    from the ``.2.35`` suffix in ``ZIGBUILD_TARGET``, which Zig applies on
    any host. Unsupported hosts fail by name without downloading anything.
    """

    action_path: pathlib.Path

    def _run_zig_step(
        self,
        tmp_path: pathlib.Path,
        *,
        host_os: str,
        host_arch: str,
        cached_zig: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Run the action's real Download Zig script against a fake host.

        Args:
            tmp_path: scratch directory used as HOME, cwd and TMPDIR.
            host_os: value the fake ``uname -s`` reports (e.g. ``Linux``).
            host_arch: value the fake ``uname -m`` reports (e.g. ``aarch64``).
            cached_zig: pre-populate the Zig cache with a working fake so the
                short-circuit path runs instead of a download.

        Returns:
            The completed subprocess result of the step script.
        """
        zig_step = step(load_action(self.action_path), "Download Zig")

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        log_dir = tmp_path / "logs"
        log_dir.mkdir(exist_ok=True)
        (tmp_path / "tmp").mkdir(exist_ok=True)

        write_script(bin_dir, "uname", UNAME_FAKE)
        write_script(bin_dir, "curl", RECORDING_CURL)
        # `sha256sum -c -` receives the expected "digest  path" line on stdin.
        write_script(
            bin_dir,
            "sha256sum",
            '#!/usr/bin/env bash\ncat >>"${FAKE_LOG_DIR:?}/sha256sum.log"\n',
        )
        # Extracts into the -C destination and leaves a working `zig` there.
        write_script(
            bin_dir,
            "tar",
            "#!/usr/bin/env bash\n"
            'printf \'%s\\n\' "$*" >>"${FAKE_LOG_DIR:?}/tar.log"\n'
            'dest=""\n'
            'prev=""\n'
            'for arg in "$@"; do\n'
            '  if [ "$prev" = "-C" ]; then dest="$arg"; fi\n'
            '  prev="$arg"\n'
            "done\n"
            'mkdir -p "$dest"\n'
            "cat >\"$dest/zig\" <<'ZIGEOF'\n"
            "#!/usr/bin/env bash\n"
            "printf '%s\\n' \"${ZIG_VERSION:?}\"\n"
            "ZIGEOF\n"
            'chmod +x "$dest/zig"\n',
        )

        env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path / "tmp"),
            "FAKE_LOG_DIR": str(log_dir),
            "FAKE_HOST_OS": host_os,
            "FAKE_HOST_ARCH": host_arch,
            # The step's env block carries the pins under test; the input
            # expression resolves to the documented default version.
            **{
                name: str(value).replace(
                    "${{ inputs.zig_version }}", ZIG_DEFAULT_VERSION
                )
                for name, value in (zig_step.get("env") or {}).items()
            },
        }
        if cached_zig:
            zig_dir = tmp_path / ".cache" / "empiroar-zig" / ZIG_DEFAULT_VERSION
            zig_dir.mkdir(parents=True)
            (zig_dir / "zig").write_text(
                "#!/usr/bin/env bash\nprintf '%s\\n' \"${ZIG_VERSION:?}\"\n",
                encoding="utf-8",
            )
            (zig_dir / "zig").chmod(0o755)

        return subprocess.run(
            ["bash", "-c", zig_step["run"]],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    @pytest.mark.parametrize(
        ("host_arch", "pin", "tarball"),
        [
            ("aarch64", ZIG_AARCH64_SHA256, "zig-aarch64-linux-0.16.0.tar.xz"),
            ("x86_64", ZIG_X86_64_SHA256, "zig-x86_64-linux-0.16.0.tar.xz"),
        ],
    )
    def test_installs_the_tarball_matching_the_host_architecture(
        self, tmp_path: pathlib.Path, host_arch: str, pin: str, tarball: str
    ) -> None:
        """The arm64 leg runs on an aarch64 runner and must fetch the
        aarch64-host tarball against the aarch64 pin (an x86_64-only gate
        would abort the native ARM build before any compilation); the x86
        leg keeps the x86_64 tarball and its pin unchanged."""
        result = self._run_zig_step(tmp_path, host_os="Linux", host_arch=host_arch)

        assert result.returncode == 0, result.stderr
        assert f"https://ziglang.org/download/{ZIG_DEFAULT_VERSION}/{tarball}" in (
            tmp_path / "logs" / "curl.log"
        ).read_text(encoding="utf-8")
        checksum = (
            (tmp_path / "logs" / "sha256sum.log").read_text(encoding="utf-8").strip()
        )
        digest, _, checked_tarball = checksum.partition("  ")
        assert digest == pin
        assert checked_tarball.endswith(tarball)

    @pytest.mark.parametrize(
        ("host_os", "host_arch", "named"),
        [
            # No Zig 0.16.0 tarball exists for other Linux architectures: the
            # step names the offending host arch.
            ("Linux", "armv7l", "armv7l"),
            # The step is Linux-only: a non-Linux host is rejected by its
            # OS name, before any architecture is considered.
            ("Darwin", "arm64", "Darwin"),
        ],
    )
    def test_unsupported_host_is_rejected_without_download(
        self, tmp_path: pathlib.Path, host_os: str, host_arch: str, named: str
    ) -> None:
        """Unsupported hosts fail with an actionable error naming the host
        instead of downloading a foreign-arch toolchain that would die
        later on an exec format error."""
        result = self._run_zig_step(tmp_path, host_os=host_os, host_arch=host_arch)

        assert result.returncode != 0
        assert "::error::" in result.stderr
        assert named in result.stderr
        assert not (tmp_path / "logs" / "curl.log").exists()

    def test_cached_zig_short_circuits_the_download(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A warm, version-matched Zig cache skips the network entirely —
        the steady state on both runner architectures."""
        result = self._run_zig_step(
            tmp_path, host_os="Linux", host_arch="aarch64", cached_zig=True
        )

        assert result.returncode == 0, result.stderr
        assert f"Using cached Zig {ZIG_DEFAULT_VERSION}" in result.stdout
        assert not (tmp_path / "logs" / "curl.log").exists()

    def test_pins_are_the_exact_tarball_shas(self) -> None:
        """Both host pins must stay byte-exact: they were verified against
        the actual published tarballs, and a silent edit would make every
        cold runner fail the checksum gate."""
        env = step(load_action(self.action_path), "Download Zig").get("env") or {}
        assert {"ZIG_X86_64_SHA256", "ZIG_AARCH64_SHA256", "ZIG_VERSION"} <= set(env)
        assert str(env["ZIG_X86_64_SHA256"]) == ZIG_X86_64_SHA256
        assert str(env["ZIG_AARCH64_SHA256"]) == ZIG_AARCH64_SHA256

    def test_zig_cache_key_stays_arch_aware(self) -> None:
        """The Zig cache key embeds ``runner.os`` + ``runner.arch`` so an
        x86_64 cache entry can never be restored on an aarch64 runner now
        that two host architectures hit the same action."""
        restore = step(load_action(self.action_path), "Restore Zig")
        assert restore["with"]["key"] == (
            "zig-${{ inputs.zig_version }}-${{ runner.os }}-${{ runner.arch }}"
        )
