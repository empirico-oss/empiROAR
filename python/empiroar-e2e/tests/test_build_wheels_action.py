"""Contracts for the ``build-wheels`` composite action.

Pins the wheel-build action at the step level. The shared contracts
(singular toolchain target, ARM-guarded provisioning, host-architecture Zig
selection) live in ``_arm_build_action_helpers``; this module keeps the wheels-specific
behavior: the per-leg flag configuration, the arch-suffixed PR alias and
platform-specific wheel filtering, the provisioning/cache step order, and the
calling workflows' per-leg runner routing with the deep-checkout version
contract.

The executable tests run real step scripts through bash with fake tools on
PATH, in the style of the other action contract tests.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import typing

import pytest

from _arm_build_action_helpers import (
    EXPECTED_WHEELS_MATRIX,
    REPO_ROOT,
    BuildWheelsActionContractMixin,
    ZigHostSelectionMixin,
    assert_per_leg_runner_matrix,
    load_action,
    load_workflow,
    step,
    step_names,
)

_ACTION_PATH = REPO_ROOT / ".github" / "actions" / "build-wheels" / "action.yml"


class TestSharedActionContracts(BuildWheelsActionContractMixin):
    """The shared contracts: the singular unsuffixed toolchain target and the
    ARM-guarded shared provisioning step (see ``_arm_build_action_helpers``)."""

    action_path = _ACTION_PATH


def test_provisioning_precedes_flags_cache_and_cargo() -> None:
    """Order contract: provisioning sits between the native build tools and
    the flag configuration, so ``OPENBLAS_LIB_DIR`` /
    ``OPENBLAS_PROVISION_ID`` are exported to GITHUB_ENV before rust-cache
    hashes the environment (it hashes RUSTFLAGS/CFLAGS at restore time) and
    before any Cargo command runs under the wheel build."""
    names = step_names(load_action(_ACTION_PATH))

    tools = names.index("Install build tools")
    provision = names.index("Provision ARM BLAS static archives")
    flags = names.index("Configure Cargo wheel build flags")
    cache = names.index("Cache Cargo registry and target")
    build = names.index("Build Python wheels")

    assert tools < provision < flags
    assert provision < cache
    assert provision < build


def test_cache_key_carries_per_target_suffix() -> None:
    """The ARM fingerprint contract of the rust action holds, with the
    wheels key's own historical segments (including the workspace suffix)
    preserved verbatim; ``ROARING_ARCH`` keeps driving CRoaring's native
    compilation keying. Linux x86_64 adds a suffix so rust-cache cannot
    restore MKL build-script output from before the system-MKL preflight
    existed; any other target (macOS) keeps the bare key."""
    cache = step(load_action(_ACTION_PATH), "Cache Cargo registry and target")
    shared_key = " ".join(cache["with"]["shared-key"].split())

    assert "steps.arm-blas.outputs.fingerprint" in shared_key
    assert (
        "(inputs.build_target == 'aarch64-unknown-linux-gnu' "
        "&& format('-openblas-{0}', steps.arm-blas.outputs.fingerprint)) "
        "|| (inputs.build_target == 'x86_64-unknown-linux-gnu' "
        "&& '-mkl-preflight-v1') || ''"
    ) in shared_key
    assert "'{0}-zig-{1}-cargo-zigbuild-{2}-{3}-{4}-workspace-v1{5}'" in shared_key
    assert "linux-x86_64-wheels-release" in shared_key
    assert "linux-x86_64-wheels-debug" in shared_key
    assert "inputs.build_target, inputs.build_compatibility," in shared_key
    assert cache["with"]["env-vars"].split() == [
        "ROARING_ARCH",
        "OPENBLAS_LIB_DIR",
        "OPENBLAS_PROVISION_ID",
    ]


def test_x86_64_linux_checks_for_system_mkl_before_cache_and_build() -> None:
    """The x86_64 wheel's notices describe the MKL 2020.1 that intel-mkl-src
    downloads, which it does only when no system MKL is discoverable. The
    preflight must run for that leg alone, and before rust-cache restores
    build-script output and before Cargo builds the wheel."""
    action = load_action(_ACTION_PATH)
    preflight = step(action, "Check for system MKL before building Linux x86_64 wheels")
    names = step_names(action)

    assert preflight["if"] == "inputs.build_target == 'x86_64-unknown-linux-gnu'"
    assert preflight["run"].strip() == "python3 .github/scripts/check_wheel_mkl.py"
    index = names.index("Check for system MKL before building Linux x86_64 wheels")
    assert index < names.index("Cache Cargo registry and target")
    assert index < names.index("Build Python wheels")


class TestCacheInput:
    """``cache: "false"`` gives a cold build: no step restores another run's
    cache. Only the exact string ``"true"`` enables caching, so a mistyped value
    fails safe (cold) rather than open (cached)."""

    def test_defaults_to_caching(self) -> None:
        assert load_action(_ACTION_PATH)["inputs"]["cache"]["default"] == "true"

    def test_every_cache_step_is_gated_on_the_input(self) -> None:
        action = load_action(_ACTION_PATH)
        cache_on = "inputs.cache == 'true'"
        assert step(action, "Cache Cargo registry and target")["if"] == cache_on
        # Zig is a Linux-only toolchain, so its restore also carries the OS gate;
        # the cache input must still be part of it.
        assert (
            step(action, "Restore Zig")["if"] == f"{cache_on} && runner.os == 'Linux'"
        )
        uv = step(action, "Install uv")["with"]["enable-cache"]
        assert uv == "${{ inputs.cache == 'true' && 'auto' || 'false' }}"

    def test_rust_stamp_upload_is_the_unrelabeled_version(self) -> None:
        """Profile labeling rewrites wheel METADATA after the compile.

        The uploaded stamp is the file copied before that rewrite. The
        release gate compares it with the raw wheel, not the profile alias.
        """
        upload = step(load_action(_ACTION_PATH), "Upload the Rust build version")
        assert upload["with"]["path"] == "dist/rust-version/build-version.toml"
        text = _ACTION_PATH.read_text(encoding="utf-8")
        stamp_at = text.index("Upload the Rust build version")
        profile_at = text.index("Upload profile-labeled wheels artifact")
        assert stamp_at < profile_at
        assert "unrelabeled wheel version" in text[stamp_at - 500 : stamp_at]

    def test_no_other_step_uses_a_cache_action(self) -> None:
        """A new cache step must join the gate above, or a release build could
        restore it."""
        cache_actions = ("actions/cache@", "Swatinem/rust-cache@")
        cached = {
            s["name"]
            for s in load_action(_ACTION_PATH)["runs"]["steps"]
            if s.get("uses", "").startswith(cache_actions)
        }
        assert cached == {"Cache Cargo registry and target", "Restore Zig"}

    def test_pypi_release_builds_cold(self) -> None:
        job = load_workflow(REPO_ROOT / ".github" / "workflows" / "release-pypi.yml")[
            "jobs"
        ]["build"]
        build = next(s for s in job["steps"] if s["name"] == "Build Python wheels")
        assert build["with"]["cache"] == "false"


def _run_env_exporting_step(
    tmp_path: pathlib.Path,
    step_name: str,
    env: dict[str, str],
) -> dict[str, str]:
    """Run a real step script that writes ``GITHUB_ENV``; return its exports.

    Args:
        tmp_path: scratch directory used as cwd and GITHUB_ENV location.
        step_name: the action step to run.
        env: the complete explicit environment for the child.
    """
    script = step(load_action(_ACTION_PATH), step_name)["run"]
    github_env = tmp_path / "github-env.txt"
    subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**env, "GITHUB_ENV": str(github_env)},
        check=True,
        text=True,
        capture_output=True,
    )
    exported: dict[str, str] = {}
    for line in github_env.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        exported[key] = value
    return exported


class TestFlagsAndTargetResolution:
    """The per-leg flag contract and the alias semantics, exercised
    through the real step scripts."""

    @pytest.mark.parametrize(
        ("build_target", "expect_arm"),
        [("aarch64-unknown-linux-gnu", True), ("x86_64-unknown-linux-gnu", False)],
    )
    def test_flags_step_matches_leg_baseline(
        self,
        tmp_path: pathlib.Path,
        build_target: str,
        expect_arm: bool,
    ) -> None:
        """The aarch64 leg keeps the compiler baseline (armv8-a + NEON:
        neither ``ROARING_ARCH`` nor the AVX-512 guard CFLAGS may be set,
        and the empty rustflags input falls back to ``-D warnings``); the
        x86 leg keeps its pre-fix CRoaring/CPU flag contract so MKL wheel
        builds stay byte-compatible with published builds."""
        exported = _run_env_exporting_step(
            tmp_path,
            "Configure Cargo wheel build flags",
            {
                "PATH": os.environ["PATH"],
                "BUILD_TARGET": build_target,
                "INPUT_RUSTFLAGS": "" if expect_arm else "-C target-cpu=x86-64-v3",
            },
        )

        if expect_arm:
            assert "ROARING_ARCH" not in exported
            assert "CFLAGS_x86_64_unknown_linux_gnu" not in exported
            assert exported["RUSTFLAGS"] == "-D warnings"
        else:
            assert exported["ROARING_ARCH"] == "x86-64"
            assert exported["CFLAGS_x86_64_unknown_linux_gnu"] == (
                "-DCROARING_COMPILER_SUPPORTS_AVX512=0"
            )
            assert exported["RUSTFLAGS"] == "-C target-cpu=x86-64-v3"

    def test_flags_step_pins_the_macos_deployment_target(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The wheel tag (macosx_11_0_arm64) comes from this variable; no x86
        CRoaring flags apply to the Apple Silicon build."""
        exported = _run_env_exporting_step(
            tmp_path,
            "Configure Cargo wheel build flags",
            {
                "PATH": os.environ["PATH"],
                "BUILD_TARGET": "aarch64-apple-darwin",
                "INPUT_RUSTFLAGS": "",
            },
        )
        assert exported == {
            "MACOSX_DEPLOYMENT_TARGET": "11.0",
            "RUSTFLAGS": "-D warnings",
        }

    @pytest.mark.parametrize(
        ("build_target", "expected_suffix"),
        [("aarch64-unknown-linux-gnu", "aarch64"), ("x86_64-unknown-linux-gnu", "")],
    )
    def test_pr_alias_suffix_and_build_targets(
        self,
        tmp_path: pathlib.Path,
        build_target: str,
        expected_suffix: str,
    ) -> None:
        """The stable PR alias appends ``.aarch64`` on non-x86 legs only and
        stays empty for x86 (existing consumers pin the un-suffixed x86
        alias shape); the maturin and zigbuild targets are resolved from the
        build target with the manylinux compatibility suffix."""
        exported = _run_env_exporting_step(
            tmp_path,
            "Resolve build targets",
            {
                "PATH": os.environ["PATH"],
                "BUILD_TARGET": build_target,
                "BUILD_COMPATIBILITY": "manylinux_2_35",
            },
        )

        assert exported["PR_ALIAS_ARCH_SUFFIX"] == expected_suffix
        assert exported["MATURIN_TARGET"] == build_target
        assert exported["MATURIN_COMPATIBILITY"] == "manylinux_2_35"
        assert exported["ZIGBUILD_TARGET"] == f"{build_target}.2.35"
        # The Linux legs' own-wheel filter is their arch, as before.
        assert exported["WHEEL_PLATFORM_MARKER"] == expected_suffix

    def test_macos_build_is_native_and_not_zig(self, tmp_path: pathlib.Path) -> None:
        """The macOS leg exports no MATURIN_*/ZIGBUILD_* variables, which is how
        the justfile selects its non-Zig path, and a PR alias suffix that cannot
        collide with the Linux aarch64 alias. The wheel filter marker matches the
        macOS tag, which the alias suffix (spelled for PEP 440) does not."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        rustc = bin_dir / "rustc"
        rustc.write_text(
            "#!/usr/bin/env bash\necho 'host: aarch64-apple-darwin'\n",
            encoding="utf-8",
        )
        rustc.chmod(0o755)
        exported = _run_env_exporting_step(
            tmp_path,
            "Resolve build targets",
            {
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "BUILD_TARGET": "aarch64-apple-darwin",
                "BUILD_COMPATIBILITY": "",
            },
        )

        assert exported == {
            "PR_ALIAS_ARCH_SUFFIX": "macosarm64",
            "WHEEL_PLATFORM_MARKER": "macosx_",
        }

    def test_macos_build_refuses_a_foreign_host(self, tmp_path: pathlib.Path) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        rustc = bin_dir / "rustc"
        rustc.write_text(
            "#!/usr/bin/env bash\necho 'host: x86_64-apple-darwin'\n",
            encoding="utf-8",
        )
        rustc.chmod(0o755)
        with pytest.raises(subprocess.CalledProcessError) as raised:
            _run_env_exporting_step(
                tmp_path,
                "Resolve build targets",
                {
                    "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                    "BUILD_TARGET": "aarch64-apple-darwin",
                    "BUILD_COMPATIBILITY": "",
                },
            )
        assert "expected 'aarch64-apple-darwin'" in raised.value.stderr

    @pytest.mark.parametrize(
        ("build_target", "runner_os", "runner_arch", "ok"),
        [
            ("x86_64-unknown-linux-gnu", "Linux", "X64", True),
            ("aarch64-unknown-linux-gnu", "Linux", "ARM64", True),
            ("aarch64-apple-darwin", "macOS", "ARM64", True),
            ("aarch64-apple-darwin", "Linux", "ARM64", False),
            ("aarch64-unknown-linux-gnu", "macOS", "ARM64", False),
            ("aarch64-apple-darwin", "macOS", "X64", False),
            ("x86_64-apple-darwin", "macOS", "X64", False),
        ],
    )
    def test_runner_must_match_build_target(
        self,
        tmp_path: pathlib.Path,
        build_target: str,
        runner_os: str,
        runner_arch: str,
        ok: bool,
    ) -> None:
        """No leg cross-builds between operating systems or architectures."""
        script = step(load_action(_ACTION_PATH), "Check runner matches build target")[
            "run"
        ]
        result = subprocess.run(
            ["bash", "-c", script],
            cwd=tmp_path,
            env={
                "PATH": os.environ["PATH"],
                "BUILD_TARGET": build_target,
                "RUNNER_OS_NAME": runner_os,
                "RUNNER_ARCH_NAME": runner_arch,
            },
            text=True,
            capture_output=True,
        )
        assert (result.returncode == 0) is ok, result.stderr


class TestBuildStepEnvironment:
    """The build step dispatches on the profile and invokes just, which
    drives maturin/cargo: the provisioning environment exported by the
    ARM-only step must already be visible to it."""

    @pytest.mark.parametrize(
        ("profile", "recipe"),
        [("release", "py-release-wheel"), ("debug", "py-dev-wheel")],
    )
    def test_invokes_the_profile_recipe_with_provisioning_env(
        self, tmp_path: pathlib.Path, profile: str, recipe: str
    ) -> None:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        just = bin_dir / "just"
        just.write_text(
            "#!/usr/bin/env bash\n"
            'printf "%s\\n" "$@" > just-args.txt\n'
            "env | sort > just-env.txt\n",
            encoding="utf-8",
        )
        just.chmod(0o755)

        subprocess.run(
            [
                "bash",
                "-c",
                step(load_action(_ACTION_PATH), "Build Python wheels")["run"],
            ],
            cwd=tmp_path,
            env={
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "INPUTS_CARGO_PROFILE": profile,
                "RUNNER_OS_NAME": "Linux",
                "MATURIN_TARGET": "aarch64-unknown-linux-gnu",
                "MATURIN_COMPATIBILITY": "manylinux_2_35",
                "OPENBLAS_LIB_DIR": "/home/runner/.cache/empiroar-arm-blas/"
                "aarch64-unknown-linux-gnu/lib",
                "OPENBLAS_PROVISION_ID": "fingerprint-arm",
            },
            check=True,
            text=True,
            capture_output=True,
        )

        assert (tmp_path / "just-args.txt").read_text(encoding="utf-8").split() == [
            recipe
        ]
        dumped: dict[str, str] = {}
        for line in (
            (tmp_path / "just-env.txt").read_text(encoding="utf-8").splitlines()
        ):
            key, _, value = line.partition("=")
            dumped[key] = value
        assert dumped["OPENBLAS_LIB_DIR"].endswith("/lib")
        assert dumped["OPENBLAS_PROVISION_ID"] == "fingerprint-arm"


def test_native_macos_build_needs_no_zig_variables(tmp_path: pathlib.Path) -> None:
    """The macOS build runs just without MATURIN_TARGET/MATURIN_COMPATIBILITY (the
    justfile's non-Zig path) but insists on the deployment target that tags the
    wheel."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    just = bin_dir / "just"
    just.write_text(
        '#!/usr/bin/env bash\necho "$@" > just-args.txt\n', encoding="utf-8"
    )
    just.chmod(0o755)
    script = step(load_action(_ACTION_PATH), "Build Python wheels")["run"]
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "INPUTS_CARGO_PROFILE": "release",
        "RUNNER_OS_NAME": "macOS",
    }

    missing = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert missing.returncode != 0
    assert "MACOSX_DEPLOYMENT_TARGET must be set" in missing.stderr

    subprocess.run(
        ["bash", "-c", script],
        cwd=tmp_path,
        env={**env, "MACOSX_DEPLOYMENT_TARGET": "11.0"},
        check=True,
        text=True,
        capture_output=True,
    )
    assert (tmp_path / "just-args.txt").read_text().split() == ["py-release-wheel"]


class TestRestrictPublishSet:
    """The publish filtering: non-x86 legs keep only wheels whose
    platform tag carries the leg's arch, dropping the py3-none-any wheels
    the x86 leg publishes once for every architecture."""

    @staticmethod
    def _wheels() -> dict[str, list[str]]:
        return {
            "dist/empiroar": [
                "empiroar-0.1.0-cp311-abi3-manylinux_2_35_aarch64.whl",
                "empiroar_viz-0.1.0-py3-none-any.whl",
                "empiroar_testkit-0.1.0-py3-none-any.whl",
            ],
            "dist/empiroar-profile": [
                "empiroar-0.1.0.release-cp311-abi3-manylinux_2_35_aarch64.whl",
                "empiroar_viz-0.1.0.release-py3-none-any.whl",
            ],
        }

    def test_macos_leg_keeps_only_its_macosx_wheels(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "dist" / "empiroar").mkdir(parents=True)
        names = [
            "empiroar-0.1.0-cp311-abi3-macosx_11_0_arm64.whl",
            "empiroar_simulation-0.1.0-cp311-abi3-macosx_11_0_arm64.whl",
            "empiroar_viz-0.1.0-py3-none-any.whl",
        ]
        for name in names:
            (tmp_path / "dist" / "empiroar" / name).touch()
        step_script = step(
            load_action(_ACTION_PATH),
            "Restrict publish set to platform-specific wheels",
        )["run"]
        subprocess.run(
            ["bash", "-c", step_script],
            cwd=tmp_path,
            env={"PATH": os.environ["PATH"], "PLATFORM_MARKER": "macosx_"},
            check=True,
            text=True,
            capture_output=True,
        )
        kept = sorted(p.name for p in (tmp_path / "dist" / "empiroar").glob("*.whl"))
        assert kept == sorted(names[:2])

    @pytest.mark.parametrize(
        ("arch_suffix", "kept_only_aarch64"),
        [("aarch64", True), ("", False)],
    )
    def test_publish_set_filtering_by_leg(
        self,
        tmp_path: pathlib.Path,
        arch_suffix: str,
        kept_only_aarch64: bool,
    ) -> None:
        """An empty marker (x86 leg) must not delete anything: the step's guard
        condition skips it, and the step itself refuses to run without a marker
        rather than deleting every wheel."""
        wheels = self._wheels()
        for directory, names in wheels.items():
            (tmp_path / directory).mkdir(parents=True)
            for name in names:
                (tmp_path / directory / name).touch()

        if not arch_suffix:
            guard = step(
                load_action(_ACTION_PATH),
                "Restrict publish set to platform-specific wheels",
            )["if"]
            assert guard == "env.PR_ALIAS_ARCH_SUFFIX != ''"
            return

        subprocess.run(
            [
                "bash",
                "-c",
                step(
                    load_action(_ACTION_PATH),
                    "Restrict publish set to platform-specific wheels",
                )["run"],
            ],
            cwd=tmp_path,
            env={"PATH": os.environ["PATH"], "PLATFORM_MARKER": arch_suffix},
            check=True,
            text=True,
            capture_output=True,
        )

        kept = {
            directory: sorted(p.name for p in (tmp_path / directory).glob("*.whl"))
            for directory in wheels
        }
        if kept_only_aarch64:
            assert kept["dist/empiroar"] == [
                "empiroar-0.1.0-cp311-abi3-manylinux_2_35_aarch64.whl"
            ]
            assert kept["dist/empiroar-profile"] == [
                "empiroar-0.1.0.release-cp311-abi3-manylinux_2_35_aarch64.whl"
            ]
        else:
            assert kept == wheels


class TestZigHostSelection(ZigHostSelectionMixin):
    """See ``_arm_build_action_helpers.ZigHostSelectionMixin``."""

    action_path = _ACTION_PATH


class TestWheelsRunnerMatrix:
    """The native runner routing in the calling workflows: each wheels leg
    selects its own runner while the deep-checkout version contract, the
    artifact upload a downstream publishing pipeline consumes stay unchanged."""

    @staticmethod
    def _jobs(workflow_name: str) -> dict[str, typing.Any]:
        return load_workflow(REPO_ROOT / ".github" / "workflows" / workflow_name)[
            "jobs"
        ]

    @staticmethod
    def _assert_deep_checkout(job: dict[str, typing.Any]) -> None:
        # The deep checkout is load-bearing publication semantics: dunamai
        # derives the published version from the full history and tags.
        checkout = next(s for s in job["steps"] if s["name"] == "Checkout code")
        assert checkout["with"] == {
            "persist-credentials": False,
            "fetch-depth": 0,
            "fetch-tags": True,
        }

    def test_main_wheels_route_each_leg_to_its_own_runner(self) -> None:
        job = self._jobs("ci-main.yml")["wheels-build"]

        assert_per_leg_runner_matrix(job)
        self._assert_deep_checkout(job)
        build = next(s for s in job["steps"] if s["name"] == "Build Python wheels")
        assert build["uses"] == "./.github/actions/build-wheels"
        assert build["with"] == {
            "build_target": "${{ matrix.build_target }}",
            "build_compatibility": "${{ matrix.build_compatibility }}",
            "rustflags": "${{ matrix.rustflags }}",
            "cargo_profile": "${{ env.CARGO_PROFILE }}",
            # The artifacts a downstream publishing pipeline consumes.
            "upload_artifacts": "true",
            "artifact_arch": "${{ matrix.arch }}",
        }
        assert "id-token" not in job["permissions"]

    @pytest.mark.parametrize("leg", EXPECTED_WHEELS_MATRIX, ids=lambda leg: leg["arch"])
    def test_pr_wheels_build_one_job_per_leg(self, leg: dict[str, str]) -> None:
        """ci-pr.yml splits the matrix into one job per architecture so the
        arm64 build can skip drafts without allocating a runner.

        The display names are a contract with the downstream publishing
        pipeline, which matches them exactly and needs both jobs to exist in
        every run (a skipped arm64 job is fine; a missing one never publishes).
        """
        jobs = self._jobs("ci-pr.yml")
        assert "wheels-build" not in jobs
        job = jobs[f"wheels-build-{leg['arch']}"]

        assert job["name"] == f"Python Build ({leg['arch']})"
        assert job["runs-on"] == leg["runner"]
        # Source changes build x86 on drafts and both architectures when ready.
        assert job["needs"] == ["changes", "source-checks", "license-check"]
        predicate = "run_full" if leg["arch"] == "arm64" else "run_source"
        assert job["if"] == f"needs.changes.outputs.{predicate} == 'true'"

        self._assert_deep_checkout(job)
        build = next(s for s in job["steps"] if s["name"] == "Build Python wheels")
        assert build["uses"] == "./.github/actions/build-wheels"
        assert build["with"] == {
            "build_target": leg["build_target"],
            "build_compatibility": leg["build_compatibility"],
            "rustflags": leg["rustflags"],
            "cargo_profile": "${{ env.CARGO_PROFILE }}",
            "upload_artifacts": "true",
            "artifact_arch": leg["arch"],
            # PR wheels carry the PR number, so the uploaded artifacts include
            # the profile-qualified and stable-alias label sets.
            "pr_number": "${{ github.event.pull_request.number }}",
        }
        assert "id-token" not in job["permissions"]

    def test_pr_builds_the_macos_arm64_wheels_into_the_artifact_family(self) -> None:
        """The PR workflow builds the macOS leg the PyPI release publishes, on a
        macOS runner, smoke-tests it, and uploads it as the third leg of the
        ``wheels-*`` family the downstream publishing pipeline consumes.

        The display name is part of that contract, like the Linux legs'.
        """
        jobs = self._jobs("ci-pr.yml")
        job = jobs["wheels-build-macos-arm64"]

        assert job["name"] == "Python Build (macOS arm64)"
        assert job["runs-on"] == "macos-15"
        assert job["needs"] == ["changes", "source-checks", "license-check"]
        assert job["if"] == "needs.changes.outputs.run_full == 'true'"
        self._assert_deep_checkout(job)
        build = next(s for s in job["steps"] if s["name"] == "Build Python wheels")
        assert build["uses"] == "./.github/actions/build-wheels"
        assert build["with"] == {
            "build_target": "aarch64-apple-darwin",
            "rustflags": "",
            "cargo_profile": "${{ env.CARGO_PROFILE }}",
            # wheels-macos-arm64-<profile>-{raw,profile,pr}.
            "upload_artifacts": "true",
            "artifact_arch": "macos-arm64",
            # Relabels to the profile version the x86 pure wheels carry, and
            # builds the `.macosarm64` PR-alias set.
            "pr_number": "${{ github.event.pull_request.number }}",
        }
        smoke = next(
            s for s in job["steps"] if "smoke_native_wheels" in s.get("run", "")
        )
        assert smoke["run"] == (
            "python3 .github/scripts/smoke_native_wheels.py dist/empiroar"
        )
        assert "id-token" not in job["permissions"]
        # The build action uploads the family; no ad hoc artifact on the side.
        assert not any(
            s.get("uses", "").startswith("actions/upload-artifact")
            for s in job["steps"]
        )
        tests = jobs["python-wheel-tests-macos-arm64"]
        downloads = [
            s["with"]["name"]
            for s in tests["steps"]
            if s.get("uses", "").startswith("actions/download-artifact")
        ]
        assert "wheels-macos-arm64-${{ env.CARGO_PROFILE }}-profile" in downloads

    @pytest.mark.parametrize(
        ("job_id", "runner", "marker", "native_build"),
        [
            (
                "python-wheel-tests-arm64",
                "ubuntu-24.04-arm",
                "linux_aarch64",
                "wheels-build-arm64",
            ),
            (
                "python-wheel-tests-macos-arm64",
                "macos-15",
                "macos",
                "wheels-build-macos-arm64",
            ),
        ],
    )
    def test_pr_runs_the_platform_specific_tests_on_native_wheels(
        self, job_id: str, runner: str, marker: str, native_build: str
    ) -> None:
        """Each non-x86 platform runs only its platform-marked tests, on its own
        runner, against the wheels its own build produced. The x86_64 ones run in
        python-wheel-tests, which is on x86_64."""
        jobs = self._jobs("ci-pr.yml")
        job = jobs[job_id]

        assert job["runs-on"] == runner
        assert job["needs"] == ["wheels-build-x86", native_build]
        assert job["if"] == "github.event.pull_request.draft != true"
        tests = next(
            s for s in job["steps"] if s.get("uses", "").endswith("python-wheel-tests")
        )
        assert tests["with"] == {
            "wheel_dir": "dist/wheels-under-test",
            "pytest_marker": f"{marker} and not integration",
            "coverage": "false",
        }
        # The pure-Python wheels come from the x86 build, which is the only one that
        # keeps them, and only they are taken from it: its native wheels do not
        # install on another platform.
        copy = next(
            s for s in job["steps"] if s["name"].startswith("Add the pure-Python")
        )
        assert (
            copy["run"]
            == "cp dist/x86-wheels/*-py3-none-any.whl dist/wheels-under-test/"
        )
        gate = jobs["ci-gate"]
        assert job_id in gate["needs"]

    def test_main_builds_and_uploads_the_macos_arm64_wheels(self) -> None:
        """Main builds the native macOS wheels the release publishes, smoke-tests
        them and uploads them as the third leg of the ``wheels-*`` family the
        downstream publishing pipeline consumes. The display name is part of that
        contract."""
        jobs = self._jobs("ci-main.yml")
        job = jobs["wheels-build-macos-arm64"]

        assert job["name"] == "Python Wheels Build (macOS arm64)"
        assert job["runs-on"] == "macos-15"
        assert job["needs"] == ["changes", "source-checks", "license-check"]
        assert job["if"] == "needs.changes.outputs.run_source == 'true'"
        self._assert_deep_checkout(job)
        build = next(s for s in job["steps"] if s["name"] == "Build Python wheels")
        assert build["with"] == {
            "build_target": "aarch64-apple-darwin",
            "rustflags": "",
            "cargo_profile": "${{ env.CARGO_PROFILE }}",
            # wheels-macos-arm64-<profile>-raw; main has no pr_number.
            "upload_artifacts": "true",
            "artifact_arch": "macos-arm64",
        }
        smoke = next(
            s for s in job["steps"] if "smoke_native_wheels" in s.get("run", "")
        )
        assert smoke["run"] == (
            "python3 .github/scripts/smoke_native_wheels.py dist/empiroar"
        )
        assert "id-token" not in job["permissions"]
        # The build action uploads the family; no ad hoc artifact on the side.
        assert not any(
            s.get("uses", "").startswith("actions/upload-artifact")
            for s in job["steps"]
        )
        assert "wheels-build-macos-arm64" in jobs["ci-gate"]["needs"]

    @pytest.mark.parametrize(
        ("job_id", "runner", "native_build", "native_artifact"),
        [
            (
                "python-wheel-tests-arm64",
                "ubuntu-24.04-arm",
                ["wheels-build"],
                "wheels-arm64-${{ env.CARGO_PROFILE }}-raw",
            ),
            (
                "python-wheel-tests-macos-arm64",
                "macos-15",
                ["wheels-build", "wheels-build-macos-arm64"],
                "wheels-macos-arm64-${{ env.CARGO_PROFILE }}-raw",
            ),
        ],
    )
    def test_main_runs_the_full_unit_suite_on_every_native_wheel_set(
        self,
        job_id: str,
        runner: str,
        native_build: list[str],
        native_artifact: str,
    ) -> None:
        """Main runs the whole ``not integration`` suite (the action's default
        selection, no ``pytest_marker``) on each non-x86 platform's own wheels,
        and publishes the image only after both pass."""
        jobs = self._jobs("ci-main.yml")
        job = jobs[job_id]

        assert job["runs-on"] == runner
        assert job["needs"] == native_build
        assert "if" not in job
        tests = next(
            s for s in job["steps"] if s.get("uses", "").endswith("python-wheel-tests")
        )
        assert tests["with"] == {
            "wheel_dir": "dist/wheels-under-test",
            "coverage": "false",
        }
        downloads = {
            s["with"]["name"]: s["with"]["path"]
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/download-artifact")
        }
        assert downloads == {
            native_artifact: "dist/wheels-under-test",
            "wheels-x86-${{ env.CARGO_PROFILE }}-raw": "dist/x86-wheels",
        }
        copy = next(
            s for s in job["steps"] if s["name"].startswith("Add the pure-Python")
        )
        assert (
            copy["run"]
            == "cp dist/x86-wheels/*-py3-none-any.whl dist/wheels-under-test/"
        )
        assert job_id in jobs["ci-gate"]["needs"]
        assert job_id in jobs["docker"]["needs"]

    def test_pypi_release_smokes_every_leg(self) -> None:
        """The release workflow itself installs and imports each leg's native
        wheels before ``select``, on the runner that built them."""
        job = self._jobs("release-pypi.yml")["build"]
        smoke = next(
            s for s in job["steps"] if "smoke_native_wheels" in s.get("run", "")
        )
        assert "if" not in smoke
        assert smoke["run"] == (
            "python3 .github/scripts/smoke_native_wheels.py dist/empiroar"
        )
