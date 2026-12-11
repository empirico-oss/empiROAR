"""Unit tests for select_pypi_wheels.py, plus drift checks against release-pypi.yml."""

import re
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

import select_pypi_wheels as spw

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-pypi.yml"
EMPIROAR_PYPROJECT = REPO_ROOT / "crates" / "pyo3-empiroar" / "pyproject.toml"
VERSION = "0.3.0"
NATIVE_X86 = f"empiroar-{VERSION}-cp311-abi3-manylinux_2_35_x86_64.whl"
NATIVE_ARM = f"empiroar-{VERSION}-cp311-abi3-manylinux_2_35_aarch64.whl"
NATIVE_MAC = f"empiroar-{VERSION}-cp311-abi3-macosx_11_0_arm64.whl"
WORKFLOWS = f"empiroar_workflows-{VERSION}-py3-none-any.whl"
PACKAGES = ["empiroar", "empiroar-workflows"]
# Rust target triple each release build leg compiles for -> the wheel platform it
# must yield. A leg whose triple is missing here makes the drift tests fail.
TARGET_PLATFORMS = {
    "x86_64-unknown-linux-gnu": "linux-x86_64",
    "aarch64-unknown-linux-gnu": "linux-aarch64",
    "aarch64-apple-darwin": "macos-arm64",
}
PLATFORMS = ["linux-x86_64", "linux-aarch64", "macos-arm64"]


def write_wheel(
    directory: Path,
    filename: str,
    *,
    classifiers=(),
    requires=(),
    license_expression: str | None = "MIT",
    summary: str | None = "A test distribution.",
    project_urls=("Homepage, https://example.org",),
) -> Path:
    """Write a minimal wheel; passing None (or an empty tuple) omits that field."""
    directory.mkdir(parents=True, exist_ok=True)
    name, version = filename.split("-")[:2]
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    if license_expression is not None:
        lines.append(f"License-Expression: {license_expression}")
    if summary is not None:
        lines.append(f"Summary: {summary}")
    lines += [f"Project-URL: {u}" for u in project_urls]
    lines += [f"Classifier: {c}" for c in classifiers]
    lines += [f"Requires-Dist: {r}" for r in requires]
    path = directory / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{name}-{version}.dist-info/METADATA", "\n".join(lines) + "\n"
        )
    return path


class SelectTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def good_set(self) -> None:
        # Mirrors the merged artifacts: the x86 leg ships the full set, the other
        # legs only their platform-specific wheels.
        x86, arm, mac = self.root / "x86", self.root / "arm", self.root / "mac"
        write_wheel(x86, NATIVE_X86)
        write_wheel(
            x86, WORKFLOWS, requires=[f"empiroar=={VERSION}", "gc-batch==0.2.1"]
        )
        write_wheel(x86, f"empiroar_viz-{VERSION}-py3-none-any.whl")
        write_wheel(arm, NATIVE_ARM)
        write_wheel(mac, NATIVE_MAC)

    def problems(self, **kwargs) -> str:
        args = {
            "packages": PACKAGES,
            "required_platforms": PLATFORMS,
            "release_tag": f"v{VERSION}",
        }
        args.update(kwargs)
        with self.assertRaises(spw.SelectionError) as raised:
            spw.select(self.root, **args)
        return str(raised.exception)

    def test_selects_only_allowlisted_packages_across_legs(self) -> None:
        self.good_set()
        selected = spw.select(self.root, PACKAGES, PLATFORMS, f"v{VERSION}")
        self.assertEqual(
            [w.path.name for w in selected],
            [NATIVE_MAC, NATIVE_ARM, NATIVE_X86, WORKFLOWS],
        )

    def test_duplicate_pure_wheel_from_every_leg_is_selected_once(self) -> None:
        self.good_set()
        for leg in ("arm", "mac"):
            write_wheel(self.root / leg, WORKFLOWS, requires=[f"empiroar=={VERSION}"])
        selected = spw.select(self.root, PACKAGES, PLATFORMS, f"v{VERSION}")
        self.assertEqual([w.path.name for w in selected].count(WORKFLOWS), 1)

    def test_no_required_platform_is_a_clear_error(self) -> None:
        self.good_set()
        self.assertIn(
            "no required platforms given", self.problems(required_platforms=[])
        )

    def test_missing_package_fails(self) -> None:
        self.good_set()
        self.assertIn(
            "empiroar-api: no wheel found",
            self.problems(packages=[*PACKAGES, "empiroar-api"]),
        )

    def test_missing_platform_leg_fails(self) -> None:
        for leg, wheel, platform in (
            ("x86", NATIVE_X86, "linux-x86_64"),
            ("arm", NATIVE_ARM, "linux-aarch64"),
            ("mac", NATIVE_MAC, "macos-arm64"),
        ):
            with self.subTest(platform=platform):
                self.good_set()
                (self.root / leg / wheel).unlink()
                self.assertIn(f"empiroar: no {platform} wheel", self.problems())

    def test_artifact_for_one_platform_cannot_satisfy_another(self) -> None:
        """Same CPU on another OS, and same OS on another CPU, are different platforms."""
        cases = {
            "macosx_11_0_arm64": "linux-aarch64",
            "manylinux_2_35_aarch64": "macos-arm64",
            "macosx_11_0_x86_64": "linux-x86_64",
            "manylinux_2_35_x86_64": "macos-arm64",
            "macosx_11_0_arm64.macosx_11_0_x86_64": "linux-x86_64",
        }
        for tag, required in cases.items():
            with self.subTest(wheel=tag, required=required):
                case = Path(tempfile.mkdtemp(dir=self.root))
                write_wheel(case, f"empiroar-{VERSION}-cp311-abi3-{tag}.whl")
                with self.assertRaises(spw.SelectionError) as raised:
                    spw.select(case, ["empiroar"], [required])
                self.assertIn(f"empiroar: no {required} wheel", str(raised.exception))

    def test_compressed_platform_tags_satisfy_each_member(self) -> None:
        write_wheel(
            self.root,
            f"empiroar-{VERSION}-cp311-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        )
        selected = spw.select(self.root, ["empiroar"], ["linux-x86_64"])
        self.assertEqual(len(selected), 1)

    def test_legacy_manylinux_spellings_are_linux(self) -> None:
        for tag in ("manylinux2014_x86_64", "manylinux1_x86_64", "linux_x86_64"):
            with self.subTest(tag=tag):
                case = Path(tempfile.mkdtemp(dir=self.root))
                write_wheel(case, f"empiroar-{VERSION}-cp311-abi3-{tag}.whl")
                self.assertEqual(
                    len(spw.select(case, ["empiroar"], ["linux-x86_64"])), 1
                )

    def test_unrecognised_native_platform_fails(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "mac", f"empiroar-{VERSION}-cp311-abi3-macosx_10_12_x86_64.whl"
        )
        self.assertIn(
            f"empiroar-{VERSION}-cp311-abi3-macosx_10_12_x86_64.whl: platform "
            "macosx_10_12_x86_64 is not one of the required platforms",
            self.problems(),
        )

    def test_every_native_distribution_needs_every_platform(self) -> None:
        self.good_set()
        sim = "empiroar_simulation-{}-cp311-abi3-{}.whl"
        write_wheel(self.root / "x86", sim.format(VERSION, "manylinux_2_35_x86_64"))
        write_wheel(self.root / "arm", sim.format(VERSION, "manylinux_2_35_aarch64"))
        message = self.problems(packages=[*PACKAGES, "empiroar-simulation"])
        self.assertIn("empiroar-simulation: no macos-arm64 wheel", message)
        self.assertNotIn("empiroar-simulation: no linux", message)
        self.assertNotIn("empiroar: no", message)

    def test_local_version_fails(self) -> None:
        write_wheel(
            self.root, "empiroar-0.3.1.dev2+abc123-cp311-abi3-manylinux_2_35_x86_64.whl"
        )
        message = self.problems(
            packages=["empiroar"],
            required_platforms=["linux-x86_64"],
            release_tag="",
        )
        self.assertIn("local metadata", message)

    def test_version_must_match_release_tag(self) -> None:
        self.good_set()
        self.assertIn(
            "does not match release tag v0.3.1", self.problems(release_tag="v0.3.1")
        )

    def test_tag_without_v_prefix_fails(self) -> None:
        self.good_set()
        self.assertIn("must be v<version>", self.problems(release_tag=VERSION))

    def test_empty_release_tag_skips_tag_comparison(self) -> None:
        self.good_set()
        self.assertEqual(len(spw.select(self.root, PACKAGES, PLATFORMS, "")), 4)

    def test_disagreeing_versions_fail(self) -> None:
        self.good_set()
        (self.root / "x86" / WORKFLOWS).unlink()
        write_wheel(self.root, "empiroar_workflows-0.3.1-py3-none-any.whl")
        self.assertIn("disagree on version", self.problems(release_tag=""))

    def test_do_not_upload_classifier_fails(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "x86",
            WORKFLOWS,
            classifiers=[spw.DO_NOT_UPLOAD],
            requires=[f"empiroar=={VERSION}"],
        )
        self.assertIn(
            f"{WORKFLOWS}: carries the 'Private :: Do Not Upload' classifier",
            self.problems(),
        )

    def test_missing_license_expression_fails(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "x86",
            WORKFLOWS,
            requires=[f"empiroar=={VERSION}"],
            license_expression=None,
        )
        self.assertIn(f"{WORKFLOWS}: no License-Expression", self.problems())

    def test_blank_summary_fails(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "x86",
            WORKFLOWS,
            requires=[f"empiroar=={VERSION}"],
            summary="   ",
        )
        self.assertIn(f"{WORKFLOWS}: no Summary", self.problems())

    def test_missing_summary_fails(self) -> None:
        self.good_set()
        write_wheel(self.root / "arm", NATIVE_ARM, summary=None)
        self.assertIn(f"{NATIVE_ARM}: no Summary", self.problems())

    def test_missing_project_url_fails(self) -> None:
        self.good_set()
        write_wheel(self.root / "mac", NATIVE_MAC, project_urls=())
        self.assertIn(f"{NATIVE_MAC}: no Project-URL", self.problems())

    def test_every_missing_field_is_reported_at_once(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "arm",
            NATIVE_ARM,
            license_expression=None,
            summary=None,
            project_urls=(),
        )
        message = self.problems()
        for field in ("License-Expression", "Summary", "Project-URL"):
            self.assertIn(f"{NATIVE_ARM}: no {field}", message)

    def test_stale_sibling_pin_fails(self) -> None:
        self.good_set()
        write_wheel(self.root / "x86", WORKFLOWS, requires=["empiroar==0.2.9"])
        self.assertIn("pins empiroar==0.2.9, expected 0.3.0", self.problems())

    def test_pins_on_unpublished_packages_are_ignored(self) -> None:
        self.good_set()
        write_wheel(
            self.root / "x86",
            WORKFLOWS,
            requires=[f"empiroar=={VERSION}", "gc-batch==0.2.1 ; python_version>'3'"],
        )
        self.assertEqual(
            len(spw.select(self.root, PACKAGES, PLATFORMS, f"v{VERSION}")), 4
        )

    def test_main_copies_selection_and_reports_errors(self) -> None:
        self.good_set()
        out = self.root / "out"
        argv = [
            "--source",
            str(self.root / "x86"),
            "--out",
            str(out),
            "--packages",
            "empiroar",
        ]
        self.assertEqual(spw.main([*argv, "--require-platform", "linux-x86_64"]), 0)
        self.assertEqual(
            sorted(str(p.relative_to(out)) for p in out.rglob("*.whl")),
            [f"empiroar/{NATIVE_X86}"],
        )
        self.assertEqual(spw.main([*argv, "--require-platform", "macos-arm64"]), 1)

    def test_main_writes_one_directory_per_package(self) -> None:
        """Each publish matrix leg uploads dist/<package>/ through its own
        environment, so a directory must hold exactly one package's wheels."""
        self.good_set()
        out = self.root / "out"
        argv = ["--source", str(self.root), "--out", str(out)]
        argv += ["--packages", " ".join(PACKAGES)]
        for platform in PLATFORMS:
            argv += ["--require-platform", platform]
        self.assertEqual(spw.main(argv), 0)
        layout = {d.name: sorted(p.name for p in d.iterdir()) for d in out.iterdir()}
        self.assertEqual(
            layout,
            {
                "empiroar": sorted([NATIVE_ARM, NATIVE_MAC, NATIVE_X86]),
                "empiroar-workflows": [WORKFLOWS],
            },
        )


def write_stamp(directory: Path, version: str | None) -> Path:
    stamp = directory / "build-version.toml"
    if version is None:
        stamp.write_text("[env]\n")
        return stamp
    stamp.write_text(f'[env]\nEMPIROAR_BUILD_VERSION = "{version}"\n')
    return stamp


class CargoVersionTests(unittest.TestCase):
    """The Rust build version must equal the release, because `empiroar --version`
    and result metadata read it rather than the tag."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def select(
        self, wheel_version: str, cargo_version: str | None, tag: str = ""
    ) -> list:
        """Build one wheel plus a workspace manifest in a fresh directory, then select."""
        case = Path(tempfile.mkdtemp(dir=self.root))
        name = f"empiroar-{wheel_version}-cp311-abi3-manylinux_2_35_x86_64.whl"
        write_wheel(case / "dist", name)
        stamp = write_stamp(case, cargo_version)
        return spw.select(case / "dist", ["empiroar"], ["linux-x86_64"], tag, stamp)

    def failure(self, wheel_version: str, cargo_version: str | None) -> str:
        with self.assertRaises(spw.SelectionError) as raised:
            self.select(wheel_version, cargo_version)
        return str(raised.exception)

    def test_matching_version_passes(self) -> None:
        self.assertEqual(len(self.select("0.3.0", "0.3.0", "v0.3.0")), 1)

    def test_stale_cargo_version_fails(self) -> None:
        message = self.failure("0.3.0", "0.1.2")
        self.assertIn(
            "Rust build version is 0.1.2, but the release is 0.3.0",
            message,
        )
        self.assertIn("EMPIROAR_BUILD_VERSION", message)

    def test_cargo_prerelease_matches_pep440_spelling(self) -> None:
        for wheel, cargo in (
            ("0.3.0rc1", "0.3.0-rc.1"),
            ("0.3.0rc1", "0.3.0-rc1"),
            ("0.3.0a2", "0.3.0-alpha.2"),
            ("0.3.0b1", "0.3.0-beta.1"),
        ):
            with self.subTest(cargo=cargo):
                self.assertEqual(len(self.select(wheel, cargo)), 1)

    def test_prerelease_does_not_accept_the_final_base(self) -> None:
        for wheel in ("0.3.0rc1", "0.3.0a2", "0.3.0b1"):
            with self.subTest(wheel=wheel):
                message = self.failure(wheel, "0.3.0")
                self.assertIn(f"the build version must be {wheel}", message)

    def test_prerelease_with_a_different_base_fails(self) -> None:
        message = self.failure("0.3.0rc1", "0.2.9")
        self.assertIn("the build version must be 0.3.0rc1)", message)

    def test_final_release_does_not_accept_a_leftover_cargo_prerelease(self) -> None:
        message = self.failure("0.3.0", "0.3.0-rc.1")
        self.assertIn("the build version must be 0.3.0)", message)

    def test_non_release_cargo_version_fails(self) -> None:
        self.assertIn("is not a release version", self.failure("0.3.0", "0.3.0-dev.1"))

    def test_missing_workspace_version_fails(self) -> None:
        self.assertIn("EMPIROAR_BUILD_VERSION is missing", self.failure("0.3.0", None))

    def test_without_manifest_the_check_is_skipped(self) -> None:
        write_wheel(self.root, "empiroar-0.3.0-cp311-abi3-manylinux_2_35_x86_64.whl")
        self.assertEqual(len(spw.select(self.root, ["empiroar"], ["linux-x86_64"])), 1)


class WorkflowDriftTests(unittest.TestCase):
    """Keeps release-pypi.yml and this script's contract in step."""

    def setUp(self) -> None:
        self.text = WORKFLOW.read_text()

    def test_build_matrix_covers_every_required_platform(self) -> None:
        required = set(re.findall(r"--require-platform (\S+)", self.text))
        legs = re.findall(r"^\s+build_target: ([a-z0-9_-]+)$", self.text, re.MULTILINE)
        targets = {TARGET_PLATFORMS[leg] for leg in legs}
        self.assertEqual(len(legs), len(targets), "two legs build the same platform")
        self.assertTrue(required)
        self.assertEqual(required, targets)

    def test_each_leg_builds_natively_for_its_own_platform(self) -> None:
        """The runner image must be the target's OS: no leg cross-builds."""
        runners = {
            "linux": "ubuntu-",
            "macos": "macos-",
        }
        legs = re.findall(r"runner: (\S+)\n\s+build_target: (\S+)\n", self.text)
        self.assertEqual(len(legs), len(TARGET_PLATFORMS))
        for runner, target in legs:
            os_name = TARGET_PLATFORMS[target].split("-")[0]
            self.assertTrue(
                runner.startswith(runners[os_name]),
                f"{target} must build on a {os_name} runner, not {runner}",
            )

    def test_every_job_is_gated_on_the_opt_in_variable(self) -> None:
        jobs = self.text.split("\njobs:\n", 1)[1]
        # re.split with one group yields ["", name1, body1, name2, body2, ...].
        parts = re.split(r"^  ([a-z][a-z0-9-]*):[ \t]*$", jobs, flags=re.MULTILINE)[1:]
        bodies = dict(zip(parts[::2], parts[1::2]))
        self.assertTrue(bodies)
        for name, body in bodies.items():
            self.assertIn(
                "vars.PYPI_PUBLISH_ENABLED == 'true'", body, f"job {name} is not gated"
            )

    def test_select_step_checks_the_rust_build_version(self) -> None:
        self.assertIn("--rust-version-stamp", self.text)
        self.assertIn("build-version.toml", self.text)
        # `|` is literal in minimatch, so the two artifacts are two downloads.
        self.assertIn("pattern: wheels-*-release-raw", self.text)
        self.assertIn("name: wheels-rust-version-release", self.text)
        self.assertNotIn("wheels-*-release-raw|", self.text)
        self.assertIn("CITATION.cff", self.text)
        self.assertIn("--citation CITATION.cff", self.text)

    def test_each_package_publishes_through_its_own_environment(self) -> None:
        """PyPI refuses a pending publisher that duplicates another's owner,
        repository, workflow and environment, so each package needs its own."""
        for index in ("pypi", "testpypi"):
            body = re.search(
                rf"^  {index}:\n((?:(?:    .*)?\n)+)", self.text, flags=re.MULTILINE
            )
            self.assertIsNotNone(body, f"job {index} not found")
            job = body[1]
            self.assertIn(
                "package: ${{ fromJSON(needs.select.outputs.packages) }}", job
            )
            self.assertIn(f"name: {index}-${{{{ matrix.package }}}}", job)
            self.assertIn("packages-dir: dist/${{ matrix.package }}/", job)
            self.assertIn("fail-fast: false", job)

    def test_every_extra_names_a_published_package(self) -> None:
        """An extra naming an unpublished package fails to install from PyPI."""
        block = re.search(
            r"^  PYPI_PACKAGES: >-\n((?:    \S+\n)+)", self.text, flags=re.MULTILINE
        )
        self.assertIsNotNone(block, "PYPI_PACKAGES block not found")
        published = {spw.normalize(name) for name in block[1].split()}
        extras = tomllib.loads(EMPIROAR_PYPROJECT.read_text())["project"][
            "optional-dependencies"
        ]
        for extra, requirements in extras.items():
            for requirement in requirements:
                name = spw.normalize(
                    re.split(r"[\s;\[<>=!~]", requirement, maxsplit=1)[0]
                )
                if name.startswith("empiroar"):
                    self.assertIn(
                        name, published, f"empiroar[{extra}] needs {name} on PyPI"
                    )


if __name__ == "__main__":
    unittest.main()
