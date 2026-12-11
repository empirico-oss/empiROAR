"""Unit tests for the host detection and wheel selection in smoke_native_wheels.py."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from unittest import mock

import smoke_native_wheels as smoke

MAC = "macosx_11_0_arm64"
X86 = "manylinux_2_35_x86_64"
ARM = "manylinux_2_35_aarch64"


class FindNativeWheelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def touch(self, *names: str) -> None:
        for name in names:
            (self.root / name).touch()

    def test_selects_each_native_distribution_by_name_and_tag(self) -> None:
        self.touch(
            f"empiroar-0.3.0-cp311-abi3-{MAC}.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{MAC}.whl",
            "empiroar_viz-0.3.0-py3-none-any.whl",
        )
        wheels = smoke.find_native_wheels(self.root, "macos-arm64")
        self.assertEqual(
            {name: path.name for name, path in wheels.items()},
            {
                "empiroar": f"empiroar-0.3.0-cp311-abi3-{MAC}.whl",
                "empiroar-simulation": f"empiroar_simulation-0.3.0-cp311-abi3-{MAC}.whl",
            },
        )

    def test_other_platforms_do_not_count(self) -> None:
        self.touch(
            f"empiroar-0.3.0-cp311-abi3-{MAC}.whl",
            "empiroar_simulation-0.3.0-cp311-abi3-manylinux_2_35_aarch64.whl",
            "empiroar_simulation-0.3.0-cp311-abi3-macosx_11_0_x86_64.whl",
        )
        with self.assertRaises(smoke.SmokeError) as raised:
            smoke.find_native_wheels(self.root, "macos-arm64")
        self.assertIn("empiroar-simulation: expected one", str(raised.exception))
        self.assertNotIn("empiroar: expected", str(raised.exception))

    def test_two_wheels_for_one_distribution_are_ambiguous(self) -> None:
        self.touch(
            f"empiroar-0.3.0-cp311-abi3-{MAC}.whl",
            "empiroar-0.3.0-cp311-abi3-macosx_14_0_arm64.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{MAC}.whl",
        )
        with self.assertRaises(smoke.SmokeError) as raised:
            smoke.find_native_wheels(self.root, "macos-arm64")
        self.assertIn("found 2", str(raised.exception))

    def test_linux_hosts_select_their_own_architecture(self) -> None:
        self.touch(
            f"empiroar-0.3.0-cp311-abi3-{X86}.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{X86}.whl",
            f"empiroar-0.3.0-cp311-abi3-{ARM}.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{ARM}.whl",
            "empiroar_viz-0.3.0-py3-none-any.whl",
        )
        for host, tag in (("linux-x86_64", X86), ("linux-aarch64", ARM)):
            with self.subTest(host=host):
                wheels = smoke.find_native_wheels(self.root, host)
                self.assertEqual(
                    {path.name for path in wheels.values()},
                    {
                        f"empiroar-0.3.0-cp311-abi3-{tag}.whl",
                        f"empiroar_simulation-0.3.0-cp311-abi3-{tag}.whl",
                    },
                )

    def test_compressed_tag_sets_are_matched_per_component(self) -> None:
        self.touch(
            "empiroar-0.3.0-cp311-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{X86}.whl",
        )
        wheels = smoke.find_native_wheels(self.root, "linux-x86_64")
        self.assertEqual(set(wheels), {"empiroar", "empiroar-simulation"})

    def test_a_wheel_for_another_platform_never_satisfies_the_host(self) -> None:
        self.touch(
            f"empiroar-0.3.0-cp311-abi3-{ARM}.whl",
            f"empiroar_simulation-0.3.0-cp311-abi3-{ARM}.whl",
        )
        with self.assertRaises(smoke.SmokeError) as raised:
            smoke.find_native_wheels(self.root, "linux-x86_64")
        self.assertIn("expected one linux-x86_64 wheel", str(raised.exception))


NOTICE = b"# Third-party notices for empiroar\n"
LICENSES = b"# Third-party licenses\n"
CANONICAL = {
    "empiroar": {
        "THIRD_PARTY_NOTICES.md": NOTICE,
        "THIRD_PARTY_LICENSES.md": LICENSES,
    },
    "empiroar-simulation": {"THIRD_PARTY_LICENSES.md": LICENSES},
}


def build_wheel(
    path: Path,
    distribution: str = "empiroar",
    *,
    members: dict[str, bytes] | None = None,
    license_files: tuple[str, ...] | None = None,
    legacy: bool = False,
    intel: bool = True,
) -> Path:
    """Write a minimal wheel with the license layout under test."""
    members = CANONICAL[distribution] if members is None else members
    if license_files is None:
        license_files = ("LICENSE", *CANONICAL[distribution])
    dist_info = f"{distribution.replace('-', '_')}-0.3.0.dist-info"
    headers = "".join(f"License-File: {name}\n" for name in license_files)
    metadata = f"Metadata-Version: 2.4\nName: {distribution}\n{headers}\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/licenses/LICENSE", "MIT")
        for name, data in members.items():
            archive.writestr(f"{dist_info}/licenses/{name}", data)
        if legacy:
            archive.writestr(smoke.LEGACY_NOTICE_MEMBER, NOTICE)
        if distribution == "empiroar":
            for member in smoke.INTEL_NOTICE_MEMBERS if intel else ():
                archive.writestr(member, b"\xa9 Intel")
    return path


class VerifyWheelLicenseFilesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def check(self, distribution: str = "empiroar", **layout: object) -> None:
        wheel = build_wheel(self.root / f"{distribution}.whl", distribution, **layout)  # type: ignore[arg-type]
        smoke.verify_wheel_license_files(wheel, distribution, CANONICAL[distribution])

    def test_required_files_per_distribution(self) -> None:
        self.assertEqual(
            smoke.REQUIRED_LICENSE_FILES["empiroar"],
            ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.md"),
        )
        self.assertEqual(
            smoke.REQUIRED_LICENSE_FILES["empiroar-simulation"],
            ("THIRD_PARTY_LICENSES.md",),
        )

    def test_pep_639_layout_passes_for_each_distribution(self) -> None:
        for distribution in CANONICAL:
            with self.subTest(distribution):
                self.check(distribution)

    def test_each_deviation_is_reported(self) -> None:
        cases = {
            "notice not declared": (
                {"license_files": ("LICENSE", "THIRD_PARTY_LICENSES.md")},
                "METADATA lacks `License-File: THIRD_PARTY_NOTICES.md`",
            ),
            "licenses not declared": (
                {"license_files": ("LICENSE", "THIRD_PARTY_NOTICES.md")},
                "METADATA lacks `License-File: THIRD_PARTY_LICENSES.md`",
            ),
            "project license not declared": (
                {"license_files": tuple(CANONICAL["empiroar"])},
                "METADATA lacks `License-File: LICENSE`",
            ),
            "notice member missing": (
                {"members": {"THIRD_PARTY_LICENSES.md": LICENSES}},
                "licenses/THIRD_PARTY_NOTICES.md is missing from the wheel",
            ),
            "licenses member missing": (
                {"members": {"THIRD_PARTY_NOTICES.md": NOTICE}},
                "licenses/THIRD_PARTY_LICENSES.md is missing from the wheel",
            ),
            "member differs": (
                {
                    "members": {
                        **CANONICAL["empiroar"],
                        "THIRD_PARTY_LICENSES.md": b"stale",
                    }
                },
                "differs from the repository THIRD_PARTY_LICENSES.md",
            ),
            "legacy member still packaged": (
                {"legacy": True},
                smoke.LEGACY_NOTICE_MEMBER,
            ),
            "intel notices dropped": ({"intel": False}, "intel-mkl-2020.1/license.txt"),
        }
        for name, (layout, expected) in cases.items():
            with self.subTest(name):
                with self.assertRaises(smoke.SmokeError) as raised:
                    self.check(**layout)
                self.assertIn(expected, str(raised.exception))

    def test_simulation_wheel_must_carry_the_licenses_file(self) -> None:
        with self.assertRaises(smoke.SmokeError) as raised:
            self.check("empiroar-simulation", members={})
        self.assertIn(
            "licenses/THIRD_PARTY_LICENSES.md is missing", str(raised.exception)
        )

    def test_simulation_wheel_needs_no_notice_or_intel_files(self) -> None:
        self.check("empiroar-simulation", intel=False)

    def test_wheel_without_metadata_is_rejected(self) -> None:
        wheel = self.root / "empty.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("empiroar/__init__.py", "")
        with self.assertRaises(smoke.SmokeError):
            smoke.verify_wheel_license_files(wheel, "empiroar", CANONICAL["empiroar"])


class VerifyInstalledLicenseFilesTests(unittest.TestCase):
    def verify(self, state: dict[str, object], distribution: str = "empiroar") -> None:
        completed = subprocess.CompletedProcess([], 0, json.dumps(state), "")
        with mock.patch.object(smoke.subprocess, "run", return_value=completed):
            smoke.verify_installed_license_files(
                Path(sys.executable), Path("."), distribution, CANONICAL[distribution]
            )

    def digests(self, distribution: str = "empiroar") -> dict[str, str]:
        return {
            name: hashlib.sha256(data).hexdigest()
            for name, data in CANONICAL[distribution].items()
        }

    def test_matching_installed_files_pass(self) -> None:
        for distribution in CANONICAL:
            with self.subTest(distribution):
                state = {"sha256": self.digests(distribution), "legacy": False}
                self.verify(state, distribution)

    def test_missing_or_different_installed_file_fails(self) -> None:
        for bad in (None, hashlib.sha256(b"other").hexdigest()):
            with self.subTest(bad=bad):
                sha256 = {**self.digests(), "THIRD_PARTY_LICENSES.md": bad}
                with self.assertRaises(smoke.SmokeError) as raised:
                    self.verify({"sha256": sha256, "legacy": False})
                self.assertIn("THIRD_PARTY_LICENSES.md", str(raised.exception))

    def test_legacy_package_copy_fails(self) -> None:
        with self.assertRaises(smoke.SmokeError):
            self.verify({"sha256": self.digests(), "legacy": True})

    def test_snippet_reads_the_distribution_not_the_package_directory(self) -> None:
        snippet = smoke._installed_license_check(
            "empiroar", ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_LICENSES.md")
        )
        compile(snippet, "<installed-license-check>", "exec")
        self.assertIn("md.distribution('empiroar')", snippet)
        self.assertIn("'licenses/' + name", snippet)
        self.assertIn("import empiroar.core", snippet)

    def test_simulation_snippet_has_no_legacy_probe(self) -> None:
        snippet = smoke._installed_license_check(
            "empiroar-simulation", ("THIRD_PARTY_LICENSES.md",)
        )
        compile(snippet, "<installed-license-check>", "exec")
        self.assertNotIn("empiroar.core", snippet)


class HostPlatformTests(unittest.TestCase):
    def detect(self, system: str, machine: str) -> str:
        with (
            mock.patch.object(smoke.sys, "platform", system),
            mock.patch.object(smoke.platform, "machine", return_value=machine),
        ):
            return smoke.host_platform()

    def test_supported_hosts(self) -> None:
        self.assertEqual(self.detect("darwin", "arm64"), "macos-arm64")
        self.assertEqual(self.detect("linux", "x86_64"), "linux-x86_64")
        self.assertEqual(self.detect("linux", "aarch64"), "linux-aarch64")

    def test_unsupported_hosts_are_refused(self) -> None:
        for system, machine in (("darwin", "x86_64"), ("win32", "AMD64")):
            with self.subTest(system=system, machine=machine):
                with self.assertRaises(smoke.SmokeError):
                    self.detect(system, machine)


if __name__ == "__main__":
    unittest.main()
