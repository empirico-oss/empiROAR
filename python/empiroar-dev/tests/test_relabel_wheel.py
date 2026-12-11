"""Regression coverage for profile-labeled wheel archive rewrites."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from empiroar.dev.relabel_wheel import (
    RelabelWheelError,
    derive_commit_profile_version,
    derive_version,
    main,
    relabel_commit_profile_wheels,
    relabel_wheels,
)
from packaging.version import Version

PR_VERSION = "0.1.3.dev0+pr.555.debug"
COMMIT_VERSION = "0.1.3.dev39+a8adb99e.debug"


def _write_wheel(
    directory: Path,
    *,
    version: str = "0.1.3.dev39+a8adb99e",
    name: str = "empiroar_testkit",
    tag: str = "py3-none-any",
    dist_info_count: int = 1,
    include_data: bool = True,
    metadata: bytes | None = None,
    include_record: bool = True,
) -> Path:
    wheel = directory / f"{name}-{version}-{tag}.whl"
    dist_infos = [f"{name}-{version}.dist-info"]
    if dist_info_count == 2:
        dist_infos.append("other-1.0.0.dist-info")
    if dist_info_count == 0:
        dist_infos = []

    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:
        payload = zipfile.ZipInfo("empiroar_testkit/__init__.py")
        payload.external_attr = 0o755 << 16
        archive.writestr(payload, b"VALUE = 'payload'\n")
        if include_data:
            archive.writestr(
                f"{name}-{version}.data/data/empiroar-testkit.txt", b"data payload"
            )
        for dist_info in dist_infos:
            archive.writestr(
                f"{dist_info}/METADATA",
                metadata
                or (
                    "Metadata-Version: 2.1\n"
                    f"Name: {name.replace('_', '-')}\n"
                    f"Version: {version}\n"
                    f"Requires-Dist: empiroar=={version}\n"
                    "Requires-Dist: unrelated>=1\n"
                ).encode(),
            )
            archive.writestr(f"{dist_info}/WHEEL", b"Wheel-Version: 1.0\n")
            if include_record:
                archive.writestr(f"{dist_info}/RECORD", b"")
    return wheel


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()
    ).decode().rstrip("=")


def test_relabel_rewrites_version_and_sibling_pin(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path)
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    )

    with zipfile.ZipFile(output.paths[0]) as archive:
        metadata = archive.read(f"empiroar_testkit-{PR_VERSION}.dist-info/METADATA")

    assert f"Version: {PR_VERSION}\n".encode() in metadata
    assert f"Requires-Dist: empiroar=={PR_VERSION}\n".encode() in metadata
    assert b"Requires-Dist: unrelated>=1\n" in metadata


def test_relabel_regenerates_record_with_verified_hashes_and_sizes(
    tmp_path: Path,
) -> None:
    wheel = _write_wheel(tmp_path)
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    ).paths[0]
    record_name = f"empiroar_testkit-{PR_VERSION}.dist-info/RECORD"

    with zipfile.ZipFile(output) as archive:
        rows = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
        for path, digest, size in rows:
            if path == record_name:
                assert (digest, size) == ("", "")
            else:
                data = archive.read(path)
                assert digest == _record_hash(data)
                assert size == str(len(data))


def test_relabel_renames_metadata_and_data_directories_without_changing_payload(
    tmp_path: Path,
) -> None:
    wheel = _write_wheel(tmp_path)
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    ).paths[0]

    with zipfile.ZipFile(wheel) as original, zipfile.ZipFile(output) as relabeled:
        names = relabeled.namelist()
        assert f"empiroar_testkit-{PR_VERSION}.dist-info/WHEEL" in names
        assert f"empiroar_testkit-{PR_VERSION}.data/data/empiroar-testkit.txt" in names
        assert relabeled.read("empiroar_testkit/__init__.py") == original.read(
            "empiroar_testkit/__init__.py"
        )
        assert relabeled.read(f"empiroar_testkit-{PR_VERSION}.dist-info/WHEEL") == (
            original.read("empiroar_testkit-0.1.3.dev39+a8adb99e.dist-info/WHEEL")
        )
        for original_name, relabeled_name in (
            ("empiroar_testkit/__init__.py", "empiroar_testkit/__init__.py"),
            (
                "empiroar_testkit-0.1.3.dev39+a8adb99e.dist-info/WHEEL",
                f"empiroar_testkit-{PR_VERSION}.dist-info/WHEEL",
            ),
        ):
            original_info = original.getinfo(original_name)
            relabeled_info = relabeled.getinfo(relabeled_name)
            assert relabeled_info.compress_type == original_info.compress_type
            assert relabeled_info.date_time == original_info.date_time
            assert relabeled_info.external_attr == original_info.external_attr
            assert relabeled_info.internal_attr == original_info.internal_attr
            assert relabeled_info.create_system == original_info.create_system


def test_relabel_preserves_plus_in_filename_and_compound_tag(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, tag="cp311-abi3-linux_x86_64")
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    )
    assert output.paths[0].name == (
        f"empiroar_testkit-{PR_VERSION}-cp311-abi3-linux_x86_64.whl"
    )


@pytest.mark.parametrize("profile", ["debug", "release"])
def test_derive_version_uses_base_version_pr_number_and_profile(profile: str) -> None:
    assert derive_version(["0.1.3.dev39+a8adb99e"], 555, profile) == (
        f"0.1.3.dev0+pr.555.{profile}"
    )


@pytest.mark.parametrize("profile", ["debug", "release"])
def test_derive_version_appends_arch_segment_after_profile(profile: str) -> None:
    # The arch segment must come after the profile so the x86 alias pattern
    # (+pr.<N>.<profile>) never suffix-matches an arch-qualified alias.
    assert derive_version(["0.1.3.dev39+a8adb99e"], 555, profile, arch="aarch64") == (
        f"0.1.3.dev0+pr.555.{profile}.aarch64"
    )
    # Omitting arch keeps the x86 alias shape unchanged.
    assert derive_version(["0.1.3.dev39+a8adb99e"], 555, profile, arch=None) == (
        f"0.1.3.dev0+pr.555.{profile}"
    )


@pytest.mark.parametrize(
    ("arch", "reason"),
    [
        ("x86_64", "single PEP 440 local segment"),  # underscore would split segments
        ("AARCH64", "single PEP 440 local segment"),  # would normalize to lowercase
        ("", "single PEP 440 local segment"),
        ("arm 64", "single PEP 440 local segment"),
    ],
)
def test_derive_version_rejects_arch_that_is_not_one_local_segment(
    arch: str, reason: str
) -> None:
    with pytest.raises(RelabelWheelError, match=reason):
        derive_version(["0.1.3.dev39+a8adb99e"], 555, "debug", arch=arch)


def test_derived_arch_alias_is_pep440_normalized() -> None:
    derived = derive_version(["0.1.3.dev39+a8adb99e"], 555, "release", arch="aarch64")
    assert str(Version(derived)) == derived


@pytest.mark.parametrize("profile", ["debug", "release"])
def test_derive_commit_profile_version_preserves_source_local_segments(
    profile: str,
) -> None:
    assert derive_commit_profile_version(["0.1.3.dev39+a8adb99e"], profile) == (
        f"0.1.3.dev39+a8adb99e.{profile}"
    )
    assert derive_commit_profile_version(["0.1.3.dev3+545a99c0.g00d"], profile) == (
        f"0.1.3.dev3+545a99c0.g00d.{profile}"
    )


def test_derive_commit_profile_version_rejects_version_without_local_segment() -> None:
    # <release>.<profile> is not valid PEP 440, and <release>+<profile> would sort
    # above (and could shadow) the final release.
    with pytest.raises(RelabelWheelError, match="no local version segment"):
        derive_commit_profile_version(["0.1.3"], "debug")


def test_derived_versions_are_pep440_normalized() -> None:
    # A source local segment that the parser canonicalizes (uppercase -> lowercase)
    # must yield a fully normalized derived version rather than echoing the raw string.
    derived_pr = derive_version(["0.1.3.dev39+ABC"], 555, "release")
    assert str(Version(derived_pr)) == derived_pr
    assert derived_pr == "0.1.3.dev0+pr.555.release"
    derived_commit = derive_commit_profile_version(["0.1.3.dev39+ABC"], "debug")
    assert str(Version(derived_commit)) == derived_commit
    assert derived_commit == "0.1.3.dev39+abc.debug"


@pytest.mark.parametrize(
    ("derive", "received"),
    [
        (lambda: derive_version(["0.1.3.dev39+a8adb99e"], 555, "dev"), None),
        (
            lambda: derive_version(["0.1.3.dev39+a8adb99e"], 555, "prod"),
            None,
        ),
        (lambda: derive_commit_profile_version(["0.1.3.dev39+a8adb99e"], "dev"), None),
    ],
)
def test_derive_rejects_unsupported_profile(derive, received) -> None:
    with pytest.raises(RelabelWheelError, match="Unsupported build profile"):
        derive()


def test_relabel_rejects_mismatched_input_versions(tmp_path: Path) -> None:
    first = _write_wheel(tmp_path, name="empiroar")
    second = _write_wheel(tmp_path, name="empiroar_viz", version="0.1.4.dev1+abc")
    with pytest.raises(RelabelWheelError, match="same version"):
        relabel_wheels(
            [first, second],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
        )


def test_relabel_rejects_already_pr_labeled_input(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, version="0.1.3.dev0+pr.444")
    with pytest.raises(RelabelWheelError, match="already carries"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
        )


def test_relabel_rejects_already_profile_labeled_input(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, version="0.1.3.dev39+a8adb99e.debug")
    with pytest.raises(RelabelWheelError, match="already carries the build-profile"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
        )


@pytest.mark.parametrize("version", ["0.0.0", "0.0.0.dev1+abc1234", "0.0"])
def test_relabel_rejects_placeholder_source_version(
    tmp_path: Path, version: str
) -> None:
    """A 0.0.0 wheel means the version sync never ran; relabeling it would launder
    that build-configuration bug into a plausible-looking PR alias.
    """
    wheel = _write_wheel(tmp_path, version=version)
    with pytest.raises(RelabelWheelError, match="placeholder"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
            allow_partial=True,
        )
    with pytest.raises(RelabelWheelError, match="placeholder"):
        relabel_commit_profile_wheels(
            [wheel], tmp_path / "out", profile="debug", allow_partial=True
        )


def test_commit_relabel_rejects_already_profile_labeled_input(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, version="0.1.3.dev39+a8adb99e.release")
    with pytest.raises(RelabelWheelError, match="already carries the build-profile"):
        relabel_commit_profile_wheels(
            [wheel], tmp_path / "out", profile="release", allow_partial=True
        )


@pytest.mark.parametrize("dist_info_count", [0, 2])
def test_relabel_requires_exactly_one_dist_info(
    tmp_path: Path, dist_info_count: int
) -> None:
    wheel = _write_wheel(tmp_path, dist_info_count=dist_info_count)
    with pytest.raises(RelabelWheelError, match="exactly one .dist-info"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
        )


def test_relabel_commit_profile_rewrites_identity_and_pins(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path)
    output = relabel_commit_profile_wheels(
        [wheel], tmp_path / "out", profile="debug", allow_partial=True
    )
    assert output.version == COMMIT_VERSION
    assert output.paths[0].name == f"empiroar_testkit-{COMMIT_VERSION}-py3-none-any.whl"

    record_name = f"empiroar_testkit-{COMMIT_VERSION}.dist-info/RECORD"
    with zipfile.ZipFile(output.paths[0]) as archive:
        names = archive.namelist()
        assert f"empiroar_testkit-{COMMIT_VERSION}.dist-info/METADATA" in names
        assert (
            f"empiroar_testkit-{COMMIT_VERSION}.data/data/empiroar-testkit.txt" in names
        )
        metadata = archive.read(f"empiroar_testkit-{COMMIT_VERSION}.dist-info/METADATA")
        rows = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
        for path, digest, size in rows:
            if path == record_name:
                assert (digest, size) == ("", "")
            else:
                data = archive.read(path)
                assert digest == _record_hash(data)
                assert size == str(len(data))

    assert f"Version: {COMMIT_VERSION}\n".encode() in metadata
    assert f"Requires-Dist: empiroar=={COMMIT_VERSION}\n".encode() in metadata


@pytest.mark.parametrize(
    ("mode", "version"), [("pr", PR_VERSION), ("commit", COMMIT_VERSION)]
)
def test_relabelled_wheel_installs_with_profile_labeled_version(
    tmp_path: Path, mode: str, version: str
) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    wheel = _write_wheel(tmp_path)
    if mode == "pr":
        output = relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
            allow_partial=True,
        ).paths[0]
    else:
        output = relabel_commit_profile_wheels(
            [wheel], tmp_path / "out", profile="debug", allow_partial=True
        ).paths[0]
    target = tmp_path / "installed"
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", str(target), str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (target / f"empiroar_testkit-{version}.dist-info").is_dir()
    distribution = next(
        item
        for item in importlib.metadata.distributions(path=[str(target)])
        if item.metadata["Name"] == "empiroar-testkit"
    )
    assert distribution.version == version


def test_relabel_only_rewrites_metadata_headers(tmp_path: Path) -> None:
    version = "0.1.3.dev39+a8adb99e"
    body = (
        b"Version: description version\n"
        + f"Requires-Dist: empiroar=={version}\n".encode()
    )
    metadata = (
        b"Metadata-Version: 2.1\n"
        b"Name: empiroar-testkit\n"
        + f"Version: {version}\n".encode()
        + f"Requires-Dist: empiroar=={version}\n".encode()
        + b"\n"
        + body
    )
    wheel = _write_wheel(tmp_path, metadata=metadata)
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    ).paths[0]

    with zipfile.ZipFile(output) as archive:
        rewritten = archive.read(f"empiroar_testkit-{PR_VERSION}.dist-info/METADATA")

    assert f"Version: {PR_VERSION}\n".encode() in rewritten
    assert f"Requires-Dist: empiroar=={PR_VERSION}\n".encode() in rewritten
    assert rewritten.endswith(b"\n\n" + body)


def test_relabel_handles_crlf_metadata_headers(tmp_path: Path) -> None:
    version = "0.1.3.dev39+a8adb99e"
    metadata = (
        b"Metadata-Version: 2.1\r\n"
        b"Name: empiroar-testkit\r\n"
        + f"Version: {version}\r\n".encode()
        + f"Requires-Dist: empiroar=={version}\r\n\r\n".encode()
        + b"description\r\n"
    )
    wheel = _write_wheel(tmp_path, metadata=metadata)
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=555, profile="debug", allow_partial=True
    ).paths[0]

    with zipfile.ZipFile(output) as archive:
        rewritten = archive.read(f"empiroar_testkit-{PR_VERSION}.dist-info/METADATA")

    assert f"Version: {PR_VERSION}\r\n".encode() in rewritten
    assert f"Requires-Dist: empiroar=={PR_VERSION}\r\n\r\n".encode() in rewritten
    assert rewritten.endswith(b"\r\n\r\ndescription\r\n")


def test_relabel_rejects_missing_distribution_before_clearing_output(
    tmp_path: Path,
) -> None:
    wheel = _write_wheel(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    previous = output_dir / "previous.whl"
    previous.write_bytes(b"previous")

    with pytest.raises(RelabelWheelError, match="missing distributions: empiroar"):
        relabel_wheels([wheel], output_dir, pr_number=555, profile="debug")

    assert previous.read_bytes() == b"previous"


def test_relabel_rejects_unexpected_distribution(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, name="unexpected")
    with pytest.raises(RelabelWheelError, match="unexpected distributions: unexpected"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
            allow_partial=True,
        )


def test_relabel_accepts_empiroar_simulation_with_partial_set(tmp_path: Path) -> None:
    """py-release-wheel builds empiroar-simulation; PR relabel must not reject it."""
    wheel = _write_wheel(tmp_path, name="empiroar_simulation")
    output = relabel_wheels(
        [wheel], tmp_path / "out", pr_number=644, profile="release", allow_partial=True
    )
    assert len(output.paths) == 1
    assert "empiroar_simulation-0.1.3.dev0+pr.644.release" in output.paths[0].name


def test_relabel_accepts_workflows_and_rewrites_empiroar_pin(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, name="empiroar_workflows")

    output = relabel_wheels(
        [wheel],
        tmp_path / "out",
        pr_number=651,
        profile="release",
        allow_partial=True,
    )

    assert len(output.paths) == 1
    with zipfile.ZipFile(output.paths[0]) as archive:
        metadata = archive.read(
            "empiroar_workflows-0.1.3.dev0+pr.651.release.dist-info/METADATA"
        )
    assert b"Requires-Dist: empiroar==0.1.3.dev0+pr.651.release\n" in metadata


def test_allow_partial_cli_permits_a_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = _write_wheel(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "relabel-wheel",
            "--pr-number",
            "555",
            "--profile",
            "debug",
            "--output-dir",
            str(tmp_path / "out"),
            "--allow-partial",
            str(wheel),
        ],
    )

    assert main() == 0


def test_cli_commit_profile_mode_derives_profile_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _write_wheel(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "relabel-wheel",
            "--profile",
            "release",
            "--output-dir",
            str(tmp_path / "out"),
            "--allow-partial",
            str(wheel),
        ],
    )

    assert main() == 0
    captured = capsys.readouterr()
    assert "0.1.3.dev39+a8adb99e.release" in captured.out


def test_cli_rejects_unsupported_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = _write_wheel(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "relabel-wheel",
            "--profile",
            "dev",
            "--output-dir",
            str(tmp_path / "out"),
            str(wheel),
        ],
    )

    with pytest.raises(SystemExit):
        main()


def test_cli_pr_mode_passes_arch_through_to_the_alias_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _write_wheel(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "relabel-wheel",
            "--profile",
            "release",
            "--pr-number",
            "555",
            "--arch",
            "aarch64",
            "--output-dir",
            str(tmp_path / "out"),
            "--allow-partial",
            str(wheel),
        ],
    )

    assert main() == 0
    captured = capsys.readouterr()
    assert "0.1.3.dev0+pr.555.release.aarch64" in captured.out


def test_cli_rejects_arch_outside_pr_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The commit-qualified version is shared across the arch matrix legs, so
    # --arch there would fork the version per arch and defeat the asset merge.
    wheel = _write_wheel(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "relabel-wheel",
            "--profile",
            "release",
            "--arch",
            "aarch64",
            "--output-dir",
            str(tmp_path / "out"),
            str(wheel),
        ],
    )

    assert main() == 1
    assert "--arch only applies to --pr-number mode" in capsys.readouterr().err


def test_relabel_rejects_wheel_without_record(tmp_path: Path) -> None:
    wheel = _write_wheel(tmp_path, include_record=False)
    with pytest.raises(RelabelWheelError, match="missing .*RECORD"):
        relabel_wheels(
            [wheel],
            tmp_path / "out",
            pr_number=555,
            profile="debug",
            allow_partial=True,
        )


def test_relabel_clears_previous_wheels_after_validation(tmp_path: Path) -> None:
    wheels = [
        _write_wheel(tmp_path, name=name)
        for name in (
            "empiroar",
            "empiroar_simulation",
            "empiroar_testkit",
            "empiroar_viz",
            "empiroar_workflows",
        )
    ]
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "old.whl").write_bytes(b"old")

    outputs = relabel_wheels(wheels, output_dir, pr_number=555, profile="debug")

    assert sorted(output_dir.glob("*.whl")) == sorted(outputs.paths)


@pytest.mark.parametrize(
    ("relabel", "version"),
    [
        (
            lambda wheels, out: relabel_wheels(
                wheels, out, pr_number=555, profile="debug"
            ),
            PR_VERSION,
        ),
        (
            lambda wheels, out: relabel_commit_profile_wheels(
                wheels, out, profile="debug"
            ),
            COMMIT_VERSION,
        ),
    ],
)
def test_full_set_relabel_rewrites_internal_pins_consistently(
    tmp_path: Path, relabel, version: str
) -> None:
    wheels = [
        _write_wheel(tmp_path, name=name)
        for name in (
            "empiroar",
            "empiroar_simulation",
            "empiroar_testkit",
            "empiroar_viz",
            "empiroar_workflows",
        )
    ]
    outputs = relabel(wheels, tmp_path / "out")

    assert len(outputs.paths) == 5
    for output in outputs.paths:
        with zipfile.ZipFile(output) as archive:
            dist_info = next(
                name.split("/", 1)[0]
                for name in archive.namelist()
                if name.endswith("/METADATA")
            )
            metadata = archive.read(f"{dist_info}/METADATA")
        assert f"Version: {version}\n".encode() in metadata
        assert f"Requires-Dist: empiroar=={version}\n".encode() in metadata
