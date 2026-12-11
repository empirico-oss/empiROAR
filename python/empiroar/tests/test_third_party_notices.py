"""The third-party notices stay in sync with the sources and artifacts they cover."""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import tomllib

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_NOTICES = _REPO_ROOT / "THIRD_PARTY_NOTICES.md"
_CRATE = _REPO_ROOT / "crates" / "pyo3-empiroar"
_WHEEL_NOTICES = _CRATE / "THIRD_PARTY_NOTICES.md"
_LEGACY_WHEEL_NOTICES = (
    _REPO_ROOT / "python" / "empiroar" / "empiroar" / "core" / "THIRD_PARTY_NOTICES.md"
)
_WHEEL_MKL_NOTICES = (
    _REPO_ROOT / "python" / "empiroar" / "empiroar" / "core" / "intel-mkl-2020.1"
)
_DOCKERFILE = _REPO_ROOT / "docker" / "Dockerfile"
_DOCKER_DOC_COPY = "COPY THIRD_PARTY_NOTICES.md THIRD_PARTY_LICENSES.md LICENSE /usr/share/doc/empiroar/"
_DOCKER_LICENSE_LABEL = 'LABEL org.opencontainers.image.licenses="MIT"'
_CARGO_LOCK = _REPO_ROOT / "Cargo.lock"
_INTEL_LICENSES = {
    "`intel-mkl-src` crate": (
        "debbf057b4a27b87143ab5108c47221b3a116526a246c56662b97fd7cfd53c9d"
    ),
    "Intel oneMKL (Docker image)": (
        "c182e56595e59c88a2561ca442f7cb088cab5575a3f1c9fdebc09688d0748bd2"
    ),
}
_INTEL_WHEEL_FILES = {
    "license.txt": "bfda9286e31251fdc9eaacddb1856c5e73342126efcf6e34a53f1d55ddd54f4b",
    "third-party-programs.txt": (
        "26f49664fe9bc1767dc308a04f64ff80d500615ef8c7a28a1e7671a11b469b57"
    ),
    "third-party-programs-openmp.txt": (
        "c2bd88e01d4e0b76d67de0ac6399faed60b08593f1f4f062686aae49c9b0e8c1"
    ),
    "third-party-programs-safestring.txt": (
        "796d2fdd1f582d70a92508cfb2792668af074be244b741e33c1e16202e5a0f18"
    ),
}
_SOURCE_ROOTS = ("crates", "xtask")
_TABLE_COLUMNS = 5
_HEADER = re.compile(
    r"^//! Portions of this module are derived from (\S+) \(.*\)\.\n"
    r"//! Copyright \(c\) (.+?)\.\n"
    r"//! Licensed under the (\S+) License; "
    r"see THIRD_PARTY_NOTICES\.md at the repository root\.$",
    re.MULTILINE,
)
_DERIVATION_MENTION = re.compile(
    r"(?i)derived from (regenie|susiex|saige|spatest|fast-fisher)"
)


def _ported_source_section() -> str:
    text = _NOTICES.read_text(encoding="utf-8")
    start = text.index("## Ported source")
    end = text.find("\n## ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def _table_rows(section: str) -> list[list[str]]:
    lines = [line for line in section.splitlines() if line.startswith("| ")]
    assert lines[0].startswith("| Component |"), (
        "first table line must be the header row"
    )
    rows = [
        [cell.strip() for cell in line.strip("|").split(" | ")] for line in lines[2:]
    ]
    for row in rows:
        assert len(row) == _TABLE_COLUMNS, row
    return rows


def _component(row: list[str]) -> str:
    return row[0].split(" (")[0]


def _table_files(section: str) -> dict[tuple[str, str], str]:
    files: dict[tuple[str, str], str] = {}
    for row in _table_rows(section):
        prefix = ""
        for token in re.findall(r"`([^`]+)`", row[3]):
            if token.endswith("/"):
                prefix = token
            else:
                files[(_component(row), token if "/" in token else prefix + token)] = (
                    row[4]
                )
    return files


def _source_files() -> list[pathlib.Path]:
    return [
        path
        for root in _SOURCE_ROOTS
        for path in (_REPO_ROOT / root).rglob("*.rs")
        if "target" not in path.parts
    ]


def _header_files() -> dict[tuple[str, str], tuple[str, str]]:
    headers: dict[tuple[str, str], tuple[str, str]] = {}
    for path in _source_files():
        match = _HEADER.search(path.read_text(encoding="utf-8"))
        if match:
            relative = path.relative_to(_REPO_ROOT).as_posix()
            headers[(match.group(1), relative)] = (match.group(2), match.group(3))
    return headers


def _notice_copyright(section: str, component: str) -> str:
    parts = section.split(f"### {component} — verbatim copyright notice", 1)
    assert len(parts) == 2, f"no verbatim notice for {component}"
    block = parts[1].split("```")[1]
    match = re.search(r"^Copyright \(c\) (.+)$", block, re.MULTILINE)
    assert match, f"no copyright line in the {component} notice"
    return match.group(1)


def _verbatim_license(text: str, heading: str) -> tuple[str, str]:
    """The paragraph before the fenced block under `heading`, and the block."""
    after = text.split(f"### {heading} — verbatim license\n", 1)[1]
    intro, block, _ = after.split("```\n", 2)
    return intro, block


def _runtime_stage(dockerfile: str) -> str:
    return dockerfile.rsplit("\nFROM ", 1)[1]


def test_wheel_notices_is_a_relative_symlink_to_the_canonical_file() -> None:
    assert _WHEEL_NOTICES.is_symlink()
    assert not os.path.isabs(os.readlink(_WHEEL_NOTICES))
    assert _WHEEL_NOTICES.resolve() == _NOTICES.resolve()


def test_wheel_ships_the_notice_as_a_pep_639_license_file() -> None:
    pyproject = tomllib.loads((_CRATE / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["license-files"] == [
        "LICENSE",
        _NOTICES.name,
        "THIRD_PARTY_LICENSES.md",
    ]
    include = pyproject["tool"]["maturin"]["include"]
    assert not [pattern for pattern in include if "THIRD_PARTY_NOTICES" in pattern]
    assert not os.path.lexists(_LEGACY_WHEEL_NOTICES)
    assert _NOTICES.read_bytes().decode("utf-8")


def test_non_utf8_intel_notices_stay_supplemental_package_data() -> None:
    # PEP 639 license files must be UTF-8; these Intel files are not, and must
    # keep their original bytes, so they ship as package data instead.
    include = tomllib.loads((_CRATE / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["maturin"]["include"]
    assert "empiroar/core/intel-mkl-2020.1/*.txt" in include
    for name in ("third-party-programs.txt", "third-party-programs-openmp.txt"):
        try:
            (_WHEEL_MKL_NOTICES / name).read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        raise AssertionError(f"{name} decodes as valid UTF-8: reconsider its packaging")


def test_docker_runtime_stage_ships_the_notices_and_license() -> None:
    runtime = _runtime_stage(_DOCKERFILE.read_text(encoding="utf-8"))
    assert runtime.startswith("--platform=linux/amd64 debian:"), runtime[:80]
    lines = runtime.splitlines()
    assert _DOCKER_DOC_COPY in lines
    assert _DOCKER_LICENSE_LABEL in lines


def test_intel_license_texts_are_the_recorded_verbatim_files() -> None:
    text = _NOTICES.read_text(encoding="utf-8")
    for heading, sha256 in _INTEL_LICENSES.items():
        intro, block = _verbatim_license(text, heading)
        assert hashlib.sha256(block.encode()).hexdigest() == sha256, heading
        assert sha256 in intro, heading


def test_wheel_mkl_notices_match_intel_2020_update_1() -> None:
    for filename, sha256 in _INTEL_WHEEL_FILES.items():
        notice = _WHEEL_MKL_NOTICES / filename
        assert notice.is_file(), f"missing Intel MKL notice: {filename}"
        assert hashlib.sha256(notice.read_bytes()).hexdigest() == sha256, filename


def _mkl_section(text: str) -> str:
    start = text.index("## x86_64 Linux: Intel MKL\n")
    return text[start : text.index("\n## ", start + 1)]


def test_mkl_section_names_only_the_locked_intel_mkl_src() -> None:
    lock = _CARGO_LOCK.read_text(encoding="utf-8")
    match = re.search(r'name = "intel-mkl-src"\nversion = "([^"]+)"', lock)
    assert match, "intel-mkl-src is not in Cargo.lock"
    section = _mkl_section(_NOTICES.read_text(encoding="utf-8"))
    named = set(re.findall(r"`intel-mkl-src` `([^`]+)`", section))
    assert named == {match.group(1)}, (
        f"THIRD_PARTY_NOTICES.md names intel-mkl-src {sorted(named)} but "
        f"Cargo.lock has {match.group(1)}: recheck the x86_64 wheel's MKL source "
        "and matching Intel notices"
    )


def test_every_derivation_mention_is_a_well_formed_header() -> None:
    headed = {path for _, path in _header_files()}
    for path in _source_files():
        if _DERIVATION_MENTION.search(path.read_text(encoding="utf-8")):
            assert path.relative_to(_REPO_ROOT).as_posix() in headed, path


def test_every_derived_header_is_listed_and_every_listed_file_has_a_header() -> None:
    assert set(_header_files()) == set(_table_files(_ported_source_section()))


def test_every_header_names_the_notice_copyright_and_table_license() -> None:
    section = _ported_source_section()
    licenses = _table_files(section)
    for (component, path), (holder, license_name) in _header_files().items():
        assert holder == _notice_copyright(section, component).rstrip("."), path
        assert license_name == licenses[(component, path)], path
