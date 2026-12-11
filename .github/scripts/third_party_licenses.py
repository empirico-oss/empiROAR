"""Render THIRD_PARTY_LICENSES.md from cargo-about's JSON output.

The compiled `empiroar` wheel, the `empiroar-simulation` wheel and the Docker `empiroar`
binary statically link every third-party Rust crate in the dependency graph, so each
crate's license text has to ship with them. cargo-about finds the texts; this script
turns its JSON into one deterministic markdown file and refuses to produce output when
any crate could end up without a text.

Usage (from the repo root; `just third-party-licenses` wraps this):

    python3 .github/scripts/third_party_licenses.py            # write the file
    python3 .github/scripts/third_party_licenses.py --check    # fail if it is stale

Why this does more than format JSON:

* cargo-about substitutes the canonical SPDX text (`source_path` is null) when a crate
  ships no license file or the file scores below its 0.8 confidence threshold. That text
  has no copyright holder, so `licenses/overrides.toml` supplies the real upstream file.
* cargo-about 0.9.3 silently drops the `LicenseRef-Intel-SimplifiedSoftware` text of
  intel-mkl-src, and excludes path crates such as the openblas-src shim. Both are added
  from `STATIC_ENTRIES`.
* The crate list is cross-checked against `cargo tree` for the three shipped artifacts
  and three target platforms, so a crate cargo-about missed is an error.
"""

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CARGO_ABOUT_VERSION = "0.9.3"
TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "aarch64-apple-darwin",
)
ROOT_PACKAGES = ("empiroar-cli", "pyo3-empiroar", "pyo3-empiroar-simulation")
OUTPUT_NAME = "THIRD_PARTY_LICENSES.md"
REGENERATE_COMMAND = "just third-party-licenses"
UNKNOWN_LICENSES = ("", "Unknown")
MAX_DIFF_LINES = 300


@dataclass(frozen=True)
class StaticEntry:
    """A license text cargo-about cannot supply, read from a file instead.

    Attributes:
        crate: Crate name as cargo-about reports it.
        license_id: SPDX expression or LicenseRef shown in the output.
        location: "repo" resolves `relative_path` against the repo root; "crate" resolves
            it against the crate's registry directory (found through its manifest path).
        relative_path: File to read.
        sha256: Expected hex digest of the raw file, so a changed file is a failure
            rather than a silent text change.
        description: What the text covers, shown in the heading when it is not the crate
            itself (vendored C libraries, bundled third-party code).
    """

    crate: str
    license_id: str
    location: Literal["repo", "crate"]
    relative_path: str
    sha256: str | None = None
    description: str = ""


STATIC_ENTRIES: tuple[StaticEntry, ...] = (
    # Local shim patched in via [patch.crates-io]; cargo-about excludes path crates.
    StaticEntry(
        "openblas-src",
        "MIT OR Apache-2.0",
        "repo",
        "crates/openblas-src-shim/LICENSE.md",
        "791d98e88a387db332e0bbf2a2a1a5a79f1e410b47a37ed14a985a33584f32ad",
    ),
    # Declares `license-file`, which cargo-about 0.9.3 resolves but then drops from its
    # output (inverted condition for LicenseRef ids in generate.rs).
    StaticEntry(
        "intel-mkl-src",
        "LicenseRef-Intel-SimplifiedSoftware",
        "crate",
        "License.txt",
        "debbf057b4a27b87143ab5108c47221b3a116526a246c56662b97fd7cfd53c9d",
    ),
    # Texts of C libraries and code vendored inside crates. cargo-about scores them below
    # its 0.8 confidence threshold (or ignores them next to the crate's own license) and
    # drops them, but they ship in the artifacts. Found by comparing every license-like
    # file in every crate directory against the generated output; alternatives that are
    # not elected in an OR expression (LICENSE-APACHE beside LICENSE-MIT, ...) are not
    # needed. A version bump that changes one of these files fails on the sha256.
    StaticEntry(
        "crossbeam-channel",
        "Third-party notices",
        "crate",
        "LICENSE-THIRD-PARTY",
        "b16db96b93b1d7cf7bea533f572091ec6bca3234fbe0a83038be772ff391a44c",
        "code bundled in crossbeam-channel",
    ),
    StaticEntry(
        "parking",
        "Third-party notices",
        "crate",
        "LICENSE-THIRD-PARTY",
        "9a6d7a3c1b8edcc706c4b6c37f8dae9a77f02c7f9051df603f975db136b55419",
        "code bundled in parking",
    ),
    StaticEntry(
        "regex-syntax",
        "Unicode-3.0",
        "crate",
        "src/unicode_tables/LICENSE-UNICODE",
        "74db5baf44a41b1000312c673544b3374e4198af5605c7f9080a402cec42cfa3",
        "Unicode data tables",
    ),
    StaticEntry(
        "ring",
        "MIT",
        "crate",
        "third_party/fiat/LICENSE",
        "9eacbcb81be660840c714a560a9d65ba07913db98dd4baf969f78dd499fdd60f",
        "vendored fiat-crypto",
    ),
    StaticEntry(
        "ring",
        "MIT",
        "crate",
        "src/polyfill/once_cell/LICENSE-MIT",
        "6ee2ed6c77710de911761acd5fc1ad1da00f476beb1a7ef27e78c2d1858deafc",
        "vendored once_cell",
    ),
    StaticEntry(
        "zstd-sys",
        "BSD-3-Clause",
        "crate",
        "zstd/LICENSE",
        "7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8",
        "vendored zstd C library",
    ),
    StaticEntry(
        "zstd-sys",
        "BSD-3-Clause",
        "crate",
        "LICENSE.BSD-3-Clause",
        "48341f685c87304089aa099b23c386f8bacc519ef555aa7a13e239908907b3fd",
        "zstd-sys bindings",
    ),
    StaticEntry(
        "lz4-sys",
        "BSD-2-Clause",
        "crate",
        "liblz4/lib/LICENSE",
        "8b58c446121a109ccf32edc094bba3010a3d85e4ee3702950db55e4d3e87736c",
        "vendored lz4 C library",
    ),
    StaticEntry(
        "lz4-sys",
        "BSD-2-Clause AND GPL-2.0-only",
        "crate",
        "liblz4/LICENSE",
        "4bc9c403f6b679cc076dee210e0e21c27b4e8f6d3fb43d85364c76657bfaaac5",
        "lz4 repository license statement",
    ),
    StaticEntry(
        "lapack-sys",
        "BSD-3-Clause",
        "crate",
        "lapack/LICENSE",
        "66246b7d3e6736aea46e63fd5e087659474d07edfe2f9b051d085d9b42aaac61",
        "bundled LAPACK reference",
    ),
    StaticEntry(
        "lapack-sys",
        "BSD-3-Clause",
        "crate",
        "lapack/LAPACKE/LICENSE",
        "871f415ebd2fd06c7ab8cc3c0016aa2d26b918622345116e2d0c740b688d4843",
        "bundled LAPACKE",
    ),
    StaticEntry(
        "chrono-tz",
        "Public domain",
        "crate",
        "tz/LICENSE",
        "0613408568889f5739e5ae252b722a2659c02002839ad970a63dc5e9174b27cf",
        "IANA time zone data",
    ),
)


class LicenseError(Exception):
    """One or more hard failures; `problems` lists every offender."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Override:
    """Verbatim upstream license files for crates whose texts cargo-about replaced."""

    crates: tuple[str, ...]
    files: dict[str, str]
    source: str
    copyright: str | None = None
    note: str | None = None
    display: dict[str, str] = field(default_factory=dict)
    also: dict[str, str] = field(default_factory=dict)


@dataclass
class _Group:
    crates: set[str] = field(default_factory=set)
    notes: set[str] = field(default_factory=set)


def normalize_text(text: str) -> str:
    """Normalize line endings and trailing whitespace without altering wording."""
    lines = [
        line.rstrip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def fence_for(text: str) -> str:
    """Return a backtick fence one longer than the longest backtick run in `text`."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def load_overrides(overrides_path: Path) -> list[Override]:
    """Parse `licenses/overrides.toml`; file paths are relative to `overrides/` beside it."""
    data = tomllib.loads(overrides_path.read_text(encoding="utf-8"))
    return [
        Override(
            crates=tuple(entry["crates"]),
            files=dict(entry["files"]),
            source=entry["source"],
            copyright=entry.get("copyright"),
            note=entry.get("note"),
            display=dict(entry.get("display", {})),
            also=dict(entry.get("also", {})),
        )
        for entry in data.get("override", [])
    ]


def _read_text(path: Path, label: str, problems: list[str]) -> str | None:
    try:
        return normalize_text(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        problems.append(f"{label}: cannot read license file ({type(exc).__name__})")
        return None


@dataclass(frozen=True)
class _Crate:
    name: str
    license: str
    directory: Path


def _graph_crates(about: dict) -> dict[str, _Crate]:
    crates: dict[str, _Crate] = {}
    for item in about["crates"]:
        package = item["package"]
        crates[package["name"]] = _Crate(
            package["name"],
            item["license"] or "",
            Path(package["manifest_path"]).parent,
        )
    return crates


def _resolve_overrides(
    overrides: list[Override],
    graph: dict[str, _Crate],
    all_ids: dict[str, set[str]],
    fallback_ids: dict[str, set[str]],
    overrides_dir: Path,
    problems: list[str],
) -> dict[tuple[str, str], tuple[str, Override]]:
    """Validate overrides against cargo-about's view and map (crate, id) to text."""
    resolved: dict[tuple[str, str], tuple[str, Override]] = {}
    for override in overrides:
        texts: dict[str, str] = {}
        for license_id, relative in override.files.items():
            text = _read_text(
                overrides_dir / relative, f"override {relative}", problems
            )
            if text is not None:
                texts[license_id] = text
        for crate in override.crates:
            if crate not in graph:
                problems.append(
                    f"stale override: crate {crate} is not in the dependency graph"
                )
                continue
            for license_id in override.files:
                if license_id not in all_ids[crate]:
                    problems.append(
                        f"stale override: crate {crate} has no {license_id} license in cargo-about's output"
                    )
            if not fallback_ids[crate] & set(override.files):
                problems.append(
                    f"stale override: cargo-about now finds a real license file for crate {crate}; "
                    "remove it from licenses/overrides.toml"
                )
                continue
            for license_id, text in texts.items():
                if license_id not in all_ids[crate]:
                    continue
                if (crate, license_id) in resolved:
                    problems.append(
                        f"duplicate override for crate {crate} and {license_id}"
                    )
                resolved[(crate, license_id)] = (text, override)
    return resolved


def _additional_texts(
    overrides: list[Override],
    graph: dict[str, _Crate],
    overrides_dir: Path,
    problems: list[str],
) -> list[tuple[str, str, str, Override]]:
    """Read each override's `also` texts as (crate, SPDX id, text, override) rows.

    `also` adds texts beyond the one cargo-about resolved, for crates whose upstream
    contradicts itself (for example a Cargo.toml license that differs from the
    repository's license file), so both texts ship.
    """
    rows: list[tuple[str, str, str, Override]] = []
    for override in overrides:
        for license_id, relative in sorted(override.also.items()):
            text = _read_text(
                overrides_dir / relative, f"override {relative}", problems
            )
            if text is None:
                continue
            rows.extend(
                (crate, license_id, text, override)
                for crate in override.crates
                if crate in graph
            )
    return rows


def _license_groups(
    about: dict,
    resolved: dict[tuple[str, str], tuple[str, Override]],
    additional: list[tuple[str, str, str, Override]],
    problems: list[str],
) -> dict[tuple[str, str], _Group]:
    groups: dict[tuple[str, str], _Group] = defaultdict(_Group)
    for entry in about["licenses"]:
        license_id = entry["id"]
        for used_by in entry["used_by"]:
            name = used_by["crate"]["name"]
            if entry["source_path"] is None:
                if (name, license_id) not in resolved:
                    problems.append(
                        f"crate {name} ({license_id}): cargo-about fell back to the canonical text "
                        "and licenses/overrides.toml has no override"
                    )
                continue
            groups[(license_id, normalize_text(entry["text"]))].crates.add(name)
    for (name, license_id), (text, override) in resolved.items():
        if override.copyright:
            text = f"{normalize_text(override.copyright)}\n\n{text}"
        group = groups[(override.display.get(license_id, license_id), text)]
        group.crates.add(name)
        if override.note:
            group.notes.add(override.note)
    for name, license_id, text, override in additional:
        group = groups[(license_id, text)]
        group.crates.add(name)
        if override.note:
            group.notes.add(override.note)
    return groups


def _static_sections(
    static_entries: tuple[StaticEntry, ...],
    graph: dict[str, _Crate],
    repo_root: Path,
    problems: list[str],
) -> list[tuple[StaticEntry, str]]:
    sections: list[tuple[StaticEntry, str]] = []
    for entry in sorted(static_entries, key=lambda e: (e.crate, e.relative_path)):
        if entry.crate not in graph:
            problems.append(
                f"static entry for {entry.crate}: crate is not in the dependency graph"
            )
            continue
        base = repo_root if entry.location == "repo" else graph[entry.crate].directory
        path = base / entry.relative_path
        try:
            raw = path.read_bytes()
        except OSError as exc:
            problems.append(
                f"static entry for {entry.crate}: cannot read {entry.relative_path} ({type(exc).__name__})"
            )
            continue
        if entry.sha256 and hashlib.sha256(raw).hexdigest() != entry.sha256:
            problems.append(
                f"static entry for {entry.crate}: sha256 of {entry.relative_path} changed; "
                "review the new text and update STATIC_ENTRIES"
            )
            continue
        sections.append((entry, normalize_text(raw.decode("utf-8"))))
    return sections


def _notice_sections(graph: dict[str, _Crate]) -> dict[str, set[str]]:
    """Map each distinct root-level NOTICE text to the crates carrying it."""
    notices: dict[str, set[str]] = defaultdict(set)
    for name, crate in graph.items():
        if "Apache-2.0" not in crate.license or not crate.directory.is_dir():
            continue
        for path in sorted(crate.directory.iterdir()):
            if path.is_file() and path.name.upper().startswith("NOTICE"):
                notices[normalize_text(path.read_text(encoding="utf-8"))].add(name)
    return notices


_TREE_LINE = re.compile(
    r"^(?P<name>\S+) v\S+(?: \(proc-macro\))?(?: \((?P<path>/[^)]*)\))?"
)


@dataclass(frozen=True)
class ShippedCrates:
    """Third-party crates `cargo tree` says are compiled into the shipped artifacts."""

    names: frozenset[str]
    path_crates: frozenset[str]


def parse_cargo_tree(texts: list[str], workspace_members: set[str]) -> ShippedCrates:
    """Collect crate names from `cargo tree --prefix none` output, minus workspace members.

    Path crates that are not workspace members (the openblas-src shim) are reported
    separately because cargo-about excludes them.
    """
    names: set[str] = set()
    path_crates: set[str] = set()
    for text in texts:
        for line in text.splitlines():
            match = _TREE_LINE.match(line.strip())
            if match is None or match["name"] in workspace_members:
                continue
            names.add(match["name"])
            if match["path"]:
                path_crates.add(match["name"])
    return ShippedCrates(frozenset(names), frozenset(path_crates))


def _check_superset(
    shipped: ShippedCrates,
    graph: dict[str, _Crate],
    static_names: set[str],
    problems: list[str],
) -> None:
    """Every crate cargo tree compiles in must have a text source.

    cargo-about builds its own graph, so it can miss a crate (const-random did, for the
    ahash `compile-time-rng` feature, before it was inspected); this is the independent
    check. `cargo metadata` is not used for it: its resolve unifies features across all
    platforms and lists never-built optional dependencies, which produced false alarms.
    """
    for name in sorted(shipped.path_crates - static_names):
        problems.append(
            f"non-workspace path crate {name} ships in an artifact and needs a STATIC_ENTRIES entry"
        )
    for name in sorted(shipped.names - set(graph) - static_names - shipped.path_crates):
        problems.append(
            f"crate {name} is in the shipped dependency closure but missing from cargo-about's output"
        )


def build_document(
    about: dict,
    shipped: ShippedCrates,
    overrides_path: Path,
    repo_root: Path,
    static_entries: tuple[StaticEntry, ...] = STATIC_ENTRIES,
) -> str:
    """Render the full markdown document.

    Args:
        about: Parsed `cargo about generate --format json` output.
        shipped: Crates compiled into the shipped artifacts, from `parse_cargo_tree`.
        overrides_path: `licenses/overrides.toml`; its files live in `overrides/` beside it.
        repo_root: Base for repo-relative static entries.
        static_entries: Texts added outside cargo-about.

    Returns:
        The markdown text, LF-terminated.

    Raises:
        LicenseError: With every hard failure found, if the file cannot be trusted.
    """
    problems: list[str] = []
    graph = _graph_crates(about)
    # Entries with a description add bundled-code texts next to a crate's own license; only
    # the others stand in for a crate's own text, so only they may excuse a missing one.
    static_names = {entry.crate for entry in static_entries if not entry.description}

    all_ids: dict[str, set[str]] = defaultdict(set)
    fallback_ids: dict[str, set[str]] = defaultdict(set)
    covered: set[str] = set()
    for entry in about["licenses"]:
        for used_by in entry["used_by"]:
            name = used_by["crate"]["name"]
            all_ids[name].add(entry["id"])
            covered.add(name)
            if entry["source_path"] is None:
                fallback_ids[name].add(entry["id"])

    overrides = load_overrides(overrides_path)
    overrides_dir = overrides_path.parent / "overrides"
    resolved = _resolve_overrides(
        overrides, graph, all_ids, fallback_ids, overrides_dir, problems
    )
    additional = _additional_texts(overrides, graph, overrides_dir, problems)
    groups = _license_groups(about, resolved, additional, problems)
    statics = _static_sections(static_entries, graph, repo_root, problems)

    covered |= {name for name, _ in resolved} | static_names
    for name, crate in sorted(graph.items()):
        if crate.license in UNKNOWN_LICENSES and name not in static_names:
            problems.append(
                f"crate {name} has license {crate.license or 'empty'!r}; add a clarify entry to about.toml"
            )
        if name not in covered:
            problems.append(
                f"crate {name} has no license text from cargo-about, overrides or STATIC_ENTRIES"
            )
    _check_superset(shipped, graph, static_names, problems)

    if problems:
        raise LicenseError(sorted(set(problems)))
    return _render(groups, statics, _notice_sections(graph))


def _render(
    groups: dict[tuple[str, str], _Group],
    statics: list[tuple[StaticEntry, str]],
    notices: dict[str, set[str]],
) -> str:
    out = [
        "# Third-party licenses",
        "",
        "This file reproduces the license texts of the third-party Rust crates statically linked into",
        "the `empiroar` and `empiroar-simulation` Python wheels and the `empiroar` command-line",
        "binary, including the license of the `intel-mkl-src` crate itself. Components outside the",
        "Cargo graph (statically linked OpenBLAS, the GCC runtime and Intel MKL, and source ported",
        "from SuSiEx, REGENIE and fast-fisher) are covered in `THIRD_PARTY_NOTICES.md`.",
        "",
        f"Generated by `.github/scripts/third_party_licenses.py` from cargo-about {CARGO_ABOUT_VERSION}",
        f"output. Do not edit by hand; run `{REGENERATE_COMMAND}` and commit the result. CI fails",
        "when this file is out of date.",
        "",
        "## Licenses",
    ]
    for (license_id, text), group in sorted(groups.items()):
        fence = fence_for(text)
        out += [
            "",
            f"### {license_id}",
            "",
            f"Used by: {', '.join(sorted(group.crates))}",
        ]
        out += [f"\nNote: {note}" for note in sorted(group.notes)]
        out += ["", fence, text, fence]

    out += ["", "## Statically added", ""]
    out += [
        "These texts are not produced by cargo-about and are read from fixed files."
    ]
    for entry, text in statics:
        fence = fence_for(text)
        subject = (
            f"{entry.crate}, {entry.description}" if entry.description else entry.crate
        )
        out += ["", f"### {subject} ({entry.license_id})", "", fence, text, fence]

    out += ["", "## NOTICE files", ""]
    out += [
        "Root-level NOTICE files shipped by Apache-2.0 licensed crates, reproduced as required by section 4(d)."
    ]
    for text, crates in sorted(
        notices.items(), key=lambda item: (sorted(item[1]), item[0])
    ):
        fence = fence_for(text)
        out += ["", f"### {', '.join(sorted(crates))}", "", fence, text, fence]
    return "\n".join(out) + "\n"


def _run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-15:])
        raise LicenseError(
            [f"`{' '.join(command)}` failed (exit {result.returncode}):\n{tail}"]
        )
    return result.stdout


def _generate_inputs(repo_root: Path) -> tuple[dict, list[str], set[str]]:
    """Run cargo-about, `cargo tree` for every artifact and target, and list members."""
    version = _run(["cargo", "about", "--version"], repo_root)
    if CARGO_ABOUT_VERSION not in version:
        raise LicenseError(
            [f"cargo-about {CARGO_ABOUT_VERSION} required, found {version.strip()}"]
        )
    # Sources must be on disk before --frozen: offline mode also stops cargo-about from
    # querying clearlydefined.io, whose answers would make the output depend on the network.
    _run(["cargo", "fetch", "--locked"], repo_root)
    about_command = ["cargo", "about", "generate", "--workspace", "--all-features"]
    about = json.loads(
        _run(
            [*about_command, "--frozen", "--format", "json", "-c", "about.toml"],
            repo_root,
        )
    )
    trees = [
        _run(
            [
                "cargo",
                "tree",
                "--locked",
                "--all-features",
                "-p",
                package,
                "-e",
                "normal",
            ]
            + ["--target", target, "--prefix", "none"],
            repo_root,
        )
        for target in TARGETS
        for package in ROOT_PACKAGES
    ]
    packages = json.loads(
        _run(
            ["cargo", "metadata", "--format-version", "1", "--locked", "--no-deps"],
            repo_root,
        )
    )["packages"]
    return about, trees, {package["name"] for package in packages}


def _load_inputs(
    args: argparse.Namespace, repo_root: Path
) -> tuple[dict, list[str], set[str]]:
    if args.about_json is None and args.tree_dir is None:
        return _generate_inputs(repo_root)
    if args.about_json is None or args.tree_dir is None:
        raise LicenseError(["--about-json and --tree-dir must be given together"])
    about = json.loads(Path(args.about_json).read_text(encoding="utf-8"))
    tree_dir = Path(args.tree_dir)
    trees = [
        path.read_text(encoding="utf-8") for path in sorted(tree_dir.glob("*.txt"))
    ]
    members = json.loads(
        (tree_dir / "workspace-members.json").read_text(encoding="utf-8")
    )
    return about, trees, set(members)


def main(
    argv: list[str] | None = None,
    *,
    repo_root: Path | None = None,
    static_entries: tuple[StaticEntry, ...] = STATIC_ENTRIES,
) -> int:
    """Write or check THIRD_PARTY_LICENSES.md.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.
        repo_root: Repository root; defaults to the root containing this script.
        static_entries: Injected for tests.

    Returns:
        Process exit code: 0 on success, 1 on a stale file or a hard failure.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="fail with a diff if the file is stale"
    )
    parser.add_argument(
        "--about-json", help="pre-generated cargo-about JSON (skips running cargo)"
    )
    parser.add_argument(
        "--tree-dir",
        help="directory of pre-generated `cargo tree --prefix none` outputs (*.txt) "
        "plus workspace-members.json",
    )
    args = parser.parse_args(argv)
    root = repo_root or Path(__file__).resolve().parents[2]
    output = root / OUTPUT_NAME

    try:
        about, trees, members = _load_inputs(args, root)
        rendered = build_document(
            about,
            parse_cargo_tree(trees, members),
            root / "licenses" / "overrides.toml",
            root,
            static_entries,
        )
    except LicenseError as exc:
        for problem in exc.problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    hint = f"{OUTPUT_NAME} is out of date. Run `{REGENERATE_COMMAND}` and commit the result."
    if not args.check:
        output.write_bytes(rendered.encode("utf-8"))
        print(f"wrote {OUTPUT_NAME}")
        return 0
    current = output.read_bytes().decode("utf-8") if output.exists() else None
    if current == rendered:
        return 0
    if current is None:
        print(f"error: {OUTPUT_NAME} does not exist. {hint}", file=sys.stderr)
        return 1
    diff = list(
        difflib.unified_diff(
            current.splitlines(),
            rendered.splitlines(),
            OUTPUT_NAME,
            f"{OUTPUT_NAME} (generated)",
            lineterm="",
        )
    )
    print("\n".join(diff[:MAX_DIFF_LINES]))
    if len(diff) > MAX_DIFF_LINES:
        print(f"... {len(diff) - MAX_DIFF_LINES} more diff lines")
    print(f"error: {hint}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
