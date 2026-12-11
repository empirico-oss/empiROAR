"""Unit tests for third_party_licenses.py.

Every test builds its own cargo-about / cargo-tree fixtures in a temporary
directory; none reads files from the repository or runs cargo.
"""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import third_party_licenses as tpl

MIT_TEXT = "MIT License\n\nPermission is hereby granted.\n"
APACHE_TEXT = "Apache License\nVersion 2.0\n"
TARGET = "x86_64-unknown-linux-gnu"


def about_crate(name: str, license_expr: str, manifest_dir: Path | None = None) -> dict:
    manifest = (manifest_dir or Path("/nonexistent") / name) / "Cargo.toml"
    return {
        "package": {
            "name": name,
            "version": "1.2.3",
            "license": license_expr,
            "manifest_path": str(manifest),
            "source": "registry+https://github.com/rust-lang/crates.io-index",
        },
        "license": license_expr,
    }


def about_entry(
    license_id: str,
    text: str,
    crates: list[str],
    source_path: str | None = "/registry/some-crate/LICENSE",
    manifest_dirs: dict[str, Path] | None = None,
) -> dict:
    dirs = manifest_dirs or {}
    return {
        "id": license_id,
        "name": license_id,
        "text": text,
        "source_path": source_path,
        "used_by": [
            {
                "crate": {
                    "name": name,
                    "version": "1.2.3",
                    "manifest_path": str(
                        dirs.get(name, Path("/nonexistent") / name) / "Cargo.toml"
                    ),
                },
                "path": None,
            }
            for name in crates
        ],
    }


def about_doc(entries: list[dict], crates: list[dict]) -> dict:
    return {"overview": [], "licenses": entries, "crates": crates}


def tree(
    *crates: str, members: tuple[str, ...] = ("cli",), paths: tuple[str, ...] = ()
) -> str:
    """Build `cargo tree --prefix none` output: the members first, then crates.

    Args:
        crates: Third-party crate names.
        members: Workspace member names, printed as path crates like cargo does.
        paths: Non-workspace path crate names.
    """
    lines = [f"{name} v0.3.0 (/repo/crates/{name})" for name in members]
    lines += [f"{name} v0.1.0 (/repo/crates/{name}-shim)" for name in paths]
    lines += [f"{name} v1.0.0" for name in crates]
    return "\n".join(lines) + "\n"


def shipped_from(*texts: str, members: tuple[str, ...] = ("cli",)) -> tpl.ShippedCrates:
    return tpl.parse_cargo_tree(list(texts), set(members))


def write_overrides(
    root: Path,
    crates: list[str],
    files: dict[str, tuple[str, str]],
    copyright_line: str | None = None,
    note: str | None = None,
    display: dict[str, str] | None = None,
    also: dict[str, tuple[str, str]] | None = None,
) -> Path:
    """Write licenses/overrides.toml plus its files under root; return the toml path."""
    lines = [
        "[[override]]",
        f"crates = {json.dumps(crates)}",
        'source = "https://example.test/blob/abc/LICENSE"',
    ]
    if copyright_line:
        lines.append(f"copyright = {json.dumps(copyright_line)}")
    if note:
        lines.append(f"note = {json.dumps(note)}")
    if display:
        pairs = ", ".join(
            f"{json.dumps(k)} = {json.dumps(v)}" for k, v in display.items()
        )
        lines.append(f"display = {{ {pairs} }}")
    if also:
        pairs = ", ".join(
            f"{json.dumps(k)} = {json.dumps(relative)}"
            for k, (relative, _) in also.items()
        )
        lines.append(f"also = {{ {pairs} }}")
        for relative, text in also.values():
            path = root / "licenses" / "overrides" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
    lines.append("[override.files]")
    for license_id, (relative, text) in files.items():
        path = root / "licenses" / "overrides" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
        lines.append(f"{json.dumps(license_id)} = {json.dumps(relative)}")
    toml_path = root / "licenses" / "overrides.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text("\n".join(lines) + "\n")
    return toml_path


def empty_overrides(root: Path) -> Path:
    toml_path = root / "licenses" / "overrides.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text("")
    return toml_path


def build(
    root: Path,
    about: dict,
    shipped: tpl.ShippedCrates | None = None,
    overrides: Path | None = None,
    static_entries: tuple[tpl.StaticEntry, ...] = (),
) -> str:
    return tpl.build_document(
        about=about,
        shipped=shipped or shipped_from(tree()),
        overrides_path=overrides or empty_overrides(root),
        repo_root=root,
        static_entries=static_entries,
    )


class TempRootCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)


class GroupingTests(TempRootCase):
    def test_crates_with_same_text_share_one_group_sorted_without_versions(
        self,
    ) -> None:
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["zeta", "alpha", "alpha"])],
            [about_crate("zeta", "MIT"), about_crate("alpha", "MIT")],
        )
        out = build(self.root, about)
        self.assertEqual(out.count(MIT_TEXT.strip()), 1)
        self.assertIn("alpha, zeta", out)
        self.assertNotIn("1.2.3", out)

    def test_groups_are_sorted_by_id_then_text(self) -> None:
        about = about_doc(
            [
                about_entry("MIT", "zzz mit", ["b"]),
                about_entry("Apache-2.0", APACHE_TEXT, ["a"]),
                about_entry("MIT", "aaa mit", ["c"]),
            ],
            [
                about_crate("a", "Apache-2.0"),
                about_crate("b", "MIT"),
                about_crate("c", "MIT"),
            ],
        )
        out = build(self.root, about)
        positions = [
            out.index(marker) for marker in ("Apache License", "aaa mit", "zzz mit")
        ]
        self.assertEqual(positions, sorted(positions))

    def test_output_is_deterministic_under_input_reordering(self) -> None:
        entries = [
            about_entry("MIT", MIT_TEXT, ["a", "b"]),
            about_entry("Apache-2.0", APACHE_TEXT, ["c"]),
        ]
        crates = [
            about_crate("a", "MIT"),
            about_crate("b", "MIT"),
            about_crate("c", "Apache-2.0"),
        ]
        forward = build(self.root, about_doc(entries, crates))
        backward = build(self.root, about_doc(entries[::-1], crates[::-1]))
        self.assertEqual(forward, backward)

    def test_output_is_lf_with_single_trailing_newline_and_no_trailing_spaces(
        self,
    ) -> None:
        text = "Line one   \r\nLine two\t\r\n\r\n\r\n"
        about = about_doc([about_entry("MIT", text, ["a"])], [about_crate("a", "MIT")])
        out = build(self.root, about)
        self.assertNotIn("\r", out)
        self.assertTrue(out.endswith("\n") and not out.endswith("\n\n"))
        self.assertFalse(any(line != line.rstrip() for line in out.splitlines()))

    def test_fence_is_longer_than_longest_backtick_run_in_text(self) -> None:
        text = "before ```` inside ``` after\n"
        about = about_doc([about_entry("MIT", text, ["a"])], [about_crate("a", "MIT")])
        out = build(self.root, about)
        self.assertIn("`````\nbefore ```` inside ``` after\n`````\n", out)

    def test_fence_defaults_to_three_backticks(self) -> None:
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["a"])], [about_crate("a", "MIT")]
        )
        self.assertIn("```\nMIT License", build(self.root, about))


class FallbackOverrideTests(TempRootCase):
    def fallback_about(self) -> dict:
        return about_doc(
            [
                about_entry(
                    "MIT",
                    "canonical mit",
                    ["noodles", "noodles-core"],
                    source_path=None,
                )
            ],
            [about_crate("noodles", "MIT"), about_crate("noodles-core", "MIT")],
        )

    def test_fallback_with_override_uses_override_text_and_copyright(self) -> None:
        overrides = write_overrides(
            self.root,
            ["noodles", "noodles-core"],
            {"MIT": ("zaeleus-noodles/LICENSE.txt", "The real text\n")},
            copyright_line="Copyright (c) 2018 Michael Macias",
            note="copyright line taken from the crate authors",
        )
        out = build(self.root, self.fallback_about(), overrides=overrides)
        self.assertIn("Copyright (c) 2018 Michael Macias\n\nThe real text", out)
        self.assertIn("copyright line taken from the crate authors", out)
        self.assertNotIn("canonical mit", out)

    def test_display_id_replaces_resolved_id_in_the_heading(self) -> None:
        overrides = write_overrides(
            self.root,
            ["noodles", "noodles-core"],
            {"MIT": ("o/LICENSE", "Apache text\n")},
            display={"MIT": "Apache-2.0"},
        )
        out = build(self.root, self.fallback_about(), overrides=overrides)
        self.assertIn("### Apache-2.0", out)
        self.assertNotIn("### MIT", out)

    def test_also_ships_an_extra_text_for_the_crates(self) -> None:
        overrides = write_overrides(
            self.root,
            ["noodles", "noodles-core"],
            {"MIT": ("o/LICENSE", "Apache text\n")},
            note="upstream contradicts itself",
            display={"MIT": "Apache-2.0"},
            also={"BSD-3-Clause": ("o/LICENSE-BSD", "BSD text\n")},
        )
        out = build(self.root, self.fallback_about(), overrides=overrides)
        self.assertIn("### Apache-2.0", out)
        self.assertIn("### BSD-3-Clause", out)
        bsd = out.split("### BSD-3-Clause", 1)[1]
        self.assertIn("Used by: noodles, noodles-core", bsd)
        self.assertIn("upstream contradicts itself", bsd)
        self.assertIn("BSD text", bsd)

    def test_fallback_without_override_fails_naming_crate_and_id(self) -> None:
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, self.fallback_about())
        message = "\n".join(ctx.exception.problems)
        self.assertIn("noodles", message)
        self.assertIn("MIT", message)
        self.assertIn("no override", message)

    def test_override_for_crate_not_in_graph_is_stale(self) -> None:
        overrides = write_overrides(
            self.root,
            ["noodles", "noodles-core", "gone-crate"],
            {"MIT": ("o/LICENSE", "text\n")},
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, self.fallback_about(), overrides=overrides)
        self.assertTrue(
            any("gone-crate" in p and "stale" in p for p in ctx.exception.problems)
        )

    def test_override_where_cargo_about_now_finds_a_real_file_is_stale(self) -> None:
        about = about_doc(
            [
                about_entry(
                    "MIT",
                    "real file text",
                    ["noodles"],
                    source_path="/registry/noodles/LICENSE",
                )
            ],
            [about_crate("noodles", "MIT")],
        )
        overrides = write_overrides(
            self.root, ["noodles"], {"MIT": ("o/LICENSE", "text\n")}
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about, overrides=overrides)
        self.assertTrue(
            any("noodles" in p and "stale" in p for p in ctx.exception.problems)
        )

    def test_override_for_license_id_the_crate_does_not_have_is_stale(self) -> None:
        overrides = write_overrides(
            self.root,
            ["noodles", "noodles-core"],
            {"MIT": ("o/MIT", "m\n"), "BSD-3-Clause": ("o/BSD", "b\n")},
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, self.fallback_about(), overrides=overrides)
        self.assertTrue(
            any("BSD-3-Clause" in p and "stale" in p for p in ctx.exception.problems)
        )

    def test_override_may_add_a_text_for_an_id_that_has_a_real_file_alongside_a_fallback(
        self,
    ) -> None:
        about = about_doc(
            [
                about_entry("Apache-2.0", "canonical apache", ["pq"], source_path=None),
                about_entry(
                    "MIT",
                    "vendored varint mit",
                    ["pq"],
                    source_path="/registry/pq/varint/LICENSE",
                ),
            ],
            [about_crate("pq", "MIT AND Apache-2.0")],
        )
        overrides = write_overrides(
            self.root,
            ["pq"],
            {
                "Apache-2.0": ("o/APACHE", "upstream apache\n"),
                "MIT": ("o/MIT", "upstream mit\n"),
            },
        )
        out = build(self.root, about, overrides=overrides)
        for expected in ("upstream apache", "upstream mit", "vendored varint mit"):
            self.assertIn(expected, out)
        self.assertNotIn("canonical apache", out)


class GuardTests(TempRootCase):
    def test_unknown_license_fails(self) -> None:
        about = about_doc([], [about_crate("mystery", "Unknown")])
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about)
        self.assertTrue(
            any("mystery" in p and "Unknown" in p for p in ctx.exception.problems)
        )

    def test_empty_license_fails(self) -> None:
        about = about_doc([], [about_crate("blank", "")])
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about)
        self.assertTrue(any("blank" in p for p in ctx.exception.problems))

    def test_crate_with_no_text_from_any_source_fails(self) -> None:
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["covered"])],
            [
                about_crate("covered", "MIT"),
                about_crate("intel-like", "LicenseRef-Intel-SimplifiedSoftware"),
            ],
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about)
        self.assertTrue(
            any(
                "intel-like" in p and "no license text" in p
                for p in ctx.exception.problems
            )
        )

    def test_all_problems_are_reported_together(self) -> None:
        about = about_doc(
            [about_entry("MIT", "canonical", ["a"], source_path=None)],
            [about_crate("a", "MIT"), about_crate("b", "Unknown")],
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about)
        joined = "\n".join(ctx.exception.problems)
        self.assertIn("a", joined)
        self.assertIn("b", joined)
        self.assertGreaterEqual(len(ctx.exception.problems), 2)


class NoticeTests(TempRootCase):
    def crate_dir(
        self, name: str, notice: str | None, notice_name: str = "NOTICE"
    ) -> Path:
        directory = self.root / "registry" / name
        directory.mkdir(parents=True)
        if notice is not None:
            (directory / notice_name).write_text(notice)
            (directory / "src").mkdir()
            (directory / "src" / "NOTICE").write_text("nested notices are ignored")
        return directory

    def test_notice_files_collected_for_apache_crates_and_deduplicated(self) -> None:
        dirs = {
            "arrow-a": self.crate_dir("arrow-a", "Apache Arrow\nCopyright 2016\n"),
            "arrow-b": self.crate_dir("arrow-b", "Apache Arrow\nCopyright 2016\n"),
            "other": self.crate_dir("other", "Different notice\n", "NOTICE.txt"),
        }
        about = about_doc(
            [
                about_entry(
                    "Apache-2.0",
                    APACHE_TEXT,
                    ["arrow-a", "arrow-b", "other"],
                    manifest_dirs=dirs,
                )
            ],
            [about_crate(n, "Apache-2.0", dirs[n]) for n in dirs],
        )
        out = build(self.root, about)
        notice_section = out[out.index("NOTICE files") :]
        self.assertEqual(notice_section.count("Apache Arrow\nCopyright 2016"), 1)
        self.assertIn("arrow-a, arrow-b", notice_section)
        self.assertIn("Different notice", notice_section)
        self.assertNotIn("nested notices", out)

    def test_notice_not_collected_for_non_apache_crates(self) -> None:
        dirs = {"mit-crate": self.crate_dir("mit-crate", "Should not appear\n")}
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["mit-crate"], manifest_dirs=dirs)],
            [about_crate("mit-crate", "MIT", dirs["mit-crate"])],
        )
        self.assertNotIn("Should not appear", build(self.root, about))

    def test_notice_collected_when_apache_is_an_alternative_in_the_expression(
        self,
    ) -> None:
        dirs = {"object-store": self.crate_dir("object-store", "Object store notice\n")}
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["object-store"], manifest_dirs=dirs)],
            [about_crate("object-store", "MIT OR Apache-2.0", dirs["object-store"])],
        )
        self.assertIn("Object store notice", build(self.root, about))

    def test_notice_section_has_no_absolute_paths(self) -> None:
        dirs = {"c": self.crate_dir("c", "A notice\n")}
        about = about_doc(
            [about_entry("Apache-2.0", APACHE_TEXT, ["c"], manifest_dirs=dirs)],
            [about_crate("c", "Apache-2.0", dirs["c"])],
        )
        self.assertNotIn(str(self.root), build(self.root, about))


class StaticEntryTests(TempRootCase):
    def about_with_static_crate(self, crate: str, expr: str) -> dict:
        directory = self.root / "registry" / crate
        directory.mkdir(parents=True, exist_ok=True)
        return about_doc([], [about_crate(crate, expr, directory)])

    def test_repo_relative_static_entry_is_rendered_in_its_own_section(self) -> None:
        (self.root / "shim").mkdir()
        (self.root / "shim" / "LICENSE.md").write_text("Shim license text\n")
        entry = tpl.StaticEntry(
            "openblas-src", "MIT OR Apache-2.0", "repo", "shim/LICENSE.md"
        )
        out = build(
            self.root,
            self.about_with_static_crate("openblas-src", "Unknown"),
            static_entries=(entry,),
        )
        section = out[out.index("Statically added") :]
        self.assertIn("openblas-src", section)
        self.assertIn("Shim license text", section)
        self.assertNotIn(str(self.root), out)

    def test_crate_dir_static_entry_checks_sha256(self) -> None:
        about = self.about_with_static_crate(
            "intel-mkl-src", "LicenseRef-Intel-SimplifiedSoftware"
        )
        crate_dir = self.root / "registry" / "intel-mkl-src"
        body = b"Intel license text\r\nline two\r\n"
        (crate_dir / "License.txt").write_bytes(body)
        entry = tpl.StaticEntry(
            "intel-mkl-src",
            "LicenseRef-Intel-SimplifiedSoftware",
            "crate",
            "License.txt",
            hashlib.sha256(body).hexdigest(),
        )
        out = build(self.root, about, static_entries=(entry,))
        self.assertIn("Intel license text\nline two", out)

    def test_sha256_mismatch_fails(self) -> None:
        about = self.about_with_static_crate(
            "intel-mkl-src", "LicenseRef-Intel-SimplifiedSoftware"
        )
        (self.root / "registry" / "intel-mkl-src" / "License.txt").write_bytes(
            b"changed\n"
        )
        entry = tpl.StaticEntry(
            "intel-mkl-src",
            "LicenseRef-Intel-SimplifiedSoftware",
            "crate",
            "License.txt",
            "0" * 64,
        )
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about, static_entries=(entry,))
        self.assertTrue(
            any("sha256" in p and "intel-mkl-src" in p for p in ctx.exception.problems)
        )

    def test_static_entry_for_crate_missing_from_graph_fails(self) -> None:
        entry = tpl.StaticEntry("ghost", "MIT", "repo", "nothing.md")
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, about_doc([], []), static_entries=(entry,))
        self.assertTrue(any("ghost" in p for p in ctx.exception.problems))

    def test_static_crate_is_exempt_from_the_unknown_license_check(self) -> None:
        (self.root / "shim").mkdir()
        (self.root / "shim" / "LICENSE.md").write_text("text\n")
        entry = tpl.StaticEntry(
            "openblas-src", "MIT OR Apache-2.0", "repo", "shim/LICENSE.md"
        )
        build(
            self.root,
            self.about_with_static_crate("openblas-src", "Unknown"),
            static_entries=(entry,),
        )


class SupersetGuardTests(TempRootCase):
    def about_for(self, *names: str) -> dict:
        return about_doc(
            [about_entry("MIT", MIT_TEXT, list(names))],
            [about_crate(n, "MIT") for n in names],
        )

    def test_complete_graph_passes(self) -> None:
        build(
            self.root,
            self.about_for("serde", "itoa"),
            shipped_from(tree("serde", "itoa")),
        )

    def test_crate_missing_from_cargo_about_fails(self) -> None:
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(
                self.root, self.about_for("serde"), shipped_from(tree("serde", "itoa"))
            )
        self.assertTrue(
            any("itoa" in p and "cargo-about" in p for p in ctx.exception.problems)
        )

    def test_missing_crate_found_in_any_tree(self) -> None:
        shipped = shipped_from(tree("serde"), tree("serde", "mac-only"))
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, self.about_for("serde"), shipped)
        self.assertTrue(any("mac-only" in p for p in ctx.exception.problems))

    def test_non_workspace_path_crate_must_be_a_static_entry(self) -> None:
        shipped = shipped_from(tree(paths=("openblas-src",)))
        with self.assertRaises(tpl.LicenseError) as ctx:
            build(self.root, self.about_for(), shipped)
        self.assertTrue(
            any(
                "openblas-src" in p and "STATIC_ENTRIES" in p
                for p in ctx.exception.problems
            )
        )

    def test_path_crate_covered_by_static_entry_passes(self) -> None:
        (self.root / "shim").mkdir()
        (self.root / "shim" / "LICENSE.md").write_text("text\n")
        entry = tpl.StaticEntry(
            "openblas-src", "MIT OR Apache-2.0", "repo", "shim/LICENSE.md"
        )
        about = about_doc([], [about_crate("openblas-src", "Unknown")])
        shipped = shipped_from(tree(paths=("openblas-src",)))
        build(self.root, about, shipped, static_entries=(entry,))

    def test_workspace_members_and_proc_macro_annotations_are_handled(self) -> None:
        text = (
            tree("serde", members=("cli", "core"))
            + "serde_derive v1.0.0 (proc-macro) (*)\n"
        )
        shipped = shipped_from(text, members=("cli", "core"))
        self.assertEqual(shipped.names, frozenset({"serde", "serde_derive"}))
        self.assertEqual(shipped.path_crates, frozenset())

    def test_duplicate_and_repeated_lines_collapse_to_names(self) -> None:
        text = "cli v0.3.0 (/repo/cli)\nserde v1.0.0\nserde v1.0.1 (*)\n"
        self.assertEqual(shipped_from(text).names, frozenset({"serde"}))


class MainTests(TempRootCase):
    def setUp(self) -> None:
        super().setUp()
        about = about_doc(
            [about_entry("MIT", MIT_TEXT, ["serde"])],
            [about_crate("serde", "MIT")],
        )
        self.about_json = self.root / "about.json"
        self.about_json.write_text(json.dumps(about))
        self.tree_dir = self.root / "trees"
        self.tree_dir.mkdir()
        (self.tree_dir / "x86.txt").write_text(tree("serde"))
        (self.tree_dir / "workspace-members.json").write_text(json.dumps(["cli"]))
        empty_overrides(self.root)
        self.output = self.root / "THIRD_PARTY_LICENSES.md"

    def run_main(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tpl.main(
                [
                    "--about-json",
                    str(self.about_json),
                    "--tree-dir",
                    str(self.tree_dir),
                    *extra,
                ],
                repo_root=self.root,
                static_entries=(),
            )
        return code, out.getvalue(), err.getvalue()

    def test_plain_run_writes_the_file(self) -> None:
        code, _, _ = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("serde", self.output.read_text())

    def test_check_passes_when_file_is_current(self) -> None:
        self.run_main()
        code, _, _ = self.run_main("--check")
        self.assertEqual(code, 0)

    def test_check_fails_with_diff_and_hint_when_file_is_stale(self) -> None:
        self.run_main()
        self.output.write_text(self.output.read_text().replace("serde", "serdX"))
        code, out, err = self.run_main("--check")
        self.assertEqual(code, 1)
        combined = out + err
        self.assertIn("-Used by: serdX", combined)
        self.assertIn("+Used by: serde", combined)
        self.assertIn("just third-party-licenses", combined)

    def test_check_fails_when_file_is_missing(self) -> None:
        code, _, err = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("just third-party-licenses", err)

    def test_check_does_not_modify_the_file(self) -> None:
        self.output.write_text("stale\n")
        self.run_main("--check")
        self.assertEqual(self.output.read_text(), "stale\n")

    def test_hard_failure_exits_nonzero_without_writing(self) -> None:
        about = about_doc([], [about_crate("mystery", "Unknown")])
        self.about_json.write_text(json.dumps(about))
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("mystery", err)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
