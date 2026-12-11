"""Unit tests for image_handoff_meta.py."""

import json
import tempfile
import unittest
from pathlib import Path

import image_handoff_meta as ihm

SHA = "0123456789abcdef0123456789abcdef01234567"


class BuildMetaTests(unittest.TestCase):
    def test_pr_meta_has_pr_and_sha_tags(self) -> None:
        meta = ihm.build_meta(kind="pr", sha=SHA, pr_number="42", version_tag="")
        self.assertEqual(
            meta,
            {
                "schema": 1,
                "kind": "pr",
                "sha": SHA,
                "pr_number": "42",
                "tags": ["pr-42", f"sha-{SHA}"],
            },
        )

    def test_meta_has_exactly_the_contract_keys(self) -> None:
        for kind, pr, version in [("pr", "3", ""), ("main", "", "1.0")]:
            meta = ihm.build_meta(kind=kind, sha=SHA, pr_number=pr, version_tag=version)
            self.assertEqual(set(meta), {"schema", "kind", "sha", "pr_number", "tags"})

    def test_main_meta_has_main_sha_and_version_tags_and_no_latest(self) -> None:
        meta = ihm.build_meta(
            kind="main", sha=SHA, pr_number="", version_tag="0.2.2.dev8_g89ec6bcc"
        )
        self.assertEqual(meta["pr_number"], "")
        self.assertEqual(meta["tags"], ["main", f"sha-{SHA}", "0.2.2.dev8_g89ec6bcc"])
        self.assertNotIn("latest", meta["tags"])

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ihm.build_meta(kind="release", sha=SHA, pr_number="", version_tag="1.0")

    def test_invalid_sha_is_rejected(self) -> None:
        for sha in ["", "abc", SHA.upper(), SHA[:-1], SHA + "0", "g" * 40]:
            with self.subTest(sha=sha), self.assertRaises(ValueError):
                ihm.build_meta(kind="pr", sha=sha, pr_number="1", version_tag="")

    def test_pr_requires_numeric_pr_number(self) -> None:
        for pr in ["", "abc", "-1", "1.5", "0", "007"]:
            with self.subTest(pr=pr), self.assertRaises(ValueError):
                ihm.build_meta(kind="pr", sha=SHA, pr_number=pr, version_tag="")

    def test_pr_rejects_version_tag(self) -> None:
        with self.assertRaises(ValueError):
            ihm.build_meta(kind="pr", sha=SHA, pr_number="1", version_tag="1.0")

    def test_main_rejects_pr_number(self) -> None:
        with self.assertRaises(ValueError):
            ihm.build_meta(kind="main", sha=SHA, pr_number="1", version_tag="1.0")

    def test_main_requires_valid_docker_tag_version(self) -> None:
        bad = ["", "1.0+local", "-1.0", ".1", "a b", "x" * 129, "a/b"]
        for version in bad:
            with self.subTest(version=version), self.assertRaises(ValueError):
                ihm.build_meta(kind="main", sha=SHA, pr_number="", version_tag=version)


class MainTests(unittest.TestCase):
    def test_writes_json_file_with_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "image-meta.json"
            code = ihm.main(
                [
                    "--kind", "pr",
                    "--sha", SHA,
                    "--pr-number", "7",
                    "--out", str(out),
                ]
            )  # fmt: skip
            self.assertEqual(code, 0)
            text = out.read_text()
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(json.loads(text)["tags"], ["pr-7", f"sha-{SHA}"])

    def test_invalid_input_exits_nonzero_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "image-meta.json"
            with self.assertRaises(SystemExit) as raised:
                ihm.main(["--kind", "pr", "--sha", "bad", "--out", str(out)])
            self.assertNotEqual(raised.exception.code, 0)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
