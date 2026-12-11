"""Unit tests for check_dco.py."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import check_dco as dco


def commit(
    message: str,
    *,
    email: str = "jane.doe@example.com",
    parents: int = 1,
    sha: str = "a" * 40,
) -> dict[str, object]:
    return {
        "sha": sha,
        "parents": [{"sha": "p"}] * parents,
        "commit": {"message": message, "author": {"name": "Jane Doe", "email": email}},
    }


SIGNED = "Fix LD window\n\nSigned-off-by: Jane Doe <jane.doe@example.com>"


class FindProblemsTests(unittest.TestCase):
    def test_signed_commit_passes(self) -> None:
        self.assertEqual(dco.find_problems([commit(SIGNED)]), [])

    def test_email_match_is_case_insensitive(self) -> None:
        self.assertEqual(
            dco.find_problems([commit(SIGNED, email="Jane.Doe@Example.com")]), []
        )

    def test_trailer_key_is_case_insensitive(self) -> None:
        msg = "Fix\n\nsigned-off-by: Jane Doe <jane.doe@example.com>"
        self.assertEqual(dco.find_problems([commit(msg)]), [])

    def test_missing_signoff_fails(self) -> None:
        problems = dco.find_problems([commit("Fix LD window")])
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0].subject, "Fix LD window")
        self.assertIn("no Signed-off-by", problems[0].reason)

    def test_signoff_for_someone_else_fails(self) -> None:
        msg = "Fix\n\nSigned-off-by: Other Person <other@example.com>"
        problems = dco.find_problems([commit(msg)])
        self.assertEqual(len(problems), 1)
        self.assertIn("matches the author email", problems[0].reason)

    def test_any_of_several_signoffs_may_match(self) -> None:
        msg = (
            "Fix\n\nSigned-off-by: Other Person <other@example.com>\n"
            "Signed-off-by: Jane Doe <jane.doe@example.com>"
        )
        self.assertEqual(dco.find_problems([commit(msg)]), [])

    def test_signoff_without_email_does_not_count(self) -> None:
        self.assertEqual(
            len(dco.find_problems([commit("Fix\n\nSigned-off-by: Jane Doe")])), 1
        )

    def test_co_authored_by_is_not_a_signoff(self) -> None:
        msg = "Fix\n\nCo-authored-by: Jane Doe <jane.doe@example.com>"
        self.assertEqual(len(dco.find_problems([commit(msg)])), 1)

    def test_merge_commits_are_skipped(self) -> None:
        self.assertEqual(dco.find_problems([commit("Merge main", parents=2)]), [])

    def test_reports_each_bad_commit(self) -> None:
        commits = [
            commit(SIGNED),
            commit("one", sha="b" * 40),
            commit("two", sha="c" * 40),
        ]
        self.assertEqual(
            [p.subject for p in dco.find_problems(commits)], ["one", "two"]
        )


class MainTests(unittest.TestCase):
    def run_main(self, payload: object, expected: int) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "commits.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = dco.main([str(path), "--expected-count", str(expected)])
        return code, out.getvalue()

    def test_all_signed_returns_zero_and_reminds(self) -> None:
        code, out = self.run_main([commit(SIGNED)], 1)
        self.assertEqual(code, 0)
        self.assertIn("personal data", out)

    def test_slurped_pages_are_flattened(self) -> None:
        code, _ = self.run_main([[commit(SIGNED)], [commit(SIGNED, sha="b" * 40)]], 2)
        self.assertEqual(code, 0)

    def test_unsigned_returns_one_with_annotation_and_reminder(self) -> None:
        code, out = self.run_main([commit("Fix")], 1)
        self.assertEqual(code, 1)
        self.assertIn("::error title=DCO sign-off missing::", out)
        self.assertIn("git commit -s", out)
        self.assertIn("personal data", out)

    def test_truncated_commit_list_fails_closed(self) -> None:
        code, out = self.run_main([commit(SIGNED)], 300)
        self.assertEqual(code, 1)
        self.assertIn("Read 1 of 300", out)

    def test_api_error_object_fails_cleanly(self) -> None:
        code, out = self.run_main({"message": "Not Found"}, 1)
        self.assertEqual(code, 1)
        self.assertIn("Unexpected API response", out)

    def test_trailer_cannot_span_lines(self) -> None:
        msg = "Fix\n\nSigned-off-by:\n<jane.doe@example.com>"
        self.assertEqual(len(dco.find_problems([commit(msg)])), 1)

    def test_empty_list_matches_zero(self) -> None:
        code, _ = self.run_main([], 0)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
