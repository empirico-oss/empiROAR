"""Check that every commit in a pull request is signed off under the DCO.

CONTRIBUTING.md asks contributors to sign off each commit (``git commit -s``),
which certifies the Developer Certificate of Origin and the personal-data
warranty that follows it. This script reads the pull request's commits, as
returned by ``GET /repos/{owner}/{repo}/pulls/{n}/commits``, and fails when a
non-merge commit has no ``Signed-off-by`` trailer whose email matches the
commit's author email (case-insensitive). Merge commits are skipped, because
GitHub's "Update branch" button creates unsigned ones; maintainer review of the
diff covers any change a merge commit introduces.

The endpoint returns at most 250 commits. The caller passes the PR's own commit
count, and a shorter list fails closed rather than passing unchecked commits.

Standard library only, so CI can unit-test it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_SIGNOFF = re.compile(
    r"^[ \t]*Signed-off-by:[ \t]*(?P<name>[^<\n]*?)[ \t]*<(?P<email>[^>\n]+)>[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

REMINDER = (
    "Reminder: do not include personal data, including any real genetic or "
    'health data, in any submission. See CONTRIBUTING.md, section "Never '
    'submit personal data, including real genetic or health data".'
)

HOW_TO_FIX = (
    "Sign off each commit with your real name and an email address you can be "
    "reached at, matching the commit author: `git commit -s`. To sign off "
    "commits already on the branch, run `git rebase --signoff <base>` and "
    "force-push. By signing off you certify the Developer Certificate of Origin "
    "and the statement that follows it in CONTRIBUTING.md."
)


@dataclass(frozen=True)
class Problem:
    sha: str
    subject: str
    reason: str


def signoff_emails(message: str) -> list[str]:
    """Return the lower-cased emails of every ``Signed-off-by`` trailer."""
    return [m.group("email").strip().lower() for m in _SIGNOFF.finditer(message)]


def find_problems(commits: list[dict[str, object]]) -> list[Problem]:
    """Return one problem per non-merge commit lacking a matching sign-off."""
    problems: list[Problem] = []
    for item in commits:
        sha = str(item.get("sha", ""))
        parents = item.get("parents") or []
        if isinstance(parents, list) and len(parents) > 1:
            continue
        commit = item.get("commit")
        commit = commit if isinstance(commit, dict) else {}
        message = str(commit.get("message") or "")
        author = commit.get("author")
        author = author if isinstance(author, dict) else {}
        author_email = str(author.get("email") or "").strip().lower()
        subject = message.split("\n", 1)[0]
        emails = signoff_emails(message)
        if not emails:
            problems.append(Problem(sha, subject, "no Signed-off-by trailer"))
        elif author_email not in emails:
            problems.append(
                Problem(
                    sha,
                    subject,
                    f"no Signed-off-by trailer matches the author email <{author_email}>",
                )
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that every commit in a pull request is signed off under the DCO."
    )
    parser.add_argument("commits_json", type=Path, help="pulls/{n}/commits response")
    parser.add_argument(
        "--expected-count",
        type=int,
        required=True,
        help="the pull request's `commits` count",
    )
    args = parser.parse_args(argv)

    pages = json.loads(args.commits_json.read_text(encoding="utf-8"))
    if not isinstance(pages, list):
        print(
            f"::error title=DCO::Unexpected API response, not a list: {str(pages)[:200]}"
        )
        return 1
    # `gh api --paginate --slurp` yields a list of pages; a single page is a list of commits.
    commits = (
        [c for page in pages for c in page]
        if pages and isinstance(pages[0], list)
        else pages
    )

    if len(commits) != args.expected_count:
        print(
            f"::error title=DCO::Read {len(commits)} of {args.expected_count} commits; the "
            "GitHub API lists at most 250. Split the pull request or squash it."
        )
        print(REMINDER)
        return 1

    problems = find_problems(commits)
    for p in problems:
        print(
            f"::error title=DCO sign-off missing::{p.sha[:12]} {p.subject!r}: {p.reason}"
        )
    if problems:
        print(f"\n{len(problems)} of {len(commits)} commit(s) are not signed off.\n")
        print(HOW_TO_FIX)
        print()
        print(f"::warning title=Personal data::{REMINDER}")
        return 1

    print(f"All {len(commits)} commit(s) are signed off.")
    print(REMINDER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
