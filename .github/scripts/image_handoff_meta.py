"""Write image-meta.json, the manifest that travels with a built Docker image.

CI builds the image to an OCI archive and uploads it as an artifact; an internal
publisher downloads the artifact and decides what to do with it. This manifest is
the whole contract between the two: the publisher reads the tags from here rather
than re-deriving them from the workflow run, so a malformed value would publish an
image under the wrong tag. Every field is therefore validated before it is written.

Schema (version 1)::

    {"schema": 1, "kind": "pr" | "main", "sha": "<40 hex>",
     "pr_number": "<N>" | "", "tags": [...]}

Standard library only, so CI can unit-test it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SCHEMA_VERSION = 1
KINDS = ("pr", "main")
_SHA = re.compile(r"[0-9a-f]{40}")
_PR_NUMBER = re.compile(r"[1-9][0-9]*")
# Docker tag grammar: 128 chars max, first char alphanumeric or underscore.
_DOCKER_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def build_meta(
    *, kind: str, sha: str, pr_number: str, version_tag: str
) -> dict[str, object]:
    """Validate the inputs and return the manifest as a dict.

    Args:
        kind: ``pr`` for a pull-request build, ``main`` for a push to main.
        sha: Full 40-character lowercase commit SHA the image was built from.
        pr_number: Pull request number for ``pr``; must be empty for ``main``.
        version_tag: Docker-safe package version tag for ``main``; must be empty
            for ``pr``.

    Returns:
        The manifest, ready for ``json.dump``.

    Raises:
        ValueError: If any input is malformed or inconsistent with ``kind``.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if not _SHA.fullmatch(sha):
        raise ValueError(f"sha must be 40 lowercase hex characters, got {sha!r}")

    if kind == "pr":
        if not _PR_NUMBER.fullmatch(pr_number):
            raise ValueError(
                f"pr kind needs a positive integer pr_number, got {pr_number!r}"
            )
        if version_tag:
            raise ValueError("pr kind takes no version_tag")
        tags = [f"pr-{pr_number}", f"sha-{sha}"]
    else:
        if pr_number:
            raise ValueError("main kind takes no pr_number")
        if not _DOCKER_TAG.fullmatch(version_tag):
            raise ValueError(f"version_tag is not a valid Docker tag: {version_tag!r}")
        tags = ["main", f"sha-{sha}", version_tag]

    return {
        "schema": SCHEMA_VERSION,
        "kind": kind,
        "sha": sha,
        "pr_number": pr_number,
        "tags": tags,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and write the manifest to ``--out``.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success). Invalid input exits via ``parser.error``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--pr-number", default="")
    parser.add_argument("--version-tag", default="")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        meta = build_meta(
            kind=args.kind,
            sha=args.sha,
            pr_number=args.pr_number,
            version_tag=args.version_tag,
        )
    except ValueError as error:
        parser.error(str(error))

    args.out.write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
