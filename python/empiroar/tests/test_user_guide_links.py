"""User-guide links resolve to pages and anchors that exist in the docs tree."""

from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[3] / "docs"
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
EXPLICIT_ANCHOR = re.compile(r"\{\s*#([A-Za-z0-9_-]+)\s*\}")


def _slug(title: str) -> str:
    title = EXPLICIT_ANCHOR.sub("", title)
    title = re.sub(r"[`*]", "", title).strip().lower()
    return re.sub(r"[^a-z0-9]+", "-", title).strip("-")


def _anchors(text: str) -> set[str]:
    anchors = set(EXPLICIT_ANCHOR.findall(text))
    for match in HEADING.finditer(text):
        anchors.add(_slug(match.group(2)))
    return anchors


def _published_pages() -> list[Path]:
    raw = (DOCS / "mkdocs.yml").read_text()
    nav_text = raw.split("\nnav:\n", 1)[1].split("\nplugins:", 1)[0]
    pages = [
        match.group(1)
        for match in re.finditer(r":\s*([A-Za-z0-9_./-]+\.md)\s*$", nav_text, re.M)
    ]
    return [DOCS / page for page in pages]


def test_nav_pages_exist() -> None:
    missing = [
        str(page.relative_to(DOCS)) for page in _published_pages() if not page.is_file()
    ]
    assert not missing, "\n".join(missing)


def test_sample_filter_table_matches_the_commands() -> None:
    text = (DOCS / "user-guide/formats.md").read_text()
    rows = {
        line.split("|")[1].strip(): line
        for line in text.splitlines()
        if line.startswith("| [`")
    }
    convert = rows["[`convert`](convert.md)"]
    pheno = rows["[`pheno-assoc`](pheno-assoc.md)"]
    assert "--filter-samples" in convert and "--exclude-samples" in convert
    assert "--sample-list" not in pheno
    assert "`--sample-set-id` only" in pheno


def test_published_docs_leave_blas_threading_at_auto() -> None:
    tutorial = (DOCS / "user-guide/end-to-end-example.md").read_text()
    configuration = (DOCS / "user-guide/configuration.md").read_text()
    policy = configuration.split("### BLAS threading policy", 1)[1].split("\n## ", 1)[0]
    assert "BLAS" not in tutorial
    assert "configure_process_settings" not in tutorial
    assert "The default is `auto`" in policy
    assert "Leave the setting unset." in policy
    assert "|" not in policy
    for detail in (
        "Accelerate",
        "OpenBLAS",
        "unverifiable",
        "verification failed",
        "VECLIB_MAXIMUM_THREADS",
        "configure_process_settings",
        "explicit count",
    ):
        assert detail not in policy
    e2e = (DOCS.parent / "python/empiroar-e2e/README.md").read_text()
    assert "EMPIROAR_BLAS_THREADS" not in e2e
    settings = (DOCS.parent / "crates/empiroar-settings/README.md").read_text()
    assert "are rejected in" not in settings
    assert "never consulted" in settings
    assert "blas-threading-policy" in _anchors(configuration)
    assert "../../docs/user-guide/configuration.md#blas-threading-policy" in settings


def test_relocated_contracts_keep_their_anchors() -> None:
    expected = {
        "user-guide/formats.md": ("sample-sets", "sample-filters-are-not-sample-sets"),
        "user-guide/gwas.md": ("sample-count-semantics", "how-it-works"),
    }
    missing = [
        f"{page}#{anchor}"
        for page, anchors in expected.items()
        for anchor in anchors
        if anchor not in _anchors((DOCS / page).read_text())
    ]
    assert not missing, "\n".join(missing)


def _main() -> int:
    failures: list[str] = []
    for check in (
        test_nav_pages_exist,
        test_sample_filter_table_matches_the_commands,
        test_published_docs_leave_blas_threading_at_auto,
        test_relocated_contracts_keep_their_anchors,
    ):
        try:
            check()
        except AssertionError as exc:
            detail = str(exc) or repr(exc.args)
            failures.append(f"{check.__name__}: {detail}")
        except Exception as exc:
            failures.append(f"{check.__name__}: {type(exc).__name__}: {exc}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("user-guide links resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
