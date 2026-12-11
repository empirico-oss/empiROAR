"""The CLI stamp, the wheel version, and CITATION.cff name one release."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from check_version_agreement import AgreementError, check


def write(root: Path, name: str, text: str) -> Path:
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


class CheckVersionAgreementTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def files(
        self, cargo: str, cited: str, wheel: str
    ) -> tuple[Path, Path, Path]:
        stamp = write(
            self.root,
            "build-version.toml",
            f'EMPIROAR_BUILD_VERSION = "{cargo}"\n',
        )
        citation = write(self.root, "CITATION.cff", f"version: {cited}\n")
        pyproject = write(
            self.root,
            "pyproject.toml",
            f'[project]\nversion = "{wheel}"\n',
        )
        return stamp, citation, pyproject

    def test_dev_build_cites_its_release_base(self) -> None:
        paths = self.files(
            "0.2.4-dev.253+db6400472", "0.2.4", "0.2.4-dev.253+db6400472"
        )
        check(*paths)

    def test_pep440_wheel_spelling_agrees(self) -> None:
        paths = self.files(
            "0.2.4-dev.253+DB6400472", "0.2.4", "0.2.4.dev253+db6400472"
        )
        check(*paths)

    def test_tag_build_needs_an_exact_citation(self) -> None:
        paths = self.files("0.2.4", "0.2.4", "0.2.4")
        check(*paths)

    def test_stale_citation_fails(self) -> None:
        paths = self.files("0.2.4-dev.1+abc", "0.1.2", "0.2.4-dev.1+abc")
        with self.assertRaises(AgreementError):
            check(*paths)

    def test_wheel_that_disagrees_fails(self) -> None:
        paths = self.files("0.2.4", "0.2.4", "0.2.3")
        with self.assertRaises(AgreementError):
            check(*paths)

    def test_cargo_and_pep440_prerelease_spellings_agree(self) -> None:
        paths = self.files("0.3.0-rc.1", "0.3.0rc1", "0.3.0-rc.1")
        check(*paths)

    def test_prerelease_cites_the_prerelease(self) -> None:
        paths = self.files("0.3.0-rc.1", "0.3.0rc1", "0.3.0rc1")
        check(*paths)

    def test_alpha_and_beta_cite_the_pep440_letter(self) -> None:
        alpha = self.files("0.3.0-alpha.1", "0.3.0a1", "0.3.0-alpha.1")
        check(*alpha)
        beta = self.files(
            "0.3.0-beta.2-dev.1+abc", "0.3.0b2", "0.3.0b2.dev1+abc"
        )
        check(*beta)

    def test_rc_tag_spelling_agrees_with_the_cargo_stamp(self) -> None:
        """The release job writes the tag, without v, into the pyproject."""
        paths = self.files("0.3.0-rc.1", "0.3.0rc1", "0.3.0rc1")
        check(*paths)

    def test_post_release_tag_is_rejected(self) -> None:
        """This repo's tags are a release or an rc. A post segment is not built."""
        paths = self.files("0.3.0-rc.1.post1", "0.3.0rc1.post1", "0.3.0rc1.post1")
        with self.assertRaises(AgreementError):
            check(*paths)

    def test_dev_build_off_a_prerelease_cites_that_prerelease(self) -> None:
        paths = self.files(
            "0.3.0-rc.2-dev.4+abc", "0.3.0rc2", "0.3.0rc2.dev4+abc"
        )
        check(*paths)

    def test_omitted_citation_does_not_fail_a_dev_build(self) -> None:
        stamp, _citation, pyproject = self.files(
            "0.2.4-dev.253+abc", "0.1.2", "0.2.4-dev.253+abc"
        )
        check(stamp, None, pyproject)

    def test_missing_stamp_assignment_fails(self) -> None:
        stamp = write(self.root, "build-version.toml", "[env]\n")
        citation = write(self.root, "CITATION.cff", "version: 0.2.4\n")
        pyproject = write(self.root, "pyproject.toml", '[project]\nversion = "0.2.4"\n')
        with self.assertRaises(AgreementError):
            check(stamp, citation, pyproject)


if __name__ == "__main__":
    unittest.main()
