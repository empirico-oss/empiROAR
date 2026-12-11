"""The Python citation and the CLI citation are one string."""

from __future__ import annotations

import shutil
import subprocess

from empiroar.core import citation
from empiroar.core._empiroar import citation as rust_citation


def test_package_citation_matches_the_rust_builder() -> None:
    assert citation() == rust_citation()
    assert citation(bibtex=True) == rust_citation(bibtex=True)


def test_citation_names_the_embedded_version_and_a_url() -> None:
    text = citation()
    assert text.startswith("Jakubosky, D., Avila, R., ")
    assert "& Gottesman, O. empiROAR " in text
    assert "https://github.com/empirico-oss/empiroar" in text
    assert ".." not in text


def test_bibtex_citation_is_one_entry() -> None:
    text = citation(bibtex=True)
    assert text.startswith("@software{empiroar,")
    assert text.rstrip().endswith("}")
    assert "version = {" in text


def test_cli_citation_matches_the_python_citation() -> None:
    """The installed console script and the function cite the same build."""
    executable = shutil.which("empiroar")
    assert executable is not None, "empiroar is not on PATH; install with just py-dev"
    for flag in ((), ("--bibtex",)):
        result = subprocess.run(
            [executable, "citation", *flag],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.rstrip("\n") == citation(bibtex=bool(flag))
