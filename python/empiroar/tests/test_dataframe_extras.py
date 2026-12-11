"""Optional-dependency behavior of the dataframe conversions.

The conversions live in the base distribution but must not make pandas, Polars
or PySpark mandatory: nothing imports them at module load, and each conversion
raises an actionable ``ImportError`` (before reading any data) when its library
is absent.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from importlib.metadata import requires
from importlib.metadata import version as dist_version
from typing import Any

import pyarrow
import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from empiroar.core.ext import pyspark as spark_config
from empiroar.core.ext.optional import install_command, require_optional_dependency
from empiroar.results.accessors.results import ResultsAccessor
from empiroar.results.records.results import GwasResultRecord, ResultSet
from empiroar.results.translators.results import GwasRecordTranslator

_BLOCKER = textwrap.dedent(
    """
    import importlib.abc
    import sys

    BLOCKED = {"pandas", "polars", "pyspark"}

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Blocker())
    """
)


def _run_without_dataframe_libraries(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_base_import_loads_no_dataframe_library() -> None:
    """Importing the public packages and the Spark config module is import-free."""
    result = _run_without_dataframe_libraries(
        """
        import empiroar.core
        import empiroar.results
        import empiroar.core.ext.pyspark as spark_config

        assert spark_config.REQUIRED_SPARK_CONFS
        loaded = BLOCKED & set(sys.modules)
        assert not loaded, loaded
        """
    )
    assert result.returncode == 0, result.stderr


def test_conversions_raise_import_error_without_libraries(tmp_path: Any) -> None:
    """With every library blocked, each conversion fails with the install command."""
    result = _run_without_dataframe_libraries(
        """
        from empiroar.results.records.results import ResultSet

        rs = ResultSet(records=[])
        for call, extra in (
            (lambda: rs.to_pandas(), "pandas"),
            (lambda: rs.to_polars(), "polars"),
            (lambda: rs.to_polars(lazy=False), "polars"),
        ):
            try:
                call()
            except ImportError as error:
                assert f"empiroar[{extra}]" in str(error), str(error)
            else:
                raise AssertionError(f"{extra} conversion did not raise")
        """
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("extra", ["pandas", "polars", "pyspark"])
def test_missing_extra_error_names_extra_and_installed_version(
    extra: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, extra, None)
    with pytest.raises(ImportError) as error:
        require_optional_dependency(extra, "feature()")
    message = str(error.value)
    expected = f'pip install "empiroar[{extra}]=={dist_version("empiroar")}"'
    assert expected in message
    assert install_command(extra) == expected
    assert "feature()" in message
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_unrelated_import_errors_are_not_disguised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure inside the library (or one of its dependencies) propagates as-is."""
    from empiroar.core.ext import optional

    def broken(name: str) -> Any:
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    monkeypatch.setattr(optional, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="numpy") as error:
        require_optional_dependency("pandas", "to_pandas()")
    assert "empiroar[pandas]" not in str(error.value)


def test_non_module_not_found_import_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from empiroar.core.ext import optional

    def broken(name: str) -> Any:
        raise ImportError("libjvm.so: cannot open shared object file")

    monkeypatch.setattr(optional, "import_module", broken)
    with pytest.raises(ImportError, match="libjvm") as error:
        require_optional_dependency("pyspark", "to_pyspark()")
    assert "pip install" not in str(error.value)


def test_missing_library_raises_before_any_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_engine():
        raise AssertionError("Engine resolved before the dependency check")

    accessor = ResultsAccessor(
        forbidden_engine, GwasRecordTranslator(pyarrow.schema([]))
    )
    for extra, call in (
        ("pandas", lambda: accessor.to_pandas()),
        ("polars", lambda: accessor.to_polars()),
        ("polars", lambda: accessor.to_polars(lazy=False)),
        ("pyspark", lambda: accessor.to_pyspark()),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, extra, None)
            with pytest.raises(ImportError, match=rf"empiroar\[{extra}\]"):
                call()


def test_get_spark_session_checks_dependency_before_session_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pyspark", None)
    with pytest.raises(ImportError, match=r"empiroar\[pyspark\]"):
        spark_config.get_spark_session()


def test_result_set_has_no_to_pyspark() -> None:
    assert not hasattr(ResultSet[GwasResultRecord](records=[]), "to_pyspark")


def test_distribution_metadata_has_no_companion_wheels() -> None:
    """The extras name the libraries directly; no ``empiroar-<lib>`` wheel remains."""
    parsed = [Requirement(requirement) for requirement in requires("empiroar") or []]
    assert not {canonicalize_name(r.name) for r in parsed} & {
        "empiroar-pandas",
        "empiroar-polars",
        "empiroar-pyspark",
    }

    def extra_dependencies(extra: str) -> set[str]:
        return {
            canonicalize_name(r.name)
            for r in parsed
            if r.marker is not None
            and r.marker.evaluate({"extra": extra})
            and not r.marker.evaluate({"extra": ""})
        }

    for library in ("pandas", "polars", "pyspark"):
        assert library in extra_dependencies(library)
    assert {"pandas", "polars", "pyspark", "empiroar-viz"} <= extra_dependencies("all")


def test_missing_polars_is_reported_before_option_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ImportError wins over the eager-mode TypeError when Polars is absent."""
    monkeypatch.setitem(sys.modules, "polars", None)
    with pytest.raises(ImportError, match=r"empiroar\[polars\]"):
        ResultSet[GwasResultRecord](records=[]).to_polars(lazy=False, rechunk=True)  # type: ignore[call-overload]
