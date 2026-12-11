"""Reader run identity: ``__empiroar_input__`` on the three input readers.

The readers a downstream tool config accepts in place of a path string —
``RoarDataset``, ``GwasResults``, ``WgrResults`` — report an
:class:`~empiroar.core.inputs.InputRef` carrying the path *and* the run
identity they were opened with: ``from_path`` knows none (all ``None``),
``from_run`` threads the native run id, and a workflows ``get_results()``
adds the workflow run id through the same :func:`open_results` keywords.
``open_results`` is the single binding point, so these tests cover it
directly rather than through each caller.

Native convert-export runs are refused by ``RoarDataset.from_run``: a handle
whose config writes anything other than a ROAR dataset would hand this reader
artifacts it cannot represent, so the guard raises instead of guessing —
mirroring the workflows ``get_results()`` guard.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest
from empiroar.core import (
    ConvertConfig,
    GwasConfig,
    LdConfig,
    VariantFilterConfig,
    WgrConfig,
)
from empiroar.core.inputs import SupportsEmpiroarInput
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import (
    GwasResults,
    LdPruneResults,
    MetaResults,
    RoarDataset,
    WgrResults,
    open_results,
)
from empiroar.results.results import _TOOL_READERS


def _write_roar_metadata(dataset_dir: pathlib.Path) -> None:
    """Write a minimal real ``metadata.json``, as a roar-writing run would.

    Same fixture shape as ``test_tool_readers.py``: a roar dataset directory
    is identified by its catalog, so the dataset opens with metadata rather
    than as a bare directory.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "total_sample_count": 2,
        "total_entity_count": 10,
        "sample_ids": ["s1", "s2"],
        "description": "reader identity test dataset",
        "file_mappings": [],
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _bare_ref(kind: str, path: str) -> dict[str, Any]:
    """The reference a bare-path open reports: a kind and path, no identity."""
    return {
        "kind": kind,
        "path": path,
        "tool": None,
        "run_id": None,
        "workflow_run_id": None,
    }


def test_roar_dataset_from_path_reports_a_bare_input_reference(
    tmp_path: pathlib.Path,
) -> None:
    """``from_path`` opens with no run knowledge, and says so truthfully.

    The all-``None`` identity is the honest record for a bare-path open: it
    distinguishes "opened from a finished run" (identity present) from
    "opened from a path someone handed over", which is what provenance
    consumers need to trust the record.
    """
    dataset_dir = tmp_path / "dataset"
    _write_roar_metadata(dataset_dir)

    ref = RoarDataset.from_path(str(dataset_dir)).__empiroar_input__()

    assert ref == _bare_ref("RoarDataset", str(dataset_dir))


@pytest.mark.parametrize(
    ("config_cls", "reader_cls"),
    [
        (VariantFilterConfig, RoarDataset),
        (GwasConfig, GwasResults),
        (WgrConfig, WgrResults),
    ],
)
def test_open_results_binds_the_identity_it_was_told(
    config_cls: type, reader_cls: type, tmp_path: pathlib.Path
) -> None:
    """The three input readers all receive identity through one binding point.

    ``open_results`` is where ``from_run``, workflows ``get_results()``, and
    session reopens converge, so the keyword pair is the only way identity
    enters a reader. Each reader reports its fixed kind, the tool's name, and
    exactly the ids it was given.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    if reader_cls is RoarDataset:
        _write_roar_metadata(output_dir)

    reader = open_results(
        config_cls.tool(),
        str(output_dir),
        run_id="native-1",
        workflow_run_id="workflow-1",
    )

    assert isinstance(reader, reader_cls)
    assert reader.__empiroar_input__() == {
        "kind": reader_cls.__name__,
        "path": str(output_dir),
        "tool": config_cls.tool().name,
        "run_id": "native-1",
        "workflow_run_id": "workflow-1",
    }


def test_open_results_defaults_report_no_run_ids(tmp_path: pathlib.Path) -> None:
    """Omitted identity keywords leave the optional ids ``None``.

    The tool name is still bound — the reader came through the tool table, so
    the producing tool is known even when the run ids are not.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    ref = open_results(GwasConfig.tool(), str(output_dir)).__empiroar_input__()

    assert ref == {
        "kind": "GwasResults",
        "path": str(output_dir),
        "tool": "gwas",
        "run_id": None,
        "workflow_run_id": None,
    }


@pytest.mark.parametrize(
    ("config_cls", "reader_cls"),
    [
        (GwasConfig, GwasResults),
        (WgrConfig, WgrResults),
        (VariantFilterConfig, RoarDataset),
    ],
)
def test_from_run_threads_the_native_run_id(
    config_cls: type, reader_cls: type, tmp_path: pathlib.Path
) -> None:
    """``from_run`` is the native caller of the identity binding.

    Each reader's ``from_run`` funnels through ``open_results`` and passes the
    handle's run id, so the reference a chained config records names the
    upstream native run. ``_require_run_tool`` only checks the handle's tool
    descriptor, so a namespace handle with real descriptor, path, and run id
    exercises the threading without an engine run.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    if reader_cls is RoarDataset:
        _write_roar_metadata(output_dir)
    handle = SimpleNamespace(
        tool=config_cls.tool(),
        output_path=str(output_dir),
        run_id="native-1",
        config=None,
    )

    ref = reader_cls.from_run(handle).__empiroar_input__()

    assert ref == {
        "kind": reader_cls.__name__,
        "path": str(output_dir),
        "tool": config_cls.tool().name,
        "run_id": "native-1",
        "workflow_run_id": None,
    }


def test_the_three_input_readers_support_the_input_protocol(
    tmp_path: pathlib.Path,
) -> None:
    """``__empiroar_input__`` exists on exactly the v1 chaining readers."""
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    _write_roar_metadata(output_dir)

    for reader in (
        RoarDataset.from_path(str(output_dir)),
        open_results(GwasConfig.tool(), str(output_dir)),
        open_results(WgrConfig.tool(), str(output_dir)),
    ):
        assert isinstance(reader, SupportsEmpiroarInput)


@pytest.mark.parametrize("reader_cls", [MetaResults, LdPruneResults])
def test_readers_outside_v1_do_not_support_the_input_protocol(
    reader_cls: type, tmp_path: pathlib.Path
) -> None:
    """No other reader grows the chaining surface without a table decision.

    The accepted-reader set is a closed v1 list; a reader gaining
    ``__empiroar_input__`` without the xtask table and protocol module
    agreeing would widen the surface only some configs acknowledge.
    """
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    assert not isinstance(reader_cls.from_path(str(output_dir)), SupportsEmpiroarInput)


def test_open_results_leaves_unrecognized_readers_untouched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table entry returning a non-reader passes through unmodified.

    The binding is an ``isinstance`` against the three input readers, not a
    blind attribute write: a monkeypatched (or drifted) factory returning any
    other object leaves ``open_results`` behaving exactly as it did before
    the identity feature.
    """
    sentinel = object()
    monkeypatch.setitem(_TOOL_READERS, "ld", lambda path: sentinel)

    reader = open_results(LdConfig.tool(), str(tmp_path / "out"))

    assert reader is sentinel
    assert not hasattr(sentinel, "_run_identity")


@pytest.mark.parametrize("destination", ["plink", "vcf"])
def test_roar_dataset_from_run_rejects_convert_export_handles(destination: str) -> None:
    """Every non-roar destination is refused before anything is opened.

    ``to="plink"`` and ``to="vcf"`` write artifacts this reader cannot
    represent; the config on the handle says which, without running anything.
    """
    export_config = ConvertConfig(
        output="/data/results", input="/data/genetic.roar", to=destination
    )
    handle = SimpleNamespace(
        tool=ConvertConfig.tool(),
        config=export_config,
        output_path="/data/results",
        run_id="native-1",
    )

    with pytest.raises(
        ValueError, match="Convert export runs have no typed reader"
    ) as excinfo:
        RoarDataset.from_run(handle)

    assert "Read export artifacts directly from handle.output_path." in str(
        excinfo.value
    )


# --- Native convert runs -------------------------------------------------------
#
# The guard's two sides on genuine handles: a ROAR convert run opens (and
# reports its native identity), an export run raises. Every engine run pins
# ``threads=1``: the whole pytest process shares one global Rayon pool whose
# budget every native run must agree on (see test_ld.py's module docstring).


@pytest.fixture(scope="module")
def convert_handle(
    tmp_path_factory: pytest.TempPathFactory,
) -> Any:
    """Convert the mini PLINK triplet to ROAR through the tool surface."""
    work = tmp_path_factory.mktemp("reader_input_identity")
    bed, bim, fam = write_mini_plink(work / "plink")
    roar = work / "mini.roar"
    return ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()


def test_roar_convert_from_run_reports_the_native_run_identity(
    convert_handle: Any,
) -> None:
    """A real ROAR convert handle opens with its run identity bound."""
    ref = RoarDataset.from_run(convert_handle).__empiroar_input__()

    assert ref == {
        "kind": "RoarDataset",
        "path": convert_handle.output_path,
        "tool": "convert",
        "run_id": convert_handle.run_id,
        "workflow_run_id": None,
    }


def test_roar_dataset_from_run_rejects_a_real_convert_export_run(
    convert_handle: Any, tmp_path: pathlib.Path
) -> None:
    """The guard fires on a genuine export handle, not only synthetic ones.

    Runs a real roar→plink export from the ROAR dataset the fixture wrote —
    the exact shape a chained caller would produce — then asserts the
    ``from_run`` open refuses it.
    """
    export_prefix = str(tmp_path / "export")
    export_handle = ConvertConfig(
        export_prefix,
        input=convert_handle.output_path,
        to="plink",
        write_mode="overwrite",
        threads=1,
    ).run()

    with pytest.raises(ValueError, match="Convert export runs have no typed reader"):
        RoarDataset.from_run(export_handle)
