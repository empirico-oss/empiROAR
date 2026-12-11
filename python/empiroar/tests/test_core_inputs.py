"""The input-reference protocol in ``empiroar.core.inputs``.

``InputRef`` is the dict shape a results reader's ``__empiroar_input__``
returns — and, unchanged, the per-field record a generated config persists as
``input_provenance``. ``SupportsEmpiroarInput`` is the runtime-checkable
protocol the native extension's duck-typed check walks past: it never imports
a reader module, it calls the method and reads the returned dict by key.

These tests pin the module from the pure-Python side: its import stays inside
``core`` (the layering direction is readers -> core), the reference shape is
closed over five required keys, and the protocol's ``isinstance`` accepts any
implementer while never accepting the plain-``str`` argument it stands beside.
"""

from __future__ import annotations

import json
import subprocess
import sys

from empiroar.core.inputs import InputRef, SupportsEmpiroarInput


def _ref() -> InputRef:
    """A valid bare-path reference, as ``RoarDataset.from_path`` reports one."""
    return {
        "kind": "RoarDataset",
        "path": "/data/mini.roar",
        "tool": None,
        "run_id": None,
        "workflow_run_id": None,
    }


class _Implementing:
    """Minimal protocol implementer: only the method matters, not the class."""

    def __empiroar_input__(self) -> InputRef:
        return _ref()


class _NotImplementing:
    """Stand-in for every object that is neither a path nor a reader."""


def test_importing_core_inputs_does_not_import_the_readers_at_runtime() -> None:
    """Importing the protocol module must stay inside ``core``.

    The layering is readers -> core: the module that defines the readers
    imports ``core`` at runtime, never the other way around. The protocol
    module is the piece the generated stub will type-import, so a stray
    runtime import of the readers' package here would leak into every typed
    import of the extension. Checked in a subprocess, mirroring
    ``test_tool_readers.py``: this test session has the readers loaded
    already, which would make an in-process ``sys.modules`` check vacuous.
    """
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import empiroar.core.inputs  # noqa: F401\n"
            "loaded = sorted("
            "m for m in sys.modules "
            "if m == 'empiroar.results' or m.startswith('empiroar.results.')"
            ")\n"
            "print(loaded)\n"
            "raise SystemExit(1 if loaded else 0)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "importing empiroar.core.inputs loaded the readers' package "
        "(layering is readers -> core): "
        f"{completed.stdout}{completed.stderr}"
    )


def test_input_ref_requires_exactly_the_five_reference_keys() -> None:
    """The record is closed over five keys, and every key is required.

    The extension reads the returned reference by key — five lookups, no
    attribute protocol — so a key drifting to optional would turn a missing
    value into a silent ``None`` instead of an invalid reference, and a sixth
    key becoming load-bearing is a protocol change. Both surface here first.
    """
    assert InputRef.__required_keys__ == frozenset(
        {"kind", "path", "tool", "run_id", "workflow_run_id"}
    )
    assert InputRef.__optional_keys__ == frozenset()


def test_a_reference_is_json_safe_as_returned() -> None:
    """The same dict is the persisted provenance record, so no conversion.

    ``to_dict()``, run-state persistence, and JSON state backends serialize
    the record exactly as the method returned it; anything a reader could
    report here (paths, ids, ``None`` identities) must survive ``json.dumps``
    untouched.
    """
    ref = _Implementing().__empiroar_input__()

    assert ref == {
        "kind": "RoarDataset",
        "path": "/data/mini.roar",
        "tool": None,
        "run_id": None,
        "workflow_run_id": None,
    }
    assert json.loads(json.dumps(ref, allow_nan=False)) == ref


def test_protocol_accepts_any_object_defining_the_method() -> None:
    """The check is duck-typed: no reader class is named anywhere.

    A local class no reader table knows about passes, because the extension
    (and this protocol) key on the method and the returned ``kind``, not on
    the object's type. That is what later lets new implementers — a workflow
    run handle delegating to its reader, say — pass without a Rust change.
    """

    class Arbitrary:
        def __empiroar_input__(self) -> InputRef:
            return {**_ref(), "kind": "Arbitrary"}

    assert isinstance(_Implementing(), SupportsEmpiroarInput)
    assert isinstance(Arbitrary(), SupportsEmpiroarInput)


def test_protocol_rejects_plain_paths_and_other_objects() -> None:
    """A path string is the *other* accepted argument form, never a reader.

    The generated configs' annotated fields accept ``str | <readers>``; the
    protocol half of that union must not swallow the string half, or the
    runtime kind check would shift from "path or reference" to "anything".
    """
    assert not isinstance("/data/mini.roar", SupportsEmpiroarInput)
    assert not isinstance(_NotImplementing(), SupportsEmpiroarInput)
    assert not isinstance(42, SupportsEmpiroarInput)
