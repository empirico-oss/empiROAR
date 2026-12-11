"""Tool identity to results-reader binding: ``open_results`` and its guards.

The reader a tool's output feeds is a property of the tool, not of the caller:
``open_results(tool, path)`` resolves it from the closed name-to-reader table in
``empiroar.results.results``. Three independent guards keep that surface honest:

- the ast alignment tests below parse the *generated* ``_empiroar.pyi`` and
  compare every ``Config.tool() -> Tool[Config, Reader]`` stub binding to
  the table, so codegen drift (a rebound reader, a new tool, a dropped one)
  fails here rather than surfacing in a caller;
- pyright ``assert_type`` calls in ``empiroar.results._typing`` pin the same
  bindings statically at call sites;
- the reader-input alignment test below parses the stub's constructor
  unions the same way and checks every reader kind offered there against
  the runtime input protocol, so the xtask reader-input table, the
  ``__empiroar_input__`` implementations, and the configs' kind check
  cannot drift apart.

A plain runtime registration check (open something and ``isinstance`` it) is
deliberately not the guard: it would only exercise the table entries a test
happens to touch, while the ast comparison accounts for every generated tool
exactly once.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import empiroar.core
import empiroar.results.results
import pytest
from empiroar.core import (
    BurdenConfig,
    ConvertConfig,
    GrmConfig,
    GwasConfig,
    KingConfig,
    LdClumpConfig,
    LdConfig,
    LdPruneConfig,
    MetaConfig,
    MrConfig,
    MulticomboConfig,
    PcaConfig,
    PhenoAssocConfig,
    ProjectionConfig,
    SampleConfig,
    SampleQcConfig,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
    tool_by_name,
)
from empiroar.core.experimental import ExperimentalWarning
from empiroar.results import (
    GwasResults,
    LdClumpResults,
    LdPairsResults,
    LdPruneResults,
    MetaResults,
    MrResults,
    PhenoAssocResults,
    RoarDataset,
    SampleQcResults,
    VariantQcResults,
    WgrResults,
    open_results,
)
from empiroar.results.results import _TOOL_READERS

# The generated stub lives beside the compiled extension it describes.
_STUB_PATH = Path(empiroar.core.__file__).resolve().parent / "_empiroar.pyi"

# `ToolConfig`'s protocol-level `tool()` returns the unparameterized
# `Tool[Any, R_co]`; it is a contract description, not a generated config
# class, so the stub parser skips it by name.
_PROTOCOL_CLASSES_WITH_TOOL = frozenset({"ToolConfig"})


def _is_decorated_with(fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    """Whether ``fn`` carries a bare ``@<name>`` decorator."""
    return any(
        isinstance(decorator, ast.Name) and decorator.id == name
        for decorator in fn.decorator_list
    )


def _stub_config_reader_bindings() -> dict[str, str | None]:
    """Read each config's reader binding from the generated ``_empiroar.pyi``.

    Returns:
        A mapping of config class name to the reader bound as the second
        ``Tool[C, R]`` parameter — the reader's bare class name for
        reader-bearing tools, ``None`` for reader-less ones.

    The stub is xtask-generated in lockstep with the extension, so it is the
    generated surface the runtime table must stay aligned with. The parser is
    intentionally strict: any config ``tool()`` classmethod it finds whose
    annotation does not have the expected shape fails loudly rather than being
    skipped, because a silently-skipped binding is a silently-unchecked tool.
    A ``tool`` member that is not a classmethod is not a config binding — the
    run handle's accessor property — but anything else fails loudly too.
    """
    tree = ast.parse(_STUB_PATH.read_text(encoding="utf-8"), filename=str(_STUB_PATH))
    bindings: dict[str, str | None] = {}
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        if cls.name in _PROTOCOL_CLASSES_WITH_TOOL:
            continue
        tool_defs = [
            item
            for item in cls.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name == "tool"
        ]
        config_tool_defs = []
        for tool_def in tool_defs:
            if _is_decorated_with(tool_def, "classmethod"):
                config_tool_defs.append(tool_def)
            else:
                # The only sanctioned non-classmethod `tool` member is the
                # run handle's accessor property; anything else is a shape
                # the alignment guard has never accounted for.
                assert _is_decorated_with(tool_def, "property"), (
                    f"{cls.name}.tool is neither a config classmethod nor the "
                    "run handle's accessor property"
                )
        if not config_tool_defs:
            continue
        assert len(config_tool_defs) == 1, (
            f"{cls.name} declares {len(config_tool_defs)} tool() classmethods; "
            "the generator must emit exactly one per config class"
        )
        annotation = config_tool_defs[0].returns
        assert isinstance(annotation, ast.Subscript), (
            f"{cls.name}.tool() must return a Tool[...] subscript, got "
            f"{ast.dump(annotation) if annotation is not None else 'no annotation'}"
        )
        base = annotation.value
        assert isinstance(base, ast.Name) and base.id == "Tool", (
            f"{cls.name}.tool() must return Tool[...], got {ast.dump(base)}"
        )
        params = annotation.slice
        assert isinstance(params, ast.Tuple) and len(params.elts) == 2, (
            f"{cls.name}.tool() must bind exactly Tool[Config, Reader], got "
            f"{ast.dump(params)}"
        )
        config_arg, reader_arg = params.elts[0], params.elts[1]
        assert isinstance(config_arg, ast.Name) and config_arg.id == cls.name, (
            f"{cls.name}.tool() must bind its own config class, got "
            f"{ast.dump(config_arg)}"
        )
        if isinstance(reader_arg, ast.Name):
            bindings[cls.name] = reader_arg.id
        elif isinstance(reader_arg, ast.Constant) and reader_arg.value is None:
            bindings[cls.name] = None
        else:
            raise AssertionError(
                f"{cls.name}.tool() binds an unexpected reader parameter: "
                f"{ast.dump(reader_arg)}"
            )
    return bindings


def _runtime_tool_name(config_class_name: str) -> str:
    """Resolve a stub config class name to its runtime tool name.

    Goes through the extension's own ``Config.tool()`` classmethod so the
    alignment test ties the stub text, the runtime identity, and the table
    together — a stub class name that does not resolve fails here.
    """
    config_cls = getattr(empiroar.core, config_class_name, None)
    assert isinstance(config_cls, type), (
        f"{config_class_name} from the stub is not exported by empiroar.core"
    )
    tool = getattr(config_cls, "tool", None)
    assert callable(tool), f"{config_class_name} has no runtime tool() classmethod"
    return tool().name


def _table_reader_bindings() -> dict[str, str | None]:
    """Read the runtime table's bindings as ``{tool name: reader qualname}``.

    A classmethod factory identifies its reader class through ``__self__``; a
    table entry that cannot be named cannot be alignment-checked, and fails
    here instead of passing silently.
    """
    bindings: dict[str, str | None] = {}
    for name, factory in _TOOL_READERS.items():
        if factory is None:
            bindings[name] = None
            continue
        reader_cls = getattr(factory, "__self__", None)
        assert isinstance(reader_cls, type), (
            f"the reader entry for {name!r} is not a classmethod factory of the "
            "reader class, so the alignment test cannot name its reader"
        )
        bindings[name] = reader_cls.__qualname__
    return bindings


def _assert_reader_alignment(
    stub_bindings: dict[str, str | None], table_bindings: dict[str, str | None]
) -> None:
    """Assert the stub's and the table's reader bindings are identical.

    Args:
        stub_bindings: ``{tool name: reader name or None}`` as parsed from the
            generated ``_empiroar.pyi``.
        table_bindings: ``{tool name: reader qualname or None}`` as held by the
            runtime table in ``empiroar.results.results``.

    Fails with one line per disagreement so a drift names every affected tool.
    """
    problems: list[str] = []
    for name in sorted(set(stub_bindings) | set(table_bindings)):
        if name not in table_bindings:
            problems.append(
                f"{name}: the stub binds reader {stub_bindings[name]!r} but the "
                "reader table has no entry for it"
            )
        elif name not in stub_bindings:
            problems.append(
                f"{name}: the reader table binds {table_bindings[name]!r} but no "
                "generated tool() in the stub does"
            )
        elif stub_bindings[name] != table_bindings[name]:
            problems.append(
                f"{name}: the stub binds reader {stub_bindings[name]!r}, the "
                f"table opens {table_bindings[name]!r}"
            )
    assert not problems, (
        "the generated Tool[Config, Reader] stub bindings and the "
        "empiroar.results.results reader table disagree:\n" + "\n".join(problems)
    )


def test_stub_reader_bindings_match_the_reader_table() -> None:
    """The alignment guard: every generated binding equals the table's entry."""
    stub = {
        _runtime_tool_name(config_cls): reader
        for config_cls, reader in _stub_config_reader_bindings().items()
    }
    _assert_reader_alignment(stub, _table_reader_bindings())


def test_stub_declares_the_two_arity_tool_surface() -> None:
    """The generated stub's ``Tool``/``RunHandle`` surface is two-arity.

    Every subscript of the summary or the handle in the generated stub —
    the class headers, ``Tool.run``'s return, the handle's ``tool`` accessor,
    the ``ToolConfig`` protocol, and ``tool_by_name`` — must bind exactly a
    config and a reader parameter. There is no third (summary) parameter:
    a run's tool-specific information is the persisted metadata envelope, so
    no annotation may carry it. Parsing with ``ast`` (rather than matching
    text) keeps the guard structural: a new three-arity spelling anywhere
    in the surface fails here even if every config binding is fine.
    """
    tree = ast.parse(_STUB_PATH.read_text(encoding="utf-8"), filename=str(_STUB_PATH))
    subscripts: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        value = node.value
        if isinstance(value, ast.Name) and value.id in ("Tool", "RunHandle"):
            assert isinstance(node.slice, ast.Tuple), (
                f"{value.id}[...] must subscript with an explicit parameter "
                f"tuple at line {node.lineno}, got {ast.dump(node.slice)}"
            )
            subscripts.append((value.id, len(node.slice.elts), node.lineno))
    assert subscripts, "the stub must subscript Tool/RunHandle somewhere"
    bad = [
        f"{name}[…] with {count} parameters (line {line})"
        for name, count, line in subscripts
        if count != 2
    ]
    assert not bad, (
        "the generated tool surface must be two-arity everywhere; "
        "three-arity subscripts remain:\n" + "\n".join(bad)
    )
    # The third parameter is gone entirely, TypeVar declaration included: a
    # leftover `S_co` anywhere in the generated stub (its declaration, the
    # `Generic` bases, or an annotation) means the arity cutover did not
    # regenerate the file.
    stub_text = _STUB_PATH.read_text(encoding="utf-8")
    assert "S_co" not in stub_text, "the generated stub must not declare S_co"


def test_every_generated_tool_name_is_accounted_for_exactly_once() -> None:
    """No generated name is dropped, duplicated, or joined by an extra entry."""
    names = [_runtime_tool_name(cls) for cls in _stub_config_reader_bindings()]
    assert len(names) == len(set(names)), (
        "two generated config classes claim one tool name"
    )
    assert set(names) == set(_TOOL_READERS), (
        f"the reader table must account for exactly the generated tool names; "
        f"only in stub: {sorted(set(names) - set(_TOOL_READERS))}, "
        f"only in table: {sorted(set(_TOOL_READERS) - set(names))}"
    )
    assert len(_TOOL_READERS) == len(names), (
        "the table must carry exactly one entry per generated tool"
    )


def test_intentional_misbinding_fails_the_alignment_guard() -> None:
    """The guard bites: corrupting one binding must fail the comparison.

    Intentionally misbinding one tool must make the alignment test fail. The baseline is the stub's real
    bindings corrupted one way at a time, run through the same comparison the
    real alignment test uses. The baseline itself is asserted first, so a table
    that already drifted fails here with the real diff rather than silently
    vacating the corruptions below.
    """
    stub = {
        _runtime_tool_name(config_cls): reader
        for config_cls, reader in _stub_config_reader_bindings().items()
    }
    table = _table_reader_bindings()
    _assert_reader_alignment(stub, table)

    misbound_reader = dict(stub)
    misbound_reader["gwas"] = "WgrResults"  # a rebound reader: the core drift
    misbound_readerless = dict(stub)
    misbound_readerless["pca"] = "RoarDataset"  # inventing a reader for R=None
    dropped_binding = dict(stub)
    del dropped_binding["ld-clump"]  # a tool the stub stopped accounting for
    extra_binding = dict(stub)
    extra_binding["not-a-generated-tool"] = None  # no table entry binds this

    for corrupted in (
        misbound_reader,
        misbound_readerless,
        dropped_binding,
        extra_binding,
    ):
        with pytest.raises(AssertionError):
            _assert_reader_alignment(corrupted, table)


# --- Reader-input kinds (stub unions <-> runtime protocol) --------------------
#
# The second generated surface the stub carries: constructor parameters that
# union in a results reader (``str | RoarDataset``, ``str | WgrResults |
# None``). The xtask reader-input table declares them, the extension enforces
# the reported kind at construction, and the protocol implementations live in
# ``empiroar.results.results`` — three artifacts the alignment test below
# holds together the same way the binding guards above hold the reader table.


def _union_members(annotation: ast.expr) -> list[ast.expr]:
    """Flatten an ``X | Y | ...`` annotation into its leaf expressions."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _union_members(annotation.left) + _union_members(annotation.right)
    return [annotation]


# ``str`` and the builtin scalars a constructor may accept beside it as
# value spellings; none of them is a reader kind.
_VALUE_SCALARS = frozenset({"str", "float", "int", "bool", "bytes"})


def _stub_reader_input_fields() -> dict[str, list[tuple[str, str]]]:
    """Read each config's reader-annotated constructor fields from the stub.

    Returns:
        ``{config class name: [(field, reader kind), ...]}`` — one entry per
        constructor parameter whose annotation unions a bare ``str`` with at
        least one other non-``None`` member: the field, and each reader kind
        that parameter accepts.

    A reader-input parameter is a *string-or-reader* union — the ``str``
    member is what makes the parameter a path field, and the other members
    are the readers that may stand in. Ordinary optional fields (``int |
    None``, ``list[str] | None``, ``Mapping[str, InputRef] | None``) union
    names too, but never a bare ``str``, so they are not reader inputs. A
    builtin scalar beside ``str`` is a value spelling, not a reader:
    ``memory_budget: float | str | None`` takes ``48`` or ``"48GiB"``. The
    parser is strict like the binding parser above it: an annotation that
    unions ``str`` with anything but bare names and ``None`` fails loudly,
    because a skipped member is a skipped check.
    """
    tree = ast.parse(_STUB_PATH.read_text(encoding="utf-8"), filename=str(_STUB_PATH))
    generated_configs = _stub_config_reader_bindings()
    fields: dict[str, list[tuple[str, str]]] = {}
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        # Hand-written configs and the record classes also declare __init__
        # methods in the stub, but only generated config classes — the ones
        # carrying a tool() binding — are annotated by the reader-input table.
        if cls.name not in generated_configs:
            continue
        for fn in cls.body:
            if not (isinstance(fn, ast.FunctionDef) and fn.name == "__init__"):
                continue
            for arg in [
                *fn.args.posonlyargs,
                *fn.args.args,
                *fn.args.kwonlyargs,
            ]:
                if arg.arg == "self" or arg.annotation is None:
                    continue
                members = _union_members(arg.annotation)
                if not any(
                    isinstance(member, ast.Name) and member.id == "str"
                    for member in members
                ):
                    continue
                kinds: list[str] = []
                for member in members:
                    if isinstance(member, ast.Name) and member.id in _VALUE_SCALARS:
                        continue
                    if isinstance(member, ast.Constant) and member.value is None:
                        continue
                    assert isinstance(member, ast.Name), (
                        f"{cls.name}.{arg.arg} unions str with a non-name "
                        f"annotation member: {ast.dump(member)}"
                    )
                    kinds.append(member.id)
                fields.setdefault(cls.name, []).extend(
                    (arg.arg, kind) for kind in kinds
                )
    return fields


# Constructors validate at the boundary, so a few configs need more than
# their positional arguments before they will build at all — the same
# per-config keywords ``test_config_bindings._minimal_config`` supplies.
_MINIMUM_KEYWORDS: dict[str, dict[str, object]] = {
    "LdConfig": {"r2": 0.2},
    "LdClumpConfig": {"gwas_results": "/gwas"},
    "WgrConfig": {"phenotypes": ["y1"]},
}


def _signature_positional_names(cls: type) -> list[str]:
    """The positional parameter names of a generated config's constructor.

    Parses ``__text_signature__`` the way
    ``test_config_bindings._signature_parameters`` does — pyo3 renders the
    signature as text, and ``inspect.signature`` cannot parse the reserved
    ``**kwargs`` block ConvertConfig carries — splitting on depth-0 commas
    outside quotes so a default string containing a comma of its own does
    not invent parameters.
    """
    text = cls.__text_signature__
    assert text is not None, f"{cls.__name__} has no __text_signature__"
    parts: list[str] = []
    depth = 0
    in_quotes = False
    current = ""
    for character in text.strip()[1:-1]:
        if character == '"':
            in_quotes = not in_quotes
        if not in_quotes:
            depth += character in "[({"
            depth -= character in "])}"
        if character == "," and depth == 0 and not in_quotes:
            parts.append(current)
            current = ""
        else:
            current += character
    parts.append(current)
    parts = [part.strip() for part in parts]
    markers = [index for index, part in enumerate(parts) if part in ("/", "*")]
    positional = parts[: markers[0]] if markers else parts
    return [part.split("=")[0].strip() for part in positional]


def _config_with_reader_in_field(config_cls: type, field: str, reader: Any) -> Any:
    """Build ``config_cls`` with ``reader`` in ``field``, strings elsewhere.

    Modelled on ``test_config_bindings._minimal_config``: every positional
    parameter takes a ``/<name>`` placeholder string, and the
    validation-driven keywords above cover the fields a constructor refuses
    to build without. The reader lands in the parameter the stub annotated
    — positional or keyword as the runtime signature declares it — so the
    construction exercises exactly the annotated surface, nothing else.
    """
    positional = _signature_positional_names(config_cls)
    values: list[object] = [
        reader if name == field else f"/{name}" for name in positional
    ]
    keywords = dict(_MINIMUM_KEYWORDS.get(config_cls.__name__, {}))
    # The reader replaces any validation-driven keyword it feeds (an
    # annotated field would otherwise get both the reader and the string).
    keywords.pop(field, None)
    if field not in positional:
        keywords[field] = reader
    return config_cls(*values, **keywords)


def _tool_bound_to_kind(kind: str) -> Any:
    """A tool summary whose reader-table entry opens ``kind``.

    Resolved from the same closed table ``open_results`` dispatches through
    (the first entry, alphabetically by tool name, bound to the reader
    class), so the instance the alignment test opens arrives through the
    only path a runtime caller gets. A kind no tool opens is drift and
    fails loudly here.
    """
    for tool_name, factory in sorted(_TOOL_READERS.items()):
        if (
            factory is not None
            and getattr(getattr(factory, "__self__", None), "__qualname__", None)
            == kind
        ):
            return tool_by_name(tool_name)
    raise AssertionError(f"no tool in the reader table opens a {kind!r} reader")


def test_every_stub_reader_input_kind_implements_the_input_protocol(
    tmp_path: Path,
) -> None:
    """Every kind a generated stub union offers is a real, chainable reader.

    The stub unions and the runtime kind check are driven by one xtask
    table, but the protocol implementations live in Python: a kind that
    reached the stub without a reader class defining ``__empiroar_input__``
    would type-check and then fail at construction, and an instance opened
    through the tool table could report a kind the annotated fields would
    reject. Each ``(config, field, kind)`` the stub declares is therefore
    proven on the runtime: the reader class implements the protocol, an
    instance opened through the tool table reports the kind, and the config
    accepts that instance in the annotated field and records its reference
    as provenance.
    """
    per_config = _stub_reader_input_fields()
    assert per_config, "the stub must annotate some config fields with readers"

    kinds = {kind for fields in per_config.values() for _, kind in fields}
    assert kinds == {"RoarDataset", "WgrResults", "GwasResults"}, (
        "the stub's reader kinds must be exactly the closed v1 set; a new "
        "kind joins only with its protocol implementation, the xtask table, "
        f"and this pin updated together: {sorted(kinds)}"
    )

    problems: list[str] = []
    instances: dict[str, tuple[Any, dict[str, Any]]] = {}
    for kind in sorted(kinds):
        reader_cls = getattr(empiroar.results.results, kind, None)
        if not (
            isinstance(reader_cls, type)
            and callable(getattr(reader_cls, "__empiroar_input__", None))
        ):
            problems.append(
                f"{kind}: not a reader class in empiroar.results.results "
                "implementing __empiroar_input__"
            )
            continue
        # Opened through the tool table like a real caller's reader: a roar
        # catalog for the dataset reader (identified by its metadata), an
        # existing output directory for the analysis readers.
        output_dir = tmp_path / kind
        output_dir.mkdir()
        if kind == "RoarDataset":
            _write_roar_metadata(output_dir)
        reader = open_results(_tool_bound_to_kind(kind), str(output_dir))
        reference = reader.__empiroar_input__()
        if reference["kind"] != kind:
            problems.append(
                f"{kind}: an instance opened through the tool table reports "
                f"kind {reference['kind']!r}"
            )
            continue
        instances[kind] = (reader, reference)

    for config_name in sorted(per_config):
        config_cls = getattr(empiroar.core, config_name)
        for field, kind in per_config[config_name]:
            if kind not in instances:
                continue  # already reported against the reader class above
            reader, reference = instances[kind]
            config = _config_with_reader_in_field(config_cls, field, reader)
            if getattr(config, field) != reference["path"]:
                problems.append(
                    f"{config_name}.{field}: stores "
                    f"{getattr(config, field)!r}, expected the reader's path "
                    f"{reference['path']!r}"
                )
            if config.input_provenance.get(field) != reference:
                problems.append(
                    f"{config_name}.{field}: records provenance "
                    f"{config.input_provenance.get(field)!r}, expected the "
                    f"reader's reference {reference!r}"
                )
    assert not problems, (
        "the generated stub's reader-input kinds and the runtime input "
        "protocol disagree:\n" + "\n".join(problems)
    )


def _write_roar_metadata(dataset_dir: Path) -> None:
    """Write a minimal real ``metadata.json``, as a roar-writing run would."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "total_sample_count": 2,
        "total_entity_count": 10,
        "sample_ids": ["s1", "s2"],
        "description": "open_results test dataset",
        "file_mappings": [],
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


@pytest.mark.parametrize(
    "config_cls",
    [
        ConvertConfig,
        VariantFilterConfig,
        SampleConfig,
        BurdenConfig,
        MulticomboConfig,
    ],
)
def test_open_results_binds_every_roar_tool_to_roar_dataset(
    config_cls: type, tmp_path: Path
) -> None:
    """The five roar-writing tools share the one typed reader."""
    dataset_dir = tmp_path / "dataset"
    _write_roar_metadata(dataset_dir)

    dataset = open_results(config_cls.tool(), str(dataset_dir))

    assert isinstance(dataset, RoarDataset)
    assert dataset.output_path == str(dataset_dir)
    summary = dataset.summary
    assert summary is not None
    assert summary.description == "open_results test dataset"


@pytest.mark.parametrize(
    "config_cls",
    [PcaConfig, ProjectionConfig, GrmConfig, KingConfig],
)
def test_open_results_returns_none_for_readerless_tools(config_cls: type) -> None:
    """Reader-less tools bind R=None in the stub; ``open_results`` honors it."""
    assert open_results(config_cls.tool(), "unused/output") is None


@pytest.mark.parametrize(
    ("config_cls", "reader_cls"),
    [
        (GwasConfig, GwasResults),
        (WgrConfig, WgrResults),
        (MetaConfig, MetaResults),
        (PhenoAssocConfig, PhenoAssocResults),
        (LdConfig, LdPairsResults),
        (LdPruneConfig, LdPruneResults),
        (LdClumpConfig, LdClumpResults),
        (SampleQcConfig, SampleQcResults),
        (VariantQcConfig, VariantQcResults),
    ],
)
def test_open_results_opens_each_typed_reader(
    config_cls: type, reader_cls: type, tmp_path: Path
) -> None:
    """Each reader-bearing tool opens its own reader class at the run output."""
    # A completed run's output directory exists; the readers' default engines
    # resolve their storage against it, so the test passes an existing dir.
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    reader = open_results(config_cls.tool(), str(output_dir))

    assert isinstance(reader, reader_cls)
    assert reader.output_path == str(output_dir)


def test_open_results_opens_mr_results_from_the_run_root(tmp_path: Path) -> None:
    """MR binds the run *root*: rows under ``mr_results/``, sidecar at the root.

    The stub binds ``MrResults`` (not ``MrInstrumentsResults``), and the
    prototype gate still applies through the table: constructing the reader
    warns exactly as a direct ``MrResults`` construction would.
    """
    run_root_dir = tmp_path / "mr-out"
    # A completed pairwise-MR run writes its rows table into `mr_results/`
    # under the run root; the reader's storage resolves against it, so both
    # directories exist here as they would on a real output.
    (run_root_dir / "mr_results").mkdir(parents=True)
    run_root = str(run_root_dir)

    with pytest.warns(ExperimentalWarning):
        reader = open_results(MrConfig.tool(), run_root)

    assert isinstance(reader, MrResults)
    # from_run_root semantics: the rows engine points at the mr_results table
    # directory the run wrote under the root a caller passes.
    assert reader.output_path == f"{run_root}/mr_results"


def test_open_results_rejects_non_tool_arguments() -> None:
    """A clear TypeError for garbage input, not an AttributeError on ``.name``."""
    with pytest.raises(TypeError, match="Tool"):
        open_results("gwas", "out")


def test_open_results_fails_closed_on_a_name_missing_from_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool name the table does not know raises ValueError, never guesses.

    Every generated tool has an entry, so this fires only on drift between the
    extension and the table (a new codegen tool the table missed). Simulated by
    deleting one entry, which is that drift exactly.
    """
    monkeypatch.delitem(_TOOL_READERS, "gwas")
    with pytest.raises(ValueError, match="gwas"):
        open_results(GwasConfig.tool(), "out")


def test_importing_core_does_not_import_results_at_runtime() -> None:
    """The layering guard's runtime complement: ``import empiroar.core`` alone
    must leave ``empiroar.results`` unloaded (``results -> core`` only).

    Checked in a subprocess rather than in-process: the test session has long
    since imported ``empiroar.results``, which would make an in-process
    ``sys.modules`` assertion vacuous.
    """
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import empiroar.core  # noqa: F401\n"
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
        "importing empiroar.core loaded empiroar.results "
        "(layering is results -> core): "
        f"{completed.stdout}{completed.stderr}"
    )
