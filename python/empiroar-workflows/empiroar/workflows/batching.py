"""Deterministic configuration batching helpers for generated tool configs.

``batching`` turns one complete generated tool configuration into immutable,
keyed batches. The generic :class:`ConfigBatcher` owns the deterministic
algorithm: consecutive chunking of each axis plus the Cartesian product over
the axes in declaration order, reconstructed complete configs through the
generated ``to_dict()``/constructor round trip, and bounded path-safe step
keys formatted by the tool-aware subclass. Subclasses declare valid axes and
key formatting; callers cannot configure arbitrary field names on the base
class, and no workflow-side flag formatter exists — every derived command is
rendered later through the generated ``to_cli_tokens()`` of the derived
config.

:class:`Steps` is the immutable value both execution paths converge on: one
ordered sequence of configs paired one-to-one with validated run-unique
step keys, plus an owned JSON-compatible provenance mapping. Raw
caller-supplied configs enter through :meth:`Steps.from_raw`, which
assigns positional index keys ``{tool}-{index:05d}`` — repeated or equal
config values are legal raw input, so a key encodes position, never config
content, and keys are never derived from a reversible config
serialization — while a batching facade (the GWAS facade) constructs
``Steps`` directly so its own human-readable batcher keys survive. An
empty ``Steps`` is a legal value: the coordinator preflight — the same
boundary that normalizes a bare config to a one-element sequence — is
where empty input is rejected, so ``Steps`` itself never guesses whether a
single value is one config or a sequence of fields.

The module is tool-agnostic: it imports nothing tool-specific. The GWAS
batching facade (``GwasBatching.split`` in ``tools/gwas.py``) is the
batching surface built on it: the facade's per-tool Pydantic batching
options model splits through :meth:`ConfigBatcher.split` and returns a
:class:`Steps` carrying the batcher's own keys and the
``{"strategy": ..., "options": model_dump(mode="json")}`` provenance
record. A facade with no axes to split is not a batching facade at all:
its caller hands the bare config straight to the tool handle, which
normalizes it to one raw index-keyed step.

Emitted configs are verified on their own produced output, not on the
source chunk declarations: each derived config's ``_axis_members()``
read-back must correspond exactly — member for member, in order — to that
batch's declared source members, and the union over all batches must cover
the requested Cartesian product exactly once.

Step keys are bounded and path-safe. Tools are held to safe ASCII identifier
syntax, and caller-controlled scientific member values embedded in keys
are percent-encoded when they contain separators, traversal, whitespace,
control characters, or non-ASCII text; overlong values are rejected rather
than truncated. Scientific values passed into derived configs are never
rewritten — encoding applies only to the key rendering.

Module layer: this module sits alongside ``execution``/``state``; it imports
only shared ``model`` values, never a sibling from a higher layer and never
a generated tool config.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, cast, overload

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import JSONValue, freeze_json, is_json

# Bounds for step-key components. Tool names are logical identifiers chosen
# by the coordinator, not scientific data, so they are held to a strict safe
# ASCII syntax; member tokens rendered into keys are percent-encoded and
# capped so no caller-controlled value can explode a key.
_MAX_TOOL_LENGTH = 64
_MAX_MEMBER_TOKEN_LENGTH = 32
_MAX_STEP_KEY_LENGTH = 256
_TOOL_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SAFE_MEMBER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class DictRoundTripConfig(Protocol):
    """Structural contract for generated configs batching can reconstruct.

    ``to_dict()`` plus the constructor must be a complete round trip for the
    generated classes; typing the algorithm against this protocol instead of
    the concrete class keeps the generic batcher tool-agnostic.
    """

    def to_dict(self) -> Mapping[str, Any]: ...


ConfigT = TypeVar("ConfigT", bound=DictRoundTripConfig)


@dataclass(frozen=True, slots=True)
class BatchAxis:
    """One batching axis: a config field, its ordered members, and chunk size."""

    field: str
    values: Sequence[object]
    batch_size: int


@dataclass(frozen=True, slots=True)
class ConfigBatch(Generic[ConfigT]):
    """One immutable derived config identified by a run-unique step key."""

    step_key: str
    config: ConfigT


def _require_tool(tool: object) -> str:
    """Validate the logical tool name used as a step-key prefix.

    Coordinator-chosen identifiers held to a strict bounded safe-ASCII syntax
    (alphanumeric first, then ``[A-Za-z0-9._-]``) so every key stays
    path-safe.
    """
    if not isinstance(tool, str) or not tool.strip():
        raise InvalidConfigurationError("tool must be a non-empty string for batching")
    if len(tool) > _MAX_TOOL_LENGTH or _TOOL_NAME_PATTERN.fullmatch(tool) is None:
        raise InvalidConfigurationError(
            "tool names must be bounded ASCII identifiers matching "
            "[A-Za-z0-9][A-Za-z0-9._-]*; separators, traversal, whitespace, "
            "and Unicode are rejected"
        )
    return tool


def _validate_step_key(step_key: object) -> str:
    """Validate one rendered step key: non-empty, bounded, path-safe."""
    if not isinstance(step_key, str) or not step_key.strip():
        raise InvalidConfigurationError(
            f"step keys must be non-empty strings; got {step_key!r}"
        )
    if len(step_key) > _MAX_STEP_KEY_LENGTH:
        raise InvalidConfigurationError(
            f"step key is {len(step_key)} characters long, exceeding the "
            f"{_MAX_STEP_KEY_LENGTH}-character bound"
        )
    if step_key in (".", ".."):
        raise InvalidConfigurationError("step keys may not be dot traversal components")
    for character in step_key:
        codepoint = ord(character)
        if codepoint < 0x21 or codepoint > 0x7E or character in ("/", "\\"):
            raise InvalidConfigurationError(
                "step keys must be path-safe: printable ASCII without "
                f"separators or whitespace; got {step_key!r}"
            )
    return step_key


def _percent_encode_token(value: str) -> str:
    """Percent-encode every non-``[A-Za-z0-9_-]`` character, UTF-8-wise.

    Encodes more than :func:`urllib.parse.quote`'s fixed unreserved set,
    which fully neutralizes dot traversal like ``..`` in key tokens.
    """
    rendered: list[str] = []
    for character in value:
        if character.isascii() and (character.isalnum() or character in ("-", "_")):
            rendered.append(character)
        else:
            for byte in character.encode("utf-8"):
                rendered.append(f"%{byte:02X}")
    return "".join(rendered)


def _encode_member_token(value: object) -> str:
    """One deterministic, path-safe, bounded token for a member value in a key.

    Safe names render verbatim so ordinary keys stay readable; anything else
    is percent-encoded so caller-controlled values can never introduce
    separators or traversal. Values are never rewritten (encoding applies
    only to the key), and overlong encodings are rejected rather than
    truncated.
    """
    if not isinstance(value, str) or not value:
        raise InvalidConfigurationError(
            "chromosome values embedded in step keys must be non-empty strings"
        )
    if _SAFE_MEMBER_PATTERN.fullmatch(value):
        rendered = value
    else:
        rendered = _percent_encode_token(value)
    if len(rendered) > _MAX_MEMBER_TOKEN_LENGTH:
        raise InvalidConfigurationError(
            "overlong chromosome value for step keys: "
            f"{len(rendered)} encoded characters exceeds "
            f"{_MAX_MEMBER_TOKEN_LENGTH}"
        )
    return rendered


def _owned_values(field: str, values: object, kind: str) -> tuple[Any, ...]:
    """Tuple-ize one caller-provided ordered container, or reject it.

    A string or bytes value is itself a character/byte sequence, so it is
    rejected by name rather than exploded into per-character steps;
    anything that is not a ``Sequence`` is rejected with its type name.
    This is the guard that keeps :class:`Steps` from ever misreading a
    bare config as a sequence of its fields: a bare config is normalized
    to a one-element sequence at the coordinator boundary, never here.

    Args:
        field: Parameter name used in the rejection messages.
        values: The candidate ordered container.
        kind: Human description of the expected elements.
    """
    if isinstance(values, (str, bytes)):
        raise InvalidConfigurationError(
            f"steps {field} must be an ordered sequence of {kind}, not a "
            "string or bytes value"
        )
    if not isinstance(values, Sequence):
        raise InvalidConfigurationError(
            f"steps {field} must be an ordered sequence of {kind}; got "
            f"{type(values).__name__}"
        )
    return tuple(values)


class Steps(Sequence[ConfigT]):
    """One tool run's immutable ordered configs, step keys, and provenance.

    A :class:`Steps` value is what the coordinator executes and what a
    batching facade produces: an ordered pairing of tool configs with
    validated run-unique step keys, plus the JSON-compatible provenance
    mapping recording how the steps were derived (``{}`` for raw
    caller-supplied configs). Iteration and indexing expose the configs
    themselves — ``len(steps)`` is the step count and ``steps[i]`` is one
    config — while :attr:`step_keys` exposes the parallel ordered keys.

    Construction is the whole validation surface: every key passes
    :func:`_validate_step_key` (non-empty, at most 256 characters,
    printable path-safe ASCII), keys are unique and exactly as many as the
    configs, and ``provenance`` must be a string-keyed JSON-compatible
    mapping — the same rule the persisted plan applies — so no
    :class:`Steps` can exist in a form the coordinator would have to repair.
    Keys are never derived from a reversible config serialization: equal
    configs are legal raw input, so the raw path assigns positional index
    keys through :meth:`from_raw` and a facade supplies the batcher's own
    keys through the validating constructor.

    The value owns its containers: configs and keys are tuple-ized and the
    provenance mapping is deep-frozen into read-only form, so no later
    mutation of a source list or mapping can reach a constructed value.
    The configs themselves are shared by reference — the generated configs
    are treated as immutable value objects, exactly as :class:`ConfigBatch`
    treats them. Defining ``__eq__`` makes the value unhashable.

    An empty :class:`Steps` is deliberately constructible: empty input is
    rejected by the coordinator preflight — the same boundary that normalizes
    a bare config to a one-element sequence — and independently by plan
    validation, so :class:`Steps` itself never guesses whether a single
    value is one config or a sequence of its fields.

    Usage:
        >>> from empiroar.workflows.batching import Steps
        >>> steps = Steps.from_raw(tool="gwas", configs=(config_a, config_b))
        >>> steps.step_keys
        ('gwas-00000', 'gwas-00001')
        >>> len(steps), steps[0] is config_a
        (2, True)
    """

    __slots__ = ("_configs", "_step_keys", "_provenance")

    def __init__(
        self,
        *,
        configs: Sequence[ConfigT],
        step_keys: Sequence[str],
        provenance: Mapping[str, JSONValue],
    ) -> None:
        """Validate and own one ordered configs/keys/provenance collection.

        See the class docstring for the full contract. The facade
        construction path: a batching facade passes its verified batcher
        configs and keys here so the batcher's human-readable keys survive
        verbatim, alongside the facade's own provenance record.

        Args:
            configs: The ordered configs, one per step.
            step_keys: The ordered run-unique step keys, one per config;
                each is validated through the same bounds as every other
                step key in the module.
            provenance: The JSON-compatible mapping recording how the steps
                were derived; ``{}`` for raw caller-supplied configs.

        Raises:
            InvalidConfigurationError: If ``configs`` or ``step_keys`` is
                not an ordered sequence (a bare config or a string is
                rejected rather than iterated), their lengths differ, a
                key is not a non-empty bounded path-safe string, a key
                repeats, or ``provenance`` is not a JSON-compatible
                string-keyed mapping.
        """
        owned_configs = cast(
            tuple[ConfigT, ...],
            _owned_values("configs", configs, "tool configs"),
        )
        owned_keys = cast(
            tuple[str, ...], _owned_values("step_keys", step_keys, "step keys")
        )
        if len(owned_keys) != len(owned_configs):
            raise InvalidConfigurationError(
                "steps must pair every config with exactly one step key; "
                f"got {len(owned_configs)} configs and {len(owned_keys)} "
                "step keys"
            )
        seen_keys: set[str] = set()
        for step_key in owned_keys:
            validated = _validate_step_key(step_key)
            if validated in seen_keys:
                raise InvalidConfigurationError(
                    f"duplicate step key {validated!r} is not allowed"
                )
            seen_keys.add(validated)
        if not isinstance(provenance, Mapping):
            raise InvalidConfigurationError(
                "steps provenance must be a JSON-compatible mapping with string keys"
            )
        if not is_json(provenance):
            raise InvalidConfigurationError(
                "steps provenance must be JSON-compatible data: string "
                "keys, finite numbers, and only nested objects, arrays, "
                "and scalars"
            )
        self._configs = owned_configs
        self._step_keys = owned_keys
        # Owned, read-only copy: freeze_json deep-copies the caller's
        # mapping, so later mutation of the source cannot reach this
        # value, and this value cannot reach the caller's containers.
        self._provenance = cast(Mapping[str, JSONValue], freeze_json(provenance))

    @classmethod
    def from_raw(cls, *, tool: str, configs: Sequence[ConfigT]) -> Steps[ConfigT]:
        """Build one :class:`Steps` from raw caller-supplied configs.

        Every config becomes one step under the positional index key
        ``{tool}-{index:05d}``, with empty provenance (``{}``, the raw
        input record). Repeated or equal config values are legal raw
        input, so keys encode only the position — never config content.
        The coordinator normalizes a bare config or a config list into this
        factory; calling it directly with a bare config is rejected
        because this factory must not guess whether a value is one config
        or a sequence of its fields.

        Args:
            tool: Logical tool name validated through the same bounded
                safe-ASCII rule as every other step-key prefix.
            configs: The ordered raw configs; may be empty, because the
                coordinator preflight owns empty-input rejection.

        Returns:
            The frozen step collection with index keys and ``{}``
            provenance.

        Raises:
            InvalidConfigurationError: If ``tool`` is not a bounded
                safe-ASCII identifier, or ``configs`` is not an ordered
                sequence of tool configs (a bare config or a string is
                rejected rather than iterated).
        """
        _require_tool(tool)
        owned = cast(
            tuple[ConfigT, ...], _owned_values("configs", configs, "tool configs")
        )
        return cls(
            configs=owned,
            step_keys=tuple(f"{tool}-{index:05d}" for index in range(len(owned))),
            provenance={},
        )

    @property
    def configs(self) -> tuple[ConfigT, ...]:
        """The owned ordered configs, one per step."""
        return self._configs

    @property
    def step_keys(self) -> tuple[str, ...]:
        """The owned ordered step keys, parallel to :attr:`configs`."""
        return self._step_keys

    @property
    def provenance(self) -> Mapping[str, JSONValue]:
        """The owned, deeply read-only provenance mapping."""
        return self._provenance

    @overload
    def __getitem__(self, index: int) -> ConfigT: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ConfigT, ...]: ...

    def __getitem__(self, index: int | slice) -> ConfigT | tuple[ConfigT, ...]:
        """Return one config by position; a slice returns a plain tuple.

        Slicing deliberately yields the configs alone, never a derived
        :class:`Steps`: a sub-range is not a planned run and must not
        inherit this value's keys or provenance.
        """
        return self._configs[index]

    def __len__(self) -> int:
        """Return the step count."""
        return len(self._configs)

    def __eq__(self, other: object) -> bool:
        """Compare configs, keys, and provenance; only a ``Steps`` equals one.

        Defining equality makes the value unhashable: the configs need not
        be hashable, so no stable hash exists over the compared contents.
        """
        if not isinstance(other, Steps):
            return NotImplemented
        return (
            self._configs == other._configs
            and self._step_keys == other._step_keys
            and self._provenance == other._provenance
        )

    def __repr__(self) -> str:
        """Render a bounded identity: counts, key span, and provenance.

        The configs are not rendered — a run may carry thousands — so the
        representation stays informative without dumping every config.
        """
        keys = self._step_keys
        span = f"{keys[0]!r}..{keys[-1]!r}" if keys else "empty"
        return (
            f"Steps(configs={len(self._configs)}, step_keys={span}, "
            f"provenance={self._provenance!r})"
        )


def _validate_axis(axis: BatchAxis) -> tuple[object, ...]:
    """Validate one declared axis and return its owned ordered member tuple."""
    if not isinstance(axis.field, str) or not axis.field:
        raise InvalidConfigurationError("axis field names must be non-empty strings")
    if isinstance(axis.batch_size, bool) or not isinstance(axis.batch_size, int):
        raise InvalidConfigurationError(
            f"batch size for axis {axis.field!r} must be a positive integer"
        )
    if axis.batch_size <= 0:
        raise InvalidConfigurationError(
            f"batch size for axis {axis.field!r} must be a positive integer"
        )
    values = tuple(axis.values)
    if not values:
        raise InvalidConfigurationError(f"axis {axis.field!r} selects no values")
    try:
        distinct = set(values)
    except TypeError as error:
        raise InvalidConfigurationError(
            f"axis {axis.field!r} members must be hashable"
        ) from error
    if len(distinct) != len(values):
        raise InvalidConfigurationError(
            f"axis {axis.field!r} declares duplicate members"
        )
    return values


class ConfigBatcher(Generic[ConfigT]):
    """Generic deterministic Cartesian config splitter with tool-aware hooks.

    Subclasses implement :meth:`axes` (the ordered axis declarations),
    :meth:`step_key` (bounded path-safe key formatting), and optionally the
    ``_axis_patch``/``_axis_members`` round-trip hooks for mapping-valued
    axes. :meth:`split` owns the complete validation and expansion
    algorithm. The class is an internal algorithm host for batching
    facades and does not carry persisted settings.
    """

    def axes(self, config: ConfigT) -> Sequence[BatchAxis]:
        """Declare the ordered batching axes selected by ``config``.

        Tool subclasses keep the scientifically valid axis names here, so the
        generic algorithm never accepts an arbitrary caller-provided field.

        Args:
            config: The complete base config the batcher is about to split.
        """
        raise NotImplementedError(
            "ConfigBatcher subclasses must declare their batching axes"
        )

    def step_key(
        self,
        *,
        tool: str,
        chunks: Mapping[str, Sequence[object]],
        indexes: Mapping[str, range],
    ) -> str:
        """Format one bounded, path-safe, run-unique step key.

        Args:
            tool: Validated logical tool name prefixing the key.
            chunks: Maps each axis field to this batch's chunk members.
            indexes: Maps each axis field to its zero-based inclusive range
                into the source collection.
        """
        raise NotImplementedError(
            "ConfigBatcher subclasses must format bounded step keys"
        )

    def _axis_patch(
        self, axis: BatchAxis, members: Sequence[object]
    ) -> list[object] | Mapping[str, object]:
        """Convert one consecutive chunk into a value for its config field.

        The default returns the members as an ordered list; batchers with
        mapping-valued axes override this to rebuild the mapping.
        """
        return list(members)

    def _axis_members(self, config: ConfigT, axis: BatchAxis) -> tuple[object, ...]:
        """Recover one axis's owned members from an emitted config for verification.

        The inverse of :meth:`_axis_patch`: mapping-valued axes recover
        sorted ``(key, value)`` pairs in canonical stable-key order; sequence
        axes recover members verbatim. Subclasses whose patch changes the
        member unit type must override this to invert their patch.
        """
        value = config.to_dict()[axis.field]
        if isinstance(value, Mapping):
            return tuple(sorted(value.items()))
        return tuple(value)

    def split(self, *, tool: str, config: ConfigT) -> tuple[ConfigBatch[ConfigT], ...]:
        """Deterministically split one config into immutable keyed batches.

        Validates axis declarations and batch sizes, chunks each axis
        consecutively, expands the declared-order Cartesian product,
        reconstructs every derived config through the generated
        ``to_dict()``/constructor round trip (patching only declared axis
        fields), requests a bounded path-safe step key, rejects
        empty/duplicate keys, and verifies — by reading members back out of
        every emitted config — that each config's members correspond exactly
        (including order) to its batch's declared source members, and that
        the batches cover the requested member product exactly once.

        Args:
            tool: Logical tool name validated before batching and prefixed
                to every emitted step key.
            config: The complete base config to split; only declared axis
                fields are patched into derived batches.
        """
        _require_tool(tool)
        axes = tuple(self.axes(config))
        if not axes:
            raise InvalidConfigurationError(
                "ConfigBatcher.split requires at least one axis; hand the "
                "unchanged config directly to the handle for one raw step"
            )
        fields: list[str] = []
        per_axis: list[list[tuple[range, tuple[object, ...]]]] = []
        for axis in axes:
            if axis.field in fields:
                raise InvalidConfigurationError(
                    f"duplicate axis field {axis.field!r} is not allowed"
                )
            fields.append(axis.field)
            values = _validate_axis(axis)
            chunk_specs: list[tuple[range, tuple[object, ...]]] = []
            for start in range(0, len(values), axis.batch_size):
                chunk = values[start : start + axis.batch_size]
                chunk_specs.append((range(start, start + len(chunk)), chunk))
            per_axis.append(chunk_specs)

        base = dict(config.to_dict())
        batches: list[ConfigBatch[ConfigT]] = []
        seen_keys: set[str] = set()
        assigned: list[tuple[object, ...]] = []
        for combination in itertools.product(*per_axis):
            patch: dict[str, object] = {}
            chunks: dict[str, Sequence[object]] = {}
            indexes: dict[str, range] = {}
            for axis, (index_range, members) in zip(axes, combination, strict=True):
                patch[axis.field] = self._axis_patch(axis, members)
                chunks[axis.field] = members
                indexes[axis.field] = index_range
            # Complete reconstruction through the generated round trip; only
            # declared axis fields are patched, and the constructor keeps the
            # source's module-provided validation.
            derived = type(config)(**{**base, **patch})
            # Member-level verification is read back out of every emitted
            # config through the tool-aware hook and must correspond exactly
            # — member for member, in order — to this batch's declared
            # source members. This is per-batch correspondence, not global
            # coverage: a patch that swaps chunks between batches or
            # reverses members inside a chunk leaves the aggregate product
            # complete and disjoint, yet every such config is wrong.
            member_lists: list[tuple[object, ...]] = []
            for axis, (_, members) in zip(axes, combination, strict=True):
                read_back = tuple(self._axis_members(derived, axis))
                if read_back != members:
                    raise InvalidConfigurationError(
                        f"axis {axis.field!r} members read back from the emitted "
                        "config do not correspond to the batch's declared "
                        f"members (declared {members!r}, read back {read_back!r})"
                    )
                member_lists.append(read_back)
            step_key = _validate_step_key(
                self.step_key(tool=tool, chunks=chunks, indexes=indexes)
            )
            if step_key in seen_keys:
                raise InvalidConfigurationError(
                    f"duplicate step key {step_key!r} is not allowed"
                )
            seen_keys.add(step_key)
            batches.append(ConfigBatch(step_key=step_key, config=derived))
            assigned.extend(itertools.product(*member_lists))

        # Global complete/disjoint Cartesian coverage is asserted on top of
        # the per-batch correspondence above: the read-back product across
        # all emitted configs must cover the requested member product exactly
        # once.
        try:
            expected = set(itertools.product(*(tuple(axis.values) for axis in axes)))
            assigned_set = set(assigned)
        except TypeError as error:
            raise InvalidConfigurationError(
                "axis members read back from derived configs must be hashable"
            ) from error
        if len(assigned) != len(assigned_set) or assigned_set != expected:
            raise InvalidConfigurationError(
                "derived batches do not cover the requested Cartesian product "
                "exactly once"
            )
        return tuple(batches)
