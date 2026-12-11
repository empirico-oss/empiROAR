"""Typed field accessors for the JSON the extension returns.

``json.loads`` returns ``Any``, so every field read from it is unchecked unless
something narrows it. These helpers do the narrowing once, per JSON type, and
raise :class:`SimulationResultError` naming the dotted path of the offending
field -- ``ingest.chroms[0].rows_written`` rather than ``KeyError: 'rows_written'``.
That path is what makes a version skew between this package and the extension
diagnosable, and it is why the result dataclasses parse through here instead of
through ``dataclasses`` field introspection: reflection would report the failure
against a type name, not against a location in the document.

Numbers are accepted leniently in one direction only: an integer where a float
is expected is fine (JSON has no float/int distinction and serde prints ``0.0``
as ``0.0`` but ``seconds`` of exactly zero could arrive either way), while a
float where an integer is expected is rejected, because silently truncating a
row count is worse than failing.
"""

from __future__ import annotations

from typing import Mapping, Sequence, TypeVar

from empiroar.simulation.errors import SimulationResultError

T = TypeVar("T")

JsonObject = Mapping[str, object]


def _fail(path: str, expected: str, value: object) -> SimulationResultError:
    return SimulationResultError(
        f"result field {path!r} should be {expected}, got {type(value).__name__} "
        f"({value!r})"
    )


def as_object(value: object, path: str) -> JsonObject:
    if not isinstance(value, dict):
        raise _fail(path, "a JSON object", value)
    # `json.loads` only ever produces `str` keys for an object, so the cast is
    # a statement about JSON rather than an unchecked assumption about `value`.
    return {str(key): item for key, item in value.items()}


def _member(raw: JsonObject, key: str, path: str) -> object:
    if key not in raw:
        raise SimulationResultError(
            f"result is missing field {_join(path, key)!r}; the extension is "
            f"probably built from a different commit than this package"
        )
    return raw[key]


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def obj(raw: JsonObject, key: str, path: str = "") -> JsonObject:
    return as_object(_member(raw, key, path), _join(path, key))


def opt_obj(raw: JsonObject, key: str, path: str = "") -> JsonObject | None:
    value = _member(raw, key, path)
    if value is None:
        return None
    return as_object(value, _join(path, key))


def string(raw: JsonObject, key: str, path: str = "") -> str:
    value = _member(raw, key, path)
    if not isinstance(value, str):
        raise _fail(_join(path, key), "a string", value)
    return value


def opt_string(raw: JsonObject, key: str, path: str = "") -> str | None:
    value = _member(raw, key, path)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail(_join(path, key), "a string or null", value)
    return value


def integer(raw: JsonObject, key: str, path: str = "") -> int:
    value = _member(raw, key, path)
    # `bool` is a subclass of `int`; a boolean where a count belongs is a
    # mismatch, not a zero or a one.
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(_join(path, key), "an integer", value)
    return value


def opt_integer(raw: JsonObject, key: str, path: str = "") -> int | None:
    value = _member(raw, key, path)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(_join(path, key), "an integer or null", value)
    return value


def number(raw: JsonObject, key: str, path: str = "") -> float:
    value = _member(raw, key, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(_join(path, key), "a number", value)
    return float(value)


def boolean(raw: JsonObject, key: str, path: str = "") -> bool:
    value = _member(raw, key, path)
    if not isinstance(value, bool):
        raise _fail(_join(path, key), "a boolean", value)
    return value


def array(raw: JsonObject, key: str, path: str = "") -> Sequence[object]:
    value = _member(raw, key, path)
    if not isinstance(value, list):
        raise _fail(_join(path, key), "an array", value)
    return value


def counts(raw: JsonObject, key: str, path: str = "") -> dict[str, int]:
    """A JSON object of name to count, as serde writes a ``HashMap<Enum, usize>``.

    The keys are Rust enum variant names (``Aligned``, ``Swapped``) and are left
    as strings on purpose: they belong to ``empiroar-convert``'s alignment
    vocabulary, and mirroring that vocabulary as a Python enum here would put a
    second definition of it in a package that only reports what it was told.
    """
    where = _join(path, key)
    out: dict[str, int] = {}
    for name, value in as_object(_member(raw, key, path), where).items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise _fail(f"{where}.{name}", "an integer", value)
        out[name] = value
    return out


def objects(raw: JsonObject, key: str, path: str = "") -> list[tuple[JsonObject, str]]:
    """Each element of a JSON array of objects, paired with its dotted path."""
    where = _join(path, key)
    return [
        (as_object(item, f"{where}[{index}]"), f"{where}[{index}]")
        for index, item in enumerate(array(raw, key, path))
    ]
