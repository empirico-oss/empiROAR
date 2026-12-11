"""Shared utility helpers for the workflows package."""

from __future__ import annotations

from urllib.parse import unquote

_CASE_INSENSITIVE_SAFE = frozenset("0123456789abcdefghijklmnopqrstuvwxyz-_.~")


def encode_step_key(step_key: str) -> str:
    """Encode one step key into its deterministic, path-safe filename stem.

    Every character outside a small case-free safe alphabet (lowercase
    alphanumerics plus ``-_.~``) is percent-encoded as its UTF-8 bytes —
    uppercase letters included — so the encoding is injective even under
    case folding: two step keys that differ only in case name distinct
    files on case-insensitive filesystems. An encoded stem never contains a
    path separator; the stem (without the ``.json`` suffix) is how a step
    document is addressed under ``steps/``.
    """
    if not isinstance(step_key, str) or not step_key:
        raise ValueError("step_key must be a non-empty string")
    stem: list[str] = []
    for character in step_key:
        if character in _CASE_INSENSITIVE_SAFE:
            stem.append(character)
        else:
            for byte in character.encode("utf-8"):
                stem.append(f"%{byte:02X}")
    return "".join(stem)


def decode_step_key(stem: str) -> str:
    """Decode one step filename stem back to its step key.

    Only canonical stems (ones :func:`encode_step_key` would have produced)
    are accepted; arbitrary or raw names are rejected rather than trusted as
    planned step identities.
    """
    if "/" in stem or "\\" in stem or not stem:
        raise ValueError(f"invalid step filename stem {stem!r}")
    decoded = unquote(stem)
    if encode_step_key(decoded) != stem:
        raise ValueError(f"non-canonical step filename stem {stem!r}")
    return decoded
