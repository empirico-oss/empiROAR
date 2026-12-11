"""Pure style helpers for CLI status presentation (no Rich imports)."""

from __future__ import annotations

STATUS_STYLES: dict[str, str] = {
    "PASS": "green",
    "FAIL": "bold red",
    "SKIP": "yellow",
    "SUCCESS": "green",
    "FAILURE": "bold red",
}


def status_markup(status: str | None) -> str:
    style = STATUS_STYLES.get(status or "", "")
    text = status or ""
    if style:
        return f"[{style}]{text}[/{style}]"
    return text
