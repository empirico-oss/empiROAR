"""Print the Cargo spelling of one PEP 440 version.

Standard library only. The Docker jobs resolve a version with dunamai's PEP
440 style and pass this spelling to ``EMPIROAR_BUILD_VERSION``. It is the
same conversion ``sync-workspace-version`` applies to an explicit
``--version``, kept here so a workflow does not import that package.
"""

from __future__ import annotations

import re
import sys

_PRE = re.compile(r"^(?P<base>\d+\.\d+\.\d+)(?P<label>a|b|rc)(?P<number>\d+)$")
_LABEL = {"a": "alpha", "b": "beta", "rc": "rc"}


def pep440_to_cargo(version: str) -> str:
    """``0.3.0rc2.dev4+abc`` becomes ``0.3.0-rc.2-dev.4+abc``."""
    base, separator, local = version.partition("+")
    local_suffix = f"+{local}" if separator else ""
    release, dev_marker, distance = base.partition(".dev")
    if dev_marker and not distance.isdigit():
        raise ValueError(f"{version!r} has a non-numeric dev segment")
    dev_suffix = f"-dev.{distance}" if dev_marker else ""
    match = _PRE.match(release)
    if match is None:
        rendered = f"{release}{dev_suffix}{local_suffix}"
    else:
        label = _LABEL[match["label"]]
        rendered = f"{match['base']}-{label}.{match['number']}{dev_suffix}{local_suffix}"
    return rendered


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not argv[0]:
        print("usage: pep440_to_cargo.py VERSION", file=sys.stderr)
        return 2
    try:
        print(pep440_to_cargo(argv[0]))
    except ValueError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
