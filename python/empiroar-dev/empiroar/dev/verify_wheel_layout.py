"""Reject wheels that violate the PEP 420 namespace layout.

Every published distribution contributes exactly one regular package subtree to
the implicit ``empiroar`` namespace. Three things break consumers on install:

1. a namespace-root ``__init__.py`` (``empiroar/__init__.py`` or
   ``empiroar/integrations/__init__.py``) turns ``empiroar`` into a regular
   package and shadows every other portion;
2. a missing PEP 561 ``py.typed`` marker silently drops type information for the
   regular packages a wheel owns;
3. a file placed under a subtree the wheel does not own either shadows another
   distribution's package (foreign root) or smuggles in a subtree no
   distribution owns (unknown root).

Regression context: this logic previously existed twice -- once as a pure helper
in ``python/empiroar/tests/test_pep420_layout.py`` and once as an inline
``python - <<'PY'`` heredoc in ``.github/actions/python-ci/action.yml``. Adding
the ``empiroar.utils`` subpackage updated the test copy only, so CI's wheel gate
failed with "ships unknown subtree empiroar/utils/..." for a subtree that is in
fact legitimately owned by the ``empiroar`` distribution. The ownership map now
lives here, is imported by the test, and is executed by CI through the
``verify-wheel-layout`` console script, so there is exactly one place to update
when a distribution gains or loses a regular package.

``python/empiroar/tests/test_pep420_layout.py`` additionally asserts that
:data:`WHEEL_OWNERSHIP` still matches the regular packages actually present on
disk, so a new subpackage fails a fast unit test rather than the wheel gate.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

NAMESPACE_PREFIX = "empiroar/"

# The namespace-portion root and the ``integrations`` aggregation dir carry no
# ``__init__.py`` and are owned by no single distribution. A wheel shipping
# either of these is invariant 1; any *other* file member sitting directly in
# one of these dirs is an unowned member (reported separately) because it lands
# outside every distribution's regular package.
NAMESPACE_INITS: frozenset[str] = frozenset(
    {"empiroar/__init__.py", "empiroar/integrations/__init__.py"}
)
NAMESPACE_DIRS: frozenset[str] = frozenset({"empiroar", "empiroar/integrations"})


@dataclass(frozen=True)
class WheelOwnership:
    """What a single distribution is allowed to ship under ``empiroar/``.

    ``owned_roots`` are regular package roots: directories carrying an
    ``__init__.py``. Owning a root means the wheel ships that whole subtree, so
    nested packages beneath it (e.g. ``empiroar/results/records`` under
    ``empiroar/results``) need no separate entry. ``expected_py_typed`` is the set
    of PEP 561 markers the wheel must carry -- one per owned root.
    """

    owned_roots: frozenset[str]
    expected_py_typed: frozenset[str]

    @classmethod
    def of(cls, *owned_roots: str) -> WheelOwnership:
        """Own ``owned_roots``, requiring a ``py.typed`` marker in each."""
        roots = frozenset(owned_roots)
        return cls(
            owned_roots=roots,
            expected_py_typed=frozenset(f"{root}/py.typed" for root in roots),
        )

    def owns(self, member: str) -> bool:
        """Whether ``member`` is at or beneath one of the owned roots."""
        return any(
            member == root or member.startswith(root + "/") for root in self.owned_roots
        )


# Wheel filename prefix -> the subtree that distribution owns. Keyed by the
# normalised (PEP 503/427) distribution name as it appears in a wheel filename,
# hence underscores. ``empiroar-dev`` and ``empiroar-e2e`` are absent on
# purpose: they are never built into wheels by `just py-dev-wheel` and never
# published.
WHEEL_OWNERSHIP: dict[str, WheelOwnership] = {
    "empiroar-": WheelOwnership.of(
        "empiroar/core",
        "empiroar/experimental",
        "empiroar/results",
        "empiroar/utils",
    ),
    "empiroar_viz-": WheelOwnership.of("empiroar/integrations/viz"),
    "empiroar_simulation-": WheelOwnership.of("empiroar/simulation"),
    "empiroar_testkit-": WheelOwnership.of("empiroar/testkit"),
    "empiroar_workflows-": WheelOwnership.of("empiroar/workflows"),
}

ALL_OWNED_ROOTS: frozenset[str] = frozenset(
    root for ownership in WHEEL_OWNERSHIP.values() for root in ownership.owned_roots
)


def wheel_prefix(wheel_name: str) -> str:
    """Return the :data:`WHEEL_OWNERSHIP` key for ``wheel_name``, or ``""``."""
    for prefix in WHEEL_OWNERSHIP:
        if wheel_name.startswith(prefix):
            return prefix
    return ""


def _member_root(member: str) -> str:
    """The root segment identifying which distribution should own ``member``.

    ``integrations`` is an aggregation dir owned by no single distribution, so a
    member below it is attributed to ``empiroar/integrations/<sub>``; everything
    else is attributed to ``empiroar/<top>``.
    """
    parts = member.split("/")
    if len(parts) >= 3 and parts[1] == "integrations":
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def inspect_wheel_members(wheel_name: str, members: Iterable[str]) -> list[str]:
    """Return one offender line per layout violation in ``members``.

    Pure (no I/O) so real-wheel checks and synthetic-member-list tests share one
    implementation. Returns an empty list when the wheel is well formed.
    """
    prefix = wheel_prefix(wheel_name)
    if not prefix:
        return [f"{wheel_name}: unknown wheel prefix (not in ownership map)"]
    ownership = WHEEL_OWNERSHIP[prefix]
    member_set = set(members)
    offenders: list[str] = []

    # 1. no namespace-root __init__.py
    for name in sorted(NAMESPACE_INITS & member_set):
        offenders.append(f"{wheel_name}: ships forbidden {name}")

    # 2. expected py.typed markers present
    actual_typed = {name for name in member_set if name.endswith("py.typed")}
    for name in sorted(ownership.expected_py_typed - actual_typed):
        offenders.append(f"{wheel_name}: missing expected {name}")

    # 3. every empiroar/ file member is at or beneath an owned root
    for name in sorted(member_set):
        if not name.startswith(NAMESPACE_PREFIX):
            continue
        if name in NAMESPACE_INITS:
            continue  # already reported under invariant 1
        root = _member_root(name)
        if root in NAMESPACE_DIRS:
            offenders.append(
                f"{wheel_name}: file member under namespace dir {root}/ "
                f"(no distribution owns it): {name}"
            )
        elif ownership.owns(name):
            continue
        elif root in ALL_OWNED_ROOTS:
            offenders.append(
                f"{wheel_name}: ships foreign subtree {name} "
                f"(root {root} owned by another distribution)"
            )
        else:
            offenders.append(
                f"{wheel_name}: ships unknown subtree {name} "
                f"(root {root} not in any distribution's ownership)"
            )
    return offenders


def inspect_wheels(
    paths: Iterable[Path], *, require_all_distributions: bool = True
) -> list[str]:
    """Inspect each wheel on disk, returning every offender line found.

    ``require_all_distributions`` additionally reports any distribution in
    :data:`WHEEL_OWNERSHIP` that has no wheel among ``paths`` -- the CI gate
    wants that (a silently unbuilt wheel is a broken release), whereas ad-hoc
    inspection of a single wheel does not.
    """
    offenders: list[str] = []
    seen_prefixes: set[str] = set()
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
        prefix = wheel_prefix(path.name)
        if prefix:
            seen_prefixes.add(prefix)
        offenders.extend(inspect_wheel_members(path.name, members))
    if require_all_distributions:
        for prefix in sorted(set(WHEEL_OWNERSHIP) - seen_prefixes):
            offenders.append(f"missing wheel for prefix {prefix!r}")
    return offenders


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify wheels honour the PEP 420 namespace layout: no "
            "namespace-root __init__.py, py.typed markers present, and no "
            "foreign or unknown subtree under empiroar/."
        ),
    )
    parser.add_argument(
        "wheels",
        type=Path,
        nargs="+",
        help="Wheel files to inspect (e.g. dist/empiroar/*.whl).",
    )
    parser.add_argument(
        "--allow-missing-distributions",
        action="store_true",
        help=(
            "Do not require a wheel for every distribution in the ownership "
            "map (for inspecting a single wheel)."
        ),
    )
    args = parser.parse_args()

    # An unexpanded shell glob (no wheels built) arrives as a literal path; say
    # so instead of raising FileNotFoundError out of zipfile.
    missing = [path for path in args.wheels if not path.is_file()]
    if missing:
        for path in missing:
            print(f"error: no such wheel: {path}", file=sys.stderr)
        print(
            "error: nothing to inspect — run `just py-dev-wheel` to build wheels",
            file=sys.stderr,
        )
        return 1

    offenders = inspect_wheels(
        args.wheels,
        require_all_distributions=not args.allow_missing_distributions,
    )
    if offenders:
        print("wheel inspection failed:", file=sys.stderr)
        for line in offenders:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(
        f"verified {len(args.wheels)} wheel(s): py.typed markers present, "
        "no namespace __init__.py, no foreign or unknown subtrees"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
