"""Guardrails for empiroar.dev.verify_wheel_layout (PEP 420 wheel layout gate).

These exercise the pure member-list inspection over synthetic wheels, so no
wheel build is required. ``python/empiroar/tests/test_pep420_layout.py`` applies
the same helper to the wheels actually built by ``just py-dev-wheel`` and checks
that the ownership map still matches the packages on disk.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from empiroar.dev.verify_wheel_layout import (
    WHEEL_OWNERSHIP,
    WheelOwnership,
    inspect_wheel_members,
    inspect_wheels,
    wheel_prefix,
)

_NATIVE_WHEEL = "empiroar-0.1.0-cp311-abi3-linux_x86_64.whl"
# A realistic VCS-derived dev version (uv-dynamic-versioning pep440/bump from
# one commit): a built empiroar_workflows wheel is never labelled 0.0.0 —
# python/empiroar-workflows/tests/test_packaging.py guards that.
_WORKFLOWS_WHEEL = "empiroar_workflows-0.1.3.dev165+b7dea0d3-py3-none-any.whl"

# A well-formed member list for the `empiroar` distribution: both a nested
# package under an owned root and the utils subpackage whose omission from the
# CI copy of the ownership map broke the gate.
_VALID_EMPIROAR_MEMBERS = [
    "empiroar/core/__init__.py",
    "empiroar/core/py.typed",
    "empiroar/results/records/__init__.py",
    "empiroar/results/records/metadata.py",
    "empiroar/experimental/__init__.py",
    "empiroar/experimental/causal_inference.py",
    "empiroar/experimental/py.typed",
    "empiroar/results/__init__.py",
    "empiroar/results/py.typed",
    "empiroar/utils/__init__.py",
    "empiroar/utils/credentials_provider.py",
    "empiroar/utils/py.typed",
    "empiroar-0.1.0.dist-info/METADATA",
]


def test_valid_wheel_has_no_offenders() -> None:
    """The real shape of the ``empiroar`` wheel must pass cleanly.

    Regression context: ``empiroar/utils/`` was rejected as an "unknown subtree"
    by the CI gate because the inline copy of the ownership map there had not
    been updated when the subpackage was added. There is now one map, and this
    pins the ``utils`` subtree as owned.
    """
    assert inspect_wheel_members(_NATIVE_WHEEL, _VALID_EMPIROAR_MEMBERS) == []


def test_utils_subtree_is_owned_by_the_empiroar_distribution() -> None:
    """Explicit ownership assertion for the subtree that caused the CI failure."""
    assert "empiroar/utils" in WHEEL_OWNERSHIP["empiroar-"].owned_roots
    assert "empiroar/utils/py.typed" in WHEEL_OWNERSHIP["empiroar-"].expected_py_typed


def test_experimental_subtree_is_owned_by_the_empiroar_distribution() -> None:
    """`empiroar.experimental` is the opt-in path for prototype analyses.

    It ships in the `empiroar` wheel rather than a separate distribution: cargo
    features do not reach a wheel installer, so the prototypes are present either
    way and the namespace exists to name them, not to withhold them.
    """
    assert "empiroar/experimental" in WHEEL_OWNERSHIP["empiroar-"].owned_roots
    assert (
        "empiroar/experimental/py.typed"
        in WHEEL_OWNERSHIP["empiroar-"].expected_py_typed
    )


def test_rejects_unknown_subtree() -> None:
    """A file under a root no distribution owns (``empiroar/foo``) is rejected,
    while a nested package under an owned root (``empiroar/results/records``)
    is not.
    """
    members = [*_VALID_EMPIROAR_MEMBERS, "empiroar/foo/bar.py"]
    offenders = inspect_wheel_members(_NATIVE_WHEEL, members)
    unknown = [line for line in offenders if "empiroar/foo/bar.py" in line]
    assert unknown, (
        "an unknown subtree empiroar/foo must be rejected; got offenders:\n"
        + "\n".join(offenders)
    )
    assert any("not in any distribution's ownership" in line for line in unknown)
    assert [line for line in offenders if "empiroar/results/records" in line] == [], (
        "nested packages under an owned root must be permitted"
    )


def test_rejects_foreign_owned_subtree() -> None:
    """A file under a root owned by *another* distribution is reported as
    foreign, not merely unknown: installing it would shadow that package.
    """
    members = [*_VALID_EMPIROAR_MEMBERS, "empiroar/testkit/cli/__init__.py"]
    offenders = inspect_wheel_members(_NATIVE_WHEEL, members)
    foreign = [line for line in offenders if "empiroar/testkit/cli/__init__.py" in line]
    assert foreign, (
        "a foreign subtree empiroar/testkit owned by another distribution must "
        "be rejected; got offenders:\n" + "\n".join(offenders)
    )
    assert any("owned by another distribution" in line for line in foreign)


def test_rejects_file_directly_under_namespace_dir() -> None:
    """No distribution owns the namespace root or the ``integrations``
    aggregation dir, so a file member sitting directly in either is rejected.
    """
    members = [
        *_VALID_EMPIROAR_MEMBERS,
        "empiroar/stray.txt",
        "empiroar/integrations/data.json",
    ]
    offenders = inspect_wheel_members(_NATIVE_WHEEL, members)
    assert any("empiroar/stray.txt" in line for line in offenders)
    assert any("empiroar/integrations/data.json" in line for line in offenders)


@pytest.mark.parametrize(
    "namespace_init",
    ["empiroar/__init__.py", "empiroar/integrations/__init__.py"],
)
def test_rejects_namespace_root_init(namespace_init: str) -> None:
    """A namespace-root ``__init__.py`` turns ``empiroar`` into a regular
    package on install and shadows every other portion.
    """
    offenders = inspect_wheel_members(
        _NATIVE_WHEEL, [*_VALID_EMPIROAR_MEMBERS, namespace_init]
    )
    assert [line for line in offenders if "ships forbidden" in line] == [
        f"{_NATIVE_WHEEL}: ships forbidden {namespace_init}"
    ]
    # A forbidden namespace init must be reported once, not also as an unowned
    # member of the namespace dir it sits in.
    assert [
        line for line in offenders if "file member under namespace dir" in line
    ] == []


def test_reports_missing_py_typed_marker() -> None:
    """Dropping a marker loses type information for consumers on install."""
    members = [m for m in _VALID_EMPIROAR_MEMBERS if m != "empiroar/utils/py.typed"]
    offenders = inspect_wheel_members(_NATIVE_WHEEL, members)
    assert offenders == [f"{_NATIVE_WHEEL}: missing expected empiroar/utils/py.typed"]


def test_unrecognised_wheel_prefix_is_reported() -> None:
    """A wheel outside the ownership map cannot be checked, so it is an error
    rather than a silent pass.
    """
    assert wheel_prefix("empiroar_future-0.1.0-py3-none-any.whl") == ""
    assert inspect_wheel_members("empiroar_future-0.1.0-py3-none-any.whl", []) == [
        "empiroar_future-0.1.0-py3-none-any.whl: unknown wheel prefix "
        "(not in ownership map)"
    ]


def test_workflows_prefix_maps_to_workflows_wheel() -> None:
    """The realistic ``empiroar_workflows-*`` wheel filename must resolve to
    its own ownership entry, exactly like every other distribution.
    """
    assert wheel_prefix(_WORKFLOWS_WHEEL) == "empiroar_workflows-"


# A well-formed member list for the `empiroar-workflows` distribution: the
# regular package marker, the PEP 561 marker, and a nested module.
_VALID_WORKFLOWS_MEMBERS = [
    "empiroar/workflows/__init__.py",
    "empiroar/workflows/py.typed",
    "empiroar/workflows/model.py",
    "empiroar_workflows-0.1.3.dev165+b7dea0d3.dist-info/METADATA",
]


def test_workflows_subtree_is_the_sole_root_owned_by_the_workflows_wheel() -> None:
    """The workflows wheel owns exactly one regular root, ``empiroar/workflows``.

    Regression context: adding the prototype's regular package without updating
    ``WHEEL_OWNERSHIP`` leaves the CI wheel gate rejecting the subtree it ships,
    so the marker/membership is pinned in the fast synthetic suite.
    """
    assert WHEEL_OWNERSHIP["empiroar_workflows-"].owned_roots == {"empiroar/workflows"}
    assert (
        "empiroar/workflows/py.typed"
        in WHEEL_OWNERSHIP["empiroar_workflows-"].expected_py_typed
    )
    assert inspect_wheel_members(_WORKFLOWS_WHEEL, _VALID_WORKFLOWS_MEMBERS) == []


def test_workflows_wheel_requires_py_typed_marker() -> None:
    """Dropping the marker loses type information for consumers on install."""
    members = [
        m for m in _VALID_WORKFLOWS_MEMBERS if m != "empiroar/workflows/py.typed"
    ]
    offenders = inspect_wheel_members(_WORKFLOWS_WHEEL, members)
    assert offenders == [
        f"{_WORKFLOWS_WHEEL}: missing expected empiroar/workflows/py.typed"
    ]


def test_workflows_subtree_is_foreign_to_every_other_wheel() -> None:
    """The workflows subtree is accepted only in the workflows wheel; any other
    distribution shipping it would shadow the module set this wheel owns.
    """
    members = [*_VALID_EMPIROAR_MEMBERS, "empiroar/workflows/model.py"]
    offenders = inspect_wheel_members(_NATIVE_WHEEL, members)
    assert [line for line in offenders if "empiroar/workflows/model.py" in line], (
        "the workflows subtree must be reported as foreign/unknown for the "
        "empiroar wheel; got offenders:\n" + "\n".join(offenders)
    )


def test_workflows_wheel_rejects_foreign_subtrees() -> None:
    """The workflows wheel may ship only ``empiroar/workflows``; a native-core
    member inside it is reported as foreign.
    """
    members = [*_VALID_WORKFLOWS_MEMBERS, "empiroar/core/__init__.py"]
    offenders = inspect_wheel_members(_WORKFLOWS_WHEEL, members)
    assert [line for line in offenders if "empiroar/core/__init__.py" in line], (
        "the workflows wheel must not shadow the empiroar wheel's subtree; "
        "got offenders:\n" + "\n".join(offenders)
    )


def test_wheel_ownership_of_derives_py_typed_from_roots() -> None:
    """``WheelOwnership.of`` keeps markers and roots in lockstep, so a new root
    cannot be declared without also requiring its ``py.typed``.
    """
    ownership = WheelOwnership.of("empiroar/alpha", "empiroar/beta")
    assert ownership.expected_py_typed == {
        "empiroar/alpha/py.typed",
        "empiroar/beta/py.typed",
    }
    assert ownership.owns("empiroar/alpha/nested/mod.py")
    assert not ownership.owns("empiroar/alphabet/mod.py")


def _write_wheel(directory: Path, name: str, members: list[str]) -> Path:
    path = directory / name
    with zipfile.ZipFile(path, "w") as archive:
        for member in members:
            archive.writestr(member, "")
    return path


def test_inspect_wheels_requires_a_wheel_per_distribution(tmp_path: Path) -> None:
    """A distribution that silently failed to build is a broken release, so the
    CI gate demands one wheel per entry in the ownership map.
    """
    only_native = [_write_wheel(tmp_path, _NATIVE_WHEEL, _VALID_EMPIROAR_MEMBERS)]
    offenders = inspect_wheels(only_native)
    assert sorted(offenders) == [
        f"missing wheel for prefix {prefix!r}"
        for prefix in sorted(set(WHEEL_OWNERSHIP) - {"empiroar-"})
    ]
    assert inspect_wheels(only_native, require_all_distributions=False) == []
