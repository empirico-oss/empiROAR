"""Pin/notice consistency for the ARM BLAS third-party notices.

The statically linked ARM components (OpenBLAS with bundled LAPACK under
BSD-3-Clause; the GCC gfortran/gcc runtime archives under GPL-3.0-or-later
WITH the GCC Runtime Library Exception 3.1) sit outside the Cargo dependency
graph, so cargo-deny cannot carry their notices. The distributed ``empiroar``
wheel therefore ships ``THIRD_PARTY_NOTICES.md`` as a PEP 639 license file
(``.dist-info/licenses/``), and this
module pins the two offline contracts that keep it truthful:

1. the notice's pinned versions and SHA256 digests stay in sync with the
   provisioning pins (``.github/actions/provision-arm-blas/pins.json``) — the
   upgrade guard for a pins bump that forgets the notice;
2. the maturin ``license-files`` list pins the notice into the wheel — the
   inclusion seam the artifact smoke check's wheel-notice verification
   depends on.

That the notice actually ships inside the built artifact — complete, with
the verbatim OpenBLAS copyright and the GCC exception text — is verified
against the real wheel by the integration-marked artifact smoke test in
``test_arm_artifact_smoke.py``, not by offline literal matching here.
"""

from __future__ import annotations

import json
import pathlib
import tomllib

_PINS = (
    pathlib.Path(__file__).resolve().parents[3]
    / ".github"
    / "actions"
    / "provision-arm-blas"
    / "pins.json"
)
_NOTICE_NAME = "THIRD_PARTY_NOTICES.md"
_NOTICE = pathlib.Path(__file__).resolve().parents[3] / "THIRD_PARTY_NOTICES.md"
_PYPROJECT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "crates"
    / "pyo3-empiroar"
    / "pyproject.toml"
)


def test_notice_pins_match_provisioning_pins() -> None:
    """The notice's pinned versions/digests equal the provisioning pins.

    Bumping ``pins.json`` without refreshing the distributed notice leaves
    the wheel claiming stale provenance, so the mismatch fails here with the
    package that drifted. Pin provenance must stay an immutable snapshot URL.
    """
    assert _NOTICE.is_file(), (
        "THIRD_PARTY_NOTICES.md at the repository root must exist: the wheel "
        "ships it as a license file for the statically linked ARM components"
    )
    notice = _NOTICE.read_text(encoding="utf-8")
    for package in json.loads(_PINS.read_text(encoding="utf-8"))["packages"]:
        name, version = package["name"], package["version"]
        assert f"`{name}` (`{version}`)" in notice, f"{name} {version}"
        assert package["sha256"] in notice, f"{name} sha256"
        assert package["url"].startswith("https://snapshot.debian.org/"), (
            "pin provenance must stay an immutable snapshot URL"
        )


def test_wheel_build_pins_the_notice_as_a_license_file() -> None:
    """The project metadata lists the notice as a PEP 639 license file.

    Dropping the entry silently removes the notice from every built wheel;
    the real wheel's METADATA and archive member are checked by
    ``.github/scripts/smoke_native_wheels.py``.
    """
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert _NOTICE_NAME in project["license-files"]
