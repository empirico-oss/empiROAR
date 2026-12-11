"""The Docker jobs spell a PEP 440 version as Cargo semver.

The package function is compared against this table in
``python/empiroar-dev/tests/test_sync_workspace_version.py``. This file stays
stdlib-only so the CI script job can run it.
"""

from __future__ import annotations

import unittest

from pep440_to_cargo import pep440_to_cargo


class Pep440ToCargoTest(unittest.TestCase):
    def test_spellings(self) -> None:
        cases = {
            "0.2.4": "0.2.4",
            "0.2.4.dev253+db6400472": "0.2.4-dev.253+db6400472",
            "0.3.0rc1": "0.3.0-rc.1",
            "0.3.0a2": "0.3.0-alpha.2",
            "0.3.0b1": "0.3.0-beta.1",
            "0.3.0rc2.dev4+abc": "0.3.0-rc.2-dev.4+abc",
        }
        for pep440, cargo in cases.items():
            with self.subTest(pep440=pep440):
                self.assertEqual(pep440_to_cargo(pep440), cargo)

    def test_non_numeric_dev_segment_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            pep440_to_cargo("0.3.0.devabc")


if __name__ == "__main__":
    unittest.main()
