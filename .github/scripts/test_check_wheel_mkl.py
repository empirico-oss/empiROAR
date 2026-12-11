"""Exercise the MKL preflight against each of the wheel builder's discovery paths."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_wheel_mkl import system_mkl_source


class SystemMklTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.intel_root = root / "opt" / "intel"
        self.pkg_config_dir = root / "pkgconfig"
        self.pkg_config_dir.mkdir()
        env = {
            "PATH": os.environ["PATH"],
            "PKG_CONFIG_LIBDIR": str(self.pkg_config_dir),
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))

    def test_clean_runner_can_use_the_fallback(self) -> None:
        self.assertIsNone(system_mkl_source(self.intel_root))

    def test_mklroot_override_is_rejected(self) -> None:
        os.environ["MKLROOT"] = str(self.intel_root)

        self.assertIn("MKLROOT", system_mkl_source(self.intel_root) or "")

    @unittest.skipUnless(shutil.which("pkg-config"), "requires pkg-config")
    def test_pkg_config_package_is_rejected(self) -> None:
        (self.pkg_config_dir / "mkl-static-lp64-seq.pc").write_text(
            f"prefix={self.intel_root}\n"
            "Name: Intel MKL\n"
            "Description: MKL static LP64 sequential\n"
            "Version: 2026.2\n",
            encoding="utf-8",
        )

        self.assertIn("pkg-config", system_mkl_source(self.intel_root) or "")

    def test_mkl_header_beneath_intel_root_is_rejected(self) -> None:
        header = self.intel_root / "oneapi" / "mkl" / "2026.2" / "include" / "mkl.h"
        header.parent.mkdir(parents=True)
        header.touch()

        self.assertIn(str(header), system_mkl_source(self.intel_root) or "")

    def test_unrelated_intel_tools_are_allowed(self) -> None:
        (self.intel_root / "oneapi" / "compiler").mkdir(parents=True)

        self.assertIsNone(system_mkl_source(self.intel_root))
