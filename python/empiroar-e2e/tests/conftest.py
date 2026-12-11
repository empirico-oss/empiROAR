"""Pytest fixtures for empiroar-e2e tests.

Re-exports the settings-isolation fixtures shared with the testkit tests so the
remaining cases never inherit an ambient ``testkit.settings.yaml`` or a leaked
settings singleton.
"""

from __future__ import annotations

# Settings-isolation fixtures live in one module shared with the testkit conftest
# (both test directories are on pythonpath).
from settings_fixtures import (  # noqa: F401
    no_ambient_settings_file,
    reset_testkit_settings,
)
