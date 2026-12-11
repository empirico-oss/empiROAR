"""Settings-isolation fixtures shared by the testkit and e2e suites.

Imported into ``python/empiroar-testkit/tests/conftest.py`` and
``python/empiroar-e2e/tests/conftest.py`` so the rules live in one place. Both
test directories are on ``pythonpath`` (see ``[tool.pytest.ini_options]``), so
the e2e conftest can import this module by name; the dependency direction
matches the distributions (e2e depends on testkit).

Two distinct hazards, two fixtures:

- ``reset_testkit_settings`` (autouse) clears the settings *singleton* so a test
  that calls ``configure_settings`` cannot leak into the next one.
- ``no_ambient_settings_file`` neutralizes settings-file *discovery* for tests
  that must reach ``get_settings()`` / ``TestkitSettings()`` without inheriting
  whatever ``testkit.settings.yaml`` is discoverable. Prefer
  ``TestkitSettings.isolated(...)`` when a test only needs to construct a
  settings object; reach for this fixture only when the discovery path itself is
  under test or unavoidable.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from empiroar.testkit.settings import SETTINGS_FILE_ENV, reset_settings


@pytest.fixture(autouse=True)
def reset_testkit_settings() -> Generator[None, None, None]:
    """Clear the settings singleton around every test.

    Both before and after: ``configure_settings`` also latches
    ``_active_settings_file``, so resetting only on the way out still lets an
    earlier test's file leak into a test that runs before any reset.
    """
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def no_ambient_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    """Point settings-file discovery at a path that does not exist.

    ``resolve_settings_file`` checks ``TESTKIT_SETTINGS_FILE``, then
    ``./testkit.settings.yaml``, then ``~/.empiroar_testkit/``. Pytest runs from
    the repository root, so the second candidate is the repository's own settings
    file and every ambient lookup picks it up. Setting the environment variable to
    an absent path short-circuits all three.
    """
    monkeypatch.setenv(SETTINGS_FILE_ENV, str(tmp_path / "absent-settings.yaml"))
    reset_settings()
    yield
    reset_settings()
