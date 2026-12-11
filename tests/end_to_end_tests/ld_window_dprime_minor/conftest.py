"""Make the src-layout package importable when run via ``uv run --no-project``.

The documented invocation runs pytest without installing this package into an
environment, so the ``src`` directory is added to ``sys.path`` here.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
