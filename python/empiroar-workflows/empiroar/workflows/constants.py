import os
from typing import Final

# In the future this will be configurable via env var / yaml settings
DEFAULT_ROOT_DIR: Final[str] = os.path.realpath("/tmp/.empiroar/workflows")
