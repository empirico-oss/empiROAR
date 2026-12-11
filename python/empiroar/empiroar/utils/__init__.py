from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("empiroar")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"
