"""Matplotlib plots (QQ with genomic-control lambdas, Manhattan) for empiroar results.

Public entry points live in their own modules:

- ``empiroar.integrations.viz.qq.qq_plot``
- ``empiroar.integrations.viz.manhattan.manhattan_plot``
- ``empiroar.integrations.viz.lambdas.gc_lambda``
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("empiroar-viz")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"
