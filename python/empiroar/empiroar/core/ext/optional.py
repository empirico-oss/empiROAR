"""Guard for the optional dataframe libraries behind the ``empiroar[...]`` extras.

The dataframe conversions (``to_pandas``, ``to_polars``, ``to_pyspark``) are
methods of the results types in the base distribution but must not make their
libraries mandatory, so each library is imported only when its conversion is
called. :func:`require_optional_dependency`
is that single import point: it fails before any read or session setup, and names
the exact extra to install.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version


def install_command(extra: str) -> str:
    """Return the ``pip`` command that installs ``extra`` at the installed version.

    The version is pinned so that installing the extra cannot upgrade or
    downgrade the running ``empiroar`` itself. When the distribution metadata is
    unavailable (a source tree that was never installed) the pin is omitted
    rather than invented.

    Args:
        extra: Name of an ``empiroar`` extra, for example ``"pandas"``.

    Returns:
        A copyable shell command.
    """
    try:
        pin = f"=={_dist_version('empiroar')}"
    except PackageNotFoundError:  # pragma: no cover - dev tree before install
        pin = ""
    return f'pip install "empiroar[{extra}]{pin}"'


def require_optional_dependency(extra: str, feature: str) -> None:
    """Import the library behind ``extra`` or raise an actionable ``ImportError``.

    Only a missing top-level library is translated. Any other import failure,
    including an ``ImportError`` raised while the library itself initialises (a
    broken native dependency, say), propagates unchanged so it is not mistaken for
    a missing install.

    Args:
        extra: Extra name; also the import name of the library (``pandas``,
            ``polars`` or ``pyspark``).
        feature: Public API being called, used in the message.

    Raises:
        ImportError: If the library is not installed.
    """
    try:
        import_module(extra)
    except ModuleNotFoundError as error:
        if error.name != extra:
            raise
        raise ImportError(
            f"{feature} requires the optional dependency {extra!r}, which is not "
            f"installed. Install it with: {install_command(extra)}"
        ) from error
