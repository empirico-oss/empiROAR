"""Runtime gate on the prototype analyses behind the `empiroar-experimental` boundary.

The Rust boundary is a cargo feature, and cargo features never reach someone who
installs a wheel -- so ``pyo3-empiroar`` ships ``experimental`` in its default set
and every Python caller gets the prototypes whether they asked for them or not.
Presence in the wheel is therefore not a stability signal, and nothing on
the Python side said so at runtime. This module is the substitute: an opt-in the
caller states rather than inherits.

The contract being signalled is ``empiroar-experimental``'s own. Result schemas,
method identifiers written into output, flag and config field names, Python class
names, and whether an analysis exists at all may all change with no deprecation
cycle and no migration path.

Policy comes from the ``EMPIROAR_EXPERIMENTAL`` environment variable:

``warn``
    The default. Emit :class:`ExperimentalWarning` and proceed, so an existing
    caller keeps working but learns what it is standing on.
``allow``
    Proceed silently. For a pipeline that has consciously pinned an empiroar
    version and does not want the noise on every call.
``deny``
    Raise :class:`ExperimentalDeniedError`. Lets an operator forbid prototypes
    outright -- the production posture the cargo feature buys a Rust consumer.

An unrecognized value raises rather than falling back to the default: somebody who
typed ``deny`` wrong is asking for a hard gate, and quietly giving them a warning
would fail open.
"""

import functools
import os
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Final, Literal, TypeVar, get_args, overload

from empiroar.core._empiroar import EmpiroarError
from empiroar.core.warnings import EmpiroarWarning

__all__ = [
    "DEFAULT_POLICY",
    "ExperimentalDeniedError",
    "ExperimentalInfo",
    "ExperimentalPolicy",
    "ExperimentalWarning",
    "POLICY_ENV",
    "experimental",
    "experimental_info",
    "experimental_policy",
    "is_experimental",
    "require_experimental",
]

ExperimentalPolicy = Literal["allow", "warn", "deny"]

POLICY_ENV: Final = "EMPIROAR_EXPERIMENTAL"
DEFAULT_POLICY: Final[ExperimentalPolicy] = "warn"
# Derived, never restated: adding a member to `ExperimentalPolicy` must not require
# remembering to widen a second list that validation reads.
_POLICIES: Final[frozenset[str]] = frozenset(get_args(ExperimentalPolicy))

_CONTRACT: Final = (
    "result schemas, method ids, and the API itself may change with no deprecation "
    "cycle -- pin the empiroar version before building on it"
)


class ExperimentalWarning(EmpiroarWarning):
    """Warns that a prototype surface behind `empiroar-experimental` is in use.

    Derives from :class:`~empiroar.core.warnings.EmpiroarWarning`, which subclasses
    :class:`Warning` directly, and so from neither of the two obvious alternatives:

    * Not :class:`DeprecationWarning`. Python hides the deprecation categories
      outside ``__main__`` by default, which would make this gate invisible in
      exactly the library and pipeline code that most needs to see it.
    * Not :class:`UserWarning`. A blanket ``simplefilter("ignore", UserWarning)``
      -- routine in notebooks and chatty pipelines -- would then swallow this gate
      as collateral, silencing a stability contract somebody meant to keep seeing.
      Sitting outside that subtree means suppression has to name this category.

    Python's default filters match none of `Warning`'s direct subclasses, so the
    fallback action applies and the warning shows once per call site.
    `pydantic.PydanticExperimentalWarning` is the same shape, for the same reason;
    the shared base follows `polars.exceptions.PolarsWarning`, so filtering
    `EmpiroarWarning` quiets this along with every other category empiroar adds.

    Silence it deliberately when that is the intent::

        warnings.filterwarnings("ignore", category=ExperimentalWarning)

    or set ``EMPIROAR_EXPERIMENTAL=allow`` to opt in process-wide. Note that
    ``-W``/``PYTHONWARNINGS`` cannot name this category: those are parsed at
    interpreter startup, before the extension module this package imports is
    importable, so the option is rejected as an invalid module name. Use
    ``EMPIROAR_EXPERIMENTAL=deny`` for an environment-level hard gate.
    """


class ExperimentalDeniedError(EmpiroarError):
    """Raised when a prototype surface is reached under ``EMPIROAR_EXPERIMENTAL=deny``.

    Derives from :class:`~empiroar.core.EmpiroarError`, the library's error base, so
    ``except EmpiroarError`` catches a policy refusal alongside an analysis failure --
    the counterpart to :class:`ExperimentalWarning` deriving from
    :class:`~empiroar.core.warnings.EmpiroarWarning`. `EmpiroarError` is itself a
    :class:`RuntimeError`, so this stays backward compatible with any caller already
    catching that.
    """


def experimental_policy() -> ExperimentalPolicy:
    """Resolve the current policy from the environment.

    Read per call rather than cached at import, unlike
    :data:`empiroar.core.settings.SETTINGS`: a gate has to honour an environment
    changed after import -- by a notebook cell, a test fixture, or a task runner
    that configures its workers late.
    """
    raw = os.getenv(POLICY_ENV)
    if raw is None or raw == "":
        return DEFAULT_POLICY
    policy = raw.strip().lower()
    if policy not in _POLICIES:
        msg = (
            f"{POLICY_ENV}={raw!r} is not a recognized policy; "
            f"expected one of {', '.join(sorted(_POLICIES))}"
        )
        raise ValueError(msg)
    return policy  # type: ignore[return-value]


def require_experimental(surface: str, *, stacklevel: int = 3) -> None:
    """Apply the gate on behalf of ``surface``, an entry point's public name.

    Call this from the narrowest funnel every caller must pass through -- a run
    function, a reader's ``__init__`` -- so the gate holds no matter which import
    path reached it.

    ``stacklevel`` defaults to the caller's caller, which points the warning at user
    code for a plain function call. A surface reached through a classmethod factory
    adds a frame; the message names the surface, so the reported line is a hint
    rather than the identification.
    """
    policy = experimental_policy()
    if policy == "allow":
        return
    if policy == "deny":
        msg = (
            f"{surface} is an experimental empiroar surface and "
            f"{POLICY_ENV}=deny forbids it. Unset the variable or set it to "
            f"'warn' or 'allow' to permit prototype analyses."
        )
        raise ExperimentalDeniedError(msg)
    warnings.warn(
        f"{surface} is experimental, behind the empiroar-experimental boundary: "
        f"{_CONTRACT}. Set {POLICY_ENV}=allow to silence this, "
        f"or {POLICY_ENV}=deny to forbid experimental surfaces outright.",
        ExperimentalWarning,
        stacklevel=stacklevel,
    )


_MARKER: Final = "__empiroar_experimental__"

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class ExperimentalInfo:
    """What :func:`experimental` recorded about a surface.

    ``surface`` is the public name the gate reports. ``warns`` is false for a
    surface marked for discovery only -- a payload type constructed inside an
    already-gated entry point, where warning again would double-report one call.
    """

    surface: str
    reason: str | None = None
    warns: bool = True


@overload
def experimental(obj: _T) -> _T: ...


@overload
def experimental(
    *,
    surface: str | None = ...,
    reason: str | None = ...,
    emit_runtime_warning: bool = ...,
) -> Callable[[_T], _T]: ...


def experimental(
    obj: Any = None,
    *,
    surface: str | None = None,
    reason: str | None = None,
    emit_runtime_warning: bool = True,
) -> Any:
    """Mark a function or class as an `empiroar-experimental` surface.

    One decorator so the mark and the gate cannot drift apart: it records
    :class:`ExperimentalInfo` for :func:`is_experimental` to find, and -- unless
    ``emit_runtime_warning`` is false -- applies :func:`require_experimental` on
    every call or construction. Prefer it to a hand-placed ``require_experimental``,
    which leaves a surface gated but undiscoverable.

    Usage::

        @experimental
        def prototype_entry_point(config): ...

        @experimental(reason="partitioned on outcome_id alone")
        class MrResults: ...

        @experimental(emit_runtime_warning=False)   # discoverable, does not warn
        class PairwiseMrCounts: ...

    ``surface`` defaults to the object's qualified name. For a class the gate wraps
    ``__init__``, so it runs ahead of the constructor body and every classmethod
    factory inherits it. The wrapping is invisible to a type checker, which reads
    the class's declared ``__init__``, so signatures survive.

    Deliberately one tier, following ``pydantic.experimental``: a surface is
    experimental or it is not. No preview/beta ladder, and no parameter-level
    marking -- neither has a caller yet, and both would need a stability story of
    their own.
    """

    def mark(target: Any) -> Any:
        name = surface or getattr(target, "__qualname__", None) or repr(target)
        marked = target
        if emit_runtime_warning:
            if isinstance(target, type):
                _gate_class_in_place(target, name)
            elif callable(target):
                marked = _gated_call(target, name)
            else:
                msg = (
                    f"@experimental expects a function or class; got "
                    f"{type(target).__name__}. Pass emit_runtime_warning=False to "
                    f"mark a non-callable for discovery only."
                )
                raise TypeError(msg)
        info = ExperimentalInfo(surface=name, reason=reason, warns=emit_runtime_warning)
        setattr(marked, _MARKER, info)
        return marked

    return mark if obj is None else mark(obj)


def _gated_call(target: Any, surface: str) -> Any:
    """Return a wrapper that applies the gate before calling ``target``."""

    @functools.wraps(target)
    def gated(*args: Any, **kwargs: Any) -> Any:
        require_experimental(surface, stacklevel=3)
        return target(*args, **kwargs)

    return gated


def _gate_class_in_place(target: type, surface: str) -> None:
    """Gate a class by replacing ``__init__``, leaving the class object itself intact.

    In place rather than by subclassing, so the name the caller defined still refers to
    their own class -- and so every classmethod factory routes through the gate without
    each one having to remember to.
    """
    original_init = target.__init__

    @functools.wraps(original_init)
    def gated_init(*args: Any, **kwargs: Any) -> None:
        require_experimental(surface, stacklevel=3)
        original_init(*args, **kwargs)

    target.__init__ = gated_init  # type: ignore[method-assign]


def experimental_info(obj: Any) -> ExperimentalInfo | None:
    """Return what :func:`experimental` recorded, or ``None`` if unmarked.

    For a class this reads the class's **own** namespace, so a subclass of a marked
    class is not reported as marked on its behalf -- an unmarked reader built on a
    prototype base is a real question, not something to answer by inheritance.
    """
    found = (
        vars(obj).get(_MARKER) if isinstance(obj, type) else getattr(obj, _MARKER, None)
    )
    return found if isinstance(found, ExperimentalInfo) else None


def is_experimental(obj: Any) -> bool:
    """Whether ``obj`` is marked as an `empiroar-experimental` surface.

    Lets a test assert the experimental set instead of tracking it in a comment.
    """
    return experimental_info(obj) is not None
