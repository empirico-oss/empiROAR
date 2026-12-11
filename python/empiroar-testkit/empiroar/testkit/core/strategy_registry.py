"""Invocation strategy registry."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from empiroar.testkit.core.invokers import InvocationStrategy


class InvocationStrategyNotFoundError(LookupError):
    """Raised when a (tool, name) invocation strategy is not registered."""


@dataclass(frozen=True, slots=True)
class StrategyKey:
    tool: str
    name: str


@dataclass(frozen=True, slots=True)
class InvocationStrategyRegistry:
    """Registry of invocation strategies keyed by (tool, name)."""

    _strategies: dict[StrategyKey, InvocationStrategy] = field(
        default_factory=dict, repr=False, compare=False, init=False
    )

    @overload
    def register(
        self,
        tool_or_strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry: ...

    @overload
    def register(
        self,
        tool_or_strategy: str,
        name: str,
        strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry: ...

    def register(
        self,
        tool_or_strategy: str | InvocationStrategy,
        name: str | None = None,
        strategy: InvocationStrategy | None = None,
    ) -> InvocationStrategyRegistry:
        if name is None and strategy is None:
            if not isinstance(tool_or_strategy, str):
                registered = tool_or_strategy
                return self._register_key(
                    type(registered).tool_name(),
                    registered.spec.variant,
                    registered,
                )
            msg = "register(strategy) requires a strategy instance"
            raise TypeError(msg)

        if (
            isinstance(tool_or_strategy, str)
            and name is not None
            and strategy is not None
        ):
            return self._register_key(tool_or_strategy, name, strategy)

        msg = (
            "register() expects either register(strategy) or "
            "register(tool, name, strategy)"
        )
        raise TypeError(msg)

    def _register_key(
        self,
        tool: str,
        name: str,
        strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry:
        key = StrategyKey(tool=tool, name=name)
        if key in self._strategies:
            msg = f"invocation strategy ({tool!r}, {name!r}) is already registered"
            raise ValueError(msg)
        self._strategies[key] = strategy
        return self

    @overload
    def register_if_absent(
        self,
        tool_or_strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry: ...

    @overload
    def register_if_absent(
        self,
        tool_or_strategy: str,
        name: str,
        strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry: ...

    def register_if_absent(
        self,
        tool_or_strategy: str | InvocationStrategy,
        name: str | None = None,
        strategy: InvocationStrategy | None = None,
    ) -> InvocationStrategyRegistry:
        if name is None and strategy is None:
            if not isinstance(tool_or_strategy, str):
                registered = tool_or_strategy
                return self._register_key_if_absent(
                    type(registered).tool_name(),
                    registered.spec.variant,
                    registered,
                )
            msg = "register_if_absent(strategy) requires a strategy instance"
            raise TypeError(msg)

        if (
            isinstance(tool_or_strategy, str)
            and name is not None
            and strategy is not None
        ):
            return self._register_key_if_absent(tool_or_strategy, name, strategy)

        msg = (
            "register_if_absent() expects either register_if_absent(strategy) or "
            "register_if_absent(tool, name, strategy)"
        )
        raise TypeError(msg)

    def _register_key_if_absent(
        self,
        tool: str,
        name: str,
        strategy: InvocationStrategy,
    ) -> InvocationStrategyRegistry:
        key = StrategyKey(tool=tool, name=name)
        if key not in self._strategies:
            self._strategies[key] = strategy
        return self

    def resolve(self, tool: str, name: str) -> InvocationStrategy:
        key = StrategyKey(tool=tool, name=name)
        if key in self._strategies:
            return self._strategies[key]
        known = ", ".join(
            f"({key.tool!r}, {key.name!r})"
            for key in sorted(
                self._strategies,
                key=lambda item: (item.tool, item.name),
            )
        )
        msg = (
            f"unknown invocation strategy ({tool!r}, {name!r}); "
            f"known strategies: {known}"
        )
        raise InvocationStrategyNotFoundError(msg)

    def get(self, tool: str, name: str) -> InvocationStrategy:
        return self.resolve(tool, name)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, StrategyKey):
            return key in self._strategies
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], str)
            and isinstance(key[1], str)
        ):
            return StrategyKey(tool=key[0], name=key[1]) in self._strategies
        return False

    def __iter__(self) -> Iterator[StrategyKey]:
        return iter(self._strategies)

    def __len__(self) -> int:
        return len(self._strategies)
