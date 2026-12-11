"""EnvironmentClass derivation from empiroar machine_info."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

from empiroar.results.records.metadata import MachineInfo, from_dict
from empiroar.testkit.core.run_metadata import (
    AmbiguousRunMetadataError,
    MissingRunMetadataError,
)


@runtime_checkable
class _EnvReader(Protocol):
    """The accessor surface ``EnvironmentClass`` reads from an output reader.

    Structural, not nominal: any object exposing ``metadata`` and
    ``output_path`` is accepted, so the five registered output types
    (including ``RoarDataset`` and ``PhenoAssocResults``, which the prior
    concrete-union narrowing rejected) and user-supplied readers all work.
    """

    @property
    def metadata(self) -> Any: ...

    @property
    def output_path(self) -> str: ...


@dataclass(frozen=True, slots=True)
class EnvironmentClass:
    name: str = "local"
    arch: str = ""
    isa_features: tuple[str, ...] = ()
    cpu_model: str = ""
    logical_cores: int = 0
    memory_tier: str = ""
    os: str = ""

    @property
    def canonical_name(self) -> str:
        return self.name

    def with_name(self, name: str) -> EnvironmentClass:
        return replace(self, name=name)

    def matches_gating_scope(
        self,
        *,
        env_class: str,
        build_profile: str,
        invocation_mechanism: str,
        expected_build_profile: str,
        expected_mechanism: str,
    ) -> bool:
        return (
            self.name == env_class
            and build_profile == expected_build_profile
            and invocation_mechanism == expected_mechanism
        )

    @classmethod
    def from_machine_info(
        cls,
        machine_info: MachineInfo | Mapping[str, object],
        *,
        name_override: str | None = None,
    ) -> EnvironmentClass:
        info = _coerce_machine_info(machine_info)
        memory_tier = memory_tier_from_ram_gb(info.total_ram_gb)
        cpu_model = _cpu_model_slug(info.cpu_info)
        env = cls(
            name="",
            arch=info.arch,
            isa_features=(),
            cpu_model=cpu_model,
            logical_cores=info.num_cpus,
            memory_tier=memory_tier,
            os=info.os,
        )
        canonical = name_override or canonical_name_from_attributes(
            arch=env.arch,
            os_name=env.os,
            cpu_model=env.cpu_model,
            logical_cores=env.logical_cores,
            memory_tier=env.memory_tier,
        )
        return replace(env, name=canonical)

    @classmethod
    def from_agreed_output(cls, reader: object) -> EnvironmentClass:
        """Derive EnvironmentClass when every sidecar agrees on it.

        The weaker contract, and an explicit opt-in: no run is named, so the
        answer is only defined if all sidecars derive the same environment class.
        Because it compares *derived* values rather than picking a record, the
        result never depends on listing order. This is the directory-wide,
        unselected fallback; callers that know their materialization's runs must
        select those records before calling :meth:`from_agreed_records`.

        Machine info is usually invariant across runs sharing a directory, which
        is what makes agreement a useful fallback; duration and failure counts
        are not, and have no equivalent path.

        Raises:
            TypeError: ``reader`` is not a supported typed reader.
            MissingRunMetadataError: No sidecar exists under the output root.
            AmbiguousRunMetadataError: The sidecars disagree on environment
                class, so no single answer exists.
        """
        results = _as_env_reader(reader, method="from_agreed_output")
        if results.metadata is None:
            raise MissingRunMetadataError(
                f"no run metadata under {results.output_path}"
            )
        return cls.from_agreed_records(
            list(results.metadata.to_records()),
            output_path=results.output_path,
        )

    @classmethod
    def from_agreed_records(
        cls,
        records: Iterable[Any],
        *,
        output_path: str,
    ) -> EnvironmentClass:
        """Derive EnvironmentClass from records that must agree on it.

        The record-level form of :meth:`from_agreed_output`, for callers that
        already selected the records belonging to one materialization. Passing a
        narrowed set is the stronger position: agreement is then required only
        among the runs the asset performed, rather than among every sidecar that
        happens to share the directory.

        Args:
            records: Run-metadata records carrying ``machine_info``.
            output_path: Output root, used only for error messages.

        Raises:
            MissingRunMetadataError: ``records`` is empty.
            AmbiguousRunMetadataError: The records disagree on environment class.
        """
        candidates = {cls.from_machine_info(record.machine_info) for record in records}
        if not candidates:
            raise MissingRunMetadataError(f"no run metadata under {output_path}")
        if len(candidates) > 1:
            names = ", ".join(sorted(env.name for env in candidates))
            raise AmbiguousRunMetadataError(
                f"run-metadata sidecars under {output_path} disagree on "
                f"environment class ({names})"
            )
        return candidates.pop()

    @classmethod
    def from_name(cls, name: str) -> EnvironmentClass:
        if not name.endswith("-local"):
            return cls(name=name)

        body = name[: -len("-local")]
        if body.endswith("-m1"):
            memory_tier = body[: -len("-m1")]
            return cls(
                name=name,
                arch="aarch64",
                cpu_model="apple-silicon",
                memory_tier=memory_tier,
                os="darwin",
            )

        parts = body.split("-", 2)
        if len(parts) == 3:
            memory_tier, arch, os_name = parts
            return cls(
                name=name,
                arch=arch,
                memory_tier=memory_tier,
                os=os_name,
            )
        return cls(name=name)


def _as_env_reader(reader: object, *, method: str) -> "_EnvReader":
    """Narrow an arbitrary object to a reader that carries run metadata.

    Structural, via the ``_EnvReader`` Protocol: any object exposing
    ``metadata`` and ``output_path`` is accepted, so all registered output
    types (and user-supplied readers) work without nominally coupling
    ``core`` to ``empiroar.results``.
    """
    if not isinstance(reader, _EnvReader):
        msg = (
            f"EnvironmentClass.{method} expects a reader exposing "
            f"``metadata`` and ``output_path``, got {type(reader).__name__}"
        )
        raise TypeError(msg)
    return reader


def memory_tier_from_ram_gb(total_ram_gb: float | None) -> str:
    if total_ram_gb is None:
        return "unknown"
    if total_ram_gb < 16:
        return "lt16gb"
    if total_ram_gb < 32:
        return "16gb"
    if total_ram_gb < 64:
        return "32gb"
    if total_ram_gb < 128:
        return "64gb"
    return "128gbplus"


def _cpu_model_slug(cpu_info: str) -> str:
    lowered = cpu_info.lower()
    if "apple" in lowered or "m1" in lowered or "m2" in lowered or "m3" in lowered:
        return "apple-silicon"
    if not cpu_info or cpu_info == "test":
        return "unknown"
    token = cpu_info.split()[0].lower()
    return "".join(ch if ch.isalnum() else "-" for ch in token).strip("-") or "unknown"


def canonical_name_from_attributes(
    *,
    arch: str,
    os_name: str,
    cpu_model: str,
    logical_cores: int,
    memory_tier: str,
) -> str:
    arch_slug = arch or "unknown-arch"
    os_slug = (os_name or "unknown-os").lower().replace(" ", "-")
    if arch_slug in {"aarch64", "arm64"} and (
        "apple" in cpu_model.lower() or os_slug == "darwin"
    ):
        return f"{memory_tier}-m1-local"
    return f"{memory_tier}-{arch_slug}-{os_slug}-local"


def _coerce_machine_info(
    machine_info: MachineInfo | Mapping[str, object],
) -> MachineInfo:
    if isinstance(machine_info, MachineInfo):
        return machine_info
    return from_dict(MachineInfo, machine_info)  # type: ignore[return-value]
