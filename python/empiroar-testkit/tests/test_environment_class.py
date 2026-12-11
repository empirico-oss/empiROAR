"""Unit tests for EnvironmentClass derivation."""

from __future__ import annotations

import pytest

from empiroar.results.records.metadata import MachineInfo

from empiroar.testkit.core.environment import (
    EnvironmentClass,
    canonical_name_from_attributes,
    memory_tier_from_ram_gb,
)


def test_memory_tier_buckets() -> None:
    assert memory_tier_from_ram_gb(None) == "unknown"
    assert memory_tier_from_ram_gb(8) == "lt16gb"
    assert memory_tier_from_ram_gb(16) == "16gb"
    assert memory_tier_from_ram_gb(64) == "64gb"
    assert memory_tier_from_ram_gb(256) == "128gbplus"


def test_environment_class_from_machine_info_x86_local() -> None:
    machine = MachineInfo(
        os="linux",
        arch="x86_64",
        num_cpus=8,
        cpu_info="Intel(R) Xeon(R)",
        blas_backend="mkl",
        total_ram_gb=32.0,
    )
    env = EnvironmentClass.from_machine_info(machine)

    assert env.arch == "x86_64"
    assert env.os == "linux"
    assert env.logical_cores == 8
    assert env.memory_tier == "32gb"
    assert env.cpu_model == "intel-r"
    assert env.isa_features == ()
    assert env.name == "32gb-x86_64-linux-local"


def test_environment_class_apple_local_canonical_name() -> None:
    machine = MachineInfo(
        os="darwin",
        arch="aarch64",
        num_cpus=8,
        cpu_info="Apple M1 Pro",
        blas_backend="accelerate",
        total_ram_gb=16.0,
    )
    env = EnvironmentClass.from_machine_info(machine)

    assert env.name == "16gb-m1-local"
    assert env.cpu_model == "apple-silicon"


def test_environment_class_manual_name_override() -> None:
    machine = MachineInfo(
        os="linux",
        arch="x86_64",
        num_cpus=4,
        cpu_info="test",
        blas_backend="openblas",
        total_ram_gb=64.0,
    )
    env = EnvironmentClass.from_machine_info(machine, name_override="ci-runner-a")

    assert env.name == "ci-runner-a"
    assert env.arch == "x86_64"


def test_environment_class_attribute_accessors() -> None:
    env = EnvironmentClass(
        name="64gb-x86_64-linux-local",
        arch="x86_64",
        cpu_model="intel-r",
        logical_cores=16,
        memory_tier="64gb",
        os="linux",
    )

    assert env.canonical_name == env.name
    assert env.arch == "x86_64"
    assert env.logical_cores == 16


def test_environment_class_name_round_trip_x86() -> None:
    name = "32gb-x86_64-linux-local"
    env = EnvironmentClass.from_name(name)

    assert env.name == name
    assert env.arch == "x86_64"
    assert env.os == "linux"
    assert env.memory_tier == "32gb"


def test_environment_class_name_round_trip_m1() -> None:
    name = "16gb-m1-local"
    env = EnvironmentClass.from_name(name)

    assert env.name == name
    assert env.arch == "aarch64"
    assert env.cpu_model == "apple-silicon"
    assert env.os == "darwin"


def test_canonical_name_is_deterministic() -> None:
    first = canonical_name_from_attributes(
        arch="x86_64",
        os_name="linux",
        cpu_model="intel-r",
        logical_cores=8,
        memory_tier="32gb",
    )
    second = canonical_name_from_attributes(
        arch="x86_64",
        os_name="linux",
        cpu_model="intel-r",
        logical_cores=8,
        memory_tier="32gb",
    )
    assert first == second == "32gb-x86_64-linux-local"


def test_matches_gating_scope() -> None:
    env = EnvironmentClass(name="32gb-x86_64-linux-local")
    assert env.matches_gating_scope(
        env_class="32gb-x86_64-linux-local",
        build_profile="release",
        invocation_mechanism="pyo3",
        expected_build_profile="release",
        expected_mechanism="pyo3",
    )
    assert not env.matches_gating_scope(
        env_class="other-env",
        build_profile="release",
        invocation_mechanism="pyo3",
        expected_build_profile="release",
        expected_mechanism="pyo3",
    )


def test_from_agreed_records_accepts_structural_record_double() -> None:
    """``from_agreed_records`` accepts records from structural reader doubles."""
    from dataclasses import dataclass

    @dataclass
    class _Record:
        machine_info: MachineInfo
        run_id: str

    record = _Record(
        machine_info=MachineInfo(
            os="linux",
            arch="x86_64",
            num_cpus=8,
            cpu_info="Intel(R) Xeon(R)",
            blas_backend="mkl",
            total_ram_gb=32.0,
        ),
        run_id="run-1",
    )
    env = EnvironmentClass.from_agreed_records([record], output_path="/out")
    assert env.arch == "x86_64"
    assert env.name == "32gb-x86_64-linux-local"


def test_from_agreed_output_accepts_structural_reader_double(tmp_path) -> None:
    """``from_agreed_output`` likewise accepts a structural reader.

    The weaker contract iterates ``metadata.to_records()`` rather than addressing
    a single run, so the double must expose a ``to_records()`` accessor.
    """
    from dataclasses import dataclass

    @dataclass
    class _Record:
        machine_info: MachineInfo

    class _MetadataAccessor:
        def to_records(self) -> list[_Record]:
            return [
                _Record(
                    MachineInfo(
                        os="darwin",
                        arch="aarch64",
                        num_cpus=8,
                        cpu_info="Apple M1 Pro",
                        blas_backend="accelerate",
                        total_ram_gb=16.0,
                    )
                )
            ]

    @dataclass
    class _Reader:
        metadata: _MetadataAccessor
        output_path: str

    reader = _Reader(metadata=_MetadataAccessor(), output_path=str(tmp_path))
    env = EnvironmentClass.from_agreed_output(reader)
    assert env.name == "16gb-m1-local"


def test_as_env_reader_rejects_object_missing_metadata_and_output_path() -> None:
    """An object lacking the reader surface still raises ``TypeError``.

    The structural narrowing must still reject non-readers rather than silently
    accepting any object.
    """
    with pytest.raises(TypeError):
        EnvironmentClass.from_agreed_output(object())


def test_from_agreed_output_raises_missing_metadata_for_reader_with_no_metadata() -> (
    None
):
    """The agreed-output path likewise surfaces ``metadata is None`` as typed."""
    from dataclasses import dataclass

    from empiroar.testkit.core.run_metadata import MissingRunMetadataError

    @dataclass
    class _Reader:
        metadata: None
        output_path: str

    reader = _Reader(metadata=None, output_path="/out")
    with pytest.raises(MissingRunMetadataError):
        EnvironmentClass.from_agreed_output(reader)
