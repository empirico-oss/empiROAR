"""The Python-side gate on `empiroar-experimental` surfaces.

The Rust boundary is a cargo feature, and `pyo3-empiroar` must ship it on by
default because cargo features do not reach a wheel installer. These tests pin what
replaces it on the Python side: a policy read from the environment, applied at the
entry points every caller funnels through.
"""

from __future__ import annotations

import warnings

import pytest

from empiroar.core.warnings import EmpiroarWarning
from empiroar.core.experimental import (
    DEFAULT_POLICY,
    POLICY_ENV,
    ExperimentalDeniedError,
    ExperimentalInfo,
    ExperimentalWarning,
    experimental,
    experimental_info,
    experimental_policy,
    is_experimental,
    require_experimental,
)


@pytest.fixture(autouse=True)
def _unset_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from an unconfigured environment.

    Otherwise a developer with `EMPIROAR_EXPERIMENTAL` exported would silently
    change what these assertions mean.
    """
    monkeypatch.delenv(POLICY_ENV, raising=False)


class TestPolicyResolution:
    def test_default_is_warn_when_unset(self) -> None:
        assert experimental_policy() == "warn"
        assert DEFAULT_POLICY == "warn"

    def test_empty_string_falls_back_to_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An exported-but-empty variable is how a shell unsets in practice."""
        monkeypatch.setenv(POLICY_ENV, "")
        assert experimental_policy() == "warn"

    @pytest.mark.parametrize("policy", ["allow", "warn", "deny"])
    def test_each_policy_round_trips(
        self, monkeypatch: pytest.MonkeyPatch, policy: str
    ) -> None:
        monkeypatch.setenv(POLICY_ENV, policy)
        assert experimental_policy() == policy

    @pytest.mark.parametrize("raw", ["DENY", " deny ", "Allow", "WARN"])
    def test_case_and_surrounding_space_are_tolerated(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        monkeypatch.setenv(POLICY_ENV, raw)
        assert experimental_policy() == raw.strip().lower()

    @pytest.mark.parametrize("raw", ["denny", "off", "true", "1", "forbid"])
    def test_an_unrecognized_value_raises_rather_than_failing_open(
        self, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        """Somebody who misspelled `deny` wants a hard gate.

        Falling back to the `warn` default would hand them the opposite of what
        they asked for, and silently.
        """
        monkeypatch.setenv(POLICY_ENV, raw)
        with pytest.raises(ValueError, match="not a recognized policy"):
            experimental_policy()


class TestRequireExperimental:
    def test_warns_by_default_and_names_the_surface(self) -> None:
        with pytest.warns(ExperimentalWarning, match="MrResults is experimental"):
            require_experimental("MrResults")

    def test_the_warning_says_how_to_silence_and_how_to_forbid(self) -> None:
        with pytest.warns(ExperimentalWarning) as caught:
            require_experimental("MrResults")
        message = str(caught[0].message)
        assert f"{POLICY_ENV}=allow" in message
        assert f"{POLICY_ENV}=deny" in message

    def test_allow_is_silent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(POLICY_ENV, "allow")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            require_experimental("MrResults")

    def test_deny_raises_and_names_the_surface(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(
            ExperimentalDeniedError, match="MrResults is an experimental"
        ):
            require_experimental("MrResults")


class TestWarningCategory:
    def test_derives_from_the_empiroar_base_which_is_warning_direct(self) -> None:
        """Not a deprecation category, and deliberately not a `UserWarning` either.

        Deprecation categories are hidden by default outside `__main__`, which would
        make this gate invisible in the library and pipeline code that most needs to
        see it. `UserWarning` is visible but crowded: a blanket
        `simplefilter("ignore", UserWarning)` would swallow this gate as collateral.
        Sitting outside that subtree means suppressing it takes naming it.
        """
        assert ExperimentalWarning.__mro__[:3] == (
            ExperimentalWarning,
            EmpiroarWarning,
            Warning,
        )
        for category in (UserWarning, DeprecationWarning, PendingDeprecationWarning):
            assert not issubclass(ExperimentalWarning, category)
            assert not issubclass(EmpiroarWarning, category)

    def test_filtering_the_base_silences_the_gate(self) -> None:
        """The reason the base exists: one name quiets everything empiroar raises."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            warnings.simplefilter("default")
            warnings.filterwarnings("ignore", category=EmpiroarWarning)
            require_experimental("MrResults")
        assert caught == []

    def test_the_base_is_reachable_from_both_public_namespaces(self) -> None:
        """`empiroar.core` for general use, `empiroar.experimental` for the gate docs."""
        import empiroar.core as core
        import empiroar.experimental as experimental

        assert core.EmpiroarWarning is EmpiroarWarning
        assert experimental.EmpiroarWarning is EmpiroarWarning

    def test_a_blanket_user_warning_filter_does_not_silence_the_gate(self) -> None:
        """The property the base class was chosen for, asserted directly."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            warnings.simplefilter("default")
            warnings.simplefilter("ignore", UserWarning)
            require_experimental("MrResults")
        assert len(caught) == 1
        assert caught[0].category is ExperimentalWarning

    def test_naming_the_category_does_silence_the_gate(self) -> None:
        """The counterpart: suppression works, it just has to be deliberate."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            warnings.simplefilter("default")
            warnings.filterwarnings("ignore", category=ExperimentalWarning)
            require_experimental("MrResults")
        assert caught == []

    def test_is_visible_under_python_default_filters(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            warnings.simplefilter("default")
            require_experimental("MrResults")
        assert len(caught) == 1
        assert caught[0].category is ExperimentalWarning


class TestGatedEntryPoints:
    """The gate must sit ahead of the work, at every funnel.

    Each case passes a deliberately invalid argument under `deny`: the gate is
    the first statement, so `ExperimentalDeniedError` proves it ran before the
    argument was ever looked at. A `TypeError` or `AttributeError` here would
    mean the gate is too late to be a gate.
    """

    def test_mr_tool_run_is_not_gated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No MR runtime experimental gate on `Tool.run`.

        The pre-migration `run_mr` wrapper carried the gate; the typed run
        surface deliberately does not, so a `deny` policy must let the call
        proceed to the config check. `TypeError` proves the gate is gone --
        an `ExperimentalDeniedError` here would mean it crept back on.
        """
        from empiroar.core import MrConfig

        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(TypeError, match="accepts configs of type MrConfig"):
            MrConfig.tool().run(None)  # type: ignore[arg-type]

    def test_mr_results_reader_is_gated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from empiroar.results import MrResults

        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(ExperimentalDeniedError, match="MrResults"):
            MrResults(None)  # type: ignore[arg-type]

    def test_mr_instruments_reader_is_gated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from empiroar.results import MrInstrumentsResults

        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(ExperimentalDeniedError, match="MrInstrumentsResults"):
            MrInstrumentsResults(None)  # type: ignore[arg-type]

    def test_a_stable_surface_is_not_gated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`deny` must forbid prototypes only, never the stable commands."""
        from empiroar.core import GwasConfig

        monkeypatch.setenv(POLICY_ENV, "deny")
        assert GwasConfig("genotypes.roar", "pheno.tsv", "out") is not None


class TestExperimentalNamespace:
    """`empiroar.experimental` mirrors Rust's `empiroar::experimental`."""

    def test_causal_inference_re_exports_the_same_objects(self) -> None:
        """A path, not a copy: divergence here would be two APIs to maintain."""
        from empiroar.core import (
            MrConfig,
            PairwiseMrCounts,
        )
        from empiroar.experimental import causal_inference
        from empiroar.results import MrInstrumentsResults, MrResults

        assert causal_inference.MrConfig is MrConfig
        assert causal_inference.PairwiseMrCounts is PairwiseMrCounts
        assert causal_inference.MrResults is MrResults
        assert causal_inference.MrInstrumentsResults is MrInstrumentsResults

    def test_all_names_resolve(self) -> None:
        import empiroar.experimental as experimental
        from empiroar.experimental import (
            causal_inference,
            finemap,
            gwas_filter,
            hail_filter,
            multicombo,
        )

        for module in (
            experimental,
            causal_inference,
            finemap,
            gwas_filter,
            hail_filter,
            multicombo,
        ):
            for name in module.__all__:
                assert hasattr(module, name), f"{module.__name__}.{name}"

    def test_the_package_exposes_the_policy_controls(self) -> None:
        """So a caller needs one import to both reach and govern the prototypes."""
        import empiroar.experimental as experimental

        assert experimental.experimental_policy is experimental_policy
        assert experimental.ExperimentalWarning is ExperimentalWarning
        assert experimental.ExperimentalDeniedError is ExperimentalDeniedError

    def test_importing_the_namespace_does_not_itself_trip_the_gate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The gate is on use, not on import.

        Import-time denial would make the namespace unimportable under `deny` and
        so make the policy undiscoverable from it.
        """
        import importlib

        monkeypatch.setenv(POLICY_ENV, "deny")
        importlib.reload(importlib.import_module("empiroar.experimental"))


class TestExperimentalDecorator:
    """`@experimental` must mark and gate in one act, so the two cannot drift."""

    def test_marks_and_gates_a_function(self) -> None:
        @experimental
        def prototype() -> int:
            return 7

        assert is_experimental(prototype)
        with pytest.warns(ExperimentalWarning, match="prototype is experimental"):
            assert prototype() == 7

    def test_marks_and_gates_a_class_via_init(self) -> None:
        @experimental
        class Prototype:
            def __init__(self, value: int) -> None:
                self.value = value

        assert is_experimental(Prototype)
        with pytest.warns(ExperimentalWarning, match="Prototype is experimental"):
            assert Prototype(3).value == 3

    def test_a_class_factory_inherits_the_gate(self) -> None:
        """Gating `__init__` is what makes every classmethod constructor covered."""

        @experimental
        class Prototype:
            def __init__(self, value: int) -> None:
                self.value = value

            @classmethod
            def build(cls) -> "Prototype":
                return cls(1)

        with pytest.warns(ExperimentalWarning):
            assert Prototype.build().value == 1

    def test_emit_runtime_warning_false_marks_without_warning(self) -> None:
        """For a payload built inside an already-gated call: discoverable, silent."""

        @experimental(emit_runtime_warning=False)
        class Payload:
            def __init__(self) -> None:
                pass

        assert is_experimental(Payload)
        info = experimental_info(Payload)
        assert info is not None and info.warns is False
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Payload()

    def test_records_surface_and_reason(self) -> None:
        @experimental(surface="custom.name", reason="because")
        def prototype() -> None: ...

        assert experimental_info(prototype) == ExperimentalInfo(
            surface="custom.name", reason="because", warns=True
        )
        with pytest.warns(ExperimentalWarning, match="custom.name is experimental"):
            prototype()

    def test_the_gate_still_honours_deny(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @experimental
        def prototype() -> None: ...

        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(ExperimentalDeniedError):
            prototype()

    def test_preserves_identity_metadata(self) -> None:
        """`functools.wraps`, so a decorated surface still documents itself."""

        @experimental
        def prototype() -> None:
            """Docstring survives."""

        assert prototype.__name__ == "prototype"
        assert prototype.__doc__ == "Docstring survives."

    def test_rejects_a_non_callable_when_it_would_gate_it(self) -> None:
        with pytest.raises(TypeError, match="expects a function or class"):
            experimental(42)


class TestIntrospection:
    """The point of marking: assert the experimental set, don't track it in a comment."""

    def test_the_marked_set_is_exactly_the_mr_surface(self) -> None:
        """Scans the preferred import path too, not just the flat modules.

        Scanning only `core` and `results` missed `PairwiseMrCounts`, which reaches
        callers through `causal_inference` alone -- so a test named for the whole
        marked set was not covering the namespace the docs tell people to use.

        The Rust-defined payload class (`PairwiseMrCounts`) is marked at its
        publication site in `core/__init__.py`, same as `MrConfig`. The
        `MrSummary` projection is not in the set: its counts live in the
        envelope's `PairwiseMrCounts` record. The former `run_mr` wrapper, the
        one gated funnel on the run side, no longer exists, and `Tool.run`
        stays ungated, so no run entry point appears in the set.
        """
        from empiroar import core, results
        from empiroar.experimental import (
            causal_inference,
            finemap,
            gwas_filter,
            hail_filter,
            multicombo,
        )

        expected = {
            "BurdenConfig",
            "FinemapSusiexConfig",
            "SusiexResults",
            "SusiexRunMetadata",
            "GwasFilterConfig",
            "HailFilterConfig",
            "GwasFilterResults",
            "GwasFilterRunMetadata",
            "MrConfig",
            "MrInstrumentRecord",
            "MrInstrumentsResults",
            "MrResultRecord",
            "MrResults",
            "MulticomboConfig",
            "MulticomboResults",
            "MulticomboRunMetadata",
            "PairwiseMrCounts",
            "PairwiseMrRunMetadata",
            "SampleConfig",
        }
        marked = {
            name
            for module in (
                core,
                results,
                causal_inference,
                finemap,
                gwas_filter,
                hail_filter,
                multicombo,
            )
            for name in module.__all__
            if is_experimental(getattr(module, name))
        }
        assert marked == expected

    def test_every_name_in_the_experimental_namespace_is_marked(self) -> None:
        """Nothing unmarked may sit in `causal_inference`: the path asserts the status."""
        from empiroar.experimental import causal_inference

        unmarked = [
            name
            for name in causal_inference.__all__
            if not is_experimental(getattr(causal_inference, name))
        ]
        assert unmarked == []

    def test_pairwise_mr_counts_is_one_marked_definition(self) -> None:
        """One `PairwiseMrCounts`: the native record, on every import path.

        The metadata-side dataclass duplicate was consolidated into the PyO3
        value class (the summaries-to-metadata refactor), so `is_experimental`
        cannot diverge by import path: `empiroar.core`, the metadata records,
        and `empiroar.experimental.causal_inference` all resolve the same
        marked object.
        """
        from empiroar.core import PairwiseMrCounts
        from empiroar.experimental import causal_inference
        from empiroar.results.records.metadata import (
            PairwiseMrCounts as metadata_counts,
        )

        assert metadata_counts is PairwiseMrCounts
        assert causal_inference.PairwiseMrCounts is PairwiseMrCounts
        assert is_experimental(PairwiseMrCounts)

    def test_no_stable_surface_is_marked(self) -> None:
        from empiroar.core import GwasConfig, Tool, tool_by_name
        from empiroar.results import GwasResults, WgrResults

        for obj in (
            GwasConfig,
            GwasConfig.tool(),
            Tool,
            tool_by_name("gwas"),
            GwasResults,
            WgrResults,
        ):
            assert not is_experimental(obj)

    def test_every_warning_surface_actually_warns(self) -> None:
        """`warns=True` is a claim; the entry points must honour it.

        The gated MR entry points are the readers; `Tool.run` itself is
        deliberately ungated, so no run surface claims a warning.
        """
        from empiroar.results import MrInstrumentsResults, MrResults

        for obj in (MrResults, MrInstrumentsResults):
            info = experimental_info(obj)
            assert info is not None and info.warns is True

    def test_an_unmarked_object_reports_nothing(self) -> None:
        assert experimental_info(int) is None
        assert not is_experimental(int)

    def test_a_subclass_is_not_marked_on_its_parent_behalf(self) -> None:
        """Own-namespace lookup: inheriting a prototype base is a real question."""

        @experimental(emit_runtime_warning=False)
        class Parent:
            pass

        class Child(Parent):
            pass

        assert is_experimental(Parent)
        assert not is_experimental(Child)


class TestNamespaceHygiene:
    def test_the_core_experimental_submodule_is_not_shadowed(self) -> None:
        """`empiroar.core.experimental` must stay the module, not the decorator.

        Regression: `core/__init__.py` needs the decorator to mark the Rust-defined
        `MrConfig`, and importing it under its bare name rebound the package
        attribute from the submodule to the function -- which silently broke
        `import empiroar.core.experimental as m`. The import there is aliased.
        """
        import types

        import empiroar.core
        import empiroar.core.experimental as submodule

        assert isinstance(empiroar.core.experimental, types.ModuleType)
        assert submodule.__name__ == "empiroar.core.experimental"

    def test_the_decorator_is_reachable_where_it_is_documented(self) -> None:
        import empiroar.experimental
        from empiroar.core.experimental import experimental as from_module

        assert empiroar.experimental.experimental is from_module

    def test_marking_mr_config_survived_the_aliasing(self) -> None:
        """The one surface that has no Python definition site to decorate."""
        from empiroar.core import MrConfig

        assert is_experimental(MrConfig)
        info = experimental_info(MrConfig)
        assert info is not None and info.warns is False


class TestErrorHierarchy:
    """`ExperimentalDeniedError` mirrors the warning's shape: derived from the base."""

    def test_derives_from_the_library_error_base(self) -> None:
        from empiroar.core import EmpiroarError

        assert issubclass(ExperimentalDeniedError, EmpiroarError)

    def test_remains_a_runtime_error_for_existing_callers(self) -> None:
        """`EmpiroarError` is a `RuntimeError`, so the re-base broke no caller."""
        assert issubclass(ExperimentalDeniedError, RuntimeError)

    def test_a_policy_refusal_is_catchable_as_an_empiroar_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from empiroar.core import EmpiroarError

        monkeypatch.setenv(POLICY_ENV, "deny")
        with pytest.raises(EmpiroarError):
            require_experimental("MrResults")
