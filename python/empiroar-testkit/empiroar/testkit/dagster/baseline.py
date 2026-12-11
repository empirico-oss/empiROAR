"""Delta-backed baseline registry."""

from __future__ import annotations

import dagster as dg
from upath import UPath

from empiroar.testkit.core.interfaces import (
    BaselineKind,
    BaselineRecord,
    BaselineRegistry,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.utils import now_iso_utc
from empiroar.testkit.settings import get_settings


class DeltaBaselineRegistry(dg.ConfigurableResource):
    """Reads and writes blessed baseline pointers via the baselines Delta table."""

    history_store: DeltaHistoryStore

    def promote(self, baseline: BaselineRecord) -> None:
        self.history_store.upsert_baseline(baseline)

    def resolve(
        self,
        *,
        asset_key: str,
        env_class: str,
        build_profile: str,
        kind: BaselineKind,
    ) -> BaselineRecord | None:
        return self.history_store.blessed_baseline(
            asset_key=asset_key,
            env_class=env_class,
            build_profile=build_profile,
            kind=kind,
        )


def baseline_record_from_handle(
    *,
    asset_key: str,
    env_class: str,
    build_profile: str,
    kind: BaselineKind,
    blessed_run_id: str,
    output_handle: str,
    commit: str = "",
    invocation_mechanism: str = "pyo3",
    datasets: dict[str, str] | None = None,
    tolerances: dict[str, float] | None = None,
    promoted_at: str | None = None,
) -> BaselineRecord:
    return BaselineRecord(
        asset_key=asset_key,
        env_class=env_class,
        build_profile=build_profile,
        kind=kind,
        blessed_run_id=blessed_run_id,
        output_handle=output_handle,
        commit=commit,
        invocation_mechanism=invocation_mechanism,
        datasets=datasets or {},
        tolerances=tolerances or {},
        promoted_at=promoted_at or now_iso_utc(),
    )


def satisfies_baseline_registry(candidate: object) -> bool:
    return isinstance(candidate, BaselineRegistry) or (
        callable(getattr(candidate, "promote", None))
        and callable(getattr(candidate, "resolve", None))
    )


def default_history_root() -> UPath:
    history_root = get_settings().paths.history_store_root
    assert history_root is not None, "History store root path must be set"
    return history_root
