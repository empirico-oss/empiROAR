"""Asset selection helpers shared by the runner and CLI reporting."""

from __future__ import annotations

from collections.abc import Sequence

import dagster as dg

from empiroar.testkit.dagster.reporting_models import CatalogCase


def resolve_selection_tokens(select: str | None) -> set[str] | None:
    if select is None:
        return None
    tokens = {
        token.strip() for token in select.replace(",", " ").split() if token.strip()
    }
    return tokens or None


def token_matches_asset(
    token: str,
    asset_path: str,
    tags: dict[str, str],
) -> bool:
    if ":" in token and not token.endswith("*"):
        tag_key, tag_value = token.split(":", 1)
        return tags.get(tag_key) == tag_value
    if token.endswith("*"):
        prefix = token.removesuffix("*")
        if ":" in prefix:
            tag_key, tag_value = prefix.split(":", 1)
            return tags.get(tag_key, "").startswith(tag_value)
        return asset_path.startswith(prefix)
    return asset_path == token or asset_path.endswith(token)


def asset_path_matches_selection(
    asset_path: str,
    tags: dict[str, str],
    selection: set[str] | None,
) -> bool:
    if selection is None:
        return True
    return any(token_matches_asset(token, asset_path, tags) for token in selection)


def filter_cases_by_select(
    cases: Sequence[CatalogCase],
    select: str | None,
) -> list[CatalogCase]:
    selection = resolve_selection_tokens(select)
    if selection is None:
        return list(cases)
    matched: list[CatalogCase] = []
    for case in cases:
        if asset_path_matches_selection(case.asset_key, case.labels, selection):
            matched.append(case)
    return matched


def dagster_select_from_cases(cases: Sequence[CatalogCase]) -> str | None:
    """Map matched catalog cases to a Dagster CLI ``--select`` string."""
    asset_keys = [case.asset_key for case in cases]
    if not asset_keys:
        return None
    return ",".join(asset_keys)


def node_matches_selection(node: object, selection: set[str] | None) -> bool:
    if selection is None:
        return True
    for key in _node_keys(node):
        path = "/".join(key.path)
        if asset_path_matches_selection(path, node_tags(node), selection):
            return True
    return False


def node_tags(node: object) -> dict[str, str]:
    tags_by_key = getattr(node, "tags_by_key", None)
    if isinstance(tags_by_key, dict) and tags_by_key:
        first = next(iter(tags_by_key.values()), {})
        if isinstance(first, dict):
            return dict(first)
    tags = getattr(node, "tags", None)
    if isinstance(tags, dict):
        return dict(tags)
    asset_tags = getattr(node, "asset_tags", None)
    if isinstance(asset_tags, dict):
        return dict(asset_tags)
    return {}


def select_nodes_to_materialize(
    assets: Sequence[object],
    checks: Sequence[object],
    selection: set[str] | None,
) -> list[object]:
    """Return the selected assets followed by the checks that target them.

    Checks are selected *transitively* rather than matched against the selection
    themselves. An ``AssetChecksDefinition`` carries no asset keys and no tags of
    its own, so every selection token — asset path or ``key:value`` tag — misses
    it and the checks of a selected asset would silently never be materialized.
    Its target asset owns both, so membership in the selected asset keys is the
    only honest test available.
    """
    matched_assets = [
        asset for asset in assets if node_matches_selection(asset, selection)
    ]
    selected_keys = {key for asset in matched_assets for key in _node_keys(asset)}
    matched_checks = [
        check for check in checks if _check_targets_any(check, selected_keys)
    ]
    return [*matched_assets, *matched_checks]


def _check_targets_any(check: object, asset_keys: set[dg.AssetKey]) -> bool:
    check_keys = getattr(check, "check_keys", None) or ()
    return any(check_key.asset_key in asset_keys for check_key in check_keys)


def _node_keys(node: object) -> Sequence[dg.AssetKey]:
    if hasattr(node, "keys"):
        return list(getattr(node, "keys"))
    key = getattr(node, "key", None)
    if isinstance(key, dg.AssetKey):
        return [key]
    asset_key = getattr(node, "asset_key", None)
    if isinstance(asset_key, dg.AssetKey):
        return [asset_key]
    return []
