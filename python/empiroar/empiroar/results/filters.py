"""Composable partition predicates for empiroar result datasets."""

from dataclasses import dataclass

from pyarrow.dataset import field, Expression

_CHROM = "chrom"
_PHENOTYPE_ID = "phenotype_id"
_SAMPLE_SET_ID = "sample_set_id"
_OUTCOME_ID = "outcome_id"


@dataclass(frozen=True, slots=True)
class Filter:
    """Opaque filter value; compiles to PyArrow only at the engine boundary."""

    _expression: Expression

    def __and__(self, other: "Filter") -> "Filter":
        if not isinstance(other, Filter):
            return NotImplemented
        return _wrap(self._expression & other._expression)

    def __or__(self, other: "Filter") -> "Filter":
        if not isinstance(other, Filter):
            return NotImplemented
        return _wrap(self._expression | other._expression)

    def __invert__(self) -> "Filter":
        return _wrap(~self._expression)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Filter):
            return NotImplemented
        return str(self._expression) == str(other._expression)

    def __hash__(self) -> int:
        return hash(self._expression)

    def __repr__(self) -> str:
        return f"Filter({self._expression!r})"


def _wrap(expr: Expression) -> Filter:
    return Filter(_expression=expr)


def phenotypes(*phenotype_id: str) -> Filter:
    if not phenotype_id:
        msg = "phenotypes() requires at least one phenotype_id"
        raise ValueError(msg)
    return _wrap(field(_PHENOTYPE_ID).isin(phenotype_id))


def chroms(*chrom: str) -> Filter:
    if not chrom:
        msg = "chroms() requires at least one chrom value"
        raise ValueError(msg)
    return _wrap(field(_CHROM).isin(chrom))


def sample_sets(*sample_set_id: str) -> Filter:
    if not sample_set_id:
        msg = "sample_sets() requires at least one sample_set_id"
        raise ValueError(msg)
    return _wrap(field(_SAMPLE_SET_ID).isin(sample_set_id))


def sample_set(sample_set_id: str) -> Filter:
    return sample_sets(sample_set_id)


def outcomes(*outcome_id: str) -> Filter:
    """Restrict to these outcome traits (``empiroar experimental mr`` output).

    ``outcome_id`` is the Hive partition column of both MR tables, so this prunes
    whole directories rather than filtering rows.

    There is deliberately no ``exposures()`` counterpart: ``exposure_id`` is a
    **file** column, not a partition, so restricting on it still reads every
    partition. That asymmetry is the read-side cost of keeping the directory count
    O(K) in traits instead of O(K squared) in pairs -- filter exposures on the
    records instead.
    """
    if not outcome_id:
        msg = "outcomes() requires at least one outcome_id"
        raise ValueError(msg)
    return _wrap(field(_OUTCOME_ID).isin(outcome_id))


def outcome(outcome_id: str) -> Filter:
    return outcomes(outcome_id)


def and_(*predicates: Filter) -> Filter:
    if not predicates:
        msg = "and_() requires at least one filter"
        raise ValueError(msg)
    combined = predicates[0]._expression
    for predicate in predicates[1:]:
        combined = combined & predicate._expression
    return _wrap(combined)


def or_(*predicates: Filter) -> Filter:
    if not predicates:
        msg = "or_() requires at least one filter"
        raise ValueError(msg)
    combined = predicates[0]._expression
    for predicate in predicates[1:]:
        combined = combined | predicate._expression
    return _wrap(combined)


def not_(predicate: Filter) -> Filter:
    return _wrap(~predicate._expression)
