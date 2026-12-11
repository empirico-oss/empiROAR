"""Typed GWAS, WGR, meta-analysis, pheno-assoc, LD, MR, and QC result records."""

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Generic, TypeVar, overload

from empiroar.core.experimental import experimental
from empiroar.results._dataframes import ArrowDataFrameConversions
from empiroar.results.records.roar import RoarVariantRecord
from pyarrow import Table

TRecord = TypeVar(
    "TRecord",
    bound="GwasResultRecord | WgrResultRecord | MetaResultRecord | LdPairRecord | LdClumpRecord | PhenoAssocResultRecord | MrResultRecord | MrInstrumentRecord | VariantQcResultRecord | SampleQcResultRecord | RoarVariantRecord",
)


@dataclass(frozen=True, slots=True)
class VariantQcResultRecord:
    sample_set_id: str
    genetic_entity_id: str
    chrom: str
    n_het: int
    n_hom_alt: int
    n_hom_ref: int
    n_missing: int
    n_not_missing: int
    ac: int
    aaf: float
    maf: float
    mac: int
    hwe_pvalue: float | None
    het_sample_ids: list[str] | None
    hom_alt_sample_ids: list[str] | None
    missing_sample_ids: list[str] | None
    hom_ref_sample_ids: list[str] | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SampleQcResultRecord:
    sample_set_id: str
    sample_id: str
    call_rate: float | None
    n_called: int
    n_not_called: int
    n_hom_ref: int
    n_het: int
    n_hom_var: int
    n_non_ref: int
    n_singleton: int
    n_snp: int
    n_insertion: int
    n_deletion: int
    n_transition: int
    n_transversion: int
    n_star: int
    r_ti_tv: float | None
    r_het_hom_var: float | None
    r_insertion_deletion: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GwasResultRecord:
    """One GWAS association row.

    ``p_value`` is the emitted headline of the terminal test. It is ``None``
    when that value is non-finite, and when ``error_kind`` describes the
    terminal test: a Fisher salvage of a failed regression (including
    ``fisher_fallback_degenerate_null_model`` rows of work whose standard null
    fit was unusable), a Firth kind on a ``FirthRegression`` row, or
    ``firth_null_model_unavailable`` on a score or SPA row that needed Firth
    and could not get it. A finished terminal test keeps its headline when the
    kind describes a different method. A ``spa_correction_failed`` score row
    whose score p-value is below ``--spa-pthresh`` is not that case: the
    in-memory headline is non-finite, so ``p_value`` is ``None`` and the score
    number stays on ``score_p_value``. The same kind at or above that SPA
    threshold keeps the score p-value as the headline. ``--firth-threshold``
    does not decide this row. Method-specific numbers stay on
    ``score_p_value``, ``spa_p_value``, ``firth_p_value``, and ``fe_p_value``.

    ``beta``, ``odds_ratio``, and the allele counts are on ``effect_allele``.
    On ``regression_type == "SPA"``, ``beta`` is the p-matched effect and
    ``odds_ratio`` is ``exp(beta)``; ``score_beta`` and ``score_odds_ratio``
    remain ``U/V`` and ``exp(U/V)``. On a converged Firth row,
    ``standard_error`` is ``|beta| / sqrt(chi_square)`` when chi-square is
    above ``1e-8`` and that width is a positive finite float32. At or below
    that floor the row stays when the curvature standard error is positive
    and finite. An inversion above the floor that is not a positive finite
    float32 is a non-convergence: no Firth headline and no standard error.
    A non-finite curvature standard error is a non-convergence.
    A file written with ``--output-schema-allow-partial`` can leave
    ``regression_type``, ``effect_allele``, and ``error_kind`` as ``None`` on
    a row that still has ``p_value``.
    """

    genetic_entity_id: str
    phenotype_id: str
    sample_set_id: str
    chrom: str
    position: int
    effect_allele: str | None = None
    other_allele: str | None = None
    p_value: float | None = None
    score_p_value: float | None = None
    firth_p_value: float | None = None
    spa_p_value: float | None = None
    fe_p_value: float | None = None
    chi_square: float | None = None
    neg_log10_p_value: float | None = None
    error_details: str | None = None
    error_kind: str | None = None
    score_beta: float | None = None
    firth_beta: float | None = None
    score_odds_ratio: float | None = None
    firth_odds_ratio: float | None = None
    contingency_odds_ratio: float | None = None
    standard_error: float | None = None
    regression_type: str | None = None
    n_alt_cases: int | None = None
    n_alt_controls: int | None = None
    n_ref_cases: int | None = None
    n_ref_controls: int | None = None
    n_samples: int | None = None
    n_cases: int | None = None
    n_controls: int | None = None
    n_alt_alleles: int | None = None
    n_ref_alleles: int | None = None
    aaf: float | None = None
    aaf_cases: float | None = None
    aaf_controls: float | None = None
    min_cell_count: int | None = None
    n_gt_missing: int | None = None
    forced_firth: bool | None = None
    forced_firth_attempted: bool | None = None
    odds_ratio: float | None = None
    beta: float | None = None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MetaResultRecord:
    genetic_entity_id: str
    phenotype_id: str
    chrom: str
    position: int
    meta_method: str
    meta_beta: float
    meta_se: float
    meta_z: float
    meta_p_value: float
    meta_q: float
    meta_i2: float
    n_studies: int
    direction: str
    cohorts_included: str
    regression_types: str
    consistent_test_type: bool
    meta_mcc: int
    meta_mac: int
    n_samples_total: int
    n_cases_total: int
    n_controls_total: int
    n_alt_alleles_total: int
    n_ref_alleles_total: int

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WgrResultRecord:
    sample_set_id: str
    sample_id: str
    phenotype_id: str
    chrom: str
    loco_offset: float
    trait_type: str | None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LdPairRecord:
    """One in-window variant pair from a window LD report (``empiroar ld``).

    ``dprime`` is only populated for ``metrics="r2,dprime"`` runs; it is
    ``None`` for ``r2``-only outputs.

    The remaining fields are populated only for ``extended_metrics=True`` runs
    (all ``None`` otherwise): ``r_signed`` is the signed composite correlation
    (``sign(D)`` times ``sqrt(r2)``, ALT-referenced); ``dprime_signed`` is the
    signed D' (only when ``dprime`` is computed, ALT-referenced); ``phase`` is the
    minor-referenced coupled-haplotype string ``hap1/hap2`` (e.g. ``"TC/CG"``,
    PLINK ``--r2 in-phase`` parity), where the first haplotype couples the two
    minor alleles when they are positively associated; ``aaf1``/``aaf2`` are the
    per-variant original-ALT allele frequencies over the analyzed subset (MAF is
    ``min(aaf, 1 - aaf)``; the minor allele is ALT iff ``aaf <= 0.5``). See the
    LD user guide. ``index_variant`` / ``neighbor_variant`` are populated only for
    extended index-variant runs.

    Note: an **index-variant run without** ``extended_metrics=True`` still emits
    only the base columns -- ``index_variant`` / ``neighbor_variant`` are
    ``None`` -- so to collect the rows touching an index id you must match both
    position columns (``variant1 == id or variant2 == id``). Set
    ``extended_metrics=True`` to get the explicit identity columns and join on
    ``neighbor_variant`` directly.
    """

    variant1: str
    variant2: str
    r2: float
    dprime: float | None
    r_signed: float | None = None
    dprime_signed: float | None = None
    phase: str | None = None
    aaf1: float | None = None
    aaf2: float | None = None
    index_variant: str | None = None
    neighbor_variant: str | None = None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LdClumpRecord:
    """One clump lead (one row) from an LD clumping run (``empiroar ld-clump``).

    ``members`` is a comma-separated ``id(r2)`` list. The histogram counts
    assigned members in exclusive bands: ``nsig`` is ``p >= 0.05``, ``s05`` is
    ``0.01 <= p < 0.05``, ``s01`` is ``0.001 <= p < 0.01``, ``s001`` is
    ``0.0001 <= p < 0.001``, and ``s0001`` is ``p < 0.0001``. The bands do not
    nest, and ``nsig`` is not the count of members that passed ``--clump-p2``.
    ``lead_effect_size`` is populated only when the p-value source mapped an
    effect-size column (e.g. ``--parquet-effect-size-field``); it is ``None``
    otherwise.
    """

    chrom: str
    lead_variant_id: str
    lead_position: int
    lead_p_value: float
    lead_effect_size: float | None
    in_window_candidates: int
    n_clumped: int
    nsig: int
    s05: int
    s01: int
    s001: int
    s0001: int
    members: str

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocResultRecord:
    """One (predictor, response, sample_set) row from ``empiroar pheno-assoc``.

    Carries both the regression estimate for the predictor coefficient and the
    unadjusted + covariate-adjusted correlation. ``test_type`` is the model the
    response type dictated (``linear`` or ``logistic``), stamped before any fit
    runs and so present on fitted, gate-declined, and failure rows alike;
    ``estimator`` is the solver that actually produced ``beta``, and therefore
    what scale ``beta`` is on:

    ===================== ================================ ==============
    ``estimator``         ``beta`` scale                   ``odds_ratio``
    ===================== ================================ ==============
    ``logistic_irls``     log-odds                         ``exp(beta)``
    ``ols``               response units (SD if normalized) ``None``
    ``linear_probability`` probability difference          ``None``
    ===================== ================================ ==============

    The two columns are orthogonal and can legitimately disagree: a
    logistic-to-OLS fallback reports ``test_type = "logistic"`` with
    ``estimator = "linear_probability"``, because the response is still binary
    while the coefficient is not on the log-odds scale. **Stratify ``beta`` on
    ``estimator``, never on ``test_type``** -- pooling across estimators mixes
    scales. ``estimator`` is ``None`` exactly when no estimate is reported, so
    ``estimator is not None`` is equivalent to ``beta is not None``, and
    ``estimator == "logistic_irls"`` is equivalent to ``odds_ratio is not None``.
    That includes an exact-fit logistic OLS fallback: the label is
    ``logistic_ols_fallback`` and the rankable numerics, including ``estimator``,
    are null, because the linear probability model had no residual error.
    Note that with ``normalize_predictors`` a quantitative predictor's ``beta``
    is per-predictor-SD *within* an estimator; ``predictor_mean`` /
    ``predictor_sd`` are what return it to raw units.

    ``response_type`` and ``predictor_type`` report each axis's own detected type
    (``binary`` or ``quantitative``) from the same auto-detection; the
    ``n_*_cases`` / ``n_*_controls`` pairs are populated only for the binary axes.
    ``response_type`` is reported rather than inferred from ``test_type``: the two
    agree (``binary`` iff ``logistic``) only because there is exactly one
    model per response type, and a future third ``test_type`` value would break
    that. **Count response types on ``response_type``, not on ``test_type``.**

    ``fisher_p`` is populated for **every** binary-on-binary pair, independent of
    whether any correlation gate is configured and independent of the table's
    shape. It is null in exactly one case: an axis is quantitative, so there is no
    2x2 table. On a separated row the value is a location, not a measurement --
    a two-sided p on a table with an empty cell says which side that cell is on.
    With the default fallback on, that row's ``error_kind`` is
    ``logistic_ols_fallback`` (and ``error_details`` names the separation), not
    ``separation``. Filter both kinds out before reading ``fisher_p`` as
    evidence; ``error_kind`` and the four count columns are what make that
    filterable. A gate never reads the value on a separated or constant-axis row.

    ``response_mean`` / ``response_sd`` and ``predictor_mean`` / ``predictor_sd``
    are each column's pre-normalization moments over the **master** intersection
    cohort, so ``beta / predictor_sd * response_sd`` returns a fully z-scored
    ``beta`` to raw units. They are properties of the column rather than of the
    pair, so they are identical on every row that column appears in -- which is
    what keeps ``beta`` on one unit across an all-by-all matrix. A pair-specific
    (cohort-scoped) divisor would make ``beta``'s unit depend on the other axis's
    missingness.

    A row whose ``error_kind`` is ``preflight_screened`` carries the statistics
    that declined it with null estimates, meaning the pair was declined before
    fitting.

    Field order must match ``pheno_assoc_results_schema()`` in Rust: the native
    translator constructs these positionally. Identifiers lead (``response_id``
    first, since it is also the inner Hive partition key), then the headline
    estimate, then counts, provenance, and diagnostics.
    """

    response_id: str
    predictor_id: str
    sample_set_id: str
    p_value: float | None
    beta: float | None
    standard_error: float | None
    n_samples: int
    n_response_cases: int | None
    n_response_controls: int | None
    test_type: str
    # The solver that produced ``beta``, and so its scale; see the class
    # docstring's table. ``None`` exactly when no estimate is reported (a
    # gate-declined row, a failure row, or an exact-fit logistic OLS fallback),
    # which keeps this equivalent to ``beta is not None``.
    estimator: str | None
    # The response column's own detected type, from the same auto-detection that
    # produces ``predictor_type``. Not inferrable from ``test_type`` once a second
    # model exists for a binary response.
    response_type: str
    predictor_type: str
    odds_ratio: float | None
    test_statistic: float | None
    # Two-sided Fisher's exact p on the pair's unadjusted 2x2 cross-tab. Populated
    # for every binary-on-binary pair, independent of whether any preflight gate is
    # configured and of the table's shape. ``None`` in exactly one case: either axis
    # is quantitative, so no table exists. See the class docstring for the
    # separated-row interpretation caveat.
    fisher_p: float | None
    n_predictor_cases: int | None
    n_predictor_controls: int | None
    r_unadjusted: float | None
    r2_unadjusted: float | None
    p_unadjusted: float | None
    r_adjusted: float | None
    r2_adjusted: float | None
    p_adjusted: float | None
    # Master-scoped pre-normalization moments of each column, so a z-scored ``beta``
    # can be returned to raw units on either axis. Invariant across every row the
    # column appears in; see the class docstring.
    response_mean: float | None
    response_sd: float | None
    predictor_mean: float | None
    predictor_sd: float | None
    error_kind: str | None
    error_details: str | None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class MrResultRecord:
    """One (exposure, outcome, method) row from ``empiroar experimental mr``.

    **A prototype table.** Columns may be added, renamed, or removed without a
    deprecation cycle -- see ``empiroar-experimental``'s crate docs.

    ``beta`` is the causal effect of ``exposure_id`` on ``outcome_id`` per unit of
    the exposure, on whatever scale the source GWAS betas were on. The pair is
    *ordered*: the row for the reverse direction is a separate row, and the two are
    not reciprocals of each other in general.

    ``error_kind`` alone does not tell you whether the fit succeeded. A row can
    carry both an estimate and an ``error_kind`` -- that is the *caveat* case, e.g.
    ``weak_instruments``, where the estimate exists and the caller is being told
    something about it. **Use ``beta is not None`` as the discriminator**, not
    ``error_kind is None``. When several caveats apply, the kinds are comma-joined,
    as ``environment_ids`` joins its list.

    ``n_instruments_supplied`` versus ``n_instruments_used`` is the reconciliation
    the per-instrument table exists to explain: a method that performs its own
    invalid-instrument selection reports fewer used than supplied, and
    ``MrInstrumentsResults`` says which variants and why.

    ``n_exposures`` is 1 for a univariable fit and larger for a multivariable one,
    which emits one row per exposure each carrying the same count -- so a reader can
    tell a univariable estimate from one exposure of a joint fit.

    Most diagnostic columns are method-specific and ``None`` for methods that do not
    report them: ``heterogeneity_*`` and ``i_squared`` come from IVW-family fits,
    ``egger_*`` from MR-Egger, ``eills_*`` from the invariance-based estimator, and
    ``iterations`` / ``converged`` only from iterative ones. Currently ``ivw_fe`` is the
    only registered method, so the rest are structurally present and unpopulated.
    """

    outcome_id: str
    exposure_id: str
    method_id: str
    analysis_type: str
    n_exposures: int
    environment_ids: str
    n_environments: int
    beta: float | None
    standard_error: float | None
    z: float | None
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    n_instruments_supplied: int
    n_instruments_used: int
    heterogeneity_q: float | None
    heterogeneity_p: float | None
    i_squared: float | None
    egger_intercept: float | None
    egger_intercept_se: float | None
    egger_intercept_p: float | None
    mean_f_statistic: float | None
    converged: bool | None
    iterations: int | None
    n_invalid_instruments: int | None
    bootstrap_replicates: int | None
    eills_gamma: float | None
    eills_lambda: float | None
    error_kind: str | None
    error_details: str | None

    @property
    def has_estimate(self) -> bool:
        """Whether the fit produced an estimate.

        The discriminator between a failure and a caveat, since both can populate
        ``error_kind``.
        """
        return self.beta is not None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class MrInstrumentRecord:
    """One variant's contribution to one (exposure, outcome) pair.

    **A prototype table**, as for :class:`MrResultRecord`.

    Every candidate variant appears, selected or not, which is what makes an
    estimate auditable: ``selected`` says whether it was weighted and
    ``exclusion_reason`` says why not. An estimate whose instrument count cannot be
    reconciled against this table is the failure mode the analysis is built to
    avoid, so absence of a row is never how an exclusion is reported.

    ``effect_allele`` and ``other_allele`` are the **harmonized** orientation -- the
    common allele both sides' betas were aligned onto -- so ``beta_exposure`` and
    ``beta_outcome`` are directly comparable. ``allele_flipped`` means the
    harmonized effect allele is not the variant's ALT, which is exactly the
    condition under which that variant's row and column in an LD matrix must be
    negated. It is written out so an LD orientation can be *checked* against it
    rather than assumed: a disagreement there produces a plausible wrong causal
    estimate rather than an error.

    ``eaf_*`` and ``p_value_*`` are stated in the same harmonized orientation as the
    betas, not in whichever orientation the source dataset used.

    ``wald_ratio`` is the per-variant estimate ``beta_outcome / beta_exposure`` and
    ``weight`` its inverse-variance weight, so a caller can reproduce the pooled
    estimate or plot the instrument cloud. ``leave_one_out_beta`` is the pooled
    estimate recomputed without this variant, which is how a single dominating
    instrument becomes visible.
    """

    outcome_id: str
    exposure_id: str
    variant_id: str
    chrom: str
    position: int
    effect_allele: str
    other_allele: str
    allele_flipped: bool
    beta_exposure: float | None
    se_exposure: float | None
    p_value_exposure: float | None
    beta_outcome: float | None
    se_outcome: float | None
    p_value_outcome: float | None
    eaf_exposure: float | None
    eaf_outcome: float | None
    weight: float | None
    f_statistic: float | None
    wald_ratio: float | None
    leave_one_out_beta: float | None
    selected: bool
    exclusion_reason: str | None
    exclusion_detail: str | None

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResultSet(ArrowDataFrameConversions, Generic[TRecord]):
    """Materialized records, convertible with ``to_pandas`` and ``to_polars``.

    There is no ``to_pyspark``: build a Spark DataFrame from the accessor that
    produced the set, or from ``to_pandas()`` with ``spark.createDataFrame``.
    Polars' ``lazy=True`` wraps the already-materialized table.
    """

    records: list[TRecord]

    @classmethod
    def union(cls, result_sets: Iterable["ResultSet[TRecord]"]) -> "ResultSet[TRecord]":
        """Combine result sets into one by ordered concatenation.

        The empty iterable is the identity: a read that produced no
        batches — a recorded-empty run, or a filter that matches no rows —
        materializes through ``take`` as an empty ``ResultSet`` rather than
        failing. Records are concatenated in input order and are never
        deduplicated (a record appearing in two inputs appears twice).

        Args:
            result_sets: Result sets to concatenate, in order. May be a
                generator; ``take`` passes one set per Arrow batch, so the
                inputs are consumed in a single linear pass rather than by
                repeated pairwise merges.

        Returns:
            A ``ResultSet`` holding every input's records in input order;
            empty when there are no inputs or every input is empty.
        """
        # Single extend pass rather than reduce(merge): reduce would rebuild
        # the accumulated list once per batch (quadratic in batch count) and
        # has no empty identity for the zero-batch case.
        records: list[TRecord] = []
        for result_set in result_sets:
            records.extend(result_set.records)
        return ResultSet(records=records)

    def __iter__(self) -> Iterator[TRecord]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    @overload
    def __getitem__(self, index: int) -> TRecord: ...

    @overload
    def __getitem__(self, index: slice) -> list[TRecord]: ...

    def __getitem__(self, index: int | slice) -> TRecord | list[TRecord]:
        return self.records[index]

    def count_rows(self) -> int:
        return len(self.records)

    def to_dicts(self) -> list[dict[str, object]]:
        return [record.to_dict() for record in self.records]

    def merge(self, other: "ResultSet[TRecord]") -> "ResultSet[TRecord]":
        return ResultSet(records=self.records + other.records)

    def _empiroar_arrow_table_for_integrations(
        self,
        limit: int | None = None,
    ) -> Table:
        rows = self.records if limit is None else self.records[:limit]
        return Table.from_pylist([r.to_dict() for r in rows])
