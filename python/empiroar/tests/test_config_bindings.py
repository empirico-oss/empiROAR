"""Unit tests for PyO3 config types exposed as Python classes."""

from __future__ import annotations

import json
import pathlib
import pickle
import subprocess
import sys
import textwrap
import warnings
from typing import Any

import pytest
from empiroar.core import (
    BurdenConfig,
    ConvertConfig,
    GwasConditionalConfig,
    GwasConditionalLociConfig,
    GwasConfig,
    KingConfig,
    MetaConfig,
    MrConfig,
    PhenoAssocConfig,
    SampleConfig,
    SampleQcConfig,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
)
from empiroar.core import _empiroar as _ext


def test_min_cohorts_zero_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="meta min-cohorts must be at least 1"):
        MetaConfig("/gwas", "/out", min_cohorts=0)
    with pytest.raises(ValueError, match="meta min-cohorts must be at least 1"):
        GwasConfig("/g", "/p", "/o", meta_min_cohorts=0)
    assert MetaConfig("/gwas", "/out", min_cohorts=1).min_cohorts == 1
    assert GwasConfig("/g", "/p", "/o", meta_min_cohorts=1).meta_min_cohorts == 1


def test_deprecated_keyword_and_getter_warn() -> None:
    gwas_config = getattr(_ext, "GwasConfig")
    with pytest.warns(DeprecationWarning, match="removal in 0.3.0"):
        cfg = gwas_config(
            genetic_data_path="/g",
            phenotype_data_path="/p",
            output_path="/o",
        )
    with pytest.warns(DeprecationWarning, match="use genetic_data"):
        assert getattr(cfg, "genetic_data_path") == "/g"


def test_deprecated_and_canonical_keyword_is_ambiguous() -> None:
    gwas_config = getattr(_ext, "GwasConfig")
    with pytest.raises(TypeError, match="canonical 'genetic_data'.*deprecated"):
        gwas_config("/g", "/p", "/o", genetic_data_path="/old")


def test_reserved_convert_from_alias_warns_gets_and_conflicts() -> None:
    convert_config = getattr(_ext, "ConvertConfig")
    with pytest.warns(DeprecationWarning, match="use from"):
        cfg = convert_config("/out", input_format="roar")
    assert getattr(cfg, "from") == "roar"
    with pytest.raises(TypeError, match="canonical 'from'.*deprecated"):
        convert_config("/out", **{"input_format": "roar", "from": "plink"})


def test_retired_notes_keyword_is_rejected() -> None:
    """`notes` duplicated `description`; the annotation keywords are
    `run_id`, `description` and `tags`."""
    with pytest.raises(TypeError, match="notes"):
        GwasConfig("/g", "/p", "/o", notes="x")  # type: ignore[call-arg]
    assert not hasattr(GwasConfig("/g", "/p", "/o"), "notes")


def test_wgr_config_accepts_list_file_and_rejects_empty_selection() -> None:
    cfg = WgrConfig("/g", "/p", "/c", "/o", phenotype_list="/traits")
    assert cfg.phenotypes is None
    with pytest.raises(ValueError, match="Provide phenotypes or phenotype_list_file"):
        WgrConfig("/g", "/p", "/c", "/o", phenotypes=[])


def test_wgr_variants_is_one_source_string() -> None:
    """A prune path is one source. Commas belong to the path, not a list split."""
    cfg = WgrConfig(
        "/g",
        "/p",
        "/c",
        "/o",
        phenotypes=["y"],
        variants="prune_out/sample_set_id=eur,extra",
    )
    assert cfg.variants == "prune_out/sample_set_id=eur,extra"
    tokens = cfg.to_cli_tokens()
    assert tokens[tokens.index("--variants") + 1] == (
        "prune_out/sample_set_id=eur,extra"
    )
    assert WgrConfig(**cfg.to_dict()).variants == cfg.variants


def test_wgr_run_refuses_variants_with_variant_list(tmp_path: pathlib.Path) -> None:
    """`variant_list` would replace `variants` in every cohort, so the pair is refused."""
    # Preflight installs WGR's BLAS policy even when validation fails. On macOS
    # it conflicts with the policy used by GWAS and pheno-assoc in this suite.
    script = textwrap.dedent(
        """
        import pytest
        from empiroar.core import EmpiroarError, WgrConfig

        cfg = WgrConfig(
            "g",
            "p",
            "c",
            "o",
            phenotypes=["y"],
            variants="prune.in",
            variant_list="candidates.txt",
            no_log=True,
            threads=1,
        )
        with pytest.raises(
            EmpiroarError, match="--variants cannot be combined with --variant-list"
        ):
            cfg.run()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_wgr_parameter_report_refuses_variants_with_variant_list() -> None:
    cfg = WgrConfig(
        "/g",
        "/p",
        "/c",
        "/o",
        phenotypes=["y"],
        variants="prune.in",
        variant_list="candidates.txt",
    )
    with pytest.raises(
        ValueError, match="--variants cannot be combined with --variant-list"
    ) as refused:
        cfg.parameter_report()
    assert "Drop --variants" in str(refused.value)


def test_wgr_parameter_report_accepts_variants_with_a_per_cohort_override(
    tmp_path: pathlib.Path,
) -> None:
    variant_list = tmp_path / "eur_candidates.txt"
    variant_list.write_text("v3\nv4\n")
    cfg = WgrConfig(
        "/g",
        "/p",
        "/c",
        "/o",
        phenotypes=["y"],
        variants="prune.in",
        variant_list_override={"EUR": str(variant_list)},
    )
    report = {entry["name"]: entry for entry in cfg.parameter_report()}
    assert report["variants"]["value"] == "prune.in"
    assert report["variant_list_override"]["value"] == {"EUR": str(variant_list)}


GATE_TERMS = (
    "correlation_gate_adjusted_p",
    "correlation_gate_unadjusted_p",
    "correlation_gate_fisher_p",
)


def _pheno_assoc_config(**overrides: object) -> PhenoAssocConfig:
    return PhenoAssocConfig("/predictors", "/responses", "/out", **overrides)  # type: ignore[arg-type]


def test_pheno_assoc_gate_terms_default_to_off_and_are_independent() -> None:
    defaults = _pheno_assoc_config()
    assert all(getattr(defaults, term) is None for term in GATE_TERMS)
    adjusted = _pheno_assoc_config(correlation_gate_adjusted_p=0.1)
    assert adjusted.correlation_gate_adjusted_p == 0.1
    assert adjusted.correlation_gate_unadjusted_p is None
    assert adjusted.correlation_gate_fisher_p is None


@pytest.mark.parametrize("term", GATE_TERMS)
@pytest.mark.parametrize("threshold", [0.1, 0.5, 1.0])
def test_pheno_assoc_gate_terms_accept_a_probability(
    term: str, threshold: float
) -> None:
    assert getattr(_pheno_assoc_config(**{term: threshold}), term) == threshold


@pytest.mark.parametrize("term", GATE_TERMS)
@pytest.mark.parametrize("bad", [0.0, -0.5, 1.0001, float("nan"), float("inf")])
def test_pheno_assoc_gate_terms_reject_a_non_probability(term: str, bad: float) -> None:
    with pytest.raises(ValueError, match=term):
        _pheno_assoc_config(**{term: bad})


def test_pheno_assoc_output_min_p_still_rejects_one() -> None:
    with pytest.raises(ValueError, match="output_min_p"):
        _pheno_assoc_config(output_min_p=1.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("from", "invalid"),
        ("from", "Roar"),
        ("reference_unaligned_variants", "invalid"),
        ("reference_unaligned_variants", "Drop"),
        ("bim_ref_allele", "invalid"),
        ("hard_calls", "Dosage"),
        ("vcf_multiallelic", "Split"),
    ],
)
def test_convert_config_rejects_invalid_value_enum_at_construction(
    field: str, value: str
) -> None:
    convert_config = getattr(_ext, "ConvertConfig")
    with pytest.raises(ValueError, match=field):
        convert_config("/out", **{field: value})


def test_convert_hard_calls_default_to_unset() -> None:
    cfg = ConvertConfig("/out", bgen="/in.bgen", **{"from": "bgen"})
    assert cfg.hard_calls is None
    assert cfg.hard_call_min_probability is None
    assert cfg.hard_call_max_dosage_distance is None
    assert "--hard-call" not in cfg.to_cli_str()


def test_convert_hard_calls_render_and_round_trip_through_to_dict() -> None:
    cfg = ConvertConfig(
        "/out",
        bgen="/in.bgen",
        hard_calls="dosage",
        hard_call_max_dosage_distance=0.5,
        **{"from": "bgen"},
    )
    tokens = cfg.to_cli_tokens()
    assert tokens[tokens.index("--hard-calls") + 1] == "dosage"
    assert tokens[tokens.index("--hard-call-max-dosage-distance") + 1] == "0.5"
    assert "--hard-call-min-probability" not in tokens
    assert ConvertConfig(**cfg.to_dict()).to_cli_tokens() == tokens


def test_convert_rejects_an_unknown_hard_call_rule_at_construction() -> None:
    with pytest.raises(ValueError, match="hard_calls"):
        ConvertConfig("/out", hard_calls="nearest")


def test_generated_tokens_render_canonical_enums_and_quote_paths() -> None:
    convert_config = getattr(_ext, "ConvertConfig")
    cfg = convert_config(
        "/out path",
        **{"from": "roar"},
        reference_unaligned_variants="drop",
        vcf_multiallelic="first-alt-only",
    )
    tokens = cfg.to_cli_tokens()
    assert tokens[tokens.index("--from") + 1] == "roar"
    assert tokens[tokens.index("--reference-unaligned-variants") + 1] == "drop"
    assert tokens[tokens.index("--vcf-multiallelic") + 1] == "first-alt-only"
    assert "'/out path'" in cfg.to_cli_str()


def test_gwas_conditional_config_renders_cli_tokens_and_string() -> None:
    base = GwasConfig("/genetic data", "/phenotypes", "/output")
    cfg = GwasConditionalConfig(
        base,
        regions=["1:100-200", "2:300-400"],
        anchor_variants=["1:150:A:G", "2:350:C:T"],
        emit_per_round=True,
        threads=3,
    )

    tokens = cfg.to_cli_tokens()

    assert tokens[:3] == ["--threads", "3", "gwas-conditional"]
    assert tokens[tokens.index("--region") + 1] == "1:100-200,2:300-400"
    assert tokens[tokens.index("--anchor-variant") + 1] == "1:150:A:G,2:350:C:T"
    assert "--emit-per-round" in tokens
    assert "'/genetic data'" in cfg.to_cli_str()


def test_gwas_conditional_loci_config_renders_cli_tokens_and_string() -> None:
    base = GwasConfig("/genetic", "/phenotypes", "/output")
    cfg = GwasConditionalLociConfig(
        base,
        "/initial gwas",
        locus_strategy="adaptive",
        label_ld=True,
        threads=5,
    )

    tokens = cfg.to_cli_tokens()

    assert tokens[:3] == ["--threads", "5", "gwas-conditional-loci"]
    assert tokens[tokens.index("--gwas-output") + 1] == "/initial gwas"
    assert tokens[tokens.index("--locus-strategy") + 1] == "adaptive"
    assert "--label-ld" in tokens
    assert "'/initial gwas'" in cfg.to_cli_str()


# --- experimental: pairwise MR ------------------------------------------------
#
# `MrConfig.__new__` validates at the boundary so a bad value fails at construction
# rather than deep in a run. The Rust bridge tests pin the args *mapping*; nothing
# else pins that Python callers get a `ValueError` here, which is the only thing a
# Python caller ever sees.


def _mr_config(**overrides: object) -> MrConfig:
    return MrConfig("/gwas", "/out", **overrides)  # type: ignore[arg-type]


def test_mr_config_defaults() -> None:
    cfg = _mr_config()
    assert cfg.gwas_results == "/gwas"
    assert cfg.output == "/out"
    assert cfg.sample_set_id == "all_samples"
    assert cfg.write_mode == "error-if-exists"
    assert cfg.decline_recording == "counts"
    # The default method, not an empty list: a run with no methods estimates nothing.
    assert cfg.methods == ["ivw_fe"]
    # Panel discovery, and the screen, are both opt-in.
    assert cfg.traits is None
    assert cfg.trait_correlation is None
    assert cfg.trait_correlation_floor is None


def test_mr_instrument_p_threshold_is_unset_rather_than_defaulted() -> None:
    """`None`, not 5e-8: the engine applies its own constant.

    Optional so that `instrument_allowlist` can tell an explicit 5e-8 from an
    unconsidered one -- a list clumped at a looser p1 would otherwise lose most of its
    variants to a default nobody chose. The default itself stays in the engine, so this
    binding cannot drift from it, and `to_cli_tokens` omits the flag entirely when unset.
    """
    cfg = _mr_config()
    assert cfg.instrument_p_threshold is None
    assert "--instrument-p-threshold" not in cfg.to_cli_tokens()


def test_mr_instrument_allowlist_is_off_by_default_and_forwards_its_path() -> None:
    """The path is passed through, not read: the engine validates the file."""
    assert _mr_config().instrument_allowlist is None

    cfg = _mr_config(
        instrument_allowlist="/lists/a.parquet", instrument_p_threshold=1e-5
    )
    assert cfg.instrument_allowlist == "/lists/a.parquet"
    tokens = cfg.to_cli_tokens()
    assert "--instrument-allowlist" in tokens
    assert "/lists/a.parquet" in tokens


def test_mr_instrument_allowlist_without_a_threshold_is_refused() -> None:
    """The same refusal the CLI makes, at construction rather than at run time.

    The discovery scan runs before the allowlist is consulted, so the 5e-8 default would
    drop variants clumped at a looser p1 — a smaller instrument set with nothing saying a
    default did it. An MR run renders these args to the CLI, so the run would refuse it
    either way; failing here names the mistake at the line that made it.
    """
    with pytest.raises(ValueError, match="instrument_p_threshold"):
        _mr_config(instrument_allowlist="/lists/a.parquet")


@pytest.mark.parametrize(
    "bad", [0.0, -0.5, 1.0, 1.0001, 2.0, float("nan"), float("inf"), float("-inf")]
)
def test_mr_instrument_p_threshold_rejects_a_non_probability(bad: float) -> None:
    """Strictly `(0, 1)`: a discovery threshold of 1.0 selects every variant."""
    with pytest.raises(ValueError, match="instrument_p_threshold"):
        _mr_config(instrument_p_threshold=bad)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.0001, float("nan"), float("inf")])
def test_mr_trait_correlation_floor_rejects_a_non_probability(bad: float) -> None:
    with pytest.raises(ValueError, match="trait_correlation_floor"):
        _mr_config(trait_correlation="/p.parquet", trait_correlation_floor=bad)


def test_mr_trait_correlation_floor_accepts_one_but_output_min_p_does_not() -> None:
    """The same open-versus-inclusive-upper split pheno-assoc's gate has.

    A screen floor of 1.0 declines only an exactly-null correlation, which is how a
    candidate threshold's loss gets measured before it is switched on. A p-value
    floor of 1.0 would clamp every p-value to significance. Pinned side by side so
    anyone "unifying" the two validators fails here.
    """
    cfg = _mr_config(trait_correlation="/p.parquet", trait_correlation_floor=1.0)
    assert cfg.trait_correlation_floor == 1.0
    with pytest.raises(ValueError, match="output_min_p"):
        _mr_config(output_min_p=1.0)


def test_mr_screen_floor_without_a_matrix_is_refused() -> None:
    """A floor with no `P` declines nothing, which reads exactly like no floor.

    Caught at construction rather than left to the engine, where the two states are
    reported separately but look identical in the output.
    """
    with pytest.raises(ValueError, match="trait_correlation"):
        _mr_config(trait_correlation_floor=0.05)


def test_mr_matrix_without_a_floor_is_allowed() -> None:
    """The reverse is legitimate: supplying `P` without gating on it is the
    compute-and-report mode that calibrates a threshold."""
    cfg = _mr_config(trait_correlation="/p.parquet")
    assert cfg.trait_correlation == "/p.parquet"
    assert cfg.trait_correlation_floor is None


@pytest.mark.parametrize("spelling", ["counts", "per-pair"])
def test_mr_decline_recording_accepts_canonical_values(spelling: str) -> None:
    assert _mr_config(decline_recording=spelling).decline_recording == spelling


@pytest.mark.parametrize("bad", ["sometimes", "COUNTS", "", "per pair", "per_pair"])
def test_mr_decline_recording_rejects_an_unknown_spelling(bad: str) -> None:
    """Refused rather than defaulted: silently falling back to `counts` would turn a
    calibration run into a production one."""
    with pytest.raises(ValueError) as excinfo:
        _mr_config(decline_recording=bad)
    message = str(excinfo.value)
    assert "counts" in message and "per-pair" in message


def test_mr_methods_rejects_an_empty_list() -> None:
    """The generated default selects IVW-FE; `[]` would estimate nothing."""
    with pytest.raises(ValueError, match="methods"):
        _mr_config(methods=[])


def test_mr_methods_rejects_a_blank_entry() -> None:
    """A blank id is dropped by the CSV split, shortening the list silently."""
    with pytest.raises(ValueError, match="methods"):
        _mr_config(methods=["ivw_fe", "  "])


def test_mr_config_carries_the_list_fields_through() -> None:
    """Lists stay lists on the config; joining to CSV happens at the args boundary."""
    cfg = _mr_config(
        traits=["bmi", "ldl"],
        methods=["ivw_fe"],
        chromosomes=["1", "2"],
        exposures=["bmi"],
        outcomes=["cad"],
        tags=["a", "b"],
    )
    assert cfg.traits == ["bmi", "ldl"]
    assert cfg.chromosomes == ["1", "2"]
    assert cfg.exposures == ["bmi"]
    assert cfg.outcomes == ["cad"]
    assert cfg.tags == ["a", "b"]


# --- pickling -----------------------------------------------------------------
#
# Config classes are immutable PyO3 types with a getter per field, so pickling
# reconstructs them through `__new__` via `__getnewargs_ex__`. Without that, CPython
# refuses outright ("cannot pickle ... object"), which blocks handing a config to
# multiprocessing or a remote executor.


def _signature_parameters(cls: type) -> tuple[list[str], list[str]]:
    """Split a PyO3 ``__text_signature__`` into (positional, every) parameter name.

    ``inspect.signature`` is useless here: the generated ``__new__`` takes
    ``(*args, **kwargs)`` and carries the real signature only as text.

    Quotes are tracked alongside bracket depth because a string default can hold
    a comma of its own — ``regression_types="LogisticRegression,..."`` does — and
    splitting through it invents a parameter per regression name.
    """
    text = cls.__text_signature__
    assert text is not None, f"{cls.__name__} has no __text_signature__"
    parts: list[str] = []
    depth = 0
    in_quotes = False
    current = ""
    for character in text.strip()[1:-1]:
        if character == '"':
            in_quotes = not in_quotes
        if not in_quotes:
            depth += character in "[({"
            depth -= character in "])}"
        if character == "," and depth == 0 and not in_quotes:
            parts.append(current)
            current = ""
        else:
            current += character
    parts.append(current)
    parts = [part.strip() for part in parts]
    markers = [index for index, part in enumerate(parts) if part in ("/", "*")]
    positional = parts[: markers[0]] if markers else parts
    named = [
        part.split("=")[0].strip()
        for part in parts
        if part not in ("/", "*", "", "**kwargs")
    ]
    return [part.split("=")[0].strip() for part in positional], named


# Constructors validate at the boundary, so a few configs need more than their
# positional arguments before they will build at all.
_MINIMUM_KEYWORDS: dict[str, dict[str, object]] = {
    "LdConfig": {"r2": 0.2},
    "LdClumpConfig": {"gwas_results": "/gwas"},
    "WgrConfig": {"phenotypes": ["y1"]},
    # Positional after the two path strings, and a float. A string there fails
    # the constructor; the threshold must also lie in (0, 1].
    "GwasFilterConfig": {"p_threshold": 1e-5},
    # A concrete path needs no token. sample_set_id is keyword-only and optional.
    "HailFilterConfig": {"p_threshold": 1e-5},
}


def test_hail_filter_sample_set_id_is_optional_and_repeats_on_the_cli() -> None:
    hail = getattr(_ext, "HailFilterConfig")
    concrete = hail("tables", "out", 1e-5)
    assert concrete.sample_set_id is None
    assert concrete.callset is None
    assert concrete.phenotype_id is None
    config = hail(
        "tables",
        "out",
        1e-5,
        sample_set_id=["AFR", "EUR"],
        callset="exome",
        phenotype_id=["SS_834", "RE_460"],
    )
    rendered = config.to_cli_str()
    assert "--sample-set-id AFR" in rendered
    assert "--sample-set-id EUR" in rendered
    assert "--callset exome" in rendered
    assert "--phenotype-id SS_834" in rendered
    assert "--phenotype-id RE_460" in rendered
    signature = hail.__text_signature__
    assert signature is not None
    assert "sample_set_id=" in signature
    assert "ancestry" not in signature


def _config_classes() -> list[type]:
    return [
        getattr(_ext, name) for name in sorted(dir(_ext)) if name.endswith("Config")
    ]


def _minimal_config(cls: type) -> Any:
    positional, _ = _signature_parameters(cls)
    keywords = _MINIMUM_KEYWORDS.get(cls.__name__, {})
    # PyO3 accepts a positional-or-keyword argument in either place and rejects both.
    values = [
        GwasConfig("/genetic", "/phenotypes", "/output")
        if name == "base"
        else keywords[name]
        if name in keywords
        else f"/{name}"
        for name in positional
    ]
    keyword_only = {
        name: value for name, value in keywords.items() if name not in positional
    }
    return cls(*values, **keyword_only)


@pytest.mark.parametrize(
    "config_class", _config_classes(), ids=lambda cls: cls.__name__
)
def test_every_config_class_survives_a_pickle_round_trip(config_class: type) -> None:
    cfg = _minimal_config(config_class)
    restored = pickle.loads(pickle.dumps(cfg))

    assert type(restored) is config_class
    _, parameters = _signature_parameters(config_class)
    # `base` is a nested config; identity differs, so compare its rendered form.
    scalar = [name for name in parameters if name != "base"]
    assert {name: getattr(restored, name) for name in scalar} == {
        name: getattr(cfg, name) for name in scalar
    }
    assert restored.to_cli_str() == cfg.to_cli_str()


@pytest.mark.parametrize(
    "config_class", _config_classes(), ids=lambda cls: cls.__name__
)
def test_getnewargs_ex_covers_every_constructor_parameter(config_class: type) -> None:
    """A field reachable by the constructor but absent here would be silently dropped.

    `__getstate__` returns None, so `__getnewargs_ex__` is the only channel carrying
    state; this pins the two together as fields are added to `args.rs`.
    """
    positional, parameters = _signature_parameters(config_class)
    cfg = _minimal_config(config_class)
    args, kwargs = cfg.__getnewargs_ex__()

    assert len(args) == len(positional)
    assert sorted(kwargs) == sorted(
        name for name in parameters if name not in positional
    )
    assert cfg.__getstate__() is None


def test_gwas_config_pickle_preserves_maps_lists_and_enum_spellings() -> None:
    """Scalars round-trip trivially; the container and enum-backed fields are the risk."""
    cfg = GwasConfig(
        "/genetic data",
        "/phenotypes",
        "/output",
        phenotypes=["y1", "y2"],
        sample_set={"set_a": "/path/a"},
        loco_root_override={"2": "/loco/2"},
        min_mac_override={"2": 7},
        max_maf_override={"2": 0.01},
        trait_type="binary",
        write_mode="overwrite",
        meta_method="IVW_FE",
        block_size=1234,
        threads=4,
    )

    restored = pickle.loads(pickle.dumps(cfg))

    assert restored.phenotypes == ["y1", "y2"]
    assert restored.sample_set == {"set_a": "/path/a"}
    assert restored.loco_root_override == {"2": "/loco/2"}
    assert restored.min_mac_override == {"2": 7}
    assert restored.max_maf_override == {"2": 0.01}
    assert restored.trait_type == "binary"
    assert restored.write_mode == "overwrite"
    assert restored.block_size == 1234
    assert restored.threads == 4
    assert restored.to_cli_tokens() == cfg.to_cli_tokens()


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        (48, "48GiB"),
        (12.5, "12.5GiB"),
        ("48G", "48GiB"),
        ("48gib", "48GiB"),
        ("auto", "auto"),
    ],
)
def test_gwas_memory_budget_is_stored_in_its_canonical_spelling(
    given: float | str, stored: str
) -> None:
    cfg = GwasConfig("/genetic", "/phenotypes", "/output", memory_budget=given)
    assert cfg.memory_budget == stored
    tokens = cfg.to_cli_tokens()
    assert tokens[tokens.index("--memory-budget") + 1] == stored
    assert pickle.loads(pickle.dumps(cfg)).memory_budget == stored
    assert GwasConfig(**cfg.to_dict()).memory_budget == stored


@pytest.mark.parametrize(
    "bad", ["lots", "48GB", "1e3", "+48", ".5", "48.", " 48", 0, -1.0]
)
def test_gwas_memory_budget_refuses_a_bad_value_at_construction(
    bad: float | str,
) -> None:
    with pytest.raises(ValueError, match="positive size in GiB") as refused:
        GwasConfig("/genetic", "/phenotypes", "/output", memory_budget=bad)
    assert str(refused.value).startswith("memory_budget: must be")


def test_gwas_run_with_a_width_and_a_budget_is_refused_before_any_output(
    tmp_path: Any,
) -> None:
    """The conflict is the reported error, ahead of an unreadable phenotype
    list, and nothing is created under the output: no log, no sidecar."""
    output = tmp_path / "out"
    cfg = GwasConfig(
        str(tmp_path / "absent.roar"),
        str(tmp_path / "absent-phenotypes"),
        str(output),
        phenotype_list=str(tmp_path / "absent-phenotype-list.txt"),
        memory_budget=48,
        phenotype_batch_size=8,
        threads=1,
    )
    with pytest.raises(Exception, match="exclusive"):
        cfg.run()
    assert not output.exists()


def test_gwas_memory_budget_refuses_a_bool() -> None:
    with pytest.raises(TypeError, match="memory_budget"):
        GwasConfig("/genetic", "/phenotypes", "/output", memory_budget=True)


def test_pickling_a_config_does_not_warn_about_deprecated_aliases() -> None:
    """`__getnewargs_ex__` must read canonical fields, not the aliased getters."""
    cfg = GwasConfig("/genetic", "/phenotypes", "/output")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        pickle.loads(pickle.dumps(cfg))


def test_conditional_config_pickle_carries_the_nested_gwas_config() -> None:
    """`base` is a `Py<GwasConfig>`; it only survives because GwasConfig pickles too."""
    base = GwasConfig("/genetic data", "/phenotypes", "/output", threads=2)
    cfg = GwasConditionalConfig(
        base,
        regions=["1:100-200"],
        anchor_variants=["1:150:A:G"],
        emit_per_round=True,
        threads=3,
    )

    restored = pickle.loads(pickle.dumps(cfg))

    assert restored.base is not base
    assert restored.base.genetic_data == "/genetic data"
    assert restored.regions == ["1:100-200"]
    assert restored.emit_per_round is True
    assert restored.to_cli_tokens() == cfg.to_cli_tokens()


def test_conditional_loci_config_pickle_round_trip() -> None:
    cfg = GwasConditionalLociConfig(
        GwasConfig("/genetic", "/phenotypes", "/output"),
        "/initial gwas",
        locus_strategy="adaptive",
        label_ld=True,
        threads=5,
    )

    restored = pickle.loads(pickle.dumps(cfg))

    assert restored.gwas_output == "/initial gwas"
    assert restored.locus_strategy == "adaptive"
    assert restored.to_cli_tokens() == cfg.to_cli_tokens()


@pytest.mark.parametrize("protocol", [2, 5])
def test_config_pickles_at_the_oldest_and_newest_supported_protocol(
    protocol: int,
) -> None:
    """Protocol 2/3 route `__newobj_ex__` through `functools.partial`, 4+ use NEWOBJ_EX."""
    cfg = GwasConfig("/genetic", "/phenotypes", "/output", threads=7)
    restored = pickle.loads(pickle.dumps(cfg, protocol=protocol))
    assert restored.to_cli_str() == cfg.to_cli_str()


# --- to_dict ------------------------------------------------------------------
#
# `to_dict` is the same state `__getnewargs_ex__` carries, flattened into one dict
# keyed by constructor parameter name. Values are handed back unconverted -- nested
# configs stay configs -- with one generated exception: genotype-compression fields
# project as their canonical lowercase string spelling (`"zstd"`, `"uncompressed"`,
# or `"snappy"`) so the dict stays JSON-compatible. Consequently the compression
# string feeds straight back into the constructor (the constructor accepts exactly
# these spellings), while the enum-valued getter is unchanged.


@pytest.mark.parametrize(
    "config_class", _config_classes(), ids=lambda cls: cls.__name__
)
def test_to_dict_keys_are_exactly_the_constructor_parameters(
    config_class: type,
) -> None:
    """A field missing here is a field that silently vanishes from a round-trip.

    Pinned against `__text_signature__` rather than a hand-written list so fields
    added to `args.rs` are covered without touching this test.
    """
    _, parameters = _signature_parameters(config_class)
    values = _minimal_config(config_class).to_dict()

    assert sorted(values) == sorted(parameters)


@pytest.mark.parametrize(
    "config_class", _config_classes(), ids=lambda cls: cls.__name__
)
def test_to_dict_feeds_back_into_the_constructor(config_class: type) -> None:
    """The point of not converting values: `Config(**config.to_dict())` rebuilds it."""
    cfg = _minimal_config(config_class)

    rebuilt = config_class(**cfg.to_dict())

    _, parameters = _signature_parameters(config_class)
    # `base` is a nested config; it is passed through by reference, so compare identity.
    scalar = [name for name in parameters if name != "base"]
    assert {name: getattr(rebuilt, name) for name in scalar} == {
        name: getattr(cfg, name) for name in scalar
    }
    assert rebuilt.to_cli_str() == cfg.to_cli_str()


@pytest.mark.parametrize(
    "config_class", _config_classes(), ids=lambda cls: cls.__name__
)
def test_to_dict_agrees_with_the_pickle_state(config_class: type) -> None:
    """Both surfaces are generated from one field list; this holds them together."""
    cfg = _minimal_config(config_class)
    positional, _ = _signature_parameters(config_class)
    args, kwargs = cfg.__getnewargs_ex__()

    values = cfg.to_dict()

    assert kwargs.keys() <= values.keys()
    assert {key: values[key] for key in kwargs} == kwargs
    assert [values[name] for name in positional] == list(args)


def test_to_dict_returns_defaults_not_just_supplied_arguments() -> None:
    cfg = GwasConfig("/genetic data", "/phenotypes", "/output")

    values = cfg.to_dict()

    assert values["genetic_data"] == "/genetic data"
    assert values["block_size"] == 20_000
    assert values["write_mode"] == "error-if-exists"
    assert values["threads"] is None
    assert values["covariate_data"] is None


def test_to_dict_preserves_containers_and_enum_backed_fields() -> None:
    """Scalars are trivial; maps, lists, and the enum-backed fields are the risk."""
    cfg = GwasConfig(
        "/genetic",
        "/phenotypes",
        "/output",
        phenotypes=["y1", "y2"],
        sample_set={"set_a": "/path/a"},
        min_maf_override={"1": 0.01},
        write_mode="overwrite",
        trait_type="binary",
    )

    values = cfg.to_dict()

    assert values["phenotypes"] == ["y1", "y2"]
    assert values["sample_set"] == {"set_a": "/path/a"}
    assert values["min_maf_override"] == {"1": 0.01}
    assert values["write_mode"] == "overwrite"
    assert values["trait_type"] == "binary"


def test_to_dict_is_a_snapshot_that_does_not_alias_the_config() -> None:
    """Configs are immutable; mutating the returned dict must not reach back in."""
    cfg = GwasConfig("/genetic", "/phenotypes", "/output", phenotypes=["y1"])

    values = cfg.to_dict()
    values["phenotypes"].append("y2")
    values["block_size"] = 1
    del values["output"]

    assert cfg.phenotypes == ["y1"]
    assert cfg.block_size == 20_000
    assert cfg.to_dict()["output"] == "/output"


def test_convert_config_to_dict_keeps_the_reserved_from_key() -> None:
    """`from` is a Python keyword, reachable only as a string key -- and it is a field."""
    convert_config = getattr(_ext, "ConvertConfig")
    cfg = convert_config("/output", to="plink", bed="/in.bed")

    values = cfg.to_dict()

    assert values["from"] == "plink"
    assert values["to"] == "plink"
    assert convert_config(**values).to_cli_str() == cfg.to_cli_str()


@pytest.mark.parametrize("retired", ["to_plink", "append_mode"])
def test_convert_config_rejects_the_retired_flag_keywords(retired: str) -> None:
    """`--to-plink` / `--append-mode` are removed; `to="plink"` is the spelling.

    A retired keyword must fail at construction, the Python mirror of clap's
    unknown-argument error. Silently dropping it would turn a PLINK export into
    a ROAR ingest; accepting it would keep a field the CLI does not have.
    """
    convert_config = getattr(_ext, "ConvertConfig")

    with pytest.raises(TypeError, match=retired):
        convert_config("/output", input="/in.roar", **{retired: True})


@pytest.mark.parametrize("retired", ["to_plink", "append_mode"])
def test_convert_config_does_not_expose_the_retired_flags(retired: str) -> None:
    """The retired names are absent from every exported surface of the config."""
    convert_config = getattr(_ext, "ConvertConfig")
    cfg = convert_config("/output", to="plink", input="/in.roar")

    positional, named = _signature_parameters(convert_config)

    assert retired not in positional + named
    assert retired not in cfg.to_dict()
    assert not hasattr(cfg, retired)
    assert retired.replace("_", "-") not in cfg.to_cli_str()


@pytest.mark.parametrize(
    "config_class", ["ConvertConfig", "VariantFilterConfig", "SampleConfig"]
)
@pytest.mark.parametrize(
    ("value", "member"),
    [("uncompressed", "UNCOMPRESSED"), ("snappy", "SNAPPY")],
)
def test_compression_config_dicts_project_the_canonical_string_and_round_trip(
    config_class: str, value: str, member: str
) -> None:
    """Every generated config with a compression field emits the same string rule.

    Projecting the canonical lowercase spelling keeps ``to_dict()``
    JSON-compatible while the getter keeps returning the enum and the string
    feeds straight back through the constructor, preserving the CLI tokens.
    """
    cls = getattr(_ext, config_class)
    compression = getattr(_ext, "GenotypeColumnCompression")
    if config_class == "ConvertConfig":
        cfg = cls("/output", bed="/in.bed", genotype_compression=value)
    else:
        cfg = cls("/input", "/output", genotype_compression=value)

    values = cfg.to_dict()

    assert values["genotype_compression"] == value
    rebuilt = cls(**values)
    assert rebuilt.genotype_compression is getattr(compression, member)
    assert rebuilt.to_cli_tokens() == cfg.to_cli_tokens()


@pytest.mark.parametrize(
    "config_class", ["ConvertConfig", "VariantFilterConfig", "SampleConfig"]
)
def test_compression_config_dicts_are_strict_json_compatible(config_class: str) -> None:
    """The complete default dict serializes under a strict JSON encoder.

    A native enum object placed in the dict has no JSON
    representation; the canonical-string projection must make every value in
    these config dicts plain JSON.
    """
    cls = getattr(_ext, config_class)
    if config_class == "ConvertConfig":
        cfg = cls("/output", bed="/in.bed")
    else:
        cfg = cls("/input", "/output")

    json.dumps(cfg.to_dict(), allow_nan=False)


def test_conditional_config_to_dict_passes_the_nested_config_by_reference() -> None:
    """`base` stays a `GwasConfig`; expanding it would break the constructor round-trip."""
    base = GwasConfig("/genetic", "/phenotypes", "/output")
    cfg = GwasConditionalConfig(base, regions=["1:100-200"], threads=3)

    values = cfg.to_dict()

    assert values["base"] is base
    assert values["regions"] == ["1:100-200"]
    assert values["threads"] == 3
    assert GwasConditionalConfig(**values).to_cli_str() == cfg.to_cli_str()


def test_conditional_loci_config_to_dict_carries_both_positional_fields() -> None:
    cfg = GwasConditionalLociConfig(
        GwasConfig("/genetic", "/phenotypes", "/output"),
        "/initial gwas",
        locus_strategy="adaptive",
    )

    values = cfg.to_dict()

    assert values["gwas_output"] == "/initial gwas"
    assert values["locus_strategy"] == "adaptive"
    assert GwasConditionalLociConfig(**values).to_cli_str() == cfg.to_cli_str()


def test_to_dict_does_not_warn_about_deprecated_aliases() -> None:
    """It must read canonical fields, not the aliased getters, which warn."""
    cfg = GwasConfig("/genetic", "/phenotypes", "/output")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert "loco_root_override" in cfg.to_dict()


# The tools that write no run record still project the flattened annotation
# block; their `run_id` names the run log. (config type, positional args).
RUN_ID_CONFIGS: list[tuple[type, tuple[str, ...]]] = [
    (ConvertConfig, ("/out",)),
    (KingConfig, ("/g", "/o")),
    (VariantFilterConfig, ("/in", "/out")),
    (SampleConfig, ("/in", "/out")),
    (BurdenConfig, ("/in", "/burdens", "/out")),
]


@pytest.mark.parametrize(("config_type", "args"), RUN_ID_CONFIGS)
def test_run_id_projects_through_getter_dict_pickle_and_argv(
    config_type: type, args: tuple[str, ...]
) -> None:
    """The generated config's `run_id` is a first-class field everywhere."""
    cfg = config_type(*args, run_id="wf-1")
    assert cfg.run_id == "wf-1"

    values = cfg.to_dict()
    assert values["run_id"] == "wf-1"
    assert type(cfg)(**values).run_id == "wf-1"
    assert pickle.loads(pickle.dumps(cfg)).run_id == "wf-1"

    tokens = cfg.to_cli_tokens()
    assert "--run-id" in tokens
    assert tokens[tokens.index("--run-id") + 1] == "wf-1"


@pytest.mark.parametrize(("config_type", "args"), RUN_ID_CONFIGS)
def test_omitted_run_id_is_none_everywhere(
    config_type: type, args: tuple[str, ...]
) -> None:
    """An unset `run_id` stays unset in the dict, pickle and argv rendering."""
    cfg = config_type(*args)
    assert cfg.run_id is None

    values = cfg.to_dict()
    assert values["run_id"] is None
    assert type(cfg)(**values).run_id is None
    assert pickle.loads(pickle.dumps(cfg)).run_id is None

    assert "--run-id" not in cfg.to_cli_tokens()


@pytest.mark.parametrize(("config_type", "args"), RUN_ID_CONFIGS)
def test_run_annotations_project_through_dict_pickle_and_argv(
    config_type: type, args: tuple[str, ...]
) -> None:
    """`description` and `tags` project like every other tool's annotations."""
    cfg = config_type(*args, description="operator text", tags=["a", "b"])
    assert cfg.description == "operator text"
    assert cfg.tags == ["a", "b"]

    values = cfg.to_dict()
    assert type(cfg)(**values).to_dict() == values
    assert pickle.loads(pickle.dumps(cfg)).tags == ["a", "b"]

    tokens = cfg.to_cli_tokens()
    assert tokens[tokens.index("--description") + 1] == "operator text"
    assert tokens[tokens.index("--tags") + 1] == "a,b"


@pytest.mark.parametrize(
    "config_type", [ConvertConfig, VariantFilterConfig, SampleConfig]
)
def test_catalog_description_defaults_to_none(config_type: type) -> None:
    """The catalog default lives in Rust; the config leaves `description` unset."""
    args = ("/out",) if config_type is ConvertConfig else ("/in", "/out")
    cfg = config_type(*args)
    assert cfg.description is None
    assert "--description" not in cfg.to_cli_tokens()


def test_variant_qc_config_projects_named_sample_sets() -> None:
    """Named sets and chromosome lists survive dict, pickle and argv rendering."""
    cfg = VariantQcConfig(
        "/g.roar",
        "/qc",
        sample_set={"EUR": "/eur.ids", "AFR": "/afr.ids"},
        chromosomes=["chr21", "chr22"],
        write_mode="append-skip-existing",
        run_id="qc-1",
    )
    assert cfg.sample_set == {"EUR": "/eur.ids", "AFR": "/afr.ids"}
    assert cfg.chromosomes == ["chr21", "chr22"]
    assert not cfg.all_samples

    values = cfg.to_dict()
    assert "sample_file" not in values
    assert VariantQcConfig(**values).to_dict() == values
    assert pickle.loads(pickle.dumps(cfg)).to_dict() == values

    tokens = cfg.to_cli_tokens()
    assert "--sample-file" not in tokens
    assert tokens[tokens.index("--chromosomes") + 1] == "chr21,chr22"
    assert tokens[tokens.index("--run-id") + 1] == "qc-1"
    sample_sets = [
        tokens[index + 1]
        for index, token in enumerate(tokens)
        if token == "--sample-set"
    ]
    assert sample_sets == ["AFR=/afr.ids", "EUR=/eur.ids"]


def test_sample_qc_config_projects_named_sample_sets() -> None:
    """Named sample sets round-trip as a dict and render as repeated flags."""
    defaults = SampleQcConfig("/g.roar", "/qc")
    assert defaults.sample_set is None
    assert "--sample-set" not in defaults.to_cli_tokens()

    sample_sets = {"eur": "eur=cohort.fam", "afr": "afr.fam"}
    cfg = SampleQcConfig(
        "/g.roar",
        "/qc",
        sample_set=sample_sets,
    )
    assert cfg.sample_set == sample_sets
    assert not hasattr(cfg, "sample_file")

    values = cfg.to_dict()
    assert "sample_file" not in values
    assert values["sample_set"] == sample_sets
    assert SampleQcConfig(**values).to_dict() == values
    assert pickle.loads(pickle.dumps(cfg)).sample_set == sample_sets

    tokens = cfg.to_cli_tokens()
    assert "--sample-file" not in tokens
    assert [
        tokens[index + 1]
        for index, token in enumerate(tokens)
        if token == "--sample-set"
    ] == ["afr=afr.fam", "eur=eur=cohort.fam"]

    with pytest.raises(TypeError):
        SampleQcConfig("/g.roar", "/qc", sample_file=["eur.fam"])

    with pytest.raises(TypeError):
        SampleQcConfig("/g.roar", "/qc", sample_set=["eur=eur.fam"])
