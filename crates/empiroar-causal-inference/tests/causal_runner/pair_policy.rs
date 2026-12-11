// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// **The headline assertion of this phase.** An all-pairs run over K traits performs
/// K(K−1) pair fits and must write O(K) files, not O(K²).
///
/// Both counts are checked, because they fail independently and each has its own fix:
/// the *staged* count is the per-partition batching in `runner::sink`, and the *final*
/// directory count is the removal of `exposure_id` from the per-instrument
/// table's partition key. A regression in either one alone still passes the other's
/// assertion.
#[test]
fn an_all_pairs_run_writes_o_k_files_not_o_k_squared() {
    const K: usize = 6;
    let fixture = Fixture::new();
    let sources = panel(K);
    let summary =
        run(&fixture, &fixture.config(), &as_sources(&sources), None).expect("the run succeeds");

    let pairs = K * (K - 1);
    assert_eq!(summary.counts.estimates, pairs, "every pair was fitted");
    assert_eq!(
        summary.counts.self_pairs_skipped, K,
        "the diagonal was skipped"
    );
    assert_eq!(summary.counts.declined, 0, "no screen was configured");
    assert!(
        summary.pairs_accounted_for(1),
        "every one of the {} ordered pairs must be explained: {:?}",
        summary.n_pairs,
        summary.counts
    );

    // One estimate row per (pair, method) and three instrument rows per pair, since
    // the panel's three variants all align.
    assert_eq!(summary.write.estimate_rows, pairs);
    assert_eq!(summary.write.instrument_rows, pairs * 3);

    // The two per-pair tables stage one file per outcome partition; the network table
    // stages none. Compare against `pairs` — at K = 6 that is 30, and the point is that
    // the file count does not track it.
    assert_eq!(
        summary.write.staged_files,
        2 * K,
        "one staged file per outcome per per-pair table, not one per row"
    );
    assert!(
        summary.write.staged_files < pairs,
        "a staged-file count at or above the pair count is the amplification bug"
    );

    for table in [tables::MR_RESULTS, tables::MR_INSTRUMENTS] {
        let files = fixture.final_files(table);
        assert_eq!(
            files.len(),
            K,
            "{table} must compact to one file per outcome directory, got {files:?}"
        );
    }
    assert!(
        fixture.final_files(tables::CAUSAL_NETWORK).is_empty(),
        "no network method ran, so the network table stays empty"
    );

    // The per-exposure work is O(K): one discovery scan each, one candidate load each,
    // and one outcome load per pair. That last is the irreducible one, and the count is
    // what the screen exists to reduce.
    for source in &sources {
        assert_eq!(source.scans(), 1, "one discovery scan per exposure");
        assert_eq!(
            source.loads(),
            // Its own candidate load, plus one per exposure that paired against it.
            1 + (K - 1),
            "{}: one candidate load and K-1 outcome loads",
            source.trait_id()
        );
    }

    let metadata = fixture.metadata();
    assert_eq!(metadata["analysis_type"], "causal_pairwise_mr");
    let specific = &metadata["analysis_specific"];
    assert_eq!(specific["inputs"]["n_traits"], K);
    assert_eq!(specific["outputs"]["estimate_rows"], pairs);
    assert_eq!(specific["outputs"]["staged_files"], 2 * K);
    assert_eq!(specific["counts"]["estimates"], pairs);
    assert_eq!(
        specific["parameters"]["trait_correlation_floor"],
        serde_json::Value::Null
    );
    assert_eq!(specific["inputs"]["trait_correlation_supplied"], false);
    assert_eq!(
        specific["inputs"]["ld_consulted"], false,
        "plain IVW ignores LD, so the source must never have been consulted"
    );
}

/// **The headline assertion for the pair policy.** A cross product must cost the named
/// grid and nothing else.
///
/// Asserted by what did *not* happen, which is the only way to distinguish a policy
/// that narrows the work from one that narrows the output: the traits the policy did not
/// name are never scanned and never loaded, and their outcome partitions do not exist.
/// A policy applied at the row-filter level instead would pass every count below except
/// the source counters.
#[test]
fn a_cross_product_policy_costs_the_named_grid_and_nothing_else() {
    const K: usize = 5;
    let fixture = Fixture::new();
    let sources = panel(K);
    let config = PairwiseMrConfig {
        pairs: PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["trait0".to_string()],
            outcomes: vec!["trait1".to_string(), "trait2".to_string()],
        },
        ..fixture.config()
    };

    let summary = run(&fixture, &config, &as_sources(&sources), None).expect("the run succeeds");

    assert_eq!(summary.n_pairs, 2, "1 x 2, not the panel's {}", K * K);
    assert_eq!(summary.counts.estimates, 2);
    assert_eq!(
        summary.counts.self_pairs_skipped, 0,
        "the axes do not overlap, so there is no diagonal to skip"
    );
    assert!(summary.pairs_accounted_for(1), "{:?}", summary.counts);
    assert_eq!(summary.exposure_ids, ["trait0"]);
    assert_eq!(summary.outcome_ids, ["trait1", "trait2"]);

    // The cost claim, per source. Only the named exposure is discovered; only the named
    // outcomes are read as outcomes; the two unnamed traits are never opened at all.
    assert_eq!((sources[0].scans(), sources[0].loads()), (1, 1));
    for outcome in &sources[1..3] {
        assert_eq!(
            (outcome.scans(), outcome.loads()),
            (0, 1),
            "{}: read once as an outcome, never discovered as an exposure",
            outcome.trait_id()
        );
    }
    for unnamed in &sources[3..] {
        assert_eq!(
            (unnamed.scans(), unnamed.loads()),
            (0, 0),
            "{}: named by no side of the policy and must never be opened",
            unnamed.trait_id()
        );
    }

    for table in [tables::MR_RESULTS, tables::MR_INSTRUMENTS] {
        assert_eq!(
            fixture.outcome_partitions(table),
            ["trait1", "trait2"],
            "{table} must hold only the named outcomes' partitions"
        );
    }

    let specific = &fixture.metadata()["analysis_specific"];
    assert_eq!(
        specific["parameters"]["pair_policy"],
        "exposures_vs_outcomes"
    );
    assert_eq!(specific["inputs"]["n_traits"], K, "the panel is still five");
    assert_eq!(specific["inputs"]["n_pairs_planned"], 2);
    assert_eq!(specific["inputs"]["exposure_ids"][0], "trait0");
}

/// An explicit list fits exactly its pairs, including a ragged one: `trait0` gets two
/// outcomes and `trait2` one, which is the shape no single panel width describes.
#[test]
fn an_explicit_pair_policy_fits_a_ragged_grid() {
    let fixture = Fixture::new();
    let sources = panel(4);
    let config = PairwiseMrConfig {
        pairs: PairPolicy::ExplicitPairs {
            pairs: vec![
                ("trait0".to_string(), "trait1".to_string()),
                ("trait2".to_string(), "trait1".to_string()),
                ("trait0".to_string(), "trait3".to_string()),
            ],
        },
        ..fixture.config()
    };

    let summary = run(&fixture, &config, &as_sources(&sources), None).expect("the run succeeds");

    assert_eq!(summary.n_pairs, 3);
    assert_eq!(summary.counts.estimates, 3);
    assert!(summary.pairs_accounted_for(1), "{:?}", summary.counts);
    assert_eq!(
        summary.exposure_ids,
        ["trait0", "trait2"],
        "exposures in first-appearance order, each once"
    );

    // `trait0` is an exposure of two pairs and still discovers once — the O(K)
    // per-exposure work is per *exposure*, not per pair, however the list was ordered.
    assert_eq!((sources[0].scans(), sources[0].loads()), (1, 1));
    assert_eq!((sources[2].scans(), sources[2].loads()), (1, 1));
    // `trait1` is the outcome of two pairs, so it is loaded twice; `trait3` of one.
    assert_eq!((sources[1].scans(), sources[1].loads()), (0, 2));
    assert_eq!((sources[3].scans(), sources[3].loads()), (0, 1));

    assert_eq!(
        fixture.outcome_partitions(tables::MR_RESULTS),
        ["trait1", "trait3"]
    );
}

/// The accounting change the policy forced, end to end: a dead exposure in a ragged plan
/// contributes *its own* pair count, so the identity closes without a panel width.
///
/// `dead` was planned two pairs and instruments nothing; `live` was planned one.
#[test]
fn a_dead_exposure_in_a_ragged_plan_accounts_for_its_own_pairs() {
    let fixture = Fixture::new();
    let live = Arc::new(CountingSource::new(
        "live",
        vec![row("1:100:A:G", 100, 0.10, "A", "G")],
    ));
    let mut null_row = row("1:100:A:G", 100, 0.10, "A", "G");
    null_row.p_value = 0.5;
    let dead = Arc::new(CountingSource::new("dead", vec![null_row]));
    let outcome_a = Arc::new(CountingSource::new(
        "outcomeA",
        vec![row("1:100:A:G", 100, 0.05, "A", "G")],
    ));
    let outcome_b = Arc::new(CountingSource::new(
        "outcomeB",
        vec![row("1:100:A:G", 100, 0.05, "A", "G")],
    ));

    let config = PairwiseMrConfig {
        pairs: PairPolicy::ExplicitPairs {
            pairs: vec![
                ("dead".to_string(), "outcomeA".to_string()),
                ("dead".to_string(), "outcomeB".to_string()),
                ("live".to_string(), "outcomeA".to_string()),
            ],
        },
        ..fixture.config()
    };

    let summary = run(
        &fixture,
        &config,
        &[
            live.clone() as Arc<dyn SumstatSource>,
            dead.clone() as Arc<dyn SumstatSource>,
            outcome_a.clone() as Arc<dyn SumstatSource>,
            outcome_b.clone() as Arc<dyn SumstatSource>,
        ],
        None,
    )
    .expect("one dead exposure is not a failed run");

    assert_eq!(summary.n_pairs, 3);
    assert_eq!(summary.counts.estimates, 1, "only the live pair fitted");
    assert_eq!(summary.counts.exposures_without_instruments, 1);
    assert_eq!(
        summary.counts.pairs_abandoned, 2,
        "the dead exposure's own two pairs, not a panel width"
    );
    assert!(
        summary.pairs_accounted_for(1),
        "1 fitted + 2 abandoned must explain all 3 planned: {:?}",
        summary.counts
    );
    // Abandoned before any outcome was read, so `outcomeB` was never opened.
    assert_eq!(outcome_b.loads(), 0);
}

/// A mistyped trait id must fail before anything is read. Silently resolving to a
/// smaller grid is the failure worth guarding: a run that fits nothing looks, from its
/// timings, like a policy working extremely well.
#[test]
fn a_policy_naming_an_unknown_trait_fails_before_anything_is_read() {
    let fixture = Fixture::new();
    let sources = panel(3);
    let config = PairwiseMrConfig {
        pairs: PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["trait0".to_string()],
            outcomes: vec!["triat1".to_string()],
        },
        ..fixture.config()
    };

    let err = run(&fixture, &config, &as_sources(&sources), None).expect_err("must refuse");
    assert!(
        matches!(err, CausalError::TraitNotInPanel { .. }),
        "{err:?}"
    );
    assert!(err.to_string().contains("triat1"), "{err}");
    for source in &sources {
        assert_eq!(
            (source.scans(), source.loads()),
            (0, 0),
            "{}: nothing may be read before the policy resolves",
            source.trait_id()
        );
    }
    assert!(
        fixture.final_files(tables::MR_RESULTS).is_empty(),
        "and nothing may be written"
    );
}

/// The screen's entire value is its position: **above** the outcome load. A screen that
/// declined after the load would report which work was wasted instead of avoiding it,
/// and no test of its verdicts alone can tell the two apart.
///
/// A floor of 1.0 against an off-diagonal of 0.01 declines every pair, so every outcome
/// load must be absent — each source's load count drops to exactly the one candidate
/// load it makes as an exposure.
#[test]
fn a_declining_screen_prevents_every_outcome_load() {
    const K: usize = 5;
    let fixture = Fixture::new();
    let sources = panel(K);
    let correlation = correlation_over(&sources, 0.01);
    let config = PairwiseMrConfig {
        trait_correlation_floor: Some(1.0),
        ..fixture.config()
    };

    let summary = run(&fixture, &config, &as_sources(&sources), Some(&correlation))
        .expect("the run succeeds");

    assert_eq!(summary.counts.declined, K * (K - 1), "every pair declined");
    assert_eq!(summary.counts.estimates, 0);
    for source in &sources {
        assert_eq!(
            source.loads(),
            1,
            "{}: the candidate load only — no outcome load may have been paid",
            source.trait_id()
        );
    }

    // Counts is the default mode, so a decline leaves no row anywhere.
    assert_eq!(summary.write.estimate_rows, 0);
    assert_eq!(summary.write.instrument_rows, 0);
    // But it is still accounted for: one ledger record per exposure, and the pair count
    // on the summary.
    assert_eq!(
        summary.error_counts.get("screened_before_fitting"),
        Some(&(K as u64)),
        "the ledger counts work units, which is why this is K and not K(K-1)"
    );
    assert!(summary.pairs_accounted_for(1));

    let specific = fixture.metadata();
    assert_eq!(
        specific["analysis_specific"]["counts"]["declined"],
        K * (K - 1),
        "the sidecar must carry the pair count, since the ledger cannot"
    );
    assert_eq!(
        specific["analysis_specific"]["parameters"]["trait_correlation_floor"],
        1.0
    );
}

/// A floor the statistics clear must not decline anything, which is what stops the test
/// above from passing for the wrong reason — a screen that declines unconditionally
/// would satisfy it too.
#[test]
fn a_screen_the_statistics_clear_declines_nothing() {
    const K: usize = 4;
    let fixture = Fixture::new();
    let sources = panel(K);
    let correlation = correlation_over(&sources, 0.5);
    let config = PairwiseMrConfig {
        trait_correlation_floor: Some(0.1),
        ..fixture.config()
    };

    let summary = run(&fixture, &config, &as_sources(&sources), Some(&correlation))
        .expect("the run succeeds");

    assert_eq!(summary.counts.declined, 0);
    assert_eq!(summary.counts.estimates, K * (K - 1));
    assert!(!summary.error_counts.contains_key("screened_before_fitting"));
}

/// **The choke point.** A trait id outside `[A-Za-z0-9._-]` cannot be a Hive
/// partition value, and the writer refuses it — but at the *first write*, after O(K²)
/// pair fits. Validating the whole panel up front costs a charset scan per id.
///
/// The id is the realistic bad case: a raw GWAS phenotype column name, which is what
/// `--phenotypes`-less auto-discovery produces. Asserted by the read counts, not only
/// by the error: "fails early" is a claim about what did *not* happen.
#[test]
fn an_outcome_id_the_writer_would_refuse_fails_before_anything_is_read() {
    let fixture = Fixture::new();
    let mut sources = panel(3);
    sources.push(Arc::new(CountingSource::new(
        "Body mass index (BMI)",
        vec![row("1:100:A:G", 100, 0.1, "A", "G")],
    )));

    let err = run(&fixture, &fixture.config(), &as_sources(&sources), None)
        .expect_err("spaces and parentheses cannot be a partition value");

    assert!(
        matches!(
            err,
            CausalError::InvalidTraitId {
                role: "outcome_id",
                ..
            }
        ),
        "{err:?}"
    );
    assert!(err.to_string().contains("Body mass index (BMI)"), "{err}");

    for source in &sources {
        assert_eq!(
            (source.scans(), source.loads()),
            (0, 0),
            "{}: nothing may have been read",
            source.trait_id()
        );
    }
    assert!(
        !PathBuf::from(fixture.staging()).exists(),
        "a run rejected at the choke point must not have staged anything"
    );
}

/// The calibration mode. A declined pair gets one `mr_results` row per method carrying
/// the term, the value and the threshold — and, critically, **no instrument row**: the
/// pair was never harmonized, and the instrument table partitions on the outcome, so a
/// row per decline would put one directory's worth of work behind every skipped pair.
#[test]
fn per_pair_recording_rows_a_decline_without_rowing_its_instruments() {
    const K: usize = 4;
    let fixture = Fixture::new();
    let sources = panel(K);
    let correlation = correlation_over(&sources, 0.01);
    let config = PairwiseMrConfig {
        trait_correlation_floor: Some(1.0),
        decline_recording: DeclineRecording::PerPair,
        ..fixture.config()
    };

    let summary = run(&fixture, &config, &as_sources(&sources), Some(&correlation))
        .expect("the run succeeds");
    let pairs = K * (K - 1);

    assert_eq!(summary.counts.declined, pairs);
    assert_eq!(
        summary.write.estimate_rows, pairs,
        "one row per declined pair per method"
    );
    assert_eq!(
        summary.write.instrument_rows, 0,
        "a declined pair was never harmonized, so it has no instruments to row"
    );
    // Still O(K) files, because the rows are still batched per outcome.
    assert_eq!(fixture.final_files(tables::MR_RESULTS).len(), K);
    assert!(fixture.final_files(tables::MR_INSTRUMENTS).is_empty());

    let rows = read_estimate_rows(&fixture);
    assert_eq!(rows.len(), pairs);
    for row in &rows {
        assert_eq!(row.error_kind.as_deref(), Some("screened_before_fitting"));
        assert_eq!(
            row.analysis_type, "pair_screen",
            "no method ran, so no method is claimed"
        );
        assert!(row.beta.is_none(), "a declined pair has no estimate");
        let detail = row.error_details.as_deref().unwrap_or_default();
        assert!(
            detail.contains("abs_trait_correlation") && detail.contains("1.0000"),
            "the decline must carry its statistic and its threshold: {detail}"
        );
    }
}

/// Harmonization drops variants, and a dropped variant still needs a row — that is the
/// crate's "every variant is accounted for" invariant, and the reason the instrument
/// table exists. Here one variant is absent from the outcome and one cannot be aligned,
/// so the pair's rows must cover all three candidates with two of them excluded by
/// name.
#[test]
fn every_candidate_gets_an_instrument_row_including_the_ones_alignment_dropped() {
    let fixture = Fixture::new();
    let exposure = Arc::new(CountingSource::new(
        "exposure",
        vec![
            row("1:100:A:G", 100, 0.10, "A", "G"),
            row("1:200:A:G", 200, 0.20, "A", "G"),
            row("1:300:C:T", 300, 0.15, "C", "T"),
        ],
    ));
    let outcome = Arc::new(CountingSource::new(
        "outcome",
        vec![
            // Aligned as-is.
            row("1:100:A:G", 100, 0.05, "A", "G"),
            // Present but unalignable: neither allele matches.
            row("1:200:A:G", 200, 0.09, "C", "T"),
            // `1:300:C:T` is absent entirely.
        ],
    ));

    let summary = run(
        &fixture,
        &fixture.config(),
        &[
            exposure.clone() as Arc<dyn SumstatSource>,
            outcome.clone() as Arc<dyn SumstatSource>,
        ],
        None,
    )
    .expect("the run succeeds");

    // Five rows, not six, and the asymmetry is the interesting part: the candidate set
    // is a property of the *exposure*, so the forward pair rows all three of
    // `exposure`'s candidates while the reverse pair rows only the two variants
    // `outcome` itself carries. A row count derived from the panel rather than from each
    // exposure's own discovery would expect six and be wrong.
    assert_eq!(summary.write.instrument_rows, 5);

    let rows = read_instrument_rows(&fixture);
    let forward: HashMap<&str, &InstrumentRowView> = rows
        .iter()
        .filter(|row| row.exposure_id == "exposure")
        .map(|row| (row.variant_id.as_str(), row))
        .collect();
    assert_eq!(forward.len(), 3, "every candidate is present");

    let kept = forward["1:100:A:G"];
    assert!(kept.selected);
    assert_eq!(kept.exclusion_reason, None);
    assert!(kept.beta_outcome.is_some() && kept.f_statistic.is_some());

    let unalignable = forward["1:200:A:G"];
    assert!(!unalignable.selected);
    assert_eq!(
        unalignable.exclusion_reason.as_deref(),
        Some("harmonization_failed")
    );

    let missing = forward["1:300:C:T"];
    assert!(!missing.selected);
    assert_eq!(
        missing.exclusion_reason.as_deref(),
        Some("missing_in_outcome")
    );
    assert!(
        missing.beta_outcome.is_none(),
        "a variant the outcome lacks has no outcome effect to report"
    );
}

/// `allele_flipped` is the column whose docs say a disagreement with the LD orientation
/// produces plausible wrong answers, which is why it is written out to be checkable. A
/// runner that hardcoded `false` would make that check vacuous and look like it had
/// passed — so the flag has to survive the trip from the harmonizer to the file.
#[test]
fn a_flipped_alignment_reaches_the_instrument_row() {
    let fixture = Fixture::new();
    let exposure = Arc::new(CountingSource::new(
        "exposure",
        vec![row("1:100:A:G", 100, 0.10, "A", "G")],
    ));
    // Same variant, alleles the other way round: alignment must swap it and say so.
    let outcome = Arc::new(CountingSource::new(
        "outcome",
        vec![row("1:100:A:G", 100, 0.05, "G", "A")],
    ));

    run(
        &fixture,
        &fixture.config(),
        &[
            exposure as Arc<dyn SumstatSource>,
            outcome as Arc<dyn SumstatSource>,
        ],
        None,
    )
    .expect("the run succeeds");

    let rows = read_instrument_rows(&fixture);
    let flipped: Vec<&InstrumentRowView> = rows
        .iter()
        .filter(|row| row.exposure_id == "exposure")
        .collect();
    assert_eq!(flipped.len(), 1);
    assert!(
        flipped[0].allele_flipped,
        "the swap the harmonizer performed must be visible in the row"
    );
    assert_eq!(
        flipped[0].beta_outcome,
        Some(-0.05),
        "and the effect must carry the sign the swap gave it"
    );
}

/// A method the pair loop cannot drive must fail before anything is read, rather than
/// producing a run that succeeds with an output containing none of the asked-for
/// estimates.
#[test]
fn an_unknown_method_is_rejected_before_anything_is_read() {
    let fixture = Fixture::new();
    let sources = panel(2);
    let config = PairwiseMrConfig {
        methods: vec!["ivw_fe".to_string(), "mr2g".to_string()],
        ..fixture.config()
    };

    let err =
        run(&fixture, &config, &as_sources(&sources), None).expect_err("mr2g is not registered");
    assert!(matches!(err, CausalError::UnknownMethod { .. }), "{err:?}");
    for source in &sources {
        assert_eq!((source.scans(), source.loads()), (0, 0));
    }
}

/// The write mode is enforced against each of the three table roots before any read, so
/// a run that would have collided with an existing output does not discover it hours in.
#[test]
fn an_existing_output_is_refused_before_anything_is_read() {
    let fixture = Fixture::new();
    let sources = panel(2);
    std::fs::create_dir_all(format!("{}/{}", fixture.output(), tables::MR_RESULTS))
        .expect("precreate");
    let run_config = CausalRunConfig {
        write_mode: WriteMode::ErrorIfExists,
        ..fixture.run_config()
    };

    let err = run_with(&run_config, &fixture.config(), &as_sources(&sources), None)
        .expect_err("must refuse");
    assert!(err.to_string().contains(tables::MR_RESULTS), "{err}");
    for source in &sources {
        assert_eq!((source.scans(), source.loads()), (0, 0));
    }
}
