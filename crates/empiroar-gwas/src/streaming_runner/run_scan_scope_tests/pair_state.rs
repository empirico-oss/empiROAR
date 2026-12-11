// Pair-state lifetime: quantitative packs, binary projections, and a scope closed at its boundary.

/// LOCO packs live only while their chromosome is scanned. At every
/// boundary the packs built for the completing chromosome, keyed by its
/// cache-key spelling, are all alive (its scope holds them), and no pack
/// built for an earlier chromosome is. After the run no scope is open and
/// every pack is freed. With a phenotype batch of one, each pass builds
/// fresh packs for that pass's phenotype only.
#[test]
fn loco_scope_packs_are_freed_at_each_boundary_and_after_the_run() {
    let ids = ["scope_free_a", "scope_free_b"];
    let values = [
        quantitative(),
        quantitative().iter().map(|v| 1.5 - v).collect(),
    ];
    for chroms in [CHROMS, UNPREFIXED] {
        for batch in [None, std::num::NonZeroUsize::new(1)] {
            let case = format!("{chroms:?} batch={batch:?}");
            let temp = tempfile::tempdir().unwrap();
            let phenotypes = [(ids[0], values[0].clone()), (ids[1], values[1].clone())];
            let mut config = config_over(temp.path(), &chroms, &phenotypes, true);
            config.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch);
            let scan = scan_watching(prepared_runner(config), &ids);

            let passes: Vec<Vec<&str>> = match batch {
                None => vec![ids.to_vec()],
                Some(_) => ids.iter().map(|id| vec![*id]).collect(),
            };
            let expected: Vec<ScopeReading> = passes
                .iter()
                .flat_map(|pass| {
                    ["chr1", "chr2"].map(|key| ScopeReading {
                        phenotype_ids: pass.iter().map(|id| (*id).to_string()).collect(),
                        chromosomes: vec![key.to_string()],
                        built: pass.len() * SETS.len(),
                        alive: pass.len() * SETS.len(),
                        earlier_alive: 0,
                    })
                })
                .collect();
            assert_eq!(*scan.scopes.lock().unwrap(), expected, "{case}");
            assert!(!*scan.scope_open_after_run.lock().unwrap(), "{case}");
            let builds = scan.qt_builds.lock().unwrap();
            let built: usize = expected.iter().map(|reading| reading.built).sum();
            assert_eq!(builds.len(), built, "{case}");
            assert!(
                builds
                    .iter()
                    .all(|(_, build)| build.groups.upgrade().is_none()),
                "{case}"
            );
        }
    }
}

/// Without LOCO one QT pack per (phenotype, set) serves every chromosome of
/// its slice, and the pass-end clear releases it. With a phenotype
/// batch of one, pass 1's packs are alive at both of its boundaries and
/// dead at pass 2's first, the first boundary after the clear, where only
/// pass 2's packs are alive. A lost clear keeps every earlier slice's packs
/// resident, so memory grows with the phenotype count.
#[test]
fn slice_packs_are_freed_at_the_pass_boundary_without_loco() {
    let ids = ["slice_free_a", "slice_free_b"];
    let phenotypes = [
        (ids[0], quantitative()),
        (ids[1], quantitative().iter().map(|v| 1.5 - v).collect()),
    ];
    let temp = tempfile::tempdir().unwrap();
    let mut config = config(temp.path(), &phenotypes, false);
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let scan = scan_watching(prepared_runner(config), &ids);

    let sets = SETS.len();
    let at = |a: (usize, usize), b: (usize, usize)| {
        std::collections::BTreeMap::from([(ids[0].to_string(), a), (ids[1].to_string(), b)])
    };
    assert_eq!(
        *scan.pack_lifetimes.lock().unwrap(),
        vec![
            at((sets, sets), (0, 0)),
            at((sets, sets), (0, 0)),
            at((sets, 0), (sets, sets)),
            at((sets, 0), (sets, sets)),
        ]
    );
    let builds = scan.qt_builds.lock().unwrap();
    assert_eq!(builds.len(), 2 * sets);
    assert!(builds
        .iter()
        .all(|(_, build)| build.groups.upgrade().is_none()));
}

/// Binary projections, each holding its Firth null state, follow the QT
/// pack lifecycle. Without LOCO one per (phenotype, set) serves both
/// chromosomes of its slice and the pass-end clear frees it; with a
/// phenotype batch of one, pass 1's are dead at pass 2's boundaries. With
/// LOCO each chromosome's scope owns its own and frees them at the
/// boundary. After the run none is alive. A dataset storing `1` and `2`
/// keys its scopes `chr1` and `chr2`.
#[test]
fn binary_pair_state_lives_for_the_slice_without_loco_and_one_chromosome_with_it() {
    let ids = ["bt_life_a", "bt_life_b"];
    let cases = [
        alternating_cases(),
        alternating_cases().iter().map(|v| 1.0 - v).collect(),
    ];
    let sets = SETS.len();
    let alive = |chrom: &str, n: usize, is_alive: bool| vec![(chrom.to_string(), is_alive); n];
    for (chroms, loco, batch) in [CHROMS, UNPREFIXED].into_iter().flat_map(|chroms| {
        [false, true].into_iter().flat_map(move |loco| {
            [None, std::num::NonZeroUsize::new(1)]
                .into_iter()
                .map(move |batch| (chroms, loco, batch))
        })
    }) {
        {
            let case = format!("{chroms:?} loco={loco} batch={batch:?}");
            let temp = tempfile::tempdir().unwrap();
            let phenotypes = [(ids[0], cases[0].clone()), (ids[1], cases[1].clone())];
            let mut config = config_over(temp.path(), &chroms, &phenotypes, loco);
            config.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch);
            let scan = scan_watching_binary(prepared_runner(config), &ids);

            let per_pass = match batch {
                None => 2 * sets,
                Some(_) => sets,
            };
            // Readings list phenotype `a`'s builds before `b`'s.
            let expected: Vec<Vec<(String, bool)>> = match (loco, batch) {
                (false, None) => vec![alive("chr1", per_pass, true); 2],
                (false, Some(_)) => vec![
                    alive("chr1", per_pass, true),
                    alive("chr1", per_pass, true),
                    [
                        alive("chr1", per_pass, false),
                        alive("chr1", per_pass, true),
                    ]
                    .concat(),
                    [
                        alive("chr1", per_pass, false),
                        alive("chr1", per_pass, true),
                    ]
                    .concat(),
                ],
                (true, None) => {
                    let pass = |chr2_built: bool, chr1_alive: bool| {
                        let mut builds = Vec::new();
                        for _ in 0..2 {
                            builds.extend(alive("chr1", sets, chr1_alive));
                            if chr2_built {
                                builds.extend(alive("chr2", sets, true));
                            }
                        }
                        builds
                    };
                    vec![pass(false, true), pass(true, false)]
                }
                (true, Some(_)) => vec![
                    alive("chr1", sets, true),
                    [alive("chr1", sets, false), alive("chr2", sets, true)].concat(),
                    [
                        alive("chr1", sets, false),
                        alive("chr2", sets, false),
                        alive("chr1", sets, true),
                    ]
                    .concat(),
                    [
                        alive("chr1", sets, false),
                        alive("chr2", sets, false),
                        alive("chr1", sets, false),
                        alive("chr2", sets, true),
                    ]
                    .concat(),
                ],
            };
            assert_eq!(
                *scan.projection_lifetimes.lock().unwrap(),
                expected,
                "{case}"
            );
            assert_eq!(
                *scan.projections_alive_after_run.lock().unwrap(),
                0,
                "{case}"
            );

            let firth: Vec<Vec<(String, bool)>> = scan
                .firth_readings
                .lock()
                .unwrap()
                .iter()
                .map(|reading| {
                    reading
                        .iter()
                        .map(|(chrom, moments)| (chrom.clone(), moments.is_some()))
                        .collect()
                })
                .collect();
            assert_eq!(firth, expected, "{case}: Firth null state");
        }
    }
}

/// A block error fails the run without completing its chromosome, so no
/// boundary closes the open scope and no pass end clears the slice: the
/// projections built so far stay with the processor until the runner is
/// dropped. A store failure on the first chr2 rows stands in for any error
/// after the block is scored. With LOCO the chr2 scope is still open with
/// chr2's projections alive and chr1's freed; without LOCO the slice keeps
/// one projection per set. Dropping the runner frees them all.
#[test]
fn a_block_error_keeps_the_open_scope_and_slice_until_the_runner_drops() {
    struct FailOnChromosome(&'static str);
    impl ResultsRepository<AssociationResult> for FailOnChromosome {
        fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
            match results.iter().any(|row| &*row.chromosome == self.0) {
                true => Err("store failed".into()),
                false => Ok(()),
            }
        }
        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    for loco in [false, true] {
        let id = format!("block_error_bt_{loco}");
        let temp = tempfile::tempdir().unwrap();
        let config = config(temp.path(), &[(id.as_str(), alternating_cases())], loco);
        let mut runner =
            prepared_runner(config).with_results_repository(Box::new(FailOnChromosome("chr2")));
        let alive = |builds: &[ProjectionBuild]| -> Vec<(String, bool)> {
            builds
                .iter()
                .map(|build| {
                    (
                        build.chromosome.clone(),
                        build.projection.upgrade().is_some(),
                    )
                })
                .collect()
        };
        spy_projection_builds(&id);
        let error = runner.run().expect_err("the chr2 store fails the run");
        assert!(error.to_string().contains("store failed"), "{error}");
        assert!(runner.processor().chromosome_scope_is_open());
        let weak = take_projection_builds(&id);
        let builds = alive(&weak);
        match loco {
            false => assert_eq!(builds, vec![("chr1".to_string(), true); SETS.len()]),
            true => {
                let (chr1, chr2): (Vec<_>, Vec<_>) =
                    builds.iter().partition(|(chrom, _)| chrom == "chr1");
                assert_eq!(chr1.len(), SETS.len(), "{builds:?}");
                assert!(chr1.iter().all(|(_, is_alive)| !is_alive), "{builds:?}");
                assert!(!chr2.is_empty(), "{builds:?}");
                assert!(chr2.iter().all(|(_, is_alive)| *is_alive), "{builds:?}");
            }
        }
        drop(runner);
        assert!(
            alive(&weak).iter().all(|(_, is_alive)| !is_alive),
            "loco={loco}"
        );
    }
}

/// An observer error at a chromosome boundary fails the run, and the
/// chromosome's scope is still closed, so its packs are not kept.
#[test]
fn an_observer_error_at_a_boundary_still_closes_the_scope() {
    struct FailAtBoundary;
    impl crate::block_observer::BlockObserver for FailAtBoundary {
        fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
        fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
        fn on_chrom_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
            Err("observer failed".into())
        }
        fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let config = config(temp.path(), &[("scope_fail_qt", quantitative())], true);
    let scan = Arc::new(Scan::default());
    let mut runner =
        prepared_runner(config).with_results_repository(Box::new(RowRecorder(Arc::clone(&scan))));
    runner.add_block_observer(Arc::new(FailAtBoundary));
    let error = runner.run().expect_err("the observer fails the run");
    assert!(error.to_string().contains("observer failed"), "{error}");
    assert!(!scan.rows.lock().unwrap().is_empty(), "chr1 scored first");
    assert!(!runner.processor().chromosome_scope_is_open());
}
