// Complete-partition and manifest cost: no decode when a partition is already done.

/// A `(sample set, chromosome)` whose every partition exists costs nothing.
/// chr1 is complete for both sets, so none of its blocks is decoded, no
/// scope reads its offsets and no null model is fit on it. On chr2 pop2's
/// binary pair is complete, so pop2 fits nothing: with LOCO on chr2, and
/// without LOCO for the slice. The rows are the remaining partitions'.
#[test]
fn a_complete_partition_costs_no_decode_loco_read_or_fit() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let (bt, qt) = (format!("complete_bt_{loco}"), format!("complete_qt_{loco}"));
        let phenotypes = [
            (bt.as_str(), alternating_cases()),
            (qt.as_str(), quantitative()),
        ];
        let runner = prepared_runner(config(temp.path(), &phenotypes, loco)).with_work_manifest(
            HashMap::from([
                (
                    "pop1".to_string(),
                    HashMap::from([("chr2".to_string(), vec![bt.clone(), qt.clone()])]),
                ),
                (
                    "pop2".to_string(),
                    HashMap::from([("chr2".to_string(), vec![qt.clone()])]),
                ),
            ]),
        );
        let scan = scan_watching_all(runner, &[], &[], &[&bt, &qt]);

        let counts = crate::streaming_runner::last_gwas_scan_counts();
        assert_eq!(
            (
                counts.block_plans,
                counts.genotype_passes,
                counts.blocks_decoded()
            ),
            (1, 1, 1),
            "loco={loco}: chr2's one block only"
        );
        let fit_chromosome = if loco { "chr2" } else { "" };
        assert_eq!(
            take_null_model_fit_chromosomes_for(&bt),
            vec![(bt.clone(), "pop1".to_string(), fit_chromosome.to_string()); 2],
            "loco={loco}: pop1's standard and Firth fits only"
        );
        let read = |reads: &[(&str, bool)]| -> Vec<(String, bool)> {
            reads
                .iter()
                .map(|(c, alive)| (c.to_string(), *alive))
                .collect()
        };
        let chr2_read = if loco {
            read(&[("chr2", true)])
        } else {
            Vec::new()
        };
        assert_eq!(
            *scan.read_lifetimes.lock().unwrap(),
            vec![std::collections::BTreeMap::from([
                (bt.clone(), chr2_read.clone()),
                (qt.clone(), chr2_read),
            ])],
            "loco={loco}: one scope, on chr2"
        );
        assert_eq!(scan.chromosomes(), ["chr2"], "loco={loco}");
        let mut partitions: Vec<String> = scan
            .sorted_rows()
            .iter()
            .map(|row| row.splitn(4, '/').take(3).collect::<Vec<_>>().join("/"))
            .collect();
        partitions.dedup();
        assert_eq!(
            partitions,
            [
                format!("pop1/{bt}/chr2"),
                format!("pop1/{qt}/chr2"),
                format!("pop2/{qt}/chr2"),
            ],
            "loco={loco}"
        );
    }
}

/// The block plan is built once per run at every slice width, and
/// each slice is one genotype pass that decodes each block once. The heap
/// is trimmed between slices only, so a run whose width covers every
/// phenotype never trims. The rows do not depend on the width.
#[test]
fn every_slice_width_plans_blocks_once_and_decodes_each_block_once_per_slice() {
    let temp = tempfile::tempdir().unwrap();
    let columns: Vec<(String, Vec<f64>)> = (0..9)
        .map(|k| {
            let values = match k % 2 {
                0 => alternating_cases()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| if i % (k + 3) == 0 { 1.0 - v } else { *v })
                    .collect(),
                _ => quantitative()
                    .iter()
                    .map(|v| v * (1.0 + 0.1 * k as f64))
                    .collect(),
            };
            (format!("plan_once_{k}"), values)
        })
        .collect();
    let phenotypes: Vec<(&str, Vec<f64>)> = columns
        .iter()
        .map(|(id, values)| (id.as_str(), values.clone()))
        .collect();
    let base = config(temp.path(), &phenotypes, true);
    let mut unbatched = None;
    for (width, passes) in [
        (None, 1),
        (Some(9), 1),
        (Some(100), 1),
        (Some(7), 2),
        (Some(1), 9),
    ] {
        let mut config = base.clone();
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(width.and_then(std::num::NonZeroUsize::new));
        let rows = scan(prepared_runner(config)).sorted_rows();
        let counts = crate::streaming_runner::last_gwas_scan_counts();
        assert_eq!(
            counts,
            crate::streaming_runner::ScanCounts {
                block_plans: 1,
                slices: passes,
                genotype_passes: passes,
                blocks_decoded_by_slice: vec![CHROMS.len() as u32; passes as usize],
                released_slices: passes - 1,
            },
            "width={width:?}"
        );
        let unbatched = unbatched.get_or_insert_with(|| rows.clone());
        assert_eq!(rows.len(), 9 * SETS.len() * 6, "width={width:?}");
        assert_rows_close(&rows, unbatched, &format!("width={width:?}"));
    }
}

/// [`cross_ancestry_config`] in both directions: `pop1`'s cases are the
/// stride-3 carriers and `pop2`'s the stride-4 carriers, so each set's pair
/// fits one variant inline and is the reprocess target of the other.
fn two_way_cross_ancestry_config(
    dir: &Path,
    chroms: &[(&str, u32)],
    id: &str,
    loco: bool,
) -> GwasConfig {
    let cases: Vec<f64> = (0..60u32)
        .map(|i| match i < SAMPLES_PER_SET as u32 {
            true => f64::from(u8::from(i % 3 != 2)),
            false => f64::from(u8::from(i % 4 < 2)),
        })
        .collect();
    cross_ancestry_config_over(dir, chroms, id, cases, loco)
}

/// One Firth null state, with one null-moments build, per (phenotype, set,
/// chromosome) with LOCO and per (phenotype, set) without. One variant per
/// block, so every block resolves the state again, and every pair has both
/// an inline Firth row and a cross-ancestry reprocess target on each
/// chromosome: all of them fit on that one state, and the pair's first
/// sparse fit builds the moments every later fit reads. A dataset storing
/// `1` and `2` builds its state per `chr1` and `chr2` the same way.
#[test]
fn firth_null_state_is_built_once_per_pair_for_inline_rows_and_reprocess_targets() {
    for (chroms, loco) in [CHROMS, UNPREFIXED]
        .into_iter()
        .flat_map(|chroms| [false, true].map(|loco| (chroms, loco)))
    {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("firth_once_{}_{loco}", chroms[0].0);
        let config = two_way_cross_ancestry_config(temp.path(), &chroms, &id, loco);
        let scan = scan_watching_binary(streamed_in_order(config, &ordered(&chroms), 1), &[&id]);

        let rows = scan.sorted_rows();
        for set in SETS {
            for (chrom, _) in chroms {
                let prefix = format!("{set}/{id}/{chrom}/");
                let firth = |forced: &str| {
                    rows.iter().any(|row| {
                        row.starts_with(&prefix)
                            && row.contains(&format!("/FirthRegression/{forced}/"))
                    })
                };
                assert!(firth("None"), "loco={loco} {prefix} inline: {rows:#?}");
                assert!(
                    firth("Some(true)"),
                    "loco={loco} {prefix} reprocess: {rows:#?}"
                );
            }
        }

        let builds = scan.projection_builds.lock().unwrap().clone();
        let mut per_pair: HashMap<(String, String), usize> = HashMap::new();
        for (set, chrom) in &builds {
            *per_pair
                .entry((
                    set.clone(),
                    if loco { chrom.clone() } else { String::new() },
                ))
                .or_default() += 1;
        }
        let chromosomes: &[&str] = if loco { &["chr1", "chr2"] } else { &[""] };
        let expected: HashMap<(String, String), usize> = SETS
            .iter()
            .flat_map(|set| {
                chromosomes
                    .iter()
                    .map(move |c| ((set.to_string(), c.to_string()), 1))
            })
            .collect();
        assert_eq!(per_pair, expected, "{chroms:?} loco={loco}: {builds:?}");

        // One watched phenotype, so a build keeps its index in every reading.
        let readings = scan.firth_readings.lock().unwrap();
        for (index, build) in builds.iter().enumerate() {
            let moments = readings
                .iter()
                .filter_map(|reading| reading.get(index).and_then(|(_, moments)| *moments))
                .next_back();
            assert_eq!(moments, Some(1), "{chroms:?} loco={loco} {build:?}");
        }
    }
}

/// A run has one sink. A repository set after capture replaces it, so the
/// run writes every row there and returns none; capture set after a
/// repository returns every row and writes none.
#[test]
fn the_sink_set_last_receives_every_row() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(temp.path(), &[("sink_qt", quantitative())], false);
    let rows = SETS.len() * 6;

    let written = Arc::new(Scan::default());
    let returned = prepared_runner(config.clone())
        .with_result_capture()
        .with_results_repository(Box::new(RowRecorder(Arc::clone(&written))))
        .run()
        .expect("run");
    assert!(
        returned.into_rows().is_none(),
        "a repository run returns no rows"
    );
    assert_eq!(written.rows.lock().unwrap().len(), rows);

    let unused = Arc::new(Scan::default());
    let returned = prepared_runner(config)
        .with_results_repository(Box::new(RowRecorder(Arc::clone(&unused))))
        .with_result_capture()
        .run()
        .expect("run")
        .into_rows()
        .expect("a capturing run returns its rows");
    assert_eq!(returned.len(), rows);
    assert!(unused.rows.lock().unwrap().is_empty());
}

/// A slice the manifest gives work on no chromosome of the plan decodes
/// nothing and is not a genotype pass. pop1's `absent_qt` is left only on
/// chr9, which the dataset does not hold, so its slice is loaded and
/// planned but scans no chromosome; `present_qt`'s slice scans chr2.
#[test]
fn a_slice_without_work_on_any_planned_chromosome_decodes_nothing() {
    for width in [None, std::num::NonZeroUsize::new(1)] {
        let temp = tempfile::tempdir().unwrap();
        let phenotypes = [
            ("absent_qt", quantitative()),
            ("present_qt", quantitative()),
        ];
        let mut config = config(temp.path(), &phenotypes, false);
        config.phenotype_slicing = crate::run::PhenotypeSlicing::width(width);
        let runner = prepared_runner(config).with_work_manifest(HashMap::from([(
            "pop1".to_string(),
            HashMap::from([
                ("chr9".to_string(), vec!["absent_qt".to_string()]),
                ("chr2".to_string(), vec!["present_qt".to_string()]),
            ]),
        )]));
        let scan = scan(runner);
        let counts = crate::streaming_runner::last_gwas_scan_counts();
        let expected = match width {
            None => (1, 1, vec![1]),
            Some(_) => (2, 1, vec![0, 1]),
        };
        assert_eq!(
            (
                counts.slices,
                counts.genotype_passes,
                counts.blocks_decoded_by_slice.clone()
            ),
            expected,
            "width={width:?}: {counts:?}"
        );
        assert_eq!(scan.chromosomes(), ["chr2"], "width={width:?}");
        assert_eq!(scan.rows_on("chr2"), 3, "width={width:?}");
    }
}
