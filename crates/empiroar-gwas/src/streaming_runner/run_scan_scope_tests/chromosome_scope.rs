// Chromosome-scope lifetime: one stream entry, and one null or quantitative build, per chromosome.

/// Closing a scope refits nothing: one fit per (phenotype, set, model)
/// without LOCO and one per chromosome with it, while every chromosome still
/// scores. The spy records the standard and the Firth fit as separate calls.
#[test]
fn null_fits_are_once_per_pair_without_loco_and_once_per_chromosome_with_it() {
    for loco in [false, true] {
        for correction in [BinaryCorrection::None, BinaryCorrection::Firth] {
            let temp = tempfile::tempdir().unwrap();
            let id = format!("scope_spy_{loco}_{correction:?}").to_lowercase();
            let mut config = config(temp.path(), &[(id.as_str(), alternating_cases())], loco);
            config.binary_correction = correction;
            let scan = scan(prepared_runner(config));

            let models = if correction == BinaryCorrection::Firth {
                2
            } else {
                1
            };
            let fits = take_null_model_fit_chromosomes_for(&id);
            for set in SETS {
                let mut per_chromosome: HashMap<&str, usize> = HashMap::new();
                for (_, _, chrom) in fits.iter().filter(|(_, fit_set, _)| fit_set == set) {
                    *per_chromosome.entry(chrom.as_str()).or_default() += 1;
                }
                if loco {
                    assert_eq!(
                        per_chromosome,
                        HashMap::from([("chr1", models), ("chr2", models)]),
                        "{id} {set}: {fits:?}"
                    );
                } else {
                    assert_eq!(
                        per_chromosome.values().sum::<usize>(),
                        models,
                        "{id} {set}: {fits:?}"
                    );
                }
                for (chrom, _) in CHROMS {
                    let prefix = format!("{set}/{id}/{chrom}/");
                    assert!(
                        scan.sorted_rows()
                            .iter()
                            .any(|row| row.starts_with(&prefix)),
                        "{prefix} scores after chr1's scope closes"
                    );
                }
            }
        }
    }
}

/// LOCO null fits exist only while their chromosome's scope is open: at each
/// boundary the completing chromosome's standard and Firth fits are alive,
/// the earlier chromosome's are freed, and chr2 has none before its scope
/// opens. Without LOCO one fit per (set, model) serves both chromosomes until
/// the pass-end clear. No fit outlives the run.
#[test]
fn loco_null_fits_live_for_one_chromosome_and_slice_fits_for_the_pass() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("fit_life_{loco}");
        let config = config(temp.path(), &[(id.as_str(), alternating_cases())], loco);
        let scan = scan_watching_all(prepared_runner(config), &[], &[], &[&id]);

        let alive =
            |chrom: &str, is_alive: bool| vec![(chrom.to_string(), is_alive); 2 * SETS.len()];
        let expected = match loco {
            false => vec![alive("", true), alive("", true)],
            true => vec![
                alive("chr1", true),
                [alive("chr1", false), alive("chr2", true)].concat(),
            ],
        };
        assert_eq!(*scan.fit_lifetimes.lock().unwrap(), expected, "loco={loco}");
        assert_eq!(*scan.fits_alive_after_run.lock().unwrap(), 0, "loco={loco}");
    }
}

/// The slice's LOCO offsets are read when a chromosome's scope opens and are
/// released when it closes: at each boundary the completing chromosome's
/// read is alive and the earlier one's is not. Each pass reads its own
/// phenotypes only, so with a batch of one the QT phenotype is not read
/// until its pass. No read outlives the run.
#[test]
fn loco_offsets_are_read_per_slice_and_chromosome_and_released_with_the_scope() {
    let ids = ["offsets_life_bt", "offsets_life_qt"];
    let at = |a: &[(&str, bool)], b: &[(&str, bool)]| {
        let reads =
            |r: &[(&str, bool)]| r.iter().map(|(c, alive)| (c.to_string(), *alive)).collect();
        std::collections::BTreeMap::from([
            (ids[0].to_string(), reads(a)),
            (ids[1].to_string(), reads(b)),
        ])
    };
    let (chr1, chr2) = (("chr1", true), ("chr2", true));
    let (gone1, gone2) = (("chr1", false), ("chr2", false));
    for batch in [None, std::num::NonZeroUsize::new(1)] {
        let temp = tempfile::tempdir().unwrap();
        let phenotypes = [(ids[0], alternating_cases()), (ids[1], quantitative())];
        let mut config = config(temp.path(), &phenotypes, true);
        config.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch);
        let scan = scan_watching_all(prepared_runner(config), &[], &[], &ids);

        let expected = match batch {
            None => vec![at(&[chr1], &[chr1]), at(&[gone1, chr2], &[gone1, chr2])],
            Some(_) => vec![
                at(&[chr1], &[]),
                at(&[gone1, chr2], &[]),
                at(&[gone1, gone2], &[chr1]),
                at(&[gone1, gone2], &[gone1, chr2]),
            ],
        };
        assert_eq!(
            *scan.read_lifetimes.lock().unwrap(),
            expected,
            "batch={batch:?}"
        );
        assert_eq!(
            *scan.reads_alive_after_run.lock().unwrap(),
            0,
            "batch={batch:?}"
        );
    }
}

/// A QT trait group is built once per (phenotype set, sample set) without
/// LOCO, and once per chromosome with it, however many blocks the chromosome
/// spans: the slice keeps the first and the chromosome scope the second.
#[test]
fn qt_groups_are_built_once_per_set_without_loco_and_once_per_chromosome_with_it() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let id = format!("scope_qt_{loco}");
        let config = config(temp.path(), &[(id.as_str(), quantitative())], loco);
        let scan = scan_watching(streamed_in_order(config, &ordered(&CHROMS), 1), &[&id]);

        let builds: Vec<(String, String)> = scan
            .qt_builds
            .lock()
            .unwrap()
            .iter()
            .map(|(_, build)| (build.sample_set_id.clone(), build.chromosome.clone()))
            .collect();
        for set in SETS {
            let mut per_chromosome: HashMap<&str, usize> = HashMap::new();
            for (_, chrom) in builds.iter().filter(|(build_set, _)| build_set == set) {
                *per_chromosome.entry(chrom.as_str()).or_default() += 1;
            }
            if loco {
                assert_eq!(
                    per_chromosome,
                    HashMap::from([("chr1", 1), ("chr2", 1)]),
                    "{id} {set}: {builds:?}"
                );
            } else {
                assert_eq!(
                    per_chromosome.values().sum::<usize>(),
                    1,
                    "{id} {set}: {builds:?}"
                );
            }
            for (chrom, _) in CHROMS {
                let prefix = format!("{set}/{id}/{chrom}/");
                assert_eq!(
                    scan.sorted_rows()
                        .iter()
                        .filter(|row| row.starts_with(&prefix))
                        .count(),
                    3,
                    "{prefix}"
                );
            }
        }
    }
}

/// A metadata-free stream is blocked one chromosome at a time, so the scan
/// enters each chromosome once however the stream orders or blocks its
/// variants: interleaved in blocks of one, and ordered in blocks of two,
/// whose second block would otherwise hold chr1's last variant and chr2's
/// first. Each opens one scope per chromosome, fits once per set and model
/// in each scope with LOCO, and writes the rows of the chromosome-ordered
/// scan. LOCO offsets differ by chromosome, so a row scored with another
/// chromosome's offsets differs. A dataset storing `1` and `2` opens scopes
/// keyed `chr1` and `chr2`.
#[test]
fn a_stream_enters_each_chromosome_once_however_it_orders_or_blocks_variants() {
    for chroms in [CHROMS, UNPREFIXED] {
        for loco in [false, true] {
            let case = format!("{chroms:?} loco={loco}");
            let names = chroms.map(|(chrom, _)| chrom);
            let temp = tempfile::tempdir().unwrap();
            let phenotypes = [
                ("reappear_bt", alternating_cases()),
                ("reappear_qt", quantitative()),
            ];
            let config = config_over(temp.path(), &chroms, &phenotypes, loco);
            let order = ordered(&chroms);
            // Standard and Firth per set, in each of the two scopes with
            // LOCO and once for the slice without it.
            let fits = 2 * SETS.len() * if loco { 2 } else { 1 };
            let ordered_scan = scan(streamed_in_order(config.clone(), &order, 1));
            let ordered_fits = take_null_model_fit_chromosomes_for("reappear_bt").len();
            let interleaved_scan =
                scan(streamed_in_order(config.clone(), &interleaved(&chroms), 1));
            let interleaved_fits = take_null_model_fit_chromosomes_for("reappear_bt").len();
            let paired = scan(streamed_in_order(config, &order, 2));
            let paired_fits = take_null_model_fit_chromosomes_for("reappear_bt").len();
            assert_eq!(
                [ordered_fits, interleaved_fits, paired_fits],
                [fits; 3],
                "{case}"
            );

            for scanned in [&ordered_scan, &interleaved_scan, &paired] {
                assert_eq!(scanned.chromosomes(), names, "{case}");
            }
            let rows = ordered_scan.sorted_rows();
            assert_eq!(
                rows.len(),
                order.len() * SETS.len() * phenotypes.len(),
                "{case}: {rows:#?}"
            );
            assert_eq!(interleaved_scan.sorted_rows(), rows, "{case}");
            assert_rows_close(&paired.sorted_rows(), &rows, &case);
        }
    }
}

/// Rows equal in every identity field, with p-values and betas within
/// 1e-9 relative (absolute near zero). A null model refit when a chromosome
/// returns runs the same solve again, which MKL does not reproduce bit for
/// bit: a score-test beta of exactly zero can come back as -1e-17.
pub(super) fn assert_rows_close(actual: &[String], expected: &[String], case: &str) {
    const P_FIELD: usize = 6;
    const BETA_FIELD: usize = 7;
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
    }
    fn beta(field: &str) -> Option<f64> {
        field
            .strip_prefix("Some(")
            .and_then(|v| v.strip_suffix(')'))
            .map(|v| v.parse().unwrap())
    }
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (a, e) in actual.iter().zip(expected) {
        let (a_fields, e_fields): (Vec<_>, Vec<_>) =
            (a.split('/').collect(), e.split('/').collect());
        assert_eq!(a_fields.len(), e_fields.len(), "{case}: {a} vs {e}");
        for (index, (x, y)) in a_fields.iter().zip(&e_fields).enumerate() {
            let equal = match index {
                P_FIELD => close(
                    f64::from_bits(u64::from_str_radix(x, 16).unwrap()),
                    f64::from_bits(u64::from_str_radix(y, 16).unwrap()),
                ),
                BETA_FIELD => match (beta(x), beta(y)) {
                    (Some(bx), Some(by)) => close(bx, by),
                    (bx, by) => bx.is_none() && by.is_none(),
                },
                _ => x == y,
            };
            assert!(equal, "{case}: field {index} of {a} vs {e}");
        }
    }
}
