//! LOCO offset filtering for the quantitative ancestry kernel.
//!
//! These tests lock `process_variants_with_ancestry_residuals`: a present
//! non-finite offset stays out of the scored pack, and a present finite
//! `0.0` stays in.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use croaring::Bitmap;
    use ndarray::Array1;

    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_identity::sample_utils::SampleFilterBuilder;

    use crate::loco_offset_repo::{LocoOffsetData, LocoOffsetRepository};
    use crate::vectorized_batch_processor::{
        VectorizedBatchConfig, VectorizedBatchProcessorBuilder,
    };

    use super::super::quantitative::process_variants_with_ancestry_residuals;
    use crate::vectorized_batch_processor::QtTraitGroups;

    /// master index is in the ancestry. A present finite `0.0` stays in.
    #[test]
    fn qt_loco_subtraction_uses_master_indices_and_drops_absent_and_nan() {
        let master = vec![
            "s0".to_string(),
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
            "s5".to_string(),
            "s6".to_string(),
            "s7".to_string(),
        ];
        let mut repo = LocoOffsetRepository::new();
        repo.insert_for_test(
            "pop1".to_string(),
            "qt1".to_string(),
            LocoOffsetData {
                chromosome_offsets: HashMap::from([(
                    "chr1".to_string(),
                    HashMap::from([
                        ("s1".to_string(), 0.5),
                        ("s2".to_string(), f64::NAN),
                        ("s4".to_string(), -0.25),
                        ("s5".to_string(), 1.0),
                        ("s6".to_string(), f64::INFINITY),
                        ("s7".to_string(), 0.0),
                    ]),
                )]),
                sample_ids: master.clone(),
            },
            &master,
        );
        let mut config = VectorizedBatchConfig::default();
        config.min_qt_samples = 2;
        let processor = VectorizedBatchProcessorBuilder::new(
            master,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .with_loaded_phenotypes(qt1_loaded())
        .build()
        .expect("processor construction should succeed");

        let n_samples = processor.master_sample_ids().len();
        let residuals = Array1::from_vec(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]);
        let mut qt_present = Bitmap::new();
        for idx in 0..n_samples {
            qt_present.add(idx as u32);
        }
        let mut ancestry_residuals = HashMap::new();
        ancestry_residuals.insert(
            "qt1".to_string(),
            Arc::new(super::super::quantitative::intercept_residual(
                residuals, qt_present,
            )),
        );
        // Ancestry includes the missing row (s3), the present NaN (s2), and
        // the present +Inf (s6). Those three must not reach the pack.
        let ancestry = empiroar_identity::sample_utils::SampleSet::from_indices(
            &[1, 2, 3, 4, 5, 6, 7],
            "pop1".to_string(),
        );
        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples as u32)
            .with_ancestry_filter(&ancestry);
        let variant = ETXRoaringGenotype::new("chr1:1000:A:G".to_string());

        processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect("the scope opens");
        process_variants_with_ancestry_residuals(
            &processor,
            std::slice::from_ref(&variant),
            None,
            &ancestry_residuals,
            &sample_filter,
            "pop1",
            super::super::shared::ComplementScope::Master {
                master_n_samples: n_samples as u32,
            },
        )
        .expect("present finite offsets must not fail the QT path");

        let groups = processor
            .chromosome_scope()
            .and_then(|scope| scope.qt_groups().get(QtTraitGroups::CACHE_NAME, "pop1"))
            .expect("the chr1 scope keeps the groups");
        let (group, i) = groups.group_of("qt1").expect("qt1 is grouped");
        let pack = &group.packs()[i];
        let y_by_master = group.y_by_master(i);
        let finite: Vec<(usize, f64)> = y_by_master
            .iter()
            .enumerate()
            .filter(|(_, y)| y.is_finite())
            .map(|(idx, y)| (idx, *y))
            .collect();
        assert_eq!(
            pack.cohort.count() as usize,
            finite.len(),
            "cohort count and finite master entries must describe the same rows"
        );
        assert_eq!(
            finite,
            vec![
                (1, 11.0 - 0.5),
                (4, 14.0 - -0.25),
                (5, 15.0 - 1.0),
                (7, 17.0 - 0.0),
            ],
            "missing s3, NaN s2, and +Inf s6 stay out; finite 0.0 on s7 stays in"
        );
        assert!(
            !y_by_master[2].is_finite() && !y_by_master[6].is_finite(),
            "present non-finite offsets must not enter the pack the scorer reads"
        );
    }

    /// A present -Inf is excluded the same way as a present +Inf. The ancestry
    /// includes that master index, so exclusion is the finite check, not the
    /// ancestry bitmap.
    #[test]
    fn qt_loco_subtraction_drops_present_negative_infinity() {
        let master = vec!["s0".to_string(), "s1".to_string(), "s2".to_string()];
        let mut repo = LocoOffsetRepository::new();
        repo.insert_for_test(
            "pop1".to_string(),
            "qt1".to_string(),
            LocoOffsetData {
                chromosome_offsets: HashMap::from([(
                    "chr1".to_string(),
                    HashMap::from([
                        ("s0".to_string(), 0.25),
                        ("s1".to_string(), f64::NEG_INFINITY),
                        ("s2".to_string(), -0.5),
                    ]),
                )]),
                sample_ids: master.clone(),
            },
            &master,
        );
        let mut config = VectorizedBatchConfig::default();
        config.min_qt_samples = 2;
        let processor = VectorizedBatchProcessorBuilder::new(
            master,
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .with_loaded_phenotypes(qt1_loaded())
        .build()
        .expect("processor construction should succeed");

        let n_samples = processor.master_sample_ids().len();
        let residuals = Array1::from_vec(vec![1.0, 2.0, 4.0]);
        let mut qt_present = Bitmap::new();
        for idx in 0..n_samples {
            qt_present.add(idx as u32);
        }
        let mut ancestry_residuals = HashMap::new();
        ancestry_residuals.insert(
            "qt1".to_string(),
            Arc::new(super::super::quantitative::intercept_residual(
                residuals, qt_present,
            )),
        );
        let ancestry = empiroar_identity::sample_utils::SampleSet::from_indices(
            &[0, 1, 2],
            "pop1".to_string(),
        );
        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples as u32)
            .with_ancestry_filter(&ancestry);
        let variant = ETXRoaringGenotype::new("chr1:1000:A:G".to_string());

        processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect("the scope opens");
        process_variants_with_ancestry_residuals(
            &processor,
            std::slice::from_ref(&variant),
            None,
            &ancestry_residuals,
            &sample_filter,
            "pop1",
            super::super::shared::ComplementScope::Master {
                master_n_samples: n_samples as u32,
            },
        )
        .expect("present finite offsets must not fail the QT path");

        let groups = processor
            .chromosome_scope()
            .and_then(|scope| scope.qt_groups().get(QtTraitGroups::CACHE_NAME, "pop1"))
            .expect("the chr1 scope keeps the groups");
        let (group, i) = groups.group_of("qt1").expect("qt1 is grouped");
        let y_by_master = group.y_by_master(i);
        let finite: Vec<(usize, f64)> = y_by_master
            .iter()
            .enumerate()
            .filter(|(_, y)| y.is_finite())
            .map(|(idx, y)| (idx, *y))
            .collect();
        assert_eq!(finite, vec![(0, 1.0 - 0.25), (2, 4.0 - -0.5)]);
        assert!(!y_by_master[1].is_finite());
    }

    /// `qt1` loaded, so a scope reads its offsets. The values are unused:
    /// the tests hand the residuals in.
    fn qt1_loaded() -> crate::vectorized_batch_processor::LoadedPhenotypeIndex {
        crate::vectorized_batch_processor::LoadedPhenotypeIndex::new(
            Vec::new(),
            HashMap::from([("qt1".to_string(), (Array1::zeros(8), vec![false; 8]))]),
            HashMap::new(),
        )
    }
}
