//! The samples a PLINK ingest writes, in output order, and the one remap that
//! takes every bitmap from `.fam` indices into that order.
//!
//! `--filter-samples` picks the samples and `--optimize-layout` orders them.
//! Both are resolved into one ordered id list and one [`CachedSampleFilter`],
//! so each row is remapped once whichever of the two was asked for. The
//! committed `sample_ids` and the written bitmaps come from the same value, so
//! they cannot disagree about who sample `i` is.

use std::collections::HashSet;
use std::error::Error;
use std::io;
use std::sync::Arc;

use log::{info, warn};
use rayon::prelude::*;

use crate::optimize_layout::LayoutOptimization;
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::genetic_entity_repo::{CachedSampleFilter, ROW_PAR_THRESHOLD};
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};
use empiroar_genotype_io::sample_selection::{SampleFilterProvenance, SampleSelection};
use empiroar_identity::sample_utils::SampleIndex;

pub(super) struct OutputCohort {
    sample_ids: Vec<String>,
    /// `.fam` index -> output index. `None` when the output is the `.fam` in
    /// `.fam` order, which pays for no remap.
    remap: Option<CachedSampleFilter>,
    /// The `--filter-samples` cohort in `.fam` order, which the QC thresholds
    /// are counted over. `None` without `--filter-samples`.
    qc_samples: Option<Vec<String>>,
}

impl OutputCohort {
    /// Keep `filter_samples` (in `.fam` order; unknown ids warned, an empty
    /// result refused) and order what is kept by `layout`.
    pub(super) fn resolve(
        fam_ids: &[String],
        filter_samples: Option<&HashSet<String>>,
        filter_file: Option<SampleFilterProvenance<'_>>,
        layout: &LayoutOptimization,
    ) -> Result<Self, Box<dyn Error>> {
        let qc_samples = match filter_samples {
            Some(include) => {
                let selection =
                    SampleSelection::resolve(fam_ids, Some(include), None, filter_file, None)?;
                info!(
                    "--filter-samples keeps {} of {} samples",
                    selection.kept_count(),
                    fam_ids.len()
                );
                Some(selection.kept_sample_ids().to_vec())
            }
            None => None,
        };
        let kept = qc_samples.as_deref().unwrap_or(fam_ids);
        let sample_ids = match layout {
            LayoutOptimization::Disabled => kept.to_vec(),
            LayoutOptimization::NoOp { reason } => {
                warn!("{reason}");
                kept.to_vec()
            }
            LayoutOptimization::Active(spec) => {
                let permutation = spec.build_permutation(kept)?;
                info!(
                    "Layout optimization active: strategy={}, output sample order length={}",
                    spec.strategy.name(),
                    permutation.ordered_ids().len()
                );
                permutation.ordered_ids().to_vec()
            }
        };
        let remap = (sample_ids.as_slice() != fam_ids)
            .then(|| CachedSampleFilter::new(&sample_ids, &SampleIndex::from_borrowed(fam_ids)));
        Ok(Self {
            sample_ids,
            remap,
            qc_samples,
        })
    }

    pub(super) fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    pub(super) fn qc_samples(&self) -> Option<&[String]> {
        self.qc_samples.as_deref()
    }

    pub(super) fn needs_remap(&self) -> bool {
        self.remap.is_some()
    }
}

/// Decorates a source so every row's bitmaps address the output cohort.
///
/// Must sit above anything that counts in `.fam` index space (the PLINK
/// variant filter) and below anything that complements against the cohort
/// width (minor-allele encoding). Minor encoding does not depend on sample
/// order, so applying the layout order here, before it, writes the same rows
/// as ordering after it.
pub(super) struct OutputCohortSource<S: GenotypeBatchSource> {
    inner: S,
    cohort: Arc<OutputCohort>,
}

impl<S: GenotypeBatchSource> OutputCohortSource<S> {
    pub(super) fn wrap(inner: S, cohort: Arc<OutputCohort>) -> Self {
        Self { inner, cohort }
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for OutputCohortSource<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let mut batch = self.inner.next_batch(chrom, start, count)?;
        if let Some(remap) = &self.cohort.remap {
            batch
                .rows
                .par_iter_mut()
                .with_min_len(ROW_PAR_THRESHOLD)
                .for_each(|row| remap.apply_to_genotype(row.genotype_mut()));
        }
        Ok(batch)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.inner.get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.inner.get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.cohort.sample_ids.clone()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.inner.hard_calls()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_genotype_io::parquet_utils::SimulatedGenotypeSource;
    use empiroar_genotype_io::sample_selection::load_sample_id_set;
    use std::io::Write;

    fn set(names: &[String]) -> HashSet<String> {
        names.iter().cloned().collect()
    }

    #[test]
    fn no_filter_and_no_layout_is_the_fam_with_no_remap() {
        let fam = SimulatedGenotypeSource.get_sample_ids();
        let cohort = OutputCohort::resolve(&fam, None, None, &LayoutOptimization::Disabled)
            .expect("identity");
        assert!(!cohort.needs_remap());
        assert_eq!(cohort.sample_ids(), fam.as_slice());
        assert!(cohort.qc_samples().is_none());
    }

    #[test]
    fn a_full_cohort_filter_needs_no_remap_but_still_scopes_qc() {
        let fam = SimulatedGenotypeSource.get_sample_ids();
        let cohort =
            OutputCohort::resolve(&fam, Some(&set(&fam)), None, &LayoutOptimization::Disabled)
                .expect("every sample is kept");
        assert!(!cohort.needs_remap());
        assert_eq!(cohort.qc_samples(), Some(fam.as_slice()));
    }

    #[test]
    fn a_fam_filter_keeps_iids_in_dataset_order() {
        let fam_ids = vec![
            "SAMPLE_A".to_owned(),
            "SAMPLE_B".to_owned(),
            "SAMPLE_C".to_owned(),
        ];
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            file,
            "FAM001A SAMPLE_A 0 0 1 -9\nFAM001B SAMPLE_B 0 0 2 -9\n"
        )
        .expect("write fam");
        let path = file.path().to_str().expect("utf8");
        let include = load_sample_id_set(path).expect("read fam");
        let cohort = OutputCohort::resolve(
            &fam_ids,
            Some(&include),
            Some(SampleFilterProvenance {
                flag: "--filter-samples",
                path,
            }),
            &LayoutOptimization::Disabled,
        )
        .expect("two samples remain");
        assert_eq!(
            cohort.sample_ids(),
            ["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()].as_slice()
        );
        assert_eq!(cohort.qc_samples(), Some(cohort.sample_ids()));
        let mut written = cohort.sample_ids().to_vec();
        written.sort_unstable();
        let qc = crate::run::plink_export_qc_sample_ids(Some(path))
            .expect("qc reader")
            .expect("filter was set");
        assert_eq!(
            qc, written,
            "the export QC subset is the same IIDs, sorted for the matcher"
        );
    }

    #[test]
    fn a_one_column_filter_still_selects_those_ids() {
        let fam_ids = vec![
            "SAMPLE_A".to_owned(),
            "SAMPLE_B".to_owned(),
            "SAMPLE_C".to_owned(),
        ];
        let mut file = tempfile::NamedTempFile::new().expect("temp list");
        writeln!(file, "SAMPLE_A\nSAMPLE_C\n").expect("write list");
        let path = file.path().to_str().expect("utf8");
        let include = load_sample_id_set(path).expect("read list");
        let cohort = OutputCohort::resolve(
            &fam_ids,
            Some(&include),
            Some(SampleFilterProvenance {
                flag: "--filter-samples",
                path,
            }),
            &LayoutOptimization::Disabled,
        )
        .expect("two samples remain");
        assert_eq!(
            cohort.sample_ids(),
            ["SAMPLE_A".to_owned(), "SAMPLE_C".to_owned()].as_slice()
        );
    }

    #[test]
    fn an_inline_hash_stays_in_the_iid() {
        let fam_ids = vec!["IND1#note".to_owned(), "OTHER".to_owned()];
        let mut file = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(file, "FAM1 IND1#note 0 0 1").expect("write fam");
        let path = file.path().to_str().expect("utf8");
        let include = load_sample_id_set(path).expect("read fam");
        assert!(include.contains("IND1#note"));
        assert!(!include.contains("IND1"));
        assert!(!include.iter().any(|id| id.contains(' ')));
        let cohort = OutputCohort::resolve(
            &fam_ids,
            Some(&include),
            Some(SampleFilterProvenance {
                flag: "--filter-samples",
                path,
            }),
            &LayoutOptimization::Disabled,
        )
        .expect("the hashed iid matches");
        assert_eq!(cohort.sample_ids(), ["IND1#note".to_owned()].as_slice());
    }

    #[test]
    fn a_filter_matching_nobody_is_refused() {
        let err = OutputCohort::resolve(
            &["s0".to_owned()],
            Some(&set(&["nobody".to_owned()])),
            Some(SampleFilterProvenance {
                flag: "--filter-samples",
                path: "keep.txt",
            }),
            &LayoutOptimization::Disabled,
        )
        .err()
        .expect("an empty cohort must be refused");
        let msg = err.to_string();
        assert!(msg.contains("No samples remain"), "{msg}");
        assert!(msg.contains("--filter-samples"), "{msg}");
        assert!(msg.contains("keep.txt"), "{msg}");
        assert!(msg.contains("nobody"), "{msg}");
        assert!(msg.contains("s0"), "{msg}");
    }

    #[test]
    fn rows_are_renumbered_into_the_kept_cohort_in_fam_order() {
        let fam = SimulatedGenotypeSource.get_sample_ids();
        let kept: Vec<String> = fam.iter().skip(1).step_by(2).cloned().collect();
        let cohort =
            OutputCohort::resolve(&fam, Some(&set(&kept)), None, &LayoutOptimization::Disabled)
                .expect("half the cohort is kept");
        let decorated = OutputCohortSource::wrap(SimulatedGenotypeSource, Arc::new(cohort));
        assert_eq!(decorated.get_sample_ids(), kept);

        let original = SimulatedGenotypeSource.next_batch("chr1", 0, 5).unwrap();
        let narrowed = decorated.next_batch("chr1", 0, 5).unwrap();
        assert_eq!(narrowed.len(), original.len(), "no row is dropped");
        let exported = |old: u32| (old % 2 == 1).then_some(old / 2);
        for (before, after) in original.rows.iter().zip(narrowed.rows.iter()) {
            let (before, after) = (before.genotype(), after.genotype());
            for (old, new) in [
                (&before.hets, &after.hets),
                (&before.encoded_homs, &after.encoded_homs),
                (&before.missings, &after.missings),
            ] {
                let expected: Vec<u32> = old.iter().filter_map(exported).collect();
                assert_eq!(new.to_vec(), expected);
            }
        }
    }
}
