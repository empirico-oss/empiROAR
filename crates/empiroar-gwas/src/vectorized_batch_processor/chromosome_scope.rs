//! Where null fits, QT trait groups and BT projections, with their Firth null state,
//! live: the slice's chromosome-invariant state, and the per-chromosome state
//! of the scope the scan is inside.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use dashmap::DashMap;

use super::cache::CacheKey;
use super::{PrecomputedProjection, QtTraitGroups};
use crate::entities::NullModel;
use crate::loco_offset_repo::LocoOffsetRepository;

/// The outcome of every null fit one owner made: the slice without LOCO, or
/// a [`ChromosomeScope`] with it. Keys carry no chromosome; the owner fixes
/// it. Written when the owner's fits run, read by block setup.
#[derive(Default)]
pub(super) struct NullFits {
    pub(super) models: DashMap<CacheKey, Arc<NullModel>>,
    /// Why a standard fit left no usable model.
    pub(super) unusable: DashMap<CacheKey, Arc<str>>,
    /// Why a Firth null fit failed.
    pub(super) firth_failures: DashMap<CacheKey, Arc<str>>,
}

impl NullFits {
    /// Drops every fit of `sample_set_id` and returns how many models there were.
    pub(super) fn clear_sample_set(&self, sample_set_id: &str) -> usize {
        let before = self.models.len();
        self.models
            .retain(|key, _| !key.is_for_sample_set(sample_set_id));
        self.unusable
            .retain(|key, _| !key.is_for_sample_set(sample_set_id));
        self.firth_failures
            .retain(|key, _| !key.is_for_sample_set(sample_set_id));
        before - self.models.len()
    }

    #[cfg(test)]
    pub(super) fn has_sample_set(&self, sample_set_id: &str) -> bool {
        self.models
            .iter()
            .any(|entry| entry.key().is_for_sample_set(sample_set_id))
    }
}

/// The [`NullFits`] that serve one chromosome.
pub(super) enum NullFitsHome<'a> {
    Slice(&'a NullFits),
    Scope(Arc<ChromosomeScope>),
}

impl std::ops::Deref for NullFitsHome<'_> {
    type Target = NullFits;

    fn deref(&self) -> &NullFits {
        match self {
            Self::Slice(fits) => fits,
            Self::Scope(scope) => &scope.null_fits,
        }
    }
}

/// Per-pair state keyed by `(name, sample set)`: a phenotype for binary state,
/// the quantitative cache name for a sample set's trait groups. The owner fixes the
/// chromosomes an entry serves: the slice owns chromosome-invariant entries,
/// a [`ChromosomeScope`] owns the entries built against its LOCO offsets.
pub(super) struct PairCache<T>(DashMap<CacheKey, Arc<T>>);

pub(super) type QtGroups = PairCache<QtTraitGroups>;
pub(super) type BtProjections = PairCache<PrecomputedProjection>;

impl<T> Default for PairCache<T> {
    fn default() -> Self {
        Self(DashMap::new())
    }
}

impl<T> PairCache<T> {
    /// The stored entry, or the one `build` returns, stored for later calls.
    pub(super) fn get_or_build(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        build: impl FnOnce() -> Result<Arc<T>, String>,
    ) -> Result<Arc<T>, String> {
        let key = CacheKey::for_pair(phenotype_id, sample_set_id);
        if let Some(entry) = self.0.get(&key) {
            return Ok(Arc::clone(entry.value()));
        }
        let entry = build()?;
        Ok(Arc::clone(self.0.entry(key).or_insert(entry).value()))
    }

    /// The held entry while `is_current` accepts it, else a fresh `build`
    /// that replaces it. For state that scores a set of phenotypes: a scan
    /// that moves to another set drops the previous one rather than keeping
    /// every set it has seen.
    ///
    /// The lookup and the insert are separate steps, so callers that score
    /// different sets of one sample set concurrently replace each other's
    /// entry and rebuild it. Each caller holds its own `Arc`, so results stay
    /// correct and only the build is repeated.
    pub(super) fn get_or_replace(
        &self,
        name: &str,
        sample_set_id: &str,
        is_current: impl Fn(&T) -> bool,
        build: impl FnOnce() -> Result<Arc<T>, String>,
    ) -> Result<Arc<T>, String> {
        if let Some(entry) = self.get(name, sample_set_id) {
            if is_current(&entry) {
                return Ok(entry);
            }
        }
        let entry = build()?;
        self.0
            .insert(CacheKey::for_pair(name, sample_set_id), Arc::clone(&entry));
        Ok(entry)
    }

    pub(super) fn get(&self, phenotype_id: &str, sample_set_id: &str) -> Option<Arc<T>> {
        self.0
            .get(&CacheKey::for_pair(phenotype_id, sample_set_id))
            .map(|entry| Arc::clone(entry.value()))
    }

    /// Drops every entry of `sample_set_id` and returns how many there were.
    pub(super) fn clear_sample_set(&self, sample_set_id: &str) -> usize {
        let before = self.0.len();
        self.0
            .retain(|key, _| !key.is_for_sample_set(sample_set_id));
        before - self.0.len()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

/// The scope's cache for one kind of per-pair state.
pub(super) trait ScopedPairState: Sized {
    fn in_scope(scope: &ChromosomeScope) -> &PairCache<Self>;
}

impl ScopedPairState for QtTraitGroups {
    fn in_scope(scope: &ChromosomeScope) -> &PairCache<Self> {
        &scope.qt_groups
    }
}

impl ScopedPairState for PrecomputedProjection {
    fn in_scope(scope: &ChromosomeScope) -> &PairCache<Self> {
        &scope.projections
    }
}

/// Where per-pair state for one chromosome is kept.
pub(super) enum PairHome<'a, T> {
    /// No LOCO: the state does not depend on the chromosome, so one entry
    /// per pair serves the slice.
    Slice(&'a PairCache<T>),
    /// LOCO, on the open scope's chromosome.
    Scope(Arc<ChromosomeScope>),
    /// LOCO, on another chromosome than the open scope's, which only a block
    /// spanning a boundary carries: the entry serves that block alone.
    Transient,
}

pub(super) type QtGroupHome<'a> = PairHome<'a, QtTraitGroups>;
pub(super) type ProjectionHome<'a> = PairHome<'a, PrecomputedProjection>;

impl<T: ScopedPairState> PairHome<'_, T> {
    fn cache(&self) -> Option<&PairCache<T>> {
        match self {
            Self::Slice(cache) => Some(cache),
            Self::Scope(scope) => Some(T::in_scope(scope)),
            Self::Transient => None,
        }
    }

    pub(super) fn get_or_build(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        build: impl FnOnce() -> Result<Arc<T>, String>,
    ) -> Result<Arc<T>, String> {
        match self.cache() {
            Some(cache) => cache.get_or_build(phenotype_id, sample_set_id, build),
            None => build(),
        }
    }

    pub(super) fn get_or_replace(
        &self,
        name: &str,
        sample_set_id: &str,
        is_current: impl Fn(&T) -> bool,
        build: impl FnOnce() -> Result<Arc<T>, String>,
    ) -> Result<Arc<T>, String> {
        match self.cache() {
            Some(cache) => cache.get_or_replace(name, sample_set_id, is_current, build),
            None => build(),
        }
    }

    /// The entry a build stored. A transient home stores none.
    pub(super) fn get(&self, phenotype_id: &str, sample_set_id: &str) -> Option<Arc<T>> {
        self.cache()?.get(phenotype_id, sample_set_id)
    }
}

/// Per-chromosome state, dropped when the scan leaves the chromosome. Its
/// chromosome is the cache-key spelling, so a dataset storing `1` opens a
/// scope that serves `chr1`. Under LOCO it holds the slice's offsets and
/// null fits on that chromosome and releases its own hold on both when it
/// closes. A cache shared by conditional rounds may still keep the last
/// read's offsets for the next round.
pub(super) struct ChromosomeScope {
    chromosome: String,
    /// The slice's LOCO offsets on this chromosome, read when the scope
    /// opened. `None` without LOCO.
    offsets: Option<Arc<LocoOffsetRepository>>,
    /// Offsets read for another chromosome while this scope is open. Only a block
    /// spanning a boundary reads one: a planned block whose rows decode off
    /// its plan, scored by a run that seals nothing (in memory, a
    /// conditional round).
    spanned_offsets: Mutex<HashMap<String, Arc<LocoOffsetRepository>>>,
    /// LOCO null fits on this chromosome, made when the scope opened.
    null_fits: NullFits,
    qt_groups: QtGroups,
    projections: BtProjections,
}

impl ChromosomeScope {
    fn new(chromosome: String, offsets: Option<Arc<LocoOffsetRepository>>) -> Self {
        Self {
            chromosome,
            offsets,
            spanned_offsets: Mutex::default(),
            null_fits: NullFits::default(),
            qt_groups: QtGroups::default(),
            projections: BtProjections::default(),
        }
    }

    /// The LOCO offsets on `chromosome`: this scope's, or those `read`
    /// returns for another chromosome, kept until the scope closes.
    pub(super) fn loco_offsets(
        &self,
        chromosome: &str,
        read: impl FnOnce() -> Result<Arc<LocoOffsetRepository>, String>,
    ) -> Result<Arc<LocoOffsetRepository>, String> {
        if self.serves(chromosome) {
            return self.offsets.clone().ok_or_else(|| {
                format!("internal error: the scope of '{chromosome}' holds no LOCO offsets")
            });
        }
        let spanned = || {
            self.spanned_offsets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        };
        if let Some(offsets) = spanned().get(chromosome) {
            return Ok(Arc::clone(offsets));
        }
        // Read with no lock held: the read decodes on the rayon pool, and a
        // worker waiting on it can run another pack build that comes here.
        // Builds that miss together each read; the first insert is kept.
        let offsets = read()?;
        Ok(Arc::clone(
            spanned().entry(chromosome.to_string()).or_insert(offsets),
        ))
    }

    /// `chromosome` is the cache-key spelling.
    pub(super) fn serves(&self, chromosome: &str) -> bool {
        self.chromosome == chromosome
    }

    /// The cache-key spelling of this scope's chromosome.
    pub(super) fn chromosome(&self) -> &str {
        &self.chromosome
    }

    #[cfg(test)]
    pub(super) fn qt_groups(&self) -> &QtGroups {
        &self.qt_groups
    }

    #[cfg(test)]
    pub(super) fn projections(&self) -> &BtProjections {
        &self.projections
    }
}

/// The scope of the chromosome being scanned. The runner opens one at a
/// chromosome's first scored block and closes it after the last.
#[derive(Default)]
pub(super) struct OpenChromosomeScope(RwLock<Option<Arc<ChromosomeScope>>>);

impl OpenChromosomeScope {
    /// `chromosome` is the cache-key spelling.
    pub(super) fn open(&self, chromosome: String, offsets: Option<Arc<LocoOffsetRepository>>) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) =
            Some(Arc::new(ChromosomeScope::new(chromosome, offsets)));
    }

    pub(super) fn close(&self) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(super) fn current(&self) -> Option<Arc<ChromosomeScope>> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::collections::HashSet;
    use std::sync::Arc;

    use croaring::Bitmap;
    use ndarray::{Array1, Array2};

    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::{SampleFilterBuilder, SampleSet};

    use crate::loco_offset_repo::{read_spy, LocoOffsetData, LocoOffsetRepository};
    use crate::vectorized_batch_processor::phenotype_index::LoadedPhenotypeIndex;
    use crate::vectorized_batch_processor::shared::ComplementScope;
    use crate::vectorized_batch_processor::variant_selection::VariantSelection;
    use crate::vectorized_batch_processor::QtTraitGroups;
    use crate::vectorized_batch_processor::{
        PrecomputedProjection, QtAncestryResidual, QtPrecomputedPack, VectorizedBatchConfig,
        VectorizedBatchProcessor, VectorizedBatchProcessorBuilder,
    };

    const N: usize = 48;
    const SETS: [(&str, std::ops::Range<u32>); 2] = [("pop1", 0..24), ("pop2", 24..48)];

    fn master() -> Vec<String> {
        (0..N).map(|i| format!("s{i}")).collect()
    }

    fn processor(
        phenotypes: &[&str],
        loco: Option<LocoOffsetRepository>,
    ) -> VectorizedBatchProcessor {
        let builder = builder(phenotypes, Vec::new());
        match loco {
            Some(repo) => builder.with_loco_offset_repository(Arc::new(repo)),
            None => builder,
        }
        .build()
        .expect("qt processor")
    }

    /// A processor over [`master`] with `quantitative` and `binary` loaded.
    fn builder(
        phenotypes: &[&str],
        binary: Vec<PhenotypeBitmap>,
    ) -> VectorizedBatchProcessorBuilder {
        let mut covariates = Array2::<f64>::zeros((N, 2));
        for i in 0..N {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = ((i * 3) % 7) as f64;
        }
        let quantitative = phenotypes
            .iter()
            .enumerate()
            .map(|(k, id)| {
                let values =
                    Array1::from_iter((0..N).map(|i| (i as f64) * 0.3 + ((i + k) % 4) as f64));
                ((*id).to_string(), (values, vec![false; N]))
            })
            .collect();
        let config = VectorizedBatchConfig {
            min_qt_samples: 2,
            ..VectorizedBatchConfig::default()
        };
        VectorizedBatchProcessorBuilder::new(
            master(),
            config,
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, Bitmap::from_range(0..N as u32))
        .with_covariate_column_names(vec!["intercept".to_string(), "cov".to_string()])
        .with_loaded_phenotypes(LoadedPhenotypeIndex::new(
            binary,
            quantitative,
            HashMap::new(),
        ))
    }

    /// `pop1` offsets for `phenotype` on each chromosome. A sample listed in
    /// `absent` for a chromosome has no offset there.
    fn loco(phenotype: &str, chromosomes: &[(&str, &[usize])]) -> LocoOffsetRepository {
        loco_of(&[phenotype], chromosomes)
    }

    /// [`loco`] for each of `phenotypes`.
    fn loco_of(phenotypes: &[&str], chromosomes: &[(&str, &[usize])]) -> LocoOffsetRepository {
        let master = master();
        let mut repo = LocoOffsetRepository::new();
        for phenotype in phenotypes {
            let chromosome_offsets = chromosomes
                .iter()
                .map(|(chromosome, absent)| {
                    let offsets = SETS[0]
                        .1
                        .clone()
                        .map(|i| i as usize)
                        .filter(|i| !absent.contains(i))
                        .map(|i| (master[i].clone(), 0.1 * ((i % 3) as f64 - 1.0)))
                        .collect();
                    ((*chromosome).to_string(), offsets)
                })
                .collect();
            repo.insert_for_test(
                SETS[0].0.to_string(),
                (*phenotype).to_string(),
                LocoOffsetData {
                    chromosome_offsets,
                    sample_ids: master.clone(),
                },
                &master,
            );
        }
        repo
    }

    /// Opens `chromosome`'s scope, as the runner does at its first block, and
    /// scores one block of `variant_chromosomes` for every set in `sets`.
    fn scan_block(
        processor: &VectorizedBatchProcessor,
        chromosome: &str,
        variant_chromosomes: &[&str],
        sets: &[(&str, std::ops::Range<u32>)],
    ) {
        scan_block_allowing(processor, chromosome, variant_chromosomes, sets, None);
    }

    /// [`scan_block`] scoring only the quantitative phenotypes in `allowed`.
    fn scan_block_allowing(
        processor: &VectorizedBatchProcessor,
        chromosome: &str,
        variant_chromosomes: &[&str],
        sets: &[(&str, std::ops::Range<u32>)],
        allowed: Option<&HashSet<String>>,
    ) {
        processor
            .open_chromosome_scope(chromosome, |_, _| true)
            .expect("the scope opens");
        let variants: Vec<ETXRoaringGenotype> = variant_chromosomes
            .iter()
            .map(|c| ETXRoaringGenotype::new(format!("{c}:100:A:G")))
            .collect();
        for (set, samples) in sets {
            let indices: Vec<u32> = samples.clone().collect();
            let ancestry = SampleSet::from_indices(&indices, (*set).to_string());
            let filter =
                SampleFilterBuilder::from_sample_count(N as u32).with_ancestry_filter(&ancestry);
            processor
                .process_quantitative_within(
                    &variants,
                    None,
                    &filter,
                    set,
                    allowed,
                    ComplementScope::Master {
                        master_n_samples: N as u32,
                    },
                )
                .expect("qt block");
        }
    }

    fn residual(
        processor: &VectorizedBatchProcessor,
        phenotype: &str,
        set: &str,
    ) -> Arc<QtAncestryResidual> {
        processor
            .cached_ancestry_residuals
            .get(&(phenotype.to_string(), set.to_string()))
            .map(|entry| Arc::clone(entry.value()))
            .expect("slice residual")
    }

    fn scope_groups(
        processor: &VectorizedBatchProcessor,
        chromosome: &str,
        set: &str,
    ) -> Option<Arc<QtTraitGroups>> {
        let scope = processor.chromosome_scope().expect("an open scope");
        assert!(scope.serves(chromosome));
        scope.qt_groups().get(QtTraitGroups::CACHE_NAME, set)
    }

    #[test]
    fn without_loco_one_group_set_per_sample_set_serves_every_chromosome_on_the_slice_basis() {
        let phenotypes = ["qt_a", "qt_b"];
        let processor = processor(&phenotypes, None);
        let key = QtTraitGroups::CACHE_NAME;
        scan_block(&processor, "chr1", &["chr1"], &SETS);
        let first: Vec<Arc<QtTraitGroups>> = SETS
            .iter()
            .map(|(set, _)| {
                processor
                    .qt_slice_groups
                    .get(key, set)
                    .expect("slice groups")
            })
            .collect();
        scan_block(&processor, "chr2", &["chr2"], &SETS);
        scan_block(&processor, "chr3", &["chr3", "chr4"], &SETS);

        assert_eq!(processor.qt_slice_groups.len(), SETS.len());
        for ((set, _), first) in SETS.iter().zip(&first) {
            let groups = processor.qt_slice_groups.get(key, set).unwrap();
            assert!(Arc::ptr_eq(&groups, first), "{set} was rebuilt");
            for phenotype in phenotypes {
                let pack = groups.pack(phenotype).expect("every phenotype is grouped");
                assert!(
                    Arc::ptr_eq(
                        &pack.transform,
                        &residual(&processor, phenotype, set).covariate_transform
                    ),
                    "{phenotype}/{set} does not share the slice transform"
                );
            }
        }
        assert_eq!(processor.chromosome_scope().unwrap().qt_groups().len(), 0);
    }

    #[test]
    fn a_scan_that_moves_to_another_phenotype_set_replaces_that_sets_groups() {
        let processor = processor(&["qt_a", "qt_b"], None);
        let pop1 = &SETS[..1];
        let get = || {
            processor
                .qt_slice_groups
                .get(QtTraitGroups::CACHE_NAME, "pop1")
        };
        scan_block(&processor, "chr1", &["chr1"], pop1);
        let both = get().expect("groups for both phenotypes");

        let only_a: HashSet<String> = HashSet::from(["qt_a".to_string()]);
        scan_block_allowing(&processor, "chr2", &["chr2"], pop1, Some(&only_a));
        let narrowed = get().expect("groups for qt_a");
        assert_eq!(
            processor.qt_slice_groups.len(),
            1,
            "one entry per sample set"
        );
        assert!(!Arc::ptr_eq(&both, &narrowed));
        assert!(both.pack("qt_b").is_some());
        assert!(narrowed.pack("qt_a").is_some() && narrowed.pack("qt_b").is_none());

        scan_block_allowing(&processor, "chr3", &["chr3"], pop1, Some(&only_a));
        assert!(
            Arc::ptr_eq(&narrowed, &get().unwrap()),
            "same set, no rebuild"
        );
    }

    #[test]
    fn with_loco_a_row_drop_rebuilds_only_that_chromosomes_basis() {
        let repo = loco("qt_a", &[("chr1", &[]), ("chr2", &[3]), ("chr3", &[])]);
        let processor = processor(&["qt_a"], Some(repo));
        let pop1 = &SETS[..1];
        let mut groups = Vec::new();
        for chromosome in ["chr1", "chr2", "chr3"] {
            scan_block(&processor, chromosome, &[chromosome], pop1);
            groups.push(scope_groups(&processor, chromosome, "pop1").expect("scope groups"));
        }
        let packs: Vec<&QtPrecomputedPack> = groups
            .iter()
            .map(|groups| groups.pack("qt_a").expect("qt_a is grouped"))
            .collect();
        let slice = residual(&processor, "qt_a", "pop1");

        let shares =
            |pack: &QtPrecomputedPack| Arc::ptr_eq(&pack.transform, &slice.covariate_transform);
        assert!(shares(packs[0]));
        assert!(!shares(packs[1]));
        assert!(shares(packs[2]));
        assert_eq!(packs[1].transform.rank(), packs[0].transform.rank());
        // The rebuilt transform is orthonormal on chr2's cohort, which lacks
        // sample 3; the slice transform is orthonormal on all of pop1.
        let pop1: Vec<usize> = (SETS[0].1.start as usize..SETS[0].1.end as usize).collect();
        let chr2_rows: Vec<usize> = pop1.iter().copied().filter(|&i| i != 3).collect();
        let covariates = processor.covariates_or_intercept();
        for (transform, rows) in [
            (&packs[1].transform, &chr2_rows),
            (&slice.covariate_transform, &pop1),
        ] {
            let q = transform.basis_on(covariates, rows);
            let gram = q.t().dot(&q);
            for ((r, c), value) in gram.indexed_iter() {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((value - expected).abs() < 1e-10, "QᵀQ[{r},{c}] = {value}");
            }
        }
        assert_eq!(processor.qt_slice_groups.len(), 0);
    }

    fn bt_phenotype(id: &str, k: usize) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: id.to_string(),
            cases: (0..N as u32)
                .filter(|i| (*i as usize + k) % 3 == 0)
                .collect(),
            missing: Bitmap::new(),
        }
    }

    /// A binary processor over [`SETS`] with its null models fit on
    /// `chromosomes`: for the slice without LOCO, in each scope as it opens
    /// with LOCO.
    fn bt_processor(
        phenotypes: &[PhenotypeBitmap],
        loco: Option<LocoOffsetRepository>,
        chromosomes: &[&str],
    ) -> VectorizedBatchProcessor {
        let mut covariates = Array2::<f64>::zeros((N, 2));
        for i in 0..N {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = ((i * 3) % 7) as f64;
        }
        let builder = VectorizedBatchProcessorBuilder::new(
            master(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, Bitmap::from_range(0..N as u32))
        .with_covariate_column_names(vec!["intercept".to_string(), "cov".to_string()]);
        let processor = match loco {
            Some(repo) => builder.with_loco_offset_repository(Arc::new(repo)),
            None => builder,
        }
        .build()
        .expect("bt processor");
        let chromosomes: std::collections::HashSet<String> =
            chromosomes.iter().map(|c| (*c).to_string()).collect();
        for (set, samples) in SETS {
            processor
                .fit_null_models(
                    phenotypes,
                    set,
                    Some(&samples.collect::<Bitmap>()),
                    Some(&chromosomes),
                )
                .expect("null models");
        }
        processor
    }

    /// [`scan_block`] for binary phenotypes.
    fn scan_bt_block(
        processor: &VectorizedBatchProcessor,
        chromosome: &str,
        variant_chromosomes: &[&str],
        phenotypes: &[PhenotypeBitmap],
        sets: &[(&str, std::ops::Range<u32>)],
    ) {
        processor
            .open_chromosome_scope(chromosome, |_, _| true)
            .expect("the scope opens");
        score_bt_block(processor, variant_chromosomes, phenotypes, sets).expect("bt block");
    }

    /// Scores one block of `variant_chromosomes` for every set in `sets`, in
    /// whatever scope is open.
    fn score_bt_block(
        processor: &VectorizedBatchProcessor,
        variant_chromosomes: &[&str],
        phenotypes: &[PhenotypeBitmap],
        sets: &[(&str, std::ops::Range<u32>)],
    ) -> Result<(), String> {
        let variants: Vec<ETXRoaringGenotype> = variant_chromosomes
            .iter()
            .map(|c| {
                let mut variant = ETXRoaringGenotype::new(format!("{c}:100:A:G"));
                (0..N as u32)
                    .filter(|i| i % 4 == 1)
                    .for_each(|i| variant.hets.add(i));
                variant
            })
            .collect();
        for (set, samples) in sets {
            let indices: Vec<u32> = samples.clone().collect();
            let ancestry = SampleSet::from_indices(&indices, (*set).to_string());
            let filter =
                SampleFilterBuilder::from_sample_count(N as u32).with_ancestry_filter(&ancestry);
            processor.process_binary_within(
                &variants,
                VariantSelection::All {
                    batch_len: variants.len(),
                },
                phenotypes,
                &filter,
                set,
                ComplementScope::Master {
                    master_n_samples: N as u32,
                },
            )?;
        }
        Ok(())
    }

    /// Without LOCO a projection does not depend on the chromosome, so
    /// one per (phenotype, set) serves every chromosome of the slice, its
    /// Firth null state with it. The phenotypes of a set keep the same
    /// samples, so they share one design, which holds that set's rows only.
    #[test]
    fn without_loco_one_projection_per_pair_serves_every_chromosome() {
        let phenotypes = [bt_phenotype("bt_a", 0), bt_phenotype("bt_b", 1)];
        let processor = bt_processor(&phenotypes, None, &["chr1"]);
        scan_bt_block(&processor, "chr1", &["chr1"], &phenotypes, &SETS);
        let first: Vec<Arc<PrecomputedProjection>> = SETS
            .iter()
            .flat_map(|(set, _)| phenotypes.iter().map(move |p| (p.id.as_str(), *set)))
            .map(|(p, set)| processor.bt_slice_projections.get(p, set).expect("slice"))
            .collect();
        scan_bt_block(&processor, "chr2", &["chr2"], &phenotypes, &SETS);
        scan_bt_block(&processor, "chr3", &["chr3", "chr4"], &phenotypes, &SETS);

        assert_eq!(
            processor.bt_slice_projections.len(),
            phenotypes.len() * SETS.len()
        );
        let pairs = SETS
            .iter()
            .flat_map(|(set, _)| phenotypes.iter().map(move |p| (p.id.as_str(), *set)));
        for ((phenotype, set), first) in pairs.zip(&first) {
            let projection = processor.bt_slice_projections.get(phenotype, set).unwrap();
            assert!(
                Arc::ptr_eq(&projection, first),
                "{phenotype}/{set} was rebuilt"
            );
        }
        for set_projections in first.chunks(phenotypes.len()) {
            let design = &set_projections[0].design;
            assert!(Arc::ptr_eq(design, &set_projections[1].design));
            assert_eq!(design.sample_indices().len(), N / SETS.len());
            assert_eq!(design.matrix().nrows(), design.sample_indices().len());
        }
        for projection in &first {
            let firth = projection.firth_null().expect("Firth null state");
            assert_eq!(firth.offsets().len(), N / SETS.len());
        }
        assert!(!Arc::ptr_eq(&first[0].design, &first[2].design));
        assert_eq!(processor.chromosome_scope().unwrap().projections().len(), 0);
    }

    /// With LOCO a projection is built against its chromosome's null fit, so
    /// the scope of that chromosome owns it and the slice holds none. A LOCO
    /// row drop on chr2 changes the kept samples there, so chr2's design is
    /// its own.
    #[test]
    fn with_loco_projections_live_in_their_chromosomes_scope() {
        let phenotypes = [bt_phenotype("bt_a", 0)];
        let chromosomes = ["chr1", "chr2", "chr3"];
        let repo = loco("bt_a", &[("chr1", &[]), ("chr2", &[3]), ("chr3", &[])]);
        let processor = bt_processor(&phenotypes, Some(repo), &chromosomes);
        let pop1 = &SETS[..1];
        let mut projections = Vec::new();
        for chromosome in chromosomes {
            scan_bt_block(&processor, chromosome, &[chromosome], &phenotypes, pop1);
            let scope = processor.chromosome_scope().expect("an open scope");
            assert!(scope.serves(chromosome));
            assert_eq!(scope.projections().len(), 1, "{chromosome}");
            projections.push(scope.projections().get("bt_a", "pop1").unwrap());
        }

        assert_eq!(processor.bt_slice_projections.len(), 0);
        assert!(!Arc::ptr_eq(&projections[0], &projections[2]));
        assert!(!projections[1].design.sample_indices().contains(&3));
        assert!(!Arc::ptr_eq(&projections[0].design, &projections[1].design));
        // Each chromosome's Firth null fit has its own LOCO offsets; chr2's
        // is gathered without the dropped sample.
        let offsets = |projection: &PrecomputedProjection| {
            projection
                .firth_null()
                .expect("Firth null state")
                .offsets()
                .len()
        };
        assert_eq!(offsets(&projections[0]), N / SETS.len());
        assert_eq!(offsets(&projections[1]), N / SETS.len() - 1);
    }

    /// A LOCO projection scored with no scope open would be rebuilt on every
    /// block, so binary scoring refuses instead, as quantitative scoring does.
    #[test]
    fn with_loco_binary_scoring_without_an_open_scope_is_an_error() {
        let phenotypes = [bt_phenotype("bt_a", 0)];
        let repo = loco("bt_a", &[("chr1", &[])]);
        let processor = bt_processor(&phenotypes, Some(repo), &["chr1"]);
        let error = score_bt_block(&processor, &["chr1"], &phenotypes, &SETS[..1])
            .expect_err("no scope is open");
        assert!(
            error.contains("no chromosome scope is open for LOCO binary projections"),
            "{error}"
        );
    }

    /// A LOCO pack scored with no scope open would be rebuilt on every
    /// block, so scoring refuses instead.
    #[test]
    fn with_loco_scoring_without_an_open_scope_is_an_error() {
        let processor = processor(&["qt_a"], Some(loco("qt_a", &[("chr1", &[])])));
        let (set, samples) = &SETS[0];
        let indices: Vec<u32> = samples.clone().collect();
        let ancestry = SampleSet::from_indices(&indices, (*set).to_string());
        let error = processor
            .process_quantitative_within(
                &[ETXRoaringGenotype::new("chr1:100:A:G".to_string())],
                None,
                &SampleFilterBuilder::from_sample_count(N as u32).with_ancestry_filter(&ancestry),
                set,
                None,
                ComplementScope::Master {
                    master_n_samples: N as u32,
                },
            )
            .expect_err("no scope is open");
        assert!(error.contains("no chromosome scope is open"), "{error}");
    }

    /// `pop1`'s offsets for each of `phenotypes` on each of `chromosomes`,
    /// as WGR writes them: one file per leaf, every file listing pop1's
    /// samples in the same order.
    fn write_root(phenotypes: &[String], chromosomes: &[&str]) -> tempfile::TempDir {
        use polars::prelude::*;
        let root = tempfile::tempdir().unwrap();
        let ids: Vec<String> = SETS[0].1.clone().map(|i| format!("s{i}")).collect();
        for (c, chromosome) in chromosomes.iter().enumerate() {
            for phenotype in phenotypes {
                let leaf = root
                    .path()
                    .join("sample_set_id=pop1")
                    .join(format!("chrom={chromosome}"))
                    .join(format!("phenotype_id={phenotype}"));
                std::fs::create_dir_all(&leaf).unwrap();
                let offsets: Vec<f64> = (0..ids.len())
                    .map(|i| 0.1 * (((i + c) % 3) as f64 - 1.0))
                    .collect();
                let mut frame = df!("sample_id" => ids.clone(), "loco_offset" => offsets).unwrap();
                let mut file = std::fs::File::create(leaf.join("offsets.parquet")).unwrap();
                ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
            }
        }
        root
    }

    /// Fitting a scope's binary null models and building its QT packs hash
    /// no master id. Every id hashed is the index build, the processor's one
    /// alignment check, and one row map per file decoded: each file the
    /// coverage count lists at open, and each file the scope reads.
    #[test]
    fn master_ids_are_hashed_per_build_and_file_read_never_per_fit() {
        let lookups = |pairs: usize| {
            let qt: Vec<String> = (0..pairs).map(|k| format!("hash_qt_{k}")).collect();
            let bt: Vec<PhenotypeBitmap> = (0..pairs)
                .map(|k| bt_phenotype(&format!("hash_bt_{k}"), k))
                .collect();
            let mut ids: Vec<String> = bt.iter().map(|p| p.id.clone()).collect();
            ids.extend(qt.iter().cloned());
            let root = write_root(&ids, &["chr1", "chr2"]);
            let pop1: Bitmap = SETS[0].1.clone().collect();
            let searches = vec![(
                "pop1".to_string(),
                Some(root.path().to_string_lossy().into_owned()),
                ids,
            )];
            let source = crate::loco_offset_repo::LocoOffsetCache::new()
                .open_source(
                    &searches,
                    &["chr1".to_string(), "chr2".to_string()],
                    &master(),
                    &[("pop1", &pop1)],
                )
                .expect("listed");
            let qt: Vec<&str> = qt.iter().map(String::as_str).collect();
            let processor = builder(&qt, bt.clone())
                .with_loco_source(Arc::clone(&source))
                .build()
                .expect("LOCO processor");
            processor
                .fit_null_models(&bt, "pop1", Some(&pop1), None)
                .expect("planned");
            scan_block(&processor, "chr1", &["chr1"], &SETS[..1]);
            let scope = processor.chromosome_scope().expect("an open scope");
            assert_eq!(scope.qt_groups().len(), 1, "one group set for pop1");
            assert_eq!(
                scope.null_fits.models.len(),
                2 * pairs,
                "standard and Firth"
            );
            source.master().id_lookups()
        };
        // 2 * pairs phenotypes, each with one file of pop1's rows per
        // chromosome: the count at open maps all 2 * 2 * pairs files, the
        // chr1 scope reads its 2 * pairs files.
        let pop1_rows = SETS[0].1.len();
        let expected = |pairs: usize| N + N + (4 * pairs + 2 * pairs) * pop1_rows;
        assert_eq!(lookups(2), expected(2));
        assert_eq!(lookups(6), expected(6));
    }

    /// Each of `sets`' offsets on chr1 for each of `phenotypes`.
    fn loco_over(
        sets: &[(&str, std::ops::Range<u32>)],
        phenotypes: &[&str],
    ) -> LocoOffsetRepository {
        let mut repo = LocoOffsetRepository::new();
        for (set, samples) in sets {
            for phenotype in phenotypes {
                let data = LocoOffsetData {
                    chromosome_offsets: HashMap::from([(
                        "chr1".to_string(),
                        samples
                            .clone()
                            .map(|i| (format!("s{i}"), 0.1 * ((i % 3) as f64 - 1.0)))
                            .collect(),
                    )]),
                    sample_ids: master(),
                };
                repo.insert_for_test(set.to_string(), phenotype.to_string(), data, &master());
            }
        }
        repo
    }

    /// A scope reads, per set, the binary phenotypes planned for fitting and
    /// the quantitative ones not declined for that set: a pair the
    /// case-count gate or coverage left out is not read, and a pair planned
    /// or declined in one set only is read in the other set as that set
    /// decided.
    #[test]
    fn a_scope_reads_only_each_sets_surviving_pairs() {
        let binary = vec![
            bt_phenotype("read_bt_kept", 0),
            bt_phenotype("read_bt_gated", 1),
            bt_phenotype("read_bt_pop2", 2),
        ];
        let ids = [
            "read_bt_kept",
            "read_bt_gated",
            "read_bt_pop2",
            "read_qt_kept",
            "read_qt_pop1_declined",
        ];
        let processor = builder(&["read_qt_kept", "read_qt_pop1_declined"], binary.clone())
            .with_loco_offset_repository(Arc::new(loco_over(&SETS, &ids)))
            .build()
            .expect("LOCO processor");
        let pop1: Bitmap = SETS[0].1.clone().collect();
        let pop2: Bitmap = SETS[1].1.clone().collect();
        processor
            .fit_null_models(&binary[..1], "pop1", Some(&pop1), None)
            .expect("planned");
        processor
            .fit_null_models(
                &[binary[0].clone(), binary[2].clone()],
                "pop2",
                Some(&pop2),
                None,
            )
            .expect("planned");
        processor.decline_pair("pop1", "read_qt_pop1_declined");
        processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect("the scope opens");

        let scope = processor.chromosome_scope().expect("an open scope");
        let offsets = scope.offsets.as_ref().expect("LOCO offsets");
        let read = |set: &str| -> Vec<&str> {
            ids.into_iter()
                .filter(|id| offsets.get_available_chromosomes(set, id).is_some())
                .collect()
        };
        assert_eq!(read("pop1"), ["read_bt_kept", "read_qt_kept"]);
        assert_eq!(
            read("pop2"),
            [
                "read_bt_kept",
                "read_bt_pop2",
                "read_qt_kept",
                "read_qt_pop1_declined"
            ]
        );
    }

    /// Binary phenotypes loaded with no null fits planned for a listed set
    /// would be scored with no null model, so the LOCO scope refuses to
    /// open. A set planned with nothing to fit opens.
    #[test]
    fn a_loco_scope_refuses_a_listed_set_with_no_plan() {
        let binary = vec![bt_phenotype("unplanned_bt", 0)];
        let processor = builder(&[], binary.clone())
            .with_loco_offset_repository(Arc::new(loco_over(&SETS, &["unplanned_bt"])))
            .build()
            .expect("LOCO processor");
        let no_plan = processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect_err("no set was planned");
        assert!(
            no_plan
                .to_string()
                .contains("no null fits planned for sample set 'pop1'"),
            "{no_plan}"
        );

        let pop1: Bitmap = SETS[0].1.clone().collect();
        processor
            .fit_null_models(&binary, "pop1", Some(&pop1), None)
            .expect("planned");
        let pop2_unplanned = processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect_err("pop2 was not planned");
        assert!(
            pop2_unplanned
                .to_string()
                .contains("no null fits planned for sample set 'pop2'"),
            "{pop2_unplanned}"
        );

        let pop2: Bitmap = SETS[1].1.clone().collect();
        processor
            .fit_null_models(&[], "pop2", Some(&pop2), None)
            .expect("planned with nothing to fit");
        processor
            .open_chromosome_scope("chr1", |_, _| true)
            .expect("every listed set is planned");
    }

    /// Two rounds that share a cache read the same phenotypes in whatever
    /// order each round's phenotype map iterates; the second round's first
    /// scope reuses the first round's last read.
    #[test]
    fn a_round_reuses_the_previous_rounds_read_whatever_its_phenotype_order() {
        let qt: Vec<String> = (0..6).map(|k| format!("reuse_qt_{k}")).collect();
        let root = write_root(&qt, &["chr1"]);
        let pop1: Bitmap = SETS[0].1.clone().collect();
        let searches = vec![(
            "pop1".to_string(),
            Some(root.path().to_string_lossy().into_owned()),
            qt.clone(),
        )];
        let cache = crate::loco_offset_repo::LocoOffsetCache::new();
        read_spy::watch(&qt[0]);
        let mut rounds = Vec::new();
        for order in [qt.clone(), qt.iter().rev().cloned().collect()] {
            let source = cache
                .open_source(
                    &searches,
                    &["chr1".to_string()],
                    &master(),
                    &[("pop1", &pop1)],
                )
                .expect("listed");
            let ids: Vec<&str> = order.iter().map(String::as_str).collect();
            let processor = builder(&ids, Vec::new())
                .with_loco_source(source)
                .build()
                .expect("LOCO processor");
            processor
                .open_chromosome_scope("chr1", |_, _| true)
                .expect("the scope opens");
            rounds.push(processor);
        }
        let reads = read_spy::take(&qt[0]);
        assert_eq!(reads.len(), 1, "the second round reads nothing");
        let offsets = |processor: &VectorizedBatchProcessor| {
            let scope = processor.chromosome_scope().expect("an open scope");
            Arc::clone(scope.offsets.as_ref().expect("LOCO offsets"))
        };
        assert!(Arc::ptr_eq(&offsets(&rounds[0]), &offsets(&rounds[1])));
    }

    /// A block spanning a boundary reads its second chromosome's LOCO
    /// offsets while its QT packs are built in parallel, one task per
    /// phenotype. The read itself decodes in parallel, so a worker waiting on
    /// it can run another phenotype's pack build; holding a lock across the
    /// read would let that build block on it on the same thread. The scan
    /// runs under a deadline so a hang fails the test.
    #[test]
    fn a_spanning_blocks_loco_read_does_not_hang_parallel_pack_builds() {
        let ids: Vec<String> = (0..6).map(|k| format!("span_hang_qt_{k}")).collect();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("scan pool");
            pool.install(|| {
                let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
                for _ in 0..8 {
                    let repo = loco_of(&ids, &[("chr1", &[]), ("chr2", &[])]);
                    let processor = processor(&ids, Some(repo));
                    scan_block(&processor, "chr1", &["chr1", "chr2"], &SETS[..1]);
                }
            });
            let _ = done.send(());
        });
        finished
            .recv_timeout(std::time::Duration::from_secs(120))
            .expect("the spanning LOCO scan finished before the deadline");
    }
}
