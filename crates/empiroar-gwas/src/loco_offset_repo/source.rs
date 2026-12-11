//! The run's LOCO offsets, read one `(phenotypes, chromosome)` at a time.
//!
//! Opening a source lists each sample set's partitioned root once and counts
//! every phenotype's finite offsets per chromosome over the set's samples.
//! Neither keeps an offset vector. A chromosome scope then reads the slice's
//! phenotypes on its own chromosome and drops them when it closes.

use super::read::{count_finite_offsets, list_partitioned_root, validate_root, PartitionCount};
use super::write::LocoOffsetRepository;
use super::{conflicting_trait_types, LocoCoverage, LocoTraitType};
use crate::entities::LocoSkipCause;
use crate::loco_offset_store::{MasterIndex, SampleCounts};
use croaring::Bitmap;
use log::{info, warn};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

/// Where a [`LocoSource`] reads one sample set's offsets on one chromosome.
trait OffsetFiles: Send + Sync {
    fn sample_set_ids(&self) -> Vec<&str>;

    fn chromosomes(&self, sample_set_id: &str) -> Vec<&str>;

    /// The `sample_set_id=<ID>/` directory `sample_set_id` was listed under;
    /// `None` when the set was not listed.
    fn search_dir(&self, sample_set_id: &str) -> Option<&Path>;

    /// Scatter `sample_set_id`'s offsets of `phenotypes` on `chromosome`
    /// into `into`.
    fn read(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        phenotypes: &HashSet<&str>,
        into: &mut LocoOffsetRepository,
    ) -> Result<(), String>;

    /// A [`PartitionCount`] for every listed phenotype of `sample_set_id` on
    /// `chromosome`, counting the `samples` that have a finite offset.
    fn count(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        master: &MasterIndex,
        samples: &Bitmap,
    ) -> Result<Vec<PartitionCount>, String>;
}

/// One listed set: the directory searched, and `chromosome -> (file,
/// phenotype)`. A set whose search matched nothing has no chromosome.
#[derive(Default)]
struct ListedSet {
    search_dir: PathBuf,
    by_chromosome: BTreeMap<String, Vec<(PathBuf, String)>>,
}

/// Every listed set, from one listing per set.
struct PartitionedFiles(BTreeMap<String, ListedSet>);

impl OffsetFiles for PartitionedFiles {
    fn sample_set_ids(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }

    fn chromosomes(&self, sample_set_id: &str) -> Vec<&str> {
        self.0
            .get(sample_set_id)
            .map(|set| set.by_chromosome.keys().map(String::as_str).collect())
            .unwrap_or_default()
    }

    fn search_dir(&self, sample_set_id: &str) -> Option<&Path> {
        self.0
            .get(sample_set_id)
            .map(|set| set.search_dir.as_path())
    }

    fn read(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        phenotypes: &HashSet<&str>,
        into: &mut LocoOffsetRepository,
    ) -> Result<(), String> {
        let wanted: Vec<(PathBuf, String)> = self
            .files(sample_set_id, chromosome)
            .iter()
            .filter(|(_, phenotype)| phenotypes.contains(phenotype.as_str()))
            .cloned()
            .collect();
        into.load_chromosome(sample_set_id, chromosome, &wanted)
            .map(|_| ())
    }

    fn count(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        master: &MasterIndex,
        samples: &Bitmap,
    ) -> Result<Vec<PartitionCount>, String> {
        let files = self.files(sample_set_id, chromosome);
        count_finite_offsets(sample_set_id, chromosome, files, master, samples)
    }
}

impl PartitionedFiles {
    fn files(&self, sample_set_id: &str, chromosome: &str) -> &[(PathBuf, String)] {
        self.0
            .get(sample_set_id)
            .and_then(|set| set.by_chromosome.get(chromosome))
            .map_or(&[], Vec::as_slice)
    }
}

/// The last `(phenotypes, chromosome)` a source read, kept by a
/// [`super::LocoOffsetCache`] that outlives the run.
pub(super) type RetainedRead = Mutex<Option<(ReadKey, Arc<LocoOffsetRepository>)>>;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ReadKey {
    phenotypes_by_set: Vec<(String, Vec<String>)>,
    chromosome: String,
}

/// Finite-offset counts of one sample set's phenotypes per chromosome, over
/// the set's samples, and the trait type WGR recorded fitting each phenotype
/// as. P × C integers; no offset is kept.
#[derive(Debug)]
pub(crate) struct SetCoverage {
    sample_set_id: String,
    /// The `sample_set_id=<ID>/` directory the set was listed under; `None`
    /// when it has no root.
    search_dir: Option<PathBuf>,
    n_ancestry: usize,
    counted: HashMap<String, HashMap<String, SampleCounts>>,
    trait_types: HashMap<String, LocoTraitType>,
}

impl SetCoverage {
    /// Refuse to test `phenotype_id` as `tested` when WGR recorded fitting
    /// its offsets as the other type: they come from another model. Offsets
    /// with no recorded type are not checked.
    pub(super) fn check_trait_type(
        &self,
        phenotype_id: &str,
        tested: LocoTraitType,
        root: &str,
    ) -> Result<(), String> {
        match self.trait_types.get(phenotype_id) {
            Some(&fitted) if fitted != tested => Err(format!(
                "gwas loaded phenotype '{phenotype_id}' for sample set '{}' as {tested}, but wgr \
                 fitted its LOCO offsets under '{root}' as {fitted}, so the offsets come from a \
                 different model. Give wgr and gwas the same trait type (--trait-type, or \
                 trait_type= from Python), or rerun wgr for this phenotype.",
                self.sample_set_id
            )),
            _ => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn finite(&self, phenotype_id: &str, chromosome: &str) -> Option<usize> {
        Some(self.counted.get(phenotype_id)?.get(chromosome)?.finite)
    }

    /// Whether `phenotype_id` has offsets on every `required_chromosomes`
    /// entry for at least `min_samples` of the set's samples.
    ///
    /// An absent chromosome outranks a partition none of the set's samples
    /// appears in, which outranks a sparse one, so a gap is never
    /// reported as sparse. A missing-offset reason names every absent
    /// chromosome and not the phenotype, so a refusal can list every
    /// phenotype missing the same chromosomes on one line.
    pub(crate) fn classify(
        &self,
        phenotype_id: &str,
        required_chromosomes: &[String],
        min_samples: usize,
    ) -> LocoCoverage {
        let sample_set_id = &self.sample_set_id;
        if self.counted.is_empty() {
            let reason = match &self.search_dir {
                Some(search_dir) => format!(
                    "nothing under '{dir}' matched sample set '{sample_set_id}' on the \
                     requested phenotypes and chromosomes (expected \
                     {dir}/chrom=<CHR>/phenotype_id=<PHE>/*.parquet)",
                    dir = search_dir.display()
                ),
                None => format!(
                    "sample set '{sample_set_id}' has no LOCO root, while LOCO offsets are \
                     configured for other sample sets"
                ),
            };
            return LocoCoverage::Missing {
                cause: LocoSkipCause::SearchPathEmpty,
                reason,
            };
        }
        let Some(by_chromosome) = self.counted.get(phenotype_id) else {
            return LocoCoverage::Missing {
                cause: LocoSkipCause::PartitionAbsent,
                reason: "no LOCO offset partition for this phenotype".to_string(),
            };
        };
        let absent: Vec<String> = required_chromosomes
            .iter()
            .filter(|chromosome| !by_chromosome.contains_key(chromosome.as_str()))
            .map(|chromosome| format!("'{chromosome}'"))
            .collect();
        if !absent.is_empty() {
            let noun = if absent.len() == 1 {
                "chromosome"
            } else {
                "chromosomes"
            };
            return LocoCoverage::Missing {
                cause: LocoSkipCause::PartitionAbsent,
                reason: format!("{noun} {} absent from LOCO offsets", absent.join(", ")),
            };
        }
        let unmatched: Vec<String> = required_chromosomes
            .iter()
            .filter(|chromosome| by_chromosome[chromosome.as_str()].matched == 0)
            .map(|chromosome| format!("'{chromosome}'"))
            .collect();
        if self.n_ancestry > 0 && !unmatched.is_empty() {
            return LocoCoverage::Missing {
                cause: LocoSkipCause::NoSampleOverlap,
                reason: format!(
                    "none of the {} ancestry samples appears in the LOCO offsets on {} (the \
                     offsets are keyed on other sample ids)",
                    self.n_ancestry,
                    unmatched.join(", ")
                ),
            };
        }
        for chromosome in required_chromosomes {
            let usable = by_chromosome[chromosome.as_str()].finite;
            if usable < min_samples {
                return LocoCoverage::Missing {
                    cause: LocoSkipCause::BelowMinSamples,
                    reason: format!(
                        "only {usable}/{} ancestry samples have finite LOCO offsets on chromosome \
                         '{chromosome}' for sample set '{sample_set_id}' phenotype \
                         '{phenotype_id}' (min required: {min_samples})",
                        self.n_ancestry
                    ),
                };
            }
        }
        LocoCoverage::Sufficient
    }
}

fn load_error(sample_set_id: &str, root: &str, error: impl std::fmt::Display) -> String {
    format!("Failed to load LOCO offsets for '{sample_set_id}' from root '{root}':\n{error}")
}

/// A run's LOCO offsets: the listing, the master index every read aligns
/// to, and each set's coverage. Reads hold one chromosome.
pub(crate) struct LocoSource {
    master: Arc<MasterIndex>,
    files: Box<dyn OffsetFiles>,
    /// Coverage per set, with the samples it was counted over.
    coverage: Mutex<HashMap<String, (Bitmap, Arc<SetCoverage>)>>,
    /// The slot of the cache that opened this source, which keeps the last
    /// read for the next run sharing the cache. A plain run's cache is gone
    /// after prepare, so this upgrades to nothing and a closed scope releases
    /// its offsets.
    retained: Weak<RetainedRead>,
    /// The read a previous run sharing the cache made last, handed over when
    /// this run reopened the cache. The first read takes it, reusing it when
    /// it asks for the same `(phenotypes, chromosome)`.
    carried: Mutex<Option<(ReadKey, Arc<LocoOffsetRepository>)>>,
}

impl LocoSource {
    fn new(
        master: Arc<MasterIndex>,
        files: Box<dyn OffsetFiles>,
        retained: Weak<RetainedRead>,
    ) -> Self {
        Self {
            master,
            files,
            coverage: Mutex::new(HashMap::new()),
            retained,
            carried: Mutex::new(None),
        }
    }

    /// List each searched root on `chromosomes` and count each set's coverage over its
    /// samples in `ancestries`. The caller opens a source only for a run
    /// that uses LOCO, so a set with no root, like a set whose listing
    /// matches nothing, has no files and its pairs classify as
    /// [`LocoSkipCause::SearchPathEmpty`]. A set whose every phenotype was
    /// gated is not listed. An unreadable file, or a leaf whose files
    /// overlap, fails the open.
    pub(super) fn open(
        sample_set_searches: &[(String, Option<String>, Vec<String>)],
        chromosomes: &[String],
        master_sample_ids: &[String],
        ancestries: &[(&str, &Bitmap)],
        retained: Weak<RetainedRead>,
    ) -> Result<Self, Box<dyn Error>> {
        if master_sample_ids.is_empty() {
            return Err(
                "LOCO offsets need the genotype dataset's sample ids, and the dataset \
                        lists none"
                    .into(),
            );
        }
        let mut listing = BTreeMap::new();
        let mut roots = HashMap::new();
        for (sample_set_id, root, phenotypes) in sample_set_searches {
            let Some(root) = root else {
                info!("No LOCO offsets configured for '{sample_set_id}'");
                continue;
            };
            validate_root(Path::new(root), sample_set_id)
                .map_err(|error| load_error(sample_set_id, root, error))?;
            if phenotypes.is_empty() {
                info!(
                    "Skipping LOCO offset load for '{sample_set_id}': every requested phenotype \
                     was gated or has no value"
                );
                continue;
            }
            let (search_dir, files) =
                list_partitioned_root(Path::new(root), sample_set_id, phenotypes, chromosomes)
                    .map_err(|error| load_error(sample_set_id, root, error))?;
            if files.is_empty() {
                warn!(
                    "No LOCO offset partition under '{root}' for sample set '{sample_set_id}' \
                     matches its {} requested phenotype(s) on {} chromosome(s)",
                    phenotypes.len(),
                    chromosomes.len()
                );
            }
            let set: &mut ListedSet = listing.entry(sample_set_id.clone()).or_default();
            set.search_dir = search_dir;
            for (path, chromosome, phenotype) in files {
                set.by_chromosome
                    .entry(chromosome)
                    .or_default()
                    .push((path, phenotype));
            }
            roots.insert(sample_set_id.as_str(), root.as_str());
        }
        let source = Self::new(
            Arc::new(MasterIndex::new(master_sample_ids)),
            Box::new(PartitionedFiles(listing)),
            retained,
        );
        for (sample_set_id, ancestry) in ancestries {
            source.coverage(sample_set_id, ancestry).map_err(|error| {
                match roots.get(sample_set_id) {
                    Some(root) => load_error(sample_set_id, root, error),
                    None => error,
                }
            })?;
        }
        info!(
            "LOCO on: {} rooted sample set(s), {} listed",
            sample_set_searches
                .iter()
                .filter(|(_, root, _)| root.is_some())
                .count(),
            source.files.sample_set_ids().len()
        );
        Ok(source)
    }

    pub(crate) fn master(&self) -> &MasterIndex {
        &self.master
    }

    /// The sample sets with a listed root.
    pub(crate) fn sample_set_ids(&self) -> Vec<&str> {
        self.files.sample_set_ids()
    }

    /// Take the cache slot's last read for this run's first read. The cache
    /// may be dropped before this run scans, as the last round's is.
    pub(super) fn carry_retained_read(&self) {
        if let Some(slot) = self.retained.upgrade() {
            let kept = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            *self.carried.lock().unwrap_or_else(|e| e.into_inner()) = kept;
        }
    }

    /// `sample_set_id`'s coverage over `ancestry`, counted once over each
    /// listed chromosome in turn without keeping an offset.
    pub(crate) fn coverage(
        &self,
        sample_set_id: &str,
        ancestry: &Bitmap,
    ) -> Result<Arc<SetCoverage>, String> {
        let by_set = || self.coverage.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((counted_over, coverage)) = by_set().get(sample_set_id) {
            if counted_over == ancestry {
                return Ok(Arc::clone(coverage));
            }
        }
        // Counted with no lock held: the count decodes on the rayon pool.
        let mut samples = ancestry.clone();
        samples.remove_range(self.master.len() as u32..);
        let mut counted: HashMap<String, HashMap<String, SampleCounts>> = HashMap::new();
        let mut trait_types: HashMap<String, LocoTraitType> = HashMap::new();
        for chromosome in self.files.chromosomes(sample_set_id) {
            let counts = self
                .files
                .count(sample_set_id, chromosome, &self.master, &samples)?;
            for count in counts {
                let recorded = trait_types.get(&count.phenotype_id).copied();
                let merged = LocoTraitType::merge(recorded, count.trait_type)
                    .map_err(|_| conflicting_trait_types(sample_set_id, &count.phenotype_id))?;
                if let (None, Some(trait_type)) = (recorded, merged) {
                    trait_types.insert(count.phenotype_id.clone(), trait_type);
                }
                let partition = counted
                    .entry(count.phenotype_id)
                    .or_default()
                    .entry(count.chromosome)
                    .or_default();
                partition.matched += count.counts.matched;
                partition.finite += count.counts.finite;
            }
        }
        let coverage = Arc::new(SetCoverage {
            sample_set_id: sample_set_id.to_string(),
            search_dir: self.files.search_dir(sample_set_id).map(Path::to_path_buf),
            n_ancestry: samples.cardinality() as usize,
            counted,
            trait_types,
        });
        by_set().insert(
            sample_set_id.to_string(),
            (ancestry.clone(), Arc::clone(&coverage)),
        );
        Ok(coverage)
    }

    /// Refuse the run when WGR recorded fitting the offsets of a pair in
    /// `sample_set_searches` as a type other than the one `loaded` gives its
    /// phenotype. The types were decoded with the coverage the open counted,
    /// so nothing is read. A phenotype absent from `loaded` is not checked.
    pub(crate) fn check_trait_types(
        &self,
        sample_set_searches: &[(String, Option<String>, Vec<String>)],
        loaded: &HashMap<&str, LocoTraitType>,
    ) -> Result<(), String> {
        let by_set = self.coverage.lock().unwrap_or_else(|e| e.into_inner());
        for (sample_set_id, root, phenotypes) in sample_set_searches {
            let (Some((_, coverage)), Some(root)) = (by_set.get(sample_set_id), root) else {
                continue;
            };
            for phenotype_id in phenotypes {
                if let Some(&tested) = loaded.get(phenotype_id.as_str()) {
                    coverage.check_trait_type(phenotype_id, tested, root)?;
                }
            }
        }
        Ok(())
    }

    /// Each set's offsets of its phenotypes in `phenotypes_by_set` on
    /// `chromosome`, aligned to the source's master index.
    pub(crate) fn read(
        &self,
        phenotypes_by_set: &[(String, Vec<String>)],
        chromosome: &str,
    ) -> Result<Arc<LocoOffsetRepository>, String> {
        let key = ReadKey {
            phenotypes_by_set: phenotypes_by_set.to_vec(),
            chromosome: chromosome.to_string(),
        };
        let carried = self
            .carried
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let retained = self.retained.upgrade();
        let kept = retained
            .as_ref()
            .and_then(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take());
        // A kept read for another key drops at the end of this statement,
        // before the read below, so one chromosome stays resident.
        let reused = match carried.or(kept) {
            Some((kept_key, offsets)) if kept_key == key => Some(offsets),
            _ => None,
        };
        let offsets = match reused {
            Some(offsets) => offsets,
            None => {
                let mut offsets = LocoOffsetRepository::with_master(Arc::clone(&self.master));
                for (sample_set_id, phenotypes) in phenotypes_by_set {
                    let wanted: HashSet<&str> = phenotypes.iter().map(String::as_str).collect();
                    self.files
                        .read(sample_set_id, chromosome, &wanted, &mut offsets)?;
                }
                let offsets = Arc::new(offsets);
                #[cfg(test)]
                spy::record(phenotypes_by_set, chromosome, &offsets);
                offsets
            }
        };
        if let Some(slot) = retained {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, Arc::clone(&offsets)));
        }
        Ok(offsets)
    }
}

/// Offsets already in memory, served one chromosome at a time like a root:
/// a read copies the slice's phenotypes, a count counts rebuilt file rows.
#[cfg(test)]
struct ResidentFiles(LocoOffsetRepository);

#[cfg(test)]
impl OffsetFiles for ResidentFiles {
    fn sample_set_ids(&self) -> Vec<&str> {
        self.0.sample_set_ids()
    }

    fn chromosomes(&self, sample_set_id: &str) -> Vec<&str> {
        self.0.chromosomes_of(sample_set_id)
    }

    fn search_dir(&self, _sample_set_id: &str) -> Option<&Path> {
        None
    }

    fn read(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        phenotypes: &HashSet<&str>,
        into: &mut LocoOffsetRepository,
    ) -> Result<(), String> {
        into.copy_chromosome_from(&self.0, sample_set_id, chromosome, phenotypes);
        Ok(())
    }

    fn count(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        master: &MasterIndex,
        samples: &Bitmap,
    ) -> Result<Vec<PartitionCount>, String> {
        Ok(self
            .0
            .rows_on(sample_set_id, chromosome)
            .into_iter()
            .map(|(phenotype_id, rows)| {
                let row_map = crate::loco_offset_store::RowMap::new(master, &rows);
                PartitionCount {
                    counts: rows.sample_counts(&row_map, samples),
                    phenotype_id,
                    chromosome: chromosome.to_string(),
                    trait_type: None,
                }
            })
            .collect())
    }
}

#[cfg(test)]
impl LocoSource {
    /// A source over offsets built in memory, aligned to their own master
    /// index. Nothing retains its reads.
    pub(crate) fn resident(offsets: LocoOffsetRepository) -> Self {
        Self::new(
            Arc::clone(offsets.master()),
            Box::new(ResidentFiles(offsets)),
            Weak::new(),
        )
    }
}

/// The reads of registered phenotypes, each held weakly.
#[cfg(test)]
pub(crate) mod spy {
    use super::LocoOffsetRepository;
    use std::sync::{Arc, LazyLock, Weak};

    #[derive(Clone)]
    pub(crate) struct LocoRead {
        pub(crate) chromosome: String,
        pub(crate) offsets: Weak<LocoOffsetRepository>,
    }

    static READS: LazyLock<dashmap::DashMap<String, Vec<LocoRead>>> =
        LazyLock::new(dashmap::DashMap::new);

    /// Record the reads that include `phenotype_id` until [`take`].
    pub(crate) fn watch(phenotype_id: &str) {
        READS.insert(phenotype_id.to_string(), Vec::new());
    }

    pub(crate) fn reads(phenotype_id: &str) -> Vec<LocoRead> {
        READS
            .get(phenotype_id)
            .map(|reads| reads.clone())
            .unwrap_or_default()
    }

    pub(crate) fn take(phenotype_id: &str) -> Vec<LocoRead> {
        READS
            .remove(phenotype_id)
            .map(|(_, reads)| reads)
            .unwrap_or_default()
    }

    pub(super) fn record(
        phenotypes_by_set: &[(String, Vec<String>)],
        chromosome: &str,
        offsets: &Arc<LocoOffsetRepository>,
    ) {
        let mut phenotypes: Vec<&String> = phenotypes_by_set
            .iter()
            .flat_map(|(_, phenotypes)| phenotypes)
            .collect();
        phenotypes.sort_unstable();
        phenotypes.dedup();
        for phenotype_id in phenotypes {
            if let Some(mut reads) = READS.get_mut(phenotype_id) {
                reads.push(LocoRead {
                    chromosome: chromosome.to_string(),
                    offsets: Arc::downgrade(offsets),
                });
            }
        }
    }
}

#[cfg(test)]
mod open_tests {
    use super::LocoSource;
    use std::sync::Weak;

    fn open(searches: &[(String, Option<String>, Vec<String>)]) -> LocoSource {
        let master = vec!["s1".to_string()];
        LocoSource::open(searches, &["chr1".to_string()], &master, &[], Weak::new()).expect("open")
    }

    /// A gated rooted set and a rootless set both list nothing.
    #[test]
    fn a_source_with_nothing_listed_opens() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().display().to_string();
        let gated = [
            ("pop1".to_string(), Some(root), Vec::new()),
            ("pop2".to_string(), None, vec!["bt".to_string()]),
        ];
        assert!(open(&gated).sample_set_ids().is_empty());
    }

    /// A batch step whose only set has no root still classifies it as a
    /// missing offset, naming the missing root.
    #[test]
    fn a_rootless_set_is_search_path_empty() {
        let rootless = [("pop1".to_string(), None, vec!["bt".to_string()])];
        let coverage = open(&rootless)
            .coverage("pop1", &croaring::Bitmap::of(&[0]))
            .unwrap();
        let crate::loco_offset_repo::LocoCoverage::Missing { cause, reason } =
            coverage.classify("bt", &["chr1".to_string()], 1)
        else {
            panic!("a rootless set has no offsets");
        };
        assert_eq!(cause, crate::entities::LocoSkipCause::SearchPathEmpty);
        assert!(reason.contains("'pop1' has no LOCO root"), "{reason}");
    }
}
