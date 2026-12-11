//! Resolve a variant-list argument: a plain id file, an `ld-prune` output
//! root, one sample-set partition of that root, or inline ids.
//!
//! An `ld-prune` root is read through the receipts its run-metadata
//! envelopes record (`per_chromosome[].prune_in_path`), never by listing
//! `sample_set_id=*/chrom=*/prune.in`. A root can hold several envelopes:
//! `append-skip-existing` resumes add one per run, and `overwrite` leaves the
//! old ones in place. Each (sample set, chromosome) partition is read from
//! its owner, the newest non-failed envelope with a non-empty receipt for it.
//!
//! The command states its sample-set context with [`SampleSetBinding`]; the
//! resolver never inspects command configuration.

// A `VariantSourceError` is returned at most once per resolution, never per
// variant, and its largest variant carries the copyable fields its message
// needs, so boxing it would buy nothing.
#![allow(clippy::result_large_err)]

mod classify;
mod error;
mod manifest;
mod resolved;
mod rfc3339;
mod single_flight;
#[cfg(test)]
mod test_fixtures;

pub use classify::{InlineIds, VariantListSource};
pub use error::{UnownedCause, VariantSourceError};
pub use resolved::{ResolvedVariantList, VariantListSourceKind, VariantListSourceProvenance};

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use empiroar_storage::StorageBackend;
use resolved::ResolutionKey;
use serde::{Deserialize, Serialize};
use single_flight::SingleFlight;

/// The three files one `ld-prune` partition writes, as recorded on a
/// `per_chromosome` row of the run envelope.
///
/// Paths are forward-slashed and relative to the envelope's `output_root`.
/// An empty `prune_in_path` means the run wrote nothing for that chromosome
/// (an `append-skip-existing` skip at write time) or predates the field.
/// The `ld-prune` writer and [`VariantSourceResolver`] share this type, so a
/// field rename cannot drift between them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PruneReceipt {
    #[serde(default)]
    pub prune_in_path: String,
    #[serde(default)]
    pub prune_out_path: String,
    #[serde(default)]
    pub clusters_path: String,
}

impl PruneReceipt {
    /// True when the run recorded no `prune.in` for this chromosome.
    pub fn is_empty(&self) -> bool {
        self.prune_in_path.trim().is_empty()
    }
}

/// Which sample set's partition a prune source should supply.
///
/// `Cohort` is for commands that analyse one cohort with no sample-set id of
/// their own (`pca`, `grm`, `variant-filter`, `convert`, the QC commands, and
/// a GWAS or WGR run with one implicit cohort). `SampleSet(id)` is one
/// analysis sample set of a multi-set command, or the `NAME` of a
/// `--variant-list-override NAME=PATH` value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SampleSetBinding {
    Cohort,
    SampleSet(String),
}

/// Resolves variant-list sources against one storage backend.
///
/// Memoizes each root's manifest and each resolved list, so a multi-set
/// command that binds the same root for several sample sets reads every
/// envelope and every receipt once, also when it resolves them from several
/// threads at once. Two flags naming one source share its ids, but each
/// gets a list whose diagnostics name that flag. Failures are not memoized.
/// One resolver serves one command run.
pub struct VariantSourceResolver {
    storage: Arc<dyn StorageBackend>,
    manifests: SingleFlight<String, manifest::PruneManifest>,
    bodies: SingleFlight<ResolutionKey, resolved::ResolvedIds>,
    resolved: Mutex<HashMap<(String, ResolutionKey), Arc<ResolvedVariantList>>>,
}

impl VariantSourceResolver {
    pub fn new(storage: Arc<dyn StorageBackend>) -> Self {
        Self {
            storage,
            manifests: SingleFlight::new(),
            bodies: SingleFlight::new(),
            resolved: Mutex::new(HashMap::new()),
        }
    }

    /// A resolver over the backend `value`'s scheme selects (local, `gs://`,
    /// `s3://`). A remote backend consumes the process's accepted storage
    /// policy, as every other remote read does. `flag` is the flag that
    /// passed `value`, for the error.
    pub fn for_value(value: &str, flag: &str) -> Result<Self, VariantSourceError> {
        let storage = empiroar_storage::create_storage_backend(value)
            .map_err(VariantSourceError::storage(flag, value))?;
        Ok(Self::new(storage))
    }

    /// Classify `value` and resolve it for `binding`.
    ///
    /// `flag` is the flag the user typed (`--variants`, `--variant-list`), and
    /// every error names it. Logs one summary line per new resolution of a
    /// source through a flag.
    pub fn resolve(
        &self,
        value: &str,
        binding: &SampleSetBinding,
        inline: InlineIds,
        flag: &str,
    ) -> Result<Arc<ResolvedVariantList>, VariantSourceError> {
        let source = VariantListSource::classify(value, self.storage.as_ref(), inline, flag)?;
        self.resolve_source(&source, binding, flag)
    }

    /// Resolve an already classified source for `binding`.
    pub fn resolve_source(
        &self,
        source: &VariantListSource,
        binding: &SampleSetBinding,
        flag: &str,
    ) -> Result<Arc<ResolvedVariantList>, VariantSourceError> {
        let storage = self.storage.as_ref();
        match source {
            VariantListSource::File { path } => self.memoized(
                ResolutionKey {
                    source: format!("file:{path}"),
                    binding: SampleSetBinding::Cohort,
                },
                flag,
                || resolved::ResolvedIds::from_file(storage, path, flag),
            ),
            VariantListSource::Inline { ids } => self.memoized(
                ResolutionKey {
                    source: format!("inline:{}", ids.join(",")),
                    binding: SampleSetBinding::Cohort,
                },
                flag,
                || resolved::ResolvedIds::from_inline(ids, flag),
            ),
            VariantListSource::PruneRoot { root } => {
                let manifest = self.manifest(root, root, flag)?;
                let partitions = manifest.select_for_root(binding, root, flag)?;
                self.memoized(
                    ResolutionKey {
                        source: format!("prune_root:{}", classify::trim_trailing_slash(root)),
                        binding: SampleSetBinding::SampleSet(partitions.sample_set_id.clone()),
                    },
                    flag,
                    || {
                        resolved::ResolvedIds::from_prune(
                            storage,
                            partitions,
                            VariantListSourceKind::PruneRoot,
                            root,
                            flag,
                        )
                    },
                )
            }
            VariantListSource::PrunePartition {
                path,
                root,
                sample_set_id,
            } => {
                let manifest = self.manifest(root, root, flag)?;
                let partitions =
                    manifest.select_partition(sample_set_id, binding, root, path, flag)?;
                self.memoized(
                    ResolutionKey {
                        source: format!("prune_partition:{}", classify::trim_trailing_slash(path)),
                        binding: SampleSetBinding::SampleSet(sample_set_id.clone()),
                    },
                    flag,
                    || {
                        resolved::ResolvedIds::from_prune(
                            storage,
                            partitions,
                            VariantListSourceKind::PrunePartition,
                            path,
                            flag,
                        )
                    },
                )
            }
        }
    }

    fn manifest(
        &self,
        root: &str,
        display_root: &str,
        flag: &str,
    ) -> Result<Arc<manifest::PruneManifest>, VariantSourceError> {
        let key = classify::trim_trailing_slash(root);
        self.manifests.get_or_try_build(&key.to_string(), || {
            manifest::PruneManifest::load(key, display_root, self.storage.as_ref(), flag)
        })
    }

    fn memoized(
        &self,
        key: ResolutionKey,
        flag: &str,
        build: impl FnOnce() -> Result<resolved::ResolvedIds, VariantSourceError>,
    ) -> Result<Arc<ResolvedVariantList>, VariantSourceError> {
        let handle_key = (flag.to_string(), key);
        if let Some(hit) = lock(&self.resolved).get(&handle_key) {
            return Ok(Arc::clone(hit));
        }
        let body = self.bodies.get_or_try_build(&handle_key.1, build)?;
        let list = Arc::new(ResolvedVariantList::new(body, flag));
        match lock(&self.resolved).entry(handle_key) {
            Entry::Occupied(hit) => Ok(Arc::clone(hit.get())),
            Entry::Vacant(slot) => {
                log::info!("{}", list.summary());
                Ok(Arc::clone(slot.insert(list)))
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
