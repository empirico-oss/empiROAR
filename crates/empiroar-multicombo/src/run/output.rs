//! The composite dataset and its manifest.
//!
//! The dataset layout, write-mode semantics and catalog commit belong to
//! [`SyntheticDatasetWriter`]. The manifest lives in `_empiroar/`, beside the
//! dataset: dataset readers open `metadata.json` and `chrom=*` only, and the
//! writer's survey and overwrite look at nothing else, so the directory is
//! invisible to both.

use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use crate::variant_key::chrom_of;
use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::synthetic_dataset::{
    OutputLabel, SyntheticDatasetOutput, SyntheticHeader, SyntheticRow,
};
use empiroar_parquet::{ParquetWriteOptions, PartitionedSchema, PreparedTableWrite};
use empiroar_storage::{AdmittedWritePlan, StorageBackend, WriteMode};

use super::evaluate::ComboOutcome;
use super::MulticomboError;
use crate::{Combo, ComboManifest};

const OUTPUT_LABEL: OutputLabel = OutputLabel {
    command: "experimental multicombo",
    scope: "a multicombo dataset",
};

/// Reserved for files that describe a dataset without being part of it.
const RESERVED_DIR: &str = "_empiroar";
const MANIFEST_FILE: &str = "multicombo_manifest.parquet";

/// Admit `mode` for the output dataset. Does no I/O.
pub(super) fn admit(
    output: &str,
    mode: WriteMode,
) -> Result<AdmittedWritePlan<SyntheticDatasetOutput>, MulticomboError> {
    Ok(SyntheticDatasetOutput::admit(output, mode, OUTPUT_LABEL)?)
}

pub(super) fn storage_for(output: &str) -> Result<Arc<dyn StorageBackend>, MulticomboError> {
    empiroar_storage::create_storage_backend(output)
        .map_err(|e| MulticomboError::refused(format!("cannot open --output '{output}': {e}")))
}

/// `{output}/_empiroar/multicombo_manifest.parquet`.
pub(super) fn manifest_path(output: &str) -> String {
    format!(
        "{}/{RESERVED_DIR}/{MANIFEST_FILE}",
        output.trim_end_matches('/')
    )
}

/// Sibling the staged manifest occupies until the dataset commit has succeeded.
/// A publish that fails leaves this file and the previous manifest.
const MANIFEST_STAGED: &str = ".multicombo_manifest.parquet.pending";

/// Encode the manifest beside its final path, without replacing a previous one.
///
/// The dataset commit happens after this and before [`publish_manifest`], so
/// a failure in either leaves the previous manifest readable. The staged file
/// is the only new file this call creates.
pub(super) fn stage_manifest(
    storage: &dyn StorageBackend,
    output: &str,
    manifest: &ComboManifest,
) -> Result<(), MulticomboError> {
    let batch = manifest.to_record_batch()?;
    let table = PartitionedSchema::from_file(ComboManifest::schema(), &[]).map_err(boxed)?;
    let dir = storage.join_path(output.trim_end_matches('/'), RESERVED_DIR);
    PreparedTableWrite::exact_file(storage, &dir, MANIFEST_STAGED, &table)
        .and_then(|prepared| {
            prepared.write(
                storage,
                std::slice::from_ref(&batch),
                &ParquetWriteOptions::default(),
            )
        })
        .map_err(|e| manifest_error(output, e))?;
    Ok(())
}

/// Move the staged manifest onto its final path, replacing any earlier one.
///
/// The staged object is already complete. Locally the rename is the moment a
/// reader first sees the new manifest, and a failed rename leaves the previous
/// file. On an object store the PUT replaces the destination in one request;
/// a failed PUT leaves the previous object. The staged object is removed after
/// the publish, and a failure of that removal leaves a sibling a later run
/// replaces.
pub(super) fn publish_manifest(
    storage: &dyn StorageBackend,
    output: &str,
) -> Result<(), MulticomboError> {
    let dir = storage.join_path(output.trim_end_matches('/'), RESERVED_DIR);
    let staged = storage.join_path(&dir, MANIFEST_STAGED);
    let final_path = storage.join_path(&dir, MANIFEST_FILE);
    publish_staged(storage, &staged, &final_path).map_err(|e| manifest_error(output, e))?;
    if let Err(error) = storage.remove_file(&staged) {
        log::warn!(
            "multicombo: published '{final_path}' but could not remove the staged manifest \
             '{staged}': {error}"
        );
    }
    Ok(())
}

/// Publish `staged` onto `final_path` through the backend that holds both.
///
/// A local backend renames, which replaces the destination without a window
/// where it is truncated. An object-store backend downloads to a temp file
/// and uploads in parts, so the destination object changes in one PUT and
/// the process never holds the parquet.
fn publish_staged(
    storage: &dyn StorageBackend,
    staged: &str,
    final_path: &str,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let temp = tempfile::NamedTempFile::new()
        .map_err(|e| format!("could not stage '{staged}' for publish onto '{final_path}': {e}"))?;
    storage.copy_file_to_local(staged, temp.path())?;
    storage.copy_file_from_local(temp.path(), final_path)?;
    Ok(())
}

fn manifest_error(output: &str, error: impl std::fmt::Display) -> MulticomboError {
    MulticomboError::from(format!(
        "could not write the manifest '{}': {error}",
        manifest_path(output)
    ))
}

/// Dataset-wide facts for every composite row. The alleles are placeholders:
/// a composite has none.
pub(super) fn header(repo: &ParquetGenotypeRepository) -> SyntheticHeader {
    SyntheticHeader {
        entity_type: GeneticEntityType::Composite,
        description: "Multicombo composite genotypes".to_owned(),
        sample_ids: repo.metadata.sample_ids.clone(),
        ref_allele: "N",
        alt_allele: "C",
    }
}

/// The input dataset's own spelling of each anchor chromosome's partition,
/// so a row lands where GWAS looks for that chromosome's LOCO offset.
pub(super) struct Partitions(HashMap<&'static str, String>);

impl Partitions {
    /// Choose a stored partition for every combo's anchor chromosome. One
    /// stored name is used as is; among several, the canonical spelling
    /// wins; several without it (`X` and `XY`) are refused.
    pub(super) fn for_anchors(
        repo: &ParquetGenotypeRepository,
        combos: &[Combo],
    ) -> Result<Self, MulticomboError> {
        let mut stored: HashMap<&'static str, Vec<&str>> = HashMap::new();
        for name in repo.chrom_file_map.keys() {
            if let Some(canonical) = chrom_of(name) {
                stored.entry(canonical).or_default().push(name);
            }
        }
        let mut chosen = HashMap::new();
        for combo in combos {
            let anchor = combo.anchor().chrom;
            if chosen.contains_key(anchor) {
                continue;
            }
            let Some(names) = stored.get_mut(anchor) else {
                continue;
            };
            names.sort_unstable();
            let name = match names.as_slice() {
                [one] => *one,
                many => many
                    .iter()
                    .copied()
                    .find(|name| *name == anchor)
                    .ok_or_else(|| ambiguous(combo.name(), anchor, many))?,
            };
            chosen.insert(anchor, name.to_owned());
        }
        Ok(Self(chosen))
    }

    /// The stored partition name of `chrom`, when the input has one.
    pub(super) fn of(&self, chrom: &str) -> Option<&str> {
        self.0.get(chrom).map(String::as_str)
    }

    /// The row of an evaluated combo, under its anchor chromosome at the
    /// minimum component position there; `None` for a skipped combo.
    ///
    /// The row and writer refusals cannot fire: the chromosome is an existing
    /// partition name, the walk's slots are disjoint and inside the input's
    /// sample range, and spec names, so entity ids, are unique.
    pub(super) fn row(
        &self,
        outcome: ComboOutcome<'_>,
    ) -> Result<Option<SyntheticRow>, MulticomboError> {
        let Ok((values, _)) = outcome.result else {
            return Ok(None);
        };
        let anchor = outcome.combo.anchor();
        let chrom = self.of(anchor.chrom).ok_or_else(|| {
            MulticomboError::from(format!(
                "combo \"{}\" anchors on {}, but --input has no partition for that chromosome; \
                 its variant ids and chrom= partitions disagree",
                outcome.combo.name(),
                anchor.chrom
            ))
        })?;
        let genotype = values.into_genotype(outcome.combo.entity_id());
        let row = SyntheticRow::new(
            genotype.variant_id,
            chrom.to_owned(),
            anchor.position,
            genotype.hets,
            genotype.encoded_homs,
            genotype.missings,
        )?;
        Ok(Some(row))
    }
}

fn ambiguous(combo: &str, anchor: &str, stored: &[&str]) -> MulticomboError {
    MulticomboError::refused(format!(
        "combo \"{combo}\" anchors on {anchor}, but --input stores {anchor} under {} partitions \
         ({}) and none is spelled {anchor}, so the partition, and with it the LOCO offset GWAS \
         uses, is ambiguous. Store {anchor} under one partition name in --input, or remove the \
         combos anchored on {anchor}",
        stored.len(),
        stored.join(", "),
    ))
}

fn boxed(error: impl Error + 'static) -> MulticomboError {
    MulticomboError::from(Box::new(error) as Box<dyn Error>)
}
