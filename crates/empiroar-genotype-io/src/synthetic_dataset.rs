//! Partitioned roar output for synthetic entities (gene burdens, composites).
//!
//! A synthetic row is a computed genotype with no biological alleles: an id, a
//! chromosome partition and position chosen by its producer, and parquet-ALT
//! `hets` / `encoded_homs` / `missings`. The writer stores the rows as a
//! self-describing Tier C roar dataset (`chrom=<C>/part-<N>.parquet` +
//! `metadata.json`) stamped with the producer's entity type, so GWAS and LD
//! read it like any other dataset and position/allele consumers can guard on
//! the type.
//!
//! The unit of a write is the whole dataset. `error-if-exists` refuses any
//! existing one at [`SyntheticDatasetWriter::survey`], before the producer
//! reads its input. `overwrite` writes beside the old parts, commits, then
//! removes every part the new catalog does not reference, including those of
//! chromosomes the new rows lack. A row is checked when it is built
//! ([`SyntheticRow::new`]); the dataset-wide checks and the planning of every
//! chromosome run before the first part is written, so a refusal or a planning
//! failure leaves the output as it was. A failure while writing or committing
//! leaves any parts already written unreferenced: an overwrite's previous
//! dataset stays readable, and a fresh output is refused by the next
//! `error-if-exists` survey as an earlier run's uncommitted parts.

mod source;

use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::io;
use std::sync::Arc;

use ahash::AHashSet;
use croaring::Bitmap;

use empiroar_core::cancel::Cancelled;
use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_storage::partition_encoding::{build_partition_segment, PartitionValueError};
use empiroar_storage::{
    AdmittedWritePlan, StorageBackend, UnsupportedWriteMode, WriteMode, WriteModeSupport,
};

use crate::genotype_call_serialization::{ensure_disjoint_classes, GenotypeClassOverlap};
use crate::genotype_parquet_write::GenotypeShardWriteOptions;
use crate::parquet_utils::chromosome_write_plan::{
    commit_replacing, plan_chromosome_writes, retire_replacing, ChromWritePlan, EmptyOverwrite,
    ReplacedChromosomes,
};
use crate::parquet_utils::genotype_source::ParquetSerializingSource;
use crate::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings_with_storage,
    ChromosomeFileMapping, DatasetCodingMetadata, MetadataContribution,
};
use source::SyntheticSource;

const CHROM_DIR_PREFIX: &str = "chrom=";

/// How refusals name the producing command and its output, e.g. `burden` and
/// `a burden dataset`.
#[derive(Debug, Clone, Copy)]
pub struct OutputLabel {
    pub command: &'static str,
    pub scope: &'static str,
}

/// One synthetic entity: parquet-ALT slots that are pairwise disjoint, under a
/// valid chromosome partition. A sample in no slot is homozygous reference.
#[derive(Debug, Clone)]
pub struct SyntheticRow {
    id: String,
    chrom: String,
    pos: u32,
    hets: Bitmap,
    encoded_homs: Bitmap,
    missings: Bitmap,
}

impl SyntheticRow {
    /// Refuses a `chrom` that cannot name a `chrom=<C>` partition (empty, a
    /// character outside `[A-Za-z0-9._-]`, or the reserved null sentinel), and
    /// a sample in more than one of `hets`, `encoded_homs` and `missings`.
    pub fn new(
        id: String,
        chrom: String,
        pos: u32,
        hets: Bitmap,
        encoded_homs: Bitmap,
        missings: Bitmap,
    ) -> Result<Self, SyntheticWriteError> {
        let refuse = |kind| Err(SyntheticWriteError(kind));
        if let Err(reason) = build_partition_segment("chrom", &chrom) {
            return refuse(SyntheticWriteErrorKind::InvalidChromosome { id, reason });
        }
        if let Err(overlap) = ensure_disjoint_classes(&id, &hets, &encoded_homs, &missings) {
            return refuse(SyntheticWriteErrorKind::OverlappingSlots(overlap));
        }
        Ok(Self {
            id,
            chrom,
            pos,
            hets,
            encoded_homs,
            missings,
        })
    }

    /// The highest sample index in any slot.
    fn max_sample_index(&self) -> Option<u32> {
        [&self.hets, &self.encoded_homs, &self.missings]
            .into_iter()
            .filter_map(Bitmap::maximum)
            .max()
    }
}

#[cfg(test)]
impl SyntheticRow {
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn chrom(&self) -> &str {
        &self.chrom
    }

    pub(crate) fn pos(&self) -> u32 {
        self.pos
    }

    pub(crate) fn hets(&self) -> &Bitmap {
        &self.hets
    }

    pub(crate) fn encoded_homs(&self) -> &Bitmap {
        &self.encoded_homs
    }

    pub(crate) fn missings(&self) -> &Bitmap {
        &self.missings
    }
}

/// Dataset-wide facts stamped once for every row.
#[derive(Debug, Clone)]
pub struct SyntheticHeader {
    pub entity_type: GeneticEntityType,
    /// `metadata.json` description.
    pub description: String,
    /// Bitmap index space of every row.
    pub sample_ids: Vec<String>,
    /// Placeholder REF written on every row; synthetic rows have no alleles.
    pub ref_allele: &'static str,
    /// Placeholder ALT written on every row.
    pub alt_allele: &'static str,
}

/// Where a synthetic dataset is written, before its mode is admitted.
#[derive(Debug)]
pub struct SyntheticDatasetOutput {
    path: String,
    label: OutputLabel,
}

impl SyntheticDatasetOutput {
    /// Admit `mode` for a synthetic dataset at `path`. Does no I/O. A
    /// synthetic dataset has no unit to skip, so `append-skip-existing` is
    /// refused.
    pub fn admit(
        path: &str,
        mode: WriteMode,
        label: OutputLabel,
    ) -> Result<AdmittedWritePlan<Self>, UnsupportedWriteMode> {
        WriteModeSupport {
            overwrite: true,
            append_skip_existing: false,
        }
        .admit(
            Self {
                path: path.to_owned(),
                label,
            },
            mode,
            label.command,
            label.scope,
        )
    }
}

/// An admitted synthetic output whose existing contents have been read.
pub struct SyntheticDatasetWriter {
    path: String,
    label: OutputLabel,
    mode: WriteMode,
    storage: Arc<dyn StorageBackend>,
    /// Whether the survey found a `metadata.json`.
    had_catalog: bool,
    /// `chrom=<C>` directories already at the output.
    previous_chromosomes: Vec<String>,
}

impl SyntheticDatasetWriter {
    /// One listing of the output root. Under `error-if-exists` an existing
    /// dataset, or the parts of a run that did not commit, is refused here.
    pub fn survey(
        admitted: &AdmittedWritePlan<SyntheticDatasetOutput>,
        storage: Arc<dyn StorageBackend>,
    ) -> Result<Self, SyntheticWriteError> {
        let SyntheticDatasetOutput { path, label } = admitted.plan();
        let entries = storage.list_directory(path).map_err(|e| {
            SyntheticWriteError::storage(format!(
                "{}: could not list the output '{path}': {e}",
                label.command
            ))
        })?;
        let names: Vec<&str> = entries
            .iter()
            .map(|entry| entry.trim_end_matches('/'))
            .collect();
        let previous_chromosomes: Vec<String> = names
            .iter()
            .filter_map(|name| name.strip_prefix(CHROM_DIR_PREFIX))
            .map(str::to_owned)
            .collect();
        let has_catalog = names.contains(&"metadata.json");
        if admitted.mode() == WriteMode::ErrorIfExists
            && (has_catalog || !previous_chromosomes.is_empty())
        {
            return Err(SyntheticWriteError(
                SyntheticWriteErrorKind::ExistingOutput {
                    command: label.command,
                    path: path.clone(),
                    found: if has_catalog {
                        label.scope
                    } else {
                        "the uncommitted parts of an earlier run that did not finish"
                    },
                },
            ));
        }
        Ok(Self {
            path: path.clone(),
            label: *label,
            mode: admitted.mode(),
            storage,
            had_catalog: has_catalog,
            previous_chromosomes,
        })
    }

    /// Write `rows` as the dataset and commit it; returns the rows written.
    ///
    /// Refuses zero rows, a row with a sample index outside
    /// `header.sample_ids`, and an id an earlier row already has, before
    /// anything is planned. The first refused row in input order is reported.
    pub fn write(
        self,
        header: SyntheticHeader,
        rows: Vec<SyntheticRow>,
    ) -> Result<usize, SyntheticWriteError> {
        let SyntheticHeader {
            entity_type,
            description,
            sample_ids,
            ref_allele,
            alt_allele,
        } = header;
        self.validate(&rows, sample_ids.len())?;
        let source = SyntheticSource::new(sample_ids.clone(), rows, ref_allele, alt_allele);
        let (file_mappings, replaced) = self.write_partitions(source)?;
        let total_written = file_mappings.iter().map(|m| m.row_count).sum();

        empiroar_core::cancel::check_cancelled().map_err(SyntheticWriteError::cancelled)?;
        commit_replacing(
            &self.path,
            MetadataContribution {
                sample_ids,
                description,
                new_file_mappings: file_mappings,
                duration_seconds: None,
                resource_profile: None,
                // Rows are written parquet-ALT, so the dataset is Tier C
                // whatever the producer's inputs were. No hard_calls: a
                // synthetic row is computed, not a hard call.
                coding: DatasetCodingMetadata {
                    genetic_entity_type: entity_type,
                    ..DatasetCodingMetadata::TIER_C
                },
            },
            self.mode,
            replaced,
            self.storage.as_ref(),
        )
        .map_err(SyntheticWriteError::commit)?;
        Ok(total_written)
    }

    /// Leave the output holding no dataset, as the survey found it: remove
    /// the catalog if the survey saw one, then every file of each chromosome
    /// directory it saw. For a producer whose run made no rows but must not
    /// leave an earlier dataset behind. Under `error-if-exists` the survey
    /// already refused any dataset, so this removes nothing.
    ///
    /// The catalog goes first, so a dataset reader never sees a catalog whose
    /// parts are gone; if it cannot be removed, nothing is. Parts that cannot
    /// be removed are logged and left unreferenced, and the next
    /// `error-if-exists` survey reports them.
    ///
    /// When the survey saw chromosome directories but no catalog, the catalog
    /// is checked again just before anything is removed, and one that has
    /// appeared since is refused with nothing removed: another run committed a
    /// dataset whose parts may be in those directories. A commit between that
    /// check and the removals is not detected; concurrent writers to one
    /// output are unsupported.
    pub fn retire(self) -> Result<(), SyntheticWriteError> {
        if self.mode == WriteMode::ErrorIfExists {
            return Ok(());
        }
        empiroar_core::cancel::check_cancelled().map_err(SyntheticWriteError::cancelled)?;
        let command = self.label.command;
        if !self.had_catalog && !self.previous_chromosomes.is_empty() {
            let catalog = self.storage.join_path(&self.path, "metadata.json");
            let committed = self.storage.exists(&catalog).map_err(|e| {
                SyntheticWriteError::storage(format!(
                    "{command}: could not check for a catalog at '{}': {e}",
                    self.path
                ))
            })?;
            if committed {
                return Err(SyntheticWriteError(
                    SyntheticWriteErrorKind::CommittedDuringRun {
                        command,
                        path: self.path,
                    },
                ));
            }
        }
        retire_replacing(
            &self.path,
            self.had_catalog,
            ReplacedChromosomes::all(self.previous_chromosomes),
            self.storage.as_ref(),
        )
        .map_err(|e| {
            SyntheticWriteError::storage(format!(
                "{command}: could not remove the catalog of '{}': {e}",
                self.path
            ))
        })
    }

    fn validate(&self, rows: &[SyntheticRow], samples: usize) -> Result<(), SyntheticWriteError> {
        let command = self.label.command;
        if rows.is_empty() {
            return Err(SyntheticWriteError(SyntheticWriteErrorKind::NoRows {
                command,
                path: self.path.clone(),
            }));
        }
        let mut seen: AHashSet<&str> = AHashSet::with_capacity(rows.len());
        for row in rows {
            if let Some(index) = row.max_sample_index().filter(|&i| i as usize >= samples) {
                return Err(SyntheticWriteError(
                    SyntheticWriteErrorKind::OutsideSamples {
                        command,
                        id: row.id.clone(),
                        index,
                        samples,
                    },
                ));
            }
            if !seen.insert(&row.id) {
                return Err(SyntheticWriteError(SyntheticWriteErrorKind::DuplicateId {
                    command,
                    id: row.id.clone(),
                }));
            }
        }
        Ok(())
    }

    /// Plan every chromosome of `source`, and the previous chromosomes it lacks
    /// so the commit retires their parts, then write the planned ones.
    fn write_partitions(
        &self,
        source: SyntheticSource,
    ) -> Result<(Vec<ChromosomeFileMapping>, ReplacedChromosomes), SyntheticWriteError> {
        let (planned, replaced) = self.plan(source.ordered_chromosomes())?;
        let schema = make_genotypes_schema();
        let options = GenotypeShardWriteOptions::default();
        let adapter = ParquetSerializingSource::new(source);

        let mut file_mappings: Vec<ChromosomeFileMapping> = Vec::new();
        for (chrom, plan) in &planned {
            empiroar_core::cancel::check_cancelled().map_err(SyntheticWriteError::cancelled)?;
            let result = write_chrom_partitions_with_mappings_with_storage(
                &self.path,
                chrom,
                plan.start_file_index,
                schema.clone(),
                &adapter,
                &options,
                self.storage.as_ref(),
            )
            .map_err(SyntheticWriteError::io)?;
            file_mappings.extend(result.file_mappings);
        }
        Ok((file_mappings, replaced))
    }

    /// One plan per chromosome to write, recording what the commit replaces,
    /// written and retired chromosomes alike.
    fn plan(
        &self,
        written: Vec<String>,
    ) -> Result<(Vec<(String, ChromWritePlan)>, ReplacedChromosomes), SyntheticWriteError> {
        let plan = |chrom: &str| {
            empiroar_core::cancel::check_cancelled().map_err(SyntheticWriteError::cancelled)?;
            plan_chromosome_writes(
                &self.path,
                chrom,
                self.mode,
                None,
                &[],
                None,
                self.storage.as_ref(),
            )
            .map_err(SyntheticWriteError::storage)
        };

        let replaced = ReplacedChromosomes::default();
        let mut plans = Vec::with_capacity(written.len());
        for chrom in &written {
            let chrom_plan = plan(chrom)?;
            replaced.record(&chrom_plan, chrom);
            plans.push(chrom_plan);
        }
        let writing: HashSet<&str> = written.iter().map(String::as_str).collect();
        for chrom in self
            .previous_chromosomes
            .iter()
            .filter(|chrom| !writing.contains(chrom.as_str()))
        {
            replaced.record(&plan(chrom)?, chrom);
        }
        Ok((written.into_iter().zip(plans).collect(), replaced))
    }
}

/// Why a synthetic row was refused or a synthetic dataset was not written.
#[derive(Debug)]
pub struct SyntheticWriteError(SyntheticWriteErrorKind);

#[derive(Debug)]
pub(crate) enum SyntheticWriteErrorKind {
    /// `error-if-exists` found a dataset, or uncommitted parts, at the output.
    ExistingOutput {
        command: &'static str,
        path: String,
        found: &'static str,
    },
    /// A dataset was committed at the output after the survey, which saw
    /// none; `retire` removed nothing.
    CommittedDuringRun { command: &'static str, path: String },
    /// There were no rows; nothing was written.
    NoRows { command: &'static str, path: String },
    /// A row was built with a chromosome that cannot name a partition.
    InvalidChromosome {
        id: String,
        reason: PartitionValueError,
    },
    /// A row was built with a sample in two slots.
    OverlappingSlots(GenotypeClassOverlap),
    /// A row named a sample the header does not have; nothing was written.
    OutsideSamples {
        command: &'static str,
        id: String,
        index: u32,
        samples: usize,
    },
    /// Two rows had the same id; nothing was written.
    DuplicateId { command: &'static str, id: String },
    /// The run was cancelled.
    Cancelled(Cancelled),
    /// Listing, planning, writing or committing failed.
    Storage(Box<dyn Error + Send + Sync>),
}

impl SyntheticWriteError {
    pub(crate) fn kind(&self) -> &SyntheticWriteErrorKind {
        &self.0
    }

    fn cancelled(cancelled: Cancelled) -> Self {
        Self(SyntheticWriteErrorKind::Cancelled(cancelled))
    }

    fn storage(error: impl Into<Box<dyn Error + Send + Sync>>) -> Self {
        Self(SyntheticWriteErrorKind::Storage(error.into()))
    }

    /// [`commit_replacing`] errs with an [`io::Error`] or an
    /// [`EmptyOverwrite`], both `Send + Sync`, behind a box that is not.
    fn commit(error: Box<dyn Error>) -> Self {
        match error.downcast::<io::Error>() {
            Ok(error) => Self::io(*error),
            Err(error) => match error.downcast::<EmptyOverwrite>() {
                Ok(error) => Self::storage(error),
                Err(error) => Self::storage(error.to_string()),
            },
        }
    }

    /// The partition writer reports cancellation as an interrupted I/O error.
    fn io(error: io::Error) -> Self {
        match error.get_ref().and_then(|inner| inner.downcast_ref()) {
            Some(&cancelled) => Self::cancelled(cancelled),
            None => Self::storage(error),
        }
    }
}

impl fmt::Display for SyntheticWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            SyntheticWriteErrorKind::ExistingOutput {
                command,
                path,
                found,
            } => write!(
                f,
                "{command}: refusing to write over '{path}': it already holds {found}, and \
                 --write-mode error-if-exists does not replace it. Pass --write-mode \
                 overwrite to replace it, or choose another --output."
            ),
            SyntheticWriteErrorKind::CommittedDuringRun { command, path } => write!(
                f,
                "{command}: another run committed a dataset at '{path}' while this run was in \
                 progress; nothing was removed"
            ),
            SyntheticWriteErrorKind::NoRows { command, path } => write!(
                f,
                "{command}: no rows to write; nothing was written and `{path}` is unchanged"
            ),
            SyntheticWriteErrorKind::InvalidChromosome { id, reason } => {
                write!(f, "row `{id}` has an invalid chromosome: {reason}")
            }
            SyntheticWriteErrorKind::OverlappingSlots(overlap) => overlap.fmt(f),
            SyntheticWriteErrorKind::OutsideSamples {
                command,
                id,
                index,
                samples,
            } => write!(
                f,
                "{command}: row `{id}` names sample index {index}, but the dataset has \
                 {samples} samples; nothing was written"
            ),
            SyntheticWriteErrorKind::DuplicateId { command, id } => write!(
                f,
                "{command}: more than one row has the id `{id}`; nothing was written"
            ),
            SyntheticWriteErrorKind::Cancelled(cancelled) => cancelled.fmt(f),
            SyntheticWriteErrorKind::Storage(error) => error.fmt(f),
        }
    }
}

impl Error for SyntheticWriteError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.0 {
            SyntheticWriteErrorKind::InvalidChromosome { reason, .. } => Some(reason),
            SyntheticWriteErrorKind::Cancelled(cancelled) => Some(cancelled),
            SyntheticWriteErrorKind::Storage(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
