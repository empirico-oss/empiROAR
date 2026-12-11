//! Aggregated gene burdens as a synthetic roar dataset.
//!
//! The dataset layout, write-mode semantics and catalog commit belong to
//! [`SyntheticDatasetWriter`]. This module maps an aggregation to its rows,
//! stamps them as gene burdens, and names refusals for the burden command.

use std::error::Error;
use std::sync::Arc;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_storage::{AdmittedWritePlan, StorageBackend, UnsupportedWriteMode, WriteMode};

use super::aggregator::BurdenAggregation;
use crate::synthetic_dataset::{
    OutputLabel, SyntheticDatasetOutput, SyntheticDatasetWriter, SyntheticHeader,
    SyntheticWriteErrorKind,
};

const BURDEN_OUTPUT: OutputLabel = OutputLabel {
    command: "experimental burden",
    scope: "a burden dataset",
};

/// Admit `mode` for a burden dataset at `path`. Does no I/O.
pub(super) fn admit_burden_output(
    path: &str,
    mode: WriteMode,
) -> Result<AdmittedWritePlan<SyntheticDatasetOutput>, UnsupportedWriteMode> {
    SyntheticDatasetOutput::admit(path, mode, BURDEN_OUTPUT)
}

/// An admitted burden output whose existing contents have been read.
pub(super) struct BurdenTarget(SyntheticDatasetWriter);

impl BurdenTarget {
    /// One listing of the output root. Under `error-if-exists` an existing
    /// dataset is refused here, before any input is read.
    pub(super) fn survey(
        admitted: &AdmittedWritePlan<SyntheticDatasetOutput>,
        storage: Arc<dyn StorageBackend>,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self(SyntheticDatasetWriter::survey(admitted, storage)?))
    }

    /// Write `aggregation` as the dataset and commit it.
    ///
    /// Returns the number of pseudo-variants written. An aggregation with no
    /// burdens is refused before anything is planned or written, so the output
    /// is left as it was, fresh or not.
    pub(super) fn write(self, aggregation: BurdenAggregation) -> Result<usize, Box<dyn Error>> {
        let header = SyntheticHeader {
            entity_type: GeneticEntityType::GeneBurden,
            description: "Gene burden aggregation".to_owned(),
            sample_ids: aggregation.sample_ids,
            ref_allele: "N",
            alt_allele: "B",
        };
        self.0
            .write(header, aggregation.burdens)
            .map_err(|error| -> Box<dyn Error> {
                match error.kind() {
                    SyntheticWriteErrorKind::NoRows { path, .. } => format!(
                        "{}: no burden resolved a member variant; nothing was written and \
                         `{path}` is unchanged",
                        BURDEN_OUTPUT.command
                    )
                    .into(),
                    SyntheticWriteErrorKind::Cancelled(cancelled) => Box::new(*cancelled),
                    _ => error.into(),
                }
            })
    }
}
