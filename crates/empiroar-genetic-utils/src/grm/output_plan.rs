//! What one `grm` run writes: resolved from its config, admitted against the
//! requested write mode before the run session opens, then claimed against
//! the output already there before anything is computed.
//!
//! The units are:
//! - parquet: `grm/sample_set_id=<id>/` (whole result), or its
//!   `grm_part=<P>/` (tiled, see [`crate::grm::tiled_parts`]);
//! - SAIGE: `<id>.sparseGRM.mtx` + `.sampleIDs.txt`;
//! - GCTA sparse: `<id>.grm.sp` + `.grm.id`;
//! - GCTA binary: `<id>.grm.bin` + `.grm.N.bin` + `.grm.id`;
//! - GCTA scatter part: `<id>.part_<K>_<P>.grm.*` for the requested formats.
//!
//! Whole-result flat files have no unit to skip, so a plan that holds one
//! refuses `append-skip-existing`. A tiled part is the unit of skip.

use empiroar_storage::{
    partition_columns, AdmittedWritePlan, StorageBackend, UnsupportedWriteMode, WriteMode,
    WriteModeSupport,
};

use crate::grm::config::GrmConfig;
use crate::grm::entities::{GrmComputeMode, GrmError, GrmOutputFormat};
use crate::grm::output::{self, present_files, refuse_present, GctaPartFiles};
use crate::grm::tiled_parts::{ClaimedPart, TiledPartSet};

/// The outputs one `grm` run writes, resolved from a validated config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GrmOutputPlan {
    /// One process computes the whole matrix and writes each format whole.
    WholeResult(Vec<GrmOutputFormat>),
    /// Part `(P, K)` of a tiled parquet GRM. Also the single-part `(1, 1)`
    /// banded path that a thresholded dense parquet run takes by default.
    TiledParquet((usize, usize)),
    /// Part `(P, K)` of a GCTA `--make-grm-part` flat scatter.
    GctaScatter {
        part: (usize, usize),
        bin: bool,
        sp: bool,
    },
}

impl GrmOutputPlan {
    /// Resolve the plan for a config that passed validation. Does no I/O.
    ///
    /// Dense parquet with a cutoff always tiles (the full `n×n` matrix is
    /// never resident). GCTA flat formats tile only with an explicit
    /// `--grm-part`. Screen-refine tiles only with an explicit `--grm-part`
    /// and parquet-only output.
    pub(crate) fn resolve(config: &GrmConfig) -> Self {
        let formats: Vec<GrmOutputFormat> = config.output_formats.iter().copied().collect();
        let parquet_only = formats.iter().all(|f| *f == GrmOutputFormat::Parquet);
        let has = |format| formats.contains(&format);
        let thresholded = config.relatedness_cutoff.is_some();
        let part = config.grm_part.unwrap_or((1, 1));
        match config.compute_mode {
            GrmComputeMode::Dense
                if config.grm_part.is_some()
                    && (has(GrmOutputFormat::GctaBin) || has(GrmOutputFormat::GctaSp)) =>
            {
                Self::GctaScatter {
                    part,
                    bin: has(GrmOutputFormat::GctaBin),
                    sp: has(GrmOutputFormat::GctaSp),
                }
            }
            GrmComputeMode::Dense if thresholded && parquet_only => Self::TiledParquet(part),
            GrmComputeMode::ScreenRefine
                if config.grm_part.is_some() && thresholded && parquet_only =>
            {
                Self::TiledParquet(part)
            }
            _ => Self::WholeResult(formats),
        }
    }

    /// Admit `mode` for this plan, or refuse it with the refusal text. Does no I/O.
    pub(crate) fn admit(
        self,
        mode: WriteMode,
    ) -> Result<AdmittedWritePlan<Self>, UnsupportedWriteMode> {
        let support = WriteModeSupport {
            overwrite: true,
            append_skip_existing: self.flat_whole_result().is_none(),
        };
        let scope = self.scope();
        support.admit(self, mode, "grm", scope)
    }

    /// The first whole-result flat format, which has no unit to skip.
    fn flat_whole_result(&self) -> Option<GrmOutputFormat> {
        match self {
            Self::WholeResult(formats) => formats
                .iter()
                .copied()
                .find(|f| *f != GrmOutputFormat::Parquet),
            Self::TiledParquet(_) | Self::GctaScatter { .. } => None,
        }
    }

    fn scope(&self) -> &'static str {
        match (self, self.flat_whole_result()) {
            (_, Some(GrmOutputFormat::SaigeMtx)) => "--output-formats saige-mtx",
            (_, Some(GrmOutputFormat::GctaSp)) => "--output-formats gcta-sp",
            (_, Some(GrmOutputFormat::GctaBin)) => "--output-formats gcta-bin",
            (Self::TiledParquet(_), _) => "a tiled parquet GRM part",
            (Self::GctaScatter { .. }, _) => "a GCTA scatter part",
            (Self::WholeResult(_), _) => "--output-formats parquet",
        }
    }
}

/// An admitted plan whose existing output has been checked before compute.
/// The only way to reach the GRM writers.
pub(crate) enum GrmOutputTarget {
    /// Write each format whole. Parquet applies `mode` to its directory;
    /// the flat filesets were checked at the claim and are replaced whole.
    /// `replace_tiled` is the sample-set directory an overwrite found holding
    /// tiled parts, which the parquet write deletes first.
    WholeResult {
        formats: Vec<GrmOutputFormat>,
        mode: WriteMode,
        replace_tiled: Option<String>,
    },
    /// `claimed` is `None` when skip found the part already written.
    TiledParquet {
        part: (usize, usize),
        claimed: Option<ClaimedPart>,
    },
    /// `files` is `None` when skip found every member already written.
    GctaScatter {
        part: (usize, usize),
        files: Option<GctaPartFiles>,
    },
}

impl GrmOutputTarget {
    /// Check the planned units against what `config.output_path` holds.
    ///
    /// Under `error-if-exists` any present member of any planned unit is
    /// refused here. The claim writes nothing: a tiled part records `K` and
    /// replaces its old directory when it opens, after the input is read, and
    /// flat files are replaced when written.
    pub(crate) fn claim(
        admitted: AdmittedWritePlan<GrmOutputPlan>,
        config: &GrmConfig,
        storage: &dyn StorageBackend,
    ) -> Result<Self, GrmError> {
        let mode = admitted.mode();
        let (root, sample_set_id) = (config.output_path.as_str(), config.sample_set_id.as_str());
        match admitted.plan().clone() {
            GrmOutputPlan::WholeResult(formats) => {
                let replace_tiled =
                    claim_whole_result(storage, root, sample_set_id, &formats, mode)?;
                Ok(Self::WholeResult {
                    formats,
                    mode,
                    replace_tiled,
                })
            }
            GrmOutputPlan::TiledParquet(part) => {
                let claimed =
                    TiledPartSet::at(storage, root, sample_set_id)?.claim(storage, part, mode)?;
                Ok(Self::TiledParquet { part, claimed })
            }
            GrmOutputPlan::GctaScatter { part, bin, sp } => {
                let files = GctaPartFiles::new(storage, root, sample_set_id, part, bin, sp);
                let files = claim_gcta_part(files, storage, part, mode)?;
                Ok(Self::GctaScatter { part, files })
            }
        }
    }

    /// The `(P, K)` of a tiled part that skip found already written.
    pub(crate) fn skipped_part(&self) -> Option<(usize, usize)> {
        match self {
            Self::TiledParquet {
                part,
                claimed: None,
            }
            | Self::GctaScatter { part, files: None } => Some(*part),
            _ => None,
        }
    }
}

/// Under skip a part whose members are all present and consistent with one
/// another is left alone. A part with only some of them, or whose sizes do
/// not fit one finished write, is refused: it cannot tell a finished part
/// from an interrupted one. Overwrite removes `.grm.id` before rewriting, so
/// an interrupted overwrite lands in the refused case.
fn claim_gcta_part(
    files: GctaPartFiles,
    storage: &dyn StorageBackend,
    (part, num_parts): (usize, usize),
    mode: WriteMode,
) -> Result<Option<GctaPartFiles>, GrmError> {
    if mode == WriteMode::Overwrite {
        return Ok(Some(files));
    }
    let members = files.members(storage);
    let present = present_files(storage, &members)?;
    match mode {
        WriteMode::AppendSkipExisting if present.len() == members.len() => {
            if let Some(reason) = files.inconsistency(storage)? {
                return Err(GrmError::Refused(format!(
                    "grm: part {part} of {num_parts} is incomplete: {reason}, so it did not \
                     finish and --write-mode append-skip-existing cannot keep it. Pass \
                     --write-mode overwrite to recompute it."
                )));
            }
            log::info!(
                "grm: part {part} of {num_parts} is already written ({}); skipping it \
                 (append-skip-existing)",
                members.join(", ")
            );
            Ok(None)
        }
        WriteMode::AppendSkipExisting if !present.is_empty() => {
            let absent: Vec<&str> = members
                .iter()
                .filter(|member| !present.contains(member))
                .map(String::as_str)
                .collect();
            Err(GrmError::Refused(format!(
                "grm: part {part} of {num_parts} is incomplete: {} exist(s) but {} do(es) \
                 not, so --write-mode append-skip-existing cannot tell whether it finished. \
                 Pass --write-mode overwrite to recompute it.",
                present.join(", "),
                absent.join(", ")
            )))
        }
        _ => {
            refuse_present("grm", &present)?;
            Ok(Some(files))
        }
    }
}

/// Check the whole-result units against what is there.
///
/// The parquet unit is the whole `grm/sample_set_id=<id>/` directory, listed
/// once: a tiled scatter keeps its files under `grm_part=*/`, which a
/// parquet-file probe of the directory does not see. Under `error-if-exists`
/// any entry there, and any existing flat member, is refused. Skip cannot keep
/// tiled parts as this run's whole result, so it refuses them. Overwrite
/// returns the directory when it holds tiled parts, for the write to delete.
fn claim_whole_result(
    storage: &dyn StorageBackend,
    root: &str,
    sample_set_id: &str,
    formats: &[GrmOutputFormat],
    mode: WriteMode,
) -> Result<Option<String>, GrmError> {
    let mut present = Vec::new();
    let mut replace_tiled = None;
    if formats.contains(&GrmOutputFormat::Parquet) {
        let dir = output::sample_set_dir(storage, root, sample_set_id)?;
        let entries = storage
            .list_directory(&dir)
            .map_err(|e| GrmError::Io(format!("list {dir}: {e}")))?;
        let part_prefix = format!("{}=", partition_columns::GRM_PART);
        let tiled = entries.iter().any(|entry| {
            let name = entry
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or(entry);
            name.starts_with(&part_prefix)
        });
        match mode {
            WriteMode::ErrorIfExists if !entries.is_empty() => present.push(dir),
            WriteMode::AppendSkipExisting if tiled => {
                return Err(GrmError::Refused(format!(
                    "grm: refusing to skip into '{dir}': it holds tiled grm_part=* parts, not a \
                     whole-result GRM, so --write-mode append-skip-existing cannot keep it as \
                     this run's result. Pass --write-mode overwrite to replace the sample set, \
                     or choose another --output or --sample-set-id."
                )));
            }
            WriteMode::Overwrite if tiled => replace_tiled = Some(dir),
            _ => {}
        }
    }
    if mode == WriteMode::ErrorIfExists {
        let mut flat: Vec<String> = Vec::new();
        for &format in formats {
            for member in output::flat_members(storage, root, sample_set_id, format) {
                if !flat.contains(&member) {
                    flat.push(member);
                }
            }
        }
        present.extend(present_files(storage, &flat)?);
        refuse_present("grm", &present)?;
    }
    Ok(replace_tiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(formats: &[GrmOutputFormat]) -> GrmConfig {
        let mut config = GrmConfig::with_required_paths("in.roar", "/out");
        config.output_formats = formats.iter().copied().collect();
        config
    }

    #[test]
    fn resolve_routes_every_layout_the_runner_dispatches() {
        let mut dense_parquet = config(&[GrmOutputFormat::Parquet]);
        dense_parquet.compute_mode = GrmComputeMode::Dense;
        assert_eq!(
            GrmOutputPlan::resolve(&dense_parquet),
            GrmOutputPlan::TiledParquet((1, 1))
        );

        let mut gcta_part = config(&[GrmOutputFormat::GctaSp]);
        gcta_part.compute_mode = GrmComputeMode::Dense;
        gcta_part.grm_part = Some((2, 3));
        assert_eq!(
            GrmOutputPlan::resolve(&gcta_part),
            GrmOutputPlan::GctaScatter {
                part: (2, 3),
                bin: false,
                sp: true
            }
        );

        let mut sparse_part = config(&[GrmOutputFormat::Parquet]);
        sparse_part.grm_part = Some((1, 4));
        assert_eq!(
            GrmOutputPlan::resolve(&sparse_part),
            GrmOutputPlan::TiledParquet((1, 4))
        );

        let whole = config(&[GrmOutputFormat::Parquet, GrmOutputFormat::SaigeMtx]);
        assert_eq!(
            GrmOutputPlan::resolve(&whole),
            GrmOutputPlan::WholeResult(vec![GrmOutputFormat::Parquet, GrmOutputFormat::SaigeMtx])
        );
    }

    #[test]
    fn whole_result_parquet_and_every_tiled_part_admit_skip() {
        for plan in [
            GrmOutputPlan::WholeResult(vec![GrmOutputFormat::Parquet]),
            GrmOutputPlan::TiledParquet((1, 2)),
            GrmOutputPlan::GctaScatter {
                part: (1, 2),
                bin: true,
                sp: false,
            },
        ] {
            let admitted = plan.clone().admit(WriteMode::AppendSkipExisting);
            assert!(admitted.is_ok(), "{plan:?}");
        }
    }

    #[test]
    fn a_mixed_whole_result_plan_refuses_skip_naming_its_flat_format() {
        let err =
            GrmOutputPlan::WholeResult(vec![GrmOutputFormat::Parquet, GrmOutputFormat::GctaSp])
                .admit(WriteMode::AppendSkipExisting)
                .unwrap_err();
        assert_eq!(
            err.to_string(),
            "grm: --write-mode append-skip-existing is not supported for --output-formats \
             gcta-sp; supported: error-if-exists, overwrite"
        );
    }
}
