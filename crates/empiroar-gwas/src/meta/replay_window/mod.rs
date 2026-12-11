//! Position merge drain for offline meta replay.
//!
//! One pivot per in-flight `(chrom, phenotype)` group. The caller feeds
//! already-decoded cohort batches in file order; this type does not read
//! Parquet. A variant whose position is strictly below every open file's
//! next position has been seen from every cohort file that will emit it, and
//! is drained through the same classify / aggregate / min-cohort path as
//! [`crate::meta::sink::MetaSink::flush_block`].
//!
//! The merge key is `position`; `genetic_entity_id` pools rows within one
//! position. A fresh GWAS leaf is in non-decreasing position order, so an
//! unpadded id that crosses a decimal boundary still streams. An equal next
//! position is a repeated boundary, not a departure: every variant at that
//! position, such as both alleles of a multiallelic site split across
//! batches, stays held until a later cursor moves past it. A file whose next
//! position is strictly behind its previous one, such as a merged leaf,
//! leaves the streaming path. The caller drops the window and re-reads the
//! group once, spilling when the retained band passes the cap. Absent a
//! spill, each drain emits in `(position, genetic_entity_id)` order. A spill
//! raises a watermark to the greatest position it wrote; a variant at or
//! below it may have contributions on disk, so it is deferred and emitted by
//! the spill merge at group end, which is itself in that order. One id held
//! in memory at two positions is an error, not two partial pools; a copy
//! already in a spill run is not indexed.
//!
//! Inline meta stays on [`crate::meta::sink::MetaSink`] and does not use this
//! type. Offline replay builds one window per `(chrom, phenotype)` group in
//! `drive_one_group`.

use std::collections::{btree_map, BTreeMap, BinaryHeap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;

use crate::entities::RegressionType;
use crate::meta::aggregator::VariantMetaAggregator;
use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::{
    admit_row, CohortAdmission, ContributionsByAllele, MetaContribution, VariantKey,
};
use crate::meta::input_row::MetaInputRow;
use crate::meta::regression_allowlist::RegressionAllowlist;
use crate::meta::result_record::MetaResult;
use crate::meta::sink::{pool_variant, MetaCounters, MinCohortFilter};

/// Default cap on unresolved variants held in memory for one group.
pub(crate) const DEFAULT_UNRESOLVED_CAP: usize = 250_000;

/// Default rows per sink call, for streamed rows and for a group's tail or
/// spill merge.
pub(crate) const DEFAULT_EMIT_CHUNK: usize = 65_536;

/// One cohort contribution, or a decoded [`MetaInputRow`], tagged with the
/// cohort index the caller already resolved.
pub(crate) struct CohortContribution<'a> {
    cohort_idx: u16,
    row: MetaInputRow<'a>,
}

impl<'a> CohortContribution<'a> {
    pub(crate) fn new(cohort_idx: u16, row: MetaInputRow<'a>) -> Self {
        Self { cohort_idx, row }
    }
}

/// Why a merge group could not feed, drain, or finish.
#[derive(Debug)]
pub(crate) enum ReplayWindowError {
    /// A file left position order. The caller drops this pass and re-reads
    /// the group; the window accepts no more rows of that feed.
    Unsorted(String),
    /// The group cannot be pooled.
    Fatal(String),
}

impl std::fmt::Display for ReplayWindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsorted(message) | Self::Fatal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ReplayWindowError {}

/// Position pivot for one `(chrom, phenotype)` replay group.
///
/// Fields stay private. The caller feeds decoded batches; this type does
/// not read Parquet and does not share a lock with
/// [`crate::meta::sink::pivot::VariantPivot`].
pub(crate) struct ReplayWindow {
    aggregator: Arc<dyn VariantMetaAggregator>,
    resolver: Arc<CohortResolver>,
    filter: MinCohortFilter,
    regression_types: RegressionAllowlist,
    min_cohort_mcc: u32,
    admission: CohortAdmission,
    unresolved_cap: usize,
    emit_chunk: usize,
    spill_dir: PathBuf,
    /// Cohort index -> one cursor per still-open file. Absent means the
    /// cohort has no file for this group and does not hold the merge.
    /// An empty vec means every file of that cohort is finished. The cohort
    /// bound is the minimum next position across its files, so one finished
    /// file does not release a variant another file of that cohort has not
    /// emitted.
    cursors: BTreeMap<u16, Vec<FileCursor>>,
    /// Variants above the spill watermark that have not drained.
    unresolved: BTreeMap<(u32, Arc<str>), UnresolvedVariant>,
    /// Variants at or below the spill watermark. A spill run may hold more
    /// of their contributions, so only the spill merge emits them. The drain
    /// does not scan this map; the next spill writes it out.
    deferred: BTreeMap<(u32, Arc<str>), UnresolvedVariant>,
    /// Every id in `unresolved` or `deferred`, with the one position it may
    /// be pooled at. A spilled id lives on disk and is not indexed.
    held: AHashMap<Arc<str>, u32>,
    /// Greatest position written to a spill run of this group.
    spill_watermark: Option<u32>,
    spill_runs: Vec<PathBuf>,
    /// A later next position was strictly behind this file's previous next
    /// position. An equal boundary position is not this flag: it stays held
    /// and its copies collapse. The streaming path must not emit again until
    /// [`Self::rebuffer_for_full_drain`].
    unsorted: bool,
    spill_seq: u32,
    peak_unresolved: usize,
    counters: MetaCounters,
    phenotype_id: Option<Arc<str>>,
    finished: bool,
}

struct FileCursor {
    /// Greatest position this file accepted. `None` before the first
    /// accepted row.
    last_position: Option<u32>,
    /// Smallest position still unread. `None` means the file is finished.
    next_position: Option<u32>,
}

impl FileCursor {
    /// A registered file holds every position until its first batch.
    const OPENING: Self = Self {
        last_position: None,
        next_position: Some(0),
    };

    /// Finished: no hold, and a later `None` next position is not mistaken
    /// for the opening hold.
    fn release(&mut self) {
        self.next_position = None;
        self.last_position.get_or_insert(0);
    }
}

struct UnresolvedVariant {
    phenotype_id: Arc<str>,
    chrom: Arc<str>,
    position: u32,
    contributions: ContributionsByAllele,
}

impl ReplayWindow {
    /// `unresolved_cap` bounds variants that are not yet below every open
    /// file's next position. `0` is not a useful cap and is raised to 1.
    /// `spill_dir` receives `(position, id)`-sorted runs only when a group
    /// exceeds that cap.
    pub(crate) fn new(
        aggregator: Arc<dyn VariantMetaAggregator>,
        resolver: Arc<CohortResolver>,
        filter: MinCohortFilter,
        regression_types: RegressionAllowlist,
        min_cohort_mcc: u32,
        admission: CohortAdmission,
        unresolved_cap: usize,
        spill_dir: PathBuf,
    ) -> Self {
        Self {
            aggregator,
            resolver,
            filter,
            regression_types: regression_types.clone(),
            min_cohort_mcc,
            admission,
            unresolved_cap: unresolved_cap.max(1),
            emit_chunk: DEFAULT_EMIT_CHUNK,
            spill_dir,
            cursors: BTreeMap::new(),
            unresolved: BTreeMap::new(),
            deferred: BTreeMap::new(),
            held: AHashMap::new(),
            spill_watermark: None,
            spill_runs: Vec::new(),
            unsorted: false,
            spill_seq: 0,
            peak_unresolved: 0,
            counters: MetaCounters {
                regression_list_admits_none: regression_types.admits(&RegressionType::None),
                ..MetaCounters::default()
            },
            phenotype_id: None,
            finished: false,
        }
    }

    /// Rows per `emit` call in [`Self::finish_group`]. `0` is raised to 1.
    pub(crate) fn with_emit_chunk(mut self, emit_chunk: usize) -> Self {
        self.emit_chunk = emit_chunk.max(1);
        self
    }

    /// Register every file that will be read for this group, before the first read.
    ///
    /// `files` is `(cohort_idx, file_slot)`. Each slot starts holding every
    /// position, so a variant is not drained until every registered file has
    /// moved past it. A cohort with no file is omitted and does not hold the
    /// merge.
    pub(crate) fn expect_cohort_files(
        &mut self,
        files: impl IntoIterator<Item = (u16, u32)>,
    ) -> Result<(), ReplayWindowError> {
        self.ensure_open()?;
        for (cohort_idx, file_slot) in files {
            self.note_file(cohort_idx, file_slot)?;
        }
        Ok(())
    }

    /// Feed one file's decoded batch, then set that file's next position.
    ///
    /// `next_position` is the smallest position still unread: the minimum of
    /// the following batch, or `None` when this batch ended the file.
    /// A variant drains only while its position is strictly below every open
    /// file's next position. A row strictly behind this file's published
    /// next position or its greatest accepted position, and a next position
    /// strictly behind either, leaves the streaming path. An equal next
    /// position holds that position until a later cursor moves past it.
    pub(crate) fn feed_batch<'a>(
        &mut self,
        cohort_idx: u16,
        file_slot: u32,
        rows: impl IntoIterator<Item = CohortContribution<'a>>,
        next_position: Option<u32>,
    ) -> Result<Vec<MetaResult>, ReplayWindowError> {
        self.ensure_open()?;
        self.note_file(cohort_idx, file_slot)?;
        // Order inside one batch is free; across batches, including two
        // batches of one row group, it is not. The floor is the greatest
        // position an earlier batch of this file accepted, or the next
        // position this file published, whichever is later: the merge may
        // already have drained everything below the published position. A
        // row may repeat the floor: it stays in the unresolved map and
        // collapses when it drains. A row strictly behind it is not
        // position-ordered. A row `admit_row` rejects is not a witness.
        // A fatal row wins over the unsorted signal on the same row.
        let cursor = self.cursor(cohort_idx, file_slot)?;
        let previous = cursor.last_position;
        let floor = previous.max(cursor.next_position);
        let mut greatest = previous;
        for item in rows {
            if item.cohort_idx != cohort_idx {
                return Err(ReplayWindowError::new(format!(
                    "batch for cohort {cohort_idx} contained cohort {}",
                    item.cohort_idx
                )));
            }
            let accepted = self.accept_row(cohort_idx, &item.row)?;
            if floor.is_some_and(|bound| item.row.position < bound) {
                return Err(self.leave_streaming(format!(
                    "cohort {cohort_idx} file {file_slot} emitted a position behind its cursor; falling back to a full-group drain"
                )));
            }
            if accepted {
                greatest = greatest.max(Some(item.row.position));
            }
        }
        self.set_next_position(cohort_idx, file_slot, greatest, next_position)?;
        let drained = self.drain_ready()?;
        self.spill_over_cap()?;
        Ok(drained)
    }

    /// One file of the cohort is exhausted. It no longer holds a position.
    ///
    /// The cohort still holds the merge while any other slot of that cohort
    /// is open. An empty file is this call with no preceding batch.
    pub(crate) fn file_finished(
        &mut self,
        cohort_idx: u16,
        file_slot: u32,
    ) -> Result<Vec<MetaResult>, ReplayWindowError> {
        self.ensure_open()?;
        self.note_file(cohort_idx, file_slot)?;
        if self.cursor(cohort_idx, file_slot)?.next_position.is_none() {
            return Ok(Vec::new());
        }
        self.release_file(cohort_idx, file_slot)?;
        self.drain_ready()
    }

    /// Mark one file exhausted without emitting.
    ///
    /// The full-group re-read uses this so [`Self::finish_group`] is the only
    /// drain. [`Self::file_finished`] would emit the same variants first.
    pub(crate) fn mark_file_exhausted(
        &mut self,
        cohort_idx: u16,
        file_slot: u32,
    ) -> Result<(), ReplayWindowError> {
        self.ensure_open()?;
        self.note_file(cohort_idx, file_slot)?;
        self.release_file(cohort_idx, file_slot)?;
        Ok(())
    }

    /// Emit every variant still held for the group, merging any spilled runs,
    /// in `(position, id)` order and in batches of at most the emit chunk.
    ///
    /// The spill runs are deleted and the group is finished whether or not
    /// `emit` fails. An `emit` error is returned as is.
    pub(crate) fn finish_group<E: From<ReplayWindowError>>(
        &mut self,
        emit: impl FnMut(&[MetaResult]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.ensure_open()?;
        for cursors in self.cursors.values_mut() {
            for cursor in cursors.iter_mut() {
                cursor.next_position = None;
            }
        }
        let mut chunks = ChunkedEmit::new(self.emit_chunk, emit);
        let emitted = self.emit_remaining(&mut chunks);
        self.delete_spill_runs();
        self.unresolved.clear();
        self.deferred.clear();
        self.held.clear();
        self.finished = true;
        emitted
    }

    /// Whether a feed returned [`ReplayWindowError::Unsorted`], so this group
    /// left the streaming path for a full-group drain.
    pub(crate) fn fell_back(&self) -> bool {
        self.unsorted
    }

    /// Drop streaming emissions, spill, and counters so a second pass can
    /// pool the group from a fresh read.
    ///
    /// The fallback drain is the only emitter for this group, matching a
    /// serial full-group pivot. Call this only after a feed returned
    /// [`ReplayWindowError::Unsorted`] and before feeding the re-read rows
    /// through [`Self::accept_retained`].
    pub(crate) fn rebuffer_for_full_drain(&mut self) -> Result<(), ReplayWindowError> {
        self.ensure_open()?;
        self.unresolved.clear();
        self.deferred.clear();
        self.held.clear();
        self.delete_spill_runs();
        self.counters = MetaCounters {
            regression_list_admits_none: self.regression_types.admits(&RegressionType::None),
            ..MetaCounters::default()
        };
        for cursors in self.cursors.values_mut() {
            cursors.fill_with(|| FileCursor::OPENING);
        }
        Ok(())
    }

    /// Accept one retained row without moving a cursor.
    ///
    /// Used by the full-group fallback after [`Self::rebuffer_for_full_drain`].
    /// The caller finishes with [`Self::finish_group`], which drains once
    /// every file cursor is finished.
    pub(crate) fn accept_retained(
        &mut self,
        cohort_idx: u16,
        row: &MetaInputRow<'_>,
    ) -> Result<(), ReplayWindowError> {
        self.ensure_open()?;
        self.accept_row(cohort_idx, row)?;
        Ok(())
    }

    /// Drop unresolved state and delete spill runs without emitting.
    /// Counters from a cancelled group must not be merged by the caller.
    pub(crate) fn abort(&mut self) -> Result<(), ReplayWindowError> {
        self.unresolved.clear();
        self.deferred.clear();
        self.held.clear();
        self.cursors.clear();
        self.delete_spill_runs();
        self.finished = true;
        Ok(())
    }

    /// High-water mark of unresolved variants seen for the current group,
    /// including a band that was then spilled. Not reset by the spill.
    pub(crate) fn peak_unresolved(&self) -> usize {
        self.peak_unresolved
    }

    /// Spill runs this group wrote, on either pass.
    pub(crate) fn spill_runs(&self) -> u32 {
        self.spill_seq
    }

    /// Variants still held in memory. Spill runs are not counted.
    #[cfg(test)]
    pub(crate) fn retained_unresolved(&self) -> usize {
        self.resident()
    }

    /// Ids the one-id-at-two-positions check indexes.
    #[cfg(test)]
    fn held_ids(&self) -> usize {
        self.held.len()
    }

    /// Spill the unresolved band when it is past the cap.
    pub(crate) fn spill_if_over_cap(&mut self) -> Result<(), ReplayWindowError> {
        self.spill_over_cap()
    }

    /// Counters accumulated since construction. Merge only after `finish_group`
    /// returns `Ok`, or after the caller has stored every streamed batch.
    pub(crate) fn counters(&self) -> &MetaCounters {
        &self.counters
    }

    /// Variants in memory, the count the cap bounds.
    fn resident(&self) -> usize {
        self.unresolved.len() + self.deferred.len()
    }

    fn leave_streaming(&mut self, message: String) -> ReplayWindowError {
        self.unsorted = true;
        ReplayWindowError::Unsorted(message)
    }

    fn ensure_open(&self) -> Result<(), ReplayWindowError> {
        if self.finished {
            return Err(ReplayWindowError::new(
                "replay window group is already finished",
            ));
        }
        Ok(())
    }

    fn note_file(&mut self, cohort_idx: u16, file_slot: u32) -> Result<(), ReplayWindowError> {
        if self.resolver.name_for_idx(cohort_idx).is_none() {
            return Err(ReplayWindowError::new(format!(
                "cohort index {cohort_idx} is outside the resolver"
            )));
        }
        let cursors = self.cursors.entry(cohort_idx).or_default();
        let slot = file_slot as usize;
        if cursors.len() <= slot {
            cursors.resize_with(slot + 1, || FileCursor::OPENING);
        }
        Ok(())
    }

    fn cursor(&self, cohort_idx: u16, file_slot: u32) -> Result<&FileCursor, ReplayWindowError> {
        let cursors = self
            .cursors
            .get(&cohort_idx)
            .ok_or_else(|| ReplayWindowError::new(format!("cohort {cohort_idx} has no cursor")))?;
        cursors.get(file_slot as usize).ok_or_else(|| {
            ReplayWindowError::new(format!(
                "cohort {cohort_idx} file {file_slot} has no cursor"
            ))
        })
    }

    fn set_next_position(
        &mut self,
        cohort_idx: u16,
        file_slot: u32,
        last_position: Option<u32>,
        next_position: Option<u32>,
    ) -> Result<(), ReplayWindowError> {
        let cursors = self
            .cursors
            .get_mut(&cohort_idx)
            .ok_or_else(|| ReplayWindowError::new(format!("cohort {cohort_idx} has no cursor")))?;
        let cursor = cursors.get_mut(file_slot as usize).ok_or_else(|| {
            ReplayWindowError::new(format!(
                "cohort {cohort_idx} file {file_slot} has no cursor"
            ))
        })?;
        if let (Some(previous), Some(next)) = (cursor.next_position, next_position) {
            if next < previous {
                return Err(self.leave_streaming(format!(
                    "cohort {cohort_idx} file {file_slot} next position went from {previous} back to {next}; falling back to a full-group drain"
                )));
            }
        }
        // A next position strictly behind this file's accepted witness is the
        // same unsorted signal. Publishing it would drain positions this file
        // has not finished.
        if let (Some(witness), Some(next)) = (last_position, next_position) {
            if next < witness {
                return Err(self.leave_streaming(format!(
                    "cohort {cohort_idx} file {file_slot} next position {next} is behind the group witness {witness}; falling back to a full-group drain"
                )));
            }
        }
        // `None` ends a file that has already accepted a row. A registered
        // file starts with the opening hold and keeps it until that witness,
        // or until `release_file`. Clearing the hold after a row is what lets
        // a sorted group drain.
        let has_row = last_position.is_some() || cursor.last_position.is_some();
        if last_position.is_some() {
            cursor.last_position = last_position;
        }
        if next_position.is_some() || has_row {
            cursor.next_position = next_position;
        }
        Ok(())
    }

    /// Drop one file's hold. An empty opening cursor and a finished file
    /// both use this; `set_next_position` keeps the opening hold until a row
    /// is accepted.
    fn release_file(&mut self, cohort_idx: u16, file_slot: u32) -> Result<(), ReplayWindowError> {
        let cursors = self
            .cursors
            .get_mut(&cohort_idx)
            .ok_or_else(|| ReplayWindowError::new(format!("cohort {cohort_idx} has no cursor")))?;
        let cursor = cursors.get_mut(file_slot as usize).ok_or_else(|| {
            ReplayWindowError::new(format!(
                "cohort {cohort_idx} file {file_slot} has no cursor"
            ))
        })?;
        cursor.release();
        Ok(())
    }

    /// Whether the row entered the unresolved map. Only such a row moves
    /// the file cursor; a row [`admit_row`] rejects does not.
    ///
    /// The allele is not compared here. Every admitted row is held under its
    /// own allele, and [`Self::emit_variant`] picks the reference.
    ///
    /// An id held in memory at another position is an error. The position
    /// merge would drain it as two partial pools. A row at or below the
    /// spill watermark is deferred to the spill merge.
    fn accept_row(
        &mut self,
        cohort_idx: u16,
        row: &MetaInputRow<'_>,
    ) -> Result<bool, ReplayWindowError> {
        if let Some(phenotype) = &self.phenotype_id {
            if phenotype.as_ref() != row.phenotype_id.as_ref() {
                return Err(ReplayWindowError::new(
                    "replay window holds one phenotype; got a second",
                ));
            }
        } else {
            self.phenotype_id = Some(Arc::clone(row.phenotype_id));
        }
        let Some((contribution, allele)) = admit_row(
            row,
            cohort_idx,
            &mut self.counters,
            self.min_cohort_mcc,
            self.admission,
            &self.regression_types,
        ) else {
            return Ok(false);
        };
        let variant_id = match self.held.get_key_value(row.variant_id) {
            Some((_, &held)) if held != row.position => {
                return Err(ReplayWindowError::new(format!(
                    "variant id {} from cohort {} is at position {}, and is already held at position {}; replay pools one variant id at one position",
                    row.variant_id,
                    self.resolver.name_for_idx(cohort_idx).unwrap_or("?"),
                    row.position,
                    held
                )));
            }
            Some((id, _)) => Arc::clone(id),
            None => {
                let id: Arc<str> = Arc::from(row.variant_id);
                self.held.insert(Arc::clone(&id), row.position);
                id
            }
        };
        let band = if self
            .spill_watermark
            .is_some_and(|watermark| row.position <= watermark)
        {
            &mut self.deferred
        } else {
            &mut self.unresolved
        };
        match band.entry((row.position, variant_id)) {
            btree_map::Entry::Occupied(mut entry) => {
                entry.get_mut().contributions.push(allele, contribution);
            }
            btree_map::Entry::Vacant(entry) => {
                entry.insert(UnresolvedVariant {
                    phenotype_id: Arc::clone(row.phenotype_id),
                    chrom: Arc::clone(row.chrom),
                    position: row.position,
                    contributions: ContributionsByAllele::new(allele, contribution),
                });
            }
        }
        self.peak_unresolved = self.peak_unresolved.max(self.resident());
        Ok(true)
    }

    /// A variant is complete only when every registered file is strictly past it.
    ///
    /// The bound is the minimum next position across files, widened so a
    /// group with every file finished drains `u32::MAX` too. A finished file
    /// (`None`) no longer holds anything. An empty cursor set has seen no
    /// file, so nothing is ready.
    fn drain_bound(&self) -> Option<u64> {
        if self.cursors.is_empty() {
            return None;
        }
        let open = self
            .cursors
            .values()
            .flatten()
            .filter_map(|cursor| cursor.next_position)
            .min();
        Some(open.map_or(u64::MAX, u64::from))
    }

    fn drain_ready(&mut self) -> Result<Vec<MetaResult>, ReplayWindowError> {
        let mut out = Vec::new();
        self.drain_ready_into(|row| {
            out.push(row);
            Ok::<_, ReplayWindowError>(())
        })?;
        Ok(out)
    }

    /// The spill merge covers every position at or below the watermark, and
    /// `unresolved` holds only positions above it, so the tail is in
    /// `(position, id)` order.
    fn emit_remaining<F, E>(&mut self, chunks: &mut ChunkedEmit<F>) -> Result<(), E>
    where
        F: FnMut(&[MetaResult]) -> Result<(), E>,
        E: From<ReplayWindowError>,
    {
        self.merge_spills(|row| chunks.push(row))?;
        for ((_, variant_id), variant) in std::mem::take(&mut self.unresolved) {
            if let Some(result) = self.emit_variant(&variant_id, variant) {
                chunks.push(result)?;
            }
        }
        chunks.flush()
    }

    fn drain_ready_into<E>(
        &mut self,
        mut each: impl FnMut(MetaResult) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some(bound) = self.drain_bound() else {
            return Ok(());
        };
        let mut ready = Vec::new();
        while let Some(entry) = self.unresolved.first_entry() {
            if u64::from(entry.key().0) >= bound {
                break;
            }
            let ((_, variant_id), variant) = entry.remove_entry();
            self.held.remove(&variant_id);
            ready.push((variant_id, variant));
        }
        for (variant_id, variant) in ready {
            if let Some(result) = self.emit_variant(&variant_id, variant) {
                each(result)?;
            }
        }
        Ok(())
    }

    fn emit_variant(
        &mut self,
        variant_id: &Arc<str>,
        variant: UnresolvedVariant,
    ) -> Option<MetaResult> {
        let key = VariantKey::new(variant.phenotype_id, Arc::clone(variant_id));
        let result = pool_variant(
            &key,
            variant.chrom,
            variant.position,
            variant.contributions,
            self.aggregator.as_ref(),
            &self.filter,
            &mut self.counters,
        )?;
        self.counters.count_record(&result);
        Some(result)
    }

    fn spill_over_cap(&mut self) -> Result<(), ReplayWindowError> {
        if self.resident() <= self.unresolved_cap {
            return Ok(());
        }
        self.spill_resident()
    }

    /// Write every resident variant to one `(position, id)`-sorted run and
    /// raise the watermark to its greatest position. Deferred positions are
    /// at or below the old watermark and unresolved ones above it, so writing
    /// `deferred` then `unresolved` is already sorted.
    fn spill_resident(&mut self) -> Result<(), ReplayWindowError> {
        fs::create_dir_all(&self.spill_dir).map_err(|error| {
            ReplayWindowError::new(format!(
                "create spill dir {}: {error}",
                self.spill_dir.display()
            ))
        })?;
        let path = self
            .spill_dir
            .join(format!("run-{:06}.bin", self.spill_seq));
        self.spill_seq += 1;
        let file = File::create(&path).map_err(|error| {
            ReplayWindowError::new(format!("create spill run {}: {error}", path.display()))
        })?;
        let mut writer = BufWriter::new(file);
        let write_result = (|| {
            for ((_, variant_id), variant) in self.deferred.iter().chain(&self.unresolved) {
                write_variant(&mut writer, variant_id, variant)?;
            }
            writer.flush()
        })();
        if let Err(error) = write_result {
            drop(writer);
            let _ = fs::remove_file(&path);
            return Err(ReplayWindowError::new(format!(
                "write spill run {}: {error}",
                path.display()
            )));
        }
        let greatest = self
            .unresolved
            .keys()
            .next_back()
            .or_else(|| self.deferred.keys().next_back())
            .map(|(position, _)| *position);
        self.spill_watermark = self.spill_watermark.max(greatest);
        self.unresolved.clear();
        self.deferred.clear();
        self.held.clear();
        self.spill_runs.push(path);
        Ok(())
    }

    /// Merge the spill runs with `deferred`, which holds the latest
    /// contributions and so merges after every run at an equal key.
    fn merge_spills<E: From<ReplayWindowError>>(
        &mut self,
        mut each: impl FnMut(MetaResult) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut sources = Vec::with_capacity(self.spill_runs.len() + 1);
        for path in &self.spill_runs {
            sources.push(MergeSource::Run(SpillReader::open(path)?));
        }
        sources.push(MergeSource::Deferred(
            std::mem::take(&mut self.deferred).into_iter(),
        ));
        let mut heap: BinaryHeap<MergeHead> = BinaryHeap::new();
        for (index, source) in sources.iter_mut().enumerate() {
            if let Some(record) = source.next_record()? {
                heap.push(MergeHead { index, record });
            }
        }
        let mut current: Option<(Arc<str>, UnresolvedVariant)> = None;
        while let Some(MergeHead { index, record }) = heap.pop() {
            if let Some(next) = sources[index].next_record()? {
                heap.push(MergeHead {
                    index,
                    record: next,
                });
            }
            match &mut current {
                Some((current_id, variant))
                    if variant.position == record.position
                        && current_id.as_ref() == record.variant_id.as_ref() =>
                {
                    variant.contributions.merge(record.contributions);
                }
                Some((current_id, variant)) => {
                    let finished = std::mem::replace(current_id, record.variant_id.clone());
                    let previous = std::mem::replace(variant, record.into_unresolved());
                    if let Some(result) = self.emit_variant(&finished, previous) {
                        each(result)?;
                    }
                }
                None => {
                    current = Some((record.variant_id.clone(), record.into_unresolved()));
                }
            }
        }
        if let Some((identity, variant)) = current {
            if let Some(result) = self.emit_variant(&identity, variant) {
                each(result)?;
            }
        }
        Ok(())
    }

    fn delete_spill_runs(&mut self) {
        for path in self.spill_runs.drain(..) {
            let _ = fs::remove_file(path);
        }
        self.spill_watermark = None;
    }
}

impl ReplayWindowError {
    fn new(message: impl Into<String>) -> Self {
        Self::Fatal(message.into())
    }
}

/// Buffers emitted rows and hands them to `emit` in batches of at most `chunk`.
struct ChunkedEmit<F> {
    rows: Vec<MetaResult>,
    chunk: usize,
    emit: F,
}

impl<F> ChunkedEmit<F> {
    fn new(chunk: usize, emit: F) -> Self {
        Self {
            rows: Vec::new(),
            chunk,
            emit,
        }
    }

    fn push<E>(&mut self, row: MetaResult) -> Result<(), E>
    where
        F: FnMut(&[MetaResult]) -> Result<(), E>,
    {
        self.rows.push(row);
        if self.rows.len() >= self.chunk {
            self.flush()?;
        }
        Ok(())
    }

    fn flush<E>(&mut self) -> Result<(), E>
    where
        F: FnMut(&[MetaResult]) -> Result<(), E>,
    {
        if self.rows.is_empty() {
            return Ok(());
        }
        (self.emit)(&self.rows)?;
        self.rows.clear();
        Ok(())
    }
}

struct SpillRecord {
    variant_id: Arc<str>,
    phenotype_id: Arc<str>,
    chrom: Arc<str>,
    position: u32,
    contributions: ContributionsByAllele,
}

impl SpillRecord {
    fn into_unresolved(self) -> UnresolvedVariant {
        UnresolvedVariant {
            phenotype_id: self.phenotype_id,
            chrom: self.chrom,
            position: self.position,
            contributions: self.contributions,
        }
    }
}

struct MergeHead {
    index: usize,
    record: SpillRecord,
}

impl MergeHead {
    fn key(&self) -> (u32, &str) {
        (self.record.position, &self.record.variant_id)
    }
}

impl PartialEq for MergeHead {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key() && self.index == other.index
    }
}

impl Eq for MergeHead {}

impl PartialOrd for MergeHead {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeHead {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap by `(position, id)`, then source index: BinaryHeap pops
        // the greatest, so both comparisons are reversed. Equal keys from
        // different runs must pop before a later key, or the merge emits a
        // variant before every run has contributed. Among equal keys the
        // oldest run pops first and `deferred` last. That fixes the merge
        // order only: pooling sorts the contributions, so it does not decide
        // which duplicate survives.
        other
            .key()
            .cmp(&self.key())
            .then_with(|| other.index.cmp(&self.index))
    }
}

/// One sorted input of the spill merge.
enum MergeSource {
    Run(SpillReader),
    Deferred(btree_map::IntoIter<(u32, Arc<str>), UnresolvedVariant>),
}

impl MergeSource {
    fn next_record(&mut self) -> Result<Option<SpillRecord>, ReplayWindowError> {
        match self {
            Self::Run(reader) => reader.next_record(),
            Self::Deferred(variants) => {
                Ok(variants
                    .next()
                    .map(|((_, variant_id), variant)| SpillRecord {
                        variant_id,
                        phenotype_id: variant.phenotype_id,
                        chrom: variant.chrom,
                        position: variant.position,
                        contributions: variant.contributions,
                    }))
            }
        }
    }
}

struct SpillReader {
    reader: BufReader<File>,
}

impl SpillReader {
    fn open(path: &Path) -> Result<Self, ReplayWindowError> {
        let file = File::open(path).map_err(|error| {
            ReplayWindowError::new(format!("open spill run {}: {error}", path.display()))
        })?;
        Ok(Self {
            reader: BufReader::new(file),
        })
    }

    fn next_record(&mut self) -> Result<Option<SpillRecord>, ReplayWindowError> {
        read_variant(&mut self.reader)
    }
}

fn write_variant(
    writer: &mut impl Write,
    variant_id: &str,
    variant: &UnresolvedVariant,
) -> std::io::Result<()> {
    write_str(writer, variant_id)?;
    write_str(writer, variant.phenotype_id.as_ref())?;
    write_str(writer, variant.chrom.as_ref())?;
    writer.write_all(&variant.position.to_le_bytes())?;
    let n_groups = spill_count(variant.contributions.groups().count(), "allele groups")?;
    writer.write_all(&n_groups.to_le_bytes())?;
    for (allele, contributions) in variant.contributions.groups() {
        write_str(writer, allele)?;
        let n = spill_count(contributions.len(), "contributions")?;
        writer.write_all(&n.to_le_bytes())?;
        for contribution in contributions {
            write_contribution(writer, contribution)?;
        }
    }
    Ok(())
}

fn spill_count(len: usize, what: &str) -> std::io::Result<u16> {
    u16::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("more than u16::MAX {what} in one spill record"),
        )
    })
}

fn write_contribution(
    writer: &mut impl Write,
    contribution: &MetaContribution,
) -> std::io::Result<()> {
    writer.write_all(&contribution.cohort_idx.to_le_bytes())?;
    writer.write_all(&contribution.beta.to_le_bytes())?;
    writer.write_all(&contribution.se.to_le_bytes())?;
    writer.write_all(&contribution.n_samples.to_le_bytes())?;
    writer.write_all(&contribution.n_cases.to_le_bytes())?;
    writer.write_all(&contribution.n_controls.to_le_bytes())?;
    writer.write_all(&contribution.n_alt_alleles.to_le_bytes())?;
    writer.write_all(&contribution.n_ref_alleles.to_le_bytes())?;
    writer.write_all(&(contribution.regression_type.index() as u8).to_le_bytes())?;
    writer.write_all(&contribution.min_cell_count.to_le_bytes())?;
    Ok(())
}

fn write_str(writer: &mut impl Write, value: &str) -> std::io::Result<()> {
    let len = u32::try_from(value.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "spill string longer than u32::MAX",
        )
    })?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(value.as_bytes())
}

fn read_variant(reader: &mut impl Read) -> Result<Option<SpillRecord>, ReplayWindowError> {
    let mut len_buf = [0u8; 4];
    match read_prefix(reader, &mut len_buf)? {
        ReadPrefix::Eof => return Ok(None),
        ReadPrefix::Full => {}
    }
    let variant_id = Arc::<str>::from(read_sized_string(reader, len_buf)?);
    let phenotype_id = Arc::<str>::from(read_string(reader)?);
    let chrom = Arc::<str>::from(read_string(reader)?);
    let position = read_u32(reader)?;
    let n_groups = read_u16(reader)?;
    let mut contributions: Option<ContributionsByAllele> = None;
    for _ in 0..n_groups {
        let allele = read_string(reader)?.into_boxed_str();
        let count = read_u16(reader)?;
        let mut group = Vec::with_capacity(usize::from(count));
        for _ in 0..count {
            group.push(read_contribution(reader)?);
        }
        match &mut contributions {
            Some(contributions) => contributions.extend_group(allele, group),
            None => contributions = Some(ContributionsByAllele::from_group(allele, group)),
        }
    }
    let contributions =
        contributions.ok_or_else(|| ReplayWindowError::new("spill record has no allele group"))?;
    Ok(Some(SpillRecord {
        variant_id,
        phenotype_id,
        chrom,
        position,
        contributions,
    }))
}

fn read_contribution(reader: &mut impl Read) -> Result<MetaContribution, ReplayWindowError> {
    let cohort_idx = read_u16(reader)?;
    let beta = f32::from_le_bytes(read_array(reader)?);
    let se = f32::from_le_bytes(read_array(reader)?);
    let n_samples = read_u32(reader)?;
    let n_cases = read_u32(reader)?;
    let n_controls = read_u32(reader)?;
    let n_alt_alleles = read_u32(reader)?;
    let n_ref_alleles = read_u32(reader)?;
    let mut kind_buf = [0u8; 1];
    reader
        .read_exact(&mut kind_buf)
        .map_err(|error| ReplayWindowError::new(format!("read spill regression type: {error}")))?;
    let regression_type = RegressionType::ALL
        .get(usize::from(kind_buf[0]))
        .cloned()
        .ok_or_else(|| {
            ReplayWindowError::new(format!(
                "spill regression type index {} is outside RegressionType::ALL",
                kind_buf[0]
            ))
        })?;
    let min_cell_count = read_u32(reader)?;
    Ok(MetaContribution {
        cohort_idx,
        beta,
        se,
        n_samples,
        n_cases,
        n_controls,
        n_alt_alleles,
        n_ref_alleles,
        regression_type,
        min_cell_count,
    })
}

fn read_sized_string(
    reader: &mut impl Read,
    len_buf: [u8; 4],
) -> Result<String, ReplayWindowError> {
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|error| ReplayWindowError::new(format!("read spill string: {error}")))?;
    String::from_utf8(buf)
        .map_err(|error| ReplayWindowError::new(format!("spill string is not utf-8: {error}")))
}

fn read_string(reader: &mut impl Read) -> Result<String, ReplayWindowError> {
    let len = read_u32(reader)? as usize;
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|error| ReplayWindowError::new(format!("read spill string: {error}")))?;
    String::from_utf8(buf)
        .map_err(|error| ReplayWindowError::new(format!("spill string is not utf-8: {error}")))
}

enum ReadPrefix {
    Eof,
    Full,
}

/// A clean EOF is only legal before the variant-id length. A short read there
/// is a truncated record, not the end of the run.
fn read_prefix(reader: &mut impl Read, buf: &mut [u8; 4]) -> Result<ReadPrefix, ReplayWindowError> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(ReadPrefix::Eof),
            Ok(0) => return Err(ReplayWindowError::new("spill run ended inside a record")),
            Ok(n) => filled += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                return Err(ReplayWindowError::new(format!(
                    "read spill variant id: {error}"
                )));
            }
        }
    }
    Ok(ReadPrefix::Full)
}

fn read_u16(reader: &mut impl Read) -> Result<u16, ReplayWindowError> {
    Ok(u16::from_le_bytes(read_array(reader)?))
}

fn read_u32(reader: &mut impl Read) -> Result<u32, ReplayWindowError> {
    Ok(u32::from_le_bytes(read_array(reader)?))
}

fn read_array<const N: usize>(reader: &mut impl Read) -> Result<[u8; N], ReplayWindowError> {
    let mut buf = [0u8; N];
    reader
        .read_exact(&mut buf)
        .map_err(|error| ReplayWindowError::new(format!("read spill field: {error}")))?;
    Ok(buf)
}

#[cfg(test)]
mod tests;
