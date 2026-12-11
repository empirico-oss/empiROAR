//! Ownership of each (sample set, chromosome) partition across every
//! `ld_prune_run__*.jsonl` envelope under one root.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use empiroar_storage::partition_columns::{CHROM, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::StorageBackend;
use rayon::prelude::*;
use serde::Deserialize;

use super::classify::partition_value;
use super::rfc3339::{self, Instant};
use super::{PruneReceipt, SampleSetBinding, UnownedCause, VariantSourceError};

const ENVELOPE_PREFIX: &str = "ld_prune_run__";
const ENVELOPE_SUFFIX: &str = ".jsonl";
const PRUNE_IN: &str = "prune.in";
const LEGACY_PART_PREFIX: &str = "prune.in.part-";
const UNIDENTIFIED_OWNER: &str = "an unidentified owner";
/// The claim-owner token prefix `ld-prune` uses when `EMPIROAR_RUN_ID` is set.
const RUN_OWNER_PREFIX: &str = "run:";
/// The id `ld-prune` gives the whole cohort when no sample-set file is passed.
const ALL_SAMPLES: &str = "all_samples";

/// Built once per root from every envelope in `<root>/metadata/`.
///
/// - Sample sets are those any envelope records plus every
///   `sample_set_id=<id>/` directory holding a claim, so an in-progress run
///   is visible before it writes its envelope.
/// - Expected chromosomes of a sample set are every chromosome any envelope
///   (whatever its status) records a row for, plus every `chrom=<c>/.claim`
///   marker under `sample_set_id=<id>/`.
/// - The owner of a partition is the newest (`created_at`) envelope whose
///   status is not `failed` and whose row has a non-empty receipt; a
///   `created_at` tie goes to the higher `run_id`.
/// - A non-failed receipt that does not name its own row's partition makes
///   the whole root [`super::VariantSourceError::MalformedManifest`].
/// - An expected chromosome with no owner is
///   [`super::VariantSourceError::UnownedPartition`], whose cause is the
///   newest evidence about it (see [`unowned_cause`]).
/// - A sample set's requested scope comes from the non-failed runs that
///   recorded it: explicit when each of them named `target_chromosomes`,
///   whole-dataset when any did not.
#[derive(Debug)]
pub(crate) struct PruneManifest {
    /// Sorted by id. Includes sample sets known only from `.claim` markers.
    sample_sets: Vec<SampleSetPartitions>,
}

#[derive(Debug)]
pub(crate) struct SampleSetPartitions {
    pub(crate) sample_set_id: String,
    /// The copyable `<root>/sample_set_id=<id>` path.
    pub(crate) partition_dir: String,
    /// In canonical chromosome order.
    pub(crate) chromosomes: Vec<ChromosomePartition>,
    /// Every non-failed run that recorded this sample set named its
    /// `target_chromosomes`, so chromosomes outside them were not asked for.
    pub(crate) explicit_scope: bool,
}

#[derive(Debug)]
pub(crate) struct ChromosomePartition {
    pub(crate) chromosome: String,
    pub(crate) ownership: Ownership,
}

#[derive(Debug)]
pub(crate) enum Ownership {
    /// `prune_in` is the full path of the owner's receipt.
    Owned {
        run_id: String,
        prune_in: String,
    },
    Unowned(UnownedCause),
}

impl PruneManifest {
    /// Read every envelope under `root` (no trailing slash). `display_root`
    /// is the root as the user passed it, for messages.
    pub(crate) fn load(
        root: &str,
        display_root: &str,
        storage: &dyn StorageBackend,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let metadata_dir = storage.join_path(root, "metadata");
        let mut names: Vec<String> = storage
            .list_directory(&metadata_dir)
            .map_err(VariantSourceError::storage(flag, &metadata_dir))?
            .into_iter()
            .map(|name| name.trim_end_matches('/').to_string())
            .filter(|name| name.starts_with(ENVELOPE_PREFIX) && name.ends_with(ENVELOPE_SUFFIX))
            .collect();
        names.sort();
        let envelopes = names
            .par_iter()
            .map(|name| {
                RunEnvelope::read(storage, &storage.join_path(&metadata_dir, name), name, flag)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let directories = Self::sample_set_directories(root, storage, flag)?;
        let manifest = Self::from_envelopes(root, storage, &envelopes, &directories, flag)?;
        if envelopes.is_empty() && manifest.sample_sets.is_empty() {
            return Err(VariantSourceError::NoPruneRuns {
                flag: flag.to_string(),
                root: display_root.to_string(),
            });
        }
        Ok(manifest)
    }

    /// `(id, segment)` of the `sample_set_id=<id>` directories directly under
    /// `root`.
    ///
    /// A run that is still writing has claimed chromosomes but written no
    /// envelope yet, so its sample set is visible only here.
    fn sample_set_directories(
        root: &str,
        storage: &dyn StorageBackend,
        flag: &str,
    ) -> Result<Vec<(String, String)>, VariantSourceError> {
        let children = storage
            .list_directory(root)
            .map_err(VariantSourceError::storage(flag, root))?;
        Ok(children
            .iter()
            .map(|child| child.trim_end_matches('/'))
            .filter_map(|child| {
                partition_value(child, SAMPLE_SET_ID).map(|id| (id.to_string(), child.to_string()))
            })
            .collect())
    }

    fn from_envelopes(
        root: &str,
        storage: &dyn StorageBackend,
        envelopes: &[RunEnvelope],
        directories: &[(String, String)],
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let mut sets: BTreeMap<&str, SetLedger> = BTreeMap::new();
        let ledger_for = |segment| SetLedger {
            segment,
            ..SetLedger::default()
        };
        for envelope in envelopes {
            for set in &envelope.sample_sets {
                let (sample_set_id, rows) = (set.sample_set_id.as_str(), &set.rows);
                let ledger = sets
                    .entry(sample_set_id)
                    .or_insert_with(|| ledger_for(&set.segment));
                ledger.recorded = true;
                if !envelope.failed {
                    ledger.completed_runs += 1;
                    ledger.whole_dataset |= envelope.target_chromosomes.is_empty();
                }
                for (chromosome, receipt) in rows {
                    ledger.record(envelope, sample_set_id, chromosome, receipt, flag)?;
                }
            }
        }
        for (id, segment) in directories {
            sets.entry(id).or_insert_with(|| ledger_for(segment));
        }
        let failed_runs: HashMap<&str, Unreceipted<'_>> = envelopes
            .iter()
            .filter(|envelope| envelope.failed)
            .map(|envelope| {
                let record = Unreceipted {
                    run_id: &envelope.run_id,
                    failed: true,
                    finished_at: envelope.finished_at,
                    rank: envelope.rank(),
                };
                (envelope.run_id.as_str(), record)
            })
            .collect();
        let mut sample_sets = Vec::with_capacity(sets.len());
        for (sample_set_id, ledger) in sets {
            let recorded = ledger.recorded;
            let partitions =
                ledger.into_partitions(root, sample_set_id, storage, flag, &failed_runs)?;
            // A directory no envelope names counts only while it holds claims;
            // otherwise it is a leftover and must not make selection ambiguous.
            if recorded || !partitions.chromosomes.is_empty() {
                sample_sets.push(partitions);
            }
        }
        Ok(Self { sample_sets })
    }

    /// The partition a `PruneRoot` serves for `binding`.
    ///
    /// A sample set the binding names exactly is chosen. Otherwise the root
    /// must hold exactly one sample set, counting those known only from
    /// claims; with several, the choice is
    /// [`VariantSourceError::AmbiguousSampleSet`].
    pub(crate) fn select_for_root(
        &self,
        binding: &SampleSetBinding,
        display_root: &str,
        flag: &str,
    ) -> Result<&SampleSetPartitions, VariantSourceError> {
        if let SampleSetBinding::SampleSet(id) = binding {
            if let Some(set) = self.sample_set(id) {
                return Ok(set);
            }
        }
        let [only] = self.sample_sets.as_slice() else {
            return Err(VariantSourceError::AmbiguousSampleSet {
                flag: flag.to_string(),
                root: display_root.to_string(),
                sample_sets: self.sample_set_ids(),
                partitions: self
                    .sample_sets
                    .iter()
                    .map(|set| set.partition_dir.clone())
                    .collect(),
            });
        };
        if only.sample_set_id == ALL_SAMPLES {
            return Ok(only);
        }
        let (id, partition) = (&only.sample_set_id, &only.partition_dir);
        match binding {
            SampleSetBinding::Cohort => log::warn!(
                "{flag} '{display_root}' has only sample set {id}; this command reads sample set \
                 {id}'s list. Pass {partition} to make that explicit"
            ),
            SampleSetBinding::SampleSet(requested) => log::warn!(
                "{flag} '{display_root}' has no sample set {requested}; using its only sample \
                 set {id} for {requested}. Pass {partition} to make that explicit"
            ),
        }
        Ok(only)
    }

    /// The partition a `PrunePartition` names, whatever `binding` asks for.
    pub(crate) fn select_partition(
        &self,
        sample_set_id: &str,
        binding: &SampleSetBinding,
        root: &str,
        display_path: &str,
        flag: &str,
    ) -> Result<&SampleSetPartitions, VariantSourceError> {
        let set =
            self.sample_set(sample_set_id)
                .ok_or_else(|| VariantSourceError::UnknownSampleSet {
                    flag: flag.to_string(),
                    root: root.to_string(),
                    requested: sample_set_id.to_string(),
                    sample_sets: self.sample_set_ids(),
                })?;
        if let SampleSetBinding::SampleSet(requested) = binding {
            if requested != sample_set_id {
                log::info!(
                    "{flag} '{display_path}' supplies sample set {sample_set_id}'s pruned list \
                     to sample set {requested}"
                );
            }
        }
        Ok(set)
    }

    fn sample_set(&self, id: &str) -> Option<&SampleSetPartitions> {
        self.sample_sets
            .binary_search_by(|set| set.sample_set_id.as_str().cmp(id))
            .ok()
            .map(|at| &self.sample_sets[at])
    }

    fn sample_set_ids(&self) -> Vec<String> {
        self.sample_sets
            .iter()
            .map(|set| set.sample_set_id.clone())
            .collect()
    }
}

/// Run order for ownership: newer `created_at` wins, then the higher `run_id`.
type RunRank<'a> = (Option<Instant>, &'a str);

/// Every envelope's say about one sample set, before ownership is decided.
#[derive(Default)]
struct SetLedger<'a> {
    /// `sample_set_id=<id>`, from an id already checked as a partition value.
    segment: &'a str,
    expected: BTreeSet<&'a str>,
    owners: HashMap<&'a str, (RunRank<'a>, &'a str)>,
    /// Per chromosome, every row that left no usable receipt.
    unreceipted: HashMap<&'a str, Vec<Unreceipted<'a>>>,
    /// Some envelope lists this sample set.
    recorded: bool,
    completed_runs: usize,
    whole_dataset: bool,
}

impl<'a> SetLedger<'a> {
    fn record(
        &mut self,
        envelope: &'a RunEnvelope,
        sample_set_id: &str,
        chromosome: &'a str,
        receipt: &'a PruneReceipt,
        flag: &str,
    ) -> Result<(), VariantSourceError> {
        self.expected.insert(chromosome);
        let rank = envelope.rank();
        if envelope.failed || receipt.is_empty() {
            self.unreceipted
                .entry(chromosome)
                .or_default()
                .push(Unreceipted {
                    run_id: &envelope.run_id,
                    failed: envelope.failed,
                    finished_at: envelope.finished_at,
                    rank,
                });
        } else {
            check_receipt(
                envelope,
                sample_set_id,
                chromosome,
                &receipt.prune_in_path,
                flag,
            )?;
            let candidate = (rank, receipt.prune_in_path.as_str());
            let owner = self.owners.entry(chromosome).or_insert(candidate);
            if candidate.0 > owner.0 {
                *owner = candidate;
            }
        }
        Ok(())
    }

    fn into_partitions(
        self,
        root: &str,
        sample_set_id: &str,
        storage: &dyn StorageBackend,
        flag: &str,
        failed_runs: &HashMap<&'a str, Unreceipted<'a>>,
    ) -> Result<SampleSetPartitions, VariantSourceError> {
        let partition_dir = storage.join_path(root, self.segment);
        let claims = self.unowned_claims(&partition_dir, storage, flag)?;
        let mut chromosomes: Vec<&str> = self
            .expected
            .iter()
            .copied()
            .chain(claims.keys().map(String::as_str))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        chromosomes.sort_by(|a, b| empiroar_core::chromosome::compare(a, b));
        let chromosomes = chromosomes
            .into_iter()
            .map(|chromosome| ChromosomePartition {
                chromosome: chromosome.to_string(),
                ownership: self.ownership(chromosome, &claims, root, storage, failed_runs),
            })
            .collect();
        Ok(SampleSetPartitions {
            sample_set_id: sample_set_id.to_string(),
            partition_dir,
            chromosomes,
            explicit_scope: self.completed_runs > 0 && !self.whole_dataset,
        })
    }

    fn ownership(
        &self,
        chromosome: &str,
        claims: &HashMap<String, Claim>,
        root: &str,
        storage: &dyn StorageBackend,
        failed_runs: &HashMap<&'a str, Unreceipted<'a>>,
    ) -> Ownership {
        if let Some(((_, run_id), prune_in)) = self.owners.get(chromosome) {
            return Ownership::Owned {
                run_id: run_id.to_string(),
                prune_in: storage.join_path(root, prune_in),
            };
        }
        let claim = claims.get(chromosome);
        let mut records = self
            .unreceipted
            .get(chromosome)
            .cloned()
            .unwrap_or_default();
        // A failed run writes no sample-set rows, so its claim is the only
        // record that it was working on this chromosome. A claim written after
        // that run's envelope belongs to a retry under the same run id, which
        // is still in progress.
        if let Some(failed) = claim
            .and_then(Claim::run_id)
            .and_then(|run_id| failed_runs.get(run_id))
        {
            let retry_in_progress =
                claim.is_some_and(|claim| claim.newer_than_all(std::slice::from_ref(failed)));
            if !retry_in_progress {
                records.push(*failed);
            }
        }
        Ownership::Unowned(unowned_cause(&records, claim))
    }

    /// Claim owners of the chromosomes under `partition_dir` that no run owns.
    ///
    /// Markers survive a successful write, so an owned chromosome's marker is
    /// never read.
    fn unowned_claims(
        &self,
        partition_dir: &str,
        storage: &dyn StorageBackend,
        flag: &str,
    ) -> Result<HashMap<String, Claim>, VariantSourceError> {
        let children = storage
            .list_directory(partition_dir)
            .map_err(VariantSourceError::storage(flag, partition_dir))?;
        let mut claims = HashMap::new();
        for child in children {
            let child = child.trim_end_matches('/');
            let Some(chromosome) = partition_value(child, CHROM) else {
                continue;
            };
            if self.owners.contains_key(chromosome) {
                continue;
            }
            let marker = storage.join_path(&storage.join_path(partition_dir, child), ".claim");
            if storage
                .file_exists(&marker)
                .map_err(VariantSourceError::storage(flag, &marker))?
            {
                claims.insert(chromosome.to_string(), Claim::read(storage, &marker));
            }
        }
        Ok(claims)
    }
}

/// A receipt must name its own row's partition: exactly
/// `sample_set_id=<id>/chrom=<chrom>/prune.in`, or a legacy `append-naive`
/// `prune.in.part-<n>` beside it. Anything else (an absolute path, a URL,
/// `..`, a backslash, an empty segment, another sample set or chromosome)
/// could make the resolver read outside the partition the envelope vouches
/// for.
fn check_receipt(
    envelope: &RunEnvelope,
    sample_set_id: &str,
    chromosome: &str,
    prune_in: &str,
    flag: &str,
) -> Result<(), VariantSourceError> {
    let malformed = |detail| VariantSourceError::malformed(flag, &envelope.path, detail);
    let directory = build_partition_segment(SAMPLE_SET_ID, sample_set_id)
        .and_then(|set| {
            Ok(format!(
                "{set}/{}/",
                build_partition_segment(CHROM, chromosome)?
            ))
        })
        .map_err(|e| {
            malformed(format!(
                "sample set {sample_set_id} chromosome {chromosome} is not a valid partition: {e}"
            ))
        })?;
    let legacy_part = |name: &str| {
        name.strip_prefix(LEGACY_PART_PREFIX)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    match prune_in.strip_prefix(directory.as_str()) {
        Some(PRUNE_IN) => Ok(()),
        Some(name) if legacy_part(name) => Ok(()),
        _ => Err(malformed(format!(
            "run {} records prune.in receipt {prune_in:?} for sample set {sample_set_id} \
             chromosome {chromosome}; a receipt must be {directory}{PRUNE_IN} or \
             {directory}{LEGACY_PART_PREFIX}<n>",
            envelope.run_id
        ))),
    }
}

/// A `chrom=<c>/.claim` marker. Markers are advisory, so an unreadable one
/// still counts as a claim by an unidentified owner at an unknown time.
#[derive(Debug)]
struct Claim {
    owner: String,
    claimed_at: Option<Instant>,
}

impl Claim {
    fn read(storage: &dyn StorageBackend, marker: &str) -> Self {
        #[derive(Deserialize)]
        struct ClaimMarker {
            #[serde(default)]
            owner: String,
            #[serde(default)]
            claimed_at_utc: String,
        }
        let parsed = storage
            .read_file(marker)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<ClaimMarker>(&bytes).ok());
        let owner = parsed
            .as_ref()
            .map(|marker| marker.owner.trim())
            .filter(|owner| !owner.is_empty())
            .unwrap_or(UNIDENTIFIED_OWNER)
            .to_string();
        Self {
            owner,
            claimed_at: parsed.and_then(|marker| rfc3339::parse(&marker.claimed_at_utc)),
        }
    }

    /// The run id of a `run:<id>` owner, which `ld-prune` writes when
    /// `EMPIROAR_RUN_ID` is set. Other owners are host and pid tokens.
    fn run_id(&self) -> Option<&str> {
        self.owner.strip_prefix(RUN_OWNER_PREFIX)
    }

    /// `run:<id>` names a run that recorded the row: the claim is that run's
    /// own, staked before its envelope, which speaks for it.
    fn staked_by_any(&self, records: &[Unreceipted<'_>]) -> bool {
        self.run_id()
            .is_some_and(|id| records.iter().any(|record| record.run_id == id))
    }

    /// Strictly after every record's finish. An unknown time on either side
    /// cannot prove it, unless there is no record to beat.
    fn newer_than_all(&self, records: &[Unreceipted<'_>]) -> bool {
        records.is_empty()
            || self.claimed_at.is_some_and(|claimed| {
                records.iter().all(|record| {
                    record
                        .finished_at
                        .is_some_and(|finished| claimed > finished)
                })
            })
    }
}

/// One envelope row that left a chromosome without a receipt: any row of a
/// failed run, or a completed run's write-time skip.
#[derive(Debug, Clone, Copy)]
struct Unreceipted<'a> {
    run_id: &'a str,
    failed: bool,
    finished_at: Option<Instant>,
    rank: RunRank<'a>,
}

/// Why an unowned chromosome has no list: the newest of its evidence.
///
/// - Evidence is each [`Unreceipted`] row, timed by when its envelope was
///   written (`created_at + duration_seconds`), and the chromosome's
///   `.claim`, timed by its `claimed_at_utc`.
/// - Claims persist after a successful write, and a run stakes its claims
///   before it writes its envelope. A claim whose owner is `run:<id>` of a
///   run with a row here is that run's own and is ignored. A failed run
///   lists no rows, so its claim arrives as its own failed record, unless
///   the claim is newer than that run's write: then it is a retry in progress.
/// - The claim wins only when it is strictly newer than every row; an
///   unknown time on either side cannot prove that, so a row wins. Only a
///   claim on a chromosome no envelope mentions is reported as claimed
///   without that proof.
/// - Among rows, the latest finish wins; a row without a finish time ranks
///   below every row with one, then by `created_at` and `run_id`. A failed
///   row gives [`UnownedCause::FailedRun`]; a completed one gives
///   [`UnownedCause::NoReceipt`] naming every completed run that recorded
///   the chromosome without a receipt.
fn unowned_cause(records: &[Unreceipted<'_>], claim: Option<&Claim>) -> UnownedCause {
    let claim = claim.filter(|claim| !claim.staked_by_any(records));
    if let Some(claim) = claim.filter(|claim| claim.newer_than_all(records)) {
        return UnownedCause::Claimed {
            owner: claim.owner.clone(),
        };
    }
    let newest = records
        .iter()
        .max_by_key(|record| (record.finished_at, record.rank));
    match newest {
        Some(record) if record.failed => UnownedCause::FailedRun {
            run_id: record.run_id.to_string(),
        },
        _ => UnownedCause::NoReceipt {
            run_ids: records
                .iter()
                .filter(|record| !record.failed)
                .map(|record| record.run_id.to_string())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        },
    }
}

/// The fields of one `ld_prune_run__<run_id>.jsonl` envelope ownership needs.
#[derive(Debug)]
struct RunEnvelope {
    path: String,
    run_id: String,
    created_at: Option<Instant>,
    /// When the envelope was written: `created_at` plus `duration_seconds`.
    /// Unknown when either is missing; never guessed as `created_at`.
    finished_at: Option<Instant>,
    failed: bool,
    target_chromosomes: Vec<String>,
    sample_sets: Vec<RecordedSet>,
}

/// One envelope sample set, its id and every row's chromosome already
/// checked as partition values.
#[derive(Debug)]
struct RecordedSet {
    sample_set_id: String,
    /// `sample_set_id=<id>`.
    segment: String,
    rows: Vec<(String, PruneReceipt)>,
}

impl RunEnvelope {
    fn read(
        storage: &dyn StorageBackend,
        path: &str,
        file_name: &str,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let bytes = storage
            .read_file(path)
            .map_err(VariantSourceError::storage(flag, path))?;
        let malformed = |detail| VariantSourceError::malformed(flag, path, detail);
        let text = std::str::from_utf8(&bytes).map_err(|e| malformed(e.to_string()))?;
        let mut lines = text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty());
        let (_, line) = lines
            .next()
            .ok_or_else(|| malformed("the file is empty".to_string()))?;
        if let Some((at, _)) = lines.next() {
            return Err(malformed(format!(
                "line {} holds a second record; a run writes exactly one",
                at + 1
            )));
        }
        let raw: RawEnvelope = serde_json::from_str(line).map_err(|e| malformed(e.to_string()))?;
        let failed = match raw.status.as_str() {
            "failed" => true,
            "ok" | "completed_with_failures" => false,
            other => return Err(malformed(format!("unknown status {other:?}"))),
        };
        let created_at = rfc3339::parse(&raw.created_at);
        if created_at.is_none() && !failed {
            return Err(malformed(format!(
                "created_at {:?} is not an RFC 3339 timestamp",
                raw.created_at
            )));
        }
        let run_id = if raw.run_id.is_empty() {
            file_name
                .trim_start_matches(ENVELOPE_PREFIX)
                .trim_end_matches(ENVELOPE_SUFFIX)
                .to_string()
        } else {
            raw.run_id
        };
        let finished_at = match raw.duration_seconds {
            None => None,
            Some(seconds) => {
                // Checked even without a start, so a negative duration on a
                // failed envelope is still caught.
                let finished = rfc3339::add_seconds(created_at.unwrap_or_default(), seconds)
                    .ok_or_else(|| {
                        malformed(format!(
                            "duration_seconds {seconds} is not a non-negative number of seconds \
                             that can follow created_at"
                        ))
                    })?;
                created_at.map(|_| finished)
            }
        };
        let analysis = raw.analysis_specific.unwrap_or_default();
        Ok(Self {
            path: path.to_string(),
            run_id,
            created_at,
            finished_at,
            failed,
            target_chromosomes: analysis
                .parameters
                .and_then(|p| p.target_chromosomes)
                .unwrap_or_default(),
            sample_sets: analysis
                .sample_sets
                .unwrap_or_default()
                .into_iter()
                .map(|set| RecordedSet::checked(set, &malformed))
                .collect::<Result<_, _>>()?,
        })
    }

    fn rank(&self) -> RunRank<'_> {
        (self.created_at, &self.run_id)
    }
}

/// `Option` fields absorb both a missing key and an explicit `null`, which a
/// failed run's envelope may carry.
#[derive(Deserialize)]
struct RawEnvelope {
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    created_at: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    duration_seconds: Option<f64>,
    #[serde(default)]
    analysis_specific: Option<RawAnalysis>,
}

#[derive(Default, Deserialize)]
struct RawAnalysis {
    #[serde(default)]
    parameters: Option<RawParameters>,
    #[serde(default)]
    sample_sets: Option<Vec<RawSampleSet>>,
}

#[derive(Deserialize)]
struct RawParameters {
    #[serde(default)]
    target_chromosomes: Option<Vec<String>>,
}

impl RecordedSet {
    /// Every id and chromosome becomes a path segment, so one that is not a
    /// valid partition value (`..`, a `/`) would let the resolver list and
    /// probe outside the root.
    fn checked(
        raw: RawSampleSet,
        malformed: &impl Fn(String) -> VariantSourceError,
    ) -> Result<Self, VariantSourceError> {
        let segment = build_partition_segment(SAMPLE_SET_ID, &raw.sample_set_id).map_err(|e| {
            malformed(format!(
                "sample_set_id {:?} is not a valid partition value: {e}",
                raw.sample_set_id
            ))
        })?;
        let rows = raw.per_chromosome.unwrap_or_default();
        for (chromosome, _) in &rows {
            build_partition_segment(CHROM, chromosome).map_err(|e| {
                malformed(format!(
                    "sample set {} records chromosome {chromosome:?}, which is not a valid \
                     partition value: {e}",
                    raw.sample_set_id
                ))
            })?;
        }
        Ok(Self {
            sample_set_id: raw.sample_set_id,
            segment,
            rows,
        })
    }
}

#[derive(Deserialize)]
struct RawSampleSet {
    sample_set_id: String,
    #[serde(default)]
    per_chromosome: Option<Vec<(String, PruneReceipt)>>,
}

#[cfg(test)]
mod tests;
