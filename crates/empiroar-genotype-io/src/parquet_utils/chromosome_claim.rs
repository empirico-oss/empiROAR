//! Chromosome claim markers for concurrent partition writers.

use empiroar_storage::{ConditionalWriteError, StorageBackend};

/// Stake a create-only `.claim` marker for `chrom` before its part files are
/// written, so a second concurrent writer targeting the **same** chromosome
/// fails loud instead of colliding on `part-*.parquet` indices.
///
/// The guard lives at *claim* time, not *commit* time, on purpose: two processes
/// writing the same chromosome both compute the same next part index and would
/// emit colliding `part-N.parquet` files, and a CAS on `metadata.json` alone
/// cannot undo an already-written part file. Creating this marker first catches
/// the collision before either process writes any data.
///
/// Shared by `convert` and `variant_filter`: under
/// `AppendSkipExisting`, each writer must own a disjoint set of chromosomes.
/// Only `AppendSkipExisting` claims — `ErrorIfExists` relies on pre-existing-file
/// errors and `Overwrite` is single-writer.
/// The marker lives at `chrom=<x>/.claim` and is written with
/// [`StorageBackend::write_file_conditional`] using `expected == None`
/// (atomic create). It is a dotfile, so the `.parquet`-only next-index scans
/// ignore it, and it is **not** deleted on success.
///
/// Because it persists, the marker records *who* staked it (see [`ClaimOwner`]).
/// A claim already held by the same owner is treated as re-entrant and succeeds,
/// so a bulk run that dies partway through can be resumed without an operator
/// hand-deleting markers; a claim held by a *different* owner is still the hard
/// error it has always been. A marker that cannot be attributed — an unreadable
/// or legacy plain-text payload — is treated as foreign, which fails safe.
///
/// Returns a clear operator-facing error naming the chromosome and the current
/// holder when the claim is held by someone else.
pub fn claim_chromosome(
    base_path: &str,
    chrom: &str,
    owner: &ClaimOwner,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let chrom_segment =
        empiroar_storage::partition_encoding::build_partition_segment("chrom", chrom)?;
    let chrom_dir = storage.join_path(base_path, &chrom_segment);
    let marker_path = storage.join_path(&chrom_dir, ".claim");
    let payload = ClaimMarker {
        chrom: chrom.to_string(),
        owner: owner.token().to_string(),
        claimed_at_utc: chrono::Utc::now().to_rfc3339(),
    }
    .serialize()?;

    match storage.write_file_conditional(&marker_path, payload, None) {
        Ok(_) => Ok(()),
        Err(ConditionalWriteError::AlreadyExists) => {
            let holder = claim_holder(&marker_path, storage);
            if holder.as_deref() == Some(owner.token()) {
                log::info!(
                    "Re-entering own claim on chromosome {chrom} (owner {}); resuming",
                    owner.token()
                );
                return Ok(());
            }
            Err(foreign_claim_message(chrom, &marker_path, holder.as_deref()).into())
        }
        Err(ConditionalWriteError::PreconditionFailed) => Err(format!(
            "unexpected precondition failure claiming chromosome {chrom} at {marker_path}"
        )
        .into()),
        Err(ConditionalWriteError::Storage(err)) => Err(err),
    }
}

/// The refusal for a chromosome whose claim is held by someone other than the
/// caller. Shared by [`claim_chromosome`], which meets the claim while staking
/// its own, and the append planner, which meets it before any write so a
/// refusal leaves the output as it was. `holder` is `None` for a marker that
/// cannot be attributed.
pub(super) fn foreign_claim_message(
    chrom: &str,
    marker_path: &str,
    holder: Option<&str>,
) -> String {
    format!(
        "chromosome {chrom} already being written by another process \
         (claim marker {marker_path} held by {}); each concurrent writer must own a \
         disjoint chromosome subset. To resume an interrupted run of your own, \
         re-run with the same {CLAIM_OWNER_ENV} value",
        holder.unwrap_or("an unidentified owner")
    )
}

/// Owner recorded in the marker at `marker_path`, or `None` when it cannot be
/// read or attributed.
pub(super) fn claim_holder(marker_path: &str, storage: &dyn StorageBackend) -> Option<String> {
    ClaimMarker::read_owner(marker_path, storage)
}

/// Environment variable that names the logical run owning a set of chromosome
/// claims.
pub const CLAIM_OWNER_ENV: &str = "EMPIROAR_RUN_ID";

/// Identity of the writer staking chromosome claims, recorded in each `.claim`
/// marker so [`claim_chromosome`] can tell "my own interrupted run" from
/// "somebody else is writing this right now".
///
/// The two cases genuinely conflict: distinguishing concurrent processes
/// requires a token that differs per process, while resuming a failed run
/// requires one that does *not*. Only the orchestrator knows which it means, so
/// the token comes from [`CLAIM_OWNER_ENV`] when set. Without it the default is
/// host + pid, which preserves the historical behaviour exactly — a re-run gets
/// a new pid and is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimOwner {
    token: String,
}

impl ClaimOwner {
    /// Read the owner from [`CLAIM_OWNER_ENV`], falling back to host + pid.
    pub fn from_env() -> Self {
        match std::env::var(CLAIM_OWNER_ENV) {
            Ok(run_id) if !run_id.trim().is_empty() => Self {
                token: format!("run:{}", run_id.trim()),
            },
            _ => Self {
                token: format!("host:{}/pid:{}", hostname_or_unknown(), std::process::id()),
            },
        }
    }

    /// Build an explicit owner token, for callers that carry their own run
    /// identity (and for tests).
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into(),
        }
    }

    pub fn token(&self) -> &str {
        &self.token
    }
}

impl Default for ClaimOwner {
    fn default() -> Self {
        Self::from_env()
    }
}

pub(super) fn hostname_or_unknown() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .unwrap_or_else(|| "unknown-host".to_string())
}

/// On-disk contents of a `chrom=<x>/.claim` marker.
///
/// JSON rather than a prose line, so the owner can be read
/// back and compared instead of only being human-readable.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct ClaimMarker {
    chrom: String,
    owner: String,
    claimed_at_utc: String,
}

impl ClaimMarker {
    fn serialize(&self) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    /// Owner recorded in an existing marker, or `None` when it cannot be read or
    /// parsed. A legacy prose marker parses as `None` and is therefore treated as
    /// foreign, which is the fail-safe direction.
    fn read_owner(marker_path: &str, storage: &dyn StorageBackend) -> Option<String> {
        let bytes = storage.read_file(marker_path).ok()?;
        serde_json::from_slice::<ClaimMarker>(&bytes)
            .ok()
            .map(|marker| marker.owner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_owner_token_identity() {
        assert_eq!(ClaimOwner::new("run:x"), ClaimOwner::new("run:x"));
        assert_ne!(ClaimOwner::new("run:x"), ClaimOwner::new("run:y"));

        let fallback = ClaimOwner::new(format!(
            "host:{}/pid:{}",
            hostname_or_unknown(),
            std::process::id()
        ));
        assert!(
            fallback.token().starts_with("host:"),
            "the default token must be host/pid scoped, got {}",
            fallback.token()
        );
        assert_ne!(fallback, ClaimOwner::new("run:x"));
    }
}
