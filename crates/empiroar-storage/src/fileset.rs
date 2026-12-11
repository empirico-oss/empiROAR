//! Publishing several files as one dataset, on a store that has no
//! multi-object transaction.
//!
//! # The problem
//!
//! Some formats are a *set* of files rather than one. A PLINK 2 fileset is
//! `.pgen` + `.pvar` + `.psam`, and two of the three are useless without the
//! third: a `.pgen` is an untyped block of two-bit codes until a `.pvar` says
//! which variant each record is and a `.psam` says which sample each column is.
//!
//! A local filesystem offers no way to make three files appear at once, and
//! neither S3 nor GCS offers a multi-object commit. Writing them in an arbitrary
//! order therefore leaves a window in which a concurrent reader sees a fileset
//! that exists and is wrong.
//!
//! # What this does instead, and what it does not claim
//!
//! **It does not claim atomicity.** What it provides is a *commit member*: one
//! file, named by the caller, that is published strictly last. Every other
//! member is durable before it appears. A reader whose existence check is "is
//! there a `.pgen`" therefore never observes a set that is missing a companion,
//! which is the failure that matters — the reverse (companions present, no
//! `.pgen` yet) looks like a run still in progress, which it is.
//!
//! Three further rules close the remaining gaps:
//!
//! - **A pre-existing target is refused by [`FilesetPublisher::begin`].**
//!   Overwriting members one at a time would briefly mix the old `.pvar` with
//!   the new `.pgen`, and the result decodes without error into wrong
//!   genotypes. [`FilesetPublisher::begin_replacing`] is the explicit
//!   alternative: at publication it deletes the old commit member before any
//!   companion lands, so a reader sees "in progress" rather than a mixed set,
//!   and the new commit member still lands last. A failure after that deletion
//!   loses the old fileset; that is the price of replacing in place.
//! - **Concurrent publications are refused.** A create-only claim object elects
//!   one writer, so two runs targeting the same prefix cannot interleave their
//!   members. Losing the race is an error naming the claim.
//! - **A failed publication cleans up after itself**, removing only the objects
//!   this run created.
//!
//! # Staging
//!
//! Members are written to local files first and published afterwards, because
//! neither the size nor, for some formats, the header of a member is known until
//! the last record is written. Where that staging lives depends on the
//! destination: beside the target when it is local, so publication is a rename
//! within one directory, and in a temporary directory when it is remote, where
//! publication is a bounded-memory upload.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use log::{debug, warn};

use crate::{is_remote, StorageBackend};

/// Suffix of the object that elects one writer for a fileset.
const CLAIM_SUFFIX: &str = ".publishing";

/// Suffix of a locally staged member awaiting publication.
const STAGED_SUFFIX: &str = ".partial";

struct Member {
    uri: String,
    staged: PathBuf,
}

/// What a publication does about a target fileset that is already there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnExisting {
    Refuse,
    Replace,
}

/// Publishes a group of files as one fileset, commit member last.
///
/// Obtain a staging path per member with [`staged`], write the bytes there, then
/// call [`publish`]. Dropping without publishing discards the staged files and
/// releases the claim.
///
/// [`staged`]: FilesetPublisher::staged
/// [`publish`]: FilesetPublisher::publish
pub struct FilesetPublisher {
    storage: Arc<dyn StorageBackend>,
    /// Companions in publication order, with the commit member last.
    members: Vec<Member>,
    claim_uri: String,
    remote: bool,
    on_existing: OnExisting,
    /// Kept alive so the staging directory outlives the files inside it.
    _staging_dir: Option<tempfile::TempDir>,
    published: bool,
}

impl std::fmt::Debug for FilesetPublisher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilesetPublisher")
            .field(
                "members",
                &self.members.iter().map(|m| &m.uri).collect::<Vec<_>>(),
            )
            .field("claim", &self.claim_uri)
            .field("published", &self.published)
            .finish_non_exhaustive()
    }
}

impl FilesetPublisher {
    /// Claim `commit` and its `companions`, and choose a staging location.
    ///
    /// `commit` is published last and is what a reader should test for. Every
    /// URI must be local, or every one remote: a fileset split across a local
    /// path and an object store has no publication order that means anything.
    pub fn begin(
        companions: &[&str],
        commit: &str,
        storage: Arc<dyn StorageBackend>,
    ) -> io::Result<Self> {
        Self::open(companions, commit, storage, OnExisting::Refuse)
    }

    /// [`begin`](Self::begin), but an existing fileset at these URIs is
    /// replaced rather than refused.
    ///
    /// [`publish`](Self::publish) deletes the old commit member, then
    /// publishes the companions over the old ones and the new commit member
    /// last. The claim still refuses a concurrent publication.
    pub fn begin_replacing(
        companions: &[&str],
        commit: &str,
        storage: Arc<dyn StorageBackend>,
    ) -> io::Result<Self> {
        Self::open(companions, commit, storage, OnExisting::Replace)
    }

    fn open(
        companions: &[&str],
        commit: &str,
        storage: Arc<dyn StorageBackend>,
        on_existing: OnExisting,
    ) -> io::Result<Self> {
        let remote = is_remote(commit);
        if let Some(odd) = companions.iter().find(|uri| is_remote(uri) != remote) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a fileset cannot span local and remote storage: '{commit}' and '{odd}' are \
                     not on the same one"
                ),
            ));
        }

        let uris: Vec<&str> = companions.iter().copied().chain([commit]).collect();
        if on_existing == OnExisting::Refuse {
            refuse_existing_members(&uris, storage.as_ref())?;
        }

        let claim_uri = format!("{commit}{CLAIM_SUFFIX}");
        claim(&claim_uri, storage.as_ref())?;

        // From here on the claim is held, so every early return must release it.
        let staged = Self::open_staging(&uris, remote);
        let (staging_dir, members) = match staged {
            Ok(parts) => parts,
            Err(e) => {
                release(&claim_uri, storage.as_ref());
                return Err(e);
            }
        };

        Ok(Self {
            storage,
            members,
            claim_uri,
            remote,
            on_existing,
            _staging_dir: staging_dir,
            published: false,
        })
    }

    /// Choose where each member is written before publication.
    fn open_staging(
        uris: &[&str],
        remote: bool,
    ) -> io::Result<(Option<tempfile::TempDir>, Vec<Member>)> {
        if remote {
            let dir = tempfile::TempDir::new()?;
            let members = uris
                .iter()
                .enumerate()
                .map(|(index, uri)| Member {
                    uri: (*uri).to_string(),
                    // Indexed rather than named after the URI: two members of
                    // one fileset differ only by extension, and a basename
                    // collision here would have one silently overwrite another.
                    staged: dir.path().join(format!("member-{index}")),
                })
                .collect();
            return Ok((Some(dir), members));
        }

        let mut members = Vec::with_capacity(uris.len());
        for uri in uris {
            let target = Path::new(uri);
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            // Beside the target, so publication is a rename inside one
            // directory rather than a copy across filesystems.
            let name = target
                .file_name()
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("'{uri}' does not name a file"),
                    )
                })?
                .to_string_lossy()
                .into_owned();
            let staged = match target.parent() {
                Some(parent) => parent.join(format!(".{name}{STAGED_SUFFIX}")),
                None => PathBuf::from(format!(".{name}{STAGED_SUFFIX}")),
            };
            members.push(Member {
                uri: (*uri).to_string(),
                staged,
            });
        }
        Ok((None, members))
    }

    /// Where to write the bytes for `uri` before publication.
    pub fn staged(&self, uri: &str) -> io::Result<&Path> {
        self.members
            .iter()
            .find(|member| member.uri == uri)
            .map(|member| member.staged.as_path())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("'{uri}' is not a member of this fileset"),
                )
            })
    }

    /// Publish companions, then the commit member, then release the claim.
    ///
    /// Every member must already have been written to its staging path; a
    /// missing one is refused before anything is published, because a fileset
    /// short a member is exactly what this type exists to prevent.
    pub fn publish(mut self) -> io::Result<()> {
        for member in &self.members {
            if !member.staged.exists() {
                let uri = member.uri.clone();
                self.unwind(&[]);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "fileset member '{uri}' was never written, so the set is incomplete and \
                         will not be published"
                    ),
                ));
            }
        }

        if self.on_existing == OnExisting::Replace {
            if let Err(message) = self.retire_commit_member() {
                self.unwind(&[]);
                return Err(io::Error::other(message));
            }
        }

        let mut published: Vec<String> = Vec::with_capacity(self.members.len());
        let mut failure: Option<String> = None;
        for member in &self.members {
            match publish_one(member, self.remote, self.storage.as_ref()) {
                Ok(()) => published.push(member.uri.clone()),
                Err(e) => {
                    failure = Some(format!(
                        "failed to publish fileset member '{}': {e}",
                        member.uri
                    ));
                    break;
                }
            }
        }
        if let Some(message) = failure {
            self.unwind(&published);
            return Err(io::Error::other(message));
        }

        self.published = true;
        release(&self.claim_uri, self.storage.as_ref());
        debug!(
            "published fileset: {} member(s), commit member '{}'",
            self.members.len(),
            self.members.last().map(|m| m.uri.as_str()).unwrap_or("")
        );
        Ok(())
    }

    /// Delete the previous generation's commit member, so that from here until
    /// the new one lands a reader sees a publication in progress.
    fn retire_commit_member(&self) -> Result<(), String> {
        let Some(commit) = self.members.last() else {
            return Ok(());
        };
        match self.storage.remove_file(&commit.uri) {
            Ok(()) => Ok(()),
            Err(e) if crate::error_is_not_found(e.as_ref()) => Ok(()),
            Err(e) => Err(format!(
                "could not remove the existing '{}' before replacing the fileset: {e}",
                commit.uri
            )),
        }
    }

    /// Remove what this run created and release the claim.
    ///
    /// Only `already_published` is removed from the destination: an object this
    /// run did not write is not this run's to delete.
    fn unwind(&mut self, already_published: &[String]) {
        for uri in already_published {
            if let Err(e) = self.storage.remove_file(uri) {
                warn!("could not remove partially published fileset member '{uri}': {e}");
            }
        }
        for member in &self.members {
            let _ = fs::remove_file(&member.staged);
        }
        release(&self.claim_uri, self.storage.as_ref());
        self.published = true;
    }
}

impl Drop for FilesetPublisher {
    /// Discard staging and release the claim when the caller never published.
    ///
    /// Best-effort by design: the publication already failed or was abandoned,
    /// and a destructor that could fail would have nowhere to report it. The
    /// consequence of a missed cleanup is a stale claim, which the next run
    /// reports by name rather than working around.
    fn drop(&mut self) {
        if self.published {
            return;
        }
        for member in &self.members {
            let _ = fs::remove_file(&member.staged);
        }
        release(&self.claim_uri, self.storage.as_ref());
    }
}

/// Move one staged member to its destination.
fn publish_one(
    member: &Member,
    remote: bool,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if remote {
        return storage.copy_file_from_local(&member.staged, &member.uri);
    }
    // A rename within one directory, so the member appears whole or not at all
    // and the bytes are never copied a second time.
    fs::rename(&member.staged, &member.uri)?;
    Ok(())
}

/// Refuse a target set that is already there, whole or in part.
fn refuse_existing_members(uris: &[&str], storage: &dyn StorageBackend) -> io::Result<()> {
    let mut present = Vec::new();
    for uri in uris {
        match storage.file_exists(uri) {
            Ok(true) => present.push((*uri).to_string()),
            Ok(false) => {}
            Err(e) => {
                return Err(io::Error::other(format!(
                    "could not check whether '{uri}' already exists: {e}"
                )))
            }
        }
    }
    if present.is_empty() {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        ExistingMembers { present },
    ))
}

/// The members of a target fileset that [`FilesetPublisher::begin`] found
/// already present. The source of its [`io::ErrorKind::AlreadyExists`] error,
/// so a caller can tell this refusal from a held claim and word its own remedy.
#[derive(Debug)]
pub struct ExistingMembers {
    present: Vec<String>,
}

impl ExistingMembers {
    pub fn present(&self) -> &[String] {
        &self.present
    }
}

impl std::fmt::Display for ExistingMembers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "refusing to publish over an existing fileset: {} already exist(s). Replacing one \
             member at a time would leave the set briefly mixing two generations, which decodes \
             without error into wrong data. Remove the existing files, or write to a new prefix",
            self.present.join(", ")
        )
    }
}

impl std::error::Error for ExistingMembers {}

/// Elect one writer for this fileset.
fn claim(claim_uri: &str, storage: &dyn StorageBackend) -> io::Result<()> {
    let body = format!(
        "empiroar fileset publication in progress\npid: {}\n",
        std::process::id()
    );
    match storage.write_file_conditional(claim_uri, body.into_bytes(), None) {
        Ok(_) => Ok(()),
        Err(crate::ConditionalWriteError::AlreadyExists) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "another run is publishing this fileset ('{claim_uri}' exists). Two runs writing \
                 one fileset can interleave their members, so this one stops. If no other run is \
                 active, that object is stale and can be deleted"
            ),
        )),
        Err(e) => Err(io::Error::other(format!(
            "could not claim '{claim_uri}': {e}"
        ))),
    }
}

fn release(claim_uri: &str, storage: &dyn StorageBackend) {
    if let Err(e) = storage.remove_file(claim_uri) {
        warn!("could not remove the fileset claim '{claim_uri}': {e}");
    }
}
