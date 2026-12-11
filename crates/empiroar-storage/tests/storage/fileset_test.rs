//! `FilesetPublisher`: commit-last ordering, refusals, and cleanup.
//!
//! The property under test is not "the bytes arrive" — that is `write_file`'s
//! job — but *when* each member becomes visible relative to the others, and
//! what happens when a publication is interrupted. A `.pgen` visible before its
//! `.pvar` is a fileset that decodes into wrong genotypes rather than failing.

use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use empiroar_storage::fileset::{ExistingMembers, FilesetPublisher};
use empiroar_storage::{
    ConditionalWriteError, InMemoryStorageBackend, LocalStorageBackend, ObjectVersion,
    StorageBackend, VersionedRead,
};
use tempfile::TempDir;

const PVAR: &str = "gs://bucket/cohort/x.pvar";
const PSAM: &str = "gs://bucket/cohort/x.psam";
const PGEN: &str = "gs://bucket/cohort/x.pgen";

/// Records the order in which objects were published, and can be told to fail
/// one of them, so the ordering guarantee and the unwind are both observable.
#[derive(Debug)]
struct OrderingBackend {
    inner: InMemoryStorageBackend,
    order: Mutex<Vec<String>>,
    removed: Mutex<Vec<String>>,
    /// Writes and removals interleaved, as `write <uri>` and `remove <uri>`.
    events: Mutex<Vec<String>>,
    /// Existence checks of any kind.
    checks: AtomicUsize,
    fail_on: Option<String>,
}

impl OrderingBackend {
    fn new() -> Self {
        Self {
            inner: InMemoryStorageBackend::new(),
            order: Mutex::new(Vec::new()),
            removed: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
            checks: AtomicUsize::new(0),
            fail_on: None,
        }
    }

    fn holding(members: &[(&str, &[u8])]) -> Self {
        let backend = Self::new();
        for (uri, bytes) in members {
            backend.inner.write_file(uri, bytes.to_vec()).unwrap();
        }
        backend
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn failing_on(uri: &str) -> Self {
        Self {
            fail_on: Some(uri.to_string()),
            ..Self::new()
        }
    }

    fn publication_order(&self) -> Vec<String> {
        self.order.lock().unwrap().clone()
    }

    fn removed(&self) -> Vec<String> {
        self.removed.lock().unwrap().clone()
    }
}

impl StorageBackend for OrderingBackend {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.checks.fetch_add(1, Ordering::SeqCst);
        self.inner.exists(path)
    }
    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.is_directory(path)
    }
    fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.fail_on.as_deref() == Some(path) {
            return Err("injected removal failure".into());
        }
        self.removed.lock().unwrap().push(path.to_string());
        self.events.lock().unwrap().push(format!("remove {path}"));
        self.inner.remove_file(path)
    }
    fn supports_exact_file_removal(&self) -> bool {
        true
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.fail_on.as_deref() == Some(path) {
            return Err("injected upload failure".into());
        }
        self.order.lock().unwrap().push(path.to_string());
        self.events.lock().unwrap().push(format!("write {path}"));
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file(path)
    }
    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.copy_file_to_local(source_path, destination_path)
    }
    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.checks.fetch_add(1, Ordering::SeqCst);
        self.inner.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file_with_version(path)
    }
    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        self.inner.write_file_conditional(path, data, expected)
    }
}

fn write_members(publisher: &FilesetPublisher, members: &[(&str, &[u8])]) {
    for (uri, bytes) in members {
        std::fs::write(publisher.staged(uri).unwrap(), bytes).unwrap();
    }
}

#[test]
fn the_commit_member_is_published_after_every_companion() {
    let storage = Arc::new(OrderingBackend::new());

    let publisher = FilesetPublisher::begin(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    write_members(
        &publisher,
        &[(PVAR, b"pvar"), (PSAM, b"psam"), (PGEN, b"pgen")],
    );
    publisher.publish().unwrap();

    let order = storage.publication_order();
    let commit = order
        .iter()
        .position(|uri| uri == PGEN)
        .expect("the commit member must have been published");
    assert_eq!(
        commit,
        order.len() - 1,
        "the .pgen must land last so a reader that finds one finds a whole fileset; order was \
         {order:?}"
    );
    assert_eq!(storage.read_file(PVAR).unwrap(), b"pvar");
    assert_eq!(storage.read_file(PSAM).unwrap(), b"psam");
    assert_eq!(storage.read_file(PGEN).unwrap(), b"pgen");
}

#[test]
fn the_claim_is_released_after_a_successful_publication() {
    let storage = Arc::new(InMemoryStorageBackend::new());

    let publisher =
        FilesetPublisher::begin(&[PVAR], PGEN, storage.clone() as Arc<dyn StorageBackend>).unwrap();
    write_members(&publisher, &[(PVAR, b"pvar"), (PGEN, b"pgen")]);
    publisher.publish().unwrap();

    assert!(
        !storage.file_exists(&format!("{PGEN}.publishing")).unwrap(),
        "a released claim must not block the next run"
    );
}

#[test]
fn a_second_publisher_is_refused_while_the_first_holds_the_claim() {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());

    let first = FilesetPublisher::begin(&[PVAR], PGEN, storage.clone()).unwrap();

    let error = FilesetPublisher::begin(&[PVAR], PGEN, storage.clone())
        .expect_err("two runs must not publish one fileset concurrently");
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert!(
        error.to_string().contains(".publishing"),
        "the refusal must name the claim so a stale one can be cleared: {error}"
    );

    drop(first);
    FilesetPublisher::begin(&[PVAR], PGEN, storage)
        .expect("dropping the first publisher must release the claim");
}

#[test]
fn an_existing_target_is_refused_rather_than_partly_overwritten() {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    storage
        .write_file(PVAR, b"an older generation".to_vec())
        .unwrap();

    let error = FilesetPublisher::begin(&[PVAR, PSAM], PGEN, storage.clone())
        .expect_err("an existing member must stop the publication");

    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert!(
        error.to_string().contains(PVAR),
        "the refusal must name what is in the way: {error}"
    );
    assert_eq!(
        storage.read_file(PVAR).unwrap(),
        b"an older generation",
        "the existing member must be untouched"
    );
    assert!(
        !storage.file_exists(&format!("{PGEN}.publishing")).unwrap(),
        "a refused publication must not leave a claim behind"
    );
}

fn existing_members(error: &std::io::Error) -> Option<Vec<String>> {
    error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<ExistingMembers>())
        .map(|members| members.present().to_vec())
}

/// A caller words its own remedy from the members, and must not mistake a
/// held claim, also `AlreadyExists`, for an existing fileset.
#[test]
fn an_existing_fileset_refusal_carries_its_members_and_a_held_claim_does_not() {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    storage.write_file(PSAM, b"old".to_vec()).unwrap();
    storage.write_file(PGEN, b"old".to_vec()).unwrap();

    let refused = FilesetPublisher::begin(&[PVAR, PSAM], PGEN, storage.clone()).unwrap_err();
    assert_eq!(
        existing_members(&refused),
        Some(vec![PSAM.to_string(), PGEN.to_string()])
    );

    let fresh = "gs://bucket/cohort/y";
    let _first = FilesetPublisher::begin(&[], &format!("{fresh}.pgen"), storage.clone()).unwrap();
    let contended = FilesetPublisher::begin(&[], &format!("{fresh}.pgen"), storage).unwrap_err();
    assert_eq!(contended.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(existing_members(&contended), None);
}

/// `begin` checks each member once, so a three-member fileset costs three
/// existence checks.
#[test]
fn a_fresh_fileset_costs_one_existence_check_per_member() {
    let storage = Arc::new(OrderingBackend::new());

    FilesetPublisher::begin(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();

    assert_eq!(storage.checks.load(Ordering::SeqCst), 3);
}

const OLD_FILESET: [(&str, &[u8]); 3] = [
    (PVAR, b"old pvar"),
    (PSAM, b"old psam"),
    (PGEN, b"old pgen"),
];
const NEW_FILESET: [(&str, &[u8]); 3] = [(PVAR, b"pvar"), (PSAM, b"psam"), (PGEN, b"pgen")];

/// The old `.pgen` goes before any new companion lands, so a reader never
/// pairs the old `.pgen` with a new `.pvar`; the new `.pgen` lands last.
#[test]
fn a_replacing_publication_retires_the_old_commit_member_first_and_publishes_it_last() {
    let storage = Arc::new(OrderingBackend::holding(&OLD_FILESET));

    let publisher = FilesetPublisher::begin_replacing(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .expect("an existing fileset is replaced, not refused");
    write_members(&publisher, &NEW_FILESET);
    publisher.publish().unwrap();

    let events: Vec<String> = storage
        .events()
        .into_iter()
        .filter(|event| !event.ends_with(".publishing"))
        .collect();
    assert_eq!(
        events,
        [
            format!("remove {PGEN}"),
            format!("write {PVAR}"),
            format!("write {PSAM}"),
            format!("write {PGEN}"),
        ]
    );
    for (uri, bytes) in NEW_FILESET {
        assert_eq!(storage.read_file(uri).unwrap(), bytes);
    }
    assert!(!storage.file_exists(&format!("{PGEN}.publishing")).unwrap());
}

#[test]
fn a_replacing_publication_onto_a_fresh_prefix_publishes_normally() {
    let storage = Arc::new(OrderingBackend::new());

    let publisher = FilesetPublisher::begin_replacing(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    write_members(&publisher, &NEW_FILESET);
    publisher.publish().unwrap();

    assert_eq!(storage.publication_order(), [PVAR, PSAM, PGEN]);
}

#[test]
fn a_replacing_publication_is_still_refused_while_another_holds_the_claim() {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    let _first = FilesetPublisher::begin(&[PVAR], PGEN, storage.clone()).unwrap();

    let error = FilesetPublisher::begin_replacing(&[PVAR], PGEN, storage)
        .expect_err("replacing does not license two concurrent writers");
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
}

/// When the old `.pgen` cannot be retired nothing is published, so the old
/// fileset stays whole.
#[test]
fn a_replacing_publication_that_cannot_retire_the_old_commit_member_publishes_nothing() {
    let storage = Arc::new(OrderingBackend {
        fail_on: Some(PGEN.to_string()),
        ..OrderingBackend::holding(&OLD_FILESET)
    });

    let publisher = FilesetPublisher::begin_replacing(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    write_members(&publisher, &NEW_FILESET);
    let error = publisher
        .publish()
        .expect_err("the removal failure must surface");

    assert!(error.to_string().contains(PGEN), "{error}");
    assert!(storage.publication_order().is_empty());
    for (uri, bytes) in OLD_FILESET {
        assert_eq!(storage.read_file(uri).unwrap(), bytes);
    }
    assert!(!storage.file_exists(&format!("{PGEN}.publishing")).unwrap());
}

#[test]
fn a_local_replacing_publication_renames_over_the_old_members() {
    let dir = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let pvar = dir.path().join("x.pvar").to_string_lossy().into_owned();
    let pgen = dir.path().join("x.pgen").to_string_lossy().into_owned();
    std::fs::write(&pvar, b"old pvar").unwrap();
    std::fs::write(&pgen, b"old pgen").unwrap();

    let publisher = FilesetPublisher::begin_replacing(&[&pvar], &pgen, storage).unwrap();
    write_members(&publisher, &[(&pvar, b"pvar"), (&pgen, b"pgen")]);
    publisher.publish().unwrap();

    assert_eq!(std::fs::read(&pvar).unwrap(), b"pvar");
    assert_eq!(std::fs::read(&pgen).unwrap(), b"pgen");
    let mut remaining: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    remaining.sort();
    assert_eq!(remaining, ["x.pgen", "x.pvar"], "no staging copy survives");
}

#[test]
fn a_failure_midway_removes_what_this_run_published() {
    let storage = Arc::new(OrderingBackend::failing_on(PGEN));

    let publisher = FilesetPublisher::begin(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    write_members(
        &publisher,
        &[(PVAR, b"pvar"), (PSAM, b"psam"), (PGEN, b"pgen")],
    );

    let error = publisher
        .publish()
        .expect_err("the injected failure must surface");
    assert!(
        error.to_string().contains(PGEN),
        "the error must name the member that failed: {error}"
    );

    // The companions this run wrote are withdrawn, so no reader is left with a
    // fileset that is missing its commit member forever.
    for uri in [PVAR, PSAM] {
        assert!(
            !storage.file_exists(uri).unwrap(),
            "{uri} was published by this run and must be withdrawn"
        );
    }
    assert!(
        storage
            .removed()
            .iter()
            .any(|uri| uri.ends_with(".publishing")),
        "the claim must be released on the failure path too"
    );
}

#[test]
fn a_member_that_was_never_written_stops_the_publication_before_anything_lands() {
    let storage = Arc::new(OrderingBackend::new());

    let publisher = FilesetPublisher::begin(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    // .psam is deliberately skipped.
    write_members(&publisher, &[(PVAR, b"pvar"), (PGEN, b"pgen")]);

    let error = publisher
        .publish()
        .expect_err("an unwritten member must be refused");
    assert!(
        error.to_string().contains(PSAM),
        "the error must name the missing member: {error}"
    );
    assert!(
        storage.publication_order().is_empty(),
        "nothing may be published when the set is known to be short a member"
    );
}

#[test]
fn a_local_fileset_publishes_by_rename_within_one_directory() {
    let dir = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let pvar = dir.path().join("x.pvar").to_string_lossy().into_owned();
    let pgen = dir.path().join("x.pgen").to_string_lossy().into_owned();

    let publisher = FilesetPublisher::begin(&[&pvar], &pgen, storage).unwrap();
    let staged_pgen = publisher.staged(&pgen).unwrap().to_path_buf();
    assert_eq!(
        staged_pgen.parent(),
        Some(dir.path()),
        "a local member must stage beside its target so publication is a rename"
    );
    write_members(&publisher, &[(&pvar, b"pvar"), (&pgen, b"pgen")]);
    publisher.publish().unwrap();

    assert_eq!(std::fs::read(&pgen).unwrap(), b"pgen");
    assert_eq!(std::fs::read(&pvar).unwrap(), b"pvar");
    assert!(
        !staged_pgen.exists(),
        "the staging file must not survive publication"
    );
}

#[test]
fn dropping_without_publishing_leaves_no_trace() {
    let dir = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let pvar = dir.path().join("x.pvar").to_string_lossy().into_owned();
    let pgen = dir.path().join("x.pgen").to_string_lossy().into_owned();

    let publisher = FilesetPublisher::begin(&[&pvar], &pgen, storage).unwrap();
    write_members(&publisher, &[(&pvar, b"pvar"), (&pgen, b"pgen")]);
    drop(publisher);

    let remaining: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        remaining.is_empty(),
        "an abandoned publication must leave neither staged members nor a claim: {remaining:?}"
    );
}

#[test]
fn a_fileset_may_not_span_local_and_remote_storage() {
    let dir = TempDir::new().unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    let local_pvar = dir.path().join("x.pvar").to_string_lossy().into_owned();

    let error = FilesetPublisher::begin(&[&local_pvar], PGEN, storage)
        .expect_err("a split fileset has no meaningful publication order");
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
}

/// Counts how many members each publication actually uploads, which is what a
/// caller relies on when it stages members it may not end up writing.
#[test]
fn every_member_is_uploaded_exactly_once() {
    let storage = Arc::new(OrderingBackend::new());
    let calls = AtomicUsize::new(0);

    let publisher = FilesetPublisher::begin(
        &[PVAR, PSAM],
        PGEN,
        storage.clone() as Arc<dyn StorageBackend>,
    )
    .unwrap();
    write_members(
        &publisher,
        &[(PVAR, b"pvar"), (PSAM, b"psam"), (PGEN, b"pgen")],
    );
    publisher.publish().unwrap();
    calls.fetch_add(storage.publication_order().len(), Ordering::SeqCst);

    assert_eq!(calls.load(Ordering::SeqCst), 3);
}
