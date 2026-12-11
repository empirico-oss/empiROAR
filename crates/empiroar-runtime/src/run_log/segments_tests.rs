pub mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use std::sync::mpsc;

    use super::super::segments_upload::{upload_until_stopped, Uploader};
    use super::super::segments_writer::{
        is_part_name, list_is_absent, spool_len, SegmentWriter, UploadSchedule,
    };
    use super::super::{arm_join_stop_on_this_thread, cloud_sink, CloudOpen, CloudSegments};
    use crate::run_log::*;
    use empiroar_storage::InMemoryStorageBackend;
    use empiroar_storage::StorageBackend;

    pub(super) const ROOT: &str = "gs://bucket/out";

    /// Build a cloud sink whose publish blocks, and install it through `install`.
    ///
    /// `CloudSegments` stays private to this module. The session test passes a
    /// closure that swaps the open slot's sink. Publish waits on the returned
    /// barrier. The caller waits that barrier after its assertions so the
    /// detached copy can exit. The side thread that meets `entered` is what
    /// lets `copy_file_from_local` reach the release barrier.
    pub(in crate::run_log) fn install_stalling_publish_sink(
        spool: PathBuf,
        budget: Duration,
        install: impl FnOnce(Box<dyn crate::run_log::RunLogSink>),
    ) -> Arc<std::sync::Barrier> {
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let storage = Arc::new(StallPublish {
            inner: Arc::new(InMemoryStorageBackend::new()),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_secs(3600),
            poll: Duration::from_secs(3600),
            join_timeout: budget,
            ..UploadSchedule::default()
        };
        let writer = SegmentWriter::new(storage, ROOT, "gwas_run__pub1.log".to_string(), &schedule);
        let sink = CloudSegments::start(writer, spool, schedule).expect("stalling publish sink");
        install(Box::new(sink));
        let entered_for_wait = Arc::clone(&entered);
        thread::spawn(move || entered_for_wait.wait());
        release
    }

    fn fast_schedule(max_segment_bytes: u64) -> UploadSchedule {
        UploadSchedule {
            interval: Duration::from_millis(20),
            poll: Duration::from_millis(5),
            max_segment_bytes,
            ..UploadSchedule::default()
        }
    }

    fn idle_schedule() -> UploadSchedule {
        UploadSchedule {
            interval: Duration::from_secs(3600),
            poll: Duration::from_secs(3600),
            ..UploadSchedule::default()
        }
    }

    fn started(
        storage: &Arc<InMemoryStorageBackend>,
        spool: &Path,
        schedule: UploadSchedule,
    ) -> CloudSegments {
        CloudSegments::start(writer(storage, &schedule), spool.to_path_buf(), schedule).unwrap()
    }

    fn parked(writer: SegmentWriter) -> CloudSegments {
        let (stop, _stopped) = mpsc::sync_channel(1);
        CloudSegments {
            uploader: Some(Uploader {
                stop,
                handle: thread::spawn(move || writer),
            }),
            join_timeout: UploadSchedule::default().join_timeout,
            detach_in_flight: false,
        }
    }

    fn writer(storage: &Arc<InMemoryStorageBackend>, schedule: &UploadSchedule) -> SegmentWriter {
        SegmentWriter::new(
            storage.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            schedule,
        )
    }

    fn part(storage: &InMemoryStorageBackend, n: u32) -> Option<Vec<u8>> {
        let path = format!("{ROOT}/logs/gwas_run__id.log.d/part-{n:06}.log");
        storage.read_file(&path).ok()
    }

    fn spool(dir: &tempfile::TempDir, text: &str) -> PathBuf {
        let path = dir.path().join("spool.log");
        fs::write(&path, text).unwrap();
        path
    }

    fn append(path: &Path, text: &str) {
        use std::io::Write;
        let mut file = fs::OpenOptions::new().append(true).open(path).unwrap();
        file.write_all(text.as_bytes()).unwrap();
    }

    #[test]
    fn a_torn_tail_is_not_consumed() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let mut writer = writer(&storage, &UploadSchedule::default());
        let path = spool(&dir, "one\ntwo\npart");

        writer
            .upload_through(&path, spool_len(&path), None)
            .unwrap();
        assert_eq!(part(&storage, 1).as_deref(), Some(b"one\ntwo\n".as_slice()));
        assert_eq!(part(&storage, 2), None, "a torn tail is not a part");
        assert_eq!(writer.cursor, 8, "the cursor stops at the last newline");

        append(&path, "ial\nthree\n");
        writer
            .upload_through(&path, spool_len(&path), None)
            .unwrap();
        assert_eq!(
            part(&storage, 2).as_deref(),
            Some(b"partial\nthree\n".as_slice())
        );
        assert_eq!(part(&storage, 3), None);
        assert_eq!(writer.cursor, spool_len(&path));
    }

    #[test]
    fn parts_are_capped_split_on_newlines_and_concatenate() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let mut writer = writer(&storage, &fast_schedule(8));
        let path = spool(&dir, "aaa\nbbb\ncc\n0123456789\n");

        writer
            .upload_through(&path, spool_len(&path), None)
            .unwrap();
        let parts: Vec<Vec<u8>> = (1..=5).filter_map(|n| part(&storage, n)).collect();
        assert_eq!(
            parts,
            [
                b"aaa\nbbb\n".to_vec(),
                b"cc\n".to_vec(),
                b"01234567".to_vec(),
                b"89\n".to_vec()
            ]
        );
        assert_eq!(parts.concat(), fs::read(&path).unwrap());
        assert_eq!(writer.next_part, 5, "numbering has no gap");
    }

    #[test]
    fn a_failed_put_retries_the_same_part() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let failing = Arc::new(FailOnce {
            inner: storage.clone(),
            fail_write: AtomicBool::new(true),
            fail_copy: AtomicBool::new(false),
        });
        let mut writer = SegmentWriter::new(
            failing,
            ROOT,
            "gwas_run__id.log".to_string(),
            &UploadSchedule::default(),
        );
        let path = spool(&dir, "alpha\nbeta\n");

        let err = writer.upload_one(&path, spool_len(&path)).unwrap_err();
        assert!(err.contains("part-000001.log"), "{err}");
        assert_eq!(writer.cursor, 0);
        assert_eq!(writer.next_part, 1);
        assert_eq!(part(&storage, 1), None, "a failed put leaves no part");

        writer
            .upload_through(&path, spool_len(&path), None)
            .unwrap();
        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"alpha\nbeta\n".as_slice())
        );
        assert_eq!(part(&storage, 2), None, "the retry did not skip a number");
    }

    #[test]
    fn cancel_keeps_a_torn_tail_as_its_own_part() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "alpha\ntorn");
        let mut sink = parked(writer(&storage, &idle_schedule()));
        sink.finish(&RunLogOutcome::Cancelled, &path).unwrap();

        assert_eq!(part(&storage, 1).as_deref(), Some(b"alpha\n".as_slice()));
        assert_eq!(
            part(&storage, 2).as_deref(),
            Some(b"torn".as_slice()),
            "cancel must not drop the fragment when it removes the spool"
        );
        assert!(!path.exists());
    }

    #[test]
    fn stop_between_parts_leaves_the_later_part_unuploaded() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "aaa\nbbb\nccc\n");
        let schedule = fast_schedule(4);
        let mut writer = writer(&storage, &schedule);
        let (stop, stopped) = mpsc::sync_channel(1);
        stop.send(()).unwrap();

        writer
            .upload_through(&path, spool_len(&path), Some(&stopped))
            .unwrap();
        assert_eq!(
            part(&storage, 1),
            None,
            "a stop already waiting must not start the next put"
        );
        assert_eq!(writer.cursor, 0);

        // The first put is in flight when stop arrives. It finishes; the
        // following part does not start.
        let blocking = Arc::new(BlockFirstWrite {
            inner: storage.clone(),
            release: Arc::new(std::sync::Barrier::new(2)),
            entered: Arc::new(std::sync::Barrier::new(2)),
        });
        let mut writer = SegmentWriter::new(
            blocking.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            &schedule,
        );
        let path = path.clone();
        let (stop, stopped) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            writer
                .upload_through(&path, spool_len(&path), Some(&stopped))
                .unwrap();
            writer.cursor
        });
        blocking.entered.wait();
        stop.send(()).unwrap();
        blocking.release.wait();
        let cursor = handle.join().expect("upload");
        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"aaa\n".as_slice()),
            "the in-flight put finishes"
        );
        assert_eq!(
            part(&storage, 2),
            None,
            "stop during the first put must not upload the rest of the spool"
        );
        assert_eq!(cursor, 4);
    }

    /// Stop consumed inside a successful put must end the worker while the
    /// sender is still alive. `CloudSegments::join` holds that sender for
    /// the whole wait, so disconnection is not a second stop.
    #[test]
    fn uploader_exits_after_stop_during_successful_upload() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let blocking = Arc::new(BlockFirstWrite {
            inner: storage.clone(),
            release: Arc::new(std::sync::Barrier::new(2)),
            entered: Arc::new(std::sync::Barrier::new(2)),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_millis(1),
            poll: Duration::from_millis(1),
            join_timeout: Duration::from_millis(500),
            ..UploadSchedule::default()
        };
        let path = spool(&dir, "ok\n");
        let writer = SegmentWriter::new(
            blocking.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            &schedule,
        );
        let (stop, stopped) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("empiroar-log-upload".to_string())
            .spawn(move || upload_until_stopped(writer, &path, schedule, &stopped))
            .expect("uploader");

        blocking.entered.wait();
        stop.send(()).expect("stop");
        blocking.release.wait();

        let (done_tx, done_rx) = mpsc::channel();
        let watcher = thread::spawn(move || {
            let writer = handle.join().expect("uploader");
            let _ = done_tx.send(writer.cursor);
        });
        let exited = done_rx.recv_timeout(Duration::from_millis(500));
        let finite = part(&storage, 1).as_deref() == Some(b"ok\n".as_slice());
        assert!(finite, "the in-flight put must finish after stop");
        assert!(
            exited.is_ok(),
            "uploader consumed stop but kept running after a successful upload"
        );
        assert_eq!(exited.unwrap(), 3, "the finished put advanced the cursor");
        drop(stop);
        watcher.join().expect("watcher");
    }

    /// `finish` sends one stop and keeps the sender alive while it waits.
    /// A stop that arrives during a finite put must return the writer inside
    /// the join budget so the combined log is published.
    #[test]
    fn finish_publishes_when_stop_arrives_during_a_finite_upload() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let blocking = Arc::new(BlockFirstWrite {
            inner: storage.clone(),
            release: Arc::new(std::sync::Barrier::new(2)),
            entered: Arc::new(std::sync::Barrier::new(2)),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_millis(1),
            poll: Duration::from_millis(1),
            join_timeout: Duration::from_millis(500),
            ..UploadSchedule::default()
        };
        let path = spool(&dir, "ok\n");
        let writer = SegmentWriter::new(
            blocking.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            &schedule,
        );
        let mut sink = CloudSegments::start(writer, path.clone(), schedule).expect("start");
        let stop_sent = Arc::new(std::sync::Barrier::new(2));
        let gate = Arc::clone(&stop_sent);

        blocking.entered.wait();
        let path_for_finish = path.clone();
        // Arm on the thread that calls `join`. The gate is thread-local, so
        // another test's join cannot take this rendezvous.
        let finishing = thread::spawn(move || {
            arm_join_stop_on_this_thread(gate);
            sink.finish(&RunLogOutcome::Success, &path_for_finish)
        });
        // finish has sent stop and is waiting on the uploader. Release the
        // put only now, so the worker observes that stop inside the write.
        stop_sent.wait();
        blocking.release.wait();

        let finished = finishing.join().expect("finish thread");
        let published = storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .ok();
        assert!(
            finished.is_ok(),
            "a finite upload must not burn the join deadline: {finished:?}"
        );
        assert_eq!(published.as_deref(), Some(b"ok\n".as_slice()));
        assert!(!path.exists(), "finish deletes the spool after publish");
    }

    /// A dropped sender during a finite put is the same stop. The in-flight
    /// part finishes; the next part does not start.
    #[test]
    fn uploader_exits_when_the_stop_sender_drops_during_a_successful_upload() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let blocking = Arc::new(BlockFirstWrite {
            inner: storage.clone(),
            release: Arc::new(std::sync::Barrier::new(2)),
            entered: Arc::new(std::sync::Barrier::new(2)),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_millis(1),
            poll: Duration::from_millis(1),
            max_segment_bytes: 4,
            ..UploadSchedule::default()
        };
        let path = spool(&dir, "aaa\nbbb\n");
        let writer = SegmentWriter::new(
            blocking.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            &schedule,
        );
        let (stop, stopped) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || upload_until_stopped(writer, &path, schedule, &stopped));

        blocking.entered.wait();
        drop(stop);
        blocking.release.wait();

        let (done_tx, done_rx) = mpsc::channel();
        thread::spawn(move || {
            let writer = handle.join().expect("uploader");
            let _ = done_tx.send(writer.cursor);
        });
        let cursor = done_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("uploader exits after the sender drops");
        assert_eq!(cursor, 4);
        assert_eq!(part(&storage, 1).as_deref(), Some(b"aaa\n".as_slice()));
        assert_eq!(part(&storage, 2), None);
    }

    /// A cloud root with nothing accepted is refused by the named
    /// missing-policy diagnosis before any store or client is constructed,
    /// so the owner stays `Unconfigured` throughout (no test in this binary
    /// accepts a policy). The full lifecycle — console fallback, slot
    /// release, consumption under an accepted policy — is covered by the
    /// integration binary `run_log_cloud_policy`.
    #[test]
    fn cloud_sink_refuses_an_unconfigured_remote_root_without_remote_work() {
        let opened = cloud_sink("s3://empiroar-test/out", "x.log");
        match opened {
            CloudOpen::Refused(message) => {
                assert!(
                    message.contains("storage policy not accepted"),
                    "the refusal names the missing-policy diagnosis: {message}"
                );
                assert!(
                    message.contains("configure_storage_policy"),
                    "the refusal names the composition-root remedy: {message}"
                );
                assert!(
                    !message.contains("Missing bucket"),
                    "the refusal precedes store construction, so the empty-bucket \
                      error must not surface: {message}"
                );
            }
            CloudOpen::Ready { .. } => {
                panic!("an unconfigured remote root must refuse the cloud sink");
            }
        }
        assert_eq!(
            empiroar_storage::storage_runtime_state(),
            empiroar_storage::StorageRuntimeState::Unconfigured,
            "the refused sink must not accept a policy or build a runtime"
        );
    }

    #[test]
    fn existing_parts_refuse_a_second_numbering() {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let writer = writer(&storage, &UploadSchedule::default());
        assert!(!writer.has_existing_parts().unwrap());
        storage
            .write_file(&writer.part_path(3), b"old\n".to_vec())
            .unwrap();
        assert!(writer.has_existing_parts().unwrap());
        storage
            .write_file(
                &format!("{ROOT}/logs/gwas_run__id.log.d/part-notes.txt"),
                b"notes\n".to_vec(),
            )
            .unwrap();
        let notes_only = SegmentWriter::new(
            storage.clone(),
            ROOT,
            "gwas_run__id.log".to_string(),
            &UploadSchedule::default(),
        );
        // The numbered part above still counts. A prefix-only sibling must
        // not, so clear it and keep only the notes file.
        storage.remove_file(&writer.part_path(3)).unwrap();
        assert!(
            !notes_only.has_existing_parts().unwrap(),
            "part-notes.txt is not part-NNNNNN.log"
        );
    }

    #[test]
    fn a_missing_or_denied_list_is_not_an_existing_part() {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let writer = writer(&storage, &UploadSchedule::default());
        assert!(
            !writer.has_existing_parts().unwrap(),
            "an empty in-memory prefix is not a prior attempt"
        );
        assert!(list_is_absent(&std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "missing"
        )));
        assert!(
            !list_is_absent(&std::io::Error::other(
                "Server returned non-2xx status code: 403 Forbidden: AccessDenied"
            )),
            "a 403 can hide part-000001.log; it is not an empty prefix"
        );
        assert!(!list_is_absent(&std::io::Error::other("connection reset")));
    }

    /// `gs://` and `s3://`, including a trailing slash, open numbered parts
    /// under the object prefix. They must not fall through to a local file.
    #[test]
    fn cloud_roots_write_numbered_parts_and_do_not_create_a_local_directory() {
        let dir = tempfile::tempdir().unwrap();
        for root in [
            "gs://bucket/out",
            "gs://bucket/out/",
            "s3://bucket/out",
            "s3://bucket/out/",
        ] {
            let storage = Arc::new(InMemoryStorageBackend::new());
            let schedule = UploadSchedule::default();
            let writer = SegmentWriter::new(
                storage.clone(),
                root,
                "gwas_run__cloud1.log".to_string(),
                &schedule,
            );
            let prefix = writer.prefix.clone();
            assert!(
                prefix.starts_with("gs://") || prefix.starts_with("s3://"),
                "{root} fell through to a local prefix: {prefix}"
            );
            assert!(
                !prefix.contains("//logs") && !prefix.ends_with('/'),
                "{root} kept a trailing slash in the part prefix: {prefix}"
            );
            let path = spool(&dir, "cloud-line\n");
            let mut sink = CloudSegments {
                uploader: Some(Uploader {
                    stop: mpsc::sync_channel(1).0,
                    handle: thread::spawn(move || writer),
                }),
                join_timeout: schedule.join_timeout,
                detach_in_flight: false,
            };
            sink.finish(&RunLogOutcome::Success, &path).unwrap();
            let published = storage
                .read_file(&format!(
                    "{}/logs/gwas_run__cloud1.log",
                    root.trim_end_matches('/')
                ))
                .unwrap_or_else(|err| panic!("{root} published no object: {err}"));
            assert_eq!(published, b"cloud-line\n", "{root} published {published:?}");
            let names = storage.list_directory(&prefix).unwrap_or_default();
            assert!(
                names.iter().all(|name| !is_part_name(name)),
                "{root} left parts after publish: {names:?}"
            );
            assert!(
                !Path::new("gs:").exists() && !Path::new("s3:").exists(),
                "{root} created a local scheme directory"
            );
        }
    }

    #[test]
    fn finish_publishes_then_deletes_and_a_failed_publish_keeps_parts() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "alpha\n");
        let mut early = writer(&storage, &UploadSchedule::default());
        early.upload_through(&path, spool_len(&path), None).unwrap();
        append(&path, "beta\nrun failed: boom\n");

        let failing = Arc::new(FailOnce {
            inner: storage.clone(),
            fail_write: AtomicBool::new(false),
            fail_copy: AtomicBool::new(true),
        });
        early.storage = failing;
        let mut sink = parked(early);
        let err = sink
            .finish(&RunLogOutcome::Failed("boom".into()), &path)
            .unwrap_err();
        assert!(err.contains("parts kept"), "{err}");
        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"alpha\n".as_slice()),
            "a failed publish leaves the parts"
        );
        assert!(storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .is_err());
        assert!(path.exists(), "the spool stays when publish fails");
        drop(sink);

        // A later finish, with its own joined uploader, publishes then deletes.
        let mut again = writer(&storage, &UploadSchedule::default());
        again.cursor = 6;
        again.next_part = 2;
        let mut sink = parked(again);
        sink.finish(&RunLogOutcome::Failed("boom".into()), &path)
            .unwrap();
        let published = storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .unwrap();
        assert_eq!(published, b"alpha\nbeta\nrun failed: boom\n");
        assert_eq!(part(&storage, 1), None, "parts deleted only after publish");
        assert_eq!(part(&storage, 2), None);
        assert!(!path.exists());
    }

    #[test]
    fn cancel_uploads_the_tail_and_does_not_publish() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "alpha\nrun cancelled\n");
        let mut sink = parked(writer(&storage, &idle_schedule()));
        sink.finish(&RunLogOutcome::Cancelled, &path).unwrap();

        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"alpha\nrun cancelled\n".as_slice())
        );
        assert!(storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .is_err());
        assert!(!path.exists());
    }

    /// The spool is ahead of the cursor and the tail put fails. Publish must
    /// not run, parts already uploaded must stay, and the spool must stay.
    #[test]
    fn a_failed_tail_put_keeps_parts_and_the_spool_and_does_not_publish() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "alpha\n");
        let mut early = writer(&storage, &UploadSchedule::default());
        early.upload_through(&path, spool_len(&path), None).unwrap();
        append(&path, "beta\nrun failed: boom\n");
        assert!(
            spool_len(&path) > early.cursor,
            "the flushed tail is past the cursor"
        );

        let failing = Arc::new(FailOnce {
            inner: storage.clone(),
            fail_write: AtomicBool::new(true),
            fail_copy: AtomicBool::new(false),
        });
        early.storage = failing;
        let mut sink = parked(early);
        let err = sink
            .finish(&RunLogOutcome::Failed("boom".into()), &path)
            .unwrap_err();
        assert!(err.contains("parts kept"), "{err}");
        assert!(
            storage
                .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
                .is_err(),
            "a failed tail put must not publish"
        );
        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"alpha\n".as_slice()),
            "parts that succeeded earlier stay"
        );
        assert_eq!(
            part(&storage, 2),
            None,
            "the failed tail put leaves no part"
        );
        assert!(path.exists(), "the spool stays when the tail put fails");
    }

    /// The tail put succeeds, then publish. The object is the spool, and both
    /// the parts and the spool are removed only after that.
    #[test]
    fn a_successful_tail_put_publishes_the_flushed_spool_then_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "alpha\n");
        let mut early = writer(&storage, &UploadSchedule::default());
        early.upload_through(&path, spool_len(&path), None).unwrap();
        append(&path, "beta\n");
        let expected = fs::read(&path).unwrap();

        let mut sink = parked(early);
        sink.finish(&RunLogOutcome::Success, &path).unwrap();
        let published = storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .unwrap();
        assert_eq!(published, expected, "publish includes the flushed tail");
        assert_eq!(part(&storage, 1), None);
        assert_eq!(part(&storage, 2), None);
        assert!(!path.exists());
    }

    #[test]
    fn part_999999_is_a_part_name_and_the_writer_refuses_1000000() {
        assert!(is_part_name("part-999999.log"));
        assert!(
            !is_part_name("part-1000000.log"),
            "a seven-digit name is not a part; delete_parts would miss it"
        );

        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "tail\n");
        let mut capped = writer(&storage, &UploadSchedule::default());
        capped.next_part = 1_000_000;
        let err = capped.upload_one(&path, spool_len(&path)).unwrap_err();
        assert!(
            err.contains("999999") || err.contains("1_000_000") || err.contains("1000000"),
            "{err}"
        );
        assert_eq!(capped.next_part, 1_000_000, "refuse must not increment");
        assert_eq!(capped.cursor, 0);
        assert!(
            storage
                .list_directory(&capped.prefix)
                .unwrap_or_default()
                .is_empty(),
            "refuse must not emit a seven-digit part name"
        );

        let torn = spool(&dir, "torn");
        let err = capped
            .upload_torn_tail(&torn, spool_len(&torn))
            .unwrap_err();
        assert!(
            err.contains("999999") || err.contains("1_000_000") || err.contains("1000000"),
            "{err}"
        );
        assert_eq!(capped.next_part, 1_000_000);
    }

    /// A put that has entered `write_file` and never returns. This is the
    /// in-flight call issue 936 left inside `empiroar-log-upload`: stop is
    /// noticed only between parts, so `join` waits out the put.
    struct StallWrite {
        inner: Arc<InMemoryStorageBackend>,
        entered: Arc<std::sync::Barrier>,
        release: Arc<std::sync::Barrier>,
    }

    impl StorageBackend for StallWrite {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.entered.wait();
            self.release.wait();
            self.inner.write_file(path, data)
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn copy_file_from_local(
            &self,
            source_path: &Path,
            destination_path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner
                .copy_file_from_local(source_path, destination_path)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    #[test]
    fn finish_returns_when_the_in_flight_put_never_does() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(InMemoryStorageBackend::new());
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let storage = Arc::new(StallWrite {
            inner: Arc::clone(&inner),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_millis(1),
            poll: Duration::from_millis(1),
            max_segment_bytes: 8 * 1024 * 1024,
            join_timeout: Duration::from_millis(200),
        };
        let path = spool(&dir, "run failed: missing loco\n");
        let mut sink = CloudSegments::start(
            SegmentWriter::new(storage, ROOT, "gwas_run__id.log".to_string(), &schedule),
            path.clone(),
            schedule,
        )
        .unwrap();

        entered.wait();
        let finish = thread::spawn(move || {
            sink.finish(&RunLogOutcome::Failed("missing loco".to_string()), &path)
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !finish.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            finish.is_finished(),
            "finish must return while the in-flight put is still blocked"
        );
        let err = finish.join().unwrap().unwrap_err();
        assert!(
            err.contains("did not return") || err.contains("deadline"),
            "{err}"
        );
        assert!(
            !inner
                .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
                .is_ok(),
            "a timed-out join must not publish"
        );

        release.wait();
        let deadline = Instant::now() + Duration::from_secs(2);
        while part(&inner, 1).is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            part(&inner, 1).as_deref(),
            Some(b"run failed: missing loco\n".as_slice()),
            "the detached put lands the first part after finish has returned"
        );
    }

    /// The uploader has joined. The tail put `finish` then starts never
    /// returns. The upload must not run on the caller thread without a deadline.
    struct StallTail {
        inner: Arc<InMemoryStorageBackend>,
        writes: std::sync::atomic::AtomicUsize,
        entered: Arc<std::sync::Barrier>,
        release: Arc<std::sync::Barrier>,
    }

    impl StorageBackend for StallTail {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if self.writes.fetch_add(1, Ordering::SeqCst) == 0 {
                self.inner.write_file(path, data)
            } else {
                self.entered.wait();
                self.release.wait();
                self.inner.write_file(path, data)
            }
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn copy_file_from_local(
            &self,
            source_path: &Path,
            destination_path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner
                .copy_file_from_local(source_path, destination_path)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    #[test]
    fn finish_returns_when_the_tail_put_never_does() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(InMemoryStorageBackend::new());
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let storage = Arc::new(StallTail {
            inner: Arc::clone(&inner),
            writes: std::sync::atomic::AtomicUsize::new(0),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_millis(1),
            poll: Duration::from_millis(1),
            max_segment_bytes: 4,
            join_timeout: Duration::from_millis(200),
        };
        let path = spool(&dir, "one\ntwo\n");
        let mut sink = CloudSegments::start(
            SegmentWriter::new(storage, ROOT, "gwas_run__id.log".to_string(), &schedule),
            path.clone(),
            schedule,
        )
        .unwrap();
        let uploaded = Instant::now() + Duration::from_secs(2);
        while part(&inner, 1).is_none() && Instant::now() < uploaded {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(part(&inner, 1).is_some(), "the live uploader landed part 1");
        append(&path, "tail-line\n");

        let finish = thread::spawn(move || sink.finish(&RunLogOutcome::Success, &path));
        entered.wait();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !finish.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            finish.is_finished(),
            "finish must return while the tail put is still blocked"
        );
        let err = finish.join().unwrap().unwrap_err();
        assert!(err.contains("did not return"), "{err}");
        assert!(
            inner
                .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
                .is_err(),
            "a timed-out tail must not publish"
        );
        release.wait();
    }

    /// Publish that has entered `copy_file_from_local` and never returns.
    /// The uploader has already exited, so this is the second unbounded
    /// wait in `finish` (issue 936).
    pub(super) struct StallPublish {
        pub(super) inner: Arc<InMemoryStorageBackend>,
        pub(super) entered: Arc<std::sync::Barrier>,
        pub(super) release: Arc<std::sync::Barrier>,
    }

    impl StorageBackend for StallPublish {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.write_file(path, data)
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn copy_file_from_local(
            &self,
            source_path: &Path,
            destination_path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.entered.wait();
            self.release.wait();
            self.inner
                .copy_file_from_local(source_path, destination_path)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    #[test]
    fn finish_returns_when_publish_never_does() {
        let dir = tempfile::tempdir().unwrap();
        let inner = Arc::new(InMemoryStorageBackend::new());
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let storage = Arc::new(StallPublish {
            inner: Arc::clone(&inner),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let schedule = UploadSchedule {
            interval: Duration::from_secs(3600),
            poll: Duration::from_secs(3600),
            join_timeout: Duration::from_millis(200),
            ..UploadSchedule::default()
        };
        let path = spool(&dir, "run failed: missing loco\n");
        let writer = SegmentWriter::new(storage, ROOT, "gwas_run__id.log".to_string(), &schedule);
        let mut sink = CloudSegments::start(writer, path.clone(), schedule).unwrap();

        let finish = thread::spawn(move || {
            sink.finish(&RunLogOutcome::Failed("missing loco".to_string()), &path)
        });
        entered.wait();

        let deadline = Instant::now() + Duration::from_secs(2);
        while !finish.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            finish.is_finished(),
            "finish must return while publish is still blocked"
        );
        let err = finish.join().unwrap().unwrap_err();
        assert!(
            err.contains("did not return") || err.contains("deadline"),
            "{err}"
        );
        assert!(
            !inner
                .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
                .is_ok(),
            "a timed-out publish must not count as written"
        );
        release.wait();
    }

    #[test]
    fn the_uploader_joins_before_delete() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let schedule = fast_schedule(UploadSchedule::default().max_segment_bytes);
        let path = spool(&dir, "live line\n");
        let mut sink = started(&storage, &path, schedule);

        let deadline = Instant::now() + Duration::from_secs(5);
        while part(&storage, 1).is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            part(&storage, 1).as_deref(),
            Some(b"live line\n".as_slice())
        );

        append(&path, "tail\n");
        sink.finish(&RunLogOutcome::Success, &path).unwrap();
        let published = storage
            .read_file(&format!("{ROOT}/logs/gwas_run__id.log"))
            .unwrap();
        assert_eq!(published, b"live line\ntail\n");
        assert_eq!(part(&storage, 1), None);
        assert!(
            !path.exists(),
            "finish joined the uploader before deleting the spool"
        );
    }

    #[test]
    fn shutdown_reports_a_panicked_uploader_as_exited() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "live line\n");
        let mut sink = started(
            &storage,
            &path,
            fast_schedule(UploadSchedule::default().max_segment_bytes),
        );
        let uploader = sink.uploader.take().expect("start leaves an uploader");
        drop(uploader.stop);
        // The live uploader sees the disconnected stop channel and returns.
        // Join it here so the replacement handle is the only thread shutdown
        // waits on.
        uploader
            .handle
            .join()
            .expect("uploader exits on disconnect");
        sink.uploader = Some(Uploader {
            stop: mpsc::sync_channel(1).0,
            handle: thread::spawn(|| panic!("uploader")),
        });
        // `JoinHandle::join` catches the panic and returns `Err`. `shutdown`
        // maps that to `Exited`, so the slot can be released. A timed-out
        // put is the only outcome that stays reserved.
        assert_eq!(sink.shutdown(), crate::run_log::Shutdown::Exited);
    }

    #[test]
    fn shutdown_joins_the_uploader_before_drop() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let path = spool(&dir, "live line\n");
        let mut sink = started(
            &storage,
            &path,
            fast_schedule(UploadSchedule::default().max_segment_bytes),
        );
        assert!(sink.uploader.is_some(), "start leaves an uploader to join");

        let _ = sink.shutdown();
        assert!(
            sink.uploader.is_none(),
            "shutdown joins before drop; Drop must not detach a live thread"
        );
        // Drop takes the already-empty uploader. It must not start a put.
        drop(sink);

        // The joined thread uploaded nothing: shutdown does not upload a tail.
        assert_eq!(part(&storage, 1), None);
        let mut again = started(&storage, &path, idle_schedule());
        let second = again.uploader.as_ref().expect("second start");
        assert!(
            !second.handle.is_finished(),
            "a second start against the same prefix is a new thread, not the joined one"
        );
        let _ = again.shutdown();
        assert!(again.uploader.is_none());
    }

    #[test]
    fn kill_after_n_segments_reads_back_a_prefix_with_no_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let schedule = fast_schedule(8);
        let path = spool(&dir, "aaa\nbbb\n");
        let sink = started(&storage, &path, schedule);

        let deadline = Instant::now() + Duration::from_secs(5);
        while part(&storage, 1).is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        // Hard kill: drop the sink without finish. Already-uploaded parts stay.
        drop(sink);
        thread::sleep(Duration::from_millis(30));

        let uploaded = part(&storage, 1).expect("the first part survived the kill");
        assert!(
            uploaded.ends_with(b"\n") || uploaded.len() == 8,
            "no torn line: {uploaded:?}"
        );
        assert_eq!(
            part(&storage, 3),
            None,
            "a kill does not invent a later part"
        );
        let mut prefix = Vec::new();
        for n in 1.. {
            match part(&storage, n) {
                Some(bytes) => prefix.extend(bytes),
                None => break,
            }
        }
        let spool_bytes = fs::read(&path).unwrap();
        assert!(
            spool_bytes.starts_with(&prefix),
            "uploaded prefix is a prefix of the spool"
        );
        assert!(!prefix.is_empty());
    }

    use std::sync::atomic::{AtomicBool, Ordering};

    /// Blocks the first `write_file` until `release`, after signalling `entered`.
    struct BlockFirstWrite {
        inner: Arc<InMemoryStorageBackend>,
        entered: Arc<std::sync::Barrier>,
        release: Arc<std::sync::Barrier>,
    }

    impl StorageBackend for BlockFirstWrite {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.entered.wait();
            self.release.wait();
            self.inner.write_file(path, data)
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn copy_file_from_local(
            &self,
            source_path: &Path,
            destination_path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner
                .copy_file_from_local(source_path, destination_path)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    /// Fails the next `write_file` or `copy_file_from_local` once, then delegates.
    struct FailOnce {
        inner: Arc<InMemoryStorageBackend>,
        fail_write: AtomicBool,
        fail_copy: AtomicBool,
    }

    impl StorageBackend for FailOnce {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if self.fail_write.swap(false, Ordering::SeqCst) {
                return Err("injected write failure".into());
            }
            self.inner.write_file(path, data)
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn copy_file_from_local(
            &self,
            source_path: &Path,
            destination_path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if self.fail_copy.swap(false, Ordering::SeqCst) {
                return Err("injected publish failure".into());
            }
            self.inner
                .copy_file_from_local(source_path, destination_path)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }
}
