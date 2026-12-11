// Included into `genetic_entity_repo::tests`; see `test_support.rs`.

/// Warnings logged on each thread, so a test reads its own while sibling
/// tests log theirs.
struct ThreadWarnings;

static THREAD_WARNINGS: Mutex<Vec<(std::thread::ThreadId, String)>> = Mutex::new(Vec::new());
static THREAD_WARNINGS_INSTALL: std::sync::Once = std::sync::Once::new();

impl log::Log for ThreadWarnings {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record) {
        if record.level() == log::Level::Warn {
            THREAD_WARNINGS
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .push((std::thread::current().id(), record.args().to_string()));
        }
    }

    fn flush(&self) {}
}

/// The warnings this thread has logged since the logger was installed.
fn warnings_on_this_thread() -> Vec<String> {
    THREAD_WARNINGS_INSTALL.call_once(|| {
        log::set_logger(&ThreadWarnings).expect("no other logger in this test binary");
        log::set_max_level(log::LevelFilter::Warn);
    });
    let this = std::thread::current().id();
    THREAD_WARNINGS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .iter()
        .filter(|(thread, _)| *thread == this)
        .map(|(_, message)| message.clone())
        .collect()
}

/// `edit` applied to the file map of the dataset at `roar`, on disk, with
/// the stored total re-summed over every entry, as a writer that kept the
/// repeats would; returns that total.
fn edit_file_mappings(roar: &Path, edit: impl FnOnce(&mut Vec<ChromosomeFileMapping>)) -> usize {
    let path = roar.join("metadata.json");
    let mut metadata: ParquetDatasetMetadata =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut metadata.file_mappings);
    metadata.total_entity_count = metadata.file_mappings.iter().map(|m| m.row_count).sum();
    std::fs::write(&path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    metadata.total_entity_count
}

/// The warnings `open` logs on this thread, and what it returns.
fn warnings_of<T>(open: impl FnOnce() -> T) -> (T, Vec<String>) {
    let before = warnings_on_this_thread().len();
    let opened = open();
    (opened, warnings_on_this_thread().split_off(before))
}

/// The segments `repo` plans at blocks of 5, as `(path, row group, offset,
/// rows)`.
fn planned_segments(repo: &ParquetGenotypeRepository) -> Vec<(String, usize, usize, usize)> {
    repo.plan_blocks(&BlockPlanRequest::new(5))
        .expect("plan")
        .iter()
        .flat_map(|block| &block.row_groups)
        .map(|segment| {
            (
                segment.metadata.file_path.clone(),
                segment.metadata.row_group_index,
                segment.start_offset,
                segment.variant_count,
            )
        })
        .collect()
}

/// Every variant id `repo` streams, in stream order.
fn streamed_ids(repo: &ParquetGenotypeRepository) -> Vec<String> {
    repo.stream_variants(0, None)
        .expect("variant stream")
        .flat_map(|chunk| chunk.expect("chunk"))
        .map(|genotype| genotype.variant_id)
        .collect()
}

/// A file listed again with a different chromosome or position range
/// fails the open, naming the file and both entries.
#[test]
fn a_file_listed_twice_with_different_entries_fails_the_open() {
    type Change = fn(&mut ChromosomeFileMapping);
    let changes: [(&str, Change); 2] = [
        ("chromosome", |mapping| mapping.chrom = "chr2".to_string()),
        ("range", |mapping| mapping.max_pos += 1),
    ];
    for (what, change) in changes {
        let (tmp, _) = build_carrier_dataset(&carrier_variants("chr1", 24), 8);
        let roar = tmp.path().join("dataset.roar");
        let mut repeat = None;
        edit_file_mappings(&roar, |mappings| {
            let mut conflicting = mappings[0].clone();
            change(&mut conflicting);
            repeat = Some((mappings[0].clone(), conflicting.clone()));
            mappings.push(conflicting);
        });
        let (first, second) = repeat.unwrap();
        let error = match ParquetGenotypeRepository::new(&roar) {
            Ok(_) => panic!("a conflicting {what} repeat must fail the open"),
            Err(error) => error.to_string(),
        };
        for entry in [&first, &second] {
            let named = format!("{} {}-{}", entry.chrom, entry.min_pos, entry.max_pos);
            assert!(error.contains(&named), "{what}: {named} missing from {error}");
        }
        assert!(error.contains(&first.file_path), "{what}: {error}");
    }
}

/// A file listed again with an identical entry opens with one warning
/// naming it, and every reader sees one entry: the planner and the
/// stream yield each variant once, as without the repeat.
#[test]
fn a_file_listed_twice_identically_is_read_once_with_one_warning() {
    let variants = carrier_variants("chr1", 24);
    let (tmp, original) = build_carrier_dataset(&variants, 8);
    let roar = tmp.path().join("dataset.roar");
    let mut repeated = String::new();
    let stored = edit_file_mappings(&roar, |mappings| {
        repeated = mappings[0].file_path.clone();
        mappings.push(mappings[0].clone());
    });
    assert_eq!(stored, 2 * variants.len(), "the stored total counts the repeat");
    let (repo, warnings) = warnings_of(|| ParquetGenotypeRepository::new(&roar).expect("open"));
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains(&format!("'{repeated}'")) && warnings[0].contains("metadata.json"),
        "{warnings:?}"
    );
    assert!(!warnings[0].contains("stays as stored"), "{warnings:?}");

    assert_eq!(repo.metadata.file_mappings, original.metadata.file_mappings);
    assert_eq!(
        repo.metadata.total_entity_count,
        original.metadata.total_entity_count
    );
    let ((), later) = warnings_of(|| {
        assert_eq!(planned_segments(&repo), planned_segments(&original));
        let ids: Vec<String> = variants.iter().map(|(id, _)| id.clone()).collect();
        assert_eq!(streamed_ids(&repo), ids);
    });
    assert!(later.is_empty(), "planning and streaming warn no more: {later:?}");
}

/// When an entry has no row count, the total cannot be re-counted: the open
/// keeps the stored one and its warning says so.
#[test]
fn a_repeat_beside_an_entry_with_no_row_count_keeps_the_stored_total() {
    let mut variants = carrier_variants("chr1", 12);
    variants.extend(carrier_variants("chr2", 6));
    let (tmp, original) = build_carrier_dataset(&variants, 4);
    let roar = tmp.path().join("dataset.roar");
    let stored = edit_file_mappings(&roar, |mappings| {
        let chr1 = mappings.iter().position(|m| m.chrom == "chr1").unwrap();
        let chr2 = mappings.iter().position(|m| m.chrom == "chr2").unwrap();
        mappings[chr2].row_count = 0;
        mappings.push(mappings[chr1].clone());
    });
    assert_eq!(stored, 24);
    let (repo, warnings) = warnings_of(|| ParquetGenotypeRepository::new(&roar).expect("open"));
    assert_eq!(repo.metadata.total_entity_count, stored);
    assert_eq!(
        repo.metadata.file_mappings.len(),
        original.metadata.file_mappings.len()
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("total_entity_count stays as stored (24)"),
        "{warnings:?}"
    );
}

/// An identical repeat supplies the row count its first entry lacks, so the
/// total is re-counted from both files' counts.
#[test]
fn an_identical_repeat_supplies_the_row_count_the_first_entry_lacks() {
    let mut variants = carrier_variants("chr1", 12);
    variants.extend(carrier_variants("chr2", 6));
    let (tmp, original) = build_carrier_dataset(&variants, 4);
    let roar = tmp.path().join("dataset.roar");
    edit_file_mappings(&roar, |mappings| {
        let counted = mappings[0].clone();
        mappings[0].row_count = 0;
        mappings.push(counted);
    });
    let (repo, warnings) = warnings_of(|| ParquetGenotypeRepository::new(&roar).expect("open"));
    assert_eq!(repo.metadata.file_mappings, original.metadata.file_mappings);
    assert_eq!(repo.metadata.total_entity_count, variants.len());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(!warnings[0].contains("stays as stored"), "{warnings:?}");
}

/// A dataset read from an object store settles an identical repeat as a
/// local one does: one warning, one entry per file, each variant once.
#[test]
fn an_object_store_open_reads_a_repeated_file_once_with_one_warning() {
    let variants = carrier_variants("chr1", 24);
    let (tmp, original) = build_carrier_dataset(&variants, 8);
    let roar = tmp.path().join("dataset.roar");
    edit_file_mappings(&roar, |mappings| mappings.push(mappings[0].clone()));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let objects = original
        .metadata
        .file_mappings
        .iter()
        .map(|mapping| mapping.file_path.as_str())
        .chain(["metadata.json"]);
    for object in objects {
        let bytes = std::fs::read(roar.join(object)).unwrap();
        ensure_object_store_runtime()
            .block_on(store.put(&ObjectPath::from(object), Bytes::from(bytes).into()))
            .expect("populate the in-memory store");
    }

    let (repo, warnings) = warnings_of(|| {
        ParquetGenotypeRepository::open_store_for_test(store).expect("open from the store")
    });
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains(&format!("'{}'", original.metadata.file_mappings[0].file_path)),
        "{warnings:?}"
    );
    assert_eq!(repo.metadata.file_mappings, original.metadata.file_mappings);
    assert_eq!(repo.metadata.total_entity_count, variants.len());
    assert_eq!(planned_segments(&repo), planned_segments(&original));
}

/// The warning names at most five repeated paths and counts the rest.
#[test]
fn the_repeated_paths_warning_names_five_and_counts_the_rest() {
    let repeats: Vec<String> = (0..7).map(|k| format!("part-{k}.parquet")).collect();
    let warning = crate::parquet_utils::repeated_paths_warning(&repeats, None);
    assert!(warning.contains("lists 7 file path(s)"), "{warning}");
    assert!(warning.contains("'part-4.parquet' and 2 more"), "{warning}");
    assert!(!warning.contains("part-5"), "{warning}");
    assert!(warning.contains("Remove the repeated entries"), "{warning}");
    assert!(!warning.contains("total_entity_count"), "{warning}");
}

/// A PLINK export of a dataset whose metadata repeats a file writes each
/// variant once.
#[test]
fn an_export_of_repeated_metadata_writes_each_variant_once() {
    let variants = carrier_variants("chr1", 24);
    let (tmp, _) = build_carrier_dataset(&variants, 8);
    let roar = tmp.path().join("dataset.roar");
    edit_file_mappings(&roar, |mappings| mappings.push(mappings[0].clone()));
    let prefix = tmp.path().join("exported");
    let result = crate::plink_export::PlinkExporter::new(crate::plink_export::PlinkExportConfig {
        input_path: roar.display().to_string(),
        output_prefix: prefix.display().to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .execute()
    .expect("export");
    assert_eq!(result.variants_written, variants.len());
    let bim = std::fs::read_to_string(&result.bim_path).unwrap();
    assert_eq!(bim.lines().count(), variants.len());
}

/// Narrowing a dataset whose metadata repeats a file keeps one entry for
/// it, and the narrowed variant count is the chromosome's.
#[test]
fn narrowing_repeated_metadata_keeps_one_entry_per_file() {
    let mut variants = carrier_variants("chr1", 12);
    variants.extend(carrier_variants("chr2", 12));
    let (tmp, _) = build_carrier_dataset(&variants, 4);
    let roar = tmp.path().join("dataset.roar");
    edit_file_mappings(&roar, |mappings| {
        let chr2 = mappings
            .iter()
            .find(|mapping| mapping.chrom == "chr2")
            .expect("a chr2 file")
            .clone();
        mappings.push(chr2);
    });
    let mut repo = ParquetGenotypeRepository::new(&roar).expect("open");
    repo.retain_chromosomes(Some(&["chr2".to_string()]))
        .expect("narrow");
    let paths: Vec<&str> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|mapping| mapping.file_path.as_str())
        .collect();
    let unique: HashSet<&str> = paths.iter().copied().collect();
    assert_eq!(paths.len(), unique.len(), "{paths:?}");
    assert!(repo.metadata.file_mappings.iter().all(|m| m.chrom == "chr2"));
    assert_eq!(repo.metadata.total_entity_count, 12);
    assert_eq!(streamed_ids(&repo).len(), 12);
}
