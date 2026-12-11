//! A real wide-table load stays inside the per-phenotype byte bound that
//! sizes availability chunks, and kept scans stay inside their estimate. A
//! process-wide counting allocator measures them, so the tests take
//! [`SERIAL`] and never run at the same time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};

use empiroar_repos::phenotype_repo::{
    load_phenotypes, ParquetWidePhenotypeRepo, PhenotypeRepository, PhenotypeType,
};
use polars::prelude::*;

struct Counting;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(bytes: usize) {
    let now = CURRENT.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            grow(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(ptr, layout, new_size) };
        if !moved.is_null() {
            CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
            grow(new_size);
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Peak bytes allocated above the starting level while `load` runs.
fn peak_during<T>(load: impl FnOnce() -> T) -> (usize, T) {
    let start = CURRENT.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let value = load();
    (PEAK.load(Ordering::Relaxed).saturating_sub(start), value)
}

const LISTED: usize = 4_000;
const ROWS_PER_SHARD: usize = 60_000;

/// Two shards of 60,000 rows each; only the first 4,000 rows' samples are
/// listed. Nullable Float64 and Int64 quantitative columns and 0/1 binary
/// columns, so the decoded columns dwarf the listed-sample payload.
fn write_table(dir: &std::path::Path) -> Result<(), Box<dyn Error>> {
    for shard in 0..2 {
        let rows = shard * ROWS_PER_SHARD..(shard + 1) * ROWS_PER_SHARD;
        let mut frame = df!(
            "eid" => rows.clone().map(|i| format!("S{i}")).collect::<Vec<_>>(),
            "qt_f64_a" => rows.clone().map(|i| (i % 11 != 0).then_some(i as f64 * 0.5)).collect::<Vec<_>>(),
            "qt_f64_b" => rows.clone().map(|i| (i % 5 != 0).then_some((i % 997) as f64)).collect::<Vec<_>>(),
            "qt_i64" => rows.clone().map(|i| (i % 7 != 0).then_some((i % 9_973) as i64)).collect::<Vec<_>>(),
            "bt_a" => rows.clone().map(|i| (i % 13 != 0).then_some(f64::from(u8::from(i % 3 == 0)))).collect::<Vec<_>>(),
            "bt_b" => rows.clone().map(|i| (i % 17 != 0).then_some(f64::from(u8::from(i % 4 == 0)))).collect::<Vec<_>>(),
        )?;
        ParquetWriter::new(std::fs::File::create(
            dir.join(format!("shard{shard}.parquet")),
        )?)
        .finish(&mut frame)?;
    }
    Ok(())
}

/// Bytes still allocated after `work` returns and its result is dropped.
fn resident_after<T>(work: impl FnOnce() -> T) -> (usize, T) {
    let start = CURRENT.load(Ordering::Relaxed);
    let value = work();
    (CURRENT.load(Ordering::Relaxed).saturating_sub(start), value)
}

const WIDE_COLUMNS: usize = 1_000;
const WIDE_ROWS: usize = 400;

/// `shards` files of 1,000 nullable Float64 columns over `WIDE_ROWS` rows
/// each, in `row_groups` row groups. With `same_samples` every shard holds
/// the same rows; otherwise shard k holds its own samples.
fn write_wide_table(
    dir: &std::path::Path,
    shards: usize,
    row_groups: usize,
    same_samples: bool,
) -> Result<(), Box<dyn Error>> {
    for shard in 0..shards {
        let first = if same_samples { 0 } else { shard * WIDE_ROWS };
        let rows = first..first + WIDE_ROWS;
        let mut columns = vec![Column::new(
            "eid".into(),
            rows.clone().map(|i| format!("S{i}")).collect::<Vec<_>>(),
        )];
        for j in 0..WIDE_COLUMNS {
            columns.push(Column::new(
                format!("p{j:04}").into(),
                rows.clone()
                    .map(|i| ((i + j) % 9 != 0).then_some((i * j % 101) as f64))
                    .collect::<Vec<_>>(),
            ));
        }
        ParquetWriter::new(std::fs::File::create(
            dir.join(format!("shard{shard}.parquet")),
        )?)
        .with_row_group_size(Some(WIDE_ROWS / row_groups))
        .finish(&mut DataFrame::new_infer_height(columns)?)?;
    }
    Ok(())
}

/// On-disk footer length: the metadata length before the trailing `PAR1`.
fn footer_length(path: &std::path::Path) -> Result<usize, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let n = bytes.len();
    Ok(u32::from_le_bytes(bytes[n - 8..n - 4].try_into()?) as usize)
}

/// Bytes resident after opening `dir` and loading one column, with
/// `kept_scan_budget`, and the repository.
fn resident_after_one_load(
    dir: &std::path::Path,
    n_samples: usize,
    kept_scan_budget: usize,
) -> Result<(usize, ParquetWidePhenotypeRepo), Box<dyn Error>> {
    let (resident, repo) = resident_after(|| {
        let repo = ParquetWidePhenotypeRepo::new(
            dir,
            (0..n_samples).map(|i| format!("S{i}")).collect(),
            Some("eid".to_string()),
        )
        .with_kept_scan_budget(kept_scan_budget);
        load_phenotypes(&repo, &["p0000".to_string()], None).map(|_| repo)
    });
    Ok((resident, repo?))
}

/// What kept scans hold, measured as resident bytes with the default budget
/// minus resident bytes with none, is bounded by the table's footer-based
/// estimate at 1, 4 and 20 row groups.
#[test]
fn the_kept_scan_estimate_bounds_measured_footer_memory() -> Result<(), Box<dyn Error>> {
    let _serial = serial();
    let warm = tempfile::tempdir()?;
    write_wide_table(warm.path(), 1, 1, false)?;
    resident_after_one_load(warm.path(), WIDE_ROWS, 0)?;
    for row_groups in [1, 4, 20] {
        let dir = tempfile::tempdir()?;
        write_wide_table(dir.path(), 2, row_groups, false)?;
        let footers: usize = (0..2)
            .map(|s| footer_length(&dir.path().join(format!("shard{s}.parquet"))))
            .sum::<Result<_, _>>()?;
        let (without, none) = resident_after_one_load(dir.path(), 2 * WIDE_ROWS, 0)?;
        let (with, kept) = resident_after_one_load(dir.path(), 2 * WIDE_ROWS, usize::MAX)?;
        assert_eq!(none.kept_scan_bytes(), 0);
        let measured = with.saturating_sub(without);
        let estimate = kept.kept_scan_bytes();
        eprintln!(
            "row groups {row_groups:>2}: kept scans hold {measured} B, {:.1} B per column per shard, {:.2} B per footer byte; estimate {estimate} B",
            measured as f64 / (2 * (WIDE_COLUMNS + 1)) as f64,
            measured as f64 / footers as f64
        );
        assert!(
            measured <= estimate,
            "{row_groups} row groups: {measured} B above estimate {estimate} B"
        );
        drop((none, kept));
    }
    Ok(())
}

/// Shards with the same samples and schema share one row map and one
/// column list: four such shards hold about what one does.
#[test]
fn identical_shards_share_their_row_map_and_schema() -> Result<(), Box<dyn Error>> {
    let _serial = serial();
    let one = tempfile::tempdir()?;
    write_wide_table(one.path(), 1, 1, true)?;
    let four = tempfile::tempdir()?;
    write_wide_table(four.path(), 4, 1, true)?;
    resident_after_one_load(one.path(), WIDE_ROWS, 0)?;
    let (resident_one, _one) = resident_after_one_load(one.path(), WIDE_ROWS, 0)?;
    let (resident_four, _four) = resident_after_one_load(four.path(), WIDE_ROWS, 0)?;
    let row_map = WIDE_ROWS * 4;
    eprintln!("one shard {resident_one} B, four identical shards {resident_four} B");
    assert!(
        resident_four < resident_one + row_map + 4 * 1024,
        "four identical shards hold {resident_four} B against {resident_one} B for one"
    );
    Ok(())
}

#[test]
fn a_wide_load_stays_inside_its_per_phenotype_byte_bound() -> Result<(), Box<dyn Error>> {
    let _serial = serial();
    let temp = tempfile::tempdir()?;
    write_table(temp.path())?;
    let ids = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    let all = ids(&["qt_f64_a", "qt_f64_b", "qt_i64", "bt_a", "bt_b"]);
    // Polars' pools and caches are allocated by the first scan of any file.
    load_phenotypes(
        &ParquetWidePhenotypeRepo::new(temp.path(), Vec::new(), Some("eid".to_string())),
        &all,
        None,
    )?;

    // What a run keeps after opening the table and loading once: kept scans
    // with their footers, schemas and the row maps.
    let (resident, repo) = resident_after(|| {
        let repo = ParquetWidePhenotypeRepo::new(
            temp.path(),
            (0..LISTED).map(|i| format!("S{i}")).collect(),
            Some("eid".to_string()),
        );
        load_phenotypes(&repo, &all, None).map(|_| repo)
    });
    let repo = repo?;
    let listed_ids = LISTED * 8;
    let row_maps = 2 * ROWS_PER_SHARD * 4;
    eprintln!(
        "narrow table resident after open and one load: {resident} B (row maps {row_maps} B)"
    );
    assert!(
        resident <= row_maps + listed_ids * 16 + (1 << 20),
        "{resident} B"
    );

    let per_phenotype = repo.load_bytes_per_phenotype()?;

    for (explicit, requested) in [
        (None, all.clone()),
        (
            Some(PhenotypeType::Quantitative),
            ids(&["qt_f64_a", "qt_f64_b", "qt_i64"]),
        ),
        (Some(PhenotypeType::Binary), ids(&["bt_a", "bt_b"])),
    ] {
        let (peak, loaded) = peak_during(|| load_phenotypes(&repo, &requested, explicit.as_ref()));
        let loaded = loaded?;
        assert_eq!(loaded.trait_types.len(), requested.len());
        let bound = requested.len() * per_phenotype;
        eprintln!(
            "{explicit:?}: peak {peak} B, bound {bound} B, {:.1} B per phenotype row",
            peak as f64 / (requested.len() * ROWS_PER_SHARD) as f64
        );
        assert!(
            peak <= bound,
            "{explicit:?}: peak {peak} B above bound {bound} B"
        );
    }
    Ok(())
}
