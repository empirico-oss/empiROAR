//! One LOCO chromosome after it has been aligned to the master sample index.
//!
//! The on-disk contract is unchanged: `sample_id` plus `loco_offset`. The
//! regression reads an `Array1<f64>` in master order, so that is the resident
//! form. A sample with no row is `NaN` and stays out of the presence bitmap.
//! Gather is an index lookup. The string map exists only while a file is
//! being decoded, before the master index is known. The files of a leaf that
//! holds several must cover disjoint samples.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use ahash::AHashMap;
use croaring::Bitmap;
use ndarray::Array1;

/// Identity of one built [`MasterIndex`]. Repositories that share an index
/// share its token, so an alignment check compares two integers instead of
/// rehashing every master sample id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MasterToken(u64);

/// `sample_id -> position` for one master sample list, built once.
#[derive(Debug)]
pub(crate) struct MasterIndex {
    positions: AHashMap<String, usize>,
    token: MasterToken,
    /// Sample ids hashed against this index on any thread: the build, each
    /// [`Self::matches`] and each [`Self::position`].
    #[cfg(test)]
    id_lookups: std::sync::atomic::AtomicUsize,
}

impl MasterIndex {
    pub(crate) fn new(master_sample_ids: &[String]) -> Self {
        static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0);
        Self {
            positions: master_sample_ids
                .iter()
                .enumerate()
                .map(|(index, id)| (id.clone(), index))
                .collect(),
            token: MasterToken(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)),
            #[cfg(test)]
            id_lookups: master_sample_ids.len().into(),
        }
    }

    #[cfg(test)]
    pub(crate) fn id_lookups(&self) -> usize {
        self.id_lookups.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    fn count_lookups(&self, n: usize) {
        self.id_lookups.fetch_add(n, Ordering::SeqCst);
    }

    pub(crate) fn token(&self) -> MasterToken {
        self.token
    }

    #[cfg(test)]
    pub(crate) fn positions(&self) -> &AHashMap<String, usize> {
        &self.positions
    }

    /// The master position of `sample_id`.
    pub(crate) fn position(&self, sample_id: &str) -> Option<usize> {
        #[cfg(test)]
        self.count_lookups(1);
        self.positions.get(sample_id).copied()
    }

    pub(crate) fn len(&self) -> usize {
        self.positions.len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Whether this index is `master_sample_ids` in order. Hashes every id,
    /// so callers check once and keep the token.
    pub(crate) fn matches(&self, master_sample_ids: &[String]) -> bool {
        #[cfg(test)]
        self.count_lookups(master_sample_ids.len());
        self.positions.len() == master_sample_ids.len()
            && master_sample_ids
                .iter()
                .enumerate()
                .all(|(index, id)| self.positions.get(id) == Some(&index))
    }
}

/// Of a set of samples, how many a partition's rows name, and how many of
/// those have a finite offset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SampleCounts {
    pub(crate) matched: usize,
    pub(crate) finite: usize,
}

/// The master index of each row of one file's sample-id column.
///
/// Built in the task that decoded the file and dropped with it. Files do not
/// share a map: WGR writes only each phenotype's finite rows, so the columns
/// of one set differ by phenotype.
#[derive(Debug)]
pub(crate) struct RowMap {
    rows: Vec<Option<u32>>,
    /// No two rows name the same master sample, as WGR writes a file.
    duplicate_free: bool,
}

impl RowMap {
    /// Hashes each row's sample id once.
    pub(crate) fn new(master: &MasterIndex, rows: &OffsetRows) -> Self {
        let rows: Vec<Option<u32>> = rows
            .sample_ids
            .iter()
            .map(|sample_id| master.position(sample_id).map(|index| index as u32))
            .collect();
        let mut seen = Bitmap::new();
        let duplicate_free = rows.iter().flatten().all(|&index| seen.add_checked(index));
        Self {
            rows,
            duplicate_free,
        }
    }

    /// `rows()[i]` is the master index of row `i`, or `None` when that
    /// sample is not in the analysis.
    pub(crate) fn rows(&self) -> &[Option<u32>] {
        &self.rows
    }

    #[cfg(test)]
    pub(crate) fn duplicate_free(&self) -> bool {
        self.duplicate_free
    }
}

/// Rows of one parquet file, in file order.
///
/// Alignment does not hash these ids. The caller interns the sample-id
/// dictionary once and passes an index; each row is one lookup in that
/// dictionary.
#[derive(Debug, Clone)]
pub(crate) struct OffsetRows {
    sample_ids: Vec<String>,
    offsets: Vec<f64>,
}

impl OffsetRows {
    pub(crate) fn new(sample_ids: Vec<String>, offsets: Vec<f64>) -> Self {
        Self {
            sample_ids,
            offsets,
        }
    }

    /// Scatter these rows into an existing master-order vector.
    ///
    /// `row_to_master[i]` is the master index of row `i`, or `None` when that
    /// sample is not in the analysis. A later row for the same sample
    /// overwrites, matching the HashMap insert the previous loader used.
    pub(crate) fn scatter_mapped(
        &self,
        row_to_master: &[Option<u32>],
        aligned: &mut AlignedChromosomeOffsets,
    ) {
        for (row, offset) in self.offsets.iter().enumerate() {
            let Some(Some(index)) = row_to_master.get(row) else {
                continue;
            };
            let index = *index as usize;
            aligned.values[index] = *offset;
            aligned.has_offset.add(index as u32);
        }
    }

    /// How many of `samples` (master indices) these rows name, and how many
    /// they give a finite offset, counting a sample's last row only, as the
    /// scatter keeps it. One pass; builds no master-length vector.
    pub(crate) fn sample_counts(&self, row_to_master: &RowMap, samples: &Bitmap) -> SampleCounts {
        let rows = self.offsets.iter().zip(&row_to_master.rows);
        let mut counts = SampleCounts::default();
        let mut tally = |offset: f64| {
            counts.matched += 1;
            counts.finite += usize::from(offset.is_finite());
        };
        if row_to_master.duplicate_free {
            for (&offset, index) in rows {
                if index.is_some_and(|index| samples.contains(index)) {
                    tally(offset);
                }
            }
        } else {
            let mut seen = Bitmap::new();
            for (&offset, index) in rows.rev() {
                if let Some(index) = *index {
                    if samples.contains(index) && seen.add_checked(index) {
                        tally(offset);
                    }
                }
            }
        }
        counts
    }

    /// Master-aligned vector. A sample with no row is `NaN`.
    ///
    /// Production loads scatter through [`Self::scatter_mapped`]. This copy
    /// remains for the repository tests.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn align(
        self,
        master_index: &AHashMap<String, usize>,
        n_master: usize,
    ) -> AlignedChromosomeOffsets {
        let mut values = Array1::from_elem(n_master, f64::NAN);
        let mut has_offset = Bitmap::new();
        for (sample_id, offset) in self.sample_ids.into_iter().zip(self.offsets) {
            let Some(&index) = master_index.get(&sample_id) else {
                continue;
            };
            values[index] = offset;
            has_offset.add(index as u32);
        }
        AlignedChromosomeOffsets { values, has_offset }
    }
}

/// The samples covered by the files read so far from one LOCO leaf that holds
/// more than one file. A one-file leaf never builds one.
///
/// Coverage is in master-index space: a sample outside the analysis has no
/// offset to disagree about.
#[derive(Debug, Default)]
pub(crate) struct SharedLeafCoverage {
    covered: Bitmap,
    files: Vec<(String, Bitmap)>,
}

impl SharedLeafCoverage {
    /// Record the samples `rows`, read from `file`, cover, or refuse when an
    /// earlier file of the leaf already covers one of them. `row_to_master` is
    /// the mapping the scatter uses for the same rows.
    pub(crate) fn admit(
        &mut self,
        file: &str,
        rows: &OffsetRows,
        row_to_master: &[Option<u32>],
    ) -> Result<(), LeafOverlap> {
        let coverage: Bitmap = row_to_master.iter().flatten().copied().collect();
        if self.covered.intersect(&coverage) {
            return Err(self.overlap(file, rows, row_to_master, &coverage));
        }
        self.covered.or_inplace(&coverage);
        self.files.push((file.to_string(), coverage));
        Ok(())
    }

    fn overlap(
        &self,
        file: &str,
        rows: &OffsetRows,
        row_to_master: &[Option<u32>],
        coverage: &Bitmap,
    ) -> LeafOverlap {
        let master = self
            .covered
            .and(coverage)
            .minimum()
            .expect("intersecting coverage shares a sample");
        let earlier = self
            .files
            .iter()
            .find(|(_, covered)| covered.contains(master))
            .map(|(earlier, _)| earlier.clone())
            .expect("every covered sample came from an earlier file");
        let row = row_to_master
            .iter()
            .position(|&index| index == Some(master))
            .expect("the shared sample is a row of this file");
        LeafOverlap {
            earlier,
            later: file.to_string(),
            sample_id: rows.sample_ids[row].clone(),
        }
    }
}

/// One sample that two files of the same leaf both cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafOverlap {
    earlier: String,
    later: String,
    sample_id: String,
}

impl fmt::Display for LeafOverlap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sample '{}' has an offset in both '{}' and '{}'",
            self.sample_id, self.earlier, self.later
        )
    }
}

/// One chromosome of offsets in master-index order.
#[derive(Debug, Clone)]
pub(crate) struct AlignedChromosomeOffsets {
    values: Array1<f64>,
    has_offset: Bitmap,
}

impl AlignedChromosomeOffsets {
    pub(crate) fn from_aligned(values: Array1<f64>, has_offset: Bitmap) -> Self {
        Self { values, has_offset }
    }

    pub(crate) fn values(&self) -> &Array1<f64> {
        &self.values
    }

    pub(crate) fn has_offset(&self) -> &Bitmap {
        &self.has_offset
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.has_offset.is_empty()
    }

    /// Finite offsets for `sample_ids`, which are a subset of the master list.
    /// `indices` are positions in that subset. A sample absent from the master
    /// index, or present with a non-finite offset, is left out.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn gather(
        &self,
        sample_ids: &[String],
        master_index: &AHashMap<String, usize>,
    ) -> (Array1<f64>, Vec<usize>) {
        let mut offsets = Vec::new();
        let mut indices = Vec::new();
        for (local, sample_id) in sample_ids.iter().enumerate() {
            let Some(&master) = master_index.get(sample_id) else {
                continue;
            };
            if !self.has_offset.contains(master as u32) {
                continue;
            }
            let offset = self.values[master];
            if offset.is_finite() {
                offsets.push(offset);
                indices.push(local);
            }
        }
        (Array1::from_vec(offsets), indices)
    }

    /// Offsets in `sample_ids` order. A sample with no row contributes `0.0`,
    /// which is the historical missing-sample imputation of
    /// `get_offsets_for_chromosome`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn gather_impute_missing(
        &self,
        sample_ids: &[String],
        master_index: &AHashMap<String, usize>,
    ) -> Array1<f64> {
        let mut offsets = Array1::zeros(sample_ids.len());
        for (local, sample_id) in sample_ids.iter().enumerate() {
            let Some(&master) = master_index.get(sample_id) else {
                continue;
            };
            if self.has_offset.contains(master as u32) {
                offsets[local] = self.values[master];
            }
        }
        offsets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(ids: &[String]) -> AHashMap<String, usize> {
        ids.iter()
            .cloned()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect()
    }

    #[test]
    fn aligned_gather_drops_missing_and_non_finite_rows() {
        let master = vec!["s0".into(), "s1".into(), "s2".into(), "s3".into()];
        let rows = OffsetRows::new(
            vec!["s1".into(), "s2".into(), "s3".into()],
            vec![1.5, f64::NAN, -0.25],
        );
        let aligned = rows.align(&index(&master), master.len());

        let asked = vec!["s3".into(), "missing".into(), "s1".into(), "s2".into()];
        let (values, indices) = aligned.gather(&asked, &index(&master));
        assert_eq!(values.to_vec(), vec![-0.25, 1.5]);
        assert_eq!(indices, vec![0, 2]);
    }

    /// The count of `samples` in `rows`, the count the aligned vector of the
    /// same rows gives, and whether the count took the duplicate-free path.
    fn row_and_aligned_counts(
        ids: &[&str],
        offsets: Vec<f64>,
        samples: &[u32],
    ) -> (usize, usize, bool) {
        let master: Vec<String> = ["s0", "s1", "s2", "s3", "s4"].map(String::from).to_vec();
        let rows = OffsetRows::new(ids.iter().map(|id| id.to_string()).collect(), offsets);
        let index = MasterIndex::new(&master);
        let row_to_master = RowMap::new(&index, &rows);
        let samples: Bitmap = samples.iter().copied().collect();
        let counted = rows.sample_counts(&row_to_master, &samples).finite;
        let asked: Vec<String> = samples.iter().map(|i| master[i as usize].clone()).collect();
        let aligned = rows.align(index.positions(), master.len());
        (
            counted,
            aligned.gather(&asked, index.positions()).0.len(),
            row_to_master.duplicate_free(),
        )
    }

    /// The count reads a sample's last row, as the scatter keeps it: s1 ends
    /// finite, s2 is finite, s3 and s4 end NaN.
    #[test]
    fn the_row_count_matches_the_aligned_count_with_repeated_and_nan_rows() {
        let ids = ["s1", "s2", "s1", "s3", "s4", "s4", "absent"];
        let offsets = vec![f64::NAN, 0.2, 0.5, f64::NAN, 0.7, f64::NAN, 0.9];
        assert_eq!(
            row_and_aligned_counts(&ids, offsets, &[1, 2, 3, 4]),
            (2, 2, false)
        );
    }

    /// A column that names each sample once is counted without tracking
    /// which samples were seen.
    #[test]
    fn the_row_count_matches_the_aligned_count_without_repeated_rows() {
        let ids = ["s4", "s1", "s2", "absent", "s3"];
        let offsets = vec![0.7, f64::NAN, 0.2, 0.9, -0.1];
        assert_eq!(
            row_and_aligned_counts(&ids, offsets, &[1, 2, 3]),
            (2, 2, true)
        );
    }

    /// `matched` counts each named sample of the set once, finite or not;
    /// rows for other samples or for ids outside the master do not count.
    #[test]
    fn sample_counts_count_each_named_sample_once() {
        let master: Vec<String> = ["s0", "s1", "s2", "s3"].map(String::from).to_vec();
        let index = MasterIndex::new(&master);
        let samples: Bitmap = [1u32, 2].into_iter().collect();
        for (ids, offsets, expected) in [
            (
                vec!["s1", "s2", "s3", "absent"],
                vec![0.1, f64::NAN, 0.3, 0.4],
                SampleCounts {
                    matched: 2,
                    finite: 1,
                },
            ),
            (
                vec!["s1", "s1", "s3"],
                vec![f64::NAN, 0.2, 0.3],
                SampleCounts {
                    matched: 1,
                    finite: 1,
                },
            ),
            (
                vec!["s0", "s3", "absent"],
                vec![0.1, 0.2, 0.3],
                SampleCounts::default(),
            ),
        ] {
            let rows = OffsetRows::new(ids.iter().map(|id| id.to_string()).collect(), offsets);
            let row_to_master = RowMap::new(&index, &rows);
            assert_eq!(
                rows.sample_counts(&row_to_master, &samples),
                expected,
                "{ids:?}"
            );
        }
    }

    /// A repeated id outside the analysis maps to no sample, so the column
    /// stays on the duplicate-free path.
    #[test]
    fn a_repeated_absent_id_keeps_the_duplicate_free_count() {
        let ids = ["absent", "s1", "absent", "s2", "s3"];
        let offsets = vec![0.9, 0.1, 0.8, f64::NAN, -0.1];
        assert_eq!(
            row_and_aligned_counts(&ids, offsets, &[1, 2, 3]),
            (2, 2, true)
        );
    }

    #[test]
    fn impute_missing_writes_zero_for_an_absent_sample() {
        let master = vec!["s1".into(), "s2".into()];
        let rows = OffsetRows::new(vec!["s1".into(), "s2".into()], vec![1.5, -0.8]);
        let aligned = rows.align(&index(&master), master.len());
        let asked = vec!["s1".into(), "missing".into(), "s2".into()];
        let values = aligned.gather_impute_missing(&asked, &index(&master));
        assert_eq!(values.to_vec(), vec![1.5, 0.0, -0.8]);
    }

    fn rows(ids: &[&str]) -> (OffsetRows, Vec<Option<u32>>) {
        let master = ["s0", "s1", "s2", "s3"];
        let row_to_master = ids
            .iter()
            .map(|id| master.iter().position(|m| m == id).map(|i| i as u32))
            .collect();
        let rows = OffsetRows::new(
            ids.iter().map(|id| id.to_string()).collect(),
            vec![0.0; ids.len()],
        );
        (rows, row_to_master)
    }

    #[test]
    fn a_shared_leaf_refuses_the_first_sample_an_earlier_file_covers() {
        let mut leaf = SharedLeafCoverage::default();
        let (a, a_map) = rows(&["s0", "s1"]);
        let (b, b_map) = rows(&["s2"]);
        let (c, c_map) = rows(&["s3", "s1", "s2"]);
        leaf.admit("a", &a, &a_map).unwrap();
        leaf.admit("b", &b, &b_map).unwrap();
        let overlap = leaf.admit("c", &c, &c_map).unwrap_err();
        assert_eq!(
            overlap.to_string(),
            "sample 's1' has an offset in both 'a' and 'c'"
        );
    }

    #[test]
    fn a_sample_outside_the_master_index_is_not_an_overlap() {
        let mut leaf = SharedLeafCoverage::default();
        let (a, a_map) = rows(&["s0", "absent"]);
        let (b, b_map) = rows(&["absent", "s1"]);
        leaf.admit("a", &a, &a_map).unwrap();
        leaf.admit("b", &b, &b_map).unwrap();
    }
}
