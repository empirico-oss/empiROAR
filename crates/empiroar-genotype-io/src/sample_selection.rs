//! Which samples an export writes, and what their indices become.
//!
//! Every genotype record in a ROAR dataset addresses samples by their position
//! in `metadata.sample_ids`. Exporting a subset therefore has two halves that
//! must agree: the cohort list the output header carries (a `.fam` file, a VCF
//! `#CHROM` line) and the re-indexing of every per-sample bitmap into the
//! contiguous `0..kept` space that list implies. Deriving those two halves at
//! two call sites is how a `.fam` and a `.bed` come to disagree about who
//! sample 3 is, so `SampleSelection` derives both from one resolution and
//! exposes no way to obtain one without the other.

use std::collections::HashSet;
use std::error::Error;

use croaring::Bitmap;
use log::warn;

/// Flag and path of one sample-id file, so an empty intersection can name
/// the file the caller opened. The selection does not reopen it.
#[derive(Debug, Clone, Copy)]
pub struct SampleFilterProvenance<'a> {
    pub flag: &'a str,
    pub path: &'a str,
}

/// A cohort subset, in source order, together with the index remapping it implies.
#[derive(Debug, Clone)]
pub struct SampleSelection {
    kept_sample_ids: Vec<String>,
    /// Source sample index -> exported index; `None` for a dropped sample.
    ///
    /// Itself `None` for the identity selection — every source sample kept, in
    /// source order — which is the common case and the one that must stay free:
    /// no allocation, and no per-sample indirection on the encode path.
    index_mapping: Option<Vec<Option<u32>>>,
}

impl SampleSelection {
    /// Keep every sample, in source order.
    pub fn all(source_sample_ids: &[String]) -> Self {
        Self {
            kept_sample_ids: source_sample_ids.to_vec(),
            index_mapping: None,
        }
    }

    /// Resolve include/exclude ID sets against the source cohort.
    ///
    /// Source order is preserved rather than the order of the include file:
    /// an exported cohort is a subsequence of the input's, so a dataset
    /// exported twice with two differently-ordered include files yields the
    /// same sample order both times. `exclude` wins over `include` for an ID
    /// named by both.
    ///
    /// Errors when nothing remains — an export with zero samples is a
    /// mistyped ID file far more often than an intent, and the formats
    /// downstream cannot express it (a zero-sample `.bed` has one byte per
    /// variant that decodes as four hom-ref calls). `include_file` /
    /// `exclude_file` name that file; they are not read again.
    ///
    /// When both filters are set and the intersection is empty, the error
    /// names the include file when one was passed. It names the exclude
    /// file only when no include file was passed. A non-empty include set
    /// of unknown ids is still an include miss.
    pub fn resolve(
        source_sample_ids: &[String],
        include: Option<&HashSet<String>>,
        exclude: Option<&HashSet<String>>,
        include_file: Option<SampleFilterProvenance<'_>>,
        exclude_file: Option<SampleFilterProvenance<'_>>,
    ) -> Result<Self, Box<dyn Error>> {
        if include.is_none() && exclude.is_none() {
            return Ok(Self::all(source_sample_ids));
        }

        let kept_sample_ids: Vec<String> = source_sample_ids
            .iter()
            .filter(|id| include.is_none_or(|set| set.contains(*id)))
            .filter(|id| exclude.is_none_or(|set| !set.contains(*id)))
            .cloned()
            .collect();

        if kept_sample_ids.is_empty() {
            return Err(empty_intersection_message(
                source_sample_ids,
                include,
                exclude,
                include_file,
                exclude_file,
            )
            .into());
        }

        if let Some(include) = include {
            let source: HashSet<&str> = source_sample_ids.iter().map(String::as_str).collect();
            let unknown = include
                .iter()
                .filter(|id| !source.contains(id.as_str()))
                .count();
            if unknown > 0 {
                warn!(
                    "Sample filter names {} ID(s) absent from the dataset's {} samples; \
                     they are ignored",
                    unknown,
                    source_sample_ids.len()
                );
            }
        }

        // A kept list the same length as the source list is the source list:
        // the filter above preserves order, so equal lengths make the
        // selection provably the identity and the mapping pure overhead.
        if kept_sample_ids.len() == source_sample_ids.len() {
            return Ok(Self {
                kept_sample_ids,
                index_mapping: None,
            });
        }

        let kept: HashSet<&str> = kept_sample_ids.iter().map(String::as_str).collect();
        let mut index_mapping = vec![None; source_sample_ids.len()];
        let mut next_exported_index = 0u32;
        for (source_index, id) in source_sample_ids.iter().enumerate() {
            if kept.contains(id.as_str()) {
                index_mapping[source_index] = Some(next_exported_index);
                next_exported_index += 1;
            }
        }

        Ok(Self {
            kept_sample_ids,
            index_mapping: Some(index_mapping),
        })
    }

    /// The exported cohort, in export order. Write headers from this, never
    /// from the source list.
    pub fn kept_sample_ids(&self) -> &[String] {
        &self.kept_sample_ids
    }

    /// How many samples the export writes — the width every packed record uses.
    pub fn kept_count(&self) -> usize {
        self.kept_sample_ids.len()
    }

    /// How many samples the dataset holds — the width stored genotypes are
    /// addressed in, and the one Tier-A orientation must complement against.
    /// Carried here so a caller cannot pair one dataset's selection with
    /// another's cohort size.
    pub fn source_count(&self) -> usize {
        match &self.index_mapping {
            None => self.kept_sample_ids.len(),
            Some(mapping) => mapping.len(),
        }
    }

    /// Whether every source sample is kept at its own index.
    pub fn is_identity(&self) -> bool {
        self.index_mapping.is_none()
    }

    /// Translate a source sample index into its exported index.
    ///
    /// `None` covers both "this sample was filtered out" and "this index is
    /// past the cohort", so callers need no separate bounds check. The mapping
    /// is injective, which is what lets an encoder that resolves overlapping
    /// bitmaps by write order keep that resolution after translation.
    #[inline]
    pub fn exported_index(&self, source_index: u32) -> Option<u32> {
        match &self.index_mapping {
            None => (source_index < self.kept_sample_ids.len() as u32).then_some(source_index),
            Some(mapping) => mapping.get(source_index as usize).copied().flatten(),
        }
    }

    /// Rewrite a per-sample bitmap from source indices into exported indices.
    ///
    /// For consumers that must materialise re-indexed bitmaps; an encoder that
    /// walks a bitmap once should call [`Self::exported_index`] as it goes
    /// instead, which allocates nothing.
    pub fn reindex_bitmap(&self, bitmap: &mut Bitmap) {
        if self.is_identity() || bitmap.cardinality() == 0 {
            return;
        }
        let mut reindexed = Bitmap::new();
        for source_index in bitmap.iter() {
            if let Some(exported_index) = self.exported_index(source_index) {
                reindexed.add(exported_index);
            }
        }
        *bitmap = reindexed;
    }
}

/// An id from `requested` that is not in the dataset. HashSet order is not
/// the file order; any absent id is a miss, and a present id is not.
fn absent_sample_id<'a>(
    requested: Option<&'a HashSet<String>>,
    source_sample_ids: &'a [String],
) -> Option<&'a str> {
    let source: HashSet<&str> = source_sample_ids.iter().map(String::as_str).collect();
    requested
        .and_then(|set| set.iter().find(|id| !source.contains(id.as_str())))
        .map(String::as_str)
}

fn empty_intersection_message(
    source_sample_ids: &[String],
    include: Option<&HashSet<String>>,
    exclude: Option<&HashSet<String>>,
    include_file: Option<SampleFilterProvenance<'_>>,
    exclude_file: Option<SampleFilterProvenance<'_>>,
) -> String {
    let dataset = source_sample_ids
        .first()
        .map(String::as_str)
        .unwrap_or("(none)");
    // Quote an id from the named file that is absent from the dataset. An
    // include file is named first. When every id in that file is present, the
    // other file removed the remaining cohort — do not quote a dataset id as
    // if it were the miss.
    if let Some(file) = include_file {
        if let Some(missing) = absent_sample_id(include, source_sample_ids) {
            return format!(
                "No samples remain after sample filtering. {} '{}' requested '{missing}' but the dataset sample ids include '{dataset}'.",
                file.flag, file.path
            );
        }
        if let Some(exclude) = exclude_file {
            return format!(
                "No samples remain after sample filtering. {} '{}' removed the remaining cohort. {} '{}' named only ids present in the dataset, which include '{dataset}'.",
                exclude.flag, exclude.path, file.flag, file.path
            );
        }
        return format!(
            "No samples remain after sample filtering. {} '{}' requested '(none)' but the dataset sample ids include '{dataset}'.",
            file.flag, file.path
        );
    }
    if let Some(file) = exclude_file {
        if let Some(missing) = absent_sample_id(exclude, source_sample_ids) {
            return format!(
                "No samples remain after sample filtering. {} '{}' requested '{missing}' but the dataset sample ids include '{dataset}'.",
                file.flag, file.path
            );
        }
        return format!(
            "No samples remain after sample filtering. {} '{}' removed the remaining cohort. Every id in that file is present in the dataset, which includes '{dataset}'.",
            file.flag, file.path
        );
    }
    format!(
        "No samples remain after sample filtering. Requested '(none)' but the dataset sample ids include '{dataset}'."
    )
}

/// Sample-id file as the set [`SampleSelection::resolve`] already expects.
/// One read; order is discarded because the selection emits dataset order.
/// `None` is "no file", not an empty file — an empty file is still an error.
pub fn load_optional_sample_id_set(
    path: Option<&str>,
) -> Result<Option<HashSet<String>>, Box<dyn Error>> {
    path.map(load_sample_id_set).transpose()
}

/// Sample-id file as the set [`SampleSelection::resolve`] already expects.
/// One read; order is discarded because the selection emits dataset order.
pub fn load_sample_id_set(path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    Ok(
        empiroar_identity::sample_set_config::read_sample_ids_from_file(path)?
            .into_iter()
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn set(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn bitmap(indices: &[u32]) -> Bitmap {
        let mut b = Bitmap::new();
        b.add_many(indices);
        b
    }

    #[test]
    fn no_filter_keeps_every_sample_at_its_own_index() {
        let source = ids(&["s0", "s1", "s2"]);
        let selection =
            SampleSelection::resolve(&source, None, None, None, None).expect("no filter is legal");
        assert!(selection.is_identity());
        assert_eq!(selection.kept_sample_ids(), source.as_slice());
        assert_eq!(selection.kept_count(), 3);
        for i in 0..3 {
            assert_eq!(selection.exported_index(i), Some(i));
        }
    }

    #[test]
    fn an_index_past_the_cohort_has_no_exported_index() {
        let selection = SampleSelection::all(&ids(&["s0", "s1"]));
        assert_eq!(selection.exported_index(1), Some(1));
        assert_eq!(selection.exported_index(2), None);

        let source = ids(&["s0", "s1", "s2"]);
        let subset = SampleSelection::resolve(&source, Some(&set(&["s0"])), None, None, None)
            .expect("one sample remains");
        assert_eq!(subset.exported_index(3), None);
    }

    #[test]
    fn the_source_width_survives_filtering() {
        let source = ids(&["s0", "s1", "s2", "s3", "s4"]);
        let selection =
            SampleSelection::resolve(&source, Some(&set(&["s1", "s3"])), None, None, None)
                .expect("two samples remain");
        assert_eq!(selection.kept_count(), 2, "the exported width");
        assert_eq!(
            selection.source_count(),
            5,
            "the stored width, which Tier-A orientation complements against"
        );
        assert_eq!(SampleSelection::all(&source).source_count(), 5);
    }

    #[test]
    fn an_include_set_compacts_kept_indices_and_drops_the_rest() {
        let source = ids(&["s0", "s1", "s2", "s3", "s4"]);
        let selection =
            SampleSelection::resolve(&source, Some(&set(&["s1", "s3", "s4"])), None, None, None)
                .expect("three samples remain");

        assert!(!selection.is_identity());
        assert_eq!(
            selection.kept_sample_ids(),
            ids(&["s1", "s3", "s4"]).as_slice()
        );
        assert_eq!(selection.kept_count(), 3);
        assert_eq!(selection.exported_index(0), None);
        assert_eq!(selection.exported_index(1), Some(0));
        assert_eq!(selection.exported_index(2), None);
        assert_eq!(selection.exported_index(3), Some(1));
        assert_eq!(selection.exported_index(4), Some(2));
    }

    #[test]
    fn export_order_follows_the_dataset_not_the_include_file() {
        let source = ids(&["s0", "s1", "s2"]);
        // A HashSet has no order to inherit, so the pin that matters is that
        // two different spellings of the same subset agree with the source.
        for spelling in [set(&["s2", "s0"]), set(&["s0", "s2"])] {
            let selection = SampleSelection::resolve(&source, Some(&spelling), None, None, None)
                .expect("two samples remain");
            assert_eq!(selection.kept_sample_ids(), ids(&["s0", "s2"]).as_slice());
            assert_eq!(selection.exported_index(2), Some(1));
        }
    }

    #[test]
    fn exclude_wins_over_include_for_an_id_named_by_both() {
        let source = ids(&["s0", "s1", "s2"]);
        let selection = SampleSelection::resolve(
            &source,
            Some(&set(&["s0", "s1"])),
            Some(&set(&["s1", "s2"])),
            None,
            None,
        )
        .expect("one sample remains");
        assert_eq!(selection.kept_sample_ids(), ids(&["s0"]).as_slice());
        assert_eq!(selection.exported_index(1), None);
    }

    #[test]
    fn an_include_set_covering_the_whole_cohort_is_the_identity() {
        let source = ids(&["s0", "s1", "s2"]);
        let selection =
            SampleSelection::resolve(&source, Some(&set(&["s0", "s1", "s2"])), None, None, None)
                .expect("every sample remains");
        assert!(
            selection.is_identity(),
            "a full-cohort include list must not pay for a mapping"
        );
        assert_eq!(selection.kept_sample_ids(), source.as_slice());
    }

    #[test]
    fn unknown_ids_in_the_include_set_are_ignored_not_fatal() {
        let source = ids(&["s0", "s1"]);
        let selection =
            SampleSelection::resolve(&source, Some(&set(&["s1", "nope"])), None, None, None)
                .expect("unknown IDs must not fail the export");
        assert_eq!(selection.kept_sample_ids(), ids(&["s1"]).as_slice());
        assert_eq!(selection.kept_count(), 1);
    }

    #[test]
    fn an_empty_selection_is_an_error_not_a_zero_sample_export() {
        let source = ids(&["s0", "s1"]);
        let include = SampleFilterProvenance {
            flag: "--filter-samples",
            path: "keep.txt",
        };
        let err =
            SampleSelection::resolve(&source, Some(&set(&["nobody"])), None, Some(include), None)
                .expect_err("an empty cohort must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("No samples remain"),
            "message should name the cause, got: {msg}"
        );
        assert!(msg.contains("--filter-samples"), "{msg}");
        assert!(msg.contains("keep.txt"), "{msg}");
        assert!(msg.contains("nobody"), "{msg}");
        assert!(msg.contains("s0"), "{msg}");

        let exclude = SampleFilterProvenance {
            flag: "--exclude-samples",
            path: "drop.txt",
        };
        let err = SampleSelection::resolve(
            &source,
            None,
            Some(&set(&["s0", "s1"])),
            None,
            Some(exclude),
        )
        .expect_err("excluding everyone must be refused");
        let msg = err.to_string();
        assert!(msg.contains("No samples remain"), "{msg}");
        assert!(msg.contains("--exclude-samples"), "{msg}");
        assert!(msg.contains("drop.txt"), "{msg}");
        assert!(
            msg.contains("removed the remaining cohort"),
            "every exclude id is present, so the file removed the cohort: {msg}"
        );
        assert!(msg.contains("Every id in that file is present"), "{msg}");
        assert!(
            msg.contains("which includes 's0'"),
            "a dataset id is a member, not the requested miss: {msg}"
        );
        assert!(
            !msg.contains("requested 's0'") && !msg.contains("requested 's1'"),
            "a present id must not be quoted as the miss: {msg}"
        );
    }

    #[test]
    fn an_exclude_file_that_holds_only_present_ids_is_not_quoted_as_a_miss() {
        let source = ids(&["s0", "s1"]);
        let exclude = SampleFilterProvenance {
            flag: "--exclude-samples",
            path: "drop.txt",
        };
        let err = SampleSelection::resolve(
            &source,
            None,
            Some(&set(&["s1", "s0"])),
            None,
            Some(exclude),
        )
        .expect_err("excluding everyone must be refused");
        let msg = err.to_string();
        assert_eq!(
            msg,
            "No samples remain after sample filtering. --exclude-samples 'drop.txt' removed the remaining cohort. Every id in that file is present in the dataset, which includes 's0'."
        );
    }

    #[test]
    fn an_include_of_unknown_ids_is_named_even_when_exclude_empties_the_rest() {
        let source = ids(&["s0", "s1"]);
        let include = SampleFilterProvenance {
            flag: "--filter-samples",
            path: "keep.txt",
        };
        let exclude = SampleFilterProvenance {
            flag: "--exclude-samples",
            path: "drop.txt",
        };
        let err = SampleSelection::resolve(
            &source,
            Some(&set(&["nobody"])),
            Some(&set(&["s0", "s1"])),
            Some(include),
            Some(exclude),
        )
        .expect_err("the include missed and the exclude emptied the cohort");
        let msg = err.to_string();
        assert!(msg.contains("--filter-samples"), "{msg}");
        assert!(msg.contains("keep.txt"), "{msg}");
        assert!(msg.contains("nobody"), "{msg}");
        assert!(
            !msg.contains("--exclude-samples"),
            "the include file was passed, so the exclude file is not the one to quote: {msg}"
        );
    }

    #[test]
    fn reindexing_compacts_a_bitmap_and_drops_unselected_samples() {
        let source = ids(&["s0", "s1", "s2", "s3", "s4"]);
        let selection =
            SampleSelection::resolve(&source, Some(&set(&["s1", "s3", "s4"])), None, None, None)
                .expect("three samples remain");

        let mut b = bitmap(&[0, 1, 4]);
        selection.reindex_bitmap(&mut b);
        assert_eq!(b.to_vec(), vec![0, 2], "s0 dropped, s1 -> 0, s4 -> 2");

        let mut untouched = bitmap(&[0, 2]);
        SampleSelection::all(&source).reindex_bitmap(&mut untouched);
        assert_eq!(
            untouched.to_vec(),
            vec![0, 2],
            "the identity selection must not renumber anything"
        );
    }

    #[test]
    fn an_exclude_fam_keeps_the_dataset_id_it_does_not_name() {
        let source = ids(&["SAMPLE_A", "SAMPLE_B", "SAMPLE_C"]);
        let mut fam = tempfile::NamedTempFile::new().expect("temp fam");
        writeln!(
            fam,
            "FAM001A SAMPLE_A 0 0 1 -9\nFAM001B SAMPLE_B 0 0 2 -9\n"
        )
        .expect("write fam");
        let path = fam.path().to_str().expect("utf8 path");
        let exclude = load_sample_id_set(path).expect("read exclude fam");
        let selection = SampleSelection::resolve(
            &source,
            None,
            Some(&exclude),
            None,
            Some(SampleFilterProvenance {
                flag: "--exclude-samples",
                path,
            }),
        )
        .expect("SAMPLE_C remains");
        assert_eq!(selection.kept_sample_ids(), ids(&["SAMPLE_C"]).as_slice());
    }

    #[test]
    fn a_partial_include_keeps_the_ids_that_match() {
        let source = ids(&["SAMPLE_A", "SAMPLE_B", "SAMPLE_C"]);
        let selection = SampleSelection::resolve(
            &source,
            Some(&set(&["SAMPLE_A", "SAMPLE_C", "MISSING"])),
            None,
            None,
            None,
        )
        .expect("a partial miss warns and continues");
        assert_eq!(
            selection.kept_sample_ids(),
            ids(&["SAMPLE_A", "SAMPLE_C"]).as_slice()
        );
    }

    #[test]
    fn reindexing_leaves_an_empty_bitmap_empty() {
        let source = ids(&["s0", "s1", "s2"]);
        let selection = SampleSelection::resolve(&source, Some(&set(&["s2"])), None, None, None)
            .expect("one sample remains");
        let mut b = Bitmap::new();
        selection.reindex_bitmap(&mut b);
        assert_eq!(b.cardinality(), 0);
    }
}
