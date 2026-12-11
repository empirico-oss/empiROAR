//! Variant-id allowlists bound per analysis sample set, for one command run.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use ahash::AHashSet;

use crate::variant_source::{
    InlineIds, ResolvedVariantList, SampleSetBinding, VariantListSourceProvenance,
    VariantSourceResolver,
};
use crate::variant_utils::RegionalInterval;

/// Deduplicated variant ids shared by every binding of one source.
///
/// The set and any source-order view hold the same `Arc<str>` elements.
/// [`Clone`] clones that outer `Arc` only. Equality compares set contents,
/// not pointer identity; [`Allowlist::ptr_eq`] is the pointer check.
#[derive(Debug, Clone)]
pub struct Allowlist {
    set: Arc<AHashSet<Arc<str>>>,
    len: usize,
}

impl Allowlist {
    /// Wrap a set the resolver already built while deduplicating.
    ///
    /// `source` and `flag` name an empty list. Callers that already rejected
    /// an empty list still pass them so a later empty wrap cannot lose the
    /// path.
    pub fn from_set(
        set: AHashSet<Arc<str>>,
        source: &str,
        flag: &str,
    ) -> Result<Self, Box<dyn Error>> {
        if set.is_empty() {
            return Err(format!(
                "{flag} '{source}' contains no variant ids. Pass a list with at least one id"
            )
            .into());
        }
        let len = set.len();
        Ok(Self {
            set: Arc::new(set),
            len,
        })
    }

    /// An empty membership set. `contains` is always false, so a filter that
    /// holds this selects nothing. This is not `None`, which means no
    /// restriction.
    pub fn empty() -> Self {
        Self {
            set: Arc::new(AHashSet::new()),
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn contains(&self, id: &str) -> bool {
        self.set.contains(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<str>> {
        self.set.iter()
    }

    pub fn as_set(&self) -> &AHashSet<Arc<str>> {
        &self.set
    }

    /// The shared set. Cloning the returned `Arc` does not copy ids.
    pub fn set(&self) -> &Arc<AHashSet<Arc<str>>> {
        &self.set
    }

    /// True when both handles wrap the same allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.set, &other.set)
    }

    /// Content equality. Walks the sets in place; does not allocate a third.
    pub fn contents_eq(&self, other: &Self) -> bool {
        if self.ptr_eq(other) {
            return true;
        }
        if self.len != other.len {
            return false;
        }
        self.set.iter().all(|id| other.set.contains(id.as_ref()))
    }

    /// The ordered view and this set share `Arc<str>` elements, so the
    /// resolver body has no parallel `Vec<String>`.
    #[cfg(test)]
    pub(crate) fn resident_ids_are_shared_arcs(&self) -> bool {
        self.set.iter().all(|id| Arc::strong_count(id) >= 2)
    }
}

impl PartialEq for Allowlist {
    fn eq(&self, other: &Self) -> bool {
        self.contents_eq(other)
    }
}

impl Eq for Allowlist {}

/// Refuse a regional interval. The set itself was built while resolving.
pub(crate) fn require_explicit_ids(ids: &[Arc<str>]) -> Result<(), Box<dyn Error>> {
    for id in ids {
        if crate::variant_utils::single_regional_interval(id).is_some() {
            return Err(
                "variant-list allowlists used by variant-qc filters must contain explicit variant IDs, not regional intervals"
                    .into(),
            );
        }
    }
    Ok(())
}

/// One sample set's allowlist and the sidecar entry it records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleSetAllowlist {
    pub ids: Allowlist,
    pub provenance: VariantListSourceProvenance,
}

/// Loads the allowlist each sample set binds.
///
/// Each source value keeps one resolver for the run, so a prune root that
/// several sample sets name is read once and each set receives its own
/// partition. Sample sets whose bindings resolve to the same list (a file,
/// inline ids, one partition) share one id set, so a list of tens of
/// millions of ids is hashed once however many sample sets apply it.
pub struct SampleSetAllowlists<'a> {
    dataset_chromosomes: &'a [String],
    scope: &'a [String],
    scope_flag: Option<&'static str>,
    sources: HashMap<String, SourceLists>,
}

struct SourceLists {
    resolver: VariantSourceResolver,
    loaded: Vec<(Arc<ResolvedVariantList>, Allowlist)>,
    /// `load_selection` already resolved this source, so a later `load`
    /// that finds an interval is not a first QC refusal.
    selection_resolved: bool,
}

impl<'a> SampleSetAllowlists<'a> {
    /// `dataset_chromosomes` and `scope` are what
    /// [`ResolvedVariantList::report_coverage`] compares, once per distinct
    /// list; an empty `dataset_chromosomes` skips that warning. `scope_flag`
    /// is the flag that narrows the analysed chromosomes, when the command
    /// has one. WGR passes `None`: `--target-chromosomes` does not narrow
    /// the Level 0 fit.
    pub fn new(
        dataset_chromosomes: &'a [String],
        scope: &'a [String],
        scope_flag: Option<&'static str>,
    ) -> Self {
        Self {
            dataset_chromosomes,
            scope,
            scope_flag,
            sources: HashMap::new(),
        }
    }

    /// The allowlist `source` supplies for `binding`, passed through `flag`.
    ///
    /// Regional intervals are refused: an allowlist is matched by exact id.
    /// The provenance is attributed to `binding` when it names a sample set.
    pub fn load(
        &mut self,
        source: &str,
        binding: &SampleSetBinding,
        flag: &str,
    ) -> Result<SampleSetAllowlist, Box<dyn Error>> {
        let lists = match self.sources.entry(source.to_string()) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => slot.insert(SourceLists {
                resolver: VariantSourceResolver::for_value(source, flag)?,
                loaded: Vec::new(),
                selection_resolved: false,
            }),
        };
        let resolved = lists
            .resolver
            .resolve(source, binding, InlineIds::Accepted, flag)?;
        // A previous id-only load of this body already proved it has no
        // interval. Return that Arc before scanning millions of ids again.
        if let Some(ids) = lists
            .loaded
            .iter()
            .find(|(list, _)| list.shares_ids_with(&resolved))
            .map(|(_, ids)| ids.clone())
        {
            let provenance = match binding {
                SampleSetBinding::SampleSet(id) => resolved
                    .provenance()
                    .clone()
                    .for_analysis_sample_set(id.clone()),
                SampleSetBinding::Cohort => resolved.provenance().clone(),
            };
            return Ok(SampleSetAllowlist { ids, provenance });
        }
        if !self.dataset_chromosomes.is_empty() {
            resolved.report_coverage(self.dataset_chromosomes, self.scope, self.scope_flag);
        }
        let selection_already_resolved = lists.selection_resolved;
        let ids = match resolved.allowlist(source, flag) {
            Ok(ids) => ids,
            Err(err)
                if selection_already_resolved
                    && err.to_string().contains(
                        "variant-list allowlists used by variant-qc filters must contain explicit variant IDs",
                    ) =>
            {
                // `load_selection` already resolved this source. A later
                // id-only load of that mixed list must not report the QC
                // explicit-id refusal.
                let _ = err;
                return Err(crate::variant_utils::VARIANT_LIST_INTERVAL_NOT_AN_ALLOWLIST.into());
            }
            Err(err) => return Err(err),
        };
        lists.loaded.push((Arc::clone(&resolved), ids.clone()));
        let provenance = match binding {
            SampleSetBinding::SampleSet(id) => resolved
                .provenance()
                .clone()
                .for_analysis_sample_set(id.clone()),
            SampleSetBinding::Cohort => resolved.provenance().clone(),
        };
        Ok(SampleSetAllowlist { ids, provenance })
    }

    /// Resolve `source` once and split regional intervals from the ordered ids.
    ///
    /// GWAS `--variant-list` accepts a pure interval, an id list, or a mix.
    /// [`Self::load`] refuses an interval, so a selection that only needs
    /// intervals must not call it. An id-only list is the same `Allowlist` a
    /// later [`Self::load`] of this source returns: one resolver, one file
    /// read. A mixed list is not that result. Its id subset is split here and
    /// is not cached as a `load` hit, and a later `load` of the same source
    /// fails because the source contains an interval. A pure interval yields
    /// `None` and does not error.
    pub fn load_selection(
        &mut self,
        source: &str,
        binding: &SampleSetBinding,
        flag: &str,
    ) -> Result<VariantListSelection, Box<dyn Error>> {
        let lists = match self.sources.entry(source.to_string()) {
            Entry::Occupied(slot) => slot.into_mut(),
            Entry::Vacant(slot) => slot.insert(SourceLists {
                resolver: VariantSourceResolver::for_value(source, flag)?,
                loaded: Vec::new(),
                selection_resolved: false,
            }),
        };
        lists.selection_resolved = true;
        let resolved = lists
            .resolver
            .resolve(source, binding, InlineIds::Accepted, flag)?;
        self.selection_from_resolved(resolved, binding, source, flag)
    }

    fn selection_from_resolved(
        &mut self,
        resolved: Arc<ResolvedVariantList>,
        binding: &SampleSetBinding,
        source: &str,
        flag: &str,
    ) -> Result<VariantListSelection, Box<dyn Error>> {
        let split = split_ordered_ids(resolved.ids())?;
        let allowlist = if split.ids.is_empty() {
            None
        } else if split.intervals.is_empty() {
            self.cached_id_allowlist(&resolved, source, flag)?
        } else {
            // Mixed: intervals stay out of the set. Do not cache that subset
            // as a `load` hit. `load` of this source fails on the interval.
            if !self.dataset_chromosomes.is_empty() {
                resolved.report_coverage(self.dataset_chromosomes, self.scope, self.scope_flag);
            }
            Some(Allowlist::from_set(split.ids, source, flag)?)
        };
        let provenance = match binding {
            SampleSetBinding::SampleSet(id) => resolved
                .provenance()
                .clone()
                .for_analysis_sample_set(id.clone()),
            SampleSetBinding::Cohort => resolved.provenance().clone(),
        };
        Ok(VariantListSelection {
            allowlist,
            regional_intervals: split.intervals,
            provenance,
        })
    }

    /// The allowlist `load` caches for this resolution, inserting it when
    /// this is the first id-only view. A seeded list has no cache slot yet;
    /// the allowlist still comes from the resolved body, not a second read.
    fn cached_id_allowlist(
        &mut self,
        resolved: &Arc<ResolvedVariantList>,
        source: &str,
        flag: &str,
    ) -> Result<Option<Allowlist>, Box<dyn Error>> {
        let shared = self.sources.get(source).and_then(|lists| {
            lists
                .loaded
                .iter()
                .find(|(list, _)| list.shares_ids_with(resolved))
                .map(|(_, ids)| ids.clone())
        });
        if let Some(ids) = shared {
            return Ok(Some(ids));
        }
        if !self.dataset_chromosomes.is_empty() {
            resolved.report_coverage(self.dataset_chromosomes, self.scope, self.scope_flag);
        }
        let ids = resolved.allowlist(source, flag)?;
        if let Some(lists) = self.sources.get_mut(source) {
            lists.loaded.push((Arc::clone(resolved), ids.clone()));
        }
        Ok(Some(ids))
    }
}

/// Ids and regional intervals from one resolution of a variant-list source.
#[derive(Debug, Clone)]
pub struct VariantListSelection {
    /// Explicit ids. `None` when every token was a regional interval.
    pub allowlist: Option<Allowlist>,
    pub regional_intervals: Vec<RegionalInterval>,
    pub provenance: VariantListSourceProvenance,
}

struct OrderedSplit {
    ids: AHashSet<Arc<str>>,
    intervals: Vec<RegionalInterval>,
}

/// One pass over the resolver's ordered view. Non-interval elements are
/// `Arc::clone` of that view, not a searched `String`.
fn split_ordered_ids(ids: &[Arc<str>]) -> Result<OrderedSplit, Box<dyn Error>> {
    let mut split = OrderedSplit {
        ids: AHashSet::with_capacity(ids.len()),
        intervals: Vec::new(),
    };
    for id in ids {
        match crate::variant_utils::single_regional_interval(id) {
            Some(interval) => split.intervals.push(interval),
            None => {
                split.ids.insert(Arc::clone(id));
            }
        }
    }
    if split.ids.is_empty() && split.intervals.is_empty() {
        return Err("No variant IDs or regional intervals were provided".into());
    }
    Ok(split)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variant_source::VariantListSourceKind;
    use std::io::Write;

    fn list_file(ids: &[&str]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        for id in ids {
            writeln!(file, "{id}").expect("write");
        }
        file
    }

    fn set(id: &str) -> SampleSetBinding {
        SampleSetBinding::SampleSet(id.to_string())
    }

    #[test]
    fn sample_sets_naming_one_file_share_one_id_set() {
        let file = list_file(&["chr1:1:A:T", "chr1:2:G:C"]);
        let path = file.path().to_str().expect("utf8");
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let afr = allowlists.load(path, &set("AFR"), "--flag").expect("AFR");
        let eur = allowlists.load(path, &set("EUR"), "--flag").expect("EUR");
        assert!(afr.ids.ptr_eq(&eur.ids));
        assert_eq!(afr.ids.len(), 2);
        assert_eq!(afr.provenance.kind, VariantListSourceKind::File);
        assert_eq!(
            afr.provenance.analysis_sample_set_id.as_deref(),
            Some("AFR")
        );
        assert_eq!(
            eur.provenance.analysis_sample_set_id.as_deref(),
            Some("EUR")
        );
    }

    #[test]
    fn two_flags_naming_one_file_share_one_id_set() {
        let file = list_file(&["chr1:1:A:T"]);
        let path = file.path().to_str().expect("utf8");
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let global = allowlists
            .load(path, &SampleSetBinding::Cohort, "--variants")
            .expect("global");
        let filter = allowlists
            .load(path, &set("AFR"), "--variant-list-override")
            .expect("filter");
        assert!(global.ids.ptr_eq(&filter.ids));
        assert_eq!(global.provenance.analysis_sample_set_id, None);
    }

    #[test]
    fn an_interval_is_refused() {
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let err = allowlists
            .load("chr1:10-20", &SampleSetBinding::Cohort, "--flag")
            .expect_err("an allowlist is ids");
        assert!(err
            .to_string()
            .contains("must contain explicit variant IDs"));
    }

    /// Two bindings of one file share one allowlist Arc, and after `load`
    /// returns the resolver body does not still own a `Vec<String>` of those
    /// ids. The ordered view is `Arc<str>` shared with the set.
    #[test]
    fn two_bindings_of_one_file_share_one_allowlist_arc() {
        let file = list_file(&["chr1:1:A:T", "chr1:2:G:C"]);
        let path = file.path().to_str().expect("utf8");
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let afr = allowlists.load(path, &set("AFR"), "--flag").expect("AFR");
        let eur = allowlists.load(path, &set("EUR"), "--flag").expect("EUR");
        assert!(
            afr.ids.ptr_eq(&eur.ids),
            "two bindings of one file must share one Allowlist"
        );
        assert!(
            afr.ids.resident_ids_are_shared_arcs(),
            "after load returns the resolver body must not still own a Vec<String>"
        );
        let element = afr.ids.iter().next().expect("id");
        assert!(
            Arc::strong_count(element) >= 2,
            "each id Arc is shared by the set and the ordered view, got {}",
            Arc::strong_count(element)
        );
    }

    /// An empty prune root / empty list names the source path and the flag.
    /// A regional interval stays a different error, and a regional interval
    /// the GWAS selection accepts still parses as an interval.
    #[test]
    fn an_empty_list_names_the_source_path_and_the_flag() {
        let file = list_file(&[]);
        let path = file.path().to_str().expect("utf8");
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let empty = allowlists
            .load(path, &SampleSetBinding::Cohort, "--variant-list")
            .expect_err("empty list");
        let message = empty.to_string();
        assert!(
            message.contains(path),
            "empty list must name the source path; got: {message}"
        );
        assert!(
            message.contains("--variant-list"),
            "empty list must name the flag; got: {message}"
        );

        let interval = allowlists
            .load("chr1:10-20", &SampleSetBinding::Cohort, "--variant-list")
            .expect_err("interval");
        let interval_message = interval.to_string();
        assert!(
            interval_message.contains("must contain explicit variant IDs"),
            "a regional interval stays a different error; got: {interval_message}"
        );
        assert_ne!(message, interval_message);

        let parsed =
            crate::variant_utils::parse_variant_targets_from_arg_source("chr1:10-20", "--variants")
                .expect("GWAS selection still accepts a regional interval");
        assert!(parsed.variant_ids.is_empty());
        assert_eq!(parsed.regional_intervals.len(), 1);
        assert_eq!(parsed.regional_intervals[0].chromosome, "chr1");
        assert_eq!(parsed.regional_intervals[0].start_pos, 10);
        assert_eq!(parsed.regional_intervals[0].end_pos, 20);
    }

    #[test]
    fn selection_of_an_interval_does_not_build_an_allowlist() {
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let selection = allowlists
            .load_selection("chr1:10-20", &SampleSetBinding::Cohort, "--variant-list")
            .expect("an interval is a selection, not an error");
        assert!(selection.allowlist.is_none());
        assert_eq!(selection.regional_intervals.len(), 1);
        assert_eq!(selection.regional_intervals[0].start_pos, 10);
        assert_eq!(selection.regional_intervals[0].end_pos, 20);
    }

    #[test]
    fn selection_of_ids_shares_the_allowlist_with_a_later_load() {
        let file = list_file(&["chr1:1:A:T", "chr1:2:G:C"]);
        let path = file.path().to_str().expect("utf8");
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let selection = allowlists
            .load_selection(path, &SampleSetBinding::Cohort, "--variant-list")
            .expect("ids");
        let loaded = allowlists
            .load(path, &set("AFR"), "--variant-list")
            .expect("same source");
        let selected = selection.allowlist.expect("id allowlist");
        assert!(selected.ptr_eq(&loaded.ids));
        assert!(selection.regional_intervals.is_empty());
    }

    #[test]
    fn selection_of_a_mixed_list_splits_without_refusing_the_interval() {
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let selection = allowlists
            .load_selection(
                "chr1:1:A:T,chr1:100-200",
                &SampleSetBinding::Cohort,
                "--variant-list",
            )
            .expect("mixed list");
        let ids = selection.allowlist.expect("the id token");
        assert_eq!(ids.len(), 1);
        assert!(ids.contains("chr1:1:A:T"));
        assert_eq!(selection.regional_intervals.len(), 1);
        assert_eq!(selection.regional_intervals[0].start_pos, 100);
        let element = ids.iter().next().expect("id");
        assert!(
            Arc::strong_count(element) >= 2,
            "the mixed-list id is the resolver Arc, not a new String"
        );
    }

    /// A mixed `--variant-list` is a selection. A later id-only `load` of
    /// that source must not report the QC explicit-id refusal.
    #[test]
    fn load_after_mixed_selection_is_an_interval_error_not_the_qc_refusal() {
        let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
        let selection = allowlists
            .load_selection(
                "chr1:1:A:T,chr1:100-200",
                &SampleSetBinding::Cohort,
                "--variant-list",
            )
            .expect("mixed selection");
        assert!(selection.allowlist.expect("id").contains("chr1:1:A:T"));
        let refused = allowlists
            .load(
                "chr1:1:A:T,chr1:100-200",
                &set("AFR"),
                "--variant-list-override",
            )
            .expect_err("mixed source is not an id allowlist");
        let message = refused.to_string();
        assert!(
            message.contains(crate::variant_utils::VARIANT_LIST_INTERVAL_NOT_AN_ALLOWLIST),
            "later load names the interval, not the QC refusal; got: {message}"
        );
        assert!(
            !message.contains("must contain explicit variant IDs"),
            "QC refusal must not blame the mixed selection; got: {message}"
        );
    }
}
