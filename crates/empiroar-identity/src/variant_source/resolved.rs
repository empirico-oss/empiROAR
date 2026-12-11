//! A resolved variant list, its coverage, and the provenance a consumer's
//! run metadata records.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ahash::AHashSet;

use crate::variant_utils::Allowlist;
use empiroar_storage::StorageBackend;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::manifest::{Ownership, SampleSetPartitions};
use super::{SampleSetBinding, VariantSourceError};

/// How the user supplied the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantListSourceKind {
    File,
    PruneRoot,
    PrunePartition,
    Inline,
}

/// One entry of a consumer's `variant_list_sources`, per analysis sample set.
///
/// Inline ids are never recorded: their `path` is `"inline"`. `id_digest` is
/// an order-independent digest of the deduplicated ids (lowercase hex of the
/// wrapping 64-bit sum of each id's FNV-1a-64 hash), so a rerun that reads a
/// different list after a later resume or overwrite is detectable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantListSourceProvenance {
    /// The analysis sample set this entry served; `None` for a single-cohort
    /// command.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_sample_set_id: Option<String>,
    pub kind: VariantListSourceKind,
    /// The value the user passed (`"inline"` for inline ids).
    pub path: String,
    /// The prune partition read; `None` for a file or inline ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition_sample_set_id: Option<String>,
    /// Owning runs of the receipts read, sorted; empty for a file or inline.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub owner_run_ids: Vec<String>,
    /// Files read: 1 for a file, the receipt count for a prune source, 0 for
    /// inline ids.
    pub resolved_file_count: usize,
    /// Deduplicated ids.
    pub id_count: usize,
    pub id_digest: String,
}

impl VariantListSourceProvenance {
    /// The same entry, attributed to analysis sample set `id`.
    pub fn for_analysis_sample_set(mut self, id: impl Into<String>) -> Self {
        self.analysis_sample_set_id = Some(id.into());
        self
    }
}
/// Deduplicated ids in source order (file order; for a prune source, the
/// manifest's chromosome order, then file order), plus coverage and
/// provenance.
///
/// [`ResolvedVariantList::ids`] is that order. Each element is the same
/// `Arc<str>` the allowlist set holds, not a second string copy. Hash
/// iteration is not source order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedVariantList {
    body: Arc<ResolvedIds>,
    /// The flag this handle was resolved through; its diagnostics name it.
    flag: String,
}

/// What one source resolves to, shared by every flag that names it so the
/// source is read once.
///
/// `ids` is the source-order view. `allowlist` holds the same `Arc<str>`
/// elements. There is no parallel `Vec<String>`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ResolvedIds {
    ids: Vec<Arc<str>>,
    allowlist: Allowlist,
    provenance: VariantListSourceProvenance,
    basis: ListBasis,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ListBasis {
    /// A file or inline ids. `named` holds the canonical chromosomes the
    /// CPRA ids name, sorted. It is `None` when some id is not `chrom:pos:ref:alt`
    /// (an rsID, say), because the list then says nothing about coverage.
    Listed { named: Option<Vec<String>> },
    /// `covered` holds the canonical chromosomes of the receipts read, sorted.
    Prune {
        sample_set_id: String,
        covered: Vec<String>,
        explicit_scope: bool,
        chromosomes_per_run: Vec<(String, usize)>,
    },
}

/// What [`ResolvedVariantList::report_coverage`] would log, without logging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoverageGap {
    /// Dataset chromosomes the list does not cover, as the dataset spells them.
    pub(crate) missing: Vec<String>,
    pub(crate) severity: CoverageSeverity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoverageSeverity {
    Info,
    Warn,
}

impl ResolvedVariantList {
    pub(super) fn new(body: Arc<ResolvedIds>, flag: &str) -> Self {
        Self {
            body,
            flag: flag.to_string(),
        }
    }

    /// Deduplicated ids in source order. Each element is shared with the
    /// allowlist; this is not a `Vec<String>` and not hash order.
    pub fn ids(&self) -> &[Arc<str>] {
        &self.body.ids
    }

    /// Source order as borrowed `&str`, for callers and tests that only
    /// need to read the ids. Does not allocate.
    pub fn id_strs(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.body.ids.iter().map(|id| id.as_ref())
    }

    /// The set built while resolving. Two bindings of one read share it.
    ///
    /// `source` and `flag` name the caller. An empty list never reaches here:
    /// [`ResolvedIds::assemble`] already returned [`VariantSourceError::EmptyList`].
    pub(crate) fn allowlist(
        &self,
        source: &str,
        flag: &str,
    ) -> Result<Allowlist, Box<dyn std::error::Error>> {
        if self.body.ids.is_empty() {
            return Err(format!(
                "{flag} '{source}' contains no variant ids. Pass a list with at least one id"
            )
            .into());
        }
        crate::variant_utils::require_explicit_ids(&self.body.ids)?;
        Ok(self.body.allowlist.clone())
    }

    /// True when both handles resolved to the same read, whatever flag each
    /// was resolved through.
    pub(crate) fn shares_ids_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.body, &other.body)
    }

    pub fn len(&self) -> usize {
        self.ids().len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids().is_empty()
    }

    pub fn provenance(&self) -> &VariantListSourceProvenance {
        &self.body.provenance
    }

    /// Log the analysed dataset chromosomes this list does not cover.
    ///
    /// `scope` is the command's `--target-chromosomes` list; empty means the
    /// whole dataset is analysed. Only chromosomes in scope are compared.
    ///
    /// - A file or inline list: warn about each analysed chromosome no id names
    ///   (canonical spelling, so `1` covers `chr1`), naming `scope_flag` when
    ///   the command has one. Quiet when `scope` is set, and quiet when an id is
    ///   not `chrom:pos:ref:alt`.
    /// - A prune source: compare against the chromosomes its receipts cover.
    ///   An analysed chromosome outside a prune run's explicit
    ///   `target_chromosomes` gets one info line; outside a whole-dataset
    ///   prune, a warning. An empty `prune.in` counts as covered.
    pub fn report_coverage(
        &self,
        dataset_chromosomes: &[String],
        scope: &[String],
        scope_flag: Option<&str>,
    ) {
        let analysed = analysed_chromosomes(dataset_chromosomes, scope);
        let Some(gap) = self.coverage_gap(&analysed, !scope.is_empty()) else {
            return;
        };
        let missing = gap.missing.join(", ");
        let source = self.describe();
        match (&self.body.basis, scope_flag) {
            (ListBasis::Listed { .. }, Some(scope)) => log::warn!(
                "{source} names no variant on dataset chromosomes {missing}. Pass {scope} to \
                 limit the run to the chromosomes the list covers"
            ),
            (ListBasis::Listed { .. }, None) => log::warn!(
                "{source} names no variant on dataset chromosomes {missing}. Pass a list that \
                 covers every analysed chromosome"
            ),
            (ListBasis::Prune { sample_set_id, .. }, _)
                if gap.severity == CoverageSeverity::Info =>
            {
                log::info!(
                    "{source} for sample set {sample_set_id}: ld-prune ran on its target \
                     chromosomes only, so dataset chromosomes {missing} have no pruned list"
                )
            }
            (ListBasis::Prune { sample_set_id, .. }, scope) => {
                let leave_out = scope
                    .map(|scope| format!(", or pass {scope} to leave them out"))
                    .unwrap_or_default();
                log::warn!(
                    "{source} for sample set {sample_set_id}: no ld-prune receipt covers \
                     dataset chromosomes {missing}. Re-run ld-prune with --write-mode \
                     append-skip-existing to add them{leave_out}"
                )
            }
        }
    }

    pub(crate) fn coverage_gap(
        &self,
        dataset_chromosomes: &[String],
        scope_given: bool,
    ) -> Option<CoverageGap> {
        let (covered, severity) = match &self.body.basis {
            ListBasis::Listed { .. } if scope_given => return None,
            ListBasis::Listed { named: None } => return None,
            ListBasis::Listed { named: Some(named) } => (named, CoverageSeverity::Warn),
            ListBasis::Prune {
                covered,
                explicit_scope,
                ..
            } => (
                covered,
                if *explicit_scope {
                    CoverageSeverity::Info
                } else {
                    CoverageSeverity::Warn
                },
            ),
        };
        let missing: Vec<String> = dataset_chromosomes
            .iter()
            .filter(|chromosome| {
                covered
                    .binary_search(&canonical_or_raw(chromosome))
                    .is_err()
            })
            .cloned()
            .collect();
        (!missing.is_empty()).then_some(CoverageGap { missing, severity })
    }

    /// The one line a new resolution logs.
    pub(super) fn summary(&self) -> String {
        let provenance = self.provenance();
        let count = provenance.id_count;
        let totals = format!(
            "{} {}, digest {}",
            grouped(count),
            if count == 1 { "id" } else { "ids" },
            provenance.id_digest
        );
        match &self.body.basis {
            ListBasis::Listed { .. } => format!("variant list {}: {totals}", self.describe()),
            ListBasis::Prune {
                sample_set_id,
                chromosomes_per_run,
                ..
            } => {
                let runs: Vec<String> = chromosomes_per_run
                    .iter()
                    .enumerate()
                    .map(|(at, (run_id, count))| match (at, count) {
                        (0, 1) => format!("run {run_id} 1 chromosome"),
                        (0, _) => format!("run {run_id} {count} chromosomes"),
                        _ => format!("run {run_id} {count}"),
                    })
                    .collect();
                format!(
                    "variant list {} for sample set {sample_set_id}: {}; {totals}",
                    self.describe(),
                    runs.join(", ")
                )
            }
        }
    }

    fn describe(&self) -> String {
        let provenance = self.provenance();
        match provenance.kind {
            VariantListSourceKind::Inline => format!("{} inline ids", self.flag),
            _ => format!("{} '{}'", self.flag, provenance.path),
        }
    }
}

/// `flag` only names the flag in an error; the result is flag-free.
impl ResolvedIds {
    pub(super) fn from_file(
        storage: &dyn StorageBackend,
        path: &str,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let (ids, allowlist) = merge_unique(vec![read_ids(storage, path, flag)?]);
        Self::listed(ids, allowlist, VariantListSourceKind::File, path, 1, flag)
    }

    pub(super) fn from_inline(ids: &[String], flag: &str) -> Result<Self, VariantSourceError> {
        let owned: Vec<Arc<str>> = ids.iter().map(|id| Arc::<str>::from(id.as_str())).collect();
        let (ids, allowlist) = merge_unique(vec![owned]);
        Self::listed(
            ids,
            allowlist,
            VariantListSourceKind::Inline,
            INLINE_PATH,
            0,
            flag,
        )
    }

    fn listed(
        ids: Vec<Arc<str>>,
        allowlist: AHashSet<Arc<str>>,
        kind: VariantListSourceKind,
        path: &str,
        resolved_file_count: usize,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let named: Option<BTreeSet<String>> = ids
            .iter()
            .map(|id| empiroar_core::variant_id::parse(id))
            .collect::<Option<Vec<_>>>()
            .map(|variants| {
                variants
                    .iter()
                    .filter_map(|variant| empiroar_core::chromosome::canonical(&variant.chrom))
                    .map(|chromosome| chromosome.into_owned())
                    .collect()
            });
        Self::assemble(
            ids,
            allowlist,
            Provenance {
                kind,
                path,
                partition_sample_set_id: None,
                owner_run_ids: Vec::new(),
                resolved_file_count,
            },
            flag,
            ListBasis::Listed {
                named: named.map(|named| named.into_iter().collect()),
            },
        )
    }

    /// Read every owned receipt of `partitions`; any unowned chromosome is an
    /// error. `path` is the source as the user passed it.
    pub(super) fn from_prune(
        storage: &dyn StorageBackend,
        partitions: &SampleSetPartitions,
        kind: VariantListSourceKind,
        path: &str,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let mut owned = Vec::with_capacity(partitions.chromosomes.len());
        for partition in &partitions.chromosomes {
            match &partition.ownership {
                Ownership::Owned { run_id, prune_in } => {
                    owned.push((partition.chromosome.as_str(), run_id.as_str(), prune_in))
                }
                Ownership::Unowned(cause) => {
                    return Err(VariantSourceError::UnownedPartition {
                        flag: flag.to_string(),
                        root: path.to_string(),
                        sample_set_id: partitions.sample_set_id.clone(),
                        chromosome: partition.chromosome.clone(),
                        cause: cause.clone(),
                    })
                }
            }
        }
        let per_file = owned
            .par_iter()
            .map(|(_, _, prune_in)| read_ids(storage, prune_in, flag))
            .collect::<Result<Vec<_>, _>>()?;
        let (ids, allowlist) = merge_unique(per_file);

        let mut per_run: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, run_id, _) in &owned {
            *per_run.entry(run_id).or_default() += 1;
        }
        let owner_run_ids = per_run.keys().map(|id| id.to_string()).collect();
        let mut chromosomes_per_run: Vec<(String, usize)> = per_run
            .into_iter()
            .map(|(id, count)| (id.to_string(), count))
            .collect();
        chromosomes_per_run.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let covered: BTreeSet<String> = owned
            .iter()
            .map(|(chromosome, _, _)| canonical_or_raw(chromosome))
            .collect();
        Self::assemble(
            ids,
            allowlist,
            Provenance {
                kind,
                path,
                partition_sample_set_id: Some(partitions.sample_set_id.clone()),
                owner_run_ids,
                resolved_file_count: owned.len(),
            },
            flag,
            ListBasis::Prune {
                sample_set_id: partitions.sample_set_id.clone(),
                covered: covered.into_iter().collect(),
                explicit_scope: partitions.explicit_scope,
                chromosomes_per_run,
            },
        )
    }

    fn assemble(
        ids: Vec<Arc<str>>,
        allowlist: AHashSet<Arc<str>>,
        provenance: Provenance<'_>,
        flag: &str,
        basis: ListBasis,
    ) -> Result<Self, VariantSourceError> {
        if ids.is_empty() {
            return Err(VariantSourceError::EmptyList {
                flag: flag.to_string(),
                path: provenance.path.to_string(),
            });
        }
        let allowlist = Allowlist::from_set(allowlist, provenance.path, flag)
            .expect("assemble rejects an empty id list before wrapping the set");
        let provenance = VariantListSourceProvenance {
            analysis_sample_set_id: None,
            kind: provenance.kind,
            path: provenance.path.to_string(),
            partition_sample_set_id: provenance.partition_sample_set_id,
            owner_run_ids: provenance.owner_run_ids,
            resolved_file_count: provenance.resolved_file_count,
            id_count: ids.len(),
            id_digest: id_digest(ids.iter().map(|id| id.as_ref())),
        };
        Ok(Self {
            ids,
            allowlist,
            provenance,
            basis,
        })
    }
}

const INLINE_PATH: &str = "inline";

struct Provenance<'a> {
    kind: VariantListSourceKind,
    path: &'a str,
    partition_sample_set_id: Option<String>,
    owner_run_ids: Vec<String>,
    resolved_file_count: usize,
}

fn canonical_or_raw(chromosome: &str) -> String {
    empiroar_core::chromosome::canonical(chromosome)
        .map(|c| c.into_owned())
        .unwrap_or_else(|| chromosome.to_string())
}

fn read_text(
    storage: &dyn StorageBackend,
    path: &str,
    flag: &str,
) -> Result<String, VariantSourceError> {
    let bytes = storage
        .read_file(path)
        .map_err(VariantSourceError::storage(flag, path))?;
    String::from_utf8(bytes).map_err(|e| VariantSourceError::storage(flag, path)(Box::new(e)))
}

/// One id per line. Blank lines and `//` lines are skipped; `#` starts a
/// comment that runs to the end of the line.
fn parse_id_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter_map(|line| {
        let line = line.trim_start();
        if line.starts_with("//") {
            return None;
        }
        let id = line.split('#').next().unwrap_or_default().trim();
        (!id.is_empty()).then_some(id)
    })
}

/// One list file's ids. The raw text is dropped before returning, so
/// parallel reads never hold every file's bytes and ids at once. Each id
/// is interned once; later dedup clones the `Arc`, not the bytes.
fn read_ids(
    storage: &dyn StorageBackend,
    path: &str,
    flag: &str,
) -> Result<Vec<Arc<str>>, VariantSourceError> {
    let text = read_text(storage, path, flag)?;
    Ok(parse_id_lines(&text).map(Arc::from).collect())
}

/// `lists` concatenated, keeping each id's first occurrence.
///
/// The set is the allowlist the caller wraps. Each kept id moves into the
/// set and the order view holds a clone of that `Arc`, not a second string.
/// A repeat drops the second `Arc`. The order vec is sized to the kept count.
fn merge_unique(lists: Vec<Vec<Arc<str>>>) -> (Vec<Arc<str>>, AHashSet<Arc<str>>) {
    let total = lists.iter().map(Vec::len).sum();
    let mut seen: AHashSet<Arc<str>> = AHashSet::with_capacity(total);
    let mut order = Vec::with_capacity(total);
    for ids in lists {
        for id in ids {
            if seen.contains(id.as_ref()) {
                continue;
            }
            seen.insert(Arc::clone(&id));
            order.push(id);
        }
    }
    order.shrink_to_fit();
    (order, seen)
}

/// Order-independent: the wrapping sum of each id's FNV-1a-64.
fn id_digest(ids: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    let sum = ids.into_iter().fold(0u64, |acc, id| {
        acc.wrapping_add(fnv1a_64(id.as_ref().as_bytes()))
    });
    format!("{sum:016x}")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Memo key: the classified source plus the binding it was resolved for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ResolutionKey {
    pub(crate) source: String,
    pub(crate) binding: SampleSetBinding,
}

/// The dataset chromosomes a command analyses: those in `scope`, or all of
/// them when `scope` is empty.
fn analysed_chromosomes(dataset: &[String], scope: &[String]) -> Vec<String> {
    dataset
        .iter()
        .filter(|chromosome| scope.is_empty() || scope.contains(chromosome))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use empiroar_storage::LocalStorageBackend;

    use super::super::test_fixtures::CountingBackend;
    use super::super::{InlineIds, SampleSetBinding, VariantSourceResolver};
    use super::*;

    fn prune_list(covered: &[&str], explicit_scope: bool) -> ResolvedVariantList {
        prune_list_by(
            covered,
            explicit_scope,
            vec![("A".to_string(), covered.len())],
        )
    }

    fn prune_list_by(
        covered: &[&str],
        explicit_scope: bool,
        chromosomes_per_run: Vec<(String, usize)>,
    ) -> ResolvedVariantList {
        let ids: Vec<Arc<str>> = vec![Arc::from("chr1:1:A:T")];
        let allowlist =
            Allowlist::from_set(ids.iter().cloned().collect(), "prune/", "--variants").expect("id");
        let body = ResolvedIds {
            provenance: VariantListSourceProvenance {
                analysis_sample_set_id: None,
                kind: VariantListSourceKind::PruneRoot,
                path: "prune/".to_string(),
                partition_sample_set_id: Some("eur".to_string()),
                owner_run_ids: vec!["A".to_string()],
                resolved_file_count: covered.len(),
                id_count: ids.len(),
                id_digest: id_digest(ids.iter().map(|id| id.as_ref())),
            },
            allowlist,
            ids,
            basis: ListBasis::Prune {
                sample_set_id: "eur".to_string(),
                covered: covered.iter().map(|c| c.to_string()).collect(),
                explicit_scope,
                chromosomes_per_run,
            },
        };
        ResolvedVariantList::new(Arc::new(body), "--variants")
    }

    fn inline(ids: &[&str]) -> ResolvedVariantList {
        let body = ResolvedIds::from_inline(&chromosomes(ids), "--variants").unwrap();
        ResolvedVariantList::new(Arc::new(body), "--variants")
    }

    fn chromosomes(names: &[&str]) -> Vec<String> {
        names.iter().map(|c| c.to_string()).collect()
    }

    #[test]
    fn id_lines_skip_blanks_slash_comments_and_hash_tails() {
        let body = "\n  // header line\nchr1:1:A:T # kept\n# whole-line comment\n\t rs42 \n\n//\nchr2:5:G:C#tail\n";
        assert_eq!(
            parse_id_lines(body).collect::<Vec<_>>(),
            vec!["chr1:1:A:T", "rs42", "chr2:5:G:C"]
        );
    }

    fn lists(files: &[&[&str]]) -> Vec<Vec<Arc<str>>> {
        files
            .iter()
            .map(|ids| ids.iter().copied().map(Arc::from).collect())
            .collect()
    }

    fn order_of(ids: &[Arc<str>]) -> Vec<&str> {
        ids.iter().map(|id| id.as_ref()).collect()
    }

    #[test]
    fn digest_ignores_order_and_duplicates() {
        let (forward, _) = merge_unique(lists(&[&["a", "b", "a", "c"]]));
        let (backward, _) = merge_unique(lists(&[&["c", "b"], &["b", "a"]]));
        assert_eq!(order_of(&forward), ["a", "b", "c"]);
        assert_eq!(order_of(&backward), ["c", "b", "a"]);
        assert_eq!(
            id_digest(order_of(&forward)),
            id_digest(order_of(&backward))
        );
        assert_ne!(
            id_digest(order_of(&forward)),
            id_digest(order_of(&forward[..2]))
        );
        assert_eq!(id_digest(order_of(&forward)).len(), 16);
    }

    #[test]
    fn merge_matches_a_first_seen_scan_across_files() {
        let files = lists(&[&["x", "y", "x"], &[], &["y", "z", "w", "x"], &["w", "v"]]);
        let mut reference: Vec<String> = Vec::new();
        for id in files.iter().flatten() {
            if !reference.iter().any(|kept| kept == id.as_ref()) {
                reference.push(id.to_string());
            }
        }
        let (merged, _) = merge_unique(files);
        assert_eq!(order_of(&merged), ["x", "y", "z", "w", "v"]);
        assert_eq!(order_of(&merged), reference);
        assert_eq!(id_digest(order_of(&merged)), id_digest(reference));
        assert_eq!(id_digest(order_of(&merged)), "6cf3b67e9e0a5127");
        assert!(merged.capacity() >= merged.len());
        assert!(merge_unique(Vec::new()).0.is_empty());
    }

    #[test]
    fn fnv1a_64_matches_reference_vectors() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(
            id_digest(["a"]),
            format!("{:016x}", 0xaf63_dc4c_8601_ec8cu64)
        );
    }

    #[test]
    fn counts_are_grouped_by_thousands() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(41_203), "41,203");
        assert_eq!(grouped(1_234_567), "1,234,567");
    }

    #[test]
    fn file_source_dedups_in_file_order_and_records_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kept.txt").to_string_lossy().into_owned();
        std::fs::write(
            &path,
            "// kept by hand\nchr2:5:G:C\nchr1:1:A:T # lead\n\nchr2:5:G:C\nrs9\n",
        )
        .unwrap();
        let resolver = VariantSourceResolver::new(Arc::new(LocalStorageBackend::new()));
        let list = resolver
            .resolve(
                &path,
                &SampleSetBinding::Cohort,
                InlineIds::Accepted,
                "--variants",
            )
            .unwrap();
        assert_eq!(
            list.id_strs().collect::<Vec<_>>(),
            ["chr2:5:G:C", "chr1:1:A:T", "rs9"]
        );
        let provenance = list.provenance();
        assert_eq!(provenance.kind, VariantListSourceKind::File);
        assert_eq!(provenance.path, path);
        assert_eq!(provenance.partition_sample_set_id, None);
        assert!(provenance.owner_run_ids.is_empty());
        assert_eq!(provenance.resolved_file_count, 1);
        assert_eq!(provenance.id_count, 3);
        assert_eq!(
            provenance.id_digest,
            id_digest(list.ids().iter().map(|id| id.as_ref()))
        );
        assert_eq!(
            list.summary(),
            format!(
                "variant list --variants '{path}': 3 ids, digest {}",
                provenance.id_digest
            )
        );
    }

    #[test]
    fn each_flag_gets_its_own_diagnostics_over_one_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kept.txt").to_string_lossy().into_owned();
        std::fs::write(&path, "chr1:1:A:T\nrs9\n").unwrap();
        let storage = Arc::new(CountingBackend::new(Arc::new(LocalStorageBackend::new())));
        let resolver = VariantSourceResolver::new(storage.clone());
        let resolve = |flag| {
            resolver
                .resolve(&path, &SampleSetBinding::Cohort, InlineIds::Accepted, flag)
                .unwrap()
        };
        let first = resolve("--variants");
        let second = resolve("--condition-list");
        assert_eq!(storage.reads_of(&path), 1);
        assert!(first
            .summary()
            .starts_with(&format!("variant list --variants '{path}'")));
        assert!(second
            .summary()
            .starts_with(&format!("variant list --condition-list '{path}'")));
        assert_eq!(first.ids(), second.ids());
        assert_eq!(first.provenance(), second.provenance());
        assert!(Arc::ptr_eq(&first, &resolve("--variants")));
        assert!(Arc::ptr_eq(&second, &resolve("--condition-list")));
        assert_eq!(storage.reads_of(&path), 1);
    }

    #[test]
    fn comment_only_file_is_an_empty_list() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kept.txt").to_string_lossy().into_owned();
        std::fs::write(&path, "# nothing\n// here\n\n").unwrap();
        let resolver = VariantSourceResolver::new(Arc::new(LocalStorageBackend::new()));
        let err = resolver
            .resolve(
                &path,
                &SampleSetBinding::Cohort,
                InlineIds::Rejected,
                "--variant-list",
            )
            .unwrap_err();
        assert!(
            matches!(err, VariantSourceError::EmptyList { .. }),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "--variant-list '{path}' contains no variant ids. Pass a list with at least one id"
            )
        );
    }

    #[test]
    fn inline_provenance_never_records_the_ids() {
        let list = inline(&["chr1:1:A:T", "chr1:1:A:T", "rs1"]);
        assert_eq!(list.id_strs().collect::<Vec<_>>(), ["chr1:1:A:T", "rs1"]);
        assert_eq!(list.provenance().kind, VariantListSourceKind::Inline);
        assert_eq!(list.provenance().path, "inline");
        assert_eq!(list.provenance().resolved_file_count, 0);
        assert!(list
            .summary()
            .starts_with("variant list --variants inline ids: 2 ids"));
    }

    #[test]
    fn listed_coverage_compares_canonical_spellings() {
        let list = inline(&["1:100:A:T", "chrX:5:G:C"]);
        let gap = list
            .coverage_gap(&chromosomes(&["chr1", "chr2", "23", "chr3"]), false)
            .unwrap();
        assert_eq!(gap.missing, ["chr2", "chr3"]);
        assert_eq!(gap.severity, CoverageSeverity::Warn);
        assert_eq!(
            list.coverage_gap(&chromosomes(&["chr2"]), true),
            None,
            "a command scope silences a listed source"
        );
        assert_eq!(list.coverage_gap(&chromosomes(&["1", "chrX"]), false), None);
    }

    #[test]
    fn ids_that_are_not_cpra_give_no_coverage_warning() {
        let dataset = chromosomes(&["chr1", "chr2"]);
        assert_eq!(inline(&["rs7", "rs9"]).coverage_gap(&dataset, false), None);
        assert_eq!(
            inline(&["chr1:100:A:T", "rs7"]).coverage_gap(&dataset, false),
            None,
            "a mixed list cannot say which chromosomes it leaves out"
        );
        assert_eq!(
            inline(&["chr1:notapos:A:T"]).coverage_gap(&dataset, false),
            None
        );
    }

    #[test]
    fn only_scoped_chromosomes_are_compared() {
        let dataset = chromosomes(&["chr1", "chr2", "chr3"]);
        assert_eq!(analysed_chromosomes(&dataset, &[]), dataset);
        assert_eq!(
            analysed_chromosomes(&dataset, &chromosomes(&["chr2"])),
            ["chr2"]
        );
        let eur = prune_list(&["chr1"], false);
        assert_eq!(
            eur.coverage_gap(
                &analysed_chromosomes(&dataset, &chromosomes(&["chr1"])),
                true
            ),
            None,
            "chr2 and chr3 are outside --target-chromosomes, so they are not missing"
        );
    }

    #[test]
    fn prune_coverage_is_info_for_targeted_runs_and_warn_otherwise() {
        let dataset = chromosomes(&["1", "chr2", "chr3"]);
        let targeted = prune_list(&["chr1", "chr2"], true);
        assert_eq!(
            targeted.coverage_gap(&dataset, false),
            Some(CoverageGap {
                missing: chromosomes(&["chr3"]),
                severity: CoverageSeverity::Info,
            })
        );
        let whole = prune_list(&["chr1", "chr2"], false);
        assert_eq!(
            whole.coverage_gap(&dataset, true),
            Some(CoverageGap {
                missing: chromosomes(&["chr3"]),
                severity: CoverageSeverity::Warn,
            })
        );
        assert_eq!(
            prune_list(&["chr1", "chr2", "chr3"], false).coverage_gap(&dataset, false),
            None
        );
    }

    #[test]
    fn prune_summary_names_each_owner_run() {
        let list = prune_list_by(
            &["chr1", "chr2", "chr3"],
            false,
            vec![("A".to_string(), 2), ("B".to_string(), 1)],
        );
        assert_eq!(
            list.summary(),
            format!(
                "variant list --variants 'prune/' for sample set eur: run A 2 chromosomes, \
                 run B 1; 1 id, digest {}",
                list.provenance().id_digest
            )
        );
    }
}
