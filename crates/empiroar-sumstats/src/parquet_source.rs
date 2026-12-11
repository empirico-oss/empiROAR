//! The empiroar GWAS parquet [`SumstatSource`].
//!
//! # What this reader owes its caller, and where each guarantee comes from
//!
//! [`SumstatSource`]'s contract is that rows arrive canonical: `f64` throughout,
//! standard errors positive and finite, alleles explicit, `beta` referring to
//! [`SumstatRow::alleles`]`.effect()`. None of those are properties of GWAS
//! output — `beta` and `standard_error` are nullable `f32`, there are no allele
//! columns at all, and Fisher's-exact rows carry no analytic SE. This module is
//! where each gap is closed, once, so that no estimator re-litigates it:
//!
//! | Guarantee | How it is established here |
//! |---|---|
//! | Alleles | `effect_allele` / `other_allele` when both are present; otherwise the `chr:pos:ref:alt` id, effect = ALT |
//! | Positive finite SE | Read, or the log-odds-ratio SE from the 2x2 cells for Fisher's exact |
//! | `f64` | Widened at decode |
//! | `chrom` | Recovered from the Hive **path**, never projected |
//! | Effect-allele frequency | Derived from the alt/ref allele counts |
//!
//! # The partition columns are not in the file
//!
//! `sample_set_id`, `phenotype_id`, and `chrom` are stripped into the Hive path
//! by the GWAS writer, so a reader that projects them by name finds nothing.
//! This reader takes all three from the path. `chrom` is the path segment, not
//! a projected column. The projections are pinned against the physical schema
//! by a guard test in the `empiroar` facade.
//!
//! # Why discovery happens once, at construction
//!
//! A source is built per trait and then read K times as an outcome plus once as
//! an exposure — see [`crate::SumstatSource`]'s two read paths. Listing the
//! object store on every read would put an O(K²) list-call count on a run whose
//! whole design is O(K) per-exposure work. So the file set is resolved in
//! [`GwasParquetSumstatSource::discover`] and reused.
//!
//! The same argument applies once more, one level up, and is easy to miss:
//! `discover` resolves its leaf by listing the **whole root** and filtering, so
//! building a K-trait panel by calling it K times pays K full sweeps of the tree
//! before any analysis starts. [`GwasParquetSumstatSource::discover_panel`] is the
//! constructor a panel should use — one listing for the whole panel — and both go
//! through one shared leaf-walk so they cannot disagree about what a leaf is.
//!
//! # Reading is serial within one source, deliberately
//!
//! The causal-inference runner already fans exposures out across rayon, so an
//! inner `par_iter` over this source's files would nest pools against an outer
//! loop that is already K-wide — contention for no additional parallelism. A
//! caller reading one trait in isolation (a single-pair run) is the case that
//! would benefit, and it is not the case that decides a run's cost.

use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use log::debug;
use parquet::arrow::ProjectionMask;

use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_storage::StorageBackend;

use crate::columns::{gwas, ExpectedColumn};
use crate::error::SumstatError;
use crate::row::{SumstatRow, VariantPValue};
use crate::source::{SumstatSource, VariantFilter};

mod decode;
mod open;

pub(crate) use decode::{
    downcast_f64, downcast_u32, downcast_utf8, f64_column, u32_column, utf8_column,
};
pub(crate) use open::{admitted_row_groups_by_leaf, open_loader};

use decode::{decode_load_batch, decode_scan_batch, DropTally};
use open::{
    admitted_row_groups, present_optional_indices, projection_indices,
    validate_trait_id_is_partition_safe, walk_leaves,
};

/// One discovered leaf file, with the partition values recovered from its path.
///
/// `chrom` is carried per file rather than looked up per row because it is
/// constant for the whole file — it *is* the partition — and it is the only
/// chromosome any row in that file can have.
#[derive(Debug, Clone)]
pub(super) struct LeafFile {
    /// Path relative to the source's root, which is the shape
    /// [`ParquetFileLoader::open_builder`] consumes.
    pub(super) relative_path: String,
    pub(super) chrom: Arc<str>,
}

/// Reads one trait's summary statistics from an empiroar GWAS parquet tree.
///
/// One source per `(sample_set_id, phenotype_id)` leaf. The trait panel is a list
/// of these, and each one knows its own [`trait_id`](SumstatSource::trait_id).
pub struct GwasParquetSumstatSource {
    trait_id: Arc<str>,
    root: String,
    pub(super) loader: ParquetFileLoader,
    pub(super) files: Vec<LeafFile>,
}

/// Hand-written rather than derived because [`ParquetFileLoader`] is not `Debug`,
/// and because the file *list* is the wrong thing to print: a trait on one
/// chromosome has a handful of paths and a whole-genome trait has hundreds, so
/// deriving would make any `Result` assertion involving a source unreadable.
/// The count is what a reader actually wants to see.
impl std::fmt::Debug for GwasParquetSumstatSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GwasParquetSumstatSource")
            .field("trait_id", &self.trait_id)
            .field("root", &self.root)
            .field("n_files", &self.files.len())
            .finish()
    }
}

impl GwasParquetSumstatSource {
    /// Discover the `chrom=*` files for one `(sample_set_id, phenotype_id)` leaf.
    ///
    /// # Why `trait_id` is a parameter and not just the phenotype id
    ///
    /// A trait id becomes a Hive **partition value** in the causal-inference
    /// output (`outcome_id=…`, `exposure_id=…`), and the writer refuses any value
    /// outside `[A-Za-z0-9._-]`. A GWAS `phenotype_id` is under no such
    /// constraint — GWAS's own preflight cites `"Body mass index (BMI)"` as a
    /// realistic phenotype name. So a caller whose phenotype id is not
    /// partition-safe supplies a separate id here, and the constraint is checked
    /// **now** rather than after K² pairs have been fitted and the first write
    /// fails.
    ///
    /// Passing `None` defaults to `phenotype_id`, which is the common case and
    /// keeps the two from drifting when it is already safe.
    ///
    /// Validation goes through the writer's own
    /// [`build_partition_segment`] rather than the laxer
    /// `validate_partition_value`: the latter accepts the reserved
    /// `__HIVE_DEFAULT_PARTITION__` sentinel that the writer then refuses, so
    /// using it here would move the failure later instead of preventing it.
    ///
    /// # Building more than one
    ///
    /// Use [`Self::discover_panel`] for a trait panel. This constructor lists the
    /// whole root, so calling it in a loop costs one full listing **per trait**.
    pub fn discover(
        root: &str,
        storage: &dyn StorageBackend,
        sample_set_id: &str,
        phenotype_id: &str,
        trait_id: Option<&str>,
    ) -> Result<Self, SumstatError> {
        let trait_id = trait_id.unwrap_or(phenotype_id);
        validate_trait_id_is_partition_safe(trait_id)?;

        let leaves = walk_leaves(root, storage, sample_set_id)?;
        let files = leaves.by_phenotype.get(phenotype_id).ok_or_else(|| {
            // Distinguish "nothing here at all" from "this trait is not here":
            // the first is a wrong root, the second a wrong phenotype, and they
            // are fixed differently.
            if leaves.any_partitions {
                SumstatError::TraitNotFound {
                    trait_id: format!("{sample_set_id}/{phenotype_id}"),
                    root: root.to_string(),
                }
            } else {
                SumstatError::NoPartitionsFound {
                    root: root.to_string(),
                }
            }
        })?;

        Ok(GwasParquetSumstatSource {
            trait_id: Arc::from(trait_id),
            root: root.to_string(),
            loader: open_loader(root)?,
            files: files.clone(),
        })
    }

    /// Build one source per trait for a whole panel, from a **single** listing.
    ///
    /// # Why this exists rather than a loop over [`Self::discover`]
    ///
    /// `discover` resolves its leaf by listing every object under `root` and
    /// filtering. That is the right shape for one trait and the wrong shape for K:
    /// a loop pays K full listings of the entire GWAS tree, which on an object
    /// store is K API sweeps over the whole prefix before any analysis begins. At
    /// the trait counts this crate is built for that dominates the run on its own —
    /// and it would be a fresh instance of exactly the cost
    /// [`crate::SumstatSource`]'s "discovery happens once" note exists to avoid,
    /// just moved from per-read to per-trait.
    ///
    /// One walk also lets every trait share one `Arc<str>` per chromosome instead
    /// of interning a private copy per source.
    ///
    /// # The panel is the selection, in order
    ///
    /// `phenotypes` names the panel and fixes its order, so the caller controls
    /// which trait is index `i`. `None` takes every phenotype found under
    /// `sample_set_id`, in sorted order — sorted rather than listing order because
    /// a panel whose membership is stable but whose *order* drifts between runs
    /// makes two runs' outputs diff for reasons unrelated to the analysis.
    ///
    /// Trait ids are the phenotype ids, which are partition-safe by construction
    /// here — see the note in the body. Use [`Self::discover`] per trait when a
    /// trait needs an id *different* from its phenotype id.
    pub fn discover_panel(
        root: &str,
        storage: &dyn StorageBackend,
        sample_set_id: &str,
        phenotypes: Option<&[String]>,
    ) -> Result<Vec<Self>, SumstatError> {
        let leaves = walk_leaves(root, storage, sample_set_id)?;
        if !leaves.any_partitions {
            return Err(SumstatError::NoPartitionsFound {
                root: root.to_string(),
            });
        }

        let selected: Vec<String> = match phenotypes {
            Some(requested) => {
                // Report every absent id, not the first: see
                // `SumstatError::TraitsNotFound`.
                let missing: Vec<String> = requested
                    .iter()
                    .filter(|p| !leaves.by_phenotype.contains_key(p.as_str()))
                    .cloned()
                    .collect();
                if !missing.is_empty() {
                    return Err(SumstatError::TraitsNotFound {
                        trait_ids: missing,
                        root: root.to_string(),
                    });
                }
                requested.to_vec()
            }
            // `BTreeMap` keys are already sorted, which is where the stable panel
            // order comes from.
            None => leaves.by_phenotype.keys().cloned().collect(),
        };

        if selected.is_empty() {
            // Reachable only through an explicitly empty selection: the
            // discover-all path cannot get here, because `any_partitions` implies
            // at least one leaf. An empty panel would otherwise produce a run that
            // fits nothing and reports success.
            return Err(SumstatError::TraitNotFound {
                trait_id: String::new(),
                root: root.to_string(),
            });
        }

        // No partition-safety check here, and deliberately: unlike `discover`'s
        // caller-supplied `trait_id`, these ids come from parsed leaf paths, and
        // `parse_leaf_path` only yields a value that already passed
        // `validate_partition_value` and is not the null sentinel — which is
        // exactly what `build_partition_segment` accepts. A phenotype id recovered
        // from a path is therefore partition-safe by construction, and a check here
        // would be unreachable. The visible consequence is that a directory name
        // the charset rejects is not recognised as a leaf at all, so such a trait is
        // absent from the panel rather than reported — see
        // `a_phenotype_directory_the_charset_rejects_is_not_a_leaf_at_all`.

        // One loader shared by construction cost, not by instance: each source owns
        // its own so it stays independently `Send`, but they all come from the same
        // root so the open cannot disagree between traits.
        selected
            .into_iter()
            .map(|phenotype_id| {
                let files = leaves.by_phenotype[&phenotype_id].clone();
                Ok(GwasParquetSumstatSource {
                    trait_id: Arc::from(phenotype_id.as_str()),
                    root: root.to_string(),
                    loader: open_loader(root)?,
                    files,
                })
            })
            .collect()
    }

    /// How many leaf files this source will read. Lets a caller price a scan
    /// before committing to one, and is what the discovery tests assert against.
    pub fn n_files(&self) -> usize {
        self.files.len()
    }

    /// The root this source reads from, for error messages a caller composes.
    pub fn root(&self) -> &str {
        &self.root
    }

    /// Walk every file the filter admits, decoding each with `decode`.
    ///
    /// Shared by [`SumstatSource::load`] and [`SumstatSource::scan`] so that
    /// partition pruning, row-group pruning, and projection are established in
    /// one place. The two read paths differ only in which columns they ask for
    /// and what they build from them, which is exactly what `projection` and
    /// `decode` carry.
    ///
    /// `optional` is projected only when the file has the column. Required
    /// indices stay a prefix, so [`leaf_of`]'s positional mapping — and with it
    /// row-group pruning — does not move when an optional column is present.
    fn read<T>(
        &self,
        filter: &VariantFilter,
        projection: &'static [ExpectedColumn],
        optional: &'static [ExpectedColumn],
        mut decode: impl FnMut(
            &RecordBatch,
            &Arc<str>,
            &VariantFilter,
            &mut Vec<T>,
        ) -> Result<(), SumstatError>,
    ) -> Result<Vec<T>, SumstatError> {
        debug_assert!(
            optional.iter().all(|column| projection
                .iter()
                .all(|required| required.name != column.name)),
            "optional columns must be disjoint from the required projection"
        );
        let mut out = Vec::new();
        let mut files_pruned = 0usize;
        let mut groups_pruned = 0usize;

        for file in &self.files {
            // Cheapest possible rejection: the partition value alone, before the
            // file is opened.
            if !filter.admits_chromosome(&file.chrom) {
                files_pruned += 1;
                continue;
            }

            let builder = self
                .loader
                .open_builder(&file.relative_path)
                .map_err(|e| SumstatError::Parquet(format!("{}: {e}", file.relative_path)))?;
            let arrow_schema = builder.schema().clone();
            let mut indices = projection_indices(&arrow_schema, projection, &file.relative_path)?;
            indices.extend(present_optional_indices(&arrow_schema, optional));
            let mask = ProjectionMask::leaves(builder.parquet_schema(), indices.clone());

            let keep = admitted_row_groups(
                builder.metadata().row_groups(),
                &indices,
                projection,
                filter,
            );
            groups_pruned += builder.metadata().num_row_groups() - keep.len();
            if keep.is_empty() {
                continue;
            }

            let reader = builder
                .with_projection(mask)
                .with_row_groups(keep)
                .build()
                .map_err(|e| SumstatError::Parquet(format!("{}: {e}", file.relative_path)))?;

            for batch in reader {
                let batch = batch
                    .map_err(|e| SumstatError::Parquet(format!("{}: {e}", file.relative_path)))?;
                decode(&batch, &file.chrom, filter, &mut out)?;
            }
        }

        debug!(
            "{}: read {} rows from {} files ({} files and {} row groups pruned)",
            self.trait_id,
            out.len(),
            self.files.len() - files_pruned,
            files_pruned,
            groups_pruned
        );
        Ok(out)
    }
}

impl SumstatSource for GwasParquetSumstatSource {
    fn trait_id(&self) -> &str {
        &self.trait_id
    }

    fn load(&self, filter: &VariantFilter) -> Result<Vec<SumstatRow>, SumstatError> {
        let mut dropped = DropTally::default();
        let rows = self.read(
            filter,
            gwas::LOAD_PROJECTION,
            gwas::ALLELE_PROJECTION,
            |batch, chrom, filter, out| decode_load_batch(batch, chrom, filter, out, &mut dropped),
        )?;
        dropped.log(&self.trait_id);
        // A load that kept nothing, and dropped a non-CPRA id from a file with
        // no allele columns, names those columns. A mixed file still returns
        // its CPRA rows.
        if rows.is_empty() {
            if let Some(variant_id) = dropped.unrecoverable_id {
                return Err(SumstatError::MissingAlleleColumns { variant_id });
            }
        }
        Ok(rows)
    }

    fn scan(&self, filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError> {
        self.read(filter, gwas::SCAN_PROJECTION, &[], decode_scan_batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use empiroar_storage::LocalStorageBackend;
    use tempfile::TempDir;

    use super::open::tests::{
        ascending_p_value_tree, ascending_position_tree,
        ascending_position_tree_without_statistics, source, tree, write_leaf, FixtureRow,
    };

    /// Several files under one fixture partition must be unioned, not raced.
    #[test]
    fn several_files_under_one_leaf_are_unioned() {
        let dir = TempDir::new().expect("temp dir");
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "part-0",
            &[FixtureRow::quantitative("1:100:A:G", 100)],
            1024,
        );
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "part-1",
            &[FixtureRow::quantitative("1:200:C:T", 200)],
            1024,
        );

        let source = source(&dir);
        assert_eq!(source.n_files(), 2);
        let rows = source.load(&VariantFilter::all()).expect("load");
        let mut ids: Vec<&str> = rows.iter().map(|r| &*r.variant_id).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec!["1:100:A:G", "1:200:C:T"]);
    }

    /// Two run-named leaves from different run IDs in one selected fixture
    /// partition, using `<run-id>-part-001.parquet` naming, must both
    /// be read, with the union row count equal to the sum of the runs' rows.
    ///
    /// This is the run-named sibling of
    /// [`several_files_under_one_leaf_are_unioned`]: that test pins that a
    /// multi-leaf partition is not raced, while this one pins the *supported
    /// leaf naming* — a discovery change that keys on the filename (for
    /// per-run reads, say) passes that test and silently drops every
    /// historical run here. Neighbouring run-named leaves under a different
    /// phenotype or a different sample set are other partitions' data and must
    /// not contribute: the reader unions leaves under the selected root and
    /// partition, never the whole tree.
    #[test]
    fn run_named_leaves_from_two_runs_in_one_partition_are_unioned() {
        let dir = TempDir::new().expect("temp dir");
        let run_a = [
            FixtureRow::quantitative("1:100:A:G", 100),
            FixtureRow::quantitative("1:110:C:T", 110),
        ];
        let run_b = [
            FixtureRow::quantitative("1:200:G:A", 200),
            FixtureRow::quantitative("1:210:T:C", 210),
            FixtureRow::quantitative("1:220:A:G", 220),
        ];
        // The selected trait's chrom=1 partition, one run-named leaf per prior
        // run.
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "run-a-part-001",
            &run_a,
            1024,
        );
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "run-b-part-001",
            &run_b,
            1024,
        );
        // Run-named leaves the selection must exclude: another phenotype under
        // the same sample set, and the same phenotype under another sample set.
        write_leaf(
            dir.path(),
            "all",
            "height",
            "1",
            "run-c-part-001",
            &[FixtureRow::quantitative("1:300:C:G", 300)],
            1024,
        );
        write_leaf(
            dir.path(),
            "other",
            "bmi",
            "1",
            "run-d-part-001",
            &[FixtureRow::quantitative("1:310:G:T", 310)],
            1024,
        );

        let source = source(&dir);
        assert_eq!(
            source.n_files(),
            2,
            "discovery keeps only the selected trait's run-named leaves"
        );

        let rows = source
            .load(&VariantFilter::all())
            .expect("load unions every run-named leaf of the selected trait");
        assert!(
            !rows.is_empty(),
            "two nonempty appended runs must read as a nonempty union"
        );
        assert_eq!(
            rows.len(),
            run_a.len() + run_b.len(),
            "the union row count is the sum of the two runs' rows"
        );
        let mut ids: Vec<&str> = rows.iter().map(|r| &*r.variant_id).collect();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![
                "1:100:A:G",
                "1:110:C:T",
                "1:200:G:A",
                "1:210:T:C",
                "1:220:A:G"
            ]
        );
        assert!(rows.iter().all(|row| &*row.chrom == "1"));

        // The scan path walks the same discovered leaf set, so it unions too.
        let scanned = source.scan(&VariantFilter::all()).expect("scan");
        assert_eq!(scanned.len(), rows.len());
    }

    /// Only the requested leaf is read: another phenotype under the same root is
    /// a different trait and must not contribute rows.
    #[test]
    fn a_different_phenotype_under_the_same_root_is_not_read() {
        let dir = TempDir::new().expect("temp dir");
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "part-0",
            &[FixtureRow::quantitative("1:100:A:G", 100)],
            1024,
        );
        write_leaf(
            dir.path(),
            "all",
            "height",
            "1",
            "part-0",
            &[FixtureRow::quantitative("1:200:C:T", 200)],
            1024,
        );

        let source = source(&dir);
        assert_eq!(source.n_files(), 1);
        let rows = source.load(&VariantFilter::all()).expect("load");
        assert_eq!(rows.len(), 1);
        assert_eq!(&*rows[0].variant_id, "1:100:A:G");
    }

    /// Chromosome pruning must happen from the **path**, before a file is opened.
    ///
    /// Asserted by planting a `chrom=2` file that is not valid parquet: a reader
    /// that opens it fails, and one that prunes it by partition value succeeds. A
    /// row-count assertion alone would pass either way.
    #[test]
    fn a_pruned_chromosome_partition_is_never_opened() {
        let dir = TempDir::new().expect("temp dir");
        write_leaf(
            dir.path(),
            "all",
            "bmi",
            "1",
            "part-0",
            &[FixtureRow::quantitative("1:100:A:G", 100)],
            1024,
        );
        let unreadable = dir
            .path()
            .join("sample_set_id=all")
            .join("phenotype_id=bmi")
            .join("chrom=2");
        fs::create_dir_all(&unreadable).expect("fixture directory");
        fs::write(unreadable.join("part-0.parquet"), b"not parquet at all")
            .expect("unreadable fixture");

        let source = source(&dir);
        assert_eq!(source.n_files(), 2, "both partitions are discovered");

        let filter = VariantFilter::all().with_chromosomes(["1"]);
        let rows = source
            .load(&filter)
            .expect("the chrom=2 file is never opened");
        assert_eq!(rows.len(), 1);

        // And without the filter the corrupt file is reached, which is what
        // proves the assertion above was actually testing the pruning.
        assert!(source.load(&VariantFilter::all()).is_err());
    }

    /// Row-group pruning is an optimisation, so its only correctness obligation
    /// is to return exactly what an unpruned read returns. A wrong skip loses
    /// instruments with no error, which is why this compares against the full
    /// scan rather than asserting a row count.
    #[test]
    fn row_group_pruning_returns_exactly_what_a_full_read_returns() {
        let dir = ascending_position_tree();
        let source = source(&dir);

        let all = source.scan(&VariantFilter::all()).expect("scan");
        assert_eq!(all.len(), 20);

        for window in [
            100..=100,
            100..=140,
            140..=160,
            145..=155,
            200..=290,
            0..=99,
            291..=400,
            100..=290,
        ] {
            let pruned = source
                .scan(&VariantFilter::all().with_position_range(window.clone()))
                .expect("windowed scan");
            let expected: Vec<u32> = all
                .iter()
                .filter(|r| window.contains(&r.position))
                .map(|r| r.position)
                .collect();
            let got: Vec<u32> = pruned.iter().map(|r| r.position).collect();
            assert_eq!(got, expected, "window {window:?}");
        }
    }

    /// The same obligation for the p-value criterion, which prunes on a group's
    /// minimum.
    #[test]
    fn p_value_pruning_returns_exactly_what_a_full_read_returns() {
        let dir = ascending_p_value_tree();
        let source = source(&dir);

        let all = source.scan(&VariantFilter::all()).expect("scan");
        for threshold in [1e-20, 5e-8, 1e-12, 1.0, 1e-30] {
            let pruned = source
                .scan(&VariantFilter::all().with_max_p_value(threshold))
                .expect("thresholded scan");
            let expected = all.iter().filter(|r| r.p_value <= threshold).count();
            assert_eq!(pruned.len(), expected, "threshold {threshold:e}");
        }
    }

    /// An id set narrows a load to the instruments a pair cares about. It cannot
    /// prune row groups — there is no statistic for set membership — but it must
    /// still filter rows exactly.
    #[test]
    fn an_id_filter_selects_exactly_the_requested_variants() {
        let dir = tree(&[
            FixtureRow::quantitative("1:100:A:G", 100),
            FixtureRow::quantitative("1:200:C:T", 200),
            FixtureRow::quantitative("1:300:G:A", 300),
        ]);
        let filter = VariantFilter::all().with_ids(["1:100:A:G", "1:300:G:A"]);
        let rows = source(&dir).load(&filter).expect("load");
        let ids: Vec<&str> = rows.iter().map(|r| &*r.variant_id).collect();
        assert_eq!(ids, vec!["1:100:A:G", "1:300:G:A"]);
    }

    /// Tests for the pruning *decision* itself, separate from the read paths.
    ///
    /// The equivalence tests above assert that a pruned read returns what a full read
    /// returns. That is the correctness obligation, but it is satisfied vacuously by a
    /// pruner that never skips anything — so these assert that groups are genuinely
    /// being skipped, which is the only reason the criterion exists.
    mod pruning_tests {
        use super::*;

        /// Open the single leaf file of a fixture tree and hand back the row-group
        /// metadata plus the projected leaf indices, which is what
        /// [`admitted_row_groups`] reads.
        fn groups_admitted(dir: &TempDir, filter: &VariantFilter) -> (usize, usize) {
            let source = GwasParquetSumstatSource::discover(
                dir.path().to_str().expect("utf8 path"),
                &LocalStorageBackend,
                "all",
                "bmi",
                None,
            )
            .expect("discovery");
            let file = &source.files[0];
            let builder = source
                .loader
                .open_builder(&file.relative_path)
                .expect("opens");
            let schema = builder.schema().clone();
            let indices = projection_indices(&schema, gwas::LOAD_PROJECTION, &file.relative_path)
                .expect("projection resolves");
            let total = builder.metadata().num_row_groups();
            let kept = admitted_row_groups(
                builder.metadata().row_groups(),
                &indices,
                gwas::LOAD_PROJECTION,
                filter,
            );
            (kept.len(), total)
        }

        #[test]
        fn a_narrow_window_skips_most_row_groups() {
            let dir = ascending_position_tree();
            let (kept, total) = groups_admitted(&dir, &VariantFilter::all());
            assert_eq!(kept, total, "an empty filter must skip nothing");
            assert_eq!(total, 4, "the fixture is written as four groups of five");

            // Positions run 100, 110, … 290 in groups of five: 100-140, 150-190,
            // 200-240, 250-290. A window inside the first group must reach only it.
            let (kept, _) =
                groups_admitted(&dir, &VariantFilter::all().with_position_range(100..=140));
            assert_eq!(kept, 1);

            // A window spanning the boundary of two groups reaches exactly two.
            let (kept, _) =
                groups_admitted(&dir, &VariantFilter::all().with_position_range(140..=150));
            assert_eq!(kept, 2);

            // A window below every position reaches none, so the file is never read.
            let (kept, _) =
                groups_admitted(&dir, &VariantFilter::all().with_position_range(0..=99));
            assert_eq!(kept, 0);
        }

        #[test]
        fn a_p_value_threshold_skips_row_groups_whose_minimum_exceeds_it() {
            let dir = ascending_p_value_tree();
            // p-values run 1e-20 … 1e-1 ascending in groups of five, so the last
            // group's minimum (1e-5) is above a 5e-8 threshold and it must be skipped.
            let (kept, total) = groups_admitted(&dir, &VariantFilter::all().with_max_p_value(5e-8));
            assert!(kept < total, "kept {kept} of {total}");
            assert!(kept > 0, "the significant groups must still be read");

            // A threshold below every p-value skips every group.
            let (kept, _) = groups_admitted(&dir, &VariantFilter::all().with_max_p_value(1e-30));
            assert_eq!(kept, 0);
        }

        /// Absent statistics must fall through to "read the group". Skipping on
        /// missing evidence is how an optimisation turns into a silently missing
        /// instrument.
        #[test]
        fn a_file_written_without_statistics_is_read_in_full() {
            let dir = ascending_position_tree_without_statistics();
            let (kept, total) =
                groups_admitted(&dir, &VariantFilter::all().with_position_range(100..=140));
            assert_eq!(
                kept, total,
                "with no statistics to judge on, every group must be read"
            );
        }
    }
}
