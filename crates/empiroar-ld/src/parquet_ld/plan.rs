//! Block planning for the window and inter-chromosomal reporters.
//!
//! Builds the selection plan, chromosome keep-set, and pre-read claims.
//! Candidate-id pushdown stays on the paths whose universe is the id set.

use std::collections::{HashMap, HashSet};
use std::io;

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, GenotypeRepository};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

use super::config::LDConfig;

/// Matches the prune engine's block size so both share decode behavior.
pub(super) const LD_BLOCK_VARIANTS: usize = 4096;

/// Build the [`VariantSelectionPlan`] for a block plan out of a chromosome
/// allowlist and, when the caller's candidate universe is exactly known, the
/// candidate ids. `None` when neither restriction is set.
///
/// Handing the candidates over is what lets `plan_blocks` skip whole files and
/// row groups whose position range holds none of them, and push the id set down
/// as a parquet `RowFilter` (which additionally needs
/// `BlockPlanRequest::row_group_aligned`). Only a caller whose candidate
/// universe *is* the id set may do that: a path that discovers partners by
/// proximity rather than by name — the `Touching` window scan — would lose
/// legitimate partners and silently shrink its report.
///
/// Candidates are emitted in both the canonical (`chrN:…`) and bare (`N:…`)
/// chromosome spellings. [`VariantSelectionPlan`] derives its position map by
/// parsing each id's chromosome field verbatim, and `plan_blocks` looks that map
/// up by `file_mappings[].chrom`; a chromosome absent from the map prunes
/// *every* file on it, so a dataset whose `metadata.json` spells chromosomes
/// bare while its ids are canonical would plan to nothing rather than merely
/// plan too much. Whichever spelling the dataset does not use cannot match a
/// real `id` column value either, so the pushed-down `RowFilter` is unaffected.
pub(crate) fn planning_selection_plan(
    chromosomes: Option<&HashSet<String>>,
    candidates: Option<&HashSet<String>>,
) -> Option<VariantSelectionPlan> {
    if chromosomes.is_none() && candidates.is_none() {
        return None;
    }
    let candidate_ids = candidates.map(|ids| {
        let mut both_spellings = Vec::with_capacity(ids.len() * 2);
        for id in ids {
            both_spellings.push(id.clone());
            if let Some((chrom, rest)) = id.split_once(':') {
                match chrom.strip_prefix("chr") {
                    Some(bare) => both_spellings.push(format!("{bare}:{rest}")),
                    None => both_spellings.push(format!("chr{chrom}:{rest}")),
                }
            }
        }
        both_spellings
    });
    Some(VariantSelectionPlan::new(
        chromosomes.cloned(),
        Vec::new(),
        candidate_ids,
    ))
}

/// Chromosomes the block planner should open, and how many were left unread.
///
/// `None` means every chromosome, which is the default path: no directory is
/// listed and the skip count is `0`. Sharded `append-skip-existing` drops a
/// chromosome whose `chrom=` directory already holds parquet, so that
/// chromosome's footers are not read. The skip count is taken while filtering,
/// the same way `ld-prune` counts a presweep skip. Diffing the returned keep
/// set against chromosomes that later produced blocks would miss a chromosome
/// that was occupied, and would also count a keep chromosome that simply had
/// no variants.
pub(super) fn ld_plan_chromosomes(
    repo: &dyn GenotypeRepository,
    config: &LDConfig,
    storage: &dyn empiroar_storage::StorageBackend,
    output_uri: &str,
) -> io::Result<(Option<HashSet<String>>, usize)> {
    let skip = config.partition_shard_rows > 0
        && config.write_mode == empiroar_storage::WriteMode::AppendSkipExisting;
    if !skip {
        let filter = (!config.target_chromosomes.is_empty())
            .then(|| config.target_chromosomes.iter().cloned().collect());
        return Ok((filter, 0));
    }
    let requested: Vec<String> = if config.target_chromosomes.is_empty() {
        repo.dataset_chromosomes()
    } else {
        config.target_chromosomes.clone()
    };
    let mut keep = HashSet::new();
    let mut skipped = 0usize;
    for chrom in &requested {
        if crate::ld_output_policy::shard_occupied(storage, output_uri, chrom)? {
            log::info!("LD report: chromosome {chrom} already written; leaving it unread");
            skipped += 1;
        } else {
            keep.insert(chrom.clone());
        }
    }
    Ok((Some(keep), skipped))
}

/// Stake chromosome claims before genotypes are read.
///
/// Only sharded `append-skip-existing` claims, and only the chromosomes
/// [`ld_plan_chromosomes`] kept. An occupied `chrom=` directory is left
/// unclaimed so a later resume with a different owner can skip it. The default
/// path returns before any storage call.
pub(super) fn claim_ld_chromosomes_before_read(
    storage: &dyn empiroar_storage::StorageBackend,
    output_uri: &str,
    config: &LDConfig,
    keep: Option<&HashSet<String>>,
) -> io::Result<()> {
    if config.partition_shard_rows == 0
        || config.write_mode != empiroar_storage::WriteMode::AppendSkipExisting
    {
        return Ok(());
    }
    let Some(keep) = keep else {
        return Ok(());
    };
    let mut chromosomes: Vec<String> = keep.iter().cloned().collect();
    chromosomes.sort();
    crate::ld_output_policy::claim_ld_chromosomes(
        storage,
        output_uri,
        &chromosomes,
        config.write_mode,
        &empiroar_genotype_io::parquet_utils::ClaimOwner::from_env(),
    )
}

/// Group `BlockMetadata` references by chromosome so each chromosome's pair
/// scan runs as an independent unit. Preserves block order within a
/// chromosome.
pub(crate) fn group_blocks_by_chromosome(
    blocks: &[BlockMetadata],
) -> HashMap<String, Vec<&BlockMetadata>> {
    let mut by_chromosome: HashMap<String, Vec<&BlockMetadata>> = HashMap::new();
    for block in blocks {
        by_chromosome
            .entry(block.chromosome.clone())
            .or_default()
            .push(block);
    }
    by_chromosome
}

#[cfg(test)]
mod skip_existing_plan_tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockPlanRequest, GenericResult, GeneticEntityIterator,
    };
    use empiroar_storage::LocalStorageBackend;

    /// Reports a fixed chromosome list. Skip planning never decodes.
    struct ChromosomeListRepo {
        chromosomes: Vec<String>,
    }

    impl GenotypeRepository for ChromosomeListRepo {
        fn get_by_variant_id(
            &self,
            _variant_id: &str,
        ) -> GenericResult<Option<ETXRoaringGenotype>> {
            unreachable!("skip planning does not decode")
        }

        fn get_by_variant_ids(
            &self,
            _variant_ids: &[String],
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("skip planning does not decode")
        }

        fn stream_by_position(
            &self,
            _chromosome: &str,
            _start_pos: u64,
            _end_pos: u64,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("skip planning does not decode")
        }

        fn stream_variants(
            &self,
            _chunk_size: usize,
            _sample_filter: Option<&[String]>,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("skip planning does not decode")
        }

        fn plan_blocks(
            &self,
            _request: &BlockPlanRequest<'_>,
        ) -> GenericResult<Vec<BlockMetadata>> {
            unreachable!("skip planning does not plan blocks")
        }

        fn dataset_chromosomes(&self) -> Vec<String> {
            self.chromosomes.clone()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn sharded_skip_config(targets: &[&str]) -> LDConfig {
        LDConfig {
            partition_shard_rows: 1_000,
            write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
            target_chromosomes: targets.iter().map(|chrom| (*chrom).to_string()).collect(),
            ..LDConfig::default()
        }
    }

    #[test]
    fn append_skip_existing_counts_occupied_chromosomes_even_when_every_one_is_skipped() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        for chrom in ["chr1", "chr2"] {
            let dir = temp.path().join(format!("chrom={chrom}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("part-0000.parquet"), b"kept").unwrap();
        }
        let repo = ChromosomeListRepo {
            chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        };
        let storage = LocalStorageBackend::new();

        let (keep, skipped) =
            ld_plan_chromosomes(&repo, &sharded_skip_config(&[]), &storage, root).unwrap();

        assert_eq!(skipped, 2);
        assert!(keep.unwrap().is_empty());
    }

    #[test]
    fn append_skip_existing_keeps_an_unoccupied_chromosome_and_counts_the_rest() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let occupied = temp.path().join("chrom=chr1");
        std::fs::create_dir_all(&occupied).unwrap();
        std::fs::write(occupied.join("part-0000.parquet"), b"kept").unwrap();
        let repo = ChromosomeListRepo {
            chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        };
        let storage = LocalStorageBackend::new();

        let (keep, skipped) = ld_plan_chromosomes(
            &repo,
            &sharded_skip_config(&["chr1", "chr2"]),
            &storage,
            root,
        )
        .unwrap();

        assert_eq!(skipped, 1);
        assert_eq!(keep.unwrap(), ["chr2".to_string()].into_iter().collect());
    }

    #[test]
    fn single_file_append_skip_existing_does_not_list_or_count_skips() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let repo = ChromosomeListRepo {
            chromosomes: vec!["chr1".to_string()],
        };
        let storage = LocalStorageBackend::new();
        let config = LDConfig {
            write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
            ..LDConfig::default()
        };

        let (keep, skipped) = ld_plan_chromosomes(&repo, &config, &storage, root).unwrap();

        assert_eq!(skipped, 0);
        assert!(keep.is_none());
    }
}

#[cfg(test)]
mod plan_pushdown_tests {
    //! Candidate-id pushdown into `plan_blocks` for the window reporter.
    //!
    //! Two things have to hold at once. `WithinSet` pairing, whose candidate
    //! universe *is* the requested set, must prune files and row groups that
    //! hold no candidate and still emit the pairs it emitted before.
    //! `Touching` pairing must *not* receive the pushdown: its neighbours are
    //! whatever falls inside the window, so pruning to the index ids would
    //! silently drop legitimate partners.
    //!
    //! Both are asserted against a second copy of the same variants written as
    //! one row group, on which the plan has nothing to prune — that layout is
    //! the pre-pushdown plan, so equality against it is the parity statement.

    use super::*;
    use crate::parquet_ld::{calculate_ld, IndexPairing, IndexTargets, LdMetrics};
    use arrow::array::{BinaryBuilder, StringBuilder, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, ParquetGenotypeRepository};
    use empiroar_genotype_io::genotype_call_serialization::{
        GenotypeSerializer, PortableGenotypeSerializer,
    };
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::arrow_writer::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use std::fs::File;
    use std::sync::Arc;
    use tempfile::TempDir;

    const SAMPLES: u32 = 100;
    const VARIANTS: usize = 120;
    const ROW_GROUP: usize = 20;

    fn variant_id_on(chrom: &str, i: usize) -> String {
        format!("chr{chrom}:{}:A:T", 1000 + i * 100)
    }

    fn variant_id(i: usize) -> String {
        variant_id_on("1", i)
    }

    /// One roar dataset holding [`VARIANTS`] variants per chromosome at 100 bp
    /// spacing, cut into row groups of `row_group_size`.
    ///
    /// The chromosome labels in `metadata.json` are deliberately bare (`1`) while
    /// the ids are canonical (`chr1:…`): that is the spelling mismatch a position
    /// map keyed on the id's own chromosome would turn into "prune every file",
    /// so every assertion below also covers it.
    fn write_fixture_on(row_group_size: usize, chroms: &[&str]) -> TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("pos", DataType::UInt32, false),
            Field::new("genotypes", DataType::Binary, false),
        ]));
        let serializer = PortableGenotypeSerializer;

        for chrom in chroms {
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(row_group_size))
                .build();
            let file = File::create(dir.path().join(format!("chr{chrom}.parquet")))
                .expect("create parquet");
            let mut writer =
                ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).expect("arrow writer");
            let mut ids = StringBuilder::new();
            let mut positions = UInt32Array::builder(VARIANTS);
            let mut genotypes = BinaryBuilder::new();
            for i in 0..VARIANTS {
                let id = variant_id_on(chrom, i);
                ids.append_value(&id);
                positions.append_value(1000 + i as u32 * 100);
                // Carrier count varies with i so no two variants are identical
                // and none is monomorphic (which QC would drop).
                let alt_homs: Bitmap = (0..(5 + (i as u32 % 17))).collect();
                let genotype = ETXRoaringGenotype::from_bitmaps(
                    id,
                    Bitmap::new(),
                    alt_homs,
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                );
                genotypes.append_value(serializer.serialize(&genotype).unwrap());
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(ids.finish()),
                    Arc::new(positions.finish()),
                    Arc::new(genotypes.finish()),
                ],
            )
            .expect("record batch");
            writer.write(&batch).expect("write batch");
            writer.finish().expect("finish parquet");
        }

        let sample_ids: Vec<String> = (0..SAMPLES).map(|s| format!("\"s{s}\"")).collect();
        let mappings: Vec<String> = chroms
            .iter()
            .map(|chrom| {
                format!(
                    r#"{{"chrom":"{chrom}","file_path":"chr{chrom}.parquet","min_pos":1000,"max_pos":{}}}"#,
                    1000 + (VARIANTS - 1) * 100
                )
            })
            .collect();
        let metadata = format!(
            r#"{{"total_sample_count":{SAMPLES},"total_entity_count":{},
                "sample_ids":[{}],"description":"plan pushdown fixture",
                "file_mappings":[{}]}}"#,
            VARIANTS * chroms.len(),
            sample_ids.join(","),
            mappings.join(","),
        );
        std::fs::write(dir.path().join("metadata.json"), metadata).expect("write metadata");
        dir
    }

    fn write_fixture(row_group_size: usize) -> TempDir {
        write_fixture_on(row_group_size, &["1"])
    }

    /// Number of parquet row groups a plan selects, summed over blocks.
    fn planned_row_groups(dir: &TempDir, plan: Option<&VariantSelectionPlan>) -> usize {
        let repo = ParquetGenotypeRepository::new(dir.path()).expect("open repo");
        let request = BlockPlanRequest::new(LD_BLOCK_VARIANTS)
            .row_group_aligned(plan.is_some())
            .with_selection_plan_opt(plan);
        repo.plan_blocks(&request)
            .expect("plan blocks")
            .iter()
            .map(|block| block.row_groups.len())
            .sum()
    }

    /// Run the reporter and return its `(variant1, variant2)` pairs plus the
    /// input / qc_pass accounting.
    fn run_report(dir: &TempDir, targets: IndexTargets) -> (Vec<(String, String)>, usize, usize) {
        run_report_with(dir, targets, false)
    }

    fn run_report_with(
        dir: &TempDir,
        targets: IndexTargets,
        inter_chrom: bool,
    ) -> (Vec<(String, String)>, usize, usize) {
        let repo = ParquetGenotypeRepository::new(dir.path()).expect("open repo");
        let output = dir.path().join(if inter_chrom {
            "icld.parquet"
        } else {
            "pairs.parquet"
        });
        let config = LDConfig {
            // Wide enough that every variant on the chromosome is an in-window
            // partner of the Touching anchor, so a pruned row group is visible
            // as missing pairs rather than as a window that never reached it.
            window_kb: 100,
            ld_window: 10_000,
            window_r2: Some(0.0),
            metrics: LdMetrics::R2,
            num_threads: 1,
            index_targets: Some(targets),
            inter_chrom,
            ..Default::default()
        };
        let uri = output.to_string_lossy();
        let storage = empiroar_storage::create_storage_backend(&uri).expect("storage");
        let summary = calculate_ld(&repo, SAMPLES, config, &uri, storage).expect("ld report");

        let file = File::open(&output).expect("open pairs");
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("pairs builder")
            .build()
            .expect("pairs reader");
        let mut pairs = Vec::new();
        for batch in reader {
            let batch = batch.expect("pairs batch");
            let v1 = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .expect("variant1 utf8");
            let v2 = batch
                .column(1)
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .expect("variant2 utf8");
            for row in 0..batch.num_rows() {
                pairs.push((v1.value(row).to_string(), v2.value(row).to_string()));
            }
        }
        pairs.sort();
        (pairs, summary.total_input, summary.total_qc_pass)
    }

    /// Candidates deliberately sparse across the row groups: one in the first,
    /// one in the middle, one in the last, so three of six row groups hold no
    /// candidate at all and pruning has something to remove.
    fn sparse_candidates() -> Vec<String> {
        vec![variant_id(0), variant_id(55), variant_id(VARIANTS - 1)]
    }

    #[test]
    fn within_set_prunes_candidate_free_row_groups_without_changing_pairs() {
        let sparse = write_fixture(ROW_GROUP);
        let flat = write_fixture(VARIANTS);

        let candidates: HashSet<String> = sparse_candidates().into_iter().collect();
        let plan = planning_selection_plan(None, Some(&candidates))
            .expect("candidates produce a selection plan");

        // The fixture's sparsity has to be real: a layout where every row group
        // holds a candidate would make the parity assertion below vacuous.
        assert_eq!(
            planned_row_groups(&sparse, None),
            VARIANTS / ROW_GROUP,
            "unrestricted plan should select every row group"
        );
        assert_eq!(
            planned_row_groups(&sparse, Some(&plan)),
            sparse_candidates().len(),
            "candidate positions should leave one row group per candidate"
        );
        // Nothing to prune on the single-row-group layout, which is what makes
        // it the pre-pushdown baseline.
        assert_eq!(planned_row_groups(&flat, Some(&plan)), 1);

        let targets = || IndexTargets {
            variant_ids: Vec::new(),
            region: None,
            pairing: IndexPairing::WithinSet,
            set_ids: sparse_candidates(),
        };
        let (sparse_pairs, sparse_input, sparse_qc) = run_report(&sparse, targets());
        let (flat_pairs, flat_input, flat_qc) = run_report(&flat, targets());

        assert_eq!(
            sparse_pairs.len(),
            3,
            "all-by-all among 3 set members is 3 pairs, got {sparse_pairs:?}"
        );
        assert_eq!(sparse_pairs, flat_pairs);
        // `decode_qc_pack_block_counted` defines `input` as the allowlisted
        // pre-QC count, and a row group pruned by position holds no allowlisted
        // variant, so the accounting cannot move.
        assert_eq!((sparse_input, sparse_qc), (flat_input, flat_qc));
        assert_eq!((sparse_input, sparse_qc), (3, 3));
    }

    #[test]
    fn touching_keeps_window_partners_outside_the_index_row_group() {
        let sparse = write_fixture(ROW_GROUP);
        let flat = write_fixture(VARIANTS);

        // A single anchor in the first row group. Its in-window partners live in
        // every row group on the chromosome, all five of which a candidate-id
        // pushdown would prune — so a full partner count is the assertion that
        // `Touching` never receives it.
        let anchor = variant_id(10);
        let anchor_only: HashSet<String> = [anchor.clone()].into_iter().collect();
        assert_eq!(
            planned_row_groups(
                &sparse,
                Some(&planning_selection_plan(None, Some(&anchor_only)).expect("plan")),
            ),
            1,
            "the anchor's position is confined to one row group, so a pushdown \
             here would be observable"
        );

        let targets = || IndexTargets {
            variant_ids: vec![anchor.clone()],
            region: None,
            pairing: IndexPairing::Touching,
            set_ids: Vec::new(),
        };
        let (sparse_pairs, sparse_input, sparse_qc) = run_report(&sparse, targets());
        let (flat_pairs, flat_input, flat_qc) = run_report(&flat, targets());

        assert_eq!(
            sparse_pairs.len(),
            VARIANTS - 1,
            "the anchor must still pair with every other variant on the chromosome"
        );
        assert_eq!(sparse_pairs, flat_pairs);
        assert_eq!((sparse_input, sparse_qc), (flat_input, flat_qc));
        assert_eq!(
            (sparse_input, sparse_qc),
            (VARIANTS, VARIANTS),
            "Touching decodes the whole chromosome, so input counts every variant"
        );
    }

    /// The motivating case: an inter-chromosomal run restricted to a small panel
    /// would otherwise plan every file and every row group in the dataset. Its candidate
    /// universe is the panel, so both pruning dimensions apply — and unlike the
    /// window paths this one is `row_group_aligned`, so the id `RowFilter` reaches
    /// the decode too.
    #[test]
    fn inter_chrom_panel_prunes_row_groups_without_changing_pairs() {
        let chroms = ["1", "2", "3"];
        let sparse = write_fixture_on(ROW_GROUP, &chroms);
        let flat = write_fixture_on(VARIANTS, &chroms);

        // Two candidates per chromosome, in the first and last row group, so four
        // of six row groups per chromosome hold none.
        let panel: Vec<String> = chroms
            .iter()
            .flat_map(|chrom| [variant_id_on(chrom, 0), variant_id_on(chrom, VARIANTS - 1)])
            .collect();
        let candidates: HashSet<String> = panel.iter().cloned().collect();
        let plan = planning_selection_plan(None, Some(&candidates)).expect("selection plan");

        assert_eq!(
            planned_row_groups(&sparse, None),
            VARIANTS / ROW_GROUP * chroms.len(),
            "unrestricted plan selects every row group in the dataset"
        );
        assert_eq!(
            planned_row_groups(&sparse, Some(&plan)),
            2 * chroms.len(),
            "panel positions should leave two row groups per chromosome"
        );

        let targets = || IndexTargets {
            variant_ids: Vec::new(),
            region: None,
            pairing: IndexPairing::WithinSet,
            set_ids: panel.clone(),
        };
        let (sparse_pairs, sparse_input, sparse_qc) = run_report_with(&sparse, targets(), true);
        let (flat_pairs, flat_input, flat_qc) = run_report_with(&flat, targets(), true);

        // Every cross-chromosome pair among 2 candidates x 3 chromosomes.
        assert_eq!(sparse_pairs.len(), 12, "got {sparse_pairs:?}");
        assert!(
            sparse_pairs
                .iter()
                .all(|(a, b)| a.split(':').next() != b.split(':').next()),
            "inter-chromosomal output must hold no same-chromosome pair"
        );
        assert_eq!(sparse_pairs, flat_pairs);
        // `decode_qc_pack_block_counted` defines `input` as the allowlisted
        // pre-QC count, and a row group pruned by position holds no allowlisted
        // variant, so the accounting cannot move.
        assert_eq!((sparse_input, sparse_qc), (flat_input, flat_qc));
        assert_eq!((sparse_input, sparse_qc), (panel.len(), panel.len()));
    }
}
