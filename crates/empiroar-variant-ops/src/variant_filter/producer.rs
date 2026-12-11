//! Bounded decode-ahead and parallel filter of planned genotype blocks.
//!
//! Passing rows are sent to the writer thread in plan order. An empty block
//! plan falls back to `stream_variants`.

use std::collections::VecDeque;
use std::error::Error;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

use croaring::Bitmap;
use log::info;
use rayon::prelude::*;

use super::sink::{FilterPipeline, ProcessedRow};
use super::{check_cancelled, DECODE_PREFETCH_DEPTH, WRITER_GONE};
use crate::convert_filters::{ConvertVariantFilter, FilterStats};
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatch;
use empiroar_genotype_io::parquet_utils::OrientedVariantRow;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

fn genotypes_from_stream_chunk(
    genotypes: Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
) -> Result<empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatch, Box<dyn Error>> {
    use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, VariantMetadata};

    let mut rows = Vec::with_capacity(genotypes.len());
    for genotype in genotypes {
        let metadata = VariantMetadata::from_variant_id(&genotype.variant_id, "");
        if metadata.chrom.is_empty() {
            return Err(format!(
                "variant id '{}' has no chromosome on the stream fallback; the planned-block path keeps a non-CPRA id from its parquet columns",
                genotype.variant_id
            )
            .into());
        }
        let orientation = VariantOrientation {
            encoded_allele_is_alt: genotype.encoded_allele_is_alt(),
            encoded_allele_flip: genotype.encoded_allele_flip(),
        };
        rows.push(OrientedVariantRow::new(metadata, orientation, genotype));
    }
    Ok(GenotypeBatch::new(rows))
}

fn process_decoded_variant(
    row: &mut OrientedVariantRow,
    coding: DatasetGenotypeCoding,
    universe: &Bitmap,
    selection_plan: Option<&VariantSelectionPlan>,
    variant_filter: Option<&ConvertVariantFilter>,
    sample_filter: Option<&empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter>,
) -> ProcessedRow {
    if let Some(plan) = selection_plan {
        let metadata = row.metadata();
        if !plan.contains_position(&metadata.chrom, metadata.pos) {
            return ProcessedRow {
                row: None,
                stats: FilterStats {
                    total_input: 1,
                    rejected_by_region: 1,
                    ..FilterStats::default()
                },
            };
        }
    }
    let stats = if let Some(filter) = variant_filter {
        let (passes, stats) = if coding.requires_alt_complement(row.genotype()) {
            filter.passes_filter_within(row.genotype(), universe)
        } else {
            filter.passes_filter_with_kept(row.genotype(), None)
        };
        if !passes {
            return ProcessedRow { row: None, stats };
        }
        stats
    } else {
        FilterStats {
            total_input: 1,
            passed: 1,
            ..FilterStats::default()
        }
    };

    if let Some(sf) = sample_filter {
        sf.apply_to_genotype(row.genotype_mut());
    }

    ProcessedRow {
        row: Some(row.clone()),
        stats,
    }
}

/// Apply the configured filters to one decoded chunk in parallel, returning the
/// processed rows for the sink. Runs on the global rayon pool (shared with
/// decode) so the filter and decode phases co-schedule across all cores rather
/// than each owning a private, half-idle pool.
fn filter_batch(
    pipeline: &FilterPipeline,
    coding: DatasetGenotypeCoding,
    universe: &Bitmap,
    mut batch: GenotypeBatch,
) -> Result<Vec<ProcessedRow>, Box<dyn Error>> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    let processed: Result<Vec<ProcessedRow>, String> = batch
        .rows
        .par_iter_mut()
        .map(|row| {
            empiroar_core::cancel::check_cancelled().map_err(|e| e.to_string())?;
            Ok(process_decoded_variant(
                row,
                coding,
                universe,
                pipeline.selection_plan.as_ref(),
                pipeline.variant_filter.as_deref(),
                pipeline.sample_filter.as_deref(),
            ))
        })
        .collect();
    Ok(processed?)
}

/// Decode blocks with a bounded decode-ahead window, filter them on the global
/// rayon pool, and stream the passing rows to the writer thread in plan order.
///
/// Decode-ahead: up to [`DECODE_PREFETCH_DEPTH`] blocks decode concurrently on
/// the rayon pool (each block's own row-group decode is itself parallel), but a
/// FIFO of per-block one-shot receivers hands the decoded batches to the filter
/// in submission (plan) order, so the writer still sees blocks in per-chromosome
/// position order. `stream_variants` runs when the repository returns no
/// planned blocks. A stub repository uses that to stream its fixtures. An
/// allowlist that matches no row group also returns no blocks and takes this
/// same fallback. A label this path cannot place on a chromosome fails the
/// run. The planned-block path keeps that id from the parquet columns.
pub(super) fn run_producer(
    writer_tx: &SyncSender<Vec<ProcessedRow>>,
    input_repo: &dyn GenotypeRepository,
    pipeline: &FilterPipeline,
    coding: &DatasetGenotypeCoding,
    universe: &Bitmap,
    block_metadata: Vec<empiroar_genotype_io::genetic_entity_repo::BlockMetadata>,
    block_size: usize,
) -> Result<(), Box<dyn Error>> {
    if block_metadata.is_empty() {
        info!("No parquet block metadata available, falling back to stream_variants");
        for chunk_result in input_repo.stream_variants(block_size, None)? {
            check_cancelled()?;
            let genotypes = chunk_result?;
            let batch = genotypes_from_stream_chunk(genotypes)?;
            let processed = filter_batch(pipeline, *coding, universe, batch)?;
            writer_tx
                .send(processed)
                .map_err(|_| -> Box<dyn Error> { WRITER_GONE.into() })?;
        }
        check_cancelled()?;
        return Ok(());
    }

    // Decode `block` on the rayon pool, delivering the result through a one-shot
    // channel. Errors are lowered to `String` because the decode task must be
    // `Send + 'static` and `Box<dyn Error>` is neither; the caller re-boxes.
    let dispatch = |block: empiroar_genotype_io::genetic_entity_repo::BlockMetadata| -> Receiver<
        Result<GenotypeBatch, String>,
    > {
        let (tx, rx) = sync_channel(1);
        rayon::spawn(move || {
            let decoded = ParquetGenotypeRepository::process_block_genotype_batch(&block)
                .map_err(|e| e.to_string());
            let _ = tx.send(decoded);
        });
        rx
    };

    let mut blocks = VecDeque::from(block_metadata);
    let mut inflight: VecDeque<(
        empiroar_genotype_io::genetic_entity_repo::BlockMetadata,
        Receiver<Result<GenotypeBatch, String>>,
    )> = VecDeque::new();
    for _ in 0..DECODE_PREFETCH_DEPTH {
        match blocks.pop_front() {
            Some(block) => {
                let rx = dispatch(block.clone());
                inflight.push_back((block, rx));
            }
            None => break,
        }
    }

    while let Some((inflight_block, rx)) = inflight.pop_front() {
        check_cancelled()?;
        // Keep the decode-ahead window full before blocking on this block.
        if let Some(block) = blocks.pop_front() {
            let rx = dispatch(block.clone());
            inflight.push_back((block, rx));
        }
        let opened_rows = block_opened_rows(&inflight_block);
        let batch = rx
            .recv()
            .map_err(|_| -> Box<dyn Error> {
                "variant-filter decode worker dropped result".into()
            })?
            .map_err(|e| -> Box<dyn Error> { e.into() })?;
        let returned_rows = batch.rows.len();
        let mut processed = filter_batch(pipeline, *coding, universe, batch)?;
        attribute_pushed_down_rejections(&mut processed, opened_rows, returned_rows);
        writer_tx
            .send(processed)
            .map_err(|_| -> Box<dyn Error> { WRITER_GONE.into() })?;
    }

    check_cancelled()?;
    Ok(())
}

/// Stored rows this block opened. A segment that covers its planned row group
/// uses the parquet footer count, which stays in `stored_row_count` after
/// selected-variant counting rewrites `estimated_variant_count`. A sliced
/// segment opened only `variant_count` rows. Position-pruned row groups are
/// absent from the plan and stay uncounted.
fn block_opened_rows(block: &BlockMetadata) -> usize {
    block
        .row_groups
        .iter()
        .map(|segment| segment.opened_stored_rows())
        .sum()
}

/// Rows the `RowFilter` skipped are variant-list rejections. They never reach
/// `passes_filter`, so the decoded-row counter undercounts them. MAC and the
/// other QC counters stay on the decoded survivors.
fn attribute_pushed_down_rejections(
    processed: &mut Vec<ProcessedRow>,
    opened_rows: usize,
    returned_rows: usize,
) {
    let skipped = opened_rows.saturating_sub(returned_rows);
    if skipped == 0 {
        return;
    }
    processed.push(ProcessedRow {
        row: None,
        stats: FilterStats {
            total_input: skipped,
            rejected_by_variant_list: skipped,
            ..FilterStats::default()
        },
    });
}

#[cfg(test)]
mod tests {
    use super::super::sink::WritePlan;
    use super::super::{
        InputContext, VariantFilterConfig, VariantFilterRunner, ALLOWLIST_DECODE_BLOCK_ROWS,
    };
    use super::*;
    use arrow::array::Array;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockPlanRequest, GenericResult, GeneticEntityIterator,
    };
    use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
    use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
    use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
    use empiroar_identity::variant_utils::RegionalInterval;
    use empiroar_storage::create_storage_backend;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::basic::Compression;
    use parquet::file::metadata::ParquetMetaDataReader;
    use std::collections::HashSet;
    use std::fs::File;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tempfile::TempDir;

    fn empty_input_context() -> InputContext {
        InputContext {
            original_sample_count: 0,
            source_sample_ids: Vec::new(),
            filtered_sample_ids: Vec::new(),
            include_count: None,
            exclude_count: None,
            qc_sample_ids: None,
            coding: DatasetCodingMetadata::TIER_C,
        }
    }

    #[derive(Debug, Default)]
    struct StreamingFallbackRepo {
        sample_ids: Vec<String>,
        variants: Vec<ETXRoaringGenotype>,
        row_group_metadata_calls: AtomicUsize,
        stream_variants_calls: AtomicUsize,
        last_selection_plan: Mutex<Option<VariantSelectionPlan>>,
        last_block_size: AtomicUsize,
        last_row_group_aligned: AtomicBool,
        last_counts_selected: AtomicBool,
    }

    impl GenotypeRepository for StreamingFallbackRepo {
        fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
            Ok(self
                .variants
                .iter()
                .find(|v| v.variant_id == variant_id)
                .cloned())
        }

        fn get_by_variant_ids(
            &self,
            variant_ids: &[String],
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            let ids: HashSet<String> = variant_ids.iter().cloned().collect();
            let selected: Vec<ETXRoaringGenotype> = self
                .variants
                .iter()
                .filter(|v| ids.contains(&v.variant_id))
                .cloned()
                .collect();
            Ok(Box::new(std::iter::once(Ok(selected))))
        }

        fn stream_by_position(
            &self,
            _chromosome: &str,
            _start_pos: u64,
            _end_pos: u64,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::once(Ok(self.variants.clone()))))
        }

        fn stream_variants(
            &self,
            _chunk_size: usize,
            _sample_filter: Option<&[String]>,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            self.stream_variants_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(std::iter::once(Ok(self.variants.clone()))))
        }

        fn plan_blocks(&self, request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
            self.row_group_metadata_calls.fetch_add(1, Ordering::SeqCst);
            self.last_block_size
                .store(request.block_size().get(), Ordering::SeqCst);
            self.last_row_group_aligned
                .store(request.is_row_group_aligned(), Ordering::SeqCst);
            self.last_counts_selected
                .store(request.counts_selected_variants(), Ordering::SeqCst);
            *self.last_selection_plan.lock().unwrap() = request.selection_plan().cloned();
            Ok(Vec::new())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn test_streaming_fallback_path_with_stub_repo() -> Result<(), Box<dyn Error>> {
        let temp_dir = TempDir::new().expect("temp dir");
        let output_path = temp_dir.path().join("output");
        let config = VariantFilterConfig {
            input_path: "unused".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            rows_per_batch: 2,
            batches_per_file: 1,
            ..Default::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).expect("storage backend");
        storage
            .create_dir_all(&config.output_path)
            .expect("create output path");
        let repo = StreamingFallbackRepo {
            sample_ids: vec!["s1".to_string(), "s2".to_string()],
            variants: vec![
                ETXRoaringGenotype::from_bitmaps(
                    "chr1:100:A:T".to_string(),
                    Bitmap::new(),
                    Bitmap::new(),
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
                ETXRoaringGenotype::from_bitmaps(
                    "chr1:200:C:G".to_string(),
                    Bitmap::new(),
                    Bitmap::new(),
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
            ],
            ..Default::default()
        };
        let pipeline = FilterPipeline {
            variant_filter: None,
            sample_filter: None,
            criteria: None,
            selection_plan: None,
        };
        let write_plan = WritePlan {
            existing_metadata: None,
            skip_chroms: HashSet::new(),
        };
        let sink_result = runner
            .run_streaming_pipeline(
                &repo,
                &pipeline,
                &Bitmap::new(),
                write_plan,
                storage,
                &empty_input_context(),
            )
            .expect("streaming pipeline should succeed");
        assert_eq!(
            repo.row_group_metadata_calls.load(Ordering::SeqCst),
            1,
            "block planner is consulted exactly once"
        );
        assert_eq!(
            repo.stream_variants_calls.load(Ordering::SeqCst),
            1,
            "fallback path runs because metadata is empty"
        );
        assert_eq!(sink_result.total_written_new, 2);
        assert_eq!(sink_result.mappings.len(), 1);
        assert_eq!(sink_result.mappings[0].chrom, "chr1");
        let part_path = output_path.join(&sink_result.mappings[0].file_path);
        let file = std::fs::File::open(part_path).expect("part file exists");
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("reader builder")
            .build()
            .expect("reader");
        let batch = reader.next().expect("batch")?;
        let id_array =
            empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(&batch)
                .expect("genetic_entity_id column");
        let ids: Vec<&str> = (0..id_array.len()).map(|i| id_array.value(i)).collect();
        assert_eq!(ids, vec!["chr1:100:A:T", "chr1:200:C:G"]);
        assert_eq!(repo.sample_ids.len(), 2);
        Ok(())
    }

    /// A cancellation observed by the producer must abort the writer thread
    /// (finalizing valid footers rather than committing success) and surface a
    /// cancellation error from `run_streaming_pipeline`. Runs in a child process
    /// so toggling the global cancel flag cannot leak into sibling tests.
    #[test]
    fn streaming_pipeline_cancellation_returns_cancelled() {
        const CHILD: &str = "EMPIROAR_FILTER_STREAM_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "variant_filter::producer::tests::streaming_pipeline_cancellation_returns_cancelled",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let _reset = super::super::ResetCancellation;
        let temp_dir = TempDir::new().expect("temp dir");
        let output_path = temp_dir.path().join("output");
        let config = VariantFilterConfig {
            input_path: "unused".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            rows_per_batch: 2,
            batches_per_file: 1,
            ..Default::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).expect("storage backend");
        storage
            .create_dir_all(&config.output_path)
            .expect("create output path");
        let repo = StreamingFallbackRepo {
            sample_ids: vec!["s1".to_string(), "s2".to_string()],
            variants: vec![ETXRoaringGenotype::from_bitmaps(
                "chr1:100:A:T".to_string(),
                Bitmap::new(),
                Bitmap::new(),
                Bitmap::new(),
                VariantOrientation::PROVISIONAL_PLINK,
            )],
            ..Default::default()
        };
        let pipeline = FilterPipeline {
            variant_filter: None,
            sample_filter: None,
            criteria: None,
            selection_plan: None,
        };
        let write_plan = WritePlan {
            existing_metadata: None,
            skip_chroms: HashSet::new(),
        };

        empiroar_core::cancel::request_cancel();
        let err = match runner.run_streaming_pipeline(
            &repo,
            &pipeline,
            &Bitmap::new(),
            write_plan,
            storage,
            &empty_input_context(),
        ) {
            Ok(_) => panic!("cancelled streaming pipeline must return an error"),
            Err(err) => err,
        };
        assert!(
            empiroar_core::cancel::is_cancelled_message(&err.to_string()),
            "error must be a cancellation, got: {err}"
        );
    }

    fn genotypes_column_compression(part_path: &std::path::Path) -> Compression {
        let file = File::open(part_path).expect("open parquet");
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .expect("read metadata");
        let genotypes_idx = metadata
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|c| c.path().parts()[0] == "genotypes")
            .expect("genotypes column");
        metadata.row_group(0).column(genotypes_idx).compression()
    }

    fn run_streaming_write_with_compression(
        compression: GenotypeColumnCompression,
    ) -> (TempDir, std::path::PathBuf) {
        let temp_dir = TempDir::new().expect("temp dir");
        let output_path = temp_dir.path().join("output");
        let config = VariantFilterConfig {
            input_path: "unused".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            rows_per_batch: 2,
            batches_per_file: 1,
            genotype_compression: compression,
            ..Default::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).expect("storage backend");
        storage
            .create_dir_all(&config.output_path)
            .expect("create output path");
        let repo = StreamingFallbackRepo {
            sample_ids: vec!["s1".to_string(), "s2".to_string()],
            variants: vec![
                ETXRoaringGenotype::from_bitmaps(
                    "chr1:100:A:T".to_string(),
                    Bitmap::new(),
                    Bitmap::new(),
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
                ETXRoaringGenotype::from_bitmaps(
                    "chr1:200:C:G".to_string(),
                    Bitmap::new(),
                    Bitmap::new(),
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
            ],
            ..Default::default()
        };
        let pipeline = FilterPipeline {
            variant_filter: None,
            sample_filter: None,
            criteria: None,
            selection_plan: None,
        };
        let write_plan = WritePlan {
            existing_metadata: None,
            skip_chroms: HashSet::new(),
        };
        let sink_result = runner
            .run_streaming_pipeline(
                &repo,
                &pipeline,
                &Bitmap::new(),
                write_plan,
                storage,
                &empty_input_context(),
            )
            .expect("streaming pipeline should succeed");
        assert_eq!(sink_result.mappings.len(), 1);
        let part_path = output_path.join(&sink_result.mappings[0].file_path);
        (temp_dir, part_path)
    }

    #[test]
    fn variant_filter_shard_respects_genotype_compression() {
        for (compression, expected) in [
            (GenotypeColumnCompression::Zstd, "zstd"),
            (GenotypeColumnCompression::Uncompressed, "uncompressed"),
            (GenotypeColumnCompression::Snappy, "snappy"),
        ] {
            let (_temp_dir, part_path) = run_streaming_write_with_compression(compression);
            assert!(part_path.exists(), "part file for {expected}");
            let codec = genotypes_column_compression(&part_path);
            match compression {
                GenotypeColumnCompression::Zstd => {
                    assert!(
                        matches!(codec, Compression::ZSTD(_)),
                        "expected ZSTD for {expected}, got {codec:?}"
                    );
                }
                GenotypeColumnCompression::Uncompressed => {
                    assert_eq!(codec, Compression::UNCOMPRESSED);
                }
                GenotypeColumnCompression::Snappy => {
                    assert_eq!(codec, Compression::SNAPPY);
                }
            }
        }
    }

    #[test]
    fn test_variant_list_triggers_row_group_pruning() {
        let temp_dir = TempDir::new().expect("temp dir");
        let output_path = temp_dir.path().join("plan_capture");
        let variant_list_path = temp_dir.path().join("allowlist.txt");
        std::fs::write(
            &variant_list_path,
            "chr1:100:A:T\nchr2:500:G:C\nchr1:300:T:A\n",
        )
        .expect("write allowlist");

        let config = VariantFilterConfig {
            input_path: "unused".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            variant_list_file: Some(variant_list_path.to_string_lossy().to_string()),
            rows_per_batch: 2,
            batches_per_file: 1,
            ..Default::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).expect("storage backend");
        storage
            .create_dir_all(&config.output_path)
            .expect("create output path");
        let repo = StreamingFallbackRepo {
            sample_ids: vec!["s1".to_string()],
            variants: vec![ETXRoaringGenotype::from_bitmaps(
                "chr1:100:A:T".to_string(),
                Bitmap::new(),
                Bitmap::new(),
                Bitmap::new(),
                VariantOrientation::PROVISIONAL_PLINK,
            )],
            ..Default::default()
        };
        let resolved = runner
            .resolve_variant_list()
            .expect("allowlist load")
            .expect("allowlist present");
        let allowlist = runner
            .variant_id_allowlist(Some(&resolved))
            .expect("allowlist present");
        let selection_plan =
            VariantSelectionPlan::new(None, vec![], Some(allowlist.iter().cloned().collect()));
        assert!(
            selection_plan.chromosome_filter().is_none(),
            "no explicit chromosome filter is configured"
        );
        let pipeline = FilterPipeline {
            variant_filter: None,
            sample_filter: None,
            criteria: None,
            selection_plan: Some(selection_plan),
        };
        let write_plan = WritePlan {
            existing_metadata: None,
            skip_chroms: HashSet::new(),
        };
        runner
            .run_streaming_pipeline(
                &repo,
                &pipeline,
                &Bitmap::new(),
                write_plan,
                storage,
                &empty_input_context(),
            )
            .expect("streaming pipeline should succeed");

        let captured = repo
            .last_selection_plan
            .lock()
            .unwrap()
            .clone()
            .expect("selection plan was forwarded to repo");
        let positions = captured
            .variant_positions_by_chrom()
            .expect("plan exposes variant_positions_by_chrom");
        assert_eq!(
            positions.get("chr1").map(|v| v.as_slice()),
            Some(&[100u32, 300][..])
        );
        assert_eq!(
            positions.get("chr2").map(|v| v.as_slice()),
            Some(&[500u32][..])
        );
        assert!(captured.chromosome_filter().is_none());
        assert!(
            captured.variant_id_set().is_some(),
            "the strict id set is forwarded so the parquet RowFilter can skip non-matching pages"
        );
        assert_eq!(
            repo.last_block_size.load(Ordering::SeqCst),
            ALLOWLIST_DECODE_BLOCK_ROWS,
            "an allowlist plans one row group per decode block, not a part-sized block"
        );
        assert!(
            repo.last_row_group_aligned.load(Ordering::SeqCst),
            "an allowlist keeps row groups whole so the id RowFilter stays valid"
        );
        assert!(
            !repo.last_counts_selected.load(Ordering::SeqCst),
            "selected-variant counting rewrites the opened-row denominator"
        );
    }

    /// Intervals alone prune row groups through the plan's interval map. They
    /// build no `RowFilter`, so the decode block stays part-sized and is not
    /// row-group aligned.
    #[test]
    fn regions_alone_prune_by_interval_without_row_group_alignment() {
        let temp_dir = TempDir::new().expect("temp dir");
        let output_path = temp_dir.path().join("region_plan_capture");
        let config = VariantFilterConfig {
            input_path: "unused".to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            regions: vec![RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 50,
                end_pos: 150,
            }],
            rows_per_batch: 2,
            batches_per_file: 3,
            ..Default::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).expect("storage backend");
        storage
            .create_dir_all(&config.output_path)
            .expect("create output path");
        let repo = StreamingFallbackRepo {
            sample_ids: vec!["s1".to_string()],
            variants: ["chr1:49:A:T", "chr1:50:A:T", "chr1:150:A:T", "chr1:151:A:T"]
                .into_iter()
                .map(|id| {
                    ETXRoaringGenotype::from_bitmaps(
                        id.to_string(),
                        Bitmap::new(),
                        Bitmap::new(),
                        Bitmap::new(),
                        VariantOrientation::PROVISIONAL_PLINK,
                    )
                })
                .collect(),
            ..Default::default()
        };
        let input_context = empty_input_context();
        let pipeline = FilterPipeline {
            variant_filter: None,
            sample_filter: None,
            criteria: None,
            selection_plan: Some(VariantSelectionPlan::new(
                None,
                config.regions.clone(),
                None,
            )),
        };
        let write_plan = WritePlan {
            existing_metadata: None,
            skip_chroms: HashSet::new(),
        };
        let sink = runner
            .run_streaming_pipeline(
                &repo,
                &pipeline,
                &Bitmap::new(),
                write_plan,
                storage,
                &input_context,
            )
            .expect("streaming pipeline should succeed");

        let captured = repo
            .last_selection_plan
            .lock()
            .unwrap()
            .clone()
            .expect("selection plan was forwarded to repo");
        assert_eq!(
            captured
                .regional_interval_map()
                .and_then(|map| map.get("chr1"))
                .map(Vec::as_slice),
            Some(&[(50u32, 150u32)][..])
        );
        assert!(captured.variant_id_set().is_none());
        assert_eq!(repo.last_block_size.load(Ordering::SeqCst), 6);
        assert!(!repo.last_row_group_aligned.load(Ordering::SeqCst));
        assert_eq!(sink.total_written_new, 2, "only 50 and 150 are inside");
        assert_eq!(sink.stats.rejected_by_region, 2);
        assert_eq!(sink.stats.rejected_by_variant_list, 0);
    }
}
