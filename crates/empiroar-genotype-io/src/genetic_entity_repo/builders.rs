//! Fluent builders over dataset creation, export, and query.

use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::{
    GenericResult, GeneticEntityIterator, GenotypeRepository, GenotypeWriter,
    ParquetGenotypeRepository,
};

/// Builder for creating new parquet datasets
///
/// Provides a fluent API for configuring dataset creation parameters.
/// All parameters are optional with sensible defaults.
///
/// # Example
/// ```rust,no_run
/// use empiroar_genotype_io::genetic_entity_repo::{ParquetGenotypeRepository, DatasetBuilder};
/// use empiroar_core::genetic_utils::ETXRoaringGenotype;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let genotypes: Vec<ETXRoaringGenotype> = vec![];
/// let sample_ids = vec!["sample1".to_string(), "sample2".to_string()];
///
/// // Simple usage with defaults
/// let count = DatasetBuilder::new(&genotypes, sample_ids.clone())
///     .output_path("my_dataset")
///     .description("My new dataset")
///     .build()?;
///
/// // Advanced usage with custom settings
/// let count = DatasetBuilder::new(&genotypes, sample_ids)
///     .output_path("advanced_dataset")
///     .description("High-performance dataset")
///     .rows_per_batch(2000)
///     .batches_per_file(20)
///     .threads(8)
///     .chromosomes(&["chr1", "chr2"])  // Filter to specific chromosomes
///     .build()?;
/// # Ok(())
/// # }
/// ```
pub struct DatasetBuilder<'a> {
    genotypes: &'a [ETXRoaringGenotype],
    sample_ids: Vec<String>,
    output_path: Option<String>,
    description: Option<String>,
    rows_per_batch: Option<usize>,
    batches_per_file: Option<usize>,
    num_threads: Option<usize>,
    chromosome_filter: Option<Vec<String>>,
    coding: crate::parquet_utils::DatasetCodingMetadata,
}

impl<'a> DatasetBuilder<'a> {
    /// Create a new dataset builder
    pub fn new(genotypes: &'a [ETXRoaringGenotype], sample_ids: Vec<String>) -> Self {
        Self {
            genotypes,
            sample_ids,
            output_path: None,
            description: None,
            rows_per_batch: None,
            batches_per_file: None,
            num_threads: None,
            chromosome_filter: None,
            coding: crate::parquet_utils::DatasetCodingMetadata::TIER_C,
        }
    }

    /// Stamp the dataset-wide coding contract into `metadata.json` in the same
    /// write that produces the dataset, instead of a post-hoc metadata rewrite.
    /// Defaults to [`DatasetCodingMetadata::TIER_C`](crate::parquet_utils::DatasetCodingMetadata::TIER_C).
    pub fn coding(mut self, coding: crate::parquet_utils::DatasetCodingMetadata) -> Self {
        self.coding = coding;
        self
    }

    /// Set the output path for the dataset
    pub fn output_path<S: AsRef<str>>(mut self, path: S) -> Self {
        self.output_path = Some(path.as_ref().to_string());
        self
    }

    /// Set the description for the dataset
    pub fn description<S: AsRef<str>>(mut self, desc: S) -> Self {
        self.description = Some(desc.as_ref().to_string());
        self
    }

    /// Set the number of rows per batch (default: system determined)
    pub fn rows_per_batch(mut self, rows: usize) -> Self {
        self.rows_per_batch = Some(rows);
        self
    }

    /// Set the number of batches per file (default: system determined)
    pub fn batches_per_file(mut self, batches: usize) -> Self {
        self.batches_per_file = Some(batches);
        self
    }

    /// Set the number of threads for parallel processing (default: system determined)
    pub fn threads(mut self, threads: usize) -> Self {
        self.num_threads = Some(threads);
        self
    }

    /// Filter to specific chromosomes only
    pub fn chromosomes<I, S>(mut self, chroms: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.chromosome_filter = Some(chroms.into_iter().map(|s| s.as_ref().to_string()).collect());
        self
    }

    /// Build the dataset and return the number of variants written
    pub fn build(self) -> GenericResult<usize> {
        let output_path = self.output_path.ok_or("Output path is required")?;
        let description = self
            .description
            .unwrap_or_else(|| "Dataset created with DatasetBuilder".to_string());

        if let Some(chrom_filter) = self.chromosome_filter {
            ParquetGenotypeRepository::create_dataset_filtered(
                self.genotypes,
                self.sample_ids,
                &output_path,
                &description,
                Some(&chrom_filter),
                self.rows_per_batch,
                self.batches_per_file,
                self.num_threads,
                self.coding,
            )
        } else {
            ParquetGenotypeRepository::create_dataset(
                self.genotypes,
                self.sample_ids,
                &output_path,
                &description,
                self.rows_per_batch,
                self.batches_per_file,
                self.num_threads,
                self.coding,
            )
        }
    }
}

/// Builder for exporting filtered datasets from an existing repository
///
/// Provides a fluent API for filtering and exporting data from an existing
/// ParquetGenotypeRepository.
///
/// # Example
/// ```rust,no_run
/// use empiroar_genotype_io::genetic_entity_repo::{ParquetGenotypeRepository, ExportBuilder};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let repo = ParquetGenotypeRepository::new("source_dataset")?;
///
/// // Export by chromosome range
/// let count = ExportBuilder::from_repo(&repo)
///     .chromosome("chr1")
///     .position_range(1000000, 2000000)
///     .output_path("chr1_region_dataset")
///     .description("Chr1 1-2Mb region")
///     .export()?;
///
/// // Export specific variants
/// let variant_ids = vec!["chr1:12345:A:T".to_string(), "chr2:67890:G:C".to_string()];
/// let count = ExportBuilder::from_repo(&repo)
///     .variant_ids(&variant_ids)
///     .output_path("selected_variants")
///     .description("Hand-picked variants")
///     .export()?;
/// # Ok(())
/// # }
/// ```
pub struct ExportBuilder<'a> {
    repo: &'a ParquetGenotypeRepository,
    filter: Option<empiroar_identity::variant_utils::VariantFilter>,
    output_path: Option<String>,
    description: Option<String>,
}

impl<'a> ExportBuilder<'a> {
    /// Create a new export builder from a repository
    pub fn from_repo(repo: &'a ParquetGenotypeRepository) -> Self {
        Self {
            repo,
            filter: None,
            output_path: None,
            description: None,
        }
    }

    /// Filter by chromosome and position range
    pub fn chromosome_range<S: AsRef<str>>(
        mut self,
        chromosome: S,
        start_pos: u32,
        end_pos: u32,
    ) -> Self {
        self.filter = Some(
            empiroar_identity::variant_utils::VariantFilter::PositionRange {
                chromosome: chromosome.as_ref().to_string(),
                start_pos,
                end_pos,
            },
        );
        self
    }

    /// Filter by chromosome (entire chromosome)
    pub fn chromosome<S: AsRef<str>>(self, chromosome: S) -> Self {
        self.chromosome_range(chromosome, 1, u32::MAX)
    }

    /// Filter by position range on a previously set chromosome
    pub fn position_range(mut self, start_pos: u32, end_pos: u32) -> Self {
        match self.filter {
            Some(empiroar_identity::variant_utils::VariantFilter::PositionRange {
                chromosome,
                ..
            }) => {
                self.filter = Some(
                    empiroar_identity::variant_utils::VariantFilter::PositionRange {
                        chromosome,
                        start_pos,
                        end_pos,
                    },
                );
            }
            _ => {
                // If no chromosome set, this is an error that will be caught later
            }
        }
        self
    }

    /// Filter by specific variant IDs
    pub fn variant_ids<I, S>(mut self, ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let variant_list = ids.into_iter().map(|s| s.as_ref().to_string()).collect();
        self.filter = Some(empiroar_identity::variant_utils::VariantFilter::VariantIds(
            variant_list,
        ));
        self
    }

    /// Set the output path for the exported dataset
    pub fn output_path<S: AsRef<str>>(mut self, path: S) -> Self {
        self.output_path = Some(path.as_ref().to_string());
        self
    }

    /// Set the description for the exported dataset
    pub fn description<S: AsRef<str>>(mut self, desc: S) -> Self {
        self.description = Some(desc.as_ref().to_string());
        self
    }

    /// Execute the export and return the number of variants written
    pub fn export(self) -> GenericResult<usize> {
        let filter = self
            .filter
            .ok_or("Filter is required (use chromosome(), variant_ids(), etc.)")?;
        let output_path = self.output_path.ok_or("Output path is required")?;
        let description = self
            .description
            .unwrap_or_else(|| "Exported dataset".to_string());

        self.repo
            .export_filtered_dataset(&filter, &output_path, &description)
    }
}

/// Builder for querying data from a repository
///
/// Provides a fluent API for constructing complex queries with readable syntax.
///
/// # Example
/// ```rust,no_run
/// use empiroar_genotype_io::genetic_entity_repo::{ParquetGenotypeRepository, QueryBuilder};
/// use empiroar_core::genetic_utils::ETXRoaringGenotype;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let repo = ParquetGenotypeRepository::new("dataset")?;
///
/// // Query by chromosome region
/// let variants: Vec<ETXRoaringGenotype> = repo.query()
///     .chromosome("chr1")
///     .position_range(1000000, 2000000)
///     .collect_all()?;
///
/// let stream = repo.query()
///     .all_variants(1000)
///     .stream()?;
///
/// for chunk_result in stream {
///     let chunk = chunk_result?;
///     println!("Got {} variants", chunk.len());
/// }
/// # Ok(())
/// # }
/// ```
pub struct QueryBuilder<'a> {
    repo: &'a ParquetGenotypeRepository,
    query_type: Option<QueryType>,
}

enum QueryType {
    VariantId(String),
    VariantIds(Vec<String>),
    PositionRange {
        chromosome: String,
        start_pos: u64,
        end_pos: u64,
    },
    AllVariants,
}

impl<'a> QueryBuilder<'a> {
    /// Create a new query builder from a repository
    pub fn from_repo(repo: &'a ParquetGenotypeRepository) -> Self {
        Self {
            repo,
            query_type: None,
        }
    }

    /// Query a single variant by ID
    pub fn variant_id<S: AsRef<str>>(mut self, id: S) -> Self {
        self.query_type = Some(QueryType::VariantId(id.as_ref().to_string()));
        self
    }

    /// Query multiple variants by their IDs
    pub fn variant_ids<I, S>(mut self, ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let variant_list = ids.into_iter().map(|s| s.as_ref().to_string()).collect();
        self.query_type = Some(QueryType::VariantIds(variant_list));
        self
    }

    /// Query by chromosome and position range
    pub fn chromosome_range<S: AsRef<str>>(
        mut self,
        chromosome: S,
        start_pos: u64,
        end_pos: u64,
    ) -> Self {
        self.query_type = Some(QueryType::PositionRange {
            chromosome: chromosome.as_ref().to_string(),
            start_pos,
            end_pos,
        });
        self
    }

    /// Query entire chromosome
    pub fn chromosome<S: AsRef<str>>(self, chromosome: S) -> Self {
        self.chromosome_range(chromosome, 1, u64::MAX)
    }

    /// Set position range (requires chromosome to be set first)
    pub fn position_range(mut self, start_pos: u64, end_pos: u64) -> Self {
        match self.query_type {
            Some(QueryType::PositionRange { chromosome, .. }) => {
                self.query_type = Some(QueryType::PositionRange {
                    chromosome,
                    start_pos,
                    end_pos,
                });
            }
            _ => {
                // Error will be caught when executing
            }
        }
        self
    }

    /// Query all variants using repository's natural batch size
    ///
    /// Note: The chunk_size parameter is deprecated. Batch size is determined by
    /// the repository's row_groups_per_batch configuration for optimal I/O performance.
    pub fn all_variants(mut self, _chunk_size: usize) -> Self {
        self.query_type = Some(QueryType::AllVariants);
        self
    }

    /// Execute the query and return a streaming iterator
    pub fn stream(self) -> GenericResult<GeneticEntityIterator<'a>> {
        match self.query_type {
            Some(QueryType::VariantIds(ids)) => self.repo.get_by_variant_ids(&ids),
            Some(QueryType::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            }) => self
                .repo
                .stream_by_position(&chromosome, start_pos, end_pos),
            Some(QueryType::AllVariants) => {
                self.repo.stream_variants(0, None) // chunk_size is ignored now
            }
            Some(QueryType::VariantId(_)) => Err("Use get_one() for single variant queries".into()),
            None => {
                Err("Query type must be specified (use chromosome(), variant_ids(), etc.)".into())
            }
        }
    }

    /// Execute the query for a single variant (only valid for variant_id queries)
    pub fn get_one(self) -> GenericResult<Option<ETXRoaringGenotype>> {
        match self.query_type {
            Some(QueryType::VariantId(id)) => self.repo.get_by_variant_id(&id),
            _ => Err("get_one() is only valid for single variant_id queries".into()),
        }
    }

    /// Execute the query and collect all results into a vector
    ///
    /// Warning: This loads all results into memory. Use stream() for large datasets.
    pub fn collect_all(self) -> GenericResult<Vec<ETXRoaringGenotype>> {
        let mut all_variants = Vec::new();
        let iterator = self.stream()?;

        for chunk_result in iterator {
            let chunk = chunk_result?;
            all_variants.extend(chunk);
        }

        Ok(all_variants)
    }
}
