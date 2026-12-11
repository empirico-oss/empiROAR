//! P-value sources for LD clumping.
//!
//! Clumping is driven by association p-values, grouped per `(sample_set,
//! phenotype)` unit. A source discovers the units to clump up front (cheap:
//! partition listing, no row reads) and then loads each unit's `p <= clump_p2`
//! records on demand, so the resident set is one phenotype's significant hits
//! rather than the whole corpus. Two sources implement [`PValueSource`]:
//!
//! - [`ParquetPValueSource`] (primary) reads arbitrary (optionally
//!   Hive-partitioned) association Parquet through the shared
//!   [`empiroar_sumstats`] reader: the caller maps the id / p-value / chromosome
//!   / position columns by name (or composes the id from `chrom:pos:ref:alt`),
//!   grouping is taken from mapped in-file columns or the Hive path, and the
//!   `p <= clump_p2` row filter plus `chrom=` partition pruning are pushed down
//!   to the reader. This one source subsumes both the empiroar-GWAS-schema and
//!   the fully-custom-schema cases the two former bespoke readers handled.
//! - [`DelimitedTextPValueSource`] (secondary) reads a single PLINK-style
//!   whitespace/tab/comma association table with configurable id / p columns
//!   (and optional chromosome / position columns; otherwise these are parsed
//!   from the canonical `chrom:pos:ref:alt` variant id). It is a single-file,
//!   non-partitioned format, so it stays here rather than in the sumstats
//!   partition-walking reader.
//!
//! Both yield [`ClumpInput`] units already filtered to `p <= clump_p2`.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::PathBuf;

use empiroar_storage::create_storage_backend;
use empiroar_sumstats::{MappedColumns, MappedParquetSumstatSource, VariantFilter};

/// Minimal association record clumping consumes.
#[derive(Debug, Clone)]
pub struct PValueRecord {
    pub variant_id: String,
    pub chrom: String,
    pub position: u64,
    pub p_value: f64,
    /// Optional effect size (beta/OR) carried through to the clump output
    /// for the lead variant. Never used for lead selection or membership.
    pub effect_size: Option<f64>,
}

/// The identity of one clump unit, discovered before its rows are read.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ClumpUnitKey {
    pub sample_set_id: String,
    pub phenotype_id: String,
}

/// All `p <= clump_p2` association records for one `(sample_set,
/// phenotype)` unit.
#[derive(Debug, Clone)]
pub struct ClumpInput {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub records: Vec<PValueRecord>,
}

/// A source of association p-values, driven as a two-phase stream: discover the
/// units to clump, then load each unit's records on demand.
///
/// Splitting discovery from loading is what makes a genome-wide / phenome-wide
/// run possible: the engine plans (and prunes, via selectors) the unit grid from
/// a cheap partition listing, then holds only one unit's `p <= clump_p2` working
/// set in memory at a time as it fans the grid out across threads.
pub trait PValueSource: Sync {
    /// Discover the `(sample_set, phenotype)` units to clump. Cheap: a partition
    /// listing for the parquet source, a fixed single unit for the text source.
    fn discover_units(&self) -> Result<Vec<ClumpUnitKey>, Box<dyn Error>>;

    /// Load one unit's `p <= clump_p2` records. Called once per discovered unit,
    /// concurrently across units, so it must be side-effect free and `Sync`.
    fn load_unit(&self, key: &ClumpUnitKey) -> Result<ClumpInput, Box<dyn Error>>;
}

/// Column-name mapping for [`ParquetPValueSource`].
///
/// Either [`variant_id_field`](Self::variant_id_field) or both
/// [`ref_field`](Self::ref_field)/[`alt_field`](Self::alt_field) must be set:
/// the id is read directly or composed as `chrom:pos:ref:alt`.
#[derive(Debug, Clone, Default)]
pub struct ParquetColumns {
    /// Variant-id column (must match the genotype Roar `genetic_entity_id`).
    pub variant_id_field: Option<String>,
    /// Reference-allele column, used with `alt_field` to compose the id.
    pub ref_field: Option<String>,
    /// Alternate-allele column, used with `ref_field` to compose the id.
    pub alt_field: Option<String>,
    /// P-value column.
    pub p_field: String,
    /// Chromosome column.
    pub chrom_field: String,
    /// Position (base-pair) column.
    pub pos_field: String,
    /// Optional effect-size (beta/OR) column carried to the clump output.
    pub effect_size_field: Option<String>,
    /// Optional per-row phenotype grouping column. When absent, grouping falls
    /// back to the Hive path segment then the fixed default label.
    pub phenotype_field: Option<String>,
    /// Optional per-row sample-set grouping column. Same fallback chain.
    pub sample_set_field: Option<String>,
}

impl From<ParquetColumns> for MappedColumns {
    fn from(c: ParquetColumns) -> Self {
        MappedColumns {
            variant_id_field: c.variant_id_field,
            ref_field: c.ref_field,
            alt_field: c.alt_field,
            p_field: c.p_field,
            chrom_field: c.chrom_field,
            pos_field: c.pos_field,
            effect_size_field: c.effect_size_field,
            phenotype_field: c.phenotype_field,
            sample_set_field: c.sample_set_field,
        }
    }
}

/// Reads arbitrary (optionally Hive-partitioned) association Parquet through the
/// shared [`empiroar_sumstats`] reader, filtered to `p <= clump_p2`.
///
/// This is the single parquet ingestion path for clumping. It replaces the two
/// former bespoke readers (`GwasParquetPValueSource`,
/// `ParquetColumnMappedPValueSource`): the empiroar-GWAS-schema case is just the
/// mapping `variant_id_field=genetic_entity_id, p_field=p_value,
/// chrom_field=chrom, pos_field=position` with sample set, phenotype and
/// chromosome taken from the Hive path (the GWAS physical schema keeps all
/// three out of the file body).
pub struct ParquetPValueSource {
    inner: MappedParquetSumstatSource,
    p2: f64,
    /// Optional phenotype allowlist applied at discovery time.
    phenotype_filter: Option<Vec<String>>,
    /// Optional sample-set allowlist applied at discovery time.
    sample_set_filter: Option<Vec<String>>,
    /// Optional chromosome allowlist pushed into the per-unit scan.
    target_chromosomes: Option<Vec<String>>,
}

impl ParquetPValueSource {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        root: &str,
        p2: f64,
        columns: ParquetColumns,
        default_sample_set: String,
        default_phenotype: String,
        phenotype_filter: Option<Vec<String>>,
        sample_set_filter: Option<Vec<String>>,
        target_chromosomes: Option<Vec<String>>,
    ) -> Result<Self, Box<dyn Error>> {
        // Scheme-aware discovery: a remote root (`s3://`/`gs://`) lists through
        // the object store in one call; a local (or `/dbfs/`) root walks the
        // filesystem. The parquet loader inside `discover` is already
        // scheme-aware, so file reads follow the same dispatch. A remote
        // root's backend creation consumes the accepted storage policy
        // (refused by name when nothing was accepted); a local root never
        // consults the owner.
        let backend =
            create_storage_backend(root).map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
        let inner = MappedParquetSumstatSource::discover(
            root,
            backend.as_ref(),
            columns.into(),
            default_sample_set,
            default_phenotype,
            "ld-clump",
        )?;
        Ok(Self {
            inner,
            p2,
            phenotype_filter,
            sample_set_filter,
            target_chromosomes,
        })
    }

    /// Build a source over an explicit storage backend, bypassing the
    /// scheme-aware factory. Only used by tests that need to drive discovery
    /// over an in-memory object store (proving remote-style roots list through
    /// the injected backend rather than the local filesystem walker).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn with_backend(
        root: &str,
        p2: f64,
        columns: ParquetColumns,
        default_sample_set: String,
        default_phenotype: String,
        phenotype_filter: Option<Vec<String>>,
        sample_set_filter: Option<Vec<String>>,
        target_chromosomes: Option<Vec<String>>,
        backend: &dyn empiroar_storage::StorageBackend,
    ) -> Result<Self, Box<dyn Error>> {
        let inner = MappedParquetSumstatSource::discover(
            root,
            backend,
            columns.into(),
            default_sample_set,
            default_phenotype,
            "ld-clump",
        )?;
        Ok(Self {
            inner,
            p2,
            phenotype_filter,
            sample_set_filter,
            target_chromosomes,
        })
    }

    fn allows(filter: &Option<Vec<String>>, value: &str) -> bool {
        match filter {
            Some(allowed) => allowed.iter().any(|a| a == value),
            None => true,
        }
    }

    /// The `VariantFilter` for one unit: `p <= p2`, restricted to the configured
    /// chromosomes when set. The reader turns the chromosome set into `chrom=`
    /// partition pruning and the max-p into row-group skipping.
    fn unit_filter(&self) -> VariantFilter {
        let mut filter = VariantFilter::all().with_max_p_value(self.p2);
        if let Some(chroms) = &self.target_chromosomes {
            if !chroms.is_empty() {
                filter = filter.with_chromosomes(chroms.iter().cloned());
            }
        }
        filter
    }
}

impl PValueSource for ParquetPValueSource {
    fn discover_units(&self) -> Result<Vec<ClumpUnitKey>, Box<dyn Error>> {
        // Prefer path-partition discovery (no row reads). When grouping is only
        // in the file body, the paths carry no phenotype/sample-set label, so
        // fall back to a scan-driven grouping — still bounded to `p <= p2`.
        let partitions = self.inner.discover_partitions();
        let path_has_grouping = partitions
            .iter()
            .any(|p| p.phenotype_id.is_some() || p.sample_set_id.is_some());

        let mut keys: BTreeMap<ClumpUnitKey, ()> = BTreeMap::new();
        if path_has_grouping {
            for p in partitions {
                // A path that carries a chromosome but no phenotype still maps to
                // the default phenotype; the labels default the same way a scan
                // would.
                let phenotype_id = p
                    .phenotype_id
                    .unwrap_or_else(|| self.inner_default_phenotype());
                let sample_set_id = p
                    .sample_set_id
                    .unwrap_or_else(|| self.inner_default_sample_set());
                if Self::allows(&self.phenotype_filter, &phenotype_id)
                    && Self::allows(&self.sample_set_filter, &sample_set_id)
                {
                    keys.insert(
                        ClumpUnitKey {
                            sample_set_id,
                            phenotype_id,
                        },
                        (),
                    );
                }
            }
        } else {
            // In-file grouping (or none): a single scan groups the units. This is
            // the path exercised by unpartitioned custom tables; the resident set
            // is still only the `p <= p2` rows.
            for unit in self.inner.scan_units(&self.unit_filter())? {
                if Self::allows(&self.phenotype_filter, &unit.phenotype_id)
                    && Self::allows(&self.sample_set_filter, &unit.sample_set_id)
                {
                    keys.insert(
                        ClumpUnitKey {
                            sample_set_id: unit.sample_set_id,
                            phenotype_id: unit.phenotype_id,
                        },
                        (),
                    );
                }
            }
        }
        Ok(keys.into_keys().collect())
    }

    fn load_unit(&self, key: &ClumpUnitKey) -> Result<ClumpInput, Box<dyn Error>> {
        // Scan only this unit's partition: the selector skips every leaf whose
        // `phenotype`/`sample_set` Hive-path label differs, so a phenome-wide run
        // opens one phenotype's files per unit instead of re-reading the whole
        // corpus (chrom pruning + `p <= p2` row-group skipping stay on the
        // filter). A body-grouped corpus (no path labels) falls through to a full
        // scan and is filtered by label below, preserving the prior result.
        let selector = empiroar_sumstats::PartitionSelector {
            sample_set: Some(key.sample_set_id.clone()),
            phenotype: Some(key.phenotype_id.clone()),
        };
        let mut records = Vec::new();
        for unit in self
            .inner
            .scan_units_selected(&self.unit_filter(), &selector)?
        {
            if unit.sample_set_id != key.sample_set_id || unit.phenotype_id != key.phenotype_id {
                continue;
            }
            for r in unit.records {
                records.push(PValueRecord {
                    variant_id: r.variant_id.to_string(),
                    chrom: r.chrom.to_string(),
                    position: r.position as u64,
                    p_value: r.p_value,
                    effect_size: r.effect_size,
                });
            }
        }
        Ok(ClumpInput {
            sample_set_id: key.sample_set_id.clone(),
            phenotype_id: key.phenotype_id.clone(),
            records,
        })
    }
}

impl ParquetPValueSource {
    fn inner_default_phenotype(&self) -> String {
        self.inner.default_phenotype().to_string()
    }
    fn inner_default_sample_set(&self) -> String {
        self.inner.default_sample_set().to_string()
    }
}

/// Column-name configuration for [`DelimitedTextPValueSource`].
#[derive(Debug, Clone)]
pub struct TextColumns {
    /// Variant-id column (must match the genotype variant ids).
    pub id_field: String,
    /// P-value column.
    pub p_field: String,
    /// Optional chromosome column; if absent, parsed from the variant id.
    pub chrom_field: Option<String>,
    /// Optional position column; if absent, parsed from the variant id.
    pub pos_field: Option<String>,
}

impl Default for TextColumns {
    fn default() -> Self {
        Self {
            id_field: "SNP".to_string(),
            p_field: "P".to_string(),
            chrom_field: None,
            pos_field: None,
        }
    }
}

/// Reads a PLINK-style delimited association table (`.assoc`, `.glm`, …).
pub struct DelimitedTextPValueSource {
    path: PathBuf,
    p2: f64,
    sample_set_id: String,
    phenotype_id: String,
    columns: TextColumns,
}

impl DelimitedTextPValueSource {
    pub fn new(
        path: impl AsRef<std::path::Path>,
        p2: f64,
        sample_set_id: String,
        phenotype_id: String,
        columns: TextColumns,
    ) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            p2,
            sample_set_id,
            phenotype_id,
            columns,
        }
    }
}

/// Split a line on tabs, commas, or runs of whitespace (PLINK assoc files
/// are whitespace-aligned; `.glm` files are tab-separated).
fn split_fields(line: &str) -> Vec<&str> {
    line.split(|c: char| c == '\t' || c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect()
}

impl DelimitedTextPValueSource {
    /// Read the whole (small, single-file) table into records filtered to
    /// `p <= p2`.
    fn read_records(&self) -> Result<Vec<PValueRecord>, Box<dyn Error>> {
        let content = std::fs::read_to_string(&self.path).map_err(|e| {
            format!(
                "failed to read --assoc file '{}': {}",
                self.path.display(),
                e
            )
        })?;
        let mut lines = content.lines();
        let header = lines
            .next()
            .ok_or_else(|| format!("--assoc file '{}' is empty", self.path.display()))?;
        let header_fields = split_fields(header);
        let col_index = |name: &str| -> Result<usize, Box<dyn Error>> {
            header_fields
                .iter()
                .position(|h| *h == name)
                .ok_or_else(|| format!("--assoc file missing column '{name}'").into())
        };
        let id_idx = col_index(&self.columns.id_field)?;
        let p_idx = col_index(&self.columns.p_field)?;
        let chrom_idx = self
            .columns
            .chrom_field
            .as_deref()
            .map(col_index)
            .transpose()?;
        let pos_idx = self
            .columns
            .pos_field
            .as_deref()
            .map(col_index)
            .transpose()?;

        let mut records = Vec::new();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let fields = split_fields(line);
            let max_idx = id_idx
                .max(p_idx)
                .max(chrom_idx.unwrap_or(0))
                .max(pos_idx.unwrap_or(0));
            if fields.len() <= max_idx {
                continue;
            }
            let variant_id = fields[id_idx].to_string();
            let p: f64 = match fields[p_idx].parse() {
                Ok(v) => v,
                Err(_) => continue, // NA / non-numeric p-value
            };
            if !p.is_finite() || p > self.p2 {
                continue;
            }
            let chrom = match chrom_idx {
                Some(i) => empiroar_core::chromosome::canonical(fields[i])
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|| fields[i].to_string()),
                None => empiroar_core::chromosome::from_variant_id(&variant_id)
                    .map(|c| c.into_owned())
                    .ok_or_else(|| {
                        format!("cannot derive chromosome from variant id '{variant_id}'")
                    })?,
            };
            let position = match pos_idx {
                Some(i) => fields[i]
                    .parse::<u64>()
                    .map_err(|_| format!("invalid position '{}'", fields[i]))?,
                None => empiroar_core::variant_id::extract_position(&variant_id)
                    .map(u64::from)
                    .unwrap_or(0),
            };
            records.push(PValueRecord {
                variant_id,
                chrom,
                position,
                p_value: p,
                effect_size: None,
            });
        }
        Ok(records)
    }
}

impl PValueSource for DelimitedTextPValueSource {
    fn discover_units(&self) -> Result<Vec<ClumpUnitKey>, Box<dyn Error>> {
        Ok(vec![ClumpUnitKey {
            sample_set_id: self.sample_set_id.clone(),
            phenotype_id: self.phenotype_id.clone(),
        }])
    }

    fn load_unit(&self, key: &ClumpUnitKey) -> Result<ClumpInput, Box<dyn Error>> {
        Ok(ClumpInput {
            sample_set_id: key.sample_set_id.clone(),
            phenotype_id: key.phenotype_id.clone(),
            records: self.read_records()?,
        })
    }
}

#[cfg(test)]
mod tests {
    /// The `with_backend` tests drive discovery over an injected in-memory
    /// backend at a remote-shaped root, so the loader inside `discover`
    /// runs on the shared storage runtime. This helper is the in-crate
    /// tests' one composition root: it accepts a settings-shaped policy
    /// once (equal repeats are idempotent, so parallel tests share the one
    /// process-global record) and obtains the runtime lazily, the way a
    /// real entry funnel does.
    fn ensure_test_storage_runtime() -> &'static empiroar_storage::StorageRuntime {
        empiroar_storage::configure_storage_policy(
            &empiroar_storage::StorageWorkers::from_settings(&empiroar_settings::Sourced::new(
                2,
                empiroar_settings::Source::Explicit,
            )),
        )
        .expect("in-crate tests share one accepted storage policy");
        empiroar_storage::storage_runtime().expect("built lazily from the accepted policy")
    }

    use super::*;
    use std::sync::Arc as StdArc;

    use arrow::array::{Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend};
    use parquet::arrow::ArrowWriter;

    /// Encode one leaf parquet with the columns the mapped reader needs. The
    /// phenotype is carried only by the Hive path (`phenotype_field_name=...`),
    /// mirroring a Spark-partitioned association corpus, so discovery must read
    /// the label from the path rather than the file body.
    fn leaf_parquet(chrom: &str, pos: u32, p: f64) -> Vec<u8> {
        let schema = StdArc::new(Schema::new(vec![
            Field::new("genomic_entity", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("pos", DataType::UInt32, false),
            Field::new("p", DataType::Float64, false),
        ]));
        let variant_id = format!("{chrom}:{pos}:A:T");
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(StringArray::from(vec![variant_id.as_str()])),
                StdArc::new(StringArray::from(vec![chrom])),
                StdArc::new(UInt32Array::from(vec![pos])),
                StdArc::new(Float64Array::from(vec![p])),
            ],
        )
        .unwrap();
        let mut buf: Vec<u8> = Vec::new();
        {
            let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        buf
    }

    fn columns() -> ParquetColumns {
        ParquetColumns {
            variant_id_field: Some("genomic_entity".to_string()),
            p_field: "p".to_string(),
            chrom_field: "chrom".to_string(),
            pos_field: "pos".to_string(),
            phenotype_field: Some("phenotype_field_name".to_string()),
            ..Default::default()
        }
    }

    /// A remote-style (`s3://`) root must be listed through the injected object
    /// store, and the phenotype partitions in the Hive path resolve into units
    /// without reading any row (cheap path-partition discovery). This is the
    /// regression guard for the bug where discovery hard-coded the local
    /// filesystem backend and returned nothing for `s3://` roots.
    #[test]
    fn remote_root_discovers_units_via_object_store_listing() {
        let backend = InMemoryStorageBackend::new();
        let root = "s3://bucket/cohort_gwas.parquet";
        // Two phenotype partitions, each with a single significant hit.
        backend
            .write_file(
                &format!("{root}/phenotype_field_name=C0003289/part-0.parquet"),
                leaf_parquet("chr1", 100, 1e-8),
            )
            .unwrap();
        backend
            .write_file(
                &format!("{root}/phenotype_field_name=C3537250/part-0.parquet"),
                leaf_parquet("chr2", 200, 1e-8),
            )
            .unwrap();

        ensure_test_storage_runtime();
        let source = ParquetPValueSource::with_backend(
            root,
            1e-3,
            columns(),
            "all_samples".to_string(),
            "default_pheno".to_string(),
            None,
            None,
            None,
            &backend,
        )
        .expect("discovery over the in-memory object store must succeed");

        let units = source.discover_units().expect("discover units");
        let phenotypes: Vec<String> = units.iter().map(|u| u.phenotype_id.clone()).collect();
        assert_eq!(phenotypes, vec!["C0003289", "C3537250"]);
        // Path grouping supplies the sample-set default (there is no
        // sample-set field mapped or in the path).
        assert!(units.iter().all(|u| u.sample_set_id == "all_samples"));
    }

    /// The `--phenotype` allowlist is honored at discovery time, still over the
    /// remote listing.
    #[test]
    fn remote_root_applies_phenotype_filter_at_discovery() {
        let backend = InMemoryStorageBackend::new();
        let root = "s3://bucket/cohort_gwas.parquet";
        for pheno in ["C0003289", "C3537250", "C3653720"] {
            backend
                .write_file(
                    &format!("{root}/phenotype_field_name={pheno}/part-0.parquet"),
                    leaf_parquet("chr1", 100, 1e-8),
                )
                .unwrap();
        }

        ensure_test_storage_runtime();
        let source = ParquetPValueSource::with_backend(
            root,
            1e-3,
            columns(),
            "all_samples".to_string(),
            "default_pheno".to_string(),
            Some(vec!["C0003289".to_string(), "C3537250".to_string()]),
            None,
            None,
            &backend,
        )
        .expect("discovery must succeed");

        let phenotypes: Vec<String> = source
            .discover_units()
            .expect("discover units")
            .into_iter()
            .map(|u| u.phenotype_id)
            .collect();
        assert_eq!(phenotypes, vec!["C0003289", "C3537250"]);
    }
}
