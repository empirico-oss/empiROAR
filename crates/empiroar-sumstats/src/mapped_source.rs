//! A column-mapped, streaming parquet [`SumstatSource`] over an arbitrary
//! (optionally Hive-partitioned) association table.
//!
//! # Why this exists next to [`GwasParquetSumstatSource`]
//!
//! [`GwasParquetSumstatSource`](crate::GwasParquetSumstatSource) reads *empiroar*
//! GWAS output: fixed column names, `chrom`/`phenotype_id`/`sample_set_id` in the
//! Hive path, alleles parsed from a canonical id. A great deal of external
//! summary-statistic parquet is not shaped like that — the id, p-value,
//! chromosome, position, and effect columns carry whatever names the producer
//! chose, `chrom`/`position` live in the file body, and the variant id may be
//! absent entirely (only `ref`/`alt` columns present). This source is the reader
//! for that world. The chromosome is read from the file body when present, else
//! from the leaf's `<chrom_field>=`/`chrom=` Hive path segment — the same
//! body-first fallback the grouping labels use, and what makes the physical
//! GWAS layout (chromosome only in the path) readable through one mapping.
//!
//! It deliberately reuses the *same* primitives as the GWAS source — the
//! `VariantFilter` pushdown, the row-group pruning by `position`/`p_value`
//! statistics ([`admitted_row_groups_by_leaf`]), and the column
//! coercion/downcast helpers — so there is exactly one implementation of "prune
//! then decode" in the crate, not two. What differs is only *which* columns are
//! projected and how the variant id is formed.
//!
//! # Two read shapes
//!
//! - [`SumstatSource::scan`] returns flat [`VariantPValue`] rows (carrying the
//!   optional mapped effect), pruned by the `VariantFilter`. This is the seam MR
//!   and any single-group consumer read through.
//! - [`MappedParquetSumstatSource::scan_units`] groups the same rows into
//!   `(sample_set_id, phenotype_id)` units, taking each label from a mapped
//!   in-file column when present, else the matching Hive path segment, else a
//!   fixed default. Each row's chromosome follows the same chain: mapped
//!   in-file column when present, else the `<chrom_field>=`/`chrom=` path
//!   segment. This is what LD clumping drives per partition.
//!
//! `load` is unsupported: this source has no allele/standard-error contract to
//! offer, and its only consumers want p-values. Calling it is a programming
//! error, reported as such rather than silently returning empty.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, StringArray};
use log::debug;
use parquet::arrow::ProjectionMask;

use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_storage::StorageBackend;

use crate::error::SumstatError;
use crate::parquet_source::{
    admitted_row_groups_by_leaf, downcast_f64, downcast_u32, downcast_utf8, f64_column,
    open_loader, u32_column, utf8_column,
};
use crate::row::VariantPValue;
use crate::source::{SumstatSource, VariantFilter};

/// How the mapped source finds each field it needs in the input parquet.
///
/// The variant id is either read from [`variant_id_field`](Self::variant_id_field)
/// or composed as `chrom:pos:ref:alt` from
/// [`ref_field`](Self::ref_field)/[`alt_field`](Self::alt_field); exactly one of
/// those two must be configured, which [`Self::validate`] enforces before any
/// file is opened.
#[derive(Debug, Clone, Default)]
pub struct MappedColumns {
    /// Column holding a pre-formed variant id (must match the genotype panel's
    /// ids). Mutually exclusive with `ref_field`/`alt_field`.
    pub variant_id_field: Option<String>,
    /// Reference-allele column, used with `alt_field` to compose the id.
    pub ref_field: Option<String>,
    /// Alternate-allele column, used with `ref_field` to compose the id.
    pub alt_field: Option<String>,
    /// P-value column (required).
    pub p_field: String,
    /// Chromosome column (required in the file body unless the leaf's Hive
    /// path carries a `<chrom_field>=` or `chrom=` segment; body wins when
    /// both exist). Note the path value also drives partition pruning, so a
    /// body column that disagrees with the path can prune differently than
    /// it reads.
    pub chrom_field: String,
    /// Position (base-pair) column (required).
    pub pos_field: String,
    /// Optional effect-size (beta/OR) column, carried to
    /// [`VariantPValue::effect_size`].
    pub effect_size_field: Option<String>,
    /// Optional per-row phenotype grouping column. When absent, grouping falls
    /// back to the Hive path segment then the fixed default label.
    pub phenotype_field: Option<String>,
    /// Optional per-row sample-set grouping column. Same fallback chain.
    pub sample_set_field: Option<String>,
}

impl MappedColumns {
    /// Reject a mapping that names neither an id column nor a `ref`/`alt` pair,
    /// or names both — before any file is opened.
    pub fn validate(&self) -> Result<(), SumstatError> {
        let has_id = self
            .variant_id_field
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let has_ref = self.ref_field.as_deref().is_some_and(|s| !s.is_empty());
        let has_alt = self.alt_field.as_deref().is_some_and(|s| !s.is_empty());
        match (has_id, has_ref || has_alt) {
            (true, true) => Err(SumstatError::Io(
                "map either a variant-id column or a ref/alt pair to compose the id, not both"
                    .to_string(),
            )),
            (false, false) => Err(SumstatError::Io(
                "map a variant-id column, or both a ref and an alt column to compose the id"
                    .to_string(),
            )),
            (false, true) if !(has_ref && has_alt) => Err(SumstatError::Io(
                "composing a variant id needs both a ref column and an alt column".to_string(),
            )),
            _ => Ok(()),
        }
    }

    fn composes_id(&self) -> bool {
        self.variant_id_field.as_deref().is_none_or(str::is_empty)
    }
}

/// One `(sample_set_id, phenotype_id)` group's scanned rows.
#[derive(Debug, Clone)]
pub struct MappedUnit {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub records: Vec<VariantPValue>,
}

/// A leaf parquet file discovered under the root, with any partition values its
/// Hive path encodes resolved once so per-partition planning and pruning need no
/// second listing.
#[derive(Debug, Clone)]
struct LeafFile {
    /// Path relative to the root, the shape [`ParquetFileLoader::open_builder`]
    /// consumes.
    relative_path: String,
    /// The chromosome from a `chrom=<value>` (or the mapped `chrom_field=`) path
    /// segment, canonicalized. `None` when the chromosome is only in the file
    /// body. When the body lacks the mapped chromosome column, this value is
    /// also every row's chromosome (body wins when both exist).
    path_chrom: Option<String>,
    /// The phenotype from the mapped phenotype field's path segment, if any.
    path_phenotype: Option<String>,
    /// The sample set from the mapped sample-set field's path segment, if any.
    path_sample_set: Option<String>,
}

/// One partition of the association corpus, as derivable from the Hive path.
///
/// Labels are `None` when the corresponding grouping is not encoded in the path
/// (either unmapped, or an in-file column); a caller planning units treats a
/// `None` as "resolved per row at scan time".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionKey {
    pub sample_set_id: Option<String>,
    pub phenotype_id: Option<String>,
    pub chrom: Option<String>,
}

/// Selects a single `(sample_set, phenotype)` partition by its Hive-path label,
/// so a per-unit scan opens only that partition's files instead of the whole
/// corpus.
///
/// A `None` field imposes no constraint on that dimension. A `Some(value)`
/// field skips any leaf whose corresponding path label is `Some` and unequal;
/// a leaf whose label is `None` (the grouping is in the file body, not the
/// path) is never skipped here — it must be read to resolve the label, matching
/// the pre-existing behavior for body-grouped corpora. Chromosome pruning stays
/// on the [`VariantFilter`] (`chrom=` path skip plus row-group statistics), so
/// this selector carries only the two dimensions the filter does not.
#[derive(Debug, Clone, Default)]
pub struct PartitionSelector {
    /// When set, keep only leaves whose `sample_set` path label matches (or is
    /// absent).
    pub sample_set: Option<String>,
    /// When set, keep only leaves whose `phenotype` path label matches (or is
    /// absent).
    pub phenotype: Option<String>,
}

impl PartitionSelector {
    /// A leaf is admitted when each constrained dimension either matches the
    /// leaf's path label or the leaf carries no such label (body-grouped, so it
    /// cannot be pruned without reading).
    fn admits(&self, file: &LeafFile) -> bool {
        Self::dim_admits(self.sample_set.as_deref(), file.path_sample_set.as_deref())
            && Self::dim_admits(self.phenotype.as_deref(), file.path_phenotype.as_deref())
    }

    fn dim_admits(wanted: Option<&str>, label: Option<&str>) -> bool {
        match (wanted, label) {
            (Some(wanted), Some(label)) => wanted == label,
            // No constraint, or a body-grouped leaf with no path label: cannot
            // prune here.
            _ => true,
        }
    }
}

/// Reads an arbitrary partitioned association parquet with user-mapped columns.
pub struct MappedParquetSumstatSource {
    trait_id: Arc<str>,
    loader: ParquetFileLoader,
    files: Vec<LeafFile>,
    columns: MappedColumns,
    /// Fixed sample-set label when neither a column nor a path segment supplies
    /// one.
    default_sample_set: String,
    /// Fixed phenotype label when neither a column nor a path segment supplies
    /// one.
    default_phenotype: String,
}

/// Where one batch's chromosome values come from: the per-row body column, or
/// the single Hive-path value discovery resolved for the leaf (used for every
/// row when the body lacks the mapped column). Private to
/// [`MappedParquetSumstatSource::read_file`], which is the only consumer.
enum BatchChrom {
    Body(StringArray),
    Path(Arc<str>),
}

impl std::fmt::Debug for MappedParquetSumstatSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedParquetSumstatSource")
            .field("trait_id", &self.trait_id)
            .field("n_files", &self.files.len())
            .field("columns", &self.columns)
            .finish()
    }
}

impl MappedParquetSumstatSource {
    /// Discover the parquet files under `root` and build the source.
    ///
    /// `trait_id` is only the [`SumstatSource::trait_id`] label; grouping into
    /// units is resolved per row/partition by [`Self::scan_units`].
    pub fn discover(
        root: &str,
        storage: &dyn StorageBackend,
        columns: MappedColumns,
        default_sample_set: String,
        default_phenotype: String,
        trait_id: &str,
    ) -> Result<Self, SumstatError> {
        columns.validate()?;
        let files = discover_parquet_files(root, storage, &columns)?;
        if files.is_empty() {
            return Err(SumstatError::NoPartitionsFound {
                root: root.to_string(),
            });
        }
        Ok(Self {
            trait_id: Arc::from(trait_id),
            loader: open_loader(root)?,
            files,
            columns,
            default_sample_set,
            default_phenotype,
        })
    }

    /// The default sample-set label used when neither a column nor a path
    /// segment supplies one.
    pub fn default_sample_set(&self) -> &str {
        &self.default_sample_set
    }

    /// The default phenotype label used when neither a column nor a path segment
    /// supplies one.
    pub fn default_phenotype(&self) -> &str {
        &self.default_phenotype
    }

    /// The distinct partitions derivable from the discovered Hive paths, for
    /// cheap up-front planning and discovery-time selection. A label is `None`
    /// when the corresponding grouping is only in the file body.
    ///
    /// Costs no file reads: it is a projection of the one listing done at
    /// construction.
    pub fn discover_partitions(&self) -> Vec<PartitionKey> {
        let mut seen: BTreeMap<(Option<String>, Option<String>, Option<String>), ()> =
            BTreeMap::new();
        for file in &self.files {
            seen.insert(
                (
                    file.path_sample_set.clone(),
                    file.path_phenotype.clone(),
                    file.path_chrom.clone(),
                ),
                (),
            );
        }
        seen.into_keys()
            .map(|(sample_set_id, phenotype_id, chrom)| PartitionKey {
                sample_set_id,
                phenotype_id,
                chrom,
            })
            .collect()
    }

    /// Scan every admitted row, grouped into `(sample_set_id, phenotype_id)`
    /// units. Each label is taken from the mapped in-file column when present,
    /// else the matching `<field>=<value>` Hive path segment, else the fixed
    /// default; each row's chromosome likewise comes from the mapped in-file
    /// column when present, else the leaf's `<chrom_field>=`/`chrom=` path
    /// segment. Records carry the mapped effect size when configured.
    ///
    /// Files whose Hive path encodes a chromosome the filter excludes are never
    /// opened — the partition-pruning half of the `VariantFilter` pushdown.
    pub fn scan_units(&self, filter: &VariantFilter) -> Result<Vec<MappedUnit>, SumstatError> {
        self.scan_units_selected(filter, &PartitionSelector::default())
    }

    /// Like [`Self::scan_units`], but additionally skips any leaf whose
    /// `sample_set`/`phenotype` Hive-path label the `selector` excludes.
    ///
    /// This is the per-unit read path: loading one `(sample_set, phenotype)`
    /// unit opens only that partition's files rather than the whole corpus,
    /// turning a phenome-wide run from O(units x files) into O(files). A leaf
    /// whose selected dimension is only in the file body (no path label) is
    /// still read, then filtered by label after grouping, so body-grouped
    /// corpora keep their exact prior result.
    pub fn scan_units_selected(
        &self,
        filter: &VariantFilter,
        selector: &PartitionSelector,
    ) -> Result<Vec<MappedUnit>, SumstatError> {
        // BTreeMap keeps the units in a stable order across runs.
        let mut units: BTreeMap<(String, String), Vec<VariantPValue>> = BTreeMap::new();
        for file in &self.files {
            // Path-partition prune: a `chrom=` segment the filter excludes means
            // no row in the file can be admitted, so skip the open entirely.
            if let Some(chrom) = &file.path_chrom {
                if !filter.admits_chromosome(chrom) {
                    continue;
                }
            }
            // Phenotype / sample-set path prune: skip a leaf whose path label the
            // selector excludes. Leaves grouped only in the file body fall
            // through (their label is unknown until read).
            if !selector.admits(file) {
                continue;
            }
            self.read_file(file, filter, &mut units)?;
        }
        Ok(units
            .into_iter()
            .map(|((sample_set_id, phenotype_id), records)| MappedUnit {
                sample_set_id,
                phenotype_id,
                records,
            })
            .collect())
    }

    fn read_file(
        &self,
        file: &LeafFile,
        filter: &VariantFilter,
        units: &mut BTreeMap<(String, String), Vec<VariantPValue>>,
    ) -> Result<(), SumstatError> {
        let relative_path = &file.relative_path;
        let builder = self
            .loader
            .open_builder(relative_path)
            .map_err(|e| SumstatError::Parquet(format!("{relative_path}: {e}")))?;
        let schema = builder.schema().clone();
        let cols = &self.columns;

        // Grouping / effect / chromosome columns are read from the file body
        // only when present there; grouping and chromosome otherwise fall back
        // to the Hive path.
        let effect_in_file = cols
            .effect_size_field
            .as_deref()
            .filter(|c| schema.index_of(c).is_ok());
        let phenotype_in_file = cols
            .phenotype_field
            .as_deref()
            .filter(|c| schema.index_of(c).is_ok());
        let sample_set_in_file = cols
            .sample_set_field
            .as_deref()
            .filter(|c| schema.index_of(c).is_ok());

        // Chromosome follows the same chain: body column when present, else the
        // Hive path value resolved (and canonicalized) at discovery. This is
        // what makes the physical GWAS layout — `chrom` only as a `chrom=` path
        // segment — readable without a second ingestion path.
        let path_chrom: Option<Arc<str>> = match schema.index_of(&cols.chrom_field) {
            Ok(_) => None,
            Err(_) => file.path_chrom.as_deref().map(Arc::from),
        };

        // The set of file columns this read needs, resolved by name. Required
        // columns are reported all-at-once when missing (matching the GWAS
        // reader's contract). A path-sourced chromosome needs no body column;
        // when neither source exists it stays in the list so the error names
        // it.
        let mut needed_names: Vec<String> = vec![cols.p_field.clone()];
        if path_chrom.is_none() {
            needed_names.push(cols.chrom_field.clone());
        }
        needed_names.push(cols.pos_field.clone());
        if cols.composes_id() {
            needed_names.push(cols.ref_field.clone().unwrap_or_default());
            needed_names.push(cols.alt_field.clone().unwrap_or_default());
        } else {
            needed_names.push(cols.variant_id_field.clone().unwrap_or_default());
        }
        for c in [effect_in_file, phenotype_in_file, sample_set_in_file]
            .into_iter()
            .flatten()
        {
            needed_names.push(c.to_string());
        }

        let indices = crate::columns::resolve_columns(
            relative_path,
            needed_names.iter().map(String::as_str),
            |name| schema.index_of(name).ok(),
        )?;

        // Row-group pruning by the position and p-value file-leaf indices.
        let position_leaf = schema.index_of(&cols.pos_field).ok();
        let p_value_leaf = schema.index_of(&cols.p_field).ok();
        let keep = admitted_row_groups_by_leaf(
            builder.metadata().row_groups(),
            position_leaf,
            p_value_leaf,
            filter,
        );
        if keep.is_empty() {
            return Ok(());
        }

        let mask = ProjectionMask::leaves(builder.parquet_schema(), indices);
        let reader = builder
            .with_projection(mask)
            .with_row_groups(keep)
            .build()
            .map_err(|e| SumstatError::Parquet(format!("{relative_path}: {e}")))?;

        // Grouping labels sourced from the Hive path (resolved once at
        // discovery) when the column is not in the file body.
        let path_phenotype = match phenotype_in_file {
            None => file.path_phenotype.clone(),
            Some(_) => None,
        };
        let path_sample_set = match sample_set_in_file {
            None => file.path_sample_set.clone(),
            Some(_) => None,
        };

        for batch in reader {
            let batch =
                batch.map_err(|e| SumstatError::Parquet(format!("{relative_path}: {e}")))?;

            // Chromosome is either the per-row body column or, for a leaf
            // whose body lacks it, the one path value shared by every row.
            let batch_chrom = match &path_chrom {
                Some(c) => BatchChrom::Path(Arc::clone(c)),
                None => {
                    let arr = utf8_column(&batch, &cols.chrom_field)?;
                    BatchChrom::Body(downcast_utf8(&arr, &cols.chrom_field)?.clone())
                }
            };
            let positions = u32_column(&batch, &cols.pos_field)?;
            let positions = downcast_u32(&positions, &cols.pos_field)?;
            let p_values = f64_column(&batch, &cols.p_field)?;
            let p_values = downcast_f64(&p_values, &cols.p_field)?;

            let ids = if cols.composes_id() {
                None
            } else {
                let field = cols.variant_id_field.as_deref().unwrap();
                Some(utf8_column(&batch, field)?)
            };
            let ids = ids
                .as_ref()
                .map(|arr| downcast_utf8(arr, cols.variant_id_field.as_deref().unwrap()))
                .transpose()?;
            let (refs, alts) = if cols.composes_id() {
                let ref_field = cols.ref_field.as_deref().unwrap();
                let alt_field = cols.alt_field.as_deref().unwrap();
                (
                    Some(utf8_column(&batch, ref_field)?),
                    Some(utf8_column(&batch, alt_field)?),
                )
            } else {
                (None, None)
            };
            let refs = refs
                .as_ref()
                .map(|arr| downcast_utf8(arr, cols.ref_field.as_deref().unwrap()))
                .transpose()?;
            let alts = alts
                .as_ref()
                .map(|arr| downcast_utf8(arr, cols.alt_field.as_deref().unwrap()))
                .transpose()?;

            let effects = match effect_in_file {
                Some(c) => {
                    let arr = f64_column(&batch, c)?;
                    Some(downcast_f64(&arr, c)?.clone())
                }
                None => None,
            };
            let phenotypes = match phenotype_in_file {
                Some(c) => {
                    let arr = utf8_column(&batch, c)?;
                    Some(downcast_utf8(&arr, c)?.clone())
                }
                None => None,
            };
            let sample_sets = match sample_set_in_file {
                Some(c) => {
                    let arr = utf8_column(&batch, c)?;
                    Some(downcast_utf8(&arr, c)?.clone())
                }
                None => None,
            };

            for row in 0..batch.num_rows() {
                if positions.is_null(row) || p_values.is_null(row) {
                    continue;
                }
                let p_value = p_values.value(row);
                let position = positions.value(row);

                // Canonicalize the chromosome so windows line up with the panel
                // regardless of `1` vs `chr1`; a path-sourced value is already
                // canonical (discovery canonicalized it once), so it is cloned
                // per row without re-canonicalization.
                let chrom: Arc<str> = match &batch_chrom {
                    BatchChrom::Body(arr) => {
                        if arr.is_null(row) {
                            continue;
                        }
                        let raw = arr.value(row);
                        empiroar_core::chromosome::canonical(raw)
                            .map(|c| Arc::from(c.as_ref()))
                            .unwrap_or_else(|| Arc::from(raw))
                    }
                    BatchChrom::Path(c) => Arc::clone(c),
                };

                let variant_id: Arc<str> = match &ids {
                    Some(id_arr) => {
                        if id_arr.is_null(row) {
                            continue;
                        }
                        Arc::from(id_arr.value(row))
                    }
                    None => {
                        let refs = refs.as_ref().unwrap();
                        let alts = alts.as_ref().unwrap();
                        if refs.is_null(row) || alts.is_null(row) {
                            continue;
                        }
                        Arc::from(
                            format!("{chrom}:{position}:{}:{}", refs.value(row), alts.value(row))
                                .as_str(),
                        )
                    }
                };

                // The filter is asked (chromosome / position / max-p / id set).
                if !filter.admits(&variant_id, &chrom, position, p_value) {
                    continue;
                }

                let phenotype_id: String = match &phenotypes {
                    Some(vals) => vals.value(row).to_string(),
                    None => path_phenotype
                        .clone()
                        .unwrap_or_else(|| self.default_phenotype.clone()),
                };
                let sample_set_id: String = match &sample_sets {
                    Some(vals) => vals.value(row).to_string(),
                    None => path_sample_set
                        .clone()
                        .unwrap_or_else(|| self.default_sample_set.clone()),
                };

                let effect_size = effects.as_ref().and_then(|arr| {
                    if arr.is_null(row) {
                        None
                    } else {
                        Some(arr.value(row))
                    }
                });

                units
                    .entry((sample_set_id, phenotype_id))
                    .or_default()
                    .push(VariantPValue {
                        variant_id,
                        chrom,
                        position,
                        p_value,
                        effect_size,
                    });
            }
        }
        Ok(())
    }
}

impl SumstatSource for MappedParquetSumstatSource {
    fn trait_id(&self) -> &str {
        &self.trait_id
    }

    fn load(&self, _filter: &VariantFilter) -> Result<Vec<crate::row::SumstatRow>, SumstatError> {
        Err(SumstatError::Io(
            "MappedParquetSumstatSource offers no canonical-row (allele/standard-error) contract; \
             use scan / scan_units for p-values"
                .to_string(),
        ))
    }

    fn scan(&self, filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError> {
        let units = self.scan_units(filter)?;
        let total: usize = units.iter().map(|u| u.records.len()).sum();
        let mut out = Vec::with_capacity(total);
        for unit in units {
            out.extend(unit.records);
        }
        debug!("{}: scanned {} rows", self.trait_id, out.len());
        Ok(out)
    }
}

/// Resolve a `<field>=<value>` Hive path segment, or `None` when absent.
fn path_partition_value(path: &Path, field: &str) -> Option<String> {
    let prefix = format!("{field}=");
    for comp in path.components() {
        let token = comp.as_os_str().to_str()?;
        if let Some(value) = token.strip_prefix(&prefix) {
            return Some(value.to_string());
        }
    }
    None
}

/// Recursively collect `*.parquet` files under `root`, skipping sidecar
/// (`metadata`, `logs`, dot-prefixed) directories, resolving each file's path
/// partition values once.
///
/// Path chromosome is read from a `<chrom_field>=` segment first, else the
/// conventional `chrom=` segment; phenotype / sample-set from the mapped field
/// name's `<field>=` segment. Chromosomes are canonicalized so a `chrom=1` path
/// prunes against a `chr1` filter, and the resolved value becomes each row's
/// chromosome when the file body lacks the mapped column (see
/// [`MappedParquetSumstatSource::read_file`]).
fn discover_parquet_files(
    root: &str,
    storage: &dyn StorageBackend,
    columns: &MappedColumns,
) -> Result<Vec<LeafFile>, SumstatError> {
    let objects = storage
        .list_all_objects_with_prefix(root)
        .map_err(|e| SumstatError::Io(format!("failed to list objects under '{root}': {e}")))?;

    let mut files: Vec<LeafFile> = objects
        .into_iter()
        .filter(|rel| rel.ends_with(".parquet"))
        .filter(|rel| {
            // Skip sidecar directories by path segment rather than a denylist of
            // exact names.
            !rel.split('/').any(|segment| {
                segment == "metadata" || segment == "logs" || segment.starts_with('.')
            })
        })
        .map(|relative_path| {
            let path = Path::new(&relative_path);
            let raw_chrom = path_partition_value(path, &columns.chrom_field)
                .or_else(|| path_partition_value(path, "chrom"));
            let path_chrom = raw_chrom.map(|c| {
                empiroar_core::chromosome::canonical(&c)
                    .map(|c| c.into_owned())
                    .unwrap_or(c)
            });
            let path_phenotype = columns
                .phenotype_field
                .as_deref()
                .and_then(|f| path_partition_value(path, f));
            let path_sample_set = columns
                .sample_set_field
                .as_deref()
                .and_then(|f| path_partition_value(path, f));
            LeafFile {
                relative_path,
                path_chrom,
                path_phenotype,
                path_sample_set,
            }
        })
        .collect();
    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc as StdArc;

    use arrow::array::{Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use empiroar_storage::LocalStorageBackend;
    use parquet::arrow::ArrowWriter;
    use tempfile::TempDir;

    struct Row {
        id: Option<&'static str>,
        ref_allele: &'static str,
        alt_allele: &'static str,
        chrom: &'static str,
        pos: u32,
        p: f64,
        beta: Option<f64>,
        phenotype: Option<&'static str>,
        sample_set: Option<&'static str>,
    }

    #[allow(clippy::too_many_arguments)]
    fn write_parquet(
        path: &std::path::Path,
        rows: &[Row],
        with_chrom: bool,
        with_id: bool,
        with_refalt: bool,
        with_beta: bool,
        with_group: bool,
    ) {
        // `with_chrom` omits the `contig` body column so a leaf can rely on
        // the Hive path for its chromosome, as the current GWAS writer's
        // physical layout does; `Row::chrom` is ignored for such leaves.
        let mut fields = Vec::new();
        if with_chrom {
            fields.push(Field::new("contig", DataType::Utf8, false));
        }
        fields.push(Field::new("bp", DataType::UInt32, false));
        fields.push(Field::new("pval", DataType::Float64, false));
        if with_id {
            fields.push(Field::new("rsid", DataType::Utf8, false));
        }
        if with_refalt {
            fields.push(Field::new("ref", DataType::Utf8, false));
            fields.push(Field::new("alt", DataType::Utf8, false));
        }
        if with_beta {
            fields.push(Field::new("effect", DataType::Float64, true));
        }
        if with_group {
            fields.push(Field::new("trait", DataType::Utf8, false));
            fields.push(Field::new("cohort", DataType::Utf8, false));
        }
        let schema = StdArc::new(Schema::new(fields));

        let mut columns: Vec<arrow::array::ArrayRef> = Vec::new();
        if with_chrom {
            columns.push(StdArc::new(StringArray::from(
                rows.iter().map(|r| r.chrom).collect::<Vec<_>>(),
            )));
        }
        columns.push(StdArc::new(UInt32Array::from(
            rows.iter().map(|r| r.pos).collect::<Vec<_>>(),
        )));
        columns.push(StdArc::new(Float64Array::from(
            rows.iter().map(|r| r.p).collect::<Vec<_>>(),
        )));
        if with_id {
            columns.push(StdArc::new(StringArray::from(
                rows.iter().map(|r| r.id.unwrap()).collect::<Vec<_>>(),
            )));
        }
        if with_refalt {
            columns.push(StdArc::new(StringArray::from(
                rows.iter().map(|r| r.ref_allele).collect::<Vec<_>>(),
            )));
            columns.push(StdArc::new(StringArray::from(
                rows.iter().map(|r| r.alt_allele).collect::<Vec<_>>(),
            )));
        }
        if with_beta {
            columns.push(StdArc::new(Float64Array::from(
                rows.iter().map(|r| r.beta).collect::<Vec<_>>(),
            )));
        }
        if with_group {
            columns.push(StdArc::new(StringArray::from(
                rows.iter()
                    .map(|r| r.phenotype.unwrap())
                    .collect::<Vec<_>>(),
            )));
            columns.push(StdArc::new(StringArray::from(
                rows.iter()
                    .map(|r| r.sample_set.unwrap())
                    .collect::<Vec<_>>(),
            )));
        }

        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    fn base_columns() -> MappedColumns {
        MappedColumns {
            variant_id_field: Some("rsid".to_string()),
            p_field: "pval".to_string(),
            chrom_field: "contig".to_string(),
            pos_field: "bp".to_string(),
            ..MappedColumns::default()
        }
    }

    fn row(id: &'static str, chrom: &'static str, pos: u32, p: f64) -> Row {
        Row {
            id: Some(id),
            ref_allele: "A",
            alt_allele: "T",
            chrom,
            pos,
            p,
            beta: None,
            phenotype: None,
            sample_set: None,
        }
    }

    #[test]
    fn validate_rejects_ambiguous_and_incomplete_mappings() {
        // Neither id nor ref/alt.
        let mut c = MappedColumns {
            p_field: "p".into(),
            chrom_field: "c".into(),
            pos_field: "b".into(),
            ..MappedColumns::default()
        };
        assert!(c.validate().is_err());
        // Both id and ref/alt.
        c.variant_id_field = Some("id".into());
        c.ref_field = Some("ref".into());
        c.alt_field = Some("alt".into());
        assert!(c.validate().is_err());
        // Only ref, no alt.
        c.variant_id_field = None;
        c.alt_field = None;
        assert!(c.validate().is_err());
        // Id alone: ok.
        c.ref_field = None;
        c.variant_id_field = Some("id".into());
        assert!(c.validate().is_ok());
        // Ref+alt alone: ok.
        c.variant_id_field = None;
        c.ref_field = Some("ref".into());
        c.alt_field = Some("alt".into());
        assert!(c.validate().is_ok());
    }

    #[test]
    fn scan_filters_by_max_p_and_uses_default_labels() {
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("data.parquet"),
            &[
                row("chr1:100:A:T", "chr1", 100, 1e-6),
                row("chr1:200:A:T", "chr1", 200, 0.9), // above p2, dropped
            ],
            true,
            true,
            false,
            false,
            false,
        );
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            base_columns(),
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let filter = VariantFilter::all().with_max_p_value(1e-2);
        let units = source.scan_units(&filter).unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].sample_set_id, "EUR");
        assert_eq!(units[0].phenotype_id, "height");
        assert_eq!(units[0].records.len(), 1);
        assert_eq!(units[0].records[0].variant_id.as_ref(), "chr1:100:A:T");
        assert!(units[0].records[0].effect_size.is_none());
    }

    #[test]
    fn scan_groups_by_columns_carries_effect_and_canonicalizes_chrom() {
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("data.parquet"),
            &[
                Row {
                    id: Some("chr1:100:A:T"),
                    ref_allele: "A",
                    alt_allele: "T",
                    chrom: "1", // non-canonical
                    pos: 100,
                    p: 1e-6,
                    beta: Some(0.42),
                    phenotype: Some("height"),
                    sample_set: Some("EUR"),
                },
                Row {
                    id: Some("chr2:50:C:G"),
                    ref_allele: "C",
                    alt_allele: "G",
                    chrom: "2",
                    pos: 50,
                    p: 1e-4,
                    beta: Some(-0.15),
                    phenotype: Some("bmi"),
                    sample_set: Some("EUR"),
                },
            ],
            true,
            true,
            false,
            true,
            true,
        );
        let columns = MappedColumns {
            effect_size_field: Some("effect".into()),
            phenotype_field: Some("trait".into()),
            sample_set_field: Some("cohort".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "unused".into(),
            "unused".into(),
            "trait0",
        )
        .unwrap();
        let mut units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        units.sort_by(|a, b| a.phenotype_id.cmp(&b.phenotype_id));
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].phenotype_id, "bmi");
        assert_eq!(units[0].records[0].chrom.as_ref(), "chr2");
        assert_eq!(units[0].records[0].effect_size, Some(-0.15));
        assert_eq!(units[1].phenotype_id, "height");
        assert_eq!(units[1].records[0].chrom.as_ref(), "chr1");
        assert_eq!(units[1].records[0].effect_size, Some(0.42));
    }

    #[test]
    fn composes_id_from_chrom_pos_ref_alt() {
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("data.parquet"),
            &[Row {
                id: None,
                ref_allele: "A",
                alt_allele: "G",
                chrom: "1",
                pos: 100,
                p: 1e-6,
                beta: None,
                phenotype: None,
                sample_set: None,
            }],
            true,
            false,
            true,
            false,
            false,
        );
        let columns = MappedColumns {
            variant_id_field: None,
            ref_field: Some("ref".into()),
            alt_field: Some("alt".into()),
            p_field: "pval".into(),
            chrom_field: "contig".into(),
            pos_field: "bp".into(),
            ..MappedColumns::default()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(units.len(), 1);
        // Composed against the canonicalized chromosome (chr1).
        assert_eq!(units[0].records[0].variant_id.as_ref(), "chr1:100:A:G");
    }

    #[test]
    fn groups_by_hive_path_when_column_absent() {
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("phenotype_id=ldl/chrom=chr1/part.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let columns = MappedColumns {
            phenotype_field: Some("phenotype_id".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "default_pheno".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(units.len(), 1);
        // Phenotype came from the Hive path segment, not the default.
        assert_eq!(units[0].phenotype_id, "ldl");
    }

    #[test]
    fn chrom_falls_back_to_hive_path_when_absent_from_body() {
        let dir = TempDir::new().unwrap();
        // This call passes `with_chrom: true`, so the helper writes the body
        // chromosome as `contig`; mapping `chrom_field: "chrom"` therefore
        // describes a file whose body lacks the mapped chromosome column — the
        // physical GWAS layout.
        write_parquet(
            &dir.path().join("phenotype_id=ldl/chrom=1/part.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let columns = MappedColumns {
            chrom_field: "chrom".into(),
            phenotype_field: Some("phenotype_id".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "default_pheno".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].phenotype_id, "ldl");
        // Chromosome came from the `chrom=1` path segment, canonicalized.
        assert_eq!(units[0].records[0].chrom.as_ref(), "chr1");
        assert_eq!(units[0].records[0].variant_id.as_ref(), "chr1:100:A:T");
    }

    #[test]
    fn body_chrom_wins_over_hive_path() {
        let dir = TempDir::new().unwrap();
        // Body `contig` says chr1 while the `contig=chr2` path segment says
        // chr2: the body column must win, exactly as for the grouping columns.
        write_parquet(
            &dir.path().join("contig=chr2/part.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            base_columns(),
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].records[0].chrom.as_ref(), "chr1");
    }

    #[test]
    fn mixed_corpus_resolves_chrom_per_file_from_custom_path_or_body() {
        let dir = TempDir::new().unwrap();
        // One unit made of two leaves whose chromosome source differs per
        // file. Leaf A's body lacks the mapped `contig` column, so its rows
        // take the chromosome from the custom `<chrom_field>=` Hive segment —
        // `contig=1`, preferred over the conventional `chrom=` segment and
        // canonicalized to `chr1` (the row's `chr9` chrom is a decoy: no body
        // chromosome column is written). Leaf B's body carries `contig=chr2`,
        // which must win over its disagreeing `contig=chr1` path segment. Both
        // leaves share the default unit labels, so their rows compose one
        // mixed-corpus unit — the combination the all-one-layout fixtures
        // above cannot pin.
        write_parquet(
            &dir.path().join("contig=1/chrom=chr7/part_a.parquet"),
            &[row("chr1:111:A:T", "chr9", 111, 1e-6)],
            false,
            true,
            false,
            false,
            false,
        );
        write_parquet(
            &dir.path().join("contig=chr1/part_b.parquet"),
            &[row("chr2:222:A:T", "chr2", 222, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            base_columns(), // chrom_field: "contig", the custom mapped Hive field
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(
            units.len(),
            1,
            "both leaves share one (sample_set, phenotype) unit"
        );
        assert_eq!(units[0].records.len(), 2);
        let chrom_of = |id: &str| {
            units[0]
                .records
                .iter()
                .find(|r| r.variant_id.as_ref() == id)
                .unwrap_or_else(|| panic!("missing record {id}"))
                .chrom
                .as_ref()
        };
        // Leaf A: canonical value from its custom `contig=1` path segment
        // (not `chr7` from the conventional segment, not the decoy body value).
        assert_eq!(chrom_of("chr1:111:A:T"), "chr1");
        // Leaf B: body chromosome beats the path segment.
        assert_eq!(chrom_of("chr2:222:A:T"), "chr2");
    }

    #[test]
    fn missing_chrom_in_body_and_path_is_a_hard_error_naming_it() {
        let dir = TempDir::new().unwrap();
        // This call passes `with_chrom: true`, so the body carries a `contig`
        // column; but the mapped name is `chrom`, so the mapped chromosome
        // column is absent, and no path segment supplies it either — the
        // chromosome has no source at all, which stays a hard error naming
        // the column.
        write_parquet(
            &dir.path().join("data.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let columns = MappedColumns {
            chrom_field: "chrom".into(),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let err = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .expect_err("chrom with neither a body column nor a path segment must error");
        assert!(
            matches!(err, SumstatError::MissingColumns { ref missing, .. }
                if missing == &vec!["chrom".to_string()]),
            "{err}"
        );
    }

    #[test]
    fn composes_id_from_hive_path_chrom() {
        let dir = TempDir::new().unwrap();
        // Composed `chrom:pos:ref:alt` ids must use the path-derived,
        // canonicalized chromosome when the body lacks the mapped column.
        write_parquet(
            &dir.path().join("chrom=1/part.parquet"),
            &[Row {
                id: None,
                ref_allele: "A",
                alt_allele: "G",
                chrom: "1",
                pos: 100,
                p: 1e-6,
                beta: None,
                phenotype: None,
                sample_set: None,
            }],
            true,
            false,
            true,
            false,
            false,
        );
        let columns = MappedColumns {
            variant_id_field: None,
            ref_field: Some("ref".into()),
            alt_field: Some("alt".into()),
            p_field: "pval".into(),
            chrom_field: "chrom".into(),
            pos_field: "bp".into(),
            ..MappedColumns::default()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let units = source
            .scan_units(&VariantFilter::all().with_max_p_value(1e-2))
            .unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].records[0].variant_id.as_ref(), "chr1:100:A:G");
    }

    #[test]
    fn selected_scan_opens_only_the_requested_phenotype_partition() {
        let dir = TempDir::new().unwrap();
        // Target partition holds a valid parquet.
        write_parquet(
            &dir.path()
                .join("phenotype_field_name=C0003289/part.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        // Other partitions hold bytes that are NOT valid parquet. If the scoped
        // scan ever opens them, `read_file` errors; a clean result proves those
        // leaves were skipped by the path-partition selector without a read.
        for pheno in ["C3537250", "C3653720"] {
            let leaf = dir
                .path()
                .join(format!("phenotype_field_name={pheno}/part.parquet"));
            std::fs::create_dir_all(leaf.parent().unwrap()).unwrap();
            std::fs::write(&leaf, b"not a parquet file").unwrap();
        }
        let columns = MappedColumns {
            phenotype_field: Some("phenotype_field_name".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "all_samples".into(),
            "default_pheno".into(),
            "trait0",
        )
        .unwrap();

        let selector = PartitionSelector {
            phenotype: Some("C0003289".into()),
            ..PartitionSelector::default()
        };
        let units = source
            .scan_units_selected(&VariantFilter::all().with_max_p_value(1e-2), &selector)
            .expect("scoped scan must not open the poisoned sibling partitions");
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].phenotype_id, "C0003289");
        assert_eq!(units[0].records[0].variant_id.as_ref(), "chr1:100:A:T");
    }

    /// Two run-named leaves from different run IDs inside one selected
    /// partition in this multi-leaf fixture must union into that
    /// one partition's unit, while run-named leaves of sibling partitions are
    /// never opened.
    ///
    /// This is the multi-leaf sibling of
    /// [`selected_scan_opens_only_the_requested_phenotype_partition`]: that
    /// test pins that a *single*-leaf partition is selected by path, while this
    /// one pins that selection is by partition, not by leaf — a reader keyed on
    /// the filename (for per-run reads, say) would return only the newest
    /// run's rows here and silently lose the earlier runs' rows.
    #[test]
    fn run_named_leaves_in_one_selected_partition_are_unioned() {
        let dir = TempDir::new().unwrap();
        // The selected fixture partition carries two run-named leaves.
        write_parquet(
            &dir.path()
                .join("phenotype_id=qt/chrom=chr1/run-a-part-001.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        write_parquet(
            &dir.path()
                .join("phenotype_id=qt/chrom=chr1/run-b-part-001.parquet"),
            &[
                row("chr1:200:C:G", "chr1", 200, 1e-6),
                row("chr1:300:G:A", "chr1", 300, 1e-6),
            ],
            true,
            true,
            false,
            false,
            false,
        );
        // A sibling partition's run-named leaf holds bytes that are NOT valid
        // parquet: if the selected scan ever opens it, `read_file` errors, so
        // a clean result proves the sibling was skipped by its path label
        // rather than read and filtered.
        let stranger = dir
            .path()
            .join("phenotype_id=ldl/chrom=chr1/run-c-part-001.parquet");
        std::fs::create_dir_all(stranger.parent().unwrap()).unwrap();
        std::fs::write(&stranger, b"not a parquet file").unwrap();

        let columns = MappedColumns {
            phenotype_field: Some("phenotype_id".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "all_samples".into(),
            "default_pheno".into(),
            "trait0",
        )
        .unwrap();

        // Two run-named leaves, still one partition: partition discovery must
        // not count a partition per leaf.
        let partitions = source.discover_partitions();
        assert_eq!(
            partitions.len(),
            2,
            "one key per (phenotype, chrom) partition, not per run-named leaf"
        );
        assert!(partitions.contains(&PartitionKey {
            sample_set_id: None,
            phenotype_id: Some("qt".into()),
            chrom: Some("chr1".into()),
        }));

        let selector = PartitionSelector {
            phenotype: Some("qt".into()),
            ..PartitionSelector::default()
        };
        let units = source
            .scan_units_selected(&VariantFilter::all().with_max_p_value(1e-2), &selector)
            .expect("the selected partition's run-named leaves must union");
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].phenotype_id, "qt");
        assert!(!units[0].records.is_empty());
        assert_eq!(
            units[0].records.len(),
            3,
            "the union row count is the sum of the two runs' rows"
        );
        let mut ids: Vec<&str> = units[0]
            .records
            .iter()
            .map(|r| r.variant_id.as_ref())
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec!["chr1:100:A:T", "chr1:200:C:G", "chr1:300:G:A"]);
    }

    #[test]
    fn selector_falls_through_for_body_grouped_corpus() {
        // Phenotype is an in-file column (no Hive path label), so the selector
        // cannot prune by path and must read the file, then labels resolve from
        // the body. A body-grouped corpus keeps its prior result.
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("data.parquet"),
            &[
                Row {
                    id: Some("chr1:100:A:T"),
                    ref_allele: "A",
                    alt_allele: "T",
                    chrom: "chr1",
                    pos: 100,
                    p: 1e-6,
                    beta: None,
                    phenotype: Some("C0003289"),
                    sample_set: Some("all_samples"),
                },
                Row {
                    id: Some("chr2:50:C:G"),
                    ref_allele: "C",
                    alt_allele: "G",
                    chrom: "chr2",
                    pos: 50,
                    p: 1e-6,
                    beta: None,
                    phenotype: Some("C3537250"),
                    sample_set: Some("all_samples"),
                },
            ],
            true,
            true,
            false,
            false,
            true,
        );
        let columns = MappedColumns {
            phenotype_field: Some("trait".into()),
            sample_set_field: Some("cohort".into()),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "all_samples".into(),
            "default_pheno".into(),
            "trait0",
        )
        .unwrap();

        // Even with a phenotype selector, the body-grouped file is read; the
        // caller filters units by label afterward. Both units surface here.
        let selector = PartitionSelector {
            phenotype: Some("C0003289".into()),
            ..PartitionSelector::default()
        };
        let mut units = source
            .scan_units_selected(&VariantFilter::all().with_max_p_value(1e-2), &selector)
            .unwrap();
        units.sort_by(|a, b| a.phenotype_id.cmp(&b.phenotype_id));
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].phenotype_id, "C0003289");
        assert_eq!(units[1].phenotype_id, "C3537250");
    }

    #[test]
    fn missing_required_column_is_a_hard_error_naming_it() {
        let dir = TempDir::new().unwrap();
        write_parquet(
            &dir.path().join("data.parquet"),
            &[row("chr1:100:A:T", "chr1", 100, 1e-6)],
            true,
            true,
            false,
            false,
            false,
        );
        let columns = MappedColumns {
            p_field: "does_not_exist".into(),
            ..base_columns()
        };
        let source = MappedParquetSumstatSource::discover(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
            columns,
            "EUR".into(),
            "height".into(),
            "trait0",
        )
        .unwrap();
        let err = source
            .scan_units(&VariantFilter::all())
            .expect_err("missing column must error");
        assert!(err.to_string().contains("does_not_exist"), "{err}");
    }
}
