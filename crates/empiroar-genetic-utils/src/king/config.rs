//! Flat configuration for a KING-robust run.

use empiroar_storage::WriteMode;

use crate::king::entities::PairRestriction;

/// Domain configuration for [`crate::run_king`].
///
/// Constructed with the two required paths, then field-assigned by the caller.
#[derive(Debug, Clone)]
pub struct KingConfig {
    /// Path to the input Roar (parquet) genotype dataset.
    pub genetic_data_path: String,
    /// Output root for the KING tables.
    pub output_path: String,
    /// Worker threads; `None` => `num_cpus::get()`.
    pub num_threads: Option<usize>,
    /// Hive partition value (`sample_set_id=<id>/`); never an in-file column.
    pub sample_set_id: String,
    /// Optional explicit sample subset (intersected with the dataset's master
    /// sample list, preserving the order given here). `None` => all samples.
    pub sample_ids: Option<Vec<String>>,
    /// Optional chromosome restriction (canonical ids, e.g. `chr1`).
    pub chromosomes: Vec<String>,
    /// Optional explicit variant-id allowlist.
    pub variants: Option<Vec<String>>,
    /// Variants per streaming block.
    pub block_size: usize,
    /// Write the pairwise `king/` table.
    pub make_table: bool,
    /// Write the lower-triangle `king_matrix/` table.
    pub make_matrix: bool,
    /// If set, write `king_cutoff/` via greedy independent-set pruning of pairs
    /// with kinship greater than this value.
    pub king_cutoff: Option<f64>,
    /// If set, drop `king/` rows with kinship strictly below this value.
    pub table_filter: Option<f64>,
    /// If true, emit raw jointly-called counts; if false (default), emit
    /// proportions `count / nsnp` for the genotype-class columns.
    pub report_counts: bool,
    /// Which pairs to retain after accumulation.
    pub pair_restriction: PairRestriction,
    /// Output write mode (error-if-exists / overwrite / append).
    pub write_mode: WriteMode,
    /// Skip the hybrid sparse path and accumulate densely.
    ///
    /// Not a CLI/Python/xtask flag. Default `false` (hybrid).
    pub(crate) force_dense: bool,
    /// Cap on resident genotypes, one pair stripe, and cutoff edges, in MiB.
    /// `None` sizes from detected RAM (a quarter, at least 2048). The stripe
    /// engine refuses a finite floor when genotypes plus one row exceed it,
    /// and refuses a cutoff whose edges exceed the remainder. Ignored on the
    /// unfiltered triangle path.
    pub pair_budget_mib: Option<usize>,
    /// Keep the filtered table in [`crate::king::entities::KingResult::rows`].
    ///
    /// Default is false: a filtered run writes the table and returns an empty
    /// row vector. Callers that compare in-memory rows (the dense-path tests)
    /// set this. The CLI leaves it false so 60M+ retained pairs are not held
    /// beside the packed triangle.
    pub retain_rows: bool,
}

impl KingConfig {
    /// Construct a config from the two required paths. Defaults write the
    /// pairwise table (proportions) and no matrix or cutoff. Remote I/O
    /// consumes the process's accepted storage policy
    /// (`empiroar_storage::configure_storage_policy`); the config carries
    /// no worker field.
    ///
    /// # Arguments
    ///
    /// * `genetic_data_path` — input ROAR dataset path.
    /// * `output_path` — output root for KING artifacts.
    pub fn with_required_paths(
        genetic_data_path: impl Into<String>,
        output_path: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data_path: genetic_data_path.into(),
            output_path: output_path.into(),
            num_threads: None,
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            chromosomes: Vec::new(),
            variants: None,
            block_size: 10_000,
            make_table: true,
            make_matrix: false,
            king_cutoff: None,
            table_filter: None,
            report_counts: false,
            pair_restriction: PairRestriction::All,
            write_mode: WriteMode::ErrorIfExists,
            force_dense: false,
            pair_budget_mib: None,
            retain_rows: false,
        }
    }

    /// Pin the dense accumulator. Integration-oracle override, not a CLI flag.
    pub fn set_force_dense(&mut self, force_dense: bool) {
        self.force_dense = force_dense;
    }
}
