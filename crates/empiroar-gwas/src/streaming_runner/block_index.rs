//! Per-block identity index and the covariate design matrix built for it.

use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use log::debug;
use ndarray::Array2;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::sample_utils::{extract_sample_ids, SampleSet};

use crate::block_consolidation::VariantBlock;
use crate::vectorized_batch_processor::VectorizedBatchProcessor;

/// Covariate design matrix in master sample order, its column names, and the
/// master indices whose rows it filled.
///
/// The LOCO coverage floor is `processor_config.min_qt_samples`: the same
/// configured value a quantitative pair must clear before it can fit. Binary
/// pairs use that number for coverage and ignore it in the association kernel.
#[derive(Debug)]
pub(super) struct CovariateDesign {
    pub(super) matrix: Array2<f64>,
    pub(super) column_names: Vec<String>,
    pub(super) present: Bitmap,
}

#[derive(Debug)]
pub(super) struct BlockIndex<'a> {
    pub(super) variants: &'a [ETXRoaringGenotype],
    pub(super) phenotypes: &'a [PhenotypeBitmap],
    pub(super) sample_sets: &'a [SampleSet],
    pub(super) variant_index: std::collections::HashMap<&'a str, u32>,
    pub(super) phenotype_index: std::collections::HashMap<&'a str, u32>,
    pub(super) sample_set_index: std::collections::HashMap<&'a str, u32>,
    /// Stored chromosome per variant, written into result rows.
    pub(super) variant_chromosomes: Vec<Arc<str>>,
    /// Canonical chromosome per variant, keying Firth readiness and the
    /// cross-ancestry reprocess lookups.
    pub(super) variant_key_chromosomes: Vec<Arc<str>>,
    pub(super) variant_positions: Vec<u32>,
    /// Stored roar labels, one handle per variant. `None` when the identity
    /// pass had none. `CompactResultRow` does not carry this: `into_result`
    /// clones the handle already held here.
    pub(super) variant_alleles: Vec<Option<Arc<empiroar_core::variant_alleles::VariantAlleles>>>,
}

impl<'a> BlockIndex<'a> {
    pub(super) fn new(
        block: &'a VariantBlock,
        phenotypes: &'a [PhenotypeBitmap],
        sample_sets: &'a [SampleSet],
        processor: &VectorizedBatchProcessor,
    ) -> Result<Self, String> {
        let mut variant_index = std::collections::HashMap::with_capacity(block.variants.len());
        let mut variant_chromosomes = Vec::with_capacity(block.variants.len());
        let mut variant_key_chromosomes = Vec::with_capacity(block.variants.len());
        let mut variant_positions = Vec::with_capacity(block.variants.len());
        let mut variant_alleles = Vec::with_capacity(block.variants.len());

        for (idx, variant) in block.variants.iter().enumerate() {
            variant_index.insert(variant.variant_id.as_str(), idx as u32);
            // Source chrom/pos/alleles from the processor's per-block identity
            // cache (parquet columns), not by parsing `variant_id`. The
            // chromosome and the allele handle are already interned, so these
            // are refcount bumps.
            let identity = processor.variant_identity(&variant.variant_id)?;
            variant_chromosomes.push(identity.chrom);
            variant_key_chromosomes.push(identity.key_chrom);
            variant_positions.push(identity.position);
            variant_alleles.push(identity.alleles);
        }

        let mut phenotype_index = std::collections::HashMap::with_capacity(phenotypes.len());
        for (idx, phenotype) in phenotypes.iter().enumerate() {
            phenotype_index.insert(phenotype.id.as_str(), idx as u32);
        }

        let mut sample_set_index = std::collections::HashMap::with_capacity(sample_sets.len());
        for (idx, sample_set) in sample_sets.iter().enumerate() {
            sample_set_index.insert(sample_set.sample_set_id.as_str(), idx as u32);
        }

        Ok(Self {
            variants: &block.variants,
            phenotypes,
            sample_sets,
            variant_index,
            phenotype_index,
            sample_set_index,
            variant_chromosomes,
            variant_key_chromosomes,
            variant_positions,
            variant_alleles,
        })
    }
}

/// Convert a covariate DataFrame (aligned to master sample IDs) into a design matrix X
/// with intercept in column 0 and remaining numeric columns thereafter.
///
/// Only rows in `complete_mask` are filled; the rest stay NaN. Without a
/// mask, the mask is every master sample with a frame row. A masked sample
/// with no row or a non-finite used cell is an error.
pub(super) fn dataframe_to_design_matrix(
    df: &polars::prelude::DataFrame,
    master_sample_ids: &[String],
    sample_id_column: &str,
    complete_mask: Option<&Bitmap>,
) -> Result<CovariateDesign, Box<dyn Error>> {
    use empiroar_repos::covariate_repo::is_design_matrix_numeric_dtype;
    use polars::prelude::*;
    let mut numeric_cols: Vec<String> = Vec::new();
    let mut has_intercept = false;
    for name in df.get_column_names() {
        if name == sample_id_column || name == "master_index" {
            continue;
        }
        let col = df.column(name)?;
        if !is_design_matrix_numeric_dtype(col.dtype()) {
            return Err(format!(
                "Covariate column '{name}' has dtype {} and cannot be used in the design matrix. Encode categorical covariates as numeric before running.",
                col.dtype()
            )
            .into());
        }
        if name == "intercept" {
            has_intercept = true;
        }
        numeric_cols.push(name.to_string());
    }
    if numeric_cols.is_empty() {
        return Err("No numeric covariate columns found".into());
    }
    let n = master_sample_ids.len();
    let non_intercept_names: Vec<String> = numeric_cols
        .iter()
        .filter(|name| name.as_str() != "intercept")
        .cloned()
        .collect();
    let p = 1 + non_intercept_names.len();

    // Row-major matrix; rows outside the mask stay NaN.
    let mut data = vec![f64::NAN; n * p];

    let intercept_col = if has_intercept {
        Some(
            df.column("intercept")?
                .cast(&DataType::Float64)?
                .f64()?
                .clone(),
        )
    } else {
        None
    };
    let covariate_cols: Vec<Float64Chunked> = non_intercept_names
        .iter()
        .map(|name| -> Result<Float64Chunked, Box<dyn Error>> {
            Ok(df.column(name)?.cast(&DataType::Float64)?.f64()?.clone())
        })
        .collect::<Result<Vec<_>, _>>()?;

    let sample_ids = extract_sample_ids(df.column(sample_id_column)?)?;
    // `align_to_master_ids` drops samples with no covariate row and
    // renumbers `master_index` to the compacted frame. The sample-id
    // column is the only index that still names a master sample.
    let id_to_row: std::collections::HashMap<String, usize> = sample_ids
        .into_iter()
        .enumerate()
        .map(|(idx, sample_id)| (sample_id, idx))
        .collect();
    let present = match complete_mask {
        Some(mask) => mask.clone(),
        None => master_sample_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| id_to_row.contains_key(*id))
            .map(|(idx, _)| idx as u32)
            .collect(),
    };
    for master_idx in present.iter() {
        let sample_id = master_sample_ids.get(master_idx as usize).ok_or_else(|| {
            format!("Covariate mask index {master_idx} is outside the {n} master samples")
        })?;
        let &df_row = id_to_row.get(sample_id).ok_or_else(|| {
            format!("Covariate sample '{sample_id}' has no row in the aligned covariate frame")
        })?;
        let row_start = master_idx as usize * p;
        data[row_start] = intercept_col
            .as_ref()
            .and_then(|intercept| intercept.get(df_row))
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        for (ci, column) in covariate_cols.iter().enumerate() {
            match column.get(df_row) {
                Some(v) if v.is_finite() => data[row_start + 1 + ci] = v,
                _ => {
                    return Err(format!(
                        "Non-finite value in covariate '{}' for sample '{}'",
                        non_intercept_names[ci], sample_id
                    )
                    .into());
                }
            }
        }
    }

    let x = ndarray::Array2::from_shape_vec((n, p), data)?;
    debug!(
        "Constructed design matrix X with shape n={} x p={}",
        x.nrows(),
        x.ncols()
    );
    // Column names in design-matrix order: intercept (column 0) then the
    // non-intercept covariates in DataFrame order. This is the authoritative
    // index→name map the covariate preflight uses to report dropped columns.
    let mut column_names = Vec::with_capacity(p);
    column_names.push("intercept".to_string());
    column_names.extend(non_intercept_names.iter().cloned());
    Ok(CovariateDesign {
        matrix: x,
        column_names,
        present,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design_master() -> Vec<String> {
        ["s0", "s1", "s2", "s3"].map(String::from).to_vec()
    }

    /// Rows for s0..s2 only; s1 has a null `age`.
    fn design_frame() -> polars::prelude::DataFrame {
        use polars::prelude::*;
        df! {
            "person_id" => ["s0", "s1", "s2"],
            "age" => [Some(30.0), None, Some(50.0)],
        }
        .expect("frame")
    }

    fn design(mask: Option<&Bitmap>) -> Result<CovariateDesign, Box<dyn Error>> {
        dataframe_to_design_matrix(&design_frame(), &design_master(), "person_id", mask)
    }

    /// Alignment drops a master sample and returns the survivors in master
    /// order with a sequential `master_index`. Filling by that column would
    /// write s2's age into s1's row.
    #[test]
    fn design_matrix_uses_sample_id_when_master_index_is_compacted() {
        use polars::prelude::*;
        let frame = df! {
            "person_id" => ["s0", "s2", "s3"],
            "age" => [Some(30.0), Some(50.0), Some(70.0)],
            "master_index" => [0i32, 1, 2],
        }
        .expect("compacted frame");
        let design = dataframe_to_design_matrix(&frame, &design_master(), "person_id", None)
            .expect("sample ids name the master rows");
        assert_eq!(design.present, Bitmap::of(&[0, 2, 3]));
        assert_eq!(design.matrix.row(0).to_vec(), vec![1.0, 30.0]);
        assert!(design.matrix.row(1).iter().all(|value| value.is_nan()));
        assert_eq!(design.matrix.row(2).to_vec(), vec![1.0, 50.0]);
        assert_eq!(design.matrix.row(3).to_vec(), vec![1.0, 70.0]);
    }

    #[test]
    fn design_matrix_fills_only_the_supplied_mask() {
        let mask = Bitmap::of(&[0, 2]);
        let design = design(Some(&mask)).expect("masked samples are complete");
        assert_eq!(design.present, mask);
        assert_eq!(design.column_names, vec!["intercept", "age"]);
        assert_eq!(design.matrix.row(0).to_vec(), vec![1.0, 30.0]);
        assert_eq!(design.matrix.row(2).to_vec(), vec![1.0, 50.0]);
        assert!(design.matrix.row(1).iter().all(|v| v.is_nan()));
        assert!(design.matrix.row(3).iter().all(|v| v.is_nan()));
    }

    #[test]
    fn design_matrix_without_mask_uses_master_samples_with_a_row() {
        use polars::prelude::*;
        let frame = df! {
            "person_id" => ["s0", "s2"],
            "intercept" => [1.0, 1.0],
        }
        .expect("frame");
        let design = dataframe_to_design_matrix(&frame, &design_master(), "person_id", None)
            .expect("intercept-only frame");
        assert_eq!(design.present, Bitmap::of(&[0, 2]));
        assert_eq!(design.matrix.ncols(), 1);
    }

    #[test]
    fn design_matrix_errors_on_non_finite_cell_for_masked_sample() {
        let err = design(Some(&Bitmap::of(&[0, 1]))).expect_err("s1 has a null age");
        let msg = err.to_string();
        assert!(msg.contains("'age'") && msg.contains("'s1'"), "{msg}");
    }

    #[test]
    fn design_matrix_errors_on_masked_sample_without_a_row() {
        let err = design(Some(&Bitmap::of(&[3]))).expect_err("s3 has no frame row");
        assert!(err.to_string().contains("'s3'"), "{err}");
    }

    #[test]
    fn design_matrix_without_mask_errors_on_non_finite_cell() {
        let err = design(None).expect_err("s1 has a row with a null age");
        assert!(err.to_string().contains("'s1'"), "{err}");
    }
}
