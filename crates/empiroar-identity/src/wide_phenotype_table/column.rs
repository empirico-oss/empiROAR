//! One phenotype column accumulated across the shards that hold it.
//!
//! Shards add their cells in file order. A column's class and binary coding
//! are decided once, after its last shard, from what every row of every
//! shard held, so a table loads the same however its rows are split into
//! files. A null, NaN or +-inf cell is missing under every rule.

use std::io;
use std::path::Path;
use std::sync::Arc;

use croaring::Bitmap;
use ndarray::Array1;
use polars::prelude::*;

use empiroar_core::phenotype::{BinaryPhenotypeEncoding, PhenotypeBitmap, PhenotypeColumnType};

use super::ABSENT;

/// Sample indices batched per bitmap insert. Bounds the buffers a column
/// holds while it absorbs a shard, whatever the shard's row count.
const BUCKET_FLUSH: usize = 4096;

/// How a load reads its columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraitRule {
    /// Classify each column as binary or quantitative from its values.
    Detect,
    /// Every column is binary. A finite value other than 0, 1 or 2 is an
    /// error.
    Binary,
    /// Every column is quantitative.
    Quantitative,
}

/// A finished column.
pub(super) enum LoadedColumn {
    Binary(PhenotypeBitmap),
    Quantitative(String, Array1<f64>, Vec<bool>),
}

/// Which values a column held over the rows read so far, whether or not a
/// row's sample is listed.
#[derive(Clone, Copy, Default)]
struct ValueEvidence {
    zero: bool,
    two: bool,
    missing: bool,
    /// Finite cells other than 0, 1 and 2.
    other: usize,
    first_other: f64,
}

impl ValueEvidence {
    /// One shard's cells. Stops at the first value other than 0, 1 and 2
    /// unless `count_other`.
    fn of(values: &Float64Chunked, count_other: bool) -> Self {
        let mut evidence = Self::default();
        for value in values.iter() {
            let Some(value) = value.filter(|v| v.is_finite()) else {
                evidence.missing = true;
                continue;
            };
            match discrete(value) {
                Some(0) => evidence.zero = true,
                Some(2) => evidence.two = true,
                Some(_) => {}
                None => {
                    if evidence.other == 0 {
                        evidence.first_other = value;
                    }
                    evidence.other += 1;
                    if !count_other {
                        break;
                    }
                }
            }
        }
        evidence
    }

    fn merge(&mut self, shard: Self) {
        if self.other == 0 {
            self.first_other = shard.first_other;
        }
        self.zero |= shard.zero;
        self.two |= shard.two;
        self.missing |= shard.missing;
        self.other += shard.other;
    }

    fn class(&self) -> PhenotypeColumnType {
        match self.binary_encoding() {
            Some(encoding) if self.other == 0 => PhenotypeColumnType::Binary(encoding),
            _ => PhenotypeColumnType::Quantitative,
        }
    }

    /// The coding that reads these 0/1/2 values; `None` when 0, 2 and
    /// missing cells all occur.
    fn binary_encoding(&self) -> Option<BinaryPhenotypeEncoding> {
        match (self.zero, self.two, self.missing) {
            (true, true, false) => Some(BinaryPhenotypeEncoding::ZeroOneTwo),
            (true, true, true) => None,
            (true, false, _) => Some(BinaryPhenotypeEncoding::ZeroOne),
            (false, _, _) => Some(BinaryPhenotypeEncoding::OneTwo),
        }
    }

    fn reads_as_zero_one(&self) -> bool {
        self.other == 0 && self.zero && !self.two
    }

    fn reads_as_one_two(&self) -> bool {
        self.other == 0 && self.two && !self.zero
    }
}

/// 0, 1 or 2 as a bucket index; `None` for any other value.
fn discrete(value: f64) -> Option<usize> {
    if value == 0.0 {
        Some(0)
    } else if value == 1.0 {
        Some(1)
    } else if value == 2.0 {
        Some(2)
    } else {
        None
    }
}

/// Dense values and missing flags, one per listed sample.
struct DenseColumn {
    values: Vec<f64>,
    missing: Vec<bool>,
}

/// A second, different value for a sample.
struct Conflict {
    index: u32,
    kept: f64,
    value: f64,
}

impl DenseColumn {
    fn new(n_samples: usize) -> Self {
        Self {
            values: vec![f64::NAN; n_samples],
            missing: vec![true; n_samples],
        }
    }

    fn write(&mut self, index: u32, value: f64) -> Result<(), Conflict> {
        let at = index as usize;
        if !self.missing[at] && self.values[at] != value {
            return Err(Conflict {
                index,
                kept: self.values[at],
                value,
            });
        }
        self.values[at] = value;
        self.missing[at] = false;
        Ok(())
    }
}

enum Values {
    /// Listed samples with a row valued 0, 1 and 2.
    Discrete([Bitmap; 3]),
    Dense(DenseColumn),
}

/// One requested column, filled shard by shard under one rule.
pub(super) struct ColumnAccumulator {
    rule: TraitRule,
    sample_ids: Arc<[String]>,
    evidence: ValueEvidence,
    values: Values,
    /// A file whose rows read as 0/1, and one whose rows read as 1/2.
    zero_one_file: Option<String>,
    one_two_file: Option<String>,
}

/// Names the files that hold a sample's rows of a column. Asked only to
/// word a conflict error.
pub(super) trait SampleFiles: Sync {
    fn holding(&self, id: &str, sample: u32) -> Vec<String>;
}

impl ColumnAccumulator {
    pub(super) fn new(rule: TraitRule, sample_ids: Arc<[String]>) -> Self {
        let values = match rule {
            TraitRule::Quantitative => Values::Dense(DenseColumn::new(sample_ids.len())),
            TraitRule::Detect | TraitRule::Binary => Values::Discrete(Default::default()),
        };
        Self {
            rule,
            sample_ids,
            evidence: ValueEvidence::default(),
            values,
            zero_one_file: None,
            one_two_file: None,
        }
    }

    /// Add one shard's cells. `sample_index` is row-aligned with `column`.
    pub(super) fn absorb(
        &mut self,
        id: &str,
        column: &Column,
        sample_index: &[u32],
        file: &Path,
        files: &dyn SampleFiles,
    ) -> io::Result<()> {
        let column = as_f64(id, column, file)?;
        let values = column.f64().map_err(|e| invalid(format!("{id}: {e}")))?;
        if matches!(self.values, Values::Discrete(_)) {
            let shard = ValueEvidence::of(values, self.rule == TraitRule::Binary);
            self.note_coding(&shard, file);
            self.evidence.merge(shard);
            if shard.other > 0 {
                if self.rule == TraitRule::Binary {
                    return Err(not_binary(id, &shard, file));
                }
                self.densify(id, files)?;
            }
        }
        let present = values
            .iter()
            .zip(sample_index)
            .filter_map(|(value, &index)| match value {
                Some(value) if value.is_finite() && index != ABSENT => Some((index, value)),
                _ => None,
            });
        let sample_ids = &self.sample_ids;
        match &mut self.values {
            Values::Discrete(seen) => {
                let capacity = BUCKET_FLUSH.min(values.len());
                let mut buckets: [Vec<u32>; 3] =
                    std::array::from_fn(|_| Vec::with_capacity(capacity));
                for (index, value) in present {
                    if let Some(bucket) = discrete(value) {
                        buckets[bucket].push(index);
                        if buckets[bucket].len() == BUCKET_FLUSH {
                            seen[bucket].add_many(&buckets[bucket]);
                            buckets[bucket].clear();
                        }
                    }
                }
                for (bitmap, indices) in seen.iter_mut().zip(&buckets) {
                    bitmap.add_many(indices);
                }
            }
            Values::Dense(dense) => {
                for (index, value) in present {
                    dense
                        .write(index, value)
                        .map_err(|c| conflict(id, sample_ids, c, files))?;
                }
            }
        }
        Ok(())
    }

    /// The column under its rule: classified from every shard's evidence
    /// when the rule is [`TraitRule::Detect`].
    pub(super) fn finish(self, id: String, files: &dyn SampleFiles) -> io::Result<LoadedColumn> {
        let class = match self.rule {
            TraitRule::Quantitative => PhenotypeColumnType::Quantitative,
            TraitRule::Detect => self.evidence.class(),
            TraitRule::Binary => match self.evidence.binary_encoding() {
                Some(encoding) => PhenotypeColumnType::Binary(encoding),
                None => return Err(self.ambiguous(&id)),
            },
        };
        self.warn_mixed_coding(&id, &class);
        let n_samples = self.sample_ids.len();
        match class {
            PhenotypeColumnType::Quantitative => {
                let dense = match self.values {
                    Values::Dense(dense) => dense,
                    Values::Discrete(seen) => dense_from(&id, &seen, &self.sample_ids, files)?,
                };
                Ok(LoadedColumn::Quantitative(
                    id,
                    Array1::from(dense.values),
                    dense.missing,
                ))
            }
            PhenotypeColumnType::Binary(encoding) => match self.values {
                Values::Discrete(seen) => Ok(LoadedColumn::Binary(binary_bitmap(
                    id, seen, encoding, n_samples,
                ))),
                Values::Dense(_) => {
                    unreachable!("a column holding a value other than 0, 1 or 2 is never binary")
                }
            },
        }
    }

    fn densify(&mut self, id: &str, files: &dyn SampleFiles) -> io::Result<()> {
        if let Values::Discrete(seen) = &self.values {
            let dense = dense_from(id, seen, &self.sample_ids, files)?;
            self.values = Values::Dense(dense);
        }
        Ok(())
    }

    fn note_coding(&mut self, shard: &ValueEvidence, file: &Path) {
        if shard.reads_as_zero_one() && self.zero_one_file.is_none() {
            self.zero_one_file = Some(file.display().to_string());
        }
        if shard.reads_as_one_two() && self.one_two_file.is_none() {
            self.one_two_file = Some(file.display().to_string());
        }
    }

    fn mixed_coding_note(&self) -> Option<String> {
        match (&self.zero_one_file, &self.one_two_file) {
            (Some(zero_one), Some(one_two)) => Some(format!(
                "it reads as 0/1 in {zero_one} and as 1/2 in {one_two}"
            )),
            _ => None,
        }
    }

    fn warn_mixed_coding(&self, id: &str, class: &PhenotypeColumnType) {
        let Some(note) = self.mixed_coding_note() else {
            return;
        };
        let reading = match class {
            PhenotypeColumnType::Binary(_) => "one 0/1/2 column (0 missing, 1 control, 2 case)",
            PhenotypeColumnType::Quantitative => "quantitative values",
        };
        log::warn!(
            "Phenotype '{id}': {note}; all of its rows are read together as {reading}. \
             If the files use different codings, recode them to one."
        );
    }

    fn ambiguous(&self, id: &str) -> io::Error {
        let mixed = self
            .mixed_coding_note()
            .map(|note| format!(" ({note})"))
            .unwrap_or_default();
        invalid(format!(
            "Phenotype '{id}' holds 0, 2 and missing values{mixed}, which no binary coding reads. \
             Use 0/1 (missing = null), 1/2 (missing = null), or 0/1/2 (0 = missing, no nulls)."
        ))
    }
}

/// Dense values of 0/1/2 buckets. A sample in two buckets has two
/// different values.
fn dense_from(
    id: &str,
    seen: &[Bitmap; 3],
    sample_ids: &[String],
    files: &dyn SampleFiles,
) -> io::Result<DenseColumn> {
    let mut dense = DenseColumn::new(sample_ids.len());
    for (value, bitmap) in seen.iter().enumerate() {
        for index in bitmap.iter() {
            dense
                .write(index, value as f64)
                .map_err(|c| conflict(id, sample_ids, c, files))?;
        }
    }
    Ok(dense)
}

/// Up to three names, then how many more.
fn list(names: &[String]) -> String {
    const SHOWN: usize = 3;
    let shown = names[..names.len().min(SHOWN)].join(", ");
    match names.len().saturating_sub(SHOWN) {
        0 => shown,
        more => format!("{shown} and {more} more"),
    }
}

/// Present samples are those with a row whose value the coding does not
/// read as missing; cases are those with a row at the case value.
fn binary_bitmap(
    id: String,
    seen: [Bitmap; 3],
    encoding: BinaryPhenotypeEncoding,
    n_samples: usize,
) -> PhenotypeBitmap {
    let mut found = Bitmap::new();
    for (value, bitmap) in seen.iter().enumerate() {
        if !encoding.is_value_missing(value as i32) {
            found |= bitmap;
        }
    }
    let mut missing = Bitmap::from_range(0..n_samples as u32);
    missing -= &found;
    let [zero, one, two] = seen;
    let cases = match encoding.case_value() {
        0 => zero,
        1 => one,
        _ => two,
    };
    PhenotypeBitmap { id, cases, missing }
}

/// Integer and float columns as Float64; any other dtype is an error.
fn as_f64(id: &str, column: &Column, file: &Path) -> io::Result<Column> {
    match column.dtype() {
        DataType::Float64 => Ok(column.clone()),
        DataType::Float32
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Null => column
            .cast(&DataType::Float64)
            .map_err(|e| invalid(format!("Phenotype '{id}' in {}: {e}", file.display()))),
        other => Err(not_numeric(id, file, other)),
    }
}

pub(super) fn not_numeric(id: &str, file: &Path, dtype: &DataType) -> io::Error {
    invalid(format!(
        "Phenotype '{id}' in {} is stored as {dtype}; phenotype values must be integers or floats",
        file.display()
    ))
}

fn not_binary(id: &str, shard: &ValueEvidence, file: &Path) -> io::Error {
    invalid(format!(
        "Phenotype '{id}' is loaded as binary, but {} value(s) in {} are not 0, 1 or 2 \
         (for example {}). Load it as quantitative, or detect its type.",
        shard.other,
        file.display(),
        shard.first_other
    ))
}

fn conflict(id: &str, sample_ids: &[String], c: Conflict, files: &dyn SampleFiles) -> io::Error {
    let place = list(&files.holding(id, c.index));
    invalid(format!(
        "Phenotype '{id}': sample '{}' has two different values ({} and {}, in {place}). \
         A quantitative phenotype takes one value per sample; remove the repeated row or make \
         its values agree.",
        sample_ids[c.index as usize], c.kept, c.value
    ))
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
