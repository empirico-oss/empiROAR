//! Per-combo audit record: term resolution, status, counts and placement.
//!
//! A value object with an Arrow view; writing it is the run layer's job.
//!
//! Every row carries the `run_id` of the run that wrote it, with that run's
//! `missing_policy` and `allele_swap_remap`. A run that fails before its
//! manifest is written leaves the earlier manifest in place, so a manifest
//! whose `run_id` differs from the latest `metadata/multicombo_run__*.jsonl`
//! sidecar describes an earlier run and is stale.

#[cfg(test)]
mod tests;

use std::sync::{Arc, LazyLock};

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, ListArray, RecordBatch, StringArray, StructArray,
    UInt32Array, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use arrow::error::ArrowError;

use crate::resolver::{Resolution, SkipReason, TermMatch};
use crate::spec::{Anchor, Combo, DroppedCondition};
use crate::walk::ValueCounts;

/// What happened to one combo.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ComboStatus {
    Evaluated(ValueCounts),
    Skipped(SkipReason),
}

impl ComboStatus {
    fn label(&self) -> &'static str {
        match self {
            Self::Evaluated(_) => "ok",
            Self::Skipped(_) => "skipped",
        }
    }

    fn counts(&self) -> Option<&ValueCounts> {
        match self {
            Self::Evaluated(counts) => Some(counts),
            Self::Skipped(_) => None,
        }
    }

    fn skip_code(&self) -> Option<&'static str> {
        match self {
            Self::Evaluated(_) => None,
            Self::Skipped(reason) => Some(reason.code()),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ComboManifest {
    run: ManifestRun,
    rows: Vec<ManifestRow>,
}

/// Run-wide facts repeated on every row, so the file alone says which run
/// and settings produced it.
#[derive(Debug, Clone)]
pub(crate) struct ManifestRun {
    pub(crate) run_id: String,
    /// The `--missing-policy` spelling.
    pub(crate) missing_policy: &'static str,
    pub(crate) allele_swap_remap: bool,
}

#[derive(Debug)]
struct ManifestRow {
    name: String,
    entity_id: String,
    status: ComboStatus,
    anchor: Anchor,
    partition: Option<String>,
    chromosomes: Vec<&'static str>,
    dropped: Vec<DroppedCondition>,
    terms: Vec<TermRecord>,
}

/// One referenced variant of one combo.
#[derive(Debug)]
struct TermRecord {
    variant: String,
    dataset_id: Option<String>,
    term_match: &'static str,
    swap_ambiguous: bool,
    palindromic_swap: bool,
}

impl ComboManifest {
    pub(crate) fn new(run: ManifestRun) -> Self {
        Self {
            run,
            rows: Vec::new(),
        }
    }

    /// Record one combo, in output order. `partition` is the input's stored
    /// name of the anchor chromosome, `None` when the input has none.
    pub(crate) fn record(
        &mut self,
        combo: &Combo,
        resolution: &Resolution,
        status: ComboStatus,
        partition: Option<&str>,
    ) {
        let terms = combo
            .referenced()
            .iter()
            .map(|variant| {
                let matched = resolution.match_of(variant);
                let term = matched.map_or(&TermMatch::Absent, |m| &m.term);
                TermRecord {
                    variant: variant.to_string(),
                    dataset_id: term.dataset_id().map(str::to_string),
                    term_match: term.label(),
                    swap_ambiguous: matched.is_some_and(|m| m.swap_ambiguous),
                    palindromic_swap: matched.is_some_and(|m| m.palindromic_swap),
                }
            })
            .collect();
        self.rows.push(ManifestRow {
            name: combo.name().to_string(),
            entity_id: combo.entity_id(),
            status,
            anchor: combo.anchor(),
            partition: partition.map(str::to_owned),
            chromosomes: combo.chromosomes(),
            dropped: combo.dropped_conditions().to_vec(),
            terms,
        });
    }

    pub(crate) fn schema() -> SchemaRef {
        SCHEMA.clone()
    }

    pub(crate) fn to_record_batch(&self) -> Result<RecordBatch, ArrowError> {
        let rows = &self.rows;
        let count = |pick: fn(&ValueCounts) -> u64| -> ArrayRef {
            Arc::new(UInt64Array::from(
                rows.iter()
                    .map(|r| r.status.counts().map(pick))
                    .collect::<Vec<_>>(),
            ))
        };
        let columns: Vec<ArrayRef> = vec![
            strings(rows.iter().map(|r| r.name.as_str())),
            strings(rows.iter().map(|r| r.entity_id.as_str())),
            strings(rows.iter().map(|r| r.status.label())),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|r| r.status.skip_code())
                    .collect::<Vec<_>>(),
            )),
            count(|c| c.zero),
            count(|c| c.one),
            count(|c| c.two),
            count(|c| c.null),
            Arc::new(Float64Array::from(
                rows.iter()
                    .map(|r| r.status.counts().and_then(ValueCounts::cohort_carrier_freq))
                    .collect::<Vec<_>>(),
            )),
            strings(rows.iter().map(|r| r.anchor.chrom)),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.anchor.position),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|r| r.partition.as_deref())
                    .collect::<Vec<_>>(),
            )),
            self.chromosomes_column()?,
            self.dropped_column()?,
            self.terms_column()?,
            strings(rows.iter().map(|_| self.run.run_id.as_str())),
            strings(rows.iter().map(|_| self.run.missing_policy)),
            Arc::new(BooleanArray::from(vec![
                self.run.allele_swap_remap;
                rows.len()
            ])),
        ];
        RecordBatch::try_new(Self::schema(), columns)
    }

    fn chromosomes_column(&self) -> Result<ArrayRef, ArrowError> {
        let values = strings(self.rows.iter().flat_map(|r| r.chromosomes.iter().copied()));
        list(
            chromosome_item(),
            self.rows.iter().map(|r| r.chromosomes.len()),
            values,
        )
    }

    fn dropped_column(&self) -> Result<ArrayRef, ArrowError> {
        let dropped: Vec<&DroppedCondition> = self.rows.iter().flat_map(|r| &r.dropped).collect();
        let values = StructArray::try_new(
            dropped_fields(),
            vec![
                Arc::new(UInt32Array::from_iter_values(
                    dropped.iter().map(|d| d.condition),
                )),
                Arc::new(UInt32Array::from_iter_values(
                    dropped.iter().map(|d| d.shadowed_by),
                )),
            ],
            None,
        )?;
        list(
            dropped_item(),
            self.rows.iter().map(|r| r.dropped.len()),
            Arc::new(values),
        )
    }

    fn terms_column(&self) -> Result<ArrayRef, ArrowError> {
        let terms: Vec<&TermRecord> = self.rows.iter().flat_map(|r| &r.terms).collect();
        let values = StructArray::try_new(
            term_fields(),
            vec![
                strings(terms.iter().map(|t| t.variant.as_str())),
                Arc::new(StringArray::from(
                    terms
                        .iter()
                        .map(|t| t.dataset_id.as_deref())
                        .collect::<Vec<_>>(),
                )),
                strings(terms.iter().map(|t| t.term_match)),
                Arc::new(BooleanArray::from(
                    terms.iter().map(|t| t.swap_ambiguous).collect::<Vec<_>>(),
                )),
                Arc::new(BooleanArray::from(
                    terms.iter().map(|t| t.palindromic_swap).collect::<Vec<_>>(),
                )),
            ],
            None,
        )?;
        list(
            term_item(),
            self.rows.iter().map(|r| r.terms.len()),
            Arc::new(values),
        )
    }
}

fn strings<'a>(values: impl Iterator<Item = &'a str>) -> ArrayRef {
    Arc::new(StringArray::from(values.collect::<Vec<_>>()))
}

fn list(
    item: FieldRef,
    lengths: impl Iterator<Item = usize>,
    values: ArrayRef,
) -> Result<ArrayRef, ArrowError> {
    let array = ListArray::try_new(item, OffsetBuffer::from_lengths(lengths), values, None)?;
    Ok(Arc::new(array))
}

fn term_fields() -> Fields {
    Fields::from(vec![
        Field::new("variant", DataType::Utf8, false),
        Field::new("dataset_id", DataType::Utf8, true),
        Field::new("term_match", DataType::Utf8, false),
        Field::new("swap_ambiguous", DataType::Boolean, false),
        Field::new("palindromic_swap", DataType::Boolean, false),
    ])
}

fn dropped_fields() -> Fields {
    Fields::from(vec![
        Field::new("condition", DataType::UInt32, false),
        Field::new("shadowed_by", DataType::UInt32, false),
    ])
}

fn chromosome_item() -> FieldRef {
    Arc::new(Field::new("item", DataType::Utf8, false))
}

fn dropped_item() -> FieldRef {
    Arc::new(Field::new(
        "item",
        DataType::Struct(dropped_fields()),
        false,
    ))
}

fn term_item() -> FieldRef {
    Arc::new(Field::new("item", DataType::Struct(term_fields()), false))
}

static SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    let count = |name| Field::new(name, DataType::UInt64, true);
    Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("entity_id", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("skip_reason", DataType::Utf8, true),
        count("n_value_0"),
        count("n_value_1"),
        count("n_value_2"),
        count("n_null"),
        Field::new("cohort_carrier_freq", DataType::Float64, true),
        Field::new("anchor_chrom", DataType::Utf8, false),
        Field::new("anchor_position", DataType::UInt32, false),
        Field::new("partition", DataType::Utf8, true),
        Field::new("chromosomes", DataType::List(chromosome_item()), false),
        Field::new("dropped_conditions", DataType::List(dropped_item()), false),
        Field::new("terms", DataType::List(term_item()), false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("missing_policy", DataType::Utf8, false),
        Field::new("allele_swap_remap", DataType::Boolean, false),
    ]))
});
