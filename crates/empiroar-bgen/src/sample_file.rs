//! The Oxford `.sample` companion file.
//!
//! A BGEN whose `SampleIdentifiers` flag is clear carries no sample names at
//! all — the genotype blocks are positional and nothing in the file says who
//! column 3 is. UK Biobank ships exactly this shape, so a companion `.sample`
//! is the normal case rather than a fallback.
//!
//! # The property a reader cannot check
//!
//! When identity comes from a `.sample`, the cross-shard sample order is
//! **assumed**. Two BGEN shards of one cohort can be verified against each other
//! when both embed identifiers; when neither does, there is nothing to compare
//! and the only guarantee is that both have the same sample *count*. That is
//! recorded in the ingest report rather than left implicit, because a silently
//! mismatched order corrupts every genotype in the cohort.

use std::io::{BufRead, BufReader, Read};

use crate::error::{BgenError, BgenResult};

/// Parse an Oxford `.sample` file into sample identifiers, in file order.
///
/// The format is two header lines — column names, then column types — followed
/// by one row per sample. The identifier is taken from `ID_2` when the file
/// declares that column and from `ID_1` otherwise, which is the convention
/// `plink2 --export bgen-1.2` and `qctool` both write.
pub fn parse_sample_file(reader: impl Read) -> BgenResult<Vec<String>> {
    let mut lines = BufReader::new(reader).lines();

    let header = lines
        .next()
        .transpose()
        .map_err(|e| BgenError::Malformed(format!("could not read the .sample header: {e}")))?
        .ok_or_else(|| BgenError::Malformed("the .sample file is empty".into()))?;
    let columns: Vec<&str> = header.split_whitespace().collect();
    if columns.is_empty() {
        return Err(BgenError::Malformed(
            "the .sample file's first line names no columns".into(),
        ));
    }

    // The type line exists to be skipped, but its presence is what distinguishes
    // a real `.sample` from a plain ID list, so a missing one is an error rather
    // than a row read as data.
    let types = lines
        .next()
        .transpose()
        .map_err(|e| BgenError::Malformed(format!("could not read the .sample type line: {e}")))?
        .ok_or_else(|| {
            BgenError::Malformed(
                "the .sample file has no type line; an Oxford .sample has two header lines \
                 (names, then types) before its first sample"
                    .into(),
            )
        })?;
    if types.split_whitespace().count() != columns.len() {
        return Err(BgenError::Malformed(format!(
            "the .sample type line has {} entries but the header names {} columns",
            types.split_whitespace().count(),
            columns.len()
        )));
    }

    let id_column = columns
        .iter()
        .position(|name| name.eq_ignore_ascii_case("ID_2"))
        .or_else(|| {
            columns
                .iter()
                .position(|name| name.eq_ignore_ascii_case("ID_1"))
        })
        .ok_or_else(|| {
            BgenError::Malformed(format!(
                "the .sample file declares neither an ID_1 nor an ID_2 column; it has: {}",
                columns.join(", ")
            ))
        })?;

    let mut ids = Vec::new();
    for (offset, line) in lines.enumerate() {
        let line = line.map_err(|e| {
            BgenError::Malformed(format!("could not read .sample line {}: {e}", offset + 3))
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let id = fields.get(id_column).ok_or_else(|| {
            BgenError::Malformed(format!(
                ".sample line {} has {} field(s) but the identifier is column {}",
                offset + 3,
                fields.len(),
                id_column + 1
            ))
        })?;
        ids.push((*id).to_string());
    }

    if ids.is_empty() {
        return Err(BgenError::Malformed(
            "the .sample file has header lines but no samples".into(),
        ));
    }
    Ok(ids)
}

/// Render sample identifiers as an Oxford `.sample` file.
///
/// Written beside a BGEN only when the caller asks for one; the exporter embeds
/// identifiers in the BGEN itself by default, which is what the specification
/// recommends and what avoids a second file that can drift from the first.
pub fn render_sample_file(sample_ids: &[String]) -> String {
    let mut out = String::from("ID_1 ID_2 missing\n0 0 0\n");
    for id in sample_ids {
        out.push_str(id);
        out.push(' ');
        out.push_str(id);
        out.push_str(" 0\n");
    }
    out
}
