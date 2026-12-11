//! The `.psam` companion: who the columns of every genotype are.
//!
//! Loaded whole, unlike the `.pvar`. A cohort is bounded by how many people
//! were sequenced rather than by how much of the genome was, so even a very
//! large study is a few hundred thousand identifiers — kilobytes to megabytes,
//! and needed in full before the first genotype can be indexed anyway.
//!
//! ROAR identifies a sample by its IID alone, which is what the PLINK 1 path
//! already does with a `.fam`. A `.psam` can carry an FID and a SID as well;
//! folding all three into one string here would give the same person a
//! different name depending on which format they were ingested from.

use std::io::{BufRead, BufReader};

use empiroar_storage::shard_reader::ShardHandle;

use crate::error::{PgenError, PgenResult};

/// Sample identifiers in column order — the order every ROAR bitmap indexes.
pub fn read_psam(handle: &ShardHandle) -> PgenResult<Vec<String>> {
    let uri = handle.uri();
    if uri.ends_with(".zst") {
        return Err(PgenError::Unrepresentable {
            what: format!("{uri} is Zstandard-compressed"),
            remedy: "re-export it plain: `plink2 --pfile <in> vzs --make-just-psam --out <out>`"
                .to_string(),
        });
    }

    let reader = handle
        .open()
        .map_err(|e| PgenError::truncated(uri.clone(), e))?;
    let mut reader = BufReader::new(reader);

    let mut line = String::new();
    let mut iid_column: Option<usize> = None;
    let mut first_data: Option<String> = None;

    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| PgenError::truncated(format!("the header of {uri}"), e))?;
        if read == 0 {
            break;
        }
        if line.starts_with('#') {
            // "The last header line must start with #FID or #IID"; anything
            // earlier is metadata.
            if line.starts_with("#FID") || line.starts_with("#IID") {
                iid_column = line
                    .split_whitespace()
                    .position(|name| name == "IID" || name == "#IID");
            }
            continue;
        }
        first_data = Some(line.clone());
        break;
    }

    // A headerless .psam is a PLINK 1 .fam, whose IID is the second column.
    let iid_column = iid_column.unwrap_or(1);

    let mut ids: Vec<String> = Vec::new();
    if let Some(first) = first_data {
        if let Some(id) = parse_iid(&first, iid_column, 0, &uri)? {
            ids.push(id);
        }
    }
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| PgenError::truncated(uri.clone(), e))?;
        if read == 0 {
            break;
        }
        if let Some(id) = parse_iid(&line, iid_column, ids.len(), &uri)? {
            ids.push(id);
        }
    }

    if ids.is_empty() {
        return Err(PgenError::malformed(format!(
            "{uri} lists no samples. A .psam must name every column of its .pgen"
        )));
    }

    let mut sorted = ids.clone();
    sorted.sort();
    if let Some(window) = sorted.windows(2).find(|w| w[0] == w[1]) {
        return Err(PgenError::malformed(format!(
            "{uri} lists sample '{}' more than once. ROAR indexes genotypes by sample position \
             and joins by identifier, so duplicates would silently merge two people",
            window[0]
        )));
    }

    Ok(ids)
}

/// The IID on one body line, or `None` for a blank line.
fn parse_iid(line: &str, column: usize, index: usize, uri: &str) -> PgenResult<Option<String>> {
    if line.trim().is_empty() {
        return Ok(None);
    }
    let fields: Vec<&str> = line.split_whitespace().collect();
    let id = fields.get(column).ok_or_else(|| {
        PgenError::malformed(format!(
            "{uri}: sample row {index} has {} field(s), so it has no IID in column {}",
            fields.len(),
            column + 1
        ))
    })?;
    // "IID values are not permitted to be '0'", because that is how the PAT and
    // MAT columns spell an unknown parent.
    if *id == "0" {
        return Err(PgenError::malformed(format!(
            "{uri}: sample row {index} has IID '0', which the PSAM specification reserves for an \
             unknown parent"
        )));
    }
    Ok(Some((*id).to_string()))
}
