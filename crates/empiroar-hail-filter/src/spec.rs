use serde_json::Value;

use crate::error::HailError;

/// Ancestry row etype. `phenoname:+EBinary` is the third field and is required.
pub const ROW_ETYPE: &str = "+EBaseStruct{locus:EBaseStruct{contig:+EBinary,position:+EInt32},alleles:+EArray[EBinary],phenoname:+EBinary,CHR:EBinary,POS:EInt32,MarkerID:EBinary,AC_Allele2:EInt32,AF_Allele2:EFloat64,MissingRate:EFloat64,BETA:EFloat64,SE:EFloat64,Tstat:EFloat64,var:EFloat64,Pvalue:EFloat64,Pvalue_log10:EFloat64,`p.value.NA`:EFloat64,`Is.SPA`:EBoolean,AF_case:EFloat64,AF_ctrl:EFloat64}";

/// META row etype, pinned from AoU `v8/ht/{exome,ACAF}/META` (Hail 0.2.136).
///
/// This is not the ancestry etype with `phenoname` removed. `AC_Allele2` is
/// `EInt64`. `Het_Q`, `AC_case`, and `AC_ctrl` are present. `Pvalue_log` is
/// required. `MarkerID`, `MissingRate`, `Tstat`, `var`, `p.value.NA`,
/// `Is.SPA`, `AF_case`, and `AF_ctrl` are absent.
pub const META_ROW_ETYPE: &str = "+EBaseStruct{locus:EBaseStruct{contig:+EBinary,position:+EInt32},alleles:+EArray[EBinary],BETA:+EFloat64,SE:+EFloat64,Het_Q:EFloat64,AC_Allele2:EInt64,AC_case:EFloat64,AC_ctrl:EFloat64,AF_Allele2:EFloat64,Pvalue_log:+EFloat64,Pvalue:+EFloat64,Pvalue_log10:+EFloat64,CHR:EBinary,POS:EInt32}";

pub const GLOBALS_ETYPE: &str =
    "+EBaseStruct{heritability:+EFloat64,saige_version:+EBinary,inv_normalized:+EBinary,n_cases:+EInt32,n_controls:+EInt32,N:+EInt32}";

/// META globals etype, pinned from the same AoU tables.
///
/// `phenoname` is required and second. The `meta_*` arrays are required
/// containers of optional elements. `N`, `N_controls`, and `N_cases` are
/// optional scalars, in that order. There is no SAIGE `heritability` field.
pub const META_GLOBALS_ETYPE: &str =
    "+EBaseStruct{meta_ancestry:+EArray[EBinary],phenoname:+EBinary,meta_n_cases:+EArray[EInt32],meta_n_controls:+EArray[EInt32],meta_heritability:+EArray[EFloat64],meta_N:+EArray[EInt32],N:EInt32,N_controls:EInt32,N_cases:EInt32}";

const ROW_COMPONENT: &str = "IndexedRVDSpec2";
const ANCESTRY_KEY: &[&str] = &["locus", "alleles", "phenoname"];
const META_KEY: &[&str] = &["locus", "alleles"];

/// Where a table stores `phenoname`. Chosen from `_key` and the two etypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableLayout {
    /// `_key` is `locus`, `alleles`, `phenoname`. The row carries `phenoname`.
    Ancestry,
    /// `_key` is `locus`, `alleles`. Globals carry required `phenoname` second.
    Meta,
}

impl TableLayout {
    pub fn row_etype(self) -> &'static str {
        match self {
            Self::Ancestry => ROW_ETYPE,
            Self::Meta => META_ROW_ETYPE,
        }
    }

    pub fn globals_etype(self) -> &'static str {
        match self {
            Self::Ancestry => GLOBALS_ETYPE,
            Self::Meta => META_GLOBALS_ETYPE,
        }
    }

    /// Optional top-level fields in the row missingness bitmap.
    ///
    /// Ancestry uses 17 bits: `locus`, then `CHR` through `AF_ctrl`.
    /// `phenoname` is required, so it is not a bit. META uses 8 bits:
    /// `locus`, `Het_Q`, `AC_Allele2`, `AC_case`, `AC_ctrl`, `AF_Allele2`,
    /// `CHR`, `POS`. Required META fields (`BETA`, `SE`, `Pvalue_log`,
    /// `Pvalue`, `Pvalue_log10`) are not bits.
    pub fn row_optional(self) -> usize {
        match self {
            Self::Ancestry => 17,
            Self::Meta => 8,
        }
    }
}

const FILE_VERSION: i64 = 67_328;
const BLOCK_SIZE: i64 = 65_536;

/// Identity fields accepted by [`check_table_spec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableIdentity {
    pub file_version: i64,
    pub hail_version: String,
}

/// Inclusive locus span of one row partition, plus the endpoint phenotype name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeBound {
    pub start_contig: String,
    pub start_pos: i64,
    pub end_contig: String,
    pub end_pos: i64,
    pub phenoname: String,
}

pub fn check_table_spec(table: &Value) -> Result<TableIdentity, HailError> {
    expect_str(table, "name", "TableSpec")?;
    let file_version = expect_i64(table, "file_version")?;
    if file_version != FILE_VERSION {
        return Err(mismatch(FILE_VERSION.to_string(), file_version.to_string()));
    }
    let hail_version = expect_str_value(table, "hail_version")?;
    if !hail_version.starts_with("0.2.") {
        return Err(mismatch("0.2.*".to_string(), hail_version));
    }
    Ok(TableIdentity {
        file_version,
        hail_version,
    })
}

/// Accept the ancestry layout or the META layout. Any other key, or a key
/// whose etype still has `phenoname` in the wrong place, is `SpecMismatch`.
pub fn check_row_spec(rows: &Value) -> Result<TableLayout, HailError> {
    expect_str(rows, "name", ROW_COMPONENT)?;
    let key = rows
        .get("_key")
        .and_then(Value::as_array)
        .ok_or_else(|| mismatch(format!("{ANCESTRY_KEY:?}"), "missing _key".into()))?;
    let found: Vec<&str> = key.iter().filter_map(Value::as_str).collect();
    let layout = if found == ANCESTRY_KEY {
        TableLayout::Ancestry
    } else if found == META_KEY {
        TableLayout::Meta
    } else {
        return Err(mismatch(
            format!("{ANCESTRY_KEY:?} or {META_KEY:?}"),
            format!("{found:?}"),
        ));
    };
    check_codec(rows, layout.row_etype(), true)?;
    Ok(layout)
}

pub fn check_globals_spec(globals: &Value, layout: TableLayout) -> Result<(), HailError> {
    check_codec(globals, layout.globals_etype(), false)
}

fn check_codec(component: &Value, etype: &str, require_grch38: bool) -> Result<(), HailError> {
    let codec = component
        .get("_codecSpec")
        .ok_or_else(|| mismatch("TypedCodecSpec".to_string(), "missing _codecSpec".into()))?;
    expect_str(codec, "name", "TypedCodecSpec")?;
    let found = expect_str_value(codec, "_eType")?;
    if found != etype {
        return Err(mismatch(etype.to_string(), found));
    }
    if require_grch38 {
        let vtype = expect_str_value(codec, "_vType")?;
        if !vtype.contains("Locus(GRCh38)") {
            return Err(mismatch("Locus(GRCh38)".to_string(), vtype));
        }
    }
    check_buffer_stack(codec.get("_bufferSpec"))
}

fn check_buffer_stack(spec: Option<&Value>) -> Result<(), HailError> {
    let leb = spec.ok_or_else(|| mismatch("LEB128BufferSpec".into(), "missing".into()))?;
    expect_str(leb, "name", "LEB128BufferSpec")?;
    let blocking = leb
        .get("child")
        .ok_or_else(|| mismatch("BlockingBufferSpec".into(), "missing".into()))?;
    expect_str(blocking, "name", "BlockingBufferSpec")?;
    let block = expect_i64(blocking, "blockSize")?;
    if block != BLOCK_SIZE {
        return Err(mismatch(BLOCK_SIZE.to_string(), block.to_string()));
    }
    let zstd = blocking
        .get("child")
        .ok_or_else(|| mismatch("ZstdBlockBufferSpec".into(), "missing".into()))?;
    expect_str(zstd, "name", "ZstdBlockBufferSpec")?;
    let zblock = expect_i64(zstd, "blockSize")?;
    if zblock != BLOCK_SIZE {
        return Err(mismatch(BLOCK_SIZE.to_string(), zblock.to_string()));
    }
    let stream = zstd
        .get("child")
        .ok_or_else(|| mismatch("StreamBlockBufferSpec".into(), "missing".into()))?;
    expect_str(stream, "name", "StreamBlockBufferSpec")
}

/// Part file names and the matching `_jRangeBounds`, in part order.
pub fn partition_bounds(
    rows_metadata: &Value,
) -> Result<(Vec<String>, Vec<RangeBound>), HailError> {
    let files = rows_metadata
        .get("_partFiles")
        .and_then(Value::as_array)
        .ok_or_else(|| mismatch("_partFiles".into(), "missing".into()))?;
    let bounds = rows_metadata
        .get("_jRangeBounds")
        .and_then(Value::as_array)
        .ok_or_else(|| mismatch("_jRangeBounds".into(), "missing".into()))?;
    if files.len() != bounds.len() {
        return Err(mismatch(
            format!("{} part files", files.len()),
            format!("{} bounds", bounds.len()),
        ));
    }
    let names = files
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| mismatch("part file name".into(), value.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parsed = bounds
        .iter()
        .map(parse_bound)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((names, parsed))
}

fn parse_bound(value: &Value) -> Result<RangeBound, HailError> {
    let start = value
        .get("start")
        .ok_or_else(|| mismatch("start".into(), "missing".into()))?;
    let end = value
        .get("end")
        .ok_or_else(|| mismatch("end".into(), "missing".into()))?;
    let (start_contig, start_pos) = locus(start)?;
    let (end_contig, end_pos) = locus(end)?;
    let phenoname = end
        .get("phenoname")
        .or_else(|| start.get("phenoname"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok(RangeBound {
        start_contig,
        start_pos,
        end_contig,
        end_pos,
        phenoname,
    })
}

fn locus(interval_end: &Value) -> Result<(String, i64), HailError> {
    let locus = interval_end
        .get("locus")
        .ok_or_else(|| mismatch("locus".into(), "missing".into()))?;
    let contig = expect_str_value(locus, "contig")?;
    let position = expect_i64(locus, "position")?;
    Ok((contig, position))
}

/// Indices of parts that touch any requested chromosome.
///
/// Contig order is `chr1`..`chr22`, `chrX`. `1` and `chr1` are the same
/// chromosome. A part overlaps when an endpoint is requested, or when the
/// span covers a requested contig. `None` or an empty filter returns every index.
pub fn parts_overlapping(bounds: &[RangeBound], chromosomes: Option<&[String]>) -> Vec<usize> {
    let Some(chromosomes) = chromosomes.filter(|c| !c.is_empty()) else {
        return (0..bounds.len()).collect();
    };
    let requested: Vec<u8> = chromosomes.iter().filter_map(|c| contig_rank(c)).collect();
    if requested.is_empty() {
        return Vec::new();
    }
    bounds
        .iter()
        .enumerate()
        .filter_map(|(index, bound)| {
            let start = contig_rank(&bound.start_contig);
            let end = contig_rank(&bound.end_contig);
            // An unranked endpoint may still contain requested rows. Keep the
            // part; `row_requested` drops contigs the caller did not name.
            let overlaps = match (start, end) {
                (Some(start), Some(end)) => {
                    let (lo, hi) = if start <= end {
                        (start, end)
                    } else {
                        (end, start)
                    };
                    requested
                        .iter()
                        .any(|rank| *rank == start || *rank == end || (*rank > lo && *rank < hi))
                }
                _ => true,
            };
            overlaps.then_some(index)
        })
        .collect()
}

/// `1` and `chr1` are the same chromosome. An unknown name does not match.
pub(crate) fn contig_requested(name: &str, requested: &[String]) -> bool {
    let Some(rank) = contig_rank(name) else {
        return false;
    };
    requested.iter().any(|item| contig_rank(item) == Some(rank))
}

/// `chr1`..`chr22` then `chrX`. Unknown names, including `Y` and `M`, are
/// not a rank. [`parts_overlapping`] keeps a part with an unranked endpoint
/// so those rows can still be filtered by the caller.
fn contig_rank(name: &str) -> Option<u8> {
    let bare = name.strip_prefix("chr").unwrap_or(name);
    if bare.eq_ignore_ascii_case("X") {
        return Some(22);
    }
    let n: u8 = bare.parse().ok()?;
    (1..=22).contains(&n).then_some(n - 1)
}

fn expect_str(value: &Value, field: &str, expected: &str) -> Result<(), HailError> {
    let found = expect_str_value(value, field)?;
    if found != expected {
        return Err(mismatch(expected.to_string(), found));
    }
    Ok(())
}

fn expect_str_value(value: &Value, field: &str) -> Result<String, HailError> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| mismatch(field.to_string(), "missing".into()))
}

fn expect_i64(value: &Value, field: &str) -> Result<i64, HailError> {
    value
        .get(field)
        .and_then(Value::as_i64)
        .ok_or_else(|| mismatch(field.to_string(), "missing".into()))
}

fn mismatch(expected: String, found: String) -> HailError {
    HailError::SpecMismatch { expected, found }
}
