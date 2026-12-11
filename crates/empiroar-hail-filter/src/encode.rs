//! Test-only encoder for one synthetic part. Not a general Hail writer.
//!
//! Layout matches the reader: a blocking window of raw bytes is wrapped as
//! `i32le uncompressed_len` + raw bytes, then zstd-wrapped as
//! `i32le decompressed_len` + zstd(those bytes), then an outer stream block.

use crate::decode::{DecodedRow, HailGlobals, BLOCK_SIZE};
use crate::spec::TableLayout;

#[cfg(test)]
pub fn encode_rows(rows: &[DecodedRow]) -> Vec<u8> {
    encode_rows_layout(rows, TableLayout::Ancestry)
}

pub fn encode_rows_layout(rows: &[DecodedRow], layout: TableLayout) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in rows {
        raw.push(1);
        write_row(&mut raw, row, layout);
    }
    raw.push(0);
    wrap_raw(&raw)
}

#[cfg(test)]
pub fn encode_globals(globals: &HailGlobals) -> Vec<u8> {
    encode_globals_layout(globals, TableLayout::Ancestry)
}

pub fn encode_globals_layout(globals: &HailGlobals, layout: TableLayout) -> Vec<u8> {
    let mut raw = Vec::new();
    raw.push(1);
    match layout {
        TableLayout::Ancestry => {
            write_f64(
                &mut raw,
                globals.heritability.expect("ancestry heritability"),
            );
            write_binary(&mut raw, globals.saige_version.as_bytes());
            write_binary(&mut raw, globals.inv_normalized.as_bytes());
            write_i32(&mut raw, globals.n_cases.expect("ancestry n_cases"));
            write_i32(&mut raw, globals.n_controls.expect("ancestry n_controls"));
            write_i32(&mut raw, globals.n.expect("ancestry n"));
        }
        TableLayout::Meta => {
            // Bits are N, N_controls, N_cases. The per-ancestry arrays are
            // empty: the synthetic table only needs the pooled scalars.
            let flags = [
                globals.n.is_none(),
                globals.n_controls.is_none(),
                globals.n_cases.is_none(),
            ];
            write_missingness(&mut raw, &flags);
            write_i32(&mut raw, 0);
            let phenoname = globals
                .phenoname
                .as_deref()
                .expect("META globals phenoname");
            write_binary(&mut raw, phenoname.as_bytes());
            for _ in 0..4 {
                write_i32(&mut raw, 0);
            }
            if let Some(n) = globals.n {
                write_i32(&mut raw, n);
            }
            if let Some(n_controls) = globals.n_controls {
                write_i32(&mut raw, n_controls);
            }
            if let Some(n_cases) = globals.n_cases {
                write_i32(&mut raw, n_cases);
            }
        }
    }
    raw.push(0);
    wrap_raw(&raw)
}

fn write_row(out: &mut Vec<u8>, row: &DecodedRow, layout: TableLayout) {
    match layout {
        TableLayout::Ancestry => write_ancestry_row(out, row),
        TableLayout::Meta => write_meta_row(out, row),
    }
}

fn write_locus(out: &mut Vec<u8>, row: &DecodedRow) {
    let contig = row.contig.as_deref().expect("locus contig present");
    let position = row.position.expect("locus position present");
    write_binary(out, contig.as_bytes());
    write_i32(out, position);
}

fn write_alleles(out: &mut Vec<u8>, row: &DecodedRow) {
    write_i32(out, 2);
    // Both allele elements are present: missingness byte is 0.
    out.push(0);
    write_binary(out, row.ref_allele.as_bytes());
    write_binary(out, row.alt_allele.as_bytes());
}

fn write_ancestry_row(out: &mut Vec<u8>, row: &DecodedRow) {
    // Bit value 1 means absent. Bit 0 is locus. Bits 1..16 are CHR through
    // AF_ctrl. Required phenoname is not a bit.
    let locus_missing = row.contig.is_none() && row.position.is_none();
    let flags = [
        locus_missing,
        row.chr.is_none(),
        row.pos.is_none(),
        row.marker_id.is_none(),
        row.ac.is_none(),
        row.af.is_none(),
        row.missing_rate.is_none(),
        row.beta.is_none(),
        row.se.is_none(),
        row.tstat.is_none(),
        row.var.is_none(),
        row.pvalue.is_none(),
        row.pvalue_log10.is_none(),
        row.pvalue_na.is_none(),
        row.is_spa.is_none(),
        row.af_case.is_none(),
        row.af_ctrl.is_none(),
    ];
    debug_assert_eq!(flags.len(), TableLayout::Ancestry.row_optional());
    write_missingness(out, &flags);
    if !locus_missing {
        write_locus(out, row);
    }
    write_alleles(out, row);
    write_binary(out, row.phenoname.as_bytes());
    if let Some(chr) = &row.chr {
        write_binary(out, chr.as_bytes());
    }
    if let Some(pos) = row.pos {
        write_i32(out, pos);
    }
    if let Some(marker_id) = &row.marker_id {
        write_binary(out, marker_id.as_bytes());
    }
    if let Some(ac) = row.ac {
        write_i32(out, i32::try_from(ac).expect("ancestry AC fits i32"));
    }
    for value in [
        row.af,
        row.missing_rate,
        row.beta,
        row.se,
        row.tstat,
        row.var,
        row.pvalue,
        row.pvalue_log10,
        row.pvalue_na,
    ] {
        if let Some(value) = value {
            write_f64(out, value);
        }
    }
    if let Some(is_spa) = row.is_spa {
        out.push(u8::from(is_spa));
    }
    for value in [row.af_case, row.af_ctrl] {
        if let Some(value) = value {
            write_f64(out, value);
        }
    }
}

fn write_meta_row(out: &mut Vec<u8>, row: &DecodedRow) {
    // Bit 0 is locus. Bits 1..7 are Het_Q, AC_Allele2, AC_case, AC_ctrl,
    // AF_Allele2, CHR, POS. BETA, SE, and the three p-value fields are required.
    let locus_missing = row.contig.is_none() && row.position.is_none();
    let flags = [
        locus_missing,
        row.het_q.is_none(),
        row.ac.is_none(),
        row.ac_case.is_none(),
        row.ac_ctrl.is_none(),
        row.af.is_none(),
        row.chr.is_none(),
        row.pos.is_none(),
    ];
    debug_assert_eq!(flags.len(), TableLayout::Meta.row_optional());
    write_missingness(out, &flags);
    if !locus_missing {
        write_locus(out, row);
    }
    write_alleles(out, row);
    write_f64(out, row.beta.expect("META BETA"));
    write_f64(out, row.se.expect("META SE"));
    if let Some(het_q) = row.het_q {
        write_f64(out, het_q);
    }
    if let Some(ac) = row.ac {
        write_i64(out, ac);
    }
    for value in [row.ac_case, row.ac_ctrl, row.af] {
        if let Some(value) = value {
            write_f64(out, value);
        }
    }
    write_f64(out, row.pvalue_log.expect("META Pvalue_log"));
    write_f64(out, row.pvalue.expect("META Pvalue"));
    write_f64(out, row.pvalue_log10.expect("META Pvalue_log10"));
    if let Some(chr) = &row.chr {
        write_binary(out, chr.as_bytes());
    }
    if let Some(pos) = row.pos {
        write_i32(out, pos);
    }
}

fn write_missingness(out: &mut Vec<u8>, flags: &[bool]) {
    let n_bytes = flags.len().div_ceil(8);
    for byte_index in 0..n_bytes {
        let mut byte = 0u8;
        for bit in 0..8 {
            let index = byte_index * 8 + bit;
            if flags.get(index).copied().unwrap_or(false) {
                byte |= 1 << bit;
            }
        }
        out.push(byte);
    }
}

#[cfg(test)]
pub fn wrap_block_for_test(raw: &[u8]) -> Vec<u8> {
    wrap_raw(raw)
}

fn wrap_raw(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in raw.chunks(BLOCK_SIZE) {
        let compressed = zstd::bulk::compress(chunk, 1).expect("zstd compress");
        let mut zstd_payload = Vec::with_capacity(4 + compressed.len());
        zstd_payload.extend_from_slice(&(chunk.len() as i32).to_le_bytes());
        zstd_payload.extend_from_slice(&compressed);
        out.extend_from_slice(&(zstd_payload.len() as i32).to_le_bytes());
        out.extend_from_slice(&zstd_payload);
    }
    out
}

fn write_i32(out: &mut Vec<u8>, value: i32) {
    write_leb(out, u64::from(value as u32));
}

fn write_i64(out: &mut Vec<u8>, value: i64) {
    write_leb(out, value as u64);
}

fn write_leb(out: &mut Vec<u8>, mut x: u64) {
    loop {
        let mut byte = (x & 0x7f) as u8;
        x >>= 7;
        if x != 0 {
            byte |= 0x80;
            out.push(byte);
        } else {
            out.push(byte);
            break;
        }
    }
}

fn write_f64(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_binary(out: &mut Vec<u8>, bytes: &[u8]) {
    write_i32(out, bytes.len() as i32);
    out.extend_from_slice(bytes);
}
