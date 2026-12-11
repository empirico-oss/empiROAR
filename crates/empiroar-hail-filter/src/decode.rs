use crate::error::HailError;
use crate::spec::TableLayout;

pub const BLOCK_SIZE: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Marker {
    Present,
    End,
}

/// `4 + Zstd.compressBound(blockSize)`, matching `ZstdInputBlockBuffer`.
fn zstd_bound() -> usize {
    4 + zstd::zstd_safe::compress_bound(BLOCK_SIZE)
}

/// One decoded SAIGE row. Strings are owned because a part buffer is reused.
///
/// Optional fields match the pinned row etype: a type with no leading `+` is
/// absent when its missingness bit is set. `alleles` are required.
/// Ancestry `phenoname` is a required row field. META leaves it empty here;
/// the run owner fills it from globals before any filter. `contig` and
/// `position` are present only when `locus` is.
///
/// Fields the other layout does not carry stay `None`. META has no
/// `MarkerID`, `MissingRate`, `Tstat`, `var`, `p.value.NA`, `Is.SPA`,
/// `AF_case`, or `AF_ctrl`. Ancestry has no `Het_Q`, `AC_case`, `AC_ctrl`,
/// or `Pvalue_log`. `ac` is `i32` on ancestry and `i64` on META; the value
/// is the Hail integer, not a downcast.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedRow {
    pub contig: Option<String>,
    pub position: Option<i32>,
    pub ref_allele: String,
    pub alt_allele: String,
    pub phenoname: String,
    pub chr: Option<String>,
    pub pos: Option<i32>,
    pub marker_id: Option<String>,
    pub ac: Option<i64>,
    pub af: Option<f64>,
    pub missing_rate: Option<f64>,
    pub beta: Option<f64>,
    pub se: Option<f64>,
    pub tstat: Option<f64>,
    pub var: Option<f64>,
    pub pvalue: Option<f64>,
    pub pvalue_log10: Option<f64>,
    pub pvalue_na: Option<f64>,
    pub is_spa: Option<bool>,
    pub af_case: Option<f64>,
    pub af_ctrl: Option<f64>,
    pub het_q: Option<f64>,
    pub ac_case: Option<f64>,
    pub ac_ctrl: Option<f64>,
    pub pvalue_log: Option<f64>,
}

/// Globals struct for the pinned SAIGE table.
///
/// Ancestry carries one required SAIGE struct and leaves `phenoname` as
/// `None`. META carries required `phenoname` plus optional pooled counts.
/// A missing META `N`, `N_cases`, or `N_controls` stays `None`; it is not
/// filled from the per-ancestry arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct HailGlobals {
    pub heritability: Option<f64>,
    pub saige_version: String,
    pub inv_normalized: String,
    pub n_cases: Option<i32>,
    pub n_controls: Option<i32>,
    pub n: Option<i32>,
    pub phenoname: Option<String>,
}

/// Reusable 64KiB window plus a zstd scratch buffer.
pub struct PartDecoder {
    window: Vec<u8>,
    /// Stream-block scratch. Zstd's compress bound exceeds the 64KiB window.
    compressed: Vec<u8>,
    end: usize,
    off: usize,
}

impl PartDecoder {
    pub fn new() -> Self {
        Self {
            window: vec![0; BLOCK_SIZE],
            compressed: vec![0; zstd_bound()],
            end: 0,
            off: 0,
        }
    }

    pub fn decode_part(
        &mut self,
        bytes: &[u8],
        layout: TableLayout,
    ) -> Result<Vec<DecodedRow>, HailError> {
        let mut cursor = StreamCursor { bytes, pos: 0 };
        self.end = 0;
        self.off = 0;
        let mut rows = Vec::new();
        loop {
            match self.read_marker(&mut cursor)? {
                Marker::End => break,
                Marker::Present => rows.push(self.read_row(&mut cursor, layout)?),
            }
        }
        Ok(rows)
    }

    pub fn decode_globals(
        &mut self,
        bytes: &[u8],
        layout: TableLayout,
    ) -> Result<HailGlobals, HailError> {
        let mut cursor = StreamCursor { bytes, pos: 0 };
        self.end = 0;
        self.off = 0;
        if self.read_marker(&mut cursor)? != Marker::Present {
            return Err(HailError::TruncatedPart);
        }
        let globals = self.read_globals(&mut cursor, layout)?;
        if self.read_marker(&mut cursor)? != Marker::End {
            return Err(HailError::TruncatedPart);
        }
        Ok(globals)
    }

    /// `1` starts a value. `0` ends the part. EOF while expecting either is
    /// truncated, not a clean end. A byte other than `0` or `1` is an error.
    fn read_marker(&mut self, cursor: &mut StreamCursor<'_>) -> Result<Marker, HailError> {
        match self.read_byte(cursor) {
            Ok(1) => Ok(Marker::Present),
            Ok(0) => Ok(Marker::End),
            Ok(found) => Err(HailError::BadMarker { found }),
            Err(HailError::TruncatedPart) => Err(HailError::TruncatedPart),
            Err(err) => Err(err),
        }
    }

    fn read_row(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        layout: TableLayout,
    ) -> Result<DecodedRow, HailError> {
        match layout {
            TableLayout::Ancestry => self.read_ancestry_row(cursor),
            TableLayout::Meta => self.read_meta_row(cursor),
        }
    }

    fn read_ancestry_row(
        &mut self,
        cursor: &mut StreamCursor<'_>,
    ) -> Result<DecodedRow, HailError> {
        // Bit 0 is locus. Bits 1..16 are CHR through AF_ctrl. Required
        // alleles and phenoname are not in the bitmap.
        let missing = self.read_missingness(cursor, TableLayout::Ancestry.row_optional())?;
        let (contig, position) = self.read_locus(cursor, missing[0])?;
        let (ref_allele, alt_allele) = self.read_alleles(cursor)?;
        let phenoname = self.read_binary(cursor)?;
        let chr = self.read_optional_binary(cursor, missing[1])?;
        let pos = self.read_optional_i32(cursor, missing[2])?;
        let marker_id = self.read_optional_binary(cursor, missing[3])?;
        let ac = self.read_optional_i32(cursor, missing[4])?.map(i64::from);
        let af = self.read_optional_f64(cursor, missing[5])?;
        let missing_rate = self.read_optional_f64(cursor, missing[6])?;
        let beta = self.read_optional_f64(cursor, missing[7])?;
        let se = self.read_optional_f64(cursor, missing[8])?;
        let tstat = self.read_optional_f64(cursor, missing[9])?;
        let var = self.read_optional_f64(cursor, missing[10])?;
        let pvalue = self.read_optional_f64(cursor, missing[11])?;
        let pvalue_log10 = self.read_optional_f64(cursor, missing[12])?;
        let pvalue_na = self.read_optional_f64(cursor, missing[13])?;
        let is_spa = self.read_optional_bool(cursor, missing[14])?;
        let af_case = self.read_optional_f64(cursor, missing[15])?;
        let af_ctrl = self.read_optional_f64(cursor, missing[16])?;
        Ok(DecodedRow {
            contig,
            position,
            ref_allele,
            alt_allele,
            phenoname,
            chr,
            pos,
            marker_id,
            ac,
            af,
            missing_rate,
            beta,
            se,
            tstat,
            var,
            pvalue,
            pvalue_log10,
            pvalue_na,
            is_spa,
            af_case,
            af_ctrl,
            het_q: None,
            ac_case: None,
            ac_ctrl: None,
            pvalue_log: None,
        })
    }

    fn read_meta_row(&mut self, cursor: &mut StreamCursor<'_>) -> Result<DecodedRow, HailError> {
        // Bit 0 is locus. Bits 1..7 are Het_Q, AC_Allele2, AC_case, AC_ctrl,
        // AF_Allele2, CHR, POS. BETA, SE, and the three p-value fields are
        // required and are not bits.
        let missing = self.read_missingness(cursor, TableLayout::Meta.row_optional())?;
        let (contig, position) = self.read_locus(cursor, missing[0])?;
        let (ref_allele, alt_allele) = self.read_alleles(cursor)?;
        let beta = Some(self.read_f64(cursor)?);
        let se = Some(self.read_f64(cursor)?);
        let het_q = self.read_optional_f64(cursor, missing[1])?;
        let ac = self.read_optional_i64(cursor, missing[2])?;
        let ac_case = self.read_optional_f64(cursor, missing[3])?;
        let ac_ctrl = self.read_optional_f64(cursor, missing[4])?;
        let af = self.read_optional_f64(cursor, missing[5])?;
        let pvalue_log = Some(self.read_f64(cursor)?);
        let pvalue = Some(self.read_f64(cursor)?);
        let pvalue_log10 = Some(self.read_f64(cursor)?);
        let chr = self.read_optional_binary(cursor, missing[6])?;
        let pos = self.read_optional_i32(cursor, missing[7])?;
        Ok(DecodedRow {
            contig,
            position,
            ref_allele,
            alt_allele,
            phenoname: String::new(),
            chr,
            pos,
            marker_id: None,
            ac,
            af,
            missing_rate: None,
            beta,
            se,
            tstat: None,
            var: None,
            pvalue,
            pvalue_log10,
            pvalue_na: None,
            is_spa: None,
            af_case: None,
            af_ctrl: None,
            het_q,
            ac_case,
            ac_ctrl,
            pvalue_log,
        })
    }

    fn read_locus(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<(Option<String>, Option<i32>), HailError> {
        if missing {
            return Ok((None, None));
        }
        // Nested locus members are both required: no inner bitmap.
        Ok((
            Some(self.read_binary(cursor)?),
            Some(self.read_i32(cursor)?),
        ))
    }

    fn read_globals(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        layout: TableLayout,
    ) -> Result<HailGlobals, HailError> {
        match layout {
            TableLayout::Ancestry => self.read_ancestry_globals(cursor),
            TableLayout::Meta => self.read_meta_globals(cursor),
        }
    }

    fn read_ancestry_globals(
        &mut self,
        cursor: &mut StreamCursor<'_>,
    ) -> Result<HailGlobals, HailError> {
        // Every ancestry globals field is required. No missingness bitmap.
        Ok(HailGlobals {
            heritability: Some(self.read_f64(cursor)?),
            saige_version: self.read_binary(cursor)?,
            inv_normalized: self.read_binary(cursor)?,
            n_cases: Some(self.read_i32(cursor)?),
            n_controls: Some(self.read_i32(cursor)?),
            n: Some(self.read_i32(cursor)?),
            phenoname: None,
        })
    }

    fn read_meta_globals(
        &mut self,
        cursor: &mut StreamCursor<'_>,
    ) -> Result<HailGlobals, HailError> {
        // Bits are N, N_controls, N_cases. The arrays and phenoname are required.
        let missing = self.read_missingness(cursor, 3)?;
        // Per-ancestry arrays are not copied onto the row. The pooled
        // scalars below are what `n`, `n_cases`, and `n_controls` write.
        self.skip_optional_binary_array(cursor)?;
        let phenoname = self.read_binary(cursor)?;
        self.skip_optional_i32_array(cursor)?;
        self.skip_optional_i32_array(cursor)?;
        self.skip_optional_f64_array(cursor)?;
        self.skip_optional_i32_array(cursor)?;
        Ok(HailGlobals {
            heritability: None,
            saige_version: String::new(),
            inv_normalized: String::new(),
            n: self.read_optional_i32(cursor, missing[0])?,
            n_controls: self.read_optional_i32(cursor, missing[1])?,
            n_cases: self.read_optional_i32(cursor, missing[2])?,
            phenoname: Some(phenoname),
        })
    }

    fn skip_optional_binary_array(
        &mut self,
        cursor: &mut StreamCursor<'_>,
    ) -> Result<(), HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len < 0 {
            return Err(HailError::BadLeb128);
        }
        let missing = self.read_missingness(cursor, len as usize)?;
        for absent in missing {
            if !absent {
                self.skip_binary(cursor)?;
            }
        }
        Ok(())
    }

    fn skip_optional_i32_array(&mut self, cursor: &mut StreamCursor<'_>) -> Result<(), HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len < 0 {
            return Err(HailError::BadLeb128);
        }
        let missing = self.read_missingness(cursor, len as usize)?;
        for absent in missing {
            if !absent {
                self.read_i32(cursor)?;
            }
        }
        Ok(())
    }

    fn skip_optional_f64_array(&mut self, cursor: &mut StreamCursor<'_>) -> Result<(), HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len < 0 {
            return Err(HailError::BadLeb128);
        }
        let missing = self.read_missingness(cursor, len as usize)?;
        for absent in missing {
            if !absent {
                self.read_f64(cursor)?;
            }
        }
        Ok(())
    }

    fn skip_binary(&mut self, cursor: &mut StreamCursor<'_>) -> Result<(), HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len < 0 {
            return Err(HailError::BadLeb128);
        }
        let mut buf = vec![0u8; len as usize];
        self.read_bytes(cursor, &mut buf)
    }

    /// Packed missingness bitmap. Bit 1 means missing. The first optional
    /// field is bit 0 of byte 0.
    fn read_missingness(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        n_optional: usize,
    ) -> Result<Vec<bool>, HailError> {
        let n_bytes = n_optional.div_ceil(8);
        let mut bytes = vec![0u8; n_bytes];
        if n_bytes > 0 {
            self.read_bytes(cursor, &mut bytes)?;
        }
        let mut missing = vec![false; n_optional];
        for (index, flag) in missing.iter_mut().enumerate() {
            *flag = bytes[index / 8] & (1 << (index % 8)) != 0;
        }
        Ok(missing)
    }

    fn read_alleles(
        &mut self,
        cursor: &mut StreamCursor<'_>,
    ) -> Result<(String, String), HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len != 2 {
            return Err(HailError::AlleleCount {
                found: i64::from(len),
            });
        }
        // Element type is optional `EBinary`: `ceil(n/8)` missingness bytes,
        // then only the present elements. A missing element is not skipped.
        let element_missing = self.read_missingness(cursor, 2)?;
        if element_missing.iter().any(|missing| *missing) {
            return Err(HailError::AlleleCount { found: 2 });
        }
        Ok((self.read_binary(cursor)?, self.read_binary(cursor)?))
    }

    fn read_optional_binary(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<Option<String>, HailError> {
        if missing {
            Ok(None)
        } else {
            Ok(Some(self.read_binary(cursor)?))
        }
    }

    fn read_optional_i32(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<Option<i32>, HailError> {
        if missing {
            Ok(None)
        } else {
            Ok(Some(self.read_i32(cursor)?))
        }
    }

    fn read_optional_i64(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<Option<i64>, HailError> {
        if missing {
            Ok(None)
        } else {
            Ok(Some(self.read_i64(cursor)?))
        }
    }

    fn read_optional_f64(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<Option<f64>, HailError> {
        if missing {
            Ok(None)
        } else {
            Ok(Some(self.read_f64(cursor)?))
        }
    }

    fn read_optional_bool(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        missing: bool,
    ) -> Result<Option<bool>, HailError> {
        if missing {
            Ok(None)
        } else {
            Ok(Some(self.read_bool(cursor)?))
        }
    }

    fn read_binary(&mut self, cursor: &mut StreamCursor<'_>) -> Result<String, HailError> {
        let len = self.read_leb128_i32(cursor)?;
        if len < 0 {
            return Err(HailError::BadLeb128);
        }
        let mut buf = vec![0u8; len as usize];
        self.read_bytes(cursor, &mut buf)?;
        String::from_utf8(buf).map_err(|err| HailError::Arrow(err.to_string()))
    }

    fn read_bool(&mut self, cursor: &mut StreamCursor<'_>) -> Result<bool, HailError> {
        Ok(self.read_byte(cursor)? != 0)
    }

    fn read_i32(&mut self, cursor: &mut StreamCursor<'_>) -> Result<i32, HailError> {
        self.read_leb128_i32(cursor)
    }

    /// LEB128-wrapped `EInt64`. The outer buffer is `LEB128BufferSpec`, so
    /// `readLong` is a varint, not eight little-endian bytes.
    fn read_i64(&mut self, cursor: &mut StreamCursor<'_>) -> Result<i64, HailError> {
        self.read_leb128_i64(cursor)
    }

    fn read_f64(&mut self, cursor: &mut StreamCursor<'_>) -> Result<f64, HailError> {
        let mut buf = [0u8; 8];
        self.ensure(cursor, 8)?;
        buf.copy_from_slice(&self.window[self.off..self.off + 8]);
        self.off += 8;
        Ok(f64::from_le_bytes(buf))
    }

    fn read_byte(&mut self, cursor: &mut StreamCursor<'_>) -> Result<u8, HailError> {
        if self.off == self.end {
            self.refill(cursor)?;
        }
        if self.off >= self.end {
            return Err(HailError::TruncatedPart);
        }
        let byte = self.window[self.off];
        self.off += 1;
        Ok(byte)
    }

    fn read_bytes(
        &mut self,
        cursor: &mut StreamCursor<'_>,
        dest: &mut [u8],
    ) -> Result<(), HailError> {
        let mut written = 0;
        while written < dest.len() {
            if self.off == self.end {
                self.refill(cursor)?;
            }
            let n = (self.end - self.off).min(dest.len() - written);
            if n == 0 {
                return Err(HailError::TruncatedPart);
            }
            dest[written..written + n].copy_from_slice(&self.window[self.off..self.off + n]);
            self.off += n;
            written += n;
        }
        Ok(())
    }

    /// Unsigned LEB128, then the low 32 bits as a signed `i32`.
    ///
    /// Hail's `readInt` accumulates into a 32-bit int and wraps. A length of
    /// `0xF000_0000` becomes negative and is rejected by the binary reader; an
    /// Int32 field of `-268435456` is legal and uses the same decoder. The
    /// 5th-byte check still rejects a value that does not fit in `u32`.
    fn read_leb128_i32(&mut self, cursor: &mut StreamCursor<'_>) -> Result<i32, HailError> {
        let mut b = self.read_byte(cursor)?;
        let mut x: u32 = u32::from(b & 0x7f);
        let mut shift = 7;
        while b & 0x80 != 0 {
            if shift >= 32 {
                return Err(HailError::BadLeb128);
            }
            b = self.read_byte(cursor)?;
            let bits = u32::from(b & 0x7f);
            if shift == 28 && bits > 0x0f {
                return Err(HailError::BadLeb128);
            }
            x |= bits << shift;
            shift += 7;
        }
        Ok(x as i32)
    }

    /// Unsigned LEB128, then the low 64 bits as a signed `i64`.
    ///
    /// Hail's `readVarintLong` accumulates into a 64-bit long. A 10th byte
    /// whose payload does not fit in the remaining bits is rejected.
    fn read_leb128_i64(&mut self, cursor: &mut StreamCursor<'_>) -> Result<i64, HailError> {
        let mut b = self.read_byte(cursor)?;
        let mut x: u64 = u64::from(b & 0x7f);
        let mut shift = 7;
        while b & 0x80 != 0 {
            if shift >= 64 {
                return Err(HailError::BadLeb128);
            }
            b = self.read_byte(cursor)?;
            let bits = u64::from(b & 0x7f);
            if shift == 63 && bits > 1 {
                return Err(HailError::BadLeb128);
            }
            x |= bits << shift;
            shift += 7;
        }
        Ok(x as i64)
    }

    fn ensure(&mut self, cursor: &mut StreamCursor<'_>, n: usize) -> Result<(), HailError> {
        if self.off == self.end {
            self.refill(cursor)?;
        }
        if self.off + n > self.end {
            return Err(HailError::TruncatedPart);
        }
        Ok(())
    }

    fn refill(&mut self, cursor: &mut StreamCursor<'_>) -> Result<(), HailError> {
        let len = read_zstd_block(cursor, &mut self.compressed, &mut self.window)?;
        self.end = len;
        self.off = 0;
        if len == 0 {
            return Err(HailError::TruncatedPart);
        }
        Ok(())
    }
}

impl Default for PartDecoder {
    fn default() -> Self {
        Self::new()
    }
}

struct StreamCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

/// One stream block: `i32le` length, then that many raw bytes. Length 0 at a
/// clean boundary is EOF. A partial length or payload is truncated.
fn read_stream_block(cursor: &mut StreamCursor<'_>, dest: &mut [u8]) -> Result<usize, HailError> {
    if cursor.pos == cursor.bytes.len() {
        return Err(HailError::TruncatedPart);
    }
    if cursor.pos + 4 > cursor.bytes.len() {
        return Err(HailError::TruncatedPart);
    }
    let len = i32::from_le_bytes(cursor.bytes[cursor.pos..cursor.pos + 4].try_into().unwrap());
    cursor.pos += 4;
    if len < 0 || len as usize > dest.len() {
        return Err(HailError::TruncatedPart);
    }
    let len = len as usize;
    if cursor.pos + len > cursor.bytes.len() {
        return Err(HailError::TruncatedPart);
    }
    dest[..len].copy_from_slice(&cursor.bytes[cursor.pos..cursor.pos + len]);
    cursor.pos += len;
    Ok(len)
}

fn read_zstd_block(
    cursor: &mut StreamCursor<'_>,
    compressed: &mut [u8],
    window: &mut [u8],
) -> Result<usize, HailError> {
    let block_len = read_stream_block(cursor, compressed)?;
    if block_len < 4 {
        return Err(HailError::Zstd(
            "block shorter than decompressed length".into(),
        ));
    }
    let decomp_len = i32::from_le_bytes(compressed[..4].try_into().unwrap());
    if decomp_len < 0 || decomp_len as usize > BLOCK_SIZE {
        return Err(HailError::Zstd(format!("decompressed_len {decomp_len}")));
    }
    let comp = &compressed[4..block_len];
    let written = zstd::bulk::decompress_to_buffer(comp, &mut window[..decomp_len as usize])
        .map_err(|err| HailError::Zstd(err.to_string()))?;
    if written != decomp_len as usize {
        return Err(HailError::Zstd(format!(
            "output {written} != decompressed_len {decomp_len}"
        )));
    }
    Ok(written)
}

pub fn decode_globals(bytes: &[u8], layout: TableLayout) -> Result<HailGlobals, HailError> {
    PartDecoder::new().decode_globals(bytes, layout)
}
