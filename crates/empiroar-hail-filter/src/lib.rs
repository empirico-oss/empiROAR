//! Hail 0.2 row and globals codec for the pinned SAIGE table layout.
//!
//! Decodes `LEB128 → Blocking(65536) → Zstd(65536) → StreamBlock` parts into
//! owned rows and a subset of the GWAS physical schema. Not a general Hail reader.

mod decode;
#[cfg(test)]
mod encode;
mod error;
mod gwas_keys;
mod list;
mod run;
mod schema;
mod spec;
mod where_eval;

pub use decode::{decode_globals, PartDecoder};
pub use error::HailError;
pub use list::{MissingTable, SelectedTable, TableListing};
pub use run::{
    parse_hit_thresholds, run_hail_filter, HailFilterRequest, HailFilterSummary, TableFunnel,
    TableGlobals, HAIL_FILTER_RUN,
};
pub use schema::{
    column_map_json, mac_of, mapped_physical_schema, passes_mac, rows_to_batch, rows_to_batch_with,
    DEFAULT_HIT_THRESHOLDS, DEFAULT_MAC_MIN, SCAN_BATCH_ROWS,
};
pub use spec::{
    check_globals_spec, check_row_spec, check_table_spec, partition_bounds, parts_overlapping,
    RangeBound, TableIdentity, TableLayout,
};

pub use decode::{DecodedRow, HailGlobals};

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Float64Array, UInt32Array};
    use flate2::read::GzDecoder;
    use serde_json::Value;
    use std::io::Read;
    use std::path::PathBuf;

    const ROW_ETYPE: &str = "+EBaseStruct{locus:EBaseStruct{contig:+EBinary,position:+EInt32},alleles:+EArray[EBinary],phenoname:+EBinary,CHR:EBinary,POS:EInt32,MarkerID:EBinary,AC_Allele2:EInt32,AF_Allele2:EFloat64,MissingRate:EFloat64,BETA:EFloat64,SE:EFloat64,Tstat:EFloat64,var:EFloat64,Pvalue:EFloat64,Pvalue_log10:EFloat64,`p.value.NA`:EFloat64,`Is.SPA`:EBoolean,AF_case:EFloat64,AF_ctrl:EFloat64}";

    fn fixture(name: &str) -> Value {
        fixture_at(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(name),
        )
    }

    fn fixture_at(path: &std::path::Path) -> Value {
        let file = std::fs::File::open(path).expect("fixture");
        let mut text = String::new();
        GzDecoder::new(file)
            .read_to_string(&mut text)
            .expect("gunzip");
        serde_json::from_str(&text).expect("json")
    }

    fn write_test_i32(out: &mut Vec<u8>, value: i32) {
        let mut x = value as u32;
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

    fn write_test_binary(out: &mut Vec<u8>, bytes: &[u8]) {
        write_test_i32(out, bytes.len() as i32);
        out.extend_from_slice(bytes);
    }

    fn sample_row(marker: String, pvalue: f64) -> DecodedRow {
        DecodedRow {
            contig: Some("chr1".into()),
            position: Some(70_612),
            ref_allele: "T".into(),
            alt_allele: "C".into(),
            phenoname: "1740555".into(),
            chr: Some("chr1".into()),
            pos: Some(70_612),
            marker_id: Some(marker),
            ac: Some(12),
            af: Some(0.01),
            missing_rate: Some(0.0),
            beta: Some(-0.25),
            se: Some(0.1),
            tstat: Some(1.5),
            var: Some(0.02),
            pvalue: Some(pvalue),
            pvalue_log10: Some(3.0),
            pvalue_na: Some(0.0),
            is_spa: Some(true),
            af_case: Some(0.02),
            af_ctrl: Some(0.005),
            het_q: None,
            ac_case: None,
            ac_ctrl: None,
            pvalue_log: None,
        }
    }

    #[test]
    fn fixture_specs_are_accepted() {
        let table = fixture("table.json.gz");
        let identity = check_table_spec(&table).expect("table");
        assert_eq!(identity.file_version, 67_328);
        assert!(identity.hail_version.starts_with("0.2."));
        let layout = check_row_spec(&fixture("rows.json.gz")).expect("rows");
        assert_eq!(layout, TableLayout::Ancestry);
        check_globals_spec(&fixture("globals.json.gz"), layout).expect("globals");
    }

    #[test]
    fn file_version_and_etype_mismatch_are_rejected() {
        let mut table = fixture("table.json.gz");
        table["file_version"] = serde_json::json!(1);
        assert!(check_table_spec(&table).is_err());

        let mut rows = fixture("rows.json.gz");
        let etype = rows["_codecSpec"]["_eType"].as_str().unwrap().to_string();
        assert_eq!(etype, ROW_ETYPE);
        let broken = etype.replacen('+', "", 1);
        assert_ne!(broken, ROW_ETYPE);
        rows["_codecSpec"]["_eType"] = Value::String(broken);
        assert!(check_row_spec(&rows).is_err());
    }

    #[test]
    fn negative_int32_that_needs_five_leb128_bytes_round_trips() {
        let mut row = sample_row("rs-neg".into(), 1e-9);
        row.position = Some(-268_435_456);
        let bytes = encode::encode_rows(std::slice::from_ref(&row));
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Ancestry)
            .expect("decode");
        assert_eq!(decoded, vec![row]);
    }

    #[test]
    fn synthetic_part_round_trips_including_cross_block_marker() {
        let marker = "M".repeat(65_536 + 32);
        let row = sample_row(marker.clone(), 1.5e-8);
        let bytes = encode::encode_rows(std::slice::from_ref(&row));
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Ancestry)
            .expect("decode");
        assert_eq!(decoded, vec![row]);

        let globals = HailGlobals {
            heritability: Some(0.42),
            saige_version: "1.1.6".into(),
            inv_normalized: "TRUE".into(),
            n_cases: Some(10),
            n_controls: Some(90),
            n: Some(100),
            phenoname: None,
        };
        let gbytes = encode::encode_globals(&globals);
        let decoded_g = decoder
            .decode_globals(&gbytes, TableLayout::Ancestry)
            .expect("globals");
        assert_eq!(decoded_g, globals);
    }

    /// An 8-bit META window written by hand, not by `encode_rows_layout`.
    /// Bit 1 (`Het_Q`) is missing. A 17-bit ancestry reader would consume
    /// `BETA` as part of the bitmap and fail to see the alleles.
    #[test]
    fn meta_eight_bit_window_decodes_int64_ac_and_a_missing_het_q() {
        let mut raw = Vec::new();
        raw.push(1);
        // 8 bits, one byte. Bit 1 (Het_Q) set.
        raw.push(0x02);
        write_test_binary(&mut raw, b"chrX");
        write_test_i32(&mut raw, 120_381_840);
        write_test_i32(&mut raw, 2);
        raw.push(0);
        write_test_binary(&mut raw, b"T");
        write_test_binary(&mut raw, b"C");
        raw.extend_from_slice(&(-1.04519_f64).to_le_bytes());
        raw.extend_from_slice(&5.28528_f64.to_le_bytes());
        // Het_Q omitted.
        write_test_i32(&mut raw, 1);
        raw.extend_from_slice(&0.0_f64.to_le_bytes());
        raw.extend_from_slice(&1.0_f64.to_le_bytes());
        raw.extend_from_slice(&2.433682e-6_f64.to_le_bytes());
        raw.extend_from_slice(&(-0.170507_f64).to_le_bytes());
        raw.extend_from_slice(&0.843237_f64.to_le_bytes());
        raw.extend_from_slice(&0.074050_f64.to_le_bytes());
        write_test_binary(&mut raw, b"chrX");
        write_test_i32(&mut raw, 120_381_840);
        raw.push(0);
        let bytes = encode::wrap_block_for_test(&raw);
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Meta)
            .expect("8-bit META window");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].phenoname, "");
        assert_eq!(decoded[0].contig.as_deref(), Some("chrX"));
        assert_eq!(decoded[0].position, Some(120_381_840));
        assert_eq!(decoded[0].ref_allele, "T");
        assert_eq!(decoded[0].alt_allele, "C");
        assert_eq!(decoded[0].chr.as_deref(), Some("chrX"));
        assert_eq!(decoded[0].pos, Some(120_381_840));
        assert_eq!(decoded[0].marker_id, None);
        assert_eq!(decoded[0].ac, Some(1));
        assert_eq!(decoded[0].het_q, None);
        assert_eq!(decoded[0].ac_case, Some(0.0));
        assert_eq!(decoded[0].ac_ctrl, Some(1.0));
        assert_eq!(decoded[0].af, Some(2.433682e-6));
        assert_eq!(decoded[0].pvalue, Some(0.843237));
        assert_eq!(decoded[0].pvalue_log, Some(-0.170507));
        assert_eq!(decoded[0].beta, Some(-1.04519));
        assert_eq!(decoded[0].missing_rate, None);
        assert_eq!(decoded[0].is_spa, None);
        assert_eq!(decoded[0].af_case, None);
    }

    /// META globals written by hand, not by `encode_globals_layout`.
    ///
    /// Each required `+EArray` of optional elements carries a length and a
    /// missingness bitmap even when every element is present. The first
    /// array has length 9 so the bitmap is two bytes. A reader that skips
    /// only the length, or that omits the bitmap, shifts `phenoname` and
    /// the pooled counts.
    #[test]
    fn meta_globals_skip_nonempty_optional_arrays_before_pooled_counts() {
        let mut raw = Vec::new();
        raw.push(1);
        // N, N_controls, N_cases all present.
        raw.push(0x00);
        // meta_ancestry: 9 present binaries. Bitmap is 2 bytes.
        write_test_i32(&mut raw, 9);
        raw.extend_from_slice(&[0x00, 0x00]);
        for name in [
            "AFR", "AMR", "EUR", "EAS", "MID", "SAS", "FIN", "ASJ", "OTH",
        ] {
            write_test_binary(&mut raw, name.as_bytes());
        }
        write_test_binary(&mut raw, b"1740555");
        // meta_n_cases: length 2, second element missing. Only the first payload.
        write_test_i32(&mut raw, 2);
        raw.push(0x02);
        write_test_i32(&mut raw, 823);
        // meta_n_controls: length 2, first element missing.
        write_test_i32(&mut raw, 2);
        raw.push(0x01);
        write_test_i32(&mut raw, 22_223);
        // meta_heritability: length 2, both present.
        write_test_i32(&mut raw, 2);
        raw.push(0x00);
        raw.extend_from_slice(&0.01935_f64.to_le_bytes());
        raw.extend_from_slice(&0.0_f64.to_le_bytes());
        // meta_N: length 0 still has a 0-byte bitmap.
        write_test_i32(&mut raw, 0);
        write_test_i32(&mut raw, 205_450);
        write_test_i32(&mut raw, 194_167);
        write_test_i32(&mut raw, 11_283);
        raw.push(0);

        let bytes = encode::wrap_block_for_test(&raw);
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_globals(&bytes, TableLayout::Meta)
            .expect("hand-built META globals");
        assert_eq!(decoded.phenoname.as_deref(), Some("1740555"));
        assert_eq!(decoded.n, Some(205_450));
        assert_eq!(decoded.n_controls, Some(194_167));
        assert_eq!(decoded.n_cases, Some(11_283));
        assert_eq!(decoded.heritability, None);
    }

    /// A missing pooled scalar stays missing. The skipped `meta_*` arrays are
    /// not summed into `N`, `N_controls`, or `N_cases`.
    #[test]
    fn meta_globals_leave_a_missing_pooled_count_as_none() {
        // Bit 0 is N, bit 1 is N_controls, bit 2 is N_cases.
        let cases: &[(u8, Option<i32>, Option<i32>, Option<i32>, &[i32])] = &[
            (0x01, None, Some(90), Some(10), &[90, 10]),
            (0x02, Some(100), None, Some(10), &[100, 10]),
            (0x07, None, None, None, &[]),
        ];
        for (bits, n, n_controls, n_cases, present) in cases {
            let bits = *bits;
            let mut raw = Vec::new();
            raw.push(1);
            raw.push(bits);
            write_test_i32(&mut raw, 1);
            raw.push(0x00);
            write_test_binary(&mut raw, b"EUR");
            write_test_binary(&mut raw, b"1740555");
            for _ in 0..4 {
                write_test_i32(&mut raw, 0);
            }
            for value in *present {
                write_test_i32(&mut raw, *value);
            }
            raw.push(0);
            let decoded = PartDecoder::new()
                .decode_globals(&encode::wrap_block_for_test(&raw), TableLayout::Meta)
                .unwrap_or_else(|err| panic!("bits {bits:#x}: {err}"));
            assert_eq!(decoded.phenoname.as_deref(), Some("1740555"));
            assert_eq!(decoded.n, *n, "bits {bits:#x}");
            assert_eq!(decoded.n_controls, *n_controls, "bits {bits:#x}");
            assert_eq!(decoded.n_cases, *n_cases, "bits {bits:#x}");
            assert_eq!(decoded.heritability, None);
        }
    }

    /// Signed META `AC_Allele2` is the low 64 bits of Hail's unsigned LEB128.
    /// An 11th continuation byte is rejected and is not read as `AC_case`.
    #[test]
    fn meta_ac_leb128_keeps_signed_width_and_rejects_an_11th_byte() {
        let cases: &[(&str, &[u8], i64)] = &[
            (
                "minus_one",
                &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
                -1,
            ),
            (
                "min",
                &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
                i64::MIN,
            ),
            (
                "max",
                &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f],
                i64::MAX,
            ),
        ];
        for (label, ac_bytes, expected) in cases {
            let mut raw = Vec::new();
            raw.push(1);
            raw.push(0x00);
            write_test_binary(&mut raw, b"chr1");
            write_test_i32(&mut raw, 100);
            write_test_i32(&mut raw, 2);
            raw.push(0);
            write_test_binary(&mut raw, b"A");
            write_test_binary(&mut raw, b"T");
            raw.extend_from_slice(&0.1_f64.to_le_bytes());
            raw.extend_from_slice(&0.2_f64.to_le_bytes());
            raw.extend_from_slice(&1.0_f64.to_le_bytes());
            raw.extend_from_slice(ac_bytes);
            raw.extend_from_slice(&3.0_f64.to_le_bytes());
            raw.extend_from_slice(&4.0_f64.to_le_bytes());
            raw.extend_from_slice(&1.0e-4_f64.to_le_bytes());
            raw.extend_from_slice(&(-1.0_f64).to_le_bytes());
            raw.extend_from_slice(&0.05_f64.to_le_bytes());
            raw.extend_from_slice(&1.3_f64.to_le_bytes());
            write_test_binary(&mut raw, b"chr1");
            write_test_i32(&mut raw, 100);
            raw.push(0);
            let decoded = PartDecoder::new()
                .decode_part(&encode::wrap_block_for_test(&raw), TableLayout::Meta)
                .unwrap_or_else(|err| panic!("{label}: {err}"));
            assert_eq!(decoded[0].ac, Some(*expected), "{label}");
            assert_eq!(decoded[0].ac_case, Some(3.0), "{label}");
        }

        let mut raw = Vec::new();
        raw.push(1);
        raw.push(0x00);
        write_test_binary(&mut raw, b"chr1");
        write_test_i32(&mut raw, 100);
        write_test_i32(&mut raw, 2);
        raw.push(0);
        write_test_binary(&mut raw, b"A");
        write_test_binary(&mut raw, b"T");
        raw.extend_from_slice(&0.1_f64.to_le_bytes());
        raw.extend_from_slice(&0.2_f64.to_le_bytes());
        raw.extend_from_slice(&1.0_f64.to_le_bytes());
        raw.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]);
        raw.extend_from_slice(&3.0_f64.to_le_bytes());
        raw.push(0);
        let err = PartDecoder::new()
            .decode_part(&encode::wrap_block_for_test(&raw), TableLayout::Meta)
            .expect_err("11th LEB128 byte");
        assert!(matches!(err, HailError::BadLeb128), "{err}");
    }

    /// A second hand-built META row. Locus is missing, `AC_ctrl` is missing,
    /// and `AC_Allele2` is the five-byte LEB128 for `2^32`. An `EInt32`
    /// reader rejects that width. A reader that skips the missingness byte
    /// consumes the end marker as a field.
    #[test]
    fn meta_eight_bit_window_decodes_a_wide_ac_beside_a_missing_ac_ctrl() {
        let mut raw = Vec::new();
        raw.push(1);
        // Bit 0 (locus) and bit 4 (AC_ctrl) missing.
        raw.push(0x11);
        write_test_i32(&mut raw, 2);
        raw.push(0);
        write_test_binary(&mut raw, b"A");
        write_test_binary(&mut raw, b"T");
        raw.extend_from_slice(&0.5_f64.to_le_bytes());
        raw.extend_from_slice(&0.25_f64.to_le_bytes());
        raw.extend_from_slice(&1.5_f64.to_le_bytes());
        // 2^32 as unsigned LEB128: four continuation zeros, then 0x10.
        raw.extend_from_slice(&[0x80, 0x80, 0x80, 0x80, 0x10]);
        raw.extend_from_slice(&4.0_f64.to_le_bytes());
        raw.extend_from_slice(&1.0e-6_f64.to_le_bytes());
        raw.extend_from_slice(&(-1.0_f64).to_le_bytes());
        raw.extend_from_slice(&0.05_f64.to_le_bytes());
        raw.extend_from_slice(&1.3_f64.to_le_bytes());
        write_test_binary(&mut raw, b"chr1");
        write_test_i32(&mut raw, 100);
        raw.push(0);

        let bytes = encode::wrap_block_for_test(&raw);
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Meta)
            .expect("wide META AC");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].contig, None);
        assert_eq!(decoded[0].position, None);
        assert_eq!(decoded[0].ac, Some(1_i64 << 32));
        assert_eq!(decoded[0].ac_case, Some(4.0));
        assert_eq!(decoded[0].ac_ctrl, None);
        assert_eq!(decoded[0].het_q, Some(1.5));
        assert_eq!(decoded[0].chr.as_deref(), Some("chr1"));
        assert_eq!(decoded[0].pos, Some(100));
        assert_eq!(decoded[0].pvalue, Some(0.05));
    }

    #[test]
    fn truncated_part_errors() {
        let bytes = encode::encode_rows(&[sample_row("rs1".into(), 0.5)]);
        let cut = &bytes[..bytes.len() - 1];
        let mut decoder = PartDecoder::new();
        assert!(decoder.decode_part(cut, TableLayout::Ancestry).is_err());
    }

    #[test]
    fn parts_overlapping_normalizes_chr_and_rejects_unknown() {
        let (_files, bounds) = partition_bounds(&fixture("rows.json.gz")).expect("bounds");
        assert_eq!(bounds.len(), 198);
        let as_bare = parts_overlapping(&bounds, Some(&["1".into()]));
        let as_chr = parts_overlapping(&bounds, Some(&["chr1".into()]));
        assert_eq!(as_bare, as_chr);
        assert!(!as_bare.is_empty());
        assert!(as_bare.len() < 198);
        assert!(parts_overlapping(&bounds, Some(&["not-a-chrom".into()])).is_empty());
        assert_eq!(parts_overlapping(&bounds, None).len(), 198);
    }

    #[test]
    fn parts_overlapping_keeps_a_span_that_ends_on_an_unranked_contig() {
        let bounds = vec![
            RangeBound {
                start_contig: "chrX".into(),
                start_pos: 1,
                end_contig: "chrY".into(),
                end_pos: 100,
                phenoname: "1740555".into(),
            },
            RangeBound {
                start_contig: "chr22".into(),
                start_pos: 1,
                end_contig: "chrY".into(),
                end_pos: 100,
                phenoname: "1740555".into(),
            },
        ];
        // chrY is unranked, so either part may hold a requested row. The
        // row filter drops contigs the caller did not name.
        assert_eq!(parts_overlapping(&bounds, Some(&["X".into()])), vec![0, 1]);
        assert_eq!(parts_overlapping(&bounds, Some(&["22".into()])), vec![0, 1]);
        assert!(parts_overlapping(&bounds, Some(&["Y".into()])).is_empty());
    }

    #[test]
    fn nan_pvalue_is_null_and_finite_pvalue_is_kept() {
        let rows = vec![
            sample_row("rs-nan".into(), f64::NAN),
            sample_row("rs-ok".into(), 1.25e-6),
        ];
        let batch = rows_to_batch(&rows).expect("batch");
        let p = batch
            .column_by_name("p_value")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(p.is_null(0));
        assert_eq!(p.value(1), 1.25e-6);
        let pos = batch
            .column_by_name("position")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        assert_eq!(pos.value(0), 70_612);
        let id = batch
            .column_by_name("genetic_entity_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        assert_eq!(id.value(0), "1:70612:T:C");
        let beta = batch
            .column_by_name("beta")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(beta.data_type(), &arrow::datatypes::DataType::Float64);
        assert_eq!(beta.value(1), -0.25);
        assert!(!beta.is_null(0));
        assert!(batch
            .schema()
            .field_with_name("beta")
            .unwrap()
            .is_nullable());
        assert!(batch.schema().field_with_name("se").unwrap().is_nullable());
        assert!(batch.schema().field_with_name("af").unwrap().is_nullable());
    }

    /// Part and metadata written by Hail 0.2.133 (`/tmp/hail-pin-writer`), not
    /// by `encode.rs`. Row 1 has a missing `Pvalue`.
    #[test]
    fn hail_written_part_decodes_null_pvalue() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hail-pin");
        let rows = fixture_at(&root.join("rows.json.gz"));
        let etype = rows["_codecSpec"]["_eType"].as_str().unwrap();
        assert_eq!(etype, ROW_ETYPE);
        check_row_spec(&rows).expect("hail row spec");
        check_table_spec(&fixture_at(&root.join("table.json.gz"))).expect("hail table spec");

        let part_name = rows["_partFiles"][0].as_str().expect("part file");
        let bytes = std::fs::read(root.join("rows/parts").join(part_name)).expect("part");
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Ancestry)
            .expect("hail part");
        assert_eq!(decoded.len(), 2);

        assert_eq!(decoded[0].contig.as_deref(), Some("chr1"));
        assert_eq!(decoded[0].position, Some(100));
        assert_eq!(decoded[0].ref_allele, "A");
        assert_eq!(decoded[0].alt_allele, "G");
        assert_eq!(decoded[0].phenoname, "1740555");
        assert_eq!(decoded[0].chr.as_deref(), Some("chr1"));
        assert_eq!(decoded[0].pos, Some(100));
        assert_eq!(decoded[0].pvalue, Some(1e-10));
        assert_eq!(decoded[0].is_spa, Some(false));

        assert_eq!(decoded[1].contig.as_deref(), Some("chr2"));
        assert_eq!(decoded[1].position, Some(200));
        assert_eq!(decoded[1].ref_allele, "C");
        assert_eq!(decoded[1].alt_allele, "T");
        assert_eq!(decoded[1].chr.as_deref(), Some("chr2"));
        assert_eq!(decoded[1].pvalue, None);
        assert_eq!(decoded[1].pvalue_log10, None);
        assert!(decoded[1].beta.is_some());
    }

    #[test]
    fn missing_pvalue_decodes_as_none_and_is_null_in_the_batch() {
        let mut row = sample_row("rs-missing-p".into(), 1e-8);
        row.pvalue = None;
        let bytes = encode::encode_rows(std::slice::from_ref(&row));
        let mut decoder = PartDecoder::new();
        let decoded = decoder
            .decode_part(&bytes, TableLayout::Ancestry)
            .expect("decode");
        assert_eq!(decoded[0].pvalue, None);
        let batch = rows_to_batch(&decoded).expect("batch");
        let p = batch
            .column_by_name("p_value")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(p.is_null(0));
    }

    #[test]
    fn a_byte_other_than_zero_or_one_is_a_bad_marker() {
        // A raw 2 is neither the end marker nor a row marker.
        let raw = [2u8];
        let flipped = encode::wrap_block_for_test(&raw);
        let mut decoder = PartDecoder::new();
        let err = decoder
            .decode_part(&flipped, TableLayout::Ancestry)
            .expect_err("marker");
        assert!(matches!(err, HailError::BadMarker { found: 2 }), "{err}");
    }

    #[test]
    fn eof_before_the_end_marker_is_truncated() {
        let bytes = encode::encode_rows(&[sample_row("rs1".into(), 1e-8)]);
        let mut decoder = PartDecoder::new();
        assert_eq!(
            decoder
                .decode_part(&bytes, TableLayout::Ancestry)
                .expect("full")
                .len(),
            1
        );
        let cut = &bytes[..bytes.len() - 1];
        assert!(matches!(
            decoder.decode_part(cut, TableLayout::Ancestry),
            Err(HailError::TruncatedPart | HailError::Zstd(_))
        ));
    }
}
