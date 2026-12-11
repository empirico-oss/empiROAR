//! Polars-dependent phenotype column classification helpers.

use empiroar_core::phenotype::BinaryPhenotypeEncoding;
use polars::prelude::*;

/// Detect the binary phenotype encoding from a column of phenotype values.
pub fn detect_binary_encoding(column: &Column) -> std::io::Result<BinaryPhenotypeEncoding> {
    let cast = column.cast(&DataType::Int32).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Failed to cast phenotype column to Int32: {}", e),
        )
    })?;
    let ca = cast.i32().map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Failed to access Int32 chunked array: {}", e),
        )
    })?;

    let null_count = ca.null_count();
    let mut has_zero = false;
    let mut has_two = false;
    for v in ca.iter() {
        match v {
            Some(0) => has_zero = true,
            Some(2) => has_two = true,
            _ => {}
        }
        if has_zero && has_two {
            break;
        }
    }

    match (has_zero, has_two, null_count > 0) {
        (true, true, false) => Ok(BinaryPhenotypeEncoding::ZeroOneTwo),
        (true, true, true) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Ambiguous phenotype encoding: found values 0, 2, and nulls. \
             Use either 0/1 encoding (null=missing, 0=control, 1=case), \
             1/2 encoding (null=missing, 1=control, 2=case), \
             or 0/1/2 encoding (0=missing, 1=control, 2=case, no nulls).",
        )),
        (true, false, _) => Ok(BinaryPhenotypeEncoding::ZeroOne),
        (false, _, _) => Ok(BinaryPhenotypeEncoding::OneTwo),
    }
}
