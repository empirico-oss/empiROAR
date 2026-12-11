//! Variant ID parsing helpers for `chrom:pos:ref:alt` identifiers.
//!
//! `variant_id` is not guaranteed to be `chrom:pos:ref:alt`; it may be an RSID
//! (e.g. `rs12345`) or any other opaque label. The parser here is therefore
//! fallible and returns `None` for anything that is not the 4-field CPRA shape.
//! Callers decide the fallback rather than inheriting a silent `0`/`unknown`.

/// Decomposed variant identity parsed from a `chrom:pos:ref:alt` id.
///
/// Alleles are carried verbatim (`ref`/`alt` as stored), never re-derived.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantRef {
    pub chrom: String,
    pub position: u32,
    pub ref_allele: String,
    pub alt_allele: String,
}

/// Parse a `chrom:pos:ref:alt` id into its components.
///
/// Returns `None` when the id is not the 4-field CPRA shape (for example an
/// RSID) or when the position field is not a valid `u32`. No silent defaults.
#[inline]
pub fn parse(variant_id: &str) -> Option<VariantRef> {
    let mut parts = variant_id.splitn(4, ':');
    let chrom = parts.next()?;
    let position = parts.next()?.parse::<u32>().ok()?;
    let ref_allele = parts.next()?;
    let alt_allele = parts.next()?;
    Some(VariantRef {
        chrom: chrom.to_string(),
        position,
        ref_allele: ref_allele.to_string(),
        alt_allele: alt_allele.to_string(),
    })
}

/// Extract the numeric position from a variant ID of the form
/// `chrom:pos:ref:alt`. Returns `None` for RSIDs or malformed ids.
///
/// This is the chromosome-agnostic fast path that reads only the position
/// field without allocating the full [`VariantRef`].
#[inline]
pub fn extract_position(variant_id: &str) -> Option<u32> {
    variant_id
        .split(':')
        .nth(1)
        .and_then(|s| s.parse::<u32>().ok())
}

/// Chromosome and position from a `chrom:pos:ref:alt` id, without copying alleles.
///
/// Accepts the same ids as [`parse`]: four `:`-separated fields and a `u32`
/// position. The chromosome is borrowed from `variant_id`. RSIDs and
/// underspecified ids return `None`.
#[inline]
pub fn chrom_and_position(variant_id: &str) -> Option<(&str, u32)> {
    let mut parts = variant_id.splitn(4, ':');
    let chrom = parts.next()?;
    let position = parts.next()?.parse::<u32>().ok()?;
    let _ref_allele = parts.next()?;
    let _alt_allele = parts.next()?;
    Some((chrom, position))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_position_parses_second_field() {
        assert_eq!(extract_position("chr1:12345:A:T"), Some(12345));
        assert_eq!(extract_position("chrX:100:A:G"), Some(100));
    }

    #[test]
    fn extract_position_returns_none_on_malformed() {
        assert_eq!(extract_position("rs12345"), None);
        assert_eq!(extract_position(""), None);
        assert_eq!(extract_position("chr1:abc:A:T"), None);
    }

    #[test]
    fn chrom_and_position_borrows_the_chromosome() {
        let id = "chr21:35051694:ACGT:A";
        let (chrom, position) = chrom_and_position(id).expect("cpra");
        assert_eq!(chrom, "chr21");
        assert!(std::ptr::eq(chrom.as_ptr(), id.as_ptr()));
        assert_eq!(position, 35_051_694);
    }

    #[test]
    fn chrom_and_position_matches_parse_acceptance() {
        assert_eq!(chrom_and_position("rs12345"), None);
        assert_eq!(chrom_and_position("chr1:100"), None);
        assert_eq!(chrom_and_position("chr1:100:A"), None);
        assert_eq!(chrom_and_position("chr1:abc:A:T"), None);
        assert_eq!(chrom_and_position("chr1:100:A:T:extra").unwrap().1, 100);
    }

    #[test]
    fn parse_decomposes_cpra() {
        let v = parse("chr21:35051694:C:T").unwrap();
        assert_eq!(v.chrom, "chr21");
        assert_eq!(v.position, 35051694);
        assert_eq!(v.ref_allele, "C");
        assert_eq!(v.alt_allele, "T");
    }

    #[test]
    fn parse_preserves_indel_alleles() {
        let v = parse("chr1:100:ACGT:A").unwrap();
        assert_eq!(v.ref_allele, "ACGT");
        assert_eq!(v.alt_allele, "A");
    }

    #[test]
    fn parse_returns_none_for_rsid() {
        assert_eq!(parse("rs12345"), None);
    }

    #[test]
    fn parse_returns_none_when_underspecified() {
        assert_eq!(parse(""), None);
        assert_eq!(parse("chr1"), None);
        assert_eq!(parse("chr1:100"), None);
        assert_eq!(parse("chr1:100:A"), None);
    }

    #[test]
    fn parse_returns_none_on_non_numeric_position() {
        assert_eq!(parse("chr1:abc:A:T"), None);
    }
}
