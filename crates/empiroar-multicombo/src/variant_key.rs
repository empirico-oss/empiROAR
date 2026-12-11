//! Spelling-insensitive identity of a `chr:pos:ref:alt` term variant.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use empiroar_core::chromosome;
use empiroar_sumstats::{Allele, AllelePair};

/// Chromosome tokens a term may match, without the `chr` prefix.
///
/// These are spelling variants of one contig. `XY` and `25` are absent: the
/// shared canonical map folds both into `chrX`, and a term written `chrX`
/// must not bind a pseudo-autosomal row stored as `chrXY` or `25`.
const CHROM_TOKENS: [&str; 29] = [
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17",
    "18", "19", "20", "21", "22", "23", "24", "26", "X", "Y", "M", "MT",
];

/// A term variant with its chromosome canonicalized (`1` and `chr1` are equal)
/// and its alleles verbatim. Orientation-sensitive: `A:G` and `G:A` differ,
/// so the spec refuses a condition that names both.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VariantKey {
    chrom: &'static str,
    position: u32,
    ref_allele: String,
    alt_allele: String,
}

impl VariantKey {
    /// Parse a spec id. The error says what is wrong and how to write it.
    /// Alleles are taken verbatim: nothing is uppercased or trimmed.
    pub(crate) fn parse(written: &str) -> Result<Self, String> {
        let fields: Vec<&str> = written.split(':').collect();
        let &[chrom_text, position_text, ref_allele, alt_allele] = fields.as_slice() else {
            return Err(field_count_error(written, fields.len()));
        };
        let position = position_text
            .parse::<u32>()
            .map_err(|_| field_count_error(written, 4))?;
        let Some(chrom) = chrom_of(chrom_text) else {
            return Err(format!(
                "variant \"{written}\" has unrecognised chromosome \"{chrom_text}\"; use 1-22, \
                 X, Y or M, with or without a chr prefix. XY and 25 are the \
                 pseudo-autosomal region and are not accepted in a combo term"
            ));
        };
        if is_lowercase_bases(ref_allele) || is_lowercase_bases(alt_allele) {
            return Err(format!(
                "variant \"{written}\" has lowercase alleles; alleles are matched exactly, so \
                 write them in uppercase: \"{chrom_text}:{position_text}:{}:{}\"",
                ref_allele.to_ascii_uppercase(),
                alt_allele.to_ascii_uppercase()
            ));
        }
        check_allele(written, "REF", ref_allele)?;
        check_allele(written, "ALT", alt_allele)?;
        if ref_allele == alt_allele {
            return Err(format!("variant \"{written}\" has REF equal to ALT"));
        }
        Ok(Self {
            chrom,
            position,
            ref_allele: ref_allele.to_owned(),
            alt_allele: alt_allele.to_owned(),
        })
    }

    pub(crate) fn chrom(&self) -> &'static str {
        self.chrom
    }

    pub(crate) fn position(&self) -> u32 {
        self.position
    }

    pub(crate) fn alt_allele(&self) -> &str {
        &self.alt_allele
    }

    /// The same site with REF and ALT exchanged.
    pub(crate) fn swapped(&self) -> Self {
        Self {
            chrom: self.chrom,
            position: self.position,
            ref_allele: self.alt_allele.clone(),
            alt_allele: self.ref_allele.clone(),
        }
    }

    /// A/T or C/G SNV: a swap is indistinguishable from a strand flip.
    pub(crate) fn is_palindromic(&self) -> bool {
        AllelePair::new(Allele::new(&self.alt_allele), Allele::new(&self.ref_allele))
            .is_palindromic()
    }

    /// Every id a dataset could store this variant under, canonical spelling
    /// first. Dataset ids are matched by exact string, so `1:...` and
    /// `chr1:...` are both candidates. `XY` and `25` are not spellings of X.
    pub(crate) fn dataset_spellings(&self) -> impl Iterator<Item = String> + '_ {
        let aliases = CHROM_TOKENS
            .iter()
            .flat_map(|token| [token.to_string(), format!("chr{token}")])
            .filter(|token| token != self.chrom && chrom_of(token) == Some(self.chrom));
        std::iter::once(self.chrom.to_string())
            .chain(aliases)
            .map(|chrom| self.id_on(&chrom))
    }

    fn id_on(&self, chrom: &str) -> String {
        format!(
            "{chrom}:{}:{}:{}",
            self.position, self.ref_allele, self.alt_allele
        )
    }
}

/// The contig a term names, or `None` for an unrecognised token and for the
/// pseudo-autosomal spellings `XY` and `25`.
///
/// `chromosome::canonical` folds those two into `chrX` because PLINK stores a
/// whole X chromosome under `25`. A combo term is one variant, and a
/// pseudo-autosomal row is a different row, so matching uses this narrower
/// map. `23` stays an alias of X: that is PLINK's X, not its PAR.
pub(crate) fn chrom_of(token: &str) -> Option<&'static str> {
    let stripped = token.strip_prefix("chr").unwrap_or(token);
    if matches!(stripped, "XY" | "25") {
        return None;
    }
    match chromosome::canonical(token)? {
        Cow::Borrowed(chrom) => Some(chrom),
        Cow::Owned(_) => None,
    }
}

const EXAMPLE: &str = "\"chr1:55039874:G:A\"";

/// A spec id that does not split into four fields with a numeric position.
fn field_count_error(written: &str, fields: usize) -> String {
    if fields > 4 {
        format!(
            "variant \"{written}\" has {fields} ':'-separated fields; write exactly \
             chr:pos:ref:alt, for example {EXAMPLE}"
        )
    } else {
        format!(
            "variant \"{written}\" is not chr:pos:ref:alt (RSIDs are not supported); \
             write it as, for example, {EXAMPLE}"
        )
    }
}

fn is_base(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T' | b'N' | b'*')
}

/// Bases with at least one in lowercase.
fn is_lowercase_bases(allele: &str) -> bool {
    allele.bytes().any(|b| b.is_ascii_lowercase())
        && allele.bytes().all(|b| is_base(b.to_ascii_uppercase()))
}

/// One or more of `A C G T N *`.
fn check_allele(written: &str, which: &str, allele: &str) -> Result<(), String> {
    if !allele.is_empty() && allele.bytes().all(is_base) {
        return Ok(());
    }
    let problem = if allele.is_empty() {
        "is empty"
    } else if allele.chars().any(char::is_whitespace) {
        "contains whitespace"
    } else {
        "has a character outside A, C, G, T, N and *"
    };
    Err(format!(
        "variant \"{written}\" {which} allele \"{allele}\" {problem}; write each allele as \
         uppercase bases, for example {EXAMPLE}"
    ))
}

/// Chromosome order, then position, then alleles.
impl Ord for VariantKey {
    fn cmp(&self, other: &Self) -> Ordering {
        chromosome::compare(self.chrom, other.chrom)
            .then(self.position.cmp(&other.position))
            .then_with(|| self.ref_allele.cmp(&other.ref_allele))
            .then_with(|| self.alt_allele.cmp(&other.alt_allele))
    }
}

impl PartialOrd for VariantKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for VariantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.id_on(self.chrom))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: &str) -> VariantKey {
        VariantKey::parse(id).unwrap()
    }

    #[test]
    fn bare_and_prefixed_chromosomes_are_one_key() {
        assert_eq!(key("1:100:A:G"), key("chr1:100:A:G"));
        assert_eq!(key("1:100:A:G").to_string(), "chr1:100:A:G");
        assert_ne!(key("chr1:100:A:G"), key("chr1:100:G:A"));
    }

    #[test]
    fn refuses_rsids_unknown_contigs_and_degenerate_alleles() {
        assert!(VariantKey::parse("rs12345").unwrap_err().contains("RSID"));
        assert!(VariantKey::parse("chrUn:1:A:G")
            .unwrap_err()
            .contains("chromosome"));
        assert!(VariantKey::parse("chr1:1:A:A").unwrap_err().contains("REF"));
    }

    #[test]
    fn refuses_alleles_outside_the_allele_rule_with_an_example() {
        for (written, problem) in [
            (
                "chr1:100:A:<DEL>",
                "ALT allele \"<DEL>\" has a character outside",
            ),
            ("chr1:100:A :G", "REF allele \"A \" contains whitespace"),
            ("chr1:100:A:G:T", "has 5 ':'-separated fields"),
            ("chr1:100::G", "REF allele \"\" is empty"),
            ("chr1:1e2:A:G", "is not chr:pos:ref:alt"),
        ] {
            let message = VariantKey::parse(written).unwrap_err();
            assert!(message.contains(problem), "{message}");
            assert!(message.contains("\"chr1:55039874:G:A\""), "{message}");
        }
        assert!(VariantKey::parse("chr1:100:ACGTN:*").is_ok());
    }

    #[test]
    fn refuses_lowercase_alleles_with_the_uppercase_spelling() {
        let message = VariantKey::parse("1:100:a:Gt").unwrap_err();
        assert!(message.contains("lowercase"), "{message}");
        assert!(message.contains("\"1:100:A:GT\""), "{message}");
    }

    #[test]
    fn orders_by_chromosome_number() {
        assert!(key("chr2:900:A:G") < key("chr10:1:A:G"));
        assert!(key("chr1:5:A:G") < key("chr1:6:A:G"));
    }

    #[test]
    fn spellings_cover_dataset_aliases_canonical_first() {
        let autosome: Vec<String> = key("1:100:A:G").dataset_spellings().collect();
        assert_eq!(autosome, ["chr1:100:A:G", "1:100:A:G"]);
        let x: Vec<String> = key("chrX:5:A:G").dataset_spellings().collect();
        assert_eq!(x[0], "chrX:5:A:G");
        assert!(x.contains(&"23:5:A:G".to_string()));
        assert!(x.contains(&"X:5:A:G".to_string()));
        assert!(
            !x.iter()
                .any(|id| id.starts_with("XY:") || id.starts_with("chrXY:")),
            "XY is the pseudo-autosomal region, not a spelling of X: {x:?}"
        );
        assert!(
            !x.iter()
                .any(|id| id.starts_with("25:") || id.starts_with("chr25:")),
            "25 is PLINK's PAR, not a spelling of X: {x:?}"
        );
    }

    #[test]
    fn pseudoautosomal_spellings_are_refused_at_parse() {
        for written in ["XY:100:A:G", "chrXY:100:A:G", "25:100:A:G", "chr25:100:A:G"] {
            let message = VariantKey::parse(written).unwrap_err();
            assert!(message.contains("pseudo-autosomal"), "{written}: {message}");
            assert!(message.contains("not accepted"), "{written}: {message}");
        }
    }

    #[test]
    fn palindromes_are_single_base_complements() {
        assert!(key("chr1:1:A:T").is_palindromic());
        assert!(key("chr1:1:C:G").is_palindromic());
        assert!(!key("chr1:1:A:G").is_palindromic());
        assert!(!key("chr1:1:AT:A").is_palindromic());
    }
}
