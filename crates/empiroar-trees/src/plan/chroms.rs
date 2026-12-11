//! Partitioning one tskit coordinate space into named chromosomes.
//!
//! A tree sequence has a single continuous coordinate space `[0, L)`. ROAR is
//! partitioned by chromosome, and every consumer downstream — the writer's Hive
//! layout, the reference FASTA's contigs, GWAS's per-chromosome reads — assumes
//! chromosomes are separate coordinate systems. [`ChromSpec`] is the translation
//! between the two, and it is a value rather than a policy: the planner asks it
//! where a coordinate falls and gets an answer, so no other module needs to know
//! whether the run is single- or multi-chromosome.
//!
//! # The mistake this module exists to prevent
//!
//! Given `chr1:0-1000000,chr2:1000000-2000000`, a site at tree-sequence
//! coordinate 1_500_000 is at position 500_000 *on chr2*, not 1_500_000. Emitting
//! the raw coordinate produces a dataset that is internally consistent, opens
//! fine, and places every chr2 variant a chromosome's length past where it
//! belongs — invisible until someone joins it against real annotations. Hence
//! [`Located::local`], which is the only coordinate the planner is given.
//!
//! # Names
//!
//! Names must be canonical chromosomes per [`empiroar_core::chromosome`].
//! Rejecting anything else is not gatekeeping: `FastaReferenceGenome`'s `.fai`
//! parser refuses a contig it cannot canonicalise, so a reference generated for a
//! chromosome called `sim1` cannot be opened by the alignment pass that is
//! supposed to consume it, and the codebase's rule at a partition boundary is to
//! reject rather than silently rewrite.
//!
//! # Coordinates, not base pairs
//!
//! Everything here is `f64` in the tree sequence's own space. Rounding to a `u32`
//! base-pair position, and the collision policy that goes with it, belong to
//! [`crate::plan::positions`]; doing it in two places is how two passes end up
//! disagreeing.

use std::fmt;
use std::str::FromStr;

use empiroar_core::chromosome;
use serde::{Deserialize, Serialize};

use crate::error::{Result, TreesError};

/// One named chromosome and the half-open slice of the tree sequence it covers.
///
/// Public fields, no invariants of its own: a single interval cannot tell whether
/// it overlaps its neighbour or runs past the sequence length. Those are
/// [`ChromSpec`]'s to enforce, which is also why serde can deserialise this
/// directly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromInterval {
    /// Canonical chromosome name, e.g. `chr1`.
    pub name: String,
    /// Inclusive lower bound in tree-sequence coordinates.
    pub start: f64,
    /// Exclusive upper bound in tree-sequence coordinates.
    pub end: f64,
}

impl ChromInterval {
    pub fn new(name: impl Into<String>, start: f64, end: f64) -> Self {
        Self {
            name: name.into(),
            start,
            end,
        }
    }

    /// Width in tree-sequence coordinate units.
    #[inline]
    pub fn span(&self) -> f64 {
        self.end - self.start
    }
}

/// Where a tree-sequence coordinate falls.
///
/// Returned by value with a borrowed name so the per-site lookup allocates
/// nothing, and returned as one struct rather than through three accessors so the
/// planner cannot pair a name from one lookup with a local coordinate from
/// another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Located<'a> {
    /// Index into the spec's chromosome list, which is also ROAR's write order.
    pub index: usize,
    pub name: &'a str,
    /// The coordinate measured from this chromosome's own start. Still a
    /// tree-sequence coordinate, not yet a base-pair position.
    pub local: f64,
}

/// Coordinate space the spec does not cover.
///
/// Sites in a gap are dropped, which is a legitimate way to simulate unmodelled
/// regions and an easy way to lose half a dataset to an off-by-one in a
/// breakpoint. So [`ChromSpec::validate_for`] hands the count back instead of
/// logging it: the caller decides whether it is expected.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Gaps {
    /// Number of maximal uncovered stretches, including one before the first
    /// chromosome and one after the last.
    pub count: usize,
    /// Total uncovered width, in tree-sequence coordinate units.
    pub total_span: f64,
}

impl Gaps {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

impl fmt::Display for Gaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.count == 0 {
            return write!(f, "no uncovered coordinate space");
        }
        write!(
            f,
            "{} uncovered {} spanning {} coordinate units; sites there are dropped",
            self.count,
            if self.count == 1 {
                "stretch"
            } else {
                "stretches"
            },
            self.total_span
        )
    }
}

/// An ordered, non-overlapping partition of a tree sequence into chromosomes.
///
/// Validated on construction, so a `ChromSpec` in hand is known to be ascending,
/// non-overlapping and canonically named. What construction cannot check is the
/// sequence length, which belongs to the tree sequence rather than to the spec —
/// [`ChromSpec::validate_for`] closes that gap, and is also the point at which
/// deserialised specs get checked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromSpec {
    chroms: Vec<ChromInterval>,
}

impl ChromSpec {
    /// The common case: the whole coordinate space under one name.
    pub fn single(name: impl Into<String>, sequence_length: f64) -> Result<Self> {
        Self::new(vec![ChromInterval::new(name, 0.0, sequence_length)])
    }

    /// Validate an explicit list of intervals.
    pub fn new(chroms: Vec<ChromInterval>) -> Result<Self> {
        let spec = Self { chroms };
        spec.validate_structure()?;
        Ok(spec)
    }

    /// Parse the CLI form `NAME:START-END[,NAME:START-END...]`.
    ///
    /// `START` is inclusive, `END` exclusive, both in tree-sequence coordinates
    /// and both accepted as any `f64` literal (`0`, `1.5`, `1e6`). Whitespace
    /// around any element is ignored, so a shell-quoted spec may be spaced out for
    /// readability.
    ///
    /// ```text
    /// chr1:0-1000000,chr2:1000000-2500000
    /// ```
    ///
    /// The name is split off at the *last* colon so that the coordinate half is
    /// never ambiguous, and the coordinates at the *first* hyphen, which makes a
    /// negative bound a parse error rather than a silently reordered interval.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(TreesError::ChromSpec {
                detail: "the specification is empty; expected NAME:START-END[,...]".to_owned(),
            });
        }
        let mut chroms = Vec::new();
        for field in trimmed.split(',') {
            chroms.push(parse_interval(field.trim())?);
        }
        Self::new(chroms)
    }

    /// Check the spec against the tree sequence it will be applied to, and report
    /// the coordinate space it leaves uncovered.
    pub fn validate_for(&self, sequence_length: f64) -> Result<Gaps> {
        if !sequence_length.is_finite() || sequence_length <= 0.0 {
            return Err(TreesError::ChromSpec {
                detail: format!(
                    "tree sequence length {sequence_length} is not a positive finite number"
                ),
            });
        }
        // Re-run the structural checks: a deserialised spec never went through
        // `new`, and an invalid one from a plan file must fail here rather than
        // when a site fails to find its chromosome.
        self.validate_structure()?;
        for c in &self.chroms {
            if c.end > sequence_length {
                return Err(TreesError::ChromSpec {
                    detail: format!(
                        "{} ends at {} but the tree sequence is only {sequence_length} long",
                        c.name, c.end
                    ),
                });
            }
        }

        let mut gaps = Gaps::default();
        let mut covered_to = 0.0f64;
        for c in &self.chroms {
            if c.start > covered_to {
                gaps.count += 1;
                gaps.total_span += c.start - covered_to;
            }
            covered_to = c.end;
        }
        if covered_to < sequence_length {
            gaps.count += 1;
            gaps.total_span += sequence_length - covered_to;
        }
        Ok(gaps)
    }

    /// The chromosome containing `coord`, and the coordinate measured from that
    /// chromosome's own start. `None` when `coord` falls in a gap or outside the
    /// spec entirely.
    ///
    /// Binary search rather than a scan: this runs once per site, and a
    /// whole-genome spec has 24 entries, so a scan would be a couple of hundred
    /// million comparisons on a tens-of-millions-of-sites run for no reason.
    /// Allocation-free.
    #[inline]
    pub fn locate(&self, coord: f64) -> Option<Located<'_>> {
        if !coord.is_finite() {
            return None;
        }
        // Starts ascend, so `start <= coord` holds for a prefix and the last such
        // entry is the only one that can contain `coord`.
        let index = self
            .chroms
            .partition_point(|c| c.start <= coord)
            .checked_sub(1)?;
        let c = &self.chroms[index];
        if coord >= c.end {
            return None;
        }
        Some(Located {
            index,
            name: &c.name,
            local: coord - c.start,
        })
    }

    /// A named chromosome's half-open interval in tree-sequence coordinates.
    ///
    /// Linear over a handful of entries and allocation-free; the planner calls it
    /// per chromosome, not per site, but the decoder calls it per window.
    #[inline]
    pub fn interval_of(&self, name: &str) -> Option<(f64, f64)> {
        self.chroms
            .iter()
            .find(|c| c.name == name)
            .map(|c| (c.start, c.end))
    }

    /// As [`ChromSpec::interval_of`], by write order rather than by name.
    #[inline]
    pub fn interval_at(&self, index: usize) -> Option<(f64, f64)> {
        self.chroms.get(index).map(|c| (c.start, c.end))
    }

    pub fn chroms(&self) -> &[ChromInterval] {
        &self.chroms
    }

    /// Chromosome names in write order.
    pub fn names(&self) -> impl Iterator<Item = &str> + '_ {
        self.chroms.iter().map(|c| c.name.as_str())
    }

    pub fn len(&self) -> usize {
        self.chroms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chroms.is_empty()
    }

    /// Everything checkable without knowing the tree sequence's length.
    fn validate_structure(&self) -> Result<()> {
        if self.chroms.is_empty() {
            return Err(TreesError::ChromSpec {
                detail: "no chromosomes: a dataset must have at least one partition".to_owned(),
            });
        }
        let mut previous: Option<&ChromInterval> = None;
        for (i, c) in self.chroms.iter().enumerate() {
            if c.name.trim().is_empty() {
                return Err(TreesError::ChromSpec {
                    detail: format!("chromosome {i} has an empty name"),
                });
            }
            chromosome::validate_canonical(&c.name).map_err(|e| TreesError::ChromSpec {
                detail: format!(
                    "{e} A simulated chromosome must be named like a real one, because the \
                     generated reference's .fai is rejected otherwise"
                ),
            })?;
            if self.chroms[..i].iter().any(|other| other.name == c.name) {
                return Err(TreesError::ChromSpec {
                    detail: format!(
                        "chromosome '{}' appears more than once; ROAR partitions by name, so the \
                         two would be written into the same partition",
                        c.name
                    ),
                });
            }
            if !c.start.is_finite() || !c.end.is_finite() {
                return Err(TreesError::ChromSpec {
                    detail: format!(
                        "{} has a non-finite interval [{}, {})",
                        c.name, c.start, c.end
                    ),
                });
            }
            if c.start < 0.0 {
                return Err(TreesError::ChromSpec {
                    detail: format!(
                        "{} starts at {}, before the tree sequence's coordinate space",
                        c.name, c.start
                    ),
                });
            }
            if c.end <= c.start {
                return Err(TreesError::ChromSpec {
                    detail: format!(
                        "{} has the empty interval [{}, {}); intervals are half-open and must \
                         contain at least one coordinate",
                        c.name, c.start, c.end
                    ),
                });
            }
            if let Some(p) = previous {
                if c.start < p.end {
                    return Err(TreesError::ChromSpec {
                        detail: format!(
                            "{} starts at {} but {} runs to {}: chromosomes must be ascending and \
                             non-overlapping, since a coordinate belongs to exactly one of them",
                            c.name, c.start, p.name, p.end
                        ),
                    });
                }
            }
            previous = Some(c);
        }
        Ok(())
    }
}

/// Parse one `NAME:START-END` field. See [`ChromSpec::parse`].
fn parse_interval(field: &str) -> Result<ChromInterval> {
    let malformed = |what: &str| TreesError::ChromSpec {
        detail: format!("'{field}' is not a NAME:START-END chromosome interval: {what}"),
    };
    let (name, range) = field
        .rsplit_once(':')
        .ok_or_else(|| malformed("no ':' separating the name from the interval"))?;
    let (start, end) = range
        .split_once('-')
        .ok_or_else(|| malformed("no '-' separating START from END"))?;
    let coordinate = |text: &str, which: &str| -> Result<f64> {
        text.trim()
            .parse::<f64>()
            .map_err(|_| malformed(&format!("{which} '{}' is not a number", text.trim())))
    };
    Ok(ChromInterval::new(
        name.trim(),
        coordinate(start, "START")?,
        coordinate(end, "END")?,
    ))
}

impl FromStr for ChromSpec {
    type Err = TreesError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Renders the form [`ChromSpec::parse`] accepts, so a spec can be logged into a
/// run report and fed straight back in. `{}` on an integral `f64` prints no
/// decimal point, which is what makes the round trip exact for the whole-number
/// breakpoints every real spec uses.
impl fmt::Display for ChromSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, c) in self.chroms.iter().enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{}:{}-{}", c.name, c.start, c.end)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(s: &str) -> ChromSpec {
        ChromSpec::parse(s).expect("valid spec")
    }

    fn detail(err: TreesError) -> String {
        match err {
            TreesError::ChromSpec { detail } => detail,
            other => panic!("expected a ChromSpec error, got {other:?}"),
        }
    }

    /// The whole reason the module exists: chr2's numbering restarts at its own
    /// start. A spec that forwarded the raw tree-sequence coordinate would put
    /// this site at 250 instead of 150.
    #[test]
    fn each_chromosome_numbering_restarts_at_its_own_start() {
        let s = spec("chr1:0-100,chr2:100-300");
        let first = s.locate(10.0).expect("inside chr1");
        assert_eq!((first.index, first.name, first.local), (0, "chr1", 10.0));
        let second = s.locate(250.0).expect("inside chr2");
        assert_eq!((second.index, second.name), (1, "chr2"));
        assert_eq!(
            second.local, 150.0,
            "chr2 positions must not carry chr1's length as an offset"
        );
        assert_eq!(s.locate(100.0).expect("chr2 starts here").local, 0.0);
    }

    #[test]
    fn a_single_chromosome_covers_the_whole_coordinate_space() {
        let s = ChromSpec::single("chr1", 300.0).expect("valid");
        assert_eq!(s.len(), 1);
        assert_eq!(s.interval_of("chr1"), Some((0.0, 300.0)));
        assert_eq!(s.locate(0.0).expect("start").local, 0.0);
        assert_eq!(s.locate(299.999).expect("last").local, 299.999);
        assert_eq!(s.validate_for(300.0).expect("valid"), Gaps::default());
    }

    /// Half-open, at both ends and at an interior breakpoint: a coordinate equal
    /// to an `end` belongs to the next chromosome, never to two.
    #[test]
    fn interval_bounds_are_half_open() {
        let s = spec("chr1:0-100,chr2:100-200");
        assert_eq!(s.locate(99.999).expect("chr1").name, "chr1");
        assert_eq!(s.locate(100.0).expect("chr2").name, "chr2");
        assert!(s.locate(200.0).is_none(), "one past the last end");
        assert!(s.locate(-1.0).is_none());
        assert!(s.locate(f64::NAN).is_none());
        assert!(s.locate(f64::INFINITY).is_none());
    }

    #[test]
    fn coordinates_in_a_gap_belong_to_no_chromosome() {
        let s = spec("chr1:0-100,chr2:200-300");
        assert!(s.locate(150.0).is_none(), "sites in a gap are dropped");
        assert_eq!(s.locate(200.0).expect("chr2").local, 0.0);
    }

    /// Gaps are allowed but must be counted, including the leading and trailing
    /// ones — a spec that starts at 1000 silently discards every site before it.
    #[test]
    fn gaps_are_counted_and_measured() {
        let s = spec("chr1:100-200,chr2:300-400");
        let gaps = s.validate_for(500.0).expect("valid against 500");
        assert_eq!(gaps.count, 3, "leading, interior and trailing");
        assert_eq!(gaps.total_span, 100.0 + 100.0 + 100.0);
        assert!(!gaps.is_empty());
        assert!(gaps.to_string().contains("dropped"));

        let flush = spec("chr1:0-200,chr2:200-500");
        assert!(flush.validate_for(500.0).expect("valid").is_empty());
    }

    #[test]
    fn a_chromosome_past_the_sequence_length_is_rejected() {
        let s = spec("chr1:0-100,chr2:100-400");
        let d = detail(s.validate_for(300.0).expect_err("chr2 overruns"));
        assert!(d.contains("chr2") && d.contains("300"), "{d}");
        assert!(ChromSpec::single("chr1", 0.0).is_err(), "empty sequence");
        assert!(
            spec("chr1:0-300").validate_for(f64::NAN).is_err(),
            "a non-finite sequence length is not a usable bound"
        );
    }

    #[test]
    fn overlapping_or_descending_chromosomes_are_rejected() {
        let d = detail(ChromSpec::parse("chr1:0-200,chr2:100-300").expect_err("overlap"));
        assert!(d.contains("non-overlapping"), "{d}");
        let d = detail(ChromSpec::parse("chr2:200-300,chr1:0-100").expect_err("descending"));
        assert!(d.contains("ascending"), "{d}");
    }

    #[test]
    fn empty_and_reversed_intervals_are_rejected() {
        assert!(detail(ChromSpec::parse("chr1:100-100").expect_err("empty")).contains("empty"));
        assert!(detail(ChromSpec::parse("chr1:200-100").expect_err("reversed")).contains("empty"));
        assert!(ChromSpec::parse("chr1:-5-100").is_err(), "negative start");
    }

    #[test]
    fn duplicate_and_uncanonical_names_are_rejected() {
        let d = detail(ChromSpec::parse("chr1:0-100,chr1:100-200").expect_err("duplicate"));
        assert!(d.contains("more than once"), "{d}");
        let d = detail(ChromSpec::parse("1:0-100").expect_err("not canonical"));
        assert!(
            d.contains("chr1"),
            "the message must name the wanted form: {d}"
        );
        assert!(ChromSpec::parse("sim1:0-100").is_err(), "not a chromosome");
        assert!(ChromSpec::parse(":0-100").is_err(), "empty name");
    }

    #[test]
    fn malformed_fields_are_rejected_with_the_field_in_the_message() {
        for bad in [
            "",
            "  ",
            "chr1",
            "chr1:0",
            "chr1:a-100",
            "chr1:0-b",
            "chr1:0-100,",
        ] {
            let err = ChromSpec::parse(bad);
            assert!(err.is_err(), "'{bad}' must not parse");
        }
        let d = detail(ChromSpec::parse("chr1:0-b").expect_err("bad end"));
        assert!(d.contains("chr1:0-b") && d.contains("END"), "{d}");
    }

    #[test]
    fn parse_round_trips_through_display() {
        for text in ["chr1:0-300", "chr1:0-1000000,chr2:1000000-2500000"] {
            assert_eq!(spec(text).to_string(), text);
        }
        assert_eq!(
            spec(" chrX : 0 - 1e6 ").to_string(),
            "chrX:0-1000000",
            "whitespace and exponent forms normalise to the canonical rendering"
        );
    }

    #[test]
    fn serde_round_trip_preserves_order_and_bounds() {
        let s = spec("chr1:0-100,chr2:100-300");
        let json = serde_json::to_string(&s).expect("serialisable");
        let back: ChromSpec = serde_json::from_str(&json).expect("deserialisable");
        assert_eq!(back, s);
        assert_eq!(back.names().collect::<Vec<_>>(), ["chr1", "chr2"]);
    }

    /// Deserialisation bypasses `new`, so `validate_for` has to re-check the
    /// structure or a hand-edited plan file would fail per site instead of once.
    #[test]
    fn a_deserialised_spec_is_revalidated() {
        let json = r#"{"chroms":[{"name":"chr2","start":200.0,"end":300.0},
                                 {"name":"chr1","start":0.0,"end":100.0}]}"#;
        let s: ChromSpec = serde_json::from_str(json).expect("structurally parseable json");
        assert!(
            s.validate_for(300.0).is_err(),
            "descending chromosomes must be caught on use"
        );
    }

    #[test]
    fn intervals_are_retrievable_by_name_and_by_index() {
        let s = spec("chr1:0-100,chr2:100-300");
        assert_eq!(s.interval_of("chr2"), Some((100.0, 300.0)));
        assert_eq!(s.interval_of("chr3"), None);
        assert_eq!(s.interval_at(0), Some((0.0, 100.0)));
        assert_eq!(s.interval_at(2), None);
        assert_eq!(s.chroms()[1].span(), 200.0);
    }
}
