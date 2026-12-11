//! How a format's genotype evidence becomes ROAR hard calls.
//!
//! Two types, because the user and the format each know half of the answer.
//! [`HardCallChoice`] is what the user asked for: a rule and the threshold it
//! uses. [`HardCallRule`] is what a format resolved that ask to: the same choice
//! plus the [`SourceField`] it reads, which depends on what the input declares
//! and so is known only once the format has read its header.
//! [`resolve_hard_call_rule`] is the one place a choice becomes a rule, and
//! [`HardCallRuleError`] holds the one copy of the refusal text every format
//! prints.
//!
//! The rules, with `p` the minimum probability and `t` the maximum dosage
//! distance:
//!
//! * `file`: the hard calls stored in the input, unchanged.
//! * `probability`: the genotype with the largest probability, if that
//!   probability is at least `p`; otherwise missing.
//! * `dosage`: with `d` the expected ALT dosage on a `0..=2` scale, het when
//!   `1 - t <= d <= 1 + t`, else hom-ref when `0 <= d <= t`, else hom-alt when
//!   `2 - t <= d <= 2`; otherwise missing. See [`nearest_dosage`].

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::genotype_calling::HardCall;

const DEFAULT_MIN_PROBABILITY: f32 = 0.9;
const DEFAULT_MAX_DOSAGE_DISTANCE: f32 = 0.1;
/// At 0.5 the three dosage windows tile `[0, 2]`; beyond it they overlap.
const MAX_DOSAGE_DISTANCE_LIMIT: f32 = 0.5;
const MAX_PROBABILITY: f32 = 1.0;

const MIN_PROBABILITY_FLAG: &str = "--hard-call-min-probability";
const MAX_DOSAGE_DISTANCE_FLAG: &str = "--hard-call-max-dosage-distance";

/// Width of the widest rule name, so the rule list's descriptions align.
const RULE_NAME_WIDTH: usize = 11;
/// Indent of a description's continuation line: `"  --hard-calls "`, the
/// padded name, and the three-space gutter.
const CONTINUATION_INDENT: &str = "                             ";

/// The value of `--hard-calls`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum HardCallRuleName {
    /// Use the hard calls stored in the input.
    File,
    /// Call the most probable genotype if its probability clears a floor.
    Probability,
    /// Call the nearest whole genotype if the dosage is close enough to it.
    Dosage,
}

impl HardCallRuleName {
    fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Probability => "probability",
            Self::Dosage => "dosage",
        }
    }
}

impl fmt::Display for HardCallRuleName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// The rule the user asked for, with the threshold it uses.
///
/// Equality compares [`Self::fingerprint_fragment`], so two thresholds equal to
/// six decimals are the same choice, and `-0.0` is `0.0`. That is the precision
/// `metadata.json` and the sidecar fingerprints are compared at, and string
/// equality keeps `Eq` lawful for a NaN threshold that `validate` would refuse
/// anyway.
///
/// Thresholds are held at that same six-decimal precision wherever a choice
/// enters from outside: [`Self::from_parts`], [`resolve_hard_call_rule`] and
/// deserialization each check the range on the value as given, then round it,
/// so the threshold calls are made with is the one equality, fingerprints and
/// merges compare.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "rule", rename_all = "kebab-case")]
pub enum HardCallChoice {
    File,
    Probability {
        /// In `[0, 1]`, held at six decimals, with `-0.0` as `0.0`.
        #[serde(deserialize_with = "deserialize_min_probability")]
        min_probability: f32,
    },
    Dosage {
        /// In `[0, 0.5]`, held at six decimals, with `-0.0` as `0.0`.
        #[serde(deserialize_with = "deserialize_max_dosage_distance")]
        max_dosage_distance: f32,
    },
}

impl HardCallChoice {
    /// Build a choice from `--hard-calls` and the two threshold flags.
    ///
    /// A threshold given with a rule that does not use it is refused rather than
    /// ignored. A rule given without its threshold takes empiroar's default:
    /// 0.9 for `probability`, 0.1 for `dosage`. A given threshold is checked
    /// against its range exactly as given, so a value outside it (including NaN
    /// and infinities) is refused with that value; an accepted one is then held
    /// at six decimals, with `-0.0` as `0.0`.
    pub fn from_parts(
        name: HardCallRuleName,
        min_probability: Option<f64>,
        max_dosage_distance: Option<f64>,
    ) -> Result<Self, HardCallRuleError> {
        if name != HardCallRuleName::Probability && min_probability.is_some() {
            return Err(HardCallRuleError::ThresholdUnused {
                flag: MIN_PROBABILITY_FLAG,
                uses: HardCallRuleName::Probability,
                rule: name,
            });
        }
        if name != HardCallRuleName::Dosage && max_dosage_distance.is_some() {
            return Err(HardCallRuleError::ThresholdUnused {
                flag: MAX_DOSAGE_DISTANCE_FLAG,
                uses: HardCallRuleName::Dosage,
                rule: name,
            });
        }
        Ok(match name {
            HardCallRuleName::File => Self::File,
            HardCallRuleName::Probability => Self::Probability {
                min_probability: given_threshold(
                    MIN_PROBABILITY_FLAG,
                    min_probability,
                    MAX_PROBABILITY,
                )?
                .unwrap_or(DEFAULT_MIN_PROBABILITY),
            },
            HardCallRuleName::Dosage => Self::Dosage {
                max_dosage_distance: given_threshold(
                    MAX_DOSAGE_DISTANCE_FLAG,
                    max_dosage_distance,
                    MAX_DOSAGE_DISTANCE_LIMIT,
                )?
                .unwrap_or(DEFAULT_MAX_DOSAGE_DISTANCE),
            },
        })
    }

    pub fn name(&self) -> HardCallRuleName {
        match self {
            Self::File => HardCallRuleName::File,
            Self::Probability { .. } => HardCallRuleName::Probability,
            Self::Dosage { .. } => HardCallRuleName::Dosage,
        }
    }

    /// Require `0 <= min_probability <= 1` and `0 <= max_dosage_distance <= 0.5`.
    fn validate(&self) -> Result<(), HardCallRuleError> {
        let (flag, value, max) = match *self {
            Self::File => return Ok(()),
            Self::Probability { min_probability } => {
                (MIN_PROBABILITY_FLAG, min_probability, MAX_PROBABILITY)
            }
            Self::Dosage {
                max_dosage_distance,
            } => (
                MAX_DOSAGE_DISTANCE_FLAG,
                max_dosage_distance,
                MAX_DOSAGE_DISTANCE_LIMIT,
            ),
        };
        let value = f64::from(value);
        if in_range(value, max) {
            Ok(())
        } else {
            Err(HardCallRuleError::ThresholdOutOfRange { flag, value, max })
        }
    }

    /// The canonical form of this choice: the rule name, and its threshold to six
    /// decimals. Shared by every sidecar fingerprint that depends on the choice.
    pub fn fingerprint_fragment(&self) -> String {
        match self.canonical() {
            Self::File => "file".to_string(),
            Self::Probability { min_probability } => format!("probability:{min_probability:.6}"),
            Self::Dosage {
                max_dosage_distance,
            } => format!("dosage:{max_dosage_distance:.6}"),
        }
    }

    /// This choice with its threshold at the value equality compares: rounded to
    /// six decimals, with `-0.0` as `0.0`. Equal choices have bit-identical
    /// canonical forms.
    fn canonical(self) -> Self {
        match self {
            Self::File => Self::File,
            Self::Probability { min_probability } => Self::Probability {
                min_probability: canonical_threshold(min_probability.into()),
            },
            Self::Dosage {
                max_dosage_distance,
            } => Self::Dosage {
                max_dosage_distance: canonical_threshold(max_dosage_distance.into()),
            },
        }
    }
}

/// `value` rounded to six decimals, as the nearest f32, with `-0.0` as `0.0`.
///
/// Rounds the exact value it is given, so a flag's f64 is rounded once rather
/// than first to f32 and then to six decimals.
fn canonical_threshold(value: f64) -> f32 {
    let rounded: f32 = format!("{value:.6}")
        .parse()
        .expect("a formatted float parses as an f32");
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// `0 <= value <= max`; false for NaN.
fn in_range(value: f64, max: f32) -> bool {
    (0.0..=f64::from(max)).contains(&value)
}

/// A threshold flag's value, checked against `[0, max]` exactly as given and
/// then held at six decimals.
///
/// Rounding an in-range value cannot leave the range: both edges are six-decimal
/// values exactly representable in f32, and rounding to six decimals and then
/// to the nearest f32 are each monotone and fix them.
fn given_threshold(
    flag: &'static str,
    value: Option<f64>,
    max: f32,
) -> Result<Option<f32>, HardCallRuleError> {
    value
        .map(|value| {
            if in_range(value, max) {
                Ok(canonical_threshold(value))
            } else {
                Err(HardCallRuleError::ThresholdOutOfRange { flag, value, max })
            }
        })
        .transpose()
}

fn deserialize_min_probability<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<f32, D::Error> {
    recorded_threshold(deserializer, "min_probability", MAX_PROBABILITY)
}

fn deserialize_max_dosage_distance<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<f32, D::Error> {
    recorded_threshold(
        deserializer,
        "max_dosage_distance",
        MAX_DOSAGE_DISTANCE_LIMIT,
    )
}

/// A recorded threshold, refused outside `[0, max]` as written, as a flag value
/// is, and otherwise held at six decimals.
fn recorded_threshold<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
    key: &str,
    max: f32,
) -> Result<f32, D::Error> {
    let value = f64::deserialize(deserializer)?;
    if in_range(value, max) {
        Ok(canonical_threshold(value))
    } else {
        Err(serde::de::Error::custom(format!(
            "{key} must be between 0 and {max}, got {value}"
        )))
    }
}

impl PartialEq for HardCallChoice {
    fn eq(&self, other: &Self) -> bool {
        self.fingerprint_fragment() == other.fingerprint_fragment()
    }
}

impl Eq for HardCallChoice {}

/// The field of an input a rule reads, named as the input names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SourceField {
    #[serde(rename = "GT")]
    Gt,
    #[serde(rename = "DS")]
    Ds,
    #[serde(rename = "GP")]
    Gp,
    #[serde(rename = "probabilities")]
    Probabilities,
    #[serde(rename = "hard-call track")]
    HardCallTrack,
    #[serde(rename = "genotypes")]
    Genotypes,
}

impl SourceField {
    fn as_str(self) -> &'static str {
        match self {
            Self::Gt => "GT",
            Self::Ds => "DS",
            Self::Gp => "GP",
            Self::Probabilities => "probabilities",
            Self::HardCallTrack => "hard-call track",
            Self::Genotypes => "genotypes",
        }
    }

    /// The name as a sentence object: field names stand alone, the rest take
    /// an article.
    fn in_prose(self) -> &'static str {
        match self {
            Self::Gt => "GT",
            Self::Ds => "DS",
            Self::Gp => "GP",
            Self::Probabilities => "the probabilities",
            Self::HardCallTrack => "the hard-call track",
            Self::Genotypes => "the genotypes",
        }
    }
}

impl fmt::Display for SourceField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// The recorded name of a field that differs between merged data.
const MIXED_FIELD: &str = "mixed";

/// A choice resolved against one input: the rule, its threshold, and the field
/// it reads.
///
/// Serialized flat, as `metadata.json` stores it:
/// `{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}`. The field is
/// `"mixed"` when [`Self::merged_with`] combined data made by the same rule from
/// different source fields; nothing else produces that value. Every way to
/// build a rule holds its threshold at six decimals, so equal rules are equal
/// to the bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardCallRule {
    #[serde(flatten)]
    choice: HardCallChoice,
    #[serde(with = "recorded_field")]
    field: Option<SourceField>,
}

impl HardCallRule {
    /// The rule of an input that stores only hard calls.
    pub fn file(field: SourceField) -> Self {
        Self {
            choice: HardCallChoice::File,
            field: Some(field),
        }
    }

    pub fn choice(&self) -> HardCallChoice {
        self.choice
    }

    /// The field a decoder of `input` reads, asked once when the decoder is
    /// configured rather than per sample. A merged rule names no field, and is
    /// refused naming `input`, as every other refusal does.
    pub fn read_field(&self, input: &str) -> Result<SourceField, HardCallRuleError> {
        self.field.ok_or_else(|| HardCallRuleError::MergedField {
            input: input.to_owned(),
            rule: *self,
        })
    }

    /// The rule describing data made under `self` together with data made under
    /// `other`, or `None` when they were made by a different rule or threshold.
    ///
    /// Differing fields merge to `"mixed"`, which absorbs every field, and the
    /// choice must be equal. Both parts are commutative and associative, and
    /// equal choices are equal to the bit, so merging the same rules in any order
    /// records the same bytes.
    pub fn merged_with(self, other: Self) -> Option<Self> {
        if self.choice != other.choice {
            return None;
        }
        let field = if self.field == other.field {
            self.field
        } else {
            None
        };
        Some(Self { field, ..self })
    }
}

impl fmt::Display for HardCallRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.choice.name();
        let field = self.field.map_or(MIXED_FIELD, SourceField::as_str);
        match self.choice {
            HardCallChoice::File => write!(f, "{name} ({field})"),
            HardCallChoice::Probability { min_probability } => {
                write!(f, "{name} ({field}, min probability {min_probability})")
            }
            HardCallChoice::Dosage {
                max_dosage_distance,
            } => write!(
                f,
                "{name} ({field}, max dosage distance {max_dosage_distance})"
            ),
        }
    }
}

/// `HardCallRule::field` on the wire: a [`SourceField`] name, or `"mixed"` for
/// `None`.
mod recorded_field {
    use serde::de::IntoDeserializer;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::{SourceField, MIXED_FIELD};

    pub(super) fn serialize<S: Serializer>(
        field: &Option<SourceField>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match field {
            Some(field) => field.serialize(serializer),
            None => serializer.serialize_str(MIXED_FIELD),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<SourceField>, D::Error> {
        let name = String::deserialize(deserializer)?;
        if name == MIXED_FIELD {
            return Ok(None);
        }
        SourceField::deserialize(name.as_str().into_deserializer()).map(Some)
    }
}

/// An input that carries probabilities or dosages, which is what makes a choice
/// required.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DosageEvidence {
    stores: &'static str,
}

impl DosageEvidence {
    /// `stores` is a plural noun phrase for what the input carries, such as
    /// `"genotype probabilities"`.
    pub fn new(stores: &'static str) -> Self {
        Self { stores }
    }
}

/// One input's answer for each rule: the field the rule reads, or why the input
/// cannot supply it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleSupport {
    pub file: Result<SourceField, &'static str>,
    pub probability: Result<SourceField, &'static str>,
    pub dosage: Result<SourceField, &'static str>,
}

impl RuleSupport {
    fn reads(&self, name: HardCallRuleName) -> Result<SourceField, &'static str> {
        match name {
            HardCallRuleName::File => self.file,
            HardCallRuleName::Probability => self.probability,
            HardCallRuleName::Dosage => self.dosage,
        }
    }

    fn available(&self) -> impl Iterator<Item = (HardCallRuleName, SourceField)> + '_ {
        [
            HardCallRuleName::File,
            HardCallRuleName::Probability,
            HardCallRuleName::Dosage,
        ]
        .into_iter()
        .filter_map(|name| self.reads(name).ok().map(|field| (name, field)))
    }

    /// One line per rule this input can supply, each with the flag that tunes it.
    fn write_rules(
        &self,
        f: &mut fmt::Formatter<'_>,
        evidence: Option<&DosageEvidence>,
    ) -> fmt::Result {
        for (name, field) in self.available() {
            write!(f, "\n  --hard-calls {name:<RULE_NAME_WIDTH$}   ")?;
            match name {
                HardCallRuleName::File => {
                    write!(f, "use {} as written", field.in_prose())?;
                    if let Some(evidence) = evidence {
                        write!(f, "; the {} are ignored", evidence.stores)?;
                    }
                }
                HardCallRuleName::Probability => write!(
                    f,
                    "most probable genotype if its probability is at least \
                     {DEFAULT_MIN_PROBABILITY}\n{CONTINUATION_INDENT}(tune with \
                     {MIN_PROBABILITY_FLAG})"
                )?,
                HardCallRuleName::Dosage => write!(
                    f,
                    "nearest whole genotype if the dosage is within \
                     {DEFAULT_MAX_DOSAGE_DISTANCE} of it\n{CONTINUATION_INDENT}(tune with \
                     {MAX_DOSAGE_DISTANCE_FLAG})"
                )?,
            }
        }
        Ok(())
    }
}

/// Why a choice could not be made or resolved. `Display` is the user-facing
/// text, shared by every format.
#[derive(Debug, Clone, PartialEq)]
pub enum HardCallRuleError {
    /// A threshold flag was given with `rule`, which does not use it; `uses` is
    /// the rule that does.
    ThresholdUnused {
        flag: &'static str,
        uses: HardCallRuleName,
        rule: HardCallRuleName,
    },
    /// A threshold outside `[0, max]`.
    ThresholdOutOfRange {
        flag: &'static str,
        value: f64,
        max: f32,
    },
    /// The input carries probabilities or dosages and no rule was chosen.
    ChoiceRequired {
        input: String,
        evidence: DosageEvidence,
        supported: RuleSupport,
    },
    /// The chosen rule is one the input cannot supply.
    Unsupported {
        input: String,
        rule: HardCallRuleName,
        reason: &'static str,
        evidence: Option<DosageEvidence>,
        supported: RuleSupport,
    },
    /// A decoder of `input` was given a merged rule, which names no field.
    MergedField { input: String, rule: HardCallRule },
}

impl fmt::Display for HardCallRuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThresholdUnused { flag, uses, rule } => write!(
                f,
                "{flag} applies only to --hard-calls {uses}, not --hard-calls {rule}"
            ),
            Self::ThresholdOutOfRange { flag, value, max } => {
                write!(f, "{flag} must be between 0 and {max}, got {value}")
            }
            Self::ChoiceRequired {
                input,
                evidence,
                supported,
            } => {
                let alongside = if supported.file.is_ok() {
                    " as well as hard calls"
                } else {
                    ", not hard calls"
                };
                write!(
                    f,
                    "{input} stores {}{alongside}. Choose how hard calls are made:",
                    evidence.stores
                )?;
                supported.write_rules(f, Some(evidence))?;
                write!(
                    f,
                    "\nempiroar analyses hard calls only; the {} stay in {input} and are not \
                     copied.",
                    evidence.stores
                )
            }
            Self::Unsupported {
                input,
                rule,
                reason,
                evidence,
                supported,
            } => {
                write!(
                    f,
                    "--hard-calls {rule} cannot be used with {input}: {reason}."
                )?;
                if supported.available().next().is_some() {
                    f.write_str(" Choose one of:")?;
                    supported.write_rules(f, evidence.as_ref())?;
                }
                Ok(())
            }
            Self::MergedField { input, rule } => write!(
                f,
                "hard-call rule {rule} cannot decode {input}: it was merged from data read from \
                 different source fields, so it names no field to read."
            ),
        }
    }
}

impl std::error::Error for HardCallRuleError {}

/// Resolve the user's choice against what one input supplies.
///
/// `input` is the name the user knows the input by, for the refusal. `found` is the input's probabilities or dosages, if it carries any; `None`
/// means it stores only hard calls. With no choice, such an input implies
/// `file`, and any other input is refused with the rules it can supply. A chosen
/// rule is validated, has its threshold rounded to six decimals, then is
/// resolved to the field `supported` names for it, or refused with the reason
/// `supported` gives.
pub fn resolve_hard_call_rule(
    input: &str,
    found: Option<&DosageEvidence>,
    supported: &RuleSupport,
    choice: Option<HardCallChoice>,
) -> Result<HardCallRule, HardCallRuleError> {
    let choice = match (choice, found) {
        (Some(choice), _) => {
            choice.validate()?;
            choice.canonical()
        }
        (None, None) => HardCallChoice::File,
        (None, Some(evidence)) => {
            return Err(HardCallRuleError::ChoiceRequired {
                input: input.to_owned(),
                evidence: *evidence,
                supported: *supported,
            })
        }
    };
    match supported.reads(choice.name()) {
        Ok(field) => Ok(HardCallRule {
            choice,
            field: Some(field),
        }),
        Err(reason) => Err(HardCallRuleError::Unsupported {
            input: input.to_owned(),
            rule: choice.name(),
            reason,
            evidence: found.copied(),
            supported: *supported,
        }),
    }
}

/// The three closed dosage windows for a maximum distance `t`, computed once per
/// run rather than once per sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DosageWindows {
    hom_ref_max: f32,
    het_min: f32,
    het_max: f32,
    hom_alt_min: f32,
}

impl DosageWindows {
    /// The bounds are `t`, `1 - t`, `1 + t` and `2 - t`, each computed once in
    /// f32. `t` is expected in `[0, 0.5]`, as [`resolve_hard_call_rule`]
    /// guarantees for the rule it returns.
    pub fn new(max_dosage_distance: f32) -> Self {
        Self {
            hom_ref_max: max_dosage_distance,
            het_min: 1.0 - max_dosage_distance,
            het_max: 1.0 + max_dosage_distance,
            hom_alt_min: 2.0 - max_dosage_distance,
        }
    }
}

/// Call a dosage `d` on the `0..=2` scale as the nearest whole genotype within
/// the windows' distance `t`.
///
/// Het when `1 - t <= d <= 1 + t`, else hom-ref when `0 <= d <= t`, else
/// hom-alt when `2 - t <= d <= 2`. Het is tested first, so a dosage on a shared
/// edge (possible only at `t = 0.5`) is het. A non-finite dosage, one outside
/// `[0, 2]`, or one between windows is [`HardCall::Missing`].
#[inline]
pub fn nearest_dosage(dosage: f32, windows: &DosageWindows) -> HardCall {
    if !(0.0..=2.0).contains(&dosage) {
        HardCall::Missing
    } else if windows.het_min <= dosage && dosage <= windows.het_max {
        HardCall::Het
    } else if dosage <= windows.hom_ref_max {
        HardCall::HomRef
    } else if windows.hom_alt_min <= dosage {
        HardCall::HomAlt
    } else {
        HardCall::Missing
    }
}

/// The expected number of ALT copies: the sum of `probabilities[i] * copies[i]`
/// over the present probabilities.
///
/// The sum accumulates in index order in f32. Addition in f32 is not
/// associative, so any other order can move a dosage across a window edge and
/// change a call. The result is on the sample's own ploidy scale; a caller
/// comparing against the `0..=2` windows rescales by `2 / ploidy`.
///
/// Both slices are indexed by genotype, so a caller passes equal lengths. The
/// lengths are not checked: the sum stops at the end of the shorter slice, and
/// entries past it in the longer one contribute nothing.
#[inline]
pub fn expected_alt_copies(probabilities: &[Option<f32>], copies: &[u8]) -> f32 {
    let mut dosage = 0.0f32;
    for (probability, &copies) in probabilities.iter().zip(copies) {
        if let Some(probability) = probability {
            dosage += probability * copies as f32;
        }
    }
    dosage
}
