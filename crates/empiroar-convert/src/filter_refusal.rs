//! How `convert` words the refusal of a variant or sample filter.
//!
//! The CLI's mode matrix refuses these at parse time, and each library entry
//! refuses them again for configs that never passed through clap. Both build
//! the message here, so the same mistake reads the same from either.

/// What a filter selects. The CLI's mode matrix groups flags by this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKind {
    VariantList,
    Threshold,
    KeepSamples,
    DropSamples,
}

/// A filter flag the caller gave, with its value spelled for a command line.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterFlag {
    kind: FilterKind,
    flag: &'static str,
    value: String,
}

impl FilterFlag {
    fn new(kind: FilterKind, flag: &'static str, value: impl ToString) -> Self {
        Self {
            kind,
            flag,
            value: value.to_string(),
        }
    }

    /// An `f64` the way a user types it: `0.45`, `1e-6`.
    fn threshold(flag: &'static str, value: f64) -> Self {
        Self::new(FilterKind::Threshold, flag, format!("{value:?}"))
    }

    pub fn kind(&self) -> FilterKind {
        self.kind
    }

    pub fn flag(&self) -> &'static str {
        self.flag
    }
}

/// Every variant and sample filter `convert` takes, borrowed from whichever
/// config holds them: the CLI's arguments or a library `ConvertConfig`.
///
/// The single place that names, orders and spells them. Each caller fills it
/// with a struct literal, so a filter added here does not compile until every
/// caller supplies it.
pub struct RowFilterValues<'a> {
    pub variant_list: Option<&'a str>,
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    pub max_missing: Option<f64>,
    pub min_hwe: Option<f64>,
    pub filter_samples: Option<&'a str>,
    pub exclude_samples: Option<&'a str>,
}

impl RowFilterValues<'_> {
    /// The filters that were given, in `--help` order.
    pub fn given(&self) -> Vec<FilterFlag> {
        use FilterKind::{DropSamples, KeepSamples, Threshold, VariantList};
        let count = |flag, value: Option<u32>| value.map(|v| FilterFlag::new(Threshold, flag, v));
        let threshold = |flag, value: Option<f64>| value.map(|v| FilterFlag::threshold(flag, v));
        [
            self.variant_list
                .map(|v| FilterFlag::new(VariantList, "--variant-list", v)),
            count("--min-mac", self.min_mac),
            count("--max-mac", self.max_mac),
            threshold("--min-maf", self.min_maf),
            threshold("--max-maf", self.max_maf),
            threshold("--max-missing", self.max_missing),
            threshold("--min-hwe", self.min_hwe),
            self.filter_samples
                .map(|v| FilterFlag::new(KeepSamples, "--filter-samples", v)),
            self.exclude_samples
                .map(|v| FilterFlag::new(DropSamples, "--exclude-samples", v)),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// `convert --from roar` given a filter: it only rewrites layout, so the
/// remedy is `variant-filter`, spelled as a command built from the caller's
/// own arguments.
pub fn roar_rewrite(
    input: Option<&str>,
    output: &str,
    filters: &[FilterFlag],
    relayout: bool,
) -> String {
    let mut command = vec![
        "empiroar variant-filter -i".to_owned(),
        input.map_or_else(|| "<input>".to_owned(), shell_word),
        "-o".to_owned(),
        shell_word(output),
    ];
    for filter in filters {
        command.push(variant_filter_spelling(filter.flag).to_owned());
        command.push(shell_word(&filter.value));
    }
    let mut message = format!(
        "{} cannot be used with `--from roar`: it rewrites a roar dataset's layout and does \
         not filter it. Filter with `variant-filter` instead:\n    {}",
        names(filters).join(", "),
        command.join(" ")
    );
    if relayout {
        message.push_str(
            "\n`variant-filter` keeps the input's sample order; run `convert --from roar` on \
             its output to apply --optimize-layout.",
        );
    }
    message
}

/// An ingest whose plan counts unfiltered rows. `mode` is already quoted.
pub fn ingest(mode: &str, flags: &[&str]) -> String {
    format!(
        "{} cannot be used with {mode}: the ingest plan's row anchors count unfiltered rows, so \
         dropping rows between the reader and the writer would make an ordinal mean two \
         different things. Convert first, then filter the roar dataset with `variant-filter`.",
        flags.join(", ")
    )
}

/// `--concat-samples`, which writes every shared site and every sample.
pub fn concat(flags: &[&str]) -> String {
    format!(
        "{} cannot be used with --concat-samples: concat writes every shared site and every \
         sample. Concatenate first, then filter the merged roar dataset with `variant-filter`.",
        flags.join(", ")
    )
}

/// A mode that keeps samples by `--filter-samples` but has no exclude list.
/// `mode` is already quoted.
pub fn exclude_samples(mode: &str) -> String {
    format!(
        "--exclude-samples is not supported by {mode}; name the samples to keep with \
         --filter-samples."
    )
}

fn names(filters: &[FilterFlag]) -> Vec<&'static str> {
    filters.iter().map(FilterFlag::flag).collect()
}

/// `variant-filter` takes every convert filter flag under the same name except
/// the cohort list.
fn variant_filter_spelling(convert_flag: &'static str) -> &'static str {
    match convert_flag {
        "--filter-samples" => "--include-samples",
        other => other,
    }
}

/// `word`, quoted only when a POSIX shell would split or expand it.
fn shell_word(word: &str) -> String {
    let plain = !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=,+@%".contains(c));
    if plain {
        word.to_owned()
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_roar_remedy_is_a_command_built_from_the_callers_arguments() {
        let message = roar_rewrite(
            Some("in.roar"),
            "my out.roar",
            &[
                FilterFlag::threshold("--min-maf", 0.45),
                FilterFlag::new(FilterKind::KeepSamples, "--filter-samples", "keep.txt"),
                FilterFlag::threshold("--min-hwe", 1e-6),
            ],
            false,
        );
        assert_eq!(
            message,
            "--min-maf, --filter-samples, --min-hwe cannot be used with `--from roar`: it \
             rewrites a roar dataset's layout and does not filter it. Filter with \
             `variant-filter` instead:\n    empiroar variant-filter -i in.roar -o 'my out.roar' \
             --min-maf 0.45 --include-samples keep.txt --min-hwe 1e-6"
        );
    }

    #[test]
    fn the_layout_note_appears_only_when_a_layout_was_asked_for() {
        let filters = [FilterFlag::new(
            FilterKind::VariantList,
            "--variant-list",
            "v.txt",
        )];
        assert!(!roar_rewrite(Some("a"), "b", &filters, false).contains("--optimize-layout"));
        assert!(roar_rewrite(Some("a"), "b", &filters, true)
            .ends_with("run `convert --from roar` on its output to apply --optimize-layout."));
    }

    #[test]
    fn a_missing_input_is_a_placeholder_not_an_empty_word() {
        let filters = [FilterFlag::new(
            FilterKind::VariantList,
            "--variant-list",
            "v.txt",
        )];
        assert!(roar_rewrite(None, "out.roar", &filters, false)
            .ends_with("empiroar variant-filter -i <input> -o out.roar --variant-list v.txt"));
    }

    #[test]
    fn a_word_with_a_quote_survives_the_shell() {
        assert_eq!(shell_word("it's.txt"), r"'it'\''s.txt'");
        assert_eq!(shell_word("gs://bucket/a.roar"), "gs://bucket/a.roar");
    }
}
