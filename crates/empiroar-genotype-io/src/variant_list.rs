//! A `--variant-list`, checked against the input's variant ids.
//!
//! A list in the wrong id spelling (`1:1:C:A` against stored `chr1:1:C:A`)
//! matches nothing, and a run that applied it silently would write an empty
//! output with exit 0. Every reader of a list feeds the ids it sees through one
//! [`VariantListMatcher`], so the refusal and the warning read the same.

use std::collections::HashSet;
use std::error::Error;

use log::warn;

pub struct VariantList {
    path: String,
    ids: HashSet<String>,
}

impl VariantList {
    pub fn load(path: &str) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            path: path.to_owned(),
            ids: empiroar_identity::variant_utils::load_id_set_from_file(path)?,
        })
    }

    pub fn contains(&self, variant_id: &str) -> bool {
        self.ids.contains(variant_id)
    }

    /// The listed ids, for a reader that plans its read from them.
    pub fn ids(&self) -> &HashSet<String> {
        &self.ids
    }

    pub fn matcher(&self) -> VariantListMatcher<'_> {
        VariantListMatcher {
            list: self,
            matched: HashSet::new(),
            input_variants: 0,
            example_input_id: None,
        }
    }

    pub fn into_ids(self) -> HashSet<String> {
        self.ids
    }
}

/// Which listed ids the input holds, accumulated one input id at a time.
pub struct VariantListMatcher<'a> {
    list: &'a VariantList,
    matched: HashSet<&'a str>,
    input_variants: usize,
    example_input_id: Option<String>,
}

impl<'a> VariantListMatcher<'a> {
    pub fn observe(&mut self, input_id: &str) {
        self.input_variants += 1;
        if self.example_input_id.is_none() {
            self.example_input_id = Some(input_id.to_owned());
        }
        if let Some(listed) = self.list.ids.get(input_id) {
            self.matched.insert(listed.as_str());
        }
    }

    /// Refuse a list that matches no input id; warn about listed ids that
    /// match none and return how many there were. Examples are the smallest
    /// id, so a message is reproducible.
    pub fn finish(self) -> Result<usize, Box<dyn Error>> {
        self.finish_with_input(|| None)
    }

    /// [`Self::finish`] for a reader that planned its read from the list.
    ///
    /// Such a reader opens only the row groups that can hold a listed id, so
    /// the ids it observed are never a sample of the input and a list in the
    /// wrong id spelling observes nothing at all. When nothing matched,
    /// `describe_input` supplies the input's variant count and one of its ids so
    /// the refusal still shows what the ids look like. It is not called on
    /// success, so a caller may do I/O in it.
    pub fn finish_planned(
        self,
        describe_input: impl FnOnce() -> (usize, Option<String>),
    ) -> Result<usize, Box<dyn Error>> {
        self.finish_with_input(|| Some(describe_input()))
    }

    fn finish_with_input(
        self,
        describe_input: impl FnOnce() -> Option<(usize, Option<String>)>,
    ) -> Result<usize, Box<dyn Error>> {
        let path = &self.list.path;
        let listed = self.list.ids.len();
        if self.matched.is_empty() {
            let (input_variants, example_input_id) =
                describe_input().unwrap_or((self.input_variants, self.example_input_id.clone()));
            let example_listed = self.list.ids.iter().min().map_or("", String::as_str);
            let input_hint = example_input_id
                .map(|id| format!("; the input's ids look like `{id}`"))
                .unwrap_or_default();
            return Err(format!(
                "--variant-list {path} matches none of the input's {input_variants} variants. It \
                 lists ids such as `{example_listed}`{input_hint}."
            )
            .into());
        }
        let missing = listed - self.matched.len();
        if missing > 0 {
            let example_missing = self
                .list
                .ids
                .iter()
                .filter(|id| !self.matched.contains(id.as_str()))
                .min()
                .map_or("", String::as_str);
            warn!(
                "--variant-list {path}: {missing} of {listed} listed ids are not in the input \
                 (for example `{example_missing}`); they are ignored."
            );
        }
        Ok(missing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(ids: &[&str]) -> VariantList {
        VariantList {
            path: "v.txt".to_owned(),
            ids: ids.iter().map(|id| id.to_string()).collect(),
        }
    }

    #[test]
    fn a_list_matching_nothing_quotes_a_listed_id_and_an_input_id() {
        let list = list(&["1:2:G:C", "1:1:C:A"]);
        let mut matcher = list.matcher();
        matcher.observe("chr1:1:C:A");
        matcher.observe("chr1:2:G:C");
        let err = matcher.finish().expect_err("nothing matched");
        assert_eq!(
            err.to_string(),
            "--variant-list v.txt matches none of the input's 2 variants. It lists ids such as \
             `1:1:C:A`; the input's ids look like `chr1:1:C:A`."
        );
    }

    #[test]
    fn a_planned_read_that_matched_nothing_describes_the_input_it_did_not_open() {
        let list = list(&["1:1:C:A"]);
        let matcher = list.matcher();
        let err = matcher
            .finish_planned(|| (7, Some("chr1:1:C:A".to_owned())))
            .expect_err("nothing matched");
        assert_eq!(
            err.to_string(),
            "--variant-list v.txt matches none of the input's 7 variants. It lists ids such as \
             `1:1:C:A`; the input's ids look like `chr1:1:C:A`."
        );
    }

    #[test]
    fn an_unavailable_input_example_is_not_quoted() {
        let list = list(&["1:1:C:A"]);
        let err = list
            .matcher()
            .finish_planned(|| (7, None))
            .expect_err("nothing matched");
        assert_eq!(
            err.to_string(),
            "--variant-list v.txt matches none of the input's 7 variants. It lists ids such as \
             `1:1:C:A`."
        );
    }

    #[test]
    fn a_planned_read_that_matched_does_not_describe_the_input() {
        let list = list(&["chr1:1:C:A", "chr1:2:G:C"]);
        let mut matcher = list.matcher();
        matcher.observe("chr1:1:C:A");
        let missing = matcher
            .finish_planned(|| panic!("the input is described only on a refusal"))
            .expect("one listed id matched");
        assert_eq!(missing, 1);
    }

    #[test]
    fn a_partial_match_is_accepted_and_counts_what_is_missing() {
        let list = list(&["chr1:1:C:A", "1:2:G:C", "1:3:G:T"]);
        let mut matcher = list.matcher();
        matcher.observe("chr1:1:C:A");
        matcher.observe("chr1:2:G:C");
        assert_eq!(matcher.finish().expect("one listed id is in the input"), 2);
    }

    #[test]
    fn a_full_match_has_nothing_missing() {
        let list = list(&["chr1:1:C:A"]);
        let mut matcher = list.matcher();
        matcher.observe("chr1:1:C:A");
        matcher.observe("chr1:1:C:A");
        assert_eq!(matcher.finish().expect("matched"), 0);
    }
}
