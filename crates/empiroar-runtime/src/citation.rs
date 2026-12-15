//! The citation for the build that is running.
//!
//! Hail's `hl.citation()` is the model: the string names the software, the
//! version this binary embedded, and the commit it was built from, so a
//! notebook can cite the run without a checkout of the repository. The facts
//! are the ones run metadata already records. A build with no commit falls
//! back to the repository URL rather than a commit URL that does not resolve.

/// Software title, matching `CITATION.cff`.
const SOFTWARE_TITLE: &str = "empiROAR";

/// Authors in `CITATION.cff` order, in the style `docs/references.md` uses.
/// The string ends with the initial's period.
const SOFTWARE_AUTHORS: &str = "Jakubosky, D., Avila, R., McInnes, G., Bartell, E., \
     Romer, Z., Stepanovich, G., Karra, N., Bruse, S., Cajes, B. & Gottesman, O.";

/// The same authors as a BibTeX `author` field.
const SOFTWARE_AUTHORS_BIBTEX: &str = "Jakubosky, David and Avila, Ricardo and \
     McInnes, Greg and Bartell, Eric and Romer, Zach and Stepanovich, Gabe and \
     Karra, Narayan and Bruse, Shannon and Cajes, Brian and Gottesman, Omri";

/// Repository the commit URL is rooted at.
const REPOSITORY_URL: &str = "https://github.com/empirico-oss/empiroar";

/// Citation for one build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Citation {
    version: String,
    commit: Option<String>,
}

impl Citation {
    /// The citation for the values this binary embedded at build time.
    pub fn for_this_build() -> Self {
        Self::new(
            crate::package_version(),
            crate::run_metadata::get_git_commit_hash_full(),
        )
    }

    /// A citation for an explicit version and commit.
    ///
    /// `commit` is the full SHA. `"unknown"` and a blank value are no commit:
    /// the citation then points at the repository rather than a commit URL.
    pub fn new(version: impl Into<String>, commit: &str) -> Self {
        let commit = commit.trim();
        let commit = if commit.is_empty() || commit == "unknown" {
            None
        } else {
            Some(commit.to_string())
        };
        Self {
            version: version.into(),
            commit,
        }
    }

    fn url(&self) -> String {
        match &self.commit {
            Some(commit) => format!("{REPOSITORY_URL}/commit/{commit}"),
            None => REPOSITORY_URL.to_string(),
        }
    }

    /// One sentence: author, title, version, and the URL for this build.
    pub fn plain(&self) -> String {
        // The authors already end with an initial's period, so the sentence
        // does not add another one between the authors and the title.
        format!(
            "{SOFTWARE_AUTHORS} {SOFTWARE_TITLE} {}. {}",
            self.version,
            self.url()
        )
    }

    /// One `@software` entry for this build.
    ///
    /// The version and the URL are the same facts [`Self::plain`] prints.
    /// There is no year: the running build does not know the year a paper
    /// should cite, and inventing one from the build clock would drift.
    pub fn bibtex(&self) -> String {
        format!(
            "@software{{empiroar,\n  \
             author = {{{SOFTWARE_AUTHORS_BIBTEX}}},\n  \
             title = {{{SOFTWARE_TITLE}}},\n  \
             version = {{{}}},\n  \
             url = {{{}}},\n\
             }}",
            self.version,
            self.url()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Citation, REPOSITORY_URL, SOFTWARE_AUTHORS, SOFTWARE_AUTHORS_BIBTEX, SOFTWARE_TITLE,
    };

    #[test]
    fn plain_citation_names_the_version_and_the_commit() {
        let citation = Citation::new("0.2.4", "abcdef1234567890abcdef1234567890abcdef12");
        assert_eq!(
            citation.plain(),
            format!(
                "{SOFTWARE_AUTHORS} {SOFTWARE_TITLE} 0.2.4. \
                 {REPOSITORY_URL}/commit/abcdef1234567890abcdef1234567890abcdef12"
            )
        );
    }

    #[test]
    fn missing_commit_points_at_the_repository() {
        for commit in ["unknown", "", "   "] {
            let citation = Citation::new("0.2.4", commit);
            assert_eq!(
                citation.plain(),
                format!("{SOFTWARE_AUTHORS} {SOFTWARE_TITLE} 0.2.4. {REPOSITORY_URL}")
            );
            assert!(!citation.bibtex().contains("/commit/"));
        }
    }

    #[test]
    fn bibtex_is_one_entry_with_the_same_facts() {
        let citation = Citation::new("0.2.4-dev.3+abc", "abc123");
        let bibtex = citation.bibtex();
        assert!(bibtex.starts_with("@software{empiroar,"));
        assert!(bibtex.contains("version = {0.2.4-dev.3+abc}"));
        assert!(bibtex.contains(&format!("url = {{{REPOSITORY_URL}/commit/abc123}}")));
        assert!(bibtex.trim_end().ends_with('}'));
        assert!(bibtex.contains(&format!("author = {{{SOFTWARE_AUTHORS_BIBTEX}}}")));
    }

    /// Both author strings list the `CITATION.cff` authors in its order, so
    /// the in-tool citation cannot drift from the file.
    #[test]
    fn authors_match_citation_cff() {
        let cff = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../CITATION.cff"));
        let field = |line: &str, key: &str| {
            line.trim()
                .trim_start_matches("- ")
                .strip_prefix(key)
                .map(|v| v.trim().trim_matches('"').to_string())
        };
        let mut authors = Vec::new();
        let mut given = None;
        for line in cff.lines() {
            if let Some(g) = field(line, "given-names:") {
                given = Some(g);
            } else if let Some(family) = field(line, "family-names:") {
                authors.push((
                    given.take().expect("given-names before family-names"),
                    family,
                ));
            }
        }
        assert_eq!(authors.len(), 10, "CITATION.cff authors: {authors:?}");

        let plain: Vec<String> = authors
            .iter()
            .map(|(g, f)| format!("{f}, {}.", &g[..1]))
            .collect();
        let (head, last) = plain.split_at(plain.len() - 1);
        assert_eq!(
            SOFTWARE_AUTHORS,
            format!("{} & {}", head.join(", "), last[0])
        );

        let bibtex: Vec<String> = authors.iter().map(|(g, f)| format!("{f}, {g}")).collect();
        assert_eq!(SOFTWARE_AUTHORS_BIBTEX, bibtex.join(" and "));
    }

    #[test]
    fn this_build_cites_the_embedded_version() {
        let citation = Citation::for_this_build();
        assert!(citation.plain().contains(crate::package_version()));
    }
}
