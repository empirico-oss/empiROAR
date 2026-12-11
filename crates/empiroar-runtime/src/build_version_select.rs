//! Version selection shared by `build.rs` and the crate tests.
//!
//! A build script compiles this file through `#[path]` and cannot call into
//! the crate it is building, so the selection stays free of `env!` and of
//! every runtime dependency. `build.rs` reads the environment and calls
//! [`select_build_version`]. The functions stay `pub` for that include and
//! for this file's tests; the parent module does not re-export them.

/// Choose the embedded version: a non-blank override, otherwise the manifest.
///
/// The override is trimmed. The fallback is a closure so the manifest is not
/// read when an override is present.
pub fn select_build_version(
    override_value: Option<&str>,
    manifest_version: impl FnOnce() -> String,
) -> String {
    match override_value.map(str::trim) {
        Some(value) if !value.is_empty() => value.to_string(),
        _ => manifest_version(),
    }
}

/// Parse `EMPIROAR_BUILD_VERSION` from an already-read stamp file.
///
/// Returns the first non-empty assignment, with the same quote trimming the
/// generator's double-quoted values need. `None` means the assignment is
/// missing or the value is blank. A missing file is the caller's fallback,
/// not a parse result.
pub fn parse_stamp_assignment(text: &str) -> Option<String> {
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "EMPIROAR_BUILD_VERSION" {
            continue;
        }
        let value = value.trim().trim_matches('"').trim();
        if !value.is_empty() {
            return Some(value.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{parse_stamp_assignment, select_build_version};

    #[test]
    fn override_wins_and_skips_the_manifest() {
        let version = select_build_version(Some("0.2.4-dev.3+abc1234"), || {
            panic!("manifest must not be read when an override is set")
        });
        assert_eq!(version, "0.2.4-dev.3+abc1234");
    }

    #[test]
    fn unset_or_blank_falls_back_to_the_manifest() {
        assert_eq!(select_build_version(None, || "0.1.2".to_string()), "0.1.2");
        for blank in ["", "   ", "\t\n"] {
            assert_eq!(
                select_build_version(Some(blank), || "0.1.2".to_string()),
                "0.1.2"
            );
        }
    }

    #[test]
    fn override_is_trimmed() {
        assert_eq!(
            select_build_version(Some("  0.2.4\n"), || unreachable!()),
            "0.2.4"
        );
    }

    #[test]
    fn stamp_assignment_reads_a_double_quoted_value() {
        let text = "EMPIROAR_BUILD_VERSION = \"0.2.4-dev.3+abc1234\"\n";
        assert_eq!(
            parse_stamp_assignment(text).as_deref(),
            Some("0.2.4-dev.3+abc1234")
        );
    }

    #[test]
    fn stamp_assignment_missing_is_none() {
        assert_eq!(parse_stamp_assignment(""), None);
        assert_eq!(parse_stamp_assignment("# comment only\n"), None);
        assert_eq!(parse_stamp_assignment("OTHER = \"0.2.4\"\n"), None);
    }

    #[test]
    fn stamp_assignment_blank_quoted_value_is_none() {
        assert_eq!(
            parse_stamp_assignment("EMPIROAR_BUILD_VERSION = \"\"\n"),
            None
        );
        assert_eq!(
            parse_stamp_assignment("EMPIROAR_BUILD_VERSION = \"   \"\n"),
            None
        );
    }
}
