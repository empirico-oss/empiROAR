//! Whether two storage roots name the same tree, or one contains the other.
//!
//! An overwrite that deletes the output root also deletes an input that is
//! that root, a symlink to it, or a descendant of it. Callers refuse that
//! pair before listing or clearing. A local path is compared after lexical
//! normalization and after canonicalizing the longest existing ancestor, so
//! `./in` and `in` are the same root even when the output spelling does not
//! exist yet. A remote URI is compared on path boundaries: `gs://bucket/in`
//! overlaps `gs://bucket/in/nested` and not `gs://bucket/input`.

use std::io;
use std::path::{Component, Path};

use crate::is_remote;

/// Why two roots could not be compared, or why a write onto one was refused.
#[derive(Debug)]
pub struct RootOverlapError {
    pub path: String,
    pub source: io::Error,
    /// A successful compare that found an overlap. Resolve failures stay false
    /// so their display still names the path that could not be read.
    refused: bool,
}

impl RootOverlapError {
    fn resolve(path: impl Into<String>, source: io::Error) -> Self {
        Self {
            path: path.into(),
            source,
            refused: false,
        }
    }

    fn refused(output: impl Into<String>, input: &str) -> Self {
        Self {
            path: output.into(),
            source: io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing to write output onto the input tree at {input}"),
            ),
            refused: true,
        }
    }
}

impl std::fmt::Display for RootOverlapError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.refused {
            return write!(formatter, "{}", self.source);
        }
        write!(
            formatter,
            "failed to resolve storage root '{}': {}",
            self.path, self.source
        )
    }
}

impl std::error::Error for RootOverlapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Drop a trailing slash so `gs://bucket/prefix` and `gs://bucket/prefix/`
/// name the same root.
///
/// A local path is normalized lexically: `.` is dropped and `..` is resolved.
/// `Path` normalization is not applied to a remote URI, because it would turn
/// `gs://` into a local path. When a local ancestor exists, its canonical path
/// is used so an alias such as `./in` is the same root as `in`.
pub fn normalize_root(path: &str) -> Result<String, RootOverlapError> {
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        // An empty spelling is not the working directory. Lexical "." would
        // canonicalize to cwd and overlap every output under it.
        return Err(RootOverlapError::resolve(
            path,
            io::Error::new(io::ErrorKind::InvalidInput, "storage root is empty"),
        ));
    }
    if is_remote(trimmed) {
        return Ok(trimmed.to_string());
    }
    let lexical = lexical_local(Path::new(trimmed));
    match canonicalize_existing_prefix(Path::new(&lexical)) {
        Ok(Some(canonical)) => Ok(canonical),
        Ok(None) => Ok(lexical),
        Err(source) => Err(RootOverlapError::resolve(trimmed, source)),
    }
}

/// Refuse when `output` is any of `inputs`, contains one, or sits inside one.
///
/// Call this before a clear or a partition delete. The message names the
/// first overlapping input and is only that refusal, not a resolve failure.
/// A resolve error is returned as-is: an unreadable alias is not treated as
/// a distinct path.
pub fn refuse_overlapping_output<'a, I>(
    inputs: impl IntoIterator<Item = &'a I>,
    output: &str,
) -> Result<(), RootOverlapError>
where
    I: AsRef<str> + ?Sized + 'a,
{
    let output_norm = normalize_root(output)?;
    for input in inputs {
        let input = input.as_ref();
        let input_norm = normalize_root(input)?;
        if normalized_roots_overlap(&input_norm, &output_norm) {
            return Err(RootOverlapError::refused(output, input));
        }
    }
    Ok(())
}

/// True when one root is the other, or one is a descendant of the other.
///
/// Both arguments are normalized first. A mixed local/remote pair does not
/// overlap. A remote comparison uses a path boundary, so a prefix that is
/// only a string prefix of a sibling name is not an overlap.
pub fn roots_overlap(input: &str, output: &str) -> Result<bool, RootOverlapError> {
    Ok(normalized_roots_overlap(
        &normalize_root(input)?,
        &normalize_root(output)?,
    ))
}

/// Compare two roots that [`normalize_root`] already returned.
///
/// A caller that stores the normalized spelling uses this so a second resolve
/// does not walk `canonicalize` again. A remote URI is compared on a path
/// boundary. A mixed local/remote pair does not overlap.
pub fn normalized_roots_overlap(input: &str, output: &str) -> bool {
    if is_remote(input) || is_remote(output) {
        return is_remote(input) && is_remote(output) && remote_overlap(input, output);
    }
    let left = Path::new(input);
    let right = Path::new(output);
    left == right || right.starts_with(left) || left.starts_with(right)
}

/// Canonicalize the longest existing ancestor, then append the missing suffix.
///
/// The output of an aliased overwrite often does not exist yet. Canonicalizing
/// only the input turns `/var/.../in` into `/private/var/.../in` on macOS, and
/// a missing `in/nested` would not compare as a descendant.
fn canonicalize_existing_prefix(path: &Path) -> io::Result<Option<String>> {
    let mut missing = Vec::new();
    let mut cursor = path.to_path_buf();
    loop {
        match cursor.try_exists() {
            Ok(true) => {
                let mut full = std::fs::canonicalize(&cursor)?;
                for part in missing.iter().rev() {
                    full.push(part);
                }
                return Ok(Some(full.to_string_lossy().into_owned()));
            }
            Ok(false) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let Some(name) = cursor.file_name() else {
            return Ok(None);
        };
        missing.push(name.to_os_string());
        if !cursor.pop() {
            return Ok(None);
        }
    }
}

/// `CurDir` dropped, `ParentDir` resolved, without touching the filesystem.
fn lexical_local(path: &Path) -> String {
    let mut parts: Vec<Component> = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(parts.last(), Some(Component::Normal(_))) {
                    parts.pop();
                } else {
                    parts.push(component);
                }
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return ".".to_string();
    }
    parts
        .iter()
        .collect::<std::path::PathBuf>()
        .to_string_lossy()
        .into_owned()
}

fn remote_overlap(input: &str, output: &str) -> bool {
    if input == output {
        return true;
    }
    let (shorter, longer) = if input.len() <= output.len() {
        (input, output)
    } else {
        (output, input)
    };
    longer.starts_with(shorter) && longer.as_bytes().get(shorter.len()) == Some(&b'/')
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    #[test]
    fn equal_aliased_and_nested_local_roots_overlap() {
        for (input, output) in [
            ("/data/in", "/data/in"),
            ("/data/in/", "/data/in"),
            ("in", "./in"),
            ("a/../in", "in"),
            ("in", "in/."),
            ("in", "in/nested"),
            ("in/nested", "in"),
        ] {
            assert!(
                roots_overlap(input, output).unwrap(),
                "{input} vs {output} must overlap"
            );
        }
    }

    /// A real directory, a symlink to it, and a missing child of that symlink
    /// are one tree. A sibling directory is not.
    #[test]
    fn symlink_alias_and_missing_child_overlap_a_real_directory() {
        let temp = tempfile::TempDir::new().unwrap();
        let input = temp.path().join("in");
        std::fs::create_dir(&input).unwrap();
        let alias = temp.path().join("alias");
        std::os::unix::fs::symlink(&input, &alias).unwrap();
        let missing_child = alias.join("nested");
        let sibling = temp.path().join("sibling");
        std::fs::create_dir(&sibling).unwrap();

        assert!(roots_overlap(input.to_str().unwrap(), alias.to_str().unwrap()).unwrap());
        assert!(roots_overlap(input.to_str().unwrap(), missing_child.to_str().unwrap()).unwrap());
        assert!(!roots_overlap(input.to_str().unwrap(), sibling.to_str().unwrap()).unwrap());
    }

    /// An empty root is unspecified. Treating it as "." would canonicalize to
    /// the process working directory and overlap every output under it.
    #[test]
    fn an_empty_root_is_an_error() {
        let error = normalize_root("").expect_err("empty root");
        assert!(error.to_string().contains("empty"), "{error}");
        let error = normalize_root("   ").expect_err("whitespace root");
        assert!(error.to_string().contains("empty"), "{error}");
        assert!(roots_overlap("", "/tmp/out").is_err());
    }

    /// A stat error is not "this ancestor is missing". Falling open to the
    /// lexical spelling would let an unreadable alias compare as distinct.
    #[test]
    fn an_unreadable_ancestor_is_an_error() {
        let temp = tempfile::TempDir::new().unwrap();
        let blocked = temp.path().join("blocked");
        std::fs::create_dir(&blocked).unwrap();
        let child = blocked.join("child");
        let mut permissions = std::fs::metadata(&blocked).unwrap().permissions();
        permissions.set_mode(0o000);
        std::fs::set_permissions(&blocked, permissions.clone()).unwrap();
        let result = normalize_root(child.to_str().unwrap());
        permissions.set_mode(0o755);
        std::fs::set_permissions(&blocked, permissions).unwrap();

        let error = result.expect_err("an unreadable ancestor must not resolve lexically");
        assert!(error.to_string().contains("blocked/child"), "{error}");
    }

    #[test]
    fn refuse_names_the_first_overlapping_input() {
        let error =
            refuse_overlapping_output(["in", "other"], "in/nested").expect_err("nested output");
        let message = error.to_string();
        assert_eq!(
            message,
            "refusing to write output onto the input tree at in"
        );
        assert!(!message.contains("failed to resolve"), "{message}");
        assert!(refuse_overlapping_output(["left", "right"], "out").is_ok());
    }

    #[test]
    fn distinct_local_and_prefix_sibling_roots_do_not_overlap() {
        assert!(!roots_overlap("in", "out").unwrap());
        assert!(!roots_overlap("/data/in", "/data/input").unwrap());
        assert!(!roots_overlap("/data/input", "/data/in").unwrap());
    }

    #[test]
    fn remote_roots_overlap_on_a_path_boundary() {
        assert!(roots_overlap("gs://bucket/in", "gs://bucket/in").unwrap());
        assert!(roots_overlap("gs://bucket/in/", "gs://bucket/in").unwrap());
        assert!(roots_overlap("gs://bucket/in", "gs://bucket/in/nested").unwrap());
        assert!(roots_overlap("s3://bucket/in/nested", "s3://bucket/in").unwrap());
        assert!(!roots_overlap("gs://bucket/in", "gs://bucket/out").unwrap());
        assert!(!roots_overlap("gs://bucket/in", "gs://bucket/input").unwrap());
        assert!(!roots_overlap("gs://bucket/in", "s3://bucket/in").unwrap());
        assert!(!roots_overlap("/data/in", "gs://bucket/in").unwrap());
    }
}
