//! Whether `--output` and `--input` name overlapping locations, across the
//! spellings one location can have.

use std::path::{Component, Path, PathBuf};

use empiroar_storage::{parse_remote, Scheme};

use super::MulticomboError;

/// Refuse an `--output` that is, contains or sits inside `--input`: an
/// overwrite would replace the source dataset, and an all-skipped run would
/// delete it.
pub(super) fn refuse_overlap(input: &str, output: &str) -> Result<(), MulticomboError> {
    let (source, target) = (Location::of(input), Location::of(output));
    let problem = if source == target {
        "is the --input dataset"
    } else if source.contains(&target) {
        "is inside the --input dataset"
    } else if target.contains(&source) {
        "contains the --input dataset"
    } else {
        return Ok(());
    };
    Err(MulticomboError::refused(format!(
        "--output '{output}' {problem} '{input}'; writing there could replace or delete the \
         source genotypes. Choose an --output outside --input"
    )))
}

/// A location as path segments under a root: the local filesystem or one
/// object-store bucket.
#[derive(Debug, PartialEq, Eq)]
struct Location {
    root: Root,
    segments: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum Root {
    Local,
    Remote(Scheme, String),
}

impl Location {
    fn of(path: &str) -> Self {
        match parse_remote(path) {
            Some(remote) => Self {
                root: Root::Remote(remote.scheme, remote.bucket),
                segments: remote
                    .prefix
                    .split('/')
                    .filter(|segment| !segment.is_empty())
                    .map(str::to_owned)
                    .collect(),
            },
            None => Self {
                root: Root::Local,
                segments: local_segments(Path::new(path)),
            },
        }
    }

    /// `other` is this location or below it.
    fn contains(&self, other: &Self) -> bool {
        self.root == other.root && other.segments.starts_with(&self.segments)
    }
}

/// The longest existing ancestor of the absolute path, canonicalized (so
/// symlinks and the `..` after them resolve as the kernel resolves them),
/// then the missing tail with `.` and `..` applied textually. An output that
/// does not exist yet still compares with an input that does.
fn local_segments(path: &Path) -> Vec<String> {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let components: Vec<Component<'_>> = absolute.components().collect();
    let (mut resolved, tail) = (0..=components.len())
        .rev()
        .find_map(|existing| {
            let prefix: PathBuf = components[..existing].iter().collect();
            let canonical = std::fs::canonicalize(&prefix).ok()?;
            Some((canonical, &components[existing..]))
        })
        .unwrap_or_else(|| (PathBuf::new(), &components[..]));
    for component in tail {
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::CurDir => {}
            other => resolved.push(other),
        }
    }
    resolved
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(input: &str, output: &str) -> Option<String> {
        refuse_overlap(input, output).err().map(|e| e.to_string())
    }

    #[test]
    fn remote_spellings_of_one_prefix_overlap() {
        let message = refused("gs://bucket/cohort.roar", "gs://bucket//cohort.roar/").unwrap();
        assert!(
            message.starts_with(
                "experimental multicombo: --output 'gs://bucket//cohort.roar/' is the --input \
                 dataset 'gs://bucket/cohort.roar'"
            ),
            "{message}"
        );
        assert!(refused("s3://b/in.roar", "s3://b/in.roar/combos")
            .unwrap()
            .contains("is inside the --input dataset"));
        assert!(refused("s3://b/out/in.roar", "s3://b/out")
            .unwrap()
            .contains("contains the --input dataset"));
        assert_eq!(refused("gs://b/in.roar", "s3://b/in.roar"), None);
        assert_eq!(refused("gs://b/in.roar", "gs://c/in.roar"), None);
        assert_eq!(refused("gs://b/in.roar", "gs://b/in.roar2"), None);
    }

    #[cfg(unix)]
    #[test]
    fn local_spellings_resolve_dots_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.roar");
        std::fs::create_dir(&input).unwrap();
        let link = dir.path().join("link.roar");
        std::os::unix::fs::symlink(&input, &link).unwrap();
        let input = input.to_str().unwrap();
        let dotted = format!("{}/./sub/../in.roar/", dir.path().display());
        assert!(refused(input, &dotted).is_some());
        assert!(refused(input, link.to_str().unwrap()).is_some());
        let sibling = dir.path().join("out.roar");
        assert_eq!(refused(input, sibling.to_str().unwrap()), None);
    }

    /// With `link -> {dir}/b/c`, the kernel reads `{dir}/a/link/../in.roar`
    /// as `{dir}/b/in.roar`; textual `..` removal would give `{dir}/a/in.roar`.
    #[cfg(unix)]
    #[test]
    fn a_parent_step_after_a_symlink_follows_the_link() {
        let dir = tempfile::tempdir().unwrap();
        let (a, c) = (dir.path().join("a"), dir.path().join("b/c"));
        std::fs::create_dir(&a).unwrap();
        std::fs::create_dir_all(&c).unwrap();
        let input = dir.path().join("b/in.roar");
        std::fs::create_dir(&input).unwrap();
        std::os::unix::fs::symlink(&c, a.join("link")).unwrap();
        let input = input.to_str().unwrap();

        let through_link = format!("{}/link/../in.roar", a.display());
        let message = refused(input, &through_link).unwrap();
        assert!(message.contains("is the --input dataset"), "{message}");
        let below = format!("{}/link/../in.roar/combos", a.display());
        assert!(refused(input, &below)
            .unwrap()
            .contains("is inside the --input dataset"));
        let lexical_twin = a.join("in.roar");
        assert_eq!(refused(input, lexical_twin.to_str().unwrap()), None);
    }
}
