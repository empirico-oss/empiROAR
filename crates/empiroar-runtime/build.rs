use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "src/build_version_select.rs"]
mod build_version;

fn git(args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Reruns this script when the checked-out commit moves, so an incremental
/// build never stamps a stale hash. Paths come from `--git-path`, which
/// resolves a linked worktree (whose `.git` is a file) to its own files.
///
/// The per-worktree reflog, `logs/HEAD`, is appended on every HEAD move, so
/// it alone suffices. Without a reflog: HEAD and the loose ref it names; the
/// shared `packed-refs` and the ref's nearest existing directory are watched
/// only while that loose ref is missing, since they also change when other
/// worktrees and branches move. A path that does not exist is never emitted:
/// Cargo would rerun the script on every build.
fn emit_git_rerun_triggers() {
    let resolve = |name: &str| -> Option<PathBuf> {
        let path = PathBuf::from(git(&["rev-parse", "--git-path", name])?);
        let path = if path.is_absolute() {
            path
        } else {
            Path::new(&std::env::var("CARGO_MANIFEST_DIR").ok()?).join(path)
        };
        Some(path)
    };
    let watch = |path: &Path| println!("cargo:rerun-if-changed={}", path.display());
    if let Some(reflog) = resolve("logs/HEAD").filter(|path| path.exists()) {
        watch(&reflog);
        return;
    }
    if let Some(head) = resolve("HEAD").filter(|path| path.exists()) {
        watch(&head);
    }
    let Some(loose_ref) = git(&["symbolic-ref", "-q", "HEAD"]).and_then(|name| resolve(&name))
    else {
        return;
    };
    if loose_ref.exists() {
        watch(&loose_ref);
        return;
    }
    if let Some(packed) = resolve("packed-refs").filter(|path| path.exists()) {
        watch(&packed);
    }
    if let Some(parent) = loose_ref.ancestors().find(|path| path.exists()) {
        watch(parent);
    }
}

/// The commit this build is stamped with, and where it came from.
///
/// `GIT_COMMIT_HASH` from the environment (the Docker build passes the full
/// SHA) wins, and is the short display stamp as given. It is the full stamp
/// only if it is exactly 40 hex characters; anything else (`dev`, a tag, a
/// short SHA) stamps the full commit `unknown`, with a warning, so it cannot
/// key a cache. Otherwise git supplies both. `GIT_COMMIT_HASH` stays the
/// short display form it always was; `GIT_COMMIT_HASH_FULL` keys caches.
fn commit_stamp() -> (String, String, &'static str) {
    if let Some(hash) = std::env::var("GIT_COMMIT_HASH")
        .ok()
        .filter(|s| !s.is_empty() && s != "unknown")
    {
        let full = if hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            hash.clone()
        } else {
            println!(
                "cargo:warning=GIT_COMMIT_HASH={hash} is not a full 40-character SHA; \
                 the full commit is stamped unknown, which disables commit-keyed caches"
            );
            "unknown".to_string()
        };
        return (hash, full, "env");
    }
    match git(&["rev-parse", "HEAD"]) {
        Some(full) => {
            let short = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| full.clone());
            (short, full, "git")
        }
        None => ("unknown".to_string(), "unknown".to_string(), "none"),
    }
}

/// `EMPIROAR_BUILD_VERSION` from `.cargo/build-version.toml`, if that file
/// sets it.
///
/// The file is generated and gitignored. Cargo's `include` would make a fresh
/// checkout fail to load its config, so this script reads the assignment
/// itself. An environment variable of the same name still wins: Docker and CI
/// pass the resolved version that way, and a file written into the image is
/// only the fallback when the variable is unset.
fn stamp_file_version() -> Option<String> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let stamp = Path::new(&manifest_dir)
        .join("../..")
        .join(".cargo/build-version.toml");
    // Cargo skips a missing `rerun-if-changed` path, so a stamp created after
    // a fallback build would not rebuild. Watching the directory scans its
    // contents, so creating, rewriting, or deleting the stamp rebuilds.
    if let Some(cargo_dir) = stamp.parent() {
        println!("cargo:rerun-if-changed={}", cargo_dir.display());
    }
    if !stamp.exists() {
        return None;
    }
    // A present stamp that cannot be read or parsed must not fall through to
    // the manifest version. Missing is the only accepted fallback.
    let text = match std::fs::read_to_string(&stamp) {
        Ok(text) => text,
        Err(error) => {
            println!(
                "cargo:warning={} exists but cannot be read: {error}",
                stamp.display()
            );
            std::process::exit(1);
        }
    };
    match build_version::parse_stamp_assignment(&text) {
        Some(version) => Some(version),
        None => {
            println!(
                "cargo:warning={} exists but has no non-empty EMPIROAR_BUILD_VERSION assignment",
                stamp.display()
            );
            std::process::exit(1);
        }
    }
}

/// The version every analysis embeds.
///
/// An `EMPIROAR_BUILD_VERSION` environment variable wins, then the generated
/// stamp file, then the manifest. A present stamp that cannot be read or
/// parsed fails the build before that override is applied: a broken file is
/// not a missing file. The selection is
/// [`build_version::select_build_version`].
fn emit_version() {
    let from_env = std::env::var("EMPIROAR_BUILD_VERSION").ok();
    let from_file = stamp_file_version();
    let version = build_version::select_build_version(from_env.as_deref(), || {
        build_version::select_build_version(from_file.as_deref(), || {
            std::env::var("CARGO_PKG_VERSION").unwrap_or_default()
        })
    });
    println!("cargo:rustc-env=EMPIROAR_VERSION={version}");
    println!("cargo:rerun-if-env-changed=EMPIROAR_BUILD_VERSION");
}

fn main() {
    emit_version();
    let (short, full, source) = commit_stamp();
    println!("cargo:rustc-env=GIT_COMMIT_HASH={short}");
    println!("cargo:rustc-env=GIT_COMMIT_HASH_FULL={full}");
    println!("cargo:rustc-env=GIT_COMMIT_SOURCE={source}");
    println!("cargo:rerun-if-env-changed=GIT_COMMIT_HASH");
    if source == "git" {
        emit_git_rerun_triggers();
    }

    let target = std::env::var("TARGET").unwrap_or_default();
    // The aarch64 Linux value is deliberately the neutral "openblas": the ARM
    // build statically links the repository-provisioned OpenBLAS/LAPACK archives
    // (not a system install), and every other supported target renders its
    // backend without a parenthetical qualifier. The value travels to
    // blas_backend() in src/run_metadata.rs, whose strings must stay in
    // sync with the example list in the run-metadata envelope schema.
    let blas_backend = match target.as_str() {
        "x86_64-unknown-linux-gnu" => "mkl_static",
        "aarch64-unknown-linux-gnu" => "openblas",
        t if t.contains("apple-darwin") => "accelerate",
        _ => "unknown",
    };
    println!("cargo:rustc-cfg=blas_backend=\"{}\"", blas_backend);
    println!("cargo::rustc-check-cfg=cfg(blas_backend, values(\"mkl_static\", \"openblas\", \"accelerate\", \"unknown\"))");
}
