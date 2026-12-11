//! Convert input staging helpers.
//!
//! `convert` uses PLINK readers built on local `File + Seek` I/O for throughput and low
//! latency. When remote inputs (`gs://`, `s3://`) are provided, this module stages them
//! into a local workspace first, then the existing local parser path is used unchanged.
//! Local input paths remain first-class: they bypass staging and are consumed directly.
//!
//! Staged files are cleaned up automatically at the end of command execution.

use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::error::Error;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use empiroar_storage::{create_storage_backend, expand_shard_glob, is_remote};

#[derive(Debug, Clone)]
pub struct LocalPlinkTripletPaths {
    pub bed_path: PathBuf,
    pub bim_path: PathBuf,
    pub fam_path: PathBuf,
}

#[derive(Debug)]
pub struct StagedConvertInputs {
    pub triplets: Vec<LocalPlinkTripletPaths>,
    pub staged_variant_list_file: Option<String>,
    pub staged_filter_samples_file: Option<String>,
    _workspace_guard: Option<TempWorkspaceGuard>,
}

#[derive(Debug)]
struct TempWorkspaceGuard {
    path: PathBuf,
}

impl Drop for TempWorkspaceGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Stage convert's possibly-remote inputs into local files.
///
/// A remote BED/BIM/FAM leg, remote `--bed-glob` listing, or remote
/// list/sample file stages and lists through factories that consume the
/// process's accepted storage policy; local inputs never consult the
/// storage owner and are consumed in place.
pub fn stage_convert_inputs(
    bed_path: Option<&str>,
    bim_path: Option<&str>,
    fam_path: Option<&str>,
    bed_glob: Option<&str>,
    variant_list_file: Option<&str>,
    filter_sample_set_file: Option<&str>,
    working_dir: &str,
) -> Result<StagedConvertInputs, Box<dyn Error>> {
    let has_remote_inputs = bed_path.is_some_and(is_remote)
        || bim_path.is_some_and(is_remote)
        || fam_path.is_some_and(is_remote)
        || bed_glob.is_some_and(is_remote)
        || variant_list_file.is_some_and(is_remote)
        || filter_sample_set_file.is_some_and(is_remote);

    // Only allocate a staging workspace when at least one relevant input is remote.
    // Purely local paths are passed through without copying.
    let (workspace, guard) = if has_remote_inputs {
        let run_dir = build_run_workspace(working_dir)?;
        (
            Some(run_dir.clone()),
            Some(TempWorkspaceGuard { path: run_dir }),
        )
    } else {
        (None, None)
    };

    let triplets = if let Some(pattern) = bed_glob {
        let bed_files = resolve_bed_files(pattern)?;
        if bed_files.is_empty() {
            return Err(format!("No BED files found for pattern '{}'", pattern).into());
        }
        let staged_results: Vec<Result<LocalPlinkTripletPaths, String>> = bed_files
            .par_iter()
            .map(|bed_file| {
                empiroar_core::cancel::check_cancelled().map_err(|error| error.to_string())?;
                let bim_file = with_extension(bed_file, "bim");
                let fam_file = with_extension(bed_file, "fam");
                stage_triplet(bed_file, &bim_file, &fam_file, workspace.as_deref())
                    .map_err(|e| e.to_string())
            })
            .collect();
        let mut staged = Vec::with_capacity(staged_results.len());
        for result in staged_results {
            staged.push(result.map_err(|e| -> Box<dyn Error> { e.into() })?);
        }
        staged
    } else {
        let bed = bed_path.ok_or("Missing --bed path")?;
        let bim = bim_path.ok_or("Missing --bim path")?;
        let fam = fam_path.ok_or("Missing --fam path")?;
        vec![stage_triplet(bed, bim, fam, workspace.as_deref())?]
    };

    let staged_variant_list_file = stage_optional_file(variant_list_file, workspace.as_deref())?;
    let staged_filter_samples_file =
        stage_optional_file(filter_sample_set_file, workspace.as_deref())?;

    Ok(StagedConvertInputs {
        triplets,
        staged_variant_list_file,
        staged_filter_samples_file,
        _workspace_guard: guard,
    })
}

fn build_run_workspace(working_dir: &str) -> Result<PathBuf, Box<dyn Error>> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("System clock error: {}", e))?
        .as_millis();
    let run_dir =
        PathBuf::from(working_dir).join(format!("convert-stage-{}-{}", std::process::id(), ts));
    fs::create_dir_all(&run_dir)?;
    Ok(run_dir)
}

fn stage_triplet(
    bed_path: &str,
    bim_path: &str,
    fam_path: &str,
    workspace: Option<&std::path::Path>,
) -> Result<LocalPlinkTripletPaths, Box<dyn Error>> {
    // All three legs must agree on local-vs-remote. Mixed remote schemes are allowed
    // (e.g. a gs:// bed with an s3:// bim): each leg stages through its own
    // per-path `create_storage_backend`, so same-scheme is not required.
    if is_remote(bed_path) != is_remote(bim_path) || is_remote(bed_path) != is_remote(fam_path) {
        return Err("BED/BIM/FAM paths must all be local or all be remote".into());
    }

    let bed_local = stage_file_to_local(bed_path, workspace)?;
    let bim_local = stage_file_to_local(bim_path, workspace)?;
    let fam_local = stage_file_to_local(fam_path, workspace)?;

    for (p, label) in [
        (&bed_local, "BED"),
        (&bim_local, "BIM"),
        (&fam_local, "FAM"),
    ] {
        if !p.exists() {
            return Err(format!("{} file not found after staging: {}", label, p.display()).into());
        }
        if p.metadata()?.len() == 0 {
            return Err(format!("{} file is empty after staging: {}", label, p.display()).into());
        }
    }

    Ok(LocalPlinkTripletPaths {
        bed_path: bed_local,
        bim_path: bim_local,
        fam_path: fam_local,
    })
}

fn stage_optional_file(
    maybe_path: Option<&str>,
    workspace: Option<&std::path::Path>,
) -> Result<Option<String>, Box<dyn Error>> {
    match maybe_path {
        None => Ok(None),
        Some(path) => Ok(Some(
            stage_file_to_local(path, workspace)?
                .to_string_lossy()
                .to_string(),
        )),
    }
}

fn stage_file_to_local(
    source_path: &str,
    workspace: Option<&std::path::Path>,
) -> Result<PathBuf, Box<dyn Error>> {
    // Local paths are consumed directly without copying.
    if !is_remote(source_path) {
        return Ok(PathBuf::from(source_path));
    }

    let workspace =
        workspace.ok_or("Remote input provided but no working directory is available")?;
    let name = deterministic_staged_name(source_path);
    let dest = workspace.join(name);
    if dest.exists() {
        return Ok(dest);
    }

    // Remote staging uses storage backend reliability policies (retry/backoff and
    // resumable range copy for large objects) while streaming bytes to local disk,
    // consuming the storage policy the composition root accepted.
    let storage = create_storage_backend(source_path).map_err(|e| -> Box<dyn Error> { e })?;
    empiroar_core::cancel::check_cancelled()?;
    storage
        .copy_file_to_local(source_path, &dest)
        .map_err(|e| -> Box<dyn Error> { e })?;
    empiroar_core::cancel::check_cancelled()?;
    Ok(dest)
}

/// File extensions accepted for `--bed-glob`.
const PLINK_BED_EXTENSIONS: &[&str] = &["bed"];

/// Expand `--bed-glob` into the BED files it names.
///
/// Delegates to [`empiroar_storage::expand_shard_glob`]; results are
/// sorted, which keeps part-file assignment independent of filesystem and
/// object-store enumeration order. A remote listing consumes the
/// process's accepted storage policy; a local pattern never consults the
/// owner.
fn resolve_bed_files(pattern: &str) -> Result<Vec<String>, Box<dyn Error>> {
    expand_shard_glob(pattern, PLINK_BED_EXTENSIONS).map_err(|e| -> Box<dyn Error> { e })
}

fn deterministic_staged_name(path: &str) -> String {
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    let hash = hasher.finish();
    let path_buf = PathBuf::from(path);
    let ext = path_buf
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "bin".to_string());
    format!("staged-{hash:016x}.{ext}")
}

fn with_extension(path: &str, ext: &str) -> String {
    if let Some((base, _old_ext)) = path.rsplit_once('.') {
        format!("{}.{}", base, ext)
    } else {
        format!("{}.{}", path, ext)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn cancelled_glob_tasks_do_not_stage_triplets() {
        const CHILD: &str = "EMPIROAR_CONVERT_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "convert_input_staging::tests::cancelled_glob_tasks_do_not_stage_triplets",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("chr1.bed"), b"bed").unwrap();
        let pattern = dir.path().join("*.bed").to_string_lossy().to_string();
        empiroar_core::cancel::request_cancel();

        let err = stage_convert_inputs(
            None,
            None,
            None,
            Some(&pattern),
            None,
            None,
            dir.path().to_str().unwrap(),
        )
        .expect_err("cancelled staging task");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &err.to_string()
        ));
    }

    #[test]
    fn with_extension_preserves_gs_prefix() {
        let bim = with_extension("gs://bucket/path/chr1.bed", "bim");
        assert_eq!(bim, "gs://bucket/path/chr1.bim");
    }

    #[test]
    fn with_extension_appends_when_no_dot() {
        // No '.' in the final component -> extension is appended, not replaced.
        assert_eq!(
            with_extension("/data/plinkfile", "fam"),
            "/data/plinkfile.fam"
        );
    }

    #[test]
    fn staging_treats_all_remote_schemes_as_remote() {
        // Staging routes every remote scheme (gs://, s3://) through the copy-to-local
        // path; only true local paths are consumed in place.
        assert!(is_remote("gs://bucket/obj.bed"));
        assert!(is_remote("s3://bucket/obj.bed"));
        assert!(!is_remote("/local/obj.bed"));
        assert!(!is_remote("relative/obj.bed"));
    }

    #[test]
    fn deterministic_staged_name_is_stable_and_extension_preserving() {
        // Same input -> identical staged name (used to skip re-copy on retry).
        let a = deterministic_staged_name("gs://bucket/dir/chr1.bed");
        let b = deterministic_staged_name("gs://bucket/dir/chr1.bed");
        assert_eq!(a, b, "identical source must map to identical staged name");
        assert!(a.starts_with("staged-"), "got {a}");
        assert!(a.ends_with(".bed"), "extension must be preserved: {a}");
    }

    #[test]
    fn deterministic_staged_name_differs_for_different_sources() {
        let a = deterministic_staged_name("gs://bucket/dir/chr1.bed");
        let b = deterministic_staged_name("gs://bucket/dir/chr2.bed");
        assert_ne!(a, b, "distinct sources must not collide to one local name");
    }

    #[test]
    fn deterministic_staged_name_defaults_extension_to_bin() {
        let name = deterministic_staged_name("gs://bucket/dir/noext");
        assert!(
            name.ends_with(".bin"),
            "extensionless source -> .bin: {name}"
        );
    }

    #[test]
    fn stage_file_to_local_passes_local_paths_through_unchanged() {
        // Local inputs bypass staging entirely: the returned path is the
        // source verbatim, and no workspace is required.
        let out = stage_file_to_local("/data/inputs/chr1.bed", None).unwrap();
        assert_eq!(out, PathBuf::from("/data/inputs/chr1.bed"));
    }

    #[test]
    fn stage_triplet_rejects_mixed_local_and_remote_paths() {
        let err = stage_triplet("gs://bucket/x.bed", "/local/x.bim", "/local/x.fam", None)
            .expect_err("mixed local/gs must be rejected");
        assert!(
            err.to_string().contains("all be local or all be remote"),
            "got: {err}"
        );

        // s3:// is remote too, so a mixed s3/local triplet is rejected identically.
        let err = stage_triplet("s3://bucket/x.bed", "/local/x.bim", "/local/x.fam", None)
            .expect_err("mixed local/s3 must be rejected");
        assert!(
            err.to_string().contains("all be local or all be remote"),
            "got: {err}"
        );
    }

    #[test]
    fn stage_triplet_errors_when_local_file_missing() {
        let dir = tempfile::tempdir().unwrap();
        let bed = dir.path().join("x.bed");
        let bim = dir.path().join("x.bim");
        let fam = dir.path().join("x.fam");
        // Only bim+fam exist; bed is absent -> "not found after staging".
        fs::write(&bim, b"bim").unwrap();
        fs::write(&fam, b"fam").unwrap();
        let err = stage_triplet(
            bed.to_str().unwrap(),
            bim.to_str().unwrap(),
            fam.to_str().unwrap(),
            None,
        )
        .expect_err("missing BED must error");
        assert!(err.to_string().contains("BED file not found"), "got: {err}");
    }

    #[test]
    fn stage_triplet_errors_when_local_file_empty() {
        let dir = tempfile::tempdir().unwrap();
        let bed = dir.path().join("x.bed");
        let bim = dir.path().join("x.bim");
        let fam = dir.path().join("x.fam");
        fs::write(&bed, b"").unwrap(); // zero-byte
        fs::write(&bim, b"bim").unwrap();
        fs::write(&fam, b"fam").unwrap();
        let err = stage_triplet(
            bed.to_str().unwrap(),
            bim.to_str().unwrap(),
            fam.to_str().unwrap(),
            None,
        )
        .expect_err("empty BED must error");
        assert!(err.to_string().contains("BED file is empty"), "got: {err}");
    }

    #[test]
    fn stage_triplet_returns_local_paths_verbatim_when_valid() {
        let dir = tempfile::tempdir().unwrap();
        let bed = dir.path().join("x.bed");
        let bim = dir.path().join("x.bim");
        let fam = dir.path().join("x.fam");
        for p in [&bed, &bim, &fam] {
            fs::write(p, b"data").unwrap();
        }
        let triplet = stage_triplet(
            bed.to_str().unwrap(),
            bim.to_str().unwrap(),
            fam.to_str().unwrap(),
            None,
        )
        .expect("valid local triplet");
        assert_eq!(triplet.bed_path, bed);
        assert_eq!(triplet.bim_path, bim);
        assert_eq!(triplet.fam_path, fam);
    }

    #[test]
    fn resolve_bed_files_returns_only_bed_extension() {
        let dir = tempfile::tempdir().unwrap();
        // Create siblings sharing the "chr*" prefix: two .bed, one .bim.
        for name in ["chr1.bed", "chr2.bed", "chr1.bim"] {
            fs::write(dir.path().join(name), b"x").unwrap();
        }
        // Glob "chr*" matches all three; the extension filter must keep only .bed.
        let pattern = format!("{}/chr*", dir.path().to_str().unwrap());
        let found = resolve_bed_files(&pattern).expect("glob should resolve");
        assert_eq!(found.len(), 2, "only .bed files expected, got {found:?}");
        assert!(found.iter().all(|f| f.ends_with(".bed")));
    }

    #[test]
    fn build_run_workspace_creates_unique_existing_dir() {
        let root = tempfile::tempdir().unwrap();
        let ws = build_run_workspace(root.path().to_str().unwrap()).expect("workspace");
        assert!(ws.exists() && ws.is_dir(), "workspace dir must be created");
        assert!(
            ws.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("convert-stage-")),
            "workspace name should be namespaced: {ws:?}"
        );
    }

    #[test]
    fn temp_workspace_guard_removes_dir_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let staged = root.path().join("convert-stage-123");
        fs::create_dir_all(&staged).unwrap();
        fs::write(staged.join("f.bin"), b"x").unwrap();
        assert!(staged.exists());
        {
            let _guard = TempWorkspaceGuard {
                path: staged.clone(),
            };
        } // drop here
        assert!(!staged.exists(), "guard drop must delete the staging dir");
    }

    #[test]
    fn stage_convert_inputs_all_local_skips_workspace_and_passes_paths_through() {
        let dir = tempfile::tempdir().unwrap();
        let bed = dir.path().join("g.bed");
        let bim = dir.path().join("g.bim");
        let fam = dir.path().join("g.fam");
        let variants = dir.path().join("variants.txt");
        for p in [&bed, &bim, &fam, &variants] {
            fs::write(p, b"data").unwrap();
        }
        let working = tempfile::tempdir().unwrap();
        let staged = stage_convert_inputs(
            Some(bed.to_str().unwrap()),
            Some(bim.to_str().unwrap()),
            Some(fam.to_str().unwrap()),
            None,
            Some(variants.to_str().unwrap()),
            None,
            working.path().to_str().unwrap(),
        )
        .expect("all-local staging");

        assert_eq!(staged.triplets.len(), 1);
        assert_eq!(staged.triplets[0].bed_path, bed);
        // Local variant list is passed through verbatim (not copied into a workspace).
        assert_eq!(
            staged.staged_variant_list_file.as_deref(),
            Some(variants.to_str().unwrap())
        );
        assert!(staged.staged_filter_samples_file.is_none());
        // No remote inputs -> no staging workspace was created under working_dir.
        let entries: Vec<_> = fs::read_dir(working.path()).unwrap().collect();
        assert!(
            entries.is_empty(),
            "purely-local inputs must not allocate a staging workspace"
        );
    }

    #[test]
    fn stage_convert_inputs_errors_when_bed_missing() {
        let working = tempfile::tempdir().unwrap();
        let err = stage_convert_inputs(
            None,
            Some("/x.bim"),
            Some("/x.fam"),
            None,
            None,
            None,
            working.path().to_str().unwrap(),
        )
        .expect_err("missing --bed must error");
        assert!(err.to_string().contains("Missing --bed"), "got: {err}");
    }
}
