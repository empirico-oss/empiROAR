//! Locates the `empiroar` binary for oracle tests that run the CLI.

use std::path::PathBuf;

/// Path to `empiroar` in the cargo profile directory this test binary was built into.
///
/// Integration-test binaries live at `<target-dir>/<profile>/deps/<test>-<hash>`, and
/// cargo writes `empiroar` to `<target-dir>/<profile>/`. Deriving the path from the
/// running test follows whatever target directory the build used, including the
/// `--target-dir` flag that `cargo llvm-cov` passes (`target/llvm-cov-target`). That
/// flag sets no environment variable the test can read. A lookup through
/// `CARGO_TARGET_DIR` therefore missed the instrumented `empiroar` the coverage run had
/// already built, and the tests started a nested `cargo build` that recompiled
/// hundreds of crates with the coverage flags.
pub fn empiroar_bin() -> PathBuf {
    let exe = std::env::current_exe().expect("current test executable path");
    let profile_dir = exe
        .parent()
        .and_then(|deps| deps.parent())
        .expect("test executable lives in <target-dir>/<profile>/deps");
    profile_dir.join(format!("empiroar{}", std::env::consts::EXE_SUFFIX))
}

/// Builds a convert-capable `empiroar` into [`empiroar_bin`]'s directory if it is missing.
///
/// A workspace run (`cargo test --workspace`, `cargo llvm-cov --workspace`) has already
/// built the binary, since `empiroar-cli` has integration tests. A run scoped to this
/// crate has not. The build targets the test's own target directory, so the binary
/// lands where [`empiroar_bin`] looks, including under `cargo llvm-cov -p
/// empiroar-gwas`.
pub fn ensure_convert_binary() {
    let bin = empiroar_bin();
    if bin.is_file() {
        return;
    }
    let profile_dir = bin.parent().expect("binary path has a profile directory");
    let target_dir = profile_dir
        .parent()
        .expect("profile directory has a target directory");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = std::process::Command::new(cargo);
    cmd.args([
        "build",
        "-p",
        "empiroar-cli",
        "--no-default-features",
        "--features",
        "convert",
    ])
    .arg("--target-dir")
    .arg(target_dir);
    if profile_dir
        .file_name()
        .is_some_and(|name| name == "release")
    {
        cmd.arg("--release");
    }
    let status = cmd.status().expect("spawn convert binary build");
    assert!(status.success(), "convert binary build failed");
    assert!(
        bin.is_file(),
        "convert binary build did not produce {}",
        bin.display()
    );
}
