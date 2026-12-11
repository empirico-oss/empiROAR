//! Selects the OpenBLAS/LAPACK link for the compiling target.
//!
//! This shim replaces `openblas-src` for the workspace (see the Cargo.toml
//! patch contract), so every non-MKL target gets its BLAS here:
//!
//! - macOS links Apple Accelerate regardless of features: CBLAS + LAPACK,
//!   thread-safe, AMX coprocessor on Apple Silicon, no Fortran toolchain.
//! - Linux `aarch64` with the `static` feature (what `ndarray-linalg`'s
//!   `openblas-static` enables downstream) links the static archives the
//!   repository provisions into `OPENBLAS_LIB_DIR`, so the CLI and wheel ELF
//!   closure carries no shared BLAS/Fortran runtime.
//! - Every other configuration keeps the historical dynamic `openblas`
//!   fallback, so no other target's behavior changes.

use std::env;
use std::path::Path;

/// The archives the static ARM branch links, in dependency order: OpenBLAS's
/// LAPACK is Fortran (needs `libgfortran.a`), which needs `libgcc.a`. The
/// linker resolves archives left to right, so each archive must follow the
/// archives that depend on it. Each entry is (archive file, link name).
const STATIC_LINKS: [(&str, &str); 3] = [
    ("libopenblas.a", "openblas"),
    ("libgfortran.a", "gfortran"),
    ("libgcc.a", "gcc"),
];

/// The provenance marker the provisioning helper publishes one directory
/// above the `lib/` directory `OPENBLAS_LIB_DIR` names. Watching it lets an
/// in-place provisioning change (same lib dir, different content) rerun
/// this script even though no environment value moved.
const PROVISIONED_MARKER: &str = "provisioned.json";

fn main() {
    // Invalidate on every input this script reads. Without these directives
    // Cargo reruns nothing on environment changes, so a changed
    // OPENBLAS_LIB_DIR would silently keep the previously recorded link
    // directives in the fingerprint.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=OPENBLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=OPENBLAS_PROVISION_ID");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let static_feature = env::var_os("CARGO_FEATURE_STATIC").is_some();

    if target_os == "macos" {
        // Accelerate provides CBLAS + LAPACK, is thread-safe, and uses the
        // AMX coprocessor on Apple Silicon. No Fortran toolchain required.
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else if target_os == "linux" && target_arch == "aarch64" && static_feature {
        link_provisioned_static_archives();
    } else {
        // Historical dynamic fallback: system OpenBLAS, static or dynamic
        // as the system provides. Unchanged for every other target and
        // feature combination.
        if let Ok(lib_dir) = env::var("OPENBLAS_LIB_DIR") {
            println!("cargo:rustc-link-search=native={}", lib_dir);
        }
        println!("cargo:rustc-link-lib=openblas");
    }
}

/// Emit the provisioned static ARM link directives, or refuse with a remedy.
///
/// The pinned provisioning helper (`.github/scripts/provision_arm_blas.py`)
/// and its composite action are the only supported source of these
/// archives, so a violated provisioning contract is a panic: failing here
/// names the remedy, while continuing would surface much later as an
/// opaque cross-linker error about missing BLAS/Fortran symbols.
fn link_provisioned_static_archives() {
    let lib_dir = match env::var("OPENBLAS_LIB_DIR") {
        Ok(value) if !value.is_empty() => value,
        _ => panic!(
            "{}",
            concat!(
                "the `static` OpenBLAS feature is enabled for a Linux aarch64 build, which ",
                "links the provisioned static OpenBLAS/LAPACK, gfortran and gcc archives, ",
                "but OPENBLAS_LIB_DIR is not set (or is empty). Provision them first, e.g.:\n",
                "  python3 .github/scripts/provision_arm_blas.py --dest /absolute/dir\n",
                "then export OPENBLAS_LIB_DIR=/absolute/dir/lib (the provision-arm-blas ",
                "composite action exports it for CI builds)"
            )
        ),
    };

    let lib_dir_path = Path::new(&lib_dir);
    if !lib_dir_path.is_absolute() {
        // Cargo resolves build-script paths against the package root, so a
        // relative lib dir would silently watch and link the wrong location.
        panic!(
            "{}",
            format!(
                "OPENBLAS_LIB_DIR must be an absolute path; got '{lib_dir}'. Use the \
                 absolute lib_dir the provisioning helper reports (python3 \
                 .github/scripts/provision_arm_blas.py --dest <dir>)"
            )
        );
    }

    let missing: Vec<&str> = STATIC_LINKS
        .iter()
        .filter(|(archive, _)| !lib_dir_path.join(archive).is_file())
        .map(|(archive, _)| *archive)
        .collect();
    if !missing.is_empty() {
        panic!(
            "{}",
            format!(
                "OPENBLAS_LIB_DIR={lib_dir} is missing the provisioned static archives: \
                 {}. Re-run the provisioning helper (python3 \
                 .github/scripts/provision_arm_blas.py --dest <dir>) or the \
                 provision-arm-blas composite action, and point OPENBLAS_LIB_DIR at the \
                 resulting tree's lib/ directory",
                missing.join(", ")
            )
        );
    }

    let provenance = lib_dir_path.join("..").join(PROVISIONED_MARKER);
    if !provenance.is_file() {
        panic!(
            "{}",
            format!(
                "OPENBLAS_LIB_DIR={lib_dir} does not look like a provisioned tree: {} is \
                 missing (the provisioning helper publishes its provenance marker one \
                 directory above lib/). Re-run python3 .github/scripts/provision_arm_blas.py \
                 --dest <dir> or the provision-arm-blas composite action, and point \
                 OPENBLAS_LIB_DIR at the resulting tree's lib/ directory",
                provenance.display()
            )
        );
    }

    println!("cargo:rustc-link-search=native={}", lib_dir);
    for (_, link_name) in STATIC_LINKS {
        println!("cargo:rustc-link-lib=static={}", link_name);
    }
    println!("cargo:rerun-if-changed={}", provenance.display());
}
