//! The version this binary embeds, chosen once for every analysis.
//!
//! `CARGO_PKG_VERSION` is the workspace manifest. Cargo-chef rewrites member
//! manifests to `0.0.1` while it caches Docker layers, and the committed
//! manifest has lagged the release tag, so neither is the version a result
//! should record. `build.rs` emits `EMPIROAR_VERSION` from the
//! `EMPIROAR_BUILD_VERSION` override (the git-derived stamp the wheels use,
//! from the environment or `.cargo/build-version.toml`) and falls back to
//! the manifest only when that override is absent.

// `build.rs` compiles this file through its own `#[path]` and cannot call
// this module. The include exists so the selector tests run in the crate.
#[cfg(test)]
#[path = "build_version_select.rs"]
mod select;

/// The version stamped into `--version`, run metadata, and ROAR metadata.
pub fn package_version() -> &'static str {
    env!("EMPIROAR_VERSION")
}
