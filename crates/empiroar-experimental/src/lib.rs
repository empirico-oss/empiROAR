//! Prototype analyses, behind an opt-in boundary.
//!
//! Everything reachable from this crate is a prototype: published to the
//! workspace so it can be used and measured, but not covered by the
//! compatibility expectations the rest of empiroar sets.
//!
//! # The stability contract
//!
//! For anything re-exported here, the following may change with no deprecation
//! cycle and no migration path:
//!
//! - **Result schemas.** Column names, types, order, and the Hive partition key.
//!   The `ArrowResultRecord` alignment checks pin a schema against its own writer,
//!   not against the last release, so a prototype's parquet output is readable by
//!   the version that wrote it and nothing more.
//! - **Identifiers written into output.** Method ids, `analysis_type` discriminants,
//!   and metadata sidecar filenames — the things a downstream query filters on.
//! - **Entry points, configs, and CLI flags**, including their names.
//! - **Whether the prototype exists at all.** A prototype that does not earn its
//!   keep is removed rather than deprecated.
//!
//! A prototype graduates by moving its feature out of [`empiroar`]'s
//! `experimental` umbrella and into the default set, at which point the usual
//! expectations apply. Graduation deliberately does **not** require renaming the
//! prototype's crate: the status lives in the path a consumer writes
//! (`empiroar::experimental::…`) and in this document, not in the crate name.
//!
//! # Where the boundary is enforced, and where it is not
//!
//! The opt-in is a property of the **library**, not the binary:
//!
//! - [`empiroar`] excludes `experimental` from its default features, so a Rust
//!   consumer that depends on the facade compiles none of this unless it asks.
//! - `empiroar-cli` **includes** it by default, so the shipped binary, container
//!   image, and wheels carry the prototypes. Cargo features do not reach someone
//!   installing a wheel, so gating the binary would put the prototypes out of
//!   reach of every non-Rust user while adding a feature flag to every build site
//!   that produces a release artifact.
//!
//! The consequence worth stating plainly: **presence in the CLI is not a
//! stability signal.** A prototype appears in `--help` alongside `gwas` and `ld`
//! while offering none of their guarantees, which is why the intended CLI shape is
//! a nested `empiroar experimental <analysis>` group rather than a top-level
//! subcommand — the boundary should be visible to someone reading `--help` who
//! will never read this crate's docs.
//!
//! # Adding a prototype
//!
//! Give it its own crate, then add one optional dependency and one feature here,
//! plus a matching per-prototype feature on [`empiroar`] (enabling that crate's
//! internal `_experimental-boundary` marker and this crate's feature) and one entry
//! on [`empiroar`]'s `experimental` umbrella. Nothing else — in particular no `cfg`
//! in [`empiroar`]'s `lib.rs` and no change to `empiroar-cli`, both of which are
//! written against the marker and the umbrella rather than against any one
//! prototype.
//!
//! The umbrella entry is the one step a prototype may skip, and `simulation` does.
//! `empiroar-cli` ships `experimental` in its default set, so the umbrella is also
//! the switch that puts a prototype's dependencies into every release binary,
//! container image and wheel. A prototype whose dependency set is heavy *and* whose
//! entry point is not the shipped CLI — `simulation` is reached through its own
//! extension module in its own wheel, and drags in `tskit`'s vendored C sources and
//! a bindgen run — earns its feature here and on [`empiroar`] but stays off the
//! umbrella until something on
//! the shipped binary actually calls it. The cost of the exception is that
//! `--features experimental` does not mean "every prototype"; the per-prototype
//! feature names remain exact either way, which is why they are the documented way
//! to ask.
//!
//! A prototype must not be depended upon by anything outside this boundary — a
//! stable subcommand reaching into a prototype crate is the one arrangement this
//! crate exists to prevent, and nothing but review catches it.
//!
//! [`empiroar`]: https://github.com/empirico-oss/empiroar

/// Gene burden aggregation into a ROAR dataset.
#[cfg(feature = "burden")]
pub use empiroar_burden as burden;

/// Random genome-wide variant sampling of a ROAR dataset.
#[cfg(feature = "sample")]
pub use empiroar_sample as sample;

/// Mendelian randomization and causal networks from summary statistics and LD.
///
/// See [`empiroar_causal_inference`] for the crate's own documentation. One
/// pairwise-MR entry point exists (`runner::run_pairwise_mr`); the estimator and
/// selection tables are deliberately sparse while the method tracks are written.
#[cfg(feature = "causal-inference")]
pub use empiroar_causal_inference as causal_inference;

/// msprime/tskit tree sequences to ROAR, for simulating genetic data at cohort
/// scale.
///
/// See [`empiroar_simulation`] for the crate's own documentation. Three operations
/// — a synthetic reference, the tree-sequence ingest, and a missingness pass — plus
/// an orchestrator over all three. Reached through `pyo3-empiroar-simulation`, which
/// depends on this crate rather than on the prototype directly, and ships as the
/// `empiroar[simulation]` extra rather than through `empiroar-cli`; see the note
/// about the umbrella above.
#[cfg(feature = "simulation")]
pub use empiroar_simulation as simulation;

/// Rewrite an empiroar GWAS parquet tree into encodings old Spark can read.
///
/// See [`empiroar_gwas_filter`] for the crate's own documentation. One entry
/// point, `run_filter`, keeps rows whose headline `p_value` is at most a
/// caller threshold and writes a new tree. Reached through
/// `empiroar experimental gwas-filter`.
#[cfg(feature = "gwas-filter")]
pub use empiroar_gwas_filter as gwas_filter;

/// Filter an AoU Hail Table GWAS by `Pvalue` into a Spark-safe parquet tree.
///
/// See [`empiroar_hail_filter`] for the crate's own documentation. One entry
/// point, `run_hail_filter`, keeps finite rows at or below a caller threshold
/// and writes a new tree. Reached through `empiroar experimental hail-filter`.
#[cfg(feature = "hail-filter")]
pub use empiroar_hail_filter as hail_filter;

/// Summary-statistics fine-mapping; v1 is a faithful port of SuSiEx.
///
/// See [`empiroar_finemap`]. Reached through `empiroar experimental finemap-susiex`.
#[cfg(feature = "finemap")]
pub use empiroar_finemap as finemap;
/// Composite genotypes from ordered conditions over several variants.
///
/// See [`empiroar_multicombo`]. Reached through `empiroar experimental multicombo`.
#[cfg(feature = "multicombo")]
pub use empiroar_multicombo as multicombo;

#[cfg(test)]
mod tests {
    /// The re-export is the whole point of the crate, so it is asserted by
    /// resolving something through it rather than described in prose: if the
    /// `pub use` or its `cfg` gate regresses, this fails to compile.
    #[cfg(feature = "causal-inference")]
    #[test]
    fn causal_inference_resolves_through_the_boundary() {
        let stages = crate::causal_inference::ALL_STAGES;
        assert!(
            !stages.is_empty(),
            "the pairwise-MR stage should be reachable through the re-export"
        );
    }

    #[cfg(feature = "gwas-filter")]
    #[test]
    fn gwas_filter_resolves_through_the_boundary() {
        let _kind = crate::gwas_filter::GWAS_FILTER_RUN;
    }

    #[cfg(feature = "hail-filter")]
    #[test]
    fn hail_filter_resolves_through_the_boundary() {
        let _kind = crate::hail_filter::HAIL_FILTER_RUN;
    }

    #[cfg(feature = "finemap")]
    #[test]
    fn finemap_resolves_through_the_boundary() {
        let _params = crate::finemap::susiex::SusiexParams::default();
    }
    #[cfg(feature = "multicombo")]
    #[test]
    fn multicombo_resolves_through_the_boundary() {
        let _kind = crate::multicombo::MULTICOMBO_RUN;
    }

    #[cfg(feature = "simulation")]
    #[test]
    fn simulation_re_export_resolves() {
        // Resolving a type *and* a function keeps the assertion honest about the
        // whole re-export rather than about the module path alone.
        let timings = crate::simulation::StepTimings::new();
        assert_eq!(timings.total_seconds(), 0.0);
    }
}
