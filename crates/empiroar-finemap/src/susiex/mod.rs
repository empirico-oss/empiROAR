//! Multi-ancestry SuSiE on summary statistics (SuSiEx).
//!
//! Portions of this module are derived from SuSiEx (https://github.com/getian107/SuSiEx).
//! Copyright (c) 2020 Tian Ge.
//! Licensed under the MIT License; see THIRD_PARTY_NOTICES.md at the repository root.
//!
//! Reference revision: `1db2f58`, `src/model.cpp` and `src/data.cpp`. The port
//! keeps the reference's arithmetic order where it changes results (sequential
//! `f64` accumulation over `f32` LD, the per-effect update order) so output can
//! be compared value-for-value against the SuSiEx binary on identical inputs.

pub mod assemble;
mod credible_sets;
mod export;
mod inputs;
mod model;
mod posthoc;
pub mod results;
mod runner;

pub use credible_sets::CredibleSet;
pub use export::write_susiex_inputs;
pub use inputs::{SusiexInputError, SusiexInputs};
pub use model::{fit, FitStatus, SusiexFit, SusiexParams};
pub use posthoc::posthoc_ancestry_probabilities;
pub use runner::{
    parameter_report, region_dir_name, run_susiex, validate_request, RegionAncestryReport,
    RegionReport, SampleSetSpec, SusiexRequest, SusiexSummary, FINEMAP_SUSIEX_RUN,
};
