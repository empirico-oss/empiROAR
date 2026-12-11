//! The three public operations, and the orchestrator over them.
//!
//! Composition only. Nothing here decodes a genotype, maps a position or writes a
//! parquet byte: [`empiroar_trees::plan`] decides what rows exist and loads the
//! cohort, [`empiroar_convert::trees_ingest`] writes the dataset,
//! [`crate::reference`] writes the FASTA, and these modules choose the order and
//! report what happened.
//!
//! [`mod@reference`], [`trees_to_roar`] and [`missingness`] are the three
//! operations the converter specifies; [`cohort`] runs them in order over one shared
//! plan. [`dataset`] is what the missingness rewrite needs and the ingest no
//! longer does: a chromosome loop and a single metadata commit, kept out of
//! `convert` on purpose — see [`crate::align`].

pub mod cohort;
pub mod dataset;
pub mod missingness;
pub mod reference;
pub mod trees_to_roar;
