//! BGEN support for the ROAR pipeline: read into ROAR, and write back out.
//!
//! # Where this crate sits
//!
//! The read half implements
//! [`empiroar_genotype_io::parquet_utils::GenotypeBatchSource`] — the same trait
//! PLINK, VCF, and existing `.roar` datasets implement — so the parquet writer
//! never learns that BGEN exists. Nothing about the ROAR format, its schema, or
//! its version changes to accommodate it.
//!
//! It depends on `empiroar-storage` for bytes, `empiroar-core` for the
//! format-free hard-call arithmetic, and `empiroar-genotype-io` for the producer
//! trait and the shared sidecar/cohort primitives. It deliberately does **not**
//! depend on `empiroar-vcf`: the two formats share their kernel by both sitting
//! on top of it, not by one reaching sideways into the other, and `noodles` has
//! no business in this build graph.
//!
//! # The one hard constraint
//!
//! `next_batch(&self, chrom, start, count)` is *stateless random access* by
//! chromosome-local variant ordinal, called concurrently and out of order from a
//! rayon pool, and the writer needs each chromosome's total row count before it
//! writes anything. A BGEN is a single-pass stream of variable-length variant
//! blocks whose count of *ROAR rows* is nowhere in its bytes. The bridge is
//! [`scan::BgenShardIndex`], a persisted table of byte anchors keyed by
//! emitted-row ordinal.
//!
//! **Emitted rows are not variants.** A `K`-allele site becomes `K - 1` ROAR
//! rows, so a shard's ordinal space is longer than its variant count. Every
//! count and every anchor here is in emitted-row space. Getting this wrong
//! raises no error — it silently returns the wrong variants — which is why the
//! row count is a pure function of the identifying data and why the sidecar
//! fingerprint covers the decode policy, not just the file bytes.
//!
//! # What does not survive ingest
//!
//! ROAR stores three roaring bitmaps per variant (het / hom-alt / missing) with
//! hom-ref implicit. It has no slot for a probability, a phase, or a third
//! allele. So: probabilities are hard-called (see [`semantics`]), phase is lost,
//! multiallelic sites are split one row per ALT, and the BGEN variant ID and
//! rsID are replaced by `chrom:pos:REF:ALT` — after a split one ID would no
//! longer be unique per row, and every downstream join keys on that canonical
//! form. **A ROAR dataset built from a BGEN is hard calls, and re-exporting it
//! to BGEN produces probabilities of 1.0 rather than the originals.**

pub mod decode;
pub mod error;
pub mod export;
pub mod plan;
pub mod report;
pub mod sample_file;
pub mod scan;
pub mod semantics;
pub mod source;
pub mod spec;
pub mod write;

// The crate root re-exports only the names other crates consume; a root alias is
// a compatibility commitment, so it is not free to add.
pub use error::BgenError;
// This crate's CLI vocabulary. `SidecarPolicy` and `RemoteAccess` are owned by
// `empiroar-genotype-io` and `empiroar-storage` respectively — they are not BGEN
// concepts — but `--bgen-index-cache` and `--bgen-remote-access` are BGEN flags,
// and the generated pyo3 config renders their types as paths from the facade.
// Re-exported here so that path is `empiroar::bgen::…` rather than a new
// root-level re-export on the facade, which would be a wider compatibility
// commitment than either flag needs.
pub use empiroar_genotype_io::sidecar::SidecarPolicy;
pub use empiroar_storage::shard_reader::RemoteAccess;
pub use export::{run_export, BgenExportConfig, BgenExportResult};
pub use plan::{BgenIngestPlan, BgenPlanError, BgenPlanOptions};
pub use report::{BgenIngestReport, BgenIngestTally};
pub use semantics::{BgenDecodeOptions, SymbolicAllelePolicy};
pub use source::BgenGenotypeSource;
pub use spec::{Compression, Layout};
pub use write::BgenWriteOptions;
