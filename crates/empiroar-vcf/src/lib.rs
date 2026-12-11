//! VCF/BCF support for the ROAR pipeline: read into ROAR, and write back out.
//!
//! # Where this crate sits
//!
//! The read half implements [`empiroar_genotype_io::parquet_utils::GenotypeBatchSource`]
//! — the same trait PLINK and existing `.roar` datasets implement — so the
//! parquet writer never learns that VCF exists. Nothing about the ROAR format,
//! its schema, or its version changes to accommodate VCF.
//!
//! # The one hard constraint
//!
//! `GenotypeBatchSource::next_batch(&self, chrom, start, count)` is *stateless
//! random access* by chromosome-local variant ordinal, called concurrently and
//! out of order from a rayon pool. A VCF is a single-pass compressed stream. The
//! bridge is [`index::ShardIndex`], a persisted table of byte anchors keyed by
//! emitted-row ordinal.
//!
//! **Emitted rows are not VCF lines.** Multiallelic sites split into one ROAR row
//! per ALT allele, so a shard's ordinal space is longer than its line count. Every
//! count and every anchor in this crate is in emitted-row space. Getting this
//! wrong does not raise an error anywhere — it silently returns the wrong
//! variants — which is why the splitter's row count is a pure function of the
//! record and why the sidecar fingerprint covers the decode policy, not just the
//! file bytes.
//!
//! # What does not survive ingest
//!
//! ROAR stores three roaring bitmaps per variant (het / hom-alt / missing) with
//! hom-ref implicit. It has no slot for a dosage, a posterior, or a third allele.
//! So: dosages are hard-called (see [`semantics`]), INFO/QUAL/FILTER are dropped,
//! and the VCF ID is replaced by `chrom:pos:REF:ALT` — after a multiallelic split
//! one VCF ID would not be unique per row, and every downstream join keys
//! on that canonical form. rsIDs therefore do not round-trip.

pub mod cursor;
pub mod export;
pub mod index;
pub mod plan;
pub mod reference_check;
pub mod report;
pub mod semantics;
pub mod source;
pub mod write;

// The crate root re-exports only the names other crates actually consume; the
// rest of each module's surface is reached through the module itself. A root
// alias is a compatibility commitment, so it is not free to add.
pub use export::{run_export, VcfExportConfig, VcfExporter};
pub use plan::{SidecarPolicy, VcfIngestPlan, VcfPlanOptions};
// The ranged shard reader moved to `empiroar-storage` (it never knew what a
// variant was; see that module's docs). These two names stay re-exported here
// because they are this crate's *CLI vocabulary*: `--vcf-remote-access` and
// `--vcf-read-block-size` are VCF flags, and `args.rs` and the generated
// pyo3 config surface both spell them `empiroar_vcf::` / `empiroar::vcf::`.
pub use empiroar_storage::shard_reader::{RemoteAccess, DEFAULT_READ_BLOCK_BYTES};
pub use reference_check::{ReferenceSpans, VcfReferenceCheck};
pub use report::VcfIngestTally;
pub use semantics::{
    HalfCallPolicy, MultiallelicPolicy, PloidyPolicy, SkipReason, SymbolicAltPolicy,
    UnknownContigPolicy, VcfDecodeOptions,
};
pub use source::VcfGenotypeSource;
