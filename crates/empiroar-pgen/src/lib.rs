//! PLINK 2 PGEN support for the ROAR pipeline: read into ROAR, and write back
//! out.
//!
//! # Where this crate sits
//!
//! The read half implements
//! [`empiroar_genotype_io::parquet_utils::GenotypeBatchSource`] — the same trait
//! PLINK 1, VCF, BGEN, and existing `.roar` datasets implement — so the parquet
//! writer never learns that PGEN exists and nothing about the ROAR format or
//! its version changes to accommodate it.
//!
//! It depends on `empiroar-storage` for bytes, `empiroar-core` for the
//! format-free hard-call arithmetic, and `empiroar-genotype-io` for the producer
//! trait and the cohort primitives. It deliberately does **not** depend on
//! `empiroar-vcf` or `empiroar-bgen`: the formats share their kernel by all
//! sitting on top of it, not by reaching sideways into each other.
//!
//! # What makes PGEN different from the formats already here
//!
//! **It carries its own index.** A VCF or BGEN needs a `.roaridx` sidecar
//! because nothing in the file says where variant *n* starts. A PGEN header
//! stores the byte offset of every 65,536-variant block plus the type and
//! length of every record, so the index is *read* rather than *built*, and
//! there is no sidecar, no scan pass, and no decode-policy fingerprint to keep
//! in step. See [`header`].
//!
//! **Records are not independent.** An LD-compressed record stores only the
//! samples whose genotype differs from the most recent *non*-LD-compressed
//! record, and that base can sit in a previous chromosome. One file therefore
//! has to be served by one source, shared across the per-chromosome fan-out
//! rather than split by it — which is what `impl GenotypeBatchSource for Arc<S>`
//! exists for.
//!
//! **The two-bit table is not PLINK 1's.** PGEN numbers hom-REF `0` and
//! double-ALT `2`; a `.bed` numbers them `3` and `0`. A PGEN file may contain
//! either, because storage mode `0x01` *is* a PLINK 1 body. Getting this wrong
//! inverts every homozygous call in a file and raises no error, so the two
//! tables are separate functions in [`spec`] and every fixture pins all four
//! call classes.
//!
//! # What does not survive ingest
//!
//! ROAR stores three roaring bitmaps per variant (het / hom-ALT / missing) with
//! hom-REF implicit. It has no slot for a dosage, a phase, or a third allele.
//! Records carrying phase or a third allele are **refused**, not approximated —
//! each with the `plink2` re-export flags that produce a file without them.
//!
//! A dosage track is never decoded either. It sits after the record's main
//! track, the hard calls the file already stores, so `--hard-calls file` reads
//! that track and skips the dosage bytes by record length. A fileset carrying
//! dosages has no default rule: hard-calling behind the user's back would pick
//! calls they did not choose, so the choice is required and recorded.

pub mod decode;
pub mod difflist;
pub mod encode;
pub mod error;
pub mod export;
pub mod header;
mod index_builder;
pub mod plan;
pub mod psam;
pub mod pvar;
pub mod report;
pub mod source;
pub mod spec;
pub mod write;

// The crate root re-exports only what other crates consume; a root alias is a
// compatibility commitment, so it is not free to add.
pub use decode::{decode_main_track, MainTrackEncoding};
pub use error::{PgenError, UnsupportedTrack};
pub use export::{run_export, PgenExportConfig, PgenExportResult};
pub use header::{DatasetDimensions, PgenHeader, RecordLocation};
pub use plan::{PgenIngestPlan, PgenPlanError, PgenPlanOptions};
pub use report::{PgenIngestReport, PgenIngestTally};
pub use source::PgenGenotypeSource;
pub use spec::{HardCallCategory, IndexWidths, MainTrack, ProvisionalRef, RecordType, StorageMode};
pub use write::PgenWriter;
// `RemoteAccess` is owned by `empiroar-storage` and is not a PGEN concept, but
// `--pgen-remote-access` is a PGEN flag and the generated pyo3 config renders
// its type as a path through the facade. Re-exported here so that path is
// `empiroar::pgen::…` rather than a new root-level re-export on the facade,
// which would be a wider compatibility commitment than the flag needs.
pub use empiroar_storage::shard_reader::RemoteAccess;
