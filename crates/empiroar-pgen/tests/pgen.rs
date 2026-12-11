//! Integration tests for `empiroar-pgen`.
//!
//! Fixtures are synthesized at runtime from the PLINK 2 specification rather
//! than committed as binaries, and never by the writer in this crate: an
//! encoder cannot author its own oracle.

#[path = "pgen/fixture.rs"]
mod fixture;

#[path = "pgen/spec_test.rs"]
mod spec_test;

#[path = "pgen/header_test.rs"]
mod header_test;

#[path = "pgen/decode_test.rs"]
mod decode_test;

#[path = "pgen/encode_test.rs"]
mod encode_test;

#[path = "pgen/source_test.rs"]
mod source_test;

#[path = "pgen/write_test.rs"]
mod write_test;
