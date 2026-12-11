//! Reading a tree sequence.
//!
//! Every tskit iteration in this crate goes through here. Nothing outside
//! `trees` may construct a tskit tree iterator, because two behaviours of
//! tskit 0.16.3 have to be handled identically at every call site and are
//! encapsulated in [`cursor`] instead — see its module docs.

pub mod cursor;
pub mod handle;

pub use cursor::TreeCursor;
pub use handle::TreeSeqHandle;
