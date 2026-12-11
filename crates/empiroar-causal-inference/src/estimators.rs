//! MR estimators, one module per method.
//!
//! Each module owns its estimator *and* its [`crate::registry::MrMethodDescriptor`]
//! constant, so adding a method touches its own new file plus one appended line
//! in [`crate::registry::MR_METHODS`]. That is deliberate: several methods are
//! developed in parallel, and co-locating the descriptor with the implementation
//! keeps them out of each other's diffs.

pub mod ivw;
