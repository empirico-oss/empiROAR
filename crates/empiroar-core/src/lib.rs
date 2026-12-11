pub mod cancel;
pub mod chromosome;
pub mod contingency;
pub mod genetic_entity_type;
pub mod genetic_utils;
pub mod genotype_calling;
pub mod genotype_orientation;
pub mod hard_call_rule;
pub mod king_counts;
pub mod phenotype;
pub mod phenotype_batch;
pub mod phenotype_plan;
// Private with the used functions re-exported below, following
// `reference_alignment`'s shape: consumers need the four
// validators, not the module namespace.
mod probability;
mod reference_alignment;
pub mod roar_format_version;
pub mod roaring_bit_counts;
pub mod variant_alleles;
pub mod variant_id;

pub use genetic_utils::ETXRoaringGenotype;
pub use genotype_orientation::DatasetGenotypeCoding;
pub use phenotype::PhenotypeBitmap;
pub use phenotype_batch::{PhenotypeBatchPlan, PhenotypeBatchRequestError};
pub use phenotype_plan::PhenotypePlan;
pub use probability::{
    parse_probability_exclusive, parse_probability_inclusive_upper, validate_probability_exclusive,
    validate_probability_inclusive_upper,
};
pub use reference_alignment::{BimRefAllele, ReferenceUnalignedVariants};
pub use roar_format_version::{
    check_reader_compatibility, IncompatibleRoarFormatVersion, CURRENT_ROAR_FORMAT_VERSION,
    LEGACY_ROAR_FORMAT_VERSION, READER_MAX_ROAR_FORMAT_VERSION,
};
