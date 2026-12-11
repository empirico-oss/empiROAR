//! Convert pipeline integration tests (single binary).

#[path = "convert/convert_chrx_test.rs"]
mod convert_chrx_test;

#[path = "convert/convert_chromosome_subset_test.rs"]
mod convert_chromosome_subset_test;

#[path = "convert/convert_filters_test.rs"]
mod convert_filters_test;
#[path = "convert/convert_genotype_compression_test.rs"]
mod convert_genotype_compression_test;

#[path = "convert/convert_parallel_determinism_test.rs"]
mod convert_parallel_determinism_test;

#[path = "convert/append_resume_test.rs"]
mod append_resume_test;

#[path = "convert/bgen_round_trip_test.rs"]
mod bgen_round_trip_test;

#[path = "convert/pgen_ingest_test.rs"]
mod pgen_ingest_test;

#[path = "convert/pgen_round_trip_test.rs"]
mod pgen_round_trip_test;

#[path = "convert/export_chromosome_subset_test.rs"]
mod export_chromosome_subset_test;

#[path = "convert/export_test.rs"]
mod export_test;

#[path = "convert/export_variant_list_plan_test.rs"]
mod export_variant_list_plan_test;

#[path = "convert/tsv_export_test.rs"]
mod tsv_export_test;

#[path = "convert/minor_encoding_test.rs"]
mod minor_encoding_test;

#[path = "convert/round_trip_test.rs"]
mod round_trip_test;

#[path = "convert/reference_alignment_test.rs"]
mod reference_alignment_test;

#[path = "convert/concat_samples_test.rs"]
mod concat_samples_test;

#[path = "convert/plink_filters_test.rs"]
mod plink_filters_test;

#[path = "convert/vcf_overwrite_test.rs"]
mod vcf_overwrite_test;

#[path = "convert/write_mode_test.rs"]
mod write_mode_test;
