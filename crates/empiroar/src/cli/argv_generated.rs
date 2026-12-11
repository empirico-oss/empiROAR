#[cfg(feature = "burden")]
impl CliArgv for BurdenArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--input", &self.input);
        push_value(tokens, "--burdens", &self.burdens);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "burden")]
impl BurdenArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("burden".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
impl CliArgv for CitationArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.bibtex {
            tokens.push("--bibtex".to_string());
        }
        Ok(())
    }
}
impl CitationArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "citation", self)
    }
}
#[cfg(feature = "convert")]
impl CliArgv for ConvertArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value_enum(tokens, "--to", &self.to);
        push_value_enum(tokens, "--from", &self.from);
        if let Some(value) = &self.input {
            push_value(tokens, "--input", value);
        }
        for value in &self.concat_samples {
            push_value(tokens, "--concat-samples", value);
        }
        if self.concat_outer {
            tokens.push("--concat-outer".to_string());
        }
        if let Some(value) = &self.bed_glob {
            push_value(tokens, "--bed-glob", value);
        }
        if let Some(value) = &self.bed {
            push_value(tokens, "--bed", value);
        }
        if let Some(value) = &self.bim {
            push_value(tokens, "--bim", value);
        }
        if let Some(value) = &self.fam {
            push_value(tokens, "--fam", value);
        }
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        push_value(tokens, "--rows-per-batch", &self.rows_per_batch);
        push_value(tokens, "--batches-per-file", &self.batches_per_file);
        push_value(tokens, "--genotype-compression", &self.genotype_compression);
        if self.backup_metadata {
            tokens.push("--backup-metadata".to_string());
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        self.variant_qc.append_argv_tokens(tokens)?;
        if let Some(value) = &self.min_hwe {
            push_value(tokens, "--min-hwe", value);
        }
        if let Some(value) = &self.filter_samples {
            push_value(tokens, "--filter-samples", value);
        }
        if let Some(value) = &self.exclude_samples {
            push_value(tokens, "--exclude-samples", value);
        }
        push_value(tokens, "--working-dir", &self.working_dir);
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        push_value(tokens, "--optimize-layout", &self.optimize_layout);
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if let Some(value) = &self.covariate_data {
            push_value(tokens, "--covariate-data", value);
        }
        push_value(tokens, "--similarity-covariates", &self.similarity_covariates);
        push_value(tokens, "--sample-id-column", &self.sample_id_column);
        push_value(tokens, "--ordering-strategy", &self.ordering_strategy);
        if let Some(value) = &self.reference {
            push_value(tokens, "--reference", value);
        }
        push_value_enum(
            tokens,
            "--reference-unaligned-variants",
            &self.reference_unaligned_variants,
        );
        push_value_enum(tokens, "--bim-ref-allele", &self.bim_ref_allele);
        if self.ref_from_id {
            tokens.push("--ref-from-id".to_string());
        }
        if self.embed_variant_qc {
            tokens.push("--embed-variant-qc".to_string());
        }
        if self.embed_variant_qc_hwe {
            tokens.push("--embed-variant-qc-hwe".to_string());
        }
        if let Some(value) = &self.hard_calls {
            push_value_enum(tokens, "--hard-calls", value);
        }
        if let Some(value) = &self.hard_call_min_probability {
            push_value(tokens, "--hard-call-min-probability", value);
        }
        if let Some(value) = &self.hard_call_max_dosage_distance {
            push_value(tokens, "--hard-call-max-dosage-distance", value);
        }
        if let Some(value) = &self.vcf {
            push_value(tokens, "--vcf", value);
        }
        if let Some(value) = &self.vcf_glob {
            push_value(tokens, "--vcf-glob", value);
        }
        push_value_enum(tokens, "--vcf-multiallelic", &self.vcf_multiallelic);
        push_value_enum(tokens, "--vcf-symbolic-alt", &self.vcf_symbolic_alt);
        push_value_enum(tokens, "--vcf-unknown-contig", &self.vcf_unknown_contig);
        push_value_enum(tokens, "--vcf-ploidy", &self.vcf_ploidy);
        push_value_enum(tokens, "--vcf-half-call", &self.vcf_half_call);
        push_value_enum(tokens, "--vcf-index-cache", &self.vcf_index_cache);
        push_value_enum(tokens, "--vcf-remote-access", &self.vcf_remote_access);
        push_value(tokens, "--vcf-read-block-size", &self.vcf_read_block_size);
        if self.vcf_reference_check {
            tokens.push("--vcf-reference-check".to_string());
        }
        if let Some(value) = &self.bgen {
            push_value(tokens, "--bgen", value);
        }
        if let Some(value) = &self.bgen_glob {
            push_value(tokens, "--bgen-glob", value);
        }
        if let Some(value) = &self.bgen_sample {
            push_value(tokens, "--bgen-sample", value);
        }
        push_value_enum(tokens, "--bgen-symbolic-allele", &self.bgen_symbolic_allele);
        push_value_enum(tokens, "--bgen-index-cache", &self.bgen_index_cache);
        push_value_enum(tokens, "--bgen-remote-access", &self.bgen_remote_access);
        push_value(tokens, "--bgen-read-block-size", &self.bgen_read_block_size);
        push_value(tokens, "--bgen-bits", &self.bgen_bits);
        push_value_enum(tokens, "--bgen-compression", &self.bgen_compression);
        if let Some(value) = &self.pgen {
            push_value(tokens, "--pgen", value);
        }
        if let Some(value) = &self.pgen_glob {
            push_value(tokens, "--pgen-glob", value);
        }
        if let Some(value) = &self.pgen_pvar {
            push_value(tokens, "--pgen-pvar", value);
        }
        if let Some(value) = &self.pgen_psam {
            push_value(tokens, "--pgen-psam", value);
        }
        push_value_enum(tokens, "--pgen-remote-access", &self.pgen_remote_access);
        push_value(tokens, "--pgen-read-block-size", &self.pgen_read_block_size);
        if let Some(value) = &self.trees {
            push_value(tokens, "--trees", value);
        }
        if let Some(value) = &self.trees_chroms {
            push_value(tokens, "--trees-chroms", value);
        }
        if let Some(value) = &self.trees_allele_labelling {
            push_value(tokens, "--trees-allele-labelling", value);
        }
        if let Some(value) = &self.trees_alt_major_fraction {
            push_value(tokens, "--trees-alt-major-fraction", value);
        }
        if let Some(value) = &self.trees_alt_major_seed {
            push_value(tokens, "--trees-alt-major-seed", value);
        }
        if let Some(value) = &self.trees_memory_ceiling_bytes {
            push_value(tokens, "--trees-memory-ceiling-bytes", value);
        }
        if let Some(value) = &self.trees_reference_report {
            push_value(tokens, "--trees-reference-report", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "convert")]
impl ConvertArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "convert", self)
    }
}
#[cfg(
    any(
        feature = "finemap",
        feature = "multicombo",
        feature = "causal-inference",
        feature = "gwas-filter",
        feature = "hail-filter",
        feature = "burden",
        feature = "sample"
    )
)]
impl CliArgv for ExperimentalArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        self.command.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(
    any(
        feature = "finemap",
        feature = "multicombo",
        feature = "causal-inference",
        feature = "gwas-filter",
        feature = "hail-filter",
        feature = "burden",
        feature = "sample"
    )
)]
impl ExperimentalArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "experimental", self)
    }
}
#[cfg(feature = "finemap")]
impl CliArgv for FinemapSusiexArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--gwas-output", &self.gwas_output);
        push_value(tokens, "--phenotype", &self.phenotype);
        push_value(tokens, "--genetic-data", &self.genetic_data);
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        {
            let mut values = self.region.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--region", value);
            }
        }
        if let Some(value) = &self.region_file {
            push_value(tokens, "--region-file", value);
        }
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--n-sig", &self.n_sig);
        push_value(tokens, "--level", &self.level);
        push_value(tokens, "--min-purity", &self.min_purity);
        push_value(tokens, "--pval-thresh", &self.pval_thresh);
        push_value(tokens, "--max-iter", &self.max_iter);
        push_value(tokens, "--tol", &self.tol);
        if self.mult_step {
            tokens.push("--mult-step".to_string());
        }
        push_value(tokens, "--maf", &self.maf);
        push_value_enum(tokens, "--zscore-source", &self.zscore_source);
        push_value_enum(tokens, "--sample-size", &self.sample_size);
        push_value(tokens, "--low-case-emac", &self.low_case_emac);
        push_value(tokens, "--max-region-variants", &self.max_region_variants);
        push_value(tokens, "--region-concurrency", &self.region_concurrency);
        if let Some(value) = &self.export_susiex_inputs {
            push_value(tokens, "--export-susiex-inputs", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "finemap")]
impl FinemapSusiexArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("finemap-susiex".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "pca")]
impl CliArgv for GrmArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.sample_list {
            push_value(tokens, "--sample-list", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.variants {
            push_value(tokens, "--variants", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--compute-mode", &self.compute_mode);
        push_value(tokens, "--relatedness-cutoff", &self.relatedness_cutoff);
        if self.no_cutoff {
            tokens.push("--no-cutoff".to_string());
        }
        push_value(tokens, "--min-maf", &self.min_maf);
        push_value(tokens, "--max-missing", &self.max_missing);
        push_value(tokens, "--screen-markers", &self.screen_markers);
        push_value(tokens, "--screen-seed", &self.screen_seed);
        push_value(tokens, "--band-size", &self.band_size);
        push_value(tokens, "--grm-band-rows", &self.grm_band_rows);
        if let Some(value) = &self.grm_part {
            push_value(tokens, "--grm-part", value);
        }
        if self.diagonal_one {
            tokens.push("--diagonal-one".to_string());
        }
        push_value(tokens, "--output-formats", &self.output_formats);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "pca")]
impl GrmArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "grm", self)
    }
}
#[cfg(feature = "pca")]
impl CliArgv for GrmGatherArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--grm-input", &self.grm_input);
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        push_value(tokens, "--output-formats", &self.output_formats);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "pca")]
impl GrmGatherArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "grm-gather", self)
    }
}
#[cfg(feature = "gwas")]
impl CliArgv for GwasArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.memory_budget.is_some() && self.phenotype_batch_size.is_some() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--memory-budget",
                right: "--phenotype-batch-size",
            });
        }
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--phenotype-data", &self.phenotype_data);
        if let Some(value) = &self.covariate_data {
            push_value(tokens, "--covariate-data", value);
        }
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.phenotype_list {
            push_value(tokens, "--phenotype-list", value);
        }
        if let Some(value) = &self.phenotypes {
            push_value(tokens, "--phenotypes", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--prefetch-depth", &self.prefetch_depth);
        push_value(
            tokens,
            "--prefetch-read-concurrency",
            &self.prefetch_read_concurrency,
        );
        if let Some(value) = &self.phenotype_batch_size {
            push_value(tokens, "--phenotype-batch-size", value);
        }
        if let Some(value) = &self.memory_budget {
            push_value(tokens, "--memory-budget", value);
        }
        if let Some(value) = &self.loco_root {
            push_value(tokens, "--loco-root", value);
        }
        {
            let mut values = self.loco_root_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--loco-root-override", value);
            }
        }
        if self.allow_missing_loco_offsets {
            tokens.push("--allow-missing-loco-offsets".to_string());
        }
        push_value_enum(tokens, "--binary-correction", &self.binary_correction);
        push_value(tokens, "--firth-threshold", &self.firth_threshold);
        push_value(tokens, "--spa-pthresh", &self.spa_pthresh);
        push_value(tokens, "--fet-max-mac", &self.fet_max_mac);
        push_value(tokens, "--fet-max-emcc", &self.fet_max_emcc);
        push_value(tokens, "--common-carrier-threshold", &self.common_carrier_threshold);
        push_value(
            tokens,
            "--firth-sparse-mac-threshold",
            &self.firth_sparse_mac_threshold,
        );
        push_value(tokens, "--min-qt-samples", &self.min_qt_samples);
        push_value(tokens, "--fet-min-cell-count", &self.fet_min_cell_count);
        if self.always_fisher_exact {
            tokens.push("--always-fisher-exact".to_string());
        }
        if self.covariate_preflight_auto_remediate {
            tokens.push("--covariate-preflight-auto-remediate".to_string());
        }
        if self.allow_missing_covariates {
            tokens.push("--allow-missing-covariates".to_string());
        }
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if let Some(value) = &self.covariates {
            push_value(tokens, "--covariates", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.trait_type {
            push_value(tokens, "--trait-type", value);
        }
        push_value(tokens, "--working-dir", &self.working_dir);
        if self.consistent_test_type_across_sample_sets {
            tokens.push("--consistent-test-type-across-sample-sets".to_string());
        }
        push_value(
            tokens,
            "--consistent-test-type-across-sample-sets-mcc",
            &self.consistent_test_type_mcc,
        );
        push_value(
            tokens,
            "--consistent-test-type-across-sample-sets-mac",
            &self.consistent_test_type_mac,
        );
        if let Some(value) = &self.consistent_test_type_p_threshold {
            push_value(tokens, "--consistent-test-type-p-threshold", value);
        }
        push_value(
            tokens,
            "--consistent-test-type-trigger-mcc",
            &self.consistent_test_type_trigger_mcc,
        );
        self.annotations.append_argv_tokens(tokens)?;
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        push_value(tokens, "--sample-id-column", &self.sample_id_column);
        if let Some(value) = &self.num_compaction_workers {
            push_value(tokens, "--num-compaction-workers", value);
        }
        self.variant_qc.append_argv_tokens(tokens)?;
        if let Some(value) = &self.min_effective_mac_filter {
            push_value(tokens, "--min-effective-mac-filter", value);
        }
        if let Some(value) = &self.max_effective_mac_filter {
            push_value(tokens, "--max-effective-mac-filter", value);
        }
        if let Some(value) = &self.min_case_count {
            push_value(tokens, "--min-case-count", value);
        }
        {
            let mut values = self.min_case_count_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-case-count-override", value);
            }
        }
        if let Some(value) = &self.min_control_count {
            push_value(tokens, "--min-control-count", value);
        }
        {
            let mut values = self.min_control_count_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-control-count-override", value);
            }
        }
        self.variant_qc_overrides.append_argv_tokens(tokens)?;
        if let Some(value) = &self.meta_output_dir {
            push_value(tokens, "--meta-output-dir", value);
        }
        push_value(tokens, "--meta-method", &self.meta_method);
        push_value(tokens, "--meta-min-cohorts", &self.meta_min_cohorts);
        if self.meta_require_all_cohorts {
            tokens.push("--meta-require-all-cohorts".to_string());
        }
        push_value(tokens, "--meta-min-cohort-mcc", &self.meta_min_cohort_mcc);
        push_value(tokens, "--meta-min-mcc", &self.meta_min_mcc);
        push_value(tokens, "--meta-min-mac", &self.meta_min_mac);
        push_value(tokens, "--meta-regression-types", &self.meta_regression_types);
        push_value(tokens, "--meta-compaction-workers", &self.meta_compaction_workers);
        {
            let mut values = self.variant_covariates.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--variant-covariates", value);
            }
        }
        if let Some(values) = &self.output_schema {
            let mut values = values.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--output-schema", value);
            }
        }
        if self.output_schema_allow_partial {
            tokens.push("--output-schema-allow-partial".to_string());
        }
        Ok(())
    }
}
#[cfg(feature = "gwas")]
impl GwasArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "gwas", self)
    }
}
#[cfg(feature = "gwas")]
impl CliArgv for GwasConditionalArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        self.gwas.append_argv_tokens(tokens)?;
        if let Some(value) = &self.region {
            push_value(tokens, "--region", value);
        }
        if let Some(value) = &self.anchor_variant {
            push_value(tokens, "--anchor-variant", value);
        }
        push_value(tokens, "--flank-bp", &self.flank_bp);
        push_value(tokens, "--p-stop-threshold", &self.p_stop_threshold);
        push_value(tokens, "--max-rounds", &self.max_rounds);
        if self.emit_per_round {
            tokens.push("--emit-per-round".to_string());
        }
        if self.emit_per_round_parquet {
            tokens.push("--emit-per-round-parquet".to_string());
        }
        if self.label_ld {
            tokens.push("--label-ld".to_string());
        }
        if let Some(value) = &self.region_label {
            push_value(tokens, "--region-label", value);
        }
        if let Some(value) = &self.variants_of_interest {
            push_value(tokens, "--variants-of-interest", value);
        }
        Ok(())
    }
}
#[cfg(feature = "gwas")]
impl GwasConditionalArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "gwas-conditional", self)
    }
}
#[cfg(feature = "gwas")]
impl CliArgv for GwasConditionalLociArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        self.gwas.append_argv_tokens(tokens)?;
        push_value(tokens, "--gwas-output", &self.gwas_output);
        push_value(tokens, "--locus-strategy", &self.locus_strategy);
        push_value(tokens, "--buffer-bp", &self.buffer_bp);
        push_value(tokens, "--extend-gap-bp", &self.extend_gap_bp);
        push_value(tokens, "--max-locus-span-bp", &self.max_locus_span_bp);
        push_value(tokens, "--locus-p-threshold", &self.locus_p_threshold);
        push_value(tokens, "--p-stop-threshold", &self.p_stop_threshold);
        push_value(tokens, "--max-rounds", &self.max_rounds);
        if self.label_ld {
            tokens.push("--label-ld".to_string());
        }
        if let Some(value) = &self.region_label {
            push_value(tokens, "--region-label", value);
        }
        Ok(())
    }
}
#[cfg(feature = "gwas")]
impl GwasConditionalLociArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "gwas-conditional-loci", self)
    }
}
#[cfg(feature = "gwas-filter")]
impl CliArgv for GwasFilterArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--gwas-results", &self.gwas_results);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--p-threshold", &self.p_threshold);
        if let Some(value) = &self.phenotypes {
            push_value(tokens, "--phenotypes", value);
        }
        if let Some(value) = &self.phenotype_list {
            push_value(tokens, "--phenotype-list", value);
        }
        if let Some(value) = &self.sample_set_id {
            push_value(tokens, "--sample-set-id", value);
        }
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        if let Some(value) = &self.where_expr {
            push_value(tokens, "--where", value);
        }
        push_value(tokens, "--partition-by", &self.partition_by);
        push_value(tokens, "--write-mode", &self.write_mode);
        push_value(tokens, "--mac-min", &self.mac_min);
        push_value(tokens, "--mcc-min", &self.mcc_min);
        if let Some(value) = &self.hit_thresholds {
            push_value(tokens, "--hit-thresholds", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "gwas-filter")]
impl GwasFilterArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("gwas-filter".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "hail-filter")]
impl CliArgv for HailFilterArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--hail-tables", &self.hail_tables);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--p-threshold", &self.p_threshold);
        if let Some(values) = &self.sample_set_id {
            let mut values = values.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set-id", value);
            }
        }
        if let Some(value) = &self.callset {
            push_value(tokens, "--callset", value);
        }
        if let Some(values) = &self.phenotype_id {
            let mut values = values.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--phenotype-id", value);
            }
        }
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        if let Some(value) = &self.where_expr {
            push_value(tokens, "--where", value);
        }
        if let Some(value) = &self.gwas_results {
            push_value(tokens, "--gwas-results", value);
        }
        if let Some(value) = &self.gwas_sample_set {
            push_value(tokens, "--gwas-sample-set", value);
        }
        push_value(tokens, "--partition-by", &self.partition_by);
        push_value(tokens, "--write-mode", &self.write_mode);
        push_value(tokens, "--mac-min", &self.mac_min);
        if let Some(value) = &self.hit_thresholds {
            push_value(tokens, "--hit-thresholds", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "hail-filter")]
impl HailFilterArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("hail-filter".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "pca")]
impl CliArgv for KingArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.rel_check && self.concordance_check {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--rel-check",
                right: "--concordance-check",
            });
        }
        if self.concordance_check && self.rel_check {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--concordance-check",
                right: "--rel-check",
            });
        }
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.sample_list {
            push_value(tokens, "--sample-list", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.variants {
            push_value(tokens, "--variants", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--make-king-table", &self.make_king_table);
        if self.make_king {
            tokens.push("--make-king".to_string());
        }
        if let Some(value) = &self.king_cutoff {
            push_value(tokens, "--king-cutoff", value);
        }
        if let Some(value) = &self.king_table_filter {
            push_value(tokens, "--king-table-filter", value);
        }
        if let Some(value) = &self.king_memory_mib {
            push_value(tokens, "--king-memory-mib", value);
        }
        if self.counts {
            tokens.push("--counts".to_string());
        }
        if self.rel_check {
            tokens.push("--rel-check".to_string());
        }
        if self.concordance_check {
            tokens.push("--concordance-check".to_string());
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "pca")]
impl KingArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "king", self)
    }
}
#[cfg(feature = "ld")]
impl CliArgv for LdArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--window-kb", &self.window_kb);
        push_value(tokens, "--window-variants", &self.window_variants);
        if let Some(value) = &self.r2 {
            push_value(tokens, "--r2", value);
        }
        if self.all_by_all {
            tokens.push("--all-by-all".to_string());
        }
        push_value_enum(tokens, "--metrics", &self.metrics);
        if let Some(value) = &self.window_dprime {
            push_value(tokens, "--window-dprime", value);
        }
        if let Some(value) = &self.window_dprime_minor {
            push_value(tokens, "--window-dprime-minor", value);
        }
        if let Some(value) = &self.window_dprime_signed {
            push_value(tokens, "--window-dprime-signed", value);
        }
        push_value_enum(tokens, "--r2-bound-skip", &self.r2_bound_skip);
        push_value_enum(tokens, "--dense-fast-path", &self.dense_fast_path);
        push_value_enum(tokens, "--ld-pack-mode", &self.ld_pack_mode);
        push_value(tokens, "--decode-width", &self.decode_width);
        push_value(tokens, "--prefetch-depth", &self.prefetch_depth);
        push_value(tokens, "--wave-blocks", &self.wave_blocks);
        self.variant_qc.append_argv_tokens(tokens)?;
        if let Some(value) = &self.include_samples {
            push_value(tokens, "--include-samples", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        {
            let mut values = self.index_variant.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--index-variant", value);
            }
        }
        if let Some(value) = &self.index_variant_list {
            push_value(tokens, "--index-variant-list", value);
        }
        if let Some(value) = &self.index_region {
            push_value(tokens, "--index-region", value);
        }
        {
            let mut values = self.variant_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--variant-set", value);
            }
        }
        if let Some(value) = &self.variant_set_list {
            push_value(tokens, "--variant-set-list", value);
        }
        if self.extended_metrics {
            tokens.push("--extended-metrics".to_string());
        }
        push_value(tokens, "--partition-shard-rows", &self.partition_shard_rows);
        if self.inter_chrom {
            tokens.push("--inter-chrom".to_string());
        }
        if let Some(value) = &self.icld_mem_budget_mib {
            push_value(tokens, "--icld-mem-budget-mib", value);
        }
        if self.report_progress {
            tokens.push("--report-progress".to_string());
        }
        push_value(tokens, "--progress-interval-secs", &self.progress_interval_secs);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "ld")]
impl LdArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "ld", self)
    }
}
#[cfg(feature = "ld")]
impl CliArgv for LdClumpArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.include_samples.is_some() && self.sample_set_config.is_some() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--include-samples",
                right: "--sample-set-config",
            });
        }
        if self.include_samples.is_some() && !self.sample_set.is_empty() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--include-samples",
                right: "--sample-set",
            });
        }
        push_value(tokens, "--genetic-data", &self.genetic_data);
        if let Some(value) = &self.gwas_results {
            push_value(tokens, "--gwas-results", value);
        }
        if let Some(value) = &self.assoc {
            push_value(tokens, "--assoc", value);
        }
        if let Some(value) = &self.parquet_results {
            push_value(tokens, "--parquet-results", value);
        }
        if let Some(value) = &self.parquet_variant_id_field {
            push_value(tokens, "--parquet-variant-id-field", value);
        }
        if let Some(value) = &self.parquet_ref_field {
            push_value(tokens, "--parquet-ref-field", value);
        }
        if let Some(value) = &self.parquet_alt_field {
            push_value(tokens, "--parquet-alt-field", value);
        }
        if let Some(value) = &self.parquet_p_field {
            push_value(tokens, "--parquet-p-field", value);
        }
        if let Some(value) = &self.parquet_chrom_field {
            push_value(tokens, "--parquet-chrom-field", value);
        }
        if let Some(value) = &self.parquet_pos_field {
            push_value(tokens, "--parquet-pos-field", value);
        }
        if let Some(value) = &self.parquet_effect_size_field {
            push_value(tokens, "--parquet-effect-size-field", value);
        }
        if let Some(value) = &self.parquet_phenotype_field {
            push_value(tokens, "--parquet-phenotype-field", value);
        }
        if let Some(value) = &self.parquet_sample_set_field {
            push_value(tokens, "--parquet-sample-set-field", value);
        }
        push_value(tokens, "--clump-id-field", &self.clump_id_field);
        push_value(tokens, "--clump-p-field", &self.clump_p_field);
        if let Some(value) = &self.clump_chrom_field {
            push_value(tokens, "--clump-chrom-field", value);
        }
        if let Some(value) = &self.clump_pos_field {
            push_value(tokens, "--clump-pos-field", value);
        }
        push_value(tokens, "--assoc-sample-set", &self.assoc_sample_set);
        push_value(tokens, "--assoc-phenotype", &self.assoc_phenotype);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--clump-p1", &self.clump_p1);
        push_value(tokens, "--clump-p2", &self.clump_p2);
        push_value(tokens, "--r2", &self.r2);
        push_value(tokens, "--clump-kb", &self.clump_kb);
        push_value_enum(tokens, "--clump-mode", &self.clump_mode);
        push_value_enum(tokens, "--r2-bound-skip", &self.r2_bound_skip);
        if let Some(value) = &self.phenotype {
            push_value(tokens, "--phenotype", value);
        }
        if let Some(value) = &self.phenotype_list {
            push_value(tokens, "--phenotype-list", value);
        }
        push_value_enum(tokens, "--output-layout", &self.output_layout);
        push_value(tokens, "--write-mode", &self.write_mode);
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if let Some(value) = &self.include_samples {
            push_value(tokens, "--include-samples", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "ld")]
impl LdClumpArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "ld-clump", self)
    }
}
#[cfg(feature = "ld")]
impl CliArgv for LdPruneArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.include_samples.is_some() && self.sample_set_config.is_some() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--include-samples",
                right: "--sample-set-config",
            });
        }
        if self.include_samples.is_some() && !self.sample_set.is_empty() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--include-samples",
                right: "--sample-set",
            });
        }
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--r2", &self.r2);
        push_value(tokens, "--window-kb", &self.window_kb);
        push_value(tokens, "--window-variants", &self.window_variants);
        push_value_enum(tokens, "--prune-mode", &self.prune_mode);
        push_value(tokens, "--prune-batch-size", &self.prune_batch_size);
        push_value(tokens, "--prune-prefetch-depth", &self.prune_prefetch_depth);
        push_value(tokens, "--prune-decode-width", &self.prune_decode_width);
        push_value(tokens, "--prune-tile-blocks", &self.prune_tile_blocks);
        push_value(tokens, "--prune-tile-halo-blocks", &self.prune_tile_halo_blocks);
        push_value(tokens, "--prune-wave-blocks", &self.prune_wave_blocks);
        if let Some(value) = &self.debug_decisions {
            push_value(tokens, "--debug-decisions", value);
        }
        push_value_enum(tokens, "--dense-fast-path", &self.dense_fast_path);
        push_value_enum(tokens, "--ld-pack-mode", &self.ld_pack_mode);
        push_value_enum(tokens, "--r2-bound-skip", &self.r2_bound_skip);
        self.variant_qc.append_argv_tokens(tokens)?;
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if let Some(value) = &self.include_samples {
            push_value(tokens, "--include-samples", value);
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        Ok(())
    }
}
#[cfg(feature = "ld")]
impl LdPruneArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "ld-prune", self)
    }
}
#[cfg(feature = "gwas")]
impl CliArgv for MetaArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--gwas-output", &self.gwas_output);
        push_value(tokens, "--output", &self.output);
        if let Some(values) = &self.cohorts {
            let mut values = values.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--cohorts", value);
            }
        }
        push_value(tokens, "--meta-method", &self.meta_method);
        push_value(tokens, "--min-cohorts", &self.min_cohorts);
        if self.require_all_cohorts {
            tokens.push("--require-all-cohorts".to_string());
        }
        push_value(tokens, "--min-cohort-mcc", &self.min_cohort_mcc);
        push_value(tokens, "--min-mcc", &self.min_mcc);
        push_value(tokens, "--min-mac", &self.min_mac);
        push_value(tokens, "--regression-types", &self.regression_types);
        if self.allow_missing_headline_columns {
            tokens.push("--allow-missing-headline-columns".to_string());
        }
        push_value(tokens, "--compaction-workers", &self.compaction_workers);
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.phenotypes {
            push_value(tokens, "--phenotypes", value);
        }
        if let Some(value) = &self.phenotype_list {
            push_value(tokens, "--phenotype-list", value);
        }
        push_value(tokens, "--working-dir", &self.working_dir);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        Ok(())
    }
}
#[cfg(feature = "gwas")]
impl MetaArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "meta", self)
    }
}
#[cfg(feature = "causal-inference")]
impl CliArgv for MrArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--gwas-results", &self.gwas_results);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.traits {
            push_value(tokens, "--traits", value);
        }
        if let Some(value) = &self.trait_list {
            push_value(tokens, "--trait-list", value);
        }
        push_value(tokens, "--methods", &self.methods);
        if let Some(value) = &self.instrument_p_threshold {
            push_value(tokens, "--instrument-p-threshold", value);
        }
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        if let Some(value) = &self.exposures {
            push_value(tokens, "--exposures", value);
        }
        if let Some(value) = &self.outcomes {
            push_value(tokens, "--outcomes", value);
        }
        if let Some(value) = &self.pair_list {
            push_value(tokens, "--pair-list", value);
        }
        if let Some(value) = &self.trait_correlation {
            push_value(tokens, "--trait-correlation", value);
        }
        if let Some(value) = &self.instrument_allowlist {
            push_value(tokens, "--instrument-allowlist", value);
        }
        if let Some(value) = &self.trait_correlation_floor {
            push_value(tokens, "--trait-correlation-floor", value);
        }
        push_value(tokens, "--decline-recording", &self.decline_recording);
        if let Some(value) = &self.output_min_p {
            push_value(tokens, "--output-min-p", value);
        }
        if let Some(value) = &self.weak_instrument_f_threshold {
            push_value(tokens, "--weak-instrument-f-threshold", value);
        }
        if let Some(value) = &self.staging_dir {
            push_value(tokens, "--staging-dir", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        Ok(())
    }
}
#[cfg(feature = "causal-inference")]
impl MrArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("mr".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "multicombo")]
impl CliArgv for MulticomboArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--input", &self.input);
        push_value(tokens, "--combos", &self.combos);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--missing-policy", &self.missing_policy);
        if self.no_allele_swap_remap {
            tokens.push("--no-allele-swap-remap".to_string());
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "multicombo")]
impl MulticomboArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("multicombo".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "otel")]
impl CliArgv for OtelTraceArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if let Some(value) = &self.iterations {
            push_value(tokens, "--iterations", value);
        }
        Ok(())
    }
}
#[cfg(feature = "otel")]
impl OtelTraceArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "otel-trace", self)
    }
}
#[cfg(feature = "pca")]
impl CliArgv for PcaArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.no_gram_free && self.gram_free {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--no-gram-free",
                right: "--gram-free",
            });
        }
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--k", &self.k);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.sample_list {
            push_value(tokens, "--sample-list", value);
        }
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.variants {
            push_value(tokens, "--variants", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--solver", &self.solver);
        push_value(tokens, "--oversampling", &self.oversampling);
        if let Some(value) = &self.power_iterations {
            push_value(tokens, "--power-iterations", value);
        }
        push_value(tokens, "--missingness", &self.missingness);
        push_value(tokens, "--score-scaling", &self.score_scaling);
        if self.loadings {
            tokens.push("--loadings".to_string());
        }
        if self.gram_free {
            tokens.push("--gram-free".to_string());
        }
        if self.no_gram_free {
            tokens.push("--no-gram-free".to_string());
        }
        push_value(tokens, "--max-gram-gb", &self.max_gram_gb);
        push_value(tokens, "--seed", &self.seed);
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "pca")]
impl PcaArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "pca", self)
    }
}
#[cfg(feature = "pheno-analysis")]
impl CliArgv for PhenoAssocArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--predictor-data", &self.predictor_data);
        push_value(tokens, "--response-data", &self.response_data);
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.covariate_data {
            push_value(tokens, "--covariate-data", value);
        }
        if let Some(value) = &self.predictors {
            push_value(tokens, "--predictors", value);
        }
        if let Some(value) = &self.predictor_list {
            push_value(tokens, "--predictor-list", value);
        }
        if let Some(value) = &self.responses {
            push_value(tokens, "--responses", value);
        }
        if let Some(value) = &self.response_list {
            push_value(tokens, "--response-list", value);
        }
        if let Some(value) = &self.covariates {
            push_value(tokens, "--covariates", value);
        }
        push_value(tokens, "--sample-id-column", &self.sample_id_column);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        push_value(tokens, "--block-size", &self.block_size);
        if let Some(value) = &self.min_samples {
            push_value(tokens, "--min-samples", value);
        }
        push_value(tokens, "--normalize-predictors", &self.normalize_predictors);
        push_value(tokens, "--normalize-responses", &self.normalize_responses);
        push_value(tokens, "--logistic-ols-fallback", &self.logistic_ols_fallback);
        if self.covariate_preflight_auto_remediate {
            tokens.push("--covariate-preflight-auto-remediate".to_string());
        }
        if self.allow_missing_covariates {
            tokens.push("--allow-missing-covariates".to_string());
        }
        if let Some(value) = &self.output_min_p {
            push_value(tokens, "--output-min-p", value);
        }
        if let Some(value) = &self.correlation_gate_adjusted_p {
            push_value(tokens, "--correlation-gate-adjusted-p", value);
        }
        if let Some(value) = &self.correlation_gate_unadjusted_p {
            push_value(tokens, "--correlation-gate-unadjusted-p", value);
        }
        if let Some(value) = &self.correlation_gate_fisher_p {
            push_value(tokens, "--correlation-gate-fisher-p", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        Ok(())
    }
}
#[cfg(feature = "pheno-analysis")]
impl PhenoAssocArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "pheno-assoc", self)
    }
}
#[cfg(feature = "pca")]
impl CliArgv for ProjectArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--loadings", &self.loadings);
        push_value(tokens, "--output", &self.output);
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.sample_list {
            push_value(tokens, "--sample-list", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        if let Some(value) = &self.reference_genetic_data {
            push_value(tokens, "--reference-genetic-data", value);
        }
        if let Some(value) = &self.reference_sample_list {
            push_value(tokens, "--reference-sample-list", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "pca")]
impl ProjectArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "pca-project", self)
    }
}
impl CliArgv for RunAnnotationArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if let Some(value) = &self.run_id {
            push_value(tokens, "--run-id", value);
        }
        if let Some(value) = &self.description {
            push_value(tokens, "--description", value);
        }
        if let Some(value) = &self.tags {
            push_value(tokens, "--tags", value);
        }
        Ok(())
    }
}
#[cfg(feature = "sample")]
impl CliArgv for SampleArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if self.count.is_some() && self.fraction.is_some() {
            return Err(ArgvRenderError::ConflictingArguments {
                left: "--count",
                right: "--fraction",
            });
        }
        push_value(tokens, "--input", &self.input);
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.count {
            push_value(tokens, "--count", value);
        }
        if let Some(value) = &self.fraction {
            push_value(tokens, "--fraction", value);
        }
        push_value(tokens, "--seed", &self.seed);
        push_value(tokens, "--rows-per-batch", &self.rows_per_batch);
        push_value(tokens, "--batches-per-file", &self.batches_per_file);
        push_value(tokens, "--genotype-compression", &self.genotype_compression);
        push_value(tokens, "--write-mode", &self.write_mode);
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "sample")]
impl SampleArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        let mut tokens = command_only_tokens(threads, log_flags, "experimental");
        tokens.push("sample".to_string());
        self.append_argv_tokens(&mut tokens)?;
        Ok(tokens)
    }
}
#[cfg(feature = "sample-qc")]
impl CliArgv for SampleQcArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        if self.all_samples {
            tokens.push("--all-samples".to_string());
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        push_value(tokens, "--batch-size", &self.batch_size);
        if let Some(value) = &self.sample_qc_memory_mib {
            push_value(tokens, "--sample-qc-memory-mib", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "sample-qc")]
impl SampleQcArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "sample-qc", self)
    }
}
impl CliArgv for SampleSetQcOverrideArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        {
            let mut values = self.min_mac_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-mac-override", value);
            }
        }
        {
            let mut values = self.max_mac_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--max-mac-override", value);
            }
        }
        {
            let mut values = self.min_maf_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-maf-override", value);
            }
        }
        {
            let mut values = self.max_maf_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--max-maf-override", value);
            }
        }
        {
            let mut values = self.max_missing_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--max-missing-override", value);
            }
        }
        {
            let mut values = self.variant_list_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--variant-list-override", value);
            }
        }
        Ok(())
    }
}
#[cfg(feature = "variant-filter")]
impl CliArgv for VariantFilterArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--input", &self.input);
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.include_samples {
            push_value(tokens, "--include-samples", value);
        }
        if let Some(value) = &self.exclude_samples {
            push_value(tokens, "--exclude-samples", value);
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        if let Some(value) = &self.region {
            push_value(tokens, "--region", value);
        }
        self.variant_qc.append_argv_tokens(tokens)?;
        if let Some(value) = &self.min_hwe {
            push_value(tokens, "--min-hwe", value);
        }
        if let Some(value) = &self.qc_samples {
            push_value(tokens, "--qc-samples", value);
        }
        push_value(tokens, "--rows-per-batch", &self.rows_per_batch);
        push_value(tokens, "--batches-per-file", &self.batches_per_file);
        push_value(tokens, "--genotype-compression", &self.genotype_compression);
        push_value(tokens, "--write-mode", &self.write_mode);
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "variant-filter")]
impl VariantFilterArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "variant-filter", self)
    }
}
#[cfg(feature = "variant-qc")]
impl CliArgv for VariantQcArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--output", &self.output);
        if self.all_samples {
            tokens.push("--all-samples".to_string());
        }
        if self.hwe {
            tokens.push("--hwe".to_string());
        }
        push_value(tokens, "--batch-size", &self.batch_size);
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        if self.missing_sample_ids {
            tokens.push("--missing-sample-ids".to_string());
        }
        if self.ref_sample_ids {
            tokens.push("--ref-sample-ids".to_string());
        }
        if self.sample_ids {
            tokens.push("--sample-ids".to_string());
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        if let Some(value) = &self.region {
            push_value(tokens, "--region", value);
        }
        if let Some(value) = &self.chromosomes {
            push_value(tokens, "--chromosomes", value);
        }
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        Ok(())
    }
}
#[cfg(feature = "variant-qc")]
impl VariantQcArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "variant-qc", self)
    }
}
impl CliArgv for VariantQcThresholdArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        if let Some(value) = &self.min_mac {
            push_value(tokens, "--min-mac", value);
        }
        if let Some(value) = &self.max_mac {
            push_value(tokens, "--max-mac", value);
        }
        if let Some(value) = &self.min_maf {
            push_value(tokens, "--min-maf", value);
        }
        if let Some(value) = &self.max_maf {
            push_value(tokens, "--max-maf", value);
        }
        if let Some(value) = &self.max_missing {
            push_value(tokens, "--max-missing", value);
        }
        Ok(())
    }
}
#[cfg(feature = "wgr")]
impl CliArgv for WgrArgs {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        push_value(tokens, "--genetic-data", &self.genetic_data);
        push_value(tokens, "--phenotype-data", &self.phenotype_data);
        push_value(tokens, "--covariate-data", &self.covariate_data);
        push_value(tokens, "--output", &self.output);
        if let Some(value) = &self.target_chromosomes {
            push_value(tokens, "--target-chromosomes", value);
        }
        if let Some(value) = &self.variants {
            push_value(tokens, "--variants", value);
        }
        if let Some(value) = &self.phenotype_list {
            push_value(tokens, "--phenotype-list", value);
        }
        if let Some(value) = &self.phenotypes {
            push_value(tokens, "--phenotypes", value);
        }
        push_value(tokens, "--block-size", &self.block_size);
        push_value(tokens, "--prefetch-depth", &self.prefetch_depth);
        if let Some(value) = &self.phenotype_batch_size {
            push_value(tokens, "--phenotype-batch-size", value);
        }
        if self.low_mem {
            tokens.push("--low-mem".to_string());
        }
        if self.enable_level0_caching {
            tokens.push("--enable-level0-caching".to_string());
        }
        if let Some(value) = &self.level0_cache_dir {
            push_value(tokens, "--level0-cache-dir", value);
        }
        if self.force_recompute_level0 {
            tokens.push("--force-recompute-level0".to_string());
        }
        if let Some(value) = &self.trait_type {
            push_value(tokens, "--trait-type", value);
        }
        if let Some(value) = &self.covariates {
            push_value(tokens, "--covariates", value);
        }
        if self.allow_missing_covariates {
            tokens.push("--allow-missing-covariates".to_string());
        }
        push_value(tokens, "--sample-set-id", &self.sample_set_id);
        if let Some(value) = &self.sample_set_config {
            push_value(tokens, "--sample-set-config", value);
        }
        {
            let mut values = self.sample_set.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--sample-set", value);
            }
        }
        self.variant_qc.append_argv_tokens(tokens)?;
        push_value(tokens, "--min-qt-samples", &self.min_qt_samples);
        if let Some(value) = &self.min_case_count {
            push_value(tokens, "--min-case-count", value);
        }
        {
            let mut values = self.min_case_count_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-case-count-override", value);
            }
        }
        if let Some(value) = &self.min_control_count {
            push_value(tokens, "--min-control-count", value);
        }
        {
            let mut values = self.min_control_count_override.clone();
            values.sort();
            for value in values {
                push_value(tokens, "--min-control-count-override", value);
            }
        }
        if let Some(value) = &self.variant_list {
            push_value(tokens, "--variant-list", value);
        }
        self.variant_qc_overrides.append_argv_tokens(tokens)?;
        push_value(tokens, "--write-mode", &self.write_mode);
        self.annotations.append_argv_tokens(tokens)?;
        if let Some(value) = &self.gram_strategy {
            push_value(tokens, "--gram-strategy", value);
        }
        if self.emit_fold_assignments {
            tokens.push("--emit-fold-assignments".to_string());
        }
        if let Some(value) = &self.load_fold_assignments {
            push_value(tokens, "--load-fold-assignments", value);
        }
        if self.resource_profile {
            tokens.push("--resource-profile".to_string());
        }
        push_value(
            tokens,
            "--resource-profile-interval",
            &self.resource_profile_interval,
        );
        if let Some(value) = &self.resource_profile_output_timeseries {
            push_value(tokens, "--resource-profile-output-timeseries", value);
        }
        push_value(tokens, "--sample-id-column", &self.sample_id_column);
        Ok(())
    }
}
#[cfg(feature = "wgr")]
impl WgrArgs {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        command_tokens(threads, log_flags, "wgr", self)
    }
}
#[cfg(
    any(
        feature = "finemap",
        feature = "multicombo",
        feature = "causal-inference",
        feature = "gwas-filter",
        feature = "hail-filter",
        feature = "burden",
        feature = "sample"
    )
)]
impl ExperimentalCommands {
    fn append_argv_tokens(
        &self,
        tokens: &mut Vec<String>,
    ) -> Result<(), ArgvRenderError> {
        match self {
            #[cfg(feature = "causal-inference")]
            ExperimentalCommands::Mr(args) => {
                tokens.push("mr".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "gwas-filter")]
            ExperimentalCommands::GwasFilter(args) => {
                tokens.push("gwas-filter".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "hail-filter")]
            ExperimentalCommands::HailFilter(args) => {
                tokens.push("hail-filter".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "finemap")]
            ExperimentalCommands::FinemapSusiex(args) => {
                tokens.push("finemap-susiex".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "multicombo")]
            ExperimentalCommands::Multicombo(args) => {
                tokens.push("multicombo".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "burden")]
            ExperimentalCommands::Burden(args) => {
                tokens.push("burden".to_string());
                args.append_argv_tokens(tokens)
            }
            #[cfg(feature = "sample")]
            ExperimentalCommands::Sample(args) => {
                tokens.push("sample".to_string());
                args.append_argv_tokens(tokens)
            }
        }
    }
}
impl Commands {
    pub fn to_argv_tokens(
        &self,
        threads: Option<usize>,
        log_flags: GlobalLogFlags<'_>,
    ) -> Result<Vec<String>, ArgvRenderError> {
        match self {
            #[cfg(feature = "gwas")]
            Commands::Gwas(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "gwas")]
            Commands::GwasConditional(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "gwas")]
            Commands::GwasConditionalLoci(args) => {
                args.to_argv_tokens(threads, log_flags)
            }
            #[cfg(feature = "gwas")]
            Commands::Meta(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "convert")]
            Commands::Convert(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "wgr")]
            Commands::Wgr(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pca")]
            Commands::Pca(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pca")]
            Commands::Project(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pca")]
            Commands::Grm(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pca")]
            Commands::GrmGather(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pca")]
            Commands::King(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "variant-qc")]
            Commands::VariantQc(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "sample-qc")]
            Commands::SampleQc(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "variant-filter")]
            Commands::VariantFilter(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "ld")]
            Commands::LdPrune(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "ld")]
            Commands::LdClump(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "ld")]
            Commands::Ld(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(feature = "pheno-analysis")]
            Commands::PhenoAssoc(args) => args.to_argv_tokens(threads, log_flags),
            #[cfg(
                any(
                    feature = "finemap",
                    feature = "multicombo",
                    feature = "causal-inference",
                    feature = "gwas-filter",
                    feature = "hail-filter",
                    feature = "burden",
                    feature = "sample"
                )
            )]
            Commands::Experimental(args) => args.to_argv_tokens(threads, log_flags),
            Commands::Citation(args) => args.to_argv_tokens(threads, log_flags),
            Commands::Help => Ok(command_only_tokens(threads, log_flags, "help")),
            #[cfg(feature = "otel")]
            Commands::OtelTrace(args) => args.to_argv_tokens(threads, log_flags),
        }
    }
}
#[cfg(test)]
pub(crate) fn generated_roundtrip_fixtures() -> Vec<Vec<String>> {
    vec![
        #[cfg(feature = "gwas")] vec!["empiroar".into(), "--threads".into(), "2".into(),
        "gwas".into(), "--genetic-data".into(), "fixture".into(), "--phenotype-data"
        .into(), "fixture".into(), "--covariate-data".into(), "fixture".into(),
        "--output".into(), "fixture".into(), "--phenotype-list".into(), "fixture".into(),
        "--phenotypes".into(), "fixture".into(), "--block-size".into(), "2".into(),
        "--prefetch-depth".into(), "2".into(), "--prefetch-read-concurrency".into(), "2"
        .into(), "--memory-budget".into(), "2".into(), "--loco-root".into(), "fixture"
        .into(), "--loco-root-override".into(), "fixture".into(),
        "--allow-missing-loco-offsets".into(), "--binary-correction".into(), "spa"
        .into(), "--firth-threshold".into(), "0.5".into(), "--spa-pthresh".into(), "0.5"
        .into(), "--fet-max-mac".into(), "2".into(), "--fet-max-emcc".into(), "0.5"
        .into(), "--common-carrier-threshold".into(), "2".into(),
        "--firth-sparse-mac-threshold".into(), "2".into(), "--min-qt-samples".into(), "2"
        .into(), "--fet-min-cell-count".into(), "2".into(), "--always-fisher-exact"
        .into(), "--covariate-preflight-auto-remediate".into(),
        "--allow-missing-covariates".into(), "--sample-set-config".into(), "fixture"
        .into(), "--sample-set".into(), "fixture".into(), "--covariates".into(),
        "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--variant-list".into(), "fixture".into(), "--target-chromosomes".into(),
        "fixture".into(), "--trait-type".into(), "quantitative".into(), "--working-dir"
        .into(), "fixture".into(), "--consistent-test-type-across-sample-sets".into(),
        "--consistent-test-type-across-sample-sets-mcc".into(), "2".into(),
        "--consistent-test-type-across-sample-sets-mac".into(), "2".into(),
        "--consistent-test-type-p-threshold".into(), "0.5".into(),
        "--consistent-test-type-trigger-mcc".into(), "2".into(), "--run-id".into(),
        "fixture".into(), "--description".into(), "fixture".into(), "--tags".into(),
        "fixture".into(), "--resource-profile".into(), "--resource-profile-interval"
        .into(), "0.5".into(), "--resource-profile-output-timeseries".into(), "fixture"
        .into(), "--sample-id-column".into(), "fixture".into(),
        "--num-compaction-workers".into(), "2".into(), "--min-mac".into(), "2".into(),
        "--max-mac".into(), "2".into(), "--min-maf".into(), "0.5".into(), "--max-maf"
        .into(), "0.5".into(), "--max-missing".into(), "0.5".into(),
        "--min-effective-mac-filter".into(), "2".into(), "--max-effective-mac-filter"
        .into(), "2".into(), "--min-case-count".into(), "2".into(),
        "--min-case-count-override".into(), "fixture".into(), "--min-control-count"
        .into(), "2".into(), "--min-control-count-override".into(), "fixture".into(),
        "--min-mac-override".into(), "fixture".into(), "--max-mac-override".into(),
        "fixture".into(), "--min-maf-override".into(), "fixture".into(),
        "--max-maf-override".into(), "fixture".into(), "--max-missing-override".into(),
        "fixture".into(), "--variant-list-override".into(), "fixture".into(),
        "--meta-output-dir".into(), "fixture".into(), "--meta-method".into(), "fixture"
        .into(), "--meta-min-cohorts".into(), "2".into(), "--meta-require-all-cohorts"
        .into(), "--meta-min-cohort-mcc".into(), "2".into(), "--meta-min-mcc".into(), "2"
        .into(), "--meta-min-mac".into(), "2".into(), "--meta-regression-types".into(),
        "ScoreTest,FisherExact".into(), "--meta-compaction-workers".into(), "2".into(),
        "--variant-covariates".into(), "fixture".into(), "--output-schema".into(),
        "fixture".into(), "--output-schema-allow-partial".into()],#[cfg(feature =
        "gwas")] vec!["empiroar".into(), "--threads".into(), "2".into(),
        "gwas-conditional".into(), "--genetic-data".into(), "fixture".into(),
        "--phenotype-data".into(), "fixture".into(), "--covariate-data".into(), "fixture"
        .into(), "--output".into(), "fixture".into(), "--phenotype-list".into(),
        "fixture".into(), "--phenotypes".into(), "fixture".into(), "--block-size".into(),
        "2".into(), "--prefetch-depth".into(), "2".into(), "--prefetch-read-concurrency"
        .into(), "2".into(), "--memory-budget".into(), "2".into(), "--loco-root".into(),
        "fixture".into(), "--loco-root-override".into(), "fixture".into(),
        "--allow-missing-loco-offsets".into(), "--binary-correction".into(), "spa"
        .into(), "--firth-threshold".into(), "0.5".into(), "--spa-pthresh".into(), "0.5"
        .into(), "--fet-max-mac".into(), "2".into(), "--fet-max-emcc".into(), "0.5"
        .into(), "--common-carrier-threshold".into(), "2".into(),
        "--firth-sparse-mac-threshold".into(), "2".into(), "--min-qt-samples".into(), "2"
        .into(), "--fet-min-cell-count".into(), "2".into(), "--always-fisher-exact"
        .into(), "--covariate-preflight-auto-remediate".into(),
        "--allow-missing-covariates".into(), "--sample-set-config".into(), "fixture"
        .into(), "--sample-set".into(), "fixture".into(), "--covariates".into(),
        "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--variant-list".into(), "fixture".into(), "--target-chromosomes".into(),
        "fixture".into(), "--trait-type".into(), "quantitative".into(), "--working-dir"
        .into(), "fixture".into(), "--consistent-test-type-across-sample-sets".into(),
        "--consistent-test-type-across-sample-sets-mcc".into(), "2".into(),
        "--consistent-test-type-across-sample-sets-mac".into(), "2".into(),
        "--consistent-test-type-p-threshold".into(), "0.5".into(),
        "--consistent-test-type-trigger-mcc".into(), "2".into(), "--run-id".into(),
        "fixture".into(), "--description".into(), "fixture".into(), "--tags".into(),
        "fixture".into(), "--resource-profile".into(), "--resource-profile-interval"
        .into(), "0.5".into(), "--resource-profile-output-timeseries".into(), "fixture"
        .into(), "--sample-id-column".into(), "fixture".into(),
        "--num-compaction-workers".into(), "2".into(), "--min-mac".into(), "2".into(),
        "--max-mac".into(), "2".into(), "--min-maf".into(), "0.5".into(), "--max-maf"
        .into(), "0.5".into(), "--max-missing".into(), "0.5".into(),
        "--min-effective-mac-filter".into(), "2".into(), "--max-effective-mac-filter"
        .into(), "2".into(), "--min-case-count".into(), "2".into(),
        "--min-case-count-override".into(), "fixture".into(), "--min-control-count"
        .into(), "2".into(), "--min-control-count-override".into(), "fixture".into(),
        "--min-mac-override".into(), "fixture".into(), "--max-mac-override".into(),
        "fixture".into(), "--min-maf-override".into(), "fixture".into(),
        "--max-maf-override".into(), "fixture".into(), "--max-missing-override".into(),
        "fixture".into(), "--variant-list-override".into(), "fixture".into(),
        "--meta-output-dir".into(), "fixture".into(), "--meta-method".into(), "fixture"
        .into(), "--meta-min-cohorts".into(), "2".into(), "--meta-require-all-cohorts"
        .into(), "--meta-min-cohort-mcc".into(), "2".into(), "--meta-min-mcc".into(), "2"
        .into(), "--meta-min-mac".into(), "2".into(), "--meta-regression-types".into(),
        "ScoreTest,FisherExact".into(), "--meta-compaction-workers".into(), "2".into(),
        "--variant-covariates".into(), "fixture".into(), "--output-schema".into(),
        "fixture".into(), "--output-schema-allow-partial".into(), "--region".into(),
        "fixture".into(), "--anchor-variant".into(), "fixture".into(), "--flank-bp"
        .into(), "2".into(), "--p-stop-threshold".into(), "0.5".into(), "--max-rounds"
        .into(), "2".into(), "--emit-per-round".into(), "--emit-per-round-parquet"
        .into(), "--label-ld".into(), "--region-label".into(), "fixture".into(),
        "--variants-of-interest".into(), "fixture".into()],#[cfg(feature = "gwas")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "gwas-conditional-loci"
        .into(), "--genetic-data".into(), "fixture".into(), "--phenotype-data".into(),
        "fixture".into(), "--covariate-data".into(), "fixture".into(), "--output".into(),
        "fixture".into(), "--phenotype-list".into(), "fixture".into(), "--phenotypes"
        .into(), "fixture".into(), "--block-size".into(), "2".into(), "--prefetch-depth"
        .into(), "2".into(), "--prefetch-read-concurrency".into(), "2".into(),
        "--memory-budget".into(), "2".into(), "--loco-root".into(), "fixture".into(),
        "--loco-root-override".into(), "fixture".into(), "--allow-missing-loco-offsets"
        .into(), "--binary-correction".into(), "spa".into(), "--firth-threshold".into(),
        "0.5".into(), "--spa-pthresh".into(), "0.5".into(), "--fet-max-mac".into(), "2"
        .into(), "--fet-max-emcc".into(), "0.5".into(), "--common-carrier-threshold"
        .into(), "2".into(), "--firth-sparse-mac-threshold".into(), "2".into(),
        "--min-qt-samples".into(), "2".into(), "--fet-min-cell-count".into(), "2".into(),
        "--always-fisher-exact".into(), "--covariate-preflight-auto-remediate".into(),
        "--allow-missing-covariates".into(), "--sample-set-config".into(), "fixture"
        .into(), "--sample-set".into(), "fixture".into(), "--covariates".into(),
        "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--variant-list".into(), "fixture".into(), "--target-chromosomes".into(),
        "fixture".into(), "--trait-type".into(), "quantitative".into(), "--working-dir"
        .into(), "fixture".into(), "--consistent-test-type-across-sample-sets".into(),
        "--consistent-test-type-across-sample-sets-mcc".into(), "2".into(),
        "--consistent-test-type-across-sample-sets-mac".into(), "2".into(),
        "--consistent-test-type-p-threshold".into(), "0.5".into(),
        "--consistent-test-type-trigger-mcc".into(), "2".into(), "--run-id".into(),
        "fixture".into(), "--description".into(), "fixture".into(), "--tags".into(),
        "fixture".into(), "--resource-profile".into(), "--resource-profile-interval"
        .into(), "0.5".into(), "--resource-profile-output-timeseries".into(), "fixture"
        .into(), "--sample-id-column".into(), "fixture".into(),
        "--num-compaction-workers".into(), "2".into(), "--min-mac".into(), "2".into(),
        "--max-mac".into(), "2".into(), "--min-maf".into(), "0.5".into(), "--max-maf"
        .into(), "0.5".into(), "--max-missing".into(), "0.5".into(),
        "--min-effective-mac-filter".into(), "2".into(), "--max-effective-mac-filter"
        .into(), "2".into(), "--min-case-count".into(), "2".into(),
        "--min-case-count-override".into(), "fixture".into(), "--min-control-count"
        .into(), "2".into(), "--min-control-count-override".into(), "fixture".into(),
        "--min-mac-override".into(), "fixture".into(), "--max-mac-override".into(),
        "fixture".into(), "--min-maf-override".into(), "fixture".into(),
        "--max-maf-override".into(), "fixture".into(), "--max-missing-override".into(),
        "fixture".into(), "--variant-list-override".into(), "fixture".into(),
        "--meta-output-dir".into(), "fixture".into(), "--meta-method".into(), "fixture"
        .into(), "--meta-min-cohorts".into(), "2".into(), "--meta-require-all-cohorts"
        .into(), "--meta-min-cohort-mcc".into(), "2".into(), "--meta-min-mcc".into(), "2"
        .into(), "--meta-min-mac".into(), "2".into(), "--meta-regression-types".into(),
        "ScoreTest,FisherExact".into(), "--meta-compaction-workers".into(), "2".into(),
        "--variant-covariates".into(), "fixture".into(), "--output-schema".into(),
        "fixture".into(), "--output-schema-allow-partial".into(), "--gwas-output".into(),
        "fixture".into(), "--locus-strategy".into(), "adaptive".into(), "--buffer-bp"
        .into(), "2".into(), "--extend-gap-bp".into(), "2".into(), "--max-locus-span-bp"
        .into(), "2".into(), "--locus-p-threshold".into(), "0.5".into(),
        "--p-stop-threshold".into(), "0.5".into(), "--max-rounds".into(), "2".into(),
        "--label-ld".into(), "--region-label".into(), "fixture".into()],#[cfg(feature =
        "gwas")] vec!["empiroar".into(), "--threads".into(), "2".into(), "meta".into(),
        "--gwas-output".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--cohorts".into(), "fixture".into(), "--meta-method".into(), "fixture".into(),
        "--min-cohorts".into(), "2".into(), "--require-all-cohorts".into(),
        "--min-cohort-mcc".into(), "2".into(), "--min-mcc".into(), "2".into(),
        "--min-mac".into(), "2".into(), "--regression-types".into(),
        "ScoreTest,FisherExact".into(), "--allow-missing-headline-columns".into(),
        "--compaction-workers".into(), "2".into(), "--target-chromosomes".into(),
        "fixture".into(), "--phenotypes".into(), "fixture".into(), "--phenotype-list"
        .into(), "fixture".into(), "--working-dir".into(), "fixture".into(),
        "--write-mode".into(), "error-if-exists".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into(), "--resource-profile".into(), "--resource-profile-interval".into(), "0.5"
        .into(), "--resource-profile-output-timeseries".into(), "fixture"
        .into()],#[cfg(feature = "convert")] vec!["empiroar".into(), "--threads".into(),
        "2".into(), "convert".into(), "--to".into(), "plink".into(), "--from".into(),
        "roar".into(), "--input".into(), "fixture".into(), "--concat-samples".into(),
        "fixture".into(), "--concat-outer".into(), "--bed-glob".into(), "fixture".into(),
        "--bed".into(), "fixture".into(), "--bim".into(), "fixture".into(), "--fam"
        .into(), "fixture".into(), "--output".into(), "fixture".into(), "--chromosomes"
        .into(), "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--rows-per-batch".into(), "2".into(), "--batches-per-file".into(), "2".into(),
        "--genotype-compression".into(), "zstd".into(), "--backup-metadata".into(),
        "--variant-list".into(), "fixture".into(), "--min-mac".into(), "2".into(),
        "--max-mac".into(), "2".into(), "--min-maf".into(), "0.5".into(), "--max-maf"
        .into(), "0.5".into(), "--max-missing".into(), "0.5".into(), "--min-hwe".into(),
        "0.5".into(), "--filter-samples".into(), "fixture".into(), "--exclude-samples"
        .into(), "fixture".into(), "--working-dir".into(), "fixture".into(),
        "--resource-profile".into(), "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture".into(),
        "--optimize-layout".into(), "false".into(), "--sample-set-config".into(),
        "fixture".into(), "--sample-set".into(), "fixture".into(), "--covariate-data"
        .into(), "fixture".into(), "--similarity-covariates".into(), "fixture".into(),
        "--sample-id-column".into(), "fixture".into(), "--ordering-strategy".into(),
        "fixture".into(), "--reference".into(), "fixture".into(),
        "--reference-unaligned-variants".into(), "keep".into(), "--bim-ref-allele"
        .into(), "unknown".into(), "--ref-from-id".into(), "--embed-variant-qc".into(),
        "--embed-variant-qc-hwe".into(), "--hard-calls".into(), "dosage".into(),
        "--hard-call-min-probability".into(), "0.5".into(),
        "--hard-call-max-dosage-distance".into(), "0.5".into(), "--vcf".into(), "fixture"
        .into(), "--vcf-glob".into(), "fixture".into(), "--vcf-multiallelic".into(),
        "first-alt-only".into(), "--vcf-symbolic-alt".into(), "skip".into(),
        "--vcf-unknown-contig".into(), "skip".into(), "--vcf-ploidy".into(),
        "haploid-as-missing".into(), "--vcf-half-call".into(), "reference".into(),
        "--vcf-index-cache".into(), "read-only".into(), "--vcf-remote-access".into(),
        "stage".into(), "--vcf-read-block-size".into(), "2".into(),
        "--vcf-reference-check".into(), "--bgen".into(), "fixture".into(), "--bgen-glob"
        .into(), "fixture".into(), "--bgen-sample".into(), "fixture".into(),
        "--bgen-symbolic-allele".into(), "skip".into(), "--bgen-index-cache".into(),
        "read-only".into(), "--bgen-remote-access".into(), "stage".into(),
        "--bgen-read-block-size".into(), "2".into(), "--bgen-bits".into(), "2".into(),
        "--bgen-compression".into(), "zstd".into(), "--pgen".into(), "fixture".into(),
        "--pgen-glob".into(), "fixture".into(), "--pgen-pvar".into(), "fixture".into(),
        "--pgen-psam".into(), "fixture".into(), "--pgen-remote-access".into(), "stage"
        .into(), "--pgen-read-block-size".into(), "2".into(), "--trees".into(), "fixture"
        .into(), "--trees-chroms".into(), "fixture".into(), "--trees-allele-labelling"
        .into(), "fixture".into(), "--trees-alt-major-fraction".into(), "0.5".into(),
        "--trees-alt-major-seed".into(), "2".into(), "--trees-memory-ceiling-bytes"
        .into(), "2".into(), "--trees-reference-report".into(), "fixture".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into()],#[cfg(feature = "wgr")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "wgr".into(), "--genetic-data".into(),
        "fixture".into(), "--phenotype-data".into(), "fixture".into(), "--covariate-data"
        .into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--target-chromosomes".into(), "fixture".into(), "--variants".into(), "fixture"
        .into(), "--phenotype-list".into(), "fixture".into(), "--phenotypes".into(),
        "fixture".into(), "--block-size".into(), "2".into(), "--prefetch-depth".into(),
        "2".into(), "--phenotype-batch-size".into(), "2".into(), "--low-mem".into(),
        "--enable-level0-caching".into(), "--level0-cache-dir".into(), "fixture".into(),
        "--force-recompute-level0".into(), "--trait-type".into(), "quantitative".into(),
        "--covariates".into(), "fixture".into(), "--allow-missing-covariates".into(),
        "--sample-set-id".into(), "fixture".into(), "--sample-set-config".into(),
        "fixture".into(), "--sample-set".into(), "fixture".into(), "--min-mac".into(),
        "2".into(), "--max-mac".into(), "2".into(), "--min-maf".into(), "0.5".into(),
        "--max-maf".into(), "0.5".into(), "--max-missing".into(), "0.5".into(),
        "--min-qt-samples".into(), "2".into(), "--min-case-count".into(), "2".into(),
        "--min-case-count-override".into(), "fixture".into(), "--min-control-count"
        .into(), "2".into(), "--min-control-count-override".into(), "fixture".into(),
        "--variant-list".into(), "fixture".into(), "--min-mac-override".into(), "fixture"
        .into(), "--max-mac-override".into(), "fixture".into(), "--min-maf-override"
        .into(), "fixture".into(), "--max-maf-override".into(), "fixture".into(),
        "--max-missing-override".into(), "fixture".into(), "--variant-list-override"
        .into(), "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into(), "--gram-strategy".into(), "shared-corrected"
        .into(), "--emit-fold-assignments".into(), "--load-fold-assignments".into(),
        "fixture".into(), "--resource-profile".into(), "--resource-profile-interval"
        .into(), "0.5".into(), "--resource-profile-output-timeseries".into(), "fixture"
        .into(), "--sample-id-column".into(), "fixture".into()],#[cfg(feature = "pca")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "pca".into(),
        "--genetic-data".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--k".into(), "2".into(), "--sample-set-id".into(), "fixture".into(),
        "--sample-list".into(), "fixture".into(), "--target-chromosomes".into(),
        "fixture".into(), "--variants".into(), "fixture".into(), "--block-size".into(),
        "2".into(), "--solver".into(), "randomized".into(), "--oversampling".into(), "2"
        .into(), "--power-iterations".into(), "2".into(), "--missingness".into(),
        "per-pair".into(), "--score-scaling".into(), "raw".into(), "--loadings".into(),
        "--no-gram-free".into(), "--max-gram-gb".into(), "0.5".into(), "--seed".into(),
        "2".into(), "--write-mode".into(), "error-if-exists".into(), "--run-id".into(),
        "fixture".into(), "--description".into(), "fixture".into(), "--tags".into(),
        "fixture".into()],#[cfg(feature = "pca")] vec!["empiroar".into(), "--threads"
        .into(), "2".into(), "pca-project".into(), "--genetic-data".into(), "fixture"
        .into(), "--loadings".into(), "fixture".into(), "--output".into(), "fixture"
        .into(), "--sample-set-id".into(), "fixture".into(), "--sample-list".into(),
        "fixture".into(), "--block-size".into(), "2".into(), "--reference-genetic-data"
        .into(), "fixture".into(), "--reference-sample-list".into(), "fixture".into(),
        "--write-mode".into(), "error-if-exists".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into()],#[cfg(feature = "pca")] vec!["empiroar".into(), "--threads".into(), "2"
        .into(), "grm".into(), "--genetic-data".into(), "fixture".into(), "--output"
        .into(), "fixture".into(), "--sample-set-id".into(), "fixture".into(),
        "--sample-list".into(), "fixture".into(), "--target-chromosomes".into(),
        "fixture".into(), "--variants".into(), "fixture".into(), "--block-size".into(),
        "2".into(), "--compute-mode".into(), "dense".into(), "--relatedness-cutoff"
        .into(), "0.5".into(), "--no-cutoff".into(), "--min-maf".into(), "0.5".into(),
        "--max-missing".into(), "0.5".into(), "--screen-markers".into(), "2".into(),
        "--screen-seed".into(), "2".into(), "--band-size".into(), "2".into(),
        "--grm-band-rows".into(), "2".into(), "--grm-part".into(), "fixture".into(),
        "--diagonal-one".into(), "--output-formats".into(), "gcta-sp,saige-mtx".into(),
        "--write-mode".into(), "error-if-exists".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into()],#[cfg(feature = "pca")] vec!["empiroar".into(), "--threads".into(), "2"
        .into(), "grm-gather".into(), "--grm-input".into(), "fixture".into(),
        "--genetic-data".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--sample-set-id".into(), "fixture".into(), "--output-formats".into(),
        "gcta-sp,saige-mtx".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into()],#[cfg(feature = "pca")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "king".into(), "--genetic-data".into(),
        "fixture".into(), "--output".into(), "fixture".into(), "--sample-set-id".into(),
        "fixture".into(), "--sample-list".into(), "fixture".into(),
        "--target-chromosomes".into(), "fixture".into(), "--variants".into(), "fixture"
        .into(), "--block-size".into(), "2".into(), "--make-king-table".into(), "false"
        .into(), "--make-king".into(), "--king-cutoff".into(), "0.5".into(),
        "--king-table-filter".into(), "0.5".into(), "--king-memory-mib".into(), "2"
        .into(), "--counts".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into()],#[cfg(feature = "variant-qc")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "variant-qc".into(), "--genetic-data"
        .into(), "fixture".into(), "--output".into(), "fixture".into(), "--all-samples"
        .into(), "--hwe".into(), "--batch-size".into(), "2".into(), "--sample-set-config"
        .into(), "fixture".into(), "--sample-set".into(), "fixture".into(),
        "--missing-sample-ids".into(), "--ref-sample-ids".into(), "--sample-ids".into(),
        "--variant-list".into(), "fixture".into(), "--region".into(), "fixture".into(),
        "--chromosomes".into(), "fixture".into(), "--write-mode".into(),
        "error-if-exists".into(), "--run-id".into(), "fixture".into(), "--description"
        .into(), "fixture".into(), "--tags".into(), "fixture".into()],#[cfg(feature =
        "sample-qc")] vec!["empiroar".into(), "--threads".into(), "2".into(), "sample-qc"
        .into(), "--genetic-data".into(), "fixture".into(), "--output".into(), "fixture"
        .into(), "--all-samples".into(), "--sample-set".into(), "fixture".into(),
        "--variant-list".into(), "fixture".into(), "--chromosomes".into(), "fixture"
        .into(), "--batch-size".into(), "2".into(), "--sample-qc-memory-mib".into(), "2"
        .into(), "--write-mode".into(), "error-if-exists".into(), "--run-id".into(),
        "fixture".into(), "--description".into(), "fixture".into(), "--tags".into(),
        "fixture".into()],#[cfg(feature = "variant-filter")] vec!["empiroar".into(),
        "--threads".into(), "2".into(), "variant-filter".into(), "--input".into(),
        "fixture".into(), "--output".into(), "fixture".into(), "--include-samples"
        .into(), "fixture".into(), "--exclude-samples".into(), "fixture".into(),
        "--variant-list".into(), "fixture".into(), "--region".into(), "fixture".into(),
        "--min-mac".into(), "2".into(), "--max-mac".into(), "2".into(), "--min-maf"
        .into(), "0.5".into(), "--max-maf".into(), "0.5".into(), "--max-missing".into(),
        "0.5".into(), "--min-hwe".into(), "0.5".into(), "--qc-samples".into(), "fixture"
        .into(), "--rows-per-batch".into(), "2".into(), "--batches-per-file".into(), "2"
        .into(), "--genotype-compression".into(), "zstd".into(), "--write-mode".into(),
        "error-if-exists".into(), "--resource-profile".into(),
        "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture".into(), "--run-id"
        .into(), "fixture".into(), "--description".into(), "fixture".into(), "--tags"
        .into(), "fixture".into()],#[cfg(feature = "ld")] vec!["empiroar".into(),
        "--threads".into(), "2".into(), "ld-prune".into(), "--genetic-data".into(),
        "fixture".into(), "--output".into(), "fixture".into(), "--r2".into(), "0.5"
        .into(), "--window-kb".into(), "2".into(), "--window-variants".into(), "2"
        .into(), "--prune-mode".into(), "parallel".into(), "--prune-batch-size".into(),
        "2".into(), "--prune-prefetch-depth".into(), "2".into(), "--prune-decode-width"
        .into(), "2".into(), "--prune-tile-blocks".into(), "2".into(),
        "--prune-tile-halo-blocks".into(), "2".into(), "--prune-wave-blocks".into(), "2"
        .into(), "--debug-decisions".into(), "fixture".into(), "--dense-fast-path"
        .into(), "auto".into(), "--ld-pack-mode".into(), "all".into(), "--r2-bound-skip"
        .into(), "fast".into(), "--min-mac".into(), "2".into(), "--max-mac".into(), "2"
        .into(), "--min-maf".into(), "0.5".into(), "--max-maf".into(), "0.5".into(),
        "--max-missing".into(), "0.5".into(), "--include-samples".into(), "fixture"
        .into(), "--variant-list".into(), "fixture".into(), "--target-chromosomes"
        .into(), "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into(), "--resource-profile".into(),
        "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture".into()],#[cfg(feature =
        "ld")] vec!["empiroar".into(), "--threads".into(), "2".into(), "ld-clump".into(),
        "--genetic-data".into(), "fixture".into(), "--gwas-results".into(), "fixture"
        .into(), "--assoc".into(), "fixture".into(), "--parquet-results".into(),
        "fixture".into(), "--parquet-variant-id-field".into(), "fixture".into(),
        "--parquet-ref-field".into(), "fixture".into(), "--parquet-alt-field".into(),
        "fixture".into(), "--parquet-p-field".into(), "fixture".into(),
        "--parquet-chrom-field".into(), "fixture".into(), "--parquet-pos-field".into(),
        "fixture".into(), "--parquet-effect-size-field".into(), "fixture".into(),
        "--parquet-phenotype-field".into(), "fixture".into(),
        "--parquet-sample-set-field".into(), "fixture".into(), "--clump-id-field".into(),
        "fixture".into(), "--clump-p-field".into(), "fixture".into(),
        "--clump-chrom-field".into(), "fixture".into(), "--clump-pos-field".into(),
        "fixture".into(), "--assoc-sample-set".into(), "fixture".into(),
        "--assoc-phenotype".into(), "fixture".into(), "--output".into(), "fixture"
        .into(), "--clump-p1".into(), "0.5".into(), "--clump-p2".into(), "0.5".into(),
        "--r2".into(), "0.5".into(), "--clump-kb".into(), "2".into(), "--clump-mode"
        .into(), "parallel".into(), "--r2-bound-skip".into(), "fast".into(),
        "--phenotype".into(), "fixture".into(), "--phenotype-list".into(), "fixture"
        .into(), "--output-layout".into(), "flat".into(), "--write-mode".into(),
        "error-if-exists".into(), "--include-samples".into(), "fixture".into(),
        "--target-chromosomes".into(), "fixture".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into()],#[cfg(feature = "ld")] vec!["empiroar".into(), "--threads".into(), "2"
        .into(), "ld".into(), "--genetic-data".into(), "fixture".into(), "--output"
        .into(), "fixture".into(), "--window-kb".into(), "2".into(), "--window-variants"
        .into(), "2".into(), "--r2".into(), "0.5".into(), "--all-by-all".into(),
        "--metrics".into(), "r2,dprime".into(), "--window-dprime".into(), "0.5".into(),
        "--window-dprime-minor".into(), "0.5".into(), "--window-dprime-signed".into(),
        "0.5".into(), "--r2-bound-skip".into(), "fast".into(), "--dense-fast-path"
        .into(), "auto".into(), "--ld-pack-mode".into(), "all".into(), "--decode-width"
        .into(), "2".into(), "--prefetch-depth".into(), "2".into(), "--wave-blocks"
        .into(), "2".into(), "--min-mac".into(), "2".into(), "--max-mac".into(), "2"
        .into(), "--min-maf".into(), "0.5".into(), "--max-maf".into(), "0.5".into(),
        "--max-missing".into(), "0.5".into(), "--include-samples".into(), "fixture"
        .into(), "--target-chromosomes".into(), "fixture".into(), "--index-variant"
        .into(), "fixture".into(), "--index-variant-list".into(), "fixture".into(),
        "--index-region".into(), "fixture".into(), "--variant-set".into(), "fixture"
        .into(), "--variant-set-list".into(), "fixture".into(), "--extended-metrics"
        .into(), "--partition-shard-rows".into(), "2".into(), "--inter-chrom".into(),
        "--icld-mem-budget-mib".into(), "2".into(), "--report-progress".into(),
        "--progress-interval-secs".into(), "2".into(), "--write-mode".into(),
        "error-if-exists".into(), "--run-id".into(), "fixture".into(), "--description"
        .into(), "fixture".into(), "--tags".into(), "fixture".into()],#[cfg(feature =
        "pheno-analysis")] vec!["empiroar".into(), "--threads".into(), "2".into(),
        "pheno-assoc".into(), "--predictor-data".into(), "fixture".into(),
        "--response-data".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--covariate-data".into(), "fixture".into(), "--predictors".into(), "fixture"
        .into(), "--predictor-list".into(), "fixture".into(), "--responses".into(),
        "fixture".into(), "--response-list".into(), "fixture".into(), "--covariates"
        .into(), "fixture".into(), "--sample-id-column".into(), "fixture".into(),
        "--sample-set-id".into(), "fixture".into(), "--block-size".into(), "2".into(),
        "--min-samples".into(), "2".into(), "--normalize-predictors".into(), "false"
        .into(), "--normalize-responses".into(), "false".into(),
        "--logistic-ols-fallback".into(), "false".into(),
        "--covariate-preflight-auto-remediate".into(), "--allow-missing-covariates"
        .into(), "--output-min-p".into(), "0.5".into(), "--correlation-gate-adjusted-p"
        .into(), "0.5".into(), "--correlation-gate-unadjusted-p".into(), "0.5".into(),
        "--correlation-gate-fisher-p".into(), "0.5".into(), "--write-mode".into(),
        "error-if-exists".into(), "--run-id".into(), "fixture".into(), "--description"
        .into(), "fixture".into(), "--tags".into(), "fixture".into(),
        "--resource-profile".into(), "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture"
        .into()],#[cfg(any(feature = "finemap", feature = "multicombo", feature =
        "causal-inference", feature = "gwas-filter", feature = "hail-filter", feature =
        "burden", feature = "sample"))] #[cfg(feature = "causal-inference")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "experimental".into(),
        "mr".into(), "--gwas-results".into(), "fixture".into(), "--output".into(),
        "fixture".into(), "--sample-set-id".into(), "fixture".into(), "--traits".into(),
        "fixture".into(), "--trait-list".into(), "fixture".into(), "--methods".into(),
        "fixture".into(), "--instrument-p-threshold".into(), "0.5".into(),
        "--chromosomes".into(), "fixture".into(), "--exposures".into(), "fixture".into(),
        "--outcomes".into(), "fixture".into(), "--pair-list".into(), "fixture".into(),
        "--trait-correlation".into(), "fixture".into(), "--instrument-allowlist".into(),
        "fixture".into(), "--trait-correlation-floor".into(), "0.5".into(),
        "--decline-recording".into(), "per-pair".into(), "--output-min-p".into(), "0.5"
        .into(), "--weak-instrument-f-threshold".into(), "0.5".into(), "--staging-dir"
        .into(), "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into(), "--resource-profile".into(),
        "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture"
        .into()],#[cfg(any(feature = "finemap", feature = "multicombo", feature =
        "causal-inference", feature = "gwas-filter", feature = "hail-filter", feature =
        "burden", feature = "sample"))] #[cfg(feature = "gwas-filter")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "experimental".into(), "gwas-filter"
        .into(), "--gwas-results".into(), "fixture".into(), "--output".into(), "fixture"
        .into(), "--p-threshold".into(), "0.5".into(), "--phenotypes".into(), "fixture"
        .into(), "--phenotype-list".into(), "fixture".into(), "--sample-set-id".into(),
        "fixture".into(), "--chromosomes".into(), "fixture".into(), "--where".into(),
        "fixture".into(), "--partition-by".into(), "fixture".into(), "--write-mode"
        .into(), "error-if-exists".into(), "--mac-min".into(), "2".into(), "--mcc-min"
        .into(), "2".into(), "--hit-thresholds".into(), "fixture".into(), "--run-id"
        .into(), "fixture".into(), "--description".into(), "fixture".into(), "--tags"
        .into(), "fixture".into()],#[cfg(any(feature = "finemap", feature = "multicombo",
        feature = "causal-inference", feature = "gwas-filter", feature = "hail-filter",
        feature = "burden", feature = "sample"))] #[cfg(feature = "hail-filter")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "experimental".into(),
        "hail-filter".into(), "--hail-tables".into(), "fixture".into(), "--output"
        .into(), "fixture".into(), "--p-threshold".into(), "0.5".into(),
        "--sample-set-id".into(), "fixture".into(), "--callset".into(), "fixture".into(),
        "--phenotype-id".into(), "fixture".into(), "--chromosomes".into(), "fixture"
        .into(), "--where".into(), "fixture".into(), "--gwas-results".into(), "fixture"
        .into(), "--gwas-sample-set".into(), "fixture".into(), "--partition-by".into(),
        "fixture".into(), "--write-mode".into(), "error-if-exists".into(), "--mac-min"
        .into(), "2".into(), "--hit-thresholds".into(), "fixture".into(), "--run-id"
        .into(), "fixture".into(), "--description".into(), "fixture".into(), "--tags"
        .into(), "fixture".into()],#[cfg(any(feature = "finemap", feature = "multicombo",
        feature = "causal-inference", feature = "gwas-filter", feature = "hail-filter",
        feature = "burden", feature = "sample"))] #[cfg(feature = "finemap")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "experimental".into(),
        "finemap-susiex".into(), "--gwas-output".into(), "fixture".into(), "--phenotype"
        .into(), "fixture".into(), "--genetic-data".into(), "fixture".into(),
        "--sample-set-config".into(), "fixture".into(), "--sample-set".into(), "fixture"
        .into(), "--region".into(), "fixture".into(), "--region-file".into(), "fixture"
        .into(), "--output".into(), "fixture".into(), "--n-sig".into(), "2".into(),
        "--level".into(), "0.5".into(), "--min-purity".into(), "0.5".into(),
        "--pval-thresh".into(), "0.5".into(), "--max-iter".into(), "2".into(), "--tol"
        .into(), "0.5".into(), "--mult-step".into(), "--maf".into(), "0.5".into(),
        "--zscore-source".into(), "signed-p".into(), "--sample-size".into(), "effective"
        .into(), "--low-case-emac".into(), "0.5".into(), "--max-region-variants".into(),
        "2".into(), "--region-concurrency".into(), "2".into(), "--export-susiex-inputs"
        .into(), "fixture".into(), "--write-mode".into(), "error-if-exists".into(),
        "--run-id".into(), "fixture".into(), "--description".into(), "fixture".into(),
        "--tags".into(), "fixture".into()],#[cfg(any(feature = "finemap", feature =
        "multicombo", feature = "causal-inference", feature = "gwas-filter", feature =
        "hail-filter", feature = "burden", feature = "sample"))] #[cfg(feature =
        "multicombo")] vec!["empiroar".into(), "--threads".into(), "2".into(),
        "experimental".into(), "multicombo".into(), "--input".into(), "fixture".into(),
        "--combos".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--missing-policy".into(), "default-if-any-missing".into(),
        "--no-allele-swap-remap".into(), "--block-size".into(), "2".into(),
        "--write-mode".into(), "error-if-exists".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into()],#[cfg(any(feature = "finemap", feature = "multicombo", feature =
        "causal-inference", feature = "gwas-filter", feature = "hail-filter", feature =
        "burden", feature = "sample"))] #[cfg(feature = "burden")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "experimental".into(), "burden".into(),
        "--input".into(), "fixture".into(), "--burdens".into(), "fixture".into(),
        "--output".into(), "fixture".into(), "--block-size".into(), "2".into(),
        "--write-mode".into(), "error-if-exists".into(), "--run-id".into(), "fixture"
        .into(), "--description".into(), "fixture".into(), "--tags".into(), "fixture"
        .into()],#[cfg(any(feature = "finemap", feature = "multicombo", feature =
        "causal-inference", feature = "gwas-filter", feature = "hail-filter", feature =
        "burden", feature = "sample"))] #[cfg(feature = "sample")] vec!["empiroar"
        .into(), "--threads".into(), "2".into(), "experimental".into(), "sample".into(),
        "--input".into(), "fixture".into(), "--output".into(), "fixture".into(),
        "--count".into(), "2".into(), "--seed".into(), "2".into(), "--rows-per-batch"
        .into(), "2".into(), "--batches-per-file".into(), "2".into(),
        "--genotype-compression".into(), "zstd".into(), "--write-mode".into(),
        "error-if-exists".into(), "--resource-profile".into(),
        "--resource-profile-interval".into(), "0.5".into(),
        "--resource-profile-output-timeseries".into(), "fixture".into(), "--run-id"
        .into(), "fixture".into(), "--description".into(), "fixture".into(), "--tags"
        .into(), "fixture".into()], vec!["empiroar".into(), "--threads".into(), "2"
        .into(), "citation".into(), "--bibtex".into()],#[cfg(feature = "otel")]
        vec!["empiroar".into(), "--threads".into(), "2".into(), "otel-trace".into(),
        "--iterations".into(), "2".into()],
    ]
}
#[cfg(test)]
pub(crate) fn generated_supported_commands() -> Vec<&'static str> {
    let mut commands = Vec::new();
    #[cfg(feature = "gwas")] commands.push("gwas");
    #[cfg(feature = "gwas")] commands.push("gwas-conditional");
    #[cfg(feature = "gwas")] commands.push("gwas-conditional-loci");
    #[cfg(feature = "gwas")] commands.push("meta");
    #[cfg(feature = "convert")] commands.push("convert");
    #[cfg(feature = "wgr")] commands.push("wgr");
    #[cfg(feature = "pca")] commands.push("pca");
    #[cfg(feature = "pca")] commands.push("pca-project");
    #[cfg(feature = "pca")] commands.push("grm");
    #[cfg(feature = "pca")] commands.push("grm-gather");
    #[cfg(feature = "pca")] commands.push("king");
    #[cfg(feature = "variant-qc")] commands.push("variant-qc");
    #[cfg(feature = "sample-qc")] commands.push("sample-qc");
    #[cfg(feature = "variant-filter")] commands.push("variant-filter");
    #[cfg(feature = "ld")] commands.push("ld-prune");
    #[cfg(feature = "ld")] commands.push("ld-clump");
    #[cfg(feature = "ld")] commands.push("ld");
    #[cfg(feature = "pheno-analysis")] commands.push("pheno-assoc");
    #[cfg(
        any(
            feature = "finemap",
            feature = "multicombo",
            feature = "causal-inference",
            feature = "gwas-filter",
            feature = "hail-filter",
            feature = "burden",
            feature = "sample"
        )
    )] commands.push("experimental");
    commands.push("citation");
    commands.push("help");
    #[cfg(feature = "otel")] commands.push("otel-trace");
    commands
}
#[cfg(test)]
pub(crate) const GENERATED_ARGV_MANIFEST: &[RendererArgManifest] = &[
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "phenotype_data",
        long: "phenotype-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "prefetch_depth",
        long: "prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "prefetch_read_concurrency",
        long: "prefetch-read-concurrency",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "phenotype_batch_size",
        long: "phenotype-batch-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "memory_budget",
        long: "memory-budget",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "loco_root",
        long: "loco-root",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "loco_root_override",
        long: "loco-root-override",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "allow_missing_loco_offsets",
        long: "allow-missing-loco-offsets",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "binary_correction",
        long: "binary-correction",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "firth_threshold",
        long: "firth-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "spa_pthresh",
        long: "spa-pthresh",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "fet_max_mac",
        long: "fet-max-mac",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "fet_max_emcc",
        long: "fet-max-emcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "common_carrier_threshold",
        long: "common-carrier-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "firth_sparse_mac_threshold",
        long: "firth-sparse-mac-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_qt_samples",
        long: "min-qt-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "fet_min_cell_count",
        long: "fet-min-cell-count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "always_fisher_exact",
        long: "always-fisher-exact",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "covariate_preflight_auto_remediate",
        long: "covariate-preflight-auto-remediate",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "allow_missing_covariates",
        long: "allow-missing-covariates",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "covariates",
        long: "covariates",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "trait_type",
        long: "trait-type",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "working_dir",
        long: "working-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "consistent_test_type_across_sample_sets",
        long: "consistent-test-type-across-sample-sets",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "consistent_test_type_mcc",
        long: "consistent-test-type-across-sample-sets-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "consistent_test_type_mac",
        long: "consistent-test-type-across-sample-sets-mac",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "consistent_test_type_p_threshold",
        long: "consistent-test-type-p-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "consistent_test_type_trigger_mcc",
        long: "consistent-test-type-trigger-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "num_compaction_workers",
        long: "num-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_effective_mac_filter",
        long: "min-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_effective_mac_filter",
        long: "max-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_case_count",
        long: "min-case-count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_case_count_override",
        long: "min-case-count-override",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_control_count",
        long: "min-control-count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_control_count_override",
        long: "min-control-count-override",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_mac_override",
        long: "min-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_mac_override",
        long: "max-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "min_maf_override",
        long: "min-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_maf_override",
        long: "max-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "max_missing_override",
        long: "max-missing-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "variant_list_override",
        long: "variant-list-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_output_dir",
        long: "meta-output-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_method",
        long: "meta-method",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_min_cohorts",
        long: "meta-min-cohorts",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_require_all_cohorts",
        long: "meta-require-all-cohorts",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_min_cohort_mcc",
        long: "meta-min-cohort-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_min_mcc",
        long: "meta-min-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_min_mac",
        long: "meta-min-mac",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_regression_types",
        long: "meta-regression-types",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "meta_compaction_workers",
        long: "meta-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "variant_covariates",
        long: "variant-covariates",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "output_schema",
        long: "output-schema",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasArgs",
        id: "output_schema_allow_partial",
        long: "output-schema-allow-partial",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "phenotype_data",
        long: "phenotype-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "prefetch_depth",
        long: "prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "prefetch_read_concurrency",
        long: "prefetch-read-concurrency",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "phenotype_batch_size",
        long: "phenotype-batch-size",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "memory_budget",
        long: "memory-budget",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "loco_root",
        long: "loco-root",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "loco_root_override",
        long: "loco-root-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "allow_missing_loco_offsets",
        long: "allow-missing-loco-offsets",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "binary_correction",
        long: "binary-correction",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "firth_threshold",
        long: "firth-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "spa_pthresh",
        long: "spa-pthresh",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "fet_max_mac",
        long: "fet-max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "fet_max_emcc",
        long: "fet-max-emcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "common_carrier_threshold",
        long: "common-carrier-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "firth_sparse_mac_threshold",
        long: "firth-sparse-mac-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_qt_samples",
        long: "min-qt-samples",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "fet_min_cell_count",
        long: "fet-min-cell-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "always_fisher_exact",
        long: "always-fisher-exact",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "covariate_preflight_auto_remediate",
        long: "covariate-preflight-auto-remediate",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "allow_missing_covariates",
        long: "allow-missing-covariates",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "covariates",
        long: "covariates",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "trait_type",
        long: "trait-type",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "working_dir",
        long: "working-dir",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "consistent_test_type_across_sample_sets",
        long: "consistent-test-type-across-sample-sets",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "consistent_test_type_mcc",
        long: "consistent-test-type-across-sample-sets-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "consistent_test_type_mac",
        long: "consistent-test-type-across-sample-sets-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "consistent_test_type_p_threshold",
        long: "consistent-test-type-p-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "consistent_test_type_trigger_mcc",
        long: "consistent-test-type-trigger-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "num_compaction_workers",
        long: "num-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_effective_mac_filter",
        long: "min-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_effective_mac_filter",
        long: "max-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_case_count",
        long: "min-case-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_case_count_override",
        long: "min-case-count-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_control_count",
        long: "min-control-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_control_count_override",
        long: "min-control-count-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_mac_override",
        long: "min-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_mac_override",
        long: "max-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "min_maf_override",
        long: "min-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_maf_override",
        long: "max-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_missing_override",
        long: "max-missing-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "variant_list_override",
        long: "variant-list-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_output_dir",
        long: "meta-output-dir",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_method",
        long: "meta-method",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_min_cohorts",
        long: "meta-min-cohorts",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_require_all_cohorts",
        long: "meta-require-all-cohorts",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_min_cohort_mcc",
        long: "meta-min-cohort-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_min_mcc",
        long: "meta-min-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_min_mac",
        long: "meta-min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_regression_types",
        long: "meta-regression-types",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "meta_compaction_workers",
        long: "meta-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "variant_covariates",
        long: "variant-covariates",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "output_schema",
        long: "output-schema",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "output_schema_allow_partial",
        long: "output-schema-allow-partial",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "region",
        long: "region",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "anchor_variant",
        long: "anchor-variant",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "flank_bp",
        long: "flank-bp",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "p_stop_threshold",
        long: "p-stop-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "max_rounds",
        long: "max-rounds",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "emit_per_round",
        long: "emit-per-round",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "emit_per_round_parquet",
        long: "emit-per-round-parquet",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "label_ld",
        long: "label-ld",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "region_label",
        long: "region-label",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalArgs",
        id: "variants_of_interest",
        long: "variants-of-interest",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "phenotype_data",
        long: "phenotype-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "prefetch_depth",
        long: "prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "prefetch_read_concurrency",
        long: "prefetch-read-concurrency",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "phenotype_batch_size",
        long: "phenotype-batch-size",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "memory_budget",
        long: "memory-budget",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "loco_root",
        long: "loco-root",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "loco_root_override",
        long: "loco-root-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "allow_missing_loco_offsets",
        long: "allow-missing-loco-offsets",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "binary_correction",
        long: "binary-correction",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "firth_threshold",
        long: "firth-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "spa_pthresh",
        long: "spa-pthresh",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "fet_max_mac",
        long: "fet-max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "fet_max_emcc",
        long: "fet-max-emcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "common_carrier_threshold",
        long: "common-carrier-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "firth_sparse_mac_threshold",
        long: "firth-sparse-mac-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_qt_samples",
        long: "min-qt-samples",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "fet_min_cell_count",
        long: "fet-min-cell-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "always_fisher_exact",
        long: "always-fisher-exact",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "covariate_preflight_auto_remediate",
        long: "covariate-preflight-auto-remediate",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "allow_missing_covariates",
        long: "allow-missing-covariates",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "covariates",
        long: "covariates",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "trait_type",
        long: "trait-type",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "working_dir",
        long: "working-dir",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "consistent_test_type_across_sample_sets",
        long: "consistent-test-type-across-sample-sets",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "consistent_test_type_mcc",
        long: "consistent-test-type-across-sample-sets-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "consistent_test_type_mac",
        long: "consistent-test-type-across-sample-sets-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "consistent_test_type_p_threshold",
        long: "consistent-test-type-p-threshold",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "consistent_test_type_trigger_mcc",
        long: "consistent-test-type-trigger-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "num_compaction_workers",
        long: "num-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_effective_mac_filter",
        long: "min-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_effective_mac_filter",
        long: "max-effective-mac-filter",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_case_count",
        long: "min-case-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_case_count_override",
        long: "min-case-count-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_control_count",
        long: "min-control-count",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_control_count_override",
        long: "min-control-count-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_mac_override",
        long: "min-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_mac_override",
        long: "max-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "min_maf_override",
        long: "min-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_maf_override",
        long: "max-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_missing_override",
        long: "max-missing-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "variant_list_override",
        long: "variant-list-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_output_dir",
        long: "meta-output-dir",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_method",
        long: "meta-method",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_min_cohorts",
        long: "meta-min-cohorts",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_require_all_cohorts",
        long: "meta-require-all-cohorts",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_min_cohort_mcc",
        long: "meta-min-cohort-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_min_mcc",
        long: "meta-min-mcc",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_min_mac",
        long: "meta-min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_regression_types",
        long: "meta-regression-types",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "meta_compaction_workers",
        long: "meta-compaction-workers",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "variant_covariates",
        long: "variant-covariates",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "output_schema",
        long: "output-schema",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "output_schema_allow_partial",
        long: "output-schema-allow-partial",
        action: "SetTrue",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "gwas_output",
        long: "gwas-output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "locus_strategy",
        long: "locus-strategy",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "buffer_bp",
        long: "buffer-bp",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "extend_gap_bp",
        long: "extend-gap-bp",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_locus_span_bp",
        long: "max-locus-span-bp",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "locus_p_threshold",
        long: "locus-p-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "p_stop_threshold",
        long: "p-stop-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "max_rounds",
        long: "max-rounds",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "label_ld",
        long: "label-ld",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "GwasConditionalLociArgs",
        id: "region_label",
        long: "region-label",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "gwas_output",
        long: "gwas-output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "cohorts",
        long: "cohorts",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "meta_method",
        long: "meta-method",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "min_cohorts",
        long: "min-cohorts",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "require_all_cohorts",
        long: "require-all-cohorts",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "min_cohort_mcc",
        long: "min-cohort-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "min_mcc",
        long: "min-mcc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "regression_types",
        long: "regression-types",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "allow_missing_headline_columns",
        long: "allow-missing-headline-columns",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "compaction_workers",
        long: "compaction-workers",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "working_dir",
        long: "working-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas")]
    RendererArgManifest {
        args_type: "MetaArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "to",
        long: "to",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "from",
        long: "from",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "input",
        long: "input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "concat_samples",
        long: "concat-samples",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "concat_outer",
        long: "concat-outer",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bed_glob",
        long: "bed-glob",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bed",
        long: "bed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bim",
        long: "bim",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "fam",
        long: "fam",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "rows_per_batch",
        long: "rows-per-batch",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "batches_per_file",
        long: "batches-per-file",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "genotype_compression",
        long: "genotype-compression",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "backup_metadata",
        long: "backup-metadata",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "min_hwe",
        long: "min-hwe",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "filter_samples",
        long: "filter-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "exclude_samples",
        long: "exclude-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "working_dir",
        long: "working-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "optimize_layout",
        long: "optimize-layout",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "similarity_covariates",
        long: "similarity-covariates",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "ordering_strategy",
        long: "ordering-strategy",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "reference",
        long: "reference",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "reference_unaligned_variants",
        long: "reference-unaligned-variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bim_ref_allele",
        long: "bim-ref-allele",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "ref_from_id",
        long: "ref-from-id",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "embed_variant_qc",
        long: "embed-variant-qc",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "embed_variant_qc_hwe",
        long: "embed-variant-qc-hwe",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "hard_calls",
        long: "hard-calls",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "hard_call_min_probability",
        long: "hard-call-min-probability",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "hard_call_max_dosage_distance",
        long: "hard-call-max-dosage-distance",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf",
        long: "vcf",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_glob",
        long: "vcf-glob",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_multiallelic",
        long: "vcf-multiallelic",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_symbolic_alt",
        long: "vcf-symbolic-alt",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_unknown_contig",
        long: "vcf-unknown-contig",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_ploidy",
        long: "vcf-ploidy",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_half_call",
        long: "vcf-half-call",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_index_cache",
        long: "vcf-index-cache",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_remote_access",
        long: "vcf-remote-access",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_read_block_size",
        long: "vcf-read-block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "vcf_reference_check",
        long: "vcf-reference-check",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen",
        long: "bgen",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_glob",
        long: "bgen-glob",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_sample",
        long: "bgen-sample",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_symbolic_allele",
        long: "bgen-symbolic-allele",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_index_cache",
        long: "bgen-index-cache",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_remote_access",
        long: "bgen-remote-access",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_read_block_size",
        long: "bgen-read-block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_bits",
        long: "bgen-bits",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "bgen_compression",
        long: "bgen-compression",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen",
        long: "pgen",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen_glob",
        long: "pgen-glob",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen_pvar",
        long: "pgen-pvar",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen_psam",
        long: "pgen-psam",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen_remote_access",
        long: "pgen-remote-access",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "pgen_read_block_size",
        long: "pgen-read-block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees",
        long: "trees",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_chroms",
        long: "trees-chroms",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_allele_labelling",
        long: "trees-allele-labelling",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_alt_major_fraction",
        long: "trees-alt-major-fraction",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_alt_major_seed",
        long: "trees-alt-major-seed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_memory_ceiling_bytes",
        long: "trees-memory-ceiling-bytes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "trees_reference_report",
        long: "trees-reference-report",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "convert")]
    RendererArgManifest {
        args_type: "ConvertArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "phenotype_data",
        long: "phenotype-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "variants",
        long: "variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "prefetch_depth",
        long: "prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "phenotype_batch_size",
        long: "phenotype-batch-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "low_mem",
        long: "low-mem",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "enable_level0_caching",
        long: "enable-level0-caching",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "level0_cache_dir",
        long: "level0-cache-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "force_recompute_level0",
        long: "force-recompute-level0",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "trait_type",
        long: "trait-type",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "covariates",
        long: "covariates",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "allow_missing_covariates",
        long: "allow-missing-covariates",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_qt_samples",
        long: "min-qt-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_case_count",
        long: "min-case-count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_case_count_override",
        long: "min-case-count-override",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_control_count",
        long: "min-control-count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_control_count_override",
        long: "min-control-count-override",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_mac_override",
        long: "min-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_mac_override",
        long: "max-mac-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "min_maf_override",
        long: "min-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_maf_override",
        long: "max-maf-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "max_missing_override",
        long: "max-missing-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "variant_list_override",
        long: "variant-list-override",
        action: "Append",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "gram_strategy",
        long: "gram-strategy",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "emit_fold_assignments",
        long: "emit-fold-assignments",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "load_fold_assignments",
        long: "load-fold-assignments",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "wgr")]
    RendererArgManifest {
        args_type: "WgrArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "k",
        long: "k",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "sample_list",
        long: "sample-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "variants",
        long: "variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "solver",
        long: "solver",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "oversampling",
        long: "oversampling",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "power_iterations",
        long: "power-iterations",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "missingness",
        long: "missingness",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "score_scaling",
        long: "score-scaling",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "loadings",
        long: "loadings",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "gram_free",
        long: "gram-free",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "no_gram_free",
        long: "no-gram-free",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "max_gram_gb",
        long: "max-gram-gb",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "seed",
        long: "seed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "PcaArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "loadings",
        long: "loadings",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "sample_list",
        long: "sample-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "reference_genetic_data",
        long: "reference-genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "reference_sample_list",
        long: "reference-sample-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "ProjectArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "sample_list",
        long: "sample-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "variants",
        long: "variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "compute_mode",
        long: "compute-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "relatedness_cutoff",
        long: "relatedness-cutoff",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "no_cutoff",
        long: "no-cutoff",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "screen_markers",
        long: "screen-markers",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "screen_seed",
        long: "screen-seed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "band_size",
        long: "band-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "grm_band_rows",
        long: "grm-band-rows",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "grm_part",
        long: "grm-part",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "diagonal_one",
        long: "diagonal-one",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "output_formats",
        long: "output-formats",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "grm_input",
        long: "grm-input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "output_formats",
        long: "output-formats",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "GrmGatherArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "sample_list",
        long: "sample-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "variants",
        long: "variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "make_king_table",
        long: "make-king-table",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "make_king",
        long: "make-king",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "king_cutoff",
        long: "king-cutoff",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "king_table_filter",
        long: "king-table-filter",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "king_memory_mib",
        long: "king-memory-mib",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "counts",
        long: "counts",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "rel_check",
        long: "rel-check",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "concordance_check",
        long: "concordance-check",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pca")]
    RendererArgManifest {
        args_type: "KingArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "all_samples",
        long: "all-samples",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "hwe",
        long: "hwe",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "batch_size",
        long: "batch-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "missing_sample_ids",
        long: "missing-sample-ids",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "ref_sample_ids",
        long: "ref-sample-ids",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "sample_ids",
        long: "sample-ids",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "region",
        long: "region",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-qc")]
    RendererArgManifest {
        args_type: "VariantQcArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "all_samples",
        long: "all-samples",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "batch_size",
        long: "batch-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "sample_qc_memory_mib",
        long: "sample-qc-memory-mib",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "sample-qc")]
    RendererArgManifest {
        args_type: "SampleQcArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "input",
        long: "input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "include_samples",
        long: "include-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "exclude_samples",
        long: "exclude-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "region",
        long: "region",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "min_hwe",
        long: "min-hwe",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "qc_samples",
        long: "qc-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "rows_per_batch",
        long: "rows-per-batch",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "batches_per_file",
        long: "batches-per-file",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "genotype_compression",
        long: "genotype-compression",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "variant-filter")]
    RendererArgManifest {
        args_type: "VariantFilterArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "r2",
        long: "r2",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "window_kb",
        long: "window-kb",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "window_variants",
        long: "window-variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_mode",
        long: "prune-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_batch_size",
        long: "prune-batch-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_prefetch_depth",
        long: "prune-prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_decode_width",
        long: "prune-decode-width",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_tile_blocks",
        long: "prune-tile-blocks",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_tile_halo_blocks",
        long: "prune-tile-halo-blocks",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "prune_wave_blocks",
        long: "prune-wave-blocks",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "debug_decisions",
        long: "debug-decisions",
        action: "Set",
        hidden: true,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "dense_fast_path",
        long: "dense-fast-path",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "ld_pack_mode",
        long: "ld-pack-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "r2_bound_skip",
        long: "r2-bound-skip",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "include_samples",
        long: "include-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "variant_list",
        long: "variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdPruneArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "gwas_results",
        long: "gwas-results",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "assoc",
        long: "assoc",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_results",
        long: "parquet-results",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_variant_id_field",
        long: "parquet-variant-id-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_ref_field",
        long: "parquet-ref-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_alt_field",
        long: "parquet-alt-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_p_field",
        long: "parquet-p-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_chrom_field",
        long: "parquet-chrom-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_pos_field",
        long: "parquet-pos-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_effect_size_field",
        long: "parquet-effect-size-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_phenotype_field",
        long: "parquet-phenotype-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "parquet_sample_set_field",
        long: "parquet-sample-set-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_id_field",
        long: "clump-id-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_p_field",
        long: "clump-p-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_chrom_field",
        long: "clump-chrom-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_pos_field",
        long: "clump-pos-field",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "assoc_sample_set",
        long: "assoc-sample-set",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "assoc_phenotype",
        long: "assoc-phenotype",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_p1",
        long: "clump-p1",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_p2",
        long: "clump-p2",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "r2",
        long: "r2",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_kb",
        long: "clump-kb",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "clump_mode",
        long: "clump-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "r2_bound_skip",
        long: "r2-bound-skip",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "phenotype",
        long: "phenotype",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "output_layout",
        long: "output-layout",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "include_samples",
        long: "include-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdClumpArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "window_kb",
        long: "window-kb",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "window_variants",
        long: "window-variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "r2",
        long: "r2",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "all_by_all",
        long: "all-by-all",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "metrics",
        long: "metrics",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "window_dprime",
        long: "window-dprime",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "window_dprime_minor",
        long: "window-dprime-minor",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "window_dprime_signed",
        long: "window-dprime-signed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "r2_bound_skip",
        long: "r2-bound-skip",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "dense_fast_path",
        long: "dense-fast-path",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "ld_pack_mode",
        long: "ld-pack-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "decode_width",
        long: "decode-width",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "prefetch_depth",
        long: "prefetch-depth",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "wave_blocks",
        long: "wave-blocks",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "min_mac",
        long: "min-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "max_mac",
        long: "max-mac",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "min_maf",
        long: "min-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "max_maf",
        long: "max-maf",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "max_missing",
        long: "max-missing",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "include_samples",
        long: "include-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "target_chromosomes",
        long: "target-chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "index_variant",
        long: "index-variant",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "index_variant_list",
        long: "index-variant-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "index_region",
        long: "index-region",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "variant_set",
        long: "variant-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "variant_set_list",
        long: "variant-set-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "extended_metrics",
        long: "extended-metrics",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "partition_shard_rows",
        long: "partition-shard-rows",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "inter_chrom",
        long: "inter-chrom",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "icld_mem_budget_mib",
        long: "icld-mem-budget-mib",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "report_progress",
        long: "report-progress",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "progress_interval_secs",
        long: "progress-interval-secs",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "ld")]
    RendererArgManifest {
        args_type: "LdArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "predictor_data",
        long: "predictor-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "response_data",
        long: "response-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "covariate_data",
        long: "covariate-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "predictors",
        long: "predictors",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "predictor_list",
        long: "predictor-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "responses",
        long: "responses",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "response_list",
        long: "response-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "covariates",
        long: "covariates",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "sample_id_column",
        long: "sample-id-column",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "min_samples",
        long: "min-samples",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "normalize_predictors",
        long: "normalize-predictors",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "normalize_responses",
        long: "normalize-responses",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "logistic_ols_fallback",
        long: "logistic-ols-fallback",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "covariate_preflight_auto_remediate",
        long: "covariate-preflight-auto-remediate",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "allow_missing_covariates",
        long: "allow-missing-covariates",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "output_min_p",
        long: "output-min-p",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "correlation_gate_adjusted_p",
        long: "correlation-gate-adjusted-p",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "correlation_gate_unadjusted_p",
        long: "correlation-gate-unadjusted-p",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "correlation_gate_fisher_p",
        long: "correlation-gate-fisher-p",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "pheno-analysis")]
    RendererArgManifest {
        args_type: "PhenoAssocArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "gwas_results",
        long: "gwas-results",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "traits",
        long: "traits",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "trait_list",
        long: "trait-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "methods",
        long: "methods",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "instrument_p_threshold",
        long: "instrument-p-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "exposures",
        long: "exposures",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "outcomes",
        long: "outcomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "pair_list",
        long: "pair-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "trait_correlation",
        long: "trait-correlation",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "instrument_allowlist",
        long: "instrument-allowlist",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "trait_correlation_floor",
        long: "trait-correlation-floor",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "decline_recording",
        long: "decline-recording",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "output_min_p",
        long: "output-min-p",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "weak_instrument_f_threshold",
        long: "weak-instrument-f-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "staging_dir",
        long: "staging-dir",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "causal-inference")]
    RendererArgManifest {
        args_type: "MrArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "gwas_results",
        long: "gwas-results",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "p_threshold",
        long: "p-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "phenotypes",
        long: "phenotypes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "phenotype_list",
        long: "phenotype-list",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "where_expr",
        long: "where",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "partition_by",
        long: "partition-by",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "mac_min",
        long: "mac-min",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "mcc_min",
        long: "mcc-min",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "hit_thresholds",
        long: "hit-thresholds",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "gwas-filter")]
    RendererArgManifest {
        args_type: "GwasFilterArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "hail_tables",
        long: "hail-tables",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "p_threshold",
        long: "p-threshold",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "sample_set_id",
        long: "sample-set-id",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "callset",
        long: "callset",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "phenotype_id",
        long: "phenotype-id",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "chromosomes",
        long: "chromosomes",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "where_expr",
        long: "where",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "gwas_results",
        long: "gwas-results",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "gwas_sample_set",
        long: "gwas-sample-set",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "partition_by",
        long: "partition-by",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "mac_min",
        long: "mac-min",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "hit_thresholds",
        long: "hit-thresholds",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "hail-filter")]
    RendererArgManifest {
        args_type: "HailFilterArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "gwas_output",
        long: "gwas-output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "phenotype",
        long: "phenotype",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "genetic_data",
        long: "genetic-data",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "sample_set_config",
        long: "sample-set-config",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "sample_set",
        long: "sample-set",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "region",
        long: "region",
        action: "Append",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "region_file",
        long: "region-file",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "n_sig",
        long: "n-sig",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "level",
        long: "level",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "min_purity",
        long: "min-purity",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "pval_thresh",
        long: "pval-thresh",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "max_iter",
        long: "max-iter",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "tol",
        long: "tol",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "mult_step",
        long: "mult-step",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "maf",
        long: "maf",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "zscore_source",
        long: "zscore-source",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "sample_size",
        long: "sample-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "low_case_emac",
        long: "low-case-emac",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "max_region_variants",
        long: "max-region-variants",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "region_concurrency",
        long: "region-concurrency",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "export_susiex_inputs",
        long: "export-susiex-inputs",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "finemap")]
    RendererArgManifest {
        args_type: "FinemapSusiexArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "input",
        long: "input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "combos",
        long: "combos",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "missing_policy",
        long: "missing-policy",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "no_allele_swap_remap",
        long: "no-allele-swap-remap",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "multicombo")]
    RendererArgManifest {
        args_type: "MulticomboArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "input",
        long: "input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "burdens",
        long: "burdens",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "block_size",
        long: "block-size",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "burden")]
    RendererArgManifest {
        args_type: "BurdenArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "input",
        long: "input",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "output",
        long: "output",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "count",
        long: "count",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "fraction",
        long: "fraction",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "seed",
        long: "seed",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "rows_per_batch",
        long: "rows-per-batch",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "batches_per_file",
        long: "batches-per-file",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "genotype_compression",
        long: "genotype-compression",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "write_mode",
        long: "write-mode",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "resource_profile",
        long: "resource-profile",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "resource_profile_interval",
        long: "resource-profile-interval",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "resource_profile_output_timeseries",
        long: "resource-profile-output-timeseries",
        action: "Set",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "run_id",
        long: "run-id",
        action: "Set",
        hidden: true,
        flattened: true,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "description",
        long: "description",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    #[cfg(feature = "sample")]
    RendererArgManifest {
        args_type: "SampleArgs",
        id: "tags",
        long: "tags",
        action: "Set",
        hidden: false,
        flattened: true,
    },
    RendererArgManifest {
        args_type: "CitationArgs",
        id: "bibtex",
        long: "bibtex",
        action: "SetTrue",
        hidden: false,
        flattened: false,
    },
    #[cfg(feature = "otel")]
    RendererArgManifest {
        args_type: "OtelTraceArgs",
        id: "iterations",
        long: "iterations",
        action: "Set",
        hidden: false,
        flattened: false,
    },
];
pub const OCCURRENCE_EXCLUSIONS: &[&str] = &[
    "threads",
    "log",
    "no_log",
    "quiet",
    "run_id",
    "description",
    "tags",
];
pub fn command_line_occurrence(matches: &clap::ArgMatches, id: &str) -> bool {
    matches.contains_id(id)
        && matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine)
}
fn insert_occurrence(
    set: &mut std::collections::BTreeSet<&'static str>,
    matches: &clap::ArgMatches,
    id: &'static str,
) {
    if command_line_occurrence(matches, id) {
        set.insert(id);
    }
}
#[cfg(feature = "gwas")]
impl GwasArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        gwas_occurrences(matches)
    }
}
#[cfg(feature = "gwas")]
pub fn gwas_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "phenotype_data");
    insert_occurrence(&mut set, matches, "covariate_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "phenotype_list");
    insert_occurrence(&mut set, matches, "phenotypes");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "prefetch_depth");
    insert_occurrence(&mut set, matches, "prefetch_read_concurrency");
    insert_occurrence(&mut set, matches, "phenotype_batch_size");
    insert_occurrence(&mut set, matches, "memory_budget");
    insert_occurrence(&mut set, matches, "loco_root");
    insert_occurrence(&mut set, matches, "loco_root_override");
    insert_occurrence(&mut set, matches, "allow_missing_loco_offsets");
    insert_occurrence(&mut set, matches, "binary_correction");
    insert_occurrence(&mut set, matches, "firth_threshold");
    insert_occurrence(&mut set, matches, "spa_pthresh");
    insert_occurrence(&mut set, matches, "fet_max_mac");
    insert_occurrence(&mut set, matches, "fet_max_emcc");
    insert_occurrence(&mut set, matches, "common_carrier_threshold");
    insert_occurrence(&mut set, matches, "firth_sparse_mac_threshold");
    insert_occurrence(&mut set, matches, "min_qt_samples");
    insert_occurrence(&mut set, matches, "fet_min_cell_count");
    insert_occurrence(&mut set, matches, "always_fisher_exact");
    insert_occurrence(&mut set, matches, "covariate_preflight_auto_remediate");
    insert_occurrence(&mut set, matches, "allow_missing_covariates");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "covariates");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "trait_type");
    insert_occurrence(&mut set, matches, "working_dir");
    insert_occurrence(&mut set, matches, "consistent_test_type_across_sample_sets");
    insert_occurrence(&mut set, matches, "consistent_test_type_mcc");
    insert_occurrence(&mut set, matches, "consistent_test_type_mac");
    insert_occurrence(&mut set, matches, "consistent_test_type_p_threshold");
    insert_occurrence(&mut set, matches, "consistent_test_type_trigger_mcc");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    insert_occurrence(&mut set, matches, "sample_id_column");
    insert_occurrence(&mut set, matches, "num_compaction_workers");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "min_effective_mac_filter");
    insert_occurrence(&mut set, matches, "max_effective_mac_filter");
    insert_occurrence(&mut set, matches, "min_case_count");
    insert_occurrence(&mut set, matches, "min_case_count_override");
    insert_occurrence(&mut set, matches, "min_control_count");
    insert_occurrence(&mut set, matches, "min_control_count_override");
    insert_occurrence(&mut set, matches, "min_mac_override");
    insert_occurrence(&mut set, matches, "max_mac_override");
    insert_occurrence(&mut set, matches, "min_maf_override");
    insert_occurrence(&mut set, matches, "max_maf_override");
    insert_occurrence(&mut set, matches, "max_missing_override");
    insert_occurrence(&mut set, matches, "variant_list_override");
    insert_occurrence(&mut set, matches, "meta_output_dir");
    insert_occurrence(&mut set, matches, "meta_method");
    insert_occurrence(&mut set, matches, "meta_min_cohorts");
    insert_occurrence(&mut set, matches, "meta_require_all_cohorts");
    insert_occurrence(&mut set, matches, "meta_min_cohort_mcc");
    insert_occurrence(&mut set, matches, "meta_min_mcc");
    insert_occurrence(&mut set, matches, "meta_min_mac");
    insert_occurrence(&mut set, matches, "meta_regression_types");
    insert_occurrence(&mut set, matches, "meta_compaction_workers");
    insert_occurrence(&mut set, matches, "variant_covariates");
    insert_occurrence(&mut set, matches, "output_schema");
    insert_occurrence(&mut set, matches, "output_schema_allow_partial");
    set
}
#[cfg(feature = "wgr")]
impl WgrArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        wgr_occurrences(matches)
    }
}
#[cfg(feature = "wgr")]
pub fn wgr_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "phenotype_data");
    insert_occurrence(&mut set, matches, "covariate_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "variants");
    insert_occurrence(&mut set, matches, "phenotype_list");
    insert_occurrence(&mut set, matches, "phenotypes");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "prefetch_depth");
    insert_occurrence(&mut set, matches, "phenotype_batch_size");
    insert_occurrence(&mut set, matches, "low_mem");
    insert_occurrence(&mut set, matches, "enable_level0_caching");
    insert_occurrence(&mut set, matches, "level0_cache_dir");
    insert_occurrence(&mut set, matches, "force_recompute_level0");
    insert_occurrence(&mut set, matches, "trait_type");
    insert_occurrence(&mut set, matches, "covariates");
    insert_occurrence(&mut set, matches, "allow_missing_covariates");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "min_qt_samples");
    insert_occurrence(&mut set, matches, "min_case_count");
    insert_occurrence(&mut set, matches, "min_case_count_override");
    insert_occurrence(&mut set, matches, "min_control_count");
    insert_occurrence(&mut set, matches, "min_control_count_override");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "min_mac_override");
    insert_occurrence(&mut set, matches, "max_mac_override");
    insert_occurrence(&mut set, matches, "min_maf_override");
    insert_occurrence(&mut set, matches, "max_maf_override");
    insert_occurrence(&mut set, matches, "max_missing_override");
    insert_occurrence(&mut set, matches, "variant_list_override");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "gram_strategy");
    insert_occurrence(&mut set, matches, "emit_fold_assignments");
    insert_occurrence(&mut set, matches, "load_fold_assignments");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    insert_occurrence(&mut set, matches, "sample_id_column");
    set
}
#[cfg(feature = "gwas")]
impl MetaArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        meta_occurrences(matches)
    }
}
#[cfg(feature = "gwas")]
pub fn meta_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "gwas_output");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "cohorts");
    insert_occurrence(&mut set, matches, "meta_method");
    insert_occurrence(&mut set, matches, "min_cohorts");
    insert_occurrence(&mut set, matches, "require_all_cohorts");
    insert_occurrence(&mut set, matches, "min_cohort_mcc");
    insert_occurrence(&mut set, matches, "min_mcc");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "regression_types");
    insert_occurrence(&mut set, matches, "allow_missing_headline_columns");
    insert_occurrence(&mut set, matches, "compaction_workers");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "phenotypes");
    insert_occurrence(&mut set, matches, "phenotype_list");
    insert_occurrence(&mut set, matches, "working_dir");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "pca")]
impl PcaArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        pca_occurrences(matches)
    }
}
#[cfg(feature = "pca")]
pub fn pca_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "k");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "sample_list");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "variants");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "solver");
    insert_occurrence(&mut set, matches, "oversampling");
    insert_occurrence(&mut set, matches, "power_iterations");
    insert_occurrence(&mut set, matches, "missingness");
    insert_occurrence(&mut set, matches, "score_scaling");
    insert_occurrence(&mut set, matches, "loadings");
    insert_occurrence(&mut set, matches, "gram_free");
    insert_occurrence(&mut set, matches, "no_gram_free");
    insert_occurrence(&mut set, matches, "max_gram_gb");
    insert_occurrence(&mut set, matches, "seed");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "pca")]
impl ProjectArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        pca_project_occurrences(matches)
    }
}
#[cfg(feature = "pca")]
pub fn pca_project_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "loadings");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "sample_list");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "reference_genetic_data");
    insert_occurrence(&mut set, matches, "reference_sample_list");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "pca")]
impl GrmArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        grm_occurrences(matches)
    }
}
#[cfg(feature = "pca")]
pub fn grm_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "sample_list");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "variants");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "compute_mode");
    insert_occurrence(&mut set, matches, "relatedness_cutoff");
    insert_occurrence(&mut set, matches, "no_cutoff");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "screen_markers");
    insert_occurrence(&mut set, matches, "screen_seed");
    insert_occurrence(&mut set, matches, "band_size");
    insert_occurrence(&mut set, matches, "grm_band_rows");
    insert_occurrence(&mut set, matches, "grm_part");
    insert_occurrence(&mut set, matches, "diagonal_one");
    insert_occurrence(&mut set, matches, "output_formats");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "pca")]
impl KingArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        king_occurrences(matches)
    }
}
#[cfg(feature = "pca")]
pub fn king_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "sample_list");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "variants");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "make_king_table");
    insert_occurrence(&mut set, matches, "make_king");
    insert_occurrence(&mut set, matches, "king_cutoff");
    insert_occurrence(&mut set, matches, "king_table_filter");
    insert_occurrence(&mut set, matches, "king_memory_mib");
    insert_occurrence(&mut set, matches, "counts");
    insert_occurrence(&mut set, matches, "rel_check");
    insert_occurrence(&mut set, matches, "concordance_check");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "convert")]
impl ConvertArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        convert_occurrences(matches)
    }
}
#[cfg(feature = "convert")]
pub fn convert_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "to");
    insert_occurrence(&mut set, matches, "from");
    insert_occurrence(&mut set, matches, "input");
    insert_occurrence(&mut set, matches, "concat_samples");
    insert_occurrence(&mut set, matches, "concat_outer");
    insert_occurrence(&mut set, matches, "bed_glob");
    insert_occurrence(&mut set, matches, "bed");
    insert_occurrence(&mut set, matches, "bim");
    insert_occurrence(&mut set, matches, "fam");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "rows_per_batch");
    insert_occurrence(&mut set, matches, "batches_per_file");
    insert_occurrence(&mut set, matches, "genotype_compression");
    insert_occurrence(&mut set, matches, "backup_metadata");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "min_hwe");
    insert_occurrence(&mut set, matches, "filter_samples");
    insert_occurrence(&mut set, matches, "exclude_samples");
    insert_occurrence(&mut set, matches, "working_dir");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    insert_occurrence(&mut set, matches, "optimize_layout");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "covariate_data");
    insert_occurrence(&mut set, matches, "similarity_covariates");
    insert_occurrence(&mut set, matches, "sample_id_column");
    insert_occurrence(&mut set, matches, "ordering_strategy");
    insert_occurrence(&mut set, matches, "reference");
    insert_occurrence(&mut set, matches, "reference_unaligned_variants");
    insert_occurrence(&mut set, matches, "bim_ref_allele");
    insert_occurrence(&mut set, matches, "ref_from_id");
    insert_occurrence(&mut set, matches, "embed_variant_qc");
    insert_occurrence(&mut set, matches, "embed_variant_qc_hwe");
    insert_occurrence(&mut set, matches, "hard_calls");
    insert_occurrence(&mut set, matches, "hard_call_min_probability");
    insert_occurrence(&mut set, matches, "hard_call_max_dosage_distance");
    insert_occurrence(&mut set, matches, "vcf");
    insert_occurrence(&mut set, matches, "vcf_glob");
    insert_occurrence(&mut set, matches, "vcf_multiallelic");
    insert_occurrence(&mut set, matches, "vcf_symbolic_alt");
    insert_occurrence(&mut set, matches, "vcf_unknown_contig");
    insert_occurrence(&mut set, matches, "vcf_ploidy");
    insert_occurrence(&mut set, matches, "vcf_half_call");
    insert_occurrence(&mut set, matches, "vcf_index_cache");
    insert_occurrence(&mut set, matches, "vcf_remote_access");
    insert_occurrence(&mut set, matches, "vcf_read_block_size");
    insert_occurrence(&mut set, matches, "vcf_reference_check");
    insert_occurrence(&mut set, matches, "bgen");
    insert_occurrence(&mut set, matches, "bgen_glob");
    insert_occurrence(&mut set, matches, "bgen_sample");
    insert_occurrence(&mut set, matches, "bgen_symbolic_allele");
    insert_occurrence(&mut set, matches, "bgen_index_cache");
    insert_occurrence(&mut set, matches, "bgen_remote_access");
    insert_occurrence(&mut set, matches, "bgen_read_block_size");
    insert_occurrence(&mut set, matches, "bgen_bits");
    insert_occurrence(&mut set, matches, "bgen_compression");
    insert_occurrence(&mut set, matches, "pgen");
    insert_occurrence(&mut set, matches, "pgen_glob");
    insert_occurrence(&mut set, matches, "pgen_pvar");
    insert_occurrence(&mut set, matches, "pgen_psam");
    insert_occurrence(&mut set, matches, "pgen_remote_access");
    insert_occurrence(&mut set, matches, "pgen_read_block_size");
    insert_occurrence(&mut set, matches, "trees");
    insert_occurrence(&mut set, matches, "trees_chroms");
    insert_occurrence(&mut set, matches, "trees_allele_labelling");
    insert_occurrence(&mut set, matches, "trees_alt_major_fraction");
    insert_occurrence(&mut set, matches, "trees_alt_major_seed");
    insert_occurrence(&mut set, matches, "trees_memory_ceiling_bytes");
    insert_occurrence(&mut set, matches, "trees_reference_report");
    set
}
#[cfg(feature = "variant-qc")]
impl VariantQcArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        variant_qc_occurrences(matches)
    }
}
#[cfg(feature = "variant-qc")]
pub fn variant_qc_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "all_samples");
    insert_occurrence(&mut set, matches, "hwe");
    insert_occurrence(&mut set, matches, "batch_size");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "missing_sample_ids");
    insert_occurrence(&mut set, matches, "ref_sample_ids");
    insert_occurrence(&mut set, matches, "sample_ids");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "region");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "variant-filter")]
impl VariantFilterArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        variant_filter_occurrences(matches)
    }
}
#[cfg(feature = "variant-filter")]
pub fn variant_filter_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "input");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "include_samples");
    insert_occurrence(&mut set, matches, "exclude_samples");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "region");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "min_hwe");
    insert_occurrence(&mut set, matches, "qc_samples");
    insert_occurrence(&mut set, matches, "rows_per_batch");
    insert_occurrence(&mut set, matches, "batches_per_file");
    insert_occurrence(&mut set, matches, "genotype_compression");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "sample")]
impl SampleArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        sample_occurrences(matches)
    }
}
#[cfg(feature = "sample")]
pub fn sample_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "input");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "count");
    insert_occurrence(&mut set, matches, "fraction");
    insert_occurrence(&mut set, matches, "seed");
    insert_occurrence(&mut set, matches, "rows_per_batch");
    insert_occurrence(&mut set, matches, "batches_per_file");
    insert_occurrence(&mut set, matches, "genotype_compression");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "burden")]
impl BurdenArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        burden_occurrences(matches)
    }
}
#[cfg(feature = "burden")]
pub fn burden_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "input");
    insert_occurrence(&mut set, matches, "burdens");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "sample-qc")]
impl SampleQcArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        sample_qc_occurrences(matches)
    }
}
#[cfg(feature = "sample-qc")]
pub fn sample_qc_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "all_samples");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "batch_size");
    insert_occurrence(&mut set, matches, "sample_qc_memory_mib");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "ld")]
impl LdArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        ld_occurrences(matches)
    }
}
#[cfg(feature = "ld")]
pub fn ld_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "window_kb");
    insert_occurrence(&mut set, matches, "window_variants");
    insert_occurrence(&mut set, matches, "r2");
    insert_occurrence(&mut set, matches, "all_by_all");
    insert_occurrence(&mut set, matches, "metrics");
    insert_occurrence(&mut set, matches, "window_dprime");
    insert_occurrence(&mut set, matches, "window_dprime_minor");
    insert_occurrence(&mut set, matches, "window_dprime_signed");
    insert_occurrence(&mut set, matches, "r2_bound_skip");
    insert_occurrence(&mut set, matches, "dense_fast_path");
    insert_occurrence(&mut set, matches, "ld_pack_mode");
    insert_occurrence(&mut set, matches, "decode_width");
    insert_occurrence(&mut set, matches, "prefetch_depth");
    insert_occurrence(&mut set, matches, "wave_blocks");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "include_samples");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "index_variant");
    insert_occurrence(&mut set, matches, "index_variant_list");
    insert_occurrence(&mut set, matches, "index_region");
    insert_occurrence(&mut set, matches, "variant_set");
    insert_occurrence(&mut set, matches, "variant_set_list");
    insert_occurrence(&mut set, matches, "extended_metrics");
    insert_occurrence(&mut set, matches, "partition_shard_rows");
    insert_occurrence(&mut set, matches, "inter_chrom");
    insert_occurrence(&mut set, matches, "icld_mem_budget_mib");
    insert_occurrence(&mut set, matches, "report_progress");
    insert_occurrence(&mut set, matches, "progress_interval_secs");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "ld")]
impl LdPruneArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        ld_prune_occurrences(matches)
    }
}
#[cfg(feature = "ld")]
pub fn ld_prune_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "r2");
    insert_occurrence(&mut set, matches, "window_kb");
    insert_occurrence(&mut set, matches, "window_variants");
    insert_occurrence(&mut set, matches, "prune_mode");
    insert_occurrence(&mut set, matches, "prune_batch_size");
    insert_occurrence(&mut set, matches, "prune_prefetch_depth");
    insert_occurrence(&mut set, matches, "prune_decode_width");
    insert_occurrence(&mut set, matches, "prune_tile_blocks");
    insert_occurrence(&mut set, matches, "prune_tile_halo_blocks");
    insert_occurrence(&mut set, matches, "prune_wave_blocks");
    insert_occurrence(&mut set, matches, "debug_decisions");
    insert_occurrence(&mut set, matches, "dense_fast_path");
    insert_occurrence(&mut set, matches, "ld_pack_mode");
    insert_occurrence(&mut set, matches, "r2_bound_skip");
    insert_occurrence(&mut set, matches, "min_mac");
    insert_occurrence(&mut set, matches, "max_mac");
    insert_occurrence(&mut set, matches, "min_maf");
    insert_occurrence(&mut set, matches, "max_maf");
    insert_occurrence(&mut set, matches, "max_missing");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "include_samples");
    insert_occurrence(&mut set, matches, "variant_list");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "ld")]
impl LdClumpArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        ld_clump_occurrences(matches)
    }
}
#[cfg(feature = "ld")]
pub fn ld_clump_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "gwas_results");
    insert_occurrence(&mut set, matches, "assoc");
    insert_occurrence(&mut set, matches, "parquet_results");
    insert_occurrence(&mut set, matches, "parquet_variant_id_field");
    insert_occurrence(&mut set, matches, "parquet_ref_field");
    insert_occurrence(&mut set, matches, "parquet_alt_field");
    insert_occurrence(&mut set, matches, "parquet_p_field");
    insert_occurrence(&mut set, matches, "parquet_chrom_field");
    insert_occurrence(&mut set, matches, "parquet_pos_field");
    insert_occurrence(&mut set, matches, "parquet_effect_size_field");
    insert_occurrence(&mut set, matches, "parquet_phenotype_field");
    insert_occurrence(&mut set, matches, "parquet_sample_set_field");
    insert_occurrence(&mut set, matches, "clump_id_field");
    insert_occurrence(&mut set, matches, "clump_p_field");
    insert_occurrence(&mut set, matches, "clump_chrom_field");
    insert_occurrence(&mut set, matches, "clump_pos_field");
    insert_occurrence(&mut set, matches, "assoc_sample_set");
    insert_occurrence(&mut set, matches, "assoc_phenotype");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "clump_p1");
    insert_occurrence(&mut set, matches, "clump_p2");
    insert_occurrence(&mut set, matches, "r2");
    insert_occurrence(&mut set, matches, "clump_kb");
    insert_occurrence(&mut set, matches, "clump_mode");
    insert_occurrence(&mut set, matches, "r2_bound_skip");
    insert_occurrence(&mut set, matches, "phenotype");
    insert_occurrence(&mut set, matches, "phenotype_list");
    insert_occurrence(&mut set, matches, "output_layout");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "include_samples");
    insert_occurrence(&mut set, matches, "target_chromosomes");
    set
}
#[cfg(feature = "pheno-analysis")]
impl PhenoAssocArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        pheno_assoc_occurrences(matches)
    }
}
#[cfg(feature = "pheno-analysis")]
pub fn pheno_assoc_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "predictor_data");
    insert_occurrence(&mut set, matches, "response_data");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "covariate_data");
    insert_occurrence(&mut set, matches, "predictors");
    insert_occurrence(&mut set, matches, "predictor_list");
    insert_occurrence(&mut set, matches, "responses");
    insert_occurrence(&mut set, matches, "response_list");
    insert_occurrence(&mut set, matches, "covariates");
    insert_occurrence(&mut set, matches, "sample_id_column");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "min_samples");
    insert_occurrence(&mut set, matches, "normalize_predictors");
    insert_occurrence(&mut set, matches, "normalize_responses");
    insert_occurrence(&mut set, matches, "logistic_ols_fallback");
    insert_occurrence(&mut set, matches, "covariate_preflight_auto_remediate");
    insert_occurrence(&mut set, matches, "allow_missing_covariates");
    insert_occurrence(&mut set, matches, "output_min_p");
    insert_occurrence(&mut set, matches, "correlation_gate_adjusted_p");
    insert_occurrence(&mut set, matches, "correlation_gate_unadjusted_p");
    insert_occurrence(&mut set, matches, "correlation_gate_fisher_p");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "causal-inference")]
impl MrArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        mr_occurrences(matches)
    }
}
#[cfg(feature = "causal-inference")]
pub fn mr_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "gwas_results");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "traits");
    insert_occurrence(&mut set, matches, "trait_list");
    insert_occurrence(&mut set, matches, "methods");
    insert_occurrence(&mut set, matches, "instrument_p_threshold");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "exposures");
    insert_occurrence(&mut set, matches, "outcomes");
    insert_occurrence(&mut set, matches, "pair_list");
    insert_occurrence(&mut set, matches, "trait_correlation");
    insert_occurrence(&mut set, matches, "instrument_allowlist");
    insert_occurrence(&mut set, matches, "trait_correlation_floor");
    insert_occurrence(&mut set, matches, "decline_recording");
    insert_occurrence(&mut set, matches, "output_min_p");
    insert_occurrence(&mut set, matches, "weak_instrument_f_threshold");
    insert_occurrence(&mut set, matches, "staging_dir");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "resource_profile");
    insert_occurrence(&mut set, matches, "resource_profile_interval");
    insert_occurrence(&mut set, matches, "resource_profile_output_timeseries");
    set
}
#[cfg(feature = "gwas-filter")]
impl GwasFilterArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        gwas_filter_occurrences(matches)
    }
}
#[cfg(feature = "gwas-filter")]
pub fn gwas_filter_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "gwas_results");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "p_threshold");
    insert_occurrence(&mut set, matches, "phenotypes");
    insert_occurrence(&mut set, matches, "phenotype_list");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "where_expr");
    insert_occurrence(&mut set, matches, "partition_by");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "mac_min");
    insert_occurrence(&mut set, matches, "mcc_min");
    insert_occurrence(&mut set, matches, "hit_thresholds");
    set
}
#[cfg(feature = "hail-filter")]
impl HailFilterArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        hail_filter_occurrences(matches)
    }
}
#[cfg(feature = "hail-filter")]
pub fn hail_filter_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "hail_tables");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "p_threshold");
    insert_occurrence(&mut set, matches, "sample_set_id");
    insert_occurrence(&mut set, matches, "callset");
    insert_occurrence(&mut set, matches, "phenotype_id");
    insert_occurrence(&mut set, matches, "chromosomes");
    insert_occurrence(&mut set, matches, "where_expr");
    insert_occurrence(&mut set, matches, "gwas_results");
    insert_occurrence(&mut set, matches, "gwas_sample_set");
    insert_occurrence(&mut set, matches, "partition_by");
    insert_occurrence(&mut set, matches, "write_mode");
    insert_occurrence(&mut set, matches, "mac_min");
    insert_occurrence(&mut set, matches, "hit_thresholds");
    set
}
#[cfg(feature = "finemap")]
impl FinemapSusiexArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        finemap_susiex_occurrences(matches)
    }
}
#[cfg(feature = "finemap")]
pub fn finemap_susiex_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "gwas_output");
    insert_occurrence(&mut set, matches, "phenotype");
    insert_occurrence(&mut set, matches, "genetic_data");
    insert_occurrence(&mut set, matches, "sample_set_config");
    insert_occurrence(&mut set, matches, "sample_set");
    insert_occurrence(&mut set, matches, "region");
    insert_occurrence(&mut set, matches, "region_file");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "n_sig");
    insert_occurrence(&mut set, matches, "level");
    insert_occurrence(&mut set, matches, "min_purity");
    insert_occurrence(&mut set, matches, "pval_thresh");
    insert_occurrence(&mut set, matches, "max_iter");
    insert_occurrence(&mut set, matches, "tol");
    insert_occurrence(&mut set, matches, "mult_step");
    insert_occurrence(&mut set, matches, "maf");
    insert_occurrence(&mut set, matches, "zscore_source");
    insert_occurrence(&mut set, matches, "sample_size");
    insert_occurrence(&mut set, matches, "low_case_emac");
    insert_occurrence(&mut set, matches, "max_region_variants");
    insert_occurrence(&mut set, matches, "region_concurrency");
    insert_occurrence(&mut set, matches, "export_susiex_inputs");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
#[cfg(feature = "multicombo")]
impl MulticomboArgs {
    pub fn occurrences(
        &self,
        matches: &clap::ArgMatches,
    ) -> std::collections::BTreeSet<&'static str> {
        let _ = self;
        multicombo_occurrences(matches)
    }
}
#[cfg(feature = "multicombo")]
pub fn multicombo_occurrences(
    matches: &clap::ArgMatches,
) -> std::collections::BTreeSet<&'static str> {
    let mut set = std::collections::BTreeSet::new();
    insert_occurrence(&mut set, matches, "input");
    insert_occurrence(&mut set, matches, "combos");
    insert_occurrence(&mut set, matches, "output");
    insert_occurrence(&mut set, matches, "missing_policy");
    insert_occurrence(&mut set, matches, "no_allele_swap_remap");
    insert_occurrence(&mut set, matches, "block_size");
    insert_occurrence(&mut set, matches, "write_mode");
    set
}
