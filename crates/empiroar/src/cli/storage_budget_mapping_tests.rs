//! Storage-policy consumption tests for the `ld` report and `ld-clump`
//! handlers: the handlers make no policy request at all — unconfigured
//! remote sites are refused with the named missing-setup diagnosis before
//! store construction, and under a policy this module's own composition
//! root accepts they proceed to the named empty-bucket store error. The
//! full entry-funnel path is covered by the `ld_storage_budget`
//! integration binary. All other domain families carry no worker budget:
//! their remote I/O consumes the storage policy the entry funnel accepted
//! at its composition root.
//!
#[cfg(test)]
mod tests {
    use crate::cli::args::LdArgs;
    use clap::Parser;
    use empiroar_settings::{Source, Sourced};
    use empiroar_storage::StorageWorkers;

    // --- LD handler consumption coverage ---
    //
    // The `ld` report and `ld-clump` handlers have no pure config builder;
    // their wiring resolves inside the execute functions, so this test
    // drives the handlers directly over empty-bucket `gs:///` roots — the
    // refusal happens before store construction, so no credentials or
    // network are needed. It is the only lib-test composition root of the
    // storage owner, so its owner observations are serialized inside one
    // #[test] fn (the discipline the storage lifecycle suites apply in
    // their own processes).
    //
    // The contract: the handlers make no policy request at all. Unconfigured
    // remote sites are refused with the named `PolicyNotAccepted` diagnosis
    // and accept nothing; under a policy accepted here the same sites
    // proceed to the named empty-bucket store error with the runtime built
    // lazily from the accepted policy; a differing later acceptance is
    // refused with the typed conflict, leaving the first record in place.

    /// A parsed `ld` argv with a remote output root: the run session opens
    /// on that root before anything else, so a nonexistent local
    /// `--genetic-data` never reaches its error first.
    fn ld_report_args_remote_output() -> LdArgs {
        #[derive(clap::Parser)]
        struct LdTestCli {
            #[command(flatten)]
            a: LdArgs,
        }
        LdTestCli::try_parse_from([
            "ld",
            "--genetic-data",
            "/nonexistent-input.roar",
            "--output",
            "gs:///missing-bucket/ld.parquet",
            "--r2",
            "0.1",
        ])
        .expect("ld clap parse")
        .a
    }

    /// A parsed `ld-clump` argv over a real local roar fixture with a remote
    /// parquet-results root: the repository opens locally first, then the
    /// discovery source construction is the run's only remote creation.
    fn ld_clump_args_remote_discovery(dataset: &str) -> crate::cli::args::LdClumpArgs {
        #[derive(clap::Parser)]
        struct LdClumpTestCli {
            #[command(flatten)]
            a: crate::cli::args::LdClumpArgs,
        }
        LdClumpTestCli::try_parse_from([
            "ld-clump",
            "--genetic-data",
            dataset,
            "--output",
            "/unused-local-output",
            "--parquet-results",
            "gs:///missing-bucket/assoc",
            "--parquet-variant-id-field",
            "snp",
            "--parquet-p-field",
            "p",
            "--parquet-chrom-field",
            "c",
            "--parquet-pos-field",
            "pos",
        ])
        .expect("ld-clump clap parse")
        .a
    }

    /// Build the smallest local roar dataset the ld-clump repository open
    /// accepts: a handful of positional variants over a small cohort.
    fn build_local_roar_fixture() -> tempfile::TempDir {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

        let dir = tempfile::tempdir().expect("fixture tempdir");
        let mut variants = Vec::new();
        for i in 0..5u32 {
            let mut g = ETXRoaringGenotype::new(format!("chr21:{}00:A:T", 100 + i));
            for s in (i * 10)..(i * 10 + 20) {
                g.encoded_homs.add(s);
            }
            variants.push(g);
        }
        let sample_ids: Vec<String> = (0..60).map(|i| format!("s{i}")).collect();
        ParquetGenotypeRepository::build_dataset(&variants, sample_ids)
            .output_path(
                dir.path()
                    .join("dataset.roar")
                    .to_str()
                    .expect("fixture path is UTF-8"),
            )
            .description("ld storage-policy fixture")
            .rows_per_batch(4)
            .batches_per_file(2)
            .threads(1)
            .build()
            .expect("fixture dataset builds");
        dir
    }

    /// The named missing-setup diagnosis: the message names the
    /// composition-root remedy and never falls back to a default runtime.
    fn assert_policy_not_accepted(error: &dyn std::error::Error, site: &str) {
        let message = error.to_string();
        assert!(
            message.contains("storage policy not accepted"),
            "{site} fails with the named missing-policy diagnosis: {message}"
        );
        assert!(
            message.contains("configure_storage_policy"),
            "{site} names the composition-root remedy: {message}"
        );
        assert!(
            !message.contains("Missing bucket"),
            "{site} is refused before store construction, so the empty-bucket \
              store error must not surface: {message}"
        );
    }

    #[test]
    fn ld_handlers_consume_the_accepted_policy() {
        use crate::cli::commands::execute_ld_report;
        use crate::cli::ld_clump::execute_ld_clump;
        use empiroar_storage::{
            configure_storage_policy, storage_runtime_state, StorageRuntimeState,
        };

        // The thread tier differs from the accepted policy so a
        // thread-count-derived sizing cannot pass by coincidence.
        let threads = Sourced::new(8, Source::Explicit);
        let selected = StorageWorkers::from_settings(&Sourced::new(
            5,
            Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            },
        ));

        // ------------------------------------------------------------------
        // Unconfigured remote sites: the handlers make no policy request, so
        // with nothing accepted both are refused with the named
        // PolicyNotAccepted diagnosis — before any store is constructed —
        // and accept nothing.
        // ------------------------------------------------------------------
        // The `ld` report: the run session opens on the remote output root
        // before anything else.
        let error = execute_ld_report(&ld_report_args_remote_output(), &threads)
            .expect_err("an unconfigured remote output must fail before the run");
        assert_policy_not_accepted(&*error, "the ld report run-session output backend");

        // The ld-clump discovery: the repository opens locally, then the
        // parquet discovery source construction is the run's only remote
        // creation.
        let fixture = build_local_roar_fixture();
        let dataset = fixture
            .path()
            .join("dataset.roar")
            .to_str()
            .expect("fixture path is UTF-8")
            .to_owned();
        let error = execute_ld_clump(&ld_clump_args_remote_discovery(&dataset), &threads)
            .expect_err("an unconfigured remote discovery must fail before the store is built");
        assert_policy_not_accepted(&*error, "the ld-clump discovery backend");

        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::Unconfigured,
            "the refused remote LD sites must leave the owner unconfigured"
        );

        // ------------------------------------------------------------------
        // Composition-root acceptance: this test is the process's composition
        // root for the LD handlers, so it accepts the selected policy once
        // — creating no runtime by itself — and the same remote sites then
        // proceed past the owner and die on the named empty-bucket store
        // error, with the runtime built lazily from the accepted policy.
        // Never a conflict: the handlers make no policy request at all.
        // ------------------------------------------------------------------
        configure_storage_policy(&selected).expect("the composition root accepts the policy");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::AcceptedOnly(selected.clone()),
            "acceptance alone must not construct the runtime"
        );

        // The `ld` report output backend under the accepted policy.
        let error = execute_ld_report(&ld_report_args_remote_output(), &threads)
            .expect_err("under the accepted policy the empty bucket fails store construction");
        let message = error.to_string();
        assert!(
            message.contains("Missing bucket"),
            "under the accepted policy the remote output proceeds to the named \
              empty-bucket store error: {message}"
        );
        assert!(
            !message.contains("storage policy not accepted"),
            "a configured remote output is not a policy refusal: {message}"
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::RuntimeAvailable(selected.clone()),
            "the first remote acquisition builds the runtime from the accepted policy"
        );

        // The ld-clump discovery backend under the same accepted policy:
        // proceeds to the same named store error, never a conflict.
        let error = execute_ld_clump(&ld_clump_args_remote_discovery(&dataset), &threads)
            .expect_err("under the accepted policy the empty bucket fails the discovery");
        let message = error.to_string();
        assert!(
            message.contains("Missing bucket"),
            "the configured ld-clump discovery proceeds to the named empty-bucket \
              store error: {message}"
        );
        assert!(
            !message.contains("storage runtime conflict"),
            "an LD handler makes no policy request, so it can never conflict: {message}"
        );

        // The accepted record and its provenance survived every consumed run.
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::RuntimeAvailable(selected.clone()),
            "the accepted record keeps the composition root's policy and provenance"
        );

        // ------------------------------------------------------------------
        // A differing later acceptance at the root is refused with the typed
        // conflict naming both counts and both source labels, and the first
        // accepted record survives the refusal untouched.
        // ------------------------------------------------------------------
        let differing = StorageWorkers::from_settings(&Sourced::new(
            7,
            Source::Yaml {
                path: None,
                key: "runtime.storage_workers",
            },
        ));
        let conflict = configure_storage_policy(&differing)
            .expect_err("a differing count must conflict at the root");
        let message = conflict.to_string();
        assert!(
            message.contains("storage runtime conflict"),
            "the differing acceptance surfaces the typed conflict: {message}"
        );
        assert!(
            message.contains("7 worker(s) from yaml(runtime.storage_workers)"),
            "the conflict names the requested count and its settings label: {message}"
        );
        assert!(
            message.contains("5 worker(s) from env(EMPIROAR_STORAGE_WORKERS)"),
            "the conflict names the accepted count and its settings label: {message}"
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::RuntimeAvailable(selected),
            "the refused request left the first accepted record in place"
        );
    }
}
