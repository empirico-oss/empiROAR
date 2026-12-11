//! Live object-store round trip for the conditional output layer.
//!
//! Every other conditional-output test runs against `InMemoryStorageBackend`.
//! That backend deliberately mirrors `ObjectStoreBackend`'s `join_path`
//! semantics, so it proves the *layout* — which keys a run produces — but it
//! issues no request. The real backend is therefore unexercised: credential
//! resolution, the actual PUT inside `write_file`, `OutputSpool`'s
//! stage-then-`copy_file_from_local` upload, the `list_all_objects_with_prefix`
//! the write-mode preflight scans with, and the `remove_dir_all` that
//! `--write-mode overwrite` clears with. Remote output *is* the feature, so
//! leaving that surface offline would leave the central claim unproven.
//!
//! This closes the gap the same way
//! `python/empiroar/tests/test_s3_round_trip_integration.py` does for `convert`,
//! and against the same `AWS_*` configuration (see
//! `docs/user-guide/cloud-storage.md`). Skipped unless an endpoint is
//! configured, so a default `cargo test` is unaffected.
//!
//! Run against a local MinIO:
//!
//! ```text
//! docker run -d --rm -p 9010:9000 \
//!     -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin \
//!     minio/minio server /data
//!
//! export AWS_ENDPOINT_URL_S3=http://localhost:9010 AWS_ALLOW_HTTP=true
//! export AWS_ACCESS_KEY_ID=minioadmin AWS_SECRET_ACCESS_KEY=minioadmin
//! export AWS_REGION=us-east-1
//! export EMPIROAR_S3_TEST_BUCKET=empiroar-test
//! export EMPIROAR_S3_TEST_BUCKET_2=empiroar-test-2
//! aws --endpoint-url "$AWS_ENDPOINT_URL_S3" s3 mb s3://empiroar-test
//! aws --endpoint-url "$AWS_ENDPOINT_URL_S3" s3 mb s3://empiroar-test-2
//! cargo test -p empiroar-gwas --lib live_s3
//! ```
//!
//! `EMPIROAR_S3_TEST_BUCKET_2` is optional; the cross-bucket cases skip
//! without it.

use std::sync::Arc;

use crate::conditional::layout::ConditionalOutputLayout;

/// Bucket used when `EMPIROAR_S3_TEST_BUCKET` is unset.
const DEFAULT_TEST_BUCKET: &str = "empiroar-test";

/// A second bucket on the same endpoint. It has no default: a cross-bucket
/// case must not pass by writing both sides into one bucket.
const SECOND_BUCKET_ENV: &str = "EMPIROAR_S3_TEST_BUCKET_2";

/// A live-endpoint layout plus the prefix it is rooted at.
///
/// The prefix carries a random suffix so repeat and concurrent runs against one
/// shared bucket cannot see each other's objects — which matters here because
/// the write-mode assertions turn on whether a prefix is populated.
pub(crate) struct LiveEndpoint {
    pub(crate) layout: ConditionalOutputLayout,
    pub(crate) root: String,
}

impl LiveEndpoint {
    /// Every key currently under this run's root, sorted, with the root prefix
    /// stripped so assertions read as relative paths.
    pub(crate) fn keys(&self) -> Vec<String> {
        let mut keys = self
            .layout
            .storage()
            .list_all_objects_with_prefix(&self.root)
            .expect("list the run prefix");
        keys.sort();
        keys
    }

    pub(crate) fn read(&self, uri: &str) -> Vec<u8> {
        self.layout
            .storage()
            .read_file(uri)
            .unwrap_or_else(|e| panic!("read {uri}: {e}"))
    }
}

impl Drop for LiveEndpoint {
    /// Best-effort cleanup. Swallowed so a cleanup failure cannot mask the real
    /// assertion failure that is already unwinding.
    fn drop(&mut self) {
        let _ = self.layout.storage().remove_dir_all(&self.root);
    }
}

/// A layout rooted at a unique prefix on the configured endpoint, or `None` when
/// no endpoint is configured (the skip path).
///
/// Returns `None` rather than panicking so each test can report the skip itself:
/// a Rust test has no first-class "skipped" outcome, so the alternative would be
/// a green test that silently asserted nothing.
pub(crate) fn live_endpoint(tag: &str) -> Option<LiveEndpoint> {
    configured_endpoint()?;
    let bucket =
        env_value("EMPIROAR_S3_TEST_BUCKET").unwrap_or_else(|| DEFAULT_TEST_BUCKET.to_string());
    Some(endpoint_in(&bucket, tag))
}

/// [`live_endpoint`] in the bucket named by `EMPIROAR_S3_TEST_BUCKET_2`, or
/// `None` when either the endpoint or that bucket is unset.
pub(crate) fn second_bucket_endpoint(tag: &str) -> Option<LiveEndpoint> {
    configured_endpoint()?;
    Some(endpoint_in(&env_value(SECOND_BUCKET_ENV)?, tag))
}

fn configured_endpoint() -> Option<String> {
    env_value("AWS_ENDPOINT_URL_S3").or_else(|| env_value("AWS_ENDPOINT_URL"))
}

fn env_value(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn endpoint_in(bucket: &str, tag: &str) -> LiveEndpoint {
    // Nanosecond clock plus the pid: unique per run without pulling `uuid` into
    // this crate for a test helper.
    let nonce = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after the epoch")
            .as_nanos()
    );
    let root = format!("s3://{bucket}/conditional-live/{tag}-{nonce}");
    // These are real remote round trips: accept the shared in-crate policy,
    // which the backend then consumes lazily.
    crate::test_support::accept_test_storage_policy();
    let storage = empiroar_storage::create_storage_backend(&root)
        .unwrap_or_else(|e| panic!("object-store backend for {root}: {e}"));
    LiveEndpoint {
        layout: ConditionalOutputLayout::new(&root, storage),
        root,
    }
}

/// Emitted once per skipped test so a run that proved nothing says so.
pub(crate) fn skip_notice(test: &str) {
    eprintln!("SKIP {test}: set AWS_ENDPOINT_URL_S3 or AWS_ENDPOINT_URL to a test store");
}

/// [`skip_notice`] for a cross-bucket case whose second bucket is unset.
pub(crate) fn second_bucket_skip_notice(test: &str) {
    eprintln!("SKIP {test}: requires a test endpoint and {SECOND_BUCKET_ENV}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conditional::per_round_parquet::{PartitionedPerRoundWriter, PerRoundRow};
    use crate::conditional::summary::{
        ConditionalSummary, ConditionalSummaryRow, PartitionedSummaryWriter,
    };
    use crate::entities::{
        AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus,
        VariantPhenotypePair,
    };

    const SAMPLE_SET: &str = "cohortA";

    fn result(variant_id: &str, p_value: f64) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: variant_id.to_string(),
                phenotype_id: Arc::from("pheno"),
            },
            sample_set_id: Arc::from(SAMPLE_SET),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value,
            score_p_value: Some(p_value),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.1),
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: Some(0.1),
            standard_error: Some(0.02),
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::LinearRegression,
            table: BinaryContingencyTable {
                n_alt_cases: 0,
                n_alt_controls: 0,
                n_ref_cases: 0,
                n_ref_controls: 0,
                n: 0,
                n_cases: 0,
                n_controls: 0,
                n_alt_alleles: 4,
                n_ref_alleles: 6,
                min_cell_count: 0,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    fn per_round_rows(locus_id: &str, round: usize) -> Vec<PerRoundRow> {
        let lead = "chr1:100:A:G";
        ["chr1:100:A:G", "chr1:200:C:T"]
            .iter()
            .map(|v| {
                PerRoundRow::from_result(
                    &result(v, 1e-8),
                    SAMPLE_SET,
                    locus_id,
                    round,
                    "pheno",
                    lead,
                    Some(1.0),
                )
            })
            .collect()
    }

    fn summary_row(locus_id: &str) -> ConditionalSummaryRow {
        let mut row = ConditionalSummaryRow::from_result(
            &result("chr1:100:A:G", 1e-8),
            "pheno",
            0,
            true,
            false,
            Some(0),
            "chr1:100:A:G",
            Some(1.0),
        );
        row.locus_id = locus_id.to_string();
        row
    }

    fn read_row_count(bytes: Vec<u8>) -> usize {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("the uploaded object must be a complete parquet file")
            .build()
            .expect("reader")
            .map(|b| b.expect("batch").num_rows())
            .sum()
    }

    /// The whole loci write path against a real endpoint: both hive-partitioned
    /// datasets land at their exact keys, and each object is a complete parquet
    /// file — which is what proves `into_inner` wrote the footer *before*
    /// `OutputSpool::finish` uploaded it.
    #[test]
    fn loci_datasets_round_trip_through_a_real_object_store() {
        let Some(live) = live_endpoint("loci-datasets") else {
            return skip_notice("loci_datasets_round_trip_through_a_real_object_store");
        };
        let per_round_root = live.layout.loci_per_round_root(&live.root);
        let summary_root = live.layout.loci_summary_root(&live.root);

        let mut per_round =
            PartitionedPerRoundWriter::new(&live.layout, &per_round_root, SAMPLE_SET)
                .expect("valid sample set id");
        per_round
            .write_round(0, 0, &per_round_rows("L0", 0))
            .expect("locus 0 round 0");
        per_round
            .write_round(0, 1, &per_round_rows("L0", 1))
            .expect("locus 0 round 1");
        per_round
            .write_round(1, 0, &per_round_rows("L1", 0))
            .expect("locus 1 round 0");
        assert!(per_round.wrote_any());

        let mut summary = PartitionedSummaryWriter::new(&live.layout, &summary_root, SAMPLE_SET)
            .expect("valid sample set id");
        summary
            .append_rows(&[summary_row("L0"), summary_row("L1")])
            .expect("append summary");
        summary.finish().expect("publish summary");

        assert_eq!(
            live.keys(),
            vec![
                "per_round/sample_set_id=cohortA/condition_num=0/part-00000000.parquet".to_string(),
                "per_round/sample_set_id=cohortA/condition_num=0/part-00000001.parquet".to_string(),
                "per_round/sample_set_id=cohortA/condition_num=1/part-00000000.parquet".to_string(),
                "summary/sample_set_id=cohortA/part-00000000.parquet".to_string(),
            ],
            "the scheme must survive every join and land at real object keys"
        );

        assert_eq!(
            read_row_count(live.read(&format!(
                "{per_round_root}/sample_set_id=cohortA/condition_num=0/part-00000000.parquet"
            ))),
            2
        );
        assert_eq!(
            read_row_count(live.read(&format!(
                "{summary_root}/sample_set_id=cohortA/part-00000000.parquet"
            ))),
            2
        );
    }

    /// The TSV artifacts take `OutputSpool`'s remote arm too, so the summary TSV
    /// is checked byte for byte rather than assumed to follow the parquet path.
    #[test]
    fn summary_tsv_round_trips_through_a_real_object_store() {
        let Some(live) = live_endpoint("summary-tsv") else {
            return skip_notice("summary_tsv_round_trips_through_a_real_object_store");
        };
        let uri = format!("{}/region/summary.tsv", live.root);

        let mut summary = ConditionalSummary::new();
        summary.push(summary_row("L0"));
        summary
            .write_tsv(&uri, live.layout.storage())
            .expect("upload the summary TSV");

        assert_eq!(live.keys(), vec!["region/summary.tsv".to_string()]);
        assert_eq!(
            String::from_utf8(live.read(&uri)).expect("utf8"),
            summary.to_tsv()
        );
    }
}
