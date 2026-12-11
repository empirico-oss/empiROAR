//! GCS client construction with credential sources compatible with CI and production.
//!
//! `object_store` only decodes ADC JSON files of type `service_account` or
//! `authorized_user`. GitHub Actions workload-identity federation writes
//! `external_account`, which must be exchanged for a bearer token out of band
//! (for example `gcloud auth print-access-token`) and supplied via
//! [`EMPIROAR_GCS_BEARER_TOKEN`].

use async_trait::async_trait;
use log::info;
use object_store::gcp::{GcpCredential, GoogleCloudStorageBuilder};
use object_store::{ClientOptions, CredentialProvider, Result as ObjectStoreResult};
use std::path::Path;
use std::sync::Arc;

/// Re-reads [`EMPIROAR_GCS_BEARER_TOKEN`] on each credential fetch so retries and
/// long CI runs can pick up a refreshed token without rebuilding the store.
#[derive(Debug, Default)]
struct EnvBearerGcpCredentialProvider;

#[async_trait]
impl CredentialProvider for EnvBearerGcpCredentialProvider {
    type Credential = GcpCredential;

    async fn get_credential(&self) -> ObjectStoreResult<Arc<Self::Credential>> {
        let bearer = std::env::var(EMPIROAR_GCS_BEARER_TOKEN_ENV)
            .ok()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| object_store::Error::Generic {
                store: "GCS",
                source: format!(
                    "{EMPIROAR_GCS_BEARER_TOKEN_ENV} is unset or empty; \
                         export a token from gcloud or workload identity"
                )
                .into(),
            })?;
        Ok(Arc::new(GcpCredential { bearer }))
    }
}

/// Short-lived OAuth access token for GCS when ADC JSON is workload-identity (`external_account`).
pub const EMPIROAR_GCS_BEARER_TOKEN_ENV: &str = "EMPIROAR_GCS_BEARER_TOKEN";

/// Resolve the ADC file path from the usual CI / local environment variables.
pub fn resolve_adc_credentials_path() -> Option<String> {
    std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| {
            std::env::var("GOOGLE_GHA_CREDS_PATH")
                .ok()
                .filter(|v| !v.is_empty())
        })
        .or_else(|| {
            std::env::var("CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE")
                .ok()
                .filter(|v| !v.is_empty())
        })
}

/// Read the `"type"` field from a Google credentials JSON file, if present.
pub fn credential_file_type(path: &str) -> Option<String> {
    let contents = std::fs::read_to_string(path).ok()?;
    let value: serde_json::Value = serde_json::from_str(&contents).ok()?;
    value
        .get("type")
        .and_then(|t| t.as_str())
        .map(str::to_owned)
}

/// Apply empiroar GCS credential policy to a bucket-scoped [`GoogleCloudStorageBuilder`].
pub fn configure_gcs_builder(
    bucket: &str,
    client_options: ClientOptions,
) -> Result<GoogleCloudStorageBuilder, String> {
    let bearer_token = std::env::var(EMPIROAR_GCS_BEARER_TOKEN_ENV)
        .ok()
        .filter(|v| !v.is_empty());

    let adc_path = resolve_adc_credentials_path();
    let adc_type = adc_path.as_deref().and_then(credential_file_type);

    let skip_adc_file = adc_type.as_deref() == Some("external_account");

    let mut builder = if skip_adc_file {
        if bearer_token.is_none() {
            info!(
                "ADC file is external_account (e.g. GitHub WIF); object_store cannot parse it. \
                 Set {} or rely on GCE/GKE metadata.",
                EMPIROAR_GCS_BEARER_TOKEN_ENV
            );
        }
        // Build without importing process env credential paths to avoid global
        // env mutation and cross-thread races; metadata or explicit bearer
        // token paths still work from the builder defaults.
        GoogleCloudStorageBuilder::new()
            .with_bucket_name(bucket)
            .with_client_options(client_options)
    } else {
        GoogleCloudStorageBuilder::from_env()
            .with_bucket_name(bucket)
            .with_client_options(client_options)
    };

    if bearer_token.is_some() {
        info!(
            "Using {} for GCS access (workload-identity / external_account ADC)",
            EMPIROAR_GCS_BEARER_TOKEN_ENV
        );
        builder = builder.with_credentials(Arc::new(EnvBearerGcpCredentialProvider));
        return Ok(builder);
    }

    if let Some(path) = adc_path {
        if skip_adc_file {
            // Handled above via metadata or bearer token.
            return Ok(builder);
        }
        if !Path::new(&path).exists() {
            return Err(format!("ADC credentials file does not exist: {}", path));
        }
        info!(
            "Using explicit ADC credential path for GCS client: {}",
            path
        );
        builder = builder.with_application_credentials(path);
    }

    Ok(builder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credential_file_type_reads_type_field() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("creds.json");
        std::fs::write(
            &path,
            r#"{"type":"external_account","audience":"//iam.googleapis.com/"}"#,
        )
        .unwrap();
        assert_eq!(
            credential_file_type(path.to_str().unwrap()).as_deref(),
            Some("external_account")
        );
    }

    #[test]
    fn credential_file_type_missing_file_is_none() {
        // read_to_string fails -> `.ok()?` short-circuits to None.
        assert_eq!(credential_file_type("/no/such/empiroar/creds.json"), None);
    }

    #[test]
    fn credential_file_type_malformed_json_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("creds.json");
        std::fs::write(&path, b"this is not json {").unwrap();
        assert_eq!(credential_file_type(path.to_str().unwrap()), None);
    }

    #[test]
    fn credential_file_type_absent_type_field_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("creds.json");
        std::fs::write(&path, r#"{"audience":"//iam.googleapis.com/"}"#).unwrap();
        assert_eq!(credential_file_type(path.to_str().unwrap()), None);
    }

    #[test]
    fn credential_file_type_non_string_type_field_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("creds.json");
        // `type` present but numeric -> as_str() yields None.
        std::fs::write(&path, r#"{"type":123}"#).unwrap();
        assert_eq!(credential_file_type(path.to_str().unwrap()), None);
    }
}
