use std::ffi::OsString;

use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
use object_store::ClientOptions;

/// Configure a bucket-scoped S3 builder using `object_store`'s AWS environment
/// and credential chain. Custom endpoints use path-style requests by default.
pub(crate) fn configure_s3_builder(bucket: &str, client_options: ClientOptions) -> AmazonS3Builder {
    // with_client_options replaces the options loaded by from_env. Apply the
    // explicit AWS client settings over the caller's options before installing them.
    let client_options = merge_aws_client_options(client_options, std::env::vars_os());
    AmazonS3Builder::from_env()
        .with_bucket_name(bucket)
        .with_client_options(client_options)
}

fn merge_aws_client_options(
    mut options: ClientOptions,
    env: impl IntoIterator<Item = (OsString, OsString)>,
) -> ClientOptions {
    for (name, value) in env {
        let Some(name) = name.to_str().filter(|name| name.starts_with("AWS_")) else {
            continue;
        };
        if let (Ok(AmazonS3ConfigKey::Client(key)), Ok(value)) =
            (name.to_ascii_lowercase().parse(), value.into_string())
        {
            options = options.with_config(key, value);
        }
    }
    options
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store_factory::default_client_options;
    use object_store::ClientConfigKey;

    #[test]
    fn aws_client_options_overlay_caller_options() {
        let client_options = default_client_options().with_proxy_url("http://localhost:7070");
        let connect_timeout = client_options.get_config_value(&ClientConfigKey::ConnectTimeout);
        let env = [
            ("AWS_ALLOW_HTTP", "true"),
            ("AWS_PROXY_URL", "http://localhost:8080"),
            ("AWS_USER_AGENT", "s3-client-test"),
            ("AWS_REGION", "us-west-2"),
            ("PROXY_URL", "http://localhost:8081"),
        ]
        .map(|(key, value)| (key.into(), value.into()));
        let options = merge_aws_client_options(client_options, env);
        assert_eq!(
            options.get_config_value(&ClientConfigKey::ConnectTimeout),
            connect_timeout,
        );
        assert_eq!(
            options
                .get_config_value(&ClientConfigKey::AllowHttp)
                .as_deref(),
            Some("true")
        );
        assert_eq!(
            options
                .get_config_value(&ClientConfigKey::ProxyUrl)
                .as_deref(),
            Some("http://localhost:8080")
        );
        assert_eq!(
            options
                .get_config_value(&ClientConfigKey::UserAgent)
                .as_deref(),
            Some("s3-client-test")
        );
    }
}
