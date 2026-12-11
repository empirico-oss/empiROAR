# Cloud Storage

empiroar utilizes the battle-tested `object_store` library and its python wrapper `obstore` for interacting with cloud storage. The toolkit currently supports Google Cloud Storage (GCS), AWS S3, with provisional support for S3-compatible stores such as MinIO and LocalStack. 

## Authentication
`object_store` uses each backend's standard credentials provider chain; see [the documentation](https://developmentseed.org/obstore/latest/authentication/) for more details. 

### All-of-Us Researcher Workbench (AoU)

The underlying authentication backend should automatically use the role credentials that are injected into Jupyter App / Jupyter Spark Cluster Apps and GCP Batch jobs; no additional configuration should be needed.

## Specifying paths to datasets in cloud storage

Use the standard file path scheme for the given platform, including the bucket:
**Google Cloud Storage (GCS)**: `gs://my-bucket/path/to/data`
**AWS S3**: `s3://my-bucket/path/to/data`

## Automatic streaming
When working with large inputs such as genotypes or LOCO offsets datasets that are stored in the cloud the core analysis tools will automatically stream the data in chunks, so as to limit the total amount of data kept in memory at any given time. 

## Overrides

### GCP Workload Identity Federation (WIF)
WIF is useful for authenticating trusted workflows without managing credentials. Unfortunately `object_store` does not directly support GCP WIF; to pass credentials from a process that has already authenticated via WIF:
```bash
export EMPIROAR_GCS_BEARER_TOKEN="$(gcloud auth print-access-token)"
```

### Using S3-compatible stores

The CLI and native Python analysis runs use `object_store`'s AWS environment
configuration. Python result readers use `obstore` with credentials from
`boto3`. Both can connect to a custom S3 endpoint using AWS environment
variables.

```bash
# Point empiroar at a local MinIO store
export AWS_ENDPOINT_URL_S3=http://localhost:9000
export AWS_ALLOW_HTTP=true
export AWS_ACCESS_KEY_ID=minioadmin
export AWS_SECRET_ACCESS_KEY=minioadmin
export AWS_REGION=us-east-1
```

