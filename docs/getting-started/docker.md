# Docker

Releases publish one **x86-64-v3** image (`linux/amd64`), built with `RUSTFLAGS=-C target-cpu=x86-64-v3`. There is no published AVX-512 image.

## Pre-built images
Version-specific images are tagged accordingly for each release (e.g. `v0.3.0`). 

`latest` points to the latest non-prerelease tag.

- **Docker Hub**: `empirico/empiroar`

```bash
docker pull empirico/empiroar:latest
docker run --rm empirico/empiroar:latest --help
```

## Running a command

Mount a host directory so the container can read inputs and save outputs.
Here, host `/data` is available as `/data` inside the container, and results
remain in `/data/results` after the container exits.

```bash
docker run --rm -v /data:/data empirico/empiroar:latest gwas \
    --genetic-data /data/genotypes \
    --phenotype-data /data/pheno.parquet \
    --output /data/results
```

## Building locally

See the docs on [building from source](installing-from-source.md#building-the-docker-image)

Run this command from the repository root to build a release image with the
same x86-64-v3 CPU target as the published image:

```bash
just docker-build
```

`--build-arg RUSTFLAGS="..."` can be used to change the compiler flags.