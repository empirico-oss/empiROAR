# Installing from source

## Requirements

- Rust 1.95 or later
- [just](https://github.com/casey/just) task invoker (`cargo install just`)
- Platform-specific BLAS library (see below)

## Linux x86_64 (Recommended for Production)

The Linux x86_64 build uses Intel MKL. The Ubuntu setup script installs MKL
and build tools; it requires `sudo`.

```bash
# Install Intel MKL
./scripts/install_intel_mkl_on_ubuntu.sh

# Build using a release build profile
just release
```

## macOS

The macOS build links Apple's Accelerate framework, which ships with macOS.

Install the Xcode Command Line Tools if they are not already available (`xcode-select --install`).

```bash
# Build using a release build profile
just release
```

## Python package

With Python 3.11 or later, install empiROAR in your Python environment:

```bash
pip install empiroar
```

For the Polars examples in the user guide, install the optional extra:

```bash
pip install "empiroar[polars]"
```

When a compatible prebuilt wheel is available, the source-build steps above are
not required first: the wheel includes the native analysis engine. Building the
CLI from source does not install the Python package.

See the [Python API guide](../user-guide/python-api/core.md) for running analyses
and reading results.

## Building the Docker image

Requires a `docker` binary linked to a container runtime such as [Docker](https://github.com/docker) or [Orbstack](https://github.com/orbstack).

Run this command from the repository root to build a release image with the
same x86-64-v3 CPU target as the published image:

```bash
just docker-build
```

`--build-arg RUSTFLAGS="..."` can be used to change the compiler flags.

## Learn more
- [Commands Overview](../user-guide/commands.md) for all available commands.
- [Python API](../user-guide/python-api/index.md)
- [Input formats](../user-guide/formats.md)
