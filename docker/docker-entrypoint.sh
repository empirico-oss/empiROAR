#!/bin/bash
set -e

# Set Intel MKL environment variables at runtime (preserving any existing paths)
export MKLROOT="/opt/intel/oneapi/mkl/latest"
export LD_LIBRARY_PATH="/opt/intel/oneapi/mkl/latest/lib/intel64:${LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="/opt/intel/oneapi/mkl/latest/lib/pkgconfig:${PKG_CONFIG_PATH}"

# Execute the command
exec "$@"

