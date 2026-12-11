// Shim crate: replaces openblas-src so macOS links Apple Accelerate, Linux
// aarch64 +`static` links the repository-provisioned static OpenBLAS/LAPACK
// archives, and every other Linux target falls through to system OpenBLAS
// (see build.rs for the exact directives).
