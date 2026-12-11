# Third-party notices for empiroar

This file is the retained license-notice trail for third-party components
that ship in empiroar's distributed artifacts but **sit outside the Cargo
dependency graph**: statically linked libraries and source ported into Rust.
The license texts and Apache NOTICE files of the statically linked Cargo
crates are in `THIRD_PARTY_LICENSES.md`, generated from the Cargo graph
(cargo-deny only gates which license types are allowed). This file ships in:

- the `empiroar` wheel, as a PEP 639 license file (`License-File` in
  `METADATA`, stored at `.dist-info/licenses/THIRD_PARTY_NOTICES.md`);
- the Docker image, at `/usr/share/doc/empiroar/THIRD_PARTY_NOTICES.md`
  beside the project `LICENSE`.

`THIRD_PARTY_LICENSES.md` ships in the same places, and in the
`empiroar-simulation` wheel.

## Linear-algebra backend by artifact

| Artifact | Backend | Where its notice lives |
| --- | --- | --- |
| Wheel `linux_aarch64` (manylinux_2_35) | Statically linked OpenBLAS/LAPACK + GNU Fortran/GCC runtime archives (Debian bookworm `arm64`, checksum-pinned) | this file, sections below |
| Wheel `linux_x86_64` (manylinux_2_35) | Statically linked Intel MKL 2020.1 | Intel license and third-party notices in the wheel's `empiroar/core/intel-mkl-2020.1/`; see "x86_64 Linux: Intel MKL" below |
| Wheel macOS (`macosx_*`) | Apple Accelerate framework | Apple system-software license; linked dynamically as an OS framework |
| Docker image (`linux/amd64`) | Statically linked Intel oneAPI MKL in the `empiroar` binary, plus the Intel oneAPI MKL runtime libraries installed from Intel's apt repository (`intel-oneapi-mkl`) | Intel license and third-party notices in the image's `/opt/intel/oneapi/mkl/latest/share/doc/mkl/licensing/`; see "x86_64 Linux: Intel MKL" below |

## ARM Linux (aarch64): pinned static components

The aarch64 Linux wheel links the following Debian bookworm `arm64`
components. They are provisioned by `.github/actions/provision-arm-blas` from
the checksum-pinned packages in
`.github/actions/provision-arm-blas/pins.json` (immutable snapshot.debian.org
URLs; every byte is verified against the pinned SHA256/size before
extraction), so this file records the pinned versions and digests as the
distribution trail together with `provisioned.json` inside each provisioned
tree.

| Component | Package (version) | SHA256 of the pinned `.deb` | License |
| --- | --- | --- | --- |
| OpenBLAS with bundled LAPACK (`libopenblas.a`) | `libopenblas-pthread-dev` (`0.3.21+ds-4`) | `c11a5e576b46322abdc0b3f199a622d28686637279db1d16ec1ba04ac22cec10` | BSD-3-Clause |
| GNU Fortran runtime (`libgfortran.a`) | `libgfortran-12-dev` (`12.2.0-14+deb12u1`) | `2e1204a2c2345e6adb112b0395a6690159d13146722abfbe1a779ff405f3bd45` | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1 |
| GNU gcc runtime (`libgcc.a`) | `libgcc-12-dev` (`12.2.0-14+deb12u1`) | `c83d28b7c3397c25f15ae17783fce78716a3d7cd415940940cc2af8dc4db8d6d` | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1 |

The provenance of each pin (signed Debian archive index trail and immutable
snapshot URL) is recorded in `pins.json` and in `provisioned.json` inside
every provisioned tree; re-provisioning is automatic whenever the pins or
their layout change.

### OpenBLAS — verbatim copyright notice

The following is the verbatim Debian copyright file
(`/usr/share/doc/libopenblas-pthread-dev/copyright`, Debian copyright-format
1.0) of the pinned `libopenblas-pthread-dev` package. The license of the
distributed archive is the `Files: *` entry: BSD-3-clause.

<!-- Verbatim: /usr/share/doc/libopenblas-pthread-dev/copyright of
     libopenblas-pthread-dev_0.3.21+ds-4_arm64.deb (sha256
     c11a5e576b46322abdc0b3f199a622d28686637279db1d16ec1ba04ac22cec10). -->

Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: OpenBLAS
Upstream-Contact: Zhang Xianyi <traits.zhang@gmail.com>
Source: https://github.com/xianyi/OpenBLAS
Files-Excluded: lapack-netlib/*
                relapack/*

Files: *
Copyright: 2011-2022 The OpenBLAS Project
           2009-2010 The University of Texas at Austin
           2013 Martin Koehler, grisuthedragon@users.github.com
           2020 IBM Corporation
License: BSD-3-clause
 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are
 met:
 .
   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
 .
   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the
      distribution.
   3. Neither the name of the OpenBLAS project nor the names of 
      its contributors may be used to endorse or promote products 
      derived from this software without specific prior written 
      permission.
 .
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
 USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Files: benchmark/cholesky.c
 benchmark/linpack.c
 benchmark/geev.c
 benchmark/getri.c
 benchmark/gesv.c
 benchmark/potrf.c
 common.h
 common_alpha.h
 common_ia64.h
 common_interface.h
 common_lapack.h
 common_level1.h
 common_level2.h
 common_level3.h
 common_linux.h
 common_macro.h
 common_param.h
 common_power.h
 common_sparc.h
 common_thread.h
 common_x86.h
 common_x86_64.h
 cpuid.h
 cpuid_alpha.c
 cpuid_ia64.c
 cpuid_power.c
 cpuid_sparc.c
 cpuid_x86.c
 driver/level2/gbmv_k.c
 driver/level2/gbmv_thread.c
 driver/level2/gemv_thread.c
 driver/level2/ger_thread.c
 driver/level2/sbgemv_thread.c
 driver/level2/sbmv_k.c
 driver/level2/sbmv_thread.c
 driver/level2/spmv_k.c
 driver/level2/spmv_thread.c
 driver/level2/spr2_k.c
 driver/level2/spr2_thread.c
 driver/level2/spr_k.c
 driver/level2/spr_thread.c
 driver/level2/symv_thread.c
 driver/level2/syr2_k.c
 driver/level2/syr2_thread.c
 driver/level2/syr_k.c
 driver/level2/syr_thread.c
 driver/level2/tbmv_L.c
 driver/level2/tbmv_U.c
 driver/level2/tbmv_thread.c
 driver/level2/tbsv_L.c
 driver/level2/tbsv_U.c
 driver/level2/tpmv_L.c
 driver/level2/tpmv_U.c
 driver/level2/tpmv_thread.c
 driver/level2/tpsv_L.c
 driver/level2/tpsv_U.c
 driver/level2/trmv_L.c
 driver/level2/trmv_U.c
 driver/level2/trmv_thread.c
 driver/level2/trsv_L.c
 driver/level2/trsv_U.c
 driver/level2/zgbmv_k.c
 driver/level2/zhbmv_k.c
 driver/level2/zher2_k.c
 driver/level2/zher_k.c
 driver/level2/zhpmv_k.c
 driver/level2/zhpr2_k.c
 driver/level2/zhpr_k.c
 driver/level2/zsbmv_k.c
 driver/level2/zspmv_k.c
 driver/level2/zspr2_k.c
 driver/level2/zspr_k.c
 driver/level2/zsyr2_k.c
 driver/level2/zsyr_k.c
 driver/level2/ztbmv_L.c
 driver/level2/ztbmv_U.c
 driver/level2/ztbsv_L.c
 driver/level2/ztbsv_U.c
 driver/level2/ztpmv_L.c
 driver/level2/ztpmv_U.c
 driver/level2/ztpsv_L.c
 driver/level2/ztpsv_U.c
 driver/level2/ztrmv_L.c
 driver/level2/ztrmv_U.c
 driver/level2/ztrsv_L.c
 driver/level2/ztrsv_U.c
 driver/level3/gemm.c
 driver/level3/gemm3m.c
 driver/level3/gemm3m_level3.c
 driver/level3/gemm_thread_m.c
 driver/level3/gemm_thread_mn.c
 driver/level3/gemm_thread_n.c
 driver/level3/gemm_thread_variable.c
 driver/level3/hemm3m_k.c
 driver/level3/level3.c
 driver/level3/level3_gemm3m_thread.c
 driver/level3/level3_syrk.c
 driver/level3/level3_syr2k.c
 driver/level3/level3_syrk_threaded.c
 driver/level3/level3_thread.c
 driver/level3/symm_k.c
 driver/level3/syr2k_k.c
 driver/level3/syr2k_kernel.c
 driver/level3/syrk_k.c
 driver/level3/syrk_kernel.c
 driver/level3/syrk_thread.c
 driver/level3/trmm_L.c
 driver/level3/trmm_R.c
 driver/level3/trsm_L.c
 driver/level3/trsm_R.c
 driver/level3/zhemm_k.c
 driver/level3/zher2k_k.c
 driver/level3/zher2k_kernel.c
 driver/level3/zherk_beta.c
 driver/level3/zherk_k.c
 driver/level3/zherk_kernel.c
 driver/level3/zsyrk_beta.c
 driver/level3/symm3m_k.c
 driver/mapper/mapper.c
 driver/others/abs.c
 driver/others/blas_l1_thread.c
 driver/others/blas_server_omp.c
 driver/others/blas_server_win32.c
 driver/others/divtable.c
 driver/others/dynamic.c
 driver/others/dynamic_arm64.c
 driver/others/lamc3.c
 driver/others/lamch.c
 driver/others/lsame.c
 driver/others/memory_qalloc.c
 driver/others/parameter.c
 driver/others/profile.c
 driver/others/xerbla.c
 exports/dllinit.c
 interface/asum.c
 interface/axpy.c
 interface/copy.c
 interface/dot.c
 interface/dsdot.c
 interface/gbmv.c
 interface/geadd.c
 interface/gemm.c
 interface/gemv.c
 interface/ger.c
 interface/imax.c
 interface/lapack/gesv.c
 interface/lapack/getf2.c
 interface/lapack/getrf.c
 interface/lapack/getrs.c
 interface/lapack/laswp.c
 interface/lapack/lauu2.c
 interface/lapack/lauum.c
 interface/lapack/potf2.c
 interface/lapack/potrf.c
 interface/lapack/potri.c
 interface/lapack/trti2.c
 interface/lapack/trtri.c
 interface/lapack/trtrs.c
 interface/lapack/zgetf2.c
 interface/lapack/zgetrf.c
 interface/lapack/zgetrs.c
 interface/lapack/zlaswp.c
 interface/lapack/zlauu2.c
 interface/lapack/zlauum.c
 interface/lapack/zpotf2.c
 interface/lapack/zpotrf.c
 interface/lapack/zpotri.c
 interface/lapack/ztrti2.c
 interface/lapack/ztrtri.c
 interface/lapack/ztrtrs.c
 interface/max.c
 interface/nrm2.c
 interface/rot.c
 interface/sbgemv.c
 interface/sbmv.c
 interface/scal.c
 interface/sdsdot.c
 interface/spmv.c
 interface/spr.c
 interface/spr2.c
 interface/swap.c
 interface/symm.c
 interface/symv.c
 interface/syr.c
 interface/syr2.c
 interface/syr2k.c
 interface/syrk.c
 interface/tbmv.c
 interface/tbsv.c
 interface/tpmv.c
 interface/tpsv.c
 interface/trmv.c
 interface/trsm.c
 interface/trsv.c
 interface/zaxpy.c
 interface/zdot.c
 interface/zgbmv.c
 interface/zgeadd.c
 interface/zgemv.c
 interface/zger.c
 interface/zhbmv.c
 interface/zhemv.c
 interface/zher.c
 interface/zher2.c
 interface/zhpmv.c
 interface/zhpr.c
 interface/zhpr2.c
 interface/zrot.c
 interface/zsbmv.c
 interface/zscal.c
 interface/zspmv.c
 interface/zspr.c
 interface/zspr2.c
 interface/zswap.c
 interface/zsymv.c
 interface/zsyr.c
 interface/zsyr2.c
 interface/ztbmv.c
 interface/ztbsv.c
 interface/ztpmv.c
 interface/ztpsv.c
 interface/ztrmv.c
 interface/ztrsv.c
 kernel/arm64/cgemm_ncopy_sve_v1.c
 kernel/arm64/cgemm_tcopy_sve_v1.c
 kernel/arm64/dgemm_ncopy_sve_v1.c
 kernel/arm64/dgemm_tcopy_sve_v1.c
 kernel/arm64/sgemm_ncopy_sve_v1.c
 kernel/arm64/sgemm_tcopy_sve_v1.c
 kernel/arm64/symm_lcopy_sve.c
 kernel/arm64/symm_ucopy_sve.c
 kernel/arm64/trmm_lncopy_sve_v1.c
 kernel/arm64/trmm_ltcopy_sve_v1.c
 kernel/arm64/trmm_uncopy_sve_v1.c
 kernel/arm64/trmm_utcopy_sve_v1.c
 kernel/arm64/trsm_kernel_LN_sve.c
 kernel/arm64/trsm_kernel_LT_sve.c
 kernel/arm64/trsm_kernel_RN_sve.c
 kernel/arm64/trsm_kernel_RT_sve.c
 kernel/arm64/trsm_lncopy_sve.c
 kernel/arm64/trsm_ltcopy_sve.c
 kernel/arm64/trsm_uncopy_sve.c
 kernel/arm64/trsm_utcopy_sve.c
 kernel/arm64/zgemm_ncopy_sve_v1.c
 kernel/arm64/zgemm_tcopy_sve_v1.c
 kernel/arm64/zhemm_ltcopy_sve.c
 kernel/arm64/zhemm_utcopy_sve.c
 kernel/arm64/zsymm_lcopy_sve.c
 kernel/arm64/zsymm_ucopy_sve.c
 kernel/arm64/ztrmm_lncopy_sve_v1.c
 kernel/arm64/ztrmm_ltcopy_sve_v1.c
 kernel/arm64/ztrmm_uncopy_sve_v1.c
 kernel/arm64/ztrmm_utcopy_sve_v1.c
 kernel/arm64/ztrsm_lncopy_sve.c
 kernel/arm64/ztrsm_ltcopy_sve.c
 kernel/arm64/ztrsm_uncopy_sve.c
 kernel/arm64/ztrsm_utcopy_sve.c
 kernel/generic/cabs.c
 kernel/generic/gemm_beta.c
 kernel/generic/gemm_ncopy_1.c
 kernel/generic/gemm_ncopy_16.c
 kernel/generic/gemm_ncopy_2.c
 kernel/generic/gemm_ncopy_4.c
 kernel/generic/gemm_ncopy_6.c
 kernel/generic/gemm_ncopy_8.c
 kernel/generic/gemm_tcopy_1.c
 kernel/generic/gemm_tcopy_16.c
 kernel/generic/gemm_tcopy_2.c
 kernel/generic/gemm_tcopy_4.c
 kernel/generic/gemm_tcopy_6.c
 kernel/generic/gemm_tcopy_8.c
 kernel/generic/ger.c
 kernel/generic/laswp_ncopy_1.c
 kernel/generic/laswp_ncopy_2.c
 kernel/generic/laswp_ncopy_4.c
 kernel/generic/laswp_ncopy_8.c
 kernel/generic/lsame.c
 kernel/generic/neg_tcopy_1.c
 kernel/generic/neg_tcopy_16.c
 kernel/generic/neg_tcopy_2.c
 kernel/generic/neg_tcopy_4.c
 kernel/generic/neg_tcopy_8.c
 kernel/generic/symm_lcopy_1.c
 kernel/generic/symm_lcopy_16.c
 kernel/generic/symm_lcopy_2.c
 kernel/generic/symm_lcopy_4.c
 kernel/generic/symm_lcopy_6.c
 kernel/generic/symm_lcopy_8.c
 kernel/generic/symm_ucopy_1.c
 kernel/generic/symm_ucopy_16.c
 kernel/generic/symm_ucopy_2.c
 kernel/generic/symm_ucopy_4.c
 kernel/generic/symm_ucopy_6.c
 kernel/generic/symm_ucopy_8.c
 kernel/generic/symv_k.c
 kernel/generic/trmm_lncopy_1.c
 kernel/generic/trmm_lncopy_16.c
 kernel/generic/trmm_lncopy_2.c
 kernel/generic/trmm_lncopy_4.c
 kernel/generic/trmm_lncopy_6.c
 kernel/generic/trmm_lncopy_8.c
 kernel/generic/trmm_ltcopy_1.c
 kernel/generic/trmm_ltcopy_16.c
 kernel/generic/trmm_ltcopy_2.c
 kernel/generic/trmm_ltcopy_4.c
 kernel/generic/trmm_ltcopy_6.c
 kernel/generic/trmm_ltcopy_8.c
 kernel/generic/trmm_uncopy_1.c
 kernel/generic/trmm_uncopy_16.c
 kernel/generic/trmm_uncopy_2.c
 kernel/generic/trmm_uncopy_4.c
 kernel/generic/trmm_uncopy_6.c
 kernel/generic/trmm_uncopy_8.c
 kernel/generic/trmm_utcopy_1.c
 kernel/generic/trmm_utcopy_16.c
 kernel/generic/trmm_utcopy_2.c
 kernel/generic/trmm_utcopy_4.c
 kernel/generic/trmm_utcopy_6.c
 kernel/generic/trmm_utcopy_8.c
 kernel/generic/trsm_kernel_LN.c
 kernel/generic/trsm_kernel_LT.c
 kernel/generic/trsm_kernel_RN.c
 kernel/generic/trsm_kernel_RT.c
 kernel/generic/trsm_lncopy_1.c
 kernel/generic/trsm_lncopy_16.c
 kernel/generic/trsm_lncopy_2.c
 kernel/generic/trsm_lncopy_4.c
 kernel/generic/trsm_lncopy_6.c
 kernel/generic/trsm_lncopy_8.c
 kernel/generic/trsm_ltcopy_1.c
 kernel/generic/trsm_ltcopy_16.c
 kernel/generic/trsm_ltcopy_2.c
 kernel/generic/trsm_ltcopy_4.c
 kernel/generic/trsm_ltcopy_6.c
 kernel/generic/trsm_ltcopy_8.c
 kernel/generic/trsm_uncopy_1.c
 kernel/generic/trsm_uncopy_16.c
 kernel/generic/trsm_uncopy_2.c
 kernel/generic/trsm_uncopy_4.c
 kernel/generic/trsm_uncopy_6.c
 kernel/generic/trsm_uncopy_8.c
 kernel/generic/trsm_utcopy_1.c
 kernel/generic/trsm_utcopy_16.c
 kernel/generic/trsm_utcopy_2.c
 kernel/generic/trsm_utcopy_4.c
 kernel/generic/trsm_utcopy_6.c
 kernel/generic/trsm_utcopy_8.c
 kernel/generic/zgemm3m_ncopy_1.c
 kernel/generic/zgemm3m_ncopy_2.c
 kernel/generic/zgemm3m_ncopy_4.c
 kernel/generic/zgemm3m_ncopy_8.c
 kernel/generic/zgemm3m_tcopy_1.c
 kernel/generic/zgemm3m_tcopy_2.c
 kernel/generic/zgemm3m_tcopy_4.c
 kernel/generic/zgemm3m_tcopy_8.c
 kernel/generic/zgemm_beta.c
 kernel/generic/zgemm_ncopy_1.c
 kernel/generic/zgemm_ncopy_2.c
 kernel/generic/zgemm_ncopy_4.c
 kernel/generic/zgemm_ncopy_8.c
 kernel/generic/zgemm_tcopy_1.c
 kernel/generic/zgemm_tcopy_2.c
 kernel/generic/zgemm_tcopy_4.c
 kernel/generic/zgemm_tcopy_8.c
 kernel/generic/zger.c
 kernel/generic/zhemm3m_lcopy_1.c
 kernel/generic/zhemm3m_lcopy_2.c
 kernel/generic/zhemm3m_lcopy_4.c
 kernel/generic/zhemm3m_lcopy_8.c
 kernel/generic/zhemm3m_ucopy_1.c
 kernel/generic/zhemm3m_ucopy_2.c
 kernel/generic/zhemm3m_ucopy_4.c
 kernel/generic/zhemm3m_ucopy_8.c
 kernel/generic/zhemm_ltcopy_1.c
 kernel/generic/zhemm_ltcopy_2.c
 kernel/generic/zhemm_ltcopy_4.c
 kernel/generic/zhemm_ltcopy_8.c
 kernel/generic/zhemm_utcopy_1.c
 kernel/generic/zhemm_utcopy_2.c
 kernel/generic/zhemm_utcopy_4.c
 kernel/generic/zhemm_utcopy_8.c
 kernel/generic/zhemv_k.c
 kernel/generic/zlaswp_ncopy_1.c
 kernel/generic/zlaswp_ncopy_2.c
 kernel/generic/zlaswp_ncopy_4.c
 kernel/generic/zneg_tcopy_1.c
 kernel/generic/zneg_tcopy_2.c
 kernel/generic/zneg_tcopy_4.c
 kernel/generic/zneg_tcopy_8.c
 kernel/generic/zsymm3m_lcopy_1.c
 kernel/generic/zsymm3m_lcopy_2.c
 kernel/generic/zsymm3m_lcopy_4.c
 kernel/generic/zsymm3m_lcopy_8.c
 kernel/generic/zsymm3m_ucopy_1.c
 kernel/generic/zsymm3m_ucopy_2.c
 kernel/generic/zsymm3m_ucopy_4.c
 kernel/generic/zsymm3m_ucopy_8.c
 kernel/generic/zsymm_lcopy_1.c
 kernel/generic/zsymm_lcopy_2.c
 kernel/generic/zsymm_lcopy_4.c
 kernel/generic/zsymm_lcopy_8.c
 kernel/generic/zsymm_ucopy_1.c
 kernel/generic/zsymm_ucopy_2.c
 kernel/generic/zsymm_ucopy_4.c
 kernel/generic/zsymm_ucopy_8.c
 kernel/generic/zsymv_k.c
 kernel/generic/ztrmm_lncopy_1.c
 kernel/generic/ztrmm_lncopy_2.c
 kernel/generic/ztrmm_lncopy_4.c
 kernel/generic/ztrmm_lncopy_8.c
 kernel/generic/ztrmm_ltcopy_1.c
 kernel/generic/ztrmm_ltcopy_2.c
 kernel/generic/ztrmm_ltcopy_4.c
 kernel/generic/ztrmm_ltcopy_8.c
 kernel/generic/ztrmm_uncopy_1.c
 kernel/generic/ztrmm_uncopy_2.c
 kernel/generic/ztrmm_uncopy_4.c
 kernel/generic/ztrmm_uncopy_8.c
 kernel/generic/ztrmm_utcopy_1.c
 kernel/generic/ztrmm_utcopy_2.c
 kernel/generic/ztrmm_utcopy_4.c
 kernel/generic/ztrmm_utcopy_8.c
 kernel/generic/ztrsm_lncopy_1.c
 kernel/generic/ztrsm_lncopy_2.c
 kernel/generic/ztrsm_lncopy_4.c
 kernel/generic/ztrsm_lncopy_8.c
 kernel/generic/ztrsm_ltcopy_1.c
 kernel/generic/ztrsm_ltcopy_2.c
 kernel/generic/ztrsm_ltcopy_4.c
 kernel/generic/ztrsm_ltcopy_8.c
 kernel/generic/ztrsm_uncopy_1.c
 kernel/generic/ztrsm_uncopy_2.c
 kernel/generic/ztrsm_uncopy_4.c
 kernel/generic/ztrsm_uncopy_8.c
 kernel/generic/ztrsm_utcopy_1.c
 kernel/generic/ztrsm_utcopy_2.c
 kernel/generic/ztrsm_utcopy_4.c
 kernel/generic/ztrsm_utcopy_8.c
 kernel/power/lock.c
 kernel/power/dgemm_ncopy_8_power10.c
 kernel/power/sbgemm_ncopy_16_power10.c
 kernel/power/sbgemm_ncopy_8_power10.c
 kernel/power/sbgemm_tcopy_16_power10.c
 kernel/power/sbgemm_tcopy_8_power10.c
 kernel/power/trsm_kernel_LN_power10.c
 kernel/power/trsm_kernel_LT_power10.c
 kernel/power/trsm_kernel_RN_power10.c
 kernel/power/trsm_kernel_RT_power10.c
 kernel/setparam-ref.c
 kernel/x86_64/dger.c
 kernel/x86_64/sger.c
 kernel/x86_64/ctrsm_kernel_LN_bulldozer.c
 kernel/x86_64/ctrsm_kernel_LT_bulldozer.c
 kernel/x86_64/ctrsm_kernel_RN_bulldozer.c
 kernel/x86_64/ctrsm_kernel_RT_bulldozer.c
 kernel/x86_64/dgemm_beta_skylakex.c
 kernel/x86_64/dgemm_kernel_16x2_skylakex.S
 kernel/x86_64/dgemm_ncopy_8_skylakex.c
 kernel/x86_64/dgemm_tcopy_8_skylakex.c
 kernel/x86_64/dtrsm_kernel_LN_bulldozer.c
 kernel/x86_64/dtrsm_kernel_RN_haswell.c
 kernel/x86_64/dtrsm_kernel_RT_bulldozer.c
 kernel/x86_64/sgemm_beta_skylakex.c
 kernel/x86_64/sgemm_ncopy_4_skylakex.c
 kernel/x86_64/sgemm_tcopy_16_skylakex.c
 kernel/x86_64/strsm_kernel_LN_bulldozer.c
 kernel/x86_64/strsm_kernel_LT_bulldozer.c
 kernel/x86_64/strsm_kernel_RN_bulldozer.c
 kernel/x86_64/strsm_kernel_RT_bulldozer.c
 kernel/x86_64/ztrsm_kernel_LN_bulldozer.c
 kernel/x86_64/ztrsm_kernel_LT_bulldozer.c
 kernel/x86_64/ztrsm_kernel_RN_bulldozer.c
 kernel/x86_64/ztrsm_kernel_RT_bulldozer.c
 lapack/getf2/getf2_k.c
 lapack/getf2/zgetf2_k.c
 lapack/getrf/getrf_parallel.c
 lapack/getrf/getrf_parallel_omp.c
 lapack/getrf/getrf_single.c
 lapack/getrs/getrs_parallel.c
 lapack/getrs/getrs_single.c
 lapack/getrs/zgetrs_parallel.c
 lapack/getrs/zgetrs_single.c
 lapack/laswp/generic/laswp_k.c
 lapack/laswp/generic/laswp_k_1.c
 lapack/laswp/generic/laswp_k_2.c
 lapack/laswp/generic/laswp_k_4.c
 lapack/laswp/generic/laswp_k_8.c
 lapack/laswp/generic/zlaswp_k.c
 lapack/laswp/generic/zlaswp_k_1.c
 lapack/laswp/generic/zlaswp_k_2.c
 lapack/laswp/generic/zlaswp_k_4.c
 lapack/lauu2/lauu2_L.c
 lapack/lauu2/lauu2_U.c
 lapack/lauu2/zlauu2_L.c
 lapack/lauu2/zlauu2_U.c
 lapack/lauum/lauum_L_parallel.c
 lapack/lauum/lauum_L_single.c
 lapack/lauum/lauum_U_parallel.c
 lapack/lauum/lauum_U_single.c
 lapack/potf2/potf2_L.c
 lapack/potf2/potf2_U.c
 lapack/potf2/zpotf2_L.c
 lapack/potf2/zpotf2_U.c
 lapack/potrf/potrf_L_parallel.c
 lapack/potrf/potrf_L_single.c
 lapack/potrf/potrf_U_parallel.c
 lapack/potrf/potrf_U_single.c
 lapack/potrf/potrf_parallel.c
 lapack/trti2/trti2_L.c
 lapack/trti2/trti2_U.c
 lapack/trti2/ztrti2_L.c
 lapack/trti2/ztrti2_U.c
 lapack/trtri/trtri_L_parallel.c
 lapack/trtri/trtri_U_parallel.c
 lapack/trtrs/trtrs_parallel.c
 lapack/trtrs/trtrs_single.c
 lapack/trtrs/ztrtrs_parallel.c
 lapack/trtrs/ztrtrs_single.c
 symcopy.h
Copyright: 2009-2010 The University of Texas at Austin
License: BSD-2-clause-texas
   1. Redistributions of source code must retain the above
      copyright notice, this list of conditions and the following
      disclaimer.
 .
   2. Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials
      provided with the distribution.
 .
    THIS  SOFTWARE IS PROVIDED  BY THE  UNIVERSITY OF  TEXAS AT
    AUSTIN  ``AS IS''  AND ANY  EXPRESS OR  IMPLIED WARRANTIES,
    INCLUDING, BUT  NOT LIMITED  TO, THE IMPLIED  WARRANTIES OF
    MERCHANTABILITY  AND FITNESS FOR  A PARTICULAR  PURPOSE ARE
    DISCLAIMED.  IN  NO EVENT SHALL THE UNIVERSITY  OF TEXAS AT
    AUSTIN OR CONTRIBUTORS BE  LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL,  SPECIAL, EXEMPLARY,  OR  CONSEQUENTIAL DAMAGES
    (INCLUDING, BUT  NOT LIMITED TO,  PROCUREMENT OF SUBSTITUTE
    GOODS  OR  SERVICES; LOSS  OF  USE,  DATA,  OR PROFITS;  OR
    BUSINESS INTERRUPTION) HOWEVER CAUSED  AND ON ANY THEORY OF
    LIABILITY, WHETHER  IN CONTRACT, STRICT  LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY WAY OUT
    OF  THE  USE OF  THIS  SOFTWARE,  EVEN  IF ADVISED  OF  THE
    POSSIBILITY OF SUCH DAMAGE.
 .
 The views and conclusions contained in the software and
 documentation are those of the authors and should not be
 interpreted as representing official policies, either expressed
 or implied, of The University of Texas at Austin.

Files: ctest/* reference/* test/*
Copyright: none
License: public-domain
 These files come from netlib.org and are in the public domain.

Files: utest/ctest.h
Copyright: 2011-2016 Bas van den Berg
License: Apache-2.0
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
 .
     http://www.apache.org/licenses/LICENSE-2.0
 .
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 .
 On Debian systems, the complete text of the Apache License,
 version 2.0, can be found in the file
 `/usr/share/common-licenses/Apache-2.0'.

Files: debian/*
Copyright: 2011-2012 Sylvestre Ledru <sylvestre@debian.org>
           2012-2022 Sébastien Villemot <sebastien@debian.org>
License: BSD-2-clause
   1. Redistributions of source code must retain the above
      copyright notice, this list of conditions and the following
      disclaimer.
 .
   2. Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials
      provided with the distribution.
 .
    THIS  SOFTWARE IS PROVIDED  BY THE  UNIVERSITY OF  TEXAS AT
    AUSTIN  ``AS IS''  AND ANY  EXPRESS OR  IMPLIED WARRANTIES,
    INCLUDING, BUT  NOT LIMITED  TO, THE IMPLIED  WARRANTIES OF
    MERCHANTABILITY  AND FITNESS FOR  A PARTICULAR  PURPOSE ARE
    DISCLAIMED.  IN  NO EVENT SHALL THE UNIVERSITY  OF TEXAS AT
    AUSTIN OR CONTRIBUTORS BE  LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL,  SPECIAL, EXEMPLARY,  OR  CONSEQUENTIAL DAMAGES
    (INCLUDING, BUT  NOT LIMITED TO,  PROCUREMENT OF SUBSTITUTE
    GOODS  OR  SERVICES; LOSS  OF  USE,  DATA,  OR PROFITS;  OR
    BUSINESS INTERRUPTION) HOWEVER CAUSED  AND ON ANY THEORY OF
    LIABILITY, WHETHER  IN CONTRACT, STRICT  LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE)  ARISING IN ANY WAY OUT
    OF  THE  USE OF  THIS  SOFTWARE,  EVEN  IF ADVISED  OF  THE
    POSSIBILITY OF SUCH DAMAGE.

### GCC runtime libraries — GPL-3.0-or-later with the GCC Runtime Library Exception

`libgfortran.a` and `libgcc.a` come from the two pinned GCC 12 development
packages, whose Debian copyright status is GPL-3.0-or-later for the runtime
libraries, with the GCC Runtime Library Exception 3.1 granting permission to
distribute combined works that include them. The two dev packages ship no
copyright file of their own (verified against the pinned bytes), so this
section is the retained notice for them. The verbatim exception text follows.

<!-- Verbatim: GCC Runtime Library Exception, version 3.1 (31 March 2009),
     https://www.gnu.org/licenses/gcc-exception-3.1.en.html -->

GCC RUNTIME LIBRARY EXCEPTION

Version 3.1, 31 March 2009

Copyright (c) 2009 Free Software Foundation, Inc. <https://fsf.org/>

Everyone is permitted to copy and distribute verbatim copies of this license
document, but changing it is not allowed.

This GCC Runtime Library Exception ("Exception") is an additional permission
under section 7 of the GNU General Public License, version 3 ("GPLv3"). It
applies to a given file (the "Runtime Library") that bears a notice placed by
the copyright holder of the file stating that the file is governed by GPLv3
along with this Exception.

When you use GCC to compile a program, GCC may combine portions of certain GCC
header files and runtime libraries with the compiled program. The purpose of
this Exception is to allow compilation of non-GPL (including proprietary)
programs to use, in this way, the header files and runtime libraries covered by
this Exception.

0. Definitions.

A file is an "Independent Module" if it either requires the Runtime Library
for execution after a Compilation Process, or makes use of an interface
provided by the Runtime Library, but is not otherwise based on the Runtime
Library.

"GCC" means a version of the GNU Compiler Collection, with or without
modifications, governed by version 3 (or a specified later version) of the GNU
General Public License (GPL) with the option of using any subsequent versions
published by the FSF.

"GPL-compatible Software" is software whose conditions of propagation,
modification and use would permit combination with GCC in accord with the
license of GCC.

"Target Code" refers to output from any compiler for a real or virtual target
processor architecture, in executable form or suitable for input to an
assembler, loader, linker and/or execution phase. Notwithstanding that,
Target Code does not include data in any format that is used as a compiler
intermediate representation, or used for producing a compiler intermediate
representation.

The "Compilation Process" transforms code entirely represented in
non-intermediate languages designed for human-written code, and/or in Java
Virtual Machine byte code, into Target Code. Thus, for example, use of source
code generators and preprocessors need not be considered part of the
Compilation Process, since the Compilation Process can be understood as
starting with the output of the generators or preprocessors.

A Compilation Process is "Eligible" if it is done using GCC, alone or with
other GPL-compatible software, or if it is done without using any work based
on GCC. For example, using non-GPL-compatible Software to optimize any GCC
intermediate representations would not qualify as an Eligible Compilation
Process.

1. Grant of Additional Permission.

You have permission to propagate a work of Target Code formed by combining the
Runtime Library with Independent Modules, even if such propagation would
otherwise violate the terms of GPLv3, provided that all Target Code was
generated by Eligible Compilation Processes. You may then convey such a
combination under terms of your choice, consistent with the licensing of the
Independent Modules.

2. No Weakening of GCC Copyleft.

The availability of this Exception does not imply any general presumption that
third-party software is unaffected by the copyleft requirements of the license
of GCC.

## x86_64 Linux: Intel MKL

The x86_64 Linux wheel and the Docker image link MKL statically (`ndarray-linalg`
with `intel-mkl-static`; `intel-mkl-src` resolves the `mkl-static-lp64-seq`
configuration: `mkl_intel_lp64`, `mkl_sequential` and `mkl_core`, no OpenMP
runtime). `intel-mkl-src` looks for an installed MKL through pkg-config,
`$MKLROOT` and `/opt/intel` before falling back to its downloaded archive.
The Linux x86_64 wheel CI runs a preflight check for system MKL before
restoring the Cargo cache or building the wheel.

| Artifact | MKL source | License and third-party notices |
| --- | --- | --- |
| Wheel `linux_x86_64` | The build expects no discoverable system MKL, so `intel-mkl-src` `0.8.1` uses `ghcr.io/rust-math/rust-mkl/linux/mkl-static-lp64-seq:2020.1-3038006115` (the archive contains only the three `.a` files) | Intel's MKL 2020 Update 1 `license.txt` (April 2018) and `third-party-programs*.txt`, shipped verbatim next to this file under `intel-mkl-2020.1/` |
| Docker image (`linux/amd64`) | The builder stage installs `intel-oneapi-mkl-devel` from Intel's apt repository and points `PKG_CONFIG_PATH` and `MKLROOT` at it, so `intel-mkl-src` links that oneMKL. The runtime stage installs `intel-oneapi-mkl` from the same repository. Neither package is version-pinned; oneMKL `2026.2.2` was current when this text was recorded | The installed oneMKL core package carries `license.txt` and the `third-party-programs*.txt` files in `/opt/intel/oneapi/mkl/latest/share/doc/mkl/licensing/`. The recorded `license.txt` is also reproduced below. |

### Intel MKL (x86_64 wheel) — notice provenance

All three libraries in the wheel build's fallback archive match the libraries
in Intel's [MKL core package for 2020 Update 1][intel-mkl-2020-core] byte for
byte. The notices come from `licensing/mkl/en/` in Intel's matching
[common package][intel-mkl-2020-common], SHA-256
`64f35223d927b875bc24618ef09f0f62a97aa6f0966886ab5390f401038c7088`.
The two companion notices referenced by `third-party-programs.txt` are included
to preserve Intel's notice set.

[intel-mkl-2020-core]: https://apt.repos.intel.com/mkl/pool/main/intel-mkl-core-2020.1-217-2020.1-217_amd64.deb
[intel-mkl-2020-common]: https://apt.repos.intel.com/mkl/pool/main/intel-mkl-common-2020.1-217-2020.1-217_all.deb

### `intel-mkl-src` crate — verbatim license

The crate's own January 2017 `License.txt` is recorded in `deny.toml` for
the Cargo dependency check. Verbatim from `intel-mkl-src` `0.8.1` (sha256
`debbf057b4a27b87143ab5108c47221b3a116526a246c56662b97fd7cfd53c9d`).

```
Intel Simplified Software License for Intel(R) Math Kernel Library,
Intel(R) Integrated Performance Primitives Library,
Intel(R) Machine Learning Scaling Library, and
Intel(R) Distribution for Python* (version January 2017)

Copyright (c) 2017 Intel Corporation.

Use and Redistribution. You may use and redistribute the software (the
"Software"), without modification, provided the following conditions are met:

* Redistributions must reproduce the above copyright notice and the following
  terms of use in the Software and in the documentation and/or other materials
  provided with the distribution.
* Neither the name of Intel nor the names of its suppliers may be used to 
  endorse or promote products derived from this Software without specific prior
  written permission.
* No reverse engineering, decompilation, or disassembly of this Software is
  permitted.

Limited patent license. Intel grants you a world-wide, royalty-free,
non-exclusive license under patents it now or hereafter owns or controls to
make, have made, use, import, offer to sell and sell ("Utilize") this Software,
but solely to the extent that any such patent is necessary to Utilize the
Software alone. The patent license shall not apply to any combinations which
include this software. No hardware per se is licensed hereunder.

Third party and other Intel programs. "Third Party Programs" are the files
listed in the "third-party-programs.txt" text file that is included with the
Software and may include Intel programs under separate license terms. Third
Party Programs, even if included with the distribution of the Materials, are
governed by separate license terms and those license terms solely govern your
use of those programs.

DISCLAIMER. THIS SOFTWARE IS PROVIDED "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT ARE
DISCLAIMED. THIS SOFTWARE IS NOT INTENDED NOR AUTHORIZED FOR USE IN SYSTEMS OR
APPLICATIONS WHERE FAILURE OF THE SOFTWARE MAY CAUSE PERSONAL INJURY OR DEATH.

LIMITATION OF LIABILITY. IN NO EVENT WILL INTEL BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. YOU AGREE TO INDEMNIFY AND HOLD
INTEL HARMLESS AGAINST ANY CLAIMS AND EXPENSES RESULTING FROM YOUR USE OR
UNAUTHORIZED USE OF THE SOFTWARE.

No support. Intel may make changes to the Software, at any time without notice,
and is not obligated to support, update or provide training for the Software.

Termination. Intel may terminate your right to use the Software in the event of
your breach of this Agreement and you fail to cure the breach within a
reasonable period of time.

Feedback. Should you provide Intel with comments, modifications, corrections,
enhancements or other input ("Feedback") related to the Software Intel will be
free to use, disclose, reproduce, license or otherwise distribute or exploit the
Feedback in its sole discretion without any obligations or restrictions of any
kind, including without limitation, intellectual property rights or licensing
obligations.

Compliance with laws. You agree to comply with all relevant laws and
regulations governing your use, transfer, import or export (or prohibition
thereof) of the Software.

Governing law. All disputes will be governed by the laws of the United States
of America and the State of Delaware without reference to conflict of law
principles and subject to the exclusive jurisdiction of the state or federal
courts sitting in the State of Delaware, and each party agrees that it submits
to the personal jurisdiction and venue of those courts and waives any
objections. The United Nations Convention on Contracts for the International
Sale of Goods (1980) is specifically excluded and will not apply to the
Software.

*Other names and brands may be claimed as the property of others.
```

### Intel oneMKL (Docker image) — verbatim license

Verbatim `share/doc/mkl/licensing/license.txt` of `intel-oneapi-mkl-core-2026.2`
`2026.2.2-7` (sha256
`c182e56595e59c88a2561ca442f7cb088cab5575a3f1c9fdebc09688d0748bd2`).

```
Intel Simplified Software License (Version October 2022)

Intel® oneAPI Math Kernel Library (oneMKL): Copyright (C) 1985 Intel Corporation

Use and Redistribution.  You may use and redistribute the software, which 
is provided in binary form only, (the “Software”), without modification, 
provided the following conditions are met:

* Redistributions must reproduce the above copyright notice and these terms 
  of use in the Software and in the documentation and/or other materials 
  provided with the distribution.
* Neither the name of Intel nor the names of its suppliers may be used to 
  endorse or promote products derived from this Software without specific 
  prior written permission.
* No reverse engineering, decompilation, or disassembly of the Software is 
  permitted, nor any modification or alteration of the Software or its 
  operation at any time, including during execution.

No other licenses.  Except as provided in the preceding section, Intel grants no 
licenses or other rights by implication, estoppel or otherwise to, patent, 
copyright, trademark, trade name, service mark or other intellectual property 
licenses or rights of Intel.

Third party software.  “Third Party Software” means the files (if any) listed in 
the “third-party-software.txt” or other similarly-named text file that may be 
included with the Software. Third Party Software, even if included with the 
distribution of the Software, may be governed by separate license terms, 
including without limitation, third party license terms, open source software 
notices and terms, and/or other Intel software license terms. These separate 
license terms solely govern Your use of the Third Party Software.

DISCLAIMER.  THIS SOFTWARE IS PROVIDED "AS IS" AND ANY EXPRESS OR IMPLIED 
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF 
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT ARE 
DISCLAIMED. THIS SOFTWARE IS NOT INTENDED FOR USE IN SYSTEMS OR APPLICATIONS 
WHERE FAILURE OF THE SOFTWARE MAY CAUSE PERSONAL INJURY OR DEATH AND YOU AGREE 
THAT YOU ARE FULLY RESPONSIBLE FOR ANY CLAIMS, COSTS, DAMAGES, EXPENSES, AND 
ATTORNEYS’ FEES ARISING OUT OF ANY SUCH USE, EVEN IF ANY CLAIM ALLEGES THAT 
INTEL WAS NEGLIGENT REGARDING THE DESIGN OR MANUFACTURE OF THE SOFTWARE.

LIMITATION OF LIABILITY. IN NO EVENT WILL INTEL BE LIABLE FOR ANY DIRECT, 
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, 
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, 
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF 
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE 
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

No support.  Intel may make changes to the Software, at any time without notice, 
and is not obligated to support, update or provide training for the Software. 

Termination. Your right to use the Software is terminated in the event of your 
breach of this license.

Feedback.  Should you provide Intel with comments, modifications, corrections, 
enhancements or other input (“Feedback”) related to the Software, Intel will be 
free to use, disclose, reproduce, license or otherwise distribute or exploit the 
Feedback in its sole discretion without any obligations or restrictions of any 
kind, including without limitation, intellectual property rights or licensing 
obligations.

Compliance with laws.  You agree to comply with all relevant laws and regulations 
governing your use, transfer, import or export (or prohibition thereof) of the 
Software.

Governing law.  All disputes will be governed by the laws of the United States of 
America and the State of Delaware without reference to conflict of law 
principles and subject to the exclusive jurisdiction of the state or federal 
courts sitting in the State of Delaware, and each party agrees that it submits 
to the personal jurisdiction and venue of those courts and waives any 
objections. THE UNITED NATIONS CONVENTION ON CONTRACTS FOR THE INTERNATIONAL 
SALE OF GOODS (1980) IS SPECIFICALLY EXCLUDED AND WILL NOT APPLY TO THE 
SOFTWARE.
```

## Ported source

Portions of empiroar (the wheel's native extension and the Docker image's
`empiroar` binary) are translations of third-party source code into Rust rather
than linked components. They carry the original copyright
notice in each derived file's header and are listed here with their license.

| Component | Upstream | Revision | Derived files | License |
| --- | --- | --- | --- | --- |
| SuSiEx (multi-ancestry summary-statistics fine-mapping; behind `empiroar experimental finemap-susiex`) | [getian107/SuSiEx](https://github.com/getian107/SuSiEx) | `1db2f5838a55f9af8595626a0a01f88940bb502f` | `crates/empiroar-finemap/src/susiex/` (`mod.rs`, `model.rs`, `credible_sets.rs`, `posthoc.rs`, `inputs.rs`, `assemble.rs`) | MIT |
| REGENIE (binary-trait saddlepoint correction: fast-SPA cumulant terms, support bounds, saddlepoint root finder, tail probability and two-sided sum; behind `empiroar gwas --binary-correction spa`) | [rgcgithub/regenie](https://github.com/rgcgithub/regenie) | Not recorded at port time. The derived code is compared against the output of `v4.1` (`4b67616b32a3001abcaba09bdb95ff97a1c3bd7a`) by the SPA oracle. empiroar departures: SPA solved on the cohort minor allele, a near-boundary separation guard, rejection of non-positive or non-finite p, the residual-based support centre, and a SIMD `exp` kernel. | `crates/empiroar-gwas/src/spa.rs`, `crates/empiroar-gwas/src/spa_simd.rs`, `crates/empiroar-gwas/src/vectorized_batch_processor/spa_path.rs` | MIT |
| fast-fisher (two-sided 2x2 Fisher's exact test `mlnTest2t` kernel) | [MrTomRod/fast-fisher](https://github.com/MrTomRod/fast-fisher) | Not recorded at port time (fork of `painyeph/FishersExactTest`; upstream `master` at `1d1c0fda234da82d9fba2b82b398cc869ea2e9b8`). empiroar departures: sorted 4-term `lgamma_sum4` for mirror symmetry and validated `ContingencyCounts` entry point. | `crates/empiroar-regression/src/fisher_exact.rs` | MIT |

The SuSiEx port is not affiliated with or endorsed by the SuSiEx authors. Method
reference: Yuan K, Longchamps RJ, Pardiñas AF, et al. Fine-mapping across
diverse ancestries drives the discovery of putative causal variants underlying
human complex traits and diseases. *Nat. Genet.* 56, 1841–1850 (2024).
https://doi.org/10.1038/s41588-024-01870-z

### SuSiEx — verbatim copyright notice

```
MIT License

Copyright (c) 2020 Tian Ge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The REGENIE port is not affiliated with or endorsed by the REGENIE authors.
Method reference: Mbatchou J, Barnard L, Backman J, et al. Computationally
efficient whole-genome regression for quantitative and binary traits.
*Nat. Genet.* 53, 1097–1103 (2021). https://doi.org/10.1038/s41588-021-00870-7

### REGENIE — verbatim copyright notice

```
MIT License

Copyright (c) 2020-2021 Joelle Mbatchou, Andrey Ziyatdinov & Jonathan Marchini

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### fast-fisher — verbatim copyright notice

```
MIT License

Copyright (c) 2022 Thomas Roder

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
