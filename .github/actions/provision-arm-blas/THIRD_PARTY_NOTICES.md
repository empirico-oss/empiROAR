# Third-party notices for ARM BLAS provisioning

The ARM Linux builds (`aarch64-unknown-linux-gnu`) statically link the
following Debian bookworm `arm64` components, provisioned by
`.github/actions/provision-arm-blas` from the checksum-pinned packages in
`pins.json` (immutable snapshot.debian.org URLs; SHA256 verified before
extraction):

| Component | Package (version) | License |
| --- | --- | --- |
| OpenBLAS with bundled LAPACK (`libopenblas.a`) | `libopenblas-pthread-dev` (`0.3.21+ds-4`) | BSD-3-Clause |
| GNU Fortran runtime (`libgfortran.a`) | `libgfortran-12-dev` (`12.2.0-14+deb12u1`) | GPL-3-or-later with the GCC Runtime Library Exception |
| GNU gcc runtime (`libgcc.a`) | `libgcc-12-dev` (`12.2.0-14+deb12u1`) | GPL-3-or-later with the GCC Runtime Library Exception |

- OpenBLAS is copyright The OpenBLAS Project and contributors under the
  3-clause BSD license. The package's verbatim copyright notice is preserved
  by provisioning into `notices/libopenblas-pthread-dev/copyright` of every
  provisioned tree.
- The GCC runtime libraries are covered by the GNU General Public License
  with the GCC Runtime Library Exception
  (https://www.gnu.org/licenses/gcc-exception-3.1.en.html), which permits
  use, modification, distribution, and relicensing of combined works that
  include these runtime archives. The two GCC dev packages ship no copyright
  file of their own, so this document is the retained notice for them.
- These archives are extracted outside the Cargo graph, so cargo-deny does
  not see them; this document plus the `provisioned.json` provenance file
  in each provisioned tree are the distribution notice trail.

Distributors of empiroar ARM artifacts (CLI binary and native wheels)
should carry this notice and the provisioned `notices/` directory, or their
equivalent text, alongside the artifact.
