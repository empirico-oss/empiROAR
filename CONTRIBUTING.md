# Contributing to empiROAR

empiROAR is an open-source project and we welcome contributions: bug reports,
fixes, documentation, performance work and new analyses.

Please read this whole page before opening a pull request. The section
[Never submit personal data, including real genetic or health data](#never-submit-personal-data-including-real-genetic-or-health-data)
is mandatory, not a suggestion.

## Before you start

- **Questions and usage help:** use this repository's Discussions tab.
- **Bugs and feature requests:** open an issue using one of the templates.
- **Larger changes** (a new analysis, a new input format, a change to a result
  schema or the CLI surface): open an issue or a discussion first. We can help
  you decide whether the work is a good candidate for merging and how to split
  it before you invest time in it.

All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Never submit personal data, including real genetic or health data

empiROAR is used on biobank-scale human genetic data. Anything posted to this
repository — issues, pull requests, comments, commits, attachments, logs,
screenshots, notebooks — is public and is copied, cached and indexed outside
our control the moment it is posted. Deleting it later does not undo that.

**Do not submit any of the following, in any form:**

- Genotype, sequence or imputation data from real people (for example PLINK
  `.bed/.bim/.fam`, PGEN, BGEN, VCF/BCF, BAM/CRAM, FASTQ), including small
  slices of a real dataset.
- Phenotypes, covariates, sample or participant IDs, or any other individual-
  level data from a real cohort, biobank, clinical study or patient population.
- Per-sample outputs (offsets, PCs, kinship estimates, QC metrics) or results
  derived from restricted-access datasets whose terms forbid redistribution.
- Data use agreement–protected identifiers such as bucket paths, project IDs or
  workspace names tied to a controlled-access resource.
- Any other personal data, whether or not it is genetic or health data.

**Use synthetic data instead.** Test fixtures and reproductions must be
generated, for example with a short script that simulates genotypes and
phenotypes, or with an msprime/tskit simulation. Commit the generating script
alongside small fixtures rather than large binary files. When reporting a bug,
describe the shape of the input (sample count, variant count, missingness,
phenotype type) instead of attaching it; if a reproduction needs data, simulate
it.

An automated check flags pull requests that add or change genotype-format files
or files over 1 MiB, and a maintainer must review those files before the pull
request can merge. Maintainers will close, and if necessary remove, any
contribution that appears to contain real individual-level data.

### If you posted sensitive data by accident

Do not try to fix it with a follow-up commit or by editing the issue — the
original stays in the history and in GitHub's caches. Instead, report it
privately as soon as possible through GitHub's **Report a vulnerability** form
under this repository's **Security** tab (see [SECURITY.md](SECURITY.md)).
Include links to the affected issue, pull request or commit. Do not repost the
data in the report. The maintainers will remove the content, ask GitHub to
purge cached copies where needed, and follow up with you.

## Development setup

Install from source following the
[installation guide](docs/getting-started/installing-from-source.md) (Linux with MKL,
macOS with OpenBLAS). The repository uses [`just`](https://github.com/casey/just)
as a task runner and [`uv`](https://docs.astral.sh/uv/) for Python.

| Task | Command |
| ---- | ------- |
| Build (debug) | `just build` or `cargo build` |
| Rust tests | `just test` or `cargo test` |
| Lint | `cargo fmt --check`, `cargo clippy` |
| Python bindings (editable dev build) | `just py-dev` |
| Python tests | `just py-test` |
| Python type checks | `just py-pyright` |
| Python formatting | `just py-format` |
| Serve the docs site locally | `just serve-docs` |

`just py-test` also needs a Java runtime (JDK 17, 21 or 25, matching what the locked
pyspark release supports; CI uses 21) on `PATH` or via `JAVA_HOME`. The PySpark
integration tests in `python/empiroar/tests/test_pyspark_integration.py` start a local
Spark session and error with `JAVA_GATEWAY_EXITED` without one.

Run `just install-hooks` once after cloning to enable the repository's git
hooks.

Some areas have extra rules:

- **CLI arguments and Python bindings.** The PyO3 config projections, `.pyi`
  stubs and argv renderers are generated from the clap definitions. Never edit
  generated files by hand; change the definition and run
  `cargo xtask codegen`. See [`xtask/README.md`](xtask/README.md).
- **Result schemas.** A change to a GWAS or WGR result schema must keep the
  Rust schema and the Python dataclasses aligned
  (`python/empiroar/tests/test_schema_alignment.py`).
- **Numerical changes.** Changes to statistics or file-format handling should
  be validated against the relevant reference oracle.
- **Dependencies.** New dependencies must use a license compatible with the
  project's MIT license; CI runs a license check on every pull request.

## Pull requests

- Keep a pull request focused on a single change. Split unrelated changes into
  separate pull requests.
- Rebase onto the latest `main` before opening the pull request.
- Fill in the pull request template: what the change does, why, and how you
  verified it (commands and results).
- Add or update tests for behavior changes, and update the user docs under
  `docs/` when a command, flag or output changes.
- All CI checks must pass and at least one maintainer must approve before a
  pull request is merged. A maintainer will be assigned to review.
- Sign off every commit (see below). A CI check fails pull requests from forks
  that contain a commit, other than a merge commit, without a sign-off matching
  the commit author's email.

## Developer Certificate of Origin

empiROAR uses the [Developer Certificate of Origin](https://developercertificate.org/)
(DCO) 1.1 instead of a contributor license agreement. By signing off a commit
you certify that you wrote the change, or otherwise have the right to submit it
under the project's open-source license, as set out in the DCO text:

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

By signing off on a code commit, you represent and warrant that you have all
rights, consents, permissions, and authorizations and have provided all notices
and disclosures necessary to submit the contribution as described in the
Developer Certificate of Origin, including any required permissions from your
employer or other applicable entities, and that your commit contains no personal
data. You also agree to indemnify Empirico from third-party claims arising from
a violation of this certification.

**Reminder: do not include personal data, including any real genetic or health
data, in any submission.** See
[Never submit personal data, including real genetic or health data](#never-submit-personal-data-including-real-genetic-or-health-data).

To sign off, add a `Signed-off-by` trailer with your real name and an email
address you can be reached at. Git does this for you with `-s`:

```bash
git commit -s -m "Fix off-by-one in LD window bounds"
```

which produces:

```text
Signed-off-by: Jane Doe <jane.doe@example.com>
```

To sign off commits you have already made on a branch, run
`git rebase --signoff main` and force-push the branch.

## Releases (maintainers)

Before tagging a release:

- Move the entries in [CHANGELOG.md](CHANGELOG.md) from `Unreleased` to the new
  version and date. The changelog is the source for the GitHub release notes;
  the repository does not generate them.
- Update `version` in [CITATION.cff](CITATION.cff) and set its `date-released`.
  Check that the `authors` and the `preferred-citation` are current.

## License

empiROAR is released under the [MIT License](LICENSE). By contributing, you
agree that your contributions are licensed under the same terms. You keep the
copyright to your contributions; the project's git history records who
contributed what.
