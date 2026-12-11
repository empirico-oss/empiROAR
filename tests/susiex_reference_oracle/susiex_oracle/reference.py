"""Build, run and parse the SuSiEx reference binary.

The shipped `bin_static/SuSiEx` is Linux x86-64 only, so on any other host
the binary is compiled from the pinned source. Upstream's Makefile builds
`model.cpp` without optimization; the build here uses `-O3` with
`-ffp-contract=off`, which keeps clang from fusing multiply-adds on arm64 and
so preserves the IEEE semantics the unoptimized upstream objects have (no
`-ffast-math` anywhere).

The reference always runs single-threaded: its single-effect regression
accumulates per-variant log Bayes factors under `omp critical`, so with more
than one thread the summation order, and the last bits of every result,
depend on scheduling.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field

SUSIEX_REPO = "https://github.com/getian107/SuSiEx"
SUSIEX_COMMIT = "1db2f5838a55f9af8595626a0a01f88940bb502f"
"""The revision the port was written against; a different checkout is
refused rather than compared."""

SUSIEX_ENV = "SUSIEX"
"""A prebuilt binary, used as is."""

SUSIEX_SRC_ENV = "SUSIEX_SRC"
"""A SuSiEx checkout to compile from (default `~/repos/SuSiEx`)."""

LIBOMP_ENV = "LIBOMP_PREFIX"


class ReferenceUnavailable(Exception):
    """No usable SuSiEx binary on this host; the run reports a skip."""


def _git_head(src: str) -> str | None:
    done = subprocess.run(
        ["git", "-C", src, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def _libomp_flags() -> list[str]:
    if platform.system() != "Darwin":
        return ["-fopenmp"]
    prefix = os.environ.get(LIBOMP_ENV)
    if not prefix:
        for candidate in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
            if os.path.isdir(candidate):
                prefix = candidate
                break
    if not prefix:
        raise ReferenceUnavailable(
            f"libomp not found (brew install libomp, or set {LIBOMP_ENV})"
        )
    return [
        "-Xpreprocessor",
        "-fopenmp",
        f"-I{prefix}/include",
        f"-L{prefix}/lib",
        "-lomp",
    ]


def locate_or_build(work_dir: str) -> str:
    """Path to a SuSiEx binary at `SUSIEX_COMMIT`, building it if needed."""
    prebuilt = os.environ.get(SUSIEX_ENV)
    if prebuilt:
        if not os.access(prebuilt, os.X_OK):
            raise ReferenceUnavailable(f"{SUSIEX_ENV}={prebuilt} is not executable")
        return prebuilt

    src = os.environ.get(SUSIEX_SRC_ENV) or os.path.expanduser("~/repos/SuSiEx")
    if not os.path.isdir(os.path.join(src, "src")):
        raise ReferenceUnavailable(
            f"no SuSiEx checkout at {src} (git clone {SUSIEX_REPO}, or set "
            f"{SUSIEX_SRC_ENV} / {SUSIEX_ENV})"
        )
    head = _git_head(src)
    if head != SUSIEX_COMMIT:
        raise ReferenceUnavailable(
            f"{src} is at {head}, the port was validated against {SUSIEX_COMMIT}"
        )

    out = os.path.join(work_dir, "SuSiEx")
    if os.path.exists(out):
        return out
    os.makedirs(work_dir, exist_ok=True)
    compiler = os.environ.get("CXX") or (
        "clang++" if platform.system() == "Darwin" else "g++"
    )
    sources = [
        os.path.join(src, "src", f) for f in ("main.cpp", "data.cpp", "model.cpp")
    ]
    command = [
        compiler,
        "-O3",
        "-ffp-contract=off",
        "-std=c++11",
        *sources,
        *_libomp_flags(),
        "-o",
        out,
    ]
    print(f"Building SuSiEx {SUSIEX_COMMIT[:7]} from {src}...")
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()
        raise ReferenceUnavailable(
            f"SuSiEx build failed: {tail[-1] if tail else 'no output'}"
        )
    return out


@dataclass
class ReferenceCredibleSet:
    cs_id: int
    length: int
    purity: float
    max_pip_snp: str
    max_pip: float
    posthoc: list[float] | None
    members: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Variant ID to (`CS_PIP`, `OVRL_PIP`)."""


@dataclass
class ReferenceResult:
    status: str
    """`converged`, `FAIL` or `NULL` (converged, no credible set kept)."""
    n_sig: int
    iterations: int
    credible_sets: list[ReferenceCredibleSet]
    snp: dict[str, list[tuple[float, list[float]]]]
    """Variant ID to one (alpha, per-ancestry log BF) entry per kept set."""


_FIT = re.compile(r"fit SuSiEx model with (\d+) signals")
_ITER = re.compile(r"--- iter-(\d+) ---")


def _final_fit(stdout: str) -> tuple[int, int]:
    """(L, iterations) of the last fit in the reference's progress log."""
    n_sig, iterations = 0, 0
    for line in stdout.splitlines():
        if m := _FIT.search(line):
            n_sig, iterations = int(m.group(1)), 0
        elif m := _ITER.search(line):
            iterations = int(m.group(1))
    return n_sig, iterations


def run_reference(
    binary: str, region_dir: str, params: dict[str, str], out_name: str = "ref"
) -> ReferenceResult:
    """Run SuSiEx on one exported region and parse its three outputs.

    `params` are the tuning flags (`--n_sig`, `--mult-step`, ...); the input
    flags come from the export's `manifest.json`.
    """
    with open(os.path.join(region_dir, "manifest.json")) as fh:
        manifest = json.load(fh)
    command = [binary]
    for flag, value in {**manifest["susiex_args"], **params}.items():
        command += [flag, str(value)]
    # Required by the argument parser, never read when precomputed LD exists.
    command += ["--out_dir", ".", "--out_name", out_name, "--plink", "unused"]
    command += ["--threads", "1"]
    done = subprocess.run(
        command, cwd=region_dir, capture_output=True, text=True, check=False
    )
    with open(os.path.join(region_dir, f"{out_name}.stdout"), "w") as fh:
        fh.write(done.stdout)
        fh.write(done.stderr)
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()
        raise RuntimeError(
            f"SuSiEx exited {done.returncode} in {region_dir}: "
            f"{tail[-1] if tail else 'no output'}"
        )
    n_sig, iterations = _final_fit(done.stdout)
    return parse_outputs(region_dir, out_name, n_sig, iterations)


def parse_outputs(
    region_dir: str, out_name: str, n_sig: int, iterations: int
) -> ReferenceResult:
    def lines(ext: str) -> list[str]:
        with open(os.path.join(region_dir, f"{out_name}.{ext}")) as fh:
            return [line.rstrip("\n") for line in fh if line.strip()]

    summary = lines("summary")[1:]
    if summary[0] in ("FAIL", "NULL"):
        status = "FAIL" if summary[0] == "FAIL" else "NULL"
        return ReferenceResult(status, n_sig, iterations, [], _parse_snp(lines("snp")))

    header = summary[0].split("\t")
    col = {name: i for i, name in enumerate(header)}
    posthoc_cols = [
        i for i, name in enumerate(header) if name.startswith("POST-HOC_PROB_POP")
    ]
    sets: dict[int, ReferenceCredibleSet] = {}
    for row in summary[1:]:
        cells = row.split("\t")
        cs_id = int(cells[col["CS_ID"]])
        sets[cs_id] = ReferenceCredibleSet(
            cs_id=cs_id,
            length=int(cells[col["CS_LENGTH"]]),
            purity=float(cells[col["CS_PURITY"]]),
            max_pip_snp=cells[col["MAX_PIP_SNP"]],
            max_pip=float(cells[col["MAX_PIP"]]),
            posthoc=[float(cells[i]) for i in posthoc_cols] or None,
        )
    cs = lines("cs")
    ccol = {name: i for i, name in enumerate(cs[0].split("\t"))}
    for row in cs[1:]:
        cells = row.split("\t")
        sets[int(cells[ccol["CS_ID"]])].members[cells[ccol["SNP"]]] = (
            float(cells[ccol["CS_PIP"]]),
            float(cells[ccol["OVRL_PIP"]]),
        )
    return ReferenceResult(
        "converged",
        n_sig,
        iterations,
        [sets[i] for i in sorted(sets)],
        _parse_snp(lines("snp")),
    )


def _parse_snp(rows: list[str]) -> dict[str, list[tuple[float, list[float]]]]:
    """`.snp` keyed by ID; the default `key_by` writes `BP`, `SNP` first."""
    header = rows[0].split("\t")
    n_cs = sum(1 for name in header if name.startswith("PIP(CS"))
    k = (len(header) - 2 - n_cs) // n_cs if n_cs else 0
    out: dict[str, list[tuple[float, list[float]]]] = {}
    for row in rows[1:]:
        cells = row.split("\t")
        values = [float(v) for v in cells[2:]]
        out[cells[1]] = [
            (values[c * (k + 1)], values[c * (k + 1) + 1 : (c + 1) * (k + 1)])
            for c in range(n_cs)
        ]
    return out
