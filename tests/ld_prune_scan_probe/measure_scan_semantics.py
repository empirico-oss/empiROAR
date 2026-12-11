#!/usr/bin/env python3
"""Establish `--indep-pairwise` scan semantics by observing PLINK, not by reading it.

## Why this exists

`crates/empiroar-ld/src/ld_prune/sweep.rs` documents a *resume cursor*: each
scanner remembers how far it has conclusively walked, that cursor survives both
the fixpoint passes and the window slides, and it advances only when a partner
dies or the window is cleared. Those rules are not in any PLINK manual, and they
are not implied by "drop one of every correlated pair" -- yet empiroar needs them
to reproduce the `plink --indep-pairwise` kept set, which it does at Jaccard
1.000000 on chr21 in both count and kb mode.

That raises a fair question: how would anyone know to write that loop? This
script is the answer, checked in so it is re-derivable rather than taken on
trust. It shows the rules are **observable** -- they follow from PLINK's own
output on a fixture built to make two candidate algorithms disagree.

## Why measured rather than read

Permitted reference sources are published docs, `--help`, and observed binary output. The scan semantics are established
the way any other black-box property is: construct inputs that vary one thing,
and observe what the tool does.

Reading another implementation would also be the *weaker* method. It tells you
what one version does; it does not tell you which parts of that behaviour your
output actually depends on. The fixtures below do, because they fail loudly if
they stop discriminating.

## Method

Two candidate algorithms are implemented here, in Python, from the behaviour
spec in `sweep.rs` and from the obvious alternative -- deliberately not by
calling into the Rust, since routing both through the code under test would let
one shared misunderstanding satisfy both:

- `model_eager_all_pairs`: the natural first implementation. Walk in-window
  pairs in order and remove the lower-MAF side of each that is still live. Every
  pair gets evaluated the moment both endpoints are alive.
- `model_cursor_sweep`: the resume-cursor rules as `sweep.rs` states them.

The `cursor_vs_eager` fixture is built so these two produce *different* kept
sets, which makes PLINK's output decisive rather than merely consistent. Its
shape, in scan order, with edges `X-Z`, `X-Y`, `Y-W` and MAFs `W > Y > X > Z`:

    seq  0    1    2    3
         X    Z    Y    W
         |____|    |____|      X-Z edge, Y-W edge
         |_________|           X-Y edge

- **Eager** evaluates `X-Z` (Z dies, X has higher MAF), then `X-Y` while both
  are live -- Y outranks X, so **X dies** -- then `Y-W`, so Y dies too. Kept:
  `{W}`.
- **Cursor** has X remove Z and stop, because a scanner makes at most one
  removal per pass. Y meanwhile loses to W in the same pass. When X resumes in
  pass 2 its next partner Y is already dead, so the `X-Y` pair is never decided
  and **X survives**. Kept: `{X, W}`.

The disagreement is the whole point, so the script asserts it before consulting
PLINK. Additional fixtures where the two models coincide pin pair-level rules
the kept set can still show: an r² that lands exactly on the threshold is not
a conflict, and an equal-MAF conflict drops the later variant. `control_agree`
is a mutually correlated triple both models keep the same way, so "cursor
matches PLINK" cannot be an artefact of a probe that only ever builds cases
the cursor wins.

Carriers are specified as sample intervals so each overlap -- and therefore
each r² -- is readable off the page.

## Usage

    tests/end_to_end_tests/scripts/install_plink1.9.sh
    python3 tests/ld_prune_scan_probe/measure_scan_semantics.py

Exits non-zero if PLINK contradicts the cursor model, or if a fixture stops
discriminating. Reports SKIPPED and exits non-zero if no `plink` is found,
because a silent skip is indistinguishable from a pass; pass
`--allow-skip` when that is what you want.

This probe covers the scan rules *as a bundle*, which is what PLINK's output can
speak to: the kept set is the only observable, so it can only distinguish
algorithms, not individual clauses. The per-clause behaviour is pinned by the
unit tests in `sweep.rs` (which script the pair probe directly).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)

#: Where `install_plink1.9.sh` puts the binary.
VENDORED_PLINK = os.path.join(
    REPO_ROOT, "tests", "end_to_end_tests", "external_bins", "plink1.9", "plink"
)

#: r² threshold used for every fixture. Any value works; 0.2 matches the
#: threshold the e2e harness uses for its own PLINK comparison.
R2_THRESHOLD = 0.2

#: Variant-count window passed to PLINK. Comfortably larger than any fixture
#: here, so window edges are never what a disagreement is about. empiroar's
#: equivalent `--window-variants` is one less.
PLINK_WINDOW = 10


# --------------------------------------------------------------------------
# r², MAF, and the two candidate algorithms. Written against the behaviour
# spec rather than against the Rust, so agreement here means two independent
# readings agree.
# --------------------------------------------------------------------------


def maf(dosages: list[int], n_samples: int) -> float:
    """Minor allele frequency of a 0/1-dosage variant over `n_samples` diploids."""
    alt = sum(dosages)
    freq = alt / (2 * n_samples)
    return min(freq, 1.0 - freq)


def pearson_r2(x: list[int], y: list[int]) -> float:
    """Squared Pearson correlation of two dosage vectors.

    The same quantity `--indep-pairwise` selects on. Written out longhand
    rather than reusing a stats package so the arithmetic is inspectable.
    """
    n = len(x)
    sx, sy = sum(x), sum(y)
    sxy = sum(a * b for a, b in zip(x, y))
    sxx = sum(a * a for a in x)
    syy = sum(b * b for b in y)
    cov = n * sxy - sx * sy
    var_x = n * sxx - sx * sx
    var_y = n * syy - sy * sy
    if var_x == 0 or var_y == 0:
        return 0.0
    return (cov * cov) / (var_x * var_y)


def r2_matrix(dosages: list[list[int]]) -> list[list[float]]:
    m = len(dosages)
    out = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            out[i][j] = out[j][i] = pearson_r2(dosages[i], dosages[j])
    return out


def _loser(scanner: int, partner: int, mafs: list[float]) -> int:
    """Which of a conflicting pair is removed: keep higher MAF, ties drop the later.

    `scanner` is the earlier seq. Observable from `.prune.in` on a fixture with
    known MAFs, and the one rule both candidate models share.
    """
    return scanner if mafs[partner] > mafs[scanner] else partner


def model_eager_all_pairs(
    mafs: list[float], r2s: list[list[float]], threshold: float, window: int
) -> set[int]:
    """The natural first implementation: decide every pair as soon as both are live.

    Walks in-window pairs in ascending order and removes the lower-MAF side of
    each conflict. No memory of how far a variant has been compared.
    """
    n = len(mafs)
    alive = [True] * n
    for i in range(n):
        for j in range(i + 1, min(i + window + 1, n)):
            if not alive[i]:
                break
            if not alive[j] or r2s[i][j] <= threshold:
                continue
            alive[_loser(i, j, mafs)] = False
    return {i for i, a in enumerate(alive) if a}


def model_cursor_sweep(
    mafs: list[float], r2s: list[list[float]], threshold: float, window: int
) -> set[int]:
    """The resume-cursor rules, transcribed from the `sweep.rs` behaviour spec.

    Every QC-passing seq is a window origin; at each origin, pass over the live
    scanners until a pass removes nobody; each scanner resumes from a monotonic
    cursor and makes at most one removal per pass; the cursor advances only on a
    partner's death or on clearing the window, never past a below-threshold pair.
    """
    n = len(mafs)
    alive = [True] * n
    resume = [s + 1 for s in range(n)]

    for origin in range(n):
        right = min(origin + window, n - 1)
        if right <= origin:
            continue
        while True:
            removed_any = False
            for scanner in range(origin, right):
                if not alive[scanner] or resume[scanner] > right:
                    continue
                hit = None
                for partner in range(resume[scanner], right + 1):
                    # A dead partner or a weak pair is skipped inside the walk
                    # and must NOT move the cursor.
                    if not alive[partner] or r2s[scanner][partner] <= threshold:
                        continue
                    hit = partner
                    break
                if hit is None:
                    resume[scanner] = max(resume[scanner], right + 1)
                    continue
                loser = _loser(scanner, hit, mafs)
                alive[loser] = False
                if loser == hit:
                    resume[scanner] = hit + 1
                removed_any = True
            if not removed_any:
                break
    return {i for i, a in enumerate(alive) if a}


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Fixture:
    name: str
    n_samples: int
    variant_ids: list[str]
    positions: list[int]
    dosages: list[list[int]]
    #: True when the two models are required to disagree on this fixture.
    must_discriminate: bool


#: A variant's carriers, as half-open sample intervals. Intervals rather than a
#: random draw because every pairwise overlap -- and therefore every r² -- has to
#: hit a specific side of the threshold. Independent random sets correlate at
#: r² ≈ 0, so a search would never find an above-threshold pair; overlap has to
#: be built deliberately. Stating it as intervals also makes each overlap
#: readable off the page and keeps the fixture free of any seed.
Carriers = list[tuple[int, int]]


def _dosages_from_intervals(n_samples: int, spec: list[Carriers]) -> list[list[int]]:
    out: list[list[int]] = []
    for intervals in spec:
        vec = [0] * n_samples
        for lo, hi in intervals:
            for sample in range(lo, hi):
                vec[sample] = 1
        out.append(vec)
    return out


def build_cursor_vs_eager() -> Fixture:
    """Four variants on which the eager and cursor models must disagree.

    Scan order is `X, Z, Y, W`. Carrier counts 100 / 80 / 120 / 160 over 400
    samples put the MAFs at 0.125 / 0.100 / 0.150 / 0.200, i.e. in the order
    `W > Y > X > Z`, so X outranks Z, Y outranks X, and W outranks Y. The
    overlaps make exactly three pairs exceed the threshold -- `X-Z` at 0.333,
    `X-Y` at 0.321, `Y-W` at 0.335 -- while `X-W` (0.031), `Z-Y` (0.023) and
    `Z-W` (0.002) stay well below it.

    Eager decides `X-Y` in its first sweep, while both are still live, and kills
    X. The cursor model has X stop after removing Z, because a scanner makes at
    most one removal per pass; Y loses to W in that same pass; so when X resumes
    the `X-Y` pair is never decided and X survives.
    """
    n_samples = 400
    return Fixture(
        name="cursor_vs_eager",
        n_samples=n_samples,
        variant_ids=["v_X", "v_Z", "v_Y", "v_W"],
        positions=[1000, 2000, 3000, 4000],
        dosages=_dosages_from_intervals(
            n_samples,
            [
                [(0, 100)],  # X
                [(40, 120)],  # Z: 60 shared with X
                [(0, 75), (200, 245)],  # Y: 75 with X, 35 with Z
                [(20, 75), (120, 180), (200, 245)],  # W: 100 with Y, 55 with X
            ],
        ),
        must_discriminate=True,
    )


def build_control_agree() -> Fixture:
    """Three mutually correlated variants, where every sane algorithm agrees.

    One clique has a single highest-MAF member and it survives under any
    evaluation order, so both models keep `c_hi` alone. Present so that "cursor
    matches PLINK" on the fixture above cannot be read as an artefact of a probe
    that only ever builds cases the cursor wins.
    """
    n_samples = 400
    return Fixture(
        name="control_agree",
        n_samples=n_samples,
        variant_ids=["c_lo", "c_mid", "c_hi"],
        positions=[1000, 2000, 3000],
        dosages=_dosages_from_intervals(
            n_samples,
            [
                [(0, 120)],  # c_lo
                [(0, 110), (200, 230)],  # c_mid
                [(0, 105), (200, 230), (300, 325)],  # c_hi
            ],
        ),
        must_discriminate=False,
    )


def build_threshold_tie() -> Fixture:
    """Two variants whose Pearson r² is exactly the threshold, so they must both live.

    n=30, carrier counts 5 and 6, overlap 3 gives r² = 3600/(125*144) = 0.2
    exactly in the unphased Pearson the scan selects on. Both models treat
    `r² == threshold` as below it (not a conflict). If the binary pruned one,
    the threshold would be `>=` rather than `>`, and `pair_rule` would need
    revisiting.
    """
    n_samples = 30
    return Fixture(
        name="threshold_tie",
        n_samples=n_samples,
        variant_ids=["t_lo", "t_hi"],
        positions=[1000, 2000],
        dosages=_dosages_from_intervals(
            n_samples,
            [
                [(0, 5)],  # 5 carriers
                [(2, 8)],  # 6 carriers, overlap 3
            ],
        ),
        must_discriminate=False,
    )


def build_equal_maf_later_dies() -> Fixture:
    """Equal-MAF conflict: both models, and the binary, must drop the later variant.

    Same carrier count so MAFs are identical; overlap puts r² well above the
    threshold. The pair rule is keep-higher-MAF, and on a tie keep the earlier
    seq -- visible in `.prune.in` without any scan-order subtlety.
    """
    n_samples = 200
    return Fixture(
        name="equal_maf_later_dies",
        n_samples=n_samples,
        variant_ids=["e_early", "e_later"],
        positions=[1000, 2000],
        dosages=_dosages_from_intervals(
            n_samples,
            [
                [(0, 40)],
                [(10, 50)],
            ],
        ),
        must_discriminate=False,
    )


# --------------------------------------------------------------------------
# PLINK
# --------------------------------------------------------------------------


def write_plink_fileset(fixture: Fixture, prefix: str) -> None:
    """Write a `.ped`/`.map` pair. Dosage 0 is `A A`, dosage 1 is `A T`.

    With every carrier count below half the cohort, `T` is the minor allele of
    every variant, so PLINK's MAF is the carrier count over `2N` and the MAF
    order is the carrier-count order.
    """
    with open(f"{prefix}.map", "w", encoding="utf-8") as handle:
        for vid, pos in zip(fixture.variant_ids, fixture.positions):
            handle.write(f"1\t{vid}\t0\t{pos}\n")

    with open(f"{prefix}.ped", "w", encoding="utf-8") as handle:
        for sample in range(fixture.n_samples):
            calls = " ".join(
                "A T" if variant[sample] else "A A" for variant in fixture.dosages
            )
            handle.write(f"FAM{sample}\tIID{sample}\t0\t0\t0\t-9\t{calls}\n")


def find_plink(explicit: str | None) -> str | None:
    for candidate in (explicit, os.environ.get("PLINK"), VENDORED_PLINK):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("plink")


def run_plink(plink: str, fixture: Fixture, workdir: str) -> set[int]:
    """Return the kept seqs from PLINK's `.prune.in`, in fixture seq space."""
    prefix = os.path.join(workdir, fixture.name)
    write_plink_fileset(fixture, prefix)
    out = os.path.join(workdir, f"{fixture.name}.out")
    proc = subprocess.run(
        [
            plink,
            "--file",
            prefix,
            "--indep-pairwise",
            str(PLINK_WINDOW),
            "1",
            str(R2_THRESHOLD),
            "--out",
            out,
            "--allow-no-sex",
            "--allow-extra-chr",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    prune_in = f"{out}.prune.in"
    if proc.returncode != 0 or not os.path.exists(prune_in):
        raise RuntimeError(
            f"plink failed on {fixture.name} (rc={proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    with open(prune_in, encoding="utf-8") as handle:
        kept_ids = {line.strip() for line in handle if line.strip()}
    index = {vid: seq for seq, vid in enumerate(fixture.variant_ids)}
    unknown = kept_ids - set(index)
    if unknown:
        raise RuntimeError(
            f"plink named variants not in the fixture: {sorted(unknown)}"
        )
    return {index[vid] for vid in kept_ids}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def describe(fixture: Fixture) -> tuple[list[float], list[list[float]]]:
    mafs = [maf(d, fixture.n_samples) for d in fixture.dosages]
    return mafs, r2_matrix(fixture.dosages)


def render(fixture: Fixture, seqs: set[int]) -> str:
    return "{" + ", ".join(fixture.variant_ids[s] for s in sorted(seqs)) + "}"


def report_fixture(fixture: Fixture, mafs: list[float], r2s: list[list[float]]) -> None:
    print(f"\n=== {fixture.name} ({fixture.n_samples} samples) ===")
    print("  variant   MAF      r2 vs later variants")
    for i, vid in enumerate(fixture.variant_ids):
        later = "  ".join(
            f"{fixture.variant_ids[j]}={r2s[i][j]:.4f}"
            f"{'*' if r2s[i][j] > R2_THRESHOLD else ' '}"
            for j in range(i + 1, len(fixture.variant_ids))
        )
        print(f"  {vid:<9} {mafs[i]:.4f}   {later}")
    print(f"  (* = above the r2 threshold {R2_THRESHOLD})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plink", help="path to a PLINK 1.9 binary")
    parser.add_argument("--workdir", help="keep the fileset here instead of a temp dir")
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="exit zero when no plink binary was found",
    )
    args = parser.parse_args()

    fixtures = [
        build_cursor_vs_eager(),
        build_control_agree(),
        build_threshold_tie(),
        build_equal_maf_later_dies(),
    ]
    window = PLINK_WINDOW - 1  # empiroar-style max separation

    # Model check: the models, with no external tool involved. A fixture that has
    # stopped discriminating is a broken probe, so this fails before PLINK is
    # ever consulted.
    predictions: dict[str, tuple[set[int], set[int]]] = {}
    for fixture in fixtures:
        mafs, r2s = describe(fixture)
        report_fixture(fixture, mafs, r2s)
        eager = model_eager_all_pairs(mafs, r2s, R2_THRESHOLD, window)
        cursor = model_cursor_sweep(mafs, r2s, R2_THRESHOLD, window)
        predictions[fixture.name] = (eager, cursor)
        print(f"  eager  model keeps {render(fixture, eager)}")
        print(f"  cursor model keeps {render(fixture, cursor)}")
        if fixture.name == "threshold_tie":
            achieved = r2s[0][1]
            if achieved != R2_THRESHOLD:
                print(
                    f"  FAIL: {fixture.name} r2 is {achieved}, not exactly "
                    f"{R2_THRESHOLD}, so it cannot test the threshold boundary",
                    file=sys.stderr,
                )
                return 1
        if fixture.name == "equal_maf_later_dies":
            if mafs[0] != mafs[1]:
                print(
                    f"  FAIL: {fixture.name} MAFs {mafs[0]} vs {mafs[1]} are not equal",
                    file=sys.stderr,
                )
                return 1
        if fixture.must_discriminate and eager == cursor:
            print(
                f"  FAIL: {fixture.name} does not separate the two models, so "
                "PLINK's output on it cannot decide between them",
                file=sys.stderr,
            )
            return 1
        if not fixture.must_discriminate and eager != cursor:
            print(
                f"  FAIL: {fixture.name} is meant to be a case where the models "
                "agree, but they do not",
                file=sys.stderr,
            )
            return 1

    plink = find_plink(args.plink)
    if plink is None:
        print(
            "\nSKIPPED: no plink binary found. Install one with\n"
            "  tests/end_to_end_tests/scripts/install_plink1.9.sh\n"
            "or pass --plink PATH / set PLINK.",
            file=sys.stderr,
        )
        return 0 if args.allow_skip else 1

    version = subprocess.run(
        [plink, "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()
    print(f"\nplink: {plink}\n       {version or '(no --version output)'}")

    # Ask PLINK which model it agrees with.
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = args.workdir or tmp
        os.makedirs(workdir, exist_ok=True)
        for fixture in fixtures:
            eager, cursor = predictions[fixture.name]
            observed = run_plink(plink, fixture, workdir)
            print(f"\n{fixture.name}: plink keeps {render(fixture, observed)}")
            if observed == cursor and (
                observed != eager or not fixture.must_discriminate
            ):
                if observed != eager:
                    print("  OK    matches the cursor model")
                else:
                    print("  OK    matches both models")
            elif observed == eager:
                print(
                    "  FAIL  matches the EAGER model -- the resume cursor is not "
                    "what this PLINK does, and sweep.rs needs revisiting",
                    file=sys.stderr,
                )
                failures += 1
            else:
                print(
                    f"  FAIL  matches neither model "
                    f"(eager {render(fixture, eager)}, cursor {render(fixture, cursor)})",
                    file=sys.stderr,
                )
                failures += 1

    print()
    if failures:
        print(f"{failures} fixture(s) disagreed with the cursor model", file=sys.stderr)
        return 1
    print(
        "PLINK's kept sets select the resume-cursor model over the eager one.\n"
        "The scan semantics in sweep.rs are established by observation."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
