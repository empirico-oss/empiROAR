"""Independent references and empiroar/PLINK runners for the signed-D' gates.

Everything empiroar computes internally for the signed gates is reproduced here
straight from the fixture genotype matrix, so the end-to-end assertions compare
against an orthogonal implementation:

  * ``variant_freq``              -> per-locus original-ALT allele frequency
                                     (AAF) and from it MAF and which allele is
                                     minor over the analyzed samples.
  * ``composite_r2_dprime_sign``  -> composite (Weir) r2, |D'|, and the
                                     ALT-referenced covariance sign.
  * ``minor_referenced_sign``     -> re-references the ALT sign to the minor
                                     allele at each locus (mirrors Rust
                                     ``LdSign::minor_referenced``: XOR of the two
                                     per-locus ``alt_af > 0.5`` flips).

The key convention this suite pins down after the ALT-centric fix: the oracle is
computed on the **original-ALT** PLINK dosages (``chr:pos:ref:alt``), *not* the
minor-encoded storage that ``empiroar convert`` writes. ``empiroar ld`` decodes
the composite covariance sign back to the original ALT before reporting, so:

  * ``dprime_signed`` / ``r_signed`` and the ``--window-dprime-signed`` gate are
    original-ALT-referenced (``alt_sign``), and
  * ``--window-dprime-minor`` references the minor allele of the analyzed subset
    (``minor_sign``), which diverges from the signed gate on any ALT-major
    (REF-minor) locus.

The r2 reference is additionally cross-checked against PLINK 2.0
``--r2-unphased`` (the composite estimator that matches empiroar), giving an
external anchor for the AAF-derived numbers too.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[5]

Pair = tuple[str, str]


def _canon(a: str, b: str) -> Pair:
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class VariantFreq:
    """Independently-computed frequency summary for one variant."""

    variant_id: str
    alt_freq: float
    maf: float
    alt_is_minor: bool

    @property
    def minor_allele(self) -> str:
        """Return the minor allele (REF or ALT) parsed from ``chr:pos:ref:alt``."""
        _, _, ref, alt = self.variant_id.split(":")
        return alt if self.alt_is_minor else ref


@dataclass(frozen=True)
class SignedPair:
    """Independent composite reference for one pair, both sign conventions."""

    left: str
    right: str
    r2: float
    dprime: float  # |D'| in [0, 1]
    alt_sign: int  # +1 / -1 / 0  (ALT-referenced covariance direction)
    minor_sign: int  # +1 / -1 / 0  (minor-allele referenced)

    @property
    def key(self) -> Pair:
        return _canon(self.left, self.right)

    @property
    def dprime_signed_alt(self) -> float:
        return self.alt_sign * self.dprime

    @property
    def dprime_signed_minor(self) -> float:
        return self.minor_sign * self.dprime


def find_plink2() -> str:
    """Locate a PLINK 2.0 binary: $PLINK2, then tools/bin/plink2, then PATH."""
    env = os.environ.get("PLINK2")
    if env and Path(env).is_file():
        return env
    bundled = _REPO_ROOT / "tools" / "bin" / "plink2"
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("plink2")
    if found:
        return found
    raise RuntimeError(
        "PLINK 2.0 not found. Set $PLINK2, or place it at tools/bin/plink2, or add it to PATH."
    )


def find_empiroar() -> str:
    """Locate the empiroar CLI: $EMPIROAR_BIN, then target/debug/empiroar."""
    env = os.environ.get("EMPIROAR_BIN")
    if env and Path(env).is_file():
        return env
    debug = _REPO_ROOT / "target" / "debug" / "empiroar"
    if debug.is_file():
        return str(debug)
    raise RuntimeError(
        "empiroar CLI not found. Build it (cargo build -p empiroar-cli) "
        "or set $EMPIROAR_BIN."
    )


def variant_freq(variant_id: str, dosage: np.ndarray) -> VariantFreq:
    """Independent ALT allele frequency (AAF), MAF, and minor-allele decision.

    Mirrors empiroar's ``variant_orig_alt_freq``: ``(het + 2*alt) / (2*observed)``
    over the original-ALT dosages (the oracle basis).
    On missing-free data ``observed == n_samples``. ALT is treated as the minor
    allele iff its frequency is ``<= 0.5`` (the ``0.5`` tie keeps ALT as minor,
    matching the Rust convention).
    """
    n = dosage.size
    alt_alleles = float(dosage.sum())  # sum of {0,1,2} == ALT allele count
    alt_freq = alt_alleles / (2.0 * n)
    maf = min(alt_freq, 1.0 - alt_freq)
    alt_is_minor = alt_freq <= 0.5
    return VariantFreq(
        variant_id=variant_id,
        alt_freq=alt_freq,
        maf=maf,
        alt_is_minor=alt_is_minor,
    )


def composite_r2_dprime_sign(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Composite (genotype-covariance) r2, |D'|, and ALT-referenced sign.

    Same estimator as empiroar's kernel: Pearson r2 of ALT dosages for r2, and
    Weir composite ``D = cov/(2n^2)`` normalised by the sign-dependent D_max for
    |D'|. The returned sign is ``sign(cov)`` (``+1`` / ``-1`` / ``0``), the
    ALT-referenced covariance direction empiroar carries as ``LdSign``.
    """
    n = x.size
    sx = float(x.sum())
    sy = float(y.sum())
    sxy = float((x * y).sum())
    cov_n = n * sxy - sx * sy
    var_x = n * float((x * x).sum()) - sx * sx
    var_y = n * float((y * y).sum()) - sy * sy
    denom = var_x * var_y
    r2 = min((cov_n * cov_n) / denom, 1.0) if denom > 0.0 else 0.0

    pa = sx / (2.0 * n)
    pb = sy / (2.0 * n)
    d = cov_n / (2.0 * n * n)
    if d < 0.0:
        d_max = min(pa * pb, (1.0 - pa) * (1.0 - pb))
    else:
        d_max = min(pa * (1.0 - pb), (1.0 - pa) * pb)
    dprime = min(abs(d) / d_max, 1.0) if d_max > 1e-32 else 0.0

    if denom <= 0.0 or cov_n == 0.0:
        sign = 0
    elif cov_n > 0.0:
        sign = 1
    else:
        sign = -1
    return r2, dprime, sign


def minor_referenced_sign(alt_sign: int, alt_af_a: float, alt_af_b: float) -> int:
    """Re-reference an ALT covariance sign to the minor allele at each locus.

    Mirrors Rust ``LdSign::minor_referenced``: ALT is minor iff ``alt_af <= 0.5``
    (so ``alt_af > 0.5`` is a flip); the sign inverts iff exactly one locus flips
    (XOR). ``Zero`` (degenerate) stays zero.
    """
    if alt_sign == 0:
        return 0
    flip_a = alt_af_a > 0.5
    flip_b = alt_af_b > 0.5
    return -alt_sign if (flip_a ^ flip_b) else alt_sign


def minor_encode_matrix(genotype_matrix: np.ndarray) -> np.ndarray:
    """Reproduce empiroar convert's minor-allele encoding of the genotype matrix.

    ``empiroar convert`` unconditionally re-orients every variant so the stored
    ALT allele is the *minor* allele (``MinorEncodingSource``): a variant whose
    input ALT frequency exceeds ``0.5`` has its dosage complemented (``2 - d``),
    which swaps REF/ALT so the minor allele becomes ALT. The ``0.5`` tie keeps
    the original orientation, matching ``alt_af <= 0.5`` treating ALT as minor.

    This is what a converted roar dataset physically *stores*. It is provided to
    document the storage layout and to demonstrate that, after the ALT-centric
    fix, the reported ``dprime_signed`` is **not** this encoded sign — the engine
    decodes back to the original ALT. All ALT-centric reference metrics are
    therefore computed on the raw (original-ALT) matrix, never on this one.
    """
    encoded = genotype_matrix.copy()
    n_samples = genotype_matrix.shape[1]
    for i in range(genotype_matrix.shape[0]):
        alt_freq = float(genotype_matrix[i].sum()) / (2.0 * n_samples)
        if alt_freq > 0.5:
            encoded[i] = 2 - encoded[i]
    return encoded


def build_signed_reference(
    genotype_matrix: np.ndarray,
    variant_ids: list[str],
) -> dict[Pair, SignedPair]:
    """Composite (r2, |D'|, alt_sign, minor_sign) for every variant pair.

    Pass the **original-ALT** (raw PLINK) dosage matrix. ``alt_sign`` is then the
    original-ALT-referenced covariance direction that ``empiroar ld`` reports as
    ``dprime_signed`` regardless of storage encoding, and ``minor_sign`` is the
    subset-minor-referenced direction the ``--window-dprime-minor`` gate uses.
    The two diverge on any ALT-major (REF-minor) locus, which is exactly the
    behavior guaranteed end to end on a minor-encoded (converted)
    dataset.
    """
    freqs = {
        variant_ids[i]: variant_freq(variant_ids[i], genotype_matrix[i])
        for i in range(len(variant_ids))
    }
    out: dict[Pair, SignedPair] = {}
    n_variants = genotype_matrix.shape[0]
    for i in range(n_variants):
        for j in range(i + 1, n_variants):
            vid_i, vid_j = variant_ids[i], variant_ids[j]
            r2, dprime, alt_sign = composite_r2_dprime_sign(
                genotype_matrix[i], genotype_matrix[j]
            )
            minor_sign = minor_referenced_sign(
                alt_sign, freqs[vid_i].alt_freq, freqs[vid_j].alt_freq
            )
            key = _canon(vid_i, vid_j)
            out[key] = SignedPair(
                left=key[0],
                right=key[1],
                r2=r2,
                dprime=dprime,
                alt_sign=alt_sign,
                minor_sign=minor_sign,
            )
    return out


def plink2_unphased_r2(
    plink2_bin: str,
    fixture_prefix: Path,
    out_dir: Path,
    *,
    window_kb: int,
    window_variants: int,
) -> dict[Pair, float]:
    """External composite r2 anchor: PLINK 2.0 ``--r2-unphased`` per in-window pair."""
    out_prefix = out_dir / "plink2_unphased"
    cmd = [
        plink2_bin,
        "--bfile",
        str(fixture_prefix),
        "--r2-unphased",
        "cols=id",
        "--ld-window-kb",
        str(window_kb),
        "--ld-window",
        str(window_variants),
        "--ld-window-r2",
        "0",
        "--chr",
        "1",
        "--out",
        str(out_prefix),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    vcor = _find_vcor(out_prefix)
    return _parse_vcor_r2(vcor)


def _find_vcor(out_prefix: Path) -> Path:
    for cand in (".unphased.vcor", ".vcor", ".unphased.vcor1", ".vcor1"):
        p = out_prefix.with_suffix(cand)
        if p.exists():
            return p
    matches = sorted(out_prefix.parent.glob(f"{out_prefix.name}*.vcor*"))
    if matches:
        return matches[0]
    raise RuntimeError(f"no .vcor output found for prefix {out_prefix}")


def _parse_vcor_r2(path: Path) -> dict[Pair, float]:
    lines = path.read_text().splitlines()
    header = lines[0].lstrip("#").split()
    idx = {name: i for i, name in enumerate(header)}
    id_a = idx.get("ID_A", idx.get("ID1"))
    id_b = idx.get("ID_B", idx.get("ID2"))
    r2_col = idx.get("UNPHASED_R2", idx.get("R2"))
    if id_a is None or id_b is None or r2_col is None:
        raise RuntimeError(f"PLINK2 .vcor missing ID/r2 columns; header={header}")
    out: dict[Pair, float] = {}
    for raw in lines[1:]:
        if not raw.strip():
            continue
        f = raw.split()
        out[_canon(f[id_a], f[id_b])] = float(f[r2_col])
    return out


def find_smoke_roar() -> Path | None:
    """Locate the chr21 roar dataset for the optional smoke test.

    Reads only ``$ROAR_INPUT``. Returns ``None`` (the test skips) when it is
    unset or not a directory -- this suite never downloads data.
    """
    env = os.environ.get("ROAR_INPUT")
    return Path(env) if env and Path(env).is_dir() else None


def read_roar_variant_ids(roar_dir: Path, limit: int) -> list[str]:
    """Read the first ``limit`` variant ids (``chr:pos:ref:alt``) from a roar
    dataset's parquet parts, using the authoritative ``genetic_entity_id`` /
    ``id`` column (the stored ``ref``/``alt`` columns may be placeholders)."""
    parts = sorted(roar_dir.glob("chrom=*/*.parquet")) + sorted(
        roar_dir.glob("chrom=*/**/*.parquet")
    )
    ids: list[str] = []
    for part in parts:
        pf = pq.ParquetFile(part)
        col = (
            "genetic_entity_id"
            if "genetic_entity_id" in pf.schema_arrow.names
            else "id"
        )
        chunk = pf.read(columns=[col]).to_pydict()[col]
        ids.extend(chunk)
        if len(ids) >= limit:
            break
    return ids[:limit]


def export_roar_subset_to_plink(
    empiroar_bin: str,
    roar_in: Path,
    variant_ids: list[str],
    out_prefix: Path,
    work: Path,
) -> Path:
    """Export a variant subset of a roar dataset to original-ALT PLINK1 bed/bim/fam.

    ``empiroar convert --to plink`` emits the *original* ALT coding (it decodes
    minor-encoded storage back to ALT), so the resulting dosages are the
    independent original-ALT oracle basis for the real-data smoke test.
    """
    vlist = work / "variant_list.txt"
    vlist.write_text("\n".join(variant_ids) + "\n")
    cmd = [
        empiroar_bin,
        "convert",
        "--to",
        "plink",
        "--input",
        str(roar_in),
        "--variant-list",
        str(vlist),
        "--output",
        str(out_prefix),
        "--optimize-layout=false",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_prefix


def read_plink_dosages(prefix: Path) -> tuple[list[str], np.ndarray]:
    """Read a PLINK1 bed/bim/fam trio into (variant_ids, ALT-dosage matrix).

    A1 is the ALT allele (empiroar exports A1=ALT), so the {0,1,2} genotype code
    maps to ALT dosage directly: bed 00 -> 2 (hom A1), 10 -> 1 (het), 11 -> 0
    (hom A2); 01 is missing. Returns variant ids in BIM order and a
    (n_variants, n_samples) int matrix; missing is encoded as -1.
    """
    bim = (prefix.with_suffix(".bim")).read_text().splitlines()
    variant_ids = [
        line.split("\t")[1] if "\t" in line else line.split()[1] for line in bim
    ]
    n_variants = len(variant_ids)
    fam = (prefix.with_suffix(".fam")).read_text().splitlines()
    n_samples = len([ln for ln in fam if ln.strip()])
    bytes_per_variant = (n_samples + 3) // 4
    raw = (prefix.with_suffix(".bed")).read_bytes()
    assert raw[0:3] == b"\x6c\x1b\x01", "expected variant-major PLINK1 .bed magic"
    body = raw[3:]
    # bed 2-bit codes (low sample in low bits): 00->2, 10->1, 11->0, 01->missing.
    code_to_dosage = {0b00: 2, 0b10: 1, 0b11: 0, 0b01: -1}
    matrix = np.zeros((n_variants, n_samples), dtype=np.int64)
    for v in range(n_variants):
        block = body[v * bytes_per_variant : (v + 1) * bytes_per_variant]
        for s in range(n_samples):
            byte = block[s // 4]
            code = (byte >> (2 * (s % 4))) & 0b11
            matrix[v, s] = code_to_dosage[code]
    return variant_ids, matrix


def convert_plink_to_roar(
    empiroar_bin: str, fixture_prefix: Path, roar_out: Path
) -> None:
    """Ingest the PLINK trio into a roar dataset, orienting REF/ALT from the id."""
    cmd = [
        empiroar_bin,
        "convert",
        "--from",
        "plink",
        "--bed",
        str(fixture_prefix.with_suffix(".bed")),
        "--bim",
        str(fixture_prefix.with_suffix(".bim")),
        "--fam",
        str(fixture_prefix.with_suffix(".fam")),
        "--output",
        str(roar_out),
        "--ref-from-id",
        "--optimize-layout=false",
        "--write-mode",
        "overwrite",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def run_empiroar_ld(
    empiroar_bin: str,
    roar_in: Path,
    out_parquet: Path,
    *,
    window_kb: int,
    window_variants: int,
    window_r2: float | None = None,
    window_dprime: float | None = None,
    window_dprime_minor: float | None = None,
    window_dprime_signed: float | None = None,
    extended_metrics: bool = True,
    metrics: str = "r2,dprime",
) -> Path:
    """Run `empiroar ld` with the given gates; return the output parquet path.

    Any gate left ``None`` is omitted entirely (the gates are independent and
    optional). ``extended_metrics`` adds ``r_signed`` / ``dprime_signed`` and the
    coupled-allele columns so the signed references can be checked numerically.
    """
    cmd = [
        empiroar_bin,
        "ld",
        "--genetic-data",
        str(roar_in),
        "--output",
        str(out_parquet),
        "--window-kb",
        str(window_kb),
        "--window-variants",
        str(window_variants),
        "--metrics",
        metrics,
        "--target-chromosomes",
        "chr1",
    ]
    if extended_metrics:
        cmd.append("--extended-metrics")
    # Signed gates accept negative thresholds; pass them with ``=`` so clap does
    # not mistake a leading ``-`` for the start of another flag.
    if window_r2 is not None:
        cmd += [f"--r2={window_r2}"]
    if window_dprime is not None:
        cmd += [f"--window-dprime={window_dprime}"]
    if window_dprime_minor is not None:
        cmd += [f"--window-dprime-minor={window_dprime_minor}"]
    if window_dprime_signed is not None:
        cmd += [f"--window-dprime-signed={window_dprime_signed}"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_parquet


def run_empiroar_ld_index(
    empiroar_bin: str,
    roar_in: Path,
    out_parquet: Path,
    *,
    index_variants: list[str],
    window_kb: int,
    window_variants: int,
    metrics: str = "r2,dprime",
    extended_metrics: bool = True,
) -> Path:
    """Run `empiroar ld` in index-variant mode so the output stays small on a
    genome-scale dataset: only pairs touching one of ``index_variants`` are
    computed. Returns the output parquet path."""
    cmd = [
        empiroar_bin,
        "ld",
        "--genetic-data",
        str(roar_in),
        "--output",
        str(out_parquet),
        "--window-kb",
        str(window_kb),
        "--window-variants",
        str(window_variants),
        "--metrics",
        metrics,
        # Emit every in-window pair touching an index variant.
        "--r2=0.0",
        "--index-variant",
        ",".join(index_variants),
    ]
    if extended_metrics:
        cmd.append("--extended-metrics")
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_parquet


def load_empiroar_rows(path: Path) -> dict[Pair, dict[str, object]]:
    """Load emitted rows keyed by canonical pair; includes the extended columns."""
    table = pq.read_table(path)
    names = set(table.column_names)
    cols = ["variant1", "variant2", "r2", "dprime"]
    for extra in ("r_signed", "dprime_signed", "phase", "aaf1", "aaf2"):
        if extra in names:
            cols.append(extra)
    data = table.select(cols).to_pydict()
    out: dict[Pair, dict[str, object]] = {}
    for i, (a, b) in enumerate(zip(data["variant1"], data["variant2"])):
        row: dict[str, object] = {"variant1": a, "variant2": b}
        for c in cols[2:]:
            row[c] = data[c][i]
        out[_canon(a, b)] = row
    return out


def load_empiroar_pairs(path: Path) -> set[Pair]:
    """Load the emitted canonical (variant1, variant2) pair keys."""
    table = pq.read_table(path, columns=["variant1", "variant2"]).to_pydict()
    return {_canon(a, b) for a, b in zip(table["variant1"], table["variant2"])}


def expected_pairs(
    reference: dict[Pair, SignedPair],
    *,
    window_r2: float | None = None,
    window_dprime: float | None = None,
    window_dprime_minor: float | None = None,
    window_dprime_signed: float | None = None,
) -> set[Pair]:
    """OR predicate over the composite reference; each gate independent/optional.

    Mirrors ``EmitGates::emit``: keep iff any active gate passes —
    ``r2 >= window_r2`` OR ``|D'| >= window_dprime`` OR
    ``minor_sign*|D'| >= window_dprime_minor`` OR
    ``alt_sign*|D'| >= window_dprime_signed``.
    """
    keep: set[Pair] = set()
    for key, p in reference.items():
        passed = False
        if window_r2 is not None and p.r2 >= window_r2:
            passed = True
        if window_dprime is not None and p.dprime >= window_dprime:
            passed = True
        if (
            window_dprime_minor is not None
            and p.dprime_signed_minor >= window_dprime_minor
        ):
            passed = True
        if (
            window_dprime_signed is not None
            and p.dprime_signed_alt >= window_dprime_signed
        ):
            passed = True
        if passed:
            keep.add(key)
    return keep
