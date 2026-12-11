"""PLINK 1.9 ``--meta-analysis`` plumbing shared by the meta oracle scripts.

Standard library only. Everything here talks to the released binary on inputs
the caller constructs; nothing is derived from PLINK source.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

QT_HEADER = "CHR SNP BP A1 A2 TEST NMISS BETA SE L95 U95 STAT P"
BINARY_HEADER = "CHR SNP BP A1 A2 TEST NMISS OR SE L95 U95 STAT P"
META_HEADER_QT = (
    " CHR          BP            SNP  A1  A2   N           P        P(R)"
    "    BETA BETA(R)       Q       I"
)
META_HEADER_BINARY = (
    " CHR          BP            SNP  A1  A2   N           P        P(R)"
    "      OR   OR(R)       Q       I"
)
# From 1e5 PLINK prints BETA as correctly rounded %.4f. Recovering a double
# from that text needs its spacing to exceed 1e-4.
MIN_READBACK_ULP_EXP = -13


def resolve_plink(explicit: str | None) -> str | None:
    """``--plink``, then ``PLINK_BIN``, then ``plink1.9`` / ``plink`` on PATH."""
    for candidate in (explicit, os.environ.get("PLINK_BIN")):
        if candidate:
            path = shutil.which(candidate) or (
                candidate if Path(candidate).is_file() else None
            )
            if path is None:
                raise SystemExit(f"PLINK binary {candidate!r} not found")
            return path
    for name in ("plink1.9", "plink"):
        path = shutil.which(name)
        if path:
            return path
    return None


def plink_version(plink: str) -> str:
    out = subprocess.run(
        [plink, "--version"], check=False, capture_output=True, text=True
    )
    line = (out.stdout or out.stderr).strip().splitlines()
    if not line or not line[0].startswith("PLINK v1.9"):
        raise SystemExit(f"{plink} is not PLINK 1.9: {line[:1]}")
    return line[0]


def exact_decimal(value: Fraction | float) -> str:
    """Exact fixed-notation decimal of a value representable as a double."""
    as_float = float(value)
    if Fraction(as_float) != Fraction(value):
        raise ValueError(f"{value} is not exactly representable as a double")
    if as_float == 0.0:
        return "0"
    text = format(Decimal(as_float), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


@dataclass(frozen=True)
class AssocRow:
    """One cohort line. ``effect`` and ``se`` are written verbatim."""

    snp: str
    chrom: int
    bp: int
    effect: str
    se: str
    a1: str = "A"
    a2: str = "G"
    nmiss: int = 1000

    def line(self, log_effect: float, se: float) -> str:
        stat = log_effect / se if se > 0 else 0.0
        p = math.erfc(abs(stat) / math.sqrt(2))
        l95 = log_effect - 1.959963984540054 * se
        u95 = log_effect + 1.959963984540054 * se
        return (
            f"{self.chrom} {self.snp} {self.bp} {self.a1} {self.a2} ADD {self.nmiss} "
            f"{self.effect} {self.se} {l95:.6g} {u95:.6g} {stat:.6g} {p:.4g}"
        )


def assoc_text(header: str, rows: Sequence[str]) -> str:
    return header + "\n" + "".join(r + "\n" for r in rows)


def parse_meta(text: str) -> dict[str, dict[str, str]]:
    lines = text.splitlines()
    if not lines:
        return {}
    header = lines[0].split()
    return {
        fields[2]: dict(zip(header, fields))
        for fields in (line.split() for line in lines[1:])
    }


@dataclass(frozen=True)
class MetaRun:
    command: list[str]
    text: str
    rows: dict[str, dict[str, str]]


def meta_command(
    plink: str, files: Sequence[str], modifiers: Sequence[str]
) -> list[str]:
    return [plink, "--meta-analysis", *files, "+", *modifiers, "--out", "plink"]


def run_meta(
    plink: str,
    cohorts: Sequence[str],
    modifiers: Sequence[str],
    suffix: str = ".assoc",
    workdir: Path | None = None,
) -> MetaRun:
    """Write ``cohorts`` (full file texts) as ``cohort{i}{suffix}`` and run PLINK."""
    with tempfile.TemporaryDirectory(prefix="plink_meta_") as scratch:
        directory = workdir or Path(scratch)
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        for i, text in enumerate(cohorts, 1):
            name = f"cohort{i}{suffix}"
            (directory / name).write_text(text)
            files.append(name)
        command = meta_command(plink, files, modifiers)
        done = subprocess.run(
            command, check=False, cwd=directory, capture_output=True, text=True
        )
        meta = directory / "plink.meta"
        if done.returncode != 0 or not meta.exists():
            raise RuntimeError(
                f"{' '.join(command)} failed ({done.returncode}):\n{done.stdout}{done.stderr}"
            )
        text = meta.read_text()
    return MetaRun(command=command, text=text, rows=parse_meta(text))


def readback(printed: str, scale_exp: int) -> float:
    """PLINK's double from a BETA printed for inputs scaled by ``2**scale_exp``.

    Power-of-two scaling commutes with every rounding in the pooled estimate, so
    the printed value is ``2**scale_exp`` times PLINK's double. From ``1e5``
    PLINK prints it as correctly rounded ``%.4f``; when the double's spacing
    exceeds ``1e-4`` the nearest double to the text is the double itself.
    """
    scaled = float(printed)
    if scaled == 0.0:
        return 0.0
    if abs(scaled) < 1e5 or math.frexp(scaled)[1] - 53 < MIN_READBACK_ULP_EXP:
        raise ValueError(
            f"{printed} at 2^{scale_exp} does not determine a double; "
            "the value is too small for this scale"
        )
    return math.ldexp(scaled, -scale_exp)


def half_even_4(x: Decimal) -> str:
    return str(x.quantize(Decimal("0.0001")))


def tie_window(m: float) -> float:
    """Acceptance window of the oracle's tie rule; mirrors ``tie_window`` in Rust."""
    return 1e-13 * 10 ** max(0, math.floor(math.log10(abs(m)))) if m else 1e-13


def nearest_midpoint(x: float) -> Decimal:
    exact = Decimal(x)
    return (exact * 10000).to_integral_value(rounding="ROUND_FLOOR") / 10000 + Decimal(
        "0.00005"
    )


def fixed4_tie(printed: str, x: float) -> bool:
    """``printed`` is the half-even form of a midpoint within the window of ``x``,
    not its correctly rounded ``%.4f``; mirrors ``Accept::Tie`` in Rust."""
    if printed == format(x, ".4f") or abs(x) >= 1e5:
        return False
    m = nearest_midpoint(x)
    within = abs(Decimal(x) - m) <= Decimal(tie_window(float(m)))
    return within and printed == half_even_4(m)


def consistent_fixed4(printed: str, x: float) -> bool:
    """The oracle's acceptance rule for a 4-decimal BETA/OR field."""
    return printed == format(x, ".4f") or fixed4_tie(printed, x)


def scaled_decimal(value: Fraction, scale_exp: int) -> str:
    return exact_decimal(value * Fraction(2) ** scale_exp)


def fsum_in_order(values: Sequence[float]) -> float:
    total = 0.0
    for v in values:
        total += v
    return total


def plink_fe_emulation(betas: Sequence[float], ses: Sequence[float]) -> float:
    """``sum(b*w) * (1/sum(w))``, ``w = 1/(s*s)``, summed in cohort order.

    The fixed-effect evaluation order identified black-box by the probe
    (bit-exact on every probed variant). A single-cohort row carries that
    cohort's beta unchanged, which ``b*w * (1/w)`` does not always round to.
    """
    if len(betas) == 1:
        return betas[0]
    weights = [1.0 / (s * s) for s in ses]
    return fsum_in_order([b * w for b, w in zip(betas, weights)]) * (
        1.0 / fsum_in_order(weights)
    )


def format_p(p: float) -> str:
    return format(p, ".4g")


def probe_for(inputs: Sequence[tuple[Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
    """Probe cohort ``(b_p, s_p)`` for recovering a pooled fixed-effect SE.

    Both are powers of two, so ``w_p = 1/s_p^2`` is exact. ``s_p`` is the power
    of two nearest the pooled SE (``w_p`` within a factor 2 of ``sum(w)``) and
    ``b_p >= 4 max|b|``, so adding the probe moves the pooled beta by about a
    third of ``b_p`` and the recovery
    ``sum(w) = w_p (b_p - beta') / (beta' - beta)`` is well conditioned.
    """
    total = sum((1 / (s * s) for _, s in inputs), Fraction(0))
    s_p = Fraction(2) ** round(-0.5 * math.log2(float(total)))
    top = max((abs(b) for b, _ in inputs), default=Fraction(0))
    b_p = Fraction(2) ** (math.ceil(math.log2(float(top))) + 2) if top else Fraction(1)
    return b_p, s_p


def recovered_sum_w(
    probe: tuple[Fraction, Fraction], beta: float, beta_probed: float
) -> Fraction:
    b_p, s_p = probe
    return (
        (b_p - Fraction(beta_probed))
        / (Fraction(beta_probed) - Fraction(beta))
        / (s_p * s_p)
    )


def log_exact_or(beta: float, reach: int = 8) -> str | None:
    """Exact decimal of a double ``D`` near ``exp(beta)`` with ``log(D) == beta``.

    ``log`` is this interpreter's libm, the shared ``libm.so.6`` that PLINK
    links, so PLINK's ``ln(OR)`` of the text is ``beta`` itself.
    """
    lo = hi = math.exp(beta)
    for _ in range(reach):
        for cand in (lo, hi):
            if math.log(cand) == beta:
                return exact_decimal(cand)
        lo, hi = math.nextafter(lo, 0.0), math.nextafter(hi, math.inf)
    return None
