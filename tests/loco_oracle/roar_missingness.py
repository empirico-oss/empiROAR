"""Write a named missingness mask into a ROAR dataset.

``refresh_missingness.py`` copies the planted sample indexes onto the
unmasked ingest and installs ``fixtures/missingness/cohort.roar``. It does
not read or write ``fixtures/cohort.roar``. A masked sample is removed from
the stored carrier bitmaps, matching ``apply_mask`` in the simulation
injector, so the three stored bitmaps stay pairwise disjoint. On a flipped
row the stored hom-alt bitmap is the complement of the three sets, and the
removal is of those stored bits.

This module does not plant phenotypes and it does not invoke REGENIE or PLINK.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import struct
import tempfile
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - the caller reports the missing extra
    raise RuntimeError(
        "pyarrow is required to rewrite the LOCO ROAR missing bitmap"
    ) from exc

_COOKIE_NO_RUN = 12346
_COOKIE = 12347
_NO_OFFSET = 4
_ARRAY_MAX = 4096


class RoarMissingnessError(RuntimeError):
    """The ROAR write-back cannot prove it matches the dosage matrix."""


def _exchange_directories(source: Path, destination: Path) -> None:
    """Swap two directories in one rename. Neither name is absent in between.

    Linux exposes this as ``renameat2`` with ``RENAME_EXCHANGE``. macOS
    exposes the same exchange as ``renameatx_np`` with ``RENAME_SWAP``.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, "renameat2"):
        _rename_exchange(libc.renameat2, source, destination, 2)
        return
    if hasattr(libc, "renameatx_np"):
        # RENAME_SWAP is 0x00000002 on macOS.
        _rename_exchange(libc.renameatx_np, source, destination, 2)
        return
    raise RoarMissingnessError(
        "neither renameat2 nor renameatx_np is available; dataset was not replaced"
    )


def _rename_exchange(function, source: Path, destination: Path, flags: int) -> None:
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    function.restype = ctypes.c_int
    # AT_FDCWD. Absolute paths ignore the directory fds.
    result = function(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        flags,
    )
    if result != 0:
        err = ctypes.get_errno()
        raise RoarMissingnessError(
            f"could not exchange {source} with {destination}: {os.strerror(err)}"
        )


def dosage_payload(rows: list[dict[str, object]]) -> bytes:
    """Site-major payload ``PlantedCohort.dosage_sha256`` hashes.

    Missing is ``.``. Variant id is the stored ``chrom:pos:ref:alt``.
    """
    parts: list[str] = []
    for row in rows:
        dosages = row["dosages"]
        if not isinstance(dosages, tuple):
            raise RoarMissingnessError("dosage row is not a tuple")
        cells = ["." if dosage is None else str(dosage) for dosage in dosages]
        parts.append(f"{row['variant_id']}\t{','.join(cells)}")
    return "\n".join(parts).encode("utf-8")


def dosage_sha256(rows: list[dict[str, object]]) -> str:
    return hashlib.sha256(dosage_payload(rows)).hexdigest()


def encode_roaring(values: set[int]) -> bytes:
    """No-run roaring form the checked-in ROAR already stores.

    Cookie 12346 carries an explicit container count. A non-empty bitmap
    then stores key, cardinality-1, a 4-byte offset, and the array values.
    That offset is what the reader skips when the cookie has no run flags.
    Cookie 12347 is a different layout and must not be substituted: rewriting
    a called-genotype bitmap with it changes samples the mask does not name.
    """
    if any(value < 0 for value in values):
        raise RoarMissingnessError("sample index is negative")
    if not values:
        return struct.pack("<II", _COOKIE_NO_RUN, 0)
    # One container per 16-bit key. A 25,000-sample cohort crosses key 0.
    by_key: dict[int, list[int]] = {}
    for value in sorted(values):
        by_key.setdefault(value >> 16, []).append(value & 0xFFFF)
    payload = bytearray()
    payload += struct.pack("<II", _COOKIE_NO_RUN, len(by_key))
    # Keys and cardinalities for every container, then one skipped offset
    # per container, then the bodies. The decoder reads that order. A
    # container above 4,096 values is a bitmap; the array form would be
    # read as 1,024 little-endian words.
    bodies = bytearray()
    for key, lows in by_key.items():
        payload += struct.pack("<HH", key, len(lows) - 1)
        if len(lows) <= _ARRAY_MAX:
            bodies += struct.pack(f"<{len(lows)}H", *lows)
        else:
            words = [0] * 1024
            for low in lows:
                words[low // 64] |= 1 << (low % 64)
            bodies += struct.pack("<1024Q", *words)
    # The checked-in no-run bitmaps store 16 in the offset field. The reader
    # skips it; this is not a croaring writer invariant.
    payload += struct.pack(f"<{len(by_key)}I", *([16] * len(by_key)))
    payload += bodies
    return bytes(payload)


def apply_missing_mask(
    hets: set[int],
    encoded_homs: set[int],
    missings: set[int],
    *,
    flip: bool,
    n_samples: int,
) -> tuple[set[int], set[int], set[int]]:
    """Move every masked sample into ``missings`` and out of the carrier sets.

    A stored row keeps the three bitmaps pairwise disjoint. Adding a sample
    to ``missings`` without removing it from ``hets`` or ``encoded_homs``
    counts that sample as both a carrier and missing. On a flipped row the
    stored hom-alt bitmap is the complement of the three sets, so the
    removal is of the stored bits, not of the decoded hom-alt class.
    """
    if any(sample < 0 or sample >= n_samples for sample in missings):
        raise RoarMissingnessError(f"a missing sample is outside 0..{n_samples}")
    stored_hets = set(hets)
    stored_alts = set(encoded_homs)
    stored_missing = set(missings)
    # A sample already in both a carrier bitmap and ``missings`` is the row
    # this writer repairs. A sample in both carrier bitmaps has no single
    # class to remove it from.
    if stored_hets & stored_alts:
        raise RoarMissingnessError("hets and encoded_homs already overlap")
    stored_hets -= stored_missing
    stored_alts -= stored_missing
    if (
        stored_hets & stored_alts
        or stored_hets & stored_missing
        or stored_alts & stored_missing
    ):
        raise RoarMissingnessError("the mask left overlapping stored bitmaps")
    return stored_hets, stored_alts, stored_missing


def encode_blob(hets: set[int], encoded_homs: set[int], missings: set[int]) -> bytes:
    """Genotype blob: three little-endian lengths, then three roaring bitmaps."""
    parts = (
        encode_roaring(hets),
        encode_roaring(encoded_homs),
        encode_roaring(missings),
    )
    header = struct.pack("<III", *(len(part) for part in parts))
    return header + b"".join(parts)


def _decode_roaring(data: bytes) -> set[int]:
    if len(data) < 8:
        raise RoarMissingnessError(f"roaring bitmap is {len(data)} bytes")
    (header,) = struct.unpack_from("<I", data, 0)
    offset = 4
    if header == _COOKIE_NO_RUN:
        (count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        run_flags = b""
    elif header & 0xFFFF == _COOKIE:
        count = (header >> 16) + 1
        flag_bytes = (count + 7) // 8
        run_flags = data[offset : offset + flag_bytes]
        offset += flag_bytes
    else:
        raise RoarMissingnessError(f"unrecognised roaring cookie {header}")
    keys: list[int] = []
    cards: list[int] = []
    for _ in range(count):
        key, card_minus = struct.unpack_from("<HH", data, offset)
        offset += 4
        keys.append(key)
        cards.append(card_minus + 1)
    if not run_flags or count >= _NO_OFFSET:
        offset += 4 * count
    values: set[int] = set()
    for index in range(count):
        high = keys[index] << 16
        is_run = bool(run_flags and run_flags[index // 8] >> (index % 8) & 1)
        if is_run:
            (run_count,) = struct.unpack_from("<H", data, offset)
            offset += 2
            for _ in range(run_count):
                start, length = struct.unpack_from("<HH", data, offset)
                offset += 4
                values.update(
                    high | value for value in range(start, start + length + 1)
                )
        elif cards[index] <= _ARRAY_MAX:
            taken = cards[index]
            for low in struct.unpack_from(f"<{taken}H", data, offset):
                values.add(high | low)
            offset += 2 * taken
        else:
            for word_index in range(1024):
                (word,) = struct.unpack_from("<Q", data, offset)
                offset += 8
                while word:
                    bit = (word & -word).bit_length() - 1
                    values.add(high | (word_index * 64 + bit))
                    word &= word - 1
    return values


def _decode_blob(raw: bytes) -> tuple[set[int], set[int], set[int]]:
    if len(raw) < 12:
        raise RoarMissingnessError(f"genotype blob is {len(raw)} bytes")
    hets_len, alts_len, miss_len = struct.unpack_from("<III", raw, 0)
    cuts = [12, 12 + hets_len, 12 + hets_len + alts_len]
    end = cuts[2] + miss_len
    if len(raw) != end:
        raise RoarMissingnessError("genotype blob length does not match its header")
    return (
        _decode_roaring(raw[cuts[0] : cuts[1]]),
        _decode_roaring(raw[cuts[1] : cuts[2]]),
        _decode_roaring(raw[cuts[2] : end]),
    )


def _dosages(
    n_samples: int,
    hets: set[int],
    encoded_homs: set[int],
    missings: set[int],
    *,
    flip: bool,
) -> tuple[int | None, ...]:
    """ALT dosage. A flipped row stores hom-alt as the complement of the bitmap."""
    called = hets | encoded_homs | missings
    hom_alt = (set(range(n_samples)) - called) if flip else encoded_homs
    dosages: list[int | None] = []
    for sample in range(n_samples):
        if sample in missings:
            dosages.append(None)
        elif sample in hets:
            dosages.append(1)
        elif sample in hom_alt:
            dosages.append(2)
        else:
            dosages.append(0)
    return tuple(dosages)


def write_retained_missingness(
    dataset: Path, retained: dict[str, set[int]], *, n_samples: int
) -> None:
    """Replace the missing bitmap on named variants and clear those samples
    from the carrier bitmaps.

    ``retained`` maps variant id to the sample indices that are missing.
    A variant absent from the map is written unchanged. A named variant that
    is not in the dataset is an error: a silent skip would check in the
    unmasked row again.
    """
    if not retained:
        raise RoarMissingnessError("retained missingness names no variant")
    seen: set[str] = set()
    for chrom_dir in sorted(os.listdir(dataset)):
        if not chrom_dir.startswith("chrom="):
            continue
        directory = dataset / chrom_dir
        for part in sorted(
            name for name in os.listdir(directory) if name.endswith(".parquet")
        ):
            path = directory / part
            table = pq.ParquetFile(path).read()
            columns = {
                name: table.column(name).to_pylist() for name in table.schema.names
            }
            if "genetic_entity_id" not in columns or "genotypes" not in columns:
                raise RoarMissingnessError(f"{path} has no genotype columns")
            changed = False
            blobs = list(columns["genotypes"])
            for index, variant_id in enumerate(columns["genetic_entity_id"]):
                if variant_id not in retained:
                    continue
                seen.add(variant_id)
                hets, encoded_homs, old_missing = _decode_blob(blobs[index])
                if "encoded_allele_flip" not in columns:
                    raise RoarMissingnessError(f"{path} has no encoded_allele_flip")
                flip = bool(columns["encoded_allele_flip"][index])
                # ``retained`` is the full missing set for this variant. A
                # sample in the old missing bitmap and absent from it is
                # called again, so the old bits are not unioned in.
                if not set(retained[variant_id]) >= old_missing and old_missing - set(
                    retained[variant_id]
                ):
                    # Restoring a previously missing sample needs its original
                    # carrier class. This writer is applied to an unmasked
                    # ingest, whose missing bitmap is empty, or to a dataset
                    # whose retained set covers every sample already missing.
                    restored = old_missing - set(retained[variant_id])
                    raise RoarMissingnessError(
                        f"{variant_id} would restore {len(restored)} samples "
                        "whose carrier class is no longer stored"
                    )
                hets, encoded_homs, missings = apply_missing_mask(
                    hets,
                    encoded_homs,
                    set(retained[variant_id]),
                    flip=flip,
                    n_samples=n_samples,
                )
                blobs[index] = encode_blob(hets, encoded_homs, missings)
                changed = True
            if not changed:
                continue
            columns["genotypes"] = blobs
            arrays = [pa.array(columns[name]) for name in table.schema.names]
            rewritten = pa.Table.from_arrays(arrays, schema=table.schema)
            pq.write_table(rewritten, path)
    absent = set(retained) - seen
    if absent:
        raise RoarMissingnessError(
            f"retained missingness names variants that are not in {dataset}: "
            + ", ".join(sorted(absent))
        )


def install_published_dataset(source: Path, destination: Path) -> None:
    """Install a hashed dataset at ``destination``.

    A destination that does not exist yet is a rename. A destination that
    exists is exchanged, so a failed exchange leaves both trees in place.
    """
    if not source.is_dir():
        raise RoarMissingnessError(f"{source} is not a ROAR dataset directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        source.rename(destination)
        return
    if not destination.is_dir():
        raise RoarMissingnessError(f"{destination} is not a ROAR dataset directory")
    _exchange_directories(source, destination)


def publish_retained_missingness(
    dataset: Path,
    retained: dict[str, set[int]],
    expected_sha256: str,
    sample_count: int,
) -> None:
    """Copy, mask, and replace ``dataset`` only when the dosage hash matches.

    ``write_retained_missingness`` rewrites parquet in place. A hash miss
    after that write would leave a half-applied mask, so the live dataset
    is replaced only after ``assert_dataset_matches`` accepts the copy.
    A hash failure deletes the copy and leaves ``dataset`` unchanged.
    """
    if not dataset.is_dir():
        raise RoarMissingnessError(f"{dataset} is not a ROAR dataset directory")
    parent = dataset.parent
    copy_dir: Path | None = None
    try:
        copy_dir = Path(
            tempfile.mkdtemp(prefix=f".{dataset.name}.", suffix=".tmp", dir=parent)
        )
        staged = copy_dir / dataset.name
        shutil.copytree(dataset, staged)
        write_retained_missingness(staged, retained, n_samples=sample_count)
        assert_dataset_matches(staged, expected_sha256, sample_count)
    except Exception:
        if copy_dir is not None:
            shutil.rmtree(copy_dir, ignore_errors=True)
        raise
    # Hash already matched. One rename installs the copy under the live name
    # and parks the previous tree in the temp directory for deletion.
    _exchange_directories(staged, dataset)
    shutil.rmtree(copy_dir, ignore_errors=True)


def assert_dataset_matches(
    dataset: Path, expected_sha256: str, sample_count: int
) -> None:
    """Fail unless the decoded ROAR hashes to the dosage matrix just projected."""
    rows = decoded_rows(dataset, sample_count)
    actual = dosage_sha256(rows)
    if actual != expected_sha256:
        raise RoarMissingnessError(
            f"{dataset} dosage hash {actual} does not match the projected "
            f"matrix {expected_sha256}"
        )


def decoded_rows(dataset: Path, sample_count: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for chrom_dir in sorted(os.listdir(dataset)):
        if not chrom_dir.startswith("chrom="):
            continue
        directory = dataset / chrom_dir
        for part in sorted(
            name for name in os.listdir(directory) if name.endswith(".parquet")
        ):
            table = pq.ParquetFile(directory / part).read()
            columns = {
                name: table.column(name).to_pylist() for name in table.schema.names
            }
            for index, variant_id in enumerate(columns["genetic_entity_id"]):
                hets, encoded_homs, missings = _decode_blob(columns["genotypes"][index])
                rows.append(
                    {
                        "variant_id": variant_id,
                        "dosages": _dosages(
                            sample_count,
                            hets,
                            encoded_homs,
                            missings,
                            flip=bool(columns["encoded_allele_flip"][index]),
                        ),
                    }
                )
    if not rows:
        raise RoarMissingnessError(f"{dataset} has no genotype rows")
    return rows
