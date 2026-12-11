"""Subprocess worker for representative native execution architectures."""

from __future__ import annotations

import pathlib
import signal
import sys
import tempfile
import threading

import pyarrow.parquet as pq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from empiroar.core import (  # noqa: E402
    LdConfig,
    PcaConfig,
    VariantFilterConfig,
    run_ld,
    run_pca,
    run_variant_filter,
)
from fixture import build_roar_dataset  # noqa: E402
from interrupt_helper import emit_when_path_exists  # noqa: E402


class CustomSignalError(Exception):
    """Distinct exception used to prove exact Python signal error preservation."""


def _emit(line: str) -> None:
    print(line, flush=True)


def _start_path_probe(
    path: pathlib.Path, pattern: str
) -> tuple[threading.Event, threading.Thread]:
    stop = threading.Event()
    probe = threading.Thread(
        target=emit_when_path_exists,
        args=(path, pattern, _emit, stop),
        kwargs={"timeout_s": 180.0},
        daemon=True,
    )
    probe.start()
    return stop, probe


def _start_in_call_probe() -> tuple[threading.Event, threading.Thread]:
    stop = threading.Event()

    def emit_after_native_entry() -> None:
        if not stop.wait(0.25):
            _emit("NATIVE_WORK_STARTED")

    probe = threading.Thread(target=emit_after_native_entry, daemon=True)
    probe.start()
    return stop, probe


def _assert_readable_parquet(files: list[pathlib.Path]) -> None:
    if not files:
        raise AssertionError("cancellation created no parquet file to validate")
    for path in files:
        pq.ParquetFile(path).metadata


def _run_pca(roar: pathlib.Path, root: pathlib.Path) -> None:
    output = root / "pca_out"
    config = PcaConfig(
        str(roar),
        str(output),
        k=2,
        block_size=500,
        loadings=True,
        threads=1,
        write_mode="overwrite",
    )

    def raise_custom_error(_signum: int, _frame: object) -> None:
        raise CustomSignalError("custom signal exception")

    signal.signal(signal.SIGINT, raise_custom_error)
    stop, probe = _start_in_call_probe()
    try:
        run_pca(config)
        _emit("COMPLETED")
        return
    except CustomSignalError as exc:
        _emit(f"INTERRUPTED {type(exc).__name__} {exc}")
    finally:
        stop.set()
        probe.join(timeout=1.0)

    if list(output.rglob("*.parquet")):
        raise AssertionError("cancelled PCA published an output table")
    _emit("OUTPUT_VALID")

    run_pca(
        PcaConfig(
            str(roar),
            str(root / "pca_recovery"),
            k=2,
            block_size=5000,
            threads=1,
            write_mode="overwrite",
        )
    )
    _emit("RECOVERED")


def _run_ld(roar: pathlib.Path, root: pathlib.Path) -> None:
    output = root / "pairs.parquet"
    config = LdConfig(
        str(roar),
        str(output),
        r2=0.0,
        window_kb=1000,
        window_variants=100,
        decode_width=500,
        prefetch_depth=2,
        threads=1,
    )
    stop, probe = _start_path_probe(root, output.name)
    try:
        run_ld(config)
        _emit("COMPLETED")
        return
    except KeyboardInterrupt as exc:
        _emit(f"INTERRUPTED {type(exc).__name__}")
    finally:
        stop.set()
        probe.join(timeout=1.0)

    _assert_readable_parquet([output])
    sidecar_dir = output.parent / "metadata"
    if sidecar_dir.is_dir() and any(sidecar_dir.glob("ld_run__*.jsonl")):
        # A catchable failure may write status=failed. A hard cancel must not.
        raise AssertionError("cancelled LD report wrote a run-metadata sidecar")
    _emit("OUTPUT_VALID")

    run_ld(
        LdConfig(
            str(roar),
            str(root / "recovery_pairs.parquet"),
            r2=0.0,
            window_variants=10,
            index_variant=["chr1:1000:A:T"],
            target_chromosomes=["chr1"],
            decode_width=5000,
            prefetch_depth=2,
            threads=1,
        )
    )
    _emit("RECOVERED")


def _run_variant_filter(roar: pathlib.Path, root: pathlib.Path) -> None:
    output = root / "filtered.roar"
    config = VariantFilterConfig(
        str(roar),
        str(output),
        rows_per_batch=500,
        batches_per_file=1,
        threads=1,
        write_mode="overwrite",
    )
    stop, probe = _start_path_probe(output, "*.parquet")
    try:
        run_variant_filter(config)
        _emit("COMPLETED")
        return
    except KeyboardInterrupt as exc:
        _emit(f"INTERRUPTED {type(exc).__name__}")
    finally:
        stop.set()
        probe.join(timeout=1.0)

    _assert_readable_parquet(list(output.rglob("*.parquet")))
    if (output / "metadata.json").exists():
        raise AssertionError("cancelled variant-filter wrote success metadata")
    _emit("OUTPUT_VALID")

    variants = root / "recovery_variants.txt"
    variants.write_text("chr1:1000:A:T\n")
    run_variant_filter(
        VariantFilterConfig(
            str(roar),
            str(root / "filter_recovery.roar"),
            variant_list=str(variants),
            threads=1,
            write_mode="overwrite",
        )
    )
    _emit("RECOVERED")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"pca", "ld", "variant-filter"}:
        _emit("ERROR expected one of: pca, ld, variant-filter")
        return 2

    architecture = sys.argv[1]
    root = pathlib.Path(tempfile.mkdtemp(prefix=f"interrupt_{architecture}_"))
    try:
        roar = build_roar_dataset(root)
        _emit(f"READY {root}")
        if architecture == "pca":
            _run_pca(roar, root)
        elif architecture == "ld":
            _run_ld(roar, root)
        else:
            _run_variant_filter(roar, root)
    except Exception as exc:  # noqa: BLE001 - subprocess protocol reports details
        _emit(f"ERROR {architecture} worker raised {exc!r}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
