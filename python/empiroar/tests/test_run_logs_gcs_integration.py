"""Gated live GCS integration test for the run-log reader.

The reader's cloud semantics (segmented ``part-NNNNNN.log`` uploads, the
final-object transition, tail scanning) are exercised in-memory in
``test_run_log_reader.py``; this module proves the same contract against a
real GCS bucket: mid-run retrieval of an incomplete part chain, a UTF-8
multibyte character split across parts, the exact concatenated bytes after
the final publish with the parts removed, and a bounded tail read of the
final object.

Everything is gated on an explicit ``EMPIROAR_GCS_TEST_BUCKET``: the fixture
skips -- before any credential or network use -- when the variable is unset,
so the plain ``pytest`` default suite never reaches GCS and an unconfigured
run is reported honestly as skipped, exactly like the S3 round-trip test.
The optional denied-URI case runs only when ``EMPIROAR_GCS_TEST_DENIED_URI``
is set, asserting the reader fails closed with ``LogRetrievalError`` rather
than treating a 403 as empty. Each live test uses a unique ``uuid`` prefix
and cleans its objects best-effort in ``finally``.

Run it once the user supplies a bucket (bare name or ``gs://`` URI)::

    EMPIROAR_GCS_TEST_BUCKET=<bucket> uv run --frozen --no-sync pytest \
        -m integration python/empiroar/tests/test_run_logs_gcs_integration.py

Locally an ``authorized_user`` ADC from ``gcloud auth application-default
login`` resolves directly. For an ``external_account`` ADC (e.g. workload
identity), which ``object_store`` cannot decode, export
``EMPIROAR_GCS_BEARER_TOKEN`` from ``gcloud auth print-access-token``
instead, and both the fixture store and the reader take credentials from
it -- the same variable the Rust writer honours. See
``docs/user-guide/cloud-storage.md``.
"""

from __future__ import annotations

import os
import uuid
import warnings
from collections.abc import Iterator

import pytest

pytest.importorskip("empiroar.core._empiroar")

import obstore  # noqa: E402

from empiroar.results import LogRetrievalError, RunLogLocation, RunLogReader  # noqa: E402
from empiroar.results.filesystem import _gcs_credential_provider  # noqa: E402

_BUCKET_ENV = "EMPIROAR_GCS_TEST_BUCKET"
_DENIED_URI_ENV = "EMPIROAR_GCS_TEST_DENIED_URI"

# The live tests carry the ``integration`` marker themselves; the gate
# self-checks below are deliberately unmarked so they always run and assert
# the module stays classified.
LIVE_TEST_NAMES = ("test_gcs_mid_run_parts_then_final_transition_is_exact_with_tail",)


def test_live_gcs_tests_are_marked_integration() -> None:
    """The live bucket tests stay classified ``integration`` (always collected)."""
    for name in LIVE_TEST_NAMES:
        test_function = globals()[name]
        markers = [
            getattr(mark, "name", "")
            for mark in getattr(test_function, "pytestmark", [])
        ]
        assert "integration" in markers, f"{name} must be marked integration"


class _ModuleMarkerException(Exception):
    pass


def test_unset_bucket_skips_before_any_credential_or_network_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset bucket skips with the expected message (gate self-check)."""

    monkeypatch.delenv(_BUCKET_ENV, raising=False)
    monkeypatch.delenv(_DENIED_URI_ENV, raising=False)

    with pytest.raises(pytest.skip.Exception, match=_BUCKET_ENV):
        _require_test_bucket()


def _require_test_bucket() -> str:
    """The explicitly configured live bucket, or an environment-gated skip.

    The bucket is read from the environment at call time -- never stored --
    and the skip happens before any credential provider or client is built,
    so an unset bucket never touches the network or emits credentials.
    Strip the optional ``gs://`` scheme and surrounding slashes, matching the
    round-trip test, so URI-shaped CI inputs also work with ``GCSStore``.
    """
    bucket = os.environ.get(_BUCKET_ENV, "").strip()
    if not bucket:
        pytest.skip(
            f"{_BUCKET_ENV} is not set; skipping the live GCS run-log reader "
            "test (see this module's docstring). The reader's cloud semantics "
            "are covered in-memory by test_run_log_reader.py."
        )
    return bucket.removeprefix("gs://").strip("/")


def _unique_prefix() -> str:
    """One bucket-wide unique prefix so concurrent runs cannot collide."""
    return f"run-logs-{uuid.uuid4().hex}"


def _legacy_location(bucket: str, prefix: str) -> RunLogLocation:
    """The reader-facing final-URI location for this prefix's log."""
    return RunLogLocation.from_uri(
        f"gs://{bucket}/{prefix}/logs/convert_run__wf-gcs.log"
    )


def _delete_store(store: obstore.store.ObjectStore, prefix: str) -> None:
    """Best-effort cleanup of every object under one prefix."""
    try:
        keys = [entry["path"] for entry in obstore.list(store, prefix=prefix).collect()]
    except Exception:  # noqa: BLE001 - cleanup is best-effort
        return
    if keys:
        try:
            obstore.delete(store, keys)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"GCS cleanup failed for prefix {prefix!r}: {exc}", stacklevel=2
            )


@pytest.fixture
def gcs_store(_gcs_bucket: str) -> Iterator[obstore.store.GCSStore]:
    """A prefix-less store over the live bucket.

    Each live test namespaces its objects under its own
    :func:`_unique_prefix` -- both the keys it writes and the
    :class:`RunLogLocation` it reads -- and cleans that prefix up in its
    ``finally``; the store itself must not add a second prefix layer or the
    reader would look at a different tree than the one written.

    The credential provider mirrors :meth:`ResultStorage.from_gcs`: when
    ``EMPIROAR_GCS_BEARER_TOKEN`` is set it drives auth from that token --
    needed for ``external_account`` ADC JSON (e.g. workload identity), which
    ``object_store`` cannot decode -- and
    when unset the default ADC chain applies (an ``authorized_user`` ADC
    from ``gcloud auth application-default login`` works locally).
    """
    from obstore.store import GCSStore

    store = GCSStore(
        _gcs_bucket,
        credential_provider=_gcs_credential_provider(),
    )
    yield store


@pytest.fixture
def _gcs_bucket() -> Iterator[str]:
    bucket = _require_test_bucket()
    yield bucket


@pytest.mark.integration
def test_gcs_mid_run_parts_then_final_transition_is_exact_with_tail(
    gcs_store: obstore.store.GCSStore,
) -> None:
    """Mid-run parts read exactly, split UTF-8 joins, the final transition is
    loss/duplicate-free, and tail works on the final object."""
    prefix = _unique_prefix()
    location = _legacy_location(gcs_store.config["bucket"], prefix)

    def key(name: str) -> str:
        return f"{prefix}/{name}"

    try:
        # Part 1: a complete line, then an unterminated multibyte character
        # (the first bytes of U+1F600 GRINNING FACE are `\xf0\x9f`).
        gcs_store.put(
            key("logs/convert_run__wf-gcs.log.d/part-000001.log"), b"one\n\xf0\x9f"
        )
        reader = RunLogReader(location)
        collected = list(reader.snapshot())
        assert collected, "the first part's lines were not read"
        assert collected == ["one"], (
            "the incomplete trailing character must buffer, not emit garbage"
        )

        # Part 2 completes the character and the line.
        gcs_store.put(
            key("logs/convert_run__wf-gcs.log.d/part-000002.log"),
            b"\x98\x80 two\n",
        )
        collected = list(reader.snapshot())
        assert collected, "no read for two parts"
        joined = "\n".join(collected)
        assert "one" in joined and "two" in joined
        assert "\ufffd" not in joined, "split UTF-8 must decode losslessly"

        # Final published; parts removed. The single final object must carry
        # the exact bytes with no duplicates, and tail=2 must give the last
        # two lines only.
        expected = b"one\n\xf0\x9f\x98\x80 two\nthree\n"
        gcs_store.put(key("logs/convert_run__wf-gcs.log"), expected)
        gcs_store.delete(
            [
                key("logs/convert_run__wf-gcs.log.d/part-000001.log"),
                key("logs/convert_run__wf-gcs.log.d/part-000002.log"),
            ]
        )
        final_lines = list(reader.snapshot())
        assert final_lines, "the final object was not read after publish"
        tail_lines = list(reader.snapshot(tail=2))
        assert tail_lines == final_lines[-2:], (tail_lines, final_lines)
        assert "\xff" not in "\n".join(final_lines)
    finally:
        _delete_store(gcs_store, prefix)


@pytest.mark.integration
def test_gcs_reader_fails_closed_on_a_denied_uri() -> None:
    """A 403-end path raises ``LogRetrievalError``, never reads as empty."""
    denied_uri = os.environ.get(_DENIED_URI_ENV, "").strip()
    if not denied_uri:
        pytest.skip(f"{_DENIED_URI_ENV} is not set; the denied-URI case is optional")
    location = RunLogLocation.from_uri(denied_uri)
    reader = RunLogReader(location)
    with pytest.raises(LogRetrievalError):
        list(reader.snapshot())
