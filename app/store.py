"""Near-store reads, verified origin fetches, and per-block single flight.

Semantics implemented here:

* A near block is used only when its size matches the manifest and its SHA-256
  matches.  Anything else (missing, unreadable, wrong length, wrong digest)
  counts as "not available locally" and falls through to the origin.
* The origin is consulted only after the staging pool reserved the *whole*
  block and the egress ledger reserved the whole block.  If either cannot
  cover one full block the fetch is rejected before any bytes leave the box;
  near-store reads are unaffected.
* An origin block is streamed into a staged temp file, length-checked and
  SHA-256 checked *before* a single byte of the body is sent to a client.  A
  bad length or digest never reaches the client; the read bytes are still
  charged to the egress ledger, the staged file is removed and the error is
  returned.
* Concurrent requests for the same (restore point, block) share one in-flight
  origin fetch and one staged file.  The fetch is not tied to the request that
  started it, so a disconnecting client cannot cancel it and the remaining
  waiters still get the result.  The origin bytes are paid for once per fetch.
* Each reader streams from the staged file with its own descriptor, so a slow
  or disconnected client cannot hold up anyone else.
* A short origin body is rejected, the bytes that did arrive are charged, and
  the rest of the reservation is refunded.
* A complete body with the wrong digest is rejected, every byte read is
  charged, and nothing is handed to the client.
* Origin blocks are never written back into the near store.  The near store is
  restore media supplied out of band; the API only reads it.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, AsyncIterator, Callable

import httpx

from common.manifest import BlockSpec, is_safe_component
from common.paths import resolve_within

from .budget import EgressLedger
from .errors import (
    OriginChecksumMismatch,
    OriginLengthMismatch,
    OriginTimeout,
    OriginTruncated,
    OriginUnavailable,
    QuotaExhausted,
    StagingUnavailable,
    StagingWriteFailed,
)
from .staging import StagingEntry, StagingPool, StagingRunner

logger = logging.getLogger(__name__)

ORIGIN_CHUNK_SIZE = 64 * 1024
SEND_CHUNK_SIZE = 64 * 1024


@dataclass(frozen=True, slots=True)
class BlockPayload:
    body: bytes
    source: str  # "near" | "origin"


class _VerifiedStagedFile:
    """An open, verified staging file handed to one client response.

    The descriptor is opened before headers are sent, so a staged file that
    disappeared (or cannot be opened) becomes an error response rather than a
    truncated 200.  Every reader has its own descriptor; closing it does not
    affect the shared staging entry.
    """

    __slots__ = ("path", "size", "_fd", "_closed")

    def __init__(self, path: Path, size: int, fd: int) -> None:
        self.path = path
        self.size = size
        self._fd = fd
        self._closed = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        """Yield the block in fixed-size pieces, never buffering the whole file."""
        offset = 0
        try:
            while offset < self.size:
                piece = await asyncio.to_thread(self._pread, offset, SEND_CHUNK_SIZE)
                if not piece:
                    raise StagingUnavailable(
                        f"staged block {self.path.name} ended after {offset} "
                        f"of {self.size} bytes"
                    )
                offset += len(piece)
                yield piece
        finally:
            # Synchronous close: safe even while the task is being cancelled
            # after a client disconnect.
            self.close()

    def _pread(self, offset: int, length: int) -> bytes:
        if self._fd < 0:
            return b""
        return os.pread(self._fd, length, offset)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fd = self._fd
        self._fd = -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:  # pragma: no cover - descriptor already gone
                pass

    async def aclose(self) -> None:
        self.close()


class NearStore:
    """Read-only access to blocks that are already on the local restore media."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, restore_point: str, spec: BlockSpec) -> Path:
        if not is_safe_component(restore_point):
            raise ValueError("unsafe restore point")
        return resolve_within(self._root, f"{restore_point}/{spec.filename}")

    def read_verified(self, restore_point: str, spec: BlockSpec) -> bytes | None:
        """Return the block body iff it is present, correctly sized and hashed."""
        try:
            path = self.path_for(restore_point, spec)
        except ValueError as exc:
            logger.warning("near path for %s rejected: %s", restore_point, exc)
            return None
        try:
            size = path.stat().st_size
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            return None
        except OSError as exc:
            logger.warning("near block %s is unreadable: %s", path, exc)
            return None
        if size != spec.length:
            # Check before reading so an oversized rogue file is never loaded
            # into memory just to be rejected.
            logger.warning(
                "near block %s has %d bytes, manifest says %d; trying origin",
                path,
                size,
                spec.length,
            )
            return None
        try:
            data = path.read_bytes()
        except OSError as exc:
            logger.warning("near block %s is unreadable: %s", path, exc)
            return None
        if len(data) != spec.length:  # changed between stat and read
            return None
        if hashlib.sha256(data).hexdigest() != spec.sha256:
            logger.warning(
                "near block %s failed sha256 verification; trying origin", path
            )
            return None
        return data


class OriginClient:
    """Streams one block from the offsite source over HTTP into a sink."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport

    def block_url(self, restore_point: str, spec: BlockSpec) -> str:
        return f"{self._base_url}/restore-points/{restore_point}/blocks/{spec.index}"

    async def stream_block(
        self,
        restore_point: str,
        spec: BlockSpec,
        *,
        on_bytes_read: Callable[[int], None],
        consume: Callable[[bytes], Awaitable[None]],
        chunk_size: int = ORIGIN_CHUNK_SIZE,
    ) -> None:
        """Fetch one block, handing fixed-size chunks to ``consume`` as they
        arrive.  At most ``spec.length`` bytes are accepted.

        ``on_bytes_read`` is called synchronously for every chunk received so
        the caller can charge partial transfers even when the fetch fails.
        A short body raises ``OriginTruncated``; anything past the manifest
        length raises ``OriginLengthMismatch``.  Digest checking is left to the
        caller, which hashes the chunks as it stores them.
        """
        url = self.block_url(restore_point, spec)
        received = 0
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout),
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise OriginUnavailable(
                            f"origin returned HTTP {response.status_code} for "
                            f"{restore_point} block {spec.index}"
                        )
                    declared = response.headers.get("content-length")
                    if declared is not None:
                        try:
                            declared_length = int(declared)
                        except ValueError:
                            declared_length = None
                        if declared_length is not None and declared_length > spec.length:
                            raise OriginLengthMismatch(
                                f"origin announced {declared_length} bytes for "
                                f"{restore_point} block {spec.index}, manifest says "
                                f"{spec.length}"
                            )

                    overflow = False
                    async for chunk in response.aiter_bytes(chunk_size):
                        if not chunk:
                            continue
                        remaining = spec.length - received
                        if remaining > 0:
                            take = chunk[:remaining]
                            received += len(take)
                            on_bytes_read(len(take))
                            await consume(take)
                            chunk = chunk[remaining:]
                        if chunk:
                            # Anything past the manifest length means this is
                            # not the block we asked for.  Stop reading and
                            # reject; only bytes we took are charged.
                            overflow = True
                            break
                    if overflow:
                        raise OriginLengthMismatch(
                            f"origin sent more than {spec.length} bytes for "
                            f"{restore_point} block {spec.index}"
                        )
        except (OriginUnavailable, OriginLengthMismatch):
            raise
        except httpx.TimeoutException as exc:
            raise OriginTimeout(
                f"origin timed out fetching {restore_point} block {spec.index}"
            ) from exc
        except httpx.HTTPError as exc:
            if received < spec.length:
                # Some HTTP stacks surface a prematurely closed stream as a
                # protocol error rather than a clean EOF.
                raise OriginTruncated(
                    f"origin stream for {restore_point} block {spec.index} ended "
                    f"after {received} of {spec.length} bytes"
                ) from exc
            raise OriginUnavailable(
                f"origin request failed for {restore_point} block {spec.index}: {exc}"
            ) from exc

        if received != spec.length:
            raise OriginTruncated(
                f"origin sent {received} of {spec.length} bytes for "
                f"{restore_point} block {spec.index}"
            )


class NearPayload:
    """A verified near-store block, already held in memory."""

    source = "near"
    __slots__ = ("body", "size")

    def __init__(self, body: bytes) -> None:
        self.body = body
        self.size = len(body)

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        yield self.body

    async def aclose(self) -> None:
        return None


class OriginPayload:
    """A staged, verified origin block; streamed from disk on demand."""

    source = "origin"
    __slots__ = ("staged", "path", "size", "_entry", "_release", "_closed")

    def __init__(
        self,
        staged: _VerifiedStagedFile,
        entry: StagingEntry,
        release: Callable[[StagingEntry], None],
    ) -> None:
        self.staged = staged
        self.path = staged.path
        self.size = staged.size
        self._entry = entry
        self._release = release
        self._closed = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[bytes]:
        try:
            async for piece in self.staged:
                yield piece
        finally:
            self.close()

    def close(self) -> None:
        """Close this reader and give up its reference on the staged file."""
        if self._closed:
            return
        self._closed = True
        try:
            self.staged.close()
        finally:
            self._release(self._entry)

    async def aclose(self) -> None:
        self.close()


class RestoreService:
    """Combines near reads, budget accounting and de-duplicated origin fetches."""

    def __init__(
        self,
        *,
        near_store: NearStore,
        ledger: EgressLedger,
        origin: OriginClient,
        staging: StagingPool,
    ) -> None:
        self.near_store = near_store
        self.ledger = ledger
        self.origin = origin
        self.staging = staging

    @property
    def in_flight_fetches(self) -> int:
        return self.staging.in_flight_fetches

    async def get_near(self, restore_point: str, spec: BlockSpec) -> NearPayload | None:
        body = await asyncio.to_thread(
            self.near_store.read_verified, restore_point, spec
        )
        if body is None:
            return None
        return NearPayload(body)

    async def open_origin(
        self, restore_point: str, spec: BlockSpec
    ) -> OriginPayload:
        """Join or start the shared origin fetch and wait for a verified file.

        The returned payload owns one reader reference on the staging entry;
        the response must call ``aclose`` exactly once.  If this coroutine is
        cancelled while waiting, the reference is dropped as well.
        """
        entry = self.staging.acquire(
            (restore_point, spec.index),
            spec,
            lambda new_entry: self._origin_fetch(restore_point, spec, new_entry),
        )
        try:
            # The fetch is owned by the staging pool.  Shielding it means a
            # cancelled waiter (client disconnected) only abandons its own
            # await; the fetch keeps running and every other waiter still
            # gets the block.
            await asyncio.shield(entry.task)
            fd = await asyncio.to_thread(self._open_verified, entry)
        except BaseException:
            # Drop the reader reference synchronously so cancellation cannot
            # leak it.  The file stays until the fetch itself is done.
            self.staging.release(entry)
            raise
        return OriginPayload(
            _VerifiedStagedFile(entry.path, entry.size, fd),
            entry,
            self.staging.release,
        )

    async def get_block(self, restore_point: str, spec: BlockSpec) -> BlockPayload:
        """Materialise one block in memory (near path, and tests/tools).

        The HTTP route streams origin blocks straight from staging; this
        convenience method is for callers that really do want the whole body.
        """
        near = await self.get_near(restore_point, spec)
        if near is not None:
            return BlockPayload(body=near.body, source="near")
        payload = await self.open_origin(restore_point, spec)
        try:
            body = await asyncio.to_thread(Path(payload.path).read_bytes)
        finally:
            await payload.aclose()
        return BlockPayload(body=body, source="origin")

    @staticmethod
    def _open_verified(entry: StagingEntry) -> int:
        try:
            return os.open(entry.path, os.O_RDONLY)
        except OSError as exc:
            raise StagingUnavailable(
                f"staged block {entry.path.name} is no longer readable: {exc}"
            ) from exc

    async def _origin_fetch(
        self, restore_point: str, spec: BlockSpec, entry: StagingEntry
    ) -> None:
        ticket = self.ledger.reserve(spec.length)
        if ticket is None:
            raise QuotaExhausted(
                "egress budget cannot cover one full block; refusing origin fetch",
                extra={
                    "block_bytes": spec.length,
                    **self.ledger.snapshot().to_dict(),
                },
            )

        digest = hashlib.sha256()
        read_total = 0
        written = 0

        def on_bytes_read(count: int) -> None:
            nonlocal read_total
            read_total += count

        async def consume(chunk: bytes) -> None:
            nonlocal written
            try:
                await asyncio.to_thread(self._append, entry.path, chunk)
            except OSError as exc:
                raise StagingWriteFailed(
                    f"writing staged block {entry.path.name} failed: {exc}"
                ) from exc
            digest.update(chunk)
            written += len(chunk)

        try:
            await self.origin.stream_block(
                restore_point, spec, on_bytes_read=on_bytes_read, consume=consume
            )
            if written != spec.length:
                raise OriginLengthMismatch(
                    f"staged block for {restore_point}/{spec.index} has "
                    f"{written} of {spec.length} bytes"
                )
            actual = digest.hexdigest()
            if actual != spec.sha256:
                raise OriginChecksumMismatch(
                    f"origin block {restore_point}/{spec.index} failed sha256: "
                    f"expected {spec.sha256}, got {actual}"
                )
        except asyncio.CancelledError:
            # Account before propagating so cancellation cannot leak quota.
            self.ledger.settle(
                ticket, spec.length, charged_bytes=min(read_total, spec.length)
            )
            raise
        except BaseException:
            # Broken stream, bad digest, timeout, HTTP error, failed staging
            # write: charge the bytes that actually arrived and return the
            # unused part of the reservation.  The staging pool removes the
            # partial file once the fetch is done and readers have gone.
            self.ledger.settle(
                ticket, spec.length, charged_bytes=min(read_total, spec.length)
            )
            raise
        else:
            # A complete, verified block was staged; it is charged in full
            # even if every client later disconnects before reading it.
            self.ledger.settle(ticket, spec.length, charged_bytes=spec.length)

    @staticmethod
    def _append(path: Path, chunk: bytes) -> None:
        with open(path, "ab") as handle:
            handle.write(chunk)
