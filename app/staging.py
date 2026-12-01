"""Disk-backed staging for offsite blocks, shared by one origin fetch.

An origin block is never handed to a client straight off the network.  It is
streamed into a temporary file in fixed-size chunks, hashed and length-checked
while it arrives, and only a fully verified file is published to readers.  That
gives three properties the restore path needs:

* memory use does not grow with block size, on either the receive or the send
  side;
* a client that reads slowly (or disconnects) does not hold up any other
  client, because every reader has its own file descriptor;
* concurrent requests for the same block share one staged file and therefore
  one origin fetch.

The pool also owns a configurable byte ceiling.  A new origin fetch must reserve
the *whole* block before the origin is contacted; if the ceiling cannot cover
it the fetch is refused and the near store is still served normally.  The
reservation is released only after the fetch has finished and every request
using the staged file has finished or gone away, then the file is unlinked.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

from common.manifest import BlockSpec

from .errors import StagingExhausted, StagingUnavailable

logger = logging.getLogger(__name__)

DEFAULT_STAGING_DIR = Path(tempfile.gettempdir()) / "gsb-staging"
DEFAULT_STAGING_BUDGET_BYTES = 64 * 1024 * 1024

StagingRunner = Callable[["StagingEntry"], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class StagingSnapshot:
    limit_bytes: int
    reserved_bytes: int
    entries: int

    @property
    def used_bytes(self) -> int:
        return self.reserved_bytes

    @property
    def remaining_bytes(self) -> int:
        return max(0, self.limit_bytes - self.reserved_bytes)

    def to_dict(self) -> dict[str, int]:
        return {
            "limit_bytes": self.limit_bytes,
            "used_bytes": self.used_bytes,
            "reserved_bytes": self.reserved_bytes,
            "remaining_bytes": self.remaining_bytes,
            "entries": self.entries,
        }


class StagingEntry:
    """One staged block: a reserved size, a temp file and its fetch task."""

    __slots__ = (
        "key",
        "spec",
        "path",
        "size",
        "task",
        "users",
        "retired",
        "fetch_ok",
        "discarded",
    )

    def __init__(
        self, key: tuple[str, int], spec: BlockSpec, path: Path, size: int
    ) -> None:
        self.key = key
        self.spec = spec
        self.path = path
        self.size = size
        # The fetch is owned by the pool, not by any request task: a
        # disconnecting client only drops its reader reference.
        self.task: asyncio.Task[None] | None = None
        self.users = 0
        self.retired = False
        self.fetch_ok = False
        self.discarded = False


class StagingPool:
    """Byte-capped collection of in-flight and reader-pinned staged blocks."""

    def __init__(
        self,
        root: Path = DEFAULT_STAGING_DIR,
        limit_bytes: int = DEFAULT_STAGING_BUDGET_BYTES,
    ) -> None:
        if limit_bytes < 0:
            raise ValueError("limit_bytes must be >= 0")
        self._root = Path(root)
        self._limit = limit_bytes
        self._reserved = 0
        self._entries: dict[tuple[str, int], StagingEntry] = {}
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StagingUnavailable(
                f"cannot create staging directory {self._root}: {exc}"
            ) from exc

    @property
    def root(self) -> Path:
        return self._root

    @property
    def limit_bytes(self) -> int:
        return self._limit

    @property
    def in_flight_fetches(self) -> int:
        return sum(
            1
            for entry in self._entries.values()
            if entry.task is not None and not entry.task.done()
        )

    def snapshot(self) -> StagingSnapshot:
        return StagingSnapshot(
            limit_bytes=self._limit,
            reserved_bytes=self._reserved,
            entries=len(self._entries),
        )

    def _reserve(self, amount: int) -> bool:
        """Reserve the whole block synchronously; no await can split the check."""
        if amount > self._limit - self._reserved:
            return False
        self._reserved += amount
        return True

    def _release(self, amount: int) -> None:
        if amount > self._reserved:
            raise RuntimeError("releasing more staging than is reserved")
        self._reserved -= amount

    def acquire(
        self,
        key: tuple[str, int],
        spec: BlockSpec,
        runner_factory: StagingRunner,
    ) -> StagingEntry:
        """Join an existing staged block or start a new one.

        The caller owns one reader reference and must call :meth:`release`
        exactly once.  ``StagingExhausted`` is raised before the origin is
        contacted when there is not enough room for one whole block.
        """
        existing = self._entries.get(key)
        if (
            existing is not None
            and not existing.retired
            and existing.task is not None
            and not existing.task.done()
        ):
            # Join the in-flight fetch.  There is no result cache: a later
            # request after the fetch has finished starts a fresh fetch.
            existing.users += 1
            return existing

        if not self._reserve(spec.length):
            raise StagingExhausted(
                "staging capacity cannot hold one full block; refusing origin fetch",
                extra={
                    "block_bytes": spec.length,
                    **self.snapshot().to_dict(),
                },
            )

        try:
            fd, name = tempfile.mkstemp(
                prefix=f"{key[0]}-{key[1]}-", suffix=".part", dir=self._root
            )
            os.close(fd)
        except OSError as exc:
            self._release(spec.length)
            raise StagingUnavailable(
                f"cannot create a staging file under {self._root}: {exc}"
            ) from exc

        entry = StagingEntry(key, spec, Path(name), spec.length)
        entry.users = 1
        try:
            task = asyncio.ensure_future(runner_factory(entry))
        except BaseException:
            entry.users = 0
            self._discard(entry)
            raise
        entry.task = task
        task.set_name(f"origin-fetch:{key[0]}:{key[1]}")
        self._entries[key] = entry
        # ``add_done_callback`` schedules its callback later on the loop, so a
        # fetch that finishes synchronously is cleaned up right here instead.
        if task.done():
            self._fetch_finished(entry, task)
        else:
            task.add_done_callback(
                lambda finished: self._fetch_finished(entry, finished)
            )
        return entry

    def release(self, entry: StagingEntry) -> None:
        """Drop one reader reference; reclaim space when the last one goes.

        If the fetch is still running, the file must stay put until it ends;
        the fetch's done callback cleans up once ``users`` is zero.
        """
        if entry.users <= 0:
            return
        entry.users -= 1
        if entry.users == 0 and (entry.task is None or entry.task.done()):
            entry.retired = True
            self._discard(entry)

    def _fetch_finished(self, entry: StagingEntry, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            # Retrieve the exception so an abandoned fetch does not log
            # "exception was never retrieved"; every waiter sees it through
            # the task itself.
            entry.fetch_ok = task.exception() is None
        if not entry.fetch_ok:
            # A failed fetch is never reused: later callers start a new one.
            entry.retired = True
        if entry.users == 0:
            entry.retired = True
            self._discard(entry)

    def _discard(self, entry: StagingEntry) -> None:
        """Unlink the staged file, forget the entry and return its reservation."""
        if entry.discarded:
            return
        entry.discarded = True
        if self._entries.get(entry.key) is entry:
            del self._entries[entry.key]
        try:
            entry.path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - best effort cleanup
            logger.warning("could not remove staging file %s: %s", entry.path, exc)
        self._release(entry.size)

    def close(self) -> None:
        """Drop every staged file (used at shutdown)."""
        for entry in list(self._entries.values()):
            task = entry.task
            if task is not None and not task.done():
                task.cancel()
            self._discard(entry)
