"""Disk staging: byte ceiling, shared fetch, reader pinning and cleanup."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from app.budget import EgressLedger
from app.errors import StagingExhausted
from app.staging import StagingPool
from app.store import NearStore, RestoreService
from common.manifest import parse_manifest
from tests.conftest import make_bytes

BLOCK = 8192


def manifest_for(blocks: int = 2, size: int = BLOCK):
    specs = []
    for index in range(blocks):
        data = make_bytes(f"rp:{index}", size)
        specs.append(
            {
                "index": index,
                "length": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "file": f"{index:06d}.blk",
            }
        )
    return parse_manifest({"restore_points": [{"id": "rp", "blocks": specs}]})


class SlowOrigin:
    """Streams a block in chunks, optionally waiting on a gate."""

    def __init__(self, *, chunk: int = 1024, gate: asyncio.Event | None = None):
        self.calls: list[tuple[str, int]] = []
        self.chunk = chunk
        self.gate = gate
        self.started = asyncio.Event()

    async def stream_block(self, rp, spec, *, on_bytes_read, consume, chunk_size=None):
        self.calls.append((rp, spec.index))
        self.started.set()
        data = make_bytes(f"{rp}:{spec.index}", spec.length)
        for offset in range(0, len(data), self.chunk):
            if self.gate is not None:
                await self.gate.wait()
            piece = data[offset : offset + self.chunk]
            on_bytes_read(len(piece))
            await consume(piece)


def build(tmp_path: Path, *, staging: int = 8 * BLOCK, budget: int = 8 * BLOCK):
    manifest = manifest_for()
    origin = SlowOrigin()
    pool = StagingPool(tmp_path / "staging", staging)
    service = RestoreService(
        near_store=NearStore(tmp_path / "local"),
        ledger=EgressLedger(budget),
        origin=origin,  # type: ignore[arg-type]
        staging=pool,
    )
    return manifest, origin, pool, service


async def test_streams_from_disk_and_reclaims_space(tmp_path):
    manifest, origin, pool, service = build(tmp_path)
    spec = manifest.require_block("rp", 0)
    payload = await service.open_origin("rp", spec)
    pieces = [piece async for piece in payload]
    assert b"".join(pieces) == make_bytes("rp:0", BLOCK)
    assert pool.snapshot().reserved_bytes == 0
    assert pool.snapshot().entries == 0
    assert list((tmp_path / "staging").iterdir()) == []
    assert service.ledger.snapshot().used_bytes == BLOCK


async def test_space_held_until_last_reader_closes(tmp_path):
    manifest, origin, pool, service = build(tmp_path)
    spec = manifest.require_block("rp", 0)
    first = await service.open_origin("rp", spec)
    second = await service.open_origin("rp", spec)
    # The completed fetch is not joined again: this is a fresh, separate fetch.
    assert origin.calls == [("rp", 0), ("rp", 0)]
    await second.aclose()
    assert pool.snapshot().reserved_bytes == BLOCK
    assert first.path.exists()
    await first.aclose()
    assert pool.snapshot().reserved_bytes == 0
    assert not first.path.exists()


async def test_full_block_reservation_refusal_before_origin(tmp_path):
    manifest, origin, pool, service = build(tmp_path, staging=BLOCK - 1)
    spec = manifest.require_block("rp", 0)
    with pytest.raises(StagingExhausted):
        await service.open_origin("rp", spec)
    assert origin.calls == []
    assert service.ledger.snapshot().used_bytes == 0
    assert pool.snapshot().reserved_bytes == 0


async def test_second_fetch_refused_when_space_is_pinned(tmp_path):
    manifest, origin, pool, service = build(tmp_path, staging=BLOCK, budget=2 * BLOCK)
    spec0 = manifest.require_block("rp", 0)
    spec1 = manifest.require_block("rp", 1)
    held = await service.open_origin("rp", spec0)
    with pytest.raises(StagingExhausted):
        await service.open_origin("rp", spec1)
    await held.aclose()
    # Once the first reader is done the space is free again.
    payload = await service.open_origin("rp", spec1)
    assert b"".join([p async for p in payload]) == make_bytes("rp:1", BLOCK)


async def test_concurrent_requests_share_one_staged_file(tmp_path):
    gate = asyncio.Event()
    manifest = manifest_for()
    origin = SlowOrigin(gate=gate)
    pool = StagingPool(tmp_path / "staging", 8 * BLOCK)
    service = RestoreService(
        near_store=NearStore(tmp_path / "local"),
        ledger=EgressLedger(8 * BLOCK),
        origin=origin,  # type: ignore[arg-type]
        staging=pool,
    )
    spec = manifest.require_block("rp", 0)
    tasks = [asyncio.create_task(service.open_origin("rp", spec)) for _ in range(4)]
    await asyncio.wait_for(origin.started.wait(), timeout=5)
    await asyncio.sleep(0.05)
    gate.set()
    payloads = await asyncio.gather(*tasks)
    assert origin.calls == [("rp", 0)]
    assert pool.snapshot().reserved_bytes == BLOCK  # one block, one reservation
    assert service.ledger.snapshot().used_bytes == BLOCK  # one fetch, one charge
    for payload in payloads:
        assert b"".join([p async for p in payload]) == make_bytes("rp:0", BLOCK)
    assert pool.snapshot().reserved_bytes == 0
    assert list((tmp_path / "staging").iterdir()) == []


async def test_disconnected_reader_does_not_disturb_others(tmp_path):
    gate = asyncio.Event()
    manifest = manifest_for()
    origin = SlowOrigin(gate=gate)
    pool = StagingPool(tmp_path / "staging", 8 * BLOCK)
    service = RestoreService(
        near_store=NearStore(tmp_path / "local"),
        ledger=EgressLedger(8 * BLOCK),
        origin=origin,  # type: ignore[arg-type]
        staging=pool,
    )
    spec = manifest.require_block("rp", 0)
    quitter = asyncio.create_task(service.open_origin("rp", spec))
    survivors = [
        asyncio.create_task(service.open_origin("rp", spec)) for _ in range(3)
    ]
    await asyncio.wait_for(origin.started.wait(), timeout=5)
    quitter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await quitter
    gate.set()
    payloads = await asyncio.gather(*survivors)
    for payload in payloads:
        assert b"".join([p async for p in payload]) == make_bytes("rp:0", BLOCK)
    assert origin.calls == [("rp", 0)]
    assert pool.snapshot().reserved_bytes == 0


async def test_failed_fetch_is_not_reused_and_cleans_up(tmp_path):
    manifest, origin, pool, service = build(tmp_path)

    class BadData(SlowOrigin):
        async def stream_block(self, rp, spec, *, on_bytes_read, consume, chunk_size=None):
            self.calls.append((rp, spec.index))
            self.started.set()
            data = b"\x00" * spec.length
            on_bytes_read(len(data))
            await consume(data)

    service.origin = BadData()
    spec = manifest.require_block("rp", 0)
    from app.errors import OriginChecksumMismatch

    with pytest.raises(OriginChecksumMismatch):
        await service.open_origin("rp", spec)
    assert pool.snapshot().reserved_bytes == 0
    assert pool.snapshot().entries == 0
    assert list((tmp_path / "staging").iterdir()) == []

    # A later request starts a fresh fetch rather than reusing the failure.
    service.origin = SlowOrigin()
    payload = await service.open_origin("rp", spec)
    assert b"".join([p async for p in payload]) == make_bytes("rp:0", BLOCK)
    assert service.origin.calls == [("rp", 0)]
