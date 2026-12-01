"""FastAPI application for block-wise restore from a local near store.

Wire protocol (one block per request)::

    GET /restore-points/{restore_point}/blocks/{block_index}

The response body is the raw, verified block.  ``X-Block-Source`` says whether
it came from ``near`` or ``origin``; failures are JSON objects of the form
``{"error": {"code": ..., "message": ..., ...}}``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from common.manifest import BackupManifest, BlockSpec, load_manifest

from .budget import EgressLedger
from .config import Settings
from .errors import BlockNotFound, RestoreError, RestorePointNotFound
from .staging import StagingPool
from .store import NearStore, OriginClient, RestoreService

logger = logging.getLogger(__name__)


class _BlockResponse(StreamingResponse):
    """Streams a block and releases the payload's staging reader on close.

    The payload's own iterator releases on completion, cancellation and
    disconnect; ``close`` and the background task are idempotent safety nets
    for the case where the body is never iterated at all.
    """

    def __init__(self, payload, **kwargs) -> None:
        if "background" not in kwargs:
            kwargs["background"] = BackgroundTask(payload.aclose)
        super().__init__(payload, **kwargs)
        self._payload = payload
        self._released = False

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            if not self._released:
                self._released = True
                await self._payload.aclose()


@dataclass
class Runtime:
    settings: Settings
    manifest: BackupManifest
    ledger: EgressLedger
    staging: StagingPool
    service: RestoreService


def block_spec_or_404(
    manifest: BackupManifest, restore_point: str, index: int
) -> BlockSpec:
    try:
        return manifest.require_block(restore_point, index)
    except KeyError as exc:
        if restore_point not in manifest.restore_points:
            raise RestorePointNotFound(
                f"unknown restore point {restore_point!r}"
            ) from exc
        raise BlockNotFound(
            f"restore point {restore_point!r} has no block {index}"
        ) from exc


def build_runtime(
    settings: Settings,
    manifest: BackupManifest,
    origin_transport: httpx.AsyncBaseTransport | None = None,
) -> Runtime:
    ledger = EgressLedger(settings.origin_budget_bytes)
    staging = StagingPool(settings.staging_dir, settings.staging_budget_bytes)
    service = RestoreService(
        near_store=NearStore(settings.near_root),
        ledger=ledger,
        origin=OriginClient(
            settings.origin_base_url,
            timeout_seconds=settings.origin_timeout_seconds,
            transport=origin_transport,
        ),
        staging=staging,
    )
    return Runtime(
        settings=settings,
        manifest=manifest,
        ledger=ledger,
        staging=staging,
        service=service,
    )


def create_app(
    *,
    settings: Settings | None = None,
    manifest: BackupManifest | None = None,
    origin_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the restore API.

    The manifest is read when the application starts, so a missing or invalid
    manifest fails the container's startup instead of every request.  Tests
    may pass a pre-parsed ``manifest`` and a mock ``origin_transport``.
    """

    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        loaded_manifest = manifest or load_manifest(settings.manifest_path)
        runtime = build_runtime(settings, loaded_manifest, origin_transport)
        application.state.runtime = runtime
        logger.info(
            "restore API ready: %d restore point(s), budget %d bytes, "
            "staging %d bytes under %s, near store %s, origin %s",
            len(loaded_manifest.restore_points),
            settings.origin_budget_bytes,
            settings.staging_budget_bytes,
            settings.staging_dir,
            settings.near_root,
            settings.origin_base_url,
        )
        try:
            yield
        finally:
            application.state.runtime = None
            runtime.staging.close()

    app = FastAPI(
        title="GSB Block Restore API",
        version="1.0.0",
        description=(
            "Serves backup blocks by restore point and block index. A block is "
            "read from the near store when it verifies; otherwise it is "
            "streamed from the offsite source under a shared egress budget."
        ),
        lifespan=lifespan,
    )
    app.state.runtime = None

    def runtime(request: Request) -> Runtime:
        current = request.app.state.runtime
        if current is None:  # pragma: no cover - requests only after startup
            raise RuntimeError("application is not started")
        return current

    @app.exception_handler(RestoreError)
    async def restore_error_handler(
        request: Request, exc: RestoreError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"error": exc.as_error_object()}
        )

    @app.get("/healthz", tags=["ops"])
    async def healthz(request: Request) -> dict[str, str]:
        rt = runtime(request)
        return {"status": "ok", "origin": rt.settings.origin_base_url}

    @app.get("/budget", tags=["ops"])
    async def budget(request: Request) -> dict[str, object]:
        rt = runtime(request)
        return {
            **rt.ledger.snapshot().to_dict(),
            "staging": rt.staging.snapshot().to_dict(),
        }

    @app.get("/staging", tags=["ops"])
    async def staging(request: Request) -> dict[str, int]:
        return runtime(request).staging.snapshot().to_dict()

    @app.get("/restore-points", tags=["restore"])
    async def list_restore_points(request: Request) -> dict[str, object]:
        loaded = runtime(request).manifest
        return {
            "restore_points": [
                {
                    "id": point.id,
                    "description": point.description,
                    "blocks": len(point.blocks),
                }
                for point in sorted(
                    loaded.restore_points.values(), key=lambda p: p.id
                )
            ]
        }

    @app.get("/restore-points/{restore_point}", tags=["restore"])
    async def get_restore_point(restore_point: str, request: Request) -> dict[str, object]:
        loaded = runtime(request).manifest
        try:
            point = loaded.require_restore_point(restore_point)
        except KeyError:
            raise RestorePointNotFound(f"unknown restore point {restore_point!r}")
        return point.to_dict()

    @app.get(
        "/restore-points/{restore_point}/blocks/{block_index}", tags=["restore"]
    )
    async def get_block(
        restore_point: str, block_index: int, request: Request
    ) -> StreamingResponse:
        rt = runtime(request)
        spec = block_spec_or_404(rt.manifest, restore_point, block_index)

        # Near blocks are small enough to hold in memory and verify synchronously.
        near = await rt.service.get_near(restore_point, spec)
        if near is not None:
            source, payload = near.source, near
        else:
            # Origin blocks must be fully staged and verified before any body
            # byte is sent.  If that fails, the JSON error above is still
            # delivered with the right status code; the client never sees a
            # partial 200.
            payload = await rt.service.open_origin(restore_point, spec)
            source = payload.source

        budget_remaining = str(rt.ledger.snapshot().remaining_bytes)
        return _BlockResponse(
            payload,
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(spec.length),
                "X-Restore-Point": restore_point,
                "X-Block-Index": str(spec.index),
                "X-Block-Source": source,
                "X-Block-Sha256": spec.sha256,
                "X-Budget-Remaining-Bytes": budget_remaining,
            },
        )

    return app

    return app


# ``uvicorn app.main:app`` needs the settings from the environment; importing
# the module outside a configured deployment is done through ``create_app``.
app = create_app()
