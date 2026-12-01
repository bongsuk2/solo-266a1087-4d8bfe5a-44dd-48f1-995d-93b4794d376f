"""Error types mapped to HTTP responses by the restore API."""

from __future__ import annotations

from typing import Any


class RestoreError(Exception):
    """Base class for errors that should be rendered as a JSON error body."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self, message: str, *, code: str | None = None, extra: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        self.extra: dict[str, Any] = dict(extra or {})

    def as_error_object(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.extra}


class RestorePointNotFound(RestoreError):
    status_code = 404
    code = "restore_point_not_found"


class BlockNotFound(RestoreError):
    status_code = 404
    code = "block_not_found"


class QuotaExhausted(RestoreError):
    """Not enough egress budget left to pay for a whole block."""

    status_code = 507
    code = "origin_budget_exhausted"


class StagingExhausted(RestoreError):
    """The staging pool cannot reserve one whole block for a new fetch."""

    status_code = 507
    code = "staging_capacity_exhausted"


class StagingUnavailable(RestoreError):
    """The staging area itself is unusable (cannot create or open files)."""

    status_code = 503
    code = "staging_unavailable"


class StagingWriteFailed(RestoreError):
    """Writing the verified origin stream to staging failed."""

    status_code = 500
    code = "staging_write_failed"


class OriginUnavailable(RestoreError):
    status_code = 502
    code = "origin_unavailable"


class OriginTimeout(RestoreError):
    status_code = 504
    code = "origin_timeout"


class OriginTruncated(RestoreError):
    """The origin stream ended before a full block arrived."""

    status_code = 502
    code = "origin_truncated"


class OriginLengthMismatch(RestoreError):
    status_code = 502
    code = "origin_length_mismatch"


class OriginChecksumMismatch(RestoreError):
    status_code = 502
    code = "origin_checksum_mismatch"
