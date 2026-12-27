"""Data-source readiness and acquisition diagnostics (TASK 122).

This package measures what FinSentiMind can actually build from free, public,
end-of-day sources. It never invents coverage: missing or unlicensed data is
reported as ``UNAVAILABLE`` together with an explicit reason.
"""

from ml.readiness.status import (
    ALL_STATUSES,
    BASIS_DERIVED,
    BASIS_NONE,
    BASIS_OBSERVED,
    BASIS_PROXY,
    PARTIAL,
    PROXY,
    STALE,
    UNAVAILABLE,
    VERIFIED,
)

__all__ = [
    "ALL_STATUSES",
    "BASIS_DERIVED",
    "BASIS_NONE",
    "BASIS_OBSERVED",
    "BASIS_PROXY",
    "PARTIAL",
    "PROXY",
    "STALE",
    "UNAVAILABLE",
    "VERIFIED",
]
