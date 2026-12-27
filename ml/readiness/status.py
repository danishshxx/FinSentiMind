"""Canonical availability vocabulary shared by readiness and Data Health.

Only five statuses are allowed so a reader cannot mistake an estimate for an
observation:

- ``VERIFIED``    read from a named source and checked this sprint
- ``PARTIAL``     some real coverage exists, but it is incomplete
- ``PROXY``       a derived/estimated signal, never actual investor money flow
- ``UNAVAILABLE`` no verified source; never fabricated
- ``STALE``       real data exists but is older than the freshness threshold
"""

from __future__ import annotations

from typing import Dict, Iterable, List

VERIFIED = "VERIFIED"
PARTIAL = "PARTIAL"
PROXY = "PROXY"
UNAVAILABLE = "UNAVAILABLE"
STALE = "STALE"

ALL_STATUSES: List[str] = [VERIFIED, PARTIAL, PROXY, UNAVAILABLE, STALE]

# How a value was produced. Observations are kept separate from derivations.
BASIS_OBSERVED = "observed"
BASIS_DERIVED = "derived"
BASIS_PROXY = "proxy"
BASIS_NONE = "none"

ALL_BASES: List[str] = [BASIS_OBSERVED, BASIS_DERIVED, BASIS_PROXY, BASIS_NONE]


def is_valid_status(value: str) -> bool:
    return value in ALL_STATUSES


def is_valid_basis(value: str) -> bool:
    return value in ALL_BASES


def summarize_statuses(entries: Iterable[str]) -> Dict[str, int]:
    """Count statuses using the full vocabulary so zeros are explicit."""
    counts = {status: 0 for status in ALL_STATUSES}
    for status in entries:
        if status in counts:
            counts[status] += 1
    return counts
