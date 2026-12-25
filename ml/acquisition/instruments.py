"""Auditable IDX instrument master with explicit classification (TASK 123 §3).

The official IDX securities endpoint is blocked (HTTP 403), so this module
reconciles what *is* verifiable:

- the documented project universe (IDXL45) defines what we track;
- a committed public reference table enriches names, listing dates, sectors and
  boards where it overlaps;
- instrument type is classified explicitly from evidence in the name/board and a
  validator rejects treating ETFs, warrants, bonds, rights or REITs as ordinary
  equities.

Every record carries a stable identifier, ticker, instrument type, listing
status, source provenance, verification status and a last-verified timestamp.
Completeness is never claimed: the official universe remains PARTIAL.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.core.aliases import IDX30_TICKERS, LQ45_TICKERS
from app.core.logging import get_logger
from ml.preprocessing.dataset_store import write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = (
    _PROJECT_ROOT / "ml" / "readiness" / "reference" / "idx_universe_reference.json"
)
DEFAULT_OUTPUT = _PROJECT_ROOT / "ml" / "data" / "universe" / "instrument_master.json"

SCHEMA_VERSION = 1
MASTER_VERSION = "task123-2026-11-29"

# Canonical instrument types. Ordinary equities must never be confused with the
# rest; an unrecognised instrument stays ``unknown`` rather than ``equity``.
INSTRUMENT_TYPES = ("equity", "etf", "warrant", "bond", "right", "reit", "unknown")
LISTING_STATUSES = ("active", "suspended", "delisted", "new_listing", "unknown")

# Name markers that indicate a non-equity instrument. Checked before the equity
# convention ("Tbk.") so an ETF cannot be misclassified.
_NON_EQUITY_MARKERS = {
    "etf": ("ETF", "EXCHANGE TRADED FUND", "REKSA DANA"),
    "warrant": ("WARRANT", "WARAN", "WARAN SERI"),
    "bond": ("OBLIGASI", "BOND", "SUKUK"),
    "right": ("RIGHT", "HAK MEMESAN"),
    "reit": ("DIRE", "REAL ESTATE INVESTMENT"),
}

_EQUITY_SUFFIX_RE = re.compile(r"\bTBK\.?\b", re.IGNORECASE)
_TICKER_RE = re.compile(r"^[A-Z]{4}$")


class InstrumentMasterError(ValueError):
    """Raised when an instrument record violates the documented schema."""


@dataclass
class Instrument:
    instrument_id: str
    ticker: str
    instrument_type: str
    listing_status: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    subsector: Optional[str] = None
    board: Optional[str] = None
    listing_date: Optional[str] = None
    delisting_date: Optional[str] = None
    shares_outstanding: Optional[int] = None
    previous_tickers: List[str] = field(default_factory=list)
    source_provenance: Dict[str, str] = field(default_factory=dict)
    verification_status: str = "PARTIAL"
    last_verified_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_instrument_type(company_name: Optional[str], board: Optional[str]) -> str:
    """Return an explicit instrument type from evidence only.

    Never returns ``equity`` for a security whose name marks it as something
    else; an ambiguous record stays ``unknown``.
    """
    name = (company_name or "").upper()
    for instrument_type, markers in _NON_EQUITY_MARKERS.items():
        if any(marker in name for marker in markers):
            return instrument_type
    if _EQUITY_SUFFIX_RE.search(company_name or ""):
        return "equity"
    # A four-letter ticker on a normal board without a marker is still
    # ambiguous; do not assert "equity" from silence.
    return "unknown"


def _instrument_id(ticker: str) -> str:
    return f"IDX:{ticker}"


def _load_reference(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    instruments = payload.get("instruments") or []
    result: Dict[str, Dict[str, Any]] = {}
    for item in instruments:
        ticker = str(item.get("ticker", "")).upper()
        if ticker:
            result[ticker] = item
    # Compact ticker-only payloads have no metadata to merge.
    return result


def build_instrument_master(
    *,
    tracked_tickers: Optional[Iterable[str]] = None,
    reference_path: Path = DEFAULT_REFERENCE,
    verified_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the tracked instrument master, enriched from the reference.

    The tracked set defaults to the documented LQ45 list (which is a superset of
    IDX30). Records are never invented: a ticker absent from the reference keeps
    ``None`` metadata and an explicit ``unknown`` status is not upgraded.
    """
    tracked = list(tracked_tickers) if tracked_tickers else list(LQ45_TICKERS)
    reference = _load_reference(Path(reference_path))
    verified_at = verified_at or datetime.now(timezone.utc).isoformat()

    idx30 = set(IDX30_TICKERS)
    instruments: List[Instrument] = []
    for ticker in sorted({str(t).upper() for t in tracked}):
        if not _TICKER_RE.fullmatch(ticker):
            raise InstrumentMasterError(f"Invalid IDX ticker: {ticker!r}")
        ref = reference.get(ticker, {})
        company_name = ref.get("company_name")
        board = ref.get("board")
        provenance: Dict[str, str] = {"ticker": "app/core/aliases.py"}
        if company_name:
            provenance["company_name"] = "public_reference"
        if ref.get("listing_date"):
            provenance["listing_date"] = "public_reference"
        if ref.get("sector"):
            provenance["sector"] = "public_reference"
        if ref.get("shares_outstanding"):
            provenance["shares_outstanding"] = "public_reference"

        instrument_type = classify_instrument_type(company_name, board)
        # A tracked 4-letter ticker with no reference metadata stays unknown type.
        verification = "VERIFIED" if company_name and ref.get("listing_date") else "PARTIAL"

        instruments.append(Instrument(
            instrument_id=_instrument_id(ticker),
            ticker=ticker,
            instrument_type=instrument_type,
            listing_status="active" if ticker in idx30 or ref else "unknown",
            company_name=company_name,
            sector=ref.get("sector"),
            subsector=None,
            board=board,
            listing_date=ref.get("listing_date"),
            delisting_date=None,
            shares_outstanding=ref.get("shares_outstanding"),
            previous_tickers=[],
            source_provenance=provenance,
            verification_status=verification,
            last_verified_at=verified_at,
        ))

    type_counts: Dict[str, int] = {name: 0 for name in INSTRUMENT_TYPES}
    status_counts: Dict[str, int] = {name: 0 for name in LISTING_STATUSES}
    verification_counts: Dict[str, int] = {}
    for instrument in instruments:
        type_counts[instrument.instrument_type] = type_counts.get(instrument.instrument_type, 0) + 1
        status_counts[instrument.listing_status] = status_counts.get(instrument.listing_status, 0) + 1
        verification_counts[instrument.verification_status] = (
            verification_counts.get(instrument.verification_status, 0) + 1
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "master_version": MASTER_VERSION,
        "generated_at": verified_at,
        "scope": "IDXL45_TRACKED",
        "complete": False,
        "completion_reason": (
            "The official IDX securities endpoint returns HTTP 403; only "
            "documented tracked instruments are represented."
        ),
        "sources": [
            {
                "id": "tracked_universe",
                "name": "Documented IDX30 + LQ45 tickers",
                "location": "app/core/aliases.py",
            },
            {
                "id": "public_reference",
                "name": "Public listed-companies reference (metadata only)",
                "location": str(reference_path),
                "authority": "community reference, not an exchange decree",
            },
            {
                "id": "idx_official_securities",
                "name": "Official IDX securities endpoint",
                "verification": "blocked_http_403",
            },
        ],
        "counts": {
            "total": len(instruments),
            "by_type": type_counts,
            "by_status": status_counts,
            "by_verification": verification_counts,
        },
        "instruments": [instrument.to_dict() for instrument in instruments],
    }


def validate_master(master: Dict[str, Any]) -> List[str]:
    """Return a list of schema violations (empty means valid)."""
    errors: List[str] = []
    seen_ids: set[str] = set()
    seen_tickers: set[str] = set()
    for item in master.get("instruments", []):
        ticker = item.get("ticker", "")
        if not _TICKER_RE.fullmatch(str(ticker)):
            errors.append(f"invalid ticker: {ticker!r}")
        if item.get("instrument_type") not in INSTRUMENT_TYPES:
            errors.append(f"{ticker}: invalid instrument_type {item.get('instrument_type')!r}")
        if item.get("listing_status") not in LISTING_STATUSES:
            errors.append(f"{ticker}: invalid listing_status {item.get('listing_status')!r}")
        if not item.get("instrument_id"):
            errors.append(f"{ticker}: missing instrument_id")
        if not item.get("source_provenance"):
            errors.append(f"{ticker}: missing source_provenance")
        if not item.get("last_verified_at"):
            errors.append(f"{ticker}: missing last_verified_at")
        instrument_id = str(item.get("instrument_id"))
        if instrument_id in seen_ids:
            errors.append(f"duplicate instrument_id: {instrument_id}")
        seen_ids.add(instrument_id)
        if ticker in seen_tickers:
            errors.append(f"duplicate ticker: {ticker}")
        seen_tickers.add(ticker)
        # Guard against mislabelling a non-equity marker as equity.
        if item.get("instrument_type") == "equity":
            name = (item.get("company_name") or "").upper()
            if any(
                marker in name
                for markers in _NON_EQUITY_MARKERS.values()
                for marker in markers
            ):
                errors.append(f"{ticker}: classified as equity but name marks a non-equity")
    return errors


def save_master(master: Dict[str, Any], path: Path = DEFAULT_OUTPUT) -> Path:
    errors = validate_master(master)
    if errors:
        raise InstrumentMasterError(
            "Instrument master failed validation: " + "; ".join(errors[:10])
        )
    write_json_atomic(Path(path), master)
    logger.info("Saved instrument master (%d instruments) to %s",
                master["counts"]["total"], path)
    return Path(path)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from app.core.logging import setup_logging

    parser = argparse.ArgumentParser(description="Build the tracked instrument master.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args(argv)

    setup_logging()
    master = build_instrument_master(reference_path=args.reference)
    save_master(master, args.output)
    print(json.dumps({
        "scope": master["scope"],
        "complete": master["complete"],
        "counts": master["counts"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
