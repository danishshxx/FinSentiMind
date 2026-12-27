"""Instrument classification audit (TASK 124 Milestone A/B).

Guarantees only ordinary equities enter the equity universe. These helpers are
used by tests and the acquisition planner; they never guess a type from silence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

# Name markers that disqualify an instrument from the equity universe.
NON_EQUITY_MARKERS = {
    "etf": ("ETF", "EXCHANGE TRADED", "REKSA DANA"),
    "warrant": ("WARRANT", "WARAN"),
    "bond": ("OBLIGASI", "BOND", "SUKUK"),
    "right": ("HAK MEMESAN",),
    "reit": ("DIRE", "REAL ESTATE INVESTMENT"),
}

VALID_EQUITY_SECTORS = {
    "Barang Baku",
    "Barang Konsumen Non-Primer",
    "Barang Konsumen Primer",
    "Energi",
    "Infrastruktur",
    "Kesehatan",
    "Keuangan",
    "Perindustrian",
    "Properti & Real Estat",
    "Teknologi",
    "Transportasi & Logistik",
}


@dataclass
class ClassifiedInstrument:
    ticker: str
    instrument_type: str  # equity | etf | warrant | bond | right | reit | unknown
    is_equity: bool
    reason: str


def classify_instrument(instrument: Dict[str, Any]) -> ClassifiedInstrument:
    """Classify a single instrument strictly from name + sector evidence."""
    ticker = str(instrument.get("ticker", "")).upper()
    name = (instrument.get("name") or "").upper()
    sector = instrument.get("sector")

    for instrument_type, markers in NON_EQUITY_MARKERS.items():
        if any(marker in name for marker in markers):
            return ClassifiedInstrument(
                ticker, instrument_type, False,
                f"name contains a {instrument_type} marker",
            )

    if sector in VALID_EQUITY_SECTORS:
        return ClassifiedInstrument(ticker, "equity", True, "valid IDX equity sector")

    if sector:
        return ClassifiedInstrument(
            ticker, "unknown", False, f"unexpected sector {sector!r}",
        )

    return ClassifiedInstrument(
        ticker, "unknown", False,
        "no sector (KSEI-only; not proof of current listing)",
    )


def audit_universe(instruments: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Return an equity universe plus an explicit rejection ledger."""
    equity: List[str] = []
    rejected: List[Dict[str, str]] = []
    type_counts: Dict[str, int] = {}

    for instrument in instruments:
        classified = classify_instrument(instrument)
        type_counts[classified.instrument_type] = (
            type_counts.get(classified.instrument_type, 0) + 1
        )
        if classified.is_equity:
            equity.append(classified.ticker)
        else:
            rejected.append({
                "ticker": classified.ticker,
                "instrument_type": classified.instrument_type,
                "reason": classified.reason,
            })

    return {
        "equity_count": len(equity),
        "equity_universe": sorted(equity),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "type_counts": type_counts,
    }
