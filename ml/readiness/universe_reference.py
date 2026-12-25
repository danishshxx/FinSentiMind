"""Public reference universe used to measure IDX coverage honestly.

The official IDX securities endpoint is blocked (HTTP 403) from this
environment, so full completeness cannot be claimed. A community-maintained
public listing table is used purely as a *measurement reference*: coverage is
reported against it, and the table itself is explicitly labelled
non-authoritative.

Network access is isolated in :func:`fetch_reference_html`. Parsing is a pure
function over HTML so tests can inject a local fixture and never touch the
network.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.core.logging import get_logger, setup_logging
from ml.readiness.status import PARTIAL, UNAVAILABLE, VERIFIED

logger = get_logger(__name__)

REFERENCE_NAME = "id.wikipedia.org listed companies table"
REFERENCE_URL = (
    "https://id.wikipedia.org/wiki/"
    "Daftar_perusahaan_yang_tercatat_di_Bursa_Efek_Indonesia"
)
REFERENCE_LICENSE = "CC BY-SA 4.0 (attribution required)"
REFERENCE_AUTHORITY = "community reference, NOT an exchange decree"

DEFAULT_OUTPUT = Path("ml/reports/readiness/universe_reference.json")

# "BEI : AALI" — the ticker follows the exchange prefix.
_TICKER_RE = re.compile(r"\b([A-Z]{4})\s*$")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


@dataclass(frozen=True)
class ReferenceInstrument:
    ticker: str
    company_name: Optional[str] = None
    listing_date: Optional[str] = None
    shares_outstanding: Optional[int] = None
    board: Optional[str] = None
    sector: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "listing_date": self.listing_date,
            "shares_outstanding": self.shares_outstanding,
            "board": self.board,
            "sector": self.sector,
        }


def _clean(value: str) -> Optional[str]:
    text = " ".join(str(value).split())
    return text or None


def _parse_ticker(code_cell: str) -> Optional[str]:
    """Extract a 4-letter ticker from a cell such as 'BEI : AALI'."""
    text = " ".join(str(code_cell).split()).upper()
    if ":" in text:
        text = text.rsplit(":", 1)[-1].strip()
    match = _TICKER_RE.search(text)
    if match:
        return match.group(1)
    bare = re.fullmatch(r"[A-Z]{4}", text)
    return bare.group(0) if bare else None


def _parse_listing_date(cell: str) -> Optional[str]:
    match = _ISO_DATE_RE.search(str(cell))
    return "-".join(match.groups()) if match else None


def _parse_shares(cell: str) -> Optional[int]:
    digits = re.sub(r"[^0-9]", "", str(cell))
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def parse_reference_html(html: str) -> Dict[str, Any]:
    """Parse the public listing table into structured instruments.

    Returns a payload with ``instruments`` and explicit provenance. A missing
    table yields an empty list and ``status=UNAVAILABLE`` rather than an error,
    so a partially-rendered page cannot masquerade as full coverage.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    instruments: List[ReferenceInstrument] = []
    seen = set()

    tables = soup.find_all("table", class_="wikitable") or soup.find_all("table")
    header_index: Dict[str, int] = {}
    for table in tables:
        rows = table.find_all("tr")
        if not rows:
            continue
        header = [_clean(cell.get_text(" ", strip=True)) or ""
                  for cell in rows[0].find_all(["th", "td"])]
        lowered = [name.lower() for name in header]
        if not any("kode" in name for name in lowered):
            continue
        header_index = {name: position for position, name in enumerate(lowered)}
        for row in rows[1:]:
            cells = [_clean(cell.get_text(" ", strip=True)) or ""
                     for cell in row.find_all(["th", "td"])]
            if not cells:
                continue
            code_position = header_index.get("kode", 1)
            if code_position >= len(cells):
                continue
            ticker = _parse_ticker(cells[code_position])
            if not ticker or ticker in seen:
                continue
            seen.add(ticker)
            instruments.append(ReferenceInstrument(
                ticker=ticker,
                company_name=_pick(cells, header_index, "nama perusahaan"),
                listing_date=_parse_listing_date(
                    _pick(cells, header_index, "tanggal pencatatan") or ""
                ),
                shares_outstanding=_parse_shares(
                    _pick(cells, header_index, "jumlah saham") or ""
                ),
                board=_pick(cells, header_index, "papan pencatatan"),
                sector=_pick(cells, header_index, "sektor"),
            ))
        break

    status = PARTIAL if instruments else UNAVAILABLE
    return {
        "schema_version": 1,
        "reference_name": REFERENCE_NAME,
        "reference_url": REFERENCE_URL,
        "reference_license": REFERENCE_LICENSE,
        "authority": REFERENCE_AUTHORITY,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "instrument_count": len(instruments),
        "instruments": [item.to_dict() for item in instruments],
        "limitations": [
            "Community-maintained table; not an exchange decree.",
            "May omit recent listings or delistings.",
            "Used to measure coverage, never as an authoritative feed.",
        ],
    }


def _pick(cells: List[str], header_index: Dict[str, int], name: str) -> Optional[str]:
    position = header_index.get(name)
    if position is None or position >= len(cells):
        return None
    return cells[position] or None


def fetch_reference_html(timeout: float = 40.0) -> str:
    """Fetch the reference page. Network I/O; never called by tests."""
    import urllib.request

    request = urllib.request.Request(
        REFERENCE_URL,
        headers={"User-Agent": "FinSentiMind-readiness/1.0 (research)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def build_reference(html: Optional[str] = None) -> Dict[str, Any]:
    """Build the reference payload, fetching HTML only when not supplied."""
    if html is None:
        html = fetch_reference_html()
    return parse_reference_html(html)


def reference_tickers(reference: Dict[str, Any]) -> set[str]:
    """Extract reference tickers from a full or compact (ticker-only) payload."""
    if "tickers" in reference:
        return {str(t).strip().upper() for t in reference["tickers"] if str(t).strip()}
    return {
        str(item["ticker"]).upper()
        for item in reference.get("instruments", [])
        if item.get("ticker")
    }


def measure_universe_coverage(
    inventory_tickers: Iterable[str],
    reference: Dict[str, Any],
) -> Dict[str, Any]:
    """Measure documented-universe coverage against the public reference.

    Coverage is directional: it answers "how much of the public reference do
    we cover", never "we cover the whole exchange".
    """
    ours = {str(t).strip().upper() for t in inventory_tickers if str(t).strip()}
    reference_tickers_set = reference_tickers(reference)
    covered = sorted(ours & reference_tickers_set)
    missing = sorted(reference_tickers_set - ours)
    unknown_locally = sorted(ours - reference_tickers_set)

    total_reference = len(reference_tickers_set)
    coverage_ratio = (len(covered) / total_reference) if total_reference else 0.0

    status = (
        VERIFIED if coverage_ratio >= 0.99 else PARTIAL
    ) if total_reference else UNAVAILABLE

    return {
        "reference_name": reference.get("reference_name"),
        "reference_status": reference.get("status"),
        "reference_instrument_count": total_reference,
        "documented_instrument_count": len(ours),
        "covered_in_reference": len(covered),
        "coverage_ratio": round(coverage_ratio, 6),
        "coverage_pct": round(coverage_ratio * 100.0, 4),
        "status": status,
        "reference_tickers_not_documented": missing[:50],
        "documented_tickers_absent_from_reference": unknown_locally,
        "notes": [
            "Coverage is measured against a community reference, not the "
            "official IDX securities list.",
            "The official list is blocked (HTTP 403); completeness stays false.",
            "An absent ticker is reported, never invented.",
        ],
    }


def render_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# FinSentiMind — Universe Reference and Coverage",
        "",
        f"**Reference:** {payload.get('reference_name')}",
        f"**Reference status:** {payload.get('reference_status')}",
        f"**Reference instruments:** {payload.get('reference_instrument_count')}",
        f"**Documented instruments:** {payload.get('documented_instrument_count')}",
        f"**Coverage:** {payload.get('coverage_pct')}% "
        f"({payload.get('covered_in_reference')}/"
        f"{payload.get('reference_instrument_count')})",
        f"**Status:** {payload.get('status')}",
        "",
        "> Coverage is measured against a community reference table. The "
        "official IDX securities endpoint returned HTTP 403, so full exchange "
        "completeness is explicitly not claimed.",
        "",
    ]
    absent = payload.get("documented_tickers_absent_from_reference") or []
    if absent:
        lines.extend([
            "## Documented tickers absent from the reference",
            "",
            ", ".join(absent),
            "",
        ])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure IDX universe coverage against a public reference."
    )
    parser.add_argument("--html", type=Path, default=None,
                        help="Local HTML fixture instead of a network fetch.")
    parser.add_argument("--inventory", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    setup_logging()
    html = args.html.read_text(encoding="utf-8") if args.html else None
    reference = build_reference(html)

    from ml.universe.inventory import DEFAULT_OUTPUT as INVENTORY_PATH, build_inventory

    inventory_path = args.inventory or INVENTORY_PATH
    if inventory_path.is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    else:
        inventory = build_inventory()
    tickers = [item["ticker"] for item in inventory["instruments"]]

    coverage = measure_universe_coverage(tickers, reference)
    payload = {**coverage, **{
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_url": reference.get("reference_url"),
        "reference_license": reference.get("reference_license"),
        "reference_instruments": reference.get("instruments", []),
    }}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.output.with_suffix(".md")).write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({
        "reference_instruments": payload["reference_instrument_count"],
        "documented": payload["documented_instrument_count"],
        "coverage_pct": payload["coverage_pct"],
        "status": payload["status"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
