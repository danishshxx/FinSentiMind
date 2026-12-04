"""Official IDX universe acquisition (TASK 124 Milestone A).

The IDX ``*.co.id`` endpoints are blocked (HTTP 403), but two official,
publicly-accessible sources work from this environment:

1. **idx.id** company-profile page (official IDX domain, Nuxt payload):
   942 emiten with ``KodeEmiten``, ``NamaEmiten``, ``TanggalPencatatan``,
   ``Sektor``, ``SubSektor`` and ``PapanPencatatan``.
2. **KSEI** registered-securities page (official custodian):
   979 share codes with description and share registrar.

This module fetches, caches raw HTML under the gitignored ``ml/data`` tree,
parses both sources, reconciles them, and writes a compact, tracked provenance
summary. It never fabricates a ticker or a listing status: a code present in one
source but not the other is recorded as a discrepancy, not promoted to "listed".

Network I/O lives in ``fetch_*``; parsing is pure over HTML/JSON so tests run
offline against fixtures.
"""

from __future__ import annotations

import json
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core.logging import get_logger
from ml.preprocessing.dataset_store import write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = _PROJECT_ROOT / "ml" / "data" / "universe" / "official"
TRACKED_SUMMARY = (
    _PROJECT_ROOT / "ml" / "readiness" / "reference"
    / "idx_universe_official_summary.json"
)

IDX_PROFILE_URL = "https://www.idx.id/id/perusahaan-tercatat/profil-perusahaan-tercatat/"
KSEI_SHARES_URL = "https://web.ksei.co.id/services/registered-securities/shares"

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Verified Indonesian board labels IDX uses.
BOARD_LABELS = {"Utama", "Pengembangan", "Akselerasi", "Pemantauan Khusus",
                "Ekonomi Baru"}


class OfficialUniverseError(RuntimeError):
    """Raised when an official source cannot be parsed at all."""


@dataclass
class OfficialInstrument:
    ticker: str
    name: Optional[str] = None
    listing_date: Optional[str] = None
    sector: Optional[str] = None
    sub_sector: Optional[str] = None
    board: Optional[str] = None
    share_registrar: Optional[str] = None
    sources: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Network (isolated)
# ---------------------------------------------------------------------------

def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_html(url: str, *, retries: int = 5, timeout: float = 90.0,
               sleep_fn=time.sleep) -> str:
    """Fetch a URL with bounded retry/backoff. Network I/O only."""
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={
                "User-Agent": _USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,*/*",
                "Accept-Language": "id-ID,id;q=0.9,en;q=0.8",
            })
            with urllib.request.urlopen(
                request, timeout=timeout, context=_ssl_context()
            ) as response:
                return response.read().decode("utf-8", "replace")
        except Exception as exc:  # provider outage is reported, never hidden
            last = exc
            logger.warning(
                "Fetch %s failed (attempt %d/%d): %s",
                url, attempt + 1, retries, exc,
            )
            if attempt < retries - 1:
                sleep_fn(3.0 * (2 ** attempt))
    raise OfficialUniverseError(f"Could not fetch {url}: {last}")


def load_or_fetch(url: str, cache_path: Path, *, refresh: bool = False,
                  fetch_fn=fetch_html) -> str:
    """Return cached HTML when present, otherwise fetch and cache it."""
    if not refresh and cache_path.is_file() and cache_path.stat().st_size > 100_000:
        logger.info("Using cached %s", cache_path)
        return cache_path.read_text(encoding="utf-8")
    html = fetch_fn(url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(html, encoding="utf-8")
    logger.info("Cached %s (%d bytes)", cache_path, len(html))
    return html


# ---------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------

def _find_body_end(text: str) -> int:
    start = text.find("{")
    if start < 0:
        return -1
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_top_level(text: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    current = ""
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            current += char
            continue
        if char == '"':
            in_string = True
            current += char
            continue
        if char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        current += char
    if current.strip():
        parts.append(current)
    return parts


def _literal(token: str) -> Any:
    token = token.strip()
    if token.startswith('"'):
        return token[1:-1].replace("\\u002F", "/").replace("\\u0026", "&")
    if token == "!0":
        return True
    if token == "!1":
        return False
    if token == "null":
        return None
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


def _nuxt_arg_map(payload: str) -> Dict[str, Any]:
    """Build the Nuxt minified-arg -> literal mapping at the payload tail.

    The payload is ``(function(a,b,...){ ...body... })(arg0,arg1,...)``. We
    locate the end of the function body, skip the closing paren of the parameter
    group, then take everything inside the trailing argument parens.
    """
    head = re.match(r"\(function\(([^)]*)\)\{", payload)
    if not head:
        return {}
    argnames = [name.strip() for name in head.group(1).split(",")]
    body_end = _find_body_end(payload)
    if body_end < 0:
        return {}

    cursor = body_end + 1
    # Skip the ")" that closes the parameter group, then the "(" of args.
    while cursor < len(payload) and payload[cursor] in " \t\r\n":
        cursor += 1
    if cursor < len(payload) and payload[cursor] == ")":
        cursor += 1
    while cursor < len(payload) and payload[cursor] in " \t\r\n":
        cursor += 1
    if cursor >= len(payload) or payload[cursor] != "(":
        return {}
    # Everything up to the final closing paren is the argument tuple.
    argv = payload[cursor + 1:]
    if argv.endswith(")"):
        argv = argv[:-1]

    values = [_literal(part) for part in _split_top_level(argv)]
    if len(values) != len(argnames):
        return {}
    return dict(zip(argnames, values))


def _resolve(value: Any, mapping: Dict[str, Any], depth: int = 0) -> Any:
    while depth < 10 and isinstance(value, str) and value in mapping and mapping[value] != value:
        value = mapping[value]
        depth += 1
    return value


def parse_idx_profiles(html: str) -> List[OfficialInstrument]:
    """Parse the official idx.id company-profile Nuxt payload."""
    match = re.search(r"window\.__NUXT__=(.*?);?\s*</script>", html, re.S)
    if not match:
        raise OfficialUniverseError("idx.id Nuxt payload not found")
    payload = match.group(1)
    mapping = _nuxt_arg_map(payload)

    instruments: Dict[str, OfficialInstrument] = {}
    for ticker_match in re.finditer(r'KodeEmiten:"([A-Z]{4})"', payload):
        ticker = ticker_match.group(1)
        start = payload.rfind("{", 0, ticker_match.start())
        end = payload.find("}", ticker_match.end())
        chunk = payload[start:end + 1]

        def grab(key: str) -> Any:
            mm = re.search(rf'{key}:("[^"]*"|[A-Za-z_$][\w$]*)', chunk)
            if not mm:
                return None
            raw = mm.group(1)
            if raw.startswith('"'):
                return raw.strip('"')
            return _resolve(raw, mapping)

        listing_date = grab("TanggalPencatatan")
        instruments[ticker] = OfficialInstrument(
            ticker=ticker,
            name=grab("NamaEmiten"),
            listing_date=(listing_date.split("T")[0] if isinstance(listing_date, str) else None),
            sector=grab("Sektor"),
            sub_sector=grab("SubSektor"),
            board=grab("PapanPencatatan"),
            sources=["idx.id_company_profile"],
        )
    if not instruments:
        raise OfficialUniverseError("No KodeEmiten parsed from idx.id payload")
    return list(instruments.values())


def parse_ksei_shares(html: str) -> List[OfficialInstrument]:
    """Parse the KSEI registered-share table."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise OfficialUniverseError("KSEI table not found")
    results: Dict[str, OfficialInstrument] = {}
    for row in table.find_all("tr")[1:]:
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
        if len(cells) < 3:
            continue
        ticker = cells[1].strip().upper()
        if not re.fullmatch(r"[A-Z]{4}", ticker):
            continue
        results[ticker] = OfficialInstrument(
            ticker=ticker,
            name=cells[2] or None,
            share_registrar=cells[3] if len(cells) > 3 else None,
            sources=["ksei_registered_shares"],
        )
    if not results:
        raise OfficialUniverseError("No share codes parsed from KSEI table")
    return list(results.values())


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def reconcile(
    idx_instruments: Iterable[OfficialInstrument],
    ksei_instruments: Iterable[OfficialInstrument],
    *,
    tracked_tickers: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Merge both official sources into one auditable instrument set."""
    idx = {item.ticker: item for item in idx_instruments}
    ksei = {item.ticker: item for item in ksei_instruments}
    all_tickers = sorted(set(idx) | set(ksei))

    merged: List[OfficialInstrument] = []
    for ticker in all_tickers:
        a = idx.get(ticker)
        b = ksei.get(ticker)
        sources = sorted({*(a.sources if a else []), *(b.sources if b else [])})
        merged.append(OfficialInstrument(
            ticker=ticker,
            name=(a.name if a and a.name else (b.name if b else None)),
            listing_date=a.listing_date if a else None,
            sector=a.sector if a else None,
            sub_sector=a.sub_sector if a else None,
            board=a.board if a else None,
            share_registrar=b.share_registrar if b else None,
            sources=sources,
        ))

    idx_only = sorted(set(idx) - set(ksei))
    ksei_only = sorted(set(ksei) - set(idx))
    tracked = {str(t).upper() for t in (tracked_tickers or [])}

    in_idx_tracked = sorted(tracked & set(idx))
    missing_tracked = sorted(tracked - set(idx))

    # Listing-date is only claimed when the official profile provides it.
    with_date = [item for item in merged if item.listing_date]
    with_sector = [item for item in merged if item.sector]

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "idx_profile": {"url": IDX_PROFILE_URL, "count": len(idx)},
            "ksei_shares": {"url": KSEI_SHARES_URL, "count": len(ksei)},
        },
        "counts": {
            "official_identified": len(merged),
            "idx_profile_listed": len(idx),
            "ksei_registered": len(ksei),
            "in_both": len(set(idx) & set(ksei)),
            "idx_only": len(idx_only),
            "ksei_only": len(ksei_only),
            "with_listing_date": len(with_date),
            "with_sector": len(with_sector),
            "tracked_total": len(tracked),
            "tracked_in_idx": len(in_idx_tracked),
            "tracked_missing_from_idx": len(missing_tracked),
        },
        "tracked_missing_from_idx": missing_tracked,
        "idx_only_tickers": idx_only,
        "ksei_only_tickers": ksei_only,
        "board_distribution": _distribution(item.board for item in merged),
        "sector_distribution": _distribution(item.sector for item in merged),
        "instruments": [item.__dict__ for item in merged],
    }


def _distribution(values: Iterable[Optional[str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        key = value if value else "UNKNOWN"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def acquire_official_universe(
    *,
    refresh: bool = False,
    source: str = "both",
    fetch_fn=fetch_html,
    tracked_tickers: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Fetch (or reuse cached) official sources and reconcile them."""
    cache_dir = CACHE_DIR
    idx_html = ""
    ksei_html = ""

    if source in ("both", "idx"):
        idx_html = load_or_fetch(
            IDX_PROFILE_URL, cache_dir / "idx_profiles.html",
            refresh=refresh, fetch_fn=fetch_fn,
        )
    if source in ("both", "ksei"):
        ksei_html = load_or_fetch(
            KSEI_SHARES_URL, cache_dir / "ksei_shares.html",
            refresh=refresh, fetch_fn=fetch_fn,
        )

    idx_instruments = parse_idx_profiles(idx_html) if idx_html else []
    ksei_instruments = parse_ksei_shares(ksei_html) if ksei_html else []

    if tracked_tickers is None:
        from app.core.aliases import LQ45_TICKERS
        tracked_tickers = LQ45_TICKERS

    report = reconcile(idx_instruments, ksei_instruments,
                       tracked_tickers=list(tracked_tickers))
    return report


def write_summary(report: Dict[str, Any], path: Path = TRACKED_SUMMARY) -> Path:
    """Write a compact, tracked provenance summary (no full instrument dump)."""
    summary = {
        "schema_version": 1,
        "generated_at": report["generated_at"],
        "sources": report["sources"],
        "counts": report["counts"],
        "board_distribution": report["board_distribution"],
        "sector_distribution": report["sector_distribution"],
        "tracked_missing_from_idx": report["tracked_missing_from_idx"],
        "idx_only_tickers": report["idx_only_tickers"],
        "ksei_only_tickers": report["ksei_only_tickers"],
        "note": (
            "Official idx.id company profiles + KSEI registered shares, "
            "reconciled. Full instrument dump is cached under the gitignored "
            "ml/data tree; regenerate with "
            "`python -m ml.acquisition.official_universe`."
        ),
    }
    write_json_atomic(Path(path), summary)
    return Path(path)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from app.core.logging import setup_logging

    parser = argparse.ArgumentParser(
        description="Acquire and reconcile the official IDX/KSEI universe."
    )
    parser.add_argument("--refresh", action="store_true", help="Ignore cache.")
    parser.add_argument("--source", choices=["both", "idx", "ksei"], default="both")
    parser.add_argument("--summary", type=Path, default=TRACKED_SUMMARY)
    parser.add_argument("--dump", type=Path, default=CACHE_DIR / "official_universe.json")
    args = parser.parse_args(argv)

    setup_logging()
    report = acquire_official_universe(refresh=args.refresh, source=args.source)
    write_json_atomic(Path(args.dump), report)
    write_summary(report, args.summary)
    print(json.dumps({
        "counts": report["counts"],
        "boards": report["board_distribution"],
        "summary": str(args.summary),
        "dump": str(args.dump),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
