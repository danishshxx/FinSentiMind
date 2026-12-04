"""Source coverage matrix for free, public, end-of-day data (TASK 122).

Every record is an engineering inventory with the exact evidence gathered in
the TASK 122 sprint (2026-11-28). It is deliberately not a legal opinion:

- ``verification_status`` records what was actually observed, never assumed.
- ``cost`` is ``free`` only for sources with no paid credential or key.
- ``licensing`` states the redistribution boundary, not a permission grant.
- ``retrieval_timestamp`` is the moment that status was last checked.

The matrix can be rendered to Markdown and is safe to call with no network.
Network re-probing lives in :func:`probe_public_sources` and is never invoked
implicitly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ml.readiness.status import (
    PARTIAL,
    PROXY,
    STALE,
    UNAVAILABLE,
    VERIFIED,
)

# ---------------------------------------------------------------------------
# Data categories
# ---------------------------------------------------------------------------

CATEGORY_EOD = "eod_ohlcv"
CATEGORY_UNIVERSE = "idx_universe"
CATEGORY_CORPORATE_ACTIONS = "corporate_actions"
CATEGORY_FUNDAMENTALS = "company_fundamentals"
CATEGORY_FINANCIAL_STATEMENTS = "financial_statements"
CATEGORY_NEWS = "news"
CATEGORY_SENTIMENT = "sentiment"
CATEGORY_CAPITAL_FLOW = "capital_flow"
CATEGORY_MACRO = "macro_indicators"
CATEGORY_CROSS_ASSET = "cross_asset"

CATEGORIES: List[Dict[str, str]] = [
    {"id": CATEGORY_EOD, "label": "EOD OHLCV"},
    {"id": CATEGORY_UNIVERSE, "label": "IDX instrument universe"},
    {"id": CATEGORY_CORPORATE_ACTIONS, "label": "Corporate actions"},
    {"id": CATEGORY_FUNDAMENTALS, "label": "Company fundamentals"},
    {"id": CATEGORY_FINANCIAL_STATEMENTS, "label": "Financial statements"},
    {"id": CATEGORY_NEWS, "label": "News"},
    {"id": CATEGORY_SENTIMENT, "label": "Sentiment"},
    {"id": CATEGORY_CAPITAL_FLOW, "label": "Capital flow"},
    {"id": CATEGORY_MACRO, "label": "Macro indicators"},
    {"id": CATEGORY_CROSS_ASSET, "label": "Cross-asset data"},
]

CATEGORY_LABELS = {item["id"]: item["label"] for item in CATEGORIES}

# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------

SPRINT_PROBE_TS = "2026-11-28T12:32:26+00:00"


@dataclass(frozen=True)
class SourceRecord:
    provider: str
    category: str
    url: Optional[str]
    fields: List[str]
    historical_coverage: str
    update_frequency: str
    cost: str
    licensing: str
    reliability_limitations: List[str]
    retrieval_timestamp: str
    fallback: str
    verification_status: str
    evidence: str
    basis: str = "observed"
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["category_label"] = CATEGORY_LABELS.get(self.category, self.category)
        return payload


# ---------------------------------------------------------------------------
# The inventory
# ---------------------------------------------------------------------------

_NEWS_TERMS = (
    "Personal research use only. No article text is redistributed; only "
    "derived sentiment aggregates leave the local store."
)

SOURCE_CATALOG: List[SourceRecord] = [
    # --- EOD OHLCV ---------------------------------------------------------
    SourceRecord(
        provider="Yahoo Finance via yfinance (.JK)",
        category=CATEGORY_EOD,
        url="https://finance.yahoo.com/quote/BBCA.JK/history",
        fields=["ticker", "trading_date", "open", "high", "low", "close",
                "adj_close", "volume", "dividends", "stock_splits"],
        historical_coverage=(
            "Per-symbol from listing/first provider date; local normalized "
            "layer holds 2024-10-07..2026-11-16 for 45 documented tickers."
        ),
        update_frequency="Daily EOD after IDX close (best effort)",
        cost="free (unauthenticated, rate limited)",
        licensing=(
            "Personal research use only. Redistribution of prices is not "
            "permitted; Yahoo terms are not an exchange licence."
        ),
        reliability_limitations=[
            "Not an authoritative exchange feed; history can be revised.",
            "Not a point-in-time archive: re-ingestion can change past rows.",
            "Symbol suffix .JK required; some tickers are absent or renamed.",
            "Statement differs from IDX-verified closes (audited anomaly).",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback=(
            "Supabase harga_saham read-only snapshot; otherwise report the "
            "symbol UNAVAILABLE rather than fabricate a bar."
        ),
        verification_status=VERIFIED,
        evidence=(
            "BBCA.JK returned 9 sessions (2026-11-10..2026-11-20) in this "
            "sprint; local layer holds 22,593 rows for 45 tickers."
        ),
    ),
    SourceRecord(
        provider="Supabase harga_saham (read-only)",
        category=CATEGORY_EOD,
        url="https://supabase.com",
        fields=["kode_saham", "tanggal", "harga_buka", "harga_tertinggi",
                "harga_terendah", "harga_tutup", "volume"],
        historical_coverage="45 documented tickers, 2024-10-07 onward.",
        update_frequency="Owner-managed ingest",
        cost="free (owner project)",
        licensing="Owner-held data; not redistributed publicly.",
        reliability_limitations=[
            "Snapshot can lag the provider; one audited GOTO volume anomaly.",
            "Read-only in this build: never written to.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="yfinance .JK re-ingestion into the local normalized layer.",
        verification_status=VERIFIED,
        evidence="15,155 raw rows audited historically; 15,018 canonical rows.",
    ),
    # --- Universe ---------------------------------------------------------
    SourceRecord(
        provider="IDX official securities endpoints",
        category=CATEGORY_UNIVERSE,
        url="https://www.idx.co.id/primary/StockData/GetSecuritiesStock",
        fields=["ticker", "company_name", "board", "sector", "listing_date",
                "shares_outstanding", "status"],
        historical_coverage="Authoritative full universe (if reachable).",
        update_frequency="On demand",
        cost="free (public endpoint)",
        licensing="IDX terms apply; redistribution restricted.",
        reliability_limitations=[
            "Returns HTTP 403 from this environment (re-confirmed this sprint).",
            "Gateway timeouts and bot protection observed historically.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback=(
            "Documented project universe (IDX30+LQ45) plus a public reference "
            "list for coverage measurement; completeness stays false."
        ),
        verification_status=UNAVAILABLE,
        evidence=(
            "HTTP 403 on GetSecuritiesStock, GetStockSummary and "
            "ListedCompany/GetCompanyProfiles on 2026-11-28."
        ),
    ),
    SourceRecord(
        provider="Indonesian Wikipedia — listed companies table",
        category=CATEGORY_UNIVERSE,
        url=(
            "https://id.wikipedia.org/wiki/"
            "Daftar_perusahaan_yang_tercatat_di_Bursa_Efek_Indonesia"
        ),
        fields=["ticker", "company_name", "listing_date", "shares_outstanding",
                "board", "sector"],
        historical_coverage="Cumulative listing table (~941 rows this sprint).",
        update_frequency="Community-maintained; irregular",
        cost="free (CC BY-SA)",
        licensing=(
            "CC BY-SA: attribution required. Usable to measure coverage, not "
            "as an authoritative trading feed."
        ),
        reliability_limitations=[
            "Community-maintained: may contain stale or missing rows.",
            "Delistings and relistings are not guaranteed current.",
            "Not an exchange decree: never cited as authoritative.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report universe completeness as false against this reference.",
        verification_status=PARTIAL,
        evidence="One wikitable with 942 rows parsed on 2026-11-28.",
    ),
    SourceRecord(
        provider="FinSentiMind documented inventory (IDXL45)",
        category=CATEGORY_UNIVERSE,
        url=None,
        fields=["ticker", "company_name", "sector", "instrument_status",
                "listing_date", "provenance"],
        historical_coverage="45 documented tickers (IDX30 + 15 LQ45 names).",
        update_frequency="On demand (`ml.universe.inventory`)",
        cost="free (local)",
        licensing="Project-owned metadata, sources cited per field.",
        reliability_limitations=[
            "Scope is a documented project universe, not the full exchange.",
            "15 extra names carry ticker-only metadata (no company/sector).",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Explicit `complete=false` and a completion reason.",
        verification_status=PARTIAL,
        evidence="ml/data/universe/instrument_inventory.json (45 instruments).",
    ),
    # --- Corporate actions ------------------------------------------------
    SourceRecord(
        provider="yfinance dividends & splits",
        category=CATEGORY_CORPORATE_ACTIONS,
        url="https://finance.yahoo.com/quote/BBCA.JK/history",
        fields=["ticker", "trading_date", "dividends", "stock_splits"],
        historical_coverage="Where the provider reports them per symbol.",
        update_frequency="Daily (if the provider publishes)",
        cost="free",
        licensing="Personal research use only; no redistribution.",
        reliability_limitations=[
            "Incomplete and sometimes absent for IDX names.",
            "Not a substitute for IDX corporate-action announcements.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Manual corporate-action import (`ml.fundamentals` schema).",
        verification_status=PARTIAL,
        evidence="Actions columns present and preserved in the normalized layer.",
    ),
    SourceRecord(
        provider="IDX corporate action disclosures",
        category=CATEGORY_CORPORATE_ACTIONS,
        url="https://www.idx.co.id/en/listed-companies/corporate-action",
        fields=["ticker", "action_type", "ex_date", "ratio", "cash_amount"],
        historical_coverage="Official disclosures (if reachable).",
        update_frequency="On announcement",
        cost="free (public site)",
        licensing="IDX terms apply.",
        reliability_limitations=["Site is behind the same 403 protection."],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Manual verified import with source document and page.",
        verification_status=UNAVAILABLE,
        evidence="Blocked by the same IDX 403 observed this sprint.",
    ),
    # --- Fundamentals / statements ---------------------------------------
    SourceRecord(
        provider="IDX issuer financial reports",
        category=CATEGORY_FINANCIAL_STATEMENTS,
        url="https://www.idx.co.id/primary/FinancialReport/GetFinancialReport",
        fields=["revenue", "gross_profit", "operating_income", "net_income",
                "total_assets", "total_liabilities", "equity",
                "operating_cash_flow", "eps", "shares_outstanding"],
        historical_coverage="Official periodic filings (if reachable).",
        update_frequency="Quarterly / annual filings",
        cost="free (public site)",
        licensing="IDX and issuer terms apply; redistribution restricted.",
        reliability_limitations=[
            "HTTP 403 from this environment; automated ingestion not possible.",
            "Line-item taxonomy differs across issuers.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Manual verified import with point-in-time provenance.",
        verification_status=UNAVAILABLE,
        evidence="GetFinancialReport returned HTTP 403 on 2026-11-28.",
    ),
    SourceRecord(
        provider="Manual verified fundamental import",
        category=CATEGORY_FUNDAMENTALS,
        url=None,
        fields=["financial statement line items", "corporate actions",
                "dividend history"],
        historical_coverage="Whatever the owner installs; none installed now.",
        update_frequency="Manual",
        cost="free (owner documents)",
        licensing="Owner responsibility; must be lawfully obtained.",
        reliability_limitations=[
            "No dataset installed in this build, so coverage is zero.",
            "Currency is never converted without an explicit FX source.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report UNAVAILABLE with a reason; never zero-fill.",
        verification_status=UNAVAILABLE,
        evidence="ml/data/fundamentals/ does not exist; statements are empty.",
    ),
    # --- News / sentiment -------------------------------------------------
    SourceRecord(
        provider="CNBC Indonesia search",
        category=CATEGORY_NEWS,
        url="https://www.cnbcindonesia.com/search?query=BBCA",
        fields=["title", "url", "source", "published_at", "scraped_at"],
        historical_coverage="Live search results only; no deep archive.",
        update_frequency="On demand",
        cost="free",
        licensing=_NEWS_TERMS,
        reliability_limitations=[
            "Search pagination is shallow; coverage per ticker varies widely.",
            "Published date is sometimes absent, forcing a scraped_at fallback.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="RSS feeds and other adapters; unmapped articles are queued.",
        verification_status=VERIFIED,
        evidence="Search page returned HTTP 200 in this sprint.",
    ),
    SourceRecord(
        provider="Kontan search",
        category=CATEGORY_NEWS,
        url="https://www.kontan.co.id/search/?search=BBCA",
        fields=["title", "url", "source", "published_at", "scraped_at"],
        historical_coverage="Live search results only.",
        update_frequency="On demand",
        cost="free",
        licensing=_NEWS_TERMS,
        reliability_limitations=["HTML structure changes break parsing."],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="RSS feeds; pending-news queue preserves unmapped articles.",
        verification_status=VERIFIED,
        evidence="Search page returned HTTP 200 in this sprint.",
    ),
    SourceRecord(
        provider="RSS feeds (CNBC, Antara)",
        category=CATEGORY_NEWS,
        url="https://www.antaranews.com/rss/ekonomi.xml",
        fields=["title", "url", "source", "published_at"],
        historical_coverage="Recent items in each feed only.",
        update_frequency="Minutes to hours",
        cost="free",
        licensing=_NEWS_TERMS,
        reliability_limitations=[
            "Feeds expose only the latest window; no backfill.",
            "Ticker mapping depends on alias matching quality.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Site search adapters.",
        verification_status=VERIFIED,
        evidence="CNBC and Antara RSS returned HTTP 200 (XML) this sprint.",
    ),
    SourceRecord(
        provider="Existing sentiment model pipeline",
        category=CATEGORY_SENTIMENT,
        url=None,
        fields=["sentiment_label", "sentiment_score", "news_count",
                "positive_ratio", "negative_ratio", "availability_live_ratio"],
        historical_coverage=(
            "8 matched ticker-sessions out of 15,018 canonical rows (0.05%)."
        ),
        update_frequency="Per refresh run",
        cost="free (local model)",
        licensing="Derived output; no article text redistributed.",
        reliability_limitations=[
            "Very sparse coverage: most rows have no news and stay NULL.",
            "NULL means 'no article', never 'neutral sentiment'.",
            "No look-ahead: articles map to the next verified session.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report coverage as PARTIAL/STALE; never fabricate neutrals.",
        verification_status=PARTIAL,
        evidence="daily_sentiment.parquet has 8 rows across 7 tickers.",
    ),
    # --- Capital flow -----------------------------------------------------
    SourceRecord(
        provider="IDX trading summaries / foreign flow redistributors",
        category=CATEGORY_CAPITAL_FLOW,
        url="https://www.idx.co.id/en/market-data/trading-summary",
        fields=["buy_value", "sell_value", "net_value", "foreign_net",
                "broker_code", "investor_class"],
        historical_coverage="Official aggregates (if reachable and licensed).",
        update_frequency="Daily",
        cost="free to view; redistribution requires agreement",
        licensing="Licensing/redistribution rights not established.",
        reliability_limitations=[
            "HTTP 403 from this environment; no licensed redistributor.",
            "Broker codes identify intermediaries, not beneficial owners.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback=(
            "Report capital flow UNAVAILABLE. Volume/price-derived activity is "
            "labelled PROXY, never actual investor money flow."
        ),
        verification_status=UNAVAILABLE,
        evidence="Same IDX 403; ml/data/capital_flow/ does not exist.",
    ),
    # --- Macro / cross-asset ---------------------------------------------
    SourceRecord(
        provider="World Bank Open Data API",
        category=CATEGORY_MACRO,
        url="https://api.worldbank.org/v2/country/IDN/indicator/NY.GDP.MKTP.CD",
        fields=["GDP", "CPI", "population", "annual aggregates"],
        historical_coverage="Multi-decade annual series for Indonesia.",
        update_frequency="Annual / periodic revisions",
        cost="free (open API, no key)",
        licensing="CC BY 4.0; attribution required.",
        reliability_limitations=[
            "Annual frequency: unusable for daily/quarterly signal.",
            "Values are revised; publication lag is significant.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report as low-frequency context only, never a daily signal.",
        verification_status=VERIFIED,
        evidence=(
            "GDP (2024=1,396.3bn USD, 2025=1,445.6bn USD) and CPI returned "
            "HTTP 200 (lastupdated 2026-11-11)."
        ),
    ),
    SourceRecord(
        provider="Bank Indonesia (JISDOR / BI rate)",
        category=CATEGORY_MACRO,
        url="https://www.bi.go.id/en/statistik/informasi-kurs/jisdor/default.aspx",
        fields=["usd_idr", "bi_rate", "inflation_target"],
        historical_coverage="Official reference rates (if reachable).",
        update_frequency="Daily (JISDOR), monthly (BI rate)",
        cost="free (public site)",
        licensing="BI terms apply.",
        reliability_limitations=[
            "Connection reset from this environment this sprint.",
            "No public JSON API without registration.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Manual verified import; do not invent a rate.",
        verification_status=UNAVAILABLE,
        evidence="RemoteDisconnected on the JISDOR page on 2026-11-28.",
    ),
    SourceRecord(
        provider="BPS (Statistics Indonesia)",
        category=CATEGORY_MACRO,
        url="https://webapi.bps.go.id",
        fields=["CPI", "trade balance", "GDP growth", "unemployment"],
        historical_coverage="Official statistics (API key required).",
        update_frequency="Monthly / quarterly",
        cost="free with registration",
        licensing="BPS terms apply; attribution required.",
        reliability_limitations=[
            "WebAPI requires a per-user key (not a paid dependency, but a "
            "credential this build intentionally does not store).",
            "Site responses were unhelpful without the key this sprint.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="World Bank annual series for slow-moving context.",
        verification_status=UNAVAILABLE,
        evidence="BPS endpoints returned 404 without a registered key.",
    ),
    SourceRecord(
        provider="FRED (St. Louis Fed)",
        category=CATEGORY_MACRO,
        url="https://fred.stlouisfed.org/series/DEXIDUS",
        fields=["DEXIDUS (USD/IDR)", "policy rates", "commodity indices"],
        historical_coverage="Long daily/monthly series.",
        update_frequency="Daily / monthly",
        cost="free API key required",
        licensing="FRED terms; series have individual redistribution notes.",
        reliability_limitations=[
            "API requires a key; CSV endpoint dropped the connection this "
            "sprint (RemoteDisconnected).",
            "DEXIDUS is a Fed noon rate, not the BI JISDOR reference.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report UNAVAILABLE; never fabricate an FX series.",
        verification_status=UNAVAILABLE,
        evidence="API HTTP 400 (no key); CSV RemoteDisconnected on 2026-11-28.",
    ),
    SourceRecord(
        provider="yfinance cross-asset proxies",
        category=CATEGORY_CROSS_ASSET,
        url="https://finance.yahoo.com",
        fields=["USDIDR (IDR=X)", "SP500 (^GSPC)", "DJIA (^DJI)",
                "NASDAQ (^IXIC)", "HSI (^HSI)", "GOLD (GC=F)"],
        historical_coverage="Provider-dependent; long history for indices.",
        update_frequency="Daily",
        cost="free",
        licensing="Personal research use only; no redistribution.",
        reliability_limitations=[
            "Disabled by default in this build "
            "(FINSENTIMIND_ENABLE_MACRO_YFINANCE).",
            "Coal, nickel and CPO have no defensible free symbol.",
        ],
        retrieval_timestamp=SPRINT_PROBE_TS,
        fallback="Report UNAVAILABLE; no speculative commodity symbol.",
        verification_status=UNAVAILABLE,
        evidence="Macro yfinance adapters are disabled pending licence review.",
    ),
]


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_source_matrix(
    catalog: Optional[List[SourceRecord]] = None,
) -> Dict[str, Any]:
    """Return a serialisable matrix grouped by data category."""
    records = catalog if catalog is not None else SOURCE_CATALOG
    by_category: Dict[str, List[Dict[str, Any]]] = {
        item["id"]: [] for item in CATEGORIES
    }
    for record in records:
        by_category.setdefault(record.category, []).append(record.to_dict())

    category_status: Dict[str, str] = {}
    for category, entries in by_category.items():
        category_status[category] = _aggregate_category_status(entries)

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "categories": CATEGORIES,
        "category_status": category_status,
        "sources": [record.to_dict() for record in records],
        "by_category": by_category,
    }


_STATUS_RANK = {VERIFIED: 4, PARTIAL: 3, PROXY: 2, STALE: 1, UNAVAILABLE: 0}


def _aggregate_category_status(entries: List[Dict[str, Any]]) -> str:
    """Best status a category can honestly offer."""
    if not entries:
        return UNAVAILABLE
    return max(
        (entry["verification_status"] for entry in entries),
        key=lambda status: _STATUS_RANK.get(status, 0),
    )


def render_markdown(matrix: Dict[str, Any]) -> str:
    lines = [
        "# FinSentiMind — Source Coverage Matrix",
        "",
        f"**Generated:** {matrix['generated_at']}",
        "",
        "Status vocabulary: VERIFIED, PARTIAL, PROXY, UNAVAILABLE, STALE.",
        "Cost is `free` only where no paid credential is required.",
        "",
        "## Category status",
        "",
        "| Category | Status |",
        "|---|---|",
    ]
    for item in matrix["categories"]:
        lines.append(
            f"| {item['label']} | {matrix['category_status'][item['id']]} |"
        )

    lines.extend([
        "",
        "## Sources",
        "",
        "| Provider | Category | Status | Cost | Coverage | Licensing |",
        "|---|---|---|---|---|---|",
    ])
    for entry in matrix["sources"]:
        lines.append(
            f"| {entry['provider']} | {entry['category_label']} | "
            f"{entry['verification_status']} | {entry['cost']} | "
            f"{_one_line(entry['historical_coverage'])} | "
            f"{_one_line(entry['licensing'])} |"
        )

    lines.extend([
        "",
        "## Reliability limitations and fallbacks",
        "",
    ])
    for entry in matrix["sources"]:
        lines.append(f"### {entry['provider']}")
        lines.append("")
        lines.append(f"- **URL:** {entry['url'] or '—'}")
        lines.append(f"- **Fields:** {', '.join(entry['fields'])}")
        lines.append(f"- **Update frequency:** {entry['update_frequency']}")
        lines.append(f"- **Retrieval timestamp:** {entry['retrieval_timestamp']}")
        lines.append(f"- **Verification:** {entry['verification_status']}")
        lines.append(f"- **Evidence:** {entry['evidence']}")
        lines.append(f"- **Fallback:** {entry['fallback']}")
        for limitation in entry["reliability_limitations"]:
            lines.append(f"- **Limitation:** {limitation}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _one_line(value: str) -> str:
    return " ".join(str(value).split())


# ---------------------------------------------------------------------------
# Optional network probe (never called implicitly)
# ---------------------------------------------------------------------------

_PROBE_TARGETS = [
    ("IDX GetSecuritiesStock",
     "https://www.idx.co.id/primary/StockData/GetSecuritiesStock?start=0&length=5"),
    ("World Bank GDP",
     "https://api.worldbank.org/v2/country/IDN/indicator/NY.GDP.MKTP.CD"
     "?format=json&per_page=1"),
    ("CNBC RSS", "https://www.cnbcindonesia.com/rss"),
    ("Antara RSS", "https://www.antaranews.com/rss/ekonomi.xml"),
]


def probe_public_sources(timeout: float = 20.0) -> List[Dict[str, Any]]:
    """Probe a few public endpoints and report reachability honestly.

    This performs network I/O and is never invoked by tests or by the API.
    A failure is recorded as an error string, not a fabricated success.
    """
    import urllib.error
    import urllib.request

    results: List[Dict[str, Any]] = []
    for name, url in _PROBE_TARGETS:
        checked_at = datetime.now(timezone.utc).isoformat()
        entry: Dict[str, Any] = {"name": name, "url": url, "checked_at": checked_at}
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "FinSentiMind-readiness/1.0 (research)"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                entry["status"] = "reachable"
                entry["http_status"] = int(response.status)
                entry["bytes"] = len(response.read(256))
        except urllib.error.HTTPError as exc:
            entry["status"] = "blocked"
            entry["http_status"] = int(exc.code)
            entry["error"] = f"HTTP {exc.code}"
        except Exception as exc:  # pragma: no cover - network dependent
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
    return results
