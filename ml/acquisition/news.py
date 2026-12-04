"""Local-only news acquisition, mapping and sentiment (TASK 123 §5).

The existing production news pipeline writes to Supabase (forbidden here). This
module fetches public RSS feeds, deduplicates by content hash, maps articles to
tickers strictly via alias evidence, scores sentiment with the existing lexicon
analyzer, and persists a local news store.

Guarantees:

- Asia/Jakarta time is preserved end-to-end. ``published_at`` and ``scraped_at``
  stay distinct; a missing publication timestamp is never silently replaced as
  if it were published "now".
- An article is mapped to a ticker only when an alias matches. Unmatched articles
  are retained with an explicit reason, never assigned a fabricated ticker.
- Sentiment is only computed for mapped articles; absence of sentiment is never
  filled with a neutral score for storage.
- No look-ahead: the daily aggregation stage maps published time to the next
  verified session using the existing pipeline.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from app.core.aliases import NEWS_UNIVERSE_TICKERS, tag_tickers_in_text
from app.core.logging import get_logger
from app.services.sentiment_service import analyze_text

logger = get_logger(__name__)

MARKET_TZ = "Asia/Jakarta"

# Public, unauthenticated feeds only.
DEFAULT_FEEDS: List[Tuple[str, str]] = [
    ("https://www.cnbcindonesia.com/market/rss", "CNBC Indonesia"),
    ("https://www.cnbcindonesia.com/news/rss", "CNBC Indonesia"),
    ("https://finance.detik.com/rss", "Detik Finance"),
    ("https://ekbis.sindonews.com/rss", "Sindonews Ekbis"),
    ("https://katadata.co.id/rss", "Katadata"),
    ("https://www.antaranews.com/rss/ekonomi.xml", "Antara Ekonomi"),
    ("https://www.republika.co.id/rss/ekonomi", "Republika Ekonomi"),
]

NEWS_COLUMNS: List[str] = [
    "article_id",
    "title",
    "url",
    "source",
    "published_at",
    "scraped_at",
    "published_estimated",
    "content_hash",
    "ticker",
    "mapping_status",
    "mapping_reason",
    "sentiment_label",
    "sentiment_score",
    "sentiment_confidence",
]

MAPPING_MAPPED = "MAPPED"
MAPPING_UNMATCHED = "UNMATCHED_NO_TICKER"

_REASON_UNMATCHED = "no_alias_match_in_title"
_REASON_AMBIGUOUS = "multiple_tickers_matched_primary_used"
_REASON_MISSING_PUBLISHED = "published_at_missing_used_scraped_at"


@dataclass
class NewsAcquisitionResult:
    articles: pd.DataFrame
    report: Dict[str, Any] = field(default_factory=dict)


def _content_hash(title: str, url: str) -> str:
    combined = f"{title.strip().lower()}|{url.strip().lower()}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def _to_market_tz(stamp: datetime) -> datetime:
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(_market_zone())


def _market_zone():
    from zoneinfo import ZoneInfo

    return ZoneInfo(MARKET_TZ)


def _parse_entry_time(entry: Dict[str, Any]) -> Tuple[Optional[datetime], bool]:
    """Return (timestamp in market tz, was_estimated)."""
    for key in ("published_parsed", "updated_parsed"):
        value = entry.get(key)
        if value:
            try:
                stamp = datetime(*value[:6], tzinfo=timezone.utc)
                return _to_market_tz(stamp), False
            except (TypeError, ValueError):
                continue
    return None, True


def fetch_feed_articles(
    feeds: Optional[Iterable[Tuple[str, str]]] = None,
    *,
    parser: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch and normalize articles. Returns (articles, feed_errors)."""
    import feedparser

    parser = parser or feedparser
    feed_list = list(feeds) if feeds is not None else list(DEFAULT_FEEDS)
    scraped_at = datetime.now(timezone.utc)
    articles: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for feed_url, source_name in feed_list:
        try:
            parsed = parser.parse(feed_url)
        except Exception as exc:  # provider outage is reported, never hidden
            errors.append({"feed": feed_url, "error": f"{type(exc).__name__}: {exc}"})
            continue
        entries = getattr(parsed, "entries", []) or []
        if not entries:
            errors.append({"feed": feed_url, "error": "empty_feed"})
            continue
        for entry in entries:
            title = str(entry.get("title", "")).strip()
            link = str(entry.get("link", "")).strip()
            if not title or not link:
                continue
            published_at, estimated = _parse_entry_time(entry)
            if published_at is None:
                # Use scrape time as a bounded fallback, but record that it is an
                # estimate rather than a real publication timestamp.
                published_at = _to_market_tz(scraped_at)
                estimated = True
            articles.append({
                "title": title,
                "url": link,
                "source": source_name,
                "published_at": published_at,
                "scraped_at": _to_market_tz(scraped_at),
                "published_estimated": estimated,
                "content_hash": _content_hash(title, link),
            })
    return articles, errors


def map_article_tickers(
    article: Dict[str, Any],
    watch_tickers: Optional[List[str]] = None,
) -> Tuple[Optional[str], str, Optional[str]]:
    """Map a single article to one ticker using alias evidence only."""
    tickers = tag_tickers_in_text(
        article.get("title", ""),
        watch_tickers=watch_tickers or list(NEWS_UNIVERSE_TICKERS),
    )
    if not tickers:
        return None, MAPPING_UNMATCHED, _REASON_UNMATCHED
    if len(tickers) > 1:
        return tickers[0], MAPPING_MAPPED, _REASON_AMBIGUOUS
    return tickers[0], MAPPING_MAPPED, None


def _dedupe(articles: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen: set[str] = set()
    unique: List[Dict[str, Any]] = []
    dropped = 0
    for article in articles:
        content_hash = article["content_hash"]
        if content_hash in seen:
            dropped += 1
            continue
        seen.add(content_hash)
        unique.append(article)
    return unique, dropped


def build_news_dataset(
    articles: List[Dict[str, Any]],
    *,
    watch_tickers: Optional[List[str]] = None,
    analyze: bool = True,
) -> NewsAcquisitionResult:
    """Deduplicate, map and score a list of normalized articles."""
    unique, duplicates = _dedupe(articles)
    rows: List[Dict[str, Any]] = []

    for article in unique:
        ticker, mapping_status, reason = map_article_tickers(article, watch_tickers)
        if article.get("published_estimated") and mapping_status == MAPPING_MAPPED:
            reason = _REASON_MISSING_PUBLISHED if reason is None else f"{reason};{_REASON_MISSING_PUBLISHED}"

        label = score = confidence = None
        if mapping_status == MAPPING_MAPPED and analyze:
            result = analyze_text(article["title"])
            label = result["label"]
            score = result["score"]
            confidence = result["confidence"]

        rows.append({
            "article_id": article["content_hash"][:16],
            "title": article["title"],
            "url": article["url"],
            "source": article["source"],
            "published_at": article["published_at"],
            "scraped_at": article["scraped_at"],
            "published_estimated": bool(article.get("published_estimated", False)),
            "content_hash": article["content_hash"],
            "ticker": ticker,
            "mapping_status": mapping_status,
            "mapping_reason": reason,
            "sentiment_label": label,
            "sentiment_score": score,
            "sentiment_confidence": confidence,
        })

    frame = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    mapped = int((frame["mapping_status"] == MAPPING_MAPPED).sum()) if not frame.empty else 0
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timezone": MARKET_TZ,
        "articles_total": int(len(frame)),
        "duplicates_dropped": int(duplicates),
        "mapped": mapped,
        "unmapped": int(len(frame)) - mapped,
        "mapping_success_pct": round(mapped / len(frame) * 100.0, 4) if len(frame) else 0.0,
        "by_source": _counts(frame, "source"),
        "by_ticker": _counts(frame[frame["mapping_status"] == MAPPING_MAPPED] if not frame.empty else frame, "ticker"),
        "published_estimated": int(frame["published_estimated"].sum()) if not frame.empty else 0,
        "sentiment_scored": int(frame["sentiment_label"].notna().sum()) if not frame.empty else 0,
        "notes": [
            "Only alias-matched articles receive a ticker; others stay UNMATCHED.",
            "Sentiment is computed for mapped articles only, never neutral-filled.",
            "published_at and scraped_at remain distinct Asia/Jakarta timestamps.",
        ],
    }
    return NewsAcquisitionResult(articles=frame, report=report)


def _counts(frame: pd.DataFrame, column: str) -> Dict[str, int]:
    if frame is None or frame.empty or column not in frame.columns:
        return {}
    values = frame[column].dropna().astype(str).value_counts()
    return {str(k): int(v) for k, v in values.items()}


def save_news_store(frame: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Parquet cannot store tz-mixed objects cleanly; persist as ISO strings.
    out = frame.copy()
    for column in ("published_at", "scraped_at"):
        if column in out.columns:
            out[column] = pd.to_datetime(out[column], errors="coerce", utc=True).dt.tz_convert(MARKET_TZ).astype(str)
    _write_atomic(out, path)
    return path


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise
