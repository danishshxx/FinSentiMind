"""News and sentiment coverage statistics (TASK 122 §6).

Produces measurable coverage from real local artifacts only:

- articles per ticker and per source
- published date versus scraped date lag
- ticker-mapping success (mapped / pending / quarantined)
- sentiment processing success
- daily sentiment coverage against the canonical price rows

NULL sentiment is never counted as neutral. The Asia/Jakarta no-look-ahead rule
lives in the existing alignment pipeline and is not re-implemented here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.preprocessing.dataset_store import resolve_active_dataset_dir, write_json_atomic
from ml.readiness.status import PARTIAL, UNAVAILABLE, VERIFIED

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = _PROJECT_ROOT / "ml" / "reports"
DEFAULT_OUTPUT = DEFAULT_REPORTS_DIR / "readiness" / "news_sentiment_coverage.json"

MARKET_TZ = "Asia/Jakarta"


def _to_frame(articles: Optional[pd.DataFrame]) -> pd.DataFrame:
    if articles is None:
        return pd.DataFrame()
    return articles.copy()


def _count_by(frame: pd.DataFrame, column: str) -> Dict[str, int]:
    if frame.empty or column not in frame.columns:
        return {}
    counts = frame[column].fillna("UNKNOWN").astype(str).value_counts()
    return {str(key): int(value) for key, value in counts.items()}


def publication_lag_days(articles: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Compare article publication and scrape times (never assumed equal)."""
    if articles.empty or not {"published_at", "scraped_at"}.issubset(articles.columns):
        return None
    published = pd.to_datetime(articles["published_at"], errors="coerce", utc=True)
    scraped = pd.to_datetime(articles["scraped_at"], errors="coerce", utc=True)
    lag = (scraped - published).dt.total_seconds() / 86400.0
    valid = lag.dropna()
    if valid.empty:
        return {
            "comparable_articles": 0,
            "note": "No article has both publication and scrape timestamps.",
        }
    return {
        "comparable_articles": int(len(valid)),
        "mean_days": round(float(valid.mean()), 4),
        "median_days": round(float(valid.median()), 4),
        "p90_days": round(float(valid.quantile(0.9)), 4),
        "max_days": round(float(valid.max()), 4),
        "negative_lag_count": int((valid < 0).sum()),
        "over_7_days_count": int((valid > 7).sum()),
        "note": (
            "Negative lag means scraped_at precedes published_at (timestamp "
            "anomaly); such rows are classified reconstructed downstream."
        ),
    }


def mapping_success(
    articles: pd.DataFrame,
    mapping_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ticker-mapping outcome counts with explicit pending/quarantine.

    The per-article frame inside a pending-news report only contains pending
    and quarantined rows, so it cannot describe mapped articles. When a
    ``mapping_report`` counts block is supplied it takes precedence because it
    describes the whole run.
    """
    if mapping_report and "counts" in mapping_report:
        counts = mapping_report["counts"] or {}
        total = int(counts.get("total", 0))
        mapped = int(counts.get("mapped", 0))
        ratio = (mapped / total) if total else 0.0
        return {
            "mapped": mapped,
            "pending_future_session": int(counts.get("pending_future_session", 0)),
            "quarantined_unresolvable": int(
                counts.get("quarantined_unresolvable", 0)
            ),
            "total": total,
            "mapping_success_ratio": round(ratio, 6),
            "status": VERIFIED if total and ratio == 1.0 else (
                PARTIAL if mapped else UNAVAILABLE
            ),
            "source": "pending_news_mapping_report",
            "run_id": mapping_report.get("run_id"),
        }

    if articles.empty or "mapping_status" not in articles.columns:
        return {
            "mapped": 0,
            "pending_future_session": 0,
            "quarantined_unresolvable": 0,
            "total": int(len(articles)),
            "mapping_success_ratio": 0.0,
            "status": UNAVAILABLE,
            "note": "No per-article mapping audit available.",
        }
    total = int(len(articles))
    status_counts = _count_by(articles, "mapping_status")
    mapped = int(status_counts.get("MAPPED", 0))
    ratio = (mapped / total) if total else 0.0
    return {
        "mapped": mapped,
        "pending_future_session": int(status_counts.get("PENDING_FUTURE_SESSION", 0)),
        "quarantined_unresolvable": int(
            status_counts.get("QUARANTINED_UNRESOLVABLE", 0)
        ),
        "total": total,
        "mapping_success_ratio": round(ratio, 6),
        "status": VERIFIED if total and ratio == 1.0 else (
            PARTIAL if mapped else UNAVAILABLE
        ),
        "source": "per_article_audit",
    }


def daily_sentiment_coverage(
    base: Optional[pd.DataFrame],
    sentiment: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Measure sentiment coverage against canonical price rows."""
    if base is None or base.empty:
        return {
            "status": UNAVAILABLE,
            "note": "No base dataset; sentiment coverage cannot be measured.",
        }
    price_rows = int(len(base))
    if "news_count" in base.columns:
        rows_with_news = int((base["news_count"].fillna(0) > 0).sum())
        tickers_with_news = int(
            base.loc[base["news_count"].fillna(0) > 0, "ticker"].nunique()
        )
        sessions_with_news = int(
            base.loc[base["news_count"].fillna(0) > 0, "trading_date"].nunique()
        )
    else:
        rows_with_news = tickers_with_news = sessions_with_news = 0

    sentiment_rows = 0 if sentiment is None or sentiment.empty else int(len(sentiment))
    processing_success = None
    if sentiment is not None and not sentiment.empty and "news_count" in sentiment.columns:
        positive = int((sentiment["news_count"].fillna(0) > 0).sum())
        processing_success = {
            "rows": int(len(sentiment)),
            "rows_with_news": positive,
            "mean_articles_per_row": round(
                float(sentiment["news_count"].fillna(0).mean()), 4
            ),
        }

    coverage_pct = (rows_with_news / price_rows * 100.0) if price_rows else 0.0
    status = VERIFIED if rows_with_news and coverage_pct >= 99 else (
        PARTIAL if rows_with_news else UNAVAILABLE
    )
    return {
        "price_rows": price_rows,
        "sentiment_rows": sentiment_rows,
        "price_rows_with_news": rows_with_news,
        "tickers_with_news": tickers_with_news,
        "sessions_with_news": sessions_with_news,
        "coverage_pct": round(coverage_pct, 4),
        "processing_success": processing_success,
        "status": status,
        "null_semantics": "NULL sentiment means no matched article, never neutral.",
    }


def build_news_sentiment_coverage(
    *,
    articles: Optional[pd.DataFrame] = None,
    base: Optional[pd.DataFrame] = None,
    sentiment: Optional[pd.DataFrame] = None,
    data_dir: Optional[Path] = None,
    mapping_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose per-ticker/source/lag/mapping/coverage statistics."""
    articles = _to_frame(articles)
    per_ticker = _count_by(articles, "ticker")
    per_source = _count_by(articles, "source")

    by_article_status = dict(mapping_success(articles, mapping_report))
    sentiment_cov = daily_sentiment_coverage(base, sentiment)

    tickers_measured = int(base["ticker"].nunique()) if base is not None and "ticker" in getattr(base, "columns", []) else 0
    tickers_with_articles = len(per_ticker)
    ticker_mapping_pct = (
        tickers_with_articles / tickers_measured * 100.0 if tickers_measured else 0.0
    )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timezone": MARKET_TZ,
        "articles_total": int(len(articles)),
        "tickers_measured": tickers_measured,
        "tickers_with_articles": tickers_with_articles,
        "ticker_mapping_pct": round(ticker_mapping_pct, 4),
        "articles_per_ticker": per_ticker,
        "articles_per_source": per_source,
        "publication_vs_scrape_lag": publication_lag_days(articles),
        "mapping": by_article_status,
        "sentiment_coverage": sentiment_cov,
        "data_dir": str(data_dir) if data_dir else None,
        "notes": [
            "Coverage is measured from local artifacts; nothing is fabricated.",
            "Articles without a mapped session stay pending and are reprocessable.",
            "Sentiment coverage is not increased by filling NULLs with neutrals.",
        ],
    }


def load_local_artifacts(
    data_dir: Optional[Path] = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Optional[pd.DataFrame]]:
    """Load base/sentiment artifacts and the latest pending-news audit."""
    root = Path(data_dir) if data_dir else resolve_active_dataset_dir(_PROJECT_ROOT / "ml" / "data")
    base = sentiment = None

    base_path = root / "base_dataset.parquet"
    if base_path.is_file():
        base = pd.read_parquet(base_path)
    sentiment_path = root / "daily_sentiment.parquet"
    if sentiment_path.is_file():
        sentiment = pd.read_parquet(sentiment_path)

    articles = None
    mapping_report: Optional[Dict[str, Any]] = None
    pending_reports = sorted(reports_dir.glob("pending_news_*.json"))
    if pending_reports:
        mapping_report = json.loads(pending_reports[-1].read_text(encoding="utf-8"))
        rows: List[Dict[str, Any]] = []
        rows.extend(mapping_report.get("pending_articles", []) or [])
        rows.extend(mapping_report.get("quarantined_articles", []) or [])
        rows.extend(mapping_report.get("mapped_articles", []) or [])
        articles = pd.DataFrame(rows) if rows else None

    return {
        "base": base,
        "sentiment": sentiment,
        "articles": articles,
        "mapping_report": mapping_report,
    }


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Measure news and sentiment coverage from local artifacts."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    from app.core.logging import setup_logging

    setup_logging()
    artifacts = load_local_artifacts(args.data_dir, args.reports_dir)
    payload = build_news_sentiment_coverage(
        articles=artifacts["articles"],
        base=artifacts["base"],
        sentiment=artifacts["sentiment"],
        data_dir=args.data_dir,
        mapping_report=artifacts["mapping_report"],
    )
    write_json_atomic(args.output, payload)
    print(json.dumps({
        "articles_total": payload["articles_total"],
        "tickers_with_articles": payload["tickers_with_articles"],
        "mapping": payload["mapping"],
        "sentiment_coverage_pct": payload["sentiment_coverage"].get("coverage_pct"),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
