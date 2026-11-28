"""Unified data readiness report (TASK 122 §8).

This is the single place that answers "what can FinSentiMind honestly build?"
Every dataset ends up with exactly one status from the shared vocabulary:

    VERIFIED | PARTIAL | PROXY | UNAVAILABLE | STALE

Actual observations, derived metrics and proxies are kept in separate blocks so
a reader cannot confuse a proxy for an observed fact.

The report is built from local artifacts plus the source catalog. All heavy
inputs are injectable so tests never touch the network or the real data dir.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.readiness.catalog import build_source_matrix
from ml.readiness.fields import (
    build_capital_flow_readiness,
    build_fundamental_readiness,
    build_macro_readiness,
)
from ml.readiness.news_coverage import build_news_sentiment_coverage
from ml.readiness.status import (
    ALL_STATUSES,
    PARTIAL,
    STALE,
    UNAVAILABLE,
    VERIFIED,
    summarize_statuses,
)
from ml.readiness.universe_reference import measure_universe_coverage

logger = get_logger(__name__)

DEFAULT_FRESHNESS_DAYS = 7
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Dataset readiness entries
# ---------------------------------------------------------------------------

def _entry(
    dataset: str,
    status: str,
    *,
    coverage: Dict[str, Any] | None = None,
    freshness_days: Optional[int] = None,
    basis: str = "observed",
    reason: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "dataset": dataset,
        "status": status,
        "basis": basis,
        "coverage": coverage or {},
        "freshness_days": freshness_days,
        "provider": provider,
        "reason": reason,
    }


def build_prices_readiness(
    base: Optional[pd.DataFrame],
    as_of: Optional[date] = None,
    freshness_days: int = DEFAULT_FRESHNESS_DAYS,
) -> Dict[str, Any]:
    """EOD price readiness: per-ticker coverage + freshness."""
    if base is None or base.empty or "ticker" not in base.columns:
        return _entry(
            "eod_ohlcv",
            UNAVAILABLE,
            reason="No base dataset available.",
            provider="yfinance",
        )
    latest = pd.to_datetime(base["trading_date"], errors="coerce").max()
    latest_date = latest.date() if pd.notna(latest) else None
    age = (as_of or date.today()) - latest_date if latest_date else None
    age_days = age.days if age is not None else None

    per_ticker = {
        str(ticker): int(count)
        for ticker, count in base.groupby("ticker").size().items()
    }
    min_rows = min(per_ticker.values()) if per_ticker else 0
    max_rows = max(per_ticker.values()) if per_ticker else 0

    status = VERIFIED
    reason = None
    if age_days is not None and age_days > freshness_days:
        status = STALE
        reason = f"Latest trading date is {age_days} day(s) old."
    elif min_rows == 0:
        status = PARTIAL
        reason = "At least one ticker has no price rows."

    return _entry(
        "eod_ohlcv",
        status,
        coverage={
            "tickers": int(base["ticker"].nunique()),
            "rows": int(len(base)),
            "sessions": int(base["trading_date"].nunique()),
            "first_date": _date_str(base["trading_date"].min()),
            "last_date": _date_str(latest),
            "rows_per_ticker_min": min_rows,
            "rows_per_ticker_max": max_rows,
        },
        freshness_days=age_days,
        provider="yfinance",
        reason=reason,
    )


def _date_str(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp.date().isoformat()


def build_field_completeness(base: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Per-field completeness for the core price columns."""
    if base is None or base.empty:
        return {"status": UNAVAILABLE, "fields": {}}
    fields: Dict[str, Dict[str, Any]] = {}
    total = int(len(base))
    for column in ("open", "high", "low", "close", "volume", "return_1d"):
        if column not in base.columns:
            fields[column] = {"present": False, "non_null_pct": 0.0}
            continue
        non_null = int(base[column].notna().sum())
        fields[column] = {
            "present": True,
            "non_null_pct": round(non_null / total * 100.0, 4) if total else 0.0,
        }
    complete = all(
        info.get("present") and info.get("non_null_pct", 0) > 0
        for info in fields.values()
    )
    return {"status": VERIFIED if complete else PARTIAL, "fields": fields}


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------

def build_readiness_report(
    *,
    base: Optional[pd.DataFrame] = None,
    sentiment: Optional[pd.DataFrame] = None,
    articles: Optional[pd.DataFrame] = None,
    inventory: Optional[Dict[str, Any]] = None,
    universe_reference: Optional[Dict[str, Any]] = None,
    statements: Optional[pd.DataFrame] = None,
    capital_flow: Optional[pd.DataFrame] = None,
    macro: Optional[pd.DataFrame] = None,
    price_panel: Optional[pd.DataFrame] = None,
    mapping_report: Optional[Dict[str, Any]] = None,
    acquisition_report: Optional[Dict[str, Any]] = None,
    macro_available: bool = False,
    as_of: Optional[date] = None,
    freshness_days: int = DEFAULT_FRESHNESS_DAYS,
    source_matrix: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose the full readiness report from injected local artifacts."""
    source_matrix = source_matrix or build_source_matrix()

    prices = build_prices_readiness(base, as_of=as_of, freshness_days=freshness_days)
    fields = build_field_completeness(base)

    universe_status: Dict[str, Any]
    if inventory is None:
        universe_status = _entry(
            "idx_universe", UNAVAILABLE,
            reason="No instrument inventory available.",
        )
    elif universe_reference is None:
        universe_status = _entry(
            "idx_universe", PARTIAL,
            coverage={
                "documented": int(inventory.get("counts", {}).get("total", 0)),
                "complete": bool(inventory.get("complete", False)),
            },
            reason=(
                "No measurement reference supplied; documented scope only. "
                "Official IDX list is blocked (HTTP 403)."
            ),
        )
    else:
        measured = measure_universe_coverage(
            [item["ticker"] for item in inventory.get("instruments", [])],
            universe_reference,
        )
        universe_status = _entry(
            "idx_universe",
            PARTIAL if not inventory.get("complete") else VERIFIED,
            coverage={
                "documented": measured["documented_instrument_count"],
                "reference": measured["reference_instrument_count"],
                "covered_pct": measured["coverage_pct"],
                "complete": bool(inventory.get("complete", False)),
            },
            reason=(
                "Coverage measured against a community reference; the official "
                "IDX securities endpoint returned HTTP 403."
            ),
        )

    news = build_news_sentiment_coverage(
        articles=articles,
        base=base,
        sentiment=sentiment,
        mapping_report=mapping_report,
    )
    sentiment_entry = _entry(
        "sentiment",
        news["sentiment_coverage"]["status"],
        coverage={
            "rows_with_news": news["sentiment_coverage"].get("price_rows_with_news", 0),
            "coverage_pct": news["sentiment_coverage"].get("coverage_pct", 0.0),
        },
        basis="derived",
        reason=news["sentiment_coverage"].get("null_semantics"),
    )
    news_entry = _entry(
        "news",
        news["mapping"]["status"] if news["mapping"]["total"] else UNAVAILABLE,
        coverage={
            "articles": news["articles_total"],
            "tickers": news["tickers_with_articles"],
            "mapped": news["mapping"]["mapped"],
            "pending": news["mapping"]["pending_future_session"],
            "quarantined": news["mapping"]["quarantined_unresolvable"],
        },
    )

    fundamentals = build_fundamental_readiness(statements)
    flow = build_capital_flow_readiness(capital_flow, price_panel=price_panel)
    macro = build_macro_readiness(macro)

    datasets = [
        prices,
        _entry(
            "price_fields",
            fields["status"],
            coverage={"fields": fields["fields"]},
        ),
        universe_status,
        _entry(
            "corporate_actions",
            PARTIAL,
            coverage={"source": "yfinance actions columns"},
            reason=(
                "Provider-reported dividends/splits only; official IDX action "
                "disclosures are blocked."
            ),
        ),
        _entry(
            "fundamentals",
            fundamentals["status"],
            coverage={
                "rows": fundamentals["rows"],
                "tickers": fundamentals["tickers_with_data"],
                "available_items": [
                    name for name, info in fundamentals["fields"].items()
                    if info["status"] == VERIFIED
                ],
            },
            reason="No verified fundamental dataset installed." if fundamentals["status"] == UNAVAILABLE else None,
        ),
        _entry(
            "financial_statements",
            fundamentals["status"],
            basis="observed",
            coverage={"metadata": fundamentals["reporting_metadata"]},
            reason="IDX issuer reports returned HTTP 403.",
        ),
        news_entry,
        sentiment_entry,
        _entry(
            "capital_flow",
            flow["actual_transaction_data"]["status"],
            coverage={"actual": flow["actual_transaction_data"]},
            reason=flow["actual_transaction_data"].get("reason"),
        ),
        _entry(
            "capital_flow_proxy",
            flow["derived_market_activity"]["status"],
            basis="proxy",
            coverage={"derived": flow["derived_market_activity"]},
            reason=(
                "Price/volume-derived activity is a proxy, not investor money "
                "flow."
            ),
        ),
        _entry(
            "macro",
            macro["status"],
            coverage={
                "available": macro["available_indicators"],
                "indicators": macro["indicators"],
            },
            reason=None if macro["status"] == VERIFIED else "No macro dataset installed.",
        ),
        _entry(
            "cross_asset",
            UNAVAILABLE,
            reason="Macro yfinance adapters disabled pending licensing review.",
        ),
    ]

    # Acquisition provenance (TASK 123): provider reliability and failures.
    acquisition_summary: Dict[str, Any] = {}
    if acquisition_report:
        acquisition_summary = {
            "provider": acquisition_report.get("provider"),
            "adjusted_prices": acquisition_report.get("adjusted_prices"),
            "price_basis": acquisition_report.get("price_basis"),
            "ok": len(acquisition_report.get("ok", [])),
            "failed": acquisition_report.get("failed", []),
            "empty": acquisition_report.get("empty", []),
            "conflicts": acquisition_report.get("total_conflicts", 0),
            "zero_volume_bars": acquisition_report.get("zero_volume_bars", 0),
            "last_date": acquisition_report.get("last_date"),
            "generated_at": acquisition_report.get("generated_at"),
        }
        failed = acquisition_report.get("failed") or []
        if failed:
            datasets.append(_entry(
                "provider_failures",
                PARTIAL,
                coverage={"failed": failed, "ok": acquisition_summary["ok"]},
                reason=f"{len(failed)} ticker(s) failed provider acquisition.",
            ))

    if macro_available:
        datasets.append(_entry(
            "macro_world_bank",
            VERIFIED,
            basis="observed",
            coverage={"frequency": "annual", "source": "world_bank_open_data"},
            reason=(
                "Annual context only; World Bank is the sole credential-free "
                "macro provider reachable in this environment."
            ),
        ))

    status_counts = summarize_statuses(item["status"] for item in datasets)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of": (as_of or date.today()).isoformat(),
        "freshness_days": freshness_days,
        "status_vocabulary": ALL_STATUSES,
        "dataset_status_counts": status_counts,
        "datasets": datasets,
        "acquisition": acquisition_summary,
        "observations": {
            "prices": prices["coverage"],
            "universe": universe_status["coverage"],
        },
        "derived": {
            "sentiment": sentiment_entry["coverage"],
            "price_fields": fields["fields"],
        },
        "proxies": {
            "capital_flow_activity": flow["derived_market_activity"],
            "rule": flow["proxy_signals"]["rule"],
        },
        "source_status": source_matrix.get("category_status"),
        "source_matrix_generated_at": source_matrix.get("generated_at"),
        "fundamentals": fundamentals,
        "capital_flow": flow,
        "macro": macro,
        "news_sentiment": news,
        "notes": [
            "Every dataset has exactly one status; nothing is assumed available.",
            "Observations, derivations and proxies are reported separately.",
            "UNAVAILABLE means no verified source, never zero.",
        ],
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# FinSentiMind — Data Readiness Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**As of:** {report['as_of']}",
        f"**Freshness threshold:** {report['freshness_days']} day(s)",
        "",
        "## Dataset status",
        "",
        "| Dataset | Status | Basis | Detail |",
        "|---|---|---|---|",
    ]
    for item in report["datasets"]:
        detail = item["reason"] or _coverage_summary(item["coverage"])
        lines.append(
            f"| {item['dataset']} | {item['status']} | {item['basis']} | "
            f"{_one_line(detail) if detail else '—'} |"
        )

    lines.extend([
        "",
        "Status counts: " + ", ".join(
            f"{key}={value}" for key, value in report["dataset_status_counts"].items()
        ),
        "",
        "## Source availability",
        "",
        "| Category | Status |",
        "|---|---|",
    ])
    for category, status in (report.get("source_status") or {}).items():
        lines.append(f"| {category} | {status} |")
    lines.append("")
    return "\n".join(lines)


def _coverage_summary(coverage: Dict[str, Any]) -> str:
    parts = []
    for key in ("tickers", "rows", "articles", "coverage_pct", "covered_pct"):
        if key in coverage:
            parts.append(f"{key}={coverage[key]}")
    return ", ".join(parts)


def _one_line(value: Any) -> str:
    return " ".join(str(value).split())


# ---------------------------------------------------------------------------
# CLI + local artifact loading
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT = _PROJECT_ROOT / "ml" / "reports" / "readiness" / "readiness_report.json"


def load_artifacts(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load local artifacts for the readiness report. Never writes."""
    from ml.preprocessing.dataset_store import resolve_active_dataset_dir

    root = Path(data_dir) if data_dir else resolve_active_dataset_dir(
        _PROJECT_ROOT / "ml" / "data"
    )
    artifacts: Dict[str, Any] = {"data_dir": root}

    base_path = root / "base_dataset.parquet"
    artifacts["base"] = pd.read_parquet(base_path) if base_path.is_file() else None
    sentiment_path = root / "daily_sentiment.parquet"
    artifacts["sentiment"] = (
        pd.read_parquet(sentiment_path) if sentiment_path.is_file() else None
    )

    inventory_path = _PROJECT_ROOT / "ml" / "data" / "universe" / "instrument_inventory.json"
    artifacts["inventory"] = (
        json.loads(inventory_path.read_text(encoding="utf-8"))
        if inventory_path.is_file() else None
    )

    universe_path = (
        _PROJECT_ROOT / "ml" / "readiness" / "reference"
        / "idx_universe_reference.json"
    )
    if universe_path.is_file():
        payload = json.loads(universe_path.read_text(encoding="utf-8"))
        artifacts["universe_reference"] = {
            "reference_name": payload.get("reference_name"),
            "status": payload.get("status") or payload.get("reference_status"),
            "tickers": payload.get("tickers"),
            "instruments": payload.get("instruments", []),
        }
    else:
        artifacts["universe_reference"] = None

    normalized = _PROJECT_ROOT / "ml" / "data" / "universe" / "normalized" / "prices_universe.parquet"
    artifacts["price_panel"] = (
        pd.read_parquet(normalized) if normalized.is_file() else None
    )

    readiness_reports = _PROJECT_ROOT / "ml" / "reports"
    pending_reports = sorted(readiness_reports.glob("pending_news_*.json"))
    if pending_reports:
        try:
            artifacts["mapping_report"] = json.loads(
                pending_reports[-1].read_text(encoding="utf-8")
            )
        except Exception:  # pragma: no cover - malformed audit
            artifacts["mapping_report"] = None
        pending_rows: List[Dict[str, Any]] = []
        report_payload = artifacts["mapping_report"] or {}
        pending_rows.extend(report_payload.get("pending_articles", []) or [])
        pending_rows.extend(report_payload.get("quarantined_articles", []) or [])
        artifacts["articles"] = pd.DataFrame(pending_rows) if pending_rows else None
    else:
        artifacts["mapping_report"] = None
        artifacts["articles"] = None

    try:
        from ml.fundamentals.repository import FundamentalRepository
        statements = FundamentalRepository().statements()
        artifacts["statements"] = statements if not statements.empty else None
    except Exception:  # pragma: no cover - optional subsystem
        artifacts["statements"] = None

    try:
        from ml.capital_flow.repository import CapitalFlowRepository
        flow = CapitalFlowRepository().observations()
        artifacts["capital_flow"] = flow if not flow.empty else None
    except Exception:  # pragma: no cover - optional subsystem
        artifacts["capital_flow"] = None

    try:
        from ml.macro.repository import MacroRepository
        macros = MacroRepository().observations()
        artifacts["macro"] = macros if not macros.empty else None
    except Exception:  # pragma: no cover - optional subsystem
        artifacts["macro"] = None

    return artifacts


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    from app.core.logging import setup_logging

    parser = argparse.ArgumentParser(
        description="Build the data readiness report from local artifacts."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--as-of", type=str, default=None)
    parser.add_argument("--freshness-days", type=int, default=DEFAULT_FRESHNESS_DAYS)
    args = parser.parse_args(argv)

    setup_logging()
    artifacts = load_artifacts(args.data_dir)
    report = build_readiness_report(
        base=artifacts["base"],
        sentiment=artifacts["sentiment"],
        articles=artifacts.get("articles"),
        inventory=artifacts["inventory"],
        universe_reference=artifacts["universe_reference"],
        statements=artifacts["statements"],
        capital_flow=artifacts["capital_flow"],
        macro=artifacts["macro"],
        price_panel=artifacts["price_panel"],
        mapping_report=artifacts.get("mapping_report"),
        as_of=date.fromisoformat(args.as_of) if args.as_of else None,
        freshness_days=args.freshness_days,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.output.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "status_counts": report["dataset_status_counts"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
