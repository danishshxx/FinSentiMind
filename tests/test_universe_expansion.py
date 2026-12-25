"""Universe expansion + calendar boundary tests (TASK 124 Milestone B). Offline."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from ml.acquisition.prices import PriceBuildError, build_clean_prices
from ml.acquisition.universe_expansion import (
    TIER_ACTIVE_LISTED,
    TIER_CORE,
    TIER_LQ45,
    build_expansion_plan,
    load_official,
)
from ml.preprocessing.idx_calendar import load_calendar_source


def _raw(rows):
    return pd.DataFrame(rows)


def test_core_tier_is_the_idx30_baseline():
    plan = build_expansion_plan(TIER_CORE)
    assert plan.tier == TIER_CORE
    assert len(plan.universe) == 30


def test_lq45_tier_has_45_documented_tickers():
    plan = build_expansion_plan(TIER_LQ45)
    assert len(plan.universe) == 45


def test_active_listed_tier_uses_only_sector_bearing_instruments():
    plan = build_expansion_plan(TIER_ACTIVE_LISTED)
    # The official snapshot has 942 sector-bearing instruments.
    assert len(plan.universe) >= 900
    assert len(plan.excluded_no_sector) == 39
    assert plan.verified_calendar_start == "2024-10-07"
    assert "survivorship" in " ".join(plan.notes).lower()


def test_expansion_plan_respects_max_cap():
    plan = build_expansion_plan(TIER_ACTIVE_LISTED, max_instruments=25)
    assert len(plan.universe) == 25


def test_official_snapshot_is_loadable_and_attributed():
    instruments = load_official()
    assert len(instruments) >= 900
    aadi = next(i for i in instruments if i["ticker"] == "AADI")
    assert aadi["sector"] == "Energi"
    assert aadi["listing_date"] == "2024-12-05"


# ---------------------------------------------------------------------------
# Calendar boundary: pre-calendar rows must never be treated as verified
# ---------------------------------------------------------------------------

def _row(ticker, day, price):
    return {
        "ticker": ticker, "trading_date": pd.Timestamp(day),
        "open": price, "high": price + 1, "low": price - 1,
        "close": price + 0.5, "adj_close": price, "volume": 1000,
        "dividends": 0.0, "stock_splits": 0.0, "source": "yfinance",
        "retrieved_at": "2026-11-29T00:00:00+00:00", "price_basis": "unadjusted",
    }


def test_pre_calendar_rows_are_excluded_and_counted():
    source = load_calendar_source()
    calendar_start = source.effective_from
    raw = _raw([
        _row("AAAA", "2023-01-03", 100.0),          # before verified calendar
        _row("AAAA", str(calendar_start + pd.Timedelta(days=1)), 102.0),
    ])
    # Ensure the second date is a verified-open session; else use a known one.
    from ml.preprocessing.idx_calendar import exchange_day_status, VERIFIED_OPEN
    second = calendar_start
    for _ in range(40):
        if exchange_day_status(second, source) == VERIFIED_OPEN:
            break
        second = second + pd.Timedelta(days=1)
    raw = _raw([
        _row("AAAA", "2023-01-03", 100.0),
        _row("AAAA", second, 102.0),
    ])
    result = build_clean_prices(raw, calendar_source=source)
    assert result.metrics["pre_calendar_rows_excluded"] == 1
    assert len(result.frame) == 1
    assert pd.Timestamp(result.frame.iloc[0]["trading_date"]).date() == second


def test_all_pre_calendar_rows_raise():
    raw = _raw([_row("AAAA", "2022-06-01", 100.0)])
    with pytest.raises(PriceBuildError):
        build_clean_prices(raw, calendar_source=load_calendar_source())
