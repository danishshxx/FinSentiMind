"""Non-destructive EOD provider reliability diagnostics (TASK 122 §4).

Yahoo Finance is treated as a best-effort provider, not an authoritative
exchange feed. These helpers only *detect* issues so they can be reported:

- missing trading sessions against the authoritative exchange calendar
- duplicate ``(ticker, trading_date)`` keys
- OHLCV invariant violations
- corporate-action awareness (dividends/splits present in the window)
- volume anomalies relative to a rolling median (never clipped or rewritten)

Nothing here mutates or rewrites historical values. A detected problem is a
finding with evidence, never a silent repair.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import pandas as pd

from ml.preprocessing.idx_calendar import verified_open_days

DEFAULT_VOLUME_SPIKE_RATIO = 5.0


def _to_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date


def detect_duplicates(prices: pd.DataFrame) -> Dict[str, Any]:
    """Report duplicate keys; duplicates are a defect, not merged silently."""
    required = {"ticker", "trading_date"}
    if prices is None or prices.empty or not required.issubset(prices.columns):
        return {"duplicate_rows": 0, "sample": []}
    frame = prices.copy()
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["trading_date"] = _to_dates(frame["trading_date"])
    duplicated = frame.duplicated(subset=["ticker", "trading_date"], keep=False)
    count = int(duplicated.sum())
    sample = (
        frame.loc[duplicated, ["ticker", "trading_date"]]
        .head(10)
        .astype(str)
        .to_dict(orient="records")
        if count else []
    )
    return {"duplicate_rows": count, "sample": sample}


def detect_missing_sessions(
    prices: pd.DataFrame,
    *,
    start: Optional[date] = None,
    end: Optional[date] = None,
    ticker: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare observed sessions to verified-open exchange sessions."""
    if prices is None or prices.empty:
        return {"ticker": ticker, "missing_sessions": 0, "missing_sample": []}
    frame = prices.copy()
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    if ticker:
        frame = frame[frame["ticker"] == ticker.upper()]
    frame["day"] = _to_dates(frame["trading_date"])
    observed = {day for day in frame["day"].dropna()}
    if not observed:
        return {"ticker": ticker, "missing_sessions": 0, "missing_sample": []}

    first = start or min(observed)
    last = end or max(observed)
    expected = set(verified_open_days(first, last))
    missing = sorted(expected - observed)
    return {
        "ticker": ticker,
        "first_date": first.isoformat(),
        "last_date": last.isoformat(),
        "expected_sessions": len(expected),
        "observed_sessions": len(observed & expected),
        "missing_sessions": len(missing),
        "missing_sample": [day.isoformat() for day in missing[:10]],
    }


def validate_ohlcv(prices: pd.DataFrame) -> Dict[str, Any]:
    """OHLCV invariant findings. Reports counts; changes nothing."""
    required = {"open", "high", "low", "close", "volume"}
    if prices is None or prices.empty or not required.issubset(prices.columns):
        return {"checked_rows": 0, "violations": {}}
    frame = prices
    ohlc = {column: pd.to_numeric(frame[column], errors="coerce") for column in ("open", "high", "low", "close")}
    volume = pd.to_numeric(frame["volume"], errors="coerce")

    violations: Dict[str, int] = {}
    for column, values in ohlc.items():
        non_positive = int((values <= 0).sum())
        if non_positive:
            violations[f"{column}_non_positive"] = non_positive
        non_finite = int((~values.notna()).sum())
        if non_finite:
            violations[f"{column}_missing"] = non_finite
    negative_volume = int((volume < 0).sum())
    if negative_volume:
        violations["volume_negative"] = negative_volume
    high_below = int(
        (ohlc["high"] < pd.concat([ohlc["open"], ohlc["close"]], axis=1).max(axis=1)).sum()
    )
    if high_below:
        violations["high_below_open_close"] = high_below
    low_above = int(
        (ohlc["low"] > pd.concat([ohlc["open"], ohlc["close"]], axis=1).min(axis=1)).sum()
    )
    if low_above:
        violations["low_above_open_close"] = low_above
    return {"checked_rows": int(len(frame)), "violations": violations}


def detect_corporate_actions(prices: pd.DataFrame) -> Dict[str, Any]:
    """Summarise provider-reported dividends and splits in the window."""
    if prices is None or prices.empty:
        return {"dividend_events": 0, "split_events": 0, "tickers": []}
    tickers: List[str] = []
    dividends = 0
    splits = 0
    if "dividends" in prices.columns:
        div = pd.to_numeric(prices["dividends"], errors="coerce").fillna(0)
        dividends = int((div != 0).sum())
        if dividends and "ticker" in prices.columns:
            tickers.extend(prices.loc[div != 0, "ticker"].astype(str).unique().tolist())
    if "stock_splits" in prices.columns:
        split = pd.to_numeric(prices["stock_splits"], errors="coerce").fillna(0)
        splits = int((split > 0).sum())
    return {
        "dividend_events": dividends,
        "split_events": splits,
        "tickers": sorted(set(tickers)),
        "note": (
            "Provider-reported actions only; not a substitute for official IDX "
            "disclosure. Adjusted close is stored separately from OHLC."
        ),
    }


def detect_volume_anomalies(
    prices: pd.DataFrame,
    *,
    ratio_threshold: float = DEFAULT_VOLUME_SPIKE_RATIO,
    window: int = 20,
) -> Dict[str, Any]:
    """Flag volume spikes against a rolling median. Never clips values."""
    if ratio_threshold <= 1:
        raise ValueError("ratio_threshold must be > 1")

    required = {"ticker", "trading_date", "volume"}
    if prices is None or prices.empty or not required.issubset(prices.columns):
        return {"anomalies": 0, "sample": []}

    frame = prices.copy()
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["trading_date"] = pd.to_datetime(frame["trading_date"], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    frame = frame.dropna(subset=["trading_date", "volume"]).sort_values(
        ["ticker", "trading_date"]
    )

    findings: List[Dict[str, Any]] = []
    for ticker, group in frame.groupby("ticker"):
        series = group.set_index("trading_date")["volume"]
        baseline = series.shift(1).rolling(window, min_periods=5).median()
        ratio = series / baseline
        flagged = (ratio >= ratio_threshold) & (baseline > 0)
        for stamp, value in ratio[flagged].items():
            findings.append({
                "ticker": ticker,
                "trading_date": stamp.date().isoformat(),
                "ratio": round(float(value), 4),
            })
    return {"anomalies": len(findings), "sample": findings[:20]}


def build_provider_reliability_report(prices: pd.DataFrame) -> Dict[str, Any]:
    """Compose the reliability findings for one normalized price panel."""
    return {
        "provider": "yfinance",
        "authoritative": False,
        "note": (
            "Yahoo Finance is a best-effort provider. It is not an exchange "
            "feed, is not point-in-time, and may revise history."
        ),
        "duplicates": detect_duplicates(prices),
        "ohlcv": validate_ohlcv(prices),
        "corporate_actions": detect_corporate_actions(prices),
        "volume_anomalies": detect_volume_anomalies(prices),
        "missing_sessions": detect_missing_sessions(prices),
    }
