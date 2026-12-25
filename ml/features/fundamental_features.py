"""Point-in-time fundamental feature engineering (Phase 1 feature store).

Vectorised pandas only (no row-wise Python loops). Every feature obeys:

- **Zero look-ahead**: ``effective_date = period_end_date + 90d`` (annual) or
  ``+ 45d`` (quarterly). No feature may reference a statement whose
  ``effective_date`` is after the evaluation date. The input frame is validated
  against this rule before any computation.
- **Zero fabrication**: missing inputs propagate ``NaN`` (represented as ``None``
  in the stored Parquet so consumers see NULL, never zero-filled values).
- **Financials exclusion**: when ``is_financial_sector`` is True, ``fcff``,
  ``fcff_margin``, ``capex_intensity`` and ``current_ratio`` are forced to
  ``NaN``; ``roe`` and ``net_income_growth`` stay computable.
- **Sector-relative Z-scores** are computed on a strictly point-in-time
  cross-section: for EVERY evaluation date, only statements already effective on
  or before that date are used as peers (no future periods leak into the peer
  set).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from app.core.logging import get_logger, setup_logging
from ml.acquisition.fundamentals import (
    ANNUAL_LAG_DAYS,
    NUMERIC_FIELDS,
    QUARTERLY_LAG_DAYS,
    UNAVAILABLE,
)
from ml.preprocessing.dataset_store import resolve_active_dataset_dir, write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "ml" / "data" / "fundamentals"
DEFAULT_INPUT = DEFAULT_DATA_DIR / "raw_statements.parquet"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "fundamental_features.parquet"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "fundamental_features_manifest.json"
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "ml" / "data"

FEATURE_VERSION = "fundamental_features_v1"

KEY_COLUMNS = ["ticker", "effective_date"]
INPUT_REQUIRED = [
    "ticker",
    "period_type",
    "period_end_date",
    "effective_date",
    "is_financial_sector",
    *NUMERIC_FIELDS,
]

# 5 pillars ---------------------------------------------------------------
PILLAR_CASHFLOW = [
    "fcff",
    "fcff_margin",
    "earnings_quality",
    "capex_intensity",
]
PILLAR_PROFITABILITY = [
    "roe",
    "roa",
    "gross_margin",
    "operating_margin",
    "net_margin",
]
PILLAR_SOLVENCY = [
    "debt_to_equity",
    "current_ratio",
    "interest_coverage",
]
PILLAR_GROWTH = [
    "revenue_growth",
    "net_income_growth",
    "fcff_growth",
]
PILLAR_VALUATION = [
    "roe_sector_z",
    "fcff_margin_sector_z",
    "der_sector_z",
    "dynamic_earnings_yield",
    "dynamic_fcff_yield",
    "dynamic_book_to_market",
]
FEATURE_COLUMNS = [
    *PILLAR_CASHFLOW,
    *PILLAR_PROFITABILITY,
    *PILLAR_SOLVENCY,
    *PILLAR_GROWTH,
    *PILLAR_VALUATION,
]

# Feature columns that are NOT produced by reporting-period computation but
# only by merge_fundamentals_asof; keep pillar-specific daily names separate.
PERIOD_PILLARS: Dict[str, List[str]] = {
    "cash_flow_earnings_quality": PILLAR_CASHFLOW,
    "profitability": PILLAR_PROFITABILITY,
    "solvency_leverage": PILLAR_SOLVENCY,
    "growth_momentum": PILLAR_GROWTH,
    "cross_sectional_valuation": [
        "roe_sector_z",
        "fcff_margin_sector_z",
        "der_sector_z",
    ],
}

FINANCIALS_EXCLUDED_FIELDS = ["fcff", "fcff_margin", "capex_intensity", "current_ratio"]

OUTPUT_COLUMNS: List[str] = [
    "ticker",
    "period_type",
    "period_end_date",
    "effective_date",
    "fiscal_year",
    "fiscal_quarter",
    "sector",
    "subsector",
    "is_financial_sector",
    *NUMERIC_FIELDS,
    "effective_tax_rate",
    *FEATURE_COLUMNS[: -len(PILLAR_VALUATION)],
    "roe_sector_z",
    "fcff_margin_sector_z",
    "der_sector_z",
]


class FeatureError(ValueError):
    """Raised when fundamental feature inputs violate the contract."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce").replace(0.0, np.nan)
    return pd.to_numeric(numerator, errors="coerce") / denominator


# ---------------------------------------------------------------------------
# Input validation & point-in-time enforcement
# ---------------------------------------------------------------------------


def _require_columns(frame: pd.DataFrame, required: Sequence[str]) -> None:
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise FeatureError(f"Missing required fundamental columns: {missing}")


def validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Contract check at the feature-store boundary.

    Raises FeatureError on schema problems or look-ahead violation.
    Returns a normalised copy sorted by (ticker, period_end_date).
    """
    _require_columns(frame, INPUT_REQUIRED)
    data = frame.copy()
    data["ticker"] = data["ticker"].astype("string").str.strip().str.upper()
    if data["ticker"].isna().any() or (data["ticker"] == "").any():
        raise FeatureError("ticker contains NULL or empty values")
    data["period_type"] = data["period_type"].astype(str)
    if not data["period_type"].isin(["annual", "quarterly"]).all():
        raise FeatureError("period_type must be annual or quarterly")
    data["period_end_date"] = pd.to_datetime(data["period_end_date"]).dt.normalize()
    data["effective_date"] = pd.to_datetime(data["effective_date"]).dt.normalize()
    if data["effective_date"].isna().any():
        raise FeatureError("effective_date contains NULL values")

    # Every row must satisfy the reporting lag exactly (no early visibility).
    expected_lag = data["period_type"].map({"annual": ANNUAL_LAG_DAYS, "quarterly": QUARTERLY_LAG_DAYS})
    actual_lag = (data["effective_date"] - data["period_end_date"]).dt.days
    violation = actual_lag != expected_lag
    if violation.any():
        bad = data.loc[violation, ["ticker", "period_type", "period_end_date", "effective_date"]].head(5)
        raise FeatureError(f"Reporting-lag violation (early visibility) detected:\n{bad}")

    data["is_financial_sector"] = data["is_financial_sector"].fillna(False).astype(bool)
    for field in NUMERIC_FIELDS:
        data[field] = pd.to_numeric(data[field], errors="coerce").astype("float64")

    data = data.sort_values(["ticker", "period_end_date", "period_type"], kind="mergesort").reset_index(drop=True)
    return data


# ---------------------------------------------------------------------------
# Core period-level feature computation (vectorised)
# ---------------------------------------------------------------------------


def compute_effective_tax_rate(frame: pd.DataFrame) -> pd.Series:
    """Tax Provision / Pretax Income, valid only when both are positive-or-valid.

    Only computed when both items are present and Pretax Income is non-zero;
    otherwise NaN (never filled with an assumed statutory rate).
    """
    tax = pd.to_numeric(frame["tax_provision"], errors="coerce")
    pretax = pd.to_numeric(frame["pretax_income"], errors="coerce")
    valid = tax.notna() & pretax.notna() & (pretax != 0)
    rate = (tax / pretax).where(valid, np.nan)
    return rate.astype("float64")


def compute_fcff(frame: pd.DataFrame) -> pd.DataFrame:
    """FCFF = CFO + Interest * (1 - effective_tax_rate) - abs(CapEx).

    Missing components remain NaN. CapEx sign from yfinance is normalised with
    abs(); FCFF is NaN for financial-sector tickers.
    """
    out = pd.DataFrame(index=frame.index)
    out["effective_tax_rate"] = compute_effective_tax_rate(frame)
    cfo = pd.to_numeric(frame["cfo"], errors="coerce")
    interest = pd.to_numeric(frame["interest_expense"], errors="coerce")
    capex = pd.to_numeric(frame["capex"], errors="coerce")
    tax_rate = out["effective_tax_rate"]
    # Fallback effective tax rate only when both Tax Expense and Pre-Tax
    # Income are valid; otherwise the additive term is NaN and FCFF is NaN.
    interest_shield = (interest * (1.0 - tax_rate)).where(
        interest.notna() & tax_rate.notna(), np.nan
    )
    capex_abs = capex.abs()
    fcff = cfo + interest_shield - capex_abs
    fcff = fcff.where(cfo.notna() & capex.notna() & interest.notna() & tax_rate.notna(), np.nan)
    fcff = fcff.where(~frame["is_financial_sector"].astype(bool), np.nan)
    out["fcff"] = fcff.astype("float64")
    out["fcff_margin"] = _safe_divide(out["fcff"], frame["revenue"]).astype("float64")
    out["earnings_quality"] = _safe_divide(cfo, frame["net_income"]).astype("float64")
    out["capex_intensity"] = _safe_divide(capex_abs, frame["revenue"]).astype("float64")
    out["capex_intensity"] = out["capex_intensity"].where(~frame["is_financial_sector"].astype(bool), np.nan)
    return out


def compute_profitability(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["roe"] = _safe_divide(frame["net_income"], frame["total_equity"])
    out["roa"] = _safe_divide(frame["net_income"], frame["total_assets"])
    out["gross_margin"] = _safe_divide(frame["gross_profit"], frame["revenue"])
    out["operating_margin"] = _safe_divide(frame["operating_income"], frame["revenue"])
    out["net_margin"] = _safe_divide(frame["net_income"], frame["revenue"])
    return out.astype("float64")


def compute_solvency(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["debt_to_equity"] = _safe_divide(frame["total_debt"], frame["total_equity"])
    current_ratio = _safe_divide(frame["current_assets"], frame["current_liabilities"])
    out["current_ratio"] = current_ratio.where(~frame["is_financial_sector"].astype(bool), np.nan)
    out["interest_coverage"] = _safe_divide(
        frame["operating_income"],
        pd.to_numeric(frame["interest_expense"], errors="coerce").abs(),
    )
    return out.astype("float64")


def compute_period_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute all reporting-period features in vectorised pandas operations."""
    data = frame.copy()
    data["period_end_date"] = pd.to_datetime(data["period_end_date"]).dt.normalize()
    data["effective_date"] = pd.to_datetime(data["effective_date"]).dt.normalize()
    data["is_financial_sector"] = data["is_financial_sector"].fillna(False).astype(bool)

    cashflow = compute_fcff(data)
    profitability = compute_profitability(data)
    solvency = compute_solvency(data)

    features = pd.concat([data, cashflow, profitability, solvency], axis=1)

    # Growth via groupby transform per (ticker, period_type) - vectorised.
    grouped = features.groupby(["ticker", "period_type"], sort=False)
    features["revenue_growth"] = grouped["revenue"].pct_change(fill_method=None)
    features["net_income_growth"] = grouped["net_income"].pct_change(fill_method=None)
    features["fcff_growth"] = grouped["fcff"].pct_change(fill_method=None)

    # Replace inf from pct_change guard
    for col in ("revenue_growth", "net_income_growth", "fcff_growth"):
        features[col] = features[col].replace([np.inf, -np.inf], np.nan).astype("float64")

    return features


# ---------------------------------------------------------------------------
# Point-in-time cross-sectional sector Z-scores
# ---------------------------------------------------------------------------


def compute_sector_zscores(
    period_features: pd.DataFrame,
    *,
    period_type: str = "annual",
    allow_mixed_period_type: bool = False,
) -> pd.DataFrame:
    """Compute sector-relative Z-scores strictly point-in-time.

    Evaluation dates = unique ``effective_date`` values (each period's visible
    date). For each evaluation date ``d``, the peer universe is the latest
    statement effective on or before ``d`` for each ticker within the same
    sector. No statement with ``effective_date > d`` can enter the snapshot.

    Annual (12-month flow) and quarterly (3-month flow) statements are never
    mixed in one peer snapshot. The default ``period_type="annual"`` locks the
    Track 1 timeline. If the input contains another/mixed ``period_type`` the
    function fails fast unless ``allow_mixed_period_type=True`` is passed
    explicitly; even then each period type is z-scored in its own timeline.
    """
    _validate_period_type(period_type)
    if "period_type" not in period_features.columns:
        raise FeatureError("period_features must contain 'period_type'")
    present = sorted(set(period_features["period_type"].dropna().astype(str)))
    if not present:
        raise FeatureError("period_features has no period_type values")
    if present != [period_type]:
        if not allow_mixed_period_type:
            raise FeatureError(
                "mixed or mismatched period_type in compute_sector_zscores: "
                f"present={present} requested={period_type!r}. Pass "
                "period_type='annual' (default) or allow_mixed_period_type=True "
                "to compute each period type separately."
            )
        logger.info(
            "event=compute_sector_zscores_mixed_explicit present=%s requested=%s",
            present,
            period_type,
        )
        frames: List[pd.DataFrame] = []
        for pt in present:
            subset = period_features[period_features["period_type"].astype(str) == pt]
            logger.info(
                "event=compute_sector_zscores_period_type period_type=%s rows=%d",
                pt,
                int(len(subset)),
            )
            frames.append(
                compute_sector_zscores(subset, period_type=pt, allow_mixed_period_type=False)
            )
        combined = pd.concat(frames, ignore_index=True)
        return combined.sort_values(
            ["ticker", "period_end_date", "period_type"], kind="mergesort"
        ).reset_index(drop=True)

    data = period_features.copy()
    data["effective_date"] = pd.to_datetime(data["effective_date"]).dt.normalize()
    data["period_end_date"] = pd.to_datetime(data["period_end_date"]).dt.normalize()
    data = data.sort_values(["ticker", "effective_date", "period_end_date"], kind="mergesort")
    evaluation_dates = sorted(data["effective_date"].dropna().unique())

    z_frames: List[pd.DataFrame] = []
    for eval_date in evaluation_dates:
        eval_ts = pd.Timestamp(eval_date)
        snapshot = data[data["effective_date"] <= eval_ts]
        # Latest visible statement per ticker as of eval_date (point-in-time).
        snapshot = snapshot.sort_values(
            ["ticker", "effective_date", "period_end_date"], kind="mergesort"
        )
        latest = snapshot.groupby("ticker", as_index=False, sort=False).tail(1)
        # Only rows whose own effective_date equals eval_date get a z-score
        # attached later; here we compute stats per sector over the snapshot.
        stats = latest.groupby("sector", dropna=False)[["roe", "fcff_margin", "debt_to_equity"]].agg(
            ["mean", "std", "count"]
        )
        rows = data[data["effective_date"] == eval_ts].copy()
        for metric in ("roe", "fcff_margin", "debt_to_equity"):
            mean_map = stats[(metric, "mean")]
            std_map = stats[(metric, "std")]
            count_map = stats[(metric, "count")]
            sector = rows["sector"]
            mean = sector.map(mean_map)
            std = sector.map(std_map)
            count = sector.map(count_map)
            valid = rows[metric].notna() & mean.notna() & std.notna() & (count >= 2) & (std > 0)
            rows[f"{_z_name(metric)}"] = ((rows[metric] - mean) / std).where(valid, np.nan)
        z_frames.append(rows)

    if not z_frames:
        result = data.copy()
        result["roe_sector_z"] = np.nan
        result["fcff_margin_sector_z"] = np.nan
        result["der_sector_z"] = np.nan
        return result

    combined = pd.concat(z_frames, ignore_index=True)
    combined = combined.sort_values(
        ["ticker", "period_end_date", "period_type"], kind="mergesort"
    ).reset_index(drop=True)
    return combined


def _z_name(metric: str) -> str:
    return {
        "roe": "roe_sector_z",
        "fcff_margin": "fcff_margin_sector_z",
        "debt_to_equity": "der_sector_z",
    }[metric]


# ---------------------------------------------------------------------------
# Daily point-in-time merge (backward merge_asof) + dynamic valuation
# ---------------------------------------------------------------------------


def merge_fundamentals_asof(
    daily_ohlcv_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    *,
    shares_df: Optional[pd.DataFrame] = None,
    period_type: str = "annual",
    allow_mixed_period_type: bool = False,
) -> pd.DataFrame:
    """Backward left-join of fundamentals onto daily OHLCV by ticker.

    Uses ``pd.merge_asof(direction="backward")`` on ``date >= effective_date``
    with ``allow_exact_matches=True`` (a statement effective on date d is
    observable on d). Logs exact pre-join and post-join row counts and raises
    if the LEFT JOIN changes the row count.

    Strict ``period_type`` separation: defaults to ``"annual"`` (Track 1 lock)
    so annual 12-month and quarterly 3-month flow metrics never share one daily
    timeline. A mixed or mismatched ``period_type`` column raises
    ``FeatureError`` unless ``allow_mixed_period_type=True`` is passed, and even
    then only rows matching ``period_type`` are merged (logged pre/post).

    Assumption (audited 2026-12-18): ``effective_date`` is a conservative
    filing proxy defined as ``period_end_date + 90d`` (annual) or ``+ 45d``
    (quarterly) in ``compute_effective_date``. Because that lag already puts
    the statement after its publication window, treating a statement as
    observable on ``d`` (``allow_exact_matches=True``) does not leak future
    information. If real filing timestamps are adopted later and a filing can
    land after the 16:00 WIB close, ``effective_date`` MUST be shifted to the
    next trading session (``t+1``) before this join.

    Dynamic multiples are computed from daily ``close`` and the point-in-time
    share count (daily ``shares_outstanding`` if provided, else statement share
    count). No static ``yfinance`` ``.info`` multiples are used.
    """
    if daily_ohlcv_df is None or daily_ohlcv_df.empty:
        raise FeatureError("daily_ohlcv_df is empty")
    if fundamentals_df is None or fundamentals_df.empty:
        raise FeatureError("fundamentals_df is empty")
    _validate_period_type(period_type)
    if "period_type" not in fundamentals_df.columns:
        raise FeatureError("fundamentals_df must contain 'period_type'")

    left = daily_ohlcv_df.copy()
    if "date" not in left.columns and "trading_date" in left.columns:
        left["date"] = left["trading_date"]
    if "date" not in left.columns:
        raise FeatureError("daily_ohlcv_df must contain 'date' or 'trading_date'")
    left["ticker"] = left["ticker"].astype(str).str.strip().str.upper()
    left_dates = pd.to_datetime(left["date"])
    if getattr(left_dates.dt, "tz", None) is not None:
        left_dates = left_dates.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
    left["date"] = left_dates.dt.normalize().astype("datetime64[ns]")

    right = fundamentals_df.copy()
    present_types = sorted(set(right["period_type"].dropna().astype(str)))
    if not present_types:
        raise FeatureError("fundamentals_df has no period_type values")
    if present_types != [period_type]:
        if not allow_mixed_period_type:
            raise FeatureError(
                "mixed or mismatched period_type in merge_fundamentals_asof: "
                f"present={present_types} requested={period_type!r}. Pass "
                "period_type='annual' (default) or allow_mixed_period_type=True "
                "to merge only the requested period type."
            )
        rows_before_filter = int(len(right))
        right = right[right["period_type"].astype(str) == period_type].copy()
        rows_after_filter = int(len(right))
        logger.warning(
            "event=merge_fundamentals_asof_period_type_filter requested=%s "
            "present=%s rows_before=%d rows_after=%d",
            period_type,
            present_types,
            rows_before_filter,
            rows_after_filter,
        )
        if right.empty:
            raise FeatureError(
                f"fundamentals_df has no rows for period_type={period_type!r}"
            )
    right = right.drop_duplicates(subset=["ticker", "effective_date"], keep="last")
    right["ticker"] = right["ticker"].astype(str).str.strip().str.upper()
    right["effective_date"] = pd.to_datetime(right["effective_date"]).dt.normalize().astype("datetime64[ns]")
    right = right.sort_values(["effective_date", "ticker"], kind="mergesort")

    pre_rows = int(len(left))
    left = left.sort_values(["date", "ticker"], kind="mergesort")
    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="effective_date",
        by="ticker",
        direction="backward",
        allow_exact_matches=True,
    )
    post_rows = int(len(merged))
    logger.info(
        "event=merge_fundamentals_asof pre_rows=%d post_rows=%d delta=%d",
        pre_rows, post_rows, post_rows - pre_rows,
    )
    if post_rows != pre_rows:
        raise FeatureError(
            f"merge_asof row-count integrity violated: pre={pre_rows} post={post_rows}"
        )

    merged = merged.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)

    # Guard: no joined statement may be effective after its evaluation date.
    joined_future = merged["effective_date"].notna() & (merged["effective_date"] > merged["date"])
    if joined_future.any():
        raise FeatureError(
            f"merge_asof produced future-effective rows: {int(joined_future.sum())}"
        )

    # Dynamic valuation: daily close * point-in-time shares_outstanding.
    if "close" not in merged.columns:
        raise FeatureError("daily_ohlcv_df must contain 'close'")
    close = pd.to_numeric(merged["close"], errors="coerce")
    shares = merged["shares_outstanding"].copy() if "shares_outstanding" in merged.columns else pd.Series(np.nan, index=merged.index)
    daily_shares: Optional[pd.Series] = None
    if shares_df is not None and not shares_df.empty:
        sh = shares_df.copy()
        sh["ticker"] = sh["ticker"].astype(str).str.strip().str.upper()
        sh["date"] = pd.to_datetime(sh["date"]).dt.normalize().astype("datetime64[ns]")
        sh = sh.sort_values(["date", "ticker"], kind="mergesort")
        if "shares_outstanding" in sh.columns:
            daily_shares = sh

    if daily_shares is not None:
        merged = pd.merge_asof(
            merged.sort_values(["date", "ticker"], kind="mergesort"),
            daily_shares[["ticker", "date", "shares_outstanding"]].rename(
                columns={"shares_outstanding": "_daily_shares"}
            ),
            on="date",
            by="ticker",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
        post_rows2 = int(len(merged))
        if post_rows2 != pre_rows:
            raise FeatureError(
                f"shares merge_asof row-count integrity violated: pre={pre_rows} post={post_rows2}"
            )
        shares = merged["_daily_shares"].where(merged["_daily_shares"].notna(), shares)

    market_cap = (close * pd.to_numeric(shares, errors="coerce")).where(
        (close > 0) & (pd.to_numeric(shares, errors="coerce") > 0), np.nan
    )
    merged["market_cap"] = market_cap
    merged["dynamic_earnings_yield"] = _safe_divide(merged["net_income"], market_cap)
    merged["dynamic_fcff_yield"] = _safe_divide(merged["fcff"], market_cap)
    merged["dynamic_book_to_market"] = _safe_divide(merged["total_equity"], market_cap)
    for col in ("market_cap", "dynamic_earnings_yield", "dynamic_fcff_yield", "dynamic_book_to_market"):
        merged[col] = merged[col].replace([np.inf, -np.inf], np.nan).astype("float64")

    return merged


# ---------------------------------------------------------------------------
# Feature-store builder
# ---------------------------------------------------------------------------


@dataclass
class FeatureBuild:
    features: pd.DataFrame
    quality: Dict[str, Any]
    manifest: Dict[str, Any]


def _validate_period_type(period_type: str) -> str:
    if period_type not in ("annual", "quarterly"):
        raise FeatureError(
            f"period_type must be 'annual' or 'quarterly', got {period_type!r}"
        )
    return period_type


def _replace_inf(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    for col in columns:
        if col in data.columns:
            data[col] = (
                pd.to_numeric(data[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .astype("float64")
            )
    return data


def compute_features(raw_fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Full period-level feature computation (no daily merge)."""
    data = validate_input(raw_fundamentals)
    period = compute_period_features(data)
    # Compute z-scores per period_type so annual and quarterly flow scales are
    # never mixed in one peer snapshot.
    with_z = compute_sector_zscores(
        period, period_type="annual", allow_mixed_period_type=True
    )
    with_z = _replace_inf(with_z, FEATURE_COLUMNS[: -len(PILLAR_VALUATION)])
    for col in ("roe_sector_z", "fcff_margin_sector_z", "der_sector_z"):
        with_z[col] = with_z[col].replace([np.inf, -np.inf], np.nan).astype("float64")
    # Deterministic output order sorted by (ticker, effective_date)
    with_z = with_z.sort_values(["ticker", "effective_date", "period_end_date"], kind="mergesort").reset_index(drop=True)
    columns = [col for col in OUTPUT_COLUMNS if col in with_z.columns]
    for col in OUTPUT_COLUMNS:
        if col not in with_z.columns:
            with_z[col] = np.nan
    columns = list(dict.fromkeys([*OUTPUT_COLUMNS]))
    return with_z[columns]


def build_quality_report(
    features: pd.DataFrame,
    input_path: Optional[Path] = None,
) -> Dict[str, Any]:
    rows = int(len(features))
    tickers = int(features["ticker"].nunique()) if rows else 0
    field_stats: Dict[str, Dict[str, Any]] = {}
    for col in [*NUMERIC_FIELDS, "effective_tax_rate", *FEATURE_COLUMNS[: -len(PILLAR_VALUATION)], "roe_sector_z", "fcff_margin_sector_z", "der_sector_z"]:
        if col not in features.columns:
            continue
        series = pd.to_numeric(features[col], errors="coerce")
        non_null = int(series.notna().sum())
        field_stats[col] = {
            "non_null": non_null,
            "null": rows - non_null,
            "non_null_pct": round(non_null / rows * 100.0, 4) if rows else 0.0,
            "unavailable_count": int(series.isna().sum()),
        }

    def _pillar_coverage(cols: Sequence[str]) -> Dict[str, Any]:
        available_cols = [c for c in cols if c in features.columns]
        if not available_cols:
            return {"non_null_pct": 0.0, "fields": {}}
        per_field = {
            c: round(float(pd.to_numeric(features[c], errors="coerce").notna().mean() * 100.0), 4)
            if rows else 0.0
            for c in available_cols
        }
        # Non-null coverage of the pillar: share of rows with at least one
        # populated pillar field, plus average per-field coverage.
        any_non_null = pd.concat(
            [pd.to_numeric(features[c], errors="coerce").notna() for c in available_cols], axis=1
        ).any(axis=1)
        return {
            "non_null_pct": round(float(any_non_null.mean() * 100.0), 4) if rows else 0.0,
            "mean_field_non_null_pct": round(float(np.mean(list(per_field.values()))), 4) if per_field else 0.0,
            "fields": per_field,
        }

    pillar_coverage = {name: _pillar_coverage(cols) for name, cols in PERIOD_PILLARS.items()}
    financials_rows = int(features["is_financial_sector"].sum()) if "is_financial_sector" in features.columns else 0
    financials_exclusion_ok = True
    if rows and financials_rows:
        for col in FINANCIALS_EXCLUDED_FIELDS:
            if col in features.columns:
                if pd.to_numeric(features.loc[features["is_financial_sector"].astype(bool), col], errors="coerce").notna().any():
                    financials_exclusion_ok = False
    return {
        "feature_version": FEATURE_VERSION,
        "generated_at": utc_now_iso(),
        "input_path": str(input_path) if input_path else None,
        "rows": rows,
        "tickers": tickers,
        "period_type_counts": {str(k): int(v) for k, v in features["period_type"].value_counts().items()} if rows else {},
        "financials_rows": financials_rows,
        "financials_exclusion_ok": financials_exclusion_ok,
        "field_stats": field_stats,
        "pillar_coverage": pillar_coverage,
        "unavailable_token": UNAVAILABLE,
        "assumptions": {
            "point_in_time": "effective_date = period_end_date + 90d annual / +45d quarterly; no future statements.",
            "fcff": "CFO + Interest Expense * (1 - effective_tax_rate) - abs(CapEx); effective tax rate = Tax Provision / Pretax Income only when both valid, else NaN.",
            "financials_exclusion": "is_financial_sector -> fcff/fcff_margin/capex_intensity/current_ratio forced NaN.",
            "growth": "pct_change per (ticker, period_type); first period NaN; no cross-period_type comparison.",
            "sector_z": "strictly point-in-time peer snapshot per period_type: latest statement per ticker with effective_date <= evaluation date; count>=2 and std>0; annual/quarterly never mixed.",
            "missing": "NaN preserved, never zero-filled.",
            "period_type_lock": "merge_fundamentals_asof defaults to annual; mixed period_type raises unless explicitly allowed.",
        },
    }


def build_feature_store(
    input_path: Path | str = DEFAULT_INPUT,
    output_path: Path | str = DEFAULT_OUTPUT,
    manifest_path: Path | str = DEFAULT_MANIFEST,
) -> FeatureBuild:
    input_path = Path(input_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Fundamental raw statements not found: {input_path}")
    raw = pd.read_parquet(input_path)
    pre_rows = int(len(raw))
    features = compute_features(raw)
    if int(len(features)) != pre_rows:
        raise FeatureError(f"row count changed during feature build: pre={pre_rows} post={len(features)}")
    logger.info("event=feature_build pre_rows=%d post_rows=%d", pre_rows, len(features))
    quality = build_quality_report(features, input_path)
    _write_parquet_atomic(features, output_path)
    manifest = {
        "schema_version": 1,
        "feature_version": FEATURE_VERSION,
        "generated_at": quality["generated_at"],
        "input_path": str(input_path),
        "output_path": str(output_path),
        "rows": quality["rows"],
        "tickers": quality["tickers"],
        "columns": list(features.columns),
        "feature_columns": list(FEATURE_COLUMNS),
        "pillars": {k: list(v) for k, v in PERIOD_PILLARS.items()},
        "lookahead_safe": True,
    }
    write_json_atomic(manifest_path, manifest)
    return FeatureBuild(features=features, quality=quality, manifest=manifest)


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _default_daily_ohlcv(data_root: Path = DEFAULT_DATA_ROOT) -> Path:
    return resolve_active_dataset_dir(data_root) / "prices_clean.parquet"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build point-in-time fundamental features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--merge-daily", action="store_true", help="Also merge onto active daily OHLCV and save")
    parser.add_argument(
        "--period-type",
        choices=("annual", "quarterly"),
        default="annual",
        help="Reporting period type for daily merge (Track 1 lock: annual).",
    )
    parser.add_argument("--daily-ohlcv", type=Path, default=None)
    parser.add_argument("--merged-output", type=Path, default=DEFAULT_DATA_DIR / "fundamental_features_daily.parquet")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()
    try:
        build = build_feature_store(args.input, args.output, args.manifest)
        merged_summary: Dict[str, Any] = {}
        if args.merge_daily:
            daily_path = args.daily_ohlcv or _default_daily_ohlcv()
            daily = pd.read_parquet(daily_path)
            merged_before = int(len(daily))
            if "trading_date" in daily.columns and "date" not in daily.columns:
                daily = daily.rename(columns={"trading_date": "date"})
            merged = merge_fundamentals_asof(
                daily, build.features, period_type=args.period_type
            )
            merged_after = int(len(merged))
            if merged_after != merged_before:
                raise FeatureError(f"daily merge row count mismatch pre={merged_before} post={merged_after}")
            _write_parquet_atomic(merged, Path(args.merged_output))
            merged_summary = {
                "daily_rows_pre": merged_before,
                "daily_rows_post": merged_after,
                "daily_period_type": args.period_type,
                "merged_output": str(args.merged_output),
            }
    except Exception as exc:
        logger.error("Fundamental feature build failed: %s", exc)
        return 1
    summary = {
        "rows": build.quality["rows"],
        "tickers": build.quality["tickers"],
        "output": str(args.output),
        "manifest": str(args.manifest),
        "pillar_coverage": {
            k: v["non_null_pct"] for k, v in build.quality["pillar_coverage"].items()
        },
        **merged_summary,
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(f"rows={summary['rows']} tickers={summary['tickers']}")
        print(f"output={summary['output']}")
        print(f"manifest={summary['manifest']}")
        for pillar, pct in summary["pillar_coverage"].items():
            print(f"pillar_{pillar}_non_null_pct={pct}")
        if merged_summary:
            print(f"daily_rows_pre={merged_summary['daily_rows_pre']} daily_rows_post={merged_summary['daily_rows_post']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
