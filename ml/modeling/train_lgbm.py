"""Track 1 purged walk-forward ablation: Model A vs Model B.

Pipeline guarantees:

- Point-in-time signal at ``close t``; earliest execution at ``open t+1``;
  5-session horizon exit at ``close t+5`` (exact calendar-session alignment,
  gaps never bridged by row shifting).
- Primary target: ``excess_return_5d = forward_return - EW_universe_proxy``
  and ``target = excess_return_5d > 0.004`` (~40 bps IDX round-trip cost).
- Secondary sensitivity: strict-overlap ``^JKSE`` benchmark returns on exact
  session dates, never forward-filled.
- Purged expanding-window walk-forward folds; last training label exits at
  least ``embargo_sessions >= 5`` sessions before the test block starts.
- Preprocessing (imputer/scaler) is fit strictly inside each training fold.
- Zero-volume rows are excluded from training and evaluation with logged
  pre/post row counts.
- Model A = technical + frozen macro/FX/commodities/BI-Rate.
  Model B = Model A + annual-only 5-pillar fundamentals.
- Artifacts are saved under ``ml/data/models/lgbm_v1/`` (gitignored data dir).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import traceback
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.logging import get_logger, setup_logging
from ml.acquisition.macro_market import FREEZE_CUTOFF, load_idx_sessions
from ml.features.fundamental_features import merge_fundamentals_asof
from ml.preprocessing.dataset_store import resolve_active_dataset_dir, write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "ml" / "data"
DEFAULT_ARTIFACT_DIR = DEFAULT_DATA_ROOT / "models" / "lgbm_v1"
DEFAULT_MACRO_PATH = DEFAULT_DATA_ROOT / "acquisition" / "macro_market.parquet"
DEFAULT_FUNDAMENTAL_FEATURES = DEFAULT_DATA_ROOT / "fundamentals" / "fundamental_features.parquet"

SEED = 42
LABEL_HORIZON = 5
EMBARGO_SESSIONS = 5
TARGET_THRESHOLD = 0.004
INITIAL_TRAIN_SESSIONS = 180
N_FOLDS = 3
RF_TREES = 50
TRADING_DAYS_PER_YEAR = 252
BUY_COST_BPS = 15.0
SELL_COST_BPS = 25.0
PINK_SHEET_FEATURES: List[str] = ["coal_aud_usd_mt", "nickel_usd_mt", "cpo_usd_mt"]
PINK_SHEET_MAX_STALE_MONTHS = 6
LIQUID_MIN_CLOSE_IDR = 100.0
LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR = 500_000_000.0
LIQUID_TRADED_VALUE_WINDOW = 20

TECHNICAL_FEATURES: List[str] = [
    "return_1d",
    "log_return_1d",
    "return_5d",
    "return_20d",
    "rsi_14",
    "momentum_5",
    "momentum_20",
    "volatility_20",
    "atr_pct",
    "relative_volume_20",
    "volume_change_1d",
    "close_to_sma_20",
    "close_to_sma_50",
    "close_to_sma_200",
    "close_to_ema_20",
    "close_to_ema_50",
]

MACRO_FEATURES: List[str] = [
    "jkse_return_1d",
    "jkse_return_5d",
    "usdidr_return_1d",
    "usdidr_return_5d",
    "gold_return_1d",
    "gold_return_5d",
    "oil_return_1d",
    "oil_return_5d",
    "bi_rate",
    "bi_rate_change",
    "coal_aud_usd_mt",
    "nickel_usd_mt",
    "cpo_usd_mt",
]

FUNDAMENTAL_FEATURES: List[str] = [
    "fcff",
    "fcff_margin",
    "earnings_quality",
    "capex_intensity",
    "roe",
    "roa",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "debt_to_equity",
    "current_ratio",
    "interest_coverage",
    "revenue_growth",
    "net_income_growth",
    "fcff_growth",
    "roe_sector_z",
    "fcff_margin_sector_z",
    "der_sector_z",
    "dynamic_earnings_yield",
    "dynamic_fcff_yield",
    "dynamic_book_to_market",
]

MODEL_A_FEATURES: List[str] = [*TECHNICAL_FEATURES, *MACRO_FEATURES]
MODEL_B_FEATURES: List[str] = [*MODEL_A_FEATURES, *FUNDAMENTAL_FEATURES]
FEATURE_SETS: Dict[str, List[str]] = {"A": MODEL_A_FEATURES, "B": MODEL_B_FEATURES}
MODEL_FAMILIES: List[str] = ["LogisticRegression", "RandomForest", "LightGBM"]
FUNDAMENTAL_PILLARS: Dict[str, List[str]] = {
    "profitability": ["roe", "roa", "gross_margin", "operating_margin", "net_margin"],
    "cash_flow": ["fcff", "fcff_margin", "earnings_quality", "capex_intensity"],
    "solvency": ["debt_to_equity", "current_ratio", "interest_coverage"],
    "growth": ["revenue_growth", "net_income_growth", "fcff_growth"],
    "valuation": [
        "roe_sector_z", "fcff_margin_sector_z", "der_sector_z",
        "dynamic_earnings_yield", "dynamic_fcff_yield", "dynamic_book_to_market",
    ],
}

RAW_PRICE_COLUMNS = ["ticker", "trading_date", "open", "high", "low", "close", "volume"]
QUANT_COLUMNS = [
    "return_1d", "log_return_1d", "return_5d", "return_20d",
    "sma_20", "sma_50", "sma_200", "ema_20", "ema_50",
    "rsi_14", "momentum_5", "momentum_20", "volatility_20",
    "atr_14", "relative_volume_20", "volume_change_1d",
]


class ModelingError(ValueError):
    """Raised when modeling inputs violate the point-in-time contract."""


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    freeze_cutoff: date = FREEZE_CUTOFF
    data_root: Path = DEFAULT_DATA_ROOT
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR
    macro_path: Path = DEFAULT_MACRO_PATH
    fundamental_features_path: Path = DEFAULT_FUNDAMENTAL_FEATURES
    prices_path: Optional[Path] = None
    quant_path: Optional[Path] = None
    calendar_path: Optional[Path] = None
    seed: int = SEED
    label_horizon: int = Field(default=LABEL_HORIZON, ge=1, le=10)
    embargo_sessions: int = Field(default=EMBARGO_SESSIONS, ge=5, le=30)
    target_threshold: float = TARGET_THRESHOLD
    n_folds: int = Field(default=N_FOLDS, ge=2, le=10)
    initial_train_sessions: int = Field(default=INITIAL_TRAIN_SESSIONS, ge=80)
    top_decile: float = Field(default=0.10, gt=0, le=0.5)
    min_positions: int = Field(default=5, ge=1)
    max_positions: int = Field(default=50, ge=1)
    buy_cost_bps: float = BUY_COST_BPS
    sell_cost_bps: float = SELL_COST_BPS
    rf_trees: int = Field(default=RF_TREES, ge=10, le=500)
    lgbm_estimators: int = Field(default=200, ge=20, le=1000)
    shap_max_rows: int = Field(default=3000, ge=100, le=20000)
    min_test_names: int = Field(default=5, ge=2)
    min_fold_train_names: int = Field(default=100, ge=10)

    @field_validator("freeze_cutoff", mode="before")
    @classmethod
    def _coerce_date(cls, value: Any) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            return date.fromisoformat(value)
        raise ValueError(f"invalid freeze_cutoff: {value!r}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_date_series(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
    return parsed.dt.normalize().astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# Target construction (exact session alignment, t+1 entry, t+5 exit)
# ---------------------------------------------------------------------------


def add_forward_targets(
    panel: pd.DataFrame,
    all_sessions: Sequence[Any],
    *,
    jkse_by_session: Optional[Dict[int, float]] = None,
    horizon: int = LABEL_HORIZON,
    threshold: float = TARGET_THRESHOLD,
) -> pd.DataFrame:
    """Attach exact-session forward returns and excess targets.

    ``entry_open`` is the open at session ``t+1`` and ``exit_close`` is the close
    at session ``t+5`` where ``t`` is the signal session. Missing ticker rows on
    exactly ``t+1``/``t+5`` produce NaN (no row-shift gap bridging).
    """
    sessions = list(load_idx_sessions(sessions=all_sessions))
    session_map = {ts: idx for idx, ts in enumerate(sessions)}
    frame = panel.copy()
    frame["trading_date"] = _normalize_date_series(frame["trading_date"])
    unknown = ~frame["trading_date"].isin(session_map)
    if unknown.any():
        sample = sorted({str(x)[:10] for x in frame.loc[unknown, "trading_date"].head(5)})
        raise ModelingError(f"panel contains dates outside calendar: {sample}")
    frame["session_idx"] = frame["trading_date"].map(session_map).astype(int)
    pre_rows = int(len(frame))

    open_lookup = frame[["ticker", "session_idx", "open"]].rename(columns={"open": "entry_open"}).copy()
    open_lookup["session_idx"] = open_lookup["session_idx"] - 1
    merged = frame.merge(open_lookup, on=["ticker", "session_idx"], how="left", validate="one_to_one")
    if len(merged) != pre_rows:
        raise ModelingError(f"entry-open merge changed row count: {pre_rows}->{len(merged)}")

    close_lookup = frame[["ticker", "session_idx", "close"]].rename(columns={"close": "exit_close"}).copy()
    close_lookup["session_idx"] = close_lookup["session_idx"] - horizon
    merged = merged.merge(close_lookup, on=["ticker", "session_idx"], how="left", validate="one_to_one")
    if len(merged) != pre_rows:
        raise ModelingError(f"exit-close merge changed row count: {pre_rows}->{len(merged)}")

    entry_open = pd.to_numeric(merged["entry_open"], errors="coerce")
    exit_close = pd.to_numeric(merged["exit_close"], errors="coerce")
    valid_prices = (entry_open > 0) & (exit_close > 0)
    merged["forward_return"] = ((exit_close / entry_open) - 1.0).where(valid_prices, np.nan)
    merged["ew_return_5d"] = merged.groupby("session_idx")["forward_return"].transform("mean")
    merged["excess_return_5d"] = merged["forward_return"] - merged["ew_return_5d"]
    merged["target"] = np.where(
        merged["excess_return_5d"].notna(),
        (merged["excess_return_5d"] > threshold).astype(float),
        np.nan,
    )

    jkse_forward = pd.Series(np.nan, index=merged.index, dtype="float64")
    if jkse_by_session:
        idx = merged["session_idx"].to_numpy()
        n_sessions = len(sessions)
        jkse_fwd = np.full(n_sessions, np.nan, dtype="float64")
        for s in range(n_sessions - horizon):
            start_val = jkse_by_session.get(s)
            end_val = jkse_by_session.get(s + horizon)
            if start_val is not None and end_val is not None and start_val > 0 and end_val > 0:
                jkse_fwd[s] = end_val / start_val - 1.0
        jkse_forward = pd.Series(jkse_fwd[idx], index=merged.index, dtype="float64")
    merged["jkse_forward_return"] = jkse_forward
    merged["excess_return_5d_jkse"] = merged["forward_return"] - merged["jkse_forward_return"]
    merged["target_jkse"] = np.where(
        merged["excess_return_5d_jkse"].notna(),
        (merged["excess_return_5d_jkse"] > threshold).astype(float),
        np.nan,
    )
    logger.info(
        "event=add_forward_targets rows=%d valid_forward=%d valid_ew_target=%d "
        "valid_jkse_target=%d positive_rate_ew=%.4f horizon=%d",
        len(merged),
        int(merged["forward_return"].notna().sum()),
        int(merged["target"].notna().sum()),
        int(merged["target_jkse"].notna().sum()),
        float(merged["target"].mean()) if merged["target"].notna().any() else float("nan"),
        horizon,
    )
    return merged


# ---------------------------------------------------------------------------
# Purged walk-forward splits
# ---------------------------------------------------------------------------


def purged_walk_forward_folds(
    all_sessions: Sequence[Any],
    *,
    n_folds: int = N_FOLDS,
    initial_train_sessions: int = INITIAL_TRAIN_SESSIONS,
    label_horizon: int = LABEL_HORIZON,
    embargo_sessions: int = EMBARGO_SESSIONS,
) -> List[Dict[str, Any]]:
    """Chronological expanding-window folds with purge + embargo gap.

    For a test block starting at session index ``s``, the last training signal
    is at ``s - label_horizon - embargo_sessions - 1`` so its label exit
    (``t + label_horizon``) is at ``s - embargo_sessions - 1``, leaving exactly
    ``embargo_sessions`` sessions between the last training label exit and the
    first test session.
    """
    sessions = list(load_idx_sessions(sessions=all_sessions))
    if embargo_sessions < 5:
        raise ModelingError("embargo_sessions must be >= 5")
    if label_horizon < 1:
        raise ModelingError("label_horizon must be >= 1")
    if n_folds < 2:
        raise ModelingError("n_folds must be >= 2")
    n = len(sessions)
    if initial_train_sessions >= n - 10:
        raise ModelingError("not enough sessions for walk-forward folds")
    blocks = np.array_split(np.arange(initial_train_sessions, n), n_folds)
    folds: List[Dict[str, Any]] = []
    for fold_idx, block in enumerate(blocks, start=1):
        test_start_idx = int(block[0])
        test_end_idx = int(block[-1])
        last_train_idx = test_start_idx - label_horizon - embargo_sessions - 1
        if last_train_idx < 10:
            raise ModelingError(
                f"fold {fold_idx} has insufficient training history: last_train_idx={last_train_idx}"
            )
        train_sessions = list(range(0, last_train_idx + 1))
        test_sessions = list(range(test_start_idx, test_end_idx + 1))
        if set(train_sessions) & set(test_sessions):
            raise ModelingError(f"fold {fold_idx} train/test overlap")
        last_label_exit = last_train_idx + label_horizon
        gap = test_start_idx - last_label_exit - 1
        if gap < embargo_sessions:
            raise ModelingError(f"fold {fold_idx} embargo gap {gap} < {embargo_sessions}")
        folds.append({
            "fold": fold_idx,
            "train_start_idx": 0,
            "train_end_idx": last_train_idx,
            "test_start_idx": test_start_idx,
            "test_end_idx": test_end_idx,
            "train_sessions": train_sessions,
            "test_sessions": test_sessions,
            "last_train_label_exit_idx": last_label_exit,
            "embargo_gap_sessions": int(gap),
            "train_start_date": sessions[0].strftime("%Y-%m-%d"),
            "train_end_date": sessions[last_train_idx].strftime("%Y-%m-%d"),
            "test_start_date": sessions[test_start_idx].strftime("%Y-%m-%d"),
            "test_end_date": sessions[test_end_idx].strftime("%Y-%m-%d"),
        })
    return folds


# ---------------------------------------------------------------------------
# Data loading & feature assembly
# ---------------------------------------------------------------------------


def _safe_feature_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce").replace(0.0, np.nan)
    return (num / den).replace([np.inf, -np.inf], np.nan).astype("float64")


def _derive_macro_features(macro: pd.DataFrame) -> pd.DataFrame:
    frame = macro.copy()
    frame["trading_date"] = _normalize_date_series(frame["trading_date"])
    frame = frame.sort_values("trading_date", kind="mergesort").reset_index(drop=True)
    for base in ("jkse", "usdidr", "gold", "oil"):
        col = f"{base}_close"
        if col not in frame.columns:
            raise ModelingError(f"macro frame missing column {col}")
        frame[f"{base}_return_1d"] = frame[col].pct_change(fill_method=None)
        frame[f"{base}_return_5d"] = frame[col].pct_change(5, fill_method=None)
    frame["bi_rate_change"] = frame["bi_rate"].diff()
    for col in ("coal_aud_usd_mt", "nickel_usd_mt", "cpo_usd_mt"):
        if col not in frame.columns:
            frame[col] = np.nan
    return frame


def detect_stale_pink_sheet(
    macro: Optional[pd.DataFrame],
    freeze_cutoff: date = FREEZE_CUTOFF,
) -> Dict[str, Any]:
    """Measure Pink Sheet staleness vs cutoff and decide the active-feature gate."""
    report: Dict[str, Any] = {
        "pink_sheet_as_of_month": None,
        "months_stale_vs_cutoff": None,
        "gate_months": PINK_SHEET_MAX_STALE_MONTHS,
        "gate_triggered": False,
        "dropped_features": [],
    }
    if macro is None or "pinksheet_as_of_month" not in macro.columns:
        return report
    as_of = pd.to_datetime(macro["pinksheet_as_of_month"], errors="coerce").dropna()
    if as_of.empty:
        return report
    last = pd.Timestamp(as_of.max())
    months_stale = int(
        (freeze_cutoff.year - last.year) * 12 + (freeze_cutoff.month - last.month)
    )
    report["pink_sheet_as_of_month"] = last.strftime("%Y-%m")
    report["months_stale_vs_cutoff"] = months_stale
    if months_stale > PINK_SHEET_MAX_STALE_MONTHS:
        report["gate_triggered"] = True
        report["dropped_features"] = list(PINK_SHEET_FEATURES)
    return report


def resolve_active_feature_sets(
    macro: Optional[pd.DataFrame],
    freeze_cutoff: date = FREEZE_CUTOFF,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Return Model A/B feature lists with stale Pink Sheet columns gated out."""
    gate = detect_stale_pink_sheet(macro, freeze_cutoff=freeze_cutoff)
    dropped = set(gate["dropped_features"])
    active_macro = [col for col in MACRO_FEATURES if col not in dropped]
    model_a = [*TECHNICAL_FEATURES, *active_macro]
    model_b = [*model_a, *FUNDAMENTAL_FEATURES]
    gate["active_macro_features"] = active_macro
    gate["model_a_n_features"] = len(model_a)
    gate["model_b_n_features"] = len(model_b)
    logger.info(
        "event=pink_sheet_stale_gate months_stale=%s gate_months=%d triggered=%s dropped=%s",
        gate["months_stale_vs_cutoff"], PINK_SHEET_MAX_STALE_MONTHS,
        gate["gate_triggered"], gate["dropped_features"],
    )
    return {"A": model_a, "B": model_b}, gate


def drop_zero_variance_train_features(
    x_train: pd.DataFrame,
    feature_names: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Drop constant/all-NaN columns using training-fold data only."""
    kept: List[str] = []
    dropped: List[str] = []
    for name in feature_names:
        if name not in x_train.columns:
            dropped.append(name)
            continue
        values = pd.to_numeric(x_train[name], errors="coerce")
        if values.notna().sum() == 0 or values.nunique(dropna=True) <= 1:
            dropped.append(name)
        else:
            kept.append(name)
    return kept, dropped


def add_liquidity_filter(
    frame: pd.DataFrame,
    all_sessions: Sequence[Any],
    *,
    window: int = LIQUID_TRADED_VALUE_WINDOW,
    min_close_idr: float = LIQUID_MIN_CLOSE_IDR,
    min_median_traded_value_idr: float = LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR,
) -> pd.DataFrame:
    """Attach point-in-time liquidity at signal session ``t``.

    Uses only data up to and including session ``t``: ``close_t >= 100`` IDR and
    trailing 20-session median daily traded value (``close * volume``) >= 500M IDR.
    No ``t+1..t+5`` information enters the mask.
    """
    n_sessions = len(list(all_sessions))
    if frame.empty:
        out = frame.copy()
        out["median_traded_value_20d"] = np.nan
        out["is_liquid_t"] = False
        return out
    working = frame[["ticker", "session_idx", "close", "volume"]].copy()
    working["ticker"] = working["ticker"].astype(str)
    working["dollar_volume"] = (
        pd.to_numeric(working["close"], errors="coerce")
        * pd.to_numeric(working["volume"], errors="coerce")
    )
    wide = working.pivot_table(
        index="session_idx", columns="ticker", values="dollar_volume", aggfunc="first"
    )
    wide = wide.reindex(index=np.arange(n_sessions))
    median_wide = wide.rolling(window=window, min_periods=window).median()
    long = median_wide.reset_index().melt(
        id_vars="session_idx", var_name="ticker", value_name="median_traded_value_20d"
    )
    long["ticker"] = long["ticker"].astype(str)
    pre = int(len(frame))
    out = frame.copy()
    out["ticker"] = out["ticker"].astype(str)
    out = out.merge(long, on=["ticker", "session_idx"], how="left", validate="one_to_one")
    if len(out) != pre:
        raise ModelingError(f"liquidity merge changed row count: {pre}->{len(out)}")
    out["is_liquid_t"] = (
        (pd.to_numeric(out["close"], errors="coerce") >= min_close_idr)
        & (out["median_traded_value_20d"] >= min_median_traded_value_idr)
    ).fillna(False).astype(bool)
    logger.info(
        "event=liquid_filter rows_before=%d rows_after=%d liquid_rows=%d window=%d "
        "min_close_idr=%.2f min_median_traded_value_idr=%.2f",
        pre, len(out), int(out["is_liquid_t"].sum()), window,
        min_close_idr, min_median_traded_value_idr,
    )
    return out


def assemble_modeling_frame(
    *,
    config: TrainConfig,
    prices: pd.DataFrame,
    quant: pd.DataFrame,
    macro: pd.DataFrame,
    fundamentals: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge frozen prices, technical features, macro and annual fundamentals."""
    prices = prices.copy()
    prices["ticker"] = prices["ticker"].astype(str).str.strip().str.upper()
    prices["trading_date"] = _normalize_date_series(prices["trading_date"])
    cutoff_ts = pd.Timestamp(config.freeze_cutoff)
    before = int(len(prices))
    prices = prices[prices["trading_date"] <= cutoff_ts]
    logger.info("event=prices_freeze_filter rows_before=%d rows_after=%d", before, len(prices))
    prices = prices.sort_values(["ticker", "trading_date"], kind="mergesort").reset_index(drop=True)

    available_sessions = sorted(prices["trading_date"].dropna().unique())
    all_sessions = list(load_idx_sessions(sessions=available_sessions))

    quant = quant.copy()
    quant["ticker"] = quant["ticker"].astype(str).str.strip().str.upper()
    quant["trading_date"] = _normalize_date_series(quant["trading_date"])
    quant_cols = [c for c in QUANT_COLUMNS if c in quant.columns]
    missing_quant = sorted(set(QUANT_COLUMNS) - set(quant_cols))
    if missing_quant:
        raise ModelingError(f"quant features missing columns: {missing_quant}")
    pre = int(len(prices))
    overlap = sorted(set(quant_cols) & set(prices.columns))
    prices_for_merge = prices.drop(columns=overlap) if overlap else prices
    if overlap:
        logger.info(
            "event=merge_quant_overlap_columns_dropped_from_prices columns=%s rows=%d",
            overlap, pre,
        )
    merged = prices_for_merge.merge(
        quant[["ticker", "trading_date", *quant_cols]],
        on=["ticker", "trading_date"], how="left", validate="one_to_one",
    )
    logger.info("event=merge_quant rows_before=%d rows_after=%d", pre, len(merged))
    if len(merged) != pre:
        raise ModelingError(f"quant merge changed row count: {pre}->{len(merged)}")

    merged["close_to_sma_20"] = _safe_feature_ratio(merged["close"], merged["sma_20"])
    merged["close_to_sma_50"] = _safe_feature_ratio(merged["close"], merged["sma_50"])
    merged["close_to_sma_200"] = _safe_feature_ratio(merged["close"], merged["sma_200"])
    merged["close_to_ema_20"] = _safe_feature_ratio(merged["close"], merged["ema_20"])
    merged["close_to_ema_50"] = _safe_feature_ratio(merged["close"], merged["ema_50"])
    merged["atr_pct"] = _safe_feature_ratio(merged["atr_14"], merged["close"])

    macro_derived = _derive_macro_features(macro)
    macro_keep = sorted(set(MACRO_FEATURES) | {
        "trading_date", "jkse_close", "usdidr_close", "gold_close", "oil_close",
        "bi_rate_as_of", "usdidr_as_of", "gold_as_of", "oil_as_of",
    })
    missing_macro = [c for c in macro_keep if c not in macro_derived.columns]
    if missing_macro:
        raise ModelingError(f"macro frame missing columns: {missing_macro}")
    pre = int(len(merged))
    merged = merged.merge(
        macro_derived[macro_keep], on="trading_date", how="left", validate="many_to_one"
    )
    logger.info("event=merge_macro rows_before=%d rows_after=%d", pre, len(merged))
    if len(merged) != pre:
        raise ModelingError(f"macro merge changed row count: {pre}->{len(merged)}")

    jkse_map: Dict[int, float] = {}
    session_map = {pd.Timestamp(ts): idx for idx, ts in enumerate(all_sessions)}
    macro_sorted = macro_derived.sort_values("trading_date", kind="mergesort")
    for _, row in macro_sorted.iterrows():
        ts = pd.Timestamp(row["trading_date"])
        if ts in session_map and pd.notna(row.get("jkse_close")):
            jkse_map[session_map[ts]] = float(row["jkse_close"])

    merged = add_forward_targets(
        merged,
        all_sessions,
        jkse_by_session=jkse_map,
        horizon=config.label_horizon,
        threshold=config.target_threshold,
    )
    merged = add_liquidity_filter(merged, all_sessions)

    if fundamentals is not None and not fundamentals.empty:
        annual_features = fundamentals.copy()
        annual_features["ticker"] = annual_features["ticker"].astype(str).str.strip().str.upper()
        if "period_type" not in annual_features.columns:
            raise ModelingError("fundamental_features missing period_type")
        fund_rows_before = int(len(annual_features))
        annual_features = annual_features[
            annual_features["period_type"].astype(str) == "annual"
        ].copy()
        fund_rows_after = int(len(annual_features))
        logger.info(
            "event=fundamentals_annual_lock_filter rows_before=%d rows_after=%d "
            "dropped_non_annual=%d",
            fund_rows_before, fund_rows_after, fund_rows_before - fund_rows_after,
        )
        if annual_features.empty:
            raise ModelingError("no annual fundamental rows available for Track 1")
        pre = int(len(merged))
        merged = merge_fundamentals_asof(
            merged,
            annual_features,
            period_type="annual",
            allow_mixed_period_type=False,
        )
        if len(merged) != pre:
            raise ModelingError(f"fundamental merge changed row count: {pre}->{len(merged)}")
        missing_fund = [c for c in FUNDAMENTAL_FEATURES if c not in merged.columns]
        if missing_fund:
            raise ModelingError(f"annual fundamental merge missing features: {missing_fund}")
    else:
        for col in FUNDAMENTAL_FEATURES:
            merged[col] = np.nan

    keep_cols = [
        "ticker", "trading_date", "session_idx", "open", "close", "volume",
        "median_traded_value_20d", "is_liquid_t",
        "entry_open", "exit_close", "forward_return", "ew_return_5d",
        "excess_return_5d", "target", "jkse_forward_return",
        "excess_return_5d_jkse", "target_jkse",
        *MODEL_B_FEATURES,
    ]
    result = merged[keep_cols].sort_values(["session_idx", "ticker"], kind="mergesort").reset_index(drop=True)
    result["ticker"] = result["ticker"].astype("string")
    return result


# ---------------------------------------------------------------------------
# Metrics & portfolio backtest
# ---------------------------------------------------------------------------


def rank_ic_by_date(
    frame: pd.DataFrame,
    *,
    pred_col: str = "prediction",
    ret_col: str = "excess_return_5d",
    min_names: int = 5,
) -> Dict[str, Any]:
    daily_ics: List[float] = []
    for _, group in frame.groupby("session_idx", sort=True):
        subset = group[[pred_col, ret_col]].dropna()
        if len(subset) < min_names:
            continue
        if subset[pred_col].nunique() < 2 or subset[ret_col].nunique() < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ic, _ = spearmanr(subset[pred_col], subset[ret_col])
        if np.isfinite(ic):
            daily_ics.append(float(ic))
    if not daily_ics:
        return {"rank_ic_mean": float("nan"), "rank_ic_std": float("nan"), "rank_ic_tstat": float("nan"), "rank_ic_days": 0}
    arr = np.asarray(daily_ics, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    tstat = float(mean / std * math.sqrt(len(arr))) if len(arr) > 1 and std > 0 else float("nan")
    return {"rank_ic_mean": mean, "rank_ic_std": std, "rank_ic_tstat": tstat, "rank_ic_days": int(len(arr))}


def classification_metrics(
    y_true: pd.Series,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y = y[mask].astype(int)
    p = p[mask]
    if len(y) == 0:
        return {"rows": 0, "roc_auc": float("nan"), "f1": float("nan"), "positive_rate": float("nan")}
    pred = (p >= threshold).astype(int)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    f1 = float(f1_score(y, pred, zero_division=0))
    return {
        "rows": int(len(y)),
        "roc_auc": auc,
        "f1": f1,
        "precision": float(((pred == 1) & (y == 1)).sum() / max(int((pred == 1).sum()), 1)),
        "recall": float(((pred == 1) & (y == 1)).sum() / max(int((y == 1).sum()), 1)),
        "positive_rate": float(y.mean()),
        "mean_prediction": float(p.mean()),
    }


def portfolio_backtest(
    test_predictions: pd.DataFrame,
    *,
    top_decile: float = 0.10,
    min_positions: int = 5,
    max_positions: int = 50,
    buy_cost_bps: float = BUY_COST_BPS,
    sell_cost_bps: float = SELL_COST_BPS,
    horizon: int = LABEL_HORIZON,
) -> Dict[str, Any]:
    """Non-overlapping 5-session top-decile equal-weight portfolio net of IDX costs."""
    preds = test_predictions.copy()
    preds = preds[preds["volume"] > 0]
    preds = preds[preds["forward_return"].notna() & preds["prediction"].notna()]
    if preds.empty:
        return {"rebalances": 0, "trade_count": 0, "low_trade_count_flag": True}
    sessions = sorted(preds["session_idx"].unique())
    rebalance_sessions = sessions[::horizon]
    prev_weights: Dict[str, float] = {}
    rows: List[Dict[str, Any]] = []
    trade_count = 0
    for session_idx in rebalance_sessions:
        group = preds[preds["session_idx"] == session_idx].copy()
        group = group.drop_duplicates(subset=["ticker"], keep="first")
        if len(group) < min_positions:
            continue
        n_select = min(max_positions, max(min_positions, int(round(top_decile * len(group)))))
        n_select = min(n_select, len(group))
        selected = group.sort_values(
            ["prediction", "ticker"], ascending=[False, True], kind="mergesort"
        ).head(n_select)
        weights = {str(t): 1.0 / n_select for t in selected["ticker"]}
        buy_weight = 0.0
        sell_weight = 0.0
        new_trades = 0
        for ticker, weight in weights.items():
            old = prev_weights.get(ticker, 0.0)
            if weight > old + 1e-12:
                buy_weight += weight - old
                new_trades += 1
        for ticker, old in prev_weights.items():
            new = weights.get(ticker, 0.0)
            if old > new + 1e-12:
                sell_weight += old - new
        cost = buy_weight * buy_cost_bps / 10000.0 + sell_weight * sell_cost_bps / 10000.0
        gross_return = float(selected["forward_return"].mean())
        net_return = gross_return - cost
        one_way_turnover = 0.5 * (buy_weight + sell_weight)
        trade_count += new_trades
        rows.append({
            "session_idx": int(session_idx),
            "n_positions": int(n_select),
            "gross_return": gross_return,
            "net_return": net_return,
            "cost": cost,
            "turnover_one_way": one_way_turnover,
            "new_trades": int(new_trades),
        })
        prev_weights = weights

    if not rows:
        return {"rebalances": 0, "trade_count": 0, "low_trade_count_flag": True}
    results = pd.DataFrame(rows)
    periods_per_year = TRADING_DAYS_PER_YEAR / float(horizon)
    returns = results["net_return"].to_numpy(dtype=float)
    equity = np.cumprod(1.0 + returns)
    n_periods = len(returns)
    cagr = float(equity[-1] ** (periods_per_year / n_periods) - 1.0) if equity[-1] > 0 else float("nan")
    std = float(np.std(returns, ddof=1)) if n_periods > 1 else float("nan")
    mean = float(np.mean(returns))
    sharpe = float(mean / std * math.sqrt(periods_per_year)) if std and std > 0 else float("nan")
    downside = np.minimum(returns, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2))) if n_periods else float("nan")
    sortino = float(mean / downside_dev * math.sqrt(periods_per_year)) if downside_dev and downside_dev > 0 else float("nan")
    running_max = np.maximum.accumulate(np.concatenate([[1.0], equity]))
    drawdowns = np.concatenate([[1.0], equity]) / running_max - 1.0
    mdd = float(np.min(drawdowns))
    calmar = float(cagr / abs(mdd)) if mdd < 0 else float("nan")
    return {
        "rebalances": int(n_periods),
        "trade_count": int(trade_count),
        "low_trade_count_flag": bool(trade_count < 30),
        "cagr": cagr,
        "total_return": float(equity[-1] - 1.0),
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "mdd": mdd,
        "mean_turnover_one_way": float(results["turnover_one_way"].mean()),
        "avg_cost_per_rebalance": float(results["cost"].mean()),
        "mean_net_return_per_rebalance": mean,
        "mean_gross_return_per_rebalance": float(results["gross_return"].mean()),
        "avg_positions": float(results["n_positions"].mean()),
        "annualized_turnover": float(results["turnover_one_way"].mean() * periods_per_year),
    }


def _metric_summary(predictions: pd.DataFrame) -> Dict[str, Any]:
    cls = classification_metrics(predictions["target"], predictions["prediction"].to_numpy())
    ic = rank_ic_by_date(predictions, ret_col="excess_return_5d")
    return {**cls, **ic}


def _secondary_jkse_metrics(predictions: pd.DataFrame) -> Dict[str, Any]:
    subset = predictions[predictions["target_jkse"].notna()].copy()
    if subset.empty:
        return {"rows": 0, "status": "UNAVAILABLE"}
    cls = classification_metrics(subset["target_jkse"], subset["prediction"].to_numpy())
    ic = rank_ic_by_date(subset, ret_col="excess_return_5d_jkse")
    primary = subset["target"].to_numpy(dtype=float)
    jkse = subset["target_jkse"].to_numpy(dtype=float)
    agreement = float((primary == jkse).mean()) if len(subset) else float("nan")
    corr = float(subset["excess_return_5d"].corr(subset["excess_return_5d_jkse"])) if len(subset) > 1 else float("nan")
    return {**cls, **ic, "label_agreement_ew_vs_jkse": agreement, "excess_corr_ew_vs_jkse": corr}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_model(family: str, *, seed: int = SEED, rf_trees: int = RF_TREES, lgbm_estimators: int = 200):
    if family == "LogisticRegression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=300, solver="lbfgs", C=1.0, random_state=seed)),
        ]), "LogisticRegression"
    if family == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier

        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("classifier", RandomForestClassifier(
                n_estimators=rf_trees,
                max_depth=12,
                min_samples_leaf=50,
                max_features="sqrt",
                random_state=seed,
                n_jobs=3,
            )),
        ]), "RandomForest"
    if family == "LightGBM":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=lgbm_estimators,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=3,
                deterministic=True,
                force_col_wise=True,
                verbose=-1,
            ), "LightGBM"
        except Exception as exc:  # documented CPU fallback
            from sklearn.ensemble import HistGradientBoostingClassifier

            logger.warning(
                "event=lightgbm_unavailable fallback=HistGradientBoostingClassifier error=%s", exc
            )
            return HistGradientBoostingClassifier(
                max_iter=lgbm_estimators,
                learning_rate=0.05,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=seed,
            ), "HistGradientBoostingClassifier"
    raise ModelingError(f"Unknown model family: {family}")


# ---------------------------------------------------------------------------
# Stationarity & SHAP
# ---------------------------------------------------------------------------


def stationarity_tests(
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
) -> Dict[str, Any]:
    from statsmodels.tsa.stattools import adfuller, kpss

    series_map: Dict[str, pd.Series] = {}
    series_map["ew_market_return_1d"] = frame.groupby("session_idx")["return_1d"].mean()
    for col in feature_columns:
        if col in frame.columns and pd.api.types.is_numeric_dtype(frame[col]):
            series_map[f"median_{col}"] = frame.groupby("session_idx")[col].median()
    out: Dict[str, Any] = {}
    for name, series in series_map.items():
        values = pd.to_numeric(series, errors="coerce").dropna()
        if len(values) < 30 or values.nunique() < 3:
            out[name] = {"n": int(len(values)), "status": "INSUFFICIENT_OR_CONSTANT"}
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_stat, adf_p, *_ = adfuller(values.to_numpy(), autolag="AIC")
                kpss_stat, kpss_p, *_ = kpss(values.to_numpy(), regression="c", nlags="auto")
            adf_reject = bool(adf_p < 0.05)
            kpss_reject = bool(kpss_p < 0.05)
            if adf_reject and not kpss_reject:
                verdict = "STATIONARY_AT_5PCT"
            elif (not adf_reject) and kpss_reject:
                verdict = "NONSTATIONARY_AT_5PCT"
            else:
                verdict = "MIXED_OR_INCONCLUSIVE"
            out[name] = {
                "n": int(len(values)),
                "adf_stat": float(adf_stat),
                "adf_pvalue": float(adf_p),
                "adf_stationary_5pct": adf_reject,
                "kpss_stat": float(kpss_stat),
                "kpss_pvalue": float(kpss_p),
                "kpss_stationary_5pct": not kpss_reject,
                "verdict": verdict,
            }
        except Exception as exc:
            out[name] = {"n": int(len(values)), "status": "TEST_FAILED", "error": f"{type(exc).__name__}: {exc}"}
    return out


def compute_shap_mean_abs(
    models_and_test: List[Tuple[Any, pd.DataFrame, List[str]]],
    *,
    seed: int = SEED,
    max_rows_per_fold: int = 3000,
) -> Tuple[Dict[str, float], int]:
    """Aggregate mean |SHAP| per feature across folds (Model B LightGBM)."""
    import shap

    rng = np.random.default_rng(seed)
    agg_abs: Dict[str, float] = {}
    agg_count = 0
    for model, x_test, feature_names in models_and_test:
        if x_test.empty:
            continue
        if len(x_test) > max_rows_per_fold:
            idx = rng.choice(len(x_test), size=max_rows_per_fold, replace=False)
            sample = x_test.iloc[np.sort(idx)]
        else:
            sample = x_test
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            # (n, features, classes) -> positive class
            values = values[:, :, 1] if values.shape[-1] == 2 else values.mean(axis=2)
        if values.ndim != 2 or values.shape[1] != len(feature_names):
            raise ModelingError(f"unexpected SHAP shape {values.shape} vs {len(feature_names)} features")
        abs_vals = np.abs(values)
        for j, name in enumerate(feature_names):
            agg_abs[name] = agg_abs.get(name, 0.0) + float(abs_vals[:, j].sum())
        agg_count += int(values.shape[0])
    if agg_count == 0:
        return {}, 0
    return {name: value / agg_count for name, value in agg_abs.items()}, agg_count


def compute_shap_top_features(
    models_and_test: List[Tuple[Any, pd.DataFrame, List[str]]],
    *,
    seed: int = SEED,
    max_rows_per_fold: int = 3000,
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    mean_abs, agg_count = compute_shap_mean_abs(
        models_and_test, seed=seed, max_rows_per_fold=max_rows_per_fold
    )
    if agg_count == 0:
        return []
    ranked = sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    return [
        {"rank": i + 1, "feature": name, "mean_abs_shap": value}
        for i, (name, value) in enumerate(ranked)
    ]


def _ranked_shap(mean_abs: Dict[str, float]) -> List[Dict[str, Any]]:
    ranked = sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"rank": i + 1, "feature": name, "mean_abs_shap": float(value)}
        for i, (name, value) in enumerate(ranked)
    ]


def summarize_shap_families(
    mean_abs: Dict[str, float],
    *,
    technical_features: Sequence[str],
    macro_features: Sequence[str],
    fundamental_features: Sequence[str] = FUNDAMENTAL_FEATURES,
) -> Dict[str, Any]:
    """Group mean |SHAP| into Technical / Macro / 5-Pillar Fundamentals."""
    total = float(sum(mean_abs.values()))

    def _aggregate(features: Sequence[str]) -> Dict[str, Any]:
        items = sorted(
            ((name, float(mean_abs[name])) for name in features if name in mean_abs),
            key=lambda kv: kv[1], reverse=True,
        )
        subtotal = float(sum(value for _, value in items))
        return {
            "n_features": len(items),
            "total_mean_abs_shap": subtotal,
            "share": (subtotal / total) if total > 0 else float("nan"),
            "features": [
                {"feature": name, "mean_abs_shap": value} for name, value in items
            ],
        }

    fundamentals = _aggregate(fundamental_features)
    pillars: Dict[str, Any] = {}
    fundamental_total = float(fundamentals["total_mean_abs_shap"])
    for pillar, cols in FUNDAMENTAL_PILLARS.items():
        pillar_items = sorted(
            ((name, float(mean_abs[name])) for name in cols if name in mean_abs),
            key=lambda kv: kv[1], reverse=True,
        )
        subtotal = float(sum(value for _, value in pillar_items))
        pillars[pillar] = {
            "n_features": len(pillar_items),
            "total_mean_abs_shap": subtotal,
            "share_within_fundamentals": (
                subtotal / fundamental_total if fundamental_total > 0 else float("nan")
            ),
            "features": [
                {"feature": name, "mean_abs_shap": value} for name, value in pillar_items
            ],
        }
    ranked_fundamentals = sorted(
        ((name, float(mean_abs[name])) for name in fundamental_features if name in mean_abs),
        key=lambda kv: kv[1], reverse=True,
    )[:5]
    return {
        "total_mean_abs_shap": total,
        "families": {
            "Technical": _aggregate(technical_features),
            "Macro": _aggregate(macro_features),
            "Fundamentals_5Pillar": fundamentals,
        },
        "fundamental_pillars": pillars,
        "top5_fundamental_features": [
            {"rank": i + 1, "feature": name, "mean_abs_shap": value}
            for i, (name, value) in enumerate(ranked_fundamentals)
        ],
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _resolve_generation_paths(config: TrainConfig) -> Dict[str, Path]:
    base_dir = resolve_active_dataset_dir(config.data_root)
    return {
        "prices": Path(config.prices_path) if config.prices_path else base_dir / "prices_clean.parquet",
        "quant": Path(config.quant_path) if config.quant_path else base_dir / "quant_features.parquet",
        "calendar": Path(config.calendar_path) if config.calendar_path else base_dir / "trading_calendar.parquet",
    }


def load_modeling_frame(config: TrainConfig) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.Timestamp], Dict[str, Any]]:
    paths = _resolve_generation_paths(config)
    for key in ("prices", "quant", "calendar"):
        if not paths[key].is_file():
            raise FileNotFoundError(f"Required dataset file missing ({key}): {paths[key]}")
    if not Path(config.macro_path).is_file():
        raise FileNotFoundError(f"Macro artifact missing: {config.macro_path}")
    prices = pd.read_parquet(paths["prices"])
    quant = pd.read_parquet(paths["quant"])
    macro = pd.read_parquet(config.macro_path)
    fundamentals = None
    if Path(config.fundamental_features_path).is_file():
        fundamentals = pd.read_parquet(config.fundamental_features_path)
    else:
        raise FileNotFoundError(f"Fundamental features missing: {config.fundamental_features_path}")
    frame = assemble_modeling_frame(
        config=config, prices=prices, quant=quant, macro=macro, fundamentals=fundamentals
    )
    all_sessions = list(load_idx_sessions(paths["calendar"], freeze_cutoff=config.freeze_cutoff))
    session_to_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(all_sessions)}
    macro_sessions = macro.copy()
    macro_sessions["trading_date"] = _normalize_date_series(macro_sessions["trading_date"])
    macro_sessions = macro_sessions[macro_sessions["trading_date"] <= pd.Timestamp(config.freeze_cutoff)]
    info = {
        "prices_path": str(paths["prices"]),
        "quant_path": str(paths["quant"]),
        "calendar_path": str(paths["calendar"]),
        "macro_path": str(config.macro_path),
        "fundamental_features_path": str(config.fundamental_features_path),
        "rows": int(len(frame)),
        "tickers": int(frame["ticker"].nunique()),
        "sessions": int(len(all_sessions)),
        "macro_rows": int(len(macro_sessions)),
        "zero_volume_rows": int((frame["volume"] <= 0).sum()),
        "target_valid_rows": int(frame["target"].notna().sum()),
        "target_positive_rate": float(frame["target"].mean()),
        "target_jkse_valid_rows": int(frame["target_jkse"].notna().sum()),
        "session_to_idx_sample": len(session_to_idx),
    }
    return frame, macro_sessions, all_sessions, info


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def run_ablation(
    config: TrainConfig,
    *,
    frame: Optional[pd.DataFrame] = None,
    macro_sessions: Optional[pd.DataFrame] = None,
    all_sessions: Optional[List[pd.Timestamp]] = None,
    data_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    config = TrainConfig.model_validate(config.model_dump())
    if frame is None:
        frame, macro_sessions, all_sessions, data_info = load_modeling_frame(config)
    if all_sessions is None:
        all_sessions = [pd.Timestamp(d) for d in sorted(frame["trading_date"].unique())]
    if data_info is None:
        data_info = {"rows": int(len(frame)), "tickers": int(frame["ticker"].nunique())}
    artifact_dir = Path(config.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    missing_a = [c for c in MODEL_A_FEATURES if c not in frame.columns]
    missing_b = [c for c in MODEL_B_FEATURES if c not in frame.columns]
    if missing_a or missing_b:
        raise ModelingError(f"missing modeling features: A={missing_a} B={missing_b}")

    macro_for_gate = macro_sessions
    if macro_for_gate is None and Path(config.macro_path).is_file():
        macro_for_gate = pd.read_parquet(config.macro_path)
    feature_sets, pink_sheet_gate = resolve_active_feature_sets(
        macro_for_gate, freeze_cutoff=config.freeze_cutoff
    )

    folds = purged_walk_forward_folds(
        all_sessions,
        n_folds=config.n_folds,
        initial_train_sessions=config.initial_train_sessions,
        label_horizon=config.label_horizon,
        embargo_sessions=config.embargo_sessions,
    )
    fold_records: List[Dict[str, Any]] = []
    predictions_by_combo: Dict[str, List[pd.DataFrame]] = {
        f"{model_set}_{family}": []
        for model_set in ("A", "B")
        for family in MODEL_FAMILIES
    }
    fold_classification: Dict[str, List[Dict[str, Any]]] = {k: [] for k in predictions_by_combo}
    shap_models: List[Tuple[Any, pd.DataFrame, List[str]]] = []
    rng = np.random.default_rng(config.seed)

    for fold in folds:
        train_sessions = set(fold["train_sessions"])
        test_sessions = set(fold["test_sessions"])
        base_train = frame[frame["session_idx"].isin(train_sessions) & frame["target"].notna()].copy()
        base_test = frame[frame["session_idx"].isin(test_sessions) & frame["target"].notna()].copy()
        train_before = int(len(base_train))
        test_before = int(len(base_test))
        train_df = base_train[base_train["volume"] > 0].reset_index(drop=True)
        test_df = base_test[base_test["volume"] > 0].reset_index(drop=True)
        if len(train_df) < config.min_fold_train_names or len(test_df) < config.min_fold_train_names:
            raise ModelingError(
                f"fold {fold['fold']} too small after zero-volume exclusion: "
                f"train={len(train_df)} test={len(test_df)}"
            )
        fold_record = {
            **fold,
            "train_rows_before_zero_volume": train_before,
            "train_zero_volume_dropped": train_before - int(len(train_df)),
            "train_rows": int(len(train_df)),
            "test_rows_before_zero_volume": test_before,
            "test_zero_volume_dropped": test_before - int(len(test_df)),
            "test_rows": int(len(test_df)),
            "train_positive_rate": float(train_df["target"].mean()),
            "test_positive_rate": float(test_df["target"].mean()),
            "zero_variance_dropped_features": {},
            "zero_variance_drop_rule": "fit_strictly_on_X_train_per_fold",
        }
        fold_records.append(fold_record)
        logger.info(
            "event=fold_ready fold=%d train_rows=%d (zero_vol_dropped=%d) "
            "test_rows=%d (zero_vol_dropped=%d) embargo_gap=%d",
            fold["fold"], len(train_df), train_before - len(train_df),
            len(test_df), test_before - len(test_df), fold["embargo_gap_sessions"],
        )
        y_train = train_df["target"].astype(int).to_numpy()

        for model_set in ("A", "B"):
            features, dropped_zero_variance = drop_zero_variance_train_features(
                train_df, feature_sets[model_set]
            )
            fold_record["zero_variance_dropped_features"][model_set] = dropped_zero_variance
            logger.info(
                "event=zero_variance_feature_drop fold=%d model_set=%s "
                "features_before=%d features_after=%d dropped=%s",
                fold["fold"], model_set, len(feature_sets[model_set]),
                len(features), dropped_zero_variance,
            )
            X_train = train_df[features]
            X_test = test_df[features]
            for family in MODEL_FAMILIES:
                combo = f"{model_set}_{family}"
                model, actual_family = build_model(
                    family, seed=config.seed, rf_trees=config.rf_trees,
                    lgbm_estimators=config.lgbm_estimators,
                )
                model.fit(X_train, y_train)
                proba = model.predict_proba(X_test)[:, 1]
                pred_frame = test_df[[
                    "ticker", "trading_date", "session_idx", "volume",
                    "close", "median_traded_value_20d", "is_liquid_t",
                    "forward_return", "excess_return_5d", "target",
                    "excess_return_5d_jkse", "target_jkse",
                ]].copy()
                pred_frame["prediction"] = proba
                pred_frame["fold"] = fold["fold"]
                pred_frame["model_set"] = model_set
                pred_frame["model_family"] = actual_family
                predictions_by_combo[combo].append(pred_frame)
                fold_cls = classification_metrics(pred_frame["target"], proba)
                fold_cls.update(rank_ic_by_date(pred_frame, ret_col="excess_return_5d"))
                fold_cls["fold"] = fold["fold"]
                fold_classification[combo].append(fold_cls)
                if family == "LightGBM" and model_set == "B" and actual_family == "LightGBM":
                    n = min(len(X_test), config.shap_max_rows)
                    if n > 0:
                        idx = np.sort(rng.choice(len(X_test), size=n, replace=False)) if len(X_test) > n else np.arange(len(X_test))
                        shap_models.append((model, X_test.iloc[idx].copy(), list(features)))
                    try:
                        model.booster_.save_model(str(artifact_dir / f"model_b_lightgbm_fold{fold['fold']}.txt"))
                    except Exception:
                        pass
                logger.info(
                    "event=model_fit fold=%d combo=%s rows_train=%d rows_test=%d auc=%.4f f1=%.4f",
                    fold["fold"], combo, len(train_df), len(test_df),
                    fold_cls["roc_auc"], fold_cls["f1"],
                )
        del X_train, X_test, train_df, test_df
        gc.collect()

    logger.info("event=folds_complete folds=%d", len(fold_records))
    results: List[Dict[str, Any]] = []
    table_rows: List[Dict[str, Any]] = []

    def _evaluate_slice(subset: pd.DataFrame) -> Dict[str, Any]:
        if subset.empty:
            return {
                "rows": 0,
                "pooled_classification": {},
                "portfolio": {"rebalances": 0, "trade_count": 0, "low_trade_count_flag": True},
            }
        return {
            "rows": int(len(subset)),
            "pooled_classification": _metric_summary(subset),
            "portfolio": portfolio_backtest(
                subset,
                top_decile=config.top_decile,
                min_positions=config.min_positions,
                max_positions=config.max_positions,
                buy_cost_bps=config.buy_cost_bps,
                sell_cost_bps=config.sell_cost_bps,
                horizon=config.label_horizon,
            ),
        }

    for model_set in ("A", "B"):
        for family in MODEL_FAMILIES:
            combo = f"{model_set}_{family}"
            preds = pd.concat(predictions_by_combo[combo], ignore_index=True)
            preds = preds.sort_values(["session_idx", "ticker"], kind="mergesort").reset_index(drop=True)
            all_slice = _evaluate_slice(preds)
            liquid_preds = preds[preds["is_liquid_t"].fillna(False).astype(bool)].copy()
            liquid_slice = _evaluate_slice(liquid_preds)
            summary = all_slice["pooled_classification"]
            portfolio = all_slice["portfolio"]
            liquid_summary = liquid_slice["pooled_classification"]
            liquid_portfolio = liquid_slice["portfolio"]
            secondary = _secondary_jkse_metrics(preds)
            fold_frames = pd.DataFrame(fold_classification[combo])
            cv_mean = {
                "roc_auc": float(fold_frames["roc_auc"].mean()),
                "f1": float(fold_frames["f1"].mean()),
                "rank_ic_mean": float(fold_frames["rank_ic_mean"].mean()),
            }
            cv_std = {
                "roc_auc": float(fold_frames["roc_auc"].std(ddof=1)),
                "f1": float(fold_frames["f1"].std(ddof=1)),
                "rank_ic_mean": float(fold_frames["rank_ic_mean"].std(ddof=1)),
            }
            actual_family = str(preds["model_family"].iloc[0]) if not preds.empty else family
            entry = {
                "combo": combo,
                "model_set": model_set,
                "model_family_requested": family,
                "model_family_actual": actual_family,
                "pooled_classification": summary,
                "portfolio": portfolio,
                "slices": {
                    "all_active": all_slice,
                    "liquid_subuniverse": liquid_slice,
                },
                "secondary_sensitivity_jkse": secondary,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
            }
            results.append(entry)
            table_rows.append({
                "Model Set": f"Model {model_set}",
                "Model": family,
                "ROC-AUC": round(summary["roc_auc"], 4),
                "F1": round(summary["f1"], 4),
                "Rank IC": round(summary["rank_ic_mean"], 4),
                "CAGR": round(portfolio.get("cagr", float("nan")), 4),
                "Sharpe": round(portfolio.get("sharpe", float("nan")), 4),
                "Sortino": round(portfolio.get("sortino", float("nan")), 4),
                "Calmar": round(portfolio.get("calmar", float("nan")), 4),
                "MDD": round(portfolio.get("mdd", float("nan")), 4),
                "Turnover": round(portfolio.get("mean_turnover_one_way", float("nan")), 4),
                "Trade Count": int(portfolio.get("trade_count", 0)),
                "Flag": "LOW_TRADES(<30)" if portfolio.get("low_trade_count_flag", True) else "",
                "CV_ROC_AUC_mean": round(cv_mean["roc_auc"], 4),
                "CV_ROC_AUC_std": round(cv_std["roc_auc"], 4),
                "JKSE_AUC": round(secondary.get("roc_auc", float("nan")), 4),
                "JKSE_Rank_IC": round(secondary.get("rank_ic_mean", float("nan")), 4),
                "Liquid_Rows": int(liquid_slice["rows"]),
                "Liquid_AUC": round(liquid_summary.get("roc_auc", float("nan")), 4),
                "Liquid_Rank_IC": round(liquid_summary.get("rank_ic_mean", float("nan")), 4),
                "Liquid_CAGR": round(liquid_portfolio.get("cagr", float("nan")), 4),
                "Liquid_Sharpe": round(liquid_portfolio.get("sharpe", float("nan")), 4),
                "Liquid_Sortino": round(liquid_portfolio.get("sortino", float("nan")), 4),
                "Liquid_Calmar": round(liquid_portfolio.get("calmar", float("nan")), 4),
                "Liquid_MDD": round(liquid_portfolio.get("mdd", float("nan")), 4),
                "Liquid_Turnover": round(liquid_portfolio.get("mean_turnover_one_way", float("nan")), 4),
                "Liquid_Trade_Count": int(liquid_portfolio.get("trade_count", 0)),
                "Liquid_Flag": "LOW_TRADES(<30)" if liquid_portfolio.get("low_trade_count_flag", True) else "",
            })

    logger.info("event=results_complete combos=%d", len(results))
    active_model_b = feature_sets["B"]
    active_macro = [c for c in MACRO_FEATURES if c in active_model_b]
    active_technical = [c for c in TECHNICAL_FEATURES if c in active_model_b]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stationarity = stationarity_tests(
            frame, feature_columns=[*active_technical, *active_macro, *FUNDAMENTAL_FEATURES]
        )
    logger.info("event=stationarity_complete features=%d", len(stationarity))
    logger.info("event=shap_start models=%d", len(shap_models))
    mean_abs_shap, shap_rows = compute_shap_mean_abs(
        shap_models, seed=config.seed, max_rows_per_fold=config.shap_max_rows
    )
    logger.info("event=shap_complete rows=%d features=%d", shap_rows, len(mean_abs_shap))
    ranked_shap = _ranked_shap(mean_abs_shap)
    top_shap = ranked_shap[:10]
    shap_family_summary = summarize_shap_families(
        mean_abs_shap,
        technical_features=active_technical,
        macro_features=active_macro,
        fundamental_features=FUNDAMENTAL_FEATURES,
    )
    shap_family_summary["rows_aggregated"] = int(shap_rows)
    shap_family_summary["selection"] = (
        "Mean |SHAP| across pooled out-of-fold Model B LightGBM test samples"
    )

    ablation_table = pd.DataFrame(table_rows)
    _write_csv(ablation_table, artifact_dir / "ablation_table.csv")
    write_json_atomic(artifact_dir / "stationarity.json", stationarity)
    write_json_atomic(artifact_dir / "shap_top10.json", {
        "selection": "Top-10 mean |SHAP| Model B LightGBM out-of-fold test samples",
        "rows_aggregated": int(shap_rows),
        "top_features": top_shap,
    })
    write_json_atomic(artifact_dir / "shap_all_features.json", {
        "selection": "All features mean |SHAP| Model B LightGBM out-of-fold test samples",
        "rows_aggregated": int(shap_rows),
        "features": ranked_shap,
    })
    write_json_atomic(artifact_dir / "shap_family_summary.json", shap_family_summary)
    write_json_atomic(artifact_dir / "fold_manifest.json", {
        "generated_at": _utc_now_iso(),
        "config": config.model_dump(mode="json"),
        "pink_sheet_gate": pink_sheet_gate,
        "zero_variance_drop_rule": "fit_strictly_on_X_train_per_fold",
        "folds": fold_records,
    })

    manifest = {
        "schema_version": 1,
        "generated_at": _utc_now_iso(),
        "config": config.model_dump(mode="json"),
        "data_info": data_info,
        "pink_sheet_gate": pink_sheet_gate,
        "folds": fold_records,
        "results": results,
        "ablation_table": table_rows,
        "top_shap": top_shap,
        "shap_family_summary": shap_family_summary,
        "slices": {
            "all_active": "zero-volume rows excluded at signal session t; current universe",
            "liquid_subuniverse": (
                "strictly point-in-time at signal t: close_t >= 100 IDR and trailing "
                "20-session median traded value (close*volume) >= 500,000,000 IDR; "
                "no look-ahead into t+1..t+5"
            ),
        },
        "stationarity_summary": {
            name: info.get("verdict", info.get("status")) for name, info in stationarity.items()
        },
        "artifacts": {
            "ablation_table_csv": str(artifact_dir / "ablation_table.csv"),
            "fold_manifest": str(artifact_dir / "fold_manifest.json"),
            "stationarity": str(artifact_dir / "stationarity.json"),
            "shap_top10": str(artifact_dir / "shap_top10.json"),
            "shap_all_features": str(artifact_dir / "shap_all_features.json"),
            "shap_family_summary": str(artifact_dir / "shap_family_summary.json"),
        },
        "notes": [
            "Signal at close t; entry open t+1; exit close t+5 in exact session indices.",
            "Primary excess vs equal-weight active-universe proxy; threshold 0.004.",
            "Secondary sensitivity vs strict-overlap ^JKSE exact-session returns, no forward-fill.",
            "Zero-volume rows excluded from train/test with logged counts.",
            "Imputer/scaler fit strictly inside each training fold.",
            "IDX costs: buy 15 bps, sell 25 bps (round-trip 40 bps); non-overlapping 5-session top-decile equal-weight portfolio.",
            "Embargo gap >= 5 sessions after last training label exit before test block.",
            (
                f"Defaults aligned with memory-stable run: n_folds={config.n_folds}, "
                f"rf_trees={config.rf_trees}; 5-fold/RF100 attempts hit environment memory pressure."
            ),
            (
                "Pink Sheet active-feature gate: coal_aud_usd_mt/nickel_usd_mt/cpo_usd_mt excluded "
                f"from MACRO_FEATURES when months_stale_vs_cutoff > {PINK_SHEET_MAX_STALE_MONTHS} "
                f"(current months_stale={pink_sheet_gate['months_stale_vs_cutoff']}, "
                f"triggered={pink_sheet_gate['gate_triggered']})."
            ),
            "Zero-variance features auto-dropped using X_train only inside each fold (logged in fold_manifest.json).",
            "Liquid sub-universe slice: point-in-time close_t >= 100 IDR and trailing 20-session median traded value >= 500,000,000 IDR.",
        ],
    }
    write_json_atomic(artifact_dir / "ablation_metrics.json", manifest)
    try:
        report_lines = [
            "# Track 1 Purged Walk-Forward Ablation",
            "",
            f"Generated: {manifest['generated_at']}",
            f"Rows: {data_info.get('rows')} | Tickers: {data_info.get('tickers')} | Sessions: {data_info.get('sessions')}",
            (
                f"Config: n_folds={config.n_folds} | rf_trees={config.rf_trees} | "
                f"embargo={config.embargo_sessions} | horizon={config.label_horizon} | seed={config.seed}"
            ),
            (
                f"Pink Sheet gate: months_stale={pink_sheet_gate['months_stale_vs_cutoff']} | "
                f"triggered={pink_sheet_gate['gate_triggered']} | dropped={pink_sheet_gate['dropped_features']}"
            ),
            "",
            "## Slice 1 — `all_active` (zero-volume excluded at t)",
            "",
            "| Model Set | Model | ROC-AUC | F1 | Rank IC | CAGR | Sharpe | Sortino | Calmar | MDD | Turnover | Trade Count | Flag |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in table_rows:
            report_lines.append(
                "| {Model Set} | {Model} | {ROC-AUC} | {F1} | {Rank IC} | {CAGR} | {Sharpe} | "
                "{Sortino} | {Calmar} | {MDD} | {Turnover} | {Trade Count} | {Flag} |".format(**row)
            )
        report_lines += [
            "",
            "## Slice 2 — `liquid_subuniverse` (point-in-time at t: close>=100 IDR & trailing 20-session median traded value>=500M IDR)",
            "",
            "| Model Set | Model | Liquid Rows | ROC-AUC | Rank IC | CAGR | Sharpe | Sortino | Calmar | MDD | Turnover | Trade Count | Flag |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in table_rows:
            report_lines.append(
                "| {Model Set} | {Model} | {Liquid_Rows} | {Liquid_AUC} | {Liquid_Rank_IC} | "
                "{Liquid_CAGR} | {Liquid_Sharpe} | {Liquid_Sortino} | {Liquid_Calmar} | "
                "{Liquid_MDD} | {Liquid_Turnover} | {Liquid_Trade_Count} | {Liquid_Flag} |".format(**row)
            )
        report_lines += [
            "",
            "## SHAP Family Summary (Model B LightGBM, mean |SHAP|)",
            "",
            f"Rows aggregated: {shap_rows} | Total mean |SHAP|: {shap_family_summary['total_mean_abs_shap']:.6f}",
            "",
            "| Family | Total mean|SHAP| | Share | N features |",
            "|---|---|---|---|",
        ]
        for family_name, info in shap_family_summary["families"].items():
            report_lines.append(
                f"| {family_name} | {info['total_mean_abs_shap']:.6f} | {info['share']:.4f} | {info['n_features']} |"
            )
        report_lines += ["", "### Fundamental Pillars", "", "| Pillar | Total mean|SHAP| | Share within fundamentals | N features |", "|---|---|---|---|"]
        for pillar, info in shap_family_summary["fundamental_pillars"].items():
            report_lines.append(
                f"| {pillar} | {info['total_mean_abs_shap']:.6f} | {info['share_within_fundamentals']:.4f} | {info['n_features']} |"
            )
        report_lines += ["", "### Top-5 Fundamental Features (SHAP)", ""]
        for item in shap_family_summary["top5_fundamental_features"]:
            report_lines.append(
                f"{item['rank']}. `{item['feature']}` mean|SHAP|={item['mean_abs_shap']:.6f}"
            )
        if not shap_family_summary["top5_fundamental_features"]:
            report_lines.append("SHAP_UNAVAILABLE")
        report_lines += ["", "## Top-10 SHAP (Model B LightGBM)", ""]
        for item in top_shap:
            report_lines.append(f"{item['rank']}. `{item['feature']}` mean|SHAP|={item['mean_abs_shap']:.6f}")
        if not top_shap:
            report_lines.append("SHAP_UNAVAILABLE")
        (artifact_dir / "ablation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    except Exception as exc:
        logger.warning("event=report_write_failed error=%s", exc)
    logger.info(
        "event=ablation_complete results=%d artifact_dir=%s top_shap=%s",
        len(results), artifact_dir, [i["feature"] for i in top_shap[:3]],
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Track 1 purged WF ablation.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--macro-path", type=Path, default=DEFAULT_MACRO_PATH)
    parser.add_argument("--fundamental-features", type=Path, default=DEFAULT_FUNDAMENTAL_FEATURES)
    parser.add_argument("--freeze-cutoff", type=str, default=FREEZE_CUTOFF.isoformat())
    parser.add_argument("--embargo-sessions", type=int, default=EMBARGO_SESSIONS)
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--initial-train-sessions", type=int, default=INITIAL_TRAIN_SESSIONS)
    parser.add_argument("--rf-trees", type=int, default=RF_TREES)
    parser.add_argument("--lgbm-estimators", type=int, default=200)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = TrainConfig(
            freeze_cutoff=args.freeze_cutoff,
            data_root=args.data_root,
            artifact_dir=args.artifact_dir,
            macro_path=args.macro_path,
            fundamental_features_path=args.fundamental_features,
            embargo_sessions=args.embargo_sessions,
            n_folds=args.n_folds,
            initial_train_sessions=args.initial_train_sessions,
            rf_trees=args.rf_trees,
            lgbm_estimators=args.lgbm_estimators,
        )
        manifest = run_ablation(config)
    except Exception as exc:
        logger.error("Track 1 ablation failed: %s", exc)
        logger.error("event=ablation_traceback %s", traceback.format_exc().replace("\n", " | "))
        return 1
    summary = {
        "artifact_dir": str(args.artifact_dir),
        "table": manifest["ablation_table"],
        "top_shap": manifest["top_shap"],
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True, default=str))
    else:
        for row in manifest["ablation_table"]:
            print(row)
        print("top_shap:", [i["feature"] for i in manifest["top_shap"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
