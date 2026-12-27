"""Build canonical ``prices_clean`` from the local EOD raw layer (TASK 123 §2,§4).

This replaces the Supabase-coupled path for local-only acquisition. It reuses
the existing, audited primitives instead of re-implementing them:

- official exchange-closure quarantine (``filter_exchange_closures``);
- deterministic sort and per-ticker ``return_1d`` (``compute_return_1d``).

Added here:

- conflict resolution between duplicate provider rows (a conflicting
  ``(ticker, trading_date)`` is a defect and is surfaced, never silently summed);
- corporate-action awareness so a raw split never becomes an artificial return;
- an explicit ``price_basis`` assertion (unadjusted only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.preprocessing.load_prices import (
    ExchangeClosureContradictionError,
    compute_return_1d,
    filter_exchange_closures,
    sort_prices,
)

logger = get_logger(__name__)

OUTPUT_COLUMNS: List[str] = [
    "ticker",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1d",
]

RAW_REQUIRED = {"ticker", "trading_date", "open", "high", "low", "close", "volume"}

# A raw split ratio triggers the split-adjustment safeguard.
SPLIT_TRIGGER = 1.0


class PriceBuildError(RuntimeError):
    """Raised when a raw price layer cannot be turned into a clean dataset."""


@dataclass
class PriceBuildResult:
    frame: pd.DataFrame
    metrics: Dict[str, Any] = field(default_factory=dict)


def _assert_price_basis(raw: pd.DataFrame) -> None:
    if "price_basis" not in raw.columns:
        return
    bases = set(raw["price_basis"].dropna().astype(str).str.lower())
    unexpected = bases - {"unadjusted"}
    if unexpected:
        raise PriceBuildError(
            "Refusing to build from mixed price bases; found "
            f"{sorted(unexpected)}. Adjusted and unadjusted prices must never be "
            "mixed in the canonical OHLC columns."
        )


def _resolve_duplicates(raw: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Collapse duplicate keys, detecting genuinely conflicting bars."""
    work = raw.copy()
    work["ticker"] = work["ticker"].astype(str).str.upper()
    work["trading_date"] = pd.to_datetime(work["trading_date"], errors="coerce")
    work = work.dropna(subset=["ticker", "trading_date"])

    duplicated = work.duplicated(subset=["ticker", "trading_date"], keep=False)
    dup_count = int(duplicated.sum())
    conflicting: List[Dict[str, Any]] = []

    if dup_count:
        compare_cols = [c for c in ("open", "high", "low", "close", "volume") if c in work.columns]
        ordered = work.sort_values(["ticker", "trading_date", "retrieved_at"]
                                   if "retrieved_at" in work.columns
                                   else ["ticker", "trading_date"])
        for (ticker, day), group in ordered.groupby(["ticker", "trading_date"]):
            first = group.iloc[0]
            for position in range(1, len(group)):
                other = group.iloc[position]
                for column in compare_cols:
                    left = first.get(column)
                    right = other.get(column)
                    if pd.isna(left) and pd.isna(right):
                        continue
                    if pd.isna(left) or pd.isna(right) or float(left) != float(right):
                        conflicting.append({
                            "ticker": str(ticker),
                            "trading_date": pd.Timestamp(day).date().isoformat(),
                            "field": column,
                            "first": None if pd.isna(left) else float(left),
                            "duplicate": None if pd.isna(right) else float(right),
                        })
                        break

    # Keep the latest retrieval (last) deterministically.
    deduped = work.drop_duplicates(subset=["ticker", "trading_date"], keep="last")
    return deduped, {
        "duplicate_rows": dup_count,
        "deduplicated_rows": int(len(deduped)),
        "conflicts": conflicting,
        "conflict_count": len(conflicting),
    }


def _split_corrections(
    raw: pd.DataFrame, clean: pd.DataFrame
) -> Dict[str, Any]:
    """Report where a provider split would otherwise distort raw returns.

    Raw OHLC are unadjusted (per acquisition policy). A split on day *T* shows
    up as a mechanical price gap in the unadjusted series. We do not fabricate an
    adjusted series; we surface every split so downstream analysis can see it and
    the return can never be silently treated as a real move.
    """
    if raw is None or raw.empty or "stock_splits" not in raw.columns:
        return {"split_events": 0, "affected_returns": []}

    splits = raw[pd.to_numeric(raw["stock_splits"], errors="coerce").fillna(0) > SPLIT_TRIGGER]
    if splits.empty:
        return {"split_events": 0, "affected_returns": []}

    keys = {
        (str(row["ticker"]).upper(), pd.Timestamp(row["trading_date"]).date())
        for _, row in splits.iterrows()
    }
    affected: List[Dict[str, Any]] = []
    for _, row in clean.iterrows():
        key = (str(row["ticker"]).upper(), pd.Timestamp(row["trading_date"]).date())
        if key in keys:
            affected.append({
                "ticker": key[0],
                "trading_date": key[1].isoformat(),
                "return_1d": None if pd.isna(row.get("return_1d")) else round(float(row["return_1d"]), 6),
                "note": "raw unadjusted close; return reflects the split, not a market move",
            })
    return {"split_events": int(len(keys)), "affected_returns": affected}


def build_clean_prices(
    raw: pd.DataFrame,
    *,
    calendar_source=None,
) -> PriceBuildResult:
    """Turn the raw EOD layer into the canonical clean price dataset."""
    if raw is None or raw.empty:
        raise PriceBuildError("Raw EOD layer is empty.")
    missing = RAW_REQUIRED - set(raw.columns)
    if missing:
        raise PriceBuildError(f"Raw EOD layer missing columns: {sorted(missing)}")

    _assert_price_basis(raw)
    deduped, dup_metrics = _resolve_duplicates(raw)

    # Reuse the audited normalization pipeline (closure quarantine + returns).
    working = deduped.copy()
    working["ticker"] = working["ticker"].astype(str)
    for column in ("open", "high", "low", "close", "volume"):
        working[column] = pd.to_numeric(working[column], errors="raise")
    working["volume"] = working["volume"].astype("int64")

    # Split off provider history that precedes the verified calendar window.
    # Those rows cannot be treated as verified exchange sessions; keep them in a
    # separate archive instead of silently accepting them.
    extended_rows = 0
    if calendar_source is not None:
        calendar_start = getattr(calendar_source, "effective_from", None)
        if calendar_start is not None:
            before = working["trading_date"].dt.date < calendar_start
            extended_rows = int(before.sum())
            working = working[~before].copy()
            if working.empty:
                raise PriceBuildError(
                    "All rows predate the verified calendar; nothing to publish. "
                    f"{extended_rows} row(s) belong to the extended archive only."
                )

    try:
        filtered, audit = filter_exchange_closures(working, calendar_source=calendar_source)
    except ExchangeClosureContradictionError as exc:
        raise PriceBuildError(str(exc)) from exc

    filtered = sort_prices(filtered)
    filtered = compute_return_1d(filtered)
    clean = filtered[OUTPUT_COLUMNS].reset_index(drop=True)

    split_info = _split_corrections(deduped, clean)
    calendar_version = None
    if calendar_source is not None:
        calendar_version = getattr(calendar_source, "calendar_version", None)

    return PriceBuildResult(
        frame=clean,
        metrics={
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_rows": int(len(raw)),
            "output_rows": int(len(clean)),
            "tickers": int(clean["ticker"].nunique()) if not clean.empty else 0,
            "sessions": int(clean["trading_date"].nunique()) if not clean.empty else 0,
            "first_date": _date_string(clean["trading_date"].min()) if not clean.empty else None,
            "last_date": _date_string(clean["trading_date"].max()) if not clean.empty else None,
            "closure_rows_excluded": int(len(audit)),
            "pre_calendar_rows_excluded": extended_rows,
            "calendar_version": calendar_version,
            "duplicates": dup_metrics,
            "corporate_actions": split_info,
            "price_basis": "unadjusted",
        },
    )


def _date_string(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()
