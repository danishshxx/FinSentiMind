"""Frozen macro, benchmark, FX and commodity enrichment (Track 1).

All external series are frozen at or before ``2026-12-04`` (Asia/Jakarta) and
aligned to the verified local IDX trading calendar without look-ahead:

- ``^JKSE`` is matched by exact session date only (never forward-filled).
- ``USDIDR=X``, ``GC=F`` and ``CL=F`` are global closes; a close dated ``t``
  is only usable at the next IDX session ``t+1`` (strict ``date < session``
  backward asof join, ``allow_exact_matches=False``).
- Bank Indonesia BI-Rate is parsed from the official public table and frozen
  at the announcement date ``<= cutoff`` (so ``2026-11-18 = 6.00%`` is kept
  and ``2026-12-16 = 6.25%`` is excluded).
- A single polite World Bank Pink Sheet fetch is attempted for monthly
  coal/nickel/CPO/oil. If unreachable or the sheet layout is missing, the
  status is logged as ``UNAVAILABLE``; nothing is fabricated.

Every join logs pre/post row counts and the exact source observation date
(``*_as_of``) is stored alongside each value.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.logging import get_logger, setup_logging
from ml.preprocessing.dataset_store import resolve_active_dataset_dir, write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "ml" / "data" / "acquisition"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "macro_market.parquet"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "macro_market.manifest.json"
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "ml" / "data"

FREEZE_CUTOFF = date(2026, 12, 4)
MARKET_TZ = "Asia/Jakarta"
USER_AGENT = "FinSentiMind-acquisition/1.0 (research; polite single fetch)"

BI_RATE_URL = "https://www.bi.go.id/id/statistik/indikator/bi-rate.aspx"
PINK_SHEET_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "5d903e848db1d1b83e0ec8f744e55570-0350012021/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)

YFINANCE_SYMBOLS: Dict[str, Tuple[str, str]] = {
    "jkse": ("^JKSE", "exact"),
    "usdidr": ("USDIDR=X", "shift_next_session"),
    "gold": ("GC=F", "shift_next_session"),
    "oil": ("CL=F", "shift_next_session"),
}

_MONTHS = {
    "jan": 1, "januari": 1, "january": 1,
    "feb": 2, "februari": 2, "february": 2,
    "mar": 3, "maret": 3, "march": 3,
    "apr": 4, "april": 4,
    "mei": 5, "may": 5,
    "jun": 6, "juni": 6, "june": 6,
    "jul": 7, "juli": 7, "july": 7,
    "agu": 8, "agt": 8, "ags": 8, "aug": 8, "agustus": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "okt": 10, "oct": 10, "oktober": 10, "october": 10,
    "nov": 11, "nop": 11, "november": 11,
    "des": 12, "dec": 12, "desember": 12, "december": 12,
}


class MacroMarketError(ValueError):
    """Raised when macro input violates the freeze/point-in-time contract."""


class MacroMarketConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    freeze_cutoff: date = FREEZE_CUTOFF
    output_path: Path = DEFAULT_OUTPUT
    manifest_path: Path = DEFAULT_MANIFEST
    calendar_path: Optional[Path] = None
    timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    fetch_yfinance: bool = True
    fetch_bi_rate: bool = True
    fetch_pink_sheet: bool = True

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


class SourceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: str
    http_status: Optional[int] = None
    rows: int = 0
    as_of_date: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class MacroMarketManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    freeze_cutoff: str
    timezone: str = MARKET_TZ
    sessions: int
    rows: int
    sources: Dict[str, SourceReport]
    columns: List[str]
    notes: List[str] = Field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_dates(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series)
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
    return values.dt.normalize().astype("datetime64[ns]")


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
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


def load_idx_sessions(
    calendar_path: Optional[Path] = None,
    *,
    freeze_cutoff: date = FREEZE_CUTOFF,
    sessions: Optional[Iterable[Any]] = None,
) -> pd.DatetimeIndex:
    """Return verified IDX sessions normalized to naive dates ``<= cutoff``."""
    if sessions is not None:
        values = _normalize_dates(pd.Series(list(sessions)))
    else:
        path = Path(calendar_path) if calendar_path else (
            resolve_active_dataset_dir(DEFAULT_DATA_ROOT) / "trading_calendar.parquet"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Trading calendar not found: {path}")
        cal = pd.read_parquet(path)
        if "is_trading_day" in cal.columns:
            cal = cal[cal["is_trading_day"].astype(bool)]
        date_col = "date" if "date" in cal.columns else "trading_date"
        values = _normalize_dates(cal[date_col])
    cutoff = pd.Timestamp(freeze_cutoff)
    values = values.dropna()
    values = values[values <= cutoff]
    values = pd.DatetimeIndex(sorted(values.unique()))
    if len(values) == 0:
        raise MacroMarketError("no IDX sessions available at or before freeze cutoff")
    return values


# ---------------------------------------------------------------------------
# yfinance history freezing and alignment
# ---------------------------------------------------------------------------


def freeze_yfinance_history(
    history: pd.DataFrame,
    *,
    cutoff: date = FREEZE_CUTOFF,
    value_col: str = "Close",
) -> pd.DataFrame:
    """Normalize a yfinance history frame to frozen unique date/close rows."""
    if history is None or history.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype="float64")})
    if value_col not in history.columns:
        raise MacroMarketError(f"history missing column {value_col!r}")
    frame = pd.DataFrame({"date": _normalize_dates(pd.Series(history.index))})
    frame["close"] = pd.to_numeric(pd.Series(history[value_col]).to_numpy(), errors="coerce")
    rows_before = int(len(frame))
    cutoff_ts = pd.Timestamp(cutoff)
    frame = frame[frame["date"] <= cutoff_ts]
    rows_frozen = int(len(frame))
    frame = frame.dropna(subset=["close", "date"]).drop_duplicates(subset=["date"], keep="last")
    frame = frame.sort_values("date", kind="mergesort").reset_index(drop=True)
    logger.info(
        "event=freeze_yfinance_history rows_before=%d rows_after_cutoff=%d "
        "rows_valid=%d cutoff=%s missing_close_dropped=%d",
        rows_before,
        rows_frozen,
        int(len(frame)),
        cutoff,
        rows_before - rows_frozen + (rows_frozen - int(len(frame))),
    )
    return frame


def align_exact_to_sessions(
    series_df: pd.DataFrame,
    sessions: Iterable[Any],
    *,
    prefix: str,
) -> pd.DataFrame:
    """Exact-date alignment (no forward-fill) for local benchmark series."""
    sessions_index = load_idx_sessions(sessions=sessions)
    right = series_df[["date", "close"]].dropna().copy()
    right["date"] = _normalize_dates(right["date"])
    right = right.drop_duplicates(subset=["date"], keep="last")
    left = pd.DataFrame({"trading_date": sessions_index})
    pre = int(len(left))
    merged = left.merge(right.rename(columns={"date": f"{prefix}_as_of", "close": f"{prefix}_close"}),
                        left_on="trading_date", right_on=f"{prefix}_as_of", how="left")
    post = int(len(merged))
    matched = int(merged[f"{prefix}_close"].notna().sum())
    logger.info(
        "event=align_exact_to_sessions prefix=%s rows_before=%d rows_after=%d "
        "matched=%d missing=%d",
        prefix, pre, post, matched, pre - matched,
    )
    if post != pre:
        raise MacroMarketError(f"exact alignment row-count mismatch {prefix}: {pre}->{post}")
    if (merged[f"{prefix}_as_of"].dropna() > merged.loc[merged[f"{prefix}_as_of"].notna(), "trading_date"]).any():
        raise MacroMarketError(f"exact alignment produced future values for {prefix}")
    return merged


def shift_global_closes_to_sessions(
    series_df: pd.DataFrame,
    sessions: Iterable[Any],
    *,
    prefix: str,
) -> pd.DataFrame:
    """Map global close dated ``t`` to the next IDX session strictly after ``t``.

    Uses ``direction='backward'`` with ``allow_exact_matches=False`` so a close
    dated on an IDX session date is never used on that same session.
    """
    sessions_index = load_idx_sessions(sessions=sessions)
    right = series_df[["date", "close"]].dropna().copy()
    right["date"] = _normalize_dates(right["date"])
    right = right.drop_duplicates(subset=["date"], keep="last").sort_values("date", kind="mergesort")
    right = right.rename(columns={"date": f"{prefix}_as_of", "close": f"{prefix}_close"})
    left = pd.DataFrame({"trading_date": sessions_index}).sort_values("trading_date", kind="mergesort")
    pre = int(len(left))
    merged = pd.merge_asof(
        left,
        right,
        left_on="trading_date",
        right_on=f"{prefix}_as_of",
        direction="backward",
        allow_exact_matches=False,
    )
    post = int(len(merged))
    logger.info(
        "event=shift_global_closes_to_sessions prefix=%s rows_before=%d rows_after=%d "
        "matched=%d missing=%d rule=global_t_to_IDX_t_plus_1",
        prefix, pre, post, int(merged[f"{prefix}_close"].notna().sum()),
        int(merged[f"{prefix}_close"].isna().sum()),
    )
    if post != pre:
        raise MacroMarketError(f"shift alignment row-count mismatch {prefix}: {pre}->{post}")
    future = merged[f"{prefix}_as_of"].notna() & (merged[f"{prefix}_as_of"] >= merged["trading_date"])
    if future.any():
        raise MacroMarketError(f"look-ahead detected in shifted global series {prefix}")
    return merged


# ---------------------------------------------------------------------------
# BI-Rate official table parser
# ---------------------------------------------------------------------------


def parse_bi_rate_html(html_text: str) -> pd.DataFrame:
    """Parse the official BI-Rate HTML table into announcement_date/rate rows."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_text, "html.parser")
    records: List[Dict[str, Any]] = []
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["th", "td"])]
            if len(cells) < 3 or not cells[0].isdigit():
                continue
            date_raw, rate_raw = cells[1], cells[2]
            match = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", date_raw)
            if not match:
                continue
            month = _MONTHS.get(match.group(2).lower())
            if month is None:
                continue
            rate_match = re.search(r"(-?\d+(?:[.,]\d+)?)\s*%", rate_raw)
            if not rate_match:
                continue
            rate = float(rate_match.group(1).replace(",", "."))
            if not (0.0 < rate < 100.0):
                continue
            records.append({
                "announcement_date": pd.Timestamp(year=int(match.group(3)), month=month, day=int(match.group(1))),
                "bi_rate": rate,
            })
    if not records:
        raise MacroMarketError("BI-Rate table parser found no valid rows")
    frame = pd.DataFrame(records).drop_duplicates(subset=["announcement_date"], keep="last")
    return frame.sort_values("announcement_date", kind="mergesort").reset_index(drop=True)


def freeze_bi_rate(
    rate_df: pd.DataFrame,
    *,
    cutoff: date = FREEZE_CUTOFF,
) -> pd.DataFrame:
    rows_before = int(len(rate_df))
    cutoff_ts = pd.Timestamp(cutoff)
    frozen = rate_df[pd.to_datetime(rate_df["announcement_date"]) <= cutoff_ts].copy()
    frozen["announcement_date"] = pd.to_datetime(frozen["announcement_date"]).dt.normalize().astype("datetime64[ns]")
    frozen = frozen.sort_values("announcement_date", kind="mergesort").reset_index(drop=True)
    logger.info(
        "event=freeze_bi_rate rows_before=%d rows_after=%d cutoff=%s last_rate=%s as_of=%s",
        rows_before, int(len(frozen)), cutoff,
        float(frozen["bi_rate"].iloc[-1]) if len(frozen) else None,
        frozen["announcement_date"].iloc[-1].date() if len(frozen) else None,
    )
    if len(frozen) == 0:
        raise MacroMarketError("BI-Rate table has no observations at or before cutoff")
    return frozen


def align_bi_rate_to_sessions(
    rate_df: pd.DataFrame,
    sessions: Iterable[Any],
) -> pd.DataFrame:
    sessions_index = load_idx_sessions(sessions=sessions)
    right = rate_df[["announcement_date", "bi_rate"]].copy()
    right["announcement_date"] = _normalize_dates(right["announcement_date"])
    right = right.sort_values("announcement_date", kind="mergesort").rename(
        columns={"announcement_date": "bi_rate_as_of"}
    )
    left = pd.DataFrame({"trading_date": sessions_index}).sort_values("trading_date", kind="mergesort")
    pre = int(len(left))
    merged = pd.merge_asof(
        left, right, left_on="trading_date", right_on="bi_rate_as_of",
        direction="backward", allow_exact_matches=True,
    )
    post = int(len(merged))
    logger.info(
        "event=align_bi_rate_to_sessions rows_before=%d rows_after=%d matched=%d",
        pre, post, int(merged["bi_rate"].notna().sum()),
    )
    if post != pre:
        raise MacroMarketError(f"BI-Rate alignment row-count mismatch: {pre}->{post}")
    future = merged["bi_rate_as_of"].notna() & (merged["bi_rate_as_of"] > merged["trading_date"])
    if future.any():
        raise MacroMarketError("BI-Rate alignment produced future values")
    return merged


# ---------------------------------------------------------------------------
# World Bank Pink Sheet (single polite fetch, optional)
# ---------------------------------------------------------------------------


def parse_pink_sheet_monthly(
    content: bytes,
    *,
    cutoff: date = FREEZE_CUTOFF,
) -> pd.DataFrame:
    """Parse monthly coal/nickel/CPO/oil from Pink Sheet bytes."""
    import openpyxl

    try:
        workbook = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except Exception as exc:
        raise MacroMarketError(
            f"Pink Sheet is not a readable xlsx workbook: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        sheet_name = next(
            (name for name in workbook.sheetnames if name.strip().lower() == "monthly prices"),
            None,
        )
        if sheet_name is None:
            raise MacroMarketError("Pink Sheet 'Monthly Prices' sheet missing")
        sheet = workbook[sheet_name]
        rows = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()

    header_idx = None
    col_map: Dict[str, int] = {}
    targets = {
        "coal_aud_usd_mt": ("coal, australian",),
        "nickel_usd_mt": ("nickel",),
        "cpo_usd_mt": ("palm oil",),
        "oil_avg_usd_bbl": ("crude oil, average",),
    }
    for idx, row in enumerate(rows[:30]):
        lowered = [str(v).strip().lower() if v is not None else "" for v in row]
        if any("crude oil, average" in cell for cell in lowered) and any(cell == "nickel" for cell in lowered):
            header_idx = idx
            for field, needles in targets.items():
                for col, cell in enumerate(lowered):
                    if any(needle == cell or needle in cell for needle in needles):
                        col_map[field] = col
                        break
            break
    if header_idx is None or set(col_map) != set(targets):
        raise MacroMarketError(f"Pink Sheet layout missing expected columns: found={col_map}")

    records: List[Dict[str, Any]] = []
    cutoff_ts = pd.Timestamp(cutoff)
    for row in rows[header_idx + 1:]:
        if not row or row[0] is None:
            continue
        m = re.match(r"^(\d{4})M(\d{2})$", str(row[0]).strip())
        if not m:
            continue
        year, month = int(m.group(1)), int(m.group(2))
        if not (1 <= month <= 12):
            continue
        available = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthBegin(1)
        if available > cutoff_ts:
            continue
        rec: Dict[str, Any] = {
            "observation_month": pd.Timestamp(year=year, month=month, day=1),
            "available_date": available.normalize(),
        }
        seen_value = False
        for field, col in col_map.items():
            raw = row[col] if col < len(row) else None
            try:
                value = float(raw) if raw is not None and not isinstance(raw, str) else np.nan
            except (TypeError, ValueError):
                value = np.nan
            rec[field] = value
            if pd.notna(value):
                seen_value = True
        if seen_value:
            records.append(rec)
    if not records:
        raise MacroMarketError("Pink Sheet parser extracted no numeric monthly rows")
    frame = pd.DataFrame(records).sort_values("available_date", kind="mergesort").reset_index(drop=True)
    logger.info(
        "event=parse_pink_sheet_monthly rows=%d first_month=%s last_month=%s",
        int(len(frame)),
        frame["observation_month"].iloc[0].strftime("%Y-%m"),
        frame["observation_month"].iloc[-1].strftime("%Y-%m"),
    )
    return frame


def align_pink_sheet_to_sessions(
    monthly_df: pd.DataFrame,
    sessions: Iterable[Any],
) -> pd.DataFrame:
    sessions_index = load_idx_sessions(sessions=sessions)
    right = monthly_df.copy()
    right["available_date"] = _normalize_dates(right["available_date"])
    right = right.sort_values("available_date", kind="mergesort").rename(
        columns={"available_date": "pinksheet_as_of_month"}
    )
    left = pd.DataFrame({"trading_date": sessions_index}).sort_values("trading_date", kind="mergesort")
    pre = int(len(left))
    merged = pd.merge_asof(
        left, right, left_on="trading_date", right_on="pinksheet_as_of_month",
        direction="backward", allow_exact_matches=True,
    )
    post = int(len(merged))
    logger.info(
        "event=align_pink_sheet_to_sessions rows_before=%d rows_after=%d matched=%d",
        pre, post, int(merged["pinksheet_as_of_month"].notna().sum()),
    )
    if post != pre:
        raise MacroMarketError(f"Pink Sheet alignment row-count mismatch: {pre}->{post}")
    future = merged["pinksheet_as_of_month"].notna() & (merged["pinksheet_as_of_month"] > merged["trading_date"])
    if future.any():
        raise MacroMarketError("Pink Sheet alignment produced future values")
    return merged


# ---------------------------------------------------------------------------
# Network fetchers (injectable for tests; single polite requests)
# ---------------------------------------------------------------------------


def _default_history_fetcher(symbol: str) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(symbol).history(period="5y", interval="1d", auto_adjust=False)


def fetch_yfinance_frozen(
    history_fetcher: Callable[[str], pd.DataFrame],
    *,
    cutoff: date = FREEZE_CUTOFF,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, SourceReport]]:
    frames: Dict[str, pd.DataFrame] = {}
    reports: Dict[str, SourceReport] = {}
    for key, (symbol, rule) in YFINANCE_SYMBOLS.items():
        try:
            history = history_fetcher(symbol)
            frozen = freeze_yfinance_history(history, cutoff=cutoff)
            if frozen.empty:
                raise MacroMarketError("no valid rows <= cutoff")
            frames[key] = frozen
            reports[key] = SourceReport(
                name=f"yfinance:{symbol}",
                status="OK",
                rows=int(len(frozen)),
                as_of_date=frozen["date"].iloc[-1].strftime("%Y-%m-%d"),
                notes=[f"rule={rule}", f"frozen<= {cutoff.isoformat()}"],
            )
        except Exception as exc:  # network/provider outage is reported, never hidden
            logger.warning("event=yfinance_fetch_unavailable symbol=%s error=%s", symbol, exc)
            reports[key] = SourceReport(
                name=f"yfinance:{symbol}",
                status="UNAVAILABLE",
                rows=0,
                notes=[f"{type(exc).__name__}: {exc}", f"rule={rule}"],
            )
        time.sleep(0.25)
    return frames, reports


def fetch_bi_rate_html(
    *,
    http_get: Optional[Callable[..., Any]] = None,
    url: str = BI_RATE_URL,
    timeout: float = 30.0,
) -> Tuple[Optional[str], SourceReport]:
    import requests

    getter = http_get or requests.get
    try:
        response = getter(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        status_code = int(getattr(response, "status_code", 0))
        if status_code != 200:
            return None, SourceReport(
                name="bi.go.id:bi-rate", status="UNAVAILABLE",
                http_status=status_code, notes=[f"HTTP {status_code}"],
            )
        return response.text, SourceReport(
            name="bi.go.id:bi-rate", status="OK_HTTP", http_status=status_code,
            notes=["single polite GET, no bypass"],
        )
    except Exception as exc:
        return None, SourceReport(
            name="bi.go.id:bi-rate", status="UNAVAILABLE",
            notes=[f"{type(exc).__name__}: {exc}"],
        )


def fetch_pink_sheet(
    *,
    http_get: Optional[Callable[..., Any]] = None,
    url: str = PINK_SHEET_URL,
    timeout: float = 30.0,
    cutoff: date = FREEZE_CUTOFF,
) -> Tuple[Optional[pd.DataFrame], SourceReport]:
    import requests

    getter = http_get or requests.get
    try:
        response = getter(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        status_code = int(getattr(response, "status_code", 0))
        if status_code != 200:
            return None, SourceReport(
                name="worldbank:pink_sheet", status="UNAVAILABLE",
                http_status=status_code, notes=[f"HTTP {status_code}"],
            )
        monthly = parse_pink_sheet_monthly(response.content, cutoff=cutoff)
        last_month = monthly["observation_month"].iloc[-1]
        months_stale = (cutoff.year - last_month.year) * 12 + (cutoff.month - last_month.month)
        status = "OK_STALE" if months_stale > 2 else "OK"
        return monthly, SourceReport(
            name="worldbank:pink_sheet", status=status, http_status=status_code,
            rows=int(len(monthly)),
            as_of_date=last_month.strftime("%Y-%m"),
            notes=[
                f"observation_month_last={last_month.strftime('%Y-%m')}",
                f"months_stale_vs_cutoff={months_stale}",
                "monthly value available first day of following month",
            ],
        )
    except Exception as exc:
        return None, SourceReport(
            name="worldbank:pink_sheet", status="UNAVAILABLE",
            notes=[f"{type(exc).__name__}: {exc}", "no fabrication"],
        )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble_macro_frame(
    sessions: Iterable[Any],
    yfinance_frames: Dict[str, pd.DataFrame],
    bi_rate_frozen: Optional[pd.DataFrame] = None,
    pink_sheet_monthly: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    sessions_index = load_idx_sessions(sessions=sessions)
    frame = pd.DataFrame({"trading_date": sessions_index})

    if "jkse" in yfinance_frames and not yfinance_frames["jkse"].empty:
        frame = align_exact_to_sessions(yfinance_frames["jkse"], frame["trading_date"], prefix="jkse")
    else:
        frame["jkse_close"] = np.nan
        frame["jkse_as_of"] = pd.NaT

    for key in ("usdidr", "gold", "oil"):
        if key in yfinance_frames and not yfinance_frames[key].empty:
            aligned = shift_global_closes_to_sessions(yfinance_frames[key], frame["trading_date"], prefix=key)
            frame = frame.merge(aligned, on="trading_date", how="left", validate="one_to_one")
        else:
            frame[f"{key}_close"] = np.nan
            frame[f"{key}_as_of"] = pd.NaT

    if bi_rate_frozen is not None and not bi_rate_frozen.empty:
        aligned_rate = align_bi_rate_to_sessions(bi_rate_frozen, frame["trading_date"])
        frame = frame.merge(aligned_rate, on="trading_date", how="left", validate="one_to_one")
    else:
        frame["bi_rate"] = np.nan
        frame["bi_rate_as_of"] = pd.NaT

    if pink_sheet_monthly is not None and not pink_sheet_monthly.empty:
        aligned_pink = align_pink_sheet_to_sessions(pink_sheet_monthly, frame["trading_date"])
        frame = frame.merge(aligned_pink, on="trading_date", how="left", validate="one_to_one")
    else:
        for col in ("coal_aud_usd_mt", "nickel_usd_mt", "cpo_usd_mt", "oil_avg_usd_bbl", "pinksheet_as_of_month"):
            frame[col] = np.nan

    frame = frame.sort_values("trading_date", kind="mergesort").reset_index(drop=True)
    return frame


def run_acquisition(
    config: MacroMarketConfig,
    *,
    history_fetcher: Optional[Callable[[str], pd.DataFrame]] = None,
    http_get: Optional[Callable[..., Any]] = None,
    sessions: Optional[Iterable[Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    config = MacroMarketConfig.model_validate(config.model_dump())
    sessions_index = load_idx_sessions(
        config.calendar_path, freeze_cutoff=config.freeze_cutoff, sessions=sessions
    )
    sources: Dict[str, SourceReport] = {}
    yf_frames: Dict[str, pd.DataFrame] = {}
    if config.fetch_yfinance:
        yf_frames, yf_reports = fetch_yfinance_frozen(
            history_fetcher or _default_history_fetcher, cutoff=config.freeze_cutoff
        )
        sources.update(yf_reports)

    bi_frozen: Optional[pd.DataFrame] = None
    if config.fetch_bi_rate:
        html_text, bi_report = fetch_bi_rate_html(http_get=http_get, timeout=config.timeout_seconds)
        if html_text is not None:
            try:
                parsed = parse_bi_rate_html(html_text)
                bi_frozen = freeze_bi_rate(parsed, cutoff=config.freeze_cutoff)
                bi_report = bi_report.model_copy(update={
                    "status": "OK",
                    "rows": int(len(bi_frozen)),
                    "as_of_date": bi_frozen["announcement_date"].iloc[-1].strftime("%Y-%m-%d"),
                    "notes": [
                        *bi_report.notes,
                        "2026-11-18=6.00% kept; 2026-12-16=6.25% excluded by freeze",
                    ],
                })
            except Exception as exc:
                bi_frozen = None
                bi_report = SourceReport(
                    name="bi.go.id:bi-rate", status="UNAVAILABLE",
                    http_status=bi_report.http_status,
                    notes=[f"{type(exc).__name__}: {exc}"],
                )
        sources["bi_rate"] = bi_report

    pink_monthly: Optional[pd.DataFrame] = None
    if config.fetch_pink_sheet:
        pink_monthly, pink_report = fetch_pink_sheet(
            http_get=http_get, timeout=config.timeout_seconds, cutoff=config.freeze_cutoff
        )
        sources["pink_sheet"] = pink_report

    frame = assemble_macro_frame(
        sessions_index, yf_frames, bi_rate_frozen=bi_frozen, pink_sheet_monthly=pink_monthly
    )
    if (frame["trading_date"] > pd.Timestamp(config.freeze_cutoff)).any():
        raise MacroMarketError("macro frame contains dates after freeze cutoff")
    if frame["trading_date"].duplicated().any():
        raise MacroMarketError("macro frame contains duplicate trading_date rows")

    pink_gate_note = (
        "Pink Sheet active-feature gate: coal/nickel/CPO columns excluded from "
        "MACRO_FEATURES when months_stale_vs_cutoff > 6."
    )
    pink_report = sources.get("pink_sheet")
    if pink_report is not None:
        stale_note = next(
            (n for n in pink_report.notes if n.startswith("months_stale_vs_cutoff=")), None
        )
        if stale_note:
            pink_gate_note = f"{pink_gate_note} Current {stale_note}."
    manifest = MacroMarketManifest(
        generated_at=_utc_now_iso(),
        freeze_cutoff=config.freeze_cutoff.isoformat(),
        sessions=int(len(sessions_index)),
        rows=int(len(frame)),
        sources=sources,
        columns=list(frame.columns),
        notes=[
            "All external series frozen <= 2026-12-04 Asia/Jakarta.",
            "USDIDR=X, GC=F, CL=F: global close t -> next IDX session t+1 (allow_exact_matches=False).",
            "^JKSE matched by exact session date only; gaps never forward-filled.",
            "BI-Rate announcement_date <= session date; 2026-12-16 excluded.",
            "Pink Sheet monthly observation M available on first day of M+1.",
            pink_gate_note,
        ],
    ).model_dump(mode="json")

    _atomic_write_parquet(frame, Path(config.output_path))
    write_json_atomic(Path(config.manifest_path), manifest)
    logger.info(
        "event=macro_market_saved rows=%d sessions=%d cutoff=%s output=%s",
        len(frame), len(sessions_index), config.freeze_cutoff, config.output_path,
    )
    return frame, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Freeze macro/benchmark/FX series.")
    parser.add_argument("--freeze-cutoff", type=str, default=FREEZE_CUTOFF.isoformat())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--calendar", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--skip-yfinance", action="store_true")
    parser.add_argument("--skip-bi-rate", action="store_true")
    parser.add_argument("--skip-pink-sheet", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = MacroMarketConfig(
            freeze_cutoff=args.freeze_cutoff,
            output_path=args.output,
            manifest_path=args.manifest,
            calendar_path=args.calendar,
            timeout_seconds=args.timeout,
            fetch_yfinance=not args.skip_yfinance,
            fetch_bi_rate=not args.skip_bi_rate,
            fetch_pink_sheet=not args.skip_pink_sheet,
        )
        frame, manifest = run_acquisition(config)
    except Exception as exc:
        logger.error("Macro market acquisition failed: %s", exc)
        return 1
    summary = {
        "rows": int(len(frame)),
        "sessions": manifest["sessions"],
        "freeze_cutoff": manifest["freeze_cutoff"],
        "output": str(args.output),
        "manifest": str(args.manifest),
        "sources": {k: {"status": v["status"], "rows": v["rows"], "as_of": v["as_of_date"]}
                    for k, v in manifest["sources"].items()},
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(f"rows={summary['rows']} sessions={summary['sessions']} cutoff={summary['freeze_cutoff']}")
        for name, info in summary["sources"].items():
            print(f"source_{name}={info['status']} rows={info['rows']} as_of={info['as_of']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
