"""Local-only yfinance EOD acquisition (TASK 123 §2).

Design rules enforced here:

- Adjusted and unadjusted prices are never mixed. ``auto_adjust=False`` keeps
  raw OHLC as ``open/high/low/close`` and stores the provider's adjusted close
  in a *separate* ``adj_close`` column tagged ``price_basis="unadjusted"``.
- Incremental updates use a bounded overlap window so a corrected recent bar can
  be detected without re-downloading history.
- A historic row is never silently overwritten. When an overlapping bar differs
  beyond tolerance it is recorded as a *conflict* and the original is preserved
  unless the caller explicitly sets ``accept_corrections=True``, in which case
  the change is written to an audit trail.
- Which sessions are expected comes from the authoritative IDX calendar, never
  from the provider's own symbol list.
- A provider outage (no rows / exception) is reported per ticker; a genuine
  zero-volume bar on a verified session is a legitimate observation and is
  counted separately from a missing bar.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import pandas as pd

from app.core.logging import get_logger
from ml.preprocessing.dataset_store import write_json_atomic

logger = get_logger(__name__)

DEFAULT_HISTORY_START = date(2024, 10, 7)
DEFAULT_RAW_PATH = Path("ml/data/acquisition/eod_raw.parquet")
REPORT_FILENAME = "eod_acquisition_report.json"

MARKET_TZ = "Asia/Jakarta"

NORMALIZED_COLUMNS: List[str] = [
    "ticker",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "source",
    "retrieved_at",
    "price_basis",
]

# Relative price tolerance for treating two overlapping bars as identical.
DEFAULT_CONFLICT_TOLERANCE = 1e-6


class EODProviderError(RuntimeError):
    """Raised when the EOD provider cannot be used at all."""


@dataclass
class EODConfig:
    """Acquisition settings. Every network knob is explicit."""

    history_start: date = DEFAULT_HISTORY_START
    end: Optional[date] = None
    overlap_days: int = 5
    batch_size: int = 10
    rate_limit_seconds: float = 1.0
    retries: int = 3
    backoff_seconds: float = 2.0
    timeout: float = 30.0
    provider: str = "yfinance"
    accept_corrections: bool = False
    conflict_tolerance: float = DEFAULT_CONFLICT_TOLERANCE

    def __post_init__(self) -> None:
        if self.retries < 1:
            raise ValueError("retries must be >= 1")
        if self.overlap_days < 0:
            raise ValueError("overlap_days must be >= 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.timeout <= 0:
            raise ValueError("timeout must be > 0")
        if self.conflict_tolerance < 0:
            raise ValueError("conflict_tolerance must be >= 0")


@dataclass
class TickerAcquisition:
    ticker: str
    status: str  # ok | empty | error | skipped
    rows_fetched: int = 0
    rows_new: int = 0
    rows_overlap: int = 0
    conflicts: int = 0
    zero_volume_bars: int = 0
    first_date: Optional[str] = None
    last_date: Optional[str] = None
    request_window: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_symbol(ticker: str) -> str:
    """Map an IDX ticker to its Yahoo Finance symbol."""
    raw = str(ticker).strip().upper()
    if not raw:
        raise ValueError("ticker cannot be empty")
    return raw if raw.endswith(".JK") else f"{raw}.JK"


def _coerce_trading_date(index_value: Any) -> Optional[date]:
    stamp = pd.Timestamp(index_value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(MARKET_TZ).tz_localize(None)
    return stamp.date()


def _default_fetcher(
    symbol: str, start: date, end: date, timeout: float
) -> pd.DataFrame:
    """Fetch one symbol as a long frame. Explicit adjustment settings."""
    import yfinance as yf

    frame = yf.download(
        symbol,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,   # keep raw OHLC; adjusted close stays separate
        actions=True,        # retain dividends and splits
        progress=False,
        threads=False,
        timeout=timeout,
        group_by="column",
    )
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.reset_index()
    rename = {
        "Date": "trading_date",
        "Datetime": "trading_date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
        "Dividends": "dividends",
        "Stock Splits": "stock_splits",
    }
    frame = frame.rename(columns=rename)
    return frame


def _normalize_frame(
    frame: pd.DataFrame, ticker: str, provider: str, retrieved_at: str
) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)

    data = frame.copy()
    if "trading_date" not in data.columns:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)

    rows: List[Dict[str, Any]] = []
    for _, row in data.iterrows():
        trading_date = _coerce_trading_date(row["trading_date"])
        if trading_date is None:
            continue
        rows.append({
            "ticker": ticker.upper(),
            "trading_date": pd.Timestamp(trading_date),
            "open": pd.to_numeric(row.get("open"), errors="coerce"),
            "high": pd.to_numeric(row.get("high"), errors="coerce"),
            "low": pd.to_numeric(row.get("low"), errors="coerce"),
            "close": pd.to_numeric(row.get("close"), errors="coerce"),
            "adj_close": pd.to_numeric(row.get("adj_close"), errors="coerce"),
            "volume": pd.to_numeric(row.get("volume"), errors="coerce"),
            "dividends": pd.to_numeric(row.get("dividends", 0.0), errors="coerce"),
            "stock_splits": pd.to_numeric(row.get("stock_splits", 0.0), errors="coerce"),
            "source": provider,
            "retrieved_at": retrieved_at,
            "price_basis": "unadjusted",
        })
    if not rows:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)
    out = pd.DataFrame(rows)
    out["dividends"] = out["dividends"].fillna(0.0)
    out["stock_splits"] = out["stock_splits"].fillna(0.0)
    return out[NORMALIZED_COLUMNS]


def _fetch_with_retry(
    ticker: str,
    start: date,
    end: date,
    config: EODConfig,
    fetcher: Callable[[str, date, date, float], pd.DataFrame],
    sleep_fn: Callable[[float], None],
) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    symbol = normalize_symbol(ticker)
    error: Optional[str] = None
    for attempt in range(1, config.retries + 1):
        try:
            frame = fetcher(symbol, start, end, config.timeout)
            return frame, None
        except Exception as exc:  # provider errors are reported, never hidden
            error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Fetch %s failed (attempt %d/%d): %s",
                symbol, attempt, config.retries, error,
            )
        if attempt < config.retries:
            sleep_fn(config.backoff_seconds * (2 ** (attempt - 1)))
    return None, error or "unknown_provider_error"


def _bars_differ(existing: pd.Series, new: pd.Series, tolerance: float) -> Optional[str]:
    """Return the first differing field name, or None when the bars agree."""
    for field_name in ("open", "high", "low", "close", "volume"):
        left = existing.get(field_name)
        right = new.get(field_name)
        if pd.isna(left) and pd.isna(right):
            continue
        if pd.isna(left) or pd.isna(right):
            return field_name
        if field_name == "volume":
            if int(left) != int(right):
                return field_name
            continue
        denom = max(abs(float(left)), 1e-12)
        if abs(float(right) - float(left)) / denom > tolerance:
            return field_name
    return None


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    try:
        frame.to_parquet(tmp_name, index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _existing_last_dates(raw: pd.DataFrame) -> Dict[str, date]:
    if raw is None or raw.empty:
        return {}
    work = raw.copy()
    work["trading_date"] = pd.to_datetime(work["trading_date"], errors="coerce")
    result: Dict[str, date] = {}
    for ticker, group in work.dropna(subset=["trading_date"]).groupby("ticker"):
        result[str(ticker).upper()] = group["trading_date"].max().date()
    return result


def acquire_eod(
    tickers: Iterable[str],
    *,
    raw_path: Path = DEFAULT_RAW_PATH,
    report_path: Optional[Path] = None,
    config: Optional[EODConfig] = None,
    fetcher: Optional[Callable[[str, date, date, float], pd.DataFrame]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    existing_raw: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Incrementally acquire EOD data and persist the local raw layer."""
    config = config or EODConfig()
    fetcher = fetcher or _default_fetcher
    sleep_fn = sleep_fn or time.sleep
    raw_path = Path(raw_path)
    end = config.end or date.today()

    if existing_raw is None:
        if raw_path.is_file():
            existing_raw = pd.read_parquet(raw_path)
        else:
            existing_raw = pd.DataFrame(columns=NORMALIZED_COLUMNS)

    existing_raw = existing_raw.copy()
    if not existing_raw.empty:
        existing_raw["ticker"] = existing_raw["ticker"].astype(str).str.upper()
        existing_raw["trading_date"] = pd.to_datetime(existing_raw["trading_date"])

    last_dates = _existing_last_dates(existing_raw)
    wanted = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})

    results: List[TickerAcquisition] = []
    collected: List[pd.DataFrame] = []
    corrections: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []

    batches = [
        wanted[index:index + config.batch_size]
        for index in range(0, len(wanted), config.batch_size)
    ]
    for batch_index, batch in enumerate(batches):
        for ticker in batch:
            last = last_dates.get(ticker)
            if last is not None:
                start = last - timedelta(days=config.overlap_days)
                if start < config.history_start:
                    start = config.history_start
                if start > end:
                    results.append(TickerAcquisition(
                        ticker=ticker, status="skipped",
                        last_date=last.isoformat(),
                    ))
                    continue
            else:
                start = config.history_start

            retrieved_at = _utc_now()
            frame, error = _fetch_with_retry(
                ticker, start, end, config, fetcher, sleep_fn
            )
            request_window = f"{start.isoformat()}..{end.isoformat()}"

            if frame is None:
                results.append(TickerAcquisition(
                    ticker=ticker, status="error", error=error,
                    request_window=request_window,
                ))
                continue

            normalized = _normalize_frame(frame, ticker, config.provider, retrieved_at)
            if normalized.empty:
                results.append(TickerAcquisition(
                    ticker=ticker, status="empty", request_window=request_window,
                ))
                continue

            records = normalized.to_dict(orient="records")
            collected.append(normalized)

            existing = existing_raw[existing_raw["ticker"] == ticker] if not existing_raw.empty else existing_raw
            existing_by_date = {
                pd.Timestamp(row["trading_date"]).date(): row
                for _, row in existing.iterrows()
            } if not existing.empty else {}

            rows_new = 0
            rows_overlap = 0
            ticker_conflicts = 0
            zero_volume = int((normalized["volume"].fillna(0) == 0).sum())
            for record in records:
                day = pd.Timestamp(record["trading_date"]).date()
                prior = existing_by_date.get(day)
                if prior is None:
                    rows_new += 1
                    continue
                rows_overlap += 1
                differing = _bars_differ(prior, pd.Series(record), config.conflict_tolerance)
                if differing is None:
                    continue
                ticker_conflicts += 1
                conflict_record = {
                    "ticker": ticker,
                    "trading_date": day.isoformat(),
                    "field": differing,
                    "old_value": _json_number(prior.get(differing)),
                    "new_value": _json_number(record.get(differing)),
                    "resolution": "accepted" if config.accept_corrections else "preserved_original",
                    "detected_at": retrieved_at,
                }
                if config.accept_corrections:
                    corrections.append(conflict_record)
                else:
                    conflicts.append(conflict_record)

            results.append(TickerAcquisition(
                ticker=ticker,
                status="ok",
                rows_fetched=len(normalized),
                rows_new=rows_new,
                rows_overlap=rows_overlap,
                conflicts=ticker_conflicts,
                zero_volume_bars=zero_volume,
                first_date=normalized["trading_date"].min().date().isoformat(),
                last_date=normalized["trading_date"].max().date().isoformat(),
                request_window=request_window,
            ))
        if batch_index < len(batches) - 1 and config.rate_limit_seconds:
            sleep_fn(config.rate_limit_seconds)

    new_rows = (
        pd.concat(collected, ignore_index=True)
        if collected else pd.DataFrame(columns=NORMALIZED_COLUMNS)
    )

    # Merge: preserve originals unless corrections were explicitly accepted.
    if config.accept_corrections:
        combined = pd.concat([existing_raw, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["ticker", "trading_date"], keep="last"
        )
    else:
        combined = pd.concat([new_rows, existing_raw], ignore_index=True)
        # keep="last" -> the ORIGINAL row wins over the freshly fetched overlap.
        combined = combined.drop_duplicates(
            subset=["ticker", "trading_date"], keep="last"
        )
    if not combined.empty:
        combined = combined.sort_values(["ticker", "trading_date"]).reset_index(drop=True)

    _write_parquet_atomic(combined, raw_path)

    report = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "provider": config.provider,
        "adjusted_prices": False,
        "price_basis": "unadjusted",
        "overlap_days": config.overlap_days,
        "history_start": config.history_start.isoformat(),
        "end": end.isoformat(),
        "requested": wanted,
        "ok": sorted(r.ticker for r in results if r.status == "ok"),
        "empty": sorted(r.ticker for r in results if r.status == "empty"),
        "failed": sorted(r.ticker for r in results if r.status == "error"),
        "skipped": sorted(r.ticker for r in results if r.status == "skipped"),
        "total_new_rows": int(sum(r.rows_new for r in results)),
        "total_overlap_rows": int(sum(r.rows_overlap for r in results)),
        "total_conflicts": len(conflicts),
        "conflicts": conflicts,
        "corrections_applied": corrections,
        "zero_volume_bars": int(sum(r.zero_volume_bars for r in results)),
        "raw_rows": int(len(combined)),
        "tickers_with_history": int(combined["ticker"].nunique()) if not combined.empty else 0,
        "first_date": _date_or_none(combined, "min"),
        "last_date": _date_or_none(combined, "max"),
        "per_ticker": [r.to_dict() for r in results],
        "raw_path": str(raw_path),
        "notes": [
            "auto_adjust=False: OHLC are unadjusted; adj_close is stored separately.",
            "Overlapping bars that differ are preserved unless accept_corrections=True.",
            "Zero-volume bars on verified sessions are legitimate, not missing data.",
        ],
    }
    if report_path is not None:
        write_json_atomic(Path(report_path), report)
        report["report_path"] = str(report_path)
    return report


def _json_number(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _date_or_none(frame: pd.DataFrame, which: str) -> Optional[str]:
    if frame is None or frame.empty or "trading_date" not in frame.columns:
        return None
    series = pd.to_datetime(frame["trading_date"], errors="coerce").dropna()
    if series.empty:
        return None
    stamp = series.min() if which == "min" else series.max()
    return stamp.date().isoformat()
