"""Local-only yfinance fundamental-statement acquisition (Phase 1).

Hard guarantees enforced by this module:

- Point-in-time reporting lag: ``effective_date = period_end_date + 90 days``
  for annual statements and ``+ 45 days`` for quarterly statements. A statement
  is never visible before its public filing proxy date.
- Zero synthetic data: missing accounting line items are stored as ``NaN`` in
  Parquet and counted as ``UNAVAILABLE`` in the manifest. Nothing is zero-filled.
- Banking / financials exclusion metadata: official ``sector`` metadata from
  ``ml/data/universe/idx_universe_instruments.json`` is attached and
  ``is_financial_sector`` is derived from ``Keuangan`` / ``Financials`` sectors.
- Resumable per-ticker checkpoints + retry/backoff+jitter + circuit breaker.
- No network provider secret is read or logged. Nothing writes to Supabase.

Output artifacts:
    ml/data/fundamentals/raw_statements.parquet
    ml/data/fundamentals/manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from app.core.logging import get_logger, setup_logging
from ml.preprocessing.dataset_store import resolve_active_dataset_dir, write_json_atomic

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "ml" / "data" / "fundamentals"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "raw_statements.parquet"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "manifest.json"
DEFAULT_CHECKPOINT_DIR = DEFAULT_DATA_DIR / "checkpoints"
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "ml" / "data"
DEFAULT_UNIVERSE_PATH = _PROJECT_ROOT / "ml" / "data" / "universe" / "idx_universe_instruments.json"

ANNUAL_LAG_DAYS = 90
QUARTERLY_LAG_DAYS = 45
UNAVAILABLE = "UNAVAILABLE"

# Anchor tickers always included first in sample runs (smoke-test contract).
ANCHOR_TICKERS: Tuple[str, ...] = ("BBCA", "BBRI", "TLKM", "ASII", "ADRO")

# Sector labels treated as banking/financials. IDX official metadata is in
# Indonesian ("Keuangan"); English aliases are accepted for external fixtures.
FINANCIAL_SECTORS = {"keuangan", "financials", "financial", "bank", "banks"}

# Canonical numeric accounting fields stored per reporting period.
NUMERIC_FIELDS: List[str] = [
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "pretax_income",
    "tax_provision",
    "interest_expense",
    "cfo",
    "capex",
    "total_assets",
    "total_liabilities",
    "total_equity",
    "total_debt",
    "current_assets",
    "current_liabilities",
    "cash_and_equivalents",
    "shares_outstanding",
]

# Ordered alias lists: first available yfinance row with non-null data wins.
INCOME_ALIASES: Dict[str, List[str]] = {
    "revenue": ["Operating Revenue", "Total Revenue", "Revenue"],
    "gross_profit": ["Gross Profit"],
    "operating_income": ["Operating Income", "Total Operating Income As Reported", "EBIT"],
    "net_income": [
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest",
    ],
    "pretax_income": ["Pretax Income"],
    "tax_provision": ["Tax Provision"],
    "interest_expense": ["Interest Expense", "Interest Expense Non Operating"],
}

BALANCE_ALIASES: Dict[str, List[str]] = {
    "total_assets": ["Total Assets"],
    "total_liabilities": ["Total Liabilities Net Minority Interest"],
    "total_equity": ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    "total_debt": ["Total Debt"],
    "current_assets": ["Current Assets"],
    "current_liabilities": ["Current Liabilities"],
    "cash_and_equivalents": [
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Cash",
    ],
    "shares_outstanding": ["Ordinary Shares Number", "Share Issued"],
}

CASHFLOW_ALIASES: Dict[str, List[str]] = {
    "cfo": [
        "Operating Cash Flow",
        "Cash Flow From Continuing Operating Activities",
        "Cash Flowsfromusedin Operating Activities Direct",
    ],
    "capex": ["Capital Expenditure", "Purchase Of PPE", "Purchase Of Property Plant Equipment"],
}

RAW_COLUMNS: List[str] = [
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
    "share_count_source",
    "source",
    "fetched_at",
]


class AcquisitionError(RuntimeError):
    """Raised when acquisition cannot proceed safely."""


class CircuitOpenError(AcquisitionError):
    """Raised when consecutive provider failures trip the circuit breaker."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_ticker(ticker: str) -> str:
    raw = str(ticker).strip().upper()
    if raw.endswith(".JK"):
        raw = raw[:-3]
    if not raw:
        raise ValueError("ticker cannot be empty")
    return raw


def yahoo_symbol(ticker: str) -> str:
    raw = normalize_ticker(ticker)
    return raw if raw.endswith(".JK") else f"{raw}.JK"


def is_financial_sector(sector: Optional[str]) -> bool:
    """Return True for official banking/financials sectors."""
    if sector is None or (isinstance(sector, float) and np.isnan(sector)):
        return False
    text = str(sector).strip().lower()
    if not text:
        return False
    return text in FINANCIAL_SECTORS or text.startswith("financial")


def reporting_lag_days(period_type: str) -> int:
    if period_type == "annual":
        return ANNUAL_LAG_DAYS
    if period_type == "quarterly":
        return QUARTERLY_LAG_DAYS
    raise ValueError(f"Unsupported period_type: {period_type!r}")


def compute_effective_date(period_end: date, period_type: str) -> date:
    """Point-in-time public filing proxy: +90d annual, +45d quarterly."""
    return period_end + timedelta(days=reporting_lag_days(period_type))


# ---------------------------------------------------------------------------
# Pydantic v2 boundary contracts
# ---------------------------------------------------------------------------


class StatementRecord(BaseModel):
    """One validated reporting-period record at the system boundary."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(min_length=1)
    period_type: str
    period_end_date: date
    effective_date: date
    fiscal_year: Optional[int] = None
    fiscal_quarter: Optional[int] = Field(default=None, ge=1, le=4)
    sector: Optional[str] = None
    subsector: Optional[str] = None
    is_financial_sector: bool
    revenue: Optional[float] = None
    gross_profit: Optional[float] = None
    operating_income: Optional[float] = None
    net_income: Optional[float] = None
    pretax_income: Optional[float] = None
    tax_provision: Optional[float] = None
    interest_expense: Optional[float] = None
    cfo: Optional[float] = None
    capex: Optional[float] = None
    total_assets: Optional[float] = None
    total_liabilities: Optional[float] = None
    total_equity: Optional[float] = None
    total_debt: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    cash_and_equivalents: Optional[float] = None
    shares_outstanding: Optional[float] = None
    share_count_source: Optional[str] = None
    source: str = Field(min_length=1)
    fetched_at: str

    @field_validator("ticker")
    @classmethod
    def _normalize(cls, value: str) -> str:
        return normalize_ticker(value)

    @field_validator("period_type")
    @classmethod
    def _period_type(cls, value: str) -> str:
        if value not in ("annual", "quarterly"):
            raise ValueError("period_type must be 'annual' or 'quarterly'")
        return value

    @field_validator("effective_date")
    @classmethod
    def _lag_ok(cls, value: date, info: Any) -> date:
        data = info.data
        period_end = data.get("period_end_date")
        period_type = data.get("period_type")
        if period_end is not None and period_type is not None:
            expected = compute_effective_date(period_end, period_type)
            if value != expected:
                raise ValueError(
                    f"effective_date {value} must equal period_end_date {period_end} "
                    f"+ {reporting_lag_days(period_type)} days ({expected})"
                )
        return value

    @field_validator("fiscal_quarter")
    @classmethod
    def _quarter_matches(cls, value: Optional[int], info: Any) -> Optional[int]:
        period_type = info.data.get("period_type")
        period_end = info.data.get("period_end_date")
        if period_type == "quarterly" and period_end is not None:
            expected = (period_end.month - 1) // 3 + 1
            if value != expected:
                raise ValueError(f"fiscal_quarter {value} does not match period_end_date {period_end}")
        return value


class FieldAvailability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    available_count: int = Field(ge=0)
    unavailable_count: int = Field(ge=0)
    available_pct: float = Field(ge=0.0, le=100.0)


class ManifestModel(BaseModel):
    """Validated manifest contract written next to raw_statements.parquet."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    source: str = "yfinance"
    parquet_path: str
    tickers_requested: int = Field(ge=0)
    tickers_fetched: int = Field(ge=0)
    tickers_failed: int = Field(ge=0)
    tickers_resumed: int = Field(ge=0)
    rows: int = Field(ge=0)
    period_type_counts: Dict[str, int]
    annual_lag_days: int = ANNUAL_LAG_DAYS
    quarterly_lag_days: int = QUARTERLY_LAG_DAYS
    unavailable_token: str = UNAVAILABLE
    fields: List[str]
    field_availability: List[FieldAvailability]
    failed_tickers: List[str]
    skipped_resume_tickers: List[str]
    notes: List[str]


_RECORD_LIST_ADAPTER = TypeAdapter(List[StatementRecord])


class _RecordListValidator:
    """Small wrapper to keep pydantic adapter access explicit at boundaries."""

    @staticmethod
    def validate(records: Iterable[Dict[str, Any]]) -> List[StatementRecord]:
        return _RECORD_LIST_ADAPTER.validate_python(list(records))


# ---------------------------------------------------------------------------
# Universe / active dataset metadata (read-only)
# ---------------------------------------------------------------------------


def load_universe_metadata(path: Path = DEFAULT_UNIVERSE_PATH) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Universe metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    instruments = payload.get("instruments", payload if isinstance(payload, list) else [])
    meta: Dict[str, Dict[str, Any]] = {}
    for item in instruments:
        ticker = normalize_ticker(item["ticker"])
        meta[ticker] = {
            "sector": item.get("sector"),
            "subsector": item.get("subsector"),
            "company_name": item.get("company_name"),
            "listing_status": item.get("listing_status"),
        }
    return meta


def load_active_tickers(data_root: Path = DEFAULT_DATA_ROOT) -> List[str]:
    """Read-only: active generation's distinct tickers from prices_clean."""
    active_dir = resolve_active_dataset_dir(data_root)
    prices_path = active_dir / "prices_clean.parquet"
    if not prices_path.is_file():
        raise FileNotFoundError(f"Active prices_clean not found: {prices_path}")
    frame = pd.read_parquet(prices_path, columns=["ticker"])
    tickers = sorted({normalize_ticker(t) for t in frame["ticker"].dropna().tolist()})
    logger.info("Active dataset tickers loaded: %d from %s", len(tickers), prices_path)
    return tickers


def select_tickers(
    active_tickers: Sequence[str],
    universe_meta: Dict[str, Dict[str, Any]],
    sample: Optional[int] = None,
    explicit: Optional[Sequence[str]] = None,
) -> List[str]:
    active = {normalize_ticker(t) for t in active_tickers}
    eligible = sorted(t for t in active if t in universe_meta)
    missing = sorted(active - set(eligible))
    if missing:
        logger.warning("Active tickers without universe metadata: %d", len(missing))
    if explicit:
        chosen = [normalize_ticker(t) for t in explicit]
        invalid = [t for t in chosen if t not in active]
        if invalid:
            raise AcquisitionError(f"Requested tickers not in active universe: {invalid}")
        ordered = list(dict.fromkeys(chosen))
    else:
        anchors = [t for t in ANCHOR_TICKERS if t in active and t in universe_meta]
        rest = [t for t in eligible if t not in anchors]
        ordered = anchors + rest
    if sample is not None:
        if sample < 1:
            raise ValueError("sample must be >= 1")
        ordered = ordered[:sample]
    return ordered


# ---------------------------------------------------------------------------
# yfinance adapter (network I/O isolated here)
# ---------------------------------------------------------------------------


@dataclass
class RawStatements:
    income_stmt: pd.DataFrame
    quarterly_income_stmt: pd.DataFrame
    balance_sheet: pd.DataFrame
    quarterly_balance_sheet: pd.DataFrame
    cashflow: pd.DataFrame
    quarterly_cashflow: pd.DataFrame
    shares_full: Optional[pd.Series] = None


def _default_fetcher(symbol: str, timeout: float = 30.0) -> RawStatements:
    """Network adapter: fetch the six yfinance statement frames + shares."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    frames: Dict[str, pd.DataFrame] = {}
    for arm in (
        "income_stmt",
        "quarterly_income_stmt",
        "balance_sheet",
        "quarterly_balance_sheet",
        "cashflow",
        "quarterly_cashflow",
    ):
        try:
            value = getattr(ticker, arm)
        except Exception as exc:  # provider errors surface as empty + logged
            logger.warning("yfinance %s failed for %s: %s", arm, symbol, exc)
            value = pd.DataFrame()
        frames[arm] = value if isinstance(value, pd.DataFrame) else pd.DataFrame()

    shares_full: Optional[pd.Series] = None
    try:
        shares = ticker.get_shares_full()
        if isinstance(shares, pd.Series) and not shares.empty:
            shares_full = shares
    except Exception as exc:
        logger.warning("yfinance get_shares_full failed for %s: %s", symbol, exc)

    return RawStatements(shares_full=shares_full, **frames)


Fetcher = Callable[[str, float], RawStatements]


def _statement_columns(frame: pd.DataFrame) -> List[Tuple[pd.Timestamp, Any]]:
    if frame is None or frame.empty:
        return []
    result: List[Tuple[pd.Timestamp, Any]] = []
    seen: set[date] = set()
    for col in frame.columns:
        try:
            stamp = pd.Timestamp(col)
        except Exception:
            continue
        if pd.isna(stamp):
            continue
        day = stamp.date()
        if day in seen:
            continue
        seen.add(day)
        result.append((stamp, col))
    return result


def _extract_period_values(
    frame: pd.DataFrame,
    aliases: Dict[str, List[str]],
    col: Any,
) -> Dict[str, float]:
    if frame is None or frame.empty or col is None or col not in frame.columns:
        return {field: np.nan for field in aliases}
    out: Dict[str, float] = {}
    for field, field_aliases in aliases.items():
        value = np.nan
        index_lookup = {str(idx).strip(): idx for idx in frame.index} if frame is not None else {}
        for alias in field_aliases:
            if alias in index_lookup:
                raw = frame.loc[index_lookup[alias], col]
                if isinstance(raw, pd.Series):
                    raw = raw.iloc[0]
                if pd.notna(raw):
                    value = float(raw)
                    break
        out[field] = value
    return out


def _shares_series_asof(shares_full: Optional[pd.Series], period_end: date) -> Optional[float]:
    """Point-in-time share count: latest observed count on or before period_end."""
    if shares_full is None or shares_full.empty:
        return None
    series = shares_full.copy()
    try:
        index = pd.to_datetime(series.index, errors="coerce", utc=True)
        series.index = index.tz_convert("Asia/Jakarta").tz_localize(None).normalize()
    except Exception:
        return None
    raw_series = pd.to_numeric(series, errors="coerce")
    rows_before = int(raw_series.size)
    numeric_series = raw_series.dropna()
    rows_after = int(numeric_series.size)
    logger.info(
        "event=shares_series_numeric_filter period_end=%s rows_before=%d "
        "rows_after=%d non_numeric_dropped=%d",
        period_end,
        rows_before,
        rows_after,
        rows_before - rows_after,
    )
    series = numeric_series
    if series.empty:
        return None
    series = series.sort_index()
    cutoff = pd.Timestamp(period_end)
    candidates = series[series.index <= cutoff]
    if candidates.empty:
        return None
    return float(candidates.iloc[-1])


def records_from_raw(
    ticker: str,
    raw: RawStatements,
    universe_meta: Dict[str, Dict[str, Any]],
    fetched_at: str,
) -> List[Dict[str, Any]]:
    """Convert yfinance wide frames into validated period records."""
    meta = universe_meta.get(ticker, {})
    sector = meta.get("sector")
    subsector = meta.get("subsector")
    financial = is_financial_sector(sector)
    source = "yfinance"
    records: List[Dict[str, Any]] = []

    statement_pairs = [
        ("annual", raw.income_stmt, raw.balance_sheet, raw.cashflow),
        ("quarterly", raw.quarterly_income_stmt, raw.quarterly_balance_sheet, raw.quarterly_cashflow),
    ]
    for period_type, income, balance, cashflow in statement_pairs:
        period_days: Dict[date, Any] = {}
        for frame in (income, balance, cashflow):
            for stamp, col in _statement_columns(frame):
                period_days.setdefault(stamp.date(), col)
        for period_end, income_col in period_days.items():
            # Locate matching column in each frame by normalized date
            def _col_for(frame: pd.DataFrame, fallback: Any) -> Any:
                for stamp, col in _statement_columns(frame):
                    if stamp.date() == period_end:
                        return col
                return fallback if (frame is not None and not frame.empty and fallback in frame.columns) else None

            inc_col = _col_for(income, income_col)
            bs_col = _col_for(balance, income_col)
            cf_col = _col_for(cashflow, income_col)
            values: Dict[str, float] = {}
            values.update(_extract_period_values(income, INCOME_ALIASES, inc_col))
            values.update(_extract_period_values(balance, BALANCE_ALIASES, bs_col))
            values.update(_extract_period_values(cashflow, CASHFLOW_ALIASES, cf_col))

            share_source: Optional[str] = None
            shares = values.get("shares_outstanding", np.nan)
            if pd.notna(shares):
                share_source = "balance_sheet"
            else:
                fallback_shares = _shares_series_asof(raw.shares_full, period_end)
                if fallback_shares is not None:
                    values["shares_outstanding"] = fallback_shares
                    share_source = "shares_full_asof"

            effective = compute_effective_date(period_end, period_type)
            quarter = (period_end.month - 1) // 3 + 1 if period_type == "quarterly" else None
            record: Dict[str, Any] = {
                "ticker": normalize_ticker(ticker),
                "period_type": period_type,
                "period_end_date": period_end,
                "effective_date": effective,
                "fiscal_year": period_end.year,
                "fiscal_quarter": quarter,
                "sector": sector,
                "subsector": subsector,
                "is_financial_sector": financial,
                **{field: values.get(field, np.nan) for field in NUMERIC_FIELDS},
                "share_count_source": share_source,
                "source": source,
                "fetched_at": fetched_at,
            }
            records.append(record)
    return records


def records_to_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=RAW_COLUMNS)
    frame = pd.DataFrame(records)
    for col in RAW_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan
    frame = frame[RAW_COLUMNS]
    for col in NUMERIC_FIELDS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    frame["is_financial_sector"] = frame["is_financial_sector"].fillna(False).astype(bool)
    frame["period_end_date"] = pd.to_datetime(frame["period_end_date"]).dt.normalize().astype("datetime64[ns]")
    frame["effective_date"] = pd.to_datetime(frame["effective_date"]).dt.normalize().astype("datetime64[ns]")
    frame = frame.sort_values(
        ["ticker", "period_end_date", "period_type"], kind="mergesort"
    ).reset_index(drop=True)
    return frame


# ---------------------------------------------------------------------------
# Checkpoint / atomic artifact I/O
# ---------------------------------------------------------------------------


def _write_checkpoint(checkpoint_dir: Path, ticker: str, payload: Dict[str, Any]) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"{normalize_ticker(ticker)}.json"
    write_json_atomic(path, payload)


def _read_checkpoint(checkpoint_dir: Path, ticker: str) -> Optional[Dict[str, Any]]:
    path = checkpoint_dir / f"{normalize_ticker(ticker)}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Ignoring corrupt checkpoint %s: %s", path, exc)
        return None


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


# ---------------------------------------------------------------------------
# Retry / backoff / circuit breaker
# ---------------------------------------------------------------------------


@dataclass
class AcquisitionConfig:
    rate_limit_seconds: float = 0.35
    retries: int = 3
    backoff_base_seconds: float = 1.0
    backoff_cap_seconds: float = 8.0
    timeout: float = 30.0
    breaker_threshold: int = 5
    sample: Optional[int] = None
    resume: bool = False
    json_output: bool = False

    def __post_init__(self) -> None:
        if self.rate_limit_seconds < 0:
            raise ValueError("rate_limit_seconds must be >= 0")
        if self.retries < 1:
            raise ValueError("retries must be >= 1")
        if self.timeout <= 0:
            raise ValueError("timeout must be > 0")
        if self.breaker_threshold < 1:
            raise ValueError("breaker_threshold must be >= 1")


def _fetch_with_retry(
    fetcher: Fetcher,
    symbol: str,
    config: AcquisitionConfig,
    ticker: str,
) -> Tuple[RawStatements, int, int]:
    """Fetch with exponential backoff+jitter. Returns (raw, retry_count, latency_ms)."""
    start = time.perf_counter()
    last_error: Optional[Exception] = None
    retries_used = 0
    for attempt in range(config.retries):
        try:
            raw = fetcher(symbol, config.timeout)
            latency_ms = int((time.perf_counter() - start) * 1000)
            return raw, retries_used, latency_ms
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= config.retries:
                break
            retries_used += 1
            delay = min(config.backoff_cap_seconds, config.backoff_base_seconds * (2 ** attempt))
            jitter = random.uniform(0.5, 1.5)
            logger.warning(
                "event=provider_retry ticker=%s attempt=%d error_type=%s retry_delay_s=%.2f",
                ticker, attempt + 1, type(exc).__name__, delay * jitter,
            )
            time.sleep(delay * jitter)
    latency_ms = int((time.perf_counter() - start) * 1000)
    assert last_error is not None
    raise AcquisitionError(f"provider failed for {ticker} after {config.retries} attempts: {last_error}") from last_error


# ---------------------------------------------------------------------------
# Main acquisition orchestration
# ---------------------------------------------------------------------------


@dataclass
class AcquisitionResult:
    frame: pd.DataFrame
    manifest: Dict[str, Any]


def _build_field_availability(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    rows = int(len(frame))
    for field in NUMERIC_FIELDS:
        available = int(frame[field].notna().sum()) if rows else 0
        unavailable = rows - available
        pct = round(available / rows * 100.0, 4) if rows else 0.0
        out.append({
            "field": field,
            "available_count": available,
            "unavailable_count": unavailable,
            "available_pct": pct,
        })
    return out


def acquire_fundamentals(
    tickers: Sequence[str],
    universe_meta: Dict[str, Dict[str, Any]],
    config: AcquisitionConfig,
    output_path: Path = DEFAULT_OUTPUT,
    manifest_path: Path = DEFAULT_MANIFEST,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    fetcher: Optional[Fetcher] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> AcquisitionResult:
    fetcher = fetcher or _default_fetcher
    records: List[Dict[str, Any]] = []
    failed_tickers: List[str] = []
    resumed_tickers: List[str] = []
    fetched_tickers: List[str] = []
    consecutive_failures = 0
    circuit_open = False

    requested = [normalize_ticker(t) for t in tickers]
    for idx, ticker in enumerate(requested):
        if config.resume:
            checkpoint = _read_checkpoint(checkpoint_dir, ticker)
            if checkpoint and checkpoint.get("status") in ("ok", "empty"):
                for rec in checkpoint.get("records", []):
                    records.append(_restore_record_dates(rec))
                resumed_tickers.append(ticker)
                logger.info(
                    "event=resume_skip ticker=%s records=%d",
                    ticker, len(checkpoint.get("records", [])),
                )
                continue

        if circuit_open:
            failed_tickers.append(ticker)
            continue

        ticker_start = time.perf_counter()
        try:
            raw, retry_count, latency_ms = _fetch_with_retry(
                fetcher, yahoo_symbol(ticker), config, ticker
            )
        except Exception as exc:
            failed_tickers.append(ticker)
            consecutive_failures += 1
            logger.warning(
                "event=provider_failed ticker=%s error_type=%s retry_count=%d error=%s",
                ticker, type(exc).__name__, config.retries - 1, str(exc)[:200],
            )
            _write_checkpoint(
                checkpoint_dir, ticker,
                {
                    "ticker": ticker,
                    "status": "error",
                    "fetched_at": utc_now_iso(),
                    "error": str(exc)[:300],
                    "records": [],
                },
            )
            if consecutive_failures >= config.breaker_threshold:
                circuit_open = True
                logger.error(
                    "event=circuit_open failed_tickers=%d threshold=%d",
                    consecutive_failures, config.breaker_threshold,
                )
            if idx + 1 < len(requested) and config.rate_limit_seconds > 0:
                sleep_fn(config.rate_limit_seconds)
            continue

        consecutive_failures = 0
        fetched_at = utc_now_iso()
        ticker_records = records_from_raw(ticker, raw, universe_meta, fetched_at)
        # Validate every record through the Pydantic v2 contract before writing.
        validated_models = _RecordListValidator.validate(_records_to_valid_payload(ticker_records))
        ticker_records = [model.model_dump() for model in validated_models]
        status = "ok" if ticker_records else "empty"
        records.extend(ticker_records)
        fetched_tickers.append(ticker)
        _write_checkpoint(
            checkpoint_dir, ticker,
            {
                "ticker": ticker,
                "status": status,
                "fetched_at": fetched_at,
                "error": None,
                "records": _records_to_json_payload(ticker_records),
            },
        )
        logger.info(
            "event=provider_ok ticker=%s period_rows=%d had_retry=%d latency_ms=%d",
            ticker, len(ticker_records), int(retry_count > 0),
            int((time.perf_counter() - ticker_start) * 1000),
        )
        if idx + 1 < len(requested) and config.rate_limit_seconds > 0:
            sleep_fn(config.rate_limit_seconds)

    frame = records_to_frame(records)
    # Final schema validation at boundary before persisting.
    validated = _RecordListValidator.validate(_records_to_valid_payload(frame.to_dict("records")))
    frame = records_to_frame([m.model_dump() for m in validated])
    # Deterministic order: (ticker, period_end_date) per OLAP storage rules.
    frame = frame.sort_values(["ticker", "period_end_date", "period_type"], kind="mergesort").reset_index(drop=True)
    _write_parquet_atomic(frame, output_path)

    field_avail = _build_field_availability(frame)
    period_counts = frame["period_type"].value_counts().to_dict() if len(frame) else {}
    manifest_payload: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now_iso(),
        "source": "yfinance",
        "parquet_path": str(output_path),
        "tickers_requested": len(requested),
        "tickers_fetched": len(fetched_tickers),
        "tickers_failed": len(failed_tickers),
        "tickers_resumed": len(resumed_tickers),
        "rows": int(len(frame)),
        "period_type_counts": {k: int(v) for k, v in period_counts.items()},
        "annual_lag_days": ANNUAL_LAG_DAYS,
        "quarterly_lag_days": QUARTERLY_LAG_DAYS,
        "unavailable_token": UNAVAILABLE,
        "fields": NUMERIC_FIELDS,
        "field_availability": field_avail,
        "failed_tickers": failed_tickers,
        "skipped_resume_tickers": resumed_tickers,
        "notes": [
            "effective_date = period_end_date + 90d (annual) / +45d (quarterly).",
            "Missing accounting fields remain NaN and are reported as UNAVAILABLE.",
            "cap_ex sign follows yfinance raw cashflow (negative = outflow); FCFF uses abs(CapEx).",
            "is_financial_sector derived from official universe sector Keuangan/Financials.",
        ],
    }
    validated_manifest = ManifestModel.model_validate(manifest_payload)
    manifest = validated_manifest.model_dump(mode="json")
    write_json_atomic(manifest_path, manifest)
    logger.info(
        "event=acquisition_complete rows=%d tickers_ok=%d failed=%d resumed=%d",
        len(frame), len(fetched_tickers), len(failed_tickers), len(resumed_tickers),
    )
    return AcquisitionResult(frame=frame, manifest=manifest)


def _records_to_valid_payload(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Coerce numpy/NaN values into Pydantic-friendly JSON payloads."""
    payload: List[Dict[str, Any]] = []
    for rec in records:
        item: Dict[str, Any] = {}
        for key, value in rec.items():
            if key not in RAW_COLUMNS:
                continue
            if isinstance(value, pd.Timestamp):
                value = value.date()
            if isinstance(value, float) and np.isnan(value):
                value = None
            if isinstance(value, (np.bool_,)):
                value = bool(value)
            if isinstance(value, (np.integer,)):
                value = int(value)
            if isinstance(value, (np.floating,)):
                value = None if np.isnan(value) else float(value)
            item[key] = value
        payload.append(item)
    return payload


def _records_to_json_payload(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in _records_to_valid_payload(records):
        cleaned: Dict[str, Any] = {}
        for key, value in item.items():
            if isinstance(value, (date, datetime)):
                cleaned[key] = value.isoformat()
            else:
                cleaned[key] = value
        out.append(cleaned)
    return out


def _restore_record_dates(record: Dict[str, Any]) -> Dict[str, Any]:
    restored = dict(record)
    for key in ("period_end_date", "effective_date"):
        if key in restored and isinstance(restored[key], str):
            restored[key] = date.fromisoformat(restored[key][:10])
    return restored


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Acquire local yfinance fundamental statements with point-in-time lags."
    )
    parser.add_argument("--sample", type=int, default=None, help="Fetch first N selected tickers")
    parser.add_argument("--tickers", nargs="*", default=None, help="Explicit ticker subset")
    parser.add_argument("--rate-limit", type=float, default=0.35, help="Seconds between provider calls")
    parser.add_argument("--resume", action="store_true", help="Reuse per-ticker checkpoints when present")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging()
    try:
        universe_meta = load_universe_metadata(args.universe)
        active = load_active_tickers(args.data_root)
        selected = select_tickers(active, universe_meta, sample=args.sample, explicit=args.tickers)
        config = AcquisitionConfig(
            rate_limit_seconds=args.rate_limit,
            retries=args.retries,
            timeout=args.timeout,
            sample=args.sample,
            resume=args.resume,
            json_output=args.json,
        )
        result = acquire_fundamentals(
            selected,
            universe_meta,
            config,
            output_path=args.output,
            manifest_path=args.manifest,
            checkpoint_dir=args.checkpoint_dir,
        )
    except Exception as exc:
        logger.error("Fundamental acquisition failed: %s", exc)
        return 1
    summary = {
        "tickers_requested": result.manifest["tickers_requested"],
        "tickers_fetched": result.manifest["tickers_fetched"],
        "tickers_failed": result.manifest["tickers_failed"],
        "rows": result.manifest["rows"],
        "output": str(args.output),
        "manifest": str(args.manifest),
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(f"tickers={summary['tickers_requested']} fetched={summary['tickers_fetched']} failed={summary['tickers_failed']}")
        print(f"rows={summary['rows']}")
        print(f"output={summary['output']}")
        print(f"manifest={summary['manifest']}")
    return 0 if result.manifest["tickers_failed"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
