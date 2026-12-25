"""Read-only HTTP API for the FinSentiMind MVP terminal."""

from __future__ import annotations

import re
from datetime import date
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas.agent_memo import AgentMemoRequest, AgentMemoResponse
from ml.agent.deepseek_memo import generate_memo
from ml.research.ml_pipeline import load_latest_research_report
from app.services.market_data import (
    DataUnavailableError,
    MarketDataRepository,
    TickerNotFoundError,
)
from app.services.research_suite import ResearchSuite


router = APIRouter(prefix="/api", tags=["market-data"])

_TICKER_RE = re.compile(r"^[A-Z0-9]{1,12}$")
_PORTFOLIO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def get_repository(request: Request) -> MarketDataRepository:
    return request.app.state.repository


def get_suite(request: Request) -> ResearchSuite:
    return request.app.state.research_suite


def _validated_ticker(repo: MarketDataRepository, ticker: str) -> str:
    symbol = ticker.strip().upper()
    if not _TICKER_RE.fullmatch(symbol) or not repo.has_ticker(symbol):
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' tidak ada di dataset lokal.")
    return symbol


@router.get("/health", summary="API liveness and dataset availability")
def api_health(request: Request) -> dict:
    repo = get_repository(request)
    try:
        meta = repo.meta()
        return {
            "status": "ok",
            "read_only": True,
            "dataset_available": True,
            "latest_trading_date": meta["latest_trading_date"],
            "universe_size": meta["universe_size"],
        }
    except DataUnavailableError as exc:
        return {
            "status": "degraded",
            "read_only": True,
            "dataset_available": False,
            "detail": str(exc),
        }


@router.get("/meta", summary="Dataset metadata and provenance")
def get_meta(request: Request) -> dict:
    return get_repository(request).meta()


@router.get("/market/overview", summary="Latest local-session market snapshot")
def market_overview(request: Request) -> dict:
    return get_repository(request).overview()


@router.get("/stocks", summary="Stock explorer rows from the latest session")
def list_stocks(
    request: Request,
    search: Optional[str] = Query(default=None, max_length=32),
    tickers: Optional[str] = Query(
        default=None,
        description="Comma-separated ticker filter, e.g. BBCA,BBRI",
    ),
    sort: str = Query(default="ticker"),
    order: str = Query(default="asc", pattern="^(?i)(asc|desc)$"),
    limit: Optional[int] = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict:
    parsed_tickers: Optional[List[str]] = None
    if tickers:
        parsed_tickers = [part for part in tickers.split(",") if part.strip()]
    return get_repository(request).list_stocks(
        search=search,
        tickers=parsed_tickers,
        sort=sort,
        order=order,
        limit=limit,
        offset=offset,
    )


@router.get("/stocks/series", summary="Compact multi-ticker price series")
def stock_series_batch(
    request: Request,
    tickers: Optional[str] = Query(
        default=None,
        description="Comma-separated ticker filter; all tickers when omitted",
    ),
    limit: int = Query(default=500, ge=1, le=2000),
) -> dict:
    parsed = (
        [part.strip().upper() for part in tickers.split(",") if part.strip()]
        if tickers
        else None
    )
    return get_repository(request).stock_series_batch(parsed, limit=limit)


@router.get("/stocks/{ticker}", summary="Single stock snapshot and data quality")
def stock_detail(ticker: str, request: Request) -> dict:
    repo = get_repository(request)
    symbol = _validated_ticker(repo, ticker)
    try:
        return repo.stock_detail(symbol)
    except TickerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' tidak ditemukan.") from exc


@router.get("/stocks/{ticker}/ohlcv", summary="Historical OHLCV series")
def stock_ohlcv(
    ticker: str,
    request: Request,
    start: Optional[date] = Query(default=None, description="Inclusive start date (YYYY-MM-DD)"),
    end: Optional[date] = Query(default=None, description="Inclusive end date (YYYY-MM-DD)"),
    limit: int = Query(default=500, ge=1, le=2000),
) -> dict:
    repo = get_repository(request)
    symbol = _validated_ticker(repo, ticker)
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="start tidak boleh setelah end.")
    try:
        return repo.ohlcv(symbol, start=start, end=end, limit=limit)
    except TickerNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' tidak ditemukan.") from exc


@router.get("/data/health", summary="Dataset health report from the TASK 106 validator")
def data_health(
    request: Request,
    freshness_days: int = Query(default=7, ge=0, le=365),
) -> dict:
    repo = get_repository(request)
    try:
        return repo.data_health(freshness_threshold_days=freshness_days)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get(
    "/data/readiness",
    summary="Dataset availability and coverage status (TASK 122)",
)
def data_readiness(
    request: Request,
    freshness_days: int = Query(default=7, ge=0, le=365),
) -> dict:
    """Per-dataset status: VERIFIED, PARTIAL, PROXY, UNAVAILABLE or STALE."""
    repo = get_repository(request)
    try:
        return repo.data_readiness(freshness_threshold_days=freshness_days)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/instruments", summary="Auditable instrument master data")
def list_instruments(request: Request) -> dict:
    master = get_repository(request).instrument_master
    return {
        "count": len(master.instruments),
        "metadata_version": master.metadata_version,
        "effective_from": master.effective_from,
        "updated_at": master.updated_at,
        "sources": master.sources,
        "revisions": master.revisions,
        "instruments": [instrument.to_dict() for instrument in master.instruments],
    }


@router.get("/instruments/{ticker}", summary="Instrument metadata for one ticker")
def instrument_detail(ticker: str, request: Request) -> dict:
    master = get_repository(request).instrument_master
    symbol = ticker.strip().upper()
    instrument = master.get(symbol)
    if instrument is None:
        raise HTTPException(
            status_code=404,
            detail=f"Instrument metadata for '{ticker}' tidak tersedia.",
        )
    return instrument.to_dict()


@router.get("/market/intelligence", summary="Derived market context and regime")
def market_intelligence(request: Request) -> dict:
    return get_repository(request).market_intelligence()


@router.get("/research/latest", summary="Latest research-only model report")
def research_latest() -> dict:
    return load_latest_research_report()


@router.post(
    "/research/memo",
    response_model=AgentMemoResponse,
    summary="Grounded research memo from local evidence",
)
def research_memo(payload: AgentMemoRequest) -> AgentMemoResponse:
    return generate_memo(payload)


@router.get("/capabilities", summary="Integrated research-suite availability")
def capabilities(request: Request) -> dict:
    return get_suite(request).capabilities()


@router.get("/fundamentals/{ticker}", summary="Fundamental metrics and optional DCF")
def fundamentals(
    ticker: str,
    request: Request,
    wacc: Optional[float] = Query(default=None, gt=0, le=1),
    growth_rate: Optional[float] = Query(default=None, ge=-0.99, le=1),
    terminal_growth: Optional[float] = Query(default=None, ge=-0.99, le=1),
    fcff_base: Optional[float] = Query(default=None),
    forecast_years: int = Query(default=5, ge=1, le=30),
    tax_rate: Optional[float] = Query(default=None, ge=0, le=1),
    maintenance_capex: Optional[float] = Query(default=None),
    working_capital_change: Optional[float] = Query(default=None),
) -> dict:
    dcf = None
    if all(value is not None for value in (wacc, growth_rate, terminal_growth, fcff_base)):
        dcf = {
            "wacc": wacc,
            "growth_rate": growth_rate,
            "terminal_growth": terminal_growth,
            "fcff_base": fcff_base,
            "forecast_years": forecast_years,
            "tax_rate": tax_rate,
            "maintenance_capex": maintenance_capex,
            "working_capital_change": working_capital_change,
        }
    symbol = ticker.strip().upper()
    if not _TICKER_RE.fullmatch(symbol):
        raise HTTPException(status_code=422, detail="Ticker tidak valid.")
    return get_suite(request).fundamental_analysis(symbol, dcf=dcf)


@router.get("/capital-flow/market", summary="Market-wide capital-flow context")
def capital_flow_market(request: Request) -> dict:
    return get_suite(request).capital_flow_market()


@router.get("/capital-flow/{ticker}", summary="Stock-level capital-flow context")
def capital_flow_stock(ticker: str, request: Request) -> dict:
    symbol = ticker.strip().upper()
    if not _TICKER_RE.fullmatch(symbol):
        raise HTTPException(status_code=422, detail="Ticker tidak valid.")
    return get_suite(request).capital_flow_stock(symbol)


@router.get("/portfolio", summary="Installed personal/model portfolios")
def portfolio_list(request: Request) -> dict:
    suite = get_suite(request)
    return {"status": "OK", "items": suite.portfolio_list()}


@router.get("/portfolio/{portfolio_id}", summary="Portfolio holdings and performance")
def portfolio_detail(portfolio_id: str, request: Request) -> dict:
    value = portfolio_id.strip()
    if not _PORTFOLIO_RE.fullmatch(value):
        raise HTTPException(status_code=422, detail="Portfolio ID tidak valid.")
    return get_suite(request).portfolio_report(value)


@router.get("/risk/lab", summary="Optimization, risk, and simulation lab")
def risk_lab(
    request: Request,
    tickers: Optional[str] = Query(default=None, max_length=512),
) -> dict:
    parsed = [part.strip().upper() for part in tickers.split(",") if part.strip()] if tickers else None
    if parsed and any(not _TICKER_RE.fullmatch(symbol) for symbol in parsed):
        raise HTTPException(status_code=422, detail="Ticker risk lab tidak valid.")
    return get_suite(request).risk_lab(parsed)


@router.get("/macro", summary="Macro and cross-asset context")
def macro_context(request: Request) -> dict:
    return get_suite(request).macro_summary()


@router.get("/research/notes/{ticker}", summary="Owner research notes by ticker")
def research_notes(ticker: str, request: Request) -> dict:
    symbol = ticker.strip().upper()
    if not _TICKER_RE.fullmatch(symbol):
        raise HTTPException(status_code=422, detail="Ticker tidak valid.")
    return get_suite(request).research_notes(symbol)
