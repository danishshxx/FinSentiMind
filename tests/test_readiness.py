"""Readiness foundation tests (TASK 122). No network, no writes to ml/data."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ml.readiness.catalog import (
    CATEGORIES,
    SOURCE_CATALOG,
    build_source_matrix,
    render_markdown as render_source_markdown,
)
from ml.readiness.eod_diagnostics import (
    build_provider_reliability_report,
    detect_corporate_actions,
    detect_duplicates,
    detect_missing_sessions,
    detect_volume_anomalies,
    validate_ohlcv,
)
from ml.readiness.fields import (
    REQUIRED_FUNDAMENTAL_ITEMS,
    build_capital_flow_readiness,
    build_fundamental_readiness,
    build_macro_readiness,
)
from ml.readiness.news_coverage import (
    build_news_sentiment_coverage,
    daily_sentiment_coverage,
    mapping_success,
    publication_lag_days,
)
from ml.readiness.report import build_readiness_report, render_markdown
from ml.readiness.status import (
    ALL_STATUSES,
    PARTIAL,
    PROXY,
    STALE,
    UNAVAILABLE,
    VERIFIED,
    summarize_statuses,
)
from ml.readiness.universe_reference import (
    measure_universe_coverage,
    parse_reference_html,
    reference_tickers,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sessions(start: date, count: int) -> list[date]:
    days: list[date] = []
    cursor = start
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _base_frame(tickers=("AAAA", "BBBB"), days=10, start=date(2026, 6, 1)):
    sessions = _sessions(start, days)
    rows = []
    for ticker in tickers:
        for index, day in enumerate(sessions):
            rows.append({
                "ticker": ticker,
                "trading_date": pd.Timestamp(day),
                "open": 100.0 + index,
                "high": 101.0 + index,
                "low": 99.0 + index,
                "close": 100.5 + index,
                "volume": 1000 + index,
                "return_1d": None if index == 0 else 0.001,
                "news_count": 1 if (ticker == "AAAA" and index == 0) else 0,
            })
    return pd.DataFrame(rows), sessions


def _reference_html() -> str:
    return """
    <html><body>
    <table class="wikitable">
      <tr><th>No</th><th>Kode</th><th>Nama perusahaan</th>
          <th>Tanggal pencatatan</th><th>Jumlah Saham</th>
          <th>Papan pencatatan</th><th>Sektor</th></tr>
      <tr><td>1</td><td>BEI : AAAA</td><td>Alpha Tbk.</td>
          <td>9 Desember 1997 ( 1997-12-09 )</td><td>1.924.688.333</td>
          <td>Utama</td><td>Financials</td></tr>
      <tr><td>2</td><td>BEI : CCCC</td><td>Gamma Tbk.</td>
          <td>3 April 2002 ( 2002-04-03 )</td><td>3.935.892.857</td>
          <td>Pemantauan Khusus</td><td>Consumer Cyclicals</td></tr>
      <tr><td>3</td><td>BEI : DDDD</td><td>Delta Tbk.</td>
          <td>6 Juli 1989 ( 1989-07-06 )</td><td>620.806.680</td>
          <td>Utama</td><td>Energy</td></tr>
    </table></body></html>
    """


# ---------------------------------------------------------------------------
# Status vocabulary
# ---------------------------------------------------------------------------

def test_status_vocabulary_is_fixed_and_complete():
    assert ALL_STATUSES == [VERIFIED, PARTIAL, PROXY, UNAVAILABLE, STALE]
    counts = summarize_statuses([VERIFIED, VERIFIED, UNAVAILABLE])
    assert set(counts) == set(ALL_STATUSES)
    assert counts[VERIFIED] == 2
    assert counts[PROXY] == 0


# ---------------------------------------------------------------------------
# Source catalog
# ---------------------------------------------------------------------------

def test_source_catalog_covers_every_required_category():
    covered = {record.category for record in SOURCE_CATALOG}
    expected = {item["id"] for item in CATEGORIES}
    assert expected.issubset(covered)


def test_every_source_records_required_metadata():
    for record in SOURCE_CATALOG:
        assert record.provider
        assert record.fields
        assert record.historical_coverage
        assert record.update_frequency
        assert record.cost
        assert record.licensing
        assert record.reliability_limitations
        assert record.retrieval_timestamp
        assert record.fallback
        assert record.verification_status in ALL_STATUSES
        assert record.evidence


def test_no_paid_dependency_in_catalog():
    for record in SOURCE_CATALOG:
        assert "subscription required" not in record.cost.lower()
        assert "$" not in record.cost


def test_idx_official_sources_are_unavailable_not_fabricated():
    idx_sources = [
        record for record in SOURCE_CATALOG
        if "idx.co.id" in (record.url or "")
    ]
    assert idx_sources
    for record in idx_sources:
        assert record.verification_status in {UNAVAILABLE, PARTIAL, VERIFIED}
    universe_idx = next(
        record for record in idx_sources if record.category == "idx_universe"
    )
    assert universe_idx.verification_status == UNAVAILABLE
    assert "403" in universe_idx.evidence


def test_source_matrix_serialises_and_renders():
    matrix = build_source_matrix()
    assert matrix["schema_version"] == 1
    assert matrix["sources"]
    assert set(matrix["category_status"]) == {item["id"] for item in CATEGORIES}
    markdown = render_source_markdown(matrix)
    assert "# FinSentiMind — Source Coverage Matrix" in markdown
    assert "VERIFIED" in markdown
    json.dumps(matrix)  # must be serialisable


# ---------------------------------------------------------------------------
# Universe reference + coverage
# ---------------------------------------------------------------------------

def test_parse_reference_html_extracts_fields():
    payload = parse_reference_html(_reference_html())
    assert payload["status"] == PARTIAL
    assert payload["instrument_count"] == 3
    by_ticker = {item["ticker"]: item for item in payload["instruments"]}
    assert set(by_ticker) == {"AAAA", "CCCC", "DDDD"}
    assert by_ticker["AAAA"]["company_name"] == "Alpha Tbk."
    assert by_ticker["AAAA"]["listing_date"] == "1997-12-09"
    assert by_ticker["AAAA"]["shares_outstanding"] == 1924688333
    assert by_ticker["AAAA"]["sector"] == "Financials"


def test_parse_reference_html_without_table_is_unavailable():
    payload = parse_reference_html("<html><body><p>no table</p></body></html>")
    assert payload["status"] == UNAVAILABLE
    assert payload["instrument_count"] == 0


def test_measure_universe_coverage_is_directional():
    reference = {"instruments": [
        {"ticker": "AAAA"}, {"ticker": "BBBB"}, {"ticker": "CCCC"}, {"ticker": "DDDD"},
    ]}
    measured = measure_universe_coverage(["AAAA", "BBBB", "ZZZZ"], reference)
    assert measured["reference_instrument_count"] == 4
    assert measured["documented_instrument_count"] == 3
    assert measured["covered_in_reference"] == 2
    assert measured["coverage_pct"] == 50.0
    assert measured["status"] == PARTIAL
    assert measured["documented_tickers_absent_from_reference"] == ["ZZZZ"]
    assert "CCCC" in measured["reference_tickers_not_documented"]


def test_measure_universe_coverage_accepts_compact_tickers():
    compact = {"tickers": ["AAAA", "BBBB"]}
    assert reference_tickers(compact) == {"AAAA", "BBBB"}
    measured = measure_universe_coverage(["AAAA", "BBBB"], compact)
    assert measured["coverage_pct"] == 100.0
    assert measured["status"] == VERIFIED


def test_committed_reference_snapshot_is_ticker_only_and_attributed():
    path = Path("ml/readiness/reference/idx_universe_reference.json")
    assert path.is_file(), "committed universe reference snapshot is required"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tickers"]
    assert payload["reference_url"].startswith("https://id.wikipedia.org/")
    assert "CC BY-SA" in payload["reference_license"]
    assert "NOT an exchange decree" in payload["authority"]
    assert all(len(ticker) == 4 for ticker in payload["tickers"])


# ---------------------------------------------------------------------------
# News / sentiment coverage
# ---------------------------------------------------------------------------

def test_mapping_success_prefers_whole_run_report():
    report = {"counts": {
        "mapped": 26, "pending_future_session": 12,
        "quarantined_unresolvable": 0, "total": 38,
    }, "run_id": "run-x"}
    result = mapping_success(pd.DataFrame(), report)
    assert result["mapped"] == 26
    assert result["status"] == PARTIAL
    assert result["source"] == "pending_news_mapping_report"


def test_mapping_success_without_report_reports_unavailable():
    result = mapping_success(pd.DataFrame())
    assert result["status"] == UNAVAILABLE
    assert result["total"] == 0


def test_publication_lag_separates_published_from_scraped():
    articles = pd.DataFrame([
        {"published_at": "2026-06-01T08:00:00+07:00",
         "scraped_at": "2026-06-01T10:00:00+07:00"},
        {"published_at": "2026-06-01T08:00:00+07:00",
         "scraped_at": "2026-06-05T08:00:00+07:00"},
    ])
    lag = publication_lag_days(articles)
    assert lag["comparable_articles"] == 2
    assert lag["max_days"] == pytest.approx(4.0, abs=1e-9)
    assert lag["negative_lag_count"] == 0


def test_sentiment_coverage_does_not_treat_null_as_neutral():
    base, _ = _base_frame()
    sentiment = pd.DataFrame([{
        "ticker": "AAAA", "trading_date": pd.Timestamp("2026-06-01"),
        "news_count": 1, "sentiment_mean": 0.5,
    }])
    coverage = daily_sentiment_coverage(base, sentiment)
    # 1 row with news out of 20 base rows.
    assert coverage["price_rows_with_news"] == 1
    assert coverage["coverage_pct"] == pytest.approx(5.0)
    assert "never neutral" in coverage["null_semantics"]


def test_news_coverage_without_artifacts_is_unavailable():
    payload = build_news_sentiment_coverage()
    assert payload["articles_total"] == 0
    assert payload["mapping"]["status"] == UNAVAILABLE


# ---------------------------------------------------------------------------
# Fundamentals / capital flow / macro
# ---------------------------------------------------------------------------

def test_fundamentals_empty_reports_each_item_unavailable_not_zero():
    readiness = build_fundamental_readiness(None)
    assert readiness["status"] == UNAVAILABLE
    assert set(readiness["fields"]) == set(REQUIRED_FUNDAMENTAL_ITEMS)
    for name, info in readiness["fields"].items():
        assert info["status"] == UNAVAILABLE
        assert info["observations"] == 0
    assert readiness["reporting_metadata"]["preserves_period"] is False


def test_fundamentals_reads_present_line_items():
    statements = pd.DataFrame([
        {"ticker": "AAAA", "line_item": "revenue", "value": 1000.0,
         "period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31),
         "published_at": "2026-03-01T00:00:00Z", "available_at": "2026-03-01T00:00:00Z",
         "currency": "IDR", "unit_scale": "millions", "restatement_of": None},
        {"ticker": "AAAA", "line_item": "net_income", "value": 120.0,
         "period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31),
         "published_at": "2026-03-01T00:00:00Z", "available_at": "2026-03-01T00:00:00Z",
         "currency": "IDR", "unit_scale": "millions", "restatement_of": None},
    ])
    readiness = build_fundamental_readiness(statements)
    assert readiness["status"] == PARTIAL
    assert readiness["fields"]["revenue"]["status"] == VERIFIED
    assert readiness["fields"]["revenue"]["observations"] == 1
    assert readiness["fields"]["gross_profit"]["status"] == UNAVAILABLE
    assert readiness["reporting_metadata"]["preserves_period"] is True


def test_capital_flow_keeps_proxy_separate_from_actual():
    flow = build_capital_flow_readiness(None, price_panel=pd.DataFrame({"volume": [1, 2]}))
    assert flow["actual_transaction_data"]["status"] == UNAVAILABLE
    assert flow["verified_foreign_flow"]["status"] == UNAVAILABLE
    assert flow["derived_market_activity"]["status"] == PROXY
    assert "NOT investor money flow" in flow["derived_market_activity"]["reason"]


def test_capital_flow_without_prices_has_no_proxy():
    flow = build_capital_flow_readiness(None, price_panel=None)
    assert flow["derived_market_activity"]["status"] == UNAVAILABLE


def test_capital_flow_actual_observation_is_verified():
    observations = pd.DataFrame([
        {"date": date(2026, 6, 1), "scope": "stock", "ticker": "AAAA",
         "investor_class": "foreign", "broker_code": "YP",
         "buy_value": 10.0, "sell_value": 4.0, "source_id": "manual"},
    ])
    flow = build_capital_flow_readiness(observations)
    assert flow["actual_transaction_data"]["status"] == VERIFIED
    assert flow["verified_foreign_flow"]["status"] == VERIFIED
    assert flow["actual_transaction_data"]["tickers"] == 1


def test_macro_without_observations_is_unavailable():
    macro = build_macro_readiness(None)
    assert macro["status"] == UNAVAILABLE
    assert all(item["status"] == UNAVAILABLE for item in macro["indicators"])
    assert macro["available_indicators"] == []


def test_macro_with_observations_reports_verified():
    observations = pd.DataFrame([
        {"indicator": "USDIDR", "date": date(2026, 6, 1), "value": 16000.0,
         "unit": "IDR per USD", "currency": "IDR"},
    ])
    macro = build_macro_readiness(observations)
    assert macro["status"] == VERIFIED
    usdidr = next(i for i in macro["indicators"] if i["indicator"] == "USDIDR")
    assert usdidr["status"] == VERIFIED
    assert usdidr["rows"] == 1


# ---------------------------------------------------------------------------
# EOD provider diagnostics
# ---------------------------------------------------------------------------

def test_detect_duplicates():
    prices = pd.DataFrame([
        {"ticker": "AAAA", "trading_date": "2026-06-01", "volume": 1},
        {"ticker": "AAAA", "trading_date": "2026-06-01", "volume": 2},
    ])
    result = detect_duplicates(prices)
    assert result["duplicate_rows"] == 2


def test_detect_missing_sessions_against_calendar():
    # 2026-06-01 is a Monday and inside the authoritative calendar window.
    prices = pd.DataFrame([
        {"ticker": "AAAA", "trading_date": "2026-06-01", "volume": 10},
        {"ticker": "AAAA", "trading_date": "2026-06-03", "volume": 10},
    ])
    result = detect_missing_sessions(
        prices, start=date(2026, 6, 1), end=date(2026, 6, 3), ticker="AAAA"
    )
    assert result["missing_sessions"] >= 1
    assert "2026-06-02" in result["missing_sample"]


def test_validate_ohlcv_flags_violations_without_mutating():
    prices = pd.DataFrame([
        {"open": 100.0, "high": 99.0, "low": 101.0, "close": 100.0, "volume": -5},
    ])
    original = prices.copy()
    result = validate_ohlcv(prices)
    assert result["violations"]["high_below_open_close"] == 1
    assert result["violations"]["low_above_open_close"] == 1
    assert result["violations"]["volume_negative"] == 1
    pd.testing.assert_frame_equal(prices, original)


def test_detect_corporate_actions_counts_events():
    prices = pd.DataFrame([
        {"ticker": "AAAA", "dividends": 12.5, "stock_splits": 0.0},
        {"ticker": "AAAA", "dividends": 0.0, "stock_splits": 2.0},
    ])
    result = detect_corporate_actions(prices)
    assert result["dividend_events"] == 1
    assert result["split_events"] == 1


def test_detect_volume_anomalies_never_clips():
    days = pd.date_range("2026-06-01", periods=12, freq="D")
    volumes = [1000] * 11 + [100_000]
    prices = pd.DataFrame({
        "ticker": "AAAA",
        "trading_date": days,
        "volume": volumes,
    })
    original = prices.copy()
    result = detect_volume_anomalies(prices, ratio_threshold=5.0, window=10)
    assert result["anomalies"] >= 1
    pd.testing.assert_frame_equal(prices, original)


def test_volume_anomaly_ratio_must_exceed_one():
    with pytest.raises(ValueError):
        detect_volume_anomalies(pd.DataFrame(), ratio_threshold=1.0)


def test_provider_reliability_report_declares_best_effort():
    base, _ = _base_frame()
    report = build_provider_reliability_report(base)
    assert report["provider"] == "yfinance"
    assert report["authoritative"] is False
    assert "best-effort" in report["note"]


# ---------------------------------------------------------------------------
# Readiness report composition
# ---------------------------------------------------------------------------

def _inventory():
    return {
        "scope": "TEST",
        "complete": False,
        "counts": {"total": 2},
        "instruments": [
            {"ticker": "AAAA", "instrument_status": "active"},
            {"ticker": "BBBB", "instrument_status": "active"},
        ],
    }


def test_readiness_report_assigns_one_status_per_dataset():
    base, sessions = _base_frame()
    report = build_readiness_report(
        base=base,
        inventory=_inventory(),
        as_of=sessions[-1],
        freshness_days=7,
    )
    datasets = {item["dataset"]: item for item in report["datasets"]}
    assert datasets["eod_ohlcv"]["status"] == VERIFIED
    assert datasets["idx_universe"]["status"] == PARTIAL
    assert datasets["fundamentals"]["status"] == UNAVAILABLE
    assert datasets["capital_flow"]["status"] == UNAVAILABLE
    for item in report["datasets"]:
        assert item["status"] in ALL_STATUSES


def test_readiness_marks_stale_when_old():
    base, sessions = _base_frame()
    report = build_readiness_report(
        base=base,
        inventory=_inventory(),
        as_of=sessions[-1] + timedelta(days=30),
        freshness_days=7,
    )
    datasets = {item["dataset"]: item for item in report["datasets"]}
    assert datasets["eod_ohlcv"]["status"] == STALE


def test_readiness_without_base_is_unavailable_not_crash():
    report = build_readiness_report(base=None, inventory=None)
    datasets = {item["dataset"]: item for item in report["datasets"]}
    assert datasets["eod_ohlcv"]["status"] == UNAVAILABLE
    assert datasets["idx_universe"]["status"] == UNAVAILABLE


def test_readiness_keeps_proxy_out_of_observations():
    base, sessions = _base_frame()
    report = build_readiness_report(
        base=base,
        inventory=_inventory(),
        price_panel=base,
        as_of=sessions[-1],
    )
    dataset_status = {item["dataset"]: item["status"] for item in report["datasets"]}
    assert dataset_status["capital_flow"] == UNAVAILABLE
    assert dataset_status["capital_flow_proxy"] == PROXY
    assert "proxies" in report
    assert report["proxies"]["capital_flow_activity"]["status"] == PROXY


def test_readiness_universe_coverage_uses_reference():
    base, sessions = _base_frame()
    reference = {"instruments": [
        {"ticker": "AAAA"}, {"ticker": "BBBB"}, {"ticker": "CCCC"},
    ]}
    report = build_readiness_report(
        base=base,
        inventory=_inventory(),
        universe_reference=reference,
        as_of=sessions[-1],
    )
    universe = next(item for item in report["datasets"] if item["dataset"] == "idx_universe")
    assert universe["coverage"]["reference"] == 3
    assert universe["coverage"]["complete"] is False


def test_readiness_report_renders_markdown():
    base, sessions = _base_frame()
    report = build_readiness_report(
        base=base, inventory=_inventory(), as_of=sessions[-1]
    )
    markdown = render_markdown(report)
    assert "# FinSentiMind — Data Readiness Report" in markdown
    assert "VERIFIED" in markdown
    assert "UNAVAILABLE" in markdown


def test_readiness_report_is_json_serialisable():
    base, sessions = _base_frame()
    report = build_readiness_report(
        base=base, inventory=_inventory(), as_of=sessions[-1]
    )
    json.dumps(report)
