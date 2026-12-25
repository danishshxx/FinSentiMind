"""Local-only acquisition tests (TASK 123). No network, no Supabase, no writes."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from ml.acquisition.capital_flow import (
    MONEY_FLOW_TIERS,
    TIER_ACTUAL_BROKER,
    TIER_DERIVED_PROXY,
    TIER_UNAVAILABLE,
    build_capital_flow_quality,
    classify_observation_source,
    describe_tier,
)
from ml.acquisition.eod import (
    EODConfig,
    NORMALIZED_COLUMNS,
    acquire_eod,
    normalize_symbol,
)
from ml.acquisition.instruments import (
    INSTRUMENT_TYPES,
    build_instrument_master,
    classify_instrument_type,
    validate_master,
)
from ml.acquisition.macro import ingest_world_bank
from ml.acquisition.news import (
    MAPPING_MAPPED,
    MAPPING_UNMATCHED,
    build_news_dataset,
    map_article_tickers,
)
from ml.acquisition.prices import (
    PriceBuildError,
    build_clean_prices,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Verified-open IDX sessions (June 2026 has closures on some weekdays).
OPEN_DAYS = ["2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05", "2026-06-08"]


def _raw_frame(
    ticker: str = "AAAA",
    *,
    days=None,
    basis: str = "unadjusted",
    split_on: int | None = None,
) -> pd.DataFrame:
    days = days or OPEN_DAYS
    rows = []
    for index, day in enumerate(days):
        price = 100.0 + index
        rows.append({
            "ticker": ticker,
            "trading_date": pd.Timestamp(day),
            "open": price,
            "high": price + 1,
            "low": price - 1,
            "close": price + 0.5,
            "adj_close": price,
            "volume": 1000 + index,
            "dividends": 0.0,
            "stock_splits": 0.0,
            "source": "yfinance",
            "retrieved_at": "2026-11-29T00:00:00+00:00",
            "price_basis": basis,
        })
    frame = pd.DataFrame(rows)
    if split_on is not None:
        frame.loc[split_on, "stock_splits"] = 2.0
    return frame


# ---------------------------------------------------------------------------
# EOD acquisition
# ---------------------------------------------------------------------------

def test_normalize_symbol_adds_jk_suffix():
    assert normalize_symbol("BBCA") == "BBCA.JK"
    assert normalize_symbol("bbca.jk") == "BBCA.JK"


def test_acquire_eod_writes_raw_and_reports(tmp_path):
    def fetcher(symbol, start, end, timeout):
        return pd.DataFrame({
            "trading_date": pd.to_datetime(OPEN_DAYS),
            "open": [100, 101, 102, 103, 104.0],
            "high": [101, 102, 103, 104, 105.0],
            "low": [99, 100, 101, 102, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "adj_close": [100, 101, 102, 103, 104.0],
            "volume": [1000] * 5,
            "dividends": [0.0] * 5,
            "stock_splits": [0.0] * 5,
        })

    report = acquire_eod(
        ["AAAA"],
        raw_path=tmp_path / "eod_raw.parquet",
        report_path=tmp_path / "report.json",
        config=EODConfig(end=date(2026, 6, 8), rate_limit_seconds=0),
        fetcher=fetcher,
        sleep_fn=lambda _: None,
    )
    assert report["ok"] == ["AAAA"]
    assert report["adjusted_prices"] is False
    assert report["price_basis"] == "unadjusted"
    assert report["total_new_rows"] == 5
    assert (tmp_path / "eod_raw.parquet").is_file()
    stored = pd.read_parquet(tmp_path / "eod_raw.parquet")
    assert NORMALIZED_COLUMNS == list(stored.columns)
    assert set(stored["price_basis"]) == {"unadjusted"}


def test_acquire_eod_reports_provider_failure(tmp_path):
    def failing(symbol, start, end, timeout):
        raise RuntimeError("provider down")

    report = acquire_eod(
        ["AAAA", "BBBB"],
        raw_path=tmp_path / "eod_raw.parquet",
        config=EODConfig(end=date(2026, 6, 8), retries=2, rate_limit_seconds=0),
        fetcher=failing,
        sleep_fn=lambda _: None,
    )
    assert report["ok"] == []
    assert report["failed"] == ["AAAA", "BBBB"]
    assert report["total_new_rows"] == 0


def test_acquire_eod_distinguishes_zero_volume_from_missing(tmp_path):
    def fetcher(symbol, start, end, timeout):
        return pd.DataFrame({
            "trading_date": pd.to_datetime(OPEN_DAYS),
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.0] * 5,
            "adj_close": [100.0] * 5,
            "volume": [1000, 0, 0, 1000, 1000],
            "dividends": [0.0] * 5,
            "stock_splits": [0.0] * 5,
        })

    report = acquire_eod(
        ["AAAA"],
        raw_path=tmp_path / "eod_raw.parquet",
        config=EODConfig(end=date(2026, 6, 8), rate_limit_seconds=0),
        fetcher=fetcher,
        sleep_fn=lambda _: None,
    )
    # Zero-volume bars are observations, not missing data.
    assert report["zero_volume_bars"] == 2
    assert report["ok"] == ["AAAA"]
    assert report["empty"] == []


def test_acquire_eod_preserves_original_on_conflict(tmp_path):
    existing = _raw_frame()
    existing.loc[0, "close"] = 555.0  # a previously stored, different value

    def fetcher(symbol, start, end, timeout):
        return pd.DataFrame({
            "trading_date": pd.to_datetime(OPEN_DAYS),
            "open": [100, 101, 102, 103, 104.0],
            "high": [101, 102, 103, 104, 105.0],
            "low": [99, 100, 101, 102, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "adj_close": [100.0] * 5,
            "volume": [1000] * 5,
            "dividends": [0.0] * 5,
            "stock_splits": [0.0] * 5,
        })

    report = acquire_eod(
        ["AAAA"],
        raw_path=tmp_path / "eod_raw.parquet",
        config=EODConfig(end=date(2026, 6, 8), rate_limit_seconds=0),
        fetcher=fetcher,
        sleep_fn=lambda _: None,
        existing_raw=existing,
    )
    assert report["total_conflicts"] >= 1
    preserved = pd.read_parquet(tmp_path / "eod_raw.parquet")
    first = preserved.iloc[0]
    # Original value survives; the conflicting fetch did not overwrite it.
    assert float(first["close"]) == 555.0


def test_acquire_eod_incremental_uses_overlap_window(tmp_path):
    existing = _raw_frame()
    windows = []

    def fetcher(symbol, start, end, timeout):
        windows.append((start, end))
        return pd.DataFrame({
            "trading_date": pd.to_datetime(["2026-06-08"]),
            "open": [104.0], "high": [105.0], "low": [103.0],
            "close": [104.5], "adj_close": [104.0], "volume": [1004],
            "dividends": [0.0], "stock_splits": [0.0],
        })

    acquire_eod(
        ["AAAA"],
        raw_path=tmp_path / "eod_raw.parquet",
        config=EODConfig(end=date(2026, 6, 9), overlap_days=3, rate_limit_seconds=0),
        fetcher=fetcher,
        sleep_fn=lambda _: None,
        existing_raw=existing,
    )
    start, _end = windows[-1]
    # 2026-06-08 minus 3 days overlap.
    assert start == date(2026, 6, 5)


# ---------------------------------------------------------------------------
# Price build
# ---------------------------------------------------------------------------

def test_build_clean_prices_returns_canonical_schema():
    result = build_clean_prices(_raw_frame())
    assert list(result.frame.columns) == [
        "ticker", "trading_date", "open", "high", "low", "close", "volume", "return_1d",
    ]
    assert len(result.frame) == 5
    assert result.metrics["price_basis"] == "unadjusted"
    # First observation has no return.
    assert pd.isna(result.frame.iloc[0]["return_1d"])


def test_build_clean_prices_rejects_mixed_basis():
    mixed = pd.concat([_raw_frame(), _raw_frame(ticker="BBBB")], ignore_index=True)
    mixed.loc[0, "price_basis"] = "adjusted"
    with pytest.raises(PriceBuildError):
        build_clean_prices(mixed)


def test_build_clean_prices_detects_conflicting_duplicates():
    raw = _raw_frame()
    conflicting = raw.iloc[[0]].copy()
    conflicting["close"] = 999.0
    combined = pd.concat([raw, conflicting], ignore_index=True)
    result = build_clean_prices(combined)
    assert result.metrics["duplicates"]["conflict_count"] == 1
    # Deduplicated to unique keys.
    assert result.metrics["duplicates"]["deduplicated_rows"] == 5


def test_build_clean_prices_flags_split_without_fabricating():
    result = build_clean_prices(_raw_frame(split_on=2))
    actions = result.metrics["corporate_actions"]
    assert actions["split_events"] == 1
    assert actions["affected_returns"]
    # Raw unadjusted close is preserved; returns are not silently adjusted.
    assert result.metrics["price_basis"] == "unadjusted"


def test_build_clean_prices_rejects_empty():
    with pytest.raises(PriceBuildError):
        build_clean_prices(pd.DataFrame())


# ---------------------------------------------------------------------------
# Instrument master
# ---------------------------------------------------------------------------

def test_classify_instrument_type_is_explicit():
    assert classify_instrument_type("Bank Central Asia Tbk.", "Utama") == "equity"
    assert classify_instrument_type("XYZ ETF Indonesia", "Utama") == "etf"
    assert classify_instrument_type("Waran Seri I", "Pemantauan Khusus") == "warrant"
    assert classify_instrument_type("Obligasi Berkelanjutan", None) == "bond"
    # Ambiguous names never default to equity.
    assert classify_instrument_type("Some Company", "Utama") == "unknown"
    assert classify_instrument_type(None, None) == "unknown"


def test_master_has_required_fields_and_valid_types():
    master = build_instrument_master()
    assert validate_master(master) == []
    assert master["complete"] is False
    for item in master["instruments"]:
        assert item["instrument_id"]
        assert item["ticker"]
        assert item["instrument_type"] in INSTRUMENT_TYPES
        assert item["source_provenance"]
        assert item["last_verified_at"]
        assert item["verification_status"] in {"VERIFIED", "PARTIAL"}


def test_master_does_not_invent_metadata():
    master = build_instrument_master()
    by_ticker = {item["ticker"]: item for item in master["instruments"]}
    # AADI is documented but absent from the reference: no invented name.
    assert by_ticker["AADI"]["company_name"] is None
    assert by_ticker["AADI"]["verification_status"] == "PARTIAL"


def test_validate_master_rejects_mislabelled_equity():
    master = build_instrument_master()
    master["instruments"][0]["company_name"] = "Contoh ETF Indonesia"
    master["instruments"][0]["instrument_type"] = "equity"
    errors = validate_master(master)
    assert any("non-equity" in error for error in errors)


# ---------------------------------------------------------------------------
# News and sentiment
# ---------------------------------------------------------------------------

def _article(title, url, source="CNBC Indonesia", hash_=None, estimated=False):
    zone = timezone(timedelta(hours=7))
    return {
        "title": title,
        "url": url,
        "source": source,
        "published_at": datetime(2026, 11, 20, 10, 0, tzinfo=zone),
        "scraped_at": datetime(2026, 11, 20, 11, 0, tzinfo=zone),
        "published_estimated": estimated,
        "content_hash": hash_ or f"{title}|{url}",
    }


def test_news_deduplicates_by_content_hash():
    articles = [_article("BBCA naik", "u1"), _article("BBCA naik", "u1")]
    result = build_news_dataset(articles)
    assert result.report["duplicates_dropped"] == 1
    assert result.report["articles_total"] == 1


def test_news_maps_only_alias_evidence():
    mapped_ticker, status, reason = map_article_tickers(_article("BBCA cetak laba", "u"))
    assert mapped_ticker == "BBCA"
    assert status == MAPPING_MAPPED

    none_ticker, none_status, none_reason = map_article_tickers(
        _article("Pasar modal menguat hari ini", "u")
    )
    assert none_ticker is None
    assert none_status == MAPPING_UNMATCHED
    assert "alias" in none_reason


def test_news_unmatched_articles_keep_explicit_reason():
    result = build_news_dataset([_article("Berita umum tanpa emiten", "u")])
    row = result.articles.iloc[0]
    assert row["mapping_status"] == MAPPING_UNMATCHED
    assert pd.notna(row["mapping_reason"])
    # No sentiment is fabricated for unmapped articles.
    assert pd.isna(row["sentiment_label"])


def test_news_does_not_neutral_fill_unmapped_sentiment():
    result = build_news_dataset([_article("Kabar pasar", "u")])
    assert result.report["sentiment_scored"] == 0
    assert result.articles["sentiment_score"].isna().all()


def test_news_sentiment_scored_for_mapped_only():
    result = build_news_dataset([
        _article("BBCA laba melonjak", "u1"),
        _article("Kabar pasar umum", "u2"),
    ])
    mapped = result.articles[result.articles["mapping_status"] == MAPPING_MAPPED]
    unmapped = result.articles[result.articles["mapping_status"] == MAPPING_UNMATCHED]
    assert mapped["sentiment_label"].notna().all()
    assert unmapped["sentiment_label"].isna().all()


def test_news_preserves_market_timezone():
    result = build_news_dataset([_article("BBCA naik", "u1")])
    published = pd.Timestamp(result.articles.iloc[0]["published_at"])
    assert str(published.tz) is not None


# ---------------------------------------------------------------------------
# Macro
# ---------------------------------------------------------------------------

def test_macro_ingestion_normalizes_and_separates_publication_date():
    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        payload = [
            {"lastupdated": "2026-11-11"},
            [
                {"date": "2024", "value": 5.05},
                {"date": "2023", "value": 5.02},
                {"date": "2022", "value": None},
            ],
        ]
        return FakeResponse(payload)

    result = ingest_world_bank(indicators=["NY.GDP.MKTP.KD.ZG"], urlopen=fake_urlopen)
    assert len(result.observations) == 2  # null value dropped, never zero-filled
    row = result.observations.iloc[0]
    assert row["frequency"] == "annual"
    assert row["source_id"] == "world_bank"
    # Publication date is the API lastupdated, separate from observation year.
    assert row["published_at"] == "2026-11-11"
    assert row["observation_year"] in (2023, 2024)


def test_macro_reports_errors_without_fabricating():
    def failing(request, timeout):
        raise RuntimeError("network down")

    result = ingest_world_bank(indicators=["NY.GDP.MKTP.CD"], urlopen=failing)
    assert result.observations.empty
    assert result.report["errors"]


# ---------------------------------------------------------------------------
# Capital flow
# ---------------------------------------------------------------------------

def test_capital_flow_never_marks_proxy_as_money_flow():
    quality = build_capital_flow_quality(None, price_panel=pd.DataFrame({"volume": [1, 2]}))
    assert quality["actual_flow"]["describes_money_flow"] is False
    assert quality["derived_proxy"]["tier"] == TIER_DERIVED_PROXY
    assert quality["derived_proxy"]["describes_money_flow"] is False
    assert "never labelled" in quality["derived_proxy"]["rule"]


def test_capital_flow_tiers_distinguish_money_flow():
    assert TIER_ACTUAL_BROKER in MONEY_FLOW_TIERS
    assert TIER_DERIVED_PROXY not in MONEY_FLOW_TIERS
    assert describe_tier(TIER_UNAVAILABLE)["describes_money_flow"] is False


def test_capital_flow_classifies_source_ids():
    assert classify_observation_source("foreign-net-buy") == "ACTUAL_FOREIGN"
    assert classify_observation_source("broker-yp") == "ACTUAL_BROKER"
    assert classify_observation_source("idx-summary") == "EXCHANGE_REPORTED"
    assert classify_observation_source(None) == TIER_UNAVAILABLE


def test_capital_flow_actual_observation_reports_rows():
    observations = pd.DataFrame([
        {"date": date(2026, 6, 2), "scope": "stock", "ticker": "AAAA",
         "investor_class": "foreign", "buy_value": 10.0, "sell_value": 4.0,
         "source_id": "foreign-net-buy"},
    ])
    quality = build_capital_flow_quality(observations)
    assert quality["actual_flow"]["describes_money_flow"] is True
    assert quality["actual_flow"]["rows"] == 1
