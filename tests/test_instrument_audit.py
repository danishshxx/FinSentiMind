"""Instrument classification audit tests (TASK 124). Offline."""

from __future__ import annotations

import json

from ml.acquisition.instrument_audit import (
    VALID_EQUITY_SECTORS,
    audit_universe,
    classify_instrument,
)


def test_valid_sector_is_equity():
    result = classify_instrument(
        {"ticker": "BBCA", "name": "Bank Central Asia Tbk", "sector": "Keuangan"}
    )
    assert result.is_equity is True
    assert result.instrument_type == "equity"


def test_etf_marker_is_not_equity_even_with_sector():
    result = classify_instrument(
        {"ticker": "XEQT", "name": "Premier ETF Indonesia", "sector": "Keuangan"}
    )
    assert result.is_equity is False
    assert result.instrument_type == "etf"


def test_warrant_bond_right_reit_markers():
    assert classify_instrument({"ticker": "WARR", "name": "Waran Seri I"}) .instrument_type == "warrant"
    assert classify_instrument({"ticker": "OBLG", "name": "Obligasi Berkelanjutan"}).instrument_type == "bond"
    assert classify_instrument({"ticker": "RGHT", "name": "Hak Memesan Efek"}).instrument_type == "right"
    assert classify_instrument({"ticker": "DIRE", "name": "DIRE Danareksa"}).instrument_type == "reit"


def test_no_sector_is_unknown_not_equity():
    result = classify_instrument({"ticker": "ATPK", "name": "Some Company Tbk"})
    assert result.is_equity is False
    assert result.instrument_type == "unknown"
    assert "KSEI-only" in result.reason


def test_unexpected_sector_is_rejected():
    result = classify_instrument(
        {"ticker": "ZZZZ", "name": "Mystery", "sector": "Crypto"}
    )
    assert result.is_equity is False
    assert "unexpected sector" in result.reason


def test_audit_universe_reports_rejections():
    instruments = [
        {"ticker": "BBCA", "name": "BCA Tbk", "sector": "Keuangan"},
        {"ticker": "ETF1", "name": "ETF Fund", "sector": "Keuangan"},
        {"ticker": "ATPK", "name": "No Sector Tbk"},
    ]
    report = audit_universe(instruments)
    assert report["equity_count"] == 1
    assert report["equity_universe"] == ["BBCA"]
    assert report["rejected_count"] == 2
    assert report["type_counts"]["equity"] == 1
    assert report["type_counts"]["etf"] == 1
    assert report["type_counts"]["unknown"] == 1


def test_official_snapshot_has_only_equity_with_sector():
    payload = json.loads(
        open("ml/readiness/reference/idx_universe_official.json", encoding="utf-8").read()
    )
    report = audit_universe(payload["instruments"])
    # 942 sector-bearing instruments are all genuine equities.
    assert report["equity_count"] == 942
    assert report["type_counts"].get("equity") == 942
    assert report["rejected_count"] == 39
    # Every rejected ticker has an explicit reason.
    assert all(item["reason"] for item in report["rejected"])
