"""Tests for the auditable fundamental-data foundation (TASK 113)."""
from pathlib import Path

import pandas as pd
import pytest

from ml.fundamentals.analysis import build_ticker_analysis
from ml.fundamentals.ingestion import (
    ingest_financial_statements,
    write_parquet_atomic,
)
from ml.fundamentals.normalization import (
    STATUS_IDR,
    STATUS_NON_IDR,
    normalize_financial_statements,
)
from ml.fundamentals.quality import run_quality_checks
from ml.fundamentals.repository import FundamentalRepository
from ml.fundamentals.schemas import (
    FundamentalSchemaError,
    validate_financial_statements,
)


def _row(**overrides):
    row = {
        "ticker": "TEST",
        "statement_type": "income_statement",
        "period_type": "annual",
        "fiscal_year": 2024,
        "fiscal_quarter": None,
        "period_start": "2024-01-01",
        "period_end": "2024-12-31",
        "consolidation": "consolidated",
        "currency": "IDR",
        "unit_scale": "billions",
        "line_item": "revenue",
        "value": 1.5,
        "published_at": "2025-03-01T09:00:00+07:00",
        "available_at": "2025-03-01T09:00:00+07:00",
        "source_id": "annual-report-2024",
        "source_document": "Annual Report 2024",
        "source_page": 12,
        "restatement_of": None,
        "revision": 0,
    }
    row.update(overrides)
    return row


def _validated(rows):
    return validate_financial_statements(pd.DataFrame(rows))


def _repository(tmp_path: Path, rows):
    frame = normalize_financial_statements(_validated(rows))
    path = tmp_path / "financial_statements.parquet"
    write_parquet_atomic(frame, path)
    return FundamentalRepository(data_dir=tmp_path, statements_path=path)


def test_unit_scale_is_normalized_and_original_preserved():
    out = normalize_financial_statements(_validated([_row(value=1.5)]))
    row = out.iloc[0]
    assert row["value"] == 1_500_000_000.0
    assert row["original_value"] == 1.5
    assert row["original_unit_scale"] == "billions"
    assert row["normalization_status"] == STATUS_IDR


def test_non_idr_is_not_silently_currency_converted():
    out = normalize_financial_statements(_validated([_row(currency="USD")]))
    row = out.iloc[0]
    assert row["value"] == 1_500_000_000.0
    assert row["currency"] == "USD"
    assert row["normalization_status"] == STATUS_NON_IDR


def test_duplicate_key_and_revision_is_rejected():
    with pytest.raises(FundamentalSchemaError, match="duplicate"):
        _validated([_row(), _row()])


def test_restatement_history_is_preserved_and_latest_revision_wins(tmp_path):
    rows = [
        _row(value=1.0, revision=0),
        _row(
            value=1.2,
            revision=1,
            available_at="2025-04-01T09:00:00+07:00",
            published_at="2025-04-01T09:00:00+07:00",
            restatement_of="annual-report-2024",
        ),
    ]
    repo = _repository(tmp_path, rows)
    latest = repo.statements(ticker="TEST")
    assert len(latest) == 1
    assert latest.iloc[0]["revision"] == 1
    assert latest.iloc[0]["value"] == 1_200_000_000.0

    history = repo.statements(ticker="TEST", include_history=True)
    assert len(history) == 2


def test_point_in_time_repository_excludes_future_availability(tmp_path):
    rows = [
        _row(
            published_at="2025-03-01T09:00:00+07:00",
            available_at="2025-03-01T09:00:00+07:00",
        )
    ]
    repo = _repository(tmp_path, rows)
    assert repo.statements(as_of="2025-02-28").empty
    assert len(repo.statements(as_of="2025-03-01")) == 1


def test_missing_value_remains_null_not_zero():
    out = normalize_financial_statements(_validated([_row(value=None)]))
    assert pd.isna(out.iloc[0]["value"])
    report = run_quality_checks(out)
    assert any(
        finding.check == "missing_values_preserved" for finding in report.infos
    )


def test_invalid_quarter_is_rejected():
    with pytest.raises(FundamentalSchemaError, match="fiscal_quarter"):
        _validated([_row(period_type="quarterly", fiscal_quarter=5)])


def test_mixed_units_within_period_are_flagged():
    rows = [
        _row(line_item="revenue", unit_scale="billions"),
        _row(line_item="net_income", unit_scale="millions"),
    ]
    report = run_quality_checks(normalize_financial_statements(_validated(rows)))
    assert any(finding.check == "mixed_units" for finding in report.errors)


def test_repository_periods_are_observed_periods_only(tmp_path):
    rows = [
        _row(period_start="2023-01-01", period_end="2023-12-31", fiscal_year=2023),
        _row(period_start="2024-01-01", period_end="2024-12-31", fiscal_year=2024),
    ]
    repo = _repository(tmp_path, rows)
    periods = repo.periods("TEST")
    assert len(periods) == 2
    assert list(periods["fiscal_year"]) == [2023, 2024]


def test_manual_csv_import_writes_normalized_dataset(tmp_path):
    source = tmp_path / "statements.csv"
    pd.DataFrame([_row()]).to_csv(source, index=False)
    output = tmp_path / "out.parquet"
    result = ingest_financial_statements(source, output_path=output, append=False)
    assert output.exists()
    assert len(result) == 1
    assert result.iloc[0]["value"] == 1_500_000_000.0


def test_ticker_analysis_returns_metrics_and_scenario_valuation(tmp_path):
    current = [
        ("revenue", 1000), ("operating_income", 200), ("net_income", 100),
        ("total_equity", 500), ("total_debt", 200), ("cash", 50),
        ("depreciation_amortization", 50), ("capex", 50),
        ("shares_outstanding", 100), ("eps", 1.0),
    ]
    prior = [("revenue", 900), ("net_income", 80), ("total_equity", 450)]
    rows = []
    for item, value in current:
        rows.append(_row(line_item=item, value=value / 1_000_000_000))
    for item, value in prior:
        rows.append(_row(
            line_item=item, value=value / 1_000_000_000,
            fiscal_year=2023, period_start="2023-01-01",
            period_end="2023-12-31",
            published_at="2024-03-01T09:00:00+07:00",
            available_at="2024-03-01T09:00:00+07:00",
            source_id="annual-report-2023",
        ))
    repo = _repository(tmp_path, rows)
    result = build_ticker_analysis(
        repo,
        "TEST",
        market_price=10,
        shares_outstanding=100,
        tax_rate=0.25,
        maintenance_capex=10,
        working_capital_change=5,
        dcf_inputs={
            "fcff_base": 100,
            "growth_rate": 0.05,
            "terminal_growth": 0.02,
            "wacc": 0.10,
            "forecast_years": 5,
            "scenarios": {"bear": {"growth_rate": 0.0, "wacc": 0.12}},
        },
    )
    assert result["status"] == "OK"
    assert result["metrics"]["net_margin"]["value"] == pytest.approx(0.1)
    assert result["valuation"]["owner_earnings"]["value"] == pytest.approx(135)
    assert result["valuation"]["status"] == "OK"
    assert len(result["valuation"]["scenarios"]) == 2
    assert result["not_for_trading"] is True
    assert result["dcf_sensitivity"]

# ---------------------------------------------------------------------------
# Phase 1 multi-factor fundamental data acquisition & point-in-time store
# ---------------------------------------------------------------------------

from datetime import date, timedelta

import numpy as np

from ml.acquisition.fundamentals import (
    ANNUAL_LAG_DAYS,
    QUARTERLY_LAG_DAYS,
    StatementRecord,
    compute_effective_date,
    is_financial_sector,
    records_from_raw,
)
from ml.features.fundamental_features import (
    FeatureError,
    compute_features,
    merge_fundamentals_asof,
    validate_input,
)


def _fund_row(**overrides):
    period_end = overrides.pop("period_end_date", date(2024, 12, 31))
    period_type = overrides.get("period_type", "annual")
    row = {
        "ticker": "TEST",
        "period_type": period_type,
        "period_end_date": period_end,
        "effective_date": compute_effective_date(period_end, period_type),
        "fiscal_year": period_end.year,
        "fiscal_quarter": (period_end.month - 1) // 3 + 1 if period_type == "quarterly" else None,
        "sector": "Infrastruktur",
        "subsector": "Telekomunikasi",
        "is_financial_sector": False,
        "revenue": 1000.0,
        "gross_profit": 400.0,
        "operating_income": 250.0,
        "net_income": 150.0,
        "pretax_income": 200.0,
        "tax_provision": 50.0,
        "interest_expense": 20.0,
        "cfo": 300.0,
        "capex": -100.0,
        "total_assets": 2000.0,
        "total_liabilities": 800.0,
        "total_equity": 1200.0,
        "total_debt": 600.0,
        "current_assets": 500.0,
        "current_liabilities": 250.0,
        "cash_and_equivalents": 100.0,
        "shares_outstanding": 1000.0,
        "share_count_source": "balance_sheet",
        "source": "test",
        "fetched_at": "2026-01-01T00:00:00+00:00",
    }
    row.update(overrides)
    return row


def _fund_frame(rows):
    frame = pd.DataFrame(rows)
    for col in ["period_end_date", "effective_date"]:
        frame[col] = pd.to_datetime(frame[col]).dt.normalize()
    return frame


def test_effective_date_lag_is_90_annual_and_45_quarterly():
    assert compute_effective_date(date(2024, 12, 31), "annual") == date(2024, 12, 31) + timedelta(days=ANNUAL_LAG_DAYS)
    assert compute_effective_date(date(2024, 3, 31), "quarterly") == date(2024, 3, 31) + timedelta(days=QUARTERLY_LAG_DAYS)


def test_statement_record_rejects_early_effective_date():
    row = _fund_row()
    row["effective_date"] = row["period_end_date"] + timedelta(days=10)
    with pytest.raises(Exception):
        StatementRecord.model_validate(row)


def test_fcff_formula_and_capex_sign_normalization():
    base = compute_features(_fund_frame([_fund_row()])).iloc[0]
    # 300 + 20 * (1 - 50/200) - abs(-100) = 300 + 15 - 100 = 215
    assert base["effective_tax_rate"] == pytest.approx(0.25)
    assert base["fcff"] == pytest.approx(215.0)
    assert base["fcff_margin"] == pytest.approx(0.215)
    assert base["earnings_quality"] == pytest.approx(2.0)
    assert base["capex_intensity"] == pytest.approx(0.10)

    positive_capex = compute_features(_fund_frame([_fund_row(capex=100.0)])).iloc[0]
    assert positive_capex["fcff"] == pytest.approx(base["fcff"])


def test_fcff_nan_when_tax_rate_cannot_be_derived():
    out = compute_features(_fund_frame([_fund_row(pretax_income=np.nan)])).iloc[0]
    assert pd.isna(out["effective_tax_rate"])
    assert pd.isna(out["fcff"])
    assert pd.isna(out["fcff_margin"])
    assert pd.isna(out["capex_intensity"]) is False


def test_banking_sector_exclusion_keeps_roe_and_growth():
    rows = [
        _fund_row(
            ticker="BBCA", sector="Keuangan", is_financial_sector=True,
            period_end_date=date(2023, 12, 31),
        ),
        _fund_row(
            ticker="BBCA", sector="Keuangan", is_financial_sector=True,
            period_end_date=date(2024, 12, 31), net_income=180.0,
        ),
    ]
    out = compute_features(_fund_frame(rows))
    bank = out[out["ticker"] == "BBCA"].iloc[-1]
    assert bank["is_financial_sector"]
    assert pd.isna(bank["fcff"])
    assert pd.isna(bank["fcff_margin"])
    assert pd.isna(bank["capex_intensity"])
    assert pd.isna(bank["current_ratio"])
    assert bank["roe"] == pytest.approx(180.0 / 1200.0)
    assert bank["net_income_growth"] == pytest.approx(180.0 / 150.0 - 1.0)


def test_is_financial_sector_aliases():
    assert is_financial_sector("Keuangan") is True
    assert is_financial_sector("Financials") is True
    assert is_financial_sector("Energi") is False
    assert is_financial_sector(None) is False


def test_zero_fabrication_missing_line_items_stay_nan():
    row = _fund_row(net_income=np.nan, cfo=np.nan, capex=np.nan, interest_expense=np.nan)
    out = compute_features(_fund_frame([row])).iloc[0]
    assert pd.isna(out["fcff"])
    assert pd.isna(out["earnings_quality"])
    assert pd.isna(out["net_margin"])
    assert pd.isna(out["roe"])
    assert pd.isna(out["debt_to_equity"]) is False
    assert pd.isna(out["revenue_growth"])


def test_validate_input_rejects_reporting_lag_violation():
    row = _fund_row()
    row["effective_date"] = row["effective_date"] - timedelta(days=1)
    with pytest.raises(FeatureError, match="Reporting-lag"):
        validate_input(_fund_frame([row]))


def test_growth_is_isolated_per_ticker_and_period_type():
    rows = [
        _fund_row(ticker="AAA", period_end_date=date(2023, 12, 31), revenue=100.0),
        _fund_row(ticker="AAA", period_end_date=date(2024, 12, 31), revenue=120.0),
        _fund_row(ticker="BBB", period_end_date=date(2024, 12, 31), revenue=999.0),
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 3, 31), revenue=50.0),
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 6, 30), revenue=60.0),
    ]
    out = compute_features(_fund_frame(rows))
    aaa_annual = out[(out["ticker"] == "AAA") & (out["period_type"] == "annual")].sort_values("period_end_date")
    assert pd.isna(aaa_annual.iloc[0]["revenue_growth"])
    assert aaa_annual.iloc[1]["revenue_growth"] == pytest.approx(0.2)
    bbb = out[out["ticker"] == "BBB"].iloc[0]
    assert pd.isna(bbb["revenue_growth"])
    aaa_q = out[(out["ticker"] == "AAA") & (out["period_type"] == "quarterly")].sort_values("period_end_date")
    assert pd.isna(aaa_q.iloc[0]["revenue_growth"])
    assert aaa_q.iloc[1]["revenue_growth"] == pytest.approx(0.2)


def test_sector_zscore_uses_only_statements_effective_on_or_before_eval_date():
    # Eval date 2024-04-30 (quarterly Q1 effective) sees only effective <= that.
    rows = [
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 3, 31), sector="Energi", net_income=100.0, total_equity=1000.0),
        _fund_row(ticker="BBB", period_type="quarterly", period_end_date=date(2024, 3, 31), sector="Energi", net_income=200.0, total_equity=1000.0),
        # Future peer: effective 2024-08-14 (after first eval date), extreme ROE
        _fund_row(ticker="CCC", period_type="quarterly", period_end_date=date(2024, 6, 30), sector="Energi", net_income=9999.0, total_equity=1000.0),
    ]
    out = compute_features(_fund_frame(rows))
    early = out[out["effective_date"] == pd.Timestamp(compute_effective_date(date(2024, 3, 31), "quarterly"))]
    # Only AAA & BBB visible; sample std(ddof=1) of [0.1, 0.2] = 0.07071;
    # z = (x - 0.15) / 0.07071 = -/+ 0.7071 without the future CCC peer.
    z_aaa = early[early["ticker"] == "AAA"]["roe_sector_z"].iloc[0]
    z_bbb = early[early["ticker"] == "BBB"]["roe_sector_z"].iloc[0]
    assert z_aaa == pytest.approx(-0.70710678, abs=1e-6)
    assert z_bbb == pytest.approx(0.70710678, abs=1e-6)


def test_merge_asof_row_count_integrity_and_dynamic_yields(monkeypatch):
    daily = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "BBB"],
        "date": pd.to_datetime(["2024-01-15", "2024-04-01", "2024-05-01", "2024-04-01"]),
        "close": [10.0, 12.0, 15.0, 20.0],
    })
    fundamentals = _fund_frame([
        _fund_row(ticker="AAA", period_end_date=date(2023, 12, 31), net_income=150.0, total_equity=1200.0),
        _fund_row(ticker="BBB", period_end_date=date(2023, 12, 31), net_income=300.0, total_equity=2400.0),
    ])
    features = compute_features(fundamentals)
    merged = merge_fundamentals_asof(daily, features)
    assert len(merged) == len(daily)
    pre_eff = compute_effective_date(date(2023, 12, 31), "annual")
    row_jan = merged[(merged["ticker"] == "AAA") & (merged["date"] < pd.Timestamp(pre_eff))].iloc[0]
    assert pd.isna(row_jan["effective_date"])
    assert pd.isna(row_jan["dynamic_earnings_yield"])
    row_apr = merged[(merged["ticker"] == "AAA") & (merged["date"] == pd.Timestamp("2024-04-01"))].iloc[0]
    # effective_date 2024-03-30 <= 2024-04-01
    assert row_apr["effective_date"] == pd.Timestamp(pre_eff)
    # market_cap = 12 * 1000 = 12000; earnings yield = 150/12000 = 0.0125
    assert row_apr["market_cap"] == pytest.approx(12000.0)
    assert row_apr["dynamic_earnings_yield"] == pytest.approx(150.0 / 12000.0)
    assert row_apr["dynamic_book_to_market"] == pytest.approx(1200.0 / 12000.0)
    row_bbb = merged[merged["ticker"] == "BBB"].iloc[0]
    assert row_bbb["dynamic_earnings_yield"] == pytest.approx(300.0 / (20.0 * 1000.0))


def test_records_from_raw_normalizes_capex_and_lags():
    raw_income = pd.DataFrame(
        {"2024-12-31": [1000.0, 200.0, 400.0], "2023-12-31": [800.0, 150.0, 300.0]},
        index=["Operating Revenue", "Net Income", "Pretax Income"],
    )
    raw_income.loc["Tax Provision"] = [50.0, 30.0]
    raw_balance = pd.DataFrame(
        {"2024-12-31": [500.0, 1000.0, 100.0, 200.0]},
        index=["Total Equity", "Total Assets", "Total Debt", "Ordinary Shares Number"],
    )
    raw_cash = pd.DataFrame(
        {"2024-12-31": [300.0, -50.0]},
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    from ml.acquisition.fundamentals import RawStatements
    raw = RawStatements(
        income_stmt=raw_income, quarterly_income_stmt=pd.DataFrame(),
        balance_sheet=raw_balance, quarterly_balance_sheet=pd.DataFrame(),
        cashflow=raw_cash, quarterly_cashflow=pd.DataFrame(),
    )
    meta = {"TLKM": {"sector": "Infrastruktur", "subsector": "Telekomunikasi"}}
    records = records_from_raw("TLKM", raw, meta, "2026-01-01T00:00:00+00:00")
    annual_2024 = [r for r in records if r["period_end_date"] == date(2024, 12, 31)]
    assert len(annual_2024) == 1
    rec = annual_2024[0]
    assert rec["effective_date"] == compute_effective_date(date(2024, 12, 31), "annual")
    assert rec["capex"] == -50.0
    assert rec["shares_outstanding"] == 200.0
    assert rec["is_financial_sector"] is False



# ---------------------------------------------------------------------------
# Strict period_type separation (Task 124 Phase 2)
# ---------------------------------------------------------------------------


def test_output_columns_drop_simple_fcf():
    from ml.features.fundamental_features import FEATURE_COLUMNS, OUTPUT_COLUMNS

    assert "simple_fcf" not in OUTPUT_COLUMNS
    assert "simple_fcf" not in FEATURE_COLUMNS
    assert "fcff" in OUTPUT_COLUMNS


def test_merge_asof_rejects_mixed_period_type_by_default():
    daily = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "date": pd.to_datetime(["2024-05-02", "2024-08-16"]),
        "close": [10.0, 11.0],
    })
    features = compute_features(_fund_frame([
        _fund_row(ticker="AAA", period_type="annual", period_end_date=date(2023, 12, 31), net_income=100.0),
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 3, 31), net_income=20.0),
    ]))
    with pytest.raises(FeatureError, match="period_type"):
        merge_fundamentals_asof(daily, features)


def test_merge_asof_explicit_mixed_uses_annual_only_rows():
    daily = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA"],
        "date": pd.to_datetime(["2024-04-01", "2024-05-02", "2024-08-16"]),
        "close": [10.0, 10.0, 10.0],
    })
    features = compute_features(_fund_frame([
        _fund_row(ticker="AAA", period_type="annual", period_end_date=date(2023, 12, 31), net_income=100.0, total_equity=1000.0),
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 3, 31), net_income=20.0, total_equity=1000.0),
    ]))
    annual_only = merge_fundamentals_asof(
        daily, features, period_type="annual", allow_mixed_period_type=True
    )
    quarterly_only = merge_fundamentals_asof(
        daily, features, period_type="quarterly", allow_mixed_period_type=True
    )
    assert len(annual_only) == len(daily) == len(quarterly_only)
    # Annual statement (effective 2024-03-30) only shows up on/after that date.
    assert annual_only.loc[0, "period_type"] == "annual"
    assert annual_only.loc[0, "net_income"] == pytest.approx(100.0)
    # 2024-05-02: annual still 100; quarterly effective 2024-05-15 is NOT visible yet.
    assert annual_only.loc[1, "net_income"] == pytest.approx(100.0)
    assert pd.isna(quarterly_only.loc[1, "period_type"])
    # 2024-08-16: quarterly is now visible and its timeline carries only quarterly.
    assert quarterly_only.loc[2, "period_type"] == "quarterly"
    assert quarterly_only.loc[2, "net_income"] == pytest.approx(20.0)
    assert annual_only.loc[2, "net_income"] == pytest.approx(100.0)
    # Strict period_type column: annual timeline never contains quarterly rows.
    assert set(annual_only["period_type"].dropna()) == {"annual"}
    assert set(quarterly_only["period_type"].dropna()) == {"quarterly"}


def test_sector_zscores_reject_mixed_period_type_unless_explicit():
    from ml.features.fundamental_features import (
        compute_period_features,
        compute_sector_zscores,
        validate_input,
    )

    rows = [
        _fund_row(ticker="AAA", period_type="annual", period_end_date=date(2024, 12, 31), sector="Energi", net_income=100.0, total_equity=1000.0),
        _fund_row(ticker="BBB", period_type="annual", period_end_date=date(2024, 12, 31), sector="Energi", net_income=200.0, total_equity=1000.0),
        _fund_row(ticker="CCC", period_type="annual", period_end_date=date(2024, 12, 31), sector="Energi", net_income=400.0, total_equity=1000.0),
        _fund_row(ticker="AAA", period_type="quarterly", period_end_date=date(2024, 12, 31), sector="Energi", net_income=50.0, total_equity=1000.0),
        _fund_row(ticker="BBB", period_type="quarterly", period_end_date=date(2024, 12, 31), sector="Energi", net_income=100.0, total_equity=1000.0),
        _fund_row(ticker="CCC", period_type="quarterly", period_end_date=date(2024, 12, 31), sector="Energi", net_income=500.0, total_equity=1000.0),
    ]
    period = compute_period_features(validate_input(_fund_frame(rows)))
    with pytest.raises(FeatureError, match="period_type"):
        compute_sector_zscores(period)

    separate = compute_sector_zscores(
        period, period_type="annual", allow_mixed_period_type=True
    )
    assert set(separate["period_type"]) == {"annual", "quarterly"}
    assert len(separate) == len(period)

    annual_expected = compute_sector_zscores(
        period[period["period_type"] == "annual"], period_type="annual"
    )
    quarterly_expected = compute_sector_zscores(
        period[period["period_type"] == "quarterly"], period_type="quarterly"
    )
    actual_annual = separate[separate["period_type"] == "annual"].set_index("ticker")["roe_sector_z"]
    actual_quarterly = separate[separate["period_type"] == "quarterly"].set_index("ticker")["roe_sector_z"]
    for ticker in ("AAA", "BBB", "CCC"):
        assert actual_annual.loc[ticker] == pytest.approx(
            annual_expected.set_index("ticker").loc[ticker, "roe_sector_z"]
        )
        assert actual_quarterly.loc[ticker] == pytest.approx(
            quarterly_expected.set_index("ticker").loc[ticker, "roe_sector_z"]
        )
    # Different flow scale per period_type -> different cross-section, proving no mixing.
    assert actual_annual.loc["AAA"] != pytest.approx(actual_quarterly.loc["AAA"])
    assert actual_annual.loc["CCC"] != pytest.approx(actual_quarterly.loc["CCC"])
