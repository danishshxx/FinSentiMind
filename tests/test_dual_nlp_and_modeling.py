"""Tests for Track 1/2 Phase 2: frozen macro, purged WF, forward targets, dual NLP."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ml.acquisition.macro_market import (
    MacroMarketError,
    align_bi_rate_to_sessions,
    align_exact_to_sessions,
    freeze_bi_rate,
    freeze_yfinance_history,
    parse_bi_rate_html,
    parse_pink_sheet_monthly,
    shift_global_closes_to_sessions,
)
from ml.features.fundamental_features import FeatureError, merge_fundamentals_asof
from ml.modeling.train_lgbm import (
    FUNDAMENTAL_FEATURES,
    LIQUID_MIN_CLOSE_IDR,
    LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR,
    MACRO_FEATURES,
    N_FOLDS,
    PINK_SHEET_FEATURES,
    RF_TREES,
    TECHNICAL_FEATURES,
    TrainConfig,
    add_forward_targets,
    add_liquidity_filter,
    build_model,
    build_parser as build_track1_parser,
    classification_metrics,
    drop_zero_variance_train_features,
    portfolio_backtest,
    purged_walk_forward_folds,
    resolve_active_feature_sets,
    summarize_shap_families,
)
from ml.nlp.hf_sentiment import (
    assign_sector_spillover,
    build_neutral_diagnostics,
    build_parser as build_track2_parser,
    compute_nlp_divergence,
    compute_s_hf_damped,
    evaluate_kaggle_csv,
    map_published_to_session,
    resolve_label_mapping,
    s_lexicon_from_score,
    softmax_rows,
)

WIB = ZoneInfo("Asia/Jakarta")


# ---------------------------------------------------------------------------
# Macro / benchmark freeze + t -> t+1 alignment
# ---------------------------------------------------------------------------


def _sessions(start: str, end: str) -> list[pd.Timestamp]:
    return [ts for ts in pd.date_range(start, end, freq="B")]


def test_yfinance_freeze_cutoff_excludes_future_rows():
    idx = pd.to_datetime([
        "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-21",
    ], utc=True)
    hist = pd.DataFrame({"Close": [100.0, 101.0, 102.0, 103.0, np.nan]}, index=idx)
    frozen = freeze_yfinance_history(hist, cutoff=date(2026, 12, 4))
    assert len(frozen) == 3
    assert frozen["date"].max() == pd.Timestamp("2026-12-04")
    assert (frozen["date"] <= pd.Timestamp("2026-12-04")).all()
    assert frozen["close"].notna().all()


def test_global_close_t_is_used_at_next_idx_session_t_plus_1():
    sessions = [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-03")]
    # Global closes dated t=Dec 1 and t=Dec 2 (no Dec 3 yet).
    glob = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-01", "2026-12-02"]),
        "close": [18300.0, 18350.0],
    })
    aligned = shift_global_closes_to_sessions(glob, sessions, prefix="usdidr")
    by_date = aligned.set_index("trading_date")
    # Dec 1 has no prior global close (Dec 1 close is t, only usable at t+1).
    assert pd.isna(by_date.loc[pd.Timestamp("2026-12-01"), "usdidr_close"])
    # Dec 2 uses Dec 1 close (strictly before Dec 2).
    assert by_date.loc[pd.Timestamp("2026-12-02"), "usdidr_close"] == pytest.approx(18300.0)
    assert by_date.loc[pd.Timestamp("2026-12-02"), "usdidr_as_of"] == pd.Timestamp("2026-12-01")
    assert by_date.loc[pd.Timestamp("2026-12-03"), "usdidr_close"] == pytest.approx(18350.0)
    present = aligned["usdidr_as_of"].notna()
    assert (aligned.loc[present, "usdidr_as_of"] < aligned.loc[present, "trading_date"]).all()


def test_jkse_exact_alignment_never_forward_fills_gaps():
    sessions = [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-03")]
    jkse = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-01", "2026-12-03"]),
        "close": [5400.0, 5410.0],
    })
    aligned = align_exact_to_sessions(jkse, sessions, prefix="jkse")
    by_date = aligned.set_index("trading_date")
    assert by_date.loc[pd.Timestamp("2026-12-02"), "jkse_close"] != by_date.loc[pd.Timestamp("2026-12-02"), "jkse_close"]  # NaN
    assert by_date.loc[pd.Timestamp("2026-12-03"), "jkse_close"] == pytest.approx(5410.0)
    assert by_date["jkse_as_of"].dropna().max() <= pd.Timestamp("2026-12-03")


BI_HTML = """
<html><body><table>
<tr><th>No</th><th>Tanggal</th><th>BI-Rate</th></tr>
<tr><td>1</td><td>16 Desember 2026</td><td>6,25 %</td></tr>
<tr><td>2</td><td>18 November 2026</td><td>6,00 %</td></tr>
<tr><td>3</td><td>21 Oktober 2026</td><td>5,75 %</td></tr>
</table></body></html>
"""


def test_bi_rate_parser_and_freeze_excludes_2026_12_16_leak():
    parsed = parse_bi_rate_html(BI_HTML)
    assert len(parsed) == 3
    assert parsed["bi_rate"].iloc[-1] == pytest.approx(6.25)
    frozen = freeze_bi_rate(parsed, cutoff=date(2026, 12, 4))
    assert pd.Timestamp("2026-12-16") not in set(frozen["announcement_date"])
    assert frozen["announcement_date"].max() == pd.Timestamp("2026-11-18")
    assert frozen["bi_rate"].iloc[-1] == pytest.approx(6.00)

    sessions = [
        pd.Timestamp("2026-11-17"), pd.Timestamp("2026-11-18"),
        pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-04"),
    ]
    aligned = align_bi_rate_to_sessions(frozen, sessions).set_index("trading_date")
    assert aligned.loc[pd.Timestamp("2026-11-17"), "bi_rate"] == pytest.approx(5.75)
    assert aligned.loc[pd.Timestamp("2026-11-18"), "bi_rate"] == pytest.approx(6.00)
    assert aligned.loc[pd.Timestamp("2026-12-04"), "bi_rate"] == pytest.approx(6.00)
    assert (aligned["bi_rate_as_of"].dropna() <= aligned.index.to_series().loc[aligned["bi_rate_as_of"].dropna().index]).all()


def test_pink_sheet_parser_reports_no_fabrication_on_bad_layout():
    with pytest.raises(MacroMarketError):
        parse_pink_sheet_monthly(b"not an xlsx", cutoff=date(2026, 12, 4))


# ---------------------------------------------------------------------------
# Track 1: forward target open t+1 -> close t+5, Purged WF embargo
# ---------------------------------------------------------------------------


def test_add_forward_targets_uses_open_t_plus_1_and_close_t_plus_5():
    sessions = _sessions("2026-01-05", "2026-02-27")  # 40 business days
    n = len(sessions)
    rows = []
    for i, ts in enumerate(sessions):
        close = 100.0 + i
        open_ = 100.5 + i
        rows.append({"ticker": "AAA", "trading_date": ts, "open": open_, "close": close})
    panel = pd.DataFrame(rows)
    out = add_forward_targets(panel, sessions, horizon=5, threshold=0.004)
    out = out.set_index("session_idx")
    # Row s=0: entry open(s=1)=101.5, exit close(s=5)=105.0
    assert out.loc[0, "entry_open"] == pytest.approx(101.5)
    assert out.loc[0, "exit_close"] == pytest.approx(105.0)
    expected = 105.0 / 101.5 - 1.0
    assert out.loc[0, "forward_return"] == pytest.approx(expected)
    # Last 5 rows have no exit at t+5 -> NaN, never bridged/no look-ahead.
    assert out.loc[n - 5:, "forward_return"].isna().all()
    assert out.loc[n - 5:, "target"].isna().all()
    # EW excess with a single ticker is zero -> target 0 when valid.
    assert out.loc[0, "excess_return_5d"] == pytest.approx(0.0)
    assert out.loc[0, "target"] == pytest.approx(0.0)


def test_add_forward_targets_does_not_bridge_ticker_gaps():
    sessions = _sessions("2026-01-05", "2026-02-27")
    rows = []
    for i, ts in enumerate(sessions):
        rows.append({"ticker": "AAA", "trading_date": ts, "open": 10.0, "close": 10.0})
    panel = pd.DataFrame(rows)
    panel = panel[panel["trading_date"] != sessions[1]].reset_index(drop=True)  # drop t+1
    out = add_forward_targets(panel, sessions, horizon=5, threshold=0.004)
    # The signal at session 0 has no exact open at session 1 -> NaN forward return.
    row0 = out[out["session_idx"] == 0].iloc[0]
    assert pd.isna(row0["forward_return"])
    assert pd.isna(row0["target"])


def test_purged_walk_forward_folds_have_embargo_gap_at_least_5():
    sessions = _sessions("2025-01-02", "2026-12-04")[:300]
    folds = purged_walk_forward_folds(
        sessions, n_folds=5, initial_train_sessions=180, label_horizon=5, embargo_sessions=5
    )
    assert len(folds) == 5
    prev_test_end = -1
    for fold in folds:
        train = set(fold["train_sessions"])
        test = set(fold["test_sessions"])
        assert not (train & test)
        assert fold["embargo_gap_sessions"] >= 5
        assert fold["test_start_idx"] > prev_test_end
        # Last training signal + label horizon must sit strictly before test start
        # minus embargo.
        last_train = fold["train_end_idx"]
        last_label_exit = last_train + 5
        assert fold["test_start_idx"] - (last_label_exit + 1) >= 5
        assert fold["train_end_idx"] < fold["test_start_idx"]
        prev_test_end = fold["test_end_idx"]


def test_purged_walk_forward_rejects_small_embargo():
    sessions = _sessions("2025-01-02", "2026-12-04")[:300]
    with pytest.raises(Exception):
        purged_walk_forward_folds(sessions, embargo_sessions=3)


def test_train_config_validation_and_model_builders():
    cfg = TrainConfig()
    assert cfg.seed == 42
    assert cfg.embargo_sessions == 5
    assert cfg.label_horizon == 5
    assert cfg.target_threshold == pytest.approx(0.004)
    lr, actual_lr = build_model("LogisticRegression", seed=42)
    assert actual_lr == "LogisticRegression"
    assert [step[0] for step in lr.steps] == ["imputer", "scaler", "classifier"]
    rf, actual_rf = build_model("RandomForest", seed=42, rf_trees=10)
    assert actual_rf == "RandomForest"
    gbm, actual_gbm = build_model("LightGBM", seed=42, lgbm_estimators=20)
    assert actual_gbm in ("LightGBM", "HistGradientBoostingClassifier")


def test_classification_metrics_and_portfolio_backtest_low_trade_flag():
    y = pd.Series([0, 1, 1, 0, 1, 0])
    prob = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.4])
    metrics = classification_metrics(y, prob)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    # Tiny prediction set -> fewer than 30 trades flagged honestly.
    rows = []
    for s in range(0, 20):
        for j, ticker in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE"]):
            rows.append({
                "ticker": ticker,
                "session_idx": s,
                "volume": 1000.0,
                "forward_return": 0.01 * (j + 1),
                "prediction": 0.1 + 0.1 * j,
            })
    preds = pd.DataFrame(rows)
    bt = portfolio_backtest(preds, top_decile=0.2, min_positions=1, max_positions=1)
    assert bt["rebalances"] == 4
    assert bt["low_trade_count_flag"] is True
    assert bt["trade_count"] < 30
    assert bt["avg_cost_per_rebalance"] > 0  # IDX buy/sell fees applied


def test_merge_asof_is_called_with_annual_only_in_modeling():
    # Model B must refuse mixed period_type input.
    daily = pd.DataFrame({
        "ticker": ["AAA"], "date": pd.to_datetime(["2024-05-02"]), "close": [10.0],
    })
    fundamentals = pd.DataFrame({
        "ticker": ["AAA"], "period_type": ["quarterly"],
        "effective_date": pd.to_datetime(["2024-03-15"]),
    })
    with pytest.raises(FeatureError):
        merge_fundamentals_asof(daily, fundamentals, period_type="annual")


# ---------------------------------------------------------------------------
# Track 2: dual NLP math, 16:00 WIB cutoff, self-excluded spillover
# ---------------------------------------------------------------------------


def test_s_hf_formula_and_nlp_divergence():
    probs = softmax_rows(np.array([[2.0, 0.0, -1.0]]))
    assert probs.shape == (1, 3)
    assert probs.sum() == pytest.approx(1.0)
    s_hf = probs[0, 0] - probs[0, 2]  # positive index 0, negative index 2
    expected_lex = s_lexicon_from_score(1.5)
    assert expected_lex == pytest.approx(0.5)
    assert compute_nlp_divergence(s_hf, expected_lex) == pytest.approx(abs(s_hf - expected_lex))
    assert compute_nlp_divergence(0.2, -0.6) == pytest.approx(0.8)
    assert np.isnan(compute_nlp_divergence(np.nan, 0.2))


def test_news_cutoff_1600_wib_rolls_to_next_verified_session():
    sessions = [date(2026, 12, 4), date(2026, 12, 7), date(2026, 12, 8)]  # Fri, Mon, Tue
    before = datetime(2026, 12, 4, 15, 59, tzinfo=WIB)
    at_cutoff = datetime(2026, 12, 4, 16, 0, tzinfo=WIB)
    after = datetime(2026, 12, 4, 16, 1, tzinfo=WIB)
    mon_morning = datetime(2026, 12, 7, 9, 0, tzinfo=WIB)
    assert map_published_to_session(before, sessions)[0] == date(2026, 12, 4)
    assert map_published_to_session(at_cutoff, sessions)[0] == date(2026, 12, 4)
    assert map_published_to_session(after, sessions)[0] == date(2026, 12, 7)
    assert map_published_to_session(mon_morning, sessions)[0] == date(2026, 12, 7)
    # UTC timestamp that is already Saturday 00:30 WIB -> next verified session Tuesday.
    late = datetime(2026, 12, 5, 0, 30, tzinfo=WIB).astimezone(timezone.utc)
    assert map_published_to_session(late, sessions)[0] == date(2026, 12, 7)
    # Beyond frozen calendar: pending, never synthetic.
    beyond = datetime(2026, 12, 8, 17, 0, tzinfo=WIB)
    session, status = map_published_to_session(beyond, sessions)
    assert session is None
    assert status.startswith("PENDING_BEYOND_FROZEN_CALENDAR")
    bad_session, bad_status = map_published_to_session("not-a-date", sessions)
    assert bad_session is None
    assert bad_status == "QUARANTINED_BAD_TIMESTAMP"


def test_sector_spillover_excludes_self_and_does_not_leak_across_sessions():
    articles = pd.DataFrame({
        "ticker": ["AAA", "AAA", "BBB", "CCC", "DDD"],
        "session_date": [date(2026, 12, 4)] * 5,
        "s_hf": [0.8, 0.4, 0.2, 0.6, -0.4],
    })
    # AAA & BBB are in Energi; CCC in Keuangan (alone); DDD no sector.
    sectors = {"AAA": "Energi", "BBB": "Energi", "CCC": "Keuangan"}
    spill, counts = assign_sector_spillover(articles, sectors)
    # AAA aggregated daily mean (0.8+0.4)/2=0.6; its only peer is BBB (0.2).
    assert spill.iloc[0] == pytest.approx(0.2)
    assert spill.iloc[1] == pytest.approx(0.2)
    # BBB sees AAA's daily mean 0.6 as its only peer.
    assert spill.iloc[2] == pytest.approx(0.6)
    # CCC is alone in Keuangan; DDD has no sector -> NaN, never zero-filled.
    assert spill.iloc[3] != spill.iloc[3]
    assert spill.iloc[4] != spill.iloc[4]
    assert counts.iloc[0] == 1
    assert counts.iloc[2] == 1
    assert counts.iloc[3] == 0
    assert counts.iloc[4] == 0
    # Self-excluded: AAA's own high score never appears in its spillover.
    assert spill.iloc[0] != pytest.approx(0.6)


def test_resolve_label_mapping_primary_and_fallback():
    primary, source = resolve_label_mapping(
        "mdhugol/indonesia-bert-sentiment-classification",
        {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"},
    )
    assert primary == {0: "positive", 1: "neutral", 2: "negative"}
    assert "README" in source
    fallback, fb_source = resolve_label_mapping(
        "indobenchmark/indobert-base-p1", {}, fallback_model=True
    )
    assert fallback == {0: "positive", 1: "neutral", 2: "negative"}
    assert "NOT trained" in fb_source


def test_evaluate_kaggle_csv_reports_missing_file_honestly(tmp_path):
    result = evaluate_kaggle_csv(tmp_path / "missing.csv", scorer=lambda texts: None)
    assert result["status"] == "UNAVAILABLE"
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    result2 = evaluate_kaggle_csv(bad, scorer=lambda texts: None)
    assert result2["status"] == "UNAVAILABLE"


# ---------------------------------------------------------------------------
# Phase 2.1 polish: stale Pink Sheet gate, zero-variance in-fold, liquidity,
# SHAP families, damped polarity & diagnostics
# ---------------------------------------------------------------------------


def test_pink_sheet_gate_drops_stale_columns_only_after_six_months():
    stale_macro = pd.DataFrame({
        "pinksheet_as_of_month": pd.to_datetime(["2024-12-01", "2024-12-01"]),
    })
    sets, gate = resolve_active_feature_sets(stale_macro, freeze_cutoff=date(2026, 12, 4))
    assert gate["months_stale_vs_cutoff"] == 24
    assert gate["gate_triggered"] is True
    assert gate["dropped_features"] == PINK_SHEET_FEATURES
    for col in PINK_SHEET_FEATURES:
        assert col not in sets["A"]
        assert col not in sets["B"]
    assert "oil_return_5d" in sets["A"]
    # Fundamental features remain only in Model B.
    assert "fcff" not in sets["A"] and "fcff" in sets["B"]

    fresh_macro = pd.DataFrame({
        "pinksheet_as_of_month": pd.to_datetime(["2026-10-01"]),
    })
    fresh_sets, fresh_gate = resolve_active_feature_sets(fresh_macro, freeze_cutoff=date(2026, 12, 4))
    assert fresh_gate["months_stale_vs_cutoff"] == 2
    assert fresh_gate["gate_triggered"] is False
    assert all(col in fresh_sets["A"] for col in MACRO_FEATURES)
    assert all(col in fresh_sets["A"] for col in TECHNICAL_FEATURES)


def test_zero_variance_drop_is_fit_strictly_on_train_fold_only():
    x_train = pd.DataFrame({
        "variable": [0.1, 0.2, 0.3, 0.4],
        "constant": [1.0, 1.0, 1.0, 1.0],
        "all_nan": [np.nan, np.nan, np.nan, np.nan],
    })
    x_test = pd.DataFrame({
        "variable": [0.5],
        "constant": [9.0],  # would vary in test, but must not influence the drop
        "all_nan": [3.0],
    })
    kept, dropped = drop_zero_variance_train_features(
        x_train, ["variable", "constant", "all_nan", "missing_col"]
    )
    assert kept == ["variable"]
    assert dropped == ["constant", "all_nan", "missing_col"]
    # Test column variation never rescues a train-constant feature.
    assert x_test["constant"].nunique() == 1


def test_liquidity_filter_is_point_in_time_and_uses_trailing_20_sessions():
    sessions = list(pd.date_range("2026-01-05", periods=25, freq="B"))
    rows = []
    for idx, ts in enumerate(sessions):
        rows.append({
            "ticker": "LOWPX", "trading_date": ts, "session_idx": idx,
            "close": 50.0, "volume": 100_000_000.0,  # rich traded value but cheap price
        })
        rows.append({
            "ticker": "THIN", "trading_date": ts, "session_idx": idx,
            "close": 200.0, "volume": 1000.0,  # traded value 200k < 500M
        })
        # LIQ: 20 first sessions at 200k value, then huge spike only at idx >= 22.
        volume = 2_500_000.0 if idx >= 22 else 1000.0
        rows.append({
            "ticker": "LIQ", "trading_date": ts, "session_idx": idx,
            "close": 200.0, "volume": volume,
        })
        # LIQH: consistently >= 500M from the very first session.
        rows.append({
            "ticker": "LIQH", "trading_date": ts, "session_idx": idx,
            "close": 200.0, "volume": 2_500_000.0,
        })
        # LIQ_SPIKE: huge volume only at the future session 22+, never before.
        volume_spike = 5_000_000.0 if idx >= 22 else 1000.0
        rows.append({
            "ticker": "LIQ_SPIKE", "trading_date": ts, "session_idx": idx,
            "close": 200.0, "volume": volume_spike,
        })
    frame = pd.DataFrame(rows)
    out = add_liquidity_filter(frame, sessions)
    assert len(out) == len(frame)
    by_key = out.set_index(["ticker", "session_idx"])
    # Trailing 20-session window requires 20 observations: idx 18 has 19, idx 19 has 20.
    assert pd.isna(by_key.loc[("LIQH", 18), "median_traded_value_20d"])
    assert by_key.loc[("LIQH", 18), "is_liquid_t"] == False  # noqa: E712
    assert by_key.loc[("LIQH", 19), "is_liquid_t"] == True  # noqa: E712
    assert by_key.loc[("LIQH", 19), "median_traded_value_20d"] == pytest.approx(
        LIQUID_MIN_MEDIAN_TRADED_VALUE_IDR
    )
    # Price gate: LOWPX never liquid regardless of traded value.
    assert not out.loc[out["ticker"] == "LOWPX", "is_liquid_t"].any()
    assert LIQUID_MIN_CLOSE_IDR == 100.0
    # THIN fails traded-value gate.
    assert not out.loc[out["ticker"] == "THIN", "is_liquid_t"].any()
    # Point-in-time: LIQ_SPIKE at idx 21 has 19 low + 2 high? window covers 2..21 all low.
    # Session 22 includes its own spike but median over 20 sessions (3..22) is still low.
    assert by_key.loc[("LIQ_SPIKE", 21), "is_liquid_t"] == False  # noqa: E712
    assert by_key.loc[("LIQ_SPIKE", 22), "is_liquid_t"] == False  # noqa: E712
    # Future spikes (idx >= 22) must never affect earlier masks.
    assert by_key.loc[("LIQ_SPIKE", 21), "median_traded_value_20d"] == pytest.approx(200.0 * 1000.0)
    # LIQ becomes liquid only once >=11 of its trailing 20 sessions are high value.
    assert by_key.loc[("LIQ", 22), "is_liquid_t"] == False  # noqa: E712
    assert by_key.loc[("LIQ", 24), "is_liquid_t"] == False  # 3 spikes < 11 -> median still low


def test_shap_family_summary_totals_and_top_fundamentals():
    mean_abs = {
        "return_1d": 0.05,
        "close_to_sma_200": 0.03,
        "jkse_return_5d": 0.04,
        "oil_return_5d": 0.02,
    }
    for i, feature in enumerate(FUNDAMENTAL_FEATURES):
        mean_abs[feature] = 0.001 * (i + 1)
    summary = summarize_shap_families(
        mean_abs,
        technical_features=[c for c in TECHNICAL_FEATURES],
        macro_features=[c for c in MACRO_FEATURES if c in mean_abs],
        fundamental_features=FUNDAMENTAL_FEATURES,
    )
    assert summary["total_mean_abs_shap"] == pytest.approx(sum(mean_abs.values()))
    shares = [info["share"] for info in summary["families"].values()]
    assert sum(shares) == pytest.approx(1.0)
    assert summary["families"]["Technical"]["n_features"] == 2
    assert summary["families"]["Macro"]["n_features"] == 2
    assert summary["families"]["Fundamentals_5Pillar"]["n_features"] == len(FUNDAMENTAL_FEATURES)
    assert set(summary["fundamental_pillars"]) == {
        "profitability", "cash_flow", "solvency", "growth", "valuation",
    }
    top5 = summary["top5_fundamental_features"]
    assert len(top5) == 5
    assert top5[0]["feature"] == FUNDAMENTAL_FEATURES[-1]
    assert [item["mean_abs_shap"] for item in top5] == sorted(
        [item["mean_abs_shap"] for item in top5], reverse=True
    )


def test_config_defaults_match_memory_stable_run_and_cli():
    cfg = TrainConfig()
    assert cfg.n_folds == N_FOLDS == 3
    assert cfg.rf_trees == RF_TREES == 50
    args = build_track1_parser().parse_args([])
    assert args.n_folds == 3
    assert args.rf_trees == 50
    # Track 2 CLI alias for local Kaggle CSV.
    args_t2 = build_track2_parser().parse_args(["--kaggle-csv", "cnbc.csv"])
    assert args_t2.eval_kaggle_csv == Path("cnbc.csv")


def test_s_hf_damped_formula_and_divergence():
    p_pos, p_neu, p_neg = 0.8, 0.1, 0.1
    expected = (p_pos - p_neg) / (1.0 - p_neu + 0.05)
    assert compute_s_hf_damped(p_pos, p_neg, p_neu) == pytest.approx(expected)
    arr = compute_s_hf_damped(
        np.array([p_pos, 0.0, np.nan]),
        np.array([p_neg, 0.0, 0.1]),
        np.array([p_neu, 1.0, 0.9]),
    )
    assert arr.shape == (3,)
    assert arr[0] == pytest.approx(expected)
    assert arr[1] == pytest.approx(0.0)
    assert np.isnan(arr[2])
    assert compute_nlp_divergence(arr[0], 0.2) == pytest.approx(abs(expected - 0.2))
    # High neutral probability compresses raw s_hf; damping lifts magnitude.
    compressed = compute_s_hf_damped(0.03, 0.02, 0.95)
    assert abs(compressed) > abs(0.03 - 0.02)


def test_deterministic_three_sentence_polarity_cases():
    cases = [
        ("Laba emiten melonjak positif", np.array([[3.0, 0.0, -2.0]]), 0, "positive"),
        ("Perusahaan melaporkan hasil netral", np.array([[0.0, 3.0, 0.0]]), 1, "neutral"),
        ("Rugi besar membebani emiten", np.array([[-2.0, 0.0, 3.0]]), 2, "negative"),
    ]
    first_pass = []
    for sentence, logits, expected_index, expected_label in cases:
        probs = softmax_rows(logits)
        assert probs.shape == (1, 3)
        assert probs.sum() == pytest.approx(1.0)
        assert int(probs.argmax(axis=1)[0]) == expected_index
        s_hf = float(probs[0, 0] - probs[0, 2])
        s_hf_damped = compute_s_hf_damped(probs[0, 0], probs[0, 2], probs[0, 1])
        if expected_label == "positive":
            assert s_hf > 0 and s_hf_damped > 0
        elif expected_label == "negative":
            assert s_hf < 0 and s_hf_damped < 0
        else:
            assert s_hf == pytest.approx(0.0) and s_hf_damped == pytest.approx(0.0)
        first_pass.append((sentence, round(float(s_hf), 8), round(float(s_hf_damped), 8), expected_label))
    # Deterministic repeat run yields identical values.
    second_pass = []
    for sentence, logits, _, expected_label in cases:
        probs = softmax_rows(logits)
        second_pass.append((
            sentence,
            round(float(probs[0, 0] - probs[0, 2]), 8),
            round(float(compute_s_hf_damped(probs[0, 0], probs[0, 2], probs[0, 1])), 8),
            expected_label,
        ))
    assert first_pass == second_pass


def test_neutral_diagnostics_records_oecd_case_and_quantiles():
    news = pd.DataFrame({
        "article_id": ["a1", "a2"],
        "title": [
            'OECD Ramal Ekonomi Dunia Tumbuh 3,2%-Waspada Ada 3 "Bom Waktu"',
            "Harga pangan naik",
        ],
    })
    scored = pd.DataFrame({
        "article_id": ["a1", "a2"],
        "published_at": ["2026-12-04 19:20:00+07:00", "2026-12-04 20:00:00+07:00"],
        "source": ["CNBC Indonesia", "Detik"],
        "p_positive": [0.003874, 0.02],
        "p_neutral": [0.23479, 0.96],
        "p_negative": [0.761336, 0.02],
        "s_lexicon": [0.333333, 0.5],
        "s_hf": [-0.757462, 0.0],
        "s_hf_damped": [-0.757462 / (1 - 0.23479 + 0.05), 0.0],
        "nlp_divergence": [1.090795, 0.5],
        "nlp_divergence_damped": [abs(-0.757462 / (1 - 0.23479 + 0.05) - 0.333333), 0.5],
    })
    diag = build_neutral_diagnostics(scored, news)
    assert diag["mean_p_neutral"] == pytest.approx((0.23479 + 0.96) / 2, abs=1e-6)
    assert diag["median_s_hf"] == pytest.approx((-0.757462 + 0.0) / 2, abs=1e-6)
    assert set(diag["s_hf_damped_quantiles"]) == {"p01", "p05", "p25", "p50", "p75", "p95", "p99"}
    assert diag["oecd_bom_waktu_case"] is not None
    assert "OECD" in diag["oecd_bom_waktu_case"]["headline"]
    assert diag["oecd_bom_waktu_case"]["s_hf"] == pytest.approx(-0.757462)
    assert diag["oecd_bom_waktu_case"]["p_neutral"] == pytest.approx(0.23479)
    assert diag["oecd_bom_waktu_case"]["s_hf_damped"] != pytest.approx(-0.757462)
