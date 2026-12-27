"""Tests for the Phase 3 grounded research memo agent and API route."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from app.schemas.agent_memo import (
    AgentMemoRequest,
    AgentMemoResponse,
    CORE_FUNDAMENTAL_FIELDS,
    FundamentalsAnnual,
    INSUFFICIENT_EVIDENCE,
    MemoGuardrailError,
    ModelOutput,
    SentimentDualNlp,
    ShapSummary,
    contains_nominal_price_target,
    has_fundamentals_available,
    has_sentiment_signals,
    payload_path_exists,
    requires_insufficient_evidence,
    requires_low_liquidity_caveat,
    requires_mdhugol_caveat,
    validate_cited_keys,
    validate_memo_against_request,
)
from ml.agent.deepseek_memo import (
    DEFAULT_DATA_ROOT,
    build_request_from_artifacts,
    build_showcase_requests,
    generate_memo,
    main as memo_main,
)
from tests.test_market_data import _build_frames


FULL_THESIS = (
    "Model B LightGBM: prob_outperform_5d=0.6200; "
    "expected_excess_return_5d=0.0140; ROE tahunan 0.1340."
)
SURVIVORSHIP_RISK = (
    "Survivorship bias: universe 917 ticker aktif tidak memuat 64 saham "
    "delisted (master-only); hasil tidak mewakili universe penuh."
)
LIQUIDITY_RISK = (
    "LOW_LIQUIDITY_CAVEAT: liquid_subuniverse memakai filter point-in-time "
    "close >= 100 IDR dan median traded value 20 sesi >= 500 juta IDR."
)
MDHUGOL_RISK = (
    "mdhugol neutral compression: mean_p_neutral=0.9504; mayoritas headline "
    "dinilai netral sehingga wajib dibaca bersama s_hf_damped."
)

HAS_SHOWCASE_ARTIFACTS = all(
    path.is_file()
    for path in (
        DEFAULT_DATA_ROOT / "active.json",
        DEFAULT_DATA_ROOT
        / "generations"
        / "task125_universe_20261204"
        / "base_dataset.parquet",
        DEFAULT_DATA_ROOT / "fundamentals" / "fundamental_features.parquet",
        DEFAULT_DATA_ROOT / "sentiment" / "dual_nlp_scores.parquet",
        DEFAULT_DATA_ROOT / "models" / "lgbm_v1" / "ablation_metrics.json",
        DEFAULT_DATA_ROOT / "sentiment" / "hf_model_card.json",
    )
)


def make_request(
    *,
    ticker: str = "TLKM",
    universe_slice: str = "liquid_subuniverse",
    include_model: bool = True,
    include_fundamentals: bool = True,
    include_sentiment: bool = True,
    prob: Optional[float] = 0.62,
    excess: Optional[float] = 0.014,
    roe: Optional[float] = 0.134,
    regime_flag: Optional[str] = "LIQUID_SUBUNIVERSE",
    s_hf_damped: Optional[float] = 0.05,
) -> AgentMemoRequest:
    model_output = (
        ModelOutput(
            model_name="B_LightGBM",
            prob_outperform_5d=prob,
            expected_excess_return_5d=excess,
            rank_ic_context=0.0171,
            regime_flag=regime_flag,
        )
        if include_model
        else None
    )
    fundamentals = (
        FundamentalsAnnual(
            period_end=date(2025, 12, 31),
            effective_date=date(2026, 3, 31),
            fcff=4.2e13,
            roe=roe,
            debt_to_equity=0.578,
            interest_coverage=6.55,
            missing_fields=[],
        )
        if include_fundamentals
        else None
    )
    sentiment = (
        SentimentDualNlp(
            s_lexicon=0.0,
            s_hf=-0.0018,
            s_hf_damped=s_hf_damped,
            nlp_divergence=0.0018,
            nlp_divergence_damped=0.033,
            mean_p_neutral_warning=0.9504,
            pending_future_session_count=1,
        )
        if include_sentiment
        else None
    )
    return AgentMemoRequest(
        ticker=ticker,
        as_of_date=date(2026, 12, 4),
        universe_slice=universe_slice,
        model_output=model_output,
        shap_summary=ShapSummary(
            family_shares={"Technical": 0.446, "Macro": 0.305},
            top_features=["revenue_growth", "roe_sector_z"],
        ),
        fundamentals_annual=fundamentals,
        sentiment_dual_nlp=sentiment,
    )


def make_response(
    request: AgentMemoRequest,
    *,
    stance: str = "HOLD",
    thesis_bullets: Optional[List[str]] = None,
    key_risks: Optional[List[str]] = None,
    cited_keys: Optional[List[str]] = None,
    provider: str = "deepseek",
    fallback_used: bool = False,
) -> AgentMemoResponse:
    if thesis_bullets is None:
        thesis_bullets = (
            [] if stance == INSUFFICIENT_EVIDENCE else [FULL_THESIS]
        )
    if key_risks is None:
        key_risks = [SURVIVORSHIP_RISK, LIQUIDITY_RISK, MDHUGOL_RISK]
    if cited_keys is None:
        cited_keys = ["model_output.model_name"]
    return AgentMemoResponse(
        ticker=request.ticker,
        as_of_date=request.as_of_date,
        stance=stance,
        thesis_bullets=thesis_bullets,
        key_risks=key_risks,
        cited_keys=cited_keys,
        provider=provider,
        fallback_used=fallback_used,
    )


class _FakeResponse:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Dict[str, Any]:
        return self._payload


class _FakeClient:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: List[Dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
    ) -> _FakeResponse:
        self.calls.append(
            {"url": url, "headers": headers, "json": json}
        )
        if isinstance(self.result, Exception):
            raise self.result
        return _FakeResponse(self.result)


def _chat_payload(
    payload: Dict[str, Any], *, fenced: bool = False
) -> Dict[str, Any]:
    content = json.dumps(payload, ensure_ascii=False)
    if fenced:
        content = f"```json\n{content}\n```"
    return {"choices": [{"message": {"content": content}}]}


def _llm_payload(
    request: AgentMemoRequest, **overrides: Any
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ticker": request.ticker,
        "as_of_date": request.as_of_date.isoformat(),
        "stance": "HOLD",
        "thesis_bullets": [FULL_THESIS],
        "key_risks": [LIQUIDITY_RISK, MDHUGOL_RISK, SURVIVORSHIP_RISK],
        "cited_keys": [
            "model_output.prob_outperform_5d",
            "model_output.expected_excess_return_5d",
            "fundamentals_annual.roe",
            "sentiment_dual_nlp.s_hf_damped",
        ],
        "disclaimer": "Riset edukatif read-only; bukan nasihat investasi.",
        "provider": "deepseek",
        "fallback_used": False,
    }
    payload.update(overrides)
    return payload


def test_request_schema_validates_dates_constraints_and_top_features():
    request = make_request(ticker="tlkm")
    assert request.ticker == "TLKM"
    assert request.as_of_date == date(2026, 12, 4)
    assert request.universe_slice == "liquid_subuniverse"
    assert request.constraints.no_price_target is True
    assert request.constraints.idx_fees_bps.buy == 15
    assert request.constraints.idx_fees_bps.sell == 25
    assert request.constraints.lot_size == 100

    base = request.model_dump(mode="json")

    def reject(mutator: Any) -> None:
        payload = json.loads(json.dumps(base))
        mutator(payload)
        with pytest.raises(ValidationError):
            AgentMemoRequest.model_validate(payload)

    reject(lambda p: p.update({"as_of_date": "2026-12-05"}))
    reject(lambda p: p.update({"ticker": "BAD TICKER"}))
    reject(lambda p: p.update({"unknown_field": "x"}))
    reject(lambda p: p["constraints"].update({"no_price_target": False}))
    reject(lambda p: p["constraints"]["idx_fees_bps"].update({"buy": 20}))
    reject(lambda p: p["constraints"]["idx_fees_bps"].update({"sell": 10}))
    reject(lambda p: p["constraints"].update({"lot_size": 1}))
    reject(
        lambda p: p["shap_summary"].update(
            {"top_features": ["a", "b", "c", "d", "e", "f"]}
        )
    )
    reject(
        lambda p: p["fundamentals_annual"].update(
            {"effective_date": "2026-12-05"}
        )
    )


def test_request_schema_rejects_non_finite_probability():
    with pytest.raises(ValidationError):
        make_request(prob=float("nan"))


@pytest.mark.parametrize(
    "text",
    [
        "Price target TLKM Rp 2.500 per saham.",
        "target harga 2500 untuk TLKM.",
        "Harga target IDR 123.",
        "TP 1200 dalam 5 hari.",
    ],
)
def test_response_schema_rejects_price_target_text(text: str):
    request = make_request()
    with pytest.raises(ValidationError):
        make_response(request, thesis_bullets=[text])
    with pytest.raises(ValidationError):
        make_response(
            request, key_risks=[text, SURVIVORSHIP_RISK]
        )


def test_response_schema_validates_shape_and_provider_consistency():
    request = make_request()
    memo = make_response(request)
    assert "bukan nasihat investasi" in memo.disclaimer.lower()
    assert contains_nominal_price_target(memo.disclaimer) is False
    assert contains_nominal_price_target("tanpa target harga nominal") is False

    with pytest.raises(ValidationError):
        make_response(
            request, thesis_bullets=["a", "b", "c", "d"]
        )
    with pytest.raises(ValidationError):
        make_response(request, cited_keys=[])
    with pytest.raises(ValidationError):
        make_response(request, key_risks=[])
    with pytest.raises(ValidationError):
        make_response(request, stance="HOLD", thesis_bullets=[])
    with pytest.raises(ValidationError):
        make_response(
            request,
            stance=INSUFFICIENT_EVIDENCE,
            thesis_bullets=[FULL_THESIS],
        )
    with pytest.raises(ValidationError):
        make_response(
            request,
            provider="deterministic_fallback",
            fallback_used=False,
        )
    with pytest.raises(ValidationError):
        make_response(
            request, provider="deepseek", fallback_used=True
        )


def test_cited_keys_must_exist_in_request_payload():
    request = make_request()
    valid = [
        "ticker",
        "model_output.model_name",
        "shap_summary.family_shares.Technical",
        "shap_summary.top_features.0",
        "fundamentals_annual.fcff",
        "sentiment_dual_nlp.s_hf_damped",
        "constraints.idx_fees_bps.buy",
    ]
    validate_cited_keys(request, valid)
    payload = request.model_dump(mode="json")
    assert all(payload_path_exists(payload, key) for key in valid)

    for bad in (
        "model_output.fabricated_metric",
        "fundamentals_annual.fcff.0",
        "shap_summary.top_features.9",
        "constraints.no_price_target.value",
        ".ticker",
        "",
    ):
        assert payload_path_exists(payload, bad) is False
        with pytest.raises(MemoGuardrailError):
            validate_cited_keys(request, [bad])


def test_validate_memo_against_request_enforces_grounding_and_risks():
    request = make_request()
    good = make_response(request)
    assert validate_memo_against_request(request, good) is good

    wrong_ticker = make_response(make_request(ticker="BBCA"))
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(request, wrong_ticker)

    wrong_date = make_response(request).model_copy(
        update={"as_of_date": date(2026, 12, 3)}
    )
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(request, wrong_date)

    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(
            request,
            make_response(
                request, key_risks=[LIQUIDITY_RISK, MDHUGOL_RISK]
            ),
        )
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(
            request,
            make_response(
                request, key_risks=[SURVIVORSHIP_RISK, MDHUGOL_RISK]
            ),
        )
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(
            request,
            make_response(
                request, key_risks=[SURVIVORSHIP_RISK, LIQUIDITY_RISK]
            ),
        )
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(
            request,
            make_response(
                request,
                cited_keys=["model_output.fabricated_metric"],
            ),
        )

    forced_request = make_request(include_model=False)
    forced_ok = make_response(
        forced_request,
        stance=INSUFFICIENT_EVIDENCE,
        thesis_bullets=[],
        key_risks=[SURVIVORSHIP_RISK, LIQUIDITY_RISK, MDHUGOL_RISK],
        cited_keys=["model_output"],
    )
    assert (
        validate_memo_against_request(forced_request, forced_ok)
        is forced_ok
    )
    with pytest.raises(MemoGuardrailError):
        validate_memo_against_request(
            forced_request, make_response(forced_request)
        )


def test_deterministic_fallback_full_context_is_grounded():
    request = make_request()
    memo = generate_memo(request, force_dry_run=True)

    assert memo.ticker == "TLKM"
    assert memo.as_of_date == date(2026, 12, 4)
    assert memo.stance == "BUY_RESEARCH"
    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    assert 1 <= len(memo.thesis_bullets) <= 3

    payload = request.model_dump(mode="json")
    assert memo.cited_keys
    assert all(payload_path_exists(payload, key) for key in memo.cited_keys)
    validate_cited_keys(request, memo.cited_keys)
    validate_memo_against_request(request, memo)

    bullets_text = " ".join(memo.thesis_bullets)
    assert "roe=" in bullets_text
    assert "rank_ic_context=0.0171" in bullets_text

    risks_lower = " ".join(memo.key_risks).lower()
    assert "survivorship" in risks_lower and "64" in risks_lower
    assert "liquid_subuniverse" in risks_lower
    assert "low_liquidity_caveat" in risks_lower
    assert "0.0006" in risks_lower and "1.6422" in risks_lower
    assert "0.2193" in risks_lower and "2.2597" in risks_lower
    assert "mdhugol" in risks_lower and "neutral" in risks_lower
    assert "mean_p_neutral=0.9504" in risks_lower
    assert "bukan nasihat investasi" in memo.disclaimer.lower()

    texts = [*memo.thesis_bullets, *memo.key_risks]
    assert all(
        not contains_nominal_price_target(text) for text in texts
    )


def test_deterministic_stance_avoid_hold_and_sentiment_only():
    avoid_request = make_request(roe=-0.531)
    avoid_memo = generate_memo(avoid_request, force_dry_run=True)
    assert avoid_memo.stance == "AVOID"
    assert avoid_memo.provider == "deterministic_fallback"

    hold_request = make_request(
        universe_slice="all_active",
        regime_flag="NORMAL",
        include_sentiment=False,
        prob=None,
        excess=None,
        roe=0.134,
    )
    hold_memo = generate_memo(hold_request, force_dry_run=True)
    assert hold_memo.stance == "HOLD"
    assert len(hold_memo.thesis_bullets) == 2
    hold_risks = " ".join(hold_memo.key_risks).lower()
    assert "survivorship" in hold_risks and "64" in hold_risks
    assert "mdhugol" not in hold_risks
    assert requires_mdhugol_caveat(hold_request) is False

    sentiment_request = make_request(
        universe_slice="all_active",
        regime_flag="NORMAL",
        include_fundamentals=False,
        prob=None,
        excess=None,
    )
    assert has_fundamentals_available(sentiment_request) is False
    assert has_sentiment_signals(sentiment_request) is True
    assert requires_mdhugol_caveat(sentiment_request) is True
    sentiment_memo = generate_memo(sentiment_request, force_dry_run=True)
    assert sentiment_memo.stance == "HOLD"
    assert sentiment_memo.fallback_used is True
    assert "mdhugol" in " ".join(sentiment_memo.key_risks).lower()
    assert len(sentiment_memo.thesis_bullets) == 2
    validate_cited_keys(sentiment_request, sentiment_memo.cited_keys)


def test_insufficient_evidence_when_model_absent():
    request = make_request(include_model=False)
    assert requires_insufficient_evidence(request) is True
    memo = generate_memo(request, force_dry_run=True)

    assert memo.stance == INSUFFICIENT_EVIDENCE
    assert memo.thesis_bullets == []
    assert memo.cited_keys
    assert "model_output" in memo.cited_keys
    validate_cited_keys(request, memo.cited_keys)
    validate_memo_against_request(request, memo)

    risks_lower = " ".join(memo.key_risks).lower()
    assert "insufficient_evidence" in risks_lower
    assert "model_output absen" in risks_lower
    assert "survivorship" in risks_lower and "64" in risks_lower
    assert "liquid_subuniverse" in risks_lower
    assert "mdhugol" in risks_lower and "neutral" in risks_lower


def test_insufficient_evidence_when_both_fundamentals_and_sentiment_missing():
    request = AgentMemoRequest(
        ticker="BAPI",
        as_of_date=date(2026, 12, 4),
        universe_slice="all_active",
        model_output=ModelOutput(
            model_name="B_LightGBM",
            rank_ic_context=0.0365,
            regime_flag="LOW_LIQUIDITY_MICROCAP",
        ),
        shap_summary=ShapSummary(
            family_shares={"Technical": 0.446},
            top_features=["revenue_growth"],
        ),
        fundamentals_annual=FundamentalsAnnual(
            missing_fields=list(CORE_FUNDAMENTAL_FIELDS)
        ),
        sentiment_dual_nlp=None,
    )
    assert has_fundamentals_available(request) is False
    assert has_sentiment_signals(request) is False
    assert requires_insufficient_evidence(request) is True
    assert requires_low_liquidity_caveat(request) is True

    memo = generate_memo(request, force_dry_run=True)
    assert memo.stance == INSUFFICIENT_EVIDENCE
    assert memo.thesis_bullets == []
    assert "fundamentals_annual.missing_fields" in memo.cited_keys
    assert "sentiment_dual_nlp" in memo.cited_keys
    validate_cited_keys(request, memo.cited_keys)
    validate_memo_against_request(request, memo)

    risks_lower = " ".join(memo.key_risks).lower()
    assert "insufficient_evidence" in risks_lower
    assert "fundamentals_annual" in risks_lower
    assert "sentiment_dual_nlp" in risks_lower
    assert "low_liquidity_caveat" in risks_lower
    assert "mdhugol" not in risks_lower
    assert "survivorship" in risks_lower and "64" in risks_lower


def test_build_request_from_artifacts_quarantines_pending_sentiment(
    tmp_path: Path,
):
    data_root = tmp_path / "data"
    generation_dir = data_root / "generations" / "test_generation"
    fundamentals_dir = data_root / "fundamentals"
    sentiment_dir = data_root / "sentiment"
    models_dir = data_root / "models" / "lgbm_v1"
    for directory in (
        generation_dir,
        fundamentals_dir,
        sentiment_dir,
        models_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    (data_root / "active.json").write_text(
        json.dumps({"generation": "generations/test_generation"}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "ticker": "PEND",
                "trading_date": pd.Timestamp("2026-12-04"),
                "close": 2000.0,
                "volume": 1_000_000,
            }
        ]
    ).to_parquet(
        generation_dir / "base_dataset.parquet", index=False
    )
    pd.DataFrame(
        [
            {
                "ticker": "PEND",
                "period_type": "annual",
                "period_end_date": "2025-12-31",
                "effective_date": "2026-03-31",
                "fcff": 1.0e10,
                "roe": 0.15,
                "debt_to_equity": 0.5,
                "interest_coverage": 5.0,
            }
        ]
    ).to_parquet(
        fundamentals_dir / "fundamental_features.parquet", index=False
    )
    pd.DataFrame(
        [
            {
                "ticker": "PEND",
                "published_at": "2026-12-04 21:32:00+07:00",
                "session_date": None,
                "session_mapping_status": (
                    "PENDING_BEYOND_FROZEN_CALENDAR"
                    "(candidate=2026-12-05)"
                ),
                "s_lexicon": 0.0,
                "s_hf": -0.001786981551742162,
                "s_hf_damped": -0.03337561640498828,
                "nlp_divergence": 0.001786981551742162,
                "nlp_divergence_damped": 0.03337561640498828,
            },
            {
                "ticker": "PEND",
                "published_at": "2026-12-04 22:00:00+07:00",
                "session_date": None,
                "session_mapping_status": "PENDING_FUTURE_SESSION",
                "s_lexicon": 0.123456,
                "s_hf": 0.234567,
                "s_hf_damped": 0.345678,
                "nlp_divergence": 0.456789,
                "nlp_divergence_damped": 0.567891,
            },
        ]
    ).to_parquet(
        sentiment_dir / "dual_nlp_scores.parquet", index=False
    )
    (sentiment_dir / "hf_model_card.json").write_text(
        json.dumps(
            {
                "model_id": (
                    "mdhugol/indonesia-bert-sentiment-classification"
                ),
                "mean_p_neutral": 0.950413,
            }
        ),
        encoding="utf-8",
    )
    (models_dir / "ablation_metrics.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "combo": "B_LightGBM",
                        "slices": {
                            "liquid_subuniverse": {
                                "pooled_classification": {
                                    "rank_ic_mean": (
                                        0.017094393090769794
                                    )
                                }
                            }
                        },
                    }
                ],
                "shap_family_summary": {
                    "families": {
                        "Technical": {"share": 0.4459711438661791}
                    },
                    "top5_fundamental_features": [
                        {"feature": "revenue_growth"}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    request = build_request_from_artifacts(
        "PEND",
        data_root=data_root,
        as_of_date=date(2026, 12, 4),
    )
    sentiment = request.sentiment_dual_nlp
    assert sentiment is not None
    assert sentiment.pending_future_session_count == 2
    assert sentiment.s_lexicon is None
    assert sentiment.s_hf is None
    assert sentiment.s_hf_damped is None
    assert sentiment.nlp_divergence is None
    assert sentiment.nlp_divergence_damped is None
    assert sentiment.mean_p_neutral_warning == pytest.approx(0.950413)
    assert has_sentiment_signals(request) is False
    assert has_fundamentals_available(request) is True
    assert requires_insufficient_evidence(request) is False

    memo = generate_memo(request, force_dry_run=True)
    assert memo.stance == "HOLD"
    assert memo.provider == "deterministic_fallback"
    bullet_text = " ".join(memo.thesis_bullets)
    assert "0 active sentiment rows" in bullet_text
    assert "post-cutoff" in bullet_text
    assert "pending_future_session_count=2" in bullet_text
    for leaked in (
        "-0.033376",
        "-0.001787",
        "0.033376",
        "0.001787",
        "0.123456",
        "0.234567",
        "0.345678",
        "0.456789",
        "0.567891",
    ):
        assert leaked not in bullet_text

    risks_lower = " ".join(memo.key_risks).lower()
    assert "low_liquidity_caveat" in risks_lower
    assert "0.0006" in risks_lower and "1.6422" in risks_lower
    assert "0.2193" in risks_lower and "2.2597" in risks_lower
    assert "mdhugol" in risks_lower and "neutral" in risks_lower
    validate_memo_against_request(request, memo)


def test_mocked_deepseek_success_is_grounded_and_uses_env_config(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    secret = "unit-test-secret-key"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.test/v1/")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-test-model")
    request = make_request()
    payload = _llm_payload(request)
    fake_client = _FakeClient(_chat_payload(payload, fenced=True))

    with caplog.at_level("INFO"):
        memo = generate_memo(request, http_client=fake_client)

    assert memo.provider == "deepseek"
    assert memo.fallback_used is False
    assert memo.stance == "HOLD"
    assert memo.thesis_bullets == payload["thesis_bullets"]
    assert memo.cited_keys == payload["cited_keys"]
    validate_memo_against_request(request, memo)

    assert len(fake_client.calls) == 1
    call = fake_client.calls[0]
    assert call["url"] == (
        "https://api.deepseek.test/v1/chat/completions"
    )
    assert call["headers"]["Authorization"] == f"Bearer {secret}"
    assert call["json"]["model"] == "deepseek-test-model"
    assert call["json"]["temperature"] == 0.0
    assert call["json"]["response_format"] == {"type": "json_object"}

    system_prompt = call["json"]["messages"][0]["content"]
    user_payload = json.loads(call["json"]["messages"][1]["content"])
    assert "cited_keys" in system_prompt
    assert "DILARANG" in system_prompt
    assert user_payload["ticker"] == "TLKM"
    assert user_payload["constraints"]["no_price_target"] is True

    dumped = json.dumps(memo.model_dump(mode="json"), ensure_ascii=False)
    assert secret not in dumped
    assert secret not in caplog.text


def test_deepseek_default_endpoint_and_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    request = make_request()
    fake_client = _FakeClient(
        _chat_payload(_llm_payload(request))
    )

    memo = generate_memo(request, http_client=fake_client)

    assert memo.provider == "deepseek"
    assert memo.fallback_used is False
    call = fake_client.calls[0]
    assert call["url"] == "https://api.deepseek.com/chat/completions"
    assert call["json"]["model"] == "deepseek-chat"


def test_missing_api_key_uses_deterministic_fallback_without_http(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    request = make_request()
    fake_client = _FakeClient(
        RuntimeError("HTTP client must not be called")
    )

    memo = generate_memo(request, http_client=fake_client)

    assert fake_client.calls == []
    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    assert memo.stance == "BUY_RESEARCH"
    assert memo.cited_keys


def test_dry_run_ignores_key_and_never_calls_http(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()
    fake_client = _FakeClient(
        RuntimeError("HTTP client must not be called")
    )

    memo = generate_memo(
        request, http_client=fake_client, force_dry_run=True
    )

    assert fake_client.calls == []
    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True


def test_deepseek_timeout_falls_back_without_leaking_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    secret = "unit-test-secret-key"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.test/v1/")
    request = make_request()
    fake_client = _FakeClient(
        httpx.TimeoutException("simulated timeout")
    )

    with caplog.at_level("WARNING"):
        memo = generate_memo(
            request, http_client=fake_client, timeout=0.01
        )

    assert fake_client.calls
    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    assert memo.stance == "BUY_RESEARCH"
    assert "TimeoutException" in caplog.text
    assert secret not in caplog.text
    assert secret not in json.dumps(
        memo.model_dump(mode="json"), ensure_ascii=False
    )


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"message": {"content": "{not valid json"}}]},
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"unexpected": True})
                    }
                }
            ]
        },
        {"choices": []},
        "invalid-body",
    ],
)
def test_deepseek_malformed_or_invalid_response_falls_back(
    monkeypatch: pytest.MonkeyPatch, response: Any
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()
    fake_client = _FakeClient(response)

    memo = generate_memo(request, http_client=fake_client)

    assert fake_client.calls
    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    assert memo.stance == "BUY_RESEARCH"
    assert memo.thesis_bullets


def test_deepseek_hallucinated_citation_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()
    bad_payload = _llm_payload(
        request,
        cited_keys=[
            "model_output.fabricated_signal",
            "fundamentals_annual.fcff",
        ],
    )
    fake_client = _FakeClient(_chat_payload(bad_payload))

    with caplog.at_level("WARNING"):
        memo = generate_memo(request, http_client=fake_client)

    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    assert "model_output.fabricated_signal" not in memo.cited_keys
    assert "fundamentals_annual.fcff" in memo.cited_keys
    validate_cited_keys(request, memo.cited_keys)
    assert "MemoGuardrailError" in caplog.text


def test_deepseek_nominal_price_target_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()
    bad_payload = _llm_payload(
        request,
        thesis_bullets=["Price target TLKM Rp 2.500 dalam 5 sesi."],
    )
    fake_client = _FakeClient(_chat_payload(bad_payload))

    memo = generate_memo(request, http_client=fake_client)

    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    dumped = json.dumps(
        memo.model_dump(mode="json"), ensure_ascii=False
    )
    assert "Rp 2.500" not in dumped
    assert "Price target" not in dumped


@pytest.mark.parametrize(
    "risks",
    [
        [LIQUIDITY_RISK, MDHUGOL_RISK],
        [SURVIVORSHIP_RISK, MDHUGOL_RISK],
        [SURVIVORSHIP_RISK, LIQUIDITY_RISK],
    ],
)
def test_deepseek_missing_mandatory_risk_falls_back(
    monkeypatch: pytest.MonkeyPatch, risks: List[str]
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()
    bad_payload = _llm_payload(request, key_risks=risks)
    fake_client = _FakeClient(_chat_payload(bad_payload))

    memo = generate_memo(request, http_client=fake_client)

    assert memo.provider == "deterministic_fallback"
    assert memo.fallback_used is True
    risks_lower = " ".join(memo.key_risks).lower()
    assert "survivorship" in risks_lower and "64" in risks_lower
    assert "low_liquidity_caveat" in risks_lower
    assert "mdhugol" in risks_lower


def test_deepseek_wrong_ticker_or_forbidden_evidence_rule_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    request = make_request()

    wrong_ticker = _llm_payload(request, ticker="BBCA")
    memo_wrong = generate_memo(
        request,
        http_client=_FakeClient(_chat_payload(wrong_ticker)),
    )
    assert memo_wrong.provider == "deterministic_fallback"
    assert memo_wrong.ticker == "TLKM"

    forced_request = make_request(include_model=False)
    wrong_stance = _llm_payload(
        forced_request,
        stance="HOLD",
        thesis_bullets=[FULL_THESIS],
        cited_keys=["ticker"],
    )
    memo_forced = generate_memo(
        forced_request,
        http_client=_FakeClient(_chat_payload(wrong_stance)),
    )
    assert memo_forced.provider == "deterministic_fallback"
    assert memo_forced.stance == INSUFFICIENT_EVIDENCE
    assert memo_forced.thesis_bullets == []


@pytest.mark.skipif(
    not HAS_SHOWCASE_ARTIFACTS,
    reason="local frozen research artifacts not available",
)
def test_showcase_requests_from_local_artifacts_cover_three_cases():
    requests = build_showcase_requests()
    assert [request.ticker for request in requests] == [
        "TLKM",
        "TAXI",
        "BAPI",
    ]
    tlkm, taxi, bapi = requests

    assert tlkm.as_of_date == date(2026, 12, 4)
    assert tlkm.universe_slice == "liquid_subuniverse"
    assert tlkm.model_output is not None
    assert tlkm.model_output.rank_ic_context == pytest.approx(
        0.017094393090769794
    )
    assert tlkm.model_output.prob_outperform_5d is None
    assert tlkm.model_output.expected_excess_return_5d is None
    assert tlkm.fundamentals_annual is not None
    assert tlkm.fundamentals_annual.fcff == pytest.approx(
        42165426923202.99
    )
    assert tlkm.fundamentals_annual.roe == pytest.approx(
        0.13435163771311784
    )
    assert tlkm.fundamentals_annual.missing_fields == []
    assert tlkm.sentiment_dual_nlp is not None
    assert tlkm.sentiment_dual_nlp.mean_p_neutral_warning == pytest.approx(
        0.950413
    )
    assert tlkm.sentiment_dual_nlp.pending_future_session_count == 1
    assert tlkm.sentiment_dual_nlp.s_lexicon is None
    assert tlkm.sentiment_dual_nlp.s_hf is None
    assert tlkm.sentiment_dual_nlp.s_hf_damped is None
    assert tlkm.sentiment_dual_nlp.nlp_divergence is None
    assert tlkm.sentiment_dual_nlp.nlp_divergence_damped is None
    assert has_sentiment_signals(tlkm) is False
    assert has_fundamentals_available(tlkm) is True
    assert requires_insufficient_evidence(tlkm) is False

    assert taxi.universe_slice == "all_active"
    assert taxi.model_output is not None
    assert taxi.model_output.regime_flag == "LOW_LIQUIDITY_MICROCAP"
    assert taxi.fundamentals_annual is not None
    assert taxi.fundamentals_annual.roe == pytest.approx(
        -0.5310949504591823
    )
    assert taxi.fundamentals_annual.debt_to_equity is None
    assert taxi.fundamentals_annual.missing_fields == ["debt_to_equity"]
    assert taxi.sentiment_dual_nlp is None

    assert bapi.fundamentals_annual is not None
    assert bapi.fundamentals_annual.missing_fields == list(
        CORE_FUNDAMENTAL_FIELDS
    )
    assert has_fundamentals_available(bapi) is False
    assert bapi.sentiment_dual_nlp is None
    assert requires_insufficient_evidence(bapi) is True

    memos = [
        generate_memo(request, force_dry_run=True)
        for request in requests
    ]
    assert [memo.stance for memo in memos] == [
        "HOLD",
        "AVOID",
        INSUFFICIENT_EVIDENCE,
    ]
    for request, memo in zip(requests, memos):
        assert memo.provider == "deterministic_fallback"
        assert memo.fallback_used is True
        validate_cited_keys(request, memo.cited_keys)
        validate_memo_against_request(request, memo)
        payload = request.model_dump(mode="json")
        for key in memo.cited_keys:
            assert payload_path_exists(payload, key)

    tlkm_risks = " ".join(memos[0].key_risks).lower()
    assert "liquid_subuniverse" in tlkm_risks
    assert "0.0006" in tlkm_risks and "1.6422" in tlkm_risks
    assert "0.2193" in tlkm_risks and "2.2597" in tlkm_risks
    assert "mdhugol" in tlkm_risks and "neutral" in tlkm_risks
    tlkm_bullets = " ".join(memos[0].thesis_bullets)
    assert "0 active sentiment rows" in tlkm_bullets
    assert "pending_future_session_count=1" in tlkm_bullets
    assert "-0.033376" not in tlkm_bullets
    assert "-0.001787" not in tlkm_bullets
    assert "low_liquidity_caveat" in " ".join(
        memos[1].key_risks
    ).lower()
    assert memos[1].thesis_bullets
    assert memos[2].thesis_bullets == []


@pytest.mark.skipif(
    not HAS_SHOWCASE_ARTIFACTS,
    reason="local frozen research artifacts not available",
)
def test_cli_dry_run_prints_three_grounded_memos(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    exit_code = memo_main(
        ["--dry-run", "--data-root", str(DEFAULT_DATA_ROOT)]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert [item["ticker"] for item in payload] == [
        "TLKM",
        "TAXI",
        "BAPI",
    ]
    assert [item["stance"] for item in payload] == [
        "HOLD",
        "AVOID",
        INSUFFICIENT_EVIDENCE,
    ]
    for item in payload:
        assert item["provider"] == "deterministic_fallback"
        assert item["fallback_used"] is True
        assert item["cited_keys"]
        assert item["key_risks"]
        assert item["disclaimer"]
    assert "DEEPSEEK_API_KEY" not in captured.out


@pytest.fixture()
def api_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    base, prices, sentiment, calendar = _build_frames()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base.to_parquet(data_dir / "base_dataset.parquet", index=False)
    prices.to_parquet(data_dir / "prices_clean.parquet", index=False)
    sentiment.to_parquet(
        data_dir / "daily_sentiment.parquet", index=False
    )
    calendar.to_parquet(
        data_dir / "trading_calendar.parquet", index=False
    )
    return TestClient(create_app(data_dir=data_dir))


def test_post_research_memo_route_returns_fallback_memo(
    api_client: TestClient,
):
    request = make_request()
    response = api_client.post(
        "/api/research/memo",
        json=request.model_dump(mode="json"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ticker"] == "TLKM"
    assert payload["as_of_date"] == "2026-12-04"
    assert payload["stance"] == "BUY_RESEARCH"
    assert payload["provider"] == "deterministic_fallback"
    assert payload["fallback_used"] is True
    assert 1 <= len(payload["thesis_bullets"]) <= 3
    assert payload["key_risks"]
    assert payload["cited_keys"]
    assert payload["disclaimer"]
    assert "bukan nasihat investasi" in payload["disclaimer"].lower()
    validate_cited_keys(request, payload["cited_keys"])
    AgentMemoResponse.model_validate(payload)

    minimal = api_client.post(
        "/api/research/memo", json={"ticker": "BAPI"}
    )
    assert minimal.status_code == 200
    minimal_payload = minimal.json()
    assert minimal_payload["stance"] == INSUFFICIENT_EVIDENCE
    assert minimal_payload["thesis_bullets"] == []
    assert minimal_payload["provider"] == "deterministic_fallback"
    assert minimal_payload["fallback_used"] is True
    minimal_request = AgentMemoRequest(ticker="BAPI")
    validate_cited_keys(minimal_request, minimal_payload["cited_keys"])
    AgentMemoResponse.model_validate(minimal_payload)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update({"as_of_date": "2026-12-05"}),
        lambda p: p.update({"ticker": "BAD TICKER"}),
        lambda p: p.update({"unknown_field": "x"}),
        lambda p: p["constraints"].update({"no_price_target": False}),
        lambda p: p["constraints"]["idx_fees_bps"].update({"buy": 20}),
        lambda p: p["constraints"].update({"lot_size": 1}),
        lambda p: p["shap_summary"].update(
            {"top_features": ["a", "b", "c", "d", "e", "f"]}
        ),
    ],
)
def test_post_research_memo_route_rejects_invalid_payloads(
    api_client: TestClient, mutate: Any
):
    payload = make_request().model_dump(mode="json")
    mutate(payload)

    response = api_client.post("/api/research/memo", json=payload)

    assert response.status_code == 422


def test_existing_api_endpoints_regression(api_client: TestClient):
    health = api_client.get("/api/health")
    assert health.status_code == 200
    health_payload = health.json()
    assert health_payload["status"] == "ok"
    assert health_payload["read_only"] is True
    assert health_payload["dataset_available"] is True
    assert health_payload["universe_size"] == 3

    meta = api_client.get("/api/meta")
    assert meta.status_code == 200
    meta_payload = meta.json()
    assert meta_payload["universe_size"] == 3
    assert meta_payload["latest_trading_date"] == "2025-01-10"
    assert meta_payload["mode"] == "local-research-snapshot"

    stocks = api_client.get("/api/stocks")
    assert stocks.status_code == 200
    stocks_payload = stocks.json()
    assert stocks_payload["total"] == 3
    assert {
        item["ticker"] for item in stocks_payload["items"]
    } == {"AAA", "BBB", "CCC"}

    series = api_client.get(
        "/api/stocks/series", params={"limit": 2}
    )
    assert series.status_code == 200
    series_payload = series.json()
    assert series_payload["count"] == 3
    assert len(series_payload["series"]["AAA"]) == 2

    intelligence = api_client.get("/api/market/intelligence")
    assert intelligence.status_code == 200
    intel_payload = intelligence.json()
    assert intel_payload["label"] == (
        "Equal-weight local universe proxy (bukan IHSG)"
    )
    assert intel_payload["regime"]["label"] in {
        "bullish",
        "bearish",
        "sideways",
        "high_volatility",
        "unknown",
    }
    assert intel_payload["macro"]["status"] == "unavailable"
