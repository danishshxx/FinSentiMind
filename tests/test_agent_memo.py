"""Tests for the Phase 3 grounded research memo agent and API route."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from app.schemas.agent_memo import (
    AgentMemo,
    INSUFFICIENT_EVIDENCE,
    MemoClaim,
    MemoRequest,
)
from ml.agent import deepseek_memo
from ml.agent.deepseek_memo import (
    build_grounded_evidence,
    generate_memo,
    main as memo_main,
)
from tests.test_market_data import _build_frames


def _write_grounding_artifacts(tmp_path: Path) -> Tuple[Path, Path, Path]:
    ablation = {
        "config": {
            "n_folds": 3,
            "rf_trees": 50,
            "lgbm_estimators": 200,
            "seed": 42,
            "freeze_cutoff": "2026-12-04",
        },
        "data_info": {
            "rows": 466065,
            "tickers": 917,
            "sessions": 517,
            "zero_volume_rows": 31104,
        },
        "pink_sheet_gate": {
            "months_stale_vs_cutoff": 23,
            "gate_months": 6,
            "dropped_features": [
                "coal_aud_usd_mt",
                "nickel_usd_mt",
                "cpo_usd_mt",
            ],
            "model_a_n_features": 26,
            "model_b_n_features": 47,
        },
        "slices": {
            "all_active": "zero-volume rows excluded at signal session t",
            "liquid_subuniverse": "point-in-time close_t >= 100 IDR",
        },
        "results": [
            {
                "combo": "B_LightGBM",
                "slices": {
                    "all_active": {
                        "pooled_classification": {
                            "rows": 280056,
                            "rank_ic_mean": 0.03653954357147564,
                        },
                        "portfolio": {
                            "cagr": 1.6421538702733902,
                            "sharpe": 2.2596901204312547,
                        },
                    },
                    "liquid_subuniverse": {
                        "pooled_classification": {
                            "rows": 115750,
                            "rank_ic_mean": 0.017094393090769794,
                        },
                        "portfolio": {
                            "cagr": 0.0006026091181581261,
                            "sharpe": 0.21932035663647467,
                        },
                    },
                },
            }
        ],
        "shap_family_summary": {
            "families": {
                "Technical": {"share": 0.4459711438661791},
                "Macro": {"share": 0.30509610622391414},
                "Fundamentals_5Pillar": {"share": 0.24893274990990683},
            }
        },
    }
    model_card = {
        "model_id": "mdhugol/indonesia-bert-sentiment-classification",
        "mean_p_neutral": 0.950413,
        "median_s_hf": 0.001166,
        "articles_scored": 370,
        "mapped_articles": 39,
        "session_mapped_articles": 237,
        "damping_floor": 0.05,
        "formulas": {
            "s_hf_damped": "(P(positive) - P(negative)) / (1 - P(neutral) + 0.05)"
        },
    }
    audit = {
        "master_count": 981,
        "active_count": 917,
        "master_only_count": 64,
        "zero_volume": {"zero": 31104, "pct": 6.6737},
        "sma200_null": {"null": 181542, "pct": 38.9521},
    }
    ablation_path = tmp_path / "ablation_metrics.json"
    model_card_path = tmp_path / "hf_model_card.json"
    audit_path = tmp_path / "g4_master_active_diff.json"
    ablation_path.write_text(json.dumps(ablation), encoding="utf-8")
    model_card_path.write_text(json.dumps(model_card), encoding="utf-8")
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    return ablation_path, model_card_path, audit_path


@pytest.fixture()
def artifact_paths(tmp_path: Path) -> Tuple[Path, Path, Path]:
    return _write_grounding_artifacts(tmp_path)


@pytest.fixture()
def evidence(artifact_paths: Tuple[Path, Path, Path]) -> Dict[str, Any]:
    ablation, model_card, audit = artifact_paths
    return build_grounded_evidence(
        ablation_path=ablation,
        model_card_path=model_card,
        audit_path=audit,
    )


class _FakeResponse:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Dict[str, Any]:
        return self._payload


class _FakeClient:
    def __init__(self, payload: Any) -> None:
        self._payload = payload
        self.calls: list[Dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json: Dict[str, Any],
    ) -> _FakeResponse:
        self.calls.append({"url": url, "headers": headers, "json": json})
        if isinstance(self._payload, Exception):
            raise self._payload
        return _FakeResponse(self._payload)


def _chat_payload(content: Any) -> Dict[str, Any]:
    if not isinstance(content, str):
        content = json.dumps(content)
    return {"choices": [{"message": {"content": content}}]}


def test_build_grounded_evidence_from_artifacts(evidence: Dict[str, Any]):
    assert evidence["model_b_lightgbm.all_active.cagr"] == pytest.approx(1.64215387)
    assert evidence["model_b_lightgbm.liquid_subuniverse.cagr"] == pytest.approx(
        0.000602609
    )
    assert evidence["mdhugol.mean_p_neutral"] == pytest.approx(0.950413)
    assert evidence["pink_sheet_gate.months_stale_vs_cutoff"] == 23
    assert evidence["config.n_folds"] == 3
    assert evidence["config.rf_trees"] == 50
    assert evidence["audit.sma200_null_pct"] == pytest.approx(38.9521)
    assert evidence["pink_sheet_gate.dropped_features"] == [
        "coal_aud_usd_mt",
        "nickel_usd_mt",
        "cpo_usd_mt",
    ]


def test_build_grounded_evidence_missing_files_returns_empty(tmp_path: Path):
    evidence = build_grounded_evidence(
        ablation_path=tmp_path / "nope.json",
        model_card_path=tmp_path / "nope2.json",
        audit_path=tmp_path / "nope3.json",
    )
    assert evidence == {}


def test_schema_enforces_grounding_and_no_price_target():
    with pytest.raises(ValidationError):
        AgentMemo(
            question="q",
            evidence={"a": 1},
            status="OK",
            claims=[{"text": "klaim", "cited_keys": ["missing.key"]}],
        )

    with pytest.raises(ValidationError):
        MemoClaim(text="Price target Rp 1.000 per saham", cited_keys=["a"])

    with pytest.raises(ValidationError):
        MemoClaim(text="Target harga 1200", cited_keys=["a"])

    with pytest.raises(ValidationError):
        AgentMemo(question="q", evidence={"a": 1}, status="OK", claims=[])

    with pytest.raises(ValidationError):
        AgentMemo(
            question="q",
            evidence={"a": 1},
            status=INSUFFICIENT_EVIDENCE,
            claims=[{"text": "klaim", "cited_keys": ["a"]}],
        )

    with pytest.raises(ValidationError):
        AgentMemo(
            question="q",
            evidence={"a": 1},
            no_price_target=False,
            claims=[{"text": "klaim", "cited_keys": ["a"]}],
        )

    memo = AgentMemo(
        question="q",
        evidence={"a": 1},
        claims=[{"text": "klaim", "cited_keys": ["a"]}],
    )
    assert memo.no_price_target is True


def test_dry_run_fallback_is_grounded_and_surfaces_required_caveats(
    evidence: Dict[str, Any],
):
    request = MemoRequest(question="Apa caveat utama?", ticker="bbca", dry_run=True)
    memo = generate_memo(request, evidence=evidence)

    assert memo.status == "OK"
    assert memo.no_price_target is True
    assert memo.fallback_used is True
    assert memo.ticker == "BBCA"
    assert memo.claims
    evidence_keys = set(evidence)
    for claim in memo.claims:
        assert claim.cited_keys
        assert set(claim.cited_keys) <= evidence_keys
        assert "target" not in claim.text.lower()

    caveat_text = " ".join(memo.caveats)
    assert "liquid_subuniverse" in caveat_text
    assert "CAGR 0.0006 vs all_active 1.6422" in caveat_text
    assert "mean_p_neutral=0.9504" in caveat_text
    assert "s_hf_damped" in caveat_text
    assert "bukan nasihat investasi" in caveat_text.lower()
    assert "bukti grounding bersifat agregat" in caveat_text


def test_missing_core_evidence_returns_insufficient_evidence(tmp_path: Path):
    empty = generate_memo(MemoRequest(question="Apa rekomendasi?"), evidence={})
    assert empty.status == INSUFFICIENT_EVIDENCE
    assert empty.claims == []
    assert empty.fallback_used is True
    assert any("INSUFFICIENT_EVIDENCE" in item for item in empty.caveats)

    partial = generate_memo(
        MemoRequest(question="Apa rekomendasi?"),
        evidence={"spin.only": 123},
    )
    assert partial.status == INSUFFICIENT_EVIDENCE
    assert partial.claims == []
    assert any("model_b_lightgbm.all_active.cagr" in item for item in partial.caveats)


def test_mocked_deepseek_http_client_success(
    evidence: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    payload = _chat_payload(
        {
            "status": "OK",
            "claims": [
                {
                    "text": (
                        "Model B LightGBM liquid_subuniverse CAGR 0.0006 "
                        "vs all_active 1.6422."
                    ),
                    "cited_keys": [
                        "model_b_lightgbm.liquid_subuniverse.cagr",
                        "model_b_lightgbm.all_active.cagr",
                    ],
                }
            ],
            "caveats": [],
        }
    )
    fake_client = _FakeClient(payload)
    memo = generate_memo(
        MemoRequest(question="Bandingkan slice likuid."),
        evidence=evidence,
        http_client=fake_client,
    )

    assert memo.status == "OK"
    assert memo.fallback_used is False
    assert len(memo.claims) == 1
    assert fake_client.calls
    call = fake_client.calls[0]
    assert call["url"] == deepseek_memo.DEEPSEEK_API_URL
    assert call["headers"]["Authorization"] == "Bearer unit-test-secret-key"
    assert call["json"]["model"] == deepseek_memo.DEEPSEEK_MODEL
    assert call["json"]["temperature"] == 0.0
    system_message = call["json"]["messages"][0]["content"]
    assert "cited_keys" in system_message
    assert "liquid_subuniverse" in system_message
    assert "CAGR 0.0006 vs all_active 1.6422" in system_message
    assert "mean_p_neutral=0.9504" in system_message
    assert "price target" in system_message.lower()
    assert "unit-test-secret-key" not in json.dumps(memo.model_dump(mode="json"))
    caveat_text = " ".join(memo.caveats)
    assert "liquid_subuniverse" in caveat_text
    assert "mean_p_neutral=0.9504" in caveat_text


def test_absent_api_key_falls_back_without_calling_client(
    evidence: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    fake_client = _FakeClient(RuntimeError("must not be called"))
    memo = generate_memo(
        MemoRequest(question="Ringkas."),
        evidence=evidence,
        http_client=fake_client,
    )
    assert memo.fallback_used is True
    assert fake_client.calls == []
    assert memo.claims


def test_mocked_deepseek_fabricated_citation_falls_back(
    evidence: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    secret = "unit-test-secret-key"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    fabricated = _chat_payload(
        {
            "status": "OK",
            "claims": [
                {
                    "text": "Harga akan naik 20% tahun depan.",
                    "cited_keys": ["fabricated.return_forecast"],
                }
            ],
            "caveats": [],
        }
    )
    fake_client = _FakeClient(fabricated)
    with caplog.at_level("WARNING"):
        memo = generate_memo(
            MemoRequest(question="Prediksi return?"),
            evidence=evidence,
            http_client=fake_client,
        )
    assert memo.fallback_used is True
    assert memo.status == "OK"
    assert memo.claims
    assert all(
        "fabricated.return_forecast" not in claim.cited_keys for claim in memo.claims
    )
    assert "Harga akan naik" not in " ".join(claim.text for claim in memo.claims)
    assert secret not in caplog.text
    assert secret not in json.dumps(memo.model_dump(mode="json"))


def test_mocked_deepseek_price_target_or_bad_json_falls_back(
    evidence: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-test-secret-key")
    price_target = _chat_payload(
        {
            "status": "OK",
            "claims": [
                {
                    "text": "Price target BBCA Rp 12.000.",
                    "cited_keys": ["model_b_lightgbm.all_active.cagr"],
                }
            ],
            "caveats": [],
        }
    )
    memo = generate_memo(
        MemoRequest(question="Target harga?"),
        evidence=evidence,
        http_client=_FakeClient(price_target),
    )
    assert memo.fallback_used is True
    assert all("Rp 12.000" not in claim.text for claim in memo.claims)

    bad_json = generate_memo(
        MemoRequest(question="Ringkas."),
        evidence=evidence,
        http_client=_FakeClient(_chat_payload("not valid json")),
    )
    assert bad_json.fallback_used is True
    assert bad_json.claims

    network_error = generate_memo(
        MemoRequest(question="Ringkas."),
        evidence=evidence,
        http_client=_FakeClient(RuntimeError("network down")),
    )
    assert network_error.fallback_used is True
    assert network_error.status == "OK"


def test_cli_dry_run_prints_grounded_json_without_key(
    artifact_paths: Tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    ablation, model_card, audit = artifact_paths
    exit_code = memo_main(
        [
            "--dry-run",
            "--question",
            "Ringkas caveat.",
            "--ablation",
            str(ablation),
            "--model-card",
            str(model_card),
            "--audit",
            str(audit),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "OK"
    assert payload["no_price_target"] is True
    assert payload["fallback_used"] is True
    assert payload["claims"]
    assert "DEEPSEEK_API_KEY" not in captured.out


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    base, prices, sentiment, calendar = _build_frames()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base.to_parquet(data_dir / "base_dataset.parquet", index=False)
    prices.to_parquet(data_dir / "prices_clean.parquet", index=False)
    sentiment.to_parquet(data_dir / "daily_sentiment.parquet", index=False)
    calendar.to_parquet(data_dir / "trading_calendar.parquet", index=False)
    return TestClient(create_app(data_dir=data_dir))


def test_post_research_memo_route_and_existing_health(
    api_client: TestClient,
):
    response = api_client.post(
        "/api/research/memo",
        json={
            "question": "Ringkas temuan riset utama.",
            "ticker": "bbca",
            "dry_run": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"OK", INSUFFICIENT_EVIDENCE}
    assert payload["no_price_target"] is True
    assert payload["fallback_used"] is True
    assert payload["ticker"] == "BBCA"
    assert payload["question"] == "Ringkas temuan riset utama."
    assert isinstance(payload["evidence"], dict)
    assert payload["caveats"]
    if payload["status"] == "OK":
        assert payload["claims"]
        for claim in payload["claims"]:
            assert set(claim["cited_keys"]) <= set(payload["evidence"])
    else:
        assert payload["claims"] == []

    assert api_client.get("/api/health").status_code == 200
    assert api_client.get("/api/stocks").status_code == 200

    invalid_ticker = api_client.post(
        "/api/research/memo",
        json={"question": "Ringkas.", "ticker": "BAD TICKER", "dry_run": True},
    )
    assert invalid_ticker.status_code == 422

    extra_field = api_client.post(
        "/api/research/memo",
        json={"question": "Ringkas.", "dry_run": True, "evil": "x"},
    )
    assert extra_field.status_code == 422
